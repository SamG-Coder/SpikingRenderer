#include "common.h"
#include <json.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <numeric>
#include <thread>

// The native spiking encoder / decoder and inverse shuffle are CUDA operations.
// Tree fitting, entropy coding and bit allocation use independent CPU workers.
namespace sr {
namespace {
using Byte = uint8_t;
using Word = uint16_t;
using Bytes = std::vector<Byte>;
constexpr u32 magic = 0x31445341; // ASD1
constexpr u32 scale = 65536, minimum = 1u<<23;
constexpr int maxCells = 255;
constexpr int trials = 65;

template<class Job> void parallel(size_t n, Job job) {
    std::atomic<size_t> next{0};
    std::vector<std::future<void>> jobs;
    unsigned threads=std::min(16u,std::max(1u,std::thread::hardware_concurrency()));
    for (size_t i=0;i<n && i<threads;++i) jobs.emplace_back(std::async(std::launch::async,[&]() {
        for (;;) {
            size_t j=next.fetch_add(1);
            if (j>=n) break;
            job(j);
        }
    }));
    for (auto& f:jobs) f.get();
}
Word bits(float x) {
    u32 b;
    std::memcpy(&b,&x,4);
    return Word(b>>16);
}
float rounded(float x) {
    u32 b;
    std::memcpy(&b,&x,4);
    b=(b+0x7fffu+((b>>16)&1))&0xffff0000u;
    std::memcpy(&x,&b,4);
    return x;
}
float number(Word code) {
    u32 b=u32(code)<<16;
    float x;
    std::memcpy(&x,&b,4);
    return x;
}
u32 fingerprint(const void* data,size_t bytes) {
    u32 h=2166136261u;
    auto p=static_cast<const Byte*>(data);
    for (size_t i=0;i<bytes;++i) h=(h^p[i])*16777619u;
    return h;
}
template<class T> void put(std::ostream& f,const T& x) {
    f.write(reinterpret_cast<const char*>(&x),sizeof(x));
}
template<class T> T get(std::istream& f) {
    T x{};
    f.read(reinterpret_cast<char*>(&x),sizeof(x));
    require(bool(f),"Truncated spatial header");
    return x;
}

struct Sample { float value; u32 count; };
struct Candidate { float step; double cost,rate; };
struct Symbol { u32 start,freq; };
struct Cell {
    float gain=1.f,bias=0.f;
    std::vector<u32> rows;
    std::array<half,3> point{};
    std::array<float,chunk> profile{};
    double importance=1,spread=0;
    int axis=0,depth=0;
    float low=0,high=0,step=0;
    std::vector<Sample> histogram;
    std::array<Candidate,trials> choices{};
    std::vector<Word> active;
    std::vector<Symbol> codes;
    Bytes stream;
    u32 gridHash=0,streamHash=0;
};

// Merge nearby chunk points by starting with one shared point per log-sensitivity
// band. Spend new points on the largest remaining weighted spatial variance.
// A split is only retained if both child regions have enough observations.
void measure(Cell& c,const std::vector<half>& xyzs,const std::vector<double>& weights) {
    std::array<double,3> sum{},sq{};
    double w=0;
    for (auto i:c.rows) {
        w+=weights[i];
        for (int j=0;j<3;++j) {
            double v=float(xyzs[3*i+j]);
            sum[j]+=weights[i]*v;
            sq[j]+=weights[i]*v*v;
        }
    }
    c.importance=w/c.rows.size();
    c.spread=0;
    for (int j=0;j<3;++j) {
        c.point[j]=__float2half(float(sum[j]/w));
        double var=sq[j]-sum[j]*sum[j]/w;
        if (var>c.spread) {c.axis=j;c.spread=var;}
    }
    if (c.rows.size()<128 || c.depth>=18) c.spread=0;
}
std::vector<Cell> partition(const Source& src,const std::vector<half>& xyzs,
                            const nlohmann::json& fisher,bool spatial) {
    std::vector<Cell> cells;
    std::vector<double> weights(xyzs.size()/3,1);
    std::map<int,int> bands;
    for (auto& t:src.tensors) if (!t.vector) {
        double w=fisher.empty()?1.:fisher.at(t.name).get<double>();
        require(w>0 && std::isfinite(w),"Invalid Fisher estimate");
        int band=spatial ? int(std::round(1.5*std::log2(w))) : int(t.first);
        if (!bands.count(band)) {
            bands[band]=int(cells.size());
            cells.emplace_back();
        }
        auto& c=cells[bands[band]];
        for (u32 i=t.first/chunk;i<(t.first+t.count)/chunk;++i) {
            c.rows.push_back(i);
            weights[i]=w;
        }
    }
    require(!cells.empty() && cells.size()<=maxCells,"Expected 1..255 initial groups");
    for (auto& c:cells) measure(c,xyzs,weights);
    if (!spatial) return cells;
    // Very small fixtures cannot amortize hundreds of independent entropy tables.
    size_t limit=std::min<size_t>(maxCells,std::max<size_t>(2,weights.size()/512));
    while (cells.size()<limit) {
        auto& c=*std::max_element(cells.begin(),cells.end(),
            [](auto& a,auto& b){return a.spread<b.spread;});
        if (c.spread<=0) break;
        int k=c.axis;
        float middle=float(c.point[k]);
        auto cut=std::partition(c.rows.begin(),c.rows.end(),[&](u32 i){return float(xyzs[3*i+k])<middle;});
        if (cut-c.rows.begin()<32 || c.rows.end()-cut<32) {
            c.spread=0;
            continue;
        }
        Cell sibling;
        sibling.rows.assign(cut,c.rows.end());
        c.rows.erase(cut,c.rows.end());
        sibling.depth=++c.depth;
        measure(c,xyzs,weights);
        measure(sibling,xyzs,weights);
        cells.push_back(std::move(sibling));
    }
    return cells;
}
void profiles(const Options& o,std::vector<Cell>& cells) {
    std::vector<half> points;
    for (auto& c:cells) points.insert(points.end(),c.point.begin(),c.point.end());
    Buffer<half> input(points.size());
    input.upload(points.data());
    Buffer<float> output(cells.size()*chunk);
    decode(o,input.p,int(cells.size()),output.p);
    auto table=output.read();
    for (size_t i=0;i<cells.size();++i) {
        std::copy_n(table.data()+i*chunk,chunk,cells[i].profile.begin());
        for (float v:cells[i].profile) require(std::isfinite(v),"Nonfinite rank prediction");
    }
}

// A spatial point decodes to 128 rank knots. Split the intervals at a
// rate selected for this region, snapping interpolants to the BF16 grid.
// The matched scalar control has just the min/max endpoints for each matrix.
std::vector<float> grid(const Cell& c,float step,bool spatial) {
    require(step>0 && std::isfinite(step) && std::isfinite(c.low) &&
            std::isfinite(c.high) && c.low<=c.high,"Invalid cell extent");
    std::vector<float> out{c.low};
    float a=c.low;
    for (int j=spatial?0:chunk;j<=chunk;++j) {
        float b=(j==chunk)?c.high:std::clamp(c.profile[j],c.low,c.high);
        if (b<=a) continue;
        int parts=int(std::min(32000.,0.5+(double(b)-a)/step));
        if (parts==0 && j!=chunk) continue;
        parts=std::max(parts,1);
        for (int s=1;s<=parts;++s) {
            float value=rounded(s==parts?b:float(a+(double(b)-a)*s/parts));
            if (value>out.back()) out.push_back(value);
        }
        a=b;
    }
    require(out.size()<scale,"Too many BF16 levels");
    return out;
}

void statistics(Cell& c,const std::vector<float>& sorted,bool spatial) {
    std::vector<u32> counts(65536);
    double sq=0;
    for (auto row:c.rows) for (int j=0;j<chunk;++j)
        ++counts[bits(sorted[row*chunk+j])];
    for (u32 i=0;i<counts.size();++i) if (counts[i]) {
        float v=number(Word(i));
        c.histogram.push_back({v,counts[i]});
        sq+=double(v)*v*counts[i];
    }
    std::sort(c.histogram.begin(),c.histogram.end(),[](auto a,auto b){return a.value<b.value;});
    double n=double(c.rows.size())*chunk;
    double rms=std::max(1.e-18,std::sqrt(sq/n));
    c.low=c.histogram.front().value;
    c.high=c.histogram.back().value;
    for (int k=0;k<trials;++k) {
        float step=float(rms*std::exp2(-10.+k/8.));
        auto v=grid(c,step,spatial);
        size_t pos=0;
        double distortion=0,rate=0;
        u32 count=0;
        for (auto s:c.histogram) {
            while (pos+1<v.size() && double(s.value)*2>double(v[pos])+v[pos+1]) {
                if (count) rate+=count*std::log2(n/count)+32;
                count=0;
                ++pos;
            }
            count+=s.count;
            double d=double(s.value)-v[pos];
            distortion+=s.count*d*d;
        }
        if (count) rate+=count*std::log2(n/count)+32;
        c.choices[k]={step,distortion*c.importance,rate};
    }
}

// Minimize the local Fisher-weighted error plus lambda times total bits.
// Estimate code cost with empirical entropy and four bytes per occupied level.
void allocate(std::vector<Cell>& cells,double target) {
    double lo=-110,hi=100;
    for (int k=0;k<50;++k) {
        double mid=(hi+lo)*.5,lambda=std::exp2(mid),rate=0;
        for (auto& c:cells) {
            auto it=std::min_element(c.choices.begin(),c.choices.end(),[=](auto& a,auto& b) {
                return a.cost+lambda*a.rate < b.cost+lambda*b.rate;
            });
            c.step=it->step;
            rate+=it->rate;
        }
        if (rate>target) lo=mid;
        else hi=mid;
    }
}

// Store one entropy-coded symbol per scrambled lane, with no second residual,
// per-chunk exceptions, rank map or hidden scale array. Each cell is independent.
void encodeCell(Cell& c,const std::vector<float>& sorted,const std::vector<Byte>& order,bool spatial) {
    auto levels=grid(c,c.step,spatial);
    c.gridHash=fingerprint(levels.data(),levels.size()*sizeof(float));
    std::vector<Word> index(65536);
    std::vector<u32> freq(levels.size());
    size_t pos=0;
    for (auto s:c.histogram) {
        while (pos+1<levels.size() && double(s.value)*2>double(levels[pos])+levels[pos+1]) ++pos;
        freq[pos]+=s.count;
        index[bits(s.value)]=Word(pos);
    }
    c.active.clear();
    c.codes.clear();
    c.stream.clear();
    std::vector<Symbol> lut(levels.size());
    u32 used=0;
    for (auto f:freq) if (f) ++used;
    uint64_t total=c.rows.size()*chunk,cumulative=0;
    u32 start=0;
    for (size_t j=0;j<freq.size();++j) if (freq[j]) {
        c.active.push_back(Word(j));
        cumulative+=freq[j];
        u32 end=u32(std::clamp<uint64_t>((cumulative*scale+total/2)/total,
                        start+1,scale-used+c.active.size()));
        lut[j]={start,end-start};
        c.codes.push_back(lut[j]);
        start=end;
    }
    require(start==scale,"Invalid rANS model");
    u32 state=minimum;
    for (auto it=c.rows.rbegin();it!=c.rows.rend();++it) {
        u32 off=*it*chunk;
        Word lane[chunk];
        for (int j=0;j<chunk;++j) lane[order[off+j]]=index[bits(sorted[off+j])];
        for (int j=chunk-1;j>=0;--j) {
            auto sym=lut[lane[j]];
            while (state>=sym.freq*32768u) {
                c.stream.push_back(Byte(state));
                state>>=8;
            }
            state=(state/sym.freq)*scale+state%sym.freq+sym.start;
        }
    }
    for (int j=0;j<4;++j) c.stream.push_back(Byte(state>>(8*j)));
    c.streamHash=fingerprint(c.stream.data(),c.stream.size());
}

void decodeCell(const Cell& c,bool spatial,std::vector<float>& lanes) {
    auto levels=grid(c,c.step,spatial);
    require(fingerprint(levels.data(),levels.size()*sizeof(float))==c.gridHash,
            "Point, precision, network or GPU rounding mismatch");
    if (c.gain!=1.f || c.bias!=0.f) {
        for (auto& v:levels) {
            volatile float scaled=v*c.gain;
            v=rounded(scaled+c.bias);
        }
    }
    require(fingerprint(c.stream.data(),c.stream.size())==c.streamHash,"Damaged index stream");
    std::vector<Word> lut(scale);
    for (size_t j=0;j<c.codes.size();++j) {
        auto s=c.codes[j];
        require(c.active[j]<levels.size(),"Grid index outside cell");
        std::fill_n(lut.data()+s.start,s.freq,Word(j));
    }
    size_t pos=c.stream.size();
    u32 state=0;
    for (int j=0;j<4;++j) state=(state<<8)|c.stream[--pos];
    require(state>=minimum && state<0x80000000u,"Invalid initial rANS state");
    for (auto row:c.rows) for (int j=0;j<chunk;++j) {
        u32 slot=state&(scale-1);
        Word k=lut[slot];
        lanes[row*chunk+j]=levels[c.active[k]];
        auto sym=c.codes[k];
        state=sym.freq*(state>>16)+slot-sym.start;
        while (state<minimum) {
            require(pos!=0,"Truncated cell payload");
            state=(state<<8)|c.stream[--pos];
        }
    }
    require(!pos && state==minimum,"Invalid final rANS state");
}

void save(const std::string& path,const std::vector<Cell>& cells,const Bytes& ids,bool spatial) {
    std::ofstream f(path,std::ios::binary);
    put(f,magic); put(f,u32(spatial)); put(f,u32(cells.size())); put(f,u32(ids.size()));
    put(f,fingerprint(ids.data(),ids.size()));
    if (spatial) f.write(reinterpret_cast<const char*>(ids.data()),ids.size());
    for (auto& c:cells) {
        if (spatial) for (auto x:c.point) put(f,x);
        put(f,c.low); put(f,c.high); put(f,c.step);
        put(f,c.gridHash); put(f,c.streamHash);
        put(f,u32(c.codes.size())); put(f,u32(c.stream.size()));
        for (size_t j=0;j<c.codes.size();++j) {
            put(f,c.active[j]); put(f,Word(c.codes[j].freq-1));
        }
        f.write(reinterpret_cast<const char*>(c.stream.data()),c.stream.size());
    }
    f.close();
    require(bool(f),"Cannot write "+path);
}
void fit(const Options& o,const Source& src,const nlohmann::json& fisher,
         const std::vector<float>& sorted,const Bytes& order,const std::vector<half>& xyzs,bool spatial) {
    auto cells=partition(src,xyzs,fisher,spatial);
    if (spatial) profiles(o,cells);
    auto rows=sorted.size()/chunk;
    Bytes ids(rows,255);
    for (size_t i=0;i<cells.size();++i) {
        auto& c=cells[i];
        std::sort(c.rows.begin(),c.rows.end());
        for (auto row:c.rows) ids[row]=Byte(i);
    }
    std::cout<<(spatial?"Adaptive spatial":"Per-matrix scalar")<<" groups "<<cells.size()<<std::endl;
    parallel(cells.size(),[&](size_t i){statistics(cells[i],sorted,spatial);});
    for (int rate=9;rate>=7;--rate) {
        std::string name=(spatial?"spatial":"scalar")+std::to_string(rate);
        std::string prefix=o.dir+"/"+name;
        auto bytes=[&](const std::string& suffix){return std::filesystem::file_size(o.dir+"/"+suffix);};
        // Allow a few extra bytes per cell for rounding and final rANS states.
        const double overhead=8.*(20+cells.size()*40+bytes("vectors.bf16")+bytes("layout.bin")+
                                 bytes("seed.txt")+(spatial?rows+bytes("network.bin"):0));
        double target=(rate+0.078)*sorted.size()-overhead;
        // Reprice large discrete jumps using the actual encoded byte count.
        for (int pass=0;pass<5;++pass) {
            allocate(cells,target);
            parallel(cells.size(),[&](size_t i){encodeCell(cells[i],sorted,order,spatial);});
            double actual=overhead;
            for (auto& c:cells) actual+=8.*(c.stream.size()+4*c.active.size());
            if (actual<=(rate+.105)*sorted.size()) break;
            target-=actual-(rate+.065)*sorted.size();
        }
        save(prefix+".asd",cells,ids,spatial);
        std::ofstream log(prefix+"-cells.csv");
        log<<"cell,chunks,depth,x,y,z,importance,step,levels,index_bytes\n";
        size_t payload=0;
        for (size_t i=0;i<cells.size();++i) {
            auto& c=cells[i];
            log<<i<<','<<c.rows.size()<<','<<c.depth<<','<<float(c.point[0])<<','<<float(c.point[1])
               <<','<<float(c.point[2])<<','<<c.importance<<','<<c.step<<','<<c.active.size()
               <<','<<c.stream.size()<<'\n';
            payload+=c.stream.size();
        }
        std::cout<<name<<" | "<<std::filesystem::file_size(prefix+".asd")<<" bytes | "
                 <<payload<<" index bytes"<<std::endl;
    }
}
} // namespace

bool spatialMode(const std::string& m) {
    return !m.empty() && m.back()>='7' && m.back()<='9' &&
           (m.substr(0,m.size()-1)=="spatial" || m.substr(0,m.size()-1)=="scalar");
}
void fitSpatial(const Options& o,const Source& src,const Buffer<float>& sorted,
                const Buffer<uint8_t>& order,const Buffer<half>& points) {
    std::ifstream file(o.dir+"/fisher.json");
    nlohmann::json fisher;
    if (file) { file>>fisher; require(fisher.is_object() && !fisher.empty(),"Invalid calibration file"); }
    else std::cout<<"No fisher.json, using equal sensitivity"<<std::endl;
    auto values=sorted.read();
    auto lanes=order.read();
    auto xyzs=points.read();
    fit(o,src,fisher,values,lanes,xyzs,true);
    if (o.controls) fit(o,src,fisher,values,lanes,xyzs,false);
}

void readSpatial(const Options& o,const Source& src,Buffer<float>& out) {
    bool spatial=o.mode.rfind("spatial",0)==0;
    std::ifstream f(o.dir+"/"+o.mode+".asd",std::ios::binary);
    require(get<u32>(f)==magic && get<u32>(f)==u32(spatial),"Wrong adaptive format");
    u32 count=get<u32>(f),rows=get<u32>(f),routeHash=get<u32>(f);
    require(count && count<=maxCells && rows==out.n/chunk,"Invalid spatial dimensions");
    std::vector<Cell> cells(count);
    Bytes ids(rows,255);
    if (spatial) f.read(reinterpret_cast<char*>(ids.data()),ids.size());
    u32 matrix=0;
    for (auto& t:src.tensors) {
        for (u32 row=t.first/chunk;row<(t.first+t.count)/chunk;++row) {
            if (t.vector) {require(ids[row]==255,"Routed a vector");continue;}
            if (!spatial) ids[row]=Byte(matrix);
            require(ids[row]<count,"Invalid route");
            cells[ids[row]].rows.push_back(row);
        }
        if (!t.vector) ++matrix;
    }
    require(fingerprint(ids.data(),ids.size())==routeHash,"Wrong routing table");
    for (auto& c:cells) {
        require(!c.rows.empty(),"Empty adaptive cell");
        if (spatial) for (auto& x:c.point) x=get<half>(f);
        c.low=get<float>(f); c.high=get<float>(f); c.step=get<float>(f);
        c.gridHash=get<u32>(f); c.streamHash=get<u32>(f);
        u32 n=get<u32>(f),bytes=get<u32>(f);
        require(n>0 && n<scale && bytes>=4 && bytes<=2*c.rows.size()*chunk+4,"Bad cell size");
        u32 start=0;
        for (u32 j=0;j<n;++j) {
            Word index=get<Word>(f);
            u32 freq=get<Word>(f)+1u;
            require(start+freq<=scale && (!j || index>c.active.back()),"Invalid symbol model");
            c.active.push_back(index);
            c.codes.push_back({start,freq});
            start+=freq;
        }
        require(start==scale,"Invalid frequency sum");
        c.stream.resize(bytes);
        f.read(reinterpret_cast<char*>(c.stream.data()),bytes);
        require(bool(f),"Missing adaptive payload");
    }
    require(f.peek()==EOF,"Trailing adaptive data");
    if (spatial) profiles(o,cells);
    if (o.head) {
        std::ifstream head(o.dir+"/"+o.mode+(o.distilled?"-kl":"")+".head",std::ios::binary);
        require(get<u32>(head)==0x31444853 && get<u32>(head)==count && get<u32>(head)==routeHash,
                "Missing or mismatched spatial head");
        for (auto& c:cells) {
            require(get<u32>(head)==c.gridHash,"Head was trained on a different grid");
            c.gain=get<float>(head);
            c.bias=get<float>(head);
            require(std::isfinite(c.gain) && std::isfinite(c.bias),"Invalid head");
        }
        require(head.peek()==EOF,"Trailing head data");
    }
    std::vector<float> lanes(out.n);
    if (o.exportCells) {
        // Disseminate one routing byte per weight to the training harness in
        // Qwen's original tensor order. This scratch data is never read at decode.
        for (size_t i=0;i<ids.size();++i)
            std::fill_n(lanes.data()+i*chunk,chunk,number(Word(0x3f00u+ids[i])));
        out.upload(lanes.data());
        Source routed;
        routed.tensors=src.tensors;
        routed.bf16.resize(out.n);
        u32 seed;
        std::ifstream sf(o.dir+"/seed.txt");
        require(bool(sf>>seed),"Missing scramble seed");
        scatter(routed,seed,out.p,nullptr,nullptr);
        Bytes tags(out.n);
        for (size_t i=0;i<tags.size();++i) tags[i]=Byte(routed.bf16[i]);
        std::ofstream idFile(o.dir+"/"+o.mode+".ids",std::ios::binary);
        idFile.write(reinterpret_cast<const char*>(tags.data()),tags.size());
        idFile.close();
        require(bool(idFile),"Could not export training IDs");
        std::fill(lanes.begin(),lanes.end(),0.f);
    }
    parallel(cells.size(),[&](size_t i){decodeCell(cells[i],spatial,lanes);});
    out.upload(lanes.data());
}

// Read only routes, coordinates and byte counts for interactive rendering.
// Rate excludes the cell metadata and counts the actual index bytes.
Allocation readAllocation(const Options& o,int rows) {
    std::ifstream f(o.dir+"/"+o.allocation+".asd",std::ios::binary);
    require(get<u32>(f)==magic && get<u32>(f)==1,"Expected a spatial stream");
    u32 count=get<u32>(f);
    require(count && count<=maxCells && get<u32>(f)==u32(rows),"Cloud size mismatch");
    auto h=get<u32>(f);
    Bytes ids(rows);
    f.read(reinterpret_cast<char*>(ids.data()),rows);
    require(f && fingerprint(ids.data(),ids.size())==h,"Bad route table");
    std::vector<u32> sizes(count);
    for (auto id:ids) if (id!=255) {
        require(id<count,"Bad cell ID");
        ++sizes[id];
    }
    Allocation a;
    a.rates.resize(rows+count);
    for (u32 i=0;i<count;++i) {
        for (int k=0;k<3;++k) a.centers.push_back(get<half>(f));
        f.seekg(20,std::ios::cur);
        u32 n=get<u32>(f),bytes=get<u32>(f);
        require(sizes[i] && n>0 && n<scale && bytes>=4 && bytes<=uint64_t(sizes[i])*256+4,
                "Invalid cell metadata");
        f.seekg(4ull*n+bytes,std::ios::cur);
        a.rates[rows+i]=8.f*bytes/(sizes[i]*chunk);
    }
    require(f && f.tellg()==std::streamoff(std::filesystem::file_size(o.dir+"/"+o.allocation+".asd")),
            "Invalid adaptive stream length");
    for (int j=0;j<rows;++j) a.rates[j]=ids[j]==255 ? -1.f : a.rates[rows+ids[j]];
    std::cout<<"Shared spatial points "<<count<<std::endl;
    return a;
}
} // namespace sr
