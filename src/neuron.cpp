#include "common.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <numeric>
#include <thread>
#include <sstream>
#include <charconv>
#include <unordered_map>

namespace sr {
namespace {
using Byte=uint8_t;
using Word=uint16_t;
using Bytes=std::vector<Byte>;
constexpr u32 magic=0x314e524e; // NRN1
constexpr u32 scale=65536, lower=1u<<23, packetRows=512;
constexpr int groups=8, bands=53, contexts=3, keys=groups*bands*contexts;
constexpr float choices[]={0.f,.55f,1.1f,2.25f,4.f};
using Gates=std::array<Byte,groups*bands>;

template<class Job> void parallel(size_t n,Job run) {
    std::atomic<size_t> cursor{0};
    std::vector<std::future<void>> threads;
    for(size_t k=0;k<std::min<size_t>(n,12);++k) threads.emplace_back(
        std::async(std::launch::async,[&] {
            for(;;) {
                size_t i=cursor.fetch_add(1);
                if(i>=n) return;
                run(i);
            }
        }));
    for(auto& t:threads) t.get();
}
template<class T> void put(std::ostream& f,const T& data) {
    f.write(reinterpret_cast<const char*>(&data),sizeof(data));
}
template<class T> T get(std::istream& f) {
    T value{};
    f.read(reinterpret_cast<char*>(&value),sizeof(value));
    require(bool(f),"Truncated neuron stream");
    return value;
}
u32 checksum(const void* data,size_t n) {
    u32 h=2166136261u;
    auto p=static_cast<const Byte*>(data);
    for(size_t j=0;j<n;++j) h=(h^p[j])*16777619u;
    return h;
}
float value(Word code) {
    u32 b=u32(code)<<16;
    float x;
    std::memcpy(&x,&b,4);
    return x;
}
Word bf16(float x) {
    u32 b;
    std::memcpy(&b,&x,4);
    return Word((b+0x7fffu+((b>>16)&1))>>16);
}
struct Range { u32 start=0,freq=0; };
struct Encoder {
    u32 x=lower;
    Bytes bytes;
    void emit(Range r) {
        if(!r.freq) throw std::runtime_error("Invalid entropy model");
        while(x>=r.freq*32768u){bytes.push_back(Byte(x));x>>=8;}
        x=(x/r.freq)*scale+x%r.freq+r.start;
    }
    void finish() {
        for(int k=0;k<4;++k) bytes.push_back(Byte(x>>(8*k)));
    }
};
struct Decoder {
    const Bytes& bytes;
    u32 x=0;
    size_t at;
    explicit Decoder(const Bytes& b):bytes(b),at(b.size()) {
        require(at>=4,"Short rANS state");
        for(int i=0;i<4;++i) x=(x<<8)+bytes[--at];
        require(x>=lower && x<0x80000000u,"Invalid rANS initial state");
    }
    u32 slot() const {return x&65535;}
    void take(Range r) {
        if(!r.freq || slot()<r.start || slot()>=r.start+r.freq) throw std::runtime_error("Bad neuron symbol");
        x=(x>>16)*r.freq+slot()-r.start;
        while(x<lower) {
            if(!at) throw std::runtime_error("Short exception stream");
            x=(x<<8)+bytes[--at];
        }
    }
    void verify() const {require(x==lower && !at,"Bad final rANS state");}
};

struct Matrix {
    u32 start=0,R=0,C=0,group=0;
    std::vector<int8_t> rows,cols;
    std::vector<u32> rowOrder,colOrder;
    std::vector<half> centers;
    std::vector<float> drive;
    std::array<half,16*3> dictionary{};
    Bytes routes;
    std::vector<float> relative;
};
struct Packet {
    u32 matrix,first,last;
    Bytes flags,exceptions;
    u32 hash=0,hits=0;
};
using Matrices=std::vector<Matrix>;
std::vector<u32> perm(u32 n,u32 seed) {
    std::vector<u32> p(n);
    std::iota(p.begin(),p.end(),0);
    for(u32 i=n;i>1;--i) std::swap(p[i-1],p[hash32(seed+i)%i]);
    return p;
}
Matrices shapes(const Source& src,u32 seed) {
    Matrices all;
    for(auto& t:src.tensors) if(!t.vector) {
        require(t.columns && t.columns%chunk==0 && t.count%t.columns==0,
                "Neuron mode needs 2D matrices with 128-aligned input widths");
        Matrix m;
        m.start=t.first;m.R=t.count/t.columns;m.C=t.columns;
        m.rows.resize(m.R);m.cols.resize(m.C);
        m.rowOrder=perm(m.R,hash32(t.first^seed));
        // The same column permutation is used by every row with this input width.
        m.colOrder=perm(m.C,hash32(seed^m.C));
        all.push_back(std::move(m));
    }
    require(!all.empty(),"No matrices");
    return all;
}
std::vector<Packet> blocks(const Matrices& all) {
    std::vector<Packet> jobs;
    for(u32 i=0;i<all.size();++i) {
        auto& m=all[i];
        for(u32 j=0;j<m.R;j+=packetRows) jobs.push_back({i,j,std::min(j+packetRows,m.R)});
    }
    return jobs;
}

void prepareNeurons(const Options& o,const Source& src,const Matrices& all,float* sorted) {
    Source grouped=src;
    auto jobs=blocks(all);
    parallel(jobs.size(),[&](size_t i){
        auto& b=jobs[i];auto& m=all[b.matrix];
        for(u32 r=b.first;r<b.last;++r) {
            auto dst=grouped.bf16.data()+m.start+r*m.C;
            auto input=src.bf16.data()+m.start+m.rowOrder[r]*m.C;
            for(u32 j=0;j<m.C;++j) dst[j]=input[m.colOrder[j]];
        }
    });
    prepare(grouped,o.seed,sorted,nullptr,true);
}

void learnPoints(const Options& o,const Source& src,Matrices& all) {
    int n=int(src.bf16.size()/chunk);
    Buffer<float> sorted(src.bf16.size());
    prepareNeurons(o,src,all,sorted.p);
    Buffer<half> cloud(size_t(n)*3);
    if(o.donor.empty() && o.network.empty()) train(o,sorted.p,n,cloud.p);
    else encodeModel(o,sorted.p,n,cloud.p);
    auto p=cloud.read();
    std::ofstream f(o.dir+"/xyz.fp16",std::ios::binary);
    f.write(reinterpret_cast<const char*>(p.data()),p.size()*sizeof(half));
    f.close();require(bool(f),"Cannot save neuron training cloud");
    for(auto& m:all) {
        m.centers.resize(3*m.R);
        u32 count=m.C/chunk;
        for(u32 i=0;i<m.R;++i) for(int j=0;j<3;++j) {
            double sum=0;
            for(u32 c=0;c<count;++c) sum+=float(p[3*(m.start/chunk+i*count+c)+j]);
            m.centers[3*m.rowOrder[i]+j]=__float2half(float(sum/count));
        }
    }
    draw(o,cloud.p,n);
}

// Interleave the ordered FP16 coordinates. Within an importance band, adjacent
// output neurons follow a Morton traversal of the learned point cloud.
uint64_t morton(const half* p) {
    uint64_t key=0;
    for(int j=0;j<3;++j) {
        Word w;
        std::memcpy(&w,p+j,2);
        w=(w&32768)?Word(~w):Word(w^32768);
        for(int k=0;k<16;++k) key|=uint64_t((w>>k)&1)<<(3*k+j);
    }
    return key;
}
void traverse(const Options& o,Matrices& all) {
    std::vector<half> pts;
    for(auto& m:all) pts.insert(pts.end(),m.centers.begin(),m.centers.end());
    Buffer<half> xyzs(pts.size());xyzs.upload(pts.data());
    Buffer<float> curves(pts.size()/3*chunk);
    decode(o,xyzs.p,int(pts.size()/3),curves.p);
    auto values=curves.read();
    size_t off=0;
    for(auto& m:all) {
        std::vector<uint64_t> key(m.R);
        m.drive.resize(m.R);
        for(u32 r=0;r<m.R;++r) {
            key[r]=(uint64_t(int(m.rows[r])+64)<<48)|morton(m.centers.data()+3*r);
            double sq=0;
            for(int j=0;j<chunk;++j) {
                double x=values[off++];
                sq+=x*x;
            }
            require(std::isfinite(sq),"Invalid neuron profile");
            m.drive[r]=4.f/std::max(1.e-10f,float(std::sqrt(sq/chunk)));
        }
        std::stable_sort(m.rowOrder.begin(),m.rowOrder.end(),[&](u32 a,u32 b){return key[a]<key[b];});
    }
}

void expandCenters(Matrix& m) {
    m.centers.resize(3*m.R);
    for(u32 r=0;r<m.R;++r) {
        int k=(m.routes[r/2]>>(4*(r%2)))&15;
        std::copy_n(m.dictionary.data()+k*3,3,m.centers.data()+3*r);
    }
}

// Compress the row points with a learned per-matrix 16-point vocabulary.
// Morton quantiles initialize Lloyd iterations; the nibble routes are the
// only per-row geometric metadata required to repeat the traversal.
void shareCenters(Matrices& all) {
    parallel(all.size(),[&](size_t i){
        auto& m=all[i];
        auto initial=m.rowOrder;
        std::stable_sort(initial.begin(),initial.end(),[&](u32 a,u32 b) {
            return morton(m.centers.data()+3*a)<morton(m.centers.data()+3*b);
        });
        for(int k=0;k<16;++k) {
            auto r=initial[uint64_t(2*k+1)*m.R/32];
            std::copy_n(m.centers.data()+3*r,3,m.dictionary.data()+3*k);
        }
        m.routes.resize((m.R+1)/2);
        for(int it=0;it<12;++it) {
            std::array<double,48> sums{};
            std::array<u32,16> count{};
            std::fill(m.routes.begin(),m.routes.end(),0);
            float center[48];
            for(int k=0;k<48;++k) center[k]=float(m.dictionary[k]);
            for(u32 r=0;r<m.R;++r) {
                float xyzs[3];
                for(int j=0;j<3;++j) xyzs[j]=float(m.centers[r*3+j]);
                int best=0;
                float score=1.e30f;
                for(int k=0;k<16;++k) {
                    float d=0;
                    for(int j=0;j<3;++j){
                        float diff=xyzs[j]-center[3*k+j];d+=diff*diff;
                    }
                    if(d<score) {score=d;best=k;}
                }
                ++count[best];
                for(int j=0;j<3;++j) sums[3*best+j]+=xyzs[j];
                m.routes[r/2]|=Byte(best<<(4*(r%2)));
            }
            for(int k=0;k<16;++k) if(count[k]) for(int j=0;j<3;++j)
                m.dictionary[3*k+j]=__float2half(float(sums[3*k+j]/count[k]));
        }
        expandCenters(m);
    });
}

void pulseScales(Matrices& all) {
    for(auto& m:all) {
        m.relative.resize(m.R);
        for(u32 i=0;i<m.R;++i) {
            float rms=4.f/m.drive[i];
            m.relative[i]=std::log2(std::max(1.e-8f,rms)/.016f)-.5f*(int(m.group)-3);
        }
    }
}

// Signed, leaky integrate-and-fire neurons. One membrane per aligned input
// channel runs along the spatial traversal. Only the previous point has fired
// when selecting a code for the current weight. Resets bound random access.
struct LIF {
    float v=0;
    float activity=.46f;
    int spike=0;
    int readout(const Matrix& m,u32 r,float gain) const {
        if(m.routes.empty()) return spike;
        float response=m.relative[r]+gain*(activity-.46f);
        return (response>.22f)-(response<-.22f);
    }
    void fire(float x,float gain) {
        v=std::clamp(.5f*v+x*gain,-9.f,9.f);
        spike=(v>=3.f)-(v<=-3.f);
        v-=3.f*spike;
        activity+=.1f*(float(std::abs(spike))-activity);
    }
};
int band(const Matrix& m,u32 r,u32 c) {
    return std::clamp(int(m.rows[r])+m.cols[c],-28,24)+28;
}
int keyOf(const Matrix& m,int level,int spike) {
    return (m.group*bands+level)*contexts+1+spike;
}
struct Book {
    double bits=0.;
    u32 matches=0;
    Word prediction=0;
    std::vector<Word> levels,lookup;
    std::vector<Range> freq;
    std::vector<Range> byWord;
};
struct Data {
    Gates gates{};
    std::vector<Word> words,keysByWeight;
    std::vector<Book> books;
    std::vector<Packet> packets;
    explicit Data(size_t n,const Matrices& matrices):words(n),keysByWeight(n),books(keys),packets(blocks(matrices)){}
};
void quantize(Data& d,Matrices& all,const Source& src,float quantum,Source* targets) {
    float steps[bands];
    for(int k=0;k<bands;++k) steps[k]=quantum*std::exp2((28-k)*.25f);
    if(targets) d.words.swap(targets->bf16);
    parallel(d.packets.size(),[&](size_t pi){
        auto& p=d.packets[pi];
        auto& m=all[p.matrix];
        for(u32 j=p.first;j<p.last;++j) {
            u32 r=m.rowOrder[j],offset=m.start+r*m.C;
            if(targets) {
                for(u32 c=0;c<m.C;++c) if(!std::isfinite(value(d.words[offset+c])))
                    throw std::runtime_error("Non-finite hierarchy target");
                continue;
            }
            for(u32 c=0;c<m.C;++c) {
                float x=value(src.bf16[offset+c]),step=steps[band(m,r,c)];
                float q=std::nearbyint(x/step);
                d.words[offset+c]=q==0 ? 0 : bf16(q*step);
            }
        }
    });
    for(auto& m:all) {
        double sq=0;
        for(u32 i=0;i<m.R*m.C;i+=31) {
            double x=value(src.bf16[m.start+i]);sq+=x*x;
        }
        double rms=std::sqrt(sq/((m.R*m.C+30)/31));
        m.group=u32(std::clamp(std::round(2*std::log2(std::max(1.e-10,rms)/.016))+3.,0.,double(groups-1)));
    }
}

// Maximum-likelihood spike readout. The mode is the top-1 prediction for
// each (scale, precision, spike) tuple. Its index never enters the exception
// alphabet. Hits need just their entropy-coded location in the flag stream.
void fitBooks(Data& d,const Matrices& all,bool predict,bool history=true) {
    std::vector<u32> hist(size_t(keys)*65536);
    parallel(d.packets.size(),[&](size_t pi){
        auto& p=d.packets[pi];
        auto& m=all[p.matrix];
        std::vector<LIF> state(m.C);
        for(u32 j=p.first;j<p.last;++j) {
            u32 r=m.rowOrder[j],off=m.start+r*m.C;
            for(u32 c=0;c<m.C;++c) {
                int q=band(m,r,c);
                float gain=choices[d.gates[m.group*bands+q]];
                d.keysByWeight[off+c]=Word(keyOf(m,q,state[c].readout(m,r,gain)));
                if(predict && history) state[c].fire(value(d.words[off+c]),m.drive[r]);
            }
        }
    });
    for(auto& m:all) for(u32 i=m.start;i<m.start+m.R*m.C;++i)
        ++hist[(size_t(d.keysByWeight[i])<<16)+d.words[i]];
    parallel(keys,[&](size_t k){
        auto counts=hist.data()+k*65536;
        auto& b=d.books[k];
        uint64_t total=0;
        u32 best=0,used=0;
        for(u32 v=0;v<65536;++v) if(counts[v]) {
            total+=counts[v];++used;
            if(counts[v]>counts[best]) best=v;
        }
        if(!total) return;
        b.byWord.resize(65536);
        if(predict) {
            b.prediction=Word(best);
            u32 hits=counts[best];
            b.matches=hits==total?scale:std::clamp(u32((uint64_t(hits)*scale+total/2)/total),1u,scale-1);
            b.bits=hits*std::log2(double(scale)/b.matches);
            if(hits<total) b.bits+=(total-hits)*std::log2(double(scale)/(scale-b.matches));
            total-=hits;--used;counts[best]=0;
        }
        uint64_t cum=0;
        u32 start=0;
        for(u32 v=0;v<65536;++v) if(counts[v]) {
            cum+=counts[v];b.levels.push_back(Word(v));
            u32 end=u32(std::clamp<uint64_t>((cum*scale+total/2)/total,start+1,scale-used+b.levels.size()));
            b.byWord[v]={start,end-start};
            b.bits+=32.+counts[v]*std::log2(double(scale)/(end-start));
            b.freq.push_back(b.byWord[v]);
            start=end;
        }
        require(!total || start==scale,"Invalid exception CDF");
    });
}
// Select the spike-history gain by the estimated codelength of the complete
// flag + conditional miss distribution, including all occupied alphabet entries.
// The decoder needs only one byte per (scale class, precision band).
void fitGates(Data& d,const Matrices& all) {
    Gates best{};
    std::array<double,groups*bands> cost{};
    for(Byte g=0;g<std::size(choices);++g) {
        d.books.clear();d.books.resize(keys);
        d.gates.fill(g);
        fitBooks(d,all,true,g!=0);
        for(size_t i=0;i<best.size();++i) {
            double bits=0;
            for(int j=0;j<contexts;++j) bits+=d.books[i*contexts+j].bits;
            if(!g || bits<cost[i]) {best[i]=g;cost[i]=bits;}
        }
    }
    d.gates=best;
    d.books.clear();d.books.resize(keys);
    fitBooks(d,all,true);
}
void encode(Data& d,const Matrices& all,bool predict) {
    parallel(d.packets.size(),[&](size_t pi){
        auto& p=d.packets[pi];
        auto& m=all[p.matrix];
        Encoder flags,miss;
        u32 hits=0,hash=2166136261u;
        for(u32 j=p.last;j-->p.first;) {
            u32 off=m.start+m.rowOrder[j]*m.C;
            for(u32 col=m.C;col-->0;) {
                u32 pos=off+m.colOrder[col];
                Word v=d.words[pos];
                auto& b=d.books[d.keysByWeight[pos]];
                if(predict) {
                    bool hit=v==b.prediction;
                    flags.emit(hit ? Range{0,b.matches} : Range{b.matches,scale-b.matches});
                    if(hit){++hits;continue;}
                }
                miss.emit(b.byWord[v]);
            }
        }
        // Hash in decode order also verifies routing and the reconstructed results.
        for(u32 j=p.first;j<p.last;++j) {
            u32 off=m.start+m.rowOrder[j]*m.C;
            for(u32 col=0;col<m.C;++col)
                hash=(hash^d.words[off+m.colOrder[col]])*16777619u;
        }
        p.hash=hash;p.hits=hits;
        if(predict) flags.finish();
        miss.finish();
        p.flags=std::move(flags.bytes);
        p.exceptions=std::move(miss.bytes);
    });
}
void writeBytes(std::ostream& f,const Bytes& v) {
    put(f,u32(v.size()));put(f,checksum(v.data(),v.size()));
    if(!v.empty()) f.write(reinterpret_cast<const char*>(v.data()),v.size());
}
void readBytes(std::istream& f,Bytes& data,u32 limit) {
    u32 length=get<u32>(f),hash=get<u32>(f);
    require((!limit && !length) || (length>=4 && length<=limit),"Invalid packet size");
    data.resize(length);
    if(length) f.read(reinterpret_cast<char*>(data.data()),length);
    require(f && checksum(data.data(),length)==hash,"Corrupt neuron packet");
}
void save(const Options& o,const Matrices& all,const Data& d,bool predict,bool history=true) {
    bool pulse=!all.front().routes.empty();
    std::string name=pulse?(history?"pulse":"static"):(predict?"neuron":"direct"),path=o.dir+"/"+name+".nrn";
    std::ofstream f(path,std::ios::binary);
    put(f,magic);put(f,pulse?(history?4u:3u):u32(predict));put(f,u32(all.size()));put(f,o.seed);
    if(pulse && history) put(f,d.gates);
    for(auto& m:all) {
        put(f,m.R);put(f,m.C);put(f,m.group);
        f.write(reinterpret_cast<const char*>(m.rows.data()),m.R);
        f.write(reinterpret_cast<const char*>(m.cols.data()),m.C);
        if(pulse) {
            put(f,m.dictionary);
            f.write(reinterpret_cast<const char*>(m.routes.data()),m.routes.size());
        } else if(predict) f.write(reinterpret_cast<const char*>(m.centers.data()),m.R*6);
    }
    for(auto& b:d.books) {
        put(f,b.matches);put(f,b.prediction);put(f,u32(b.freq.size()));
        for(size_t k=0;k<b.freq.size();++k) {
            put(f,b.levels[k]);put(f,Word(b.freq[k].freq-1));
        }
    }
    std::ofstream stats(o.dir+"/"+name+"-packets.csv");
    stats<<"matrix,first_row,weights,hits,flags,exceptions\n";
    uint64_t flags=0,miss=0,hits=0,n=0;
    for(auto& p:d.packets) {
        u32 count=(p.last-p.first)*all[p.matrix].C;
        put(f,p.hash);put(f,p.hits);writeBytes(f,p.flags);writeBytes(f,p.exceptions);
        flags+=p.flags.size();miss+=p.exceptions.size();hits+=p.hits;n+=count;
        stats<<p.matrix<<','<<p.first<<','<<count<<','<<p.hits<<','<<p.flags.size()<<','<<p.exceptions.size()<<'\n';
    }
    f.close();require(bool(f),"Could not save "+path);
    std::cout<<name<<" bytes "<<std::filesystem::file_size(path)<<" | hits "<<hits<<"/"<<n
             <<" | flag bytes "<<flags<<" | exception bytes "<<miss<<std::endl;
}

void load(const Options& o,Matrices& all,std::vector<Book>& books,std::vector<Packet>& packets,bool predict,u32 seed,Gates& gates) {
    std::ifstream f(o.dir+"/"+o.mode+".nrn",std::ios::binary);
    bool pulse=o.mode=="pulse" || o.mode=="static";
    u32 kind=pulse?(o.mode=="pulse"?4u:3u):u32(predict);
    require(get<u32>(f)==magic && get<u32>(f)==kind && get<u32>(f)==all.size() && get<u32>(f)==seed,
            "Neuron stream header mismatch");
    if(kind==4) {
        gates=get<Gates>(f);
        for(auto k:gates) require(k<std::size(choices),"Invalid spike history gain");
    }
    for(auto& m:all) {
        require(get<u32>(f)==m.R && get<u32>(f)==m.C,"Matrix dimensions changed");
        m.group=get<u32>(f);require(m.group<groups,"Bad matrix class");
        f.read(reinterpret_cast<char*>(m.rows.data()),m.R);
        f.read(reinterpret_cast<char*>(m.cols.data()),m.C);
        if(pulse) {
            m.dictionary=get<std::array<half,48>>(f);
            m.routes.resize((m.R+1)/2);
            f.read(reinterpret_cast<char*>(m.routes.data()),m.routes.size());
            expandCenters(m);
        } else if(predict) {
            m.centers.resize(3*m.R);
            f.read(reinterpret_cast<char*>(m.centers.data()),m.R*6);
        }
        require(bool(f),"Missing neuron metadata");
    }
    for(auto& b:books) {
        b.matches=get<u32>(f);b.prediction=get<Word>(f);
        u32 n=get<u32>(f);
        require(b.matches<=scale && (predict || !b.matches) && n<=scale &&
                std::isfinite(value(b.prediction)),"Invalid predictor");
        if(!n) {require(!b.matches || b.matches==scale,"Missing exception model");continue;}
        require(b.matches<scale,"Unexpected exception data");
        b.lookup.resize(scale);
        u32 start=0;
        for(u32 i=0;i<n;++i) {
            Word v=get<Word>(f);
            u32 freq=get<Word>(f)+1;
            require(start+freq<=scale && (!i || v>b.levels.back()) && std::isfinite(value(v)) &&
                    (!predict || v!=b.prediction),"Invalid exception alphabet");
            std::fill_n(b.lookup.data()+start,freq,Word(i));
            b.levels.push_back(v);b.freq.push_back({start,freq});
            start+=freq;
        }
        require(start==scale,"Truncated exception distribution");
    }
    for(auto& p:packets) {
        u32 n=(p.last-p.first)*all[p.matrix].C;
        p.hash=get<u32>(f);p.hits=get<u32>(f);
        require(p.hits<=n && (predict || !p.hits),"Invalid hit count");
        readBytes(f,p.flags,predict?2*n+4:0);
        readBytes(f,p.exceptions,2*(n-p.hits)+4);
    }
    require(f.peek()==EOF,"Trailing neuron data");
}
void restore(Source& src,const Matrices& all,const std::vector<Book>& books,
             const std::vector<Packet>& packets,bool predict,bool history,const Gates& gates) {
    parallel(packets.size(),[&](size_t pi){
        auto& p=packets[pi];
        auto& m=all[p.matrix];
        Decoder miss(p.exceptions);
        Bytes empty{0,0,128,0};
        Decoder flags(predict?p.flags:empty);
        std::vector<LIF> state(m.C);
        u32 hash=2166136261u,hits=0;
        for(u32 j=p.first;j<p.last;++j) {
            u32 r=m.rowOrder[j],off=m.start+r*m.C;
            for(u32 col=0;col<m.C;++col) {
                u32 c=m.colOrder[col];
                int q=band(m,r,c);
                float gain=choices[gates[m.group*bands+q]];
                auto& b=books[keyOf(m,q,state[c].readout(m,r,gain))];
                Word v=b.prediction;
                bool hit=predict && flags.slot()<b.matches;
                if(predict) flags.take(hit?Range{0,b.matches}:Range{b.matches,scale-b.matches});
                if(!hit) {
                    if(b.lookup.empty()) throw std::runtime_error("Unavailable exception model");
                    Word k=b.lookup[miss.slot()];
                    v=b.levels[k];miss.take(b.freq[k]);
                } else ++hits;
                src.bf16[off+c]=v;
                hash=(hash^v)*16777619u;
                if(predict && history) state[c].fire(value(v),m.drive[r]);
            }
        }
        flags.verify();miss.verify();
        require(hits==p.hits && hash==p.hash,"Decoded neuron checksum mismatch");
    });
}
#include "bitwise.inl"
} // namespace

#include "parent.inl"

namespace {
// Recreate the channel features from the decoded base, including its
// quantization error. Sample both axes so that neither factor is transmitted.
std::vector<u32> channelKeys(const Options& o,const Source& src,const Tensor& t,std::vector<half>* positions=nullptr,
                             const Source* target=nullptr,float alpha=0) {
    const u32 cols=t.columns,rows=t.count/cols;
    require(rows>=128 && rows<=16384 && cols>=128 && cols<=16384 &&
            rows%32==0 && cols%32==0,"Invalid spike feature shape");
    const auto r=perm(rows,hash32(t.first^0x873601u)),c=perm(cols,hash32(t.first^0xdb0fu));
    Source samples;
    u32 n=(rows+cols)*chunk;
    samples.tensors.push_back({"channels",0,n,false,chunk});
    samples.bf16.resize(n);
    auto matrix=src.bf16.data()+t.first;
    // Sampling commutes with interpolation. Avoid building nine full
    // checkpoints while keeping the same channel identity at every step.
    auto at=[&](u32 index) {
        Word a=matrix[index];
        if(!target || alpha==0) return a;
        Word b=target->bf16[t.first+index];
        if(alpha==1) return b;
        float x=value(a),y=value(b);
        return bf16(alpha<.5f ? x+alpha*(y-x) : y-(1.f-alpha)*(y-x));
    };
    for(u32 i=0;i<rows;++i) for(u32 j=0;j<chunk;++j)
        samples.bf16[i*chunk+j]=at(i*cols+c[j]);
    for(u32 i=0;i<cols;++i) for(u32 j=0;j<chunk;++j)
        samples.bf16[(rows+i)*chunk+j]=at(r[j]*cols+i);
    return spikeKeys(o,samples,positions);
}

void readout(const u32* keys,const float* synapses,float* factor,u32 channels,u32 rank,bool transpose) {
    const u32 bankSize=channels/32; // half as many readout vectors as channels
    for(u32 i=0;i<channels;++i) {
        std::array<float,512> sum{};
        for(u32 bank=0;bank<16;++bank) {
            u32 key=keys[i*16+bank],address=bank*bankSize+(key>>1)%bankSize;
            float sign=(key&1u)?1.f:-1.f;
            for(u32 j=0;j<rank;++j) sum[j]+=sign*synapses[address*rank+j];
        }
        for(u32 j=0;j<rank;++j)
            factor[transpose?j*channels+i:i*rank+j]=sum[j]*.25f;
    }
}
} // namespace

static bool adapted(const Tensor& t) {
    return t.columns && (t.name.find(".mlp.down_proj.weight")!=std::string::npos ||
           t.name.find(".self_attn.o_proj.weight")!=std::string::npos ||
           t.name.find(".self_attn.v_proj.weight")!=std::string::npos);
}

void traceChannels(const Options& o,const Source& a,const Source& b) {
    std::ofstream out(o.dir+"/trace.fp16",std::ios::binary);
    for (int i=0;i<=8;++i) {
        size_t n=0;
        for (auto& t:a.tensors) if (adapted(t)) {
            std::vector<half> points;
            channelKeys(o,a,t,&points,&b,i/8.f);
            out.write(reinterpret_cast<const char*>(points.data()),points.size()*sizeof(half));
            n+=points.size()/3;
        }
        require(out && n,"Cannot write channel trace");
        std::cout<<"Sample "<<i<<"/8 | "<<n<<" channels"<<std::endl;
    }
    out.close();
    require(bool(out),"Cannot finish channel trace");
}

void exportSpikes(const Options& o,const Source& src) {
    std::ofstream f(o.dir+"/spikes.bin",std::ios::binary);
    // The readout samples the two channel axes independently of the rate cloud.
    // Store positions in the same record order as the keys, rows before columns.
    std::ofstream cloud(o.dir+"/channels.fp16",std::ios::binary);
    for(auto& t:src.tensors) if(adapted(t)) {
        std::vector<half> positions;
        auto codes=channelKeys(o,src,t,&positions);
        cloud.write(reinterpret_cast<const char*>(positions.data()),positions.size()*sizeof(half));
        put(f,t.first);put(f,u32(codes.size()));put(f,checksum(codes.data(),codes.size()*4));
        f.write(reinterpret_cast<const char*>(codes.data()),codes.size()*4);
    }
    cloud.close();f.close();
    require(bool(f) && bool(cloud),"Cannot export training features");
}

// Apply the optional low-rank update after decoding and verifying all XOR
// packets. No original weights, optimizer state or teacher are needed.
void foldAdapter(const Options& o,Source& src) {
    std::ifstream file(o.dir+"/adapter.bin",std::ios::binary);
    Bytes body;
    readBytes(file,body,128u<<20);
    require(file.peek()==EOF,"Trailing adapter bytes");
    std::istringstream f(std::string(body.begin(),body.end()),std::ios::binary);
    u32 version=get<u32>(f);
    bool generated=version==0x3153524c; // LRS1
    require(generated || version==0x3141524c,"Bad adapter version"); // LRA1
    u32 count=get<u32>(f);
    require(count && count<=src.tensors.size(),"Invalid adapter count");
    auto next=src.tensors.begin();
    for(u32 i=0;i<count;++i) {
        u32 offset=get<u32>(f),rank=get<u32>(f);
        while(next!=src.tensors.end() && next->first<offset) ++next;
        require(next!=src.tensors.end() && next->first==offset && next->columns &&
                rank && rank<=512,"Invalid adapter matrix or rank");
        u32 cols=next->columns,rows=next->count/cols;
        size_t length=size_t(rank)*(size_t(rows)+cols);
        size_t stored=generated?length/2:length;
        require(stored<=body.size()/sizeof(Word),"Oversized adapter");
        u32 expected=generated?get<u32>(f):0;
        std::vector<float> factors(stored);
        for(auto& x:factors) {
            x=value(get<Word>(f));
            if(!std::isfinite(x)) throw std::runtime_error("Non-finite adapter");
        }
        if(generated) {
            auto codes=channelKeys(o,src,*next);
            require(checksum(codes.data(),codes.size()*4)==expected,"Spike features differ from training");
            std::vector<float> output(length);
            readout(codes.data(),factors.data(),output.data(),rows,rank,false);
            readout(codes.data()+rows*16,factors.data()+size_t(rows/2)*rank,
                    output.data()+size_t(rows)*rank,cols,rank,true);
            factors.swap(output);
        }
        ++next;
        // Factors are row-major [out,rank] followed by [rank,in].
        const float* right=factors.data()+size_t(rows)*rank;
        parallel(rows,[&](size_t r) {
            auto row=src.bf16.data()+offset+r*cols;
            std::vector<float> delta(cols);
            for(u32 k=0;k<rank;++k) {
                auto coeff=factors[r*rank+k];
                for(u32 c=0;c<cols;++c) delta[c]+=coeff*right[size_t(k)*cols+c];
            }
            for(u32 c=0;c<cols;++c) {
                row[c]=bf16(value(row[c])+delta[c]);
                if(!std::isfinite(value(row[c]))) throw std::runtime_error("Adapter overflow");
            }
        });
    }
    require(f.peek()==EOF,"Bad adapter length");
}

// The learned 128-rank representation has no dependence on the donor's
// hidden width or number of layers. Only the shared network is transferred.
void trainDonor(const Options& o,const Source& donor) {
    Buffer<float> sorted(donor.bf16.size());
    prepareNeurons(o,donor,shapes(donor,o.seed),sorted.p);
    std::cout<<"Training shared spiking network on "<<donor.bf16.size()<<" donor weights"<<std::endl;
    train(o,sorted.p,int(donor.bf16.size()/chunk),nullptr);
    std::cout<<"Freezing donor network for recipient point inference"<<std::endl;
}

void fitNeuron(const Options& o,const Source& src,Source* targets) {
    auto all=shapes(src,o.seed);
    std::ifstream plan(o.dir+"/plan.bin",std::ios::binary);
    if(plan) {
        for(auto& m:all) {
            plan.read(reinterpret_cast<char*>(m.rows.data()),m.R);
            plan.read(reinterpret_cast<char*>(m.cols.data()),m.C);
        }
        require(plan && plan.peek()==EOF,"Wrong neuron plan dimensions");
    } else std::cout<<"No calibration file, using equal precision"<<std::endl;
    learnPoints(o,src,all);
    Data d(src.bf16.size(),all);
    quantize(d,all,src,o.quantum,targets);
    if(o.controls) {
        fitBooks(d,all,false);
        encode(d,all,false);
        save(o,all,d,false);
        d.books.clear();d.books.resize(keys);
    }
    if(o.command=="hierarchy" || o.command=="rate") {
        shareCenters(all);
        traverse(o,all);
        pulseScales(all);
        if(o.command=="rate") fitRate(o,src,all,d);
        else fitBits(o,src,all,d);
        return;
    }
    traverse(o,all);
    fitBooks(d,all,true);
    encode(d,all,true);
    save(o,all,d,true);
    d.books.clear();d.books.resize(keys);
    for(auto& m:all) m.rowOrder=perm(m.R,hash32(m.start^o.seed));
    shareCenters(all);
    traverse(o,all);
    pulseScales(all);
    if(o.controls) {
        fitBooks(d,all,true,false);
        encode(d,all,true);
        save(o,all,d,true,false);
        d.books.clear();d.books.resize(keys);
    }
    fitGates(d,all);
    encode(d,all,true);
    save(o,all,d,true);
    // Viewer only. Return the hit counts to the seed-shuffled chunk order
    // used by the spiking training cloud, independently of packet ordering.
    Bytes hits(src.bf16.size()/chunk,255);
    parallel(all.size(),[&](size_t i){
        auto& m=all[i];
        auto p=perm(m.R,hash32(m.start^o.seed));
        for(u32 j=0;j<m.R;++j) {
            u32 off=m.start+p[j]*m.C;
            for(u32 q=0;q<m.C;q+=chunk) {
                int count=0;
                for(u32 col=q;col<q+chunk;++col) {
                    u32 pos=off+m.colOrder[col];
                    count+=d.books[d.keysByWeight[pos]].prediction==d.words[pos];
                }
                hits[(m.start+j*m.C+q)/chunk]=Byte(count);
            }
        }
    });
    std::ofstream h(o.dir+"/pulse.hits",std::ios::binary);
    h.write(reinterpret_cast<const char*>(hits.data()),hits.size());h.close();
    require(bool(h),"Cannot write hit map");
}
void readNeuron(const Options& o,Source& src,u32 seed) {
    auto all=shapes(src,seed);
    auto packets=blocks(all);
    if(o.mode=="bits" || o.mode=="local" || o.mode=="rate" || o.mode=="tuned") {
        readBits(o,src,all,packets,seed);
        return;
    }
    std::vector<Book> books(keys);
    bool predict=o.mode!="direct";
    Gates gates{};
    load(o,all,books,packets,predict,seed,gates);
    if(predict) traverse(o,all);
    if(o.mode=="pulse" || o.mode=="static") pulseScales(all);
    restore(src,all,books,packets,predict,o.mode!="static",gates);
}
} // namespace sr
