// Included inside neuron.cpp to reuse the packet, spiking and rANS primitives.
// A tree describes an alphabet, not a sequence. The only per-weight payload
// is the entropy-coded XOR between each predicted bit and the true bit.
constexpr u32 bitMagic=0x31544942; // BIT1
constexpr u32 none=UINT32_MAX;
struct Dependencies {
    std::vector<u32> previous;
    std::vector<std::vector<size_t>> waves;
    Dependencies(const Source& src,const Matrices& all,const std::vector<Packet>& packets,bool cross)
        :previous(all.size(),none) {
        std::vector<std::string> names;
        std::unordered_map<std::string,u32> index;
        for(auto& t:src.tensors) if(!t.vector) {
            index.emplace(t.name,u32(names.size()));
            names.push_back(t.name);
        }
        const std::string prefix="model.layers.";
        if(cross) for(size_t i=0;i<names.size();++i) {
            const auto& name=names[i];
            if(name.find(prefix)!=0) continue;
            auto end=name.find('.',prefix.size());
            if(end==std::string::npos) continue;
            u32 layer=0;
            auto result=std::from_chars(name.data()+prefix.size(),name.data()+end,layer);
            if(result.ec!=std::errc{} || result.ptr!=name.data()+end || !layer) continue;
            auto it=index.find(prefix+std::to_string(layer-1)+name.substr(end));
            if(it==index.end()) continue;
            auto& p=all[it->second];
            if(p.R==all[i].R && p.C==all[i].C) previous[i]=it->second;
        }
        // Depth always decreases when following a link. Barriers between
        // waves keep the decoder causal even for lexicographic file order.
        for(size_t i=0;i<packets.size();++i) {
            size_t depth=0;
            for(u32 j=previous[packets[i].matrix];j!=none;j=previous[j]) ++depth;
            if(waves.size()<=depth) waves.resize(depth+1);
            waves[depth].push_back(i);
        }
    }
};
int priorSpike(const Matrices& all,u32 prev,const std::vector<Word>& decoded,u32 r,u32 c) {
    if(prev==none) return 0;
    auto& p=all[prev];
    return std::abs(value(decoded[p.start+r*p.C+c]))*p.drive[r]>=3.f;
}

struct Decision {
    u32 child[2]{},parent=none;
    Word left[2]{}; // P(bit=0) given prior-layer spike off / on
    Byte shift=0;
    bool split() const {return left[0]!=left[1];}
    u32 zeroProbability(int prior,Word sign) const {
        return (shift==15 && sign)?sign:left[prior];
    }
    Range correction(int prior,int bit,Word sign=0) const {
        u32 prob=zeroProbability(prior,sign),prediction=prob<scale/2;
        u32 hit=prediction ? scale-prob : prob;
        return (bit^prediction) ? Range{hit,scale-hit} : Range{0,hit};
    }
};
struct BitTree {
    std::vector<Word> alphabet;
    std::vector<Decision> nodes;
    std::vector<u32> parentOf; // encoder only
    u32 root=none;
    u32 build(size_t first,size_t end,u32 parent) {
        if(first+1==end) {
            Word v=alphabet[first];
            if(!parentOf.empty()) parentOf[v]=parent;
            return scale+v;
        }
        // Highest differing bit of this prefix. All higher bits are
        // deterministic and consume no rANS state.
        u32 diff=alphabet[first]^alphabet[end-1];
        int shift=15;
        while(!(diff>>shift)) --shift;
        size_t mid=first;
        while(!(alphabet[mid]&(1<<shift))) ++mid;
        u32 n=u32(nodes.size());
        nodes.emplace_back();
        nodes[n].parent=parent;
        nodes[n].shift=Byte(shift);
        nodes[n].child[0]=build(first,mid,n);
        nodes[n].child[1]=build(mid,end,n);
        return n;
    }
    void init(bool encoding) {
        if(alphabet.empty()) return;
        if(encoding) parentOf.resize(scale,none);
        nodes.reserve(alphabet.size()-1);
        root=build(0,alphabet.size(),none);
    }
    void encodeBitPath(Encoder& stream,Word v,int prior,Word sign=0) const {
        for(u32 i=parentOf[v];i!=none;i=nodes[i].parent) {
            auto& node=nodes[i];
            stream.emit(node.correction(prior,(v>>node.shift)&1,sign));
        }
    }
    Word decodeBitPath(Decoder& stream,int prior,u32& errors,Word sign=0) const {
        u32 n=root;
        if(n==none) throw std::runtime_error("Missing bit predictor");
        while(n<scale) {
            auto& node=nodes[n];
            u32 prob=node.zeroProbability(prior,sign),prediction=prob<scale/2;
            u32 hit=prediction ? scale-prob : prob;
            u32 wrong=stream.slot()>=hit;
            stream.take(wrong ? Range{hit,scale-hit} : Range{0,hit});
            errors+=wrong;
            n=node.child[prediction^wrong];
        }
        return Word(n-scale);
    }
};
using Trees=std::vector<BitTree>;
using PairCount=std::array<u32,2>;
struct BitStats {
    uint64_t decisions=0,wrong=0,conditioned=0,splits=0;
    double bits=0;
};
using Stages=std::array<BitStats,4>;
Word probability(uint64_t a,uint64_t b) {
    if(!a && !b) return scale/2;
    return Word(std::clamp<uint64_t>((a*scale+(a+b)/2)/(a+b),1,scale-1));
}
double bitCost(uint64_t a,uint64_t b,Word p) {
    return a*std::log2(double(scale)/p)+b*std::log2(double(scale)/(scale-p));
}
PairCount trainNode(BitTree& tree,u32 n,const PairCount* hist,bool cross,Stages& stages) {
    if(n>=scale) return hist[n-scale];
    auto& node=tree.nodes[n];
    auto a=trainNode(tree,node.child[0],hist,cross,stages);
    auto b=trainNode(tree,node.child[1],hist,cross,stages);
    auto& s=stages[node.shift==15 ? 0 : node.shift>=7 ? 1 : node.shift>=4 ? 2 : 3];
    Word both=probability(a[0]+a[1],b[0]+b[1]);
    auto p0=probability(a[0],b[0]),p1=probability(a[1],b[1]);
    double pooled=bitCost(a[0]+a[1],b[0]+b[1],both);
    double separate=bitCost(a[0],b[0],p0)+bitCost(a[1],b[1],p1);
    // The extra entry is a 16-bit node id and one alternate probability.
    // Charge the actual cost before choosing a cross-layer split.
    bool use=cross && separate+32.<pooled;
    node.left[0]=use?p0:both;
    node.left[1]=use?p1:both;
    s.bits+=use?separate:pooled;
    s.splits+=use;
    for(int i=0;i<2;++i) {
        s.decisions+=a[i]+b[i];
        s.wrong+=node.left[i]>=scale/2?b[i]:a[i];
        if(use) s.conditioned+=a[i]+b[i];
    }
    return {a[0]+b[0],a[1]+b[1]};
}

void writeTrees(std::ostream& f,const Trees& trees,bool cross) {
    for(auto& t:trees) {
        put(f,u32(t.alphabet.size()));
        for(Word v:t.alphabet) put(f,v);
        u32 count=0;
        for(auto& n:t.nodes) {put(f,n.left[0]);count+=n.split();}
        if(cross) {
            put(f,Word(count));
            for(u32 i=0;i<t.nodes.size();++i) if(t.nodes[i].split()) {
                put(f,Word(i));put(f,t.nodes[i].left[1]);
            }
        }
    }
}
void readTrees(std::istream& f,Trees& trees,bool cross) {
    for(auto& t:trees) {
        u32 count=get<u32>(f);
        require(count<=scale,"Bit alphabet too large");
        for(u32 i=0;i<count;++i) {
            Word v=get<Word>(f);
            require(std::isfinite(value(v)) && (!i || v>t.alphabet.back()),"Invalid bit alphabet");
            t.alphabet.push_back(v);
        }
        t.init(false);
        for(auto& n:t.nodes) {
            n.left[0]=n.left[1]=get<Word>(f);
            require(n.left[0]!=0,"Bad bit probability");
        }
        if(cross) {
            u32 active=get<Word>(f);
            for(u32 i=0;i<active;++i) {
                Word id=get<Word>(f),alt=get<Word>(f);
                require(id<t.nodes.size() && alt && !t.nodes[id].split() && alt!=t.nodes[id].left[0],
                        "Invalid layer predictor");
                t.nodes[id].left[1]=alt;
            }
        }
    }
}

#include "rate.inl"

void saveBits(const Options& o,const Matrices& all,const Data& d,const Trees& trees,bool cross,
              const std::vector<Stages>& stats,const RateModel* model=nullptr) {
    std::string name=model?(model->linked?"rate":"tuned"):(cross?"bits":"local");
    auto path=o.dir+"/"+name+".nrn";
    std::ofstream f(path,std::ios::binary);
    std::ostringstream meta(std::ios::binary);
    writeBitMetadata(meta,o,all,d,trees,cross,model);
    std::string header=meta.str();
    writeBytes(f,Bytes(header.begin(),header.end()));
    uint64_t payload=0,weights=0;
    for(auto& p:d.packets) {
        put(f,p.hash);writeBytes(f,p.exceptions);
        payload+=p.exceptions.size();weights+=(p.last-p.first)*all[p.matrix].C;
    }
    f.close();require(bool(f),"Cannot save "+path);
    std::ofstream report(o.dir+"/"+name+"-stages.csv");
    report<<"stage,positions,decisions,wrong,conditioned,splits,estimated_bits\n";
    report.precision(15);
    const char* labels[]={"sign","exponent","high_mantissa","low_mantissa"};
    int widths[]={1,8,3,4};
    uint64_t wrong=0,decisions=0,conditioned=0;
    for(int i=0;i<4;++i) {
        BitStats sum;
        for(auto& st:stats) {
            sum.decisions+=st[i].decisions;sum.wrong+=st[i].wrong;
            sum.conditioned+=st[i].conditioned;sum.splits+=st[i].splits;sum.bits+=st[i].bits;
        }
        report<<labels[i]<<','<<weights*widths[i]<<','<<sum.decisions<<','<<sum.wrong<<','
              <<sum.conditioned<<','<<sum.splits<<','<<sum.bits<<'\n';
        wrong+=sum.wrong;decisions+=sum.decisions;conditioned+=sum.conditioned;
    }
    std::cout<<name<<" bytes "<<std::filesystem::file_size(path)<<" | XOR stream "<<payload
             <<" | errors "<<wrong<<"/"<<decisions<<" branching bits | cross "<<conditioned<<std::endl;
}
void fitBits(const Options& o,const Source& src,const Matrices& all,Data& d) {
    fitGates(d,all);
    d.books.clear();
    for(auto& p:d.packets) {p.flags={};p.exceptions={};}
    Dependencies dep(src,all,d.packets,true);
    for(int pass=o.controls?0:1;pass<=1;++pass) {
        bool cross=pass==1;
        Trees trees(keys);
        std::vector<Stages> stats(keys);
        rateTrees(d,all,dep,trees,stats,cross);
        packRate(o,d,all,dep,trees,cross,nullptr);
        saveBits(o,all,d,trees,cross,stats);
    }
}

void fitRate(const Options& o,const Source& src,const Matrices& all,Data& d) {
    fitGates(d,all);
    d.books.clear();
    for(auto& p:d.packets) {p.flags={};p.exceptions={};}
    Dependencies dep(src,all,d.packets,true);
    std::ofstream log(o.dir+"/learning.csv");
    log<<"iteration,leak,threshold,decay,cut,center,bytes,best_bytes\n";
    // Discrete coordinate descent on the actual rANS output. Search the
    // discontinuous spike dynamics without a straight-through gradient.
    // All other archive members have fixed lengths during this search.
    Dynamics best;
    uint64_t bestBytes=UINT64_MAX;
    int iteration=0;
    auto evaluate=[&](Dynamics dyn) {
        RateModel model;
        model.dyn=dyn;
        rateKeys(d,all,model);
        Trees trees(keys);
        std::vector<Stages> stats(keys);
        rateTrees(d,all,dep,trees,stats,true);
        uint64_t bytes=packRate(o,d,all,dep,trees,true,&model);
        if(!iteration && o.controls) saveBits(o,all,d,trees,true,stats);
        if(bytes<bestBytes) {bestBytes=bytes;best=dyn;}
        log<<iteration<<','<<dyn.leak<<','<<dyn.threshold<<','<<dyn.decay<<','<<dyn.cut<<','
           <<dyn.center<<','<<bytes<<','<<bestBytes<<std::endl;
        std::cout<<"Rate step "<<iteration++<<" measured "<<bytes<<" bytes | best "<<bestBytes<<std::endl;
    };
    evaluate(best);
    auto search=[&](float Dynamics::*param,float a,float b){
        auto trial=best;
        trial.*param=a;evaluate(trial);
        trial.*param=b;evaluate(trial);
    };
    search(&Dynamics::decay,.035f,.22f);
    search(&Dynamics::leak,.1f,.8f);
    search(&Dynamics::cut,.14f,.34f);
    search(&Dynamics::threshold,2.4f,3.8f);
    search(&Dynamics::center,.36f,.56f);
    RateModel model;
    model.dyn=best;
    rateKeys(d,all,model);
    Trees trees(keys);
    std::vector<Stages> stats(keys);
    rateTrees(d,all,dep,trees,stats,true);
    if(o.controls) {
        require(packRate(o,d,all,dep,trees,true,&model)==bestBytes,"Unstable byte loss");
        saveBits(o,all,d,trees,true,stats,&model);
    }
    fitLinks(o,all,dep,d,trees,stats,model);
    auto bytes=packRate(o,d,all,dep,trees,true,&model);
    saveBits(o,all,d,trees,true,stats,&model);
    require(bytes==std::filesystem::file_size(o.dir+"/rate.nrn"),"Incorrect measured rate");
}

void readBits(const Options& o,Source& src,Matrices& all,std::vector<Packet>& packets,u32 seed) {
    bool optimized=o.mode=="rate" || o.mode=="tuned";
    bool cross=o.mode=="bits" || optimized;
    RateModel model;
    model.linked=o.mode=="rate";
    std::ifstream file(o.dir+"/"+o.mode+".nrn",std::ios::binary);
    Bytes header;
    readBytes(file,header,64u<<20);
    std::istringstream f(std::string(header.begin(),header.end()),std::ios::binary);
    require(get<u32>(f)==bitMagic && get<u32>(f)==(optimized?(model.linked?3u:2u):u32(cross)) &&
            get<u32>(f)==all.size() && get<u32>(f)==seed,"Bit stream header mismatch");
    auto gates=get<Gates>(f);
    for(auto g:gates) require(g<std::size(choices),"Invalid spike gain");
    for(auto& m:all) {
        require(get<u32>(f)==m.R && get<u32>(f)==m.C,"Bit dimensions changed");
        m.group=get<u32>(f);require(m.group<groups,"Bad bit scale");
        f.read(reinterpret_cast<char*>(m.rows.data()),m.R);
        f.read(reinterpret_cast<char*>(m.cols.data()),m.C);
        m.dictionary=get<std::array<half,48>>(f);
        m.routes.resize((m.R+1)/2);
        f.read(reinterpret_cast<char*>(m.routes.data()),m.routes.size());
        require(bool(f),"Truncated neuron routes");
        expandCenters(m);
    }
    Dependencies dep(src,all,packets,cross);
    if(optimized) model.load(f,all,dep);
    Trees trees(keys);
    readTrees(f,trees,cross);
    require(f.peek()==EOF,"Trailing predictor metadata");
    for(auto& p:packets) {
        uint64_t n=uint64_t(p.last-p.first)*all[p.matrix].C;
        p.hash=get<u32>(file);
        readBytes(file,p.exceptions,u32(std::min<uint64_t>(32*n+4,UINT32_MAX)));
    }
    require(file.peek()==EOF,"Trailing XOR data");
    traverse(o,all);
    pulseScales(all);
    // Optional viewer data in the order of the original training cloud.
    // It is never read by the decoder and is excluded from the archive.
    std::vector<Word> errors;
    std::vector<std::vector<u32>> starts;
    if(o.errorMap) {
        errors.resize(src.bf16.size()/chunk,65535);
        for(auto& m:all) {
            auto order=perm(m.R,hash32(m.start^seed));
            auto& offsets=starts.emplace_back(m.R);
            for(u32 j=0;j<m.R;++j) offsets[order[j]]=(m.start+j*m.C)/chunk;
        }
    }
    for(auto& wave:dep.waves) parallel(wave.size(),[&](size_t i){
        auto& p=packets[wave[i]];
        auto& m=all[p.matrix];
        Decoder stream(p.exceptions);
        std::vector<LIF> state(m.C);
        u32 hash=2166136261u;
        for(u32 j=p.first;j<p.last;++j) {
            u32 r=m.rowOrder[j],off=m.start+r*m.C;
            u32 wrong=0,col=0;
            for(u32 c:m.colOrder) {
                int level=band(m,r,c);
                float gain=choices[gates[m.group*bands+level]];
                int k=keyOf(m,level,model.readout(state[c],m,r,gain));
                int prior=priorSpike(all,dep.previous[p.matrix],src.bf16,r,c);
                Word sign=model.predict(all,dep,src.bf16,p.matrix,r,c);
                Word v=trees[k].decodeBitPath(stream,prior,wrong,sign);
                if(o.errorMap && ++col%chunk==0) {
                    errors[starts[p.matrix][r]+col/chunk-1]=Word(wrong);
                    wrong=0;
                }
                src.bf16[off+c]=v;
                model.fire(state[c],value(v),m.drive[r]);
                hash=(hash^v)*16777619u;
            }
        }
        stream.verify();
        require(hash==p.hash,"Decoded bit checksum mismatch");
    });
    if(o.errorMap) {
        std::ofstream h(o.dir+"/"+o.mode+".errors",std::ios::binary);
        h.write(reinterpret_cast<const char*>(errors.data()),errors.size()*sizeof(Word));
        h.close();require(bool(h),"Cannot save bit error map");
    }
}
