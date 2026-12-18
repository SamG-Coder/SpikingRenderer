// Spiking entropy model trained in the loop with the actual binary coder.
// All fields needed by recovery live inside the checksummed archive header.
struct Match {
    Word row=0;
    Byte same=0; // 0 means use the original sign tree, 1..255 represent P(same)*256
};
struct Dynamics {
    float leak=.5f,threshold=3.f,decay=.1f,cut=.22f,center=.46f;
};
static_assert(sizeof(Dynamics)==20,"Unexpected spike parameter layout");
struct RateModel {
    Dynamics dyn;
    bool linked=false;
    std::vector<std::vector<Match>> routes;
    int readout(const LIF& s,const Matrix& m,u32 r,float gain) const {
        float response=m.relative[r]+gain*(s.activity-dyn.center);
        return (response>dyn.cut)-(response<-dyn.cut);
    }
    void fire(LIF& s,float x,float gain) const {
        s.v=std::clamp(dyn.leak*s.v+x*gain,-9.f,9.f);
        s.spike=(s.v>=dyn.threshold)-(s.v<=-dyn.threshold);
        s.v-=dyn.threshold*s.spike;
        s.activity+=dyn.decay*(float(std::abs(s.spike))-s.activity);
    }
    Word predict(const Matrices& all,const Dependencies& dep,const std::vector<Word>& words,
                 u32 i,u32 r,u32 c) const {
        if(!linked || routes[i].empty()) return 0;
        auto link=routes[i][r];
        if(!link.same) return 0;
        auto& prev=all[dep.previous[i]];
        Word parent=words[prev.start+u32(link.row)*prev.C+c];
        return Word(((parent&32768)?256-link.same:link.same)*256);
    }
    void save(std::ostream& f) const {
        put(f,dyn);
        if(!linked) return;
        for(auto& v:routes) {
            u32 count=0;
            for(auto link:v) count+=link.same!=0;
            put(f,Word(count));
            for(u32 i=0;i<v.size();++i) if(v[i].same) {
                put(f,Word(i));put(f,v[i].row);put(f,v[i].same);
            }
        }
    }
    void load(std::istream& f,const Matrices& all,const Dependencies& dep) {
        dyn=get<Dynamics>(f);
        require(dyn.leak>=0 && dyn.leak<=1 && dyn.threshold>0 && dyn.threshold<=9 &&
                dyn.decay>=0 && dyn.decay<=1 && dyn.cut>=0 && dyn.cut<=2 &&
                dyn.center>=0 && dyn.center<=1,"Invalid LIF dynamics");
        if(!linked) return;
        routes.resize(all.size());
        for(size_t i=0;i<all.size();++i) {
            u32 count=get<Word>(f);
            if(!count) continue;
            u32 rows=all[i].R;
            require(dep.previous[i]!=none && rows<scale && count<=rows,"Invalid matched projection");
            routes[i].resize(rows);
            for(u32 j=0;j<count;++j) {
                Word r=get<Word>(f),prior=get<Word>(f);
                Byte prob=get<Byte>(f);
                require(r<rows && prior<rows && prob && !routes[i][r].same,"Invalid neuron link");
                routes[i][r]={prior,prob};
            }
        }
    }
};

void writeBitMetadata(std::ostream& meta,const Options& o,const Matrices& all,const Data& d,
                      const Trees& trees,bool cross,const RateModel* model) {
    put(meta,bitMagic);put(meta,model?(model->linked?3u:2u):u32(cross));
    put(meta,u32(all.size()));put(meta,o.seed);put(meta,d.gates);
    for(auto& m:all) {
        put(meta,m.R);put(meta,m.C);put(meta,m.group);
        meta.write(reinterpret_cast<const char*>(m.rows.data()),m.R);
        meta.write(reinterpret_cast<const char*>(m.cols.data()),m.C);
        put(meta,m.dictionary);
        meta.write(reinterpret_cast<const char*>(m.routes.data()),m.routes.size());
    }
    if(model) model->save(meta);
    writeTrees(meta,trees,cross);
}

void rateKeys(Data& d,const Matrices& all,const RateModel& model) {
    parallel(d.packets.size(),[&](size_t i){
        auto& p=d.packets[i];auto& m=all[p.matrix];
        std::vector<LIF> state(m.C);
        for(u32 j=p.first;j<p.last;++j) {
            u32 r=m.rowOrder[j],off=m.start+r*m.C;
            for(u32 c=0;c<m.C;++c) {
                int q=band(m,r,c);
                float gain=choices[d.gates[m.group*bands+q]];
                d.keysByWeight[off+c]=Word(keyOf(m,q,model.readout(state[c],m,r,gain)));
                model.fire(state[c],value(d.words[off+c]),m.drive[r]);
            }
        }
    });
}
void rateTrees(Data& d,const Matrices& all,const Dependencies& dep,Trees& trees,
               std::vector<Stages>& stats,bool cross) {
    std::vector<PairCount> counts(size_t(keys)*scale);
    for(size_t i=0;i<all.size();++i) {
        auto& m=all[i];
        for(u32 r=0;r<m.R;++r) for(u32 c=0;c<m.C;++c) {
            u32 pos=m.start+r*m.C+c;
            int prior=cross?priorSpike(all,dep.previous[i],d.words,r,c):0;
            ++counts[size_t(d.keysByWeight[pos])*scale+d.words[pos]][prior];
        }
    }
    parallel(keys,[&](size_t k){
        auto& tree=trees[k];
        auto hist=counts.data()+k*scale;
        for(u32 v=0;v<scale;++v) if(hist[v][0] || hist[v][1]) tree.alphabet.push_back(Word(v));
        tree.init(true);
        if(tree.root!=none) trainNode(tree,tree.root,hist,cross,stats[k]);
    });
}

uint64_t packRate(const Options& o,Data& d,const Matrices& all,const Dependencies& dep,
                  const Trees& trees,bool cross,const RateModel* model) {
    parallel(d.packets.size(),[&](size_t pi){
        auto& p=d.packets[pi];
        auto& m=all[p.matrix];
        u32 prev=cross?dep.previous[p.matrix]:none;
        Encoder stream;
        for(u32 j=p.last;j-->p.first;) {
            u32 r=m.rowOrder[j],off=m.start+r*m.C;
            for(u32 k=m.C;k-->0;) {
                u32 c=m.colOrder[k],pos=off+c;
                Word sign=model?model->predict(all,dep,d.words,p.matrix,r,c):0;
                trees[d.keysByWeight[pos]].encodeBitPath(stream,d.words[pos],priorSpike(all,prev,d.words,r,c),sign);
            }
        }
        stream.finish();
        p.exceptions=std::move(stream.bytes);
        p.hash=2166136261u;
        for(u32 j=p.first;j<p.last;++j) {
            u32 off=m.start+m.rowOrder[j]*m.C;
            for(u32 c:m.colOrder) p.hash=(p.hash^d.words[off+c])*16777619u;
        }
    });
    std::ostringstream meta(std::ios::binary);
    writeBitMetadata(meta,o,all,d,trees,cross,model);
    uint64_t bytes=8+size_t(meta.tellp());
    for(auto& p:d.packets) bytes+=12+p.exceptions.size();
    return bytes;
}

// Match using reconstructed matrices only. An address, predecessor and
// signed confidence cost five bytes. Estimate the exact branch bit cost
// before enabling a row, then measure the entire stream including headers.
void fitLinks(const Options& o,const Matrices& all,const Dependencies& dep,const Data& d,
              const Trees& trees,std::vector<Stages>& stats,RateModel& model) {
    std::vector<double> length(scale);
    for(u32 i=1;i<scale;++i) length[i]=std::log2(double(scale)/i);
    struct Effect {
        double saved=0;
        uint64_t count=0,moved=0,oldWrong=0,newWrong=0;
    };
    std::vector<Effect> effects(all.size());
    model.linked=true;
    model.routes.resize(all.size());
    std::vector<std::vector<u32>> candidates(all.size());
    for(size_t i=0;i<all.size();++i) {
        auto& m=all[i];
        if(dep.previous[i]==none || m.R>=scale || m.C>16384) continue;
        candidates[i]=matchSigns(d.words.data()+m.start,d.words.data()+all[dep.previous[i]].start,m.R,m.C);
    }
    parallel(all.size(),[&](size_t i){
        if(candidates[i].empty()) return;
        auto& m=all[i];
        auto& prev=all[dep.previous[i]];
        auto& effect=effects[i];
        model.routes[i].resize(m.R);
        for(u32 r=0;r<m.R;++r) {
            u32 parent=candidates[i][r],agree=0,n=0,wrong=0;
            double cost=0.;
            for(u32 c=0;c<m.C;++c) {
                u32 pos=m.start+r*m.C+c;
                auto& t=trees[d.keysByWeight[pos]];
                if(t.root>=scale || t.nodes[t.root].shift!=15) continue;
                int prior=priorSpike(all,dep.previous[i],d.words,r,c);
                auto& node=t.nodes[t.root];
                Word v=d.words[pos],u=d.words[prev.start+parent*m.C+c];
                Range cur=node.correction(prior,v>>15);
                cost+=length[cur.freq];
                wrong+=cur.start!=0;
                agree+=((u^v)&32768)==0;
                ++n;
            }
            if(!n) continue;
            u32 q=std::clamp(u32((uint64_t(agree)*256+n/2)/n),1u,255u);
            double saving=cost-bitCost(agree,n-agree,Word(q*256));
            if(saving<=40. || q==128) continue;
            model.routes[i][r]={Word(parent),Byte(q)};
            effect.saved+=saving;effect.count++;effect.moved+=(r!=parent);
            effect.oldWrong+=wrong;effect.newWrong+=std::min(agree,n-agree);
        }
    });
    std::ofstream report(o.dir+"/matches.csv");
    report<<"matrix,previous,rows,kept,non_identity,sign_bits_saved,route_bytes\n";
    BitStats total;
    for(auto& s:stats) {
        total.bits+=s[0].bits;total.decisions+=s[0].decisions;total.wrong+=s[0].wrong;
        total.splits+=s[0].splits;total.conditioned+=s[0].conditioned;
        s[0]={};
    }
    for(size_t i=0;i<all.size();++i) {
        auto& e=effects[i];
        total.bits-=e.saved;total.wrong-=e.oldWrong;total.wrong+=e.newWrong;
        report<<i<<','<<(dep.previous[i]==none?-1:int(dep.previous[i]))<<','<<all[i].R<<','
              <<e.count<<','<<e.moved<<','<<e.saved<<','<<2+5*e.count<<'\n';
    }
    stats[0][0]=total;
}
