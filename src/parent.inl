// Direct parent VQ. The tables and scales in the archive are binary16.
// The transform acts on 128 contiguous weights and is its own inverse up to scale.
namespace {
float fp16(Word bits) {
    half x;
    std::memcpy(&x,&bits,2);
    float v=float(x);
    require(std::isfinite(v),"Invalid parent coefficient");
    return v;
}
std::vector<float> floats(std::istream& f,size_t n) {
    std::vector<float> v(n);
    for(auto& a:v) a=fp16(get<Word>(f));
    return v;
}
Bytes packed(std::istream& f,size_t n) {
    Bytes bytes(n+2,0);
    f.read(reinterpret_cast<char*>(bytes.data()),n);
    require(bool(f),"Truncated parent indices");
    return bytes;
}
u32 unpack(const Bytes& bytes,size_t i,u32 bits) {
    size_t pos=i*bits/8;
    u32 word=bytes[pos]+(u32(bytes[pos+1])<<8)+(u32(bytes[pos+2])<<16);
    return (word>>(i*bits%8))&((1u<<bits)-1u);
}
void embedding(std::istream& f,const Tensor& t,Word* output) {
    require(get<u32>(f)==0x31424d45 && get<u32>(f)==t.first,"Invalid parent embeddings"); // EMB1
    const u32 cols=t.columns,rows=t.count/cols;
    auto sizes=packed(f,rows);
    auto scales=floats(f,rows);
    std::array<std::vector<float>,5> levels;
    for(int b=1;b<=4;++b) levels[b]=floats(f,1<<b);
    std::vector<size_t> starts(rows+1);
    for(u32 r=0;r<rows;++r) {
        u32 b=sizes[r];
        require((b>=1 && b<=4) || b==16,"Invalid embedding width");
        starts[r+1]=starts[r]+size_t(cols)*b;
    }
    auto data=packed(f,starts.back()/8);
    parallel(rows,[&](size_t r) {
        u32 b=sizes[r];
        for(u32 j=0;j<cols;++j) {
            // Each row is byte aligned, even with mixed bit widths.
            size_t bit=starts[r]+size_t(j)*b, pos=bit/8;
            u32 id=((data[pos]+(u32(data[pos+1])<<8))>>(bit%8))&((1u<<b)-1);
            Word w=b==16 ? Word(id) : bf16(scales[r]*levels[b][id]);
            if(!std::isfinite(value(w))) throw std::runtime_error("Bad embedding value");
            output[r*cols+j]=w;
        }
    });
    require(f.peek()==EOF,"Trailing embedding bytes");
}
} // namespace

void readParent(const Options& o,Source& src) {
    std::ifstream f(o.dir+"/projections.bin",std::ios::binary);
    require(get<u32>(f)==0x31515650,"Invalid parent version"); // PVQ1
    u32 count=get<u32>(f);
    require(count && count<=16,"Invalid parent table count");
    std::array<std::vector<float>,17> tables;
    while(count--) {
        u32 b=get<u32>(f);
        require(b && b<=16 && tables[b].empty(),"Invalid parent codebook");
        tables[b]=floats(f,8u<<b);
    }
    bool seen=false;
    for(auto& t:src.tensors) if(!t.vector) {
        u32 cols=t.columns;
        require(cols && cols%128==0 && cols<=16384,"Unexpected parent width");
        u32 rows=t.count/cols;
        auto dst=src.bf16.data()+t.first;
        if(t.name=="model.embed_tokens.weight") {
            std::ifstream e(o.dir+"/embedding.bin",std::ios::binary);
            embedding(e,t,dst);
            seen=true;
            continue;
        }
        require(get<u32>(f)==t.first,"Parent projection out of order");
        u32 b=get<u32>(f);
        require(b<=16 && !tables[b].empty(),"Missing parent codebook");
        const auto& book=tables[b];
        auto row=floats(f,rows),col=floats(f,cols);
        auto indices=packed(f,size_t(t.count)/64*b);
        parallel(rows,[&](size_t r) {
            for(u32 start=0;start<cols;start+=128) {
                float x[128];
                for(u32 i=0;i<128;i+=8) {
                    u32 id=unpack(indices,(r*cols+start+i)/8,b);
                    std::copy_n(book.data()+id*8,8,x+i);
                }
                for(int step=1;step<128;step*=2)
                    for(int i=0;i<128;i+=step*2)
                        for(int k=i;k<i+step;++k) {
                            float a=x[k],other=x[k+step];
                            x[k]=a+other;
                            x[k+step]=a-other;
                        }
                for(int i=0;i<128;++i) {
                    Word w=bf16((x[i]*col[start+i])*row[r]);
                    if(!std::isfinite(value(w))) throw std::runtime_error("Bad parent value");
                    dst[r*cols+start+i]=w;
                }
            }
        });
    }
    require(seen && f.peek()==EOF,"Incomplete or oversized parent stream");
}
