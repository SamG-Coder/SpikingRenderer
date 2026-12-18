#include "common.h"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <random>

namespace sr {
namespace {
// Work in monotone BF16 integer keys, including both signed zeros.
uint16_t bf(float value) {
    u32 bits;
    std::memcpy(&bits,&value,4);
    return uint16_t((bits+0x7fffu+((bits>>16)&1u))>>16);
}
float expand(uint16_t b) {
    u32 bits=u32(b)<<16;
    float value;
    std::memcpy(&value,&bits,4);
    return value;
}
uint16_t key(uint16_t b) { return b ^ ((b&32768) ? 65535 : 32768); }
uint16_t unkey(uint16_t k) { return k ^ ((k&32768) ? 32768 : 65535); }
int riceBits(int rank,uint16_t prev) {
    if (!rank) return 5;
    // BF16 spacing gets finer near zero. Allocate more remainder bits there.
    int exponent=(prev>>7)&255;
    return std::clamp(123-exponent,3,10);
}

struct Writer {
    uint64_t bits=0;
    int length=0;
    std::vector<uint8_t> bytes;
    void put(u32 v,int k) {
        // Up to six zero bits and a one, or seven zeros then a literal.
        int q=v>>k;
        u32 word=q>=7 ? (v<<7) : ((1u|((v&((1u<<k)-1))<<1))<<q);
        bits|=uint64_t(word)<<length;
        length+=q>=7 ? 23 : q+1+k;
        while(length>=8) {
            bytes.push_back(uint8_t(bits));
            bits>>=8; length-=8;
        }
    }
};
struct Reader {
    const std::vector<uint8_t>& bytes;
    size_t pos=0;
    uint64_t bits=0;
    int length=0;
    u32 get(int k) {
        while(length<23 && pos<bytes.size()) {
            bits|=uint64_t(bytes[pos++])<<length;
            length+=8;
        }
        int q=0;
        while(q<7 && !(bits&(1u<<q))) ++q;
        int used=q==7 ? 23 : q+1+k;
        if (used>length) throw std::runtime_error("Truncated exact stream");
        u32 v=q==7 ? u32((bits>>7)&65535) : (q<<k)|u32((bits>>(q+1))&((1u<<k)-1));
        bits>>=used; length-=used;
        return v;
    }
};

// The exact stream encodes changes in the BF16 prediction error between
// adjacent ranks. Modular arithmetic keeps very large jumps reversible.
constexpr size_t page=1u<<20;
void transfer(const std::string& path,const float* actual,float* predicted,size_t count,bool writing) {
    std::fstream f(path,std::ios::binary|(writing ? std::ios::out|std::ios::trunc : std::ios::in));
    require(bool(f),"Cannot open "+path);
    std::vector<float> base(page), truth(page);
    for (size_t offset=0;offset<count;offset+=page) {
        size_t n=std::min(count-offset,page);
        GPU(cudaMemcpy(base.data(),predicted+offset,4*n,cudaMemcpyDeviceToHost));
        if(writing) GPU(cudaMemcpy(truth.data(),actual+offset,4*n,cudaMemcpyDeviceToHost));
        Writer writer;
        u32 size=0, checksum=2166136261u;
        if(!writing) {
            f.read(reinterpret_cast<char*>(&size),4);
            require(f && size && size<=3*n,"Bad exact page header");
            writer.bytes.resize(size);
            f.read(reinterpret_cast<char*>(writer.bytes.data()),size);
            require(bool(f),"Short exact page");
        } else writer.bytes.reserve(n);
        Reader reader{writer.bytes};
        uint16_t previous=0, error=0;
        for(size_t i=0;i<n;++i) {
            int rank=int(i%chunk);
            if(!rank) error=0;
            int k=riceBits(rank,previous);
            uint16_t estimate=key(bf(base[i]));
            if(writing) {
                previous=bf(truth[i]);
                uint16_t next=uint16_t(key(previous)-estimate);
                uint16_t delta=uint16_t(next-error);
                u32 zigzag=delta<32768 ? 2u*delta : 2u*(65535u-delta)+1;
                writer.put(zigzag,k);
                error=next;
            } else {
                u32 v=reader.get(k);
                int delta=(v&1) ? -1-int(v>>1) : int(v>>1);
                error=uint16_t(error+delta);
                previous=unkey(uint16_t(estimate+error));
                base[i]=expand(previous);
            }
            checksum=(checksum^previous)*16777619u;
        }
        if(writing) {
            if(writer.length) writer.bytes.push_back(uint8_t(writer.bits));
            size=u32(writer.bytes.size());
            f.write(reinterpret_cast<char*>(&size),4);
            f.write(reinterpret_cast<const char*>(writer.bytes.data()),size);
            f.write(reinterpret_cast<char*>(&checksum),4);
        } else {
            u32 expected=0;
            f.read(reinterpret_cast<char*>(&expected),4);
            require(f && expected==checksum && reader.pos==size && reader.length<8 && !reader.bits,
                    "Exact reconstruction failed page check. Check bundle and GPU arithmetic.");
            GPU(cudaMemcpy(predicted+offset,base.data(),4*n,cudaMemcpyHostToDevice));
        }
    }
    if(!writing) require(f.peek()==EOF,"Unexpected data at end of exact correction stream");
    else {f.close();require(bool(f),"Failed writing exact stream");}
}
} // namespace

void saveExact(const std::string& path,const float* actual,const float* prediction,size_t count) {
    transfer(path,actual,const_cast<float*>(prediction),count,true);
}
void loadExact(const std::string& path,float* prediction,size_t count) {
    transfer(path,nullptr,prediction,count,false);
}
void testCodec() {
    Writer w;
    for(u32 i=0;i<65536;++i) {
        require(unkey(key(uint16_t(i)))==i,"BF16 ordering key mismatch");
        w.put(i,(i%8)+3);
    }
    if(w.length) w.bytes.push_back(uint8_t(w.bits));
    Reader r{w.bytes};
    for(u32 i=0;i<65536;++i) require(r.get((i%8)+3)==i,"Rice round trip failed");
    std::cout<<"PASS BF16 ordering keys and residual bit packing\n";
}
} // namespace sr
