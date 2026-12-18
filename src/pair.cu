#include "common.h"
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>

namespace sr {
namespace {
constexpr int warp=32, maxLevels=511;
struct Book { float level[maxLevels]; };

template<class T> void write(const std::string& path,const T* data,size_t n) {
    std::ofstream f(path,std::ios::binary);
    f.write(reinterpret_cast<const char*>(data),n*sizeof(T));
    f.close();
    require(bool(f),"Cannot save "+path);
}
template<class T> void read(const std::string& path,T* data,size_t n) {
    std::ifstream f(path,std::ios::binary);
    f.read(reinterpret_cast<char*>(data),n*sizeof(T));
    require(f && f.peek()==EOF,"Missing or wrong size: "+path);
}

// Convert rank -> lane into centered, unit-variance rank per original lane.
// The full mapping exists only during encoding and is never serialized.
__global__ void laneTargets(const float* sorted,const uint8_t* order,float* target,float* score) {
    int r=blockIdx.x*chunk+threadIdx.x;
    int lane=blockIdx.x*chunk+order[r];
    target[lane]=sorted[r];
    score[lane]=(float(threadIdx.x)-63.5f)*sqrtf(12.f/(128*128-1));
}

// First two moments of the decoded sorted curve set the units for UVW.
// Do not renormalize the low-dimensional rank estimate to unit variance:
// the projection predicts the conditional mean and has much smaller variance.
__global__ void joint(const float* curve,float* scores) {
    int i=threadIdx.x, j=blockIdx.x*chunk+i;
    __shared__ float a[chunk],b[chunk];
    float v=curve[j];
    a[i]=v; b[i]=v*v;
    __syncthreads();
    for(int d=chunk/2;d;d>>=1) {
        if(i<d) {a[i]+=a[i+d]; b[i]+=b[i+d];}
        __syncthreads();
    }
    float mean=a[0]/chunk;
    float stddev=sqrtf(fmaxf(0.f,b[0]/chunk-mean*mean));
    scores[j]=mean+stddev*scores[j];
}

// Select the two largest absolute residuals and normalize the remaining 126.
// Mark exceptions by a reserved sentinel outside the RMS-normalized range.
constexpr float sentinel=64.f;
__global__ void normalize(const float* original,const float* base,float* residual,uint16_t* header) {
    int i=threadIdx.x, row=blockIdx.x,j=row*chunk+i;
    float v=original[j]-(base ? base[j] : 0.f);
    __shared__ float e[chunk],scale;
    __shared__ int first,second;
    e[i]=fabsf(v);
    __syncthreads();
    if(!i) {
        int x=0,y=1;
        if(e[x]<e[y]) { x=1; y=0; }
        for(int k=2;k<chunk;++k) if(e[k]>e[y]) {
            if(e[k]>e[x]) { y=x; x=k; }
            else y=k;
        }
        first=min(x,y);second=max(x,y);
        float ss=0;
        for(int k=0;k<chunk;++k) if(k!=x && k!=y) ss+=e[k]*e[k];
        __nv_bfloat16 rms=__float2bfloat16_rn(sqrtf(ss/(chunk-2)));
        scale=__bfloat162float(rms);
        header[row*3]=__bfloat16_as_ushort(rms);
        header[row*3+1]=__bfloat16_as_ushort(__float2bfloat16_rn(original[j+first]));
        header[row*3+2]=__bfloat16_as_ushort(__float2bfloat16_rn(original[j+second]));
    }
    __syncthreads();
    residual[j]=(i==first || i==second) ? sentinel : (scale>0 ? v/scale : 0.f);
}

__device__ int nearest(const Book* book,int n,float x) {
    int lo=0,hi=n-1;
    while(lo<hi) {
        int m=(lo+hi)/2;
        if (2.f*x>book->level[m]+book->level[m+1]) lo=m+1;
        else hi=m;
    }
    return lo;
}

// Fixed-point sums make parallel Lloyd updates repeatable across launches.
__global__ void accumulate(const float* residual,int rows,const Book* book,int n,
                           unsigned long long* sums,u32* counts) {
    int b=blockIdx.x;
    int available=rows-(rows+16)/17;
    int id=hash32(b+7181u)%available;
    int row=id+id/16+1;
    float v=residual[row*chunk+threadIdx.x];
    if(v==sentinel) return;
    int k=nearest(book,n,v);
    atomicAdd(&sums[k],static_cast<unsigned long long>(__float2ll_rn((v+16.f)*1048576.f)));
    atomicAdd(&counts[k],1u);
}
__global__ void recompute(Book* book,const unsigned long long* sums,const u32* counts,int n) {
    int k=threadIdx.x;
    if(k<n && counts[k]) book->level[k]=float(double(sums[k])/(1048576.0*counts[k])-16.0);
}
Book fitBook(const float* residual,int rows,int bits) {
    int n=(1<<bits)-1;
    Book initial{};
    for (int k=0;k<n;++k) {
        float u=2.f*(k+0.5f)/n-1.f;
        initial.level[k]=1.98f*std::atanh(u);
    }
    Buffer<Book> book(1);
    Buffer<unsigned long long> sums(n);
    Buffer<u32> counts(n);
    book.upload(&initial);
    for(int step=0;step<24;++step) {
        sums.zero();counts.zero();
        accumulate<<<16384,chunk>>>(residual,rows,book.p,n,sums.p,counts.p);
        recompute<<<1,512>>>(book.p,sums.p,counts.p,n);
    }
    return book.read()[0];
}

// A no-points control spends the six coordinates' 96 bits on one more
// bit for each of the first 96 scrambled positions. Same per-chunk budget.
__global__ void pack(const float* residual,const Book* books,int bits,bool flat,uint16_t* stream) {
    int i=threadIdx.x,w=i/warp,row=blockIdx.x;
    bool extra=flat && w<3;
    int width=bits+int(extra),n=(1<<width)-1;
    float v=residual[row*chunk+i];
    int k=v==sentinel ? n : nearest(books+int(extra),n,v);
    int offset=row*(8*bits+6*int(flat))+2*(w*bits+(flat ? w : 0));
    for(int j=0;j<width;++j) {
        u32 plane=__ballot_sync(0xffffffff,(k>>j)&1);
        if(i%warp==0) {
            stream[offset+2*j]=uint16_t(plane);
            stream[offset+2*j+1]=uint16_t(plane>>16);
        }
    }
}
__global__ void unpack(float* values,const uint16_t* header,const uint16_t* stream,
                       const Book* books,int bits,bool flat,int* bad) {
    int i=threadIdx.x,w=i/warp,row=blockIdx.x;
    bool extra=flat && w<3;
    int width=bits+int(extra),n=(1<<width)-1;
    int offset=row*(8*bits+6*int(flat))+2*(w*bits+(flat ? w : 0));
    int k=0;
    for(int j=0;j<width;++j)
        k|=((stream[offset+2*j+(i%warp)/16]>>(i%16))&1)<<j;
    __shared__ int first,count;
    if(!i) {first=chunk;count=0;}
    __syncthreads();
    if(k==n) {atomicMin(&first,i);atomicAdd(&count,1);}
    __syncthreads();
    if(count!=2) atomicExch(bad,1);
    float scale=__uint_as_float(u32(header[row*3])<<16);
    int idx=row*chunk+i;
    if(k==n) values[idx]=__uint_as_float(u32(header[row*3+(first==i?1:2)])<<16);
    else values[idx]=(flat ? 0.f : values[idx])+scale*books[int(extra)].level[k];
}

Options lanesModel(const Options& o) {
    Options second=o;
    second.dir+="/order";
    second.mode="scores";
    return second;
}

void inferBoth(const Options& o,int rows,float* values) {
    Buffer<half> codes(size_t(rows)*xyz);
    Buffer<float> curve(size_t(rows)*chunk);
    std::vector<half> host(codes.n);
    for(bool lane:{false,true}) {
        Options model=lane ? lanesModel(o) : o;
        read(model.dir+"/xyz.fp16",host.data(),host.size());
        codes.upload(host.data());
        decode(model,codes.p,rows,lane ? values : curve.p);
    }
    joint<<<rows,chunk>>>(curve.p,values);
    GPU(cudaGetLastError());
}

void corrections(const Options& o,int rows,const float* target,const float* base) {
    bool flat=!base;
    std::string name=o.dir+(flat ? "/flat" : "/pair");
    Buffer<float> normalized(size_t(rows)*chunk);
    Buffer<uint16_t> header(size_t(rows)*3);
    normalize<<<rows,chunk>>>(target,base,normalized.p,header.p);
    write(name+".scale",header.read().data(),header.n);
    Book previous{};
    for(int bits=8;bits>=4;--bits) {
        Book pair[2]={fitBook(normalized.p,rows,bits),{}};
        if(flat) pair[1]=bits==8 ? fitBook(normalized.p,rows,9) : previous;
        previous=pair[0];
        Buffer<Book> books(2);
        books.upload(pair);
        Buffer<uint16_t> stream(size_t(rows)*(8*bits+6*int(flat)));
        pack<<<rows,chunk>>>(normalized.p,books.p,bits,flat,stream.p);
        std::string prefix=name+std::to_string(bits);
        write(prefix+".codes",stream.read().data(),stream.n);
        write(prefix+".book",pair,flat ? 2 : 1);
        std::cout<<prefix<<" | "<<stream.n*2<<" packed bytes"<<std::endl;
    }
}
} // namespace

bool pairMode(const std::string& mode) {
    return mode=="dual" || (mode.size()==5 && (mode.substr(0,4)=="pair" || mode.substr(0,4)=="flat") &&
                             mode.back()>='4' && mode.back()<='8');
}

void fitPair(const Options& o,const float* sorted,const uint8_t* order,int rows,half* points) {
    auto second=lanesModel(o);
    std::filesystem::create_directories(second.dir);
    Buffer<float> target(size_t(rows)*chunk),scores(target.n);
    laneTargets<<<rows,chunk>>>(sorted,order,target.p,scores.p);
    Buffer<half> uvw(size_t(rows)*xyz);
    std::cout<<"Training UVW on rank per pre-sort lane"<<std::endl;
    train(second,scores.p,rows,uvw.p);
    write(second.dir+"/xyz.fp16",uvw.read().data(),uvw.n);
    std::filesystem::copy_file(o.dir+"/layout.bin",second.dir+"/layout.bin",
                               std::filesystem::copy_options::overwrite_existing);
    inferBoth(o,rows,scores.p);
    corrections(o,rows,target.p,scores.p);
    if(o.controls) corrections(o,rows,target.p,nullptr);
    Options camera=second;
    camera.image=second.dir+"/render.png";camera.frames=1;
    draw(camera,uvw.p,rows);
    draw(o,points,rows);
}
void readPair(const Options& o,int rows,float* values) {
    bool flat=o.mode.substr(0,4)=="flat";
    if (!flat) inferBoth(o,rows,values);
    if (o.mode=="dual") return;
    int bits=o.mode.back()-'0';
    std::string prefix=o.dir+"/"+o.mode;
    Buffer<Book> books(2);
    Book pair[2]={};
    read(prefix+".book",pair,flat ? 2 : 1);
    books.upload(pair);
    Buffer<uint16_t> header(size_t(rows)*3);
    Buffer<uint16_t> stream(size_t(rows)*(8*bits+6*int(flat)));
    auto load=[](const std::string& path,Buffer<uint16_t>& buffer) {
        std::vector<uint16_t> tmp(buffer.n);
        read(path,tmp.data(),tmp.size());
        buffer.upload(tmp.data());
    };
    load(o.dir+"/"+o.mode.substr(0,4)+".scale",header);
    load(prefix+".codes",stream);
    Buffer<int> bad(1); bad.zero();
    unpack<<<rows,chunk>>>(values,header.p,stream.p,books.p,bits,flat,bad.p);
    require(!bad.read()[0],"Malformed exception markers");
}
} // namespace sr
