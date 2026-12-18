#include "common.h"
#include <mma.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <random>
#include <type_traits>

namespace sr {
namespace {
namespace wm = nvcuda::wmma;
constexpr int inputWeights = lanes * hidden;
constexpr int validationStride = 17;
constexpr float leak = 0.82f;

// All matrices live in row-major storage. Reading the same elements as
// column-major lets the gradient products transpose without a copy.
template<bool transposeA, bool transposeB>
__global__ void tensorProduct(const half* a, const half* b, float* c, int m, int n, int k) {
    int tile = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    int i = tile/(n/16)*16;
    int j = tile%(n/16)*16;
    if (i>=m) return;
    using LayoutA = std::conditional_t<transposeA, wm::col_major, wm::row_major>;
    using LayoutB = std::conditional_t<transposeB, wm::col_major, wm::row_major>;
    wm::fragment<wm::matrix_a,16,16,16,half,LayoutA> left;
    wm::fragment<wm::matrix_b,16,16,16,half,LayoutB> right;
    wm::fragment<wm::accumulator,16,16,16,float> sum;
    wm::fill_fragment(sum,0.f);
    for (int l=0; l<k; l+=16) {
        wm::load_matrix_sync(left, a + (transposeA ? l*m+i : i*k+l), transposeA ? m : k);
        wm::load_matrix_sync(right,b + (transposeB ? j*k+l : l*n+j), transposeB ? k : n);
        wm::mma_sync(sum,left,right,sum);
    }
    wm::store_matrix_sync(c+i*n+j,sum,n,wm::mem_row_major);
}

template<bool ta=false, bool tb=false>
void product(const half* a, const half* b, float* c, int m, int n, int k) {
    require((m|n|k)%16==0, "WMMA dimensions must be aligned to 16");
    tensorProduct<ta,tb><<<(m/16*(n/16)+3)/4,128>>>(a,b,c,m,n,k);
    GPU(cudaGetLastError());
}

enum class Split { Train, Validation, Inference };

__device__ int rowIndex(int lane, int start, int rows, Split mode) {
    if (mode==Split::Inference) return min(rows-1,start+lane);
    int held = (rows+validationStride-1)/validationStride;
    u32 id = u32(start)+lane;
    if (mode!=Split::Train) {
        // Stratified, without replacement when the held-out set is large enough.
        // The odd multiplier permutes the 16,384 strata across progress batches.
        constexpr u32 samples = batch*16;
        u32 slot = (id*4051u+113u) % samples;
        return int(uint64_t(slot)*held/samples)*validationStride;
    }
    int index = hash32(id)%(rows-held);
    return index + index/(validationStride-1) + 1;
}

// Estimate an intercept per rank, using only training rows. No tensor IDs,
// position indices, hand-coded statistics or target geometry reach the encoder.
__global__ void rankMean(const float* sorted, int rows, float* reference) {
    int i=threadIdx.x;
    double sum=0;
    constexpr int samples=65536;
    for (int b=0;b<samples;++b)
        sum+=sorted[rowIndex(b,0,rows,Split::Train)*chunk+i];
    reference[i]=float(sum/samples);
}

__global__ void encode(const float* sorted, const float* reference, half* x, float* scale,
                       int rows,int start,int ticks,Split mode) {
    __shared__ float block[chunk],sq[chunk];
    int b=blockIdx.x, i=threadIdx.x;
    int row=rowIndex(b,start,rows,mode);
    float w=sorted[row*chunk+i]-reference[i];
    block[i]=w; sq[i]=w*w;
    __syncthreads();
    for (int j=chunk/2;j;j/=2) {
        if(i<j) sq[i]+=sq[i+j];
        __syncthreads();
    }
    float s=sqrtf(sq[0]/chunk+1.e-20f);
    if(!i) scale[b]=s;
    // Every rank is a reconstruction target. Short temporal budgets pool
    // adjacent ranks only on the way into the spiking encoder.
    if(i<ticks*lanes) {
        int group=maxTicks/ticks;
        float v=0;
        for(int k=0;k<group;++k) v+=block[i*group+k];
        x[b*ticks*lanes+i]=__float2half(v/(s*group));
    }
}

__host__ __device__ float bias(int h) { return 0.16f + 0.46f*(h%17)/16.f; }

__global__ void fire(const float* current, float* voltage, half* spikes, int ticks) {
    int h = threadIdx.x;
    int offset = blockIdx.x*ticks*hidden+h;
    float v = 0;
    for (int t=0; t<ticks; ++t, offset+=hidden) {
        v = leak*v + current[offset] + bias(h);
        float s = v>=1.f ? 1.f : 0.f;
        voltage[offset] = v;
        spikes[offset] = __float2half(s);
        v -= s;
    }
}

__global__ void backwardTime(const float* voltage, const float* ds, half* di, int ticks) {
    int offset = (blockIdx.x*ticks+ticks-1)*hidden+threadIdx.x;
    float carry = 0;
    for (int t=ticks-1; t>=0; --t, offset-=hidden) {
        float distance = fabsf(voltage[offset]-1.f);
        float surrogate = fmaxf(0.f,1.f-distance);
        // Include both edges of the subtractive reset in the adjoint.
        // A small linear cost on binary events discourages excess firing.
        float g = carry + (ds[offset]+0.015f/(ticks*hidden)-carry)*surrogate;
        di[offset] = __float2half(g);
        carry = leak*g;
    }
}

__global__ void update(float* w, half* packed, const float* grad, float* m, float* v, int n,
                       float lr, float fix1, float fix2) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    float g = grad[i]/batch;
    m[i] = 0.9f*m[i] + 0.1f*g;
    v[i] = 0.999f*v[i] + 0.001f*g*g;
    w[i] -= lr*(m[i]*fix1)/(sqrtf(v[i]*fix2)+1.e-7f);
    packed[i] = __float2half(w[i]);
}


// Three nonzero lanes are the entire bottleneck. Absorb the normalization
// into the coordinates so that the decoder never needs a per-chunk scale.
__global__ void bottleneck(const float* z, const float* scale, half* code, half* points,
                           int start,int rows) {
    int b=blockIdx.x, j=threadIdx.x;
    float value=j<xyz ? z[b*outputs+j] : 0.f;
    code[b*outputs+j]=__float2half(value);
    if (points && j<xyz && start+b<rows)
        points[(start+b)*xyz+j]=__float2half(value*scale[b]);
}

__global__ void packedPoints(const half* points, half* code, int start, int rows) {
    int b=blockIdx.x,j=threadIdx.x;
    code[b*outputs+j]=j<xyz && start+b<rows ? points[(start+b)*xyz+j] : __float2half(0.f);
}

// Rank matching is monotone. Sorting predictions minimizes squared distance
// to any nondecreasing target. Only the decoded values enter this step.
__global__ void finish(const float* prediction, const float* reference, float* out, int mode) {
    __shared__ float a[chunk];
    int i=threadIdx.x,b=blockIdx.x;
    float v=reference[i]+(mode==1 ? 0.f : prediction[b*chunk+i]);
    a[i]=v;
    __syncthreads();
    if (mode==0) {
        // Without rank IDs, every position is exchangeable. Use the mean.
        for (int j=chunk/2;j;j/=2) {
            if (i<j) a[i]+=a[i+j];
            __syncthreads();
        }
        v=a[0]/chunk;
    } else if (mode!=3) {
        for (int width=2;width<=chunk;width*=2) {
            for (int d=width/2;d;d/=2) {
                int j=i^d;
                if (i<j) {
                    float x=a[i],y=a[j];
                    if ((i&width) ? x<y : x>y) {a[i]=y;a[j]=x;}
                }
                __syncthreads();
            }
        }
        v=a[i];
    }
    out[b*chunk+i]=v;
}

__global__ void loss(const float* pred,const float* sorted,const float* ref,const float* scale,
                     half* dy,int rows,int start,Split mode) {
    int i=threadIdx.x,b=blockIdx.x;
    int row=rowIndex(b,start,rows,mode);
    float target=(sorted[row*chunk+i]-ref[i])/scale[b];
    dy[b*chunk+i]=__float2half((pred[b*chunk+i]-target)/chunk);
}

// In rate mode the LIF bottleneck also learns the variance used to code
// weights. Differentiate Gaussian negative log likelihood in bits per
// weight through the reconstructed RMS. The hard rANS pass then optimizes
// the causal spike dynamics against real encoded byte counts.
__global__ void rateGradient(const float* pred,const float* sorted,const float* ref,
                             const float* scale,half* dy,int rows,int start) {
    __shared__ float actual[chunk],estimate[chunk];
    int b=blockIdx.x,i=threadIdx.x;
    float x=sorted[rowIndex(b,start,rows,Split::Train)*chunk+i];
    float y=ref[i]+scale[b]*pred[b*chunk+i];
    actual[i]=x*x;estimate[i]=y*y;
    __syncthreads();
    for(int n=chunk/2;n;n/=2) {
        if(i<n) {actual[i]+=actual[i+n];estimate[i]+=estimate[i+n];}
        __syncthreads();
    }
    float var=estimate[0]/chunk+1.e-8f;
    float grad=(1.f-actual[0]/chunk/var)*y*scale[b]*1.442695f/var;
    int pos=b*chunk+i;
    dy[pos]=__float2half(float(dy[pos])+.35f*fminf(5.f,fmaxf(-5.f,grad))/chunk);
}

// Pair neighboring batch entries (independent sampled chunks) and compare
// overlap of their projected Gaussian splats with similarity in weight space.
// Each principal camera suppresses one coordinate. No target positions.
__global__ void spatialGradient(const float* sorted,const float* z,const float* scale,
                                const float* dz,half* dcode,int rows,int start) {
    int b=blockIdx.x, i=threadIdx.x;
    int r=rowIndex(b,start,rows,Split::Train), q=rowIndex(b^1,start,rows,Split::Train);
    float norm=2.f/(scale[b]+scale[b^1]);
    float w=(sorted[r*chunk+i]-sorted[q*chunk+i])*norm;
    __shared__ float sq[chunk];
    sq[i]=w*w;
    __syncthreads();
    for (int j=chunk/2;j;j/=2) {
        if (i<j) sq[i]+=sq[i+j];
        __syncthreads();
    }
    if (i>=outputs) return;
    if (i>=xyz) {dcode[b*outputs+i]=__float2half(0.f);return;}
    float delta[xyz];
    for(int k=0;k<xyz;++k)
        delta[k]=(z[b*outputs+k]*scale[b]-z[(b^1)*outputs+k]*scale[b^1])*norm;
    float target=expf(-sq[0]/(2.f*chunk));
    float g=0;
    for(int k=0;k<xyz;++k) if(k!=i) {
        float overlap=expf(-0.75f*(delta[i]*delta[i]+delta[k]*delta[k]));
        g+=1.5f*overlap*(target-overlap)*delta[i]*scale[b]*norm;
    }
    dcode[b*outputs+i]=__float2half(dz[b*outputs+i]+0.04f*g);
}

struct Net {
    int ticks, decoder, count;
    Buffer<float> w,m,v,grad,reference,scale;
    Buffer<half> packed,x,spikes,dy,di,code,dcode;
    Buffer<float> current,voltage,ds,z,dz,pred;

    explicit Net(int t):ticks(t),decoder(inputWeights+t*hidden*outputs),count(decoder+outputs*chunk),
        w(count),m(count),v(count),grad(count),reference(chunk),scale(batch),
        packed(count),x(batch*t*lanes),spikes(batch*t*hidden),dy(batch*chunk),di(spikes.n),
        code(batch*outputs),dcode(code.n),current(spikes.n),voltage(spikes.n),ds(spikes.n),
        z(code.n),dz(code.n),pred(dy.n) {
        m.zero(); v.zero();
    }
    void set(const std::vector<float>& init) {
        require(init.size()==w.n,"Parameter size mismatch");
        std::vector<half> values(count);
        for(int i=0;i<count;++i) {
            require(std::isfinite(init[i]) && std::abs(init[i])<65504,"Bad parameter");
            values[i]=__float2half(init[i]);
        }
        w.upload(init.data()); packed.upload(values.data());
    }
    void initialize(const float* sorted,int rows) {
        rankMean<<<1,chunk>>>(sorted,rows,reference.p);
        std::mt19937 rng(61273);
        std::normal_distribution<float> normal(0,1);
        std::vector<float> init(count);
        for (int i=0;i<count;++i) {
            if (i<inputWeights) init[i]=normal(rng)*0.18f;
            else if(i<decoder && i%outputs<xyz) init[i]=normal(rng)*0.02f;
            else if(i>=decoder && i<decoder+xyz*chunk) init[i]=normal(rng)*0.16f;
        }
        set(init);
    }
    void forward(const float* sorted,int rows,int start,Split mode,half* points=nullptr) {
        encode<<<batch,chunk>>>(sorted,reference.p,x.p,scale.p,rows,start,ticks,mode);
        product(x.p,packed.p,current.p,batch*ticks,hidden,lanes);
        fire<<<batch,hidden>>>(current.p,voltage.p,spikes.p,ticks);
        product(spikes.p,packed.p+inputWeights,z.p,batch,outputs,ticks*hidden);
        bottleneck<<<batch,outputs>>>(z.p,scale.p,code.p,points,start,rows);
        if (mode==Split::Inference) return;
        product(code.p,packed.p+decoder,pred.p,batch,chunk,outputs);
        loss<<<batch,chunk>>>(pred.p,sorted,reference.p,scale.p,dy.p,rows,start,mode);
    }
    void trainStep(int step,int steps,const float* sorted,int rows) {
        product<true,false>(code.p,dy.p,grad.p+decoder,outputs,chunk,batch);
        product<false,true>(dy.p,packed.p+decoder,dz.p,batch,outputs,chunk);
        spatialGradient<<<batch,chunk>>>(sorted,z.p,scale.p,dz.p,dcode.p,rows,(step-1)*batch);
        product<true,false>(spikes.p,dcode.p,grad.p+inputWeights,ticks*hidden,outputs,batch);
        product<false,true>(dcode.p,packed.p+inputWeights,ds.p,batch,ticks*hidden,outputs);
        backwardTime<<<batch,hidden>>>(voltage.p,ds.p,di.p,ticks);
        product<true,false>(x.p,di.p,grad.p,lanes,hidden,batch*ticks);
        float lr=0.00006f+0.00093f*(1.f+cosf(3.14159265f*step/steps));
        update<<<(count+255)/256,256>>>(w.p,packed.p,grad.p,m.p,v.p,count,lr,
            1.f/(1.f-powf(0.9f,float(step))),1.f/(1.f-powf(0.999f,float(step))));
        GPU(cudaGetLastError());
    }
};

constexpr u32 magic=0x32414e53;
int readHeader(std::ifstream& in) {
    u32 h[3]={};
    in.read(reinterpret_cast<char*>(h),sizeof(h));
    require(in && h[0]==magic && (h[1]==2 || h[1]==4 || h[1]==8) && h[2]==hidden,"Bad AE header");
    return h[1];
}
void save(const Net& net,const Options& o) {
    auto w=net.w.read();
    auto ref=net.reference.read();
    u32 h[]={magic,u32(net.ticks),hidden};
    std::ofstream f(o.dir+"/network.bin",std::ios::binary);
    f.write(reinterpret_cast<char*>(h),sizeof(h));
    f.write(reinterpret_cast<char*>(ref.data()),chunk*sizeof(float));
    f.write(reinterpret_cast<char*>(w.data()),w.size()*sizeof(float));
    f.close();
    require(bool(f),"Failed to save network");
}
void restore(Net& net,std::ifstream& f) {
    std::vector<float> ref(chunk),w(net.count);
    f.read(reinterpret_cast<char*>(ref.data()),chunk*sizeof(float));
    f.read(reinterpret_cast<char*>(w.data()),w.size()*sizeof(float));
    require(f && f.peek()==EOF,"Bad AE size");
    net.reference.upload(ref.data());
    net.set(w);
}

double evaluate(Net& net,const float* sorted,int rows,int iterations) {
    double sum=0,active=0;
    for(int j=0;j<iterations;++j) {
        net.forward(sorted,rows,j*batch,Split::Validation);
        for (auto value:net.dy.read()) {
            double err=double(float(value))*chunk;
            sum+=err*err;
        }
        if (!j) for(auto s:net.spikes.read()) active+=float(s);
    }
    double score=sum/(iterations*batch*chunk);
    require(std::isfinite(score),"Divergent network");
    std::cout<<" validation normalized MSE "<<score<<" | first batch spike rate "<<active/net.spikes.n<<std::endl;
    return score;
}
} // namespace

// Each of eight ticks addresses two independent readout banks. Hash one
// 64-neuron spike pattern per bank, conditioned on the learned 3D point.
// No row ID is part of the key. Identical spike/point traces share a response.
__global__ void poolSpikes(const half* spikes,const half* points,u32* result,int count) {
    int b=blockIdx.x,bank=threadIdx.x;
    if(b>=count) return;
    u32 bits[2]={};
    for(int j=0;j<64;++j)
        if(float(spikes[b*8*hidden+bank*64+j])!=0.f) bits[j/32]|=1u<<(j%32);
    u32 phase=__half_as_ushort(points[b*3+bank%3]);
    result[b*16+bank]=hash32(bits[0]^hash32(bits[1]^hash32(phase+bank*65536u)));
}

std::vector<u32> spikeKeys(const Options& o,const Source& samples,std::vector<half>* coordinates) {
    std::ifstream f(o.network.empty() ? o.dir+"/network.bin" : o.network,std::ios::binary);
    Net net(readHeader(f));
    require(net.ticks==8,"Spike readout requires an eight-tick network");
    restore(net,f);
    int rows=int(samples.bf16.size()/chunk);
    Buffer<float> sorted(samples.bf16.size());
    prepare(samples,o.seed,sorted.p,nullptr,true);
    Buffer<half> points(size_t(rows)*xyz);
    Buffer<u32> keys(size_t(rows)*16);
    for(int i=0;i<rows;i+=batch) {
        net.forward(sorted.p,rows,i,Split::Inference,points.p);
        poolSpikes<<<batch,16>>>(net.spikes.p,points.p+i*xyz,keys.p+i*16,std::min(batch,rows-i));
        GPU(cudaGetLastError());
    }
    if(coordinates) *coordinates=points.read();
    return keys.read();
}

void encodeModel(const Options& o,const float* sorted,int rows,half* points) {
    std::ifstream f(o.network.empty() ? o.dir+"/network.bin" : o.network,std::ios::binary);
    Net net(readHeader(f));
    restore(net,f);
    for(int i=0;i<rows;i+=batch) net.forward(sorted,rows,i,Split::Inference,points);
    GPU(cudaDeviceSynchronize());
}
void train(const Options& o,const float* sorted,int rows,half* points) {
    Net net(o.ticks);
    net.initialize(sorted,rows);
    std::cout<<"Initial";
    evaluate(net,sorted,rows,16);
    for(int i=1;i<=o.steps;++i) {
        net.forward(sorted,rows,(i-1)*batch,Split::Train);
        if(o.command=="rate")
            rateGradient<<<batch,chunk>>>(net.pred.p,sorted,net.reference.p,net.scale.p,net.dy.p,rows,(i-1)*batch);
        net.trainStep(i,o.steps,sorted,rows);
        if (i%std::max(1,o.steps/4)==0 || i==o.steps) {
            std::cout<<"Step "<<i;
            evaluate(net,sorted,rows,16);
        }
    }
    save(net,o);
    if(points) encodeModel(o,sorted,rows,points);
}

void decode(const Options& o,const half* points,int rows,float* sorted) {
    std::ifstream f(o.network.empty() ? o.dir+"/network.bin" : o.network,std::ios::binary);
    Net net(readHeader(f));
    restore(net,f);
    // Lane scores must remain in their pre-sort order.
    int mode=o.mode=="xyz" ? 0 : (o.mode=="rank" ? 1 : (o.mode=="scores" ? 3 : 2));
    for (int i=0;i<rows;i+=batch) {
        packedPoints<<<batch,outputs>>>(points,net.code.p,i,rows);
        product(net.code.p,net.packed.p+net.decoder,net.pred.p,batch,chunk,outputs);
        finish<<<std::min(batch,rows-i),chunk>>>(net.pred.p,net.reference.p,sorted+i*chunk,mode);
    }
    GPU(cudaDeviceSynchronize());
}

// Fit a signed nearest-neuron map. Each row is the bipolar sign response
// of a projection across its inputs. Search all predecessors in WMMA tiles.
// Return just an index per neuron. The encoder learns polarity and strength
// with the binary coder, which also rejects matches costing too many bits.
__global__ void bestNeuron(const float* similarity,u32* ids,u32 n,u32 stride) {
    u32 row=blockIdx.x,lane=threadIdx.x;
    __shared__ float score[128];
    __shared__ u32 best[128];
    score[lane]=-1.f;best[lane]=0;
    for(u32 i=lane;i<n;i+=128) {
        float x=fabsf(similarity[row*stride+i]);
        if(x>score[lane]) {score[lane]=x;best[lane]=i;}
    }
    __syncthreads();
    for(int d=64;d;d/=2) {
        if(lane<d && (score[lane+d]>score[lane] ||
            (score[lane+d]==score[lane] && best[lane+d]<best[lane]))) {
            score[lane]=score[lane+d];best[lane]=best[lane+d];
        }
        __syncthreads();
    }
    if(!lane) ids[row]=best[0];
}
std::vector<u32> matchSigns(const uint16_t* current,const uint16_t* previous,u32 rows,u32 columns) {
    constexpr u32 tile=256;
    u32 stride=(rows+15)&~15u;
    std::vector<half> signs(size_t(stride)*columns,__float2half(0.f));
    Buffer<half> a(signs.size()),b(signs.size());
    auto pack=[&](const uint16_t* input,Buffer<half>& buffer){
        for(size_t i=0;i<size_t(rows)*columns;++i)
            signs[i]=__float2half((input[i]&32768)?-1.f:1.f);
        buffer.upload(signs.data());
    };
    pack(current,a);pack(previous,b);
    Buffer<float> similarity(tile*stride);
    Buffer<u32> ids(stride);
    for(u32 r=0;r<stride;r+=tile) {
        u32 n=std::min(tile,stride-r);
        product<false,true>(a.p+size_t(r)*columns,b.p,similarity.p,n,stride,columns);
        bestNeuron<<<n,128>>>(similarity.p,ids.p+r,rows,stride);
        GPU(cudaGetLastError());
    }
    auto out=ids.read();
    out.resize(rows);
    return out;
}

void testNetwork() {
    constexpr int m=32, n=48, k=64;
    std::vector<half> a(m*k), b(k*n);
    for (int i=0;i<m*k;++i) a[i]=__float2half((i%13-6)/16.f);
    for (int i=0;i<k*n;++i) b[i]=__float2half((i%7-3)/8.f);
    Buffer<half> A(a.size()), B(b.size());
    A.upload(a.data()); B.upload(b.data());
    Buffer<float> C(m*n);
    for (int mode=0; mode<3; ++mode) {
        if (mode==0) product(A.p,B.p,C.p,m,n,k);
        if (mode==1) product<true,false>(A.p,B.p,C.p,m,n,k);
        if (mode==2) product<false,true>(A.p,B.p,C.p,m,n,k);
        auto c = C.read();
        for (int i=0;i<m;++i) for (int j=0;j<n;++j) {
            float ref = 0;
            for (int r=0; r<k; ++r)
                ref += float(a[mode==1 ? r*m+i : i*k+r])*float(b[mode==2 ? j*k+r : r*n+j]);
            require(std::abs(c[i*n+j]-ref)<1.e-5f,"WMMA reference mismatch");
        }
    }
    std::cout << "PASS forward and both transposed Tensor Core products vs CPU\n";
    Net net(4);
    std::vector<float> input(net.current.n,0.30f), ds(net.ds.n,0.6f);
    net.current.upload(input.data());
    net.ds.upload(ds.data());
    fire<<<batch,hidden>>>(net.current.p,net.voltage.p,net.spikes.p,net.ticks);
    backwardTime<<<batch,hidden>>>(net.voltage.p,net.ds.p,net.di.p,net.ticks);
    auto spikes=net.spikes.read(), gradients=net.di.read();
    for (int h=0;h<hidden;++h) {
        float u[4]={}, v=0, next=0;
        for (int t=0;t<4;++t) {
            u[t] = v = leak*v + 0.30f + bias(h);
            float s = v>=1.f ? 1.f : 0.f;
            require(float(spikes[t*hidden+h])==s,"Spike/reset mismatch");
            v -= s;
        }
        for (int t=3;t>=0;--t) {
            float slope=std::max(0.f,1-std::abs(u[t]-1.f));
            float g=(0.6f+0.015f/(4*hidden))*slope+leak*next*(1-slope);
            require(std::abs(float(gradients[t*hidden+h])-g)<0.001f,"Temporal gradient mismatch");
            next=g;
        }
    }
    std::cout << "PASS LIF spike train and temporal surrogate gradient vs CPU\n";
    constexpr int rows=8192, steps=160;
    Buffer<float> values(rows*chunk);
    std::vector<float> synthetic(values.n);
    std::normal_distribution<float> normal(0,1);
    std::mt19937 rng(1);
    for (int i=0; i<rows; ++i) {
        std::vector<float> v(chunk);
        for (float& x : v) x=std::asinh(normal(rng)*(0.48f+0.08f*(i%9)));
        std::sort(v.begin(),v.end());
        for (int j=0;j<chunk;++j) synthetic[i*chunk+j]=v[j];
    }
    values.upload(synthetic.data());
    net.initialize(values.p,rows);
    auto initial = evaluate(net,values.p,rows,1);
    for (int i=1;i<=steps;++i) {
        net.forward(values.p,rows,(i-1)*batch,Split::Train);
        net.trainStep(i,steps,values.p,rows);
    }
    auto final = evaluate(net,values.p,rows,1);
    require(final < initial && final < 0.85,"Failed training smoke test");
    std::cout << "PASS synthetic training MSE " << initial << " -> " << final << '\n';
}
} // namespace sr
