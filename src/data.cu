#include "common.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <fstream>
#include <cuda_bf16.h>

namespace sr {
namespace {
// Bijection on a power-of-two domain. Cycle walking only removes out-of-range
// entries from its cycles, so every source index is visited exactly once.
__host__ __device__ u32 permute(u32 i, u32 size, u32 mask, u32 key) {
    do {
        i = (i + key) & mask;
        i ^= i >> 5;
        i = (i * 0x9e3779b1u) & mask;
        i ^= i >> 11;
        i = (i * (key | 1u)) & mask;
        i ^= i >> 3;
    } while (i >= size);
    return i;
}

__global__ void scrambleSort(const uint16_t* raw, float* out, uint8_t* order, u32 size, u32 mask, u32 key, int* invalid,bool grouped) {
    __shared__ float values[chunk];
    __shared__ uint8_t position[chunk];
    const u32 lane = threadIdx.x;
    const u32 index = blockIdx.x * chunk + lane;
    const u32 from = grouped ? index : permute(index, size, mask, key);
    float value = __uint_as_float(u32(raw[from]) << 16);
    if (!isfinite(value)) { atomicExch(invalid, 1); value = 0; }
    position[lane] = uint8_t(lane);
    values[lane] = value;
    __syncthreads();

    // Each comparator writes both endpoints. No atomics or unstable rank ties.
    for (u32 width = 2; width <= chunk; width <<= 1) {
        for (u32 step = width / 2; step; step >>= 1) {
            u32 other = lane ^ step;
            if (lane < other) {
                float a = values[lane], b = values[other];
                if ((lane & width) ? a < b : a > b) {
                    values[lane] = b;
                    values[other] = a;
                    uint8_t pos = position[lane];
                    position[lane] = position[other];
                    position[other] = pos;
                }
            }
            __syncthreads();
        }
    }
    out[index] = values[lane];
    if (order) order[index] = position[lane];
}

u32 domainMask(u32 n) {
    u32 mask = 1;
    while (mask < n - 1) mask = (mask << 1) | 1;
    return mask;
}
} // namespace

void prepare(const Source& src, u32 seed, float* sorted, uint8_t* order,bool grouped) {
    Buffer<uint16_t> raw(src.bf16.size());
    raw.upload(src.bf16.data());
    Buffer<int> invalid(1);
    invalid.zero();
    for (const auto& t : src.tensors) {
        require(t.count && t.count % chunk == 0, "Incomplete chunk in " + t.name);
        scrambleSort<<<t.count / chunk, chunk>>>(raw.p + t.first, sorted + t.first,
            order ? order + t.first : nullptr, t.count,
            domainMask(t.count), hash32(seed ^ t.first), invalid.p,grouped);
        GPU(cudaGetLastError());
    }
    require(!invalid.read()[0], "Non-finite BF16 weight");
}

// Eight local lane indices fit exactly in seven bytes.
void packOrder(const std::string& path, const Buffer<uint8_t>& order) {
    auto h=order.read();
    std::ofstream stream(path,std::ios::binary);
    for (size_t i=0; i<h.size()/8; ++i) {
        uint64_t bits=0;
        for (int j=0; j<8; ++j) bits |= uint64_t(h[8*i+j])<<(7*j);
        std::memcpy(h.data()+7*i,&bits,7);
    }
    stream.write(reinterpret_cast<const char*>(h.data()),h.size()/8*7);
    stream.close();
    require(bool(stream),"Cannot write order map");
}
void unpackOrder(const std::string& path, Buffer<uint8_t>& order) {
    std::vector<uint8_t> h(order.n);
    std::ifstream f(path,std::ios::binary);
    f.read(reinterpret_cast<char*>(h.data()),h.size()/8*7);
    require(f && f.peek()==EOF,"Missing or truncated order map");
    for (size_t i=h.size()/8; i--;) {
        uint64_t bits=0;
        std::memcpy(&bits,h.data()+7*i,7);
        for (int j=0; j<8; ++j) h[8*i+j]=uint8_t((bits>>(7*j))&127);
    }
    for (size_t i=0; i<h.size(); i+=chunk) {
        uint64_t seen[2]={};
        for (int j=0; j<chunk; ++j) {
            int pos=h[i+j];
            seen[pos/64]|=1ull<<(pos%64);
        }
        require((seen[0]&seen[1])==UINT64_MAX,"Invalid rank permutation");
    }
    order.upload(h.data());
}

namespace {
__device__ uint16_t roundBF(float x) { return __bfloat16_as_ushort(__float2bfloat16_rn(x)); }
__device__ float fromBF(uint16_t x) { return __uint_as_float(u32(x)<<16); }

// 64 packed bytes, BF16 step, then two BF16 exceptions in ascending rank order.
// Code 15 marks each exception. The other codes are signed residuals plus 7.
__global__ void quantize(const float* exact, const float* predicted, uint8_t* data) {
    int row=blockIdx.x, i=threadIdx.x, idx=row*chunk+i;
    __shared__ float magnitudes[chunk], step;
    __shared__ int first, second;
    __shared__ uint8_t nibble[chunk];
    uint8_t* bytes=data+row*detailBytes;
    auto* params=reinterpret_cast<uint16_t*>(bytes+64);
    float error=exact[idx]-predicted[idx];
    magnitudes[i]=fabsf(error);
    __syncthreads();
    if (!i) {
        int a=0,b=1;
        if (magnitudes[a]<magnitudes[b]) {a=1;b=0;}
        float third=0;
        for (int j=2;j<chunk;++j) {
            if (magnitudes[j]>magnitudes[b]) {
                third=magnitudes[b];
                b=j;
                if (magnitudes[b]>magnitudes[a]) {int tmp=a;a=b;b=tmp;}
            } else third=fmaxf(third,magnitudes[j]);
        }
        first=min(a,b); second=max(a,b);
        params[0]=roundBF(third/7.f);
        params[1]=roundBF(exact[idx+first]);
        params[2]=roundBF(exact[idx+second]);
        step=fromBF(params[0]);
    }
    __syncthreads();
    nibble[i]=(i==first || i==second) ? 15 : 7+(step>0 ? max(-7,min(7,__float2int_rn(error/step))) : 0);
    __syncthreads();
    if (i<64) bytes[i]=nibble[2*i]|(nibble[2*i+1]<<4);
}

__global__ void inverse(const float* sorted, const uint8_t* order, const uint8_t* detail,
                        uint16_t* raw, u32 size, u32 mask, u32 key, int* bad) {
    int row=blockIdx.x, i=threadIdx.x, idx=row*chunk+i;
    float value=sorted[idx];
    if (detail) {
        const uint8_t* bytes=detail+row*detailBytes;
        auto* params=reinterpret_cast<const uint16_t*>(bytes+64);
        int code=(bytes[i/2]>>(4*(i%2)))&15;
        __shared__ int first, count;
        if (!i) {first=chunk; count=0;}
        __syncthreads();
        if (code==15) {atomicMin(&first,i);atomicAdd(&count,1);}
        __syncthreads();
        if (count!=2) atomicExch(bad,1);
        if (code==15) value=fromBF(params[i==first ? 1 : 2]);
        else value+=(code-7)*fromBF(params[0]);
    }
    u32 lane=order ? order[idx] : i;
    u32 dest=permute(row*chunk+lane,size,mask,key);
    uint16_t bf=roundBF(value);
    if (!isfinite(fromBF(bf))) atomicExch(bad,1);
    raw[dest]=bf;
}
} // namespace

void makeDetails(const float* original, const float* prediction, int rows, uint8_t* detail) {
    quantize<<<rows,chunk>>>(original,prediction,detail);
    GPU(cudaGetLastError());
}
void scatter(Source& s,u32 seed,const float* sorted,const uint8_t* order,const uint8_t* detail) {
    Buffer<uint16_t> result(s.bf16.size());
    Buffer<int> bad(1);bad.zero();
    for (const auto& t:s.tensors) {
        inverse<<<t.count/chunk,chunk>>>(sorted+t.first,order ? order+t.first : nullptr,
            detail ? detail+(t.first/chunk)*detailBytes : nullptr,result.p+t.first,
            t.count,domainMask(t.count),hash32(seed^t.first),bad.p);
        GPU(cudaGetLastError());
    }
    require(!bad.read()[0],"Invalid residual stream or nonfinite weights");
    GPU(cudaMemcpy(s.bf16.data(),result.p,result.n*sizeof(uint16_t),cudaMemcpyDeviceToHost));
}

void testData() {
    Source s;
    s.tensors = {{"a", 0, 7*chunk}, {"b", 7*chunk, 4*chunk}};
    for (int i = 0; i < 11*chunk; ++i) {
        float f = (i % 63 - 31) / 512.f;
        u32 bits;
        std::memcpy(&bits, &f, sizeof(bits));
        s.bf16.push_back(uint16_t(bits >> 16));
    }
    Buffer<float> gpu(s.bf16.size());
    Buffer<uint8_t> order(s.bf16.size());
    prepare(s, 42, gpu.p, order.p);
    Source restored=s;
    std::fill(restored.bf16.begin(),restored.bf16.end(),0);
    scatter(restored,42,gpu.p,order.p,nullptr);
    require(restored.bf16==s.bf16,"Sort inversion failed");
    auto h = gpu.read();
    for (const auto& t : s.tensors) {
        std::vector<int> hits(t.count);
        for (u32 j = 0; j < t.count; j += chunk) {
            std::vector<float> ref;
            for (int k = 0; k < chunk; ++k) {
                u32 i = permute(j+k, t.count, domainMask(t.count), hash32(42 ^ t.first));
                require(++hits[i] == 1, "Repeated index");
                u32 bits = u32(s.bf16[t.first+i]) << 16;
                float value;
                std::memcpy(&value, &bits, sizeof(value));
                ref.push_back(value);
            }
            std::sort(ref.begin(), ref.end());
            for (int k = 0; k < chunk; ++k) {
                int pos = t.first+j+k;
                require(std::abs(float(h[pos])-ref[k]) < 0.001f, "GPU/CPU sort mismatch");
                if (k) require(float(h[pos]) >= float(h[pos-1]), "Decreasing ranks");
            }
        }
    }
    prepare(s, 43, gpu.p,nullptr);
    auto other = gpu.read();
    require(std::memcmp(h.data(), other.data(), h.size()*sizeof(float)) != 0,
            "Scramble has no effect after sorting");
    s.bf16[0] = 0x7fc0;
    bool rejected = false;
    try { prepare(s, 42, gpu.p,nullptr); } catch (const std::runtime_error&) { rejected = true; }
    require(rejected, "Accepted NaN");
    std::cout << "PASS permutation, cross-chunk scrambling, sorted ranks and BF16 validation\n";
}
} // namespace sr
