#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace sr {
constexpr int chunk = 128, lanes = 16, hidden = 128;
constexpr int maxTicks = chunk / lanes, outputs = 16, batch = 1024;
using u32 = uint32_t;

struct Options {
    std::string command, input = "models/qwen2.5-0.5b-instruct.safetensors";
    std::string dir = "out/learned", image, mode = "ordered", allocation, targets, donor, network;
    int steps = 8000, ticks = 8, width = 1920, height = 1200, frames = 1;
    u32 seed = 42;
    float angle = 0, exposure = 1, zoom = 1;
    bool controls = false, tensorColors = false, distilled = false, compare = false;
    bool exportCells = false, head = false, errorMap = false, adapter = false, features = false;
    int pass=0, block=-1, projection=-1, axis=0;
    bool atlas=false;
    float time=.5f;
    float quantum = 0.00036f;
};
struct Camera {
    float yaw, pitch, zoom, phase;
    int pass=0, block=-1;
    bool atlas=false, step=false, flow=false;
    float time=.5f;
    u32 matches=0, gains=0, losses=0;
    bool training=false;
};
using Frame = std::function<std::vector<unsigned char>(Camera)>;
void view(const Options&, Camera, const Frame&);
struct Tensor {
    std::string name;
    u32 first, count;
    bool vector = false;
    u32 columns = 0;
};
struct Source {
    std::vector<Tensor> tensors;
    std::vector<uint16_t> bf16;
};
inline void check(cudaError_t code, const char* operation) {
    if (code != cudaSuccess)
        throw std::runtime_error(std::string(operation) + " failed: " + cudaGetErrorString(code));
}
#define GPU(call) ::sr::check((call), #call)

template<class T> struct Buffer {
    T* p = nullptr;
    size_t n;
    explicit Buffer(size_t count) : n(count) { GPU(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { if (p) cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void zero() { GPU(cudaMemset(p, 0, n * sizeof(T))); }
    void upload(const T* from) { GPU(cudaMemcpy(p, from, n * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> read() const {
        std::vector<T> host(n);
        GPU(cudaMemcpy(host.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }
};

__host__ __device__ inline u32 hash32(u32 x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
inline void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
// A point consists solely of three FP16 coordinates. One point per chunk.
constexpr int xyz = 3, detailBytes = 70;
void prepare(const Source&, u32 seed, float* sorted, uint8_t* order, bool grouped=false);
void trainDonor(const Options&,const Source&);
void encodeModel(const Options&, const float* sorted, int rows, half* points);
void fitNeuron(const Options&,const Source&,Source* targets=nullptr);
std::vector<u32> matchSigns(const uint16_t* current,const uint16_t* previous,u32 rows,u32 columns);
void readParent(const Options&,Source&);
void readNeuron(const Options&,Source&,u32 seed);
void foldAdapter(const Options&,Source&);
void exportSpikes(const Options&,const Source&);
void traceChannels(const Options&, const Source&, const Source&);
std::vector<u32> spikeKeys(const Options&,const Source&,std::vector<half>* coordinates=nullptr);
inline bool neuronMode(const std::string& name){
    return name=="neuron" || name=="pulse" || name=="direct" || name=="static" || name=="bits" || name=="local" || name=="rate" || name=="tuned";
}
void packOrder(const std::string&, const Buffer<uint8_t>&);
void unpackOrder(const std::string&, Buffer<uint8_t>&);
void makeDetails(const float* original, const float* prediction, int rows, uint8_t* detail);
void saveExact(const std::string&,const float* original,const float* prediction,size_t count);
void loadExact(const std::string&,float* prediction,size_t count);
void testCodec();
void scatter(Source&, u32 seed, const float* sorted, const uint8_t* order, const uint8_t* detail);
void train(const Options&, const float* sorted, int rows, half* points);
void decode(const Options&, const half* points, int rows, float* sorted);
void fitPair(const Options&,const float* sorted,const uint8_t* order,int rows,half* points);
void readPair(const Options&,int rows,float* lanes);
bool pairMode(const std::string& mode);
bool spatialMode(const std::string& mode);
void fitSpatial(const Options&,const Source&,const Buffer<float>&,const Buffer<uint8_t>&,const Buffer<half>&);
void readSpatial(const Options&,const Source&,Buffer<float>&);
struct Allocation {
    std::vector<half> centers;
    std::vector<float> rates;
};
Allocation readAllocation(const Options&,int rows);
std::vector<uint8_t> categories(const std::string& dir, int rows);
void testData();
void testNetwork();
void drawDebug(const Options&);
void labelDebug(const Options&, Camera, int donor, bool agreement, const u32 scores[][3], std::vector<unsigned char>&);
void draw(const Options&, const half* points, int chunks,const half* orderPoints=nullptr);
void writePng(const std::string&, int width, int height, const unsigned char*);
} // namespace sr
