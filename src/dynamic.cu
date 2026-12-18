// Causal spatial readout. A thread owns one channel in one independent window.
// All buffers, including the stream, belong to the caller.
#include <cuda_runtime.h>

namespace {
__global__ void motion(const float* x, const int* links, int steps, int width,
                       int mode, float* pulse, float* carry, float* shift) {
    const int c = blockIdx.x*blockDim.x+threadIdx.x;
    if (c >= width) return;
    float voltage = 0, last = 0;
    int first = blockIdx.y*steps*width;
    for (int t=0; t<steps; ++t) {
        int row = first+t*width;
        float a = x[row+c], sum = 0, weights = 0;
        #pragma unroll
        for (int k=0; k<4; ++k) {
            int j = links[c*4+k];
            if (j < 0 || j >= width) continue;
            float delta = x[row+j]-a;
            float w = mode == 0 ? 1.f : 1.f/(1.f+delta*delta);
            sum += w*delta;
            weights += w;
        }
        float move = .5f*sum/fmaxf(weights, 1.e-6f);
        float drive = a+move;
        bool keep = t && mode >= 2 && (mode == 2 || fabsf(drive-last) <= 1.f);
        voltage = drive+(keep ? .75f*voltage : 0.f);
        float out = voltage >= .8f ? 1.f : (voltage <= -.8f ? -1.f : 0.f);
        if (out != 0) voltage = 0;
        pulse[row+c] = out;
        carry[row+c] = keep ? 1.f : 0.f;
        shift[row+c] = move;
        last = drive;
    }
}
}

#ifdef _WIN32
#define SR_EXPORT __declspec(dllexport)
#else
#define SR_EXPORT __attribute__((visibility("default")))
#endif
extern "C" SR_EXPORT int sr_motion(const float* x, const int* links, int count,
                                    int steps, int width, int mode, float* pulse,
                                    float* carry, float* shift, cudaStream_t stream) {
    if (!x || !links || !pulse || !carry || !shift || count<1 || count>65535 ||
        steps<1 || steps>128 || width<1 || width>65536 || mode<0 || mode>3 ||
        static_cast<long long>(count)*steps*width>2147483647) return cudaErrorInvalidValue;
    motion<<<dim3((width+127)/128,count),128,0,stream>>>(x,links,steps,width,mode,pulse,carry,shift);
    return cudaGetLastError();
}
