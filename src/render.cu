#include "common.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace sr {
namespace {
constexpr float tau=6.28318530718f;
struct Field { float x,y,z,r,g,b,power; };
struct Level { float4* data; int w,h; };
constexpr int octaves=7;
struct Pyramid { Level level[octaves]; };

__device__ float random01(u32 id) { return float(hash32(id)>>8)*(1.f/16777216); }
__device__ float saturate(float x) { return fminf(1.f,fmaxf(0.f,x)); }

// Only one translation and uniform magnification for the entire cloud.
// Colors encode the direction in the learned coordinate system.
__global__ void buildField(const half* points,Field* field,int rows,float3 center,float factor,
                           const uint8_t* labels) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=rows) return;
    float x=(__half2float(points[3*i])-center.x)*factor;
    float y=(__half2float(points[3*i+1])-center.y)*factor;
    float z=(__half2float(points[3*i+2])-center.z)*factor;
    float distance=sqrtf(x*x+y*y+z*z);
    float angle=atan2f(y,x)+0.35f*z;
    float red=0.02f+1.15f*powf(0.5f+0.5f*cosf(angle),3.f);
    float green=0.09f+0.62f*powf(0.5f+0.5f*cosf(angle-2.25f),2.f);
    float blue=0.03f+1.20f*powf(0.5f+0.5f*cosf(angle-3.65f),3.f);
    if (labels) {
        // Up/down, embedding, gate, attention, one-dimensional tensors.
        const float3 palette[]={{0.024f,0.22f,1.25f},{1.55f,0.32f,0.025f},
                                {0.018f,0.95f,0.73f},{1.05f,0.07f,0.85f},{1.f,1.f,1.f}};
        float3 c=palette[labels[i]];
        red=c.x;green=c.y;blue=c.z;
    }
    float power=0.003f+0.26f*distance*distance;
    field[i]={x,y,z,red,green,blue,power};
}

__global__ void paintRates(Field* field,const float* rates,int rows,int total,float target) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=total) return;
    auto& f=field[i];
    if(rates[i]<0) { f.power=0;return; }
    float t=target==-2.f ? saturate((rates[i]-1.f)/2.75f) : target<0 ? saturate(sqrtf(rates[i]/0.20f)) : saturate((rates[i]-target+0.85f)/2.f);
    f.r=0.012f+2.3f*t*t*t;
    f.g=0.085f+0.68f*t;
    f.b=0.015f+1.3f*(1.f-t)*(1.f-t);
    if(i>=rows) {
        f.r+=0.15f;f.g+=0.15f;f.b+=0.15f;
        f.power=200.f;
    } else f.power*=0.48f;
}

__global__ void splat(const Field* field, int rows, Level image, Camera camera,int left,int width) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=rows) return;
    Field f=field[i];
    float yaw=camera.yaw, pitch=camera.pitch;
    float x=f.x*cosf(yaw)-f.z*sinf(yaw);
    float z=f.z*cosf(yaw)+f.x*sinf(yaw);
    constexpr float roll=-0.23f;
    float y=f.y*cosf(pitch)-z*sinf(pitch);
    float depth=f.y*sinf(pitch)+z*cosf(pitch);
    if (depth>=4.5f) return;
    float zoom=5.5f/(5.5f-depth);
    float scale=fminf(width/3.9f,image.h/2.65f)*zoom*camera.zoom;
    float px=width*0.5f+scale*(x*cosf(roll)-y*sinf(roll));
    float py=image.h*0.5f-scale*(y*cosf(roll)+x*sinf(roll));
    if (px < -5 || py < -5 || px>=width+5 || py>=image.h+5) return;

    float size=image.h/1200.f;
    float sigma=fmaxf(0.52f,size*(0.46f+0.09f*fabsf(depth-0.35f)+0.35f*saturate(f.power)));
    if(f.power==200.f) sigma=fmaxf(1.1f,size*2.4f);
    int radius=min(8,int(ceilf(2.3f*sigma)));
    float weight=size*size*zoom*zoom*f.power/(tau*sigma*sigma);
    for (int j=-radius;j<=radius;++j) for (int k=-radius;k<=radius;++k) {
        int ix=int(floorf(px))+k, iy=int(floorf(py))+j;
        if (unsigned(ix)>=unsigned(width) || unsigned(iy)>=unsigned(image.h)) continue;
        float dx=ix+0.5f-px, dy=iy+0.5f-py;
        float value=weight*__expf(-0.5f*(dx*dx+dy*dy)/(sigma*sigma));
        float4* pixel=image.data+iy*image.w+ix+left;
        atomicAdd(&pixel->x,f.r*value);
        atomicAdd(&pixel->y,f.g*value);
        atomicAdd(&pixel->z,f.b*value);
    }
}

__device__ float4 texel(Level l, int x, int y) {
    return l.data[min(l.h-1,max(0,y))*l.w+min(l.w-1,max(0,x))];
}
__device__ float4 mix(float4 a,float4 b,float t) {
    return make_float4(a.x+t*(b.x-a.x),a.y+t*(b.y-a.y),a.z+t*(b.z-a.z),0);
}
__global__ void shrink(Level from, Level to) {
    int x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y;
    if (x>=to.w || y>=to.h) return;
    float4 sum = make_float4(0,0,0,0);
    for (int j=-1;j<=2;++j) for (int i=-1;i<=2;++i) {
        float w=(i==0 || i==1 ? 0.375f : 0.125f)*(j==0 || j==1 ? 0.375f : 0.125f);
        float4 p=texel(from,x*2+i,y*2+j);
        sum.x+=w*p.x; sum.y+=w*p.y; sum.z+=w*p.z;
    }
    to.data[y*to.w+x]=sum;
}
__device__ float4 sample(Level l, float x,float y) {
    int i=int(floorf(x)), j=int(floorf(y));
    return mix(mix(texel(l,i,j),texel(l,i+1,j),x-i),
               mix(texel(l,i,j+1),texel(l,i+1,j+1),x-i),y-j);
}
__device__ unsigned char display(float x,float dither) {
    return (unsigned char)(255.f*saturate(powf(1.f-expf(-x),0.57f)+dither));
}

__global__ void develop(Pyramid pyr, unsigned char* rgb, float exposure,bool compare) {
    int x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y;
    Level base=pyr.level[0];
    if (x>=base.w || y>=base.h) return;
    float4 color=texel(base,x,y);
    for (int i=1;i<octaves;++i) {
        float4 glow=sample(pyr.level[i],(x+0.5f)/(1<<i)-0.5f,(y+0.5f)/(1<<i)-0.5f);
        float weight=0.05f+0.024f*i;
        color.x+=weight*glow.x; color.y+=weight*glow.y; color.z+=weight*glow.z;
    }
    float u=(x+0.5f)/base.w-0.5f, v=(y+0.5f)/base.h-0.5f;
    if(compare) u=2.f*u+(u<0.f ? 0.5f : -0.5f);
    float vignette=1.f-1.35f*(u*u+v*v);
    float e=exposure*vignette;
    int i=y*base.w+x;
    float dither=(random01(i)-0.5f)/255.f;
    rgb[3*i]   = display(e*color.x+vignette*0.00016f,dither);
    rgb[3*i+1] = display(e*color.y+vignette*0.00037f,dither);
    rgb[3*i+2] = display(e*color.z+vignette*0.00125f,dither);
}
} // namespace

static void projectCloud(const Options& o,const half* points,int rows,Field* field,const char* name,
                         const Allocation* allocation=nullptr) {
    std::vector<half> host(size_t(rows)*xyz);
    GPU(cudaMemcpy(host.data(),points,host.size()*sizeof(half),cudaMemcpyDeviceToHost));
    double means[3]={};
    for (size_t i=0;i<host.size();++i) {
        float f=__half2float(host[i]);
        require(std::isfinite(f),"Nonfinite point");
        means[i%3]+=f;
    }
    float3 center=make_float3(float(means[0]/rows),float(means[1]/rows),float(means[2]/rows));
    std::vector<float> radius(rows);
    for(int i=0;i<rows;++i) {
        float x=float(host[3*i])-center.x,y=float(host[3*i+1])-center.y,z=float(host[3*i+2])-center.z;
        radius[i]=std::sqrt(x*x+y*y+z*z);
    }
    auto bound=radius.begin()+size_t(rows*0.995);
    std::nth_element(radius.begin(),bound,radius.end());
    float factor=1.45f/std::max(*bound,1.e-10f);
    std::cout<<name<<" mean "<<center.x<<" "<<center.y<<" "<<center.z<<" | radius p99.5 "<<*bound<<std::endl;
    Buffer<uint8_t> labels(o.tensorColors ? rows : 1);
    if (o.tensorColors && !allocation) labels.upload(categories(o.dir,rows).data());
    buildField<<<(rows+255)/256,256>>>(points,field,rows,center,factor,o.tensorColors && !allocation ? labels.p : nullptr);
    if (allocation) {
        int n=int(allocation->centers.size()/xyz);
        if(n) {
            Buffer<half> centers(n*xyz);
            centers.upload(allocation->centers.data());
            buildField<<<(n+255)/256,256>>>(centers.p,field+rows,n,center,factor,nullptr);
        }
        Buffer<float> rates(rows+n);
        rates.upload(allocation->rates.data());
        float target=(o.allocation=="bits" || o.allocation=="rate") ? -2.f : o.allocation=="pulse" ? -1.f : float(o.allocation.back()-'0');
        paintRates<<<(rows+n+255)/256,256>>>(field,rates.p,rows,rows+n,target);
    }
}

static void presentFrames(const Options&,Camera,const Frame&);

void draw(const Options& o,const half* points,int rows,const half* orderPoints) {
    Allocation allocation;
    if ((o.allocation=="bits" || o.allocation=="rate")) {
        std::ifstream file(o.dir+"/"+o.allocation+".errors",std::ios::binary);
        std::vector<uint16_t> errors(rows);
        file.read(reinterpret_cast<char*>(errors.data()),rows*sizeof(uint16_t));
        require(file && file.peek()==EOF,"Run recover with --error-map 1 first");
        allocation.rates.reserve(rows);
        for(auto count:errors) {
            require(count<=16*chunk || count==65535,"Invalid bit map");
            allocation.rates.push_back(count==65535?-1.f:float(count)/chunk);
        }
    } else if (o.allocation=="pulse") {
        std::ifstream file(o.dir+"/pulse.hits",std::ios::binary);
        std::vector<uint8_t> hits(rows);
        file.read(reinterpret_cast<char*>(hits.data()),rows);
        require(file && file.peek()==EOF,"Missing or wrong-sized pulse.hits");
        allocation.rates.reserve(rows);
        for(auto count:hits) {
            require(count<=chunk || count==255,"Invalid hit map");
            allocation.rates.push_back(count==255?-1.f:float(count)/chunk);
        }
    } else if (!o.allocation.empty()) allocation=readAllocation(o,rows);
    int secondRows=rows+int(allocation.centers.size()/xyz);
    Buffer<Field> field(rows),second(orderPoints ? secondRows : 1);
    projectCloud(o,points,rows,field.p,"XYZ");
    if(orderPoints) projectCloud(o,orderPoints,rows,second.p,o.allocation.empty()?"UVW":"Rate",
                                 o.allocation.empty()?nullptr:&allocation);

    Pyramid pyr{};
    size_t pixels=0;
    int w=o.width,h=o.height;
    for (auto& l : pyr.level) {
        l={nullptr,w,h};
        pixels+=size_t(w)*h;
        w=(w+1)/2; h=(h+1)/2;
    }
    Buffer<float4> light(pixels);
    Buffer<unsigned char> rgb(o.width*o.height*3);
    auto cursor=light.p;
    for (auto& l : pyr.level) { l.data=cursor; cursor+=l.w*l.h; }

    auto grid=[](Level l){return dim3((l.w+15)/16,(l.h+15)/16);};
    auto render=[&](Camera camera) {
        light.zero();
        int width=orderPoints ? o.width/2 : o.width;
        splat<<<(rows+255)/256,256>>>(field.p,rows,pyr.level[0],camera,0,width);
        if(orderPoints) splat<<<(secondRows+255)/256,256>>>(second.p,secondRows,pyr.level[0],camera,width,o.width-width);
        for (int i=1;i<octaves;++i)
            shrink<<<grid(pyr.level[i]),dim3(16,16)>>>(pyr.level[i-1],pyr.level[i]);
        develop<<<grid(pyr.level[0]),dim3(16,16)>>>(pyr,rgb.p,o.exposure,orderPoints!=nullptr);
        GPU(cudaGetLastError());
        return rgb.read();
    };
    Camera camera{tau*o.angle/360.f,0.52f,o.zoom,0.f};
    presentFrames(o,camera,render);
}

static void presentFrames(const Options& o,Camera camera,const Frame& render) {
    if (o.command=="view") return view(o,camera,render);
    for (int frame=0;frame<o.frames;++frame) {
        float rotation=tau*frame/o.frames;
        if (camera.pass==5 || camera.pass==9) {
            if (o.frames>1) camera.time=float(frame)/(o.frames-1);
        } else camera.yaw=tau*o.angle/360.f+rotation;
        camera.phase=rotation*4.f;
        std::string file=o.image;
        if (o.frames>1) {
            std::ostringstream suffix;
            suffix << "_" << std::setfill('0') << std::setw(4) << frame << ".png";
            file=std::filesystem::path(o.image).replace_extension().string()+suffix.str();
        }
        auto host=render(camera);
        writePng(file,o.width,o.height,host.data());
        if (frame%30==0 || frame+1==o.frames) std::cout << "Wrote " << file << std::endl;
    }
}
#include "debug.inl"
} // namespace sr
