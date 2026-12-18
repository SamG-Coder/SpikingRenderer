// Included by render.cu. Both panels share a single accumulation buffer,
// giving every channel exactly the same coverage and depth in either pass.
namespace {
constexpr int slices=32;
struct Channel {
    float x,y,z,layer,projection,axis,narrow,wide,gain,harm,load,step;
};
static_assert(sizeof(Channel)==12*sizeof(float));
struct Sample {
    Channel c;
    int bin, index;
};

__device__ float2 diagnostic(Channel c,int pass) {
    if (pass==1) return make_float2(c.narrow,c.wide);
    if (pass==4) return make_float2(c.wide,c.step);
    float g=fmaxf(c.gain,0.f),h=fmaxf(c.harm,0.f);
    if (pass==2) return make_float2(g,h);
    // Measure overlap BEFORE projection. Unrelated channels falling on the
    // same pixel cannot create an apparent conflict.
    return make_float2(fminf(g,h),c.load);
}

__device__ void accumulate(float4& cell,float2 signal,float w) {
    atomicAdd(&cell.x,signal.x*w);
    atomicAdd(&cell.y,signal.y*w);
    atomicAdd(&cell.z,w);
}

// The flow stream contains measured positions at nine blend fractions.
// Interpolate only for display. Each segment keeps its measured velocity.
__global__ void captureChannels(const Sample* points,int count,Camera cam,Level field,
                                const half* trace,const half* training,int stride,float3 origin,float scale3d) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    // Integrate a short, trailing shutter along the measured paths. Sample
    // the head exactly and keep visibility low at the end of each streak.
    float shutter=1.f;
    Sample p=points[i];
    Channel c=p.c;
    if (cam.block>=0 && c.layer!=cam.block) return;
    float2 signal=diagnostic(c,cam.pass);
    if (cam.pass==5) {
        float time=fmaxf(0.f,8*cam.time-.105f*blockIdx.y);
        shutter=expf(-.65f*blockIdx.y);
        int k=min(7,int(time));
        const half* a=trace+(k*stride+p.index)*5;
        const half* b=a+stride*5;
        float w=time-k;
        c.x=((1-w)*float(a[0])+w*float(b[0])-origin.x)*scale3d;
        c.y=((1-w)*float(a[1])+w*float(b[1])-origin.y)*scale3d;
        c.z=((1-w)*float(a[2])+w*float(b[2])-origin.z)*scale3d;
        signal=make_float2((1-w)*float(a[3])+w*float(b[3]),(1-w)*float(a[4])+w*float(b[4]));
    }
    if (cam.pass>=6) {
        const half* row=training+p.index*8;
        if (cam.pass!=7) {
            // History and transfer compare gradients at learned coordinates.
            c.x=(float(row[0])-origin.x)*scale3d;
            c.y=(float(row[1])-origin.y)*scale3d;
            c.z=(float(row[2])-origin.z)*scale3d;
            int fieldOffset=cam.pass==6 ? 4 : 6;
            signal=make_float2(float(row[fieldOffset]),float(row[fieldOffset+1]));
        } else {
            // Compare alternative cell memberships at the same base point.
            signal=make_float2(float(row[3]),float(row[4]));
        }
    }
    if (cam.atlas) {
        accumulate(field.data[p.bin],signal,1.f);
        return;
    }
    float u=c.x*cosf(cam.yaw)-c.z*sinf(cam.yaw);
    float d=c.x*sinf(cam.yaw)+c.z*cosf(cam.yaw);
    float v=c.y*cosf(cam.pitch)-d*sinf(cam.pitch);
    float scale=fminf(.45f*field.w,.37f*field.h)*cam.zoom;
    float x=field.w*.5f+scale*u, y=field.h*.532f-scale*v;
    float sigma=fmaxf(.85f,field.w*.00155f);
    int r=int(ceilf(2.8f*sigma));
    if (x < -r || y < -r || x>=field.w+r || y>=field.h+r) return;
    for (int j=max(0,int(y)-r); j<=min(field.h-1,int(y)+r); ++j)
        for (int k=max(0,int(x)-r); k<=min(field.w-1,int(x)+r); ++k) {
            float dx=k+.5f-x, dy=j+.5f-y;
            float w=expf(-.5f*(dx*dx+dy*dy)/(sigma*sigma));
            accumulate(field.data[j*field.w+k],signal,w*shutter);
        }
}

__device__ float3 tint(float3 a,float3 b,float t) {
    return make_float3(a.x+t*(b.x-a.x),a.y+t*(b.y-a.y),a.z+t*(b.z-a.z));
}
__device__ float3 palette(float t,int pass,bool right) {
    float3 low=make_float3(22,37,63),mid=make_float3(30,180,206),high=make_float3(255,226,130);
    if (pass==2) {
        mid=right ? make_float3(215,78,66) : make_float3(12,162,156);
        high=right ? make_float3(255,214,137) : make_float3(181,255,211);
    }
    if (pass==3) {
        mid=right ? make_float3(66,125,207) : make_float3(158,85,201);
        high=right ? make_float3(164,241,255) : make_float3(255,190,222);
    }
    if (pass>=6) {
        low=make_float3(18,89,111);
        mid=make_float3(47,198,174);
        high=make_float3(255,142,83);
    }
    if (pass==5 && right) {
        mid=make_float3(101,62,159);
        high=make_float3(255,186,131);
    }
    t=saturate(t);
    return t<.5f ? tint(low,mid,2*t) : tint(mid,high,2*t-1);
}

__global__ void resolveChannels(Level field,unsigned char* rgb,int width,Camera cam,
                                float exposure,int projection) {
    int x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y;
    if (x>=width || y>=field.h) return;
    bool right=x>=field.w;
    int col=x%field.w;
    float u=(col+.5f)/field.w,v=(y+.5f)/field.h;
    float3 bg=make_float3(8,15,28),color=bg;
    float4 px={};
    if (cam.atlas) {
        // One line per block, 32 equal channel-index intervals per matrix.
        float line=(v-.186f)/.714f*(cam.block<0 ? 24 : 1);
        int groups=projection<0 ? 3 : 1;
        float group=(u-.071f)/.9f*groups;
        int idx=int(group);
        float f=(group-idx-.018f)/.964f;
        if (line>=0 && line<(cam.block<0 ? 24 : 1) && group>=0 && idx<groups &&
            f>=0 && f<1 && line-int(line)<.93f) {
            int layer=cam.block<0 ? int(line) : cam.block;
            int kind=projection<0 ? idx : projection;
            px=field.data[(layer*3+kind)*slices+int(f*slices)];
        }
    } else if (v>.171f && v<(cam.pass==5 ? .766f : .917f)) px=field.data[y*field.w+col];
    if (px.z>0) {
        float mean=(right ? px.y : px.x)/px.z;
        float t;
        if (cam.pass==1 || cam.pass==4) t=mean*exposure/.08f;
        else if (cam.pass>=5) t=mean;
        else if (cam.pass==3 && right) t=(mean-30.f)/6.f;
        else t=log1pf(mean*exposure*50000.f)/logf(13.f);
        // Coverage fades the edges of splats only. Density and additive
        // bloom must not change the encoded channel mean.
        color=tint(bg,palette(t,cam.pass,right),cam.atlas ? 1.f : saturate(1.7f*px.z));
    }
    if (u>.071f && u<.35f && v>.946f && v<.962f)
        color=palette((u-.071f)/.279f,cam.pass,right);
    if (col==0 && right && v>.078f && v<.968f) color=make_float3(39,55,76);
    int b=(y*width+x)*3;
    rgb[b]=static_cast<unsigned char>(color.x+.5f);
    rgb[b+1]=static_cast<unsigned char>(color.y+.5f);
    rgb[b+2]=static_cast<unsigned char>(color.z+.5f);
}
} // namespace

void drawDebug(const Options& o) {
    std::ifstream in(o.dir+"/channels.bin",std::ios::binary);
    u32 h[5]={};
    in.read(reinterpret_cast<char*>(h),sizeof(h));
    require(in && h[0]==0x31445253 && h[1] && h[1]<=1000000 && (h[2]==11 || h[2]==12) &&
            (h[3]==14 || h[3]==32) && h[4]<=1,"Bad channel header. Run tools/render_probe.py first.");
    bool step=h[2]==12;
    require(step || o.pass!=4,"The step view requires a half-rate control from tools/render_report.py");
    std::vector<Channel> data(h[1]);
    std::vector<float> raw(h[1]*h[2]);
    in.read(reinterpret_cast<char*>(raw.data()),sizeof(float)*raw.size());
    require(in && in.peek()==EOF,"Wrong channel file size");
    for (size_t i=0;i<data.size();++i)
        std::memcpy(&data[i],raw.data()+i*h[2],sizeof(float)*h[2]);
    int counts[144]={},used[144]={};
    auto group=[](const Channel& p){return int((p.layer*3+p.projection)*2+p.axis);};
    // Keep the same camera when filtering a block or projection, or when
    // opening a compact row-only capture instead of the full diagnostic.
    double x=0,y=0,z=0;
    int selected=0;
    for (auto p:data) {
        for (float f:{p.x,p.y,p.z,p.narrow,p.wide,p.gain,p.harm,p.load,p.step})
            require(std::isfinite(f) && std::abs(f)<=65536,"Bad channel value");
        require(p.layer>=0 && p.layer<24 && p.layer==std::floor(p.layer) &&
                p.projection>=0 && p.projection<3 && p.projection==std::floor(p.projection) &&
                (p.axis==0 || p.axis==1) && p.narrow>=0 && p.wide>=0 && p.load>=1 && p.step>=0,"Bad channel metadata");
        if (p.axis!=o.axis) continue;
        ++selected;
        ++counts[group(p)];
        x+=p.x; y+=p.y; z+=p.z;
    }
    require(selected>0,"Capture does not contain this channel axis");
    x/=selected; y/=selected; z/=selected;
    std::vector<float> radii;
    for (auto& p:data) {
        if (p.axis!=o.axis) continue;
        p.x-=float(x); p.y-=float(y); p.z-=float(z);
        radii.push_back(std::sqrt(p.x*p.x+p.y*p.y+p.z*p.z));
    }
    auto bound=radii.begin()+size_t(radii.size()*.995);
    std::nth_element(radii.begin(),bound,radii.end());
    float scale=1.f/std::max(*bound,1.e-10f);
    std::vector<Sample> samples;
    bool any=false;
    for (int i=0;i<int(data.size());++i) {
        auto p=data[i];
        if (p.axis!=o.axis || (o.projection>=0 && p.projection!=o.projection)) continue;
        if (o.block<0 || p.layer==o.block) any=true;
        int g=group(p), bin=used[g]++*slices/counts[g];
        p.x*=scale; p.y*=scale; p.z*=scale;
        samples.push_back({p,(g/2)*slices+bin,i});
    }
    require(any,"No channels for this selection");
    std::cout<<"Captured "<<samples.size()<<" channels | "<<h[3]<<"B | "<<(o.pass==8?"transfer":o.pass>=6?"training":h[4]?"donor validation":"text validation")<<"\n";
    std::ifstream motion(o.dir+"/flow.bin",std::ios::binary);
    // Still images for other passes are independent of the motion sidecar.
    // This lets render_report refresh channels before render_flow refreshes tracks.
    bool flow=bool(motion) && (o.pass==5 || o.command=="view");
    require(flow || o.pass!=5,"Missing flow.bin, run tools/render_flow.py");
    Buffer<half> trace(flow ? data.size()*9*5 : 1);
    u32 scores[9][3]={};
    auto verifyHeader=[&](std::istream& file,u32 magic) {
        u32 header[4]={};
        file.read(reinterpret_cast<char*>(header),sizeof(header));
        u32 checksum=2166136261u;
        auto bytes=reinterpret_cast<const unsigned char*>(raw.data());
        for(size_t i=0;i<raw.size()*4;++i) checksum=(checksum^bytes[i])*16777619u;
        require(file && header[0]==magic && header[1]==h[1] && header[2]==h[3] &&
                header[3]==checksum && step,"Diagnostic sidecar and channels differ");
    };
    if (flow) {
        verifyHeader(motion,0x31465253);
        motion.read(reinterpret_cast<char*>(scores),sizeof(scores));
        std::vector<half> frames(trace.n);
        motion.read(reinterpret_cast<char*>(frames.data()),trace.n*sizeof(half));
        require(motion && motion.peek()==EOF,"Invalid motion stream length");
        for(size_t i=0;i<trace.n;++i) {
            float v=float(frames[i]);
            require(std::isfinite(v) && (i%5<3 || (v>=0 && (i%5==3 || v<=1))),"Invalid frame");
        }
        trace.upload(frames.data());
    }
    std::ifstream history(o.dir+"/history.bin",std::ios::binary);
    bool trained=bool(history) && (o.pass>=6 || o.command=="view");
    require(trained || o.pass<6,"Missing history.bin, run tools/history_report.py");
    Buffer<half> training(trained ? data.size()*8 : 1);
    if (trained) {
        verifyHeader(history,0x31485253); // SRH1
        std::vector<half> field(training.n);
        history.read(reinterpret_cast<char*>(field.data()),training.n*sizeof(half));
        require(history && history.peek()==EOF,"Invalid history stream length");
        for(size_t i=0;i<field.size();++i) {
            float v=float(field[i]);
            require(std::isfinite(v) && (i%8<3 || (v>=0 && v<=1)),"Invalid gradient field");
        }
        training.upload(field.data());
    }
    Buffer<Sample> points(samples.size());
    points.upload(samples.data());
    // Round up to keep the extra column of an odd-width image in bounds.
    int w=(o.width+1)/2;
    Buffer<float4> sums(w*o.height);
    Buffer<unsigned char> rgb(o.width*o.height*3);
    auto render=[&](Camera cam) {
        sums.zero();
        Level field{sums.p,w,o.height};
        int snap=int(std::round(cam.time*8));
        cam.matches=scores[snap][0]; cam.gains=scores[snap][1]; cam.losses=scores[snap][2];
        dim3 grid(unsigned((points.n+255)/256),cam.pass==5 && !cam.atlas ? 7 : 1);
        captureChannels<<<grid,256>>>(points.p,int(points.n),cam,field,
            trace.p,training.p,int(data.size()),make_float3(float(x),float(y),float(z)),scale);
        resolveChannels<<<dim3((o.width+15)/16,(o.height+15)/16),dim3(16,16)>>>(
            field,rgb.p,o.width,cam,o.exposure,o.projection);
        GPU(cudaGetLastError());
        auto host=rgb.read();
        labelDebug(o,cam,int(h[3]),h[4]!=0,scores,host);
        return host;
    };
    Camera initial{tau*o.angle/360.f,.52f,o.zoom,0.f,o.pass,o.block,o.atlas,step,flow,o.time};
    initial.training=trained;
    presentFrames(o,initial,render);
}
