#include "common.h"
#include <json.hpp>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>

namespace sr {
namespace fs = std::filesystem;
using json = nlohmann::json;
static void parentOf(const fs::path& file) {
    if (file.has_parent_path()) fs::create_directories(file.parent_path());
}
void writePng(const std::string& path, int w, int h, const unsigned char* rgb) {
    parentOf(path);
    require(stbi_write_png(path.c_str(), w, h, 3, rgb, w*3) != 0, "Failed to write " + path);
}

static Source readSource(const std::string& path, std::string& header, bool layout=false) {
    std::ifstream in(path, std::ios::binary);
    require(bool(in), "Cannot read " + path + ". Run fetch-qwen.ps1 or specify --model.");
    uint64_t length = 0, total = fs::file_size(path);
    in.read(reinterpret_cast<char*>(&length), 8);
    require(in && length >= 2 && length <= 100000000 && length+8 <= total, "Bad safetensors header length");
    header.resize(length);
    in.read(header.data(), length);
    auto obj = json::parse(header);
    require(obj.is_object(), "Expected a safetensors JSON object");
    Source result;
    for (const auto& [name,t] : obj.items()) {
        if (name == "__metadata__") continue;
        require(t.at("dtype") == "BF16", "Expected BF16 in " + name);
        auto off = t.at("data_offsets").get<std::vector<uint64_t>>();
        require(off.size()==2 && off[0]%2==0 && off[0]<off[1] && (layout || off[1]<=total-length-8) &&
                off[1]/2 <= INT32_MAX && (off[1]-off[0])%(chunk*2)==0,
                "Bad offsets or incomplete 128-weight chunk in " + name);
        uint64_t count = 1;
        for (uint64_t d : t.at("shape").get<std::vector<uint64_t>>()) {
            require(d>0 && d<=INT32_MAX/count, "Invalid shape in " + name);
            count *= d;
        }
        require(count*2 == off[1]-off[0], "Shape mismatch in " + name);
        result.tensors.push_back({name, u32(off[0]/2), u32(count),t.at("shape").size()==1});
        if(t.at("shape").size()==2) result.tensors.back().columns=t.at("shape")[1].get<u32>();
    }
    std::sort(result.tensors.begin(), result.tensors.end(),
              [](const Tensor& a, const Tensor& b){ return a.first < b.first; });
    uint64_t count = 0;
    for (const auto& t : result.tensors) {
        require(t.first == count, "Overlapping tensors or gap before " + t.name);
        count += t.count;
    }
    require((layout ? total==length+8 : count*2 == total-length-8) && count >= 32*chunk, "Unexpected payload length or too few chunks");
    if (layout) return result;
    result.bf16.resize(count);
    in.read(reinterpret_cast<char*>(result.bf16.data()), count*2);
    require(bool(in), "Short read on " + path);
    return result;
}
// Provenance is used for optional false coloring after the coordinates are frozen.
std::vector<uint8_t> categories(const std::string& dir,int rows) {
    std::string header;
    auto layout=readSource(dir+"/layout.bin",header,true);
    std::vector<uint8_t> labels;
    for (const auto& t:layout.tensors) {
        uint8_t id=0;
        if (t.vector) id=4;
        else if (t.name.find("embed_tokens")!=std::string::npos) id=1;
        else if (t.name.find("gate_proj")!=std::string::npos) id=2;
        else if (t.name.find("self_attn")!=std::string::npos) id=3;
        labels.insert(labels.end(),t.count/chunk,id);
    }
    require(labels.size()==size_t(rows),"Layout and cloud have different sizes");
    return labels;
}

static void writeSource(const std::string& name,const std::string& header,const Source* data=nullptr) {
    uint64_t length=header.size();
    std::ofstream file(name,std::ios::binary);
    file.write(reinterpret_cast<const char*>(&length),8);
    file.write(header.data(),length);
    if (data) file.write(reinterpret_cast<const char*>(data->bf16.data()),data->bf16.size()*2);
    file.close();
    require(bool(file),"Cannot write "+name);
}
template<class T> void writeBlob(const std::string& path,const Buffer<T>& buffer) {
    auto data=buffer.read();
    std::ofstream file(path,std::ios::binary);
    file.write(reinterpret_cast<const char*>(data.data()),data.size()*sizeof(T));
    file.close();
    require(bool(file),"Cannot write "+path);
}
template<class T> void readBlob(const std::string& path,Buffer<T>& buffer) {
    std::ifstream file(path,std::ios::binary);
    std::vector<T> data(buffer.n);
    file.read(reinterpret_cast<char*>(data.data()),data.size()*sizeof(T));
    require(file && file.peek()==EOF,"Missing or wrong-sized "+path);
    buffer.upload(data.data());
}
static void fitModel(const Options& o) {
    std::string header;
    if(!o.donor.empty()) {
        fs::create_directories(o.dir);
        trainDonor(o,readSource(o.donor,header));
    }
    Source src=readSource(o.input,header);
    int rows=int(src.bf16.size()/chunk);
    std::cout<<src.tensors.size()<<" tensors | "<<src.bf16.size()<<" BF16 weights | "<<rows<<" points\n";
    if (o.command=="neuron" || o.command=="hierarchy" || o.command=="rate") {
        fs::create_directories(o.dir);
        writeSource(o.dir+"/layout.bin",header);
        std::ofstream seed(o.dir+"/seed.txt");seed<<o.seed;seed.close();
        std::ofstream vectors(o.dir+"/vectors.bf16",std::ios::binary);
        for (auto& t:src.tensors) if (t.vector)
            vectors.write(reinterpret_cast<const char*>(src.bf16.data()+t.first),2*t.count);
        vectors.close();
        require(seed && vectors,"Cannot write neuron metadata");
        Source targets;
        if (!o.targets.empty()) {
            std::string targetHeader;
            targets=readSource(o.targets,targetHeader);
            require(header==targetHeader,"Target checkpoint layout differs from original");
            for(const auto& t:src.tensors) if(t.vector)
                require(std::equal(src.bf16.begin()+t.first,src.bf16.begin()+t.first+t.count,
                                   targets.bf16.begin()+t.first),"Target vectors must match original");
        }
        fitNeuron(o,src,o.targets.empty()?nullptr:&targets);
        return;
    }
    Buffer<float> values(src.bf16.size());
    Buffer<uint8_t> order(src.bf16.size());
    prepare(src,o.seed,values.p,order.p);
    // Verify all permutation and sort metadata before discarding the source.
    Source control;
    control.tensors=src.tensors;control.bf16.resize(src.bf16.size());
    scatter(control,o.seed,values.p,order.p,nullptr);
    require(control.bf16==src.bf16,"Lossless permutation check failed");
    std::cout<<"PASS exact BF16 order reversal before encoding"<<std::endl;
    control={};
    fs::create_directories(o.dir);
    std::ofstream vectors(o.dir+"/vectors.bf16",std::ios::binary);
    for (const auto& t:src.tensors) if (t.vector)
        vectors.write(reinterpret_cast<const char*>(src.bf16.data()+t.first),2*t.count);
    vectors.close();
    require(bool(vectors),"Vector sidecar write failed");
    src.bf16.clear();
    src.bf16.shrink_to_fit();
    Buffer<half> points(size_t(rows)*xyz);
    train(o,values.p,rows,points.p);
    writeBlob(o.dir+"/xyz.fp16",points);
    writeSource(o.dir+"/layout.bin",header);
    std::ofstream seed(o.dir+"/seed.txt"); seed<<o.seed; seed.close();
    require(bool(seed),"Could not write seed");
    if (o.command=="adaptive") {
        fitSpatial(o,src,values,order,points);
        draw(o,points.p,rows);
        return;
    }
    if (o.command=="pair") {
        fitPair(o,values.p,order.p,rows,points.p);
        return;
    }
    packOrder(o.dir+"/order.u7",order);
    Buffer<float> approximation(values.n);
    decode(o,points.p,rows,approximation.p);
    Buffer<uint8_t> detail(size_t(rows)*detailBytes);
    makeDetails(values.p,approximation.p,rows,detail.p);
    writeBlob(o.dir+"/detail.q4",detail);
    saveExact(o.dir+"/exact.rice",values.p,approximation.p,values.n);
    if (o.controls) {
        Options baseline=o;
        baseline.mode="rank";
        decode(baseline,points.p,rows,approximation.p);
        makeDetails(values.p,approximation.p,rows,detail.p);
        writeBlob(o.dir+"/control.q4",detail);
        saveExact(o.dir+"/control.rice",values.p,approximation.p,values.n);
    }
    std::cout<<"Saved point cloud and separate recovery streams in "<<o.dir<<std::endl;
    draw(o,points.p,rows);
}
static void recover(const Options& o) {
    std::string path=o.dir+"/"+o.mode+(o.distilled ? "-kl" : "")+(o.head ? "-head" : "")+(o.adapter ? "-adapter" : "")+".safetensors";
    require(!fs::exists(path) || (!fs::is_symlink(path) && fs::hard_link_count(path)==1 &&
        (!fs::exists(o.input) || !fs::equivalent(path,o.input))),"Refusing to overwrite source or link");
    std::string header;
    auto data=readSource(o.dir+"/layout.bin",header,true);
    const auto& last=data.tensors.back();
    data.bf16.resize(last.first+last.count);
    u32 seed=0;
    if(o.mode!="parent") {
        std::ifstream sf(o.dir+"/seed.txt"); sf>>seed;
        require(bool(sf),"Missing scramble seed");
    }
    int rows=int(data.bf16.size()/chunk);
    if (o.mode=="parent") {
        readParent(o,data);
    } else if (neuronMode(o.mode)) {
        readNeuron(o,data,seed);
    } else if (pairMode(o.mode) || spatialMode(o.mode)) {
        Buffer<float> lanes(size_t(rows)*chunk);
        if (spatialMode(o.mode)) readSpatial(o,data,lanes);
        else readPair(o,rows,lanes.p);
        scatter(data,seed,lanes.p,nullptr,nullptr);
    } else {
        Buffer<half> points(size_t(rows)*xyz);
        bool control=o.mode=="control" || o.mode=="control-exact";
        if (o.mode!="rank" && !control) readBlob(o.dir+"/xyz.fp16",points);
        else points.zero();
        Buffer<float> values(data.bf16.size());
        Options model=o;
        if (control) model.mode="rank";
        decode(model,points.p,rows,values.p);
        Buffer<uint8_t> order(o.mode!="xyz" ? values.n : 1);
        bool corrections=o.mode=="refined" || o.mode=="protected" || o.mode=="control";
        Buffer<uint8_t> detail(corrections ? size_t(rows)*detailBytes : 1);
        if (o.mode!="xyz") unpackOrder(o.dir+"/order.u7",order);
        if (corrections) readBlob(o.dir+(control ? "/control.q4" : "/detail.q4"),detail);
        if (o.mode=="exact" || o.mode=="control-exact")
            loadExact(o.dir+(control ? "/control.rice" : "/exact.rice"),values.p,values.n);
        scatter(data,seed,values.p,o.mode=="xyz" ? nullptr : order.p,corrections ? detail.p : nullptr);
    }
    if (o.mode=="parent" || o.mode=="protected" || o.mode=="control" || pairMode(o.mode) || spatialMode(o.mode) || neuronMode(o.mode)) {
        std::ifstream f(o.dir+(o.distilled ? "/"+o.mode+"-kl.bf16" : "/vectors.bf16"),std::ios::binary);
        for (const auto& t:data.tensors) if (t.vector)
            f.read(reinterpret_cast<char*>(data.bf16.data()+t.first),2*t.count);
        require(f && f.peek()==EOF,"Bad vector sidecar");
    }
    if(o.features) exportSpikes(o,data);
    if(o.adapter) foldAdapter(o,data);
    writeSource(path,header,&data);
    std::cout<<"Recovered "<<data.bf16.size()<<" BF16 entries into "<<path<<std::endl;
}
static void present(const Options& o) {
    if (o.pass) return drawDebug(o);
    auto path=o.dir+"/xyz.fp16";
    auto bytes=fs::file_size(path);
    require(bytes>0 && bytes%(xyz*sizeof(half))==0 && bytes/(xyz*sizeof(half))<=INT32_MAX/chunk,
            "Invalid point file");
    Buffer<half> points(bytes/sizeof(half));
    readBlob(path,points);
    bool paired=o.compare && o.allocation.empty();
    Buffer<half> order(paired ? points.n : 1);
    if (paired) readBlob(o.dir+"/order/xyz.fp16",order);
    draw(o,points.p,int(points.n/xyz),paired ? order.p : (o.compare ? points.p : nullptr));
}

static Options parse(int argc, char** argv) {
    Options o;
    o.command = argc>1 ? argv[1] : "--help";
    if (o.command=="--help" || o.command=="help") return o;
    bool fitting=o.command=="train" || o.command=="pair" || o.command=="adaptive" || o.command=="neuron" || o.command=="hierarchy" || o.command=="rate";
    if(o.command=="neuron") o.dir="out/neuron";
    if(o.command=="hierarchy") o.dir="out/hierarchy";
    if(o.command=="rate") o.dir="out/rate";
    if (o.command=="adaptive") o.dir="out/adaptive";
    if (o.command=="pair") o.dir="out/dual";
    require(o.command=="recover" || o.command=="trace" || fitting || o.command=="render" || o.command=="view" || o.command=="test",
            "Use train, pair, adaptive, neuron, hierarchy, rate, recover, trace, render, view or test");
    if (o.command=="view") {
        o.width=1280; o.height=800; o.zoom=0.84f; o.frames=0;
    }
    bool debugOptions=false;
    std::string pass;
    for (int i=2; i<argc; ++i) {
        std::string key = argv[i];
        require(++i<argc, "Missing value for " + key);
        std::string v = argv[i];
        auto number = [&]() {
            size_t pos = 0;
            double n = std::stod(v, &pos);
            require(pos==v.size() && std::isfinite(n), "Invalid number for " + key);
            return n;
        };
        auto integer = [&](u32 lo, u32 hi) {
            double n = number();
            require(n>=lo && n<=hi && std::floor(n)==n, "Invalid integer for " + key);
            return u32(n);
        };
        if (key=="--model" && (fitting || o.command=="trace")) o.input=v;
        else if(key=="--quantum" && (o.command=="neuron" || o.command=="hierarchy" || o.command=="rate")) o.quantum=float(number());
        else if(key=="--donor" && o.command=="rate") o.donor=v;
        else if(key=="--network" && (o.command=="rate" || o.command=="recover" || o.command=="trace")) {
            require(!v.empty(),"Expected a frozen network path");
            o.network=v;
        }
        else if(key=="--targets" && (o.command=="trace" || o.command=="hierarchy" || o.command=="rate")) o.targets=v;
        else if (key=="--dir") o.dir=v;
        else if (key=="--controls" && fitting) o.controls=integer(0,1)!=0;
        else if (key=="--distilled" && o.command=="recover") o.distilled=integer(0,1)!=0;
        else if (key=="--spike-features" && o.command=="recover") o.features=integer(0,1)!=0;
        else if (key=="--adapter" && o.command=="recover") o.adapter=integer(0,1)!=0;
        else if (key=="--error-map" && o.command=="recover") o.errorMap=integer(0,1)!=0;
        else if (key=="--export-cells" && o.command=="recover") o.exportCells=integer(0,1)!=0;
        else if (key=="--head" && o.command=="recover") o.head=integer(0,1)!=0;
        else if ((o.command=="view" || o.command=="render") &&
                 (key=="--debug" || key=="--block" || key=="--projection" || key=="--axis" || key=="--atlas" || key=="--time")) {
            debugOptions=true;
            if (key=="--debug") {
                require(v=="movement" || v=="impact" || v=="conflict" || v=="step" || v=="flow" ||
                        v=="history" || v=="split" || v=="transfer" || v=="context",
                        "Expected movement, impact, conflict, step, flow, history, split, transfer or context");
                pass=v;
                o.pass=v=="movement" ? 1 : v=="impact" ? 2 : v=="conflict" ? 3 : v=="step" ? 4 :
                       v=="flow" ? 5 : v=="history" ? 6 : v=="split" ? 7 : v=="transfer" ? 8 : 9;
            } else if (key=="--time") {
                double t=number();
                require(t>=0 && t<=1,"Expected --time between 0 and 1");
                o.time=float(t);
            } else if (key=="--block") o.block=integer(0,23);
            else if (key=="--atlas") o.atlas=integer(0,1)!=0;
            else if (key=="--axis") {
                require(v=="row" || v=="column","Expected row or column");
                o.axis=(v=="column");
            } else {
                require(v=="down" || v=="output" || v=="value","Expected down, output or value");
                o.projection=v=="down" ? 0 : v=="output" ? 1 : 2;
            }
        }
        else if (key=="--compare" && (o.command=="view" || o.command=="render")) o.compare=integer(0,1)!=0;
        else if (key=="--allocation" && (o.command=="view" || o.command=="render")) {
            require(v=="bits" || v=="rate" || v=="pulse" || (spatialMode(v) && v.rfind("spatial",0)==0),"Expected bits, rate, pulse, spatial7, spatial8 or spatial9");
            o.allocation=v;
        }
        else if (key=="--color" && (v=="tensor" || v=="xyz")) o.tensorColors=v=="tensor";
        else if (key=="--mode" && o.command=="recover") o.mode=v;
        else if (key=="--out" && o.command!="recover") o.image=v;
        else if (key=="--steps" && fitting) o.steps=integer(1,1000000);
        else if (key=="--ticks" && fitting) o.ticks=integer(2,maxTicks);
        else if (key=="--seed" && (fitting || o.command=="trace")) o.seed=integer(0,UINT32_MAX);
        else if (key=="--width") o.width=integer(128,8192);
        else if (key=="--height") o.height=integer(128,8192);
        else if (key=="--frames") o.frames=integer(1,3600);
        else if (key=="--angle") o.angle=float(number());
        else if (key=="--exposure") o.exposure=float(number());
        else if (key=="--zoom") o.zoom=float(number());
        else throw std::runtime_error("Unknown option for " + o.command + ": " + key);
    }
    require(maxTicks%o.ticks==0, "Use 2, 4 or 8 ticks");
    require(o.exposure>0 && o.exposure<=100 && std::abs(o.angle)<=36000, "Bad exposure or angle");
    require(o.zoom>=0.1f && o.zoom<=8.f, "Use a zoom between 0.1 and 8");
    require(!o.dir.empty(),"Empty bundle directory");
    if (o.command=="trace")
        require(!o.targets.empty() && !o.network.empty(),"Trace requires --targets and --network");
    require(o.command=="trace" || o.network.empty() || (o.donor.empty() && (o.command=="rate" || o.mode=="rate")),
            "--network requires trace, rate or recover --mode rate and cannot be used with --donor");
    if (debugOptions) {
        require(o.pass && !o.compare && o.allocation.empty() && !o.tensorColors,
                "Debug views require --debug and their own color and comparison modes");
        require(o.width>=960 && o.height>=600,"Debug views need at least 960 x 600");
        require(o.pass!=9 || (!o.atlas && o.block<0 && o.projection<0 && !o.axis),
                "Context shows the output stream. Omit atlas, block, projection and column filters.");
        if (o.image.empty()) o.image=o.dir+"/"+pass+(o.atlas ? "-atlas.png" : ".png");
    }
    if (!o.allocation.empty()) {
        o.compare=true;
        if (o.image.empty()) o.image=o.dir+"/"+o.allocation+".png";
    }
    if (o.image.empty()) o.image=o.dir+(o.compare ? "/comparison.png" : "/render.png");
    require(fs::path(o.image).extension()==".png","Use .png for frames");
    require(o.quantum>0 && o.quantum<1,"Invalid quantization step");
    bool supportsUpdates=o.mode=="rate" || o.mode=="parent";
    require(!o.features || (supportsUpdates && !o.adapter && !o.distilled),"Use a base rate or parent recovery for features");
    require(!o.adapter || (supportsUpdates && o.distilled),"Adapters require distilled rate or parent recovery");
    require(!o.errorMap || o.mode=="bits" || o.mode=="rate","The error map requires --mode bits or rate");
    require(!o.distilled || o.mode=="parent" || (pairMode(o.mode) && o.mode!="dual") || spatialMode(o.mode) || neuronMode(o.mode),"Unsupported distilled mode");
    require(!(o.exportCells || o.head) || (spatialMode(o.mode) && o.mode.rfind("spatial",0)==0),
            "The spatial head and training IDs require a spatial mode");
    require(o.mode=="parent" || pairMode(o.mode) || spatialMode(o.mode) || neuronMode(o.mode) || o.mode=="ordered" || o.mode=="xyz" || o.mode=="rank" || o.mode=="refined" ||
            o.mode=="protected" || o.mode=="exact" || o.mode=="control" || o.mode=="control-exact",
            "Bad recovery mode");
    require(!o.input.empty() && fs::path(o.input).extension()==".safetensors", "Expected .safetensors input");
    return o;
}

int entry(int argc, char** argv) {
    auto o = parse(argc, argv);
    if (o.command=="--help" || o.command=="help") {
        std::cout << "SpikingRenderer train [--steps 8000] [--ticks 2|4|8] [--controls 1] [options]\n"
                     "SpikingRenderer pair [--dir out/dual] [--controls 1] [options]\n"
                     "SpikingRenderer adaptive [--dir out/adaptive] [--controls 1] [options]\n"
                     "SpikingRenderer neuron [--dir out/neuron] [--controls 1] [--quantum 0.00036]\n"
                     "SpikingRenderer rate [--dir out/rate] [--targets file.safetensors] [--donor file.safetensors | --network network.bin] [--controls 1]\n"
                     "SpikingRenderer recover --dir out/rate --mode rate|tuned|bits|direct [--error-map 1]\n"
                     "SpikingRenderer recover --dir out/parent --mode parent [--spike-features 1 | --distilled 1 --adapter 1]\n"
                     "Rate only: --network path/to/network.bin (use an external frozen network during encoding or recovery)\n"
                     "             --spike-features 1 (training only, export frozen spike routing)\n"
                     "             --distilled 1 --adapter 1 (fold stored or spike-generated updates during recovery)\n"
                     "SpikingRenderer trace --model narrow.safetensors --targets wide.safetensors --network network.bin --dir capture\n"
                     "SpikingRenderer hierarchy [--dir out/hierarchy] [--controls 1] [--targets file.safetensors]\n"
                     "SpikingRenderer recover --dir out/hierarchy --mode bits|local|direct [--distilled 1]\n"
                     "SpikingRenderer recover --dir out/neuron --mode neuron|pulse|direct|static [--distilled 1]\n"
                     "SpikingRenderer recover --dir out/adaptive --mode spatial7..9|scalar7..9 [--distilled 1]\n"
                     "Spatial decoder only: [--export-cells 1] [--head 1]\n"
                     "SpikingRenderer recover --dir out/dual --mode dual|pair4..pair8|flat4..flat8 [--distilled 1]\n"
                     "SpikingRenderer recover --mode xyz|rank|ordered|refined|protected|exact [--dir out/learned]\nSpikingRenderer render [options]\nSpikingRenderer view [options] (Windows)\nSpikingRenderer test\n"
                     "Controls: recover --mode control|control-exact (after training with --controls 1)\n"
                     "Options: --model file.safetensors --dir out/learned --seed 42 --color xyz|tensor\n"
                     "         --out out/learned/render.png --width 1920 --height 1200 --exposure 1 --compare 1\n"
                     "         --allocation spatial8 (compare learned positions with adaptive coding rates)\n"
                     "         --error-map 1 (recover --mode bits or rate) then --allocation bits or rate (render or view)\n"
                     "         --allocation pulse (compare learned positions with prediction hits)\n"
                     "         --debug movement|impact|conflict|step|flow|history|split|transfer|context [--time 0..1] [--atlas 1] [--block 0..23]\n"
                     "         [--axis row|column] [--projection down|output|value] (render or view from channels.bin)\n"
                     "         --angle 0 (degrees) --zoom 1 --frames 1 (use >1 for an orbit or a flow sweep)\n";
        return 0;
    }
    cudaDeviceProp device{};
    GPU(cudaGetDeviceProperties(&device,0));
    require(device.major>=7, "Requires an NVIDIA GPU supporting WMMA");
    std::cout << device.name << " | SM " << device.major << device.minor << " | FP16 WMMA / FP32 accumulation\n";
    if (o.command=="test") {
        testData();
        testCodec();
        testNetwork();
        return 0;
    }
    auto start = std::chrono::steady_clock::now();
    if (o.command=="train" || o.command=="pair" || o.command=="adaptive" || o.command=="neuron" || o.command=="hierarchy" || o.command=="rate") fitModel(o);
    else if (o.command=="recover") recover(o);
    else if (o.command=="trace") {
        std::string header,other;
        auto a=readSource(o.input,header);
        auto b=readSource(o.targets,other);
        require(header==other,"Trace requires identical tensor layouts");
        fs::create_directories(o.dir);
        traceChannels(o,a,b);
    } else present(o);
    std::cout << "Total: " << std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count() << " s\n";
    return 0;
}
} // namespace sr

int main(int argc, char** argv) {
    try { return sr::entry(argc, argv); }
    catch (const std::exception& e) { std::cerr << "Error: " << e.what() << '\n'; return 1; }
}
