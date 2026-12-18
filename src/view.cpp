#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <windowsx.h>
#endif
#include "common.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <thread>
#include <iomanip>
#include <sstream>

namespace sr {
#ifdef _WIN32
namespace {
struct Viewer {
    Camera initial, camera;
    bool paused=false, dragging=false, done=false;
    int x=0, y=0;
};
LRESULT CALLBACK onEvent(HWND window, UINT msg, WPARAM key, LPARAM arg) {
    auto* state = reinterpret_cast<Viewer*>(GetWindowLongPtrW(window,GWLP_USERDATA));
    if (!state) return DefWindowProcW(window,msg,key,arg);
    auto& s = *state;
    switch (msg) {
    case WM_CLOSE:
        s.done=true;
        return 0;
    case WM_KEYDOWN:
        if (key==VK_ESCAPE) s.done=true;
        if (key==VK_SPACE && !(arg&(1<<30))) s.paused=!s.paused;
        if (s.camera.pass==9) {
            if (key==VK_OEM_4 || key==VK_OEM_6 || key==VK_LEFT || key==VK_RIGHT) {
                s.paused=true;
                float delta=(key==VK_OEM_4 || key==VK_LEFT) ? -1.f : 1.f;
                s.camera.time=std::clamp((std::round(127*s.camera.time)+delta)/127,0.f,1.f);
            }
        } else if (s.camera.pass) {
            if (key>='1' && key<=(s.camera.step ? '4' : '3')) s.camera.pass=int(key-'0');
            if (s.camera.flow && key=='5') s.camera.pass=5;
            if (s.camera.training && key>='6' && key<='8') s.camera.pass=int(key-'0');
            if (s.camera.pass==5 && (key==VK_OEM_4 || key==VK_OEM_6)) {
                s.paused=true;
                float delta=key==VK_OEM_4 ? -1.f : 1.f;
                s.camera.time=std::clamp((std::round(8*s.camera.time)+delta)/8,0.f,1.f);
            }
            if (key=='A' && !(arg&(1<<30))) s.camera.atlas=!s.camera.atlas;
            if (key==VK_RIGHT) s.camera.block=(s.camera.block+2)%25-1;
            if (key==VK_LEFT) s.camera.block=(s.camera.block+25)%25-1;
        }
        if (key=='R') s.camera=s.initial;
        return 0;
    case WM_LBUTTONDOWN:
        s.dragging=true;
        SetCapture(window);
        s.x=GET_X_LPARAM(arg); s.y=GET_Y_LPARAM(arg);
        return 0;
    case WM_MOUSEMOVE:
        if (s.dragging) {
            int x=GET_X_LPARAM(arg), y=GET_Y_LPARAM(arg);
            s.camera.yaw+=(x-s.x)*0.006f;
            s.camera.pitch=std::clamp(s.camera.pitch+(y-s.y)*0.006f,-1.57f,1.57f);
            s.x=x; s.y=y;
        }
        return 0;
    case WM_LBUTTONUP:
        ReleaseCapture();
        return 0;
    case WM_CAPTURECHANGED:
        s.dragging=false;
        return 0;
    case WM_MOUSEWHEEL:
        s.camera.zoom=std::clamp(s.camera.zoom*std::pow(1.12f,GET_WHEEL_DELTA_WPARAM(key)/120.f),0.1f,8.f);
        return 0;
    }
    return DefWindowProcW(window,msg,key,arg);
}
} // namespace

void view(const Options& o, Camera initial, const Frame& render) {
    Viewer s{initial,initial};
    SetProcessDPIAware();
    WNDCLASSW wc{};
    wc.hInstance=GetModuleHandleW(nullptr);
    wc.hCursor=LoadCursorW(nullptr,MAKEINTRESOURCEW(32512));
    wc.lpfnWndProc=onEvent;
    wc.lpszClassName=L"SpikingRenderer";
    require(RegisterClassW(&wc)!=0,"Cannot register window");
    int w=std::min(o.width,GetSystemMetrics(SM_CXSCREEN)*4/5);
    int h=std::min(o.height,GetSystemMetrics(SM_CYSCREEN)*4/5);
    HWND window=CreateWindowW(wc.lpszClassName,
        initial.pass==9 ? L"SpikingRenderer   |   Context   |   Left / Right Step   Space Pause   Drag Orbit   Wheel Zoom   R Reset" :
        initial.training ? L"SpikingRenderer   |   1 Movement   2 Impact   3 Conflict   4 Step   5 Flow   6 History   7 Split   8 Transfer   |   A Atlas   Space Pause   R Reset" :
        initial.flow ? L"SpikingRenderer   |   1 Movement   2 Impact   3 Conflict   4 Step   5 Flow   |   [ ] Scrub   A Atlas   Space Pause   R Reset" :
        initial.step ? L"SpikingRenderer    |    1 Movement    2 Impact    3 Conflict    4 Step    |    A Atlas    |    Left / Right Block    |    Space Pause    R Reset" :
        o.pass ? L"SpikingRenderer    |    1 Movement    2 Impact    3 Conflict    |    A Atlas    |    Left / Right Block    |    Space Pause    R Reset" :
        (o.allocation=="bits" || o.allocation=="rate") ? L"SpikingRenderer   |   Left   Neuron chunks       Right   Bit errors per weight   |   Blue 1 or fewer   Gold 3.75 or more" :
        o.allocation=="pulse" ? L"SpikingRenderer   |   Left   Neuron chunks       Right   Prediction hit rate   |   Blue 0%   Gold 20% or higher" :
        !o.allocation.empty() ? L"SpikingRenderer   |   Left   Chunk positions       Right   Shared points and bits per weight   |   Blue low   Gold high" :
        o.compare ? L"SpikingRenderer   |   Left   XYZ weight distribution      Right   UVW rank order   |   Drag, scroll or press Space" :
        L"SpikingRenderer    |    Drag to orbit    |    Wheel to zoom    |    Space to pause    |    R to reset",
        WS_OVERLAPPEDWINDOW,CW_USEDEFAULT,CW_USEDEFAULT,w,h,nullptr,nullptr,wc.hInstance,nullptr);
    require(window!=nullptr,"Cannot open window");
    SetWindowLongPtrW(window,GWLP_USERDATA,reinterpret_cast<LONG_PTR>(&s));
    ShowWindow(window,SW_SHOW);
    BITMAPINFO format{};
    format.bmiHeader.biSize=sizeof(BITMAPINFOHEADER);
    format.bmiHeader.biWidth=o.width;
    format.bmiHeader.biHeight=-o.height;
    format.bmiHeader.biPlanes=1;
    format.bmiHeader.biBitCount=32;
    std::vector<u32> bgra(o.width*o.height);
    using Clock = std::chrono::steady_clock;
    auto previous=Clock::now();
    int presented=0;
    while (!s.done) {
        MSG msg{};
        while (PeekMessageW(&msg,nullptr,0,0,PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        if (s.done) break;
        if (IsIconic(window)) { WaitMessage(); continue; }
        auto now=Clock::now();
        float dt=std::min(0.05f,std::chrono::duration<float>(now-previous).count());
        previous=now;
        if (!s.paused && !s.dragging && (s.camera.pass==5 || s.camera.pass==9)) {
            s.camera.time+=dt*(s.camera.pass==9 ? .055f : .105f);
            if (s.camera.time>1.f) s.camera.time-=1.f;
        } else if (!s.paused && !s.dragging && !s.camera.atlas) {
            s.camera.yaw+=dt*0.22f;
            s.camera.phase+=dt*1.48f;
        }
        auto rgb=render(s.camera);
        for (size_t i=0;i<bgra.size();++i)
            bgra[i]=(rgb[3*i]<<16)|(rgb[3*i+1]<<8)|rgb[3*i+2];
        RECT rect{};
        GetClientRect(window,&rect);
        int cw=rect.right,ch=rect.bottom;
        float scale=std::min(float(cw)/o.width,float(ch)/o.height);
        w=int(scale*o.width); h=int(scale*o.height);
        int x=(cw-w)/2,y=(ch-h)/2;
        HDC dc=GetDC(window);
        if (x) { PatBlt(dc,0,0,x,ch,BLACKNESS); PatBlt(dc,x+w,0,cw-x-w,ch,BLACKNESS); }
        if (y) { PatBlt(dc,0,0,cw,y,BLACKNESS); PatBlt(dc,0,y+h,cw,ch-y-h,BLACKNESS); }
        int ok=StretchDIBits(dc,x,y,w,h,0,0,o.width,o.height,bgra.data(),&format,DIB_RGB_COLORS,SRCCOPY);
        ReleaseDC(window,dc);
        require(ok!=0 && ok!=int(GDI_ERROR),"Cannot present frame");
        if (++presented==o.frames) break;
        std::this_thread::sleep_until(now+std::chrono::milliseconds(s.paused && !s.dragging ? 33 : 16));
    }
    DestroyWindow(window);
    std::cout << "Presented " << presented << " frames\n";
}
#else
void view(const Options&, Camera, const Frame&) {
    throw std::runtime_error("Interactive view needs Windows. Use render for PNG output.");
}
#endif
// Render the labels into a mask, then blend it into the CUDA RGB
// buffer. The PNG and the interactive viewer use exactly the same overlay.
void labelDebug(const Options& o,Camera c,int donor,bool agreement,const u32 scores[][3],std::vector<unsigned char>& rgb) {
#ifdef _WIN32
    int w=o.width,h=o.height,panel=(w+1)/2;
    BITMAPINFO fmt{};
    fmt.bmiHeader.biSize=sizeof(BITMAPINFOHEADER);
    fmt.bmiHeader.biWidth=w;
    fmt.bmiHeader.biHeight=-h;
    fmt.bmiHeader.biPlanes=1;
    fmt.bmiHeader.biBitCount=32;
    void* pixels=nullptr;
    HDC dc=CreateCompatibleDC(nullptr);
    require(dc!=nullptr,"Cannot create label DC");
    HBITMAP bitmap=CreateDIBSection(dc,&fmt,DIB_RGB_COLORS,&pixels,nullptr,0);
    if (!bitmap) { DeleteDC(dc); throw std::runtime_error("Cannot create label bitmap"); }
    auto old=SelectObject(dc,bitmap);
    PatBlt(dc,0,0,w,h,BLACKNESS);
    SetBkMode(dc,TRANSPARENT);
    float size=std::min(float(w)/1600,h/980.f);
    HFONT fonts[3];
    for (int i=0;i<3;++i)
        fonts[i]=CreateFontW(-int(size*(i==0?19:i==1?32:21)+.5f),0,0,0,i==0?500:650,
                             FALSE,FALSE,FALSE,DEFAULT_CHARSET,0,0,ANTIALIASED_QUALITY,0,
                             i==0?L"Consolas":L"Segoe UI");
    auto label=[&](int x,int y,int f,COLORREF color,const std::string& s,bool center=false) {
        auto previous=SelectObject(dc,fonts[f]);
        SetTextColor(dc,color);
        SIZE bounds{};
        GetTextExtentPoint32A(dc,s.c_str(),int(s.size()),&bounds);
        TextOutA(dc,x-(center ? bounds.cx/2 : 0),y-bounds.cy/2,s.c_str(),int(s.size()));
        SelectObject(dc,previous);
    };
    const COLORREF white=RGB(238,245,251),muted=RGB(160,185,209),accent=RGB(100,211,222);
    std::string mode=c.pass==1 ? "CORRECTION" : c.pass==2 ? "IMPACT" : c.pass==3 ? "CONFLICT" : c.pass==4 ? "STEP SIZE" :
                     c.pass==5 ? "FLOW" : c.pass==6 ? "HISTORY" : c.pass==7 ? "SPLIT" : c.pass==8 ? "TRANSFER" : "CONTEXT";
    std::string axis=o.axis ? "INPUT COLUMNS" : "OUTPUT ROWS";
    std::string block=c.block>=0 ? "BLOCK "+std::to_string(c.block) : "ALL BLOCKS";
    std::string target=c.pass==9 ? "TEST" : c.pass==8 ? "FROZEN" : c.pass>=6 ? "TRAIN" : agreement ? "DONOR" : "TEXT";
    std::string projections[]={"MLP down","Attention output","Attention value"};
    for (int i=0;i<2;++i) {
        int start=i*panel,left=start+int(.071f*panel);
        std::string title;
        if (c.pass==1) title=i ? "Wide correction   /   MLP rank 352" : "Narrow correction   /   MLP rank 88";
        if (c.pass==2) title=i ? "Influence on lost choices" : "Influence on recovered choices";
        if (c.pass==3) title=i ? "Channels per routing address" : "Influence shared by both groups";
        if (c.pass==4) title=i ? "Wide   /   half learning rate" : "Wide   /   original learning rate";
        if (c.pass==5) title=i ? "Local motion cancellation" : "Channel speed";
        if (c.pass==6) title=i ? "Gradient conflict   /   passes 2 + 3" : "Gradient conflict   /   pass 1";
        if (c.pass==7) title=i ? "Learned cells after splitting" : "Base XYZ cells";
        if (c.pass==8) title=i ? "Conflict on validation windows" : "Conflict on training windows";
        if (c.pass==9) title=i ? "History rejection" : "Signed spikes";
        label(left,int(.042f*h),0,accent,"QWEN2.5  /  "+std::to_string(donor)+"B TO 0.5B    /    "+mode+"    /    "+target);
        label(left,int(.094f*h),1,white,title);
        if (c.pass==9) {
            int t=int(std::round(c.time*127));
            std::string count=std::to_string(scores[t][i])+" / 896";
            if (i && !t) count="WINDOW RESET";
            label(left,int(.148f*h),0,muted,"TOKEN "+std::to_string(t+1)+" / 128    |    "+count+
                  (i ? (t ? " REJECTED" : "") : " FIRED"));
        } else if (c.atlas) {
            int n=o.projection<0 ? 3 : 1;
            for (int j=0;j<n;++j)
                label(start+int(panel*(.071f+.9f*(j+.5f)/n)),int(.153f*h),2,muted,
                      projections[o.projection<0 ? j : o.projection],true);
            int lines=c.block<0 ? 24 : 1;
            for (int j=0;j<lines;++j) {
                int row=c.block<0 ? j : c.block;
                label(start+int(.044f*panel),int(h*(.186f+.714f*(j+.46f)/lines)),0,muted,
                      (row<10 ? "0" : "")+std::to_string(row),true);
            }
        } else if (c.pass==5) {
            std::ostringstream text;
            int frame=int(std::round(c.time*8));
            if (i) text<<"FRAME "<<frame<<"/8    +"<<c.gains<<"    -"<<c.losses<<"    "<<c.matches<<" MATCHES";
            else text<<"WIDE "<<std::fixed<<std::setprecision(1)<<100*c.time<<"%    /    "<<block
                     <<"    /    "<<(o.projection<0?"ALL PROJECTIONS":projections[o.projection]);
            label(left,int(.148f*h),0,muted,text.str());
        } else label(left,int(.148f*h),0,muted,block+"    /    "+(o.projection<0?"ALL PROJECTIONS":projections[o.projection]));
        if ((c.pass==5 || c.pass==9) && !c.atlas) {
            // Use actual samples for the graph. Only the time cursor moves
            // continuously. A common y range keeps both donors comparable.
            int l=left,r=start+int(.946f*panel),base=int(.855f*h);
            auto segment=[&](int x,int y,int x1,int y1,COLORREF color,int thickness) {
                HPEN pen=CreatePen(PS_SOLID,thickness,color);
                auto prev=SelectObject(dc,pen);
                MoveToEx(dc,x,y,nullptr); LineTo(dc,x1,y1);
                SelectObject(dc,prev); DeleteObject(pen);
            };
            int play=l+int((r-l)*c.time);
            auto pos=[&](int j){return l+(r-l)*j/8;};
            if (c.pass==9) {
                int t=int(std::round(c.time*127)), bottom=int(.897f*h);
                auto tick=[&](int j){return l+(r-l)*j/127;};
                auto sy=[&](int j){return bottom-int(scores[j][i]*.108f*h/896);};
                const char* outcome[]={"SAME CHOICE","GAINED MATCH","LOST MATCH","BOTH MISSED"};
                label(l,int(.786f*h),0,muted,i ? std::string("REJECTED SHARE    /    ")+outcome[scores[t][2]]
                                               : "FIRING SHARE    /    128 DECISIONS");
                segment(l,bottom,r,bottom,RGB(53,79,107),2);
                for (int j=0;j<128;++j) {
                    if (j) segment(tick(j-1),sy(j-1),tick(j),sy(j),accent,2);
                    auto code=scores[j][2];
                    if (code) segment(tick(j),bottom+3,tick(j),bottom+10,
                        code==1 ? RGB(85,235,180) : code==2 ? RGB(255,120,103) : muted,4);
                }
                segment(tick(t),int(.811f*h),tick(t),bottom+1,RGB(255,224,119),2);
            } else if (!i) {
                label(l,int(.786f*h),0,muted,"WEIGHT MIX     /     NARROW TO WIDE");
                segment(l,base,r,base,RGB(53,79,107),3);
                segment(l,base,play,base,accent,3);
                for (int j=0;j<=8;++j) {
                    int x=pos(j);
                    segment(x,base-5,x,base+6,white,2);
                    if (j%2==0) label(x,int(.9f*h),0,muted,std::to_string(j*100/8)+"%",true);
                }
                segment(play,base-11,play,base+12,RGB(255,220,124),5);
            } else {
                int delta=int(c.matches)-int(scores[0][0]);
                label(l,int(.786f*h),0,muted,"MATCHES VS NARROW    /    "+std::string(delta>=0?"+":"")+std::to_string(delta));
                auto sy=[&](int j){return base-int((int(scores[j][0])-int(scores[0][0]))*h/5800.f);};
                segment(l,base,r,base,RGB(77,98,126),1);
                segment(play,int(.803f*h),play,int(.908f*h),RGB(156,137,96),2);
                for (int j=0;j<=8;++j) {
                    int x=pos(j),y=sy(j);
                    if (j) segment(pos(j-1),sy(j-1),x,y,accent,2);
                    bool active=j==int(std::round(c.time*8));
                    segment(x,y-1,x,y+2,active?RGB(255,220,124):white,active?10:5);
                }
            }
        }
        std::ostringstream scale;
        scale<<std::setprecision(3);
        if (c.pass==1 || c.pass==4) scale<<"0 - "<<8.f/o.exposure<<"% L2";
        else if (c.pass==3 && i) scale<<"30 - 36";
        else if (c.pass==9) scale<<(i?"Keep to reject":"-1   /   0   /   +1");
        else if (c.pass>=6) scale<<"0 - 100% conflict";
        else if (c.pass==5) scale<<(i?"0 - 100%":"0 - P95");
        else scale<<"0 - "<<240.f/o.exposure<<" micro-nats";
        label(start+int(.374f*panel),int(.953f*h),0,muted,scale.str()+(c.pass==9 ? "    /    RESIDUAL" : "    /    "+axis));
    }
    GdiFlush();
    auto mask=static_cast<const u32*>(pixels);
    for (int i=0;i<w*h;++i) if (mask[i]) {
        for (int k=0;k<3;++k)
            rgb[3*i+k]=std::max(rgb[3*i+k],static_cast<unsigned char>(mask[i]>>(16-8*k)));
    }
    SelectObject(dc,old);
    for (auto font:fonts) DeleteObject(font);
    DeleteObject(bitmap);
    DeleteDC(dc);
#endif
}
} // namespace sr
