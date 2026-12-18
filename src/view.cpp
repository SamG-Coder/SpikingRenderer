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
        if (!s.paused && !s.dragging) {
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
} // namespace sr
