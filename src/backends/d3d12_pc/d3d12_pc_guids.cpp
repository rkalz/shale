#define INITGUID
#if defined(__linux__)
  #include <wsl/winadapter.h>
#else
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
#endif
#include <directx/dxcore.h>
#include <directx/d3d12.h>
