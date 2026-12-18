cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()
project(SpikingRenderer LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

function(header name url hash)
    file(DOWNLOAD "${url}" "${CMAKE_BINARY_DIR}/deps/${name}"
         TLS_VERIFY ON EXPECTED_HASH SHA256=${hash})
endfunction()
header(json.hpp
    https://raw.githubusercontent.com/nlohmann/json/v3.12.0/single_include/nlohmann/json.hpp
    aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63)
header(stb_image_write.h
    https://raw.githubusercontent.com/nothings/stb/f0569113c93ad095470c54bf34a17b36646bbbb5/stb_image_write.h
    cbd5f0ad7a9cf4468affb36354a1d2338034f2c12473cf1a8e32053cb6914a05)

add_executable(SpikingRenderer src/main.cpp src/data.cu src/network.cu src/pair.cu src/spatial.cpp src/neuron.cpp src/render.cu src/view.cpp src/codec.cpp)
if(WIN32)
    target_link_libraries(SpikingRenderer PRIVATE user32 gdi32)
endif()
set_target_properties(SpikingRenderer PROPERTIES CUDA_RUNTIME_LIBRARY Static)
target_include_directories(SpikingRenderer PRIVATE "${CMAKE_BINARY_DIR}/deps")
target_link_libraries(SpikingRenderer PRIVATE CUDA::cudart_static)
target_compile_options(SpikingRenderer PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
# The motion kernel can also run directly on the PyTorch CUDA stream.
add_library(SpikeMotion SHARED src/dynamic.cu)
set_target_properties(SpikeMotion PROPERTIES CUDA_RUNTIME_LIBRARY Static)
target_compile_options(SpikeMotion PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
enable_testing()
add_test(NAME selftest COMMAND SpikingRenderer test)
find_package(Python3 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME roundtrip COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/roundtrip.py" $<TARGET_FILE:SpikingRenderer>)
endif()
