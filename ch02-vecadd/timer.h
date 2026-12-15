#pragma once
#include <cuda_runtime.h>

// 用 cudaEvent 计时，量的是 GPU 上 kernel 的真实耗时
class Timer {
    cudaEvent_t start_, stop_;
public:
    Timer() { cudaEventCreate(&start_); cudaEventCreate(&stop_); }
    ~Timer() { cudaEventDestroy(start_); cudaEventDestroy(stop_); }
    void start() { cudaEventRecord(start_); }
    void stop()  { cudaEventRecord(stop_); }
    float elapsed_ms() {
        cudaEventSynchronize(stop_);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, start_, stop_);
        return ms;
    }
};
