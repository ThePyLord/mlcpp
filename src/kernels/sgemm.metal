#include <metal_stdlib>
using namespace metal;

kernel void sgemv_optimized(
    device const float* A [[buffer(0)]],      // Matrix A (row-major)
    device const float* x [[buffer(1)]],      // Input vector x
    device float* y [[buffer(2)]],            // Output vector y
    constant float& alpha [[buffer(3)]],      // Scalar alpha
    constant float& beta [[buffer(4)]],       // Scalar beta
    constant uint& m [[buffer(5)]],           // Rows of A
    constant uint& n [[buffer(6)]],           // Columns of A
    uint tid [[thread_position_in_grid]],     // Thread ID
    uint tgroup_size [[threads_per_threadgroup]], // Threadgroup size
    threadgroup float* shared_x [[threadgroup(0)]] // Shared memory for x
) {
    // Load a portion of x into shared memory
    for (uint i = tid; i < n; i += tgroup_size) {
        shared_x[i] = x[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Synchronize threads

    if (tid < m) {
        float sum = 0.0f;
        for (uint i = 0; i < n; i++) {
            sum += A[tid * n + i] * shared_x[i]; // Coalesced access to A
        }
        y[tid] = alpha * sum + beta * y[tid];
    }
}

kernel void plus_one(
	device const float* x,
	device float* y,
	uint tid [[thread_position_in_grid]]
) {
	y[tid] = x[tid] + 1.0f;
}