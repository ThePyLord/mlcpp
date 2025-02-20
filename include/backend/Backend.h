#pragma once
#include <stddef.h>

class TensorBackend {
   public:
    virtual ~TensorBackend() = default;

    virtual void add(const float *t1, const float *t2, float* out, size_t n) = 0;
    virtual void multiply(const float *a, const float *b, size_t m, size_t n, size_t k, float* out) = 0;
    virtual void print(float* t) = 0;
};