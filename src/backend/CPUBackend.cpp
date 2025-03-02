#include "backend/CPUBackend.h"

CPUBackend::CPUStorage::CPUStorage(size_t num_elements) 
    : num_elements(num_elements) 
{}

CPUBackend::CPUStorage::~CPUStorage() {
    // free(data_ptr);
}


void CPUBackend::add(const float *t1, const float *t2, float* out, const size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = t1[i] + t2[i];
    }
}

void CPUBackend::multiply(const float *a, const float *b, size_t m, size_t n, size_t k, float* out) {
    for (size_t i = 0; i < m; i++) {
        for (size_t j = 0; j < n; j++) {
            out[i * n + j] = 0.0f;
            for (size_t val = 0; val < k; val++) {
                out[i * n + j] += a[i * k + val] * b[val * n + j];
            }
        }
    }
}

void CPUBackend::print(float* t) {
}