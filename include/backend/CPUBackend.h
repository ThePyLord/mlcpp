#pragma once

#include "Backend.h"

class CPUBackend : public TensorBackend {
	public:
		void add(const float *t1, const float *t2, float* out, size_t n) override;
		void multiply(const float *a, const float *b, size_t m, size_t n, size_t k, float* out) override;
		void print(float* t) override;
};