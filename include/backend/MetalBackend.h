#pragma once

#include "Backend.h"

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>

class MetalBackend : public TensorBackend {
    private:
        static MTL::Device* device_;
		static MTL::Device* getDevice();
	public:
		class MetalStorage : public Storage {
            MTL::Buffer* buffer_;
            size_t num_elements;

           public:
            MetalStorage(MTL::Device* device, size_t num_elements);
			~MetalStorage() override;

            size_t size() const override {
				return num_elements;
			}
			float* get_data() override {
				return (float*)buffer_->contents();
			}
		};
		std::shared_ptr<Storage> allocate(const size_t num_elements) override {
			return std::make_shared<MetalStorage>(device_, num_elements);
		}
		void metalCopy(float* src, float* dst, size_t size);
		void add(const float* t1, const float* t2, float* out, size_t n) override;
		void multiply(const float* a, const float* b, size_t m, size_t n, size_t k, float* out) override;
		void print(float* t) override;
		void nullOp(float* data, size_t size) override;

};