#pragma once

#include "backend/Backend.h"
#include "backend/BackendRegistry.h"

#include <vector>
#include <array>
#include <memory>

class Tensor {
	private:
		class Impl;
		std::unique_ptr<Impl> pImpl;
		// TensorAccessor accessor;
        std::shared_ptr<TensorBackend::Storage> storage_; // backend specific storage
        TensorBackend* backend_;

       public:
		Tensor() = default;
		Tensor(const std::vector<size_t>& shape);
		Tensor(Tensor&& other);
        ~Tensor();

        Tensor view(const std::vector<size_t>& shape);
        const std::vector<size_t> getShape() const;
        float* data();
        void print();

		Tensor operator+(const Tensor& other);
		float& operator[](const std::vector<size_t>& index);
		Tensor operator*(const Tensor& other);
		const float& operator[](const std::vector<size_t>& index) const;
		float& operator()(const std::vector<size_t>& index);
};
