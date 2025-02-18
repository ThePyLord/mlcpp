#pragma once

#include <vector>
#include <array>
#include <iostream>
#include <memory>


class Tensor {
	private:
		class Impl;
		std::unique_ptr<Impl> pImpl;
		// TensorAccessor accessor;
        
        // std::shared_ptr<TensorBackend> tensorBackend;

       public:
        Tensor(const std::vector<size_t>& shape);
		~Tensor();
		Tensor(Tensor&& other);
		Tensor view(const std::vector<size_t>& shape);
		float* data();
        void print();

		Tensor operator+(const Tensor& other);
        float& operator[](const std::vector<size_t>& index);
		Tensor operator*(const Tensor& other);
		const float& operator[](const std::vector<size_t>& index) const;
		float& operator()(const std::vector<size_t>& index);
};
