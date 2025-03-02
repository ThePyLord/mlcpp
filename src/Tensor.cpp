#include "Tensor.h"

#include "MetalBackend.h"
#include "CPUBackend.h"


class Tensor::Impl {

private:
	std::vector<size_t> dimensions;
	std::vector<size_t> strides;
	std::shared_ptr<std::vector<float>> data_; // contiguous memory
	std::shared_ptr<TensorBackend::Storage> storage; // contiguous memory
    TensorBackend* backend_;

	void calcStrides() {
        size_t stride = 1;
		for (int i = dimensions.size() - 1; i >= 0; --i) {
            strides[i] = stride;
			stride *= dimensions[i];
        }
    }

	size_t computeIdx(const std::vector<size_t>& indices) const {
        size_t index = 0;
		for (size_t i = 0; i < indices.size(); ++i) {
			index += indices[i] * strides[i];
		}
        return index;
    }

	size_t calculateSize(const std::vector<size_t>& dimensions) const {
		size_t size = 1;
		for (size_t dim : dimensions) {
			size *= dim;
		}
        return size;
	}

public:
    Impl(const std::vector<size_t>& shape)
        : dimensions(shape), strides(shape.size()), data_(std::make_shared<std::vector<float>>(calculateSize(shape))) {
        calcStrides();
    }

    Impl(const std::vector<size_t>& shape, TensorBackend* backend)
    : dimensions(shape), strides(shape.size()), backend_(backend)
    {
        storage = backend_->allocate(calculateSize(shape));
        calcStrides();
    }

    Impl(const std::vector<size_t>& shape, const std::shared_ptr<std::vector<float>>& data_ptr)
		: dimensions(shape), strides(shape.size()), data_(data_ptr) {
		calcStrides();
	}

    const std::vector<size_t>& getShape() const {
        return dimensions;
    }
	
    /**
	 * @brief Access the tensor element at the given indices
	 * @param indices The indices of the element to access
	 * @return The element at the given indices
	 * @todo Implement error checking for out of bounds indices
	 */
    float& at(const std::vector<size_t>& indices) {
        // Error checking for out of bounds indices
        for (size_t i = 0; i < indices.size(); ++i) {
            if (indices[i] >= dimensions[i]) {
                throw std::out_of_range("Index out of bounds");
            }
        }
        return (*data_)[computeIdx(indices)];
    }

    const float& at(const std::vector<size_t>& indices) const {
        // Error checking for out of bounds indices
        for (size_t i = 0; i < indices.size(); ++i) {
            if (indices[i] >= dimensions[i]) {
                throw std::out_of_range("Index out of bounds");
            }
        }
        return (*data_)[computeIdx(indices)];
    }
    
    std::shared_ptr<std::vector<float>> getData() {
        return data_;
    }

    const std::vector<size_t> getShape() {
        return dimensions;
    }

    float* data() {
        return (*data_).data();
    }
    
    const float* data() const {
        return (*data_).data();
    }

};

// Tensor::Tensor() : pImpl()

Tensor::Tensor(const std::vector<size_t>& shape) :
    pImpl(std::make_unique<Impl>(shape, BackendRegistry::get_backend())),
    backend_(BackendRegistry::get_backend())
{
    // storage_ = make_shared<Storage)
}

Tensor::~Tensor() = default;

Tensor Tensor::view(const std::vector<size_t>& shape) {
    size_t new_size = 1;
	for (auto dim : shape) {
		new_size *= dim;
	}
    Tensor res{shape};
    if (new_size != pImpl->getData()->size()) {
        throw std::invalid_argument("New shape must have the same number of elements");
    }

    res.pImpl = std::make_unique<Impl>(shape, pImpl->getData());
    // res.data = pImpl->data();

    return res;
}

const std::vector<size_t> Tensor::getShape() const {
    return pImpl->getShape();
}

float* Tensor::data() {
    return pImpl->data();
}

Tensor Tensor::operator*(const Tensor& other) {
    // Tensor res{pImpl->getShape(), other.pImpl->getShape()[0]};
    if(pImpl->getShape()[1] != other.pImpl->getShape()[0]) {
        throw std::invalid_argument("Matrix dimensions do not match");
    }

    if(pImpl->getShape().size() != 2 || other.pImpl->getShape().size() != 2) {
        throw std::invalid_argument("Only 2D matrices are supported");
    }
    // Matrix multiplication
    std::vector<size_t> shape = {pImpl->getShape()[0], other.pImpl->getShape()[1]};
    Tensor res{shape};

    backend_->multiply(
        this->data(), other.pImpl->data(),
        pImpl->getShape()[0], other.pImpl->getShape()[1],
        pImpl->getShape()[1], res.data());

    // for (size_t i = 0; i < pImpl->getShape()[0]; ++i) {
    //     for (size_t j = 0; j < other.pImpl->getShape()[1]; ++j) {
    //         res[{i, j}] = 0;
    //         for (size_t k = 0; k < pImpl->getShape()[1]; ++k) {
    //             res[{i, j}] += pImpl->at({i, k}) * other.pImpl->at({k, j});
    //         }
    //     }
    // }

    return res;
}

Tensor Tensor::operator+(const Tensor& other) {
    // TODO: Refactor this method
    Tensor res{pImpl->getShape()};
    const size_t n = pImpl->getShape()[0] + pImpl->getShape()[1];
    float* otherData = other.pImpl->getData()->data();
    backend_->add(this->data(), otherData, res.data(), n);

    return res;
}

float& Tensor::operator[](const std::vector<size_t>& indices) {
    return pImpl->at(indices);
}

const float& Tensor::operator[](const std::vector<size_t>& indices) const {
	return pImpl->at(indices);
}

float& Tensor::operator()(const std::vector<size_t>& indices) {
    return pImpl->at(indices);
}


void Tensor::print() {
    if (BackendRegistry::get_backend("metal")) {
        printf("Using Metal backend\n");
        backend_->nullOp(pImpl->data(), pImpl->getData()->size());
    }
    std::vector<size_t> shape = pImpl->getShape();
    size_t size = 1;
    for (auto& dim : shape) {
        size *= dim;
    }
    size_t bytes = size * sizeof(float);
    std::cout << "Tensor(";
    for (size_t i = 0; i < shape.size(); ++i) {
        std::cout << shape[i];
        if (i < shape.size() - 1) {
            std::cout << ", ";
        }
    }
    std::cout << ")\n";
    std::cout << "Memory size: " << bytes << " bytes\n";
    if(size > 15) {
        std::cout << "Too many dimensions to print\n";
        return;
    }
    std::cout << "Data:\n";
    std::cout << "-------------------\n";
    for (size_t i = 0; i < shape[0]; ++i) {
        for (size_t j = 0; j < shape[1]; ++j) {
            std::cout << pImpl->at({i, j}) << " ";
        }
        std::cout << "\n";
    }
    std::cout << "-------------------\n";
}