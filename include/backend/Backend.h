#pragma once
#include <cstddef>
#include <memory>

class TensorBackend {
   public:
    struct Storage {
        virtual ~Storage() = default;
        virtual size_t size() const = 0;
        virtual float* get_data() = 0;
    };
    virtual ~TensorBackend() = default;

    // No need for deallocate. Storage destructor handles that.
    virtual std::shared_ptr<Storage> allocate(const size_t size) = 0;
    virtual void add(const float *t1, const float *t2, float* out, size_t n) = 0;
    virtual void multiply(const float *a, const float *b, size_t m, size_t n, size_t k, float* out) = 0;
    virtual void print(float* t) = 0;
    virtual void nullOp(float* data, size_t size) = 0;
};
