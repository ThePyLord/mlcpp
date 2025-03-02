#pragma once

#include "Backend.h"
#include <vector>

class CPUBackend : public TensorBackend {
    // private:
    // std::vector<float> data

public:
    class CPUStorage : public Storage {
    private:
        std::shared_ptr<std::vector<float>> data_ptr;
        size_t num_elements;

    public:
        CPUStorage(size_t num_elements);
        ~CPUStorage() override;

        size_t size() const override {
            return num_elements;
        }

        float* get_data() override {
            return data_ptr->data();
        }
    };

    std::shared_ptr<Storage> allocate(size_t size) override {
        return std::make_shared<CPUStorage>(size);
    }
    void add(const float *t1, const float *t2, float *out, size_t n) override;
    void multiply(const float *a, const float *b, size_t m, size_t n, size_t k, float *out) override;
    void print(float *t) override;
};
