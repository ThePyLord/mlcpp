
#define NS_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION

#include "backend/MetalBackend.h"

#include <iostream>
// #include "MetalBackend.h"

using Device = MTL::Device;

Device* MetalBackend::device_ = nullptr;

Device* MetalBackend::getDevice() {
    if(!device_) {
        device_ = MTL::CreateSystemDefaultDevice();
    }
    // device_ = MTL::CreateSystemDefaultDevice();
    printf("Initialized device\n");
    return device_;
}

MetalBackend::MetalStorage::MetalStorage(MTL::Device *device, size_t num_elements) :
 num_elements(num_elements)
{
    buffer_ = device->newBuffer(num_elements * sizeof(float), MTL::ResourceStorageModeManaged);
}

MetalBackend::MetalStorage::~MetalStorage() {
    if(buffer_) buffer_->release();
}

void MetalBackend::add(const float* t1, const float* t2, float* out, size_t n) {
}

void MetalBackend::multiply(const float *a, const float *b, size_t m, size_t n, size_t k, float *out) {
    Device* device = getDevice();
    MTL::Buffer* matA = device->newBuffer(m * k * sizeof(float), MTL::ResourceStorageModeManaged);
    MTL::Buffer* matB = device->newBuffer(n * k * sizeof(float), MTL::ResourceStorageModeManaged);
    MTL::Buffer* matC = device->newBuffer(m * k * sizeof(float), MTL::ResourceStorageModeManaged);
    
    auto* aData = (float*)matA->contents();
    auto* bData = (float*)matA->contents();
    auto* cData = (float*)matA->contents();


}

void MetalBackend::print(float *t) {
}

void MetalBackend::nullOp(float *data, size_t size) {
    Device* device = getDevice();
    // MTL::Buffer* mat = device->newBuffer(size, MTL::ResourceStorageModeManaged);
    auto buf1 = allocate(size);

    if(!buf1) {
       printf("Failed to allocate buffer\n");
        return;
    }
    auto* contents = (float*)buf1->get_data();


    for(int i = 0; i < size; i++) {
        contents[i] = data[i];
    }

}



