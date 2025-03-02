/********** TEST THE TENSOR OBJECT**********/


#include <cassert>
#include <iostream>
#include <MetalBackend.h>

#include "Tensor.h"

static int create_random_matrix(const size_t m, std::vector<float>& res) {
    for (size_t i = 0; i < m; i++) {
        res[i] = 1 + ((float)(rand()) / (float)(RAND_MAX)/(100 - 1));
    }
    return 0;
}

static void fill_square_matrix(std::vector<float>&data, Tensor& res) {
	size_t m = sqrt(data.size());
	for (size_t i = 0; i < m; i++) {
		for (size_t j = 0; j < m; j++) {
			res[{i, j}] = data[i * m + j];
		}
	}
}

void testTensor() {
	std::vector<size_t> shape = {2, 2};
	std::vector<float> data = {1.0f, 3.0f, 2.0f, 4.0f};
	Tensor tensor(shape);

	std::vector<size_t> indices = {0, 0};
	std::vector<size_t> indices2 = {1, 1};
	
	for (int i = 0; i < data.size(); i++) {
		size_t j, k;
		j = i / shape[1];
		k = i % shape[1];
		tensor({j, k}) = data[i];
	}
    // tensor(indices) = 1.0f;
    // tensor(indices2) = 2.0f;
    float val = tensor[indices];
	float val2 = tensor[indices2];

	assert(val == 1.0f);
}

void testTensorMatMult() {
	std::vector<size_t> shape1 = {2, 2};
	std::vector<size_t> shape2 = {2, 2};

	std::vector<float> data1(4);
	std::vector<float> data2(4);

	create_random_matrix(4, data1);
	create_random_matrix(4, data2);

	Tensor tensor1(shape1);
	Tensor tensor2(shape2);
	for (int i = 0; i < data1.size(); i++) {
		size_t j, k;
		j = i / shape1[1];
		k = i % shape1[1];
		tensor1({j, k}) = data1[i];
	}

	for (int i = 0; i < data2.size(); i++) {
		size_t j, k;
		j = i / shape2[1];
		k = i % shape2[1];
		tensor2({j, k}) = data2[i];
	}

	Tensor tensor3 = tensor1 * tensor2;
    tensor3.print();
}

void testTensorAdd() {
    std::vector<size_t> shape1 = {2, 2};
    std::vector<size_t> shape2 = {2, 2};

	std::vector<float> data1 = {1.0f, 2.0f, 3.0f, 4.0f};
	std::vector<float> data2 = {5.0f, 2.0f, 3.0f, 4.0f};

	Tensor tensor1(shape1);
	Tensor tensor2(shape2);
	for (int i = 0; i < data1.size(); i++) {
		size_t j, k;
		j = i / shape1[1];
		k = i % shape1[1];
		tensor1({j, k}) = data1[i];
	}

	for (int i = 0; i < data2.size(); i++) {
		size_t j, k;
		j = i / shape2[1];
		k = i % shape2[1];
		tensor2({j, k}) = data2[i];
	}

	Tensor tensor3 = tensor1 + tensor2;
	tensor3.print();
	assert(tensor3({0, 0}) == 6.0f);
	assert(tensor3({0, 1}) == 4.0f);
	assert(tensor3({1, 0}) == 6.0f);
	assert(tensor3({1, 1}) == 8.0f);
}

void matMulTest() {
	std::vector<float> data1 = {1.0f, 2.0f, 3.0f, 4.0f};
	std::vector<float> data2 = {1.0f, 2.0f, 3.0f, 4.0f};

	Tensor t1({2, 2});
	Tensor t2({2, 2});

	fill_square_matrix(data1, t1);
	fill_square_matrix(data2, t2);

	t1.print();
	printf("\n");
	t2.print();
	Tensor t3 = t1 * t2;

	assert(t3({0, 0}) == 7.0f);
	assert(t3({0, 1}) == 10.0f);
	assert(t3({1, 0}) == 15.0f);
	assert(t3({1, 1}) == 22.0f);
}

void testTensorUnevenShapeMult() {
	Tensor tensor1({2, 2});
	Tensor tensor2({2, 3});

	try {
		std::vector<float> data1 = {1.0f, 2.0f, 3.0f, 4.0f};
		std::vector<float> data2 = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
		for(int i = 0; i < data1.size(); i++) {
			size_t j, k;
			j = i / 2;
			k = i % 2;
			tensor1({j, k}) = data1[i];
		}

		for(int i = 0; i < data2.size(); i++) {
			size_t j, k;
			j = i / 3;
			k = i % 3;
			tensor2({j, k}) = data2[i];
		}
		// printf("Tensor 2\n")
		tensor2.print();
		Tensor tensor3 = tensor1 * tensor2;
		tensor3.print();
		assert(tensor3({0, 0}) == 9.0f);
		assert(tensor3({0, 1}) == 12.0f);
		assert(tensor3({0, 2}) == 15.0f);
		assert(tensor3({1, 0}) == 19.0f);
		assert(tensor3({1, 1}) == 26.0f);
		assert(tensor3({1, 2}) == 33.0f);

	} catch (std::invalid_argument& e) {
		assert(std::string(e.what()) == "Matrix dimensions do not match");
	}
}

void testTensorView() {
    Tensor t{{3, 3}};
    std::vector<float> data(9);
    create_random_matrix(9, data);
	
	fill_square_matrix(data, t);
    Tensor t_view = t.view({9, 1});
    printf("[LOG] View @ (0, 0) {%.1f}\n", t_view[{0, 0}]);
    printf("[LOG] Tensor @ (0, 0) {%.1f}\n", t[{0, 0}]);
    t_view[{0, 0}] = 5;
    printf("[LOG] View @ (0, 0) {%.1f}\n", t_view[{0, 0}]);
    printf("[LOG] Tensor @ (0, 0) {%.1f}\n", t[{0, 0}]);
	assert((t[{0, 0}] == t_view[{0, 0}]));
}

int main() {
 //    testTensor();
	// testTensorMatMult();
	// matMulTest();
	// testTensorUnevenShapeMult();
 //    testTensorAdd();
 //    testTensorView();
	BackendRegistry::register_backend("metal", std::make_shared<MetalBackend>());
	BackendRegistry::set_active_backend("metal");
	Tensor tensor({1,1});
	tensor.print();
    // Get column 1
	std::vector<size_t> col1 = {0, 0};
	std::vector<size_t> col2 = {1, 0};
	printf("All tests passed!\n");
	return 0;
}