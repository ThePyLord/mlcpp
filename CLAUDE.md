# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

`mlcpp` is a C++ fully connected neural network implementation, inspired by examples from *Hands-On Computer Vision with TensorFlow 2*. It is a work in progress — not production-ready.

## Build

```bash
mkdir build && cd build
cmake ..
make
./mlcpp
```

The CMake build collects all `src/*.cpp` files automatically and links OpenCV and Python3 libraries (needed for `matplotlibcpp`).

**Dependencies (must be pre-installed on the system):**
- CMake 3.10+
- C++17 compiler
- OpenCV (C++)
- Python 3 development libraries (`python3-dev`)

**To run:** Requires MNIST CSV files at `data/mnist_train.csv` and `data/mnist_test.csv` (not included in the repo — download separately).

There is no test suite or CI configuration.

## Architecture

The network is a fully connected (dense) feed-forward neural network with mini-batch gradient descent.

### Class hierarchy and data flow

```
main.cpp
  └─ NeuralNet          (orchestrator)
       └─ vector<Layer>  (one per hidden/output layer)
            └─ Matrix weights, bias, gradients (dL_dW, dL_db)
```

**`Matrix`** (`include/Matrix.h`, `src/Matrix.cpp`) — the core data structure. Wraps a `std::vector<std::vector<double>>` with shape tracking, named instances (for debugging), and operator overloads (`+`, `-`, `*`, `==`, `<<`). The `Shape` struct in the same header is marked deprecated.

**`namespace np`** (`include/linalg.h`, `src/linalg.cpp`) — NumPy-style linear algebra operating on `Matrix`. Key functions: `dot`, `transpose`, `subtract`, `multiply`, `applyFn`, `argmax`, `flatten`, `reshape`, `concatenate`, `slice`. Several functions return `std::unique_ptr<Matrix>`; others return by value. Be consistent with whichever is already used in the calling context.

**`namespace fns`** (`include/Activation.h`, `src/Activation.cpp`) — scalar activation functions (`relu`, `sigmoid`, `tanh`, `leakyRelu`, `step`, `softmax`) and their derivatives (`dRelu`, `dSigmoid`). Loss functions: `loss_l2`, `binCrossEntropy`, `catCrossEntropy`, `dLossL2`. Activations are passed as function pointers (`double (*actFn)(double)`) into `Layer::forward` and `Layer::backward`.

**`Layer`** (`include/Layer.h`, `src/Layer.cpp`) — a single dense layer storing `weights`, `bias`, cached input `x`, output `y`, and gradient matrices `dL_dW` / `dL_db`. `forward()` computes `y = actFn(W·x + b)`. `backward()` computes gradients. `optimize(epsilon)` applies gradient descent in place.

**`NeuralNet`** (`include/NeuralNet.h`, `src/NeuralNet.cpp`) — builds a `vector<Layer>` from the constructor arguments `(numInputs, hiddenLayerSizes, numOutputs)`. The default MNIST architecture is `{784, 64, 32, 10}`. Exposes:
- `forward(inputs)` — runs input through all layers with sigmoid activation
- `backward(inputs, actFn)` — backpropagates loss
- `optimize(alpha)` — calls `Layer::optimize` on each layer
- `predict(x)` — returns `argmax` of the output layer
- `eval_accuracy(x, y)` — overloaded for raw labels (`vector<double>`) and one-hot labels (`vector<vector<double>>`)
- `train(...)` — mini-batch training loop; returns `Tuple` = `(loss_history, accuracy_history)`; two overloads for raw vs. one-hot validation labels

**`namespace util`** (`include/util.h`, `src/util.cpp`) — data loading:
- `process_csv(path, x, y)` — parses MNIST-format CSV (first column = label, remaining = pixel values 0–255, normalized to 0–1)
- `process_img(path, x, y, num_classes)` — loads images via OpenCV
- `vecToMat(vec, cv::Mat, w, h)` — reshapes a flat `vector<double>` into a 28×28 `cv::Mat`

### Training call from `main.cpp`

```cpp
NeuralNet nn(xTrain[0].size(), {64, 32}, 10);   // 784 → 64 → 32 → 10
nn.eval_accuracy(xTest, yTest);
Tuple tup = nn.train(xTrain, yTrain, xTest, yTest, /*validate=*/false);
auto [loss, acc] = tup;
```

Default hyperparameters: `batchSize=32`, `epochs=10`, `alpha=5e-3`.

### Plotting (currently disabled)

`matplotlibcpp` (`include/matplotlibcpp.h`) is a header-only wrapper around the Python matplotlib C API. The plotting calls in `main.cpp` are commented out. To re-enable them, uncomment the `plt::` calls and ensure Python 3 + matplotlib are available.

## Key Conventions

- **Namespace `np`** mirrors NumPy naming for linear algebra; prefer adding new math utilities here rather than free functions.
- **Namespace `fns`** is the home for all activation/loss functions.
- **Function pointers** (not `std::function`) are used for activation callbacks to avoid overhead — keep this pattern when adding new activations.
- **`Matrix` by value vs. pointer**: most `np::` functions that return a new matrix return by value; `reshape`, `flatten`, `concatenate`, and `slice` return `std::unique_ptr<Matrix>`. Maintain this distinction.
- **Debug fields**: `Matrix::max` and `Matrix::min` are private fields used only for debugging; `Matrix::name` is set via `setName()` and printed by `operator<<`.
- Data is expected as `vector<vector<double>>` (samples × features) throughout the training API.
