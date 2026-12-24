# Neural Network from Scratch (NumPy)

A beginner-friendly, ground-up implementation of a deep neural network built purely with **NumPy**—no PyTorch, TensorFlow, or scikit-learn. This repository walks through the math, intuition, and code required to build, train, and verify a binary classification neural network from first principles.

---

## Repository Structure

```text
.
├── Math_Notes.md   # Intuition, linear algebra, calculus, and notation notes
├── Code_Notes.md   # Step-by-step NumPy breakdown of forward & backward propagation
├── main.py         # Complete, runnable neural network with gradient checking
└── README.md
```

* **`Math_Notes.md`** — Covers cost intuition, matrix multiplication and transposition, derivatives, partial derivatives, gradient descent, the perceptron model, weights/biases, activation functions (sigmoid), and vectorization.
* **`Code_Notes.md`** — Translates each mathematical step into vectorized NumPy code, including weight initialization, data reshaping, feed-forward propagation, binary cross-entropy cost, layer-by-layer backpropagation, and the training loop.
* **`main.py`** — A clean, working script implementing the `2 → 3 → 3 → 1` network on a 10-sample cardiovascular disease risk dataset (`[weight, height]` → risk probability), complete with:
  * Z-score feature standardization (to prevent sigmoid saturation)
  * Numerical stability clipping for `exp` and `log`
  * Finite-difference **gradient checking** to verify analytical backprop
  * Training loop and inference on unseen examples

---

## Network Architecture

The example network in `main.py` uses **3 layers** ($L = 3$) plus the input layer:

$$n^{[0]} = 2, \quad n^{[1]} = 3, \quad n^{[2]} = 3, \quad n^{[3]} = 1$$

| Layer | Type | Shape of Weights $W^{[l]}$ | Shape of Biases $b^{[l]}$ | Activation |
| :--- | :--- | :---: | :---: | :---: |
| Layer 0 | Input | — | — | Raw features (standardized) |
| Layer 1 | Hidden | $(3, 2)$ | $(3, 1)$ | Sigmoid $g(z) = \frac{1}{1 + e^{-z}}$ |
| Layer 2 | Hidden | $(3, 3)$ | $(3, 1)$ | Sigmoid |
| Layer 3 | Output | $(1, 3)$ | $(1, 1)$ | Sigmoid (risk probability $\hat{y}$) |

**Vectorized Feed Forward:**

$$Z^{[l]} = W^{[l]} A^{[l-1]} + b^{[l]}, \qquad A^{[l]} = g(Z^{[l]})$$

---

## Getting Started

### Prerequisites

* Python 3.8+
* `numpy`

```bash
pip install numpy
```

### Run the Network

```bash
python main.py
```

---

## Example Output

```text
--- Gradient check (before training) ---
grad check W1: max abs diff = 6.52e-11
grad check W2: max abs diff = 9.06e-11
grad check W3: max abs diff = 4.19e-11
grad check b1: max abs diff = 2.13e-11
grad check b2: max abs diff = 5.19e-11
grad check b3: max abs diff = 1.72e-12

--- Training ---
epoch    0: cost = 0.792586
epoch  200: cost = 0.209523
epoch  400: cost = 0.029372
epoch  600: cost = 0.012905
epoch  800: cost = 0.007895
epoch 1000: cost = 0.005586
epoch 1200: cost = 0.004284
epoch 1400: cost = 0.003457
epoch 1600: cost = 0.002888
epoch 1800: cost = 0.002474
epoch 1999: cost = 0.002162

Training accuracy:            100.0%
```

---

## Customization

You can experiment with different architectures or hyperparameters directly in `main.py`:

* **Layer sizes:** Modify `n = [2, 3, 3, 1]` (e.g., `[2, 4, 3, 1]`).
* **Learning rate & epochs:** Adjust `epochs` and `alpha` in `train(A0, Y, m, epochs=2000, alpha=0.5)`.
* **Dataset:** Swap out the `X` and `y` arrays in `prepare_data()` with your own binary classification data.

---

## Recommended Reading Order

1. Read **`Math_Notes.md`** to build intuition for gradients, matrices, and notation.
2. Follow **`Code_Notes.md`** to see how each equation maps to NumPy matrix operations.
3. Run and tweak **`main.py`** to watch gradient checking and training in action.