import numpy as np

np.random.seed(42)

# Network architecture: 2 inputs -> 3 -> 3 -> 1 output
n = [2, 3, 3, 1]
L = len(n) - 1

# Parameters
W1 = np.random.randn(n[1], n[0])
W2 = np.random.randn(n[2], n[1])
W3 = np.random.randn(n[3], n[2])

b1 = np.zeros((n[1], 1))
b2 = np.zeros((n[2], 1))
b3 = np.zeros((n[3], 1))


def prepare_data():
    # [weight (kg), height (cm)]
    X = np.array([
        [65, 175],   # Hamza
        [115, 185],
        [142, 173],
        [54, 152],
        [70, 155],
        [96, 165],
        [98, 170],
        [66, 170],
        [83, 163],
        [59, 175],
    ], dtype=float)

    y = np.array([0, 1, 1, 0, 0, 1, 1, 0, 1, 0], dtype=float)

    # Z-score standardization so sigmoid stays in its active range
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    X_scaled = (X - mean) / std

    m = X.shape[0]
    A0 = X_scaled.T         # (n[0], m) = (2, 10)
    Y = y.reshape(n[L], m)  # (n[L], m) = (1, 10)
    return A0, Y, m, mean, std


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def cost(y_hat, Y):
    eps = 1e-12
    y_hat_clipped = np.clip(y_hat, eps, 1.0 - eps)
    m = y_hat.shape[1]
    losses = -(Y * np.log(y_hat_clipped) + (1.0 - Y) * np.log(1.0 - y_hat_clipped))
    summed_losses = (1.0 / m) * np.sum(losses, axis=1)
    return float(np.sum(summed_losses))


def feed_forward(A0):
    Z1 = W1 @ A0 + b1
    A1 = sigmoid(Z1)

    Z2 = W2 @ A1 + b2
    A2 = sigmoid(Z2)

    Z3 = W3 @ A2 + b3
    A3 = sigmoid(Z3)

    cache = {"A0": A0, "A1": A1, "A2": A2}
    return A3, cache


def backprop_layer_3(y_hat, Y, m, A2, W3):
    A3 = y_hat
    dC_dZ3 = (1.0 / m) * (A3 - Y)
    assert dC_dZ3.shape == (n[3], m)

    dC_dW3 = dC_dZ3 @ A2.T
    assert dC_dW3.shape == (n[3], n[2])

    dC_db3 = np.sum(dC_dZ3, axis=1, keepdims=True)
    assert dC_db3.shape == (n[3], 1)

    dC_dA2 = W3.T @ dC_dZ3
    assert dC_dA2.shape == (n[2], m)

    return dC_dW3, dC_db3, dC_dA2


def backprop_layer_2(dC_dA2, A1, A2, W2, m):
    dA2_dZ2 = A2 * (1.0 - A2)
    dC_dZ2 = dC_dA2 * dA2_dZ2
    assert dC_dZ2.shape == (n[2], m)

    dC_dW2 = dC_dZ2 @ A1.T
    assert dC_dW2.shape == (n[2], n[1])

    dC_db2 = np.sum(dC_dZ2, axis=1, keepdims=True)
    assert dC_db2.shape == (n[2], 1)

    dC_dA1 = W2.T @ dC_dZ2
    assert dC_dA1.shape == (n[1], m)  # fixed from (n[2], m)

    return dC_dW2, dC_db2, dC_dA1


def backprop_layer_1(dC_dA1, A1, A0, m):
    dA1_dZ1 = A1 * (1.0 - A1)
    dC_dZ1 = dC_dA1 * dA1_dZ1
    assert dC_dZ1.shape == (n[1], m)

    dC_dW1 = dC_dZ1 @ A0.T
    assert dC_dW1.shape == (n[1], n[0])

    dC_db1 = np.sum(dC_dZ1, axis=1, keepdims=True)  # fixed from dC_dW1
    assert dC_db1.shape == (n[1], 1)

    return dC_dW1, dC_db1


def train(A0, Y, m, epochs=2000, alpha=0.5):
    global W1, W2, W3, b1, b2, b3
    costs = []

    for e in range(epochs):
        y_hat, cache = feed_forward(A0)
        error = cost(y_hat, Y)
        costs.append(error)

        dC_dW3, dC_db3, dC_dA2 = backprop_layer_3(y_hat, Y, m, cache["A2"], W3)
        dC_dW2, dC_db2, dC_dA1 = backprop_layer_2(dC_dA2, cache["A1"], cache["A2"], W2, m)
        dC_dW1, dC_db1 = backprop_layer_1(dC_dA1, cache["A1"], cache["A0"], m)

        W3 -= alpha * dC_dW3
        W2 -= alpha * dC_dW2
        W1 -= alpha * dC_dW1
        b3 -= alpha * dC_db3
        b2 -= alpha * dC_db2
        b1 -= alpha * dC_db1

        if e % 200 == 0 or e == epochs - 1:
            print(f"epoch {e:4d}: cost = {error:.6f}")

    return costs


def predict(X_raw, mean, std, threshold=0.5):
    X_scaled = (np.asarray(X_raw, dtype=float) - mean) / std
    probs, _ = feed_forward(X_scaled.T)
    preds = (probs >= threshold).astype(int)
    return probs, preds


def gradient_check(A0, Y, m, eps=1e-6):
    # Compares analytical backprop gradients against central finite differences
    y_hat, cache = feed_forward(A0)
    dW3, db3, dA2 = backprop_layer_3(y_hat, Y, m, cache["A2"], W3)
    dW2, db2, dA1 = backprop_layer_2(dA2, cache["A1"], cache["A2"], W2, m)
    dW1, db1 = backprop_layer_1(dA1, cache["A1"], cache["A0"], m)

    params = [
        ("W1", W1, dW1), ("W2", W2, dW2), ("W3", W3, dW3),
        ("b1", b1, db1), ("b2", b2, db2), ("b3", b3, db3),
    ]
    for name, P, dP in params:
        num = np.zeros_like(P)
        for idx in np.ndindex(P.shape):
            orig = P[idx]
            P[idx] = orig + eps
            c_plus = cost(feed_forward(A0)[0], Y)
            P[idx] = orig - eps
            c_minus = cost(feed_forward(A0)[0], Y)
            P[idx] = orig
            num[idx] = (c_plus - c_minus) / (2 * eps)
        print(f"grad check {name}: max abs diff = {np.max(np.abs(num - dP)):.2e}")


if __name__ == "__main__":
    A0, Y, m, mean, std = prepare_data()

    print("--- Gradient check (before training) ---")
    gradient_check(A0, Y, m)

    print("\n--- Training ---")
    costs = train(A0, Y, m, epochs=2000, alpha=0.5)

    probs, _ = feed_forward(A0)
    preds = (probs >= 0.5).astype(int)
    accuracy = np.mean(preds == Y) * 100
    print(f"\nTraining predictions (probs): {np.round(probs.ravel(), 4)}")
    print(f"Predicted labels:             {preds.ravel()}")
    print(f"True labels:                  {Y.astype(int).ravel()}")
    print(f"Training accuracy:            {accuracy:.1f}%")

    new_people = np.array([[62, 178], [120, 172], [75, 180]])
    new_probs, new_preds = predict(new_people, mean, std)
    print("\n--- Predictions on unseen samples ---")
    for person, p, cls in zip(new_people, new_probs.ravel(), new_preds.ravel()):
        print(f"  weight={person[0]}kg, height={person[1]}cm -> P(risk)={p:.4f} (pred={cls})")