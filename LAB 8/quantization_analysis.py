import numpy as np

W = np.random.randn(100, 100)

def quantize_tensor(W, bits):
    qmax = (2 ** (bits - 1)) - 1
    scale = np.max(np.abs(W)) / qmax

    W_q = np.round(W / scale)
    W_q = np.clip(W_q, -qmax, qmax)

    W_rec = W_q * scale

    mse = np.mean((W - W_rec) ** 2)

    return mse

for bits in [8, 4, 2]:
    mse = quantize_tensor(W, bits)
    print(f"{bits}-bit Quantization MSE = {mse}")