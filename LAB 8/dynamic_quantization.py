import torch
from torch.quantization import quantize_dynamic
import time

torch.backends.quantized.engine = "fbgemm"

quantized_model = quantize_dynamic(
    model,
    {torch.nn.Linear},
    dtype=torch.qint8
)

start = time.time()
output = quantized_model(inputs)
latency = time.time() - start

print("Latency:", latency)

torch.save(quantized_model.state_dict(),
           "dynamic_quantized_model.pth")