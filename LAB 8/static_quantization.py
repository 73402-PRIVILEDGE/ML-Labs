import torch
import torch.quantization as quant

torch.backends.quantized.engine = "fbgemm"

model.eval()

model.qconfig = quant.get_default_qconfig("fbgemm")

quant.prepare(model, inplace=True)

# Calibration
for images, labels in calibration_loader:
    model(images)

quant.convert(model, inplace=True)

torch.save(model.state_dict(),
           "static_quantized_model.pth")