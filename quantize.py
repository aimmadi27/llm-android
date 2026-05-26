from onnxruntime.quantization import quantize_dynamic, QuantType

quantize_dynamic(
    "checkpoints/model.onnx",
    "checkpoints/model_int8.onnx",
    weight_type=QuantType.QInt8,
)
print("Quantized model saved to checkpoints/model_int8.onnx")
