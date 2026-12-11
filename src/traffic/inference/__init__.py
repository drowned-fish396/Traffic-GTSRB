"""Deployment-side code: class names, preprocessing and ONNX inference.

Only numpy, pillow and onnxruntime may be imported here (never torch, pandas or sklearn), so the ONNX
deployment environment stays small. tests/test_inference_boundary.py enforces this.
"""
