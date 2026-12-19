#!/usr/bin/env bash
# Rebuilds the FP16 TensorRT engine on NVIDIA Jetson Orin from models/yolo11n.onnx
set -euo pipefail

TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"
ONNX_PATH="models/yolo11n.onnx"
ENGINE_PATH="models/yolo11n.engine"

if [ ! -f "$ONNX_PATH" ]; then
  echo "Error: $ONNX_PATH not found." >&2
  exit 1
fi

echo "[BUILD] Compiling $ONNX_PATH -> $ENGINE_PATH (FP16)..."
"$TRTEXEC" \
  --onnx="$ONNX_PATH" \
  --saveEngine="$ENGINE_PATH" \
  --fp16
echo "[DONE] Engine saved to $ENGINE_PATH"
