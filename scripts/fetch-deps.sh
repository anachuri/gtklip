#!/bin/sh
# Downloads ONNX Runtime and the CLIP ViT-B/32 ONNX weights used by gtklip.
# URLs checked against the upstream release pages on 2026-12-19.
set -eu

root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
mkdir -p "$root/models" "$root/third_party"

case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) os=windows ;;
  *) os=linux ;;
esac

if [ "$os" = windows ]; then
  ort_url="https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-win-x64-1.32.0.zip"
  if [ ! -f "$root/third_party/onnxruntime/lib/onnxruntime.dll" ]; then
    tmp=$(mktemp -d)
    echo "Descargando ONNX Runtime 1.32.0 (Windows)…"
    curl -fL --retry 3 -o "$tmp/ort.zip" "$ort_url"
    if command -v unzip >/dev/null 2>&1; then
      unzip -q "$tmp/ort.zip" -d "$tmp"
    else
      python3 -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$tmp/ort.zip" "$tmp"
    fi
    rm -rf "$root/third_party/onnxruntime"
    mv "$tmp/onnxruntime-win-x64-1.32.0" "$root/third_party/onnxruntime"
    rm -rf "$tmp"
  fi
else
  ort_url="https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-linux-x64-1.32.0.tgz"
  if [ ! -f "$root/third_party/onnxruntime/lib/libonnxruntime.so" ]; then
    tmp=$(mktemp -d)
    echo "Descargando ONNX Runtime 1.32.0…"
    curl -fL --retry 3 -o "$tmp/ort.tgz" "$ort_url"
    tar -xzf "$tmp/ort.tgz" -C "$tmp"
    rm -rf "$root/third_party/onnxruntime"
    mv "$tmp/onnxruntime-linux-x64-1.32.0" "$root/third_party/onnxruntime"
    rm -rf "$tmp"
  fi
fi

base="https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main"
fetch() {
  url=$1
  dest=$2
  bytes=$3
  if [ -f "$dest" ] && [ "$(wc -c < "$dest")" -eq "$bytes" ]; then
    echo "Ya está $dest"
    return
  fi
  if [ -f "$dest" ] && [ "$(wc -c < "$dest")" -gt "$bytes" ]; then
    rm -f "$dest"
  fi
  echo "Descargando $dest…"
  curl -fL --retry 3 -C - -o "$dest" "$url" || {
    rm -f "$dest"
    curl -fL --retry 3 -o "$dest" "$url"
  }
  got=$(wc -c < "$dest")
  if [ "$got" -ne "$bytes" ]; then
    echo "Tamaño inesperado de $dest: $got (se esperaban $bytes)" >&2
    exit 1
  fi
}

# Sizes are the Git LFS sizes published for these files.
fetch "$base/onnx/vision_model.onnx" "$root/models/clip-vision.onnx" 351685709

mbase="https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1/resolve/main"
fetch "$mbase/onnx/model.onnx" "$root/models/mclip-text.onnx" 539049415
fetch "$mbase/vocab.txt" "$root/models/mclip-vocab.txt" 995526

dense="$root/models/mclip-dense.bin"
if [ ! -f "$dense" ] || [ "$(wc -c < "$dense")" -ne 1572864 ]; then
  dense_st="$root/models/mclip-dense.safetensors"
  fetch "$mbase/2_Dense/model.safetensors" "$dense_st" 1572984
  python3 - "$dense_st" "$dense" << 'PY'
import json, struct, sys
src, dest = sys.argv[1], sys.argv[2]
data = open(src, "rb").read()
n = struct.unpack_from("<Q", data, 0)[0]
header = json.loads(data[8:8 + n])
tensor = header["linear.weight"]
if tensor["dtype"] != "F32" or tensor["shape"] != [512, 768]:
    raise SystemExit("se esperaba linear.weight F32 [512, 768]")
start, end = tensor["data_offsets"]
raw = data[8 + n + start:8 + n + end]
if len(raw) != 1572864:
    raise SystemExit("tamaño de la matriz: %d" % len(raw))
open(dest, "wb").write(raw)
PY
  rm -f "$dense_st"
fi

fetch "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin" \
  "$root/models/ggml-base.bin" 147951465

whisper_dir="$root/third_party/whisper.cpp"
if [ ! -f "$whisper_dir/libwhisper.a" ]; then
  tmp=$(mktemp -d)
  echo "Descargando whisper.cpp 1.6.2…"
  curl -fL --retry 3 -o "$tmp/whisper.tar.gz" \
    "https://github.com/ggml-org/whisper.cpp/archive/refs/tags/v1.6.2.tar.gz"
  tar -xzf "$tmp/whisper.tar.gz" -C "$tmp"
  rm -rf "$whisper_dir"
  mv "$tmp/whisper.cpp-1.6.2" "$whisper_dir"
  rm -rf "$tmp"
  make -C "$whisper_dir" -j"$(nproc)" libwhisper.a
fi

echo "Listo. Compilá con: meson setup build && meson compile -C build"
