#!/bin/sh
# Assembles dist/windows/gtklip with gtklip.exe, its DLLs and ffmpeg/ffprobe.
# Run inside an MSYS2 UCRT64 shell after `meson compile -C build`.
set -eu

root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
build="$root/build"
out="$root/dist/windows/gtklip"
exe="$build/gtklip.exe"

if [ ! -f "$exe" ]; then
  echo "No se encontró $exe. Compilá primero con: meson setup build && meson compile -C build" >&2
  exit 1
fi

rm -rf "$out"
mkdir -p "$out"
cp "$exe" "$out/"

# Every non-system DLL the exe needs, resolved from the UCRT64 bin dir.
bin="${MINGW_PREFIX:-/ucrt64}/bin"
if command -v ntldd >/dev/null 2>&1; then
  ntldd "$exe" | awk '/=>/ {print $3}' | while read -r dll; do
    case "$dll" in
      /windows/*|/c/Windows/*|C:\\Windows*) ;;
      *) [ -f "$dll" ] && cp "$dll" "$out/" ;;
    esac
  done
else
  echo "Aviso: ntldd no está; copiando DLLs típicos de GTK desde $bin" >&2
  for dll in libgtk-4-1.dll libglib-2.0-0.dll libgobject-2.0-0.dll libgio-2.0-0.dll \
             libgdk_pixbuf-2.0-0.dll libsoup-3.0-0.dll libsqlite3-0.dll libonnxruntime.dll; do
    [ -f "$bin/$dll" ] && cp "$bin/$dll" "$out/"
  done
fi

# ONNX Runtime ships outside the MSYS2 tree.
cp "$root/third_party/onnxruntime/lib/onnxruntime.dll" "$out/" 2>/dev/null || true
cp "$root/third_party/onnxruntime/lib/onnxruntime_providers_shared.dll" "$out/" 2>/dev/null || true

# ffmpeg/ffprobe next to the exe: GLib's spawn searches the exe directory on Windows.
for tool in ffmpeg.exe ffprobe.exe; do
  if [ -f "$bin/$tool" ]; then
    cp "$bin/$tool" "$out/"
  fi
done
if [ ! -f "$out/ffmpeg.exe" ]; then
  echo "Aviso: no hay ffmpeg.exe en $bin; el usuario deberá instalarlo aparte" >&2
fi

echo "Listo: $out"
