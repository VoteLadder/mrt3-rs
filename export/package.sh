#!/usr/bin/env bash
# Private local bundle. Never upload third-party binaries or weights automatically.
set -eo pipefail
cd "$(dirname "$0")/.."
source export/env.sh
set -u
out=${1:-dist/mrt3-linux-sm86}
engine=${2:-engines/hybrid}
[[ ! -e $out ]] || { printf 'Choose a new directory: %s\n' "$out" >&2; exit 1; }
cargo build --locked --release -p mrt3-cli
mkdir -p "$out"/{bin,lib,engines/hybrid/{encode,generate},models/resources/musiccoca,notices}
install -m755 export/launch.sh "$out/mrt3"
install -m755 target/release/mrt3 "$out/bin/mrt3"
cp -L --reflink=auto "$LITERT_LIB/libLiteRt.so" "$PJRT_PLUGIN" "$out/lib/"
for dir in cuda_runtime cuda_nvrtc cublas cudnn cufft nvjitlink; do
    cp -L --reflink=auto "$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/$dir/lib/"*.so* "$out/lib/"
done
for stage in encode generate; do
    cp -L --reflink=auto "$engine/$stage/"{buffers.bin,layout.txt,pjrt.bin,shapes.json} "$out/engines/hybrid/$stage/"
done
cp -L --reflink=auto models/resources/musiccoca/{spm.model,text_encoder.tflite,mapper.tflite,pretrained_vector_quantizer.tflite} "$out/models/resources/musiccoca/"
cp vendor/magenta-realtime/{LICENSE,MODEL-MRT3.md} "$out/notices/"
cp docs/RUNTIME.md "$out/README.md"
(cd "$out"; env -i PATH=/usr/bin:/bin HOME="$HOME" ./mrt3 --help; du -sh .)
