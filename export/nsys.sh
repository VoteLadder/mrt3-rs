#!/bin/bash
# Capture individual nodes inside CUDA graphs. Older importers may retain only a partial trace.
set -eu
file=local/$1
source export/env.sh
nsys profile --cuda-graph-trace=node --trace=cuda --sample=none --cpuctxsw=none --stats=false --output="$file" target/release/examples/bench "$2" || test -s "$file.qdstrm"
if [ ! -f "$file.nsys-rep" ]; then
 q=/usr/lib/nsight-systems/host-linux-x64
 LD_LIBRARY_PATH=$q "$q/QdstrmImporter" --input-file "$file.qdstrm" --output-file "$file.nsys-rep" || test -s "$file.nsys-rep"
fi
nsys export --type sqlite --output="$file.sqlite" "$file.nsys-rep"
python export/prof.py "$file.sqlite"
