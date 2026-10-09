#!/bin/bash
OUT=/mnt/dane/synth_data/kolek_v1
cd "$(dirname "$0")"
for i in $(seq 1 16); do
    echo "=== Partia $i / 16 - start $(date '+%H:%M:%S') ==="
    blenderproc run generate_probe_dataset.py --scenes 50 --views 5 --out $OUT "$@" 2>&1 \
        | grep -E "Finished rendering|Error|Traceback"
    echo "    obrazow lacznie: $(find $OUT -name '*.jpg' -path '*rgb*' | wc -l)"
done
echo "=== KONIEC $(date '+%H:%M:%S') ==="