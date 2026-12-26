#!/bin/sh
# Compares the input files with the versions used in the paper. A missing file stops the run, another version only gives a warning.
cd data || exit 1
if command -v sha256sum >/dev/null 2>&1; then h="sha256sum"; else h="shasum -a 256"; fi
missing=0; other=0
while read -r hash name; do
  if [ ! -f "$name" ]; then echo "missing: $name"; missing=1; continue; fi
  now=$($h "$name" | cut -c1-64)
  if [ "$now" = "$hash" ]; then echo "OK        $name"; else echo "DIFFERENT $name"; other=1; fi
done < CHECKSUMS.txt
if [ $other = 1 ]; then echo "Files marked DIFFERENT are other versions than those used in the paper; numbers will differ."; fi
if [ $missing = 1 ]; then echo "README.md says where the files come from."; exit 1; fi
