#!/bin/sh
# Compares the three plans and the programs that were frozen with them with the hashes recorded at the time.
if command -v sha256sum >/dev/null 2>&1; then h="sha256sum"; else h="shasum -a 256"; fi
for p in plan plan2 plan3; do echo "$p.txt and its programs"; grep -v '^#' $p.sha256 | $h -c - || exit 1; done
