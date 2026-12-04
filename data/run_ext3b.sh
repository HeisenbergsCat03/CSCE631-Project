#!/bin/bash
cd "$(dirname "$0")/../src"
echo "=== start $(date)"
python3 extensions3.py run assure --model sonnet --budget 5.0
python3 extensions3.py run tool --model haiku --samples 5 --budget 1.0
python3 extensions3.py run tool --model sonnet --samples 5 --budget 5.0 --workers 4
echo "=== ALL DONE $(date)"
