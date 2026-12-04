#!/bin/bash
cd "$(dirname "$0")/../src"
echo "=== start $(date)"
python3 extensions2.py run aware --model sonnet --budget 1.5
python3 extensions3.py run assure --model gpt --budget 1.0
python3 extensions3.py run assure --model haiku --budget 2.5
python3 extensions3.py run tool --model gpt --samples 20 --budget 2.0
python3 extensions3.py run tool --model haiku --samples 20 --budget 4.0
python3 extensions3.py run assure_post --model haiku --budget 2.5
python3 extensions3.py run tool --model sonnet --samples 10 --budget 7.0 --workers 4
python3 extensions3.py run assure --model sonnet --budget 5.0
echo "=== ALL DONE $(date)"
