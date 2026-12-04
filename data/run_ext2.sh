#!/bin/bash
cd "$(dirname "$0")/../src"
echo "=== start $(date)"
python extensions2.py run aware --model gpt --budget 1
python extensions2.py run aware --model haiku --budget 1.5
python extensions2.py run code --coder gpt --budget 1
python extensions2.py run code --coder sonnet --budget 2.5
python extensions2.py run random --model gpt --samples 20 --budget 2
python extensions2.py run random --model haiku --samples 20 --budget 3
python extensions2.py run random --model sonnet --samples 10 --budget 3.5
echo "=== ALL DONE $(date)"
