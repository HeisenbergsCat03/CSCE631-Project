#!/bin/bash
cd "$(dirname "$0")/../src"
echo "=== start $(date)"
python run.py partB --model sonnet --trials 30 --conditions private --workers 6 --budget 9
python run.py partA --model sonnet --samples 10 --cot off --repair --workers 6 --budget 2
python run.py partA --model sonnet --samples 10 --cot on --cot-cap 8000 --workers 6 --budget 4
echo "=== ALL DONE $(date)"
