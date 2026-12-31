#!/bin/sh
# PyForge full tour: binary mode, onefile mode, JIT, benchmark.
set -e
export PYFORGE_JIT_VERBOSE=1

echo "== doctor =="
python3 -m pyforge doctor || true

echo "== plain binary =="
python3 examples/fib.py -n 34
python3 -m pyforge compile examples/fib.py -o dist/fib
./dist/fib -n 34

echo "== multi-file binary (follow-imports) =="
python3 -m pyforge compile examples/app.py -o dist/app
./dist/app --name Ada -n 100

echo "== standalone onefile =="
python3 -m pyforge compile examples/app.py --onefile -o dist/app_onefile
./dist/app_onefile --name Ada -n 100

echo "== JIT =="
python3 examples/jit_demo.py

echo "== bench (fib only, quick) =="
python3 -m pyforge bench --only fib --runs 1

echo "DONE — see ./dist/"
