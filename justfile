set quiet
set positional-arguments

build: transpile
    #!/bin/sh
    set -eu
    set -- -O2 -mavx2 -ffp-contract=off -Wall -Wextra -Ibuild build/daughter.c repl.c -lm -o build/daughter
    if command -v cc >/dev/null; then
        cc "$@"
    else
        uv tool run --from ziglang==0.14.1 python -m ziglang cc "$@"
    fi

transpile:
    #!/bin/sh
    set -eu
    export OPENBLAS_NUM_THREADS=1
    if python3 -c 'import numpy' 2>/dev/null; then
        python3 transpile.py
    else
        uv run --no-project --with numpy python transpile.py
    fi

repl: build
    ./build/daughter

poem prompt="" mode="intertwined": build
    ./build/daughter --mode "$2" "$1"

test: build
    PYTHONPATH="build${PYTHONPATH:+:$PYTHONPATH}" python3 -m unittest discover -s test

clean:
    rm -rf -- build .ruff_cache __pycache__ test/__pycache__

compare prompt="夢裏我還有多": build
    ./build/daughter --compare "$1"

benchmark: build
    PYTHONPATH="build${PYTHONPATH:+:$PYTHONPATH}" python3 test/benchmark.py

notebook:
    uv run --isolated --with marimo==0.26.1 --with plotly==7.3.0 marimo edit simulations.py

cc-features: transpile
    PYTHONPATH="build${PYTHONPATH:+:$PYTHONPATH}" python3 probe_ff.py

cc-projection: transpile
    PYTHONPATH="build${PYTHONPATH:+:$PYTHONPATH}" python3 fit_projection.py

cc-values:
    PYTHONPATH="build${PYTHONPATH:+:$PYTHONPATH}" python3 fit_values.py

cc-pointer:
    PYTHONPATH="build${PYTHONPATH:+:$PYTHONPATH}" python3 fit_pointer.py

cc-axes: build
    python3 audit_axes.py

cc-structure: transpile
    OPENBLAS_NUM_THREADS=1 python3 inspect_exact.py

cc-verify: build
    PYTHONPATH="build:test${PYTHONPATH:+:$PYTHONPATH}" python3 -m unittest test_exact test_stages test_simulations test_relay

cc-phonetics: transpile
    PYTHONPATH="build${PYTHONPATH:+:$PYTHONPATH}" OPENBLAS_NUM_THREADS=1 python3 phonetics.py
