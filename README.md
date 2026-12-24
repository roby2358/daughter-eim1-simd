# Daughter EIM1 SIMD

Generate Chinese poetry on an x86-64 Linux CPU with AVX2. A single C
executable runs the step-400 Daughter transformer. The first build downloads
the pinned Python implementation, checkpoint and character vocabulary,
verifies their SHA-256 hashes, and transpiles the model into C.

## Try it

Install just, Python 3.9 or newer, curl and GCC or Clang. If cc is unavailable,
the build uses uv to run Zig's C compiler.

```sh
git clone https://github.com/roby2358/daughter-eim1-simd.git
cd daughter-eim1-simd
just build
just compare
just poem
just poem "今夜的月"
just repl
```

Run `just poem` to choose one of ten openings at random, or supply your own with `just poem "春風"`.

In the REPL, type a Chinese prompt, enter `~` to start from scratch,
or type `/quit`. Each prompt starts a fresh poem. The program adds the
initial `~` marker if needed and prints your prompt plus 80 sampled
characters at temperature 0.85. The model recognizes 384 characters.
It maps unknown characters to a shared symbol.

Run `just clean` to remove the executable, generated files, cached model downloads and Python bytecode. The next build downloads the model again.

Once built, run `./build/daughter` or `./build/daughter "春風"` directly.
The executable needs neither Python nor a network connection.

## Compare attention programs

**Combined mode is the default** for the executable, `just poem` and
`just repl`. It uses lookups for all four attention heads. Run
`just poem "今夜的月" exact` or enter `/mode exact` in the REPL for
the original numerical behavior. Try `/mode discrete` to replace the copy pointer with lookup rules too.
Switch back with `/mode combined`.

`just compare` shows the most likely next character for 夢裏我還有多.
Try `just compare "春風"` for another prefix. The default example gives
the following results on the pinned checkpoint.

| Mode | Next | Probability | TV from exact |
|---|---|---:|---:|
| exact | 年 | 26.22% | 0 |
| rules | 少 | 32.23% | 0.2254 |
| corrected | 年 | 23.01% | 0.0517 |
| uniform | 少 | 27.19% | 0.1539 |
| combined | 少 | 20.20% | 0.0831 |
| discrete | 少 | 20.21% | 0.0837 |

Here 多年 means many years and 多少 means how much or how many.
TV is half the sum of absolute probability differences over all 384
tokens. Compare uses raw model probabilities, before temperature or
unknown-token filtering. It leaves the current mode intact.

```text
/help
/compare 夢裏我還有多
/mode combined
今夜的月
/mode uniform
/groups
/mode exact
/quit
```

Use `just poem "今夜的月" corrected` for a single sample or
`./build/daughter --mode uniform` to start in uniform mode.
Run `./build/daughter < example.txt` for a scripted tour.

The exact path precomputes the two halves of every first-layer
attention score and each projected value at initialization. Each head
then uses table lookups, its original positional bias, softmax and
weighted sums. Every mode retains the original residuals, feed-forward
layers and joint vocabulary/copy softmax. The executable keeps
the exact tables in memory for comparison.

[groups.json](groups.json) contains the frozen character assignments
and exception indices from poyaysis/ex80. The numerical entries are
computed in C from the pinned weights. Each group was discovered by
clustering the two heads' query scores, key scores and projected values.
The rules average scores by ordered group pair and character equality,
and values by group. The exceptions restore exact entries selected by
frequency-weighted squared error on 768 fit sequences.

* `rules` uses the 41 frequency-weighted groups without exceptions.
* `corrected` restores 2,061 ordered pair entries and 32 character values.
* `uniform` uses 41 groups discovered with equal character weights and
  restores 2,043 pairs and 32 values.

* `combined` uses the corrected first layer and expanded contextual
  lookup tables for both second-layer heads.
* `discrete` uses the same four heads as `combined` and replaces the
  pointer's query and key projections with 20 additive rules.

The first-layer tables in `corrected` and `uniform` use the same number of numerical entries.
`/groups` displays the active partition, or the frequency partition
when exact mode is selected. These are approximate simulations.
Sampling can amplify even small differences over the length of a poem.

## Contextual lookup tables

On first use of combined or discrete mode (including `/compare`), the executable
runs the exact first layer on 768 frozen, 64-token calibration sequences
from ex80. [calibration.txt](calibration.txt) contains token IDs sampled
from the pinned model at temperature 0.85 in batches of 96 using seeds
8000 through 8007. The transpiler embeds the IDs in C. No additional
model files, Python or network access are needed at runtime.

[context.c.in](context.c.in) estimates the average normalized input for
each character, then estimates successive corrections from the two
preceding characters. It uses the original second-layer projections
once to build score tables and value vectors. During generation each
head adds scores for pairs of short histories and the positional bias,
then applies softmax across all visible positions. Values include a
correction for the preceding character pair, shrunk by n/(n+3) for
n observations. Unseen pairs get zero correction. The tables remain
in memory for the process lifetime. Calibration uses temporary memory
that is released before generation.

## Discrete pointer

Try `just poem "春風來，秋雨來。秋" discrete`. The pointer scores each
visible position as a possible source for the next character. A repeated
秋 can favor copying the 雨 that followed its earlier occurrence.

On first use per process, [pointer.c.in](pointer.c.in) runs the exact
model on the same 768 calibration sequences. Each table estimates the
remaining error from the previous rules after removing position bias.
During generation the program adds table entries for character matches,
groups, up to three characters of matching history, pair exceptions and
distance. It adds back position bias and pools probability across repeated
characters. The pointer uses no query or key matrix products during
generation. Calibration still uses the checkpoint.

The rules tend to overcopy on ex80's swapped-cue probes. The learned
pointer remains the default. Running the standalone C program on ex80's
pointer sample (seeds 8160–8162) reproduced the Python experiment's
84.12% poem agreement and 75.55% balanced agreement. The benchmark
below uses seeds 8140–8142.

## Next-character agreement

Run `just benchmark` with PyTorch, NumPy and safetensors installed.
This compares the standalone executable with the pinned model on
192 fresh generated sequences and 48 shuffled sequences containing
equal counts of each vocabulary item. All modes receive the same
prefix at each step. The test measures agreement on next characters.
Small differences can compound in a freely sampled poem.

| Mode | Generated poems (12,288 positions) | Balanced vocabulary (3,072 positions) |
|---|---:|---:|
| `combined` (default) | 89.44% | 78.09% |
| `discrete` | 84.39% | 77.25% |
| `corrected` | 92.00% | 79.85% |

On a separate set of 803 test positions, `exact` matched the reference
top choice throughout. The largest absolute log probability difference
was 7.11 × 10⁻¹⁵ across all 384 characters.

The earlier ex80 first-layer study used different samples of the same
sizes. It measured 87.28% / 79.33% for `rules`, 92.46% / 80.24% for
`corrected`, and 91.86% / 82.49% for `uniform` (poems / balanced).

## Implementation and tests

Run `just transpile` to produce `build/daughter.c` and `build/daughter.h`.
[transpile.py](transpile.py) parses the pinned Python source without
running it. It expands the loops over layers and heads and binds each
operation to its named tensors. The 638,976 numbers appear as exact
hexadecimal C literals, widened from float32 to double precision.
There is no binary payload or checkpoint reader in the generated code.

The transpiler specializes this version of Daughter. The operation
implementations live in [kernels.c.in](kernels.c.in), including the
four-lane SIMD dot product. The Python pass emits the call sequence.
Changing the network architecture may require changes to both.

After transpilation you can copy just the generated pair and `repl.c`
into an empty directory and build there without Python or model files.

```sh
cc -O2 -mavx2 -ffp-contract=off daughter.c repl.c -lm -o daughter
./daughter "春風"
```

The generated program uses four double-precision lanes for dot products.
It follows the reference's two layers, paired-character keys, residual
updates and joint softmax over vocabulary and copy positions. Every step
recomputes the visible window. At 128 characters it retains the last 64
before appending another character. [repl.c](repl.c) handles user input.

With torch and safetensors plus NumPy installed in your Python environment, run
`just test`. This runs the pinned reference implementation and checks
all 384 log probabilities at 803 positions with absolute tolerance 1e-10.
The approximate modes are checked independently over the full vocabulary, including the context window rollover in combined mode. The C sampler uses a different random number generator from PyTorch.

## Model source

The [Sauers/daughter-eim1 model card](https://huggingface.co/Sauers/daughter-eim1)
describes the checkpoint extracted from OpenAI's poetry sampler and the
reference PyTorch port. See [OpenAI's EIM1 report](https://openai.com/index/surprising-agent-behavior-in-eim1/).
The model card specifies no license for the weights. This repository
excludes the weights, generated executable and upstream Python port.
See [fetch.py](fetch.py) for the pinned revision and checksums.
