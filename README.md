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

## Inspect the 16 groups

**The default is `discrete`.** It uses table lookups in all four attention
heads, a rule-based copy pointer and a recent-group correction to the
vocabulary scores. Run `just repl` and try these commands.

```text
/mode uniform
/groups
/inspect 春風吹過山，秋雨
/inspect 春風吹過山，秋雨落在
/compare 夢裏我還有多
/mode discrete
今夜的月
/quit
```

After 秋雨 the next slot is 3. The first example marks 吹 as a match.
After 秋雨落在 the next slot is 5. The second example marks 春 as an
earlier opening. `/inspect` always shows the full discrete calculation
and leaves the current generation mode unchanged. Source positions are
zero-based, including the start marker. The four numerical columns show
additions to each position's copy score before softmax. The final line
shows the vocabulary correction for the winning character.

A match can have a near-zero alignment correction. The role table already
knows that a second-position query is looking at a third-position
candidate. The next rule fits only the remaining error. A marker in
the Rule column identifies a relationship and does not guarantee a bonus.

The two partitions in [groups.json](groups.json) come from cutting two
ex80 Ward trees at 16 groups. They cluster characters by first-layer
query scores, key scores and projected values. The groups describe
similar behavior and can mix several meanings.

* `/mode uniform` then `/groups` shows the partition used to estimate
  recent context. Every character had equal weight. None of its groups
  are singletons. Group 3 contains 我你妳她們他 and group 8 contains
  一千十兩萬百三二次四七雙.
* `/mode corrected` then `/groups` shows the frequency-weighted partition
  used by the first layer in the default simulation. Four singleton
  groups remain, including 我 and 愛. The largest groups combine many
  rare characters. Exact mode also displays this partition for reference.

## Compare the programs

Use `just poem "今夜的月" exact` for the checkpoint path. Run
`just compare` or enter `/compare PROMPT` to see each program's top
prediction, probability and total variation distance from exact mode.
The comparison runs before temperature and unknown-character filtering.

| Mode | Computation |
|---|---|
| `exact` | All first-layer pairs tabulated exactly, original second layer and pointer |
| `rules` | First-layer means by ordered frequency group pair and character equality, no exceptions |
| `corrected` | Restore 2,048 pair and 32 character value entries selected by frequency-weighted error |
| `uniform` | Same correction budget with uniform groups |
| `combined` | Corrected first layer plus contextual second-layer lookups, original pointer |
| `base` | Combined heads plus the original 20 discrete copy rules |
| `roles` | Base plus query and candidate clause roles |
| `aligned` | Roles plus prediction-relative matches and earlier openings |
| `theme` | Aligned plus recent-group effects on copying |
| `discrete` | Theme plus recent-group corrections to the vocabulary decoder |

The program retains the original residuals, feed-forward layers,
positional bias tables and joint vocabulary/copy softmax. It keeps
the exact tables for calibration and comparison. The 16-group choice
prioritizes inspecting the rules. It does not minimize executable size.

## Contextual lookup tables

On first use of any contextual mode (including `/compare`), the executable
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

The structural rules count characters since `~`, Chinese comma, full
stop, question mark, exclamation mark or newline. Delimiters have slot
zero. Roles distinguish slots 0, 1, 2, 3 and 4 or later. For predictions
1–3 we test whether a source in an earlier clause occupies that slot.
Later predictions test whether a source opens an earlier clause.
These are explicit approximations of ex80's distance findings. The
simulator never has to infer a slot from two attention decay slopes.

Recent context uses the last eight visible positions, including the
current one, with integer weights 8 through 1. Delimiters, spaces and
unknown tokens get no vote. The most heavily weighted uniform group
and the accumulated evidence for each source group index two copy
tables. The decoder adds the mean exact-minus-combined logit residual
for the winning group, shrunk by n/(n+8). No evidence gives zero decoder
adjustment. These are empirical group associations, not a semantic
parser. All corrections come from the existing calibration batch, with
no gradient training.

## Next-character agreement

Run `just benchmark` with PyTorch, NumPy and safetensors installed.
This compares the standalone executable with the pinned model on
192 fresh generated sequences and 48 shuffled sequences containing
equal counts of each vocabulary item. All modes receive the same
prefix at each step. The test measures agreement on next characters.
Small differences can compound in a freely sampled poem.

| Mode | Generated poems (12,288 positions) | Balanced vocabulary (3,072 positions) |
|---|---:|---:|
| `rules` | 82.63% | 76.76% |
| `corrected` | 88.90% | 78.03% |
| `uniform` | 88.90% | 78.65% |
| `combined` | 87.11% | 75.36% |
| `base` | 82.63% | 74.74% |
| `roles` | 82.55% | 74.77% |
| `aligned` | 82.54% | 74.77% |
| `theme` | 82.68% | 74.77% |
| `discrete` (default) | 82.92% | 75.23% |

On seeds 8140–8142 the full rules gained 36 correct top choices over
`base` on poems. Most of the gain came from the decoder correction.
The original 64-group discrete baseline scored 84.65% on those poems.

On a separate set of 803 test positions, `exact` matched the reference
top choice throughout. The largest absolute log probability difference
was 7.11 × 10⁻¹⁵ across all 384 characters.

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
The tests check first-layer variants and combined mode against Python, including window rollover. They also check the discrete stages for causality and normalization. The C sampler uses a different random number generator from PyTorch.

## Model source

The [Sauers/daughter-eim1 model card](https://huggingface.co/Sauers/daughter-eim1)
describes the checkpoint extracted from OpenAI's poetry sampler and the
reference PyTorch port. See [OpenAI's EIM1 report](https://openai.com/index/surprising-agent-behavior-in-eim1/).
The model card specifies no license for the weights. This repository
excludes the weights, generated executable and upstream Python port.
See [fetch.py](fetch.py) for the pinned revision and checksums.
