# Daughter EIM1 SIMD

How does Daughter decide what to copy when it writes Chinese poetry?
This project reconstructs the EIM1 Daughter transformer in C, then
replaces learned attention calculations with character groups, short
history tables and explicit copy rules. Signed routes replace all four
feed-forward matrix products during discrete generation. Inspect each change
and see where its predictions diverge from the original.

The most discrete version is a **hybrid neural-symbolic model**. We can
trace where it retrieves information. The embeddings, both feed-forward
networks and the vocabulary readout still carry learned computation.
Our [first neuron interventions](DISCRETE.md#what-the-feed-forward-neurons-respond-to)
found a clause-opening signal in both layers.

On x86-64 Linux with AVX2, a single C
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
It maps each unfamiliar Unicode character to the shared symbol ＊
and excludes that symbol from sampling. Malformed UTF-8 is rejected.

For reproducible generation on the same build and C runtime, try

```sh
./build/daughter --seed 42 --length 120 --temperature 0.7 "春風"
```

Length counts new characters and may be zero. Temperature must be
positive and finite. These options also work when starting the REPL.
The seed initializes one random stream for the session.

Run `just clean` to remove the executable, generated files, cached model downloads and Python bytecode. The next build downloads the model again.

Once built, run `./build/daughter` or `./build/daughter "春風"` directly.
The executable needs neither Python nor a network connection.

## Explore the simulations

Run `just notebook` with [uv](https://docs.astral.sh/uv/) installed.
This opens [simulations.py](simulations.py) in Marimo using cached results.
You can explore the data without downloading the checkpoint or building C.

Select **Same prefixes** to isolate next-character decisions or **Sampled
poems** to see how disagreement accumulates. Choose a mode for the map
and move the sequence slider to inspect a row. The notebook highlights
every differing character and outlines the first difference. See
[Rebuild the comparison](#rebuild-the-comparison) for the measurements.

## Inspect the 16 groups
[How discrete mode works](DISCRETE.md) follows one prediction through all four attention heads, both feed-forward networks and the copy pointer.

**The default is `discrete`.** It uses table lookups in all four attention
heads, 31-level feed-forward routes, a rule-based copy pointer and a
recent-group correction to the vocabulary scores. Run `just repl` and try these commands.

```text
/ff 今夜我
/unit 1 58 今夜我
/swap 今夜我
/groups uniform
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

* `/groups uniform` shows the partition used to estimate
  recent context. Every character had equal weight. None of its groups
  are singletons. Group 3 contains 我你妳她們他 and group 8 contains
  一千十兩萬百三二次四七雙.
* `/groups` shows the frequency-weighted partition
  used by the first layer in the default simulation. Four singleton
  groups remain, including 我 and 愛. The largest groups combine many
  rare characters. Exact mode also displays this partition for reference.

## Inspect recognition and expression

Try `/unit 1 58 今夜我`. The last character is 我. Unit 58 activates in
response to this prompt, while its closest output neighbor 123 stays
silent at this position. The command accepts either layer (0 or 1) and
any unit from 0 through 127. It reports the anchor, three aligned
neighbors and three opposed neighbors. The cosine compares original
output columns. Activation and write length are measured separately
for exact and discrete inference.

- `/ff PROMPT` shows activations for the five units studied in ex83.
  The counts describe the signs of each unit's 128 outgoing routes.
- `/swap PROMPT` tests units 58 and 123 in both directions on the exact
  model. Silence removes the recipient's write. Expression borrows the
  donor's output direction. Recognition borrows its input row. Both
  applies the two changes together. The donor stays active.
- `/ablate PROMPT` separates the effects of copy rules, vocabulary
  corrections and feed-forward routing.

All three diagnostics and `/unit` leave your generation mode intact.
A swap affects every visible position for that test. TV measures the
change in the final next-character distribution. For the underlying
experiments see [Feed-forward routing](DISCRETE.md#signed-feed-forward-routes)
and [Neuron families](DISCRETE.md#recognition-and-expression).

## Compare the programs

Use `just poem "今夜的月" exact` for the checkpoint path. Run
`just compare` or enter `/compare PROMPT` to see each program's top
prediction, probability and total variation distance from exact mode.
The comparison runs before temperature and unknown-character filtering.

| Mode | Computation |
|---|---|
| `exact` | All first-layer pairs tabulated exactly, original second layer and pointer |
| `corrected` | First-layer means for 16 groups with 2,048 pair and 32 value exceptions, original second layer and pointer |
| `combined` | Corrected first layer plus contextual second-layer lookups, original pointer |
| `discrete` | Combined heads, signed feed-forward routes, copy rules and vocabulary corrections |

All modes retain the residual additions, positional bias tables and
joint vocabulary/copy softmax. The first three modes and calibration
use dense feed-forward matrices. Discrete generation uses signed routes. The program keeps
the exact tables for calibration and comparison. The 16-group choice
prioritizes inspecting the rules. The [ex80 group sweep](https://github.com/roby2358/agi2/tree/main/poyaysis/ex80#how-many-first-layer-groups)
varied group count from 2 to 384 under seven exception budgets. Group
count alone understates the complexity. Each contextual head also has
6,443 observed pair corrections plus a fallback and 18 score tables of
385 × 385 entries each.

## Separate pointer and decoder changes

Enter `/ablate 夢裏我還有多` or run `./build/daughter --ablate "夢裏我還有多"`.
The exact model supplies the reference. All rows below use the combined attention heads.
The first four use dense feed-forward matrices. The final row switches
both networks to signed routing while keeping both output changes.

| Configuration | Copy scores | Vocabulary correction | Top choice | TV from exact | Copy mass |
|---|---|---|---:|---:|---:|
| combined | Original | Off | 少 31.26% | 0.2563 | 0.44% |
| pointer | Rules | Off | 少 31.16% | 0.2544 | 0.78% |
| decoder | Original | On | 少 27.97% | 0.2106 | 0.49% |
| both | Rules | On | 少 27.86% | 0.2092 | 0.87% |
| discrete | Rules | On | 少 27.81% | 0.2068 | 0.87% |

For this prefix the exact model favors 年 at 26.22%. Most of the
reduction in total variation comes from the vocabulary correction.
Every approximation still chooses 少. Other prefixes can behave differently.

Copy mass sums the probabilities of source positions before duplicate
characters are merged. Vocabulary mass is the remainder. A character
can receive probability from both paths. They share a softmax, so
changing vocabulary scores alone can move the copy mass too.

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

## Rebuild the comparison

Run `just benchmark` with PyTorch, NumPy and safetensors installed.
The benchmark writes [simulations.json](simulations.json). The notebook
reads this file directly, including after `just clean`.

The shared-prefix test compares the top choice at each of 64 positions
in 192 generated sequences (seeds 8140–8141). All programs read the same
history at each position. The balanced control uses 48 shuffled sequences
with equal counts of every token across the batch (seed 8142).

| Mode | Poem agreement | Differences out of 12,288 | Balanced agreement |
|---|---:|---:|---:|
| `exact` | 100% | 0 | 100% |
| `corrected` | 88.90% | 1,364 | 78.03% |
| `combined` | 87.11% | 1,584 | 75.36% |
| `discrete` | 82.93% | 2,098 | 75.62% |

On the same 12,288 poem positions the earlier discrete program with
dense feed-forward layers matched 10,189 reference choices. Signed
routing matched 10,190. Mean TV went from 0.12216 to 0.12224. This is
effectively unchanged fidelity. The value of the change is the ability
to inspect the signed operations.

For sampled poems we start from the first 32 openings (start marker
plus six characters). Each program writes 64 characters and reads back
its own output. PyTorch and C use the same Gumbel draws at each step
(seed 8143, temperature 0.85, unknown character excluded). This couples
the sampling decisions while keeping the usual sampling distribution.
The ordinary REPL uses its own random generator.

| Mode | Different positions out of 2,048 | Median first difference |
|---|---:|---:|
| `exact` | 0 | None |
| `corrected` | 1,224 | 6 |
| `combined` | 1,112 | 5 |
| `discrete` | 1,270 | 3 |

Positions start at one and exclude the opening. A single insertion can
shift many later comparisons. The median excludes identical sequences.
These counts depend on the sampled openings and draws.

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
updates and joint softmax over vocabulary and copy positions. Generation computes the prompt once,
then processes each new position using cached keys, values and clause
cues where needed. After 128 characters it retains the last 64, appends
the next character and rebuilds that window. A fresh prompt also starts
with an empty cache. The fixed-width SIMD kernels require AVX2 and a
width divisible by eight so each key half fills whole four-double vectors. [repl.c](repl.c) handles user input.

With torch and safetensors plus NumPy installed in your Python environment, run
`just test`. This runs the pinned reference implementation and checks
all 384 log probabilities at 803 positions with absolute tolerance 1e-10.
The tests also check corrected and combined modes against Python, window rollover, causality, normalization and paired sampling.

## Model source

The [Sauers/daughter-eim1 model card](https://huggingface.co/Sauers/daughter-eim1)
describes the checkpoint extracted from OpenAI's poetry sampler and the
reference PyTorch port. See [OpenAI's EIM1 report](https://openai.com/index/surprising-agent-behavior-in-eim1/).
The model card specifies no license for the weights. This repository
excludes the weights, generated executable and upstream Python port.
See [fetch.py](fetch.py) for the pinned revision and checksums.

## License

The original simulator code and documentation are available under the
[MIT License](LICENSE). This license does not cover the upstream Daughter
weights, vocabulary or Python port, including upstream material embedded
in generated files.
