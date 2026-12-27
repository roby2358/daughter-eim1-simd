# Daughter EIM1 SIMD

> We heard the whale begin a long, low song<br>
> and marked the place she broke it off to breathe.<br>
> We built a mouth that sang the whole song through.<br>
> It took us longer to put back the breath.

Run the EIM1 Daughter poetry model in C and inspect how it chooses
the next Chinese character. One executable provides four modes.

| Mode | What it computes | Agreement with Daughter |
|---|---|---:|
| `exact` | Full-precision [procedural reconstruction](#how-exact-works) with every value direction | 100.00% |
| `corrected` | Exact recent reads, 16 character groups and rank-eight value corrections for older positions | 95.78% |
| `intertwined` (default) | Corrected first-layer attention, rank-64 second-layer attention, signed feed-forward routes and a rank-24 pointer | 95.03% |
| `discrete` | Compiled FF0 evidence, rule-based copy locations, rank-24 copy share and vocabulary correction | 90.05% |

Agreement counts matching top choices on [12,288 shared prefixes](#rebuild-the-comparison).
All modes retain learned weights. The [discrete walkthrough](DISCRETE.md)
traces a prediction from character groups to candidate probabilities.
[The intertwiner](INTERTWINER.md) explains the projection used by the
two reduced modes. [Experiment 99](experiments/ex99.md) follows a single
changed character through the projection and back into the poem.

## Why C?

Writing Daughter in procedural C lets us show which steps we understand.
For example, we can separate how much probability Daughter gives to
copying from how it divides that probability among earlier characters.
We can then change one decision and measure what happens to the poem.

The code also shows where our understanding ends. We can [trace the
evidence that makes a neuron fire](#what-made-a-condition-fire) and
still have no name for the idea it recognizes.

[The copyist](POEM.md) · An original poem for the simulator

## Try it

The first build downloads the pinned step-400 checkpoint, vocabulary
and Python implementation, verifies their hashes and generates C.
The executable targets x86-64 Linux with AVX2.

Install just, Python 3.9 or newer, curl and GCC or Clang. The transpiler
uses NumPy for the full SVD. If NumPy is missing, the build uses uv to
provide it in an isolated environment. If cc is unavailable,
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

The visible-length slider shows which first-layer reads stay exact
as a prefix grows. The discarded-direction plot compares state
variance and write energy with the effect of restoring one direction
at a time on the final decision of each shared poem prefix.

## Inspect a prediction

Run `just repl` and try these commands.

```text
/ff 今夜我
/unit 0 5 今夜我
/unit 1 58 今夜我
/swap 今夜我
/groups uniform
/groups
/sound 君同與，年
/relay 春風夜。月
/descriptors 琴
/descriptors 26
/ledger 我愛你，你愛
/remainder 月音。我也
/restore 8 月音。我也
/inspect 春風吹過山，秋雨
/inspect 春風吹過山，秋雨落在
/compare 夢裏我還有多
/mode discrete
今夜的月
/quit
```

Use `/descriptors 琴` to see the positive coordinates of the fixed
descriptor and the six closest other characters by descriptor cosine.
`/descriptors 26` lists the characters positive on that coordinate,
including 琴, 弦 and 歌. These overlapping features differ from the
16 mutually exclusive attention groups. The [thematic probes](INTERTWINER.md#does-the-projection-preserve-a-theme)
measure how changes in those features affect predictions.

Try `/ledger 我愛你，你愛` to see how discrete mode scores each candidate.
The first block favors 你, the second shifts the lead to 我, and copying
narrows the gap while 我 stays ahead. The [candidate scores](DISCRETE.md#follow-the-candidate-scores)
come from the same C procedure used for generation. The command leaves
your current mode unchanged.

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

## Inspect the 16 groups

The two partitions in [groups.json](groups.json) come from cutting two
Ward clustering trees at 16 groups. They cluster characters by first-layer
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

## How exact works

Follow one character through [append_exact](exact.c.in). The procedure
evaluates the learned relationships directly. It keeps all 128 directions
per second-layer head. Its numbers still come from the checkpoint.

At startup, `compose_inputs` builds every character from its identity,
associations (coordinates 0–95) and sound (96–127). All modes use these
inputs. Each row of the learned input projection scores the same property
lists as the exact decoder, with its own weights. Associations can include
grammar and familiar word pairings. The two blocks are useful experimental
handles and neither has a guaranteed exclusive function.

1. **Look up the first two heads.** [Character tables](rules.c.in) hold
   the two halves of each pair score and each character's complete value
   write. A preceding key contributes zero at the start of a sequence.
   `first_reads` collects the local and broad messages separately before
   adding both to the input. Both heads can read the whole visible prefix.
2. **Apply the active conditions.** Both feed-forward stages test 128
   learned directions against the normalized state. Each positive response
   adds its strength times that unit's output column to the residual.
3. **Retrieve from context.** For each second-layer head, compile two
   relations from the previous and current halves of the key and query
   matrices. Score each earlier position and the current one, add the
   positional bias and normalize. Both heads read the same pre-layer states.
4. **Express the retrieved state.** Pool the states using those weights.
   The transpiler factors the full value-to-output product as
   `W_output W_value = U Σ Vᵀ` in column-vector notation. Each right singular vector
   recognizes a direction in the pooled state. Multiply its response by
   the singular value and add it along the paired left singular vector.
   The second feed-forward stage then applies its active conditions.
5. **Let characters and copy positions compete.** Each vocabulary score
   adds a character identity match, a descriptor match and a fixed
   character bias. The pointer evaluates its own two relations on final states.
   Normalize vocabulary and pointer scores separately, combine repeated
   positions for each character, then blend the two distributions using
   their original total masses.

The [ex80l study](https://github.com/roby2358/agi2/tree/main/poyaysis/ex80/ex80l)
explores truncation. This path uses the full algebraic factorization.
Reordering floating-point operations can change the last few digits.
The singular directions have no assigned linguistic labels.

### Which operations can share work?

Run `just cc-structure` with NumPy installed to inspect the pinned
checkpoint. Run `just cc-verify` with the test dependencies to compare
the procedural path against PyTorch.

**Descriptor votes.** All 49,152 descriptor entries are nonzero. The
transpiler picks the most frequent value of each coordinate as a common
description. Coordinates 0–95 have 325 distinct lists and 96–127 have
308. The two blocks together need 10,965 differences. Across the whole
128-coordinate vector there are 378 distinct descriptions.
At each step the decoder scores the common description once, then adds
the contributions of each list. The build checks that adding the
differences back reproduces every original coordinate exactly.

Three groups share complete descriptor lists. 裏 and 裡 share one.
The start marker, 。, newline, ？ and ！ share a second. The Chinese
comma and space share a third. Identity, bias and copy votes remain
separate. All 384 characters have distinct first-layer value writes and
split-key attention profiles in each head.

**Bias and position.** All 128 rows of the vocabulary bias are identical.
The transpiler checks this equality and the exact decoder reads a single
row. For a query at t and source at j, set d to t − j, replacing zero
with two. The local and broad heads add −2.5 ln(d) and −0.7 ln(d).
The pointer adds 0.7 − 0.45 ln(d). All three favor the immediately
preceding position. [Startup](kernels.c.in) computes three 128-entry
lag tables, rounding the logarithm and arithmetic to float32. Tests check
exact equality at all 24,768 causal entries in the original matrices.

Each of the six split relations in the second layer and
pointer uses all 64 original paired directions. This avoids storing six
additional dense 128 × 128 matrices.

**Conditional writes.** The transpiler emits a guarded write for each of
256 neurons. FF0 gathers evidence as described below. In FF1, after 120
coordinates the partial sum plus the product of the remaining vector
norms bounds the dot product from above by Cauchy–Schwarz. If the bound
is below −1e−10, the ReLU output is zero and the last eight products can
be skipped. The stage test independently checked all 40,075 early
exits in its FF1 sample and found no positive activations among them.

### What made a condition fire?

Try `/unit 0 5 今夜我`. At the final 我, exact FF0 unit 5 reports

| Contribution | Before normalization |
|---|---:|
| Character | −0.04226253 |
| Local head | +0.02624571 |
| Broad head | +0.01745376 |

Either head alone leaves the sum negative. Together they push it above
zero. Dividing by the shared RMS scale 0.13930371 and applying ReLU gives
an activation of 0.01031511. This explains the threshold crossing for
this prompt. It leaves the linguistic role of unit 5 open.

The adjacent discrete row uses the same character term. Its local head
contributes +0.03147211 and its broad head +0.00313741. Their sum falls
short of the threshold and unit 5 stays silent. This comparison isolates
a change in activation. Other units may compensate in the final result.

At startup, `compile_tests` projects each embedding and each head's
character value onto every FF0 condition. At inference, `collect_evidence`
weights the stored projections by the head's actual attention. This
works because projection distributes over addition. The denominator
still comes from the complete residual. The three signed terms share
that denominator and only their sum passes through ReLU.

### How much does Daughter copy?

Try `/ablate 今夜我` and read the exact row. The copy percentage is the
total probability assigned to positions. A character in the prompt can
also receive a vocabulary vote.

Let G and C be the sums of exponentiated vocabulary and pointer scores.
The simulator computes their logarithms with a stable maximum shift.
It softmaxes the two log totals to obtain the vocabulary share G/(G+C)
and the copy share C/(G+C). For each character, `blend_copy` combines
the conditional vocabulary probability and the sum of conditional
pointer probabilities at matching positions using these shares.

This recovers the checkpoint's joint softmax algebraically. There is no
additional learned gate. The stage test compares the copy share with
the original pointer mass, including prompts with repeated characters.

## What travels through a full stop?

Try `/relay 春風夜。月`. The last three characters are A (夜, night),
B (。) and C (月, moon). Earlier characters still provide context.
The command uses exact inference in every mode.

1. At B, subtract the weighted value from A in one first-layer head.
   Leave attention weights alone. Recompute B's first feed-forward response.
2. At C, let one second-layer head read the changed value of B. Keep
   its attention weights, all other values and the direct read of A intact.
3. Recompute the final feed-forward stage and the vocabulary and pointer
   votes at C. Compare the next-character distribution with the intact one.

Each row names one pair of heads. A→B and B→C give the original attention
weights. TV measures the probability mass redistributed. The last column
shows the largest individual change, measured as patched minus intact.
For local → local in this example, TV is 0.01694 and 影 (shadow) gains
0.00905, about 0.91 percentage points. A full stop can carry information.

This intervention removes a whole message. It cannot distinguish sound
from meaning. The [paired descriptor study](https://github.com/roby2358/agi2/tree/main/poyaysis/ex80/ex80p)
held sound fixed and tested a different intervention. Its strongest
association effect came from the first broad head. The specific local
relay remained uncertain in poem windows.

## Does sound influence the next character?

Try `/sound 君同與，年` in `just repl`. This diagnostic runs exact inference
regardless of the selected generation mode. It lists the union of the
top five candidates before and after removing coordinates 96–127 from
the vocabulary readout. The four signed columns are additive logits.
The final two columns include the pointer. Removing a term changes the
joint normalization, even for a character whose own score hardly moves.

| Candidate | Full | Without sound at output |
|---|---:|---:|
| 年 | 15.67% | 13.19% |
| 同 | 13.01% | 13.32% |

Here the sound term helps 年 repeat. The first 96 coordinates also
matter. Removing those alone flips the same winner. Across 12,288 fixed
poem prefixes, removing the last 32 changed 1,003 winners (8.16%).
Removing the first 96 changed 4,399 (35.80%). These interventions keep
the input descriptors, hidden states and copy logits intact. They do
not measure the full influence of sound or whether a poem rhymes.

### Why call the last block sound?

[The audit](phonetics.py) compares all 70,500 pairs of the 376 alphabetic
characters with [pypinyin](https://github.com/mozillazg/python-pinyin)
0.55.0. It uses single-character Mandarin readings including tone. Of
82 pairs with identical final blocks, 80 share the first listed reading
and all 82 share at least one reading. The converse is weaker. There are
268 pairs with some shared reading. For the first 96 coordinates only
one of 90 identical pairs shares a reading.

On first-listed readings, pairs with the same syllable but different
tones have mean cosine .933 in the last block. Among distinct syllables,
a shared final (the vowel and ending) gives .716 versus −.039 otherwise.
Shared initials and shared tones show smaller differences (.031 versus
−.009 and .039 versus −.021). This supports a pronunciation interpretation,
especially sensitivity to finals. It does not identify separate axes
for initials, finals or tones. We leave coordinates 0–95 together because
their semantic and grammatical roles remain unresolved.

Run `just cc-phonetics` with the test dependencies and `pypinyin==0.55.0`
to reproduce these measurements. The dictionary is only used in the audit.

## Inspect recognition and expression

Try `/unit 1 58 今夜我`. The last character is 我. Unit 58 activates in
response to this prompt, while its closest output neighbor 123 stays
silent at this position. The command accepts either layer (0 or 1) and
any unit from 0 through 127. It reports the anchor, three aligned
neighbors and three opposed neighbors. The cosine compares original
output columns. Activation and write length are measured separately
for exact and discrete inference.

- `/ff PROMPT` shows activations for five selected units.
  The counts describe the signs of each unit's 128 outgoing routes.
- `/swap PROMPT` tests units 58 and 123 in both directions on the exact
  model. Silence removes the recipient's write. Expression borrows the
  donor's output direction. Recognition borrows its input row. Both
  applies the two changes together. The donor stays active.
- `/ablate PROMPT` separates the effects of copy rules and vocabulary
  corrections with feed-forward routing held fixed.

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

All modes use residual additions and positional biases. Intertwined uses
signed routes for all four feed-forward products. Discrete compiles FF0
recognition into evidence tables and retains signed routes for the other three.

### What did the second attention layer lose?

Try `/remainder 月音。我也` and `/restore 8 月音。我也`. Both use exact incoming
states and exact earlier copy history. They replace only the last
second-layer attention write and recompute the exact downstream steps.
Your generation mode stays unchanged.

- `/remainder PROMPT` reports the lengths of the discarded write, the
  discrepancy inside the retained space and the rounding error. It shows
  the exact and reduced winners, total variation (TV) and the three
  largest probability changes from exact.
- `/restore N PROMPT` puts back the exact coefficients of the first N
  missing directions ranked by calibration write energy (1–64). The
  final differences compare the patched distribution with exact. A
  negative TV reduction means the patch increased error. Even 64 leaves
  errors from reading the compressed input and rounding.

In this example the exact winner is 愛 (love). Reducing the write changes
it to 聽 (listen). Restoring eight directions brings 愛 back and reduces
TV from .012990 to .011662. Try `/restore 8 我愛你` for a case where
TV increases even though the winner stays the same.

These diagnostics borrow the exact write for one decision. Generation
never sees it. See [the decomposition](INTERTWINER.md#what-the-projection-retains).

### Which reads stay exact?

In the three approximate modes, each first-layer head spends its exact reads on the most recent quarter
of the visible prefix. With 64 visible characters, that means 31 of 127
key halves and 16 of 64 values. Earlier characters still participate in
attention. The same character can therefore supply an exact value in
one sentence position and a group-based value in another. Try the
visible-length slider in `just notebook`.

The executable keeps exact tables for recent reads. For older values,
each head uses eight coordinates per character to recover differences
within a group. See [the calculation](DISCRETE.md#what-a-character-adds-to-its-group)
for the maps and instructions for refitting the bases.

## Inspect individual pointer directions

Run `/axes 你唱我也` in the REPL. The report uses intertwined mode
and leaves your current generation mode unchanged. The first line
shows the winning source index (zero-based, including the start
marker), total probability of copying and winning character.
Each row removes one of the 24 paired directions. “Shares only”
uses the resulting source proportions with the original total copy
probability. “Mass only” changes only that total. Final choices exclude
the unknown token. See [the measurements](INTERTWINER.md#copy-strength).

## Separate pointer and decoder changes

Enter `/ablate 夢裏我還有多` or run `./build/daughter --ablate "夢裏我還有多"`.
The exact model favors 年 at 26.22%. The evidence row
switches from intertwined to the compiled FF0 tests. The final four
rows keep those tests fixed while varying pointer and decoder rules.

| Configuration | Copy locations | Vocabulary correction | Top choice | TV from exact | Copy mass |
|---|---|---|---:|---:|---:|
| intertwined | Rank 24 | Off | 少 28.88% | 0.1226 | 0.60% |
| evidence | Rank 24 | Off | 少 28.98% | 0.1235 | 0.61% |
| pointer | Rules | Off | 少 28.98% | 0.1243 | 0.61% |
| decoder | Rank 24 | On | 少 25.11% | 0.0875 | 0.66% |
| discrete | Rules | On | 少 25.11% | 0.0888 | 0.66% |

On ordinary steps the rank-24 pointer sets the total copy share against
the vocabulary. Switching to the rules redistributes that share over
positions. Changing vocabulary scores can change the share itself.

## Calibration

[calibration.txt](calibration.txt) contains 768 sequences of 64 tokens
sampled from the pinned model at temperature 0.85 in batches of 96
using seeds 8000 through 8007. The [second-layer projection](INTERTWINER.md)
uses the first 192 sequences. The [paired pointer](fit_pointer.py) uses
all 768. The build embeds both sets of maps and the calibration IDs in C.

On first use of the output rules, the program fits 25 copy tables and
a vocabulary correction on these sequences. [context.c.in](context.c.in)
provides a three-character reference lookup for estimating the correction.
Its fixed exception masks apply only during calibration. All four modes
use the live prefix when predicting.

## Discrete pointer

Try `just poem "春風來，秋雨來。秋" discrete`. The pointer scores each
visible position as a possible source for the next character. A repeated
秋 can favor copying the 雨 that followed its earlier occurrence.

On first use per process, [pointer.c.in](pointer.c.in) runs the exact
model on the same 768 calibration sequences. Each table estimates the
remaining error from the previous rules after removing position bias.
During generation the program adds table entries for character matches,
groups, up to three characters of matching history, pair exceptions and
distance. It adds back position bias, normalizes over positions and pools
repeated occurrences by character. The paired pointer supplies the total
copy share using its own scores against the corrected vocabulary. After three or more identical consecutive tokens, discrete
mode switches to the learned pointer for the current prediction. It
uses the approximate final states and keeps the vocabulary correction.
A different token immediately restores the rules. Try `/inspect 月月月`
and `/ablate 月月月`. The fallback uses all 128 dimensions, while
intertwined continues to use 24. The rule columns are inactive at this position.

The learned fallback activated on 61 of the 12,288 shared poem prefixes.

The structural rules count characters since `~`, Chinese comma, full
stop, question mark, exclamation mark or newline. Delimiters have slot
zero. Roles distinguish slots 0, 1, 2, 3 and 4 or later. For predictions
1–3 we test whether a source in an earlier clause occupies that slot.
Later predictions test whether a source opens an earlier clause.
The program counts these slots directly.

Recent context uses the last eight visible positions, including the
current one, with integer weights 8 through 1. Delimiters, spaces and
unknown tokens get no vote. The most heavily weighted uniform group
and the accumulated evidence for each source group index two copy
tables. The decoder compares exact vocabulary scores with the calibration
lookup. It adds the winning group’s mean difference, shrunk by n/(n+8). No evidence gives zero decoder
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
| `corrected` | 95.78% | 518 | 96.29% |
| `intertwined` | 95.03% | 611 | 95.05% |
| `discrete` | 90.05% | 1,223 | 92.81% |

With the joint state and write basis, mean TV on the poem prefixes
was .03698 for intertwined and .06509 for discrete. At the same rank,
state-only PCA matched 94.02% and 89.17% of top choices respectively.
Both bases use the same 192 calibration sequences. The
[experimental comparison](experiments/ex99.md) used a separate sample
for write statistics and different generation openings.

For sampled poems we start from the first 32 openings (start marker
plus six characters). Each program writes 64 characters and reads back
its own output. PyTorch and C use the same Gumbel draws at each step
(seed 8143, temperature 0.85, unknown character excluded). This couples
the sampling decisions while keeping the usual sampling distribution.
The ordinary REPL uses its own random generator.

| Mode | Different positions out of 2,048 | Median first difference |
|---|---:|---:|
| `exact` | 0 | None |
| `corrected` | 1,084 | 6.5 |
| `intertwined` | 921 | 6 |
| `discrete` | 1,091 | 5 |

Positions start at one and exclude the opening. A single insertion can
shift many later comparisons. The median excludes identical sequences.
These counts depend on the sampled openings and draws. Compared with
the state-only build, intertwined had fewer differing positions (921
versus 1,055) but its median first difference came earlier (6 versus
12). The change in first difference is worth tracking separately.

These results measure fidelity to Daughter. They do not assess poetic quality.

The procedural `exact` path matched every reference winner on all three
sets. We measured the largest absolute log probability difference across
all 384 characters at every position in each set.

| Input | Positions | Different winners | Maximum absolute log probability error |
|---|---:|---:|---:|
| Shared poems | 12,288 | 0 | 1.78 × 10⁻¹⁴ |
| Balanced control | 3,072 | 0 | 1.07 × 10⁻¹⁴ |
| Edge cases and window shifts | 803 | 0 | 8.88 × 10⁻¹⁵ |

## Implementation and tests

Run `just transpile` to produce `build/daughter.c` and `build/daughter.h`.
[transpile.py](transpile.py) parses the pinned Python source without
running it. It expands the loops over layers and heads and binds each
operation to its named tensors. The three position tables are generated by rule.
The remaining checkpoint weights appear as hexadecimal C literals,
widened from float32 to double precision.
There is no binary payload or checkpoint reader in the generated code.

The transpiler specializes this version of Daughter. The operation
implementations live in [kernels.c.in](kernels.c.in), including the
four-lane SIMD dot product. The Python pass emits the shared call sequences and compiles the relations
and full value factors used by [exact.c.in](exact.c.in).
Changing the network architecture may require changes to both.

After transpilation you can copy just the generated pair and `repl.c`
into an empty directory and build there without Python or model files.

```sh
cc -O2 -mavx2 -ffp-contract=off daughter.c repl.c -lm -o daughter
./daughter "春風"
```

The generated program uses four double-precision lanes for dot products.
It follows the reference's two layers, paired-character keys, residual
updates and competition between vocabulary and copy positions. Generation computes the prompt once,
then processes each new position using cached keys, values and clause
cues where needed. After 128 characters it retains the last 64, appends
the next character and rebuilds that window. A fresh prompt also starts
with an empty cache. The fixed-width SIMD kernels require AVX2 and a
width divisible by eight so each key half fills whole four-double vectors. [repl.c](repl.c) handles user input.

With torch and safetensors plus NumPy installed in your Python environment, run
`just test`. This runs the pinned reference implementation and checks
all 384 log probabilities and all winners on the 803 edge-case positions
and 15,360 shared positions with absolute tolerance 1e-12 on log probabilities.
A separate test compares residuals after each attention and feed-forward
stage plus vocabulary and pointer logits against the checkpoint. The
sampling test replays all 32 cached continuations with identical noise.
The tests compare corrected and intertwined modes against Python,
check discrete predictions against the shared cache, and exercise
window rollover, causality, normalization and paired sampling.
To compare the full discrete distributions with another build, run
`DAUGHTER_REFERENCE=/path/to/daughter just test` with a separate executable.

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
