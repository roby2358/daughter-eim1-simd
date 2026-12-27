# How the discrete simulator predicts a character

Daughter has two layers. Each layer has two attention heads and one
feed-forward network. A separate copy head, the **pointer**, gets a vote
when the model chooses the next character.

In `discrete` mode, layer 0 uses character groups and layer 1 uses a
[rank-64 intertwiner](INTERTWINER.md).
The pointer splits copy strength from source selection. FF0 uses
precomputed evidence for recognition and signed routes for expression.
FF1 uses signed routes for both operations. Original matrices remain
available for calibration and for exact and corrected generation. Activations,
scales, normalization, softmax, weighted sums and vocabulary projection
still use floating-point arithmetic.

[Matrix map](#what-each-matrix-maps-from-and-to) · [Layer 0](#layer-0--two-heads-reading-characters) · [Layer 1](#layer-1--two-heads-reading-projected-states)

## Follow the candidate scores

In `just repl`, enter `/ledger 我愛你，你愛` (“I love you, you love …”).
This runs the discrete generator for the prefix and shows the winner at
each stage and the final top five. It preserves the selected generation
mode. Context moves 我 ahead of 你. Copying narrows the gap.

| Character | Proposal | Context | Topic | With copy |
|---|---:|---:|---:|---:|
| 你 (you) | 39.757% | 29.638% | 30.038% | 38.907% |
| 我 (me) | 25.373% | 48.710% | 48.723% | 42.238% |

[procedure.c.in](procedure.c.in) handles one new character at a time.
The first three columns show vocabulary scores normalized separately
for display. The final column is the actual next-character distribution
before sampling temperature and unknown-character exclusion.

1. **Proposal.** The first block reads the history, including the newest
   character. Apply the vocabulary readout R and position bias b to its
   normalized state u. This gives Ru + b.
2. **Context.** The second block reads projected history. For its normalized
   output v, add R(v − u) to the proposal. The result is Rv + b. The
   second block uses the first block's state. It never consumes a sampled
   proposal or its probabilities.
3. **Topic.** Apply the calibrated correction chosen by the last eight
   positions. This column isolates one group bias. Other computations
   also depend on semantic descriptors.
4. **With copy.** Blend vocabulary probabilities with the rule distribution
   over visible characters using the rank-24 copy share. Try `/ledger 月月月`
   to see the learned fallback.

The ledger exposes each stage's contribution to the distribution.
The underlying computation still uses matrix arithmetic and attention.

## Follow one prediction

Run `just repl` and enter

```text
/inspect 春風吹過山，秋雨
```

The REPL supplies the start marker. The model has read 雨 and is about
to predict the third character of the new clause.

| Character | ~ | 春 | 風 | 吹 | 過 | 山 | ， | 秋 | 雨 |
|---|---|---|---|---|---|---|---|---|---|
| Position in the window | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| Position in the clause | 0 | 1 | 2 | 3 | 4 | 5 | 0 | 1 | 2 |

Consider one question each head must answer. **How much attention
should 雨 at position 8 give to 吹 at position 3?** We'll call 8 the
query position and 3 the source position. The same calculation runs
for every visible source, including the query itself.

Daughter gives each source a split key. The first 64 coordinates come
from the preceding position, here 風. The last 64 come from the source
itself, here 吹. At position zero the first half is zero. This lets a
head use information about 風 when deciding how much of 吹's value
to pass along.

## Before generation

[transpile.py](transpile.py) reads Daughter's Python computation and
emits C calls with the corresponding checkpoint weights. The generated
program builds its tables in two stages.

1. At startup, `daughter_init` builds the 384 input and readout vectors
   and compiles the first-layer tables and reduced second-layer heads.
2. On first use of output rules, the three-character lookup and pointer calibrate against
   the frozen model using the 768 sequences of 64 characters in
   [calibration.txt](calibration.txt). They estimate means and corrections
   without gradient training. The process reuses those tables for later prompts.

The character groups and exception indices are already fixed in
[groups.json](groups.json). The program computes the numerical entries.
Changing a prompt never changes the tables.

## Layer 0 · Two heads reading characters

At this layer, each character always enters with the same embedding.
We can compute each head's response to every pair of characters once.
In [rules.c.in](rules.c.in), `compile_head` normalizes the embeddings
and applies that head's query, key, value and output matrices.

For each ordered character pair, it stores two dot products, one per
key half, each divided by √128. It also stores a 128-number vector for
each character after the value and output projections. Moving the
output projection inside the weighted sum works because it is linear.

The discrete approximation groups those results into 16 frequency-weighted
classes. A score lookup uses the query group, the source group and a flag
saying whether the two characters are identical. The head uses exact scores for recent
key halves. Those rules determine **addressing**, the weight
given to each source. The following calculation determines **retrieval**,
the vector each source contributes.

### When an individual character stays exact

Let n be the number of visible tokens including the query. A source
at lag d contributes a current key and, except at position zero,
a key from its preceding character. Both heads use this test.

| Read | Exact when | Otherwise |
|---|---|---|
| Current key score | 2d < floor((2n−1)/4) | Group pair and equality |
| Preceding key score | 2d+1 < floor((2n−1)/4) | Group pair and equality |
| Value after output projection | d < floor(n/4) | Group mean + rank-eight correction |

For nine visible tokens, four key halves and two values are exact.
For fewer than four tokens no values are exact. We recompute the
cutoffs for each query, including during incremental generation.
All sources participate in the same causal softmax.

### What a character adds to its group

Each head starts with its own 384 × 128 table of exact writes W.
Subtract the mean of each character's group to get R. The first eight
right singular vectors of R form the rows of B, a separate 8 × 128
matrix for each head. [fit_values.py](fit_values.py) computes these
bases once. Run `just cc-values` to refit them with PyTorch and
safetensors, then `just build` to include them in the executable.

| Operation | From | To |
|---|---|---|
| R Bᵀ at startup | 384 deviations from group means | Eight coordinates per character |
| A C during inference, with C = R Bᵀ | Attention weights on older positions, zero on exact reads | Eight weighted coordinates per query, using the corresponding rows of C |
| (A C) B | Weighted coordinates | 128-number correction added to the weighted older group means alongside exact recent writes |

For example, 風 and 吹 share a group. Even with identical attention
weights their codes can carry different information. We have no reliable
semantic names for the eight directions. The two bases and codes use
2 × 8 × (128 + 384) = 8,192 coefficients in addition to the exact tables.

### Head 0 · Steeper distance penalty

The local `table_read` looks up the preceding and current
halves separately. For the example, its score is

```text
left₀(雨, 風) + right₀(雨, 吹) + position₀[8, 3]
```

In the frequency partition, 雨 belongs to group 15 and both 風 and 吹
belong to group 16. The lag of five places both halves outside the exact window. The head reads
two different tables at the same group coordinates. The position term
adds **−4.024** at this five-character distance.

### Head 1 · Shallower distance penalty

The broad `table_read` uses the same character IDs and
distance cutoffs with its own learned scores and vectors.

```text
left₁(雨, 風) + right₁(雨, 吹) + position₁[8, 3]
```

The position term here adds **−1.127**. Head 1 gives distant sources a
smaller penalty. Either head can still prefer a nearby or distant source
because the character scores also matter.

Each head separately applies softmax across all visible sources. It
multiplies each source vector by the resulting attention weight and sums
the vectors. Both heads read the same input and retain separate messages.

### Feed-forward network 0 · Combine the updates

At startup, project the embeddings, recent values, group means and eight
correction directions per head onto every FF0 test. During generation
`discrete_read` weights those projections with the very same source weights
and correction coefficients as the message. This preserves the original
recognition weights even when the messages themselves are approximate.

```text
state  = embedding + local + broad
hidden = ReLU((direct_tests + local_tests + broad_tests) / RMS_scale(state))
output = state + signed_write(hidden)
```

The scale is the square root of the mean squared coordinate plus 0.000001.
Try [`/unit 0 5 今夜我`](README.md#what-made-a-condition-fire) to see the
two head contributions on either side of an activation threshold.

## Layer 1 · Two heads reading projected states

At 雨 the first layer has already written information about the passage
into the residual. Each head reads 64 coordinates of that live state.
The [intertwiner](INTERTWINER.md) explains how we select the coordinates
and compile three signed maps for each head.

### Head 0 · Steeper distance penalty

The query at 雨 selects a source such as 吹 by scoring both the state
at 吹 and its predecessor 風. The head adds `position.0` and applies
causal softmax. At the start marker only the current score contributes.

### Head 1 · Shallower distance penalty

The second head uses the same projected inputs with its own score maps,
`position.1` and value map. Both heads can read the entire visible
window. In discrete mode each head averages the 65-coordinate history
records first, including their affine coordinate. It applies the signed
linear value map once to that average. Linearity gives the same result
as averaging the individual writes, up to floating-point rounding.
The program adds the two 64-coordinate writes, projects back to 128 coordinates and restores
the mean write outside the projection once.

### Feed-forward network 1 · Prepare the readout

The second call to `feedforward` uses a different pair of learned
matrices. At each position it computes

```text
state  = layer_0_output + restored_joint_write
hidden = ReLU(layers.1.first × RMSNorm(state))
output = state + layers.1.second × hidden
```

This network receives the actual residual state and the two approximate
head updates. The second layer uses signed routes too. Its inputs and
the coefficients of both products can differ from the checkpoint.

## The pointer · Vote for a visible character

Daughter can generate a character from its vocabulary or copy one from
a visible position. The original pointer uses learned query and split-key
projections on the final normalized states. In [pointer.c.in](pointer.c.in),
`discrete_scores` chooses source proportions with **25 additive lookups**
and the original pointer position bias on ordinary steps. The learned
rank-24 maps still determine the overall probability of copying.

**A run of three or more equal tokens** triggers one exception. The
learned pointer recomputes all visible keys and the current query
from the simulator's normalized states. Prior rule steps left no
learned key cache. The vocabulary correction remains active. This is
an additional learned cost at those positions. We tried suppressing
the repeated token on the copy path, but that lost 46 correct choices
on 12,288 poem prefixes. Daughter sometimes continues
a run. The simulation allows that choice. See [the comparison](README.md#discrete-pointer).

During calibration, `prepare_pointer` subtracts the position bias from
the exact pointer scores. Each successive table estimates the error
remaining after earlier tables. During generation, `copy_features`
selects each entry directly from the text.

| Fields | Information used |
|---|---|
| 1–10 | Baseline, literal and group matches, short history, character identities |
| 11–20 | Character pairs, repetition, distance and corrections for preceding characters |
| 21 | Query and source roles, from delimiter through opening, second, third and later |
| 22 | Whether an earlier source matches the slot being predicted, for slots 1–3 |
| 23 | Whether the source opens an earlier clause when predicting slot 4 or later |
| 24–25 | Recent group preference and accumulated evidence for the source group |

In the example, `/inspect` marks 吹 as a match. The role table already
adds about +0.0372 to its score. The separate alignment entry rounds to
zero because much of that relationship is already represented. The
inspection columns show pointer corrections. They do not report the
four attention heads' individual weights.

## How the next character wins

`append_discrete` scores all 384 characters with the original readout
vectors and bias in the proposal and context steps above. In discrete mode,
the last eight positions also vote for one of the 16 **uniform** groups,
with weights from eight down to one. Delimiters, spaces and unknown
characters abstain. The winning group selects a vector of 384 corrections
estimated from the difference between exact and calibration lookup vocabulary
scores. With no votes, the correction is zero.

`combine_candidates` computes three distributions. The paired pointer
and the corrected vocabulary provide the two log totals for the blend.
The 25 rules provide a conditional distribution over source positions.
Repeated occurrences contribute to the same character. On a triple, the
full pointer supplies both the log total and the position distribution.

## Check each substitution

Run `just compare "春風吹過山，秋雨"` to see the top choices for one prefix.
Run `just notebook` to inspect differences across the cached passages.

| Mode | Layer 0 heads | Layer 1 heads | Pointer and decoder | Agreement with Daughter |
|---|---|---|---|---:|
| `exact` | Exact pair tables | [Full split relations and 128 value directions](README.md#how-exact-works) | Full split relations | 100.00% |
| `corrected` | Recent exact, older grouped + rank 8 | Original projections | Original | 95.78% |
| `intertwined` | Recent exact, older grouped + rank 8 | Signed rank 64 | [Rank 24](INTERTWINER.md#paired-pointer) | 95.03% |
| `discrete` | Recent exact, older grouped + rank 8 | Signed rank 64 | Copy rules and decoder correction | 90.05% |

These are top-choice agreements on 12,288 shared poem prefixes. All
four modes use the same two-layer architecture. The final transition
changes FF0 recognition, pointer locations and the decoder. Use
[`/ablate`](README.md#separate-pointer-and-decoder-changes) to vary
each independently on your own prefix. See the [benchmark procedure](README.md#rebuild-the-comparison)
for the sampling and disagreement measurements.

## What each matrix maps from and to

**The least understood transformations are the two feed-forward networks.**
For any input we can trace which features pass through ReLU and how
each active feature changes the result. We have yet to explain which
combinations of features carry a distinction such as winter versus spring
or the second versus fourth position in a clause.

Read each row below as a relation between two representations. With
column vectors, `y = W x` means that column *j* of *W* tells us what one
unit of input *j* contributes to every output coordinate. The C function
`linear` computes the same relation one output row at a time.

Most matrices here are 128 × 128. Equal widths can hide very different
jobs. For example, a query helps choose **where to read**. A value
determines **what gets carried forward**. The **residual stream** is
the 128-number state at each position where the heads and feed-forward
networks add their contributions.

### Character representations · Startup

The checkpoint supplies one 128-number descriptor per character. The
program builds two different vectors from that same descriptor.

| Matrix | From | To |
|---|---|---|
| `input.meaning` | 128 descriptor coordinates | 128 contributions to the character's initial residual state |
| `output.meaning` | 128 descriptor coordinates | 128 contributions to the vector used to score that character at output |

For character *c*, the C code computes

```text
embed[c]   = input.word[:, c]  + input.meaning  × descriptors[:, c]
readout[c] = output.word[:, c] + output.meaning × descriptors[:, c]
```

All modes build the input with `compose_inputs`. It scores 325 association
lists and 308 sound lists per input dimension, then adds each character's
identity. The [exact decoder](README.md#which-operations-can-share-work)
reuses these lists with the output weights. Discrete uses the expanded
readout above. All positions share the same vocabulary bias in this
checkpoint, though attention scores still depend on position.

The three 128 × 384 arrays indexed by *c* supply columns by lookup.
The two `.meaning` matrices do the multiplication.
[A descriptor probe](https://github.com/roby2358/agi2/tree/main/poyaysis/ex80/ex80a)
compared twelve groups of four related characters. Mean within-group
cosine was .444 for descriptors, .409 for input vectors and .459 for
readout vectors. The identity columns alone scored −.037 and −.017.
On these groups, most of the positive similarity comes through the
descriptor pathway. These numbers do not partition the contribution
of every learned weight.

For an intervention, we compared unseen associates after swapping a
clause-opening cue, averaging six contrasts on 384 synthetic fillers.
The same-clause change in log odds fell from .214 with both projections
to .060 with input alone, .053 with output alone and .025 with neither.
Neutralizing the first layer's second head between paired prompts
removed .150 of the effect. The evidence supports transport of cue
information. It does not identify a single head responsible for mood.

### Four attention heads · Startup and calibration

Each head owns four matrices. The table names all sixteen by their
checkpoint prefix and suffix. For example, the first row's `.q` is
`layers.0.heads.0.q`. Each arrow maps 128 coordinates to 128 coordinates.

| Checkpoint prefix | `.q` | `.k` | `.v` | `.o` |
|---|---|---|---|---|
| `layers.0.heads.0` | Character → query | Character → key | Character → value | Value → residual update |
| `layers.0.heads.1` | Character → query | Character → key | Character → value | Value → residual update |
| `layers.1.heads.0` | Context → query | Context → key | Context → value | Value → residual update |
| `layers.1.heads.1` | Context → query | Context → key | Context → value | Value → residual update |

Here *character* means the normalized input embedding. *Context* means
the normalized output of layer 0 in the original computation. For reduced attention the
projection acts before normalization. Each head uses its own coordinates for queries,
keys and values. Its output matrix brings the result back into the
common residual stream so the heads' contributions can be added.

Two further products connect these maps. Let *n* be the visible window
length and stack positions as rows for these two equations.

| Product | From | To |
|---|---|---|
| `Q × split(K)ᵀ / √128` | *n* queries and *n* split keys, each of width 128 | *n* × *n* compatibility scores, one per query and source |
| `A × projected_values` | *n* × *n* attention weights and *n* projected vectors of width 128 | One 128-number residual update per query |

Layer 0 tabulates the first product in 64-coordinate halves. Layer 1
uses the reduced forms in [the matrix derivation](INTERTWINER.md).
It adds positional bias and applies causal softmax to get *A*. It
still evaluates the second product during generation by accumulating
weighted vectors. Since `.o` is linear, we can project the values
before mixing them. In the original computation `.o` acts on the mix.

**Partly understood.** Moving delimiters changes which sources the
heads favor. That gives us evidence about addressing. We know less
about the content carried by `.v` and `.o`, especially in layer 1.
Seeing a head favor an earlier opening character does not tell us
whether it passes along a topic, a grammatical cue or something else.

### Feed-forward networks · Every prediction

| Matrix | From | To |
|---|---|---|
| `layers.0.first` | Normalized state after the first two head updates | 128 signed feature scores in layer 0 |
| `layers.0.second` | 128 nonnegative layer 0 activations | An update to the state entering layer 1 |
| `layers.1.first` | Normalized state after the second two head updates | 128 signed feature scores in layer 1 |
| `layers.1.second` | 128 nonnegative layer 1 activations | An update to the state used for final readout |

A single feature gives us a concrete way to read these matrices.
In the dense version, take row 17 of `layers.0.first` and dot it with
the normalized state. Discrete mode adds the corresponding precomputed evidence and divides by the RMS scale.
If the answer is negative, ReLU sets it to zero. If the answer is
+0.6, feature 17 adds **0.6 times column 17 of `layers.0.second`** to
the residual stream. All 128 features contribute this way. The example
uses an illustrative number and makes no claim about feature 17's meaning.

**Open question.** We can steer the pointer by changing the final state
along a direction associated with clause position. That experiment
locates a useful signal at the output of the layer. It leaves open how
much the feed-forward network created, transformed or simply passed
through the residual connection.

### Pointer and vocabulary · Two routes to a character

| Product | From | To | When discrete mode uses it |
|---|---|---|---|
| Paired pointer maps | Current and previous normalized states | 24 query and key coordinates for total copy strength | Ordinary steps |
| `pointer.q × h` | Final normalized state, 128 | Copy query, 128 | Calibration and repeated runs |
| `pointer.k × h` | Final normalized state, 128 | Copy key, 128, later combined across adjacent positions | Calibration and repeated runs |
| `Qcopy × split(Kcopy)ᵀ / √128` | Copy queries and split keys | One score per query and visible source | Calibration and repeated runs |
| `readout × h` | Final normalized state, 128 | 384 vocabulary scores before bias | Other modes |
| `readout × u`, `readout × (v − u)` | Normalized first state and change, each 128 | 384 proposal scores before bias and 384 adjustments | Discrete |
| `readout × mean_error[g]` | A group's 128-coordinate state correction | 384 vocabulary corrections | Calibration, then lookup by recent group |

Here `readout` stacks the 384 character vectors as rows. For group *g*,
`mean_error[g]` is the sum of the exact minus calibration lookup normalized states
divided by the observation count plus eight. The simulator uses the
same readout matrix to translate both a state and a correction into
character scores.

**Partly understood.** The pointer's previous-key half helps retrieve
a successor. We can reproduce some of that preference and still copy
too often. We have yet to explain when context suppresses copying or
why the readout favors one related character over another.

All modes use [three logarithmic lag rules](README.md#which-operations-can-share-work)
for positional scores. The vocabulary bias has identical rows. The
[exact sound diagnostic](README.md#does-sound-influence-the-next-character)
isolates the final 32 descriptor coordinates. RMS normalization uses a vector's dot product
with itself to determine its scale. It has no learned projection matrix.

## What the feed-forward neurons respond to

The clearest signal we found was **the first character of a clause**.
Layer 0 unit 33 and layer 1 unit 78 activate more strongly at openings.
The association survives a comparison of the same character in different
positions. We also found two apparent repetition signals that almost
vanish under that check.

Run `just cc-features` with PyTorch and safetensors installed.
[The probe](probe_ff.py) runs the original Python model. It selects
one of 128 ReLU units per layer and feature by the largest absolute
Pearson correlation on the first 512 calibration sequences. It measures
the selected units on the remaining 256 sequences. This split holds
out examples from neuron selection only. All 768 sequences came from
Daughter itself.

| Current character | Layer / unit | Held-out r | Within character r | TV when present | TV when absent | Control TV when present |
|---|---|---:|---:|---:|---:|---:|
| Clause opening | 0 / 33 | .338 | .526 | .00983 | .00341 | .00245 |
| Clause opening | 1 / 78 | .520 | .556 | .00853 | .00156 | .00318 |
| Repeated | 0 / 85 | .197 | .007 | .00569 | .00329 | .00265 |
| Repeated | 1 / 58 | .200 | .006 | .00703 | .00357 | .00288 |
| 我你妳她們他 | 0 / 85 | .697 | — | .01130 | .00273 | .00227 |
| 我你妳她們他 | 1 / 58 | .650 | — | .01629 | .00247 | .00519 |

An opening immediately follows ~, ，, 。, ！, ？ or a newline.
A repeat appeared earlier in the same sequence. We exclude delimiters,
spaces and unknowns as query positions. The final feature is the uniform
group containing 我. To control for identity we subtract each character's
mean from both activation and feature before computing the correlation.
Group membership is constant within a character, so that test is undefined
for the last two rows.

**Intervention.** We zero the selected unit's output column at every
position and rerun the model. TV is the mean total variation between
the original and intervened next-character distributions. For each row
we also silence one control unit chosen from the less correlated half
of the layer, matching the root mean square size of its residual
contribution as closely as possible.

The opening units affect predictions disproportionately at openings.
Silencing them everywhere also changes the history available to later
positions. These results leave open which predictions depend directly
on the current unit and which depend on earlier writes. The repetition
result illustrates why that distinction matters. The same two units
also respond to the pronoun group, and character identity accounts for
nearly all of their observed repetition correlation. Other units or
combinations of units could still encode repetition.

## Signed feed-forward routes

At startup [feedforward.c.in](feedforward.c.in) compiles each of the four
128 × 128 matrices into codes from −15 to +15. Each row gets a scale equal
to its largest absolute weight divided by 15. The FFN0 output matrix gets
one such scale per input group per row. A zero group contributes zero.

1. Select the path for input j. FFN0's output uses the three groups in
   [feedforward.json](feedforward.json). The other matrices use one path.
2. Read the route code for the output row and j. Skip zero, add the
   input for a positive code and subtract it for a negative code. The
   absolute code selects a bin.
3. Sum the bins from 15 down to 1, adding the running sum into a total
   at each step. A value in bin 3 contributes three times.
4. Multiply each total by its scale and sum the paths. ReLU still acts
   between recognition and expression. The residual connection adds
   the result to the original state.

This recovers the product with rounded weights. The three FFN0 groups came from earlier-match, pronoun and delimiter
probes. Control edits produced similar responses. The path numbers
identify numerical partitions with no established semantic meaning.

Intertwined uses all four sets of routes. Discrete skips the first signed product.
The original weights remain available for the dense modes.

## Recognition and expression

For a unit with input row w and output column v, its contribution to
the residual is ReLU(w · x) times v. The first term measures activation.
The length of the whole contribution is the activation times the norm
of v. Try `/unit 1 58 今夜我` to compare these measurements at the final
character. The neighbors use the original output-column cosine in every
mode. The discrete write length uses the reconstructed coefficients.
Both the incoming state and the routes can change an activation.

[A paired intervention](https://github.com/roby2358/agi2/tree/main/poyaysis/ex83)
found that FFN1 units 58 and 123 have output cosine +0.394 and input
cosine −0.161. Unit 58 responds positively to the pronoun group and
123 negatively. In `/swap PROMPT` we use exact inference and intervene
at every position. Expression preserves the recipient's output norm.
Recognition rescales the donor row by the ratio of the two original
activation RMS values. We estimated the ratio on 64 sequences. The
recipient borrows a component while the donor continues to operate.
No change persists after this command.

| Recipient | Silence | Expression | Recognition | Both |
|---|---:|---:|---:|---:|
| 58 receives from 123 | .00528 | .00383 | .00863 | .00770 |
| 123 receives from 58 | .00198 | .00201 | .00435 | .00514 |

These are mean TV distances from intact Daughter on eligible
positions in 128 additional generated sequences. On a single prompt
the ordering can change. The asymmetry is why generation keeps both
units independent.
