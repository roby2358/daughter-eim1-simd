# What the intertwiner does in Daughter

The default simulator compresses each position from 128 numbers to 64
before the second pair of attention heads reads it. The question is
whether the heads can still retrieve and return the same information
in those 64 coordinates.

Try `just compare "春風吹過山，秋雨"`. When Daughter has just read 雨,
one possible source is 吹. The original heads score that source using
the state at 雨, the state at 吹 and the preceding state at 風.
The reduced heads use the **same three positions**. They see a projection
of each state. The state at 吹 already carries information from earlier
characters. Two occurrences of 吹 can therefore have different keys
and return different values.

## The two paths

Let X contain one row per visible character. Each row is the residual
state after the first feed-forward network. Let T return the sum of
the two second-layer attention writes, before the residual addition.
F projects every row onto the same 64 directions. We want

$$
F(T(X)) \approx T'(F(X)).
$$

| Path | First step | Second step |
|---|---|---|
| Reference | Run the original heads on X | Project their write with F |
| Simulator | Project X with F | Run the reduced heads T′ |

An **intertwiner** is a map that makes these paths agree. Here the
agreement is approximate and measured on examples. The operations
include normalization and softmax, so a matrix identity for linear
maps alone would be insufficient. We compare the resulting writes.
Different attention patterns can yield similar writes.

## How the C program builds the smaller heads

[fit_projection.py](fit_projection.py) runs the original model on the
first 192 sequences in [calibration.txt](calibration.txt). Both heads
need coordinates that can represent their incoming state and the update
they return. We measure each on those same sequences. Let S be the
covariance of centered first-layer states and A the covariance of the
centered sum of the two exact second attention writes.

$$
J = S / \mathrm{tr}(S) + A / \mathrm{tr}(A).
$$

The trace is total variance. Normalizing each covariance gives the two
activities equal weight. U contains the leading 64 orthonormal eigenvectors
of J. On the fitting sequences they capture **96.90% of state variance**
and **98.99% of write energy**. These fractions describe the calibration
data. [Shared-prefix agreement](README.md#rebuild-the-comparison) tests
the resulting computation on different sequences.

For row vectors, F(x) = xU. A reconstruction of x from y = xU is

$$
\hat x = y U^\top + b, \qquad b = \mu - \mu U U^\top.
$$

Here μ is the mean input state. The offset restores the average in
directions outside the projection. It cannot recover the particular
details discarded from x. We lift with Uᵀ so that reconstruction leaves every
retained coordinate unchanged.

[projection.json](projection.json) stores the rows of Uᵀ, the input
offset b and a **separate** output offset computed from the mean
attention write. The transpiler emits them as C constants. Ordinary
builds use this frozen file. With the test dependencies installed,
`just cc-projection` refits it for the next build. Numerical libraries
can choose different signs for equivalent eigenvectors.

[intertwiner.c.in](intertwiner.c.in) folds the reconstruction into
the checkpoint matrices at startup. Stack b under Uᵀ to form B.
Appending a constant 1 to y gives a 65-coordinate row z with zB = x̂.
Since b is perpendicular to the basis, the RMS divisor is

$$
\sqrt{(\lVert y\rVert^2 + \lVert b\rVert^2)/128 + 10^{-6}}.
$$

Divide **all 65** coordinates by this divisor to obtain h. The last
coordinate carries the offset through normalization.

For each head let Q, K, V and O denote its checkpoint matrices,
using the convention that the original query is xQᵀ. Write
P = BQᵀ and S = BKᵀ. Subscripts L and R select the first and last
64 columns respectively.

| Compiled map | Shape | Meaning |
|---|---|---|
| P_L S_Lᵀ / √128 | 65 × 65 | Query to a comparison with the preceding source state |
| P_R S_Rᵀ / √128 | 65 × 65 | Query to a comparison with the current source state |
| BVᵀOᵀU | 65 × 64 | Source state to its write in projected residual coordinates |

Each output column gets a scale and integer codes from −15 to +15.
At runtime `signed_sum` adds and subtracts inputs in magnitude bins
and applies the scale. Rounding these maps introduces a second source
of error beyond projection. The first two maps produce vectors that
are dotted with h at the respective source positions. Source zero
omits the preceding term. Each head adds its original positional bias,
applies causal softmax and mixes the projected writes. In discrete mode
the program averages the 65-coordinate records with these weights and
then applies the linear write map. Intertwined mode projects each record
before averaging. Both orders implement the same linear combination.

Finally the program sums both heads into a single 64-coordinate write w.
With m the mean original write, it adds

$$
w U^\top + (m - m U U^\top)
$$

to the **full 128-coordinate residual**. The offset is added once.
Compression affects what the heads can read and write. The residual
path still carries the original input to the second feed-forward network.

## Why the first layer matters

Before either projected head runs, the first layer decides **where to
read** using split keys and **what to retrieve** using character values.
Its feed-forward network then transforms the updated state. Any errors
there change the input to the rank-64 projection.

The three approximate modes use a rank-eight correction to preserve
differences between characters that share a group.

There is a precise linear identity here. Let R contain the deviations
from group means at the source positions, A the attention weights with recent entries zeroed
and B the eight orthonormal rows for one head. Then

    A (R Bᵀ) = (A R) Bᵀ

Mixing the codes gives exactly the projected mixture, up to rounding.
This lets C expand one weighted code per query. Expanding back with B
recovers only the part in the chosen subspace. The identity holds for
any such basis. The empirical question is how much useful information
this particular basis retains. The rank-64 experiment below asks a
harder question because its projection can change A itself.

## Where the projection applies

Let M select recent value positions. Write W for the original source
writes and G for their group means. With basis B and attention weights
A, the update is

    (A ⊙ M) W + (A ⊙ (1 − M)) (G + (W − G) Bᵀ B)

Here ⊙ multiplies corresponding entries. The key halves have their own
[distance rules](DISCRETE.md#when-an-individual-character-stays-exact)
before softmax. This makes the choice of representation depend on the
query as well as the source. We have not established an intertwining
identity for this conditional operation. The second-layer rank-64
projection and its reduced attention operators remain fixed.

## What the projection retains

Try `/remainder 我愛你`. We use the exact first-layer states throughout
the visible prefix. At its final position we compute three writes in
the same 128 coordinates.

- W is the exact write.
- B applies floating-point attention to the reconstructed states and
  projects the write back into the retained space with its mean offset.
- C uses the simulator's signed reduced maps on the same incoming states.

With $P=UU^T$, the identity

$$
W-C=(W-B)(I-P)+(W-B)P+(B-C)
$$

separates discarded output, error inside the retained space, and
rounding. The report gives their Euclidean lengths. The vectors add
exactly, but their lengths need not. The diagnostic runs the exact
second feed-forward computation, vocabulary readout and pointer on the
changed write, leaving previous pointer states exact. Its TV therefore
isolates one decision. The full comparison in `/compare` also changes
other parts of the computation.

### Restore individual directions

The remaining 64 eigenvectors of J span the discarded space. We order
them by centered write energy on the calibration set. For a unit column
d, [the diagnostic](remainder.c.in) adds $((W-C)d)d^T$ to C. The command
`/restore 8 我愛你` sums the first eight such corrections. It uses the
exact write to answer a counterfactual question. The four generation
modes never apply these corrections.

On this prompt, TV increases from .003020 to .003169. A closer write
can still yield a worse distribution. Even restoring all 64 directions
leaves the discrepancy in the retained output.

The [notebook](simulations.py) tests each omitted direction individually
on the last decision of 192 shared prefixes. Restoring 44 of 64 directions
reduced mean TV. Joint direction 66 gave the largest reduction, about
1.06 basis points. Direction 65 had the highest write energy. The plot
uses the current basis. [Experiment 99](experiments/ex99.md) studied an
earlier state-only basis and used a separate discovery bank for its
joint variant. Axis numbers depend on the basis.

## Paired pointer

The final query and the key at each candidate position have different
jobs. The query describes the present context. Half the original key
comes from the candidate’s predecessor, half from the candidate.
Intertwined mode computes their compatibility in 24 dimensions.

    query[t] = h[t] Q
    key[j]   = h[j-1] P + h[j] C
    score    = dot(query[t], key[j]) / sqrt(128) + position[t,j]

The first key has no predecessor term. Each h is a final normalized
128-vector. The denominator retains the checkpoint's scale. The scores
still compete with vocabulary logits in a joint softmax.

[fit_pointer.py](fit_pointer.py) collects queries and split keys on
the 768 calibration sequences. Thin QR decompositions reduce their
cross-product to a 128 by 128 matrix. Its SVD pairs read directions
with key directions. We keep 24, split the singular values equally
between the two maps by square root, and fold those maps into Q, P and C.
The resulting 9,216 coefficients replace 32,768 in this path. The binary
also retains the full weights for the other modes. Run `just cc-pointer`
with PyTorch and safetensors, then `just build` to refresh the maps.

With this pointer, `intertwined` agrees with Daughter on 95.03% of
[shared prefixes](README.md#rebuild-the-comparison). The factorization
approximates a bilinear score. It does not prove an exact intertwining
relation or assign a fixed grammatical role to each axis. The
[direction study](https://github.com/roby2358/agi2/tree/main/poyaysis/ex80/ex80i)
used a different calibration sample, so its axis numbers are local to
that study.

## Copy strength

Use `just cc-axes` to regenerate [axes.json](axes.json) from the second
96 shared histories, skipping the initial position. The [C audit](axes.c.in)
uses this simulator's own rank-24 maps and approximate states.
It holds the decoder logits fixed. Let m be the total probability of
copying, C the conditional character distribution from pooled position
votes and V the conditional vocabulary distribution. The final mixture
is (1−m)V + mC. A deletion can alter m and C independently.

| Removed direction | Source changes | Final changes | Shares alone | Mass alone | Mean decrease in m |
|---|---:|---:|---:|---:|---:|
| 1 | 1,871 | 468 | 365 | 266 | 6.31 pp |
| 2 | 980 | 623 | 210 | 556 | 8.09 pp |
| 3 | 1,101 | 334 | 283 | 258 | 3.91 pp |

Each count is out of 6,048. The last two interventions can change
the same decision. For 1,105 prefixes ending in 。 ， ？ or ！ with a
visible non-mark after a mark, removing direction 1 raised the number
of top sources on punctuation from zero to 38. Post-mark sources fell
from 913 to 872. Removing direction 2 reduced them to 801. This
supports a boundary effect and a strong contribution to copy mass.
No individual direction exclusively controls either behavior.

## Where to look

* `intertwined` uses these heads, signed feed-forward routes and the
  paired rank-24 pointer. `discrete` changes FF0 recognition, copy locations and vocabulary
  correction while retaining rank-24 copy strength on ordinary steps. Use `/ablate PROMPT` to separate those changes.
* The [notebook](simulations.py) uses the same prefixes as the pointer audit and additional poems. Its
  [agreement numbers](README.md#rebuild-the-comparison) cover all positions.
  `corrected` retains dense second-layer attention and dense feed-forward
  products as well as the original pointer. Comparing it directly to
  `intertwined` changes all three.
* [Measurement details](https://github.com/roby2358/agi2/tree/main/poyaysis/ex80)
  cover the component interventions and review splits.

## Does the projection preserve a theme?

If we change 琴 to 樹, does the model shift its preference from
音弦歌 toward 枝葉木? None of those six alternatives occurs in the
passage. Copying cannot supply them. We measured the change in log
odds of the two sets on six contrasts in 96 synthetic contexts.

| Mode | Same clause | Next clause | Mean absolute error across six same-clause contrasts |
|---|---:|---:|---:|
| Exact | .2153 | .0880 | 0 |
| Corrected | .1989 | .0778 | .0178 |
| Intertwined | .2250 | .0871 | .0256 |
| Discrete | .2424 | .0872 | .0340 |

The next-clause averages agree closely, yet individual contrasts can
change sign. Corrected had the lowest error across the six contrasts.
A cue generally raised the mass of both sets relative to neutral filler.
Related alternatives gained more. These results support a preference
among alternatives and give little reason to forbid a contrasting word.

[Descriptor interventions](https://github.com/roby2358/agi2/tree/main/poyaysis/ex80/ex80b)
also tested the C program on 24 contexts. Consistent assignments at
input and output beat mismatched ones by .212 in exact mode and .190
in intertwined mode on the same-clause measure.

The descriptor reassignment tests a shared code at input and output.
The rank-64 projection above acts on contextual states between layers.
These experiments test behavior downstream of the projection without
establishing a new exact intertwining identity. A separate stress test
exposed excessive copying even when these semantic scores looked good.
See [the pointer change](README.md#discrete-pointer).
