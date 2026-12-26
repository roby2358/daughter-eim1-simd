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
first 192 sequences in [calibration.txt](calibration.txt). It finds the
64 principal directions of the centered first-layer states. Collect
them as columns of U. We chose PCA because it preserves state variance.
The experiment then checks whether it preserves attention behavior.

For row vectors, F(x) = xU. A reconstruction of x from y = xU is

$$
\hat x = y U^\top + b, \qquad b = \mu - \mu U U^\top.
$$

Here μ is the mean input state. The offset restores the average in
directions outside the projection. It cannot recover the particular
details discarded from x. In this PCA basis the least-squares lift
of ex84 has linear part Uᵀ.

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

[Ex86](https://github.com/roby2358/agi2/tree/main/poyaysis/ex86)
separated those decisions on 4,077 poem positions where a last-two-token
table missed. Restoring exact first-layer scores alone raised agreement
from 79.00% to 79.42%. Restoring exact values alone raised it to 90.21%.
That finding led us to keep the addressing rules and change the values.

[Ex87](https://github.com/roby2358/agi2/tree/main/poyaysis/ex87)
replaced 32 literal exceptions with a rank-eight correction for every
character in each head. On a fresh 4,014 misses this raised agreement
from 79.37% to 83.98% at the same coefficient count. The paired 95%
interval for the gain was 3.08 to 6.11 percentage points. That recovered
40.6% of the gap to exact values, below the original 80% target.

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

[Ex93](https://github.com/roby2358/agi2/tree/main/poyaysis/ex93) let
individual characters bypass the group rule. This improved agreement
but used exact scores for nearly 94% of poem lookups. Ex94–96 counted
the actual reads and tested selection by error, frequency and distance.

In the current first layer, let M select the recent value positions,
W be the original source writes and G their group means. With B as
above, the update for attention weights A is

    (A ⊙ M) W + (A ⊙ (1 − M)) (G + (W − G) Bᵀ B)

Here ⊙ multiplies corresponding entries. The key halves have their own
[distance rules](DISCRETE.md#when-an-individual-character-stays-exact)
before softmax. This makes the choice of representation depend on the
query as well as the source. We have not established an intertwining
identity for this conditional operation. The second-layer rank-64
projection and its reduced attention operators remain fixed.

## What survived

On the ex85 review set with the updated C simulator, a smoothed last-two-character table disagreed
with Daughter at 4,154 of 12,288 poem positions. We examined those
positions separately. All programs saw identical prefixes.

| Measurement on table misses | Signed C intertwiner |
|---|---:|
| Centered write energy captured by the projection | 74.34% |
| Local projected skill, using the same incoming state | 0.9898 |
| Projected skill against Daughter's own run | 0.9726 |
| Same next-character choice as Daughter | 88.64% |
| Same choice after restoring original first-layer attention alone | 92.25% |

Local skill is one minus the sum of squared differences between the
two paths divided by the squared energy of the centered projected
reference write. Capture compares that denominator with the energy
of the full centered write. A skill of 0.9898 says very little about
the discarded quarter of the energy. It also leaves upstream errors
out of the comparison.

With rank-eight values at every distance, local skill was also
0.9898. The recent-quarter rule raised skill against Daughter's own
run from 0.9391 to 0.9726 and agreement from 84.62% to 88.64%.
This improvement came from changing the incoming states.

Restoring first-layer attention alone gained 3.61 percentage points
(paired 95% interval +2.85 to +4.38). Restoring second-layer attention
alone gained 3.32 points (+2.56 to +4.09). These effects are now
similar in size. They need not add together.

## Where to look

* `intertwined` uses these heads, signed feed-forward routes and the
  original neural pointer. `discrete` changes the pointer and vocabulary
  correction. Use `/ablate PROMPT` to separate those changes.
* The [notebook](simulations.py) uses a different set of poems. Its
  [agreement numbers](README.md#rebuild-the-comparison) cover all positions.
  `corrected` retains dense second-layer attention and dense feed-forward
  products. Comparing it directly to `intertwined` changes both.
* [ex80](https://github.com/roby2358/agi2/tree/main/poyaysis/ex80)
  supplies the component interventions and review splits.
  [ex84](https://github.com/roby2358/agi2/tree/main/poyaysis/ex84)
  tests projection choices. [ex85](https://github.com/roby2358/agi2/tree/main/poyaysis/ex85)
  tests composition. Its `signed` arm preceded the rank-eight update to `intertwined`. Its earlier arm named `intertwined` still used dense products.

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

[Ex80a](https://github.com/roby2358/agi2/tree/main/poyaysis/ex80/ex80a)
also reassigned the descriptors of entire groups. Consistent changes
at both ends preserved much of the effect. Mismatching the assignments
removed it. [Ex80b](https://github.com/roby2358/agi2/tree/main/poyaysis/ex80/ex80b)
repeated this test in C on 24 contexts. The same-clause advantage of
consistent assignment was .212 for exact and .190 for intertwined.
Transferring a thematic direction in the residual stream also favored
unseen associates, and removing it weakened that preference.

The descriptor reassignment tests a shared code at input and output.
The rank-64 projection above acts on contextual states between layers.
These experiments test behavior downstream of the projection without
establishing a new exact intertwining identity. A separate stress test
exposed excessive copying even when these semantic scores looked good.
See [the pointer change](README.md#discrete-pointer).
