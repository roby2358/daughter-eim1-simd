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
applies causal softmax and mixes the projected writes.

Finally the program sums both heads into a single 64-coordinate write w.
With m the mean original write, it adds

$$
w U^\top + (m - m U U^\top)
$$

to the **full 128-coordinate residual**. The offset is added once.
Compression affects what the heads can read and write. The residual
path still carries the original input to the second feed-forward network.

## What survived

On the ex85 review set, a smoothed last-two-character table disagreed
with Daughter at 4,154 of 12,288 poem positions. We examined those
positions separately. All programs saw identical prefixes.

| Measurement on table misses | Signed C intertwiner |
|---|---:|
| Centered write energy captured by the projection | 74.24% |
| Local projected skill, using the same incoming state | 0.9892 |
| Projected skill against Daughter's own run | 0.8956 |
| Same next-character choice as Daughter | 78.14% |
| Same choice after restoring original first-layer attention alone | 92.25% |

Local skill is one minus the sum of squared differences between the
two paths divided by the squared energy of the centered projected
reference write. Capture compares that denominator with the energy
of the full centered write. A skill of 0.9892 says very little about
the discarded quarter of the energy. It also leaves upstream errors
out of the comparison.

Restoring just the original first-layer attention gained 14.11 percentage
points on these positions (paired sequence bootstrap 95% interval
12.63 to 15.66). Restoring just the second attention layer gained
1.90 points. This implicates the first-layer approximation. It leaves
open which distinctions the 16 groups and their exceptions lose.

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
  tests composition. Its `signed` arm became the public `intertwined`
  mode. Its earlier arm named `intertwined` still used dense products.
