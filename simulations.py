import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from html import escape
    from pathlib import Path
    from statistics import median
    import marimo as mo
    import plotly.graph_objects as go

    cache = json.loads(Path(__file__).with_name("simulations.json").read_text())
    colors = {
        "exact": "#16847a",
        "corrected": "#4275d4",
        "intertwined": "#a066c4",
        "discrete": "#d46129",
    }
    review = json.loads(Path(__file__).with_name("boundaries.json").read_text())
    retrieval = json.loads(Path(__file__).with_name("ex87.json").read_text())
    return cache, colors, escape, go, median, mo, retrieval, review


@app.cell
def _(mo):
    view = mo.ui.radio(
        ["Same prefixes", "Sampled poems", "Balanced prefixes"],
        value="Same prefixes",
        inline=True,
    )
    mo.vstack(
        [
            mo.md("""
    # Daughter · Where do the poems diverge?
    Compare the original PyTorch poetry model with four C programs.
    **Exact** reproduces the checkpoint. **Corrected** reads the most recent quarter exactly
    in the first attention layer and uses 16 groups with rank-eight corrections farther back. **Intertwined** uses rank-64 second-layer attention and signed routes in both feed-forward networks.
    **Discrete** adds copy rules and recent-context decoder corrections.
    After three identical tokens it consults the learned pointer.
    """),
            view,
        ]
    )
    return (view,)


@app.cell
def _(cache, colors, mo, view):
    sampled = view.value == "Sampled poems"
    data = cache[
        {
            "Same prefixes": "shared",
            "Sampled poems": "sampled",
            "Balanced prefixes": "balanced",
        }[view.value]
    ]
    size = len(data["Daughter"])
    width = len(data["Daughter"][0])

    def mismatch(a, b):
        return [int(x != y) for x, y in zip(a, b, strict=True)]

    errors = {
        name: [
            mismatch(a, b) for a, b in zip(data["Daughter"], data[name], strict=True)
        ]
        for name in colors
    }
    first = {
        name: [row.index(1) + 1 if any(row) else None for row in rows]
        for name, rows in errors.items()
    }
    _description = (
        "Each model continues the same six-character opening for 64 steps. All use identical random draws at each step and temperature 0.85. After a split they read their own text, so one changed character can cause many more."
        if sampled
        else "Every model reads the same growing prefix. Compare the most likely next character at each step, before sampling. A disagreement never changes the next input. These predictions do not form a continuous poem."
    )
    mo.md(
        f"**{size} sequences · {width} positions each · {size * width:,} comparisons per mode**  \n{_description}"
    )
    return data, errors, first, sampled, size, width


@app.cell
def _(colors, errors, first, median, mo, size, width):
    _cards = []
    for _name, _color in colors.items():
        _total = sum(map(sum, errors[_name]))
        _onsets = [x for x in first[_name] if x is not None]
        _med = f"{median(_onsets):g}" if _onsets else "—"
        _cards.append(f"""<div style="padding:12px;border:1px solid #90909055;border-top:4px solid {_color};border-radius:8px">
        <b>{_name.title()}</b><br><strong style="font-size:1.65rem">{1 - _total / (size * width):.2%}</strong> agree
        <br>{_total:,} differences<br>{size - len(_onsets)} identical rows<br>Median first split <b>{_med}</b></div>""")
    mo.vstack(
        [
            mo.Html(
                '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:8px">'
                + "".join(_cards)
                + "</div>"
            ),
            mo.md(
                "The median first split counts only rows with at least one difference. Positions start at 1."
            ),
        ]
    )
    return


@app.cell
def _(mo):
    metric = mo.ui.radio(
        ["Still identical", "Differences at each position", "Accumulated differences"],
        value="Still identical",
        inline=True,
    )
    metric
    return (metric,)


@app.cell
def _(colors, errors, first, go, metric, size, width):
    _fig = go.Figure()
    _xs = list(range(1, width + 1))
    for _name, _color in colors.items():
        _miss = [sum(col) for col in zip(*errors[_name])]
        _y = {
            "Still identical": [
                sum(v is None or v > i for v in first[_name]) / size for i in _xs
            ],
            "Differences at each position": [n / size for n in _miss],
            "Accumulated differences": [sum(_miss[:i]) / size for i in _xs],
        }[metric.value]
        _fig.add_scatter(
            x=_xs,
            y=_y,
            mode="lines",
            name=_name.title(),
            line=dict(color=_color, width=2.5),
        )
    _counts = metric.value == "Accumulated differences"
    _fig.update_layout(
        height=320,
        margin=dict(t=10, b=25, r=12, l=15),
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.24),
        xaxis_title="Character position",
        yaxis_title="Mean differences per sequence"
        if _counts
        else "Fraction of sequences",
        yaxis=dict(rangemode="tozero", tickformat=".1f" if _counts else ".0%"),
    )
    _fig
    return


@app.cell
def _(colors, mo, size):
    focus = mo.ui.dropdown(list(colors), value="intertwined", label="Map")
    row = mo.ui.slider(
        1, size, value=1, show_value=True, full_width=True, label="Sequence"
    )
    mo.vstack([mo.md("## Find the first difference"), focus, row])
    return focus, row


@app.cell
def _(errors, first, focus, go, row, size, width):
    _name = focus.value
    _fig = go.Figure(
        go.Heatmap(
            z=errors[_name],
            x=list(range(1, width + 1)),
            y=list(range(1, size + 1)),
            zmin=0,
            zmax=1,
            colorscale=[[0, "#dceae9"], [1, "#cd5226"]],
            showscale=False,
            hovertemplate="Row %{y} · position %{x} · difference %{z}<extra></extra>",
        )
    )
    _fig.add_scatter(
        x=first[_name],
        y=list(range(1, size + 1)),
        mode="markers",
        marker=dict(size=5, color="#1b2442"),
        name="First split",
        hoverinfo="skip",
    )
    _fig.add_hrect(
        y0=row.value - 0.5, y1=row.value + 0.5, line_width=1, line_color="#22649b"
    )
    _fig.update_layout(
        title="Orange = different · navy dot = first difference · outline = selected row",
        height=min(550, 180 + size * 3),
        margin=dict(t=50, b=30, r=10, l=20),
        showlegend=False,
        yaxis=dict(autorange="reversed", title="Sequence"),
        xaxis_title="Character position",
    )
    _fig
    return


@app.cell
def _(colors, data, errors, escape, first, focus, mo, row, sampled, width):
    _i = row.value - 1

    def visible(s):
        return escape(s.replace("\n", "↵").replace(" ", "·"))

    _text = data["contexts"][_i]
    _title = "Opening" if sampled else "Input sequence"
    _parts = [
        mo.md(f"### Sequence {row.value}"),
        mo.Html(f"<b>{_title}</b>　{visible(_text)}"),
        mo.md(
            "Orange marks a mismatch with Daughter at the same position. An outline marks the first one. ↵ denotes a newline and · a space."
        ),
    ]
    _mode = focus.value
    _pos = first[_mode][_i]
    if _pos is None:
        _parts.append(mo.md(f"**{_mode.title()}** matched all {width} positions."))
    else:
        _prefix = _text + data["Daughter"][_i][: _pos - 1] if sampled else _text[:_pos]
        _a = visible(data["Daughter"][_i][_pos - 1])
        _b = visible(data[_mode][_i][_pos - 1])
        _parts.append(
            mo.Html(
                f"<b>First split · {_pos}</b>　After <code>{visible(_prefix)}</code>　Daughter chose <b>{_a}</b> and {_mode} chose <b>{_b}</b>."
            )
        )
    _rows = []
    for _name in colors:
        _n = sum(errors[_name][_i])
        _f = first[_name][_i]
        _rows.append(
            {
                "Mode": _name.title(),
                "Different": _n,
                "Same": width - _n,
                "First split": str(_f or "—"),
            }
        )
    _parts.append(mo.ui.table(_rows, selection=None))
    _html = []
    for _start in range(0, width, 16):
        _html.append(
            '<div style="display:grid;grid-template-columns:85px repeat(16,minmax(23px,1fr));text-align:center;align-items:center;gap:2px;min-width:510px;margin:10px 0"><span></span>'
        )
        _html.extend(f"<small>{p + 1}</small>" for p in range(_start, _start + 16))
        for _name in ["Daughter", *colors]:
            _html.append(
                f'<strong style="text-align:left;font-size:13px">{_name.title()}</strong>'
            )
            for _p in range(_start, _start + 16):
                _bad = _name in errors and errors[_name][_i][_p]
                _style = (
                    "background:#ffddc9;color:#8c3112;"
                    if _bad
                    else "background:#849a9815;"
                )
                if _bad and first[_name][_i] == _p + 1:
                    _style += "outline:2px solid #c44617;"
                _html.append(
                    f'<span style="font-size:18px;border-radius:3px;{_style}">{visible(data[_name][_i][_p])}</span>'
                )
        _html.append("</div>")
    _parts.append(mo.Html('<div style="overflow:auto">' + "".join(_html) + "</div>"))
    mo.vstack(_parts)
    return


@app.cell
def _(mo):
    mo.md("""
    ### Reading these numbers
    A difference counts one unequal character at the same index, including punctuation,
    markers and whitespace. No realignment is performed. The shared-prefix index is
    the number of characters already read, including the initial marker on poems.
    Sampled positions exclude the opening. The balanced stream shuffles equal counts
    of the 384 characters across the whole batch.

    The cache comes from `just benchmark`. Seeds 8140–8141 generate the reference
    passages, 8142 shuffles the balanced set and 8143 supplies the paired sampling noise.
    These measurements describe agreement with Daughter, not poetic quality.
    """)
    return


@app.cell
def _(mo):
    length = mo.ui.slider(1, 128, value=64, show_value=True, label="Visible tokens")
    mo.vstack([mo.md("""
    ### What stays exact in the first layer?
    Move the slider to inspect the latest query in either head.
    Older sources stay visible. Their scores use group rules and their
    values combine a group mean with eight character coordinates.
    """), length])
    return (length,)


@app.cell
def _(go, length, mo):
    _n = length.value
    _lag = list(range(_n - 1, -1, -1))
    _k = (2 * _n - 1) // 4
    _rows = [
        [int(2*d < _k) for d in _lag],
        [None] + [int(2*d + 1 < _k) for d in _lag[1:]],
        [int(d < _n//4) for d in _lag],
    ]
    _fig = go.Figure(go.Heatmap(
        z=_rows, x=list(range(_n)), y=["Current key", "Previous key", "Value"],
        zmin=0, zmax=1, colorscale=[[0,"#c4cede"],[1,"#16847a"]],
        showscale=False, hoverongaps=False, ygap=3,
        text=[[("Exact" if v else "Grouped") for v in row] for row in _rows],
        hovertemplate="Position %{x} · %{y} · %{text}<extra></extra>",
    ))
    _fig.update_layout(height=205, margin=dict(t=10,b=40), xaxis_title="Source position, oldest to newest")
    mo.vstack([mo.md(f"**{_k} exact key halves · {_n//4} exact values** per head. Green is exact. Gray is grouped. Position zero has no previous key."), mo.ui.plotly(_fig)])
    return


@app.cell
def _(mo):
    corpus = mo.ui.radio(["poems", "balanced"], value="poems", inline=True, label="Review set")
    selection = mo.ui.radio(["all", "miss", "both"], value="miss", inline=True, label="Positions")
    strategy = mo.ui.radio(["intertwined", "discrete"], value="intertwined", inline=True, label="Starting mode")
    mo.vstack([
        mo.md("""
        ### Which substitution changes the prediction?
        This ex80 study rerun with recent-quarter reads holds the prefix fixed. **Miss** selects positions where a
        last-two-character table disagrees with Daughter. **Both** also requires disagreement
        when we remove the original second-layer attention. Each row restores one original
        component at every position. The changes are independent comparisons to the starting mode.
        """),
        corpus, selection, strategy,
    ])
    return corpus, selection, strategy


@app.cell
def _(corpus, go, mo, review, selection, strategy):
    _report = review[corpus.value]
    _key = selection.value
    _base = strategy.value
    _rows = {k.partition("+")[2] or "Unchanged": v[_key]
             for k, v in _report["scores"].items() if k.partition("+")[0] == _base}
    _row = _rows["Unchanged"]
    _g = _row["local"]
    _fig = go.Figure(go.Bar(
        x=list(_rows), y=[r["top"] for r in _rows.values()],
        text=[f"{r['top']:.2%}" for r in _rows.values()], textposition="outside",
        marker_color=["#47546f"] + ["#16847a"]*(len(_rows)-1),
    ))
    _fig.update_layout(yaxis=dict(range=[0,1.08],tickformat=".0%",title="Agreement with Daughter"),
                       xaxis_title="Component restored",height=360,margin=dict(t=15))
    mo.vstack([
        mo.md(f"""**{_report['counts'][_key]:,} positions** · Original mode before restoration

        Projected skill on the same input **{_g['skill']:.4f}** · Captured write energy **{_g['capture']:.2%}**
        · Skill against Daughter's own write **{_row['original']['skill']:.4f}**.
        The first score checks the reduced heads locally. The last includes upstream error.
        """),
        mo.ui.plotly(_fig),
        mo.md("Review seeds 8900–8902. See INTERTWINER.md for the projection and the limits of these scores."),
    ])
    return


@app.cell
def _(corpus, go, mo, retrieval, selection):
    _data = retrieval[corpus.value]
    _key = selection.value
    _rows = _data["scores"]
    _old = _rows["32 exceptions"][_key]
    _delta = 100 * (_rows["Rank 8"][_key] - _old)
    _fig = go.Figure(go.Bar(
        x=list(_rows),
        y=[r[_key] for r in _rows.values()],
        text=[f"{r[_key]:.2%}" for r in _rows.values()],
        textposition="outside",
        customdata=[r["cost"] for r in _rows.values()],
        hovertemplate="%{x} · %{customdata:,} coefficients<br>%{y:.2%} agreement<extra></extra>",
        marker_color=["#16847a" if k == "Rank 8" else "#47546f" for k in _rows],
    ))
    _fig.update_layout(yaxis=dict(range=[0, 1.1], tickformat=".0%", title="Agreement with Daughter"),
                       height=360, margin=dict(t=15))
    mo.vstack([
        mo.md(f"""
        ### Earlier experiment · What do the first two heads retrieve?
        **{corpus.value} · {_key} · {_data['counts'][_key]:,} positions** using the selectors above.
        This [ex87 comparison](https://github.com/roby2358/agi2/tree/main/poyaysis/ex87)
        holds **addressing** (which sources receive weight) and **transformation**
        (the signed networks and neural readout) fixed. Only **retrieval** changes.
        Rank 8 moves agreement by **{_delta:+.2f} percentage points** at the old
        budget of 8,192 correction coefficients.
        """),
        mo.ui.plotly(_fig),
        mo.md("Seeds 87000–87002. This historical sweep uses the old fixed pair exceptions. The starting mode selector applies only to the component study above. Exact values still use approximate addressing."),
    ])
    return


if __name__ == "__main__":
    app.run()
