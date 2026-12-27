"""Specialize the pinned Daughter Python program into standalone SIMD C."""

import ast
import json
import struct
from tempfile import TemporaryDirectory
from pathlib import Path

from fetch import fetch


def symbol(key):
    return "w_" + key.replace(".", "_")


def constants(config, checkpoint):
    c = config["config"]
    expected = dict(width=128, period=128, vocab=384, layers=2, heads=2)
    if any(c.get(k) != v for k, v in expected.items()) or len(config["vocab"]) != 384:
        raise ValueError("Only the step-400 Daughter architecture is supported")
    yield f"enum {{ D = {c['width']}, T = {c['period']}, V = {c['vocab']} }};"
    alphabet = ", ".join(json.dumps(ch, ensure_ascii=False) for ch in config["vocab"])
    yield f"static const char *const vocab[V] = {{{alphabet}}};"
    offset = 8 + int.from_bytes(checkpoint[:8], "little")
    header = json.loads(checkpoint[8:offset])
    for key, item in header.items():
        if key == "__metadata__":
            continue
        columns = 384 if key in {"bias", "descriptors", "input.word", "output.word"} else 128
        start, end = item["data_offsets"]
        if (item["dtype"] != "F32" or item["shape"] != [128, columns]
                or end - start != 128 * columns * 4):
            raise ValueError(f"Unsupported tensor layout for {key}")
        if key in {"position.0", "position.1", "position.2"}:
            continue  # Generated once by compile_positions from the relative lag.
        values = struct.unpack_from(
            f"<{(end - start) // 4}f", checkpoint, offset + start
        )
        yield f"static const double {symbol(key)}[] = {{"
        for i in range(0, len(values), 8):
            yield "    " + ", ".join(x.hex() for x in values[i : i + 8]) + ","
        yield "};"


def resolve(node, env):
    """Only evaluate strings, indices and simple names in the model's graph."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.Subscript):
        return resolve(node.value, env)[resolve(node.slice, env)]
    if isinstance(node, ast.JoinedStr):
        return "".join(str(resolve(part, env)) for part in node.values)
    if isinstance(node, ast.FormattedValue):
        return resolve(node.value, env)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return resolve(node.left, env) + resolve(node.right, env)
    raise ValueError(ast.dump(node))


def weights(expr, env):
    # Depth-first order preserves the order of operands in matrix products.
    if isinstance(expr, ast.Subscript) and ast.unparse(expr.value) == "W":
        yield symbol(resolve(expr.slice, env))
        return
    for child in ast.iter_child_nodes(expr):
        yield from weights(child, env)


def assignments(body, env):
    """Unroll the source's range(c[...]) loops, skipping diagnostic cache writes."""
    for node in body:
        if isinstance(node, ast.For):
            if ast.unparse(node.iter.func) != "range":
                raise ValueError("Expected a fixed range")
            for index in range(resolve(node.iter.args[0], env)):
                yield from assignments(node.body, {**env, node.target.id: index})
        elif isinstance(node, ast.Assign):
            target = ast.unparse(node.targets[0])
            if target == "n":
                env[target] = resolve(node.value, env)
            yield target, node.value, env


def score_args(expr, env, scores):
    (call,) = [
        node
        for node in ast.walk(expr)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "self._scores"
    ]
    _, name, index = call.args
    local = dict(env, name=resolve(name, env), index=resolve(index, env))
    return list(weights(scores, local))


def lower(source, config):
    """Map Daughter's fused operations onto the C kernels."""
    (cls,) = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef) and node.name == "Daughter"
    ]
    methods = {
        node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)
    }
    init, forward, projections, reduced_heads = [], [], [], []
    tables = {"self.embed": "embed", "self.unembed": "readout"}
    for target, expr, env in assignments(methods["__init__"].body, {}):
        if target in tables:
            args = ", ".join(weights(expr, env))
            if target == "self.embed":
                if args != "w_input_word, w_input_meaning, w_descriptors":
                    raise ValueError("Unexpected input embedding operands")
                init.append("    compose_inputs();")
            else:
                init.append(f"    embeddings({tables[target]}, {args});")

    scores = methods["_scores"]
    for target, expr, env in assignments(methods["forward"].body, {"c": config}):
        if target == "(h, add)":
            forward.append(
                "    prepare_attention(n, begin);"
                if env["l"]
                else "    clear_attention(n, begin);"
            )
        elif target == "a":
            q, k, position = score_args(expr, env, scores)
        elif target == "add":
            v, o = weights(expr, env)
            if env["l"] == 0:
                i = env["i"]
                init.append(f"    compile_head({i}, {q}, {k}, {v}, {o});")
                forward.append(f"    table_head(n, begin, {i}, {position});")
            else:
                reduced_heads.append(
                    f"    compile_reduced({env['i']}, {q}, {k}, {v}, {o}, {position});"
                )
                projections.append(
                    f"    compile_context({env['i']}, fit, {q}, {k}, {v}, {o}, {position});"
                )
                forward.append(f"    head(n, begin, {env['i']}, {q}, {k}, {v}, {o}, {position});")
        elif target == "act":
            (first,) = weights(expr, env)
        elif target == "x" and list(weights(expr, env)):
            (second,) = weights(expr, env)
            forward.append(f"    feedforward(n, begin, {first}, {second});")
        elif target == "logits":
            (bias,) = weights(expr, env)
        elif target == "both":
            q, k, position = score_args(expr, env, scores)
            forward.append(f"    predict(n, begin, flags, {bias}, {q}, {k}, {position});")
    if (
        len(init) != 2 + config["heads"]
        or len(forward) != config["layers"] * (2 + config["heads"]) + 1
    ):
        raise ValueError("Unrecognized Daughter graph")
    if config["layers"] != 2 or config["heads"] != 2:
        raise ValueError("Expected two layers of two heads")
    return {
        "INIT": init + reduced_heads,
        "FIRST": forward[:4],
        "SECOND": forward[4:7],
        "FINISH": forward[7:8],
        "OUTPUT": forward[8:],
        "CALIBRATE": [f"if (flags) prepare_pointer({q}, {k}, {position});"],
        "PROJECTIONS": projections,
    }


def rules():
    """Emit the two frozen partitions and sparse exception masks as C data."""
    data = json.loads(Path("groups.json").read_text())
    groups = [data[key] for key in ("frequency", "uniform")]
    lines = []
    for name, field, size, limit in [
        ("labels", "labels", "V", 16),
        ("pair_exception", "pairs", "V * V", 384**2),
        ("calibration_value_exception", "characters", "V", 384),
    ]:
        count = 2 if field == "labels" else 1
        lines.append(f"static const unsigned char {name}[{count}][{size}] = {{")
        for group in groups[:count]:
            entries = group[field]
            if any(type(i) is not int or not 0 <= i < limit for i in entries):
                raise ValueError(field)
            if field == "labels":
                if len(entries) != 384 or set(entries) != set(range(16)):
                    raise ValueError(field)
                cells = list(map(str, entries))
            else:
                cells = [f"[{i}]=1" for i in sorted(set(entries))]
            lines.append("{")
            for i in range(0, len(cells), 12):
                lines.append(",".join(cells[i : i + 12]) + ",")
            lines.append("},")
        lines.append("};")
    bases = json.loads(Path("value_basis.json").read_text())
    if len(bases) != 2 or any(len(b) != 8 for b in bases):
        raise ValueError("Expected two rank-eight value bases")
    lines.append("static const Row value_basis[2][VALUE_RANK] = {")
    for basis in bases:
        lines.append("{")
        for row in basis:
            if len(row) != 128:
                raise ValueError("Expected width 128 for value directions")
            lines.append("{" + ", ".join(x.hex() for x in row) + "},")
        lines.append("},")
    lines.append("};")
    return Path("rules.c.in").read_text().replace("/*@GROUPS@*/", "\n".join(lines))


def tensors(checkpoint):
    import numpy as np

    offset = 8 + int.from_bytes(checkpoint[:8], "little")
    header = json.loads(checkpoint[8:offset])

    result = {}
    for name, item in header.items():
        if name == "__metadata__":
            continue
        start, end = item["data_offsets"]
        data = checkpoint[offset + start:offset + end]
        result[name] = np.frombuffer(data, dtype="<f4").astype(np.float64).reshape(item["shape"])
    return result


def properties(desc, name):
    """One shared default per coordinate, plus each character's departures."""
    import numpy as np

    def modal(row):
        values, counts = np.unique(row, return_counts=True)
        return values[counts.argmax()]

    default = np.array([modal(row) for row in desc])
    unique, groups = np.unique(desc.T, axis=0, return_inverse=True)
    changes = unique - default
    if not np.array_equal(default + changes[groups.ravel()], desc.T):
        raise ValueError("Descriptor differences must reconstruct exactly")
    yield f"enum {{ {name.upper()}_GROUPS = {len(unique)} }};"
    yield "static const int " + name + "_membership[V] = {" + ", ".join(map(str, groups.ravel())) + "};"
    yield "static const double " + name + "_defaults[] = {" + ", ".join(x.hex() for x in default) + "};"
    yield "static const Property " + name + "_properties[] = {"
    starts = [0]
    for row in changes:
        for i in np.flatnonzero(row):
            yield f"    {{{i}, {row[i].hex()}}},"
        starts.append(starts[-1] + np.count_nonzero(row))
    yield "};"
    yield "static const int " + name + "_starts[] = {" + ", ".join(map(str, starts)) + "};"


def neurons():
    """Emit fixed condition and consequence addresses for each learned unit."""
    for layer in range(2):
        name = "consequences_1" if layer else "write_first"
        yield f"static void {name}(int t) {{"
        yield "    Row change = {0};"
        yield f"    double *active = last_activation[{layer}];"
        if layer:
            yield "    Row state;"
            yield "    normalize(state, x[t]);"
            yield "    const double *tail = state + D - TAIL;"
            yield "    double remaining = sqrt(dot_n(tail, tail, TAIL));"
            for k in range(128):
                yield (f"    active[{k}] = condition(state, w_layers_1_first + {k} * D,"
                       f" remaining, tail_norm[{k}]);")
            yield "    if (swap_probe.edit) edit_activation(active);"
        for k in range(128):
            yield (f"    if (active[{k}] > 0) contribute(change, active[{k}],"
                   f" w_layers_{layer}_second + {k});")
        if layer:
            yield "    if (swap_probe.edit) edit_write(change, active, w_layers_1_second);"
        yield "    for (int i = 0; i < D; i++) x[t][i] += change[i];"
        yield "}"


def exact_maps(checkpoint):
    """Compile full split-key relations and retain every value direction."""
    import numpy as np

    def literals(a):
        if a.ndim == 1:
            return "{" + ", ".join(x.hex() for x in a) + "}"
        return "{\n" + ",\n".join(map(literals, a)) + "}"

    w = tensors(checkpoint)
    if not np.all(w["bias"] == w["bias"][0]):
        raise ValueError("Exact mode requires a position-independent vocabulary bias")
    yield from properties(w["descriptors"][:96], "other")
    yield from properties(w["descriptors"][96:], "sound")
    yield "enum { TAIL = 8 };"
    norms = np.linalg.norm(w["layers.1.first"][:, -8:], axis=1)
    yield "static const Row tail_norm = " + literals(norms) + ";"

    def relation(prefix, name):
        # Each half is a sum of exactly D/2 paired directions.
        q, k = symbol(prefix + ".q"), symbol(prefix + ".k")
        return f"static const Relation {name} = {{{q}, {k}}};"

    for i in range(2):
        prefix = f"layers.1.heads.{i}"
        yield relation(prefix, f"relation_{i}")
        op = w[prefix + ".o"] @ w[prefix + ".v"]
        u, s, vt = np.linalg.svd(op)
        if not np.allclose((u * s) @ vt, op, rtol=0, atol=1e-12):
            raise ValueError(f"Value reconstruction failed for {prefix}")
        yield (f"static const Directions directions_{i} = "
               f"{{{literals(vt)}, {literals(u.T)}, {literals(s)}}};")
    yield relation("pointer", "copy_relation")


def main():
    config = json.loads(fetch("config.json"))
    calls = lower(fetch("daughter.py"), config["config"])
    checkpoint = fetch("model.safetensors")
    ff = json.loads(Path("feedforward.json").read_text())
    paths = ff["paths"]
    if len(paths) != 128 or set(paths) != {0, 1, 2}:
        raise ValueError("Expected 128 FFN0 path assignments in three groups")
    kernels = Path("feedforward.c.in").read_text()
    kernels = kernels.replace("/*@PATHS@*/", ", ".join(map(str, paths)))
    kernels = kernels.replace("/*@RATIO@*/", ff["rms_58_over_123"].hex())
    template = Path("kernels.c.in").read_text().replace("/*@RULES@*/", rules())
    template = template.replace("/*@FEEDFORWARD@*/", kernels)
    template = template.replace("/*@CONTEXT@*/", Path("context.c.in").read_text())
    template = template.replace("/*@POINTER@*/", Path("pointer.c.in").read_text())
    template = template.replace("/*@PROCEDURE@*/", Path("procedure.c.in").read_text())
    template = template.replace("/*@AXES@*/", Path("axes.c.in").read_text())
    exact = Path("exact.c.in").read_text()
    exact = exact.replace("/*@NEURONS@*/", "\n".join(neurons()))
    template = template.replace("/*@EXACT@*/", exact.replace(
        "/*@EXACT_MAPS@*/", "\n".join(exact_maps(checkpoint))))
    projection = json.loads(Path("projection.json").read_text())
    basis = projection["basis"] + [projection["offset"]]
    if len(basis) != 65 or any(len(row) != 128 for row in basis + [projection["restore"]]):
        raise ValueError("Expected rank-64 projection of width 128")
    def literals(row):
        return ", ".join(x.hex() for x in row)
    maps = json.loads(Path("pointer_basis.json").read_text())
    if len(maps) != 3 or any(len(matrix) != 24 or any(len(row) != 128 for row in matrix)
                             for matrix in maps):
        raise ValueError("Expected three 24 by 128 pointer maps")
    template = template.replace("/*@COPY_MAPS@*/", ",\n".join(
        "{" + ",\n".join("{" + literals(row) + "}" for row in matrix) + "}"
        for matrix in maps))
    reduced = Path("intertwiner.c.in").read_text()
    reduced = reduced.replace("/*@BASIS@*/", ",\n".join("{" + literals(row) + "}" for row in basis))
    reduced = reduced.replace("/*@RESTORE@*/", literals(projection["restore"]))
    template = template.replace("/*@REDUCED@*/", reduced)
    axes = projection["discarded"]
    if len(axes) != 64 or any(len(row) != 128 for row in axes):
        raise ValueError("Expected 64 omitted directions of width 128")
    template += "\n" + Path("remainder.c.in").read_text().replace(
        "/*@OMITTED@*/", ",\n".join("{" + literals(row) + "}" for row in axes))
    rows = [
        list(map(int, line.split()))
        for line in Path("calibration.txt").read_text().splitlines()
    ]
    if len(rows) != 768 or any(
        len(row) != 64 or min(row) < 0 or max(row) >= 384 for row in rows
    ):
        raise ValueError("Bad calibration data")
    pairs = {(c, row[t - 1] if t else 384) for row in rows for t, c in enumerate(row)}
    data = "\n".join("{" + ",".join(map(str, row)) + "}," for row in rows)
    template = template.replace("/*@ROWS@*/", data).replace(
        "/*@PAIRS@*/", str(len(pairs) + 1)
    )
    for key, lines in calls.items():
        indent = "        " if key == "SECOND" else "    "
        template = template.replace(
            indent + "/*@" + key + "@*/",
            "\n".join(indent + line.strip() for line in lines),
        )
    if template.count("/*@") != 1:
        raise ValueError("Unresolved C template marker")
    before, after = template.split("/*@CONSTANTS@*/")
    # Publish complete files for concurrent builds.
    with TemporaryDirectory(dir="build") as temp:
        source = Path(temp) / "daughter.c"
        header = Path(temp) / "daughter.h"
        with source.open("w") as out:
            out.write(before)
            for line in constants(config, checkpoint):
                print(line, file=out)
            out.write(after)
        header.write_text(Path("daughter.h.in").read_text())
        header.replace("build/daughter.h")
        source.replace("build/daughter.c")


if __name__ == "__main__":
    main()
