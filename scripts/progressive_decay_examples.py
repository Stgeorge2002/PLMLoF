#!/usr/bin/env python3
"""Find progressive LoF decay examples along the PRJNA1078342 phylogeny.

Progressive decay here = graded LoF increase toward a phylogenetic focus,
while the gene remains present (not dropped) across the tree.
"""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "PRJNA1078342_results"
TREE = ROOT / "panaroo_iqtree" / "chromosome.treefile"
OUT = ROOT / "progressive_decay_examples.json"

# Tip labels in treefile look like SRR31742274_snippy_results
TIP_RE = re.compile(r"(SRR\d+)_snippy_results")


def parse_newick(text: str):
    """Minimal Newick parser → (children|None, name|None, length)."""
    text = text.strip().rstrip(";")
    i = 0

    def parse_len():
        nonlocal i
        if i < len(text) and text[i] == ":":
            i += 1
            j = i
            while j < len(text) and text[j] not in ",);":
                j += 1
            val = float(text[i:j])
            i = j
            return val
        return 0.0

    def parse_name():
        nonlocal i
        j = i
        while j < len(text) and text[j] not in ":,();":
            j += 1
        name = text[i:j]
        i = j
        return name or None

    def parse_node():
        nonlocal i
        if text[i] == "(":
            i += 1
            kids = []
            while True:
                kids.append(parse_node())
                if text[i] == ",":
                    i += 1
                    continue
                if text[i] == ")":
                    i += 1
                    break
                raise ValueError(f"bad newick at {i}: {text[i:i+20]!r}")
            name = parse_name()
            length = parse_len()
            return (kids, name, length)
        name = parse_name()
        length = parse_len()
        return (None, name, length)

    return parse_node()


def tip_metrics(tree):
    """Return tip → root_depth, tip → leaf_order (preorder), tip → tip_index."""
    depths: dict[str, float] = {}
    order: list[str] = []

    def walk(node, depth: float):
        kids, name, length = node
        d = depth + (length or 0.0)
        if kids is None:
            if name:
                tip = TIP_RE.match(name)
                key = tip.group(1) if tip else name
                depths[key] = d
                order.append(key)
            return
        for k in kids:
            walk(k, d)

    walk(tree, 0.0)
    return depths, {t: i for i, t in enumerate(order)}, order


def tip_path_distances(tree, tips: list[str]) -> dict[str, dict[str, float]]:
    """All-pairs tip path distances via LCA depths (O(n^2) tips)."""
    # parent pointers + depth from root along edges
    parent: dict[int, int | None] = {}
    node_depth: dict[int, float] = {}
    tip_id: dict[str, int] = {}
    nid = 0

    def walk(node, pid: int | None, depth: float):
        nonlocal nid
        kids, name, length = node
        my = nid
        nid += 1
        parent[my] = pid
        d = depth + (length or 0.0)
        node_depth[my] = d
        if kids is None:
            if name:
                tip = TIP_RE.match(name)
                key = tip.group(1) if tip else name
                tip_id[key] = my
            return my
        for k in kids:
            walk(k, my, d)
        return my

    walk(tree, None, 0.0)

    def ancestors(a: int) -> list[int]:
        out = []
        while a is not None:
            out.append(a)
            a = parent[a]  # type: ignore[assignment]
        return out

    dist: dict[str, dict[str, float]] = {t: {} for t in tips}
    for i, a in enumerate(tips):
        if a not in tip_id:
            continue
        anc = set(ancestors(tip_id[a]))
        for b in tips[i:]:
            if b not in tip_id:
                continue
            x = tip_id[b]
            while x not in anc:
                x = parent[x]  # type: ignore[assignment]
            # path = da + db - 2*d_lca
            d = node_depth[tip_id[a]] + node_depth[tip_id[b]] - 2.0 * node_depth[x]
            dist[a][b] = d
            dist[b][a] = d
        dist[a][a] = 0.0
    return dist


def spearman(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 5:
        return float("nan")

    def ranks(vals: list[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: vals[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    denx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    deny = math.sqrt(sum((b - my) ** 2 for b in ry))
    if denx == 0 or deny == 0:
        return float("nan")
    return num / (denx * deny)


def load_matrix(path: Path):
    """Gene → sample → best LoF row (max LoF_score; prefer chromosome)."""
    # gene -> sample -> (lof, sample_len, ref_len, desc, replicon, mut)
    best: dict[str, dict[str, tuple]] = defaultdict(dict)
    desc_of: dict[str, str] = {}
    with path.open(newline="") as fh:
        # stream without csv module overhead on huge files
        header = fh.readline().rstrip("\n").split("\t")
        idx = {h: i for i, h in enumerate(header)}
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            gene = parts[idx["Gene"]]
            sample = parts[idx["Sample"]]
            raw_lof = parts[idx["LoF_score"]].strip()
            if not raw_lof:
                continue
            lof = float(raw_lof)
            slen = float(parts[idx["Sample_Length"]] or 0)
            rlen = float(parts[idx["Reference_Length"]] or 0)
            desc = parts[idx["Description"]]
            replicon = parts[idx["Replicon"]]
            mut = parts[idx["Mutation_Codes"]]
            prev = best[gene].get(sample)
            # Prefer chromosome; else higher LoF
            if prev is None:
                best[gene][sample] = (lof, slen, rlen, desc, replicon, mut)
            else:
                prev_lof, _, _, _, prev_rep, _ = prev
                take = False
                if replicon == "chromosome" and prev_rep != "chromosome":
                    take = True
                elif (replicon == "chromosome") == (prev_rep == "chromosome"):
                    take = lof > prev_lof
                if take:
                    best[gene][sample] = (lof, slen, rlen, desc, replicon, mut)
            desc_of.setdefault(gene, desc)
    return best, desc_of


def score_gene(
    sample_map: dict[str, tuple],
    depths: dict[str, float],
    order_idx: dict[str, int],
    path_dist: dict[str, dict[str, float]],
    tip_set: set[str],
):
    # Keep only tips present in tree and with a retained ORF (length > 0)
    rows = []
    for s, (lof, slen, rlen, desc, replicon, mut) in sample_map.items():
        if s not in tip_set:
            continue
        if slen <= 0:
            continue
        rows.append((s, lof, slen, rlen, replicon, mut))
    n = len(rows)
    if n < 12:
        return None
    coverage = n / len(tip_set)
    if coverage < 0.55:
        return None  # mostly dropped — not "retained progressive decay"

    lofs = [r[1] for r in rows]
    lo_min, lo_max = min(lofs), max(lofs)
    span = lo_max - lo_min
    if span < 0.25:
        return None
    # Need some low and some elevated scores (graded, not all-or-nothing)
    n_low = sum(1 for x in lofs if x <= 0.15)
    n_high = sum(1 for x in lofs if x >= 0.4)
    if n_low < 3 or n_high < 3:
        return None

    # Focus tip = max LoF (tie-break: deepest tip)
    focus = max(rows, key=lambda r: (r[1], depths.get(r[0], 0.0)))[0]
    xs_dist = []
    ys = []
    for s, lof, *_ in rows:
        d = path_dist.get(focus, {}).get(s)
        if d is None:
            continue
        xs_dist.append(d)
        ys.append(lof)
    rho_focus = spearman(xs_dist, ys)  # expect negative: nearer focus → higher LoF

    xs_depth = [depths[s] for s, *_ in rows]
    rho_depth = spearman(xs_depth, ys if len(ys) == len(rows) else [r[1] for r in rows])

    # Contiguity in leaf order among high-LoF tips
    high_tips = sorted(
        (order_idx[s] for s, lof, *_ in rows if lof >= 0.4 and s in order_idx)
    )
    if len(high_tips) >= 3:
        contig = (high_tips[-1] - high_tips[0] + 1) / len(high_tips)
    else:
        contig = 999.0

    # Length retention: mean sample/ref among present
    len_ratio = sum((r[2] / r[3]) if r[3] > 0 else 1.0 for r in rows) / n

    # Score: strong negative correlation to focus distance, high coverage,
    # graded span, high-LoF tips somewhat clustered, gene not truncated away
    if math.isnan(rho_focus) or rho_focus > -0.35:
        return None
    if contig > 8.0:  # high-LoF tips scattered across the whole tree order
        return None
    if len_ratio < 0.5:
        return None

    strength = (-rho_focus) * span * coverage * (1.0 / (1.0 + max(0.0, contig - 1.5)))
    return {
        "n": n,
        "coverage": coverage,
        "lof_min": lo_min,
        "lof_max": lo_max,
        "span": span,
        "rho_focus": rho_focus,
        "rho_depth": rho_depth,
        "focus": focus,
        "contig": contig,
        "len_ratio": len_ratio,
        "strength": strength,
        "n_low": n_low,
        "n_high": n_high,
        "rows": rows,
    }


def series_for(gene: str, scored, order: list[str], desc: str, source: str):
    by_sample = {s: (lof, slen, rlen, replicon, mut) for s, lof, slen, rlen, replicon, mut in scored["rows"]}
    points = []
    for i, tip in enumerate(order):
        if tip not in by_sample:
            continue
        lof, slen, rlen, replicon, mut = by_sample[tip]
        points.append(
            {
                "order": i,
                "sample": tip,
                "lof": round(lof, 4),
                "len_ratio": round((slen / rlen) if rlen else 1.0, 4),
                "replicon": replicon,
                "dist_to_focus": round(
                    scored.get("_dist", {}).get(tip, 0.0), 6
                )
                if False
                else None,
            }
        )
    # fill dist
    focus = scored["focus"]
    for p in points:
        # attached below
        pass
    return {
        "gene": gene,
        "description": desc,
        "source": source,
        "focus": scored["focus"],
        "rho_focus": round(scored["rho_focus"], 4),
        "span": round(scored["span"], 4),
        "coverage": round(scored["coverage"], 4),
        "n": scored["n"],
        "len_ratio": round(scored["len_ratio"], 4),
        "points": [
            {
                "order": i,
                "sample": tip,
                "lof": round(by_sample[tip][0], 4),
                "len_ratio": round(
                    (by_sample[tip][1] / by_sample[tip][2])
                    if by_sample[tip][2]
                    else 1.0,
                    4,
                ),
            }
            for i, tip in enumerate(order)
            if tip in by_sample
        ],
    }


def rank_source(path: Path, depths, order_idx, order, path_dist, tip_set, label: str):
    print(f"loading {label} …", flush=True)
    best, desc_of = load_matrix(path)
    print(f"  {len(best)} genes", flush=True)
    ranked = []
    for gene, smap in best.items():
        sc = score_gene(smap, depths, order_idx, path_dist, tip_set)
        if sc is None:
            continue
        ranked.append((sc["strength"], gene, sc, desc_of.get(gene, "")))
    ranked.sort(reverse=True, key=lambda x: x[0])
    print(f"  {len(ranked)} progressive candidates", flush=True)
    return ranked


def main():
    tree = parse_newick(TREE.read_text())
    depths, order_idx, order = tip_metrics(tree)
    tip_set = set(order)
    print(f"tips: {len(order)}", flush=True)
    path_dist = tip_path_distances(tree, order)

    pan = rank_source(
        ROOT / "panaroo_lof_matrix_plmlof.tsv",
        depths,
        order_idx,
        order,
        path_dist,
        tip_set,
        "panaroo",
    )
    rust = rank_source(
        ROOT / "rustaroo_lof_matrix_plmlof.tsv",
        depths,
        order_idx,
        order,
        path_dist,
        tip_set,
        "rustaroo",
    )

    # Build description → (source, gene, sc, desc) lookup for pairing
    def desc_key(desc: str) -> str:
        # Collapse punctuation so panaroo/rustaroo descriptions pair
        return re.sub(r"[^a-z0-9]+", " ", desc.lower()).strip()

    def by_desc(ranked, source):
        out = {}
        for strength, gene, sc, desc in ranked:
            key = desc_key(desc)
            # keep strongest per description
            if key not in out or strength > out[key][0]:
                out[key] = (strength, gene, sc, desc, source)
        return out

    pan_d = by_desc(pan, "panaroo")
    rust_d = by_desc(rust, "rustaroo")
    shared_keys = sorted(
        set(pan_d) & set(rust_d),
        key=lambda k: pan_d[k][0] + rust_d[k][0],
        reverse=True,
    )

    def mid_count(sc) -> int:
        return sum(1 for r in sc["rows"] if 0.15 < r[1] < 0.85)

    # Prefer shared genes with intermediate LoF (graded), then strong shared clade signals
    graded = [k for k in shared_keys if mid_count(pan_d[k][2]) >= 5]
    binary = [k for k in shared_keys if k not in graded]
    # Stable showcase set when available: graded first, then gspD-style clade LoF
    preferred = [
        desc_key("YfdX family protein"),
        desc_key(
            "Phosphotransferase system, mannose/fructose/N-acetylgalactosamine-specific IIC component"
        ),
        desc_key("heme exporter protein CcmB"),
        desc_key("GspD family T2SS secretin variant PulD"),
    ]
    chosen_keys = [k for k in preferred if k in pan_d and k in rust_d]
    for k in graded + binary:
        if k not in chosen_keys:
            chosen_keys.append(k)
        if len(chosen_keys) >= 4:
            break
    chosen_keys = chosen_keys[:4]

    panels = []
    for key in chosen_keys:
        series = []
        for lookup in (pan_d, rust_d):
            strength, gene, sc, desc, source = lookup[key]
            ex = series_for(gene, sc, order, desc, source)
            ex["strength"] = round(strength, 4)
            ex["n_mid"] = mid_count(sc)
            series.append(ex)
        panels.append(
            {
                "description": pan_d[key][3],
                "panaroo_gene": pan_d[key][1],
                "rustaroo_gene": rust_d[key][1],
                "series": series,
            }
        )

    payload = {
        "n_tips": len(order),
        "tip_order": order,
        "tree": str(TREE.relative_to(ROOT.parent)),
        "definition": (
            "Progressive decay: gene retained (>=55% tips, mean length ratio >=0.5) "
            "with graded LoF span >=0.25; LoF rises toward a phylogenetic focus "
            "(Spearman rho vs path distance to max-LoF tip <= -0.35)."
        ),
        "panels": panels,
        "top_panaroo": [
            {
                "gene": g,
                "description": d,
                "strength": round(s, 4),
                "rho_focus": round(sc["rho_focus"], 4),
                "span": round(sc["span"], 4),
                "coverage": round(sc["coverage"], 4),
                "n_mid": mid_count(sc),
            }
            for s, g, sc, d in pan[:12]
        ],
        "top_rustaroo": [
            {
                "gene": g,
                "description": d,
                "strength": round(s, 4),
                "rho_focus": round(sc["rho_focus"], 4),
                "span": round(sc["span"], 4),
                "coverage": round(sc["coverage"], 4),
                "n_mid": mid_count(sc),
            }
            for s, g, sc, d in rust[:12]
        ],
    }
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"wrote {OUT}", flush=True)
    for panel in panels:
        s0 = panel["series"][0]
        print(
            f"  {panel['panaroo_gene']} / {panel['rustaroo_gene']}: "
            f"rho={s0['rho_focus']} span={s0['span']} mid={s0['n_mid']} "
            f"— {panel['description'][:70]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
