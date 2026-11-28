#!/usr/bin/env python3
"""Branch-coloured chromosome cladograms + metadata bars for progressive-decay genes."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch, Rectangle
from Bio import Phylo

ROOT = Path(__file__).resolve().parents[1] / "PRJNA1078342_results"
TREE = ROOT / "panaroo_iqtree" / "chromosome.treefile"
DATA = ROOT / "progressive_decay_examples.json"
META = ROOT / "sample_metadata.tsv"
OUTDIR = ROOT / "progressive_decay_trees"

TIP_RE = re.compile(r"(SRR\d+)")
MISSING_COLOR = "#c8c8c8"

# Stable categorical palettes (colourblind-friendlier discrete hues)
SOURCE_COLORS = {
    "screening/carriage": "#4C78A8",
    "invasive": "#E45756",
    "non-invasive": "#F58518",
    "environment": "#54A24B",
    "unknown": "#B8B8B8",
    "other": "#9D755D",
}
YEAR_COLORS = {
    "2019": "#CFE2F3",
    "2020": "#9FC5E8",
    "2021": "#6FA8DC",
    "2022": "#3D85C6",
    "2023": "#0B5394",
}


def tip_id(name: str | None) -> str | None:
    if not name:
        return None
    m = TIP_RE.search(name)
    return m.group(1) if m else name


def equalize_branches(tree, length: float = 1.0) -> None:
    for clade in tree.find_clades():
        clade.branch_length = length


def prepare_tree():
    tree = Phylo.read(str(TREE), "newick")
    try:
        tree.root_at_midpoint()
    except Exception:
        pass
    equalize_branches(tree, 1.0)
    return tree


def load_lof_maps(panel: dict) -> tuple[dict[str, float], dict[str, float]]:
    pan, rust = {}, {}
    for pt in panel["points"]:
        s = pt["sample"]
        if "panaroo" in pt:
            pan[s] = float(pt["panaroo"])
        if "rustaroo" in pt:
            rust[s] = float(pt["rustaroo"])
    return pan, rust


def load_metadata(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: python3 scripts/fetch_prjna1078342_metadata.py"
        )
    out: dict[str, dict[str, str]] = {}
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            run = (row.get("Run") or "").strip()
            if run:
                out[run] = row
    return out


def clade_lof(clade, scores: dict[str, float]) -> float | None:
    vals = []
    for tip in clade.get_terminals():
        tid = tip_id(tip.name)
        if tid is not None and tid in scores:
            vals.append(scores[tid])
    if not vals:
        return None
    return sum(vals) / len(vals)


def layout_tree(tree):
    tips = list(tree.get_terminals())
    for i, tip in enumerate(tips):
        tip.y = float(i)
        tip.x = 0.0

    def assign_y(clade) -> float:
        if clade.is_terminal():
            return clade.y
        ys = [assign_y(c) for c in clade.clades]
        clade.y = sum(ys) / len(ys)
        return clade.y

    def assign_x(clade, depth: float) -> None:
        clade.x = depth
        for child in clade.clades:
            bl = child.branch_length if child.branch_length is not None else 1.0
            assign_x(child, depth + bl)

    assign_y(tree.root)
    assign_x(tree.root, 0.0)
    return tips


def draw_tree_with_meta(
    ax,
    tree,
    scores: dict[str, float],
    meta: dict[str, dict[str, str]],
    cmap,
    norm,
    title: str,
    subtitle: str,
):
    tips = layout_tree(tree)

    segments = []
    colors = []

    def edge_color(child) -> tuple:
        val = clade_lof(child, scores)
        if val is None:
            return mcolors.to_rgba(MISSING_COLOR)
        return cmap(norm(val))

    def walk(parent):
        for child in parent.clades:
            segments.append([(parent.x, child.y), (child.x, child.y)])
            colors.append(edge_color(child))
            walk(child)
        if not parent.is_terminal() and parent.clades:
            ys = [c.y for c in parent.clades]
            segments.append([(parent.x, min(ys)), (parent.x, max(ys))])
            val = clade_lof(parent, scores)
            if val is None:
                colors.append(mcolors.to_rgba(MISSING_COLOR))
            else:
                colors.append(cmap(norm(val)))

    walk(tree.root)
    ax.add_collection(
        LineCollection(
            segments,
            colors=colors,
            linewidths=2.0,
            capstyle="round",
            joinstyle="round",
            zorder=2,
        )
    )

    xs = [c.x for c in tree.find_clades()]
    ys = [c.y for c in tree.find_clades()]
    x_max = max(xs)
    y_min, y_max = min(ys), max(ys)

    # Metadata bars immediately to the right of tips
    bar_gap = 0.35
    bar_w = 0.55
    bar_pad = 0.12
    tracks = [
        ("source_class", SOURCE_COLORS, "source"),
        ("collection_year", YEAR_COLORS, "year"),
    ]
    x0 = x_max + bar_gap
    for ti, tip in enumerate(tips):
        tid = tip_id(tip.name)
        row = meta.get(tid or "", {})
        for j, (field, palette, _lab) in enumerate(tracks):
            val = (row.get(field) or "").strip() or "unknown"
            color = palette.get(val, MISSING_COLOR)
            # year palette may miss odd years
            if field == "collection_year" and val not in palette and val.isdigit():
                # extend scale dynamically toward darker blue
                color = YEAR_COLORS.get(val, "#7F7F7F")
            if field == "source_class" and val not in palette:
                color = SOURCE_COLORS.get("other", MISSING_COLOR)
            bx = x0 + j * (bar_w + bar_pad)
            ax.add_patch(
                Rectangle(
                    (bx, tip.y - 0.45),
                    bar_w,
                    0.9,
                    facecolor=color,
                    edgecolor="none",
                    zorder=3,
                    clip_on=False,
                )
            )

    # Track labels under bars
    for j, (_field, _palette, lab) in enumerate(tracks):
        bx = x0 + j * (bar_w + bar_pad) + bar_w / 2
        ax.text(
            bx,
            y_min - 1.8,
            lab,
            ha="center",
            va="top",
            fontsize=7,
            color="#555555",
            rotation=0,
        )

    ax.set_xlim(min(xs) - 0.3, x0 + len(tracks) * (bar_w + bar_pad) + 0.4)
    ax.set_ylim(y_min - 2.6, y_max + 1.0)

    ax.set_title(title, fontsize=11, pad=8)
    ax.text(
        0.0,
        1.02,
        subtitle,
        transform=ax.transAxes,
        fontsize=8,
        color="#555555",
        va="bottom",
    )
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(left=False, labelleft=False, bottom=False, labelbottom=False)


def _legend_handles():
    handles = [
        Patch(facecolor=MISSING_COLOR, edgecolor="none", label="No LoF / missing meta"),
    ]
    for k, c in SOURCE_COLORS.items():
        if k in ("unknown",):
            continue
        handles.append(Patch(facecolor=c, edgecolor="none", label=f"source: {k}"))
    for k in sorted(YEAR_COLORS):
        handles.append(Patch(facecolor=YEAR_COLORS[k], edgecolor="none", label=f"year: {k}"))
    return handles


def main():
    data = json.loads(DATA.read_text())
    meta = load_metadata(META)
    OUTDIR.mkdir(parents=True, exist_ok=True)

    cmap = plt.get_cmap("YlOrRd")
    norm = mcolors.Normalize(vmin=0.0, vmax=1.0)

    fig, axes = plt.subplots(4, 2, figsize=(13, 17), constrained_layout=True)
    fig.suptitle(
        "Progressive LoF cladograms (branch colour = mean descendant LoF; "
        "bars = source · year)",
        fontsize=12,
        y=1.01,
    )

    for row, panel in enumerate(data["panels"]):
        pan_map, rust_map = load_lof_maps(panel)
        title_base = (
            panel["panaroo_gene"]
            if panel["panaroo_gene"] == panel["rustaroo_gene"]
            else f"{panel['panaroo_gene']} / {panel['rustaroo_gene']}"
        )
        desc = panel["description"]
        if len(desc) > 70:
            desc = desc[:67] + "…"

        for col, (scores, meta_stats, pipe) in enumerate(
            [
                (pan_map, panel["meta"]["panaroo"], "Panaroo"),
                (rust_map, panel["meta"]["rustaroo"], "Rustaroo"),
            ]
        ):
            ax = axes[row, col]
            sub = (
                f"{desc}\n"
                f"ρ={meta_stats['rho_focus']:.2f}  span={meta_stats['span']:.2f}  "
                f"cov={meta_stats['coverage']*100:.0f}%  len={meta_stats['len_ratio']:.2f}"
            )
            draw_tree_with_meta(
                ax,
                prepare_tree(),
                scores,
                meta,
                cmap,
                norm,
                title=f"{title_base} · {pipe}",
                subtitle=sub,
            )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, fraction=0.02, pad=0.01)
    cbar.set_label("LoF score")
    fig.legend(
        handles=_legend_handles(),
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, -0.02),
    )

    out_all = OUTDIR / "progressive_decay_trees_4x2.png"
    fig.savefig(out_all, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out_all}")

    for panel in data["panels"]:
        pan_map, rust_map = load_lof_maps(panel)
        gene_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", panel["rustaroo_gene"])
        fig, axes = plt.subplots(1, 2, figsize=(14, 7.5), constrained_layout=True)
        title_base = (
            panel["panaroo_gene"]
            if panel["panaroo_gene"] == panel["rustaroo_gene"]
            else f"{panel['panaroo_gene']} / {panel['rustaroo_gene']}"
        )
        fig.suptitle(f"{title_base} — {panel['description'][:80]}", fontsize=12)
        for ax, scores, mstats, pipe in [
            (axes[0], pan_map, panel["meta"]["panaroo"], "Panaroo"),
            (axes[1], rust_map, panel["meta"]["rustaroo"], "Rustaroo"),
        ]:
            sub = (
                f"ρ={mstats['rho_focus']:.2f}  span={mstats['span']:.2f}  "
                f"cov={mstats['coverage']*100:.0f}%  mean length ratio={mstats['len_ratio']:.2f}"
            )
            draw_tree_with_meta(
                ax, prepare_tree(), scores, meta, cmap, norm, title=pipe, subtitle=sub
            )

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=axes, fraction=0.03, pad=0.02)
        cbar.set_label("LoF score")
        fig.legend(
            handles=_legend_handles(),
            loc="lower center",
            ncol=4,
            frameon=False,
            fontsize=8,
            bbox_to_anchor=(0.5, -0.04),
        )
        out = OUTDIR / f"{gene_slug}_tree.png"
        fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
