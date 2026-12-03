"""Split a protein the model cannot read in one pass.

ESM2 and the reference reader stop at 1,024 residues. A longer gene is cut
into the smallest number of pieces that each fit, and the pieces are as
even as possible: 1,200 residues becomes 600 and 600. Every cut is on a
codon boundary, in a stretch with more than three codons clear of every
mutation code. The score of the gene is the highest piece score.
"""

from __future__ import annotations

from difflib import SequenceMatcher


def _edit_parts(edit) -> tuple[int, int, str]:
    if isinstance(edit, tuple):
        start, delete_length, inserted = edit
    else:
        start, delete_length, inserted = edit.start, edit.delete_length, edit.inserted
    return int(start), int(delete_length), str(inserted)


# More than three codons of unmodified sequence on the near side of the cut.
QUIET_BP = 3 * 3 + 1


def code_spans(edits: list) -> list[tuple[int, int]]:
    """Reference-DNA interval occupied by each mutation code."""
    spans: list[tuple[int, int]] = []
    for edit in edits:
        start, delete_length, _inserted = _edit_parts(edit)
        if delete_length <= 0:
            spans.append((start, start + 1))
        else:
            spans.append((start, start + delete_length))
    return spans


def _distance_to_codes(point: int, spans: tuple[tuple[int, int], ...]) -> int:
    """Bases from ``point`` to the nearest code. Zero when the point touches one."""
    nearest: int | None = None
    for start, end in spans:
        if start <= point < end:
            return 0
        gap = start - point if point < start else point - end
        nearest = gap if nearest is None else min(nearest, gap)
    return 10**9 if nearest is None else nearest


def _quiet_cut(
    ideal: int,
    low: int,
    high: int,
    spans: tuple[tuple[int, int], ...],
) -> int:
    """Codon boundary nearest ``ideal`` with no code within ``QUIET_BP`` bases.

    Every candidate is a residue boundary, so the DNA cut stays in frame.
    If codes cover the whole legal range, the boundary farthest from every
    code is used so the pieces still fit the model.
    """
    candidates = range(low, high + 1)
    clear = [cut for cut in candidates if _distance_to_codes(3 * cut, spans) >= QUIET_BP]
    if clear:
        return min(clear, key=lambda cut: (abs(cut - ideal), -_distance_to_codes(3 * cut, spans)))
    return min(candidates, key=lambda cut: (-_distance_to_codes(3 * cut, spans), abs(cut - ideal)))


def equal_spans(
    length: int,
    limit: int,
    spans: list[tuple[int, int]] | tuple[tuple[int, int], ...] = (),
) -> list[tuple[int, int]]:
    """Half-open spans covering ``length``. Each span is at most ``limit`` long.

    ``spans`` are reference-base intervals of mutation codes. Interior cuts
    land on a codon boundary more than three codons away from every code.
    """
    if limit < 1:
        raise ValueError(f"limit must be positive, got {limit}")
    if length < 0:
        raise ValueError(f"length must be non-negative, got {length}")
    if length == 0:
        return []
    if length <= limit:
        return [(0, length)]
    occupied = tuple(spans)
    count = (length + limit - 1) // limit
    pieces: list[tuple[int, int]] = []
    start = 0
    for piece in range(count):
        remaining = count - piece
        if remaining == 1 or start >= length:
            pieces.append((start, length))
            break
        left = length - start
        ideal = start + (left + remaining - 1) // remaining
        low = max(start + 1, length - (remaining - 1) * limit)
        high = min(length - 1, start + limit)
        cut = _quiet_cut(ideal, low, high, occupied)
        pieces.append((start, cut))
        start = cut
    return pieces


def _boundary_index(reference: str, variant: str) -> list[int]:
    """Variant coordinate at every reference boundary, including both ends."""
    at = [0] * (len(reference) + 1)
    for tag, i1, i2, j1, j2 in SequenceMatcher(a=reference, b=variant, autojunk=False).get_opcodes():
        if tag in {"equal", "replace"}:
            width = max(i2 - i1, 1)
            for offset in range(i2 - i1):
                at[i1 + offset] = j1 + ((offset * (j2 - j1)) // width)
            at[i2] = j2
        elif tag == "delete":
            for pos in range(i1, i2 + 1):
                at[pos] = j1
        else:
            at[i1] = j2
    at[len(reference)] = len(variant)
    for pos in range(1, len(at)):
        if at[pos] < at[pos - 1]:
            at[pos] = at[pos - 1]
    return at


def _deletion_spans(anchor: str, other: str) -> list[tuple[int, int]]:
    """Reference bases removed from ``anchor``. The cut stays more than three codons away."""
    spans: list[tuple[int, int]] = []
    for tag, start, end, _j1, _j2 in SequenceMatcher(a=anchor, b=other, autojunk=False).get_opcodes():
        if tag == "delete" and end > start:
            spans.append((3 * start, 3 * end))
    return spans


def slice_pair(reference: str, variant: str, limit: int = 1024) -> list[tuple[str, str]]:
    """Aligned pieces of one protein pair. A short pair is returned unchanged.

    The longer chain decides the cuts. The other chain is cut at the aligned
    boundaries, so a 1,200-residue reference and its variant become two
    600-residue comparisons. A cut that would land on or near a deletion
    moves to the nearest in-frame boundary with more than three codons of
    unmodified sequence beside it.
    """
    reference = reference.replace("*", "")
    variant = variant.replace("*", "")
    if max(len(reference), len(variant)) <= limit:
        return [(reference, variant)]
    if len(reference) >= len(variant):
        spans = equal_spans(len(reference), limit, _deletion_spans(reference, variant))
        bounds = _boundary_index(reference, variant)
        return [(reference[start:end], variant[bounds[start] : bounds[end]]) for start, end in spans]
    spans = equal_spans(len(variant), limit, _deletion_spans(variant, reference))
    bounds = _boundary_index(variant, reference)
    return [(reference[bounds[start] : bounds[end]], variant[start:end]) for start, end in spans]


def reference_windows(
    reference: str,
    variant: str,
    limit: int = 1024,
    edits: list | None = None,
) -> list[tuple[int, int, str, str]]:
    """Reference-relative pieces: ``(start, end, ref_slice, var_slice)``.

    ``start`` and ``end`` are amino-acid indexes. Multiply by three for the
    DNA codon span. A reference of 1,200 residues yields ``(0, 600)`` and
    ``(600, 1200)`` unless a mutation code is within three codons of that
    boundary. The cut then moves to the nearest codon boundary that is
    more than three codons clear.
    """
    reference = reference.replace("*", "")
    variant = variant.replace("*", "")
    if len(reference) <= limit:
        return [(0, len(reference), reference, variant)]
    occupied = code_spans(edits) if edits else _deletion_spans(reference, variant)
    bounds = _boundary_index(reference, variant)
    return [
        (start, end, reference[start:end], variant[bounds[start] : bounds[end]])
        for start, end in equal_spans(len(reference), limit, occupied)
    ]


def edits_in_span(
    edits: list,
    dna_start: int,
    dna_end: int,
) -> list[tuple[int, int, str]]:
    """Rebase MutCode triples onto the DNA slice ``[dna_start, dna_end)``."""
    local: list[tuple[int, int, str]] = []
    for edit in edits:
        start, delete_length, inserted = _edit_parts(edit)
        end = start + delete_length
        if delete_length == 0:
            if dna_start <= start < dna_end and inserted:
                local.append((start - dna_start, 0, inserted))
            continue
        if end <= dna_start or start >= dna_end:
            continue
        clip_start = max(start, dna_start)
        clip_end = min(end, dna_end)
        clip_inserted = inserted if start >= dna_start else ""
        local.append((clip_start - dna_start, clip_end - clip_start, clip_inserted))
    return local
