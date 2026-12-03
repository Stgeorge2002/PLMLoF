"""Synthetic MutCode lists drawn to the student ladder widths.

Each list is a run of non-overlapping DNA triples on a real RefSeq CDS.
The width is chosen first, then the number of triples is drawn from that
width's band, and only from genes long enough to hold it. A 1,025-triple
list needs at least 1,025 bases. Proteins are capped at 1,024 amino acids
by the existing CDS filter, so the 2,048-wide band is filled by genes of a
few hundred residues or more, not by padding short genes.

The hard label follows the same domain prior as the single-event generator.
An in-frame substitution list is labeled 0, which is how missense was
labeled for the 8M teacher. Stops, frameshifts, and indels are graded by
where they sit. The 8M score of the finished protein is attached later and
is the distillation target.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from Bio.Data.CodonTable import unambiguous_dna_by_id

from plmlof.code_tokens import EDIT_WIDTHS, width_for
from plmlof.domains import (
    SURE_MIN,
    classify_position,
    in_c_terminal_tail,
    lof_prior,
    protein_id,
)
from plmlof.labels import channel_for_lof
from plmlof.mutcode import MutCodeError, apply_edits, parse_codes, validate_edits
from plmlof.code_data import canonical_codes
from plmlof.utils.sequence_utils import translate_dna

_CODON_TABLE = unambiguous_dna_by_id[11]
_STOPS = set(_CODON_TABLE.stop_codons)
REGIMES = ("silent", "missense", "tail", "domain", "frameshift", "mixed")


def translate_codon(codon: str) -> str:
    """One codon on bacterial table 11. Stops return ``*``."""
    if codon in _STOPS:
        return "*"
    return _CODON_TABLE.forward_table[codon]


def band(width: int) -> tuple[int, int]:
    """Inclusive triple counts that route to this ladder width."""
    low = 1
    for item in EDIT_WIDTHS:
        if item == width:
            return low, item
        low = item + 1
    raise ValueError(f"width must be one of {EDIT_WIDTHS}, got {width}")


def choose_width(
    dna_length: int,
    counts: dict[int, int],
    species: str,
    species_counts: dict[int, dict[str, int]],
    *,
    per_width: int,
    max_per_species: int,
) -> int | None:
    """Widest still-hungry width this gene can physically hold.

    A gene is offered to every band whose shortest list fits in its DNA.
    The emptiest band wins, and a tie goes to the wider band, so long genes
    fill 2,048 before they spill into the bands short genes can also fill.
    """
    if per_width < 1 or max_per_species < 1:
        raise ValueError("per_width and max_per_species must be positive")
    options = []
    for width in EDIT_WIDTHS:
        low, _high = band(width)
        if dna_length < low or counts.get(width, 0) >= per_width:
            continue
        if species_counts.get(width, {}).get(species, 0) >= max_per_species:
            continue
        options.append(width)
    if not options:
        return None
    return min(options, key=lambda width: (counts.get(width, 0), -width))


@dataclass(frozen=True, slots=True)
class LadderExample:
    """One reference CDS, its edit list, and the hard label of the result."""

    edits: tuple[tuple[int, int, str], ...]
    codes: str
    ref_protein: str
    var_protein: str
    var_dna: str
    protein_id: str
    regime: str
    wreck_type: str
    channel: str
    target: float
    is_wreck: bool
    is_missense: bool

    @property
    def n_edits(self) -> int:
        return len(self.edits)

    @property
    def width(self) -> int:
        return width_for(self.n_edits)


def generate_example(
    dna: str,
    n: int,
    regime: str,
    rng: random.Random,
    domains: Sequence[tuple[int, int]] = (),
) -> LadderExample | None:
    """Build ``n`` non-overlapping triples, or return None when ``dna`` cannot.

    ``silent`` keeps the translation identical, so it needs one synonymous
    codon per triple. That tops out near the codon count, which is at most
    1,024, and the 2,048 band therefore has no silent rows. Every other
    regime can use one triple per base.
    """
    if regime not in REGIMES:
        raise ValueError(f"regime must be one of {REGIMES}, got {regime!r}")
    dna = dna.upper().replace("U", "T")
    if n < 1 or n > len(dna) or any(base not in "ACGT" for base in dna):
        return None
    if regime == "silent" and _synonymous_sites(dna) < n:
        return None

    occupied: set[int] = set()
    blocked: set[int] = set()
    edits: list[tuple[int, int, str]] = []
    syn, mis = _site_maps(dna)
    protein = coding_protein(dna)
    if len(protein) < 20:
        return None

    if not _place_key(dna, regime, rng, domains, protein, occupied, blocked, edits):
        return None
    if not _fill(dna, n - len(edits), regime, rng, occupied, blocked, edits, syn, mis):
        return None
    edits.sort(key=lambda item: item[0])
    if len(edits) != n:
        return None
    codes = canonical_codes(edits)
    try:
        parsed = parse_codes(codes)
        validate_edits(parsed, len(dna))
    except MutCodeError:
        return None
    variant_dna = apply_edits(dna, parsed)
    reference = coding_protein(dna)
    variant = coding_protein(variant_dna)
    if not reference or not variant:
        return None
    if regime == "silent" and reference != variant:
        return None
    if regime != "silent" and reference == variant:
        return None
    label = _label(reference, variant, dna, variant_dna, domains)
    if regime == "silent" and label.wreck_type != "identity":
        return None
    if regime == "missense" and not label.is_missense:
        return None
    return LadderExample(
        edits=tuple(edits),
        codes=codes,
        ref_protein=reference,
        var_protein=variant,
        var_dna=variant_dna,
        protein_id=protein_id(reference),
        regime=regime,
        wreck_type=label.wreck_type,
        channel=label.channel,
        target=label.target,
        is_wreck=label.is_wreck,
        is_missense=label.is_missense,
    )


@dataclass(frozen=True, slots=True)
class _Label:
    target: float
    channel: str
    wreck_type: str
    is_wreck: bool
    is_missense: bool


def coding_protein(dna: str) -> str:
    """Translation the teacher and the reference reader both see, stop removed."""
    from plmlof.gbff import MAX_AA

    return translate_dna(dna, to_stop=True).replace("*", "")[:MAX_AA]


def _site_maps(dna: str) -> tuple[dict[int, list[str]], dict[int, list[str]]]:
    """Position → alt bases that keep the amino acid, and alts that change it."""
    synonymous: dict[int, list[str]] = {}
    missense: dict[int, list[str]] = {}
    usable = len(dna) - len(dna) % 3
    for start in range(0, usable, 3):
        codon = dna[start : start + 3]
        amino = translate_codon(codon)
        if amino == "*":
            continue
        for offset in range(3):
            keep: list[str] = []
            change: list[str] = []
            for base in "ACGT":
                if base == codon[offset]:
                    continue
                trial = codon[:offset] + base + codon[offset + 1 :]
                got = translate_codon(trial)
                if got == amino:
                    keep.append(base)
                elif got != "*":
                    change.append(base)
            pos = start + offset
            if keep:
                synonymous[pos] = keep
            if change:
                missense[pos] = change
    return synonymous, missense


def _synonymous_sites(dna: str) -> int:
    """How many triples a silent list can spend: one per codon that has a synonym."""
    usable = len(dna) - len(dna) % 3
    count = 0
    for start in range(0, usable, 3):
        codon = dna[start : start + 3]
        amino = translate_codon(codon)
        if amino == "*":
            continue
        for offset in range(3):
            for base in "ACGT":
                if base == codon[offset]:
                    continue
                if translate_codon(codon[:offset] + base + codon[offset + 1 :]) == amino:
                    count += 1
                    break
            else:
                continue
            break
    return count


def _geometry(pos: int, protein_len: int, domains: Sequence[tuple[int, int]]) -> str:
    amino = pos // 3 + 1
    if amino > protein_len:
        return "tail"
    if domains:
        return classify_position(amino, domains)
    if in_c_terminal_tail(amino, protein_len, ()):
        return "unknown_tail"
    return "unknown_early"


def _zone_positions(
    dna: str,
    protein_len: int,
    domains: Sequence[tuple[int, int]],
    zone: str,
) -> list[int]:
    positions = []
    for pos in range(len(dna)):
        geom = _geometry(pos, protein_len, domains)
        tail = geom in {"tail", "unknown_tail"}
        if zone == "tail" and tail:
            positions.append(pos)
        elif zone == "body" and not tail:
            positions.append(pos)
    return positions


def _block(occupied: set[int], blocked: set[int], start: int, length: int) -> None:
    span = max(length, 1)
    for pos in range(start, start + span):
        occupied.add(pos)
    blocked.add((start // 3) * 3)


def _place_key(
    dna: str,
    regime: str,
    rng: random.Random,
    domains: Sequence[tuple[int, int]],
    protein: str,
    occupied: set[int],
    blocked: set[int],
    edits: list[tuple[int, int, str]],
) -> bool:
    """Put the one event that decides the label. Filler triples come afterwards."""
    if regime in {"silent", "missense"}:
        return True
    if regime == "mixed":
        kind = rng.choice(("frameshift", "in_frame", "substitutions"))
        if kind == "substitutions":
            return True
        zone = "tail" if rng.random() < 0.5 else "body"
    elif regime == "frameshift":
        kind = "frameshift"
        zone = "tail" if rng.random() < 0.5 else "body"
    else:
        kind = "in_frame"
        zone = "tail" if regime == "tail" else "body"
    if kind == "frameshift":
        return _place_frameshift(dna, protein, domains, zone, rng, occupied, blocked, edits)
    return _place_in_frame(dna, protein, domains, zone, rng, occupied, blocked, edits)


def _place_frameshift(
    dna: str,
    protein: str,
    domains: Sequence[tuple[int, int]],
    zone: str,
    rng: random.Random,
    occupied: set[int],
    blocked: set[int],
    edits: list[tuple[int, int, str]],
) -> bool:
    positions = [pos for pos in _zone_positions(dna, len(protein), domains, zone) if pos not in occupied]
    if not positions:
        return False
    pos = rng.choice(positions)
    if rng.random() < 0.5:
        edits.append((pos, 1, ""))
        _block(occupied, blocked, pos, 1)
    else:
        edits.append((pos, 0, rng.choice("ACGT")))
        _block(occupied, blocked, pos, 0)
    return True


def _place_in_frame(
    dna: str,
    protein: str,
    domains: Sequence[tuple[int, int]],
    zone: str,
    rng: random.Random,
    occupied: set[int],
    blocked: set[int],
    edits: list[tuple[int, int, str]],
) -> bool:
    positions = _zone_positions(dna, len(protein), domains, zone)
    stops = [item for item in _stop_snps(dna) if item[0] in set(positions) and item[0] not in occupied]
    if stops and rng.random() < 0.7:
        pos, base = rng.choice(stops)
        edits.append((pos, 1, base))
        _block(occupied, blocked, (pos // 3) * 3, 3)
        return True
    codon_starts = []
    seen: set[int] = set()
    for pos in positions:
        start = (pos // 3) * 3
        if start in seen or start + 3 > len(dna):
            continue
        seen.add(start)
        if any(base in occupied for base in range(start, start + 3)):
            continue
        if translate_codon(dna[start : start + 3]) == "*":
            continue
        codon_starts.append(start)
    if not codon_starts:
        return False
    start = rng.choice(codon_starts)
    edits.append((start, 3, ""))
    _block(occupied, blocked, start, 3)
    return True


def _stop_snps(dna: str) -> list[tuple[int, str]]:
    """One single-base conversion of each sense codon into a stop, when one exists."""
    found = []
    usable = len(dna) - len(dna) % 3
    for start in range(0, usable, 3):
        codon = dna[start : start + 3]
        if translate_codon(codon) == "*":
            continue
        for offset in range(3):
            for base in "ACGT":
                if base == codon[offset]:
                    continue
                trial = codon[:offset] + base + codon[offset + 1 :]
                if translate_codon(trial) == "*":
                    found.append((start + offset, base))
                    break
            else:
                continue
            break
    return found


def _take(
    dna: str,
    want: int,
    rng: random.Random,
    occupied: set[int],
    blocked: set[int],
    edits: list[tuple[int, int, str]],
    table: dict[int, list[str]] | None,
    *,
    one_per_codon: bool,
) -> int:
    """Append up to ``want`` single-base triples. Returns how many were added."""
    if want <= 0:
        return 0
    pool = [pos for pos in range(len(dna)) if pos not in occupied and (table is None or pos in table)]
    rng.shuffle(pool)
    used_codons: set[int] = set()
    placed = 0
    for pos in pool:
        codon = (pos // 3) * 3
        if codon in blocked:
            continue
        if one_per_codon and codon in used_codons:
            continue
        if table is None:
            alts = [base for base in "ACGT" if base != dna[pos]]
        else:
            alts = table[pos]
        if not alts:
            continue
        edits.append((pos, 1, rng.choice(alts)))
        occupied.add(pos)
        used_codons.add(codon)
        placed += 1
        if placed == want:
            break
    return placed


def _fill(
    dna: str,
    need: int,
    regime: str,
    rng: random.Random,
    occupied: set[int],
    blocked: set[int],
    edits: list[tuple[int, int, str]],
    synonymous: dict[int, list[str]],
    missense: dict[int, list[str]],
) -> bool:
    if need < 0:
        return False
    if need == 0:
        return True
    # One change per codon for silent and missense, so the codon table still
    # describes that change. Wreck lists spend synonymous codons first and
    # only then borrow a second base, which is how a 2,048-list fits in a
    # gene of about 700 residues.
    if regime in {"silent", "missense"}:
        table = synonymous if regime == "silent" else missense
        return _take(dna, need, rng, occupied, blocked, edits, table, one_per_codon=True) == need
    placed = _take(dna, need, rng, occupied, blocked, edits, synonymous, one_per_codon=True)
    if placed == need:
        return True
    placed += _take(dna, need - placed, rng, occupied, blocked, edits, None, one_per_codon=False)
    return placed == need


def _label(
    reference: str,
    variant: str,
    ref_dna: str,
    var_dna: str,
    domains: Sequence[tuple[int, int]],
) -> _Label:
    """Domain prior of the finished protein. Substitution lists stay at 0."""
    if reference == variant and (len(var_dna) - len(ref_dna)) % 3 == 0:
        return _Label(0.0, "wt", "identity", False, False)
    frameshift = (len(var_dna) - len(ref_dna)) % 3 != 0
    if frameshift:
        return _wreck_label("frameshift", reference, variant, domains)
    if len(variant) == len(reference):
        return _Label(0.0, "missense_neg", "missense", False, True)
    if len(var_dna) == len(ref_dna) and len(variant) < len(reference):
        return _wreck_label("stop", reference, variant, domains)
    return _wreck_label("indel", reference, variant, domains)


def _wreck_label(
    event: str,
    reference: str,
    variant: str,
    domains: Sequence[tuple[int, int]],
) -> _Label:
    first = _first_residue(reference, variant)
    last = first if event in {"stop", "frameshift"} else max(first, min(len(reference), first + abs(len(reference) - len(variant))))
    score, geom = lof_prior(event, first, len(reference), domains, last_affected=last)
    if event == "frameshift":
        wreck_type = "frameshift_tail" if geom in {"tail", "unknown_tail"} else "frameshift_in_domain"
    elif event == "stop":
        wreck_type = "stop_tail" if geom in {"tail", "unknown_tail"} else "stop_in_domain"
    else:
        wreck_type = "indel_tail" if geom in {"tail", "unknown_tail"} else "indel_in_domain"
    channel = channel_for_lof(score, wreck_type, None)
    return _Label(float(score), channel, wreck_type, score >= SURE_MIN, False)


def _first_residue(reference: str, variant: str) -> int:
    """1-based index of the first amino acid that is not the reference.

    Synonymous filler triples change the DNA and must not move this index.
    A truncation reports the first residue that is no longer translated.
    """
    limit = min(len(reference), len(variant))
    index = 0
    while index < limit and reference[index] == variant[index]:
        index += 1
    return index + 1
