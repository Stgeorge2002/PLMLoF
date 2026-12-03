"""Ladder lists: width selection, silent codons, and a frameshift that is not first."""

from __future__ import annotations

import random

from plmlof.code_tokens import width_for
from plmlof.ladder_codes import band, choose_width, generate_example
from plmlof.mutcode import apply_edits, parse_codes, validate_edits
from plmlof.utils.sequence_utils import translate_dna


def _gene(codons: int) -> str:
    """Alanine CDS plus a stop. Every codon has a synonymous third-base change."""
    return "GCT" * codons + "TAA"


def test_long_gene_is_offered_to_the_widest_open_band():
    counts = {16: 0, 32: 0, 64: 0, 128: 0, 256: 0, 512: 0, 1024: 0, 2048: 0}
    species = {width: {} for width in counts}
    # 800 codons is 2,400 bases, enough for the 2,048 band (1,025 triples).
    chosen = choose_width(2400, counts, "Escherichia coli", species, per_width=10, max_per_species=2)
    assert chosen == 2048
    counts[2048] = 10
    chosen = choose_width(2400, counts, "Escherichia coli", species, per_width=10, max_per_species=2)
    assert chosen == 1024


def test_short_gene_cannot_enter_the_2048_band():
    counts = {width: 0 for width in (16, 32, 64, 128, 256, 512, 1024, 2048)}
    species = {width: {} for width in counts}
    chosen = choose_width(300, counts, "Bacillus subtilis", species, per_width=10, max_per_species=5)
    low, _high = band(chosen)
    assert low <= 300
    assert chosen < 2048


def test_silent_list_keeps_the_protein_and_lands_in_its_width():
    dna = _gene(80)
    example = generate_example(dna, 40, "silent", random.Random(1))
    assert example is not None
    assert example.n_edits == 40
    assert example.width == width_for(40)
    assert example.ref_protein == example.var_protein
    assert example.target == 0.0
    assert example.channel == "wt"
    validate_edits(parse_codes(example.codes), len(dna))
    assert apply_edits(dna, example.edits) == example.var_dna


def test_frameshift_is_one_triple_and_can_sit_past_the_first_slot():
    dna = _gene(200)
    domains = [(1, 120)]
    late = []
    for seed in range(30):
        example = generate_example(dna, 48, "frameshift", random.Random(seed), domains)
        assert example is not None
        shifted = [
            index
            for index, (start, delete, inserted) in enumerate(example.edits)
            if (len(inserted) - delete) % 3 != 0
        ]
        assert len(shifted) == 1
        assert example.var_protein != example.ref_protein
        assert (len(example.var_dna) - len(dna)) % 3 != 0
        protein = translate_dna(dna, to_stop=True).replace("*", "")
        assert protein == example.ref_protein
        if shifted[0] > 0:
            late.append(shifted[0])
    assert late, "a frameshift landed in slot 0 on every seed"
    assert max(late) > 1


def test_a_long_cds_fills_the_2048_band():
    example = generate_example(_gene(800), 1100, "frameshift", random.Random(0))
    assert example is not None
    assert example.n_edits == 1100
    assert example.width == 2048
    assert example.ref_protein != example.var_protein


def test_domain_stop_scores_above_a_tail_stop():
    dna = "TTA" * 300 + "TAA"
    domains = [(1, 200)]
    body = None
    tail = None
    for seed in range(80):
        made = generate_example(dna, 24, "domain", random.Random(seed), domains)
        if made is not None and made.wreck_type == "stop_in_domain" and made.is_wreck:
            body = made
            break
    for seed in range(40):
        made = generate_example(dna, 24, "tail", random.Random(seed), domains)
        if made is not None and made.wreck_type == "stop_tail":
            tail = made
            break
    assert body is not None and tail is not None
    assert body.target > tail.target
    assert body.is_wreck
    assert not tail.is_wreck
