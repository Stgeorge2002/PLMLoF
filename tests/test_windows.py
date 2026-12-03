"""Long proteins are split into even pieces that fit the 1,024 cap."""

from plmlof.windows import edits_in_span, equal_spans, reference_windows, slice_pair


def test_twelve_hundred_residues_become_two_equal_halves():
    reference = "A" * 1200
    variant = "A" * 600 + "C" * 600
    pieces = slice_pair(reference, variant, limit=1024)
    assert [(len(ref), len(var)) for ref, var in pieces] == [(600, 600), (600, 600)]
    assert pieces[0] == ("A" * 600, "A" * 600)
    assert pieces[1][0] == "A" * 600
    assert "C" in pieces[1][1]


def test_short_pair_is_not_split():
    assert slice_pair("MKTA", "MRTA", limit=1024) == [("MKTA", "MRTA")]


def test_reference_windows_match_the_halves():
    windows = reference_windows("M" * 1200, "M" * 1190 + "CC" * 5, limit=1024)
    assert [(start, end) for start, end, _ref, _var in windows] == [(0, 600), (600, 1200)]


def test_edit_in_the_second_half_is_rebased():
    # 1,200 aa → DNA cut at base 1,800.
    local = edits_in_span([(1800, 1, "A"), (10, 1, "T")], 1800, 3600)
    assert local == [(0, 1, "A")]


def test_cut_keeps_more_than_three_codons_clear_of_a_deletion():
    # The even cut is residue 600 (base 1,800). This deletion covers that base.
    deletion = (1700, 300, "")
    reference = "A" * 1200
    windows = reference_windows(reference, reference, limit=1024, edits=[deletion])
    cut = windows[0][1]
    assert cut == 563
    assert (cut * 3) % 3 == 0
    assert 1700 - cut * 3 > 9
    local = edits_in_span([deletion], cut * 3, windows[1][1] * 3)
    assert local == [(1700 - cut * 3, 300, "")]
    assert edits_in_span([deletion], 0, cut * 3) == []


def test_a_point_mutation_pushes_the_cut_just_clear():
    windows = reference_windows("A" * 1200, "A" * 1200, limit=1024, edits=[(1800, 1, "T")])
    assert [(start, end) for start, end, _ref, _var in windows] == [(0, 596), (596, 1200)]
    assert 1800 - 596 * 3 > 9


def test_the_cut_sits_in_the_gap_between_codes():
    # Codes flank residue 600 and leave its codon clear by more than three codons.
    edits = [(1500, 1, "A"), (2100, 1, "T")]
    windows = reference_windows("A" * 1200, "A" * 1200, limit=1024, edits=edits)
    assert [(start, end) for start, end, _ref, _var in windows] == [(0, 600), (600, 1200)]


def test_a_deletion_wider_than_the_window_is_still_split_into_legal_pieces():
    # No codon boundary outside this deletion can keep both pieces ≤ 1,024.
    spans = equal_spans(1200, 1024, spans=[(100 * 3, 1100 * 3)])
    assert spans == [(0, 600), (600, 1200)]
    assert all(end - start <= 1024 for start, end in spans)


def test_span_count_grows_only_when_the_cap_is_exceeded():
    assert equal_spans(1024, 1024) == [(0, 1024)]
    assert equal_spans(1025, 1024) == [(0, 513), (513, 1025)]


def test_protein_deletion_moves_the_cut_just_clear():
    reference = "A" * 560 + "X" * 80 + "A" * 560
    variant = "A" * 1120
    pieces = slice_pair(reference, variant, limit=1024)
    assert pieces[0][0] == "A" * 556
    assert pieces[1][0] == "A" * 4 + "X" * 80 + "A" * 560
    assert pieces[0][1] == "A" * 556
    assert pieces[1][1] == "A" * 564
