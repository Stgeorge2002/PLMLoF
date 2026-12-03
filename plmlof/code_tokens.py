"""MutCode and protein-diff edits as fixed tensors.

The student never sees the reconstructed sample protein. Each edit is a
numeric description plus three short symbol strings: the inserted text,
the deleted reference text, and a window of the reference centred on
``start``. Empty code lists stay empty so an unchanged gene has no edit
tokens. Lengths above the caps are kept in ``n_edits`` and dropped from
the token axis, earliest edits first.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass

import torch

# One model per width. A gene is scored by the smallest width that holds its list.
EDIT_WIDTHS = (16, 32, 64, 128, 256, 512, 1024, 2048)
MAX_EDITS = EDIT_WIDTHS[-1]
INSERT_LEN = 12
DELETE_LEN = 12
WINDOW = 21  # odd; edit start sits in the middle when the reference allows it
REF_MAX_LEN = 1024  # same cap ESM2 used; the reference reader sees this prefix

# start_frac, del_frac, ins_frac, delta_frac, frameshift, codon_aligned, op/5, alphabet
NUMERIC_DIM = 8

PAD_ID = 0
UNK_ID = 1
DNA_BASE = 2
PROT_BASE = 32
VOCAB_SIZE = 64

_DNA = "ACGTNRYSWKMBDHV"
_PROT = "ACDEFGHIKLMNPQRSTVWY*X"
DNA_TO_ID = {base: DNA_BASE + i for i, base in enumerate(_DNA)}
PROT_TO_ID = {aa: PROT_BASE + i for i, aa in enumerate(_PROT)}

OP_SNP = 1
OP_MNP = 2
OP_INS = 3
OP_DEL = 4
OP_COMPLEX = 5

ALPHABET_DNA = 0
ALPHABET_AA = 1


def width_for(n_edits: int) -> int:
    """Smallest ladder width that can hold this many triples. Empty lists use 16."""
    count = max(int(n_edits), 1)
    for width in EDIT_WIDTHS:
        if count <= width:
            return width
    return MAX_EDITS


@dataclass(frozen=True, slots=True)
class CodeFeatures:
    """One gene, padded to ``MAX_EDITS``."""

    edit_num: torch.Tensor  # [E, NUMERIC_DIM]
    edit_mask: torch.Tensor  # [E] True where an edit is present
    inserted_ids: torch.Tensor  # [E, INSERT_LEN]
    deleted_ids: torch.Tensor  # [E, DELETE_LEN]
    window_ids: torch.Tensor  # [E, WINDOW]
    n_edits: torch.Tensor  # scalar long, count before the cap
    alphabet: int


def encode_chain(sequence: str, *, alphabet: str, max_length: int = REF_MAX_LEN) -> torch.Tensor:
    """Token ids for one chain, right-padded to ``max_length``.

    The reference reader always consumes protein, including when the caller
    holds DNA: translate first, then call this with ``alphabet="aa"``. Pad id
    0 is the only mask. No real residue uses 0.
    """
    if max_length < 1:
        raise ValueError(f"max_length must be positive, got {max_length}")
    try:
        alphabet_id = {"dna": ALPHABET_DNA, "aa": ALPHABET_AA}[alphabet]
    except KeyError as exc:
        raise ValueError("alphabet must be 'dna' or 'aa'") from exc
    text = sequence.replace("*", "")[:max_length]
    if not text:
        raise ValueError("reference sequence is empty")
    ids = [symbol_id(char, alphabet_id) for char in text]
    out = torch.zeros(max_length, dtype=torch.long)
    out[: len(ids)] = torch.tensor(ids, dtype=torch.long)
    return out


def symbol_id(char: str, alphabet: int) -> int:
    """Map one residue or base. Unknown symbols become UNK, not a crash."""
    if alphabet == ALPHABET_DNA:
        return DNA_TO_ID.get(char.upper(), UNK_ID)
    if alphabet == ALPHABET_AA:
        return PROT_TO_ID.get(char.upper(), UNK_ID)
    raise ValueError(f"alphabet must be dna ({ALPHABET_DNA}) or aa ({ALPHABET_AA})")


def diff_sequences(reference: str, variant: str) -> list[tuple[int, int, str]]:
    """Lossless ``[start, delete_length, inserted]`` diff, reference coordinates.

    Identical strings yield ``[]``. Opcodes stay in start order and do not
    overlap, so they satisfy the same reconstruction rule as MutCode.
    """
    if reference == variant:
        return []
    matcher = difflib.SequenceMatcher(a=reference, b=variant, autojunk=False)
    edits: list[tuple[int, int, str]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        edits.append((i1, i2 - i1, variant[j1:j2]))
    return edits


def apply_triples(reference: str, edits: list[tuple[int, int, str]]) -> str:
    """Apply ordered non-overlapping triples. Used to check protein diffs."""
    cursor = 0
    parts: list[str] = []
    for start, delete_length, inserted in edits:
        parts.append(reference[cursor:start])
        parts.append(inserted)
        cursor = start + delete_length
    parts.append(reference[cursor:])
    return "".join(parts)


def _as_triples(edits: list) -> list[tuple[int, int, str]]:
    triples: list[tuple[int, int, str]] = []
    for edit in edits:
        if isinstance(edit, tuple):
            start, delete_length, inserted = edit
        else:
            start = edit.start
            delete_length = edit.delete_length
            inserted = edit.inserted
        triples.append((int(start), int(delete_length), str(inserted)))
    triples.sort(key=lambda item: item[0])
    return triples


def _check_edits(reference_length: int, edits: list[tuple[int, int, str]]) -> None:
    previous_end = 0
    for index, (start, delete_length, _inserted) in enumerate(edits):
        if start < 0 or delete_length < 0:
            raise ValueError(f"edit {index} has a negative field")
        if start < previous_end:
            raise ValueError(f"edit {index} overlaps or is out of order")
        if start + delete_length > reference_length:
            raise ValueError(
                f"edit {index} [{start}, {start + delete_length}) "
                f"past reference end {reference_length}"
            )
        previous_end = start + delete_length


def _op_code(delete_length: int, inserted: str) -> int:
    inserted_length = len(inserted)
    if delete_length == 1 and inserted_length == 1:
        return OP_SNP
    if delete_length == inserted_length and delete_length > 1:
        return OP_MNP
    if delete_length == 0 and inserted_length > 0:
        return OP_INS
    if inserted_length == 0 and delete_length > 0:
        return OP_DEL
    return OP_COMPLEX


def _encode_text(text: str, width: int, alphabet: int) -> list[int]:
    ids = [symbol_id(char, alphabet) for char in text[:width]]
    if len(ids) < width:
        ids.extend([PAD_ID] * (width - len(ids)))
    return ids


def _window_ids(reference: str, start: int, alphabet: int) -> list[int]:
    half = WINDOW // 2
    ids: list[int] = []
    for index in range(start - half, start - half + WINDOW):
        if index < 0 or index >= len(reference):
            ids.append(PAD_ID)
        else:
            ids.append(symbol_id(reference[index], alphabet))
    return ids


def featurize(
    reference: str,
    edits: list,
    *,
    alphabet: str,
    max_edits: int | None = None,
) -> CodeFeatures:
    """Pad one edit list into the tensors the encoder consumes.

    ``alphabet`` is ``dna`` for MutCode nucleotides and ``aa`` for a
    protein diff. Frameshift and codon alignment are DNA properties;
    protein edits are marked in-frame so the same numeric layout serves both.
    """
    if not reference:
        raise ValueError("reference sequence is empty")
    alphabet_id = {"dna": ALPHABET_DNA, "aa": ALPHABET_AA}[alphabet]
    triples = _as_triples(edits)
    _check_edits(len(reference), triples)
    width = width_for(len(triples)) if max_edits is None else int(max_edits)
    if width not in EDIT_WIDTHS:
        raise ValueError(f"edit width must be one of {EDIT_WIDTHS}, got {width}")
    kept = triples[:width]

    edit_num = torch.zeros(width, NUMERIC_DIM, dtype=torch.float32)
    edit_mask = torch.zeros(width, dtype=torch.bool)
    inserted_ids = torch.zeros(width, INSERT_LEN, dtype=torch.long)
    deleted_ids = torch.zeros(width, DELETE_LEN, dtype=torch.long)
    window_ids = torch.zeros(width, WINDOW, dtype=torch.long)
    ref_len = float(len(reference))

    for slot, (start, delete_length, inserted) in enumerate(kept):
        deleted = reference[start : start + delete_length]
        if alphabet_id == ALPHABET_DNA:
            length_delta = len(inserted) - delete_length
            frameshift = float(length_delta % 3 != 0)
            codon_aligned = float(
                start % 3 == 0 and delete_length % 3 == 0 and len(inserted) % 3 == 0
            )
        else:
            frameshift = 0.0
            codon_aligned = 1.0
        edit_num[slot, 0] = start / ref_len
        edit_num[slot, 1] = delete_length / ref_len
        edit_num[slot, 2] = len(inserted) / ref_len
        edit_num[slot, 3] = (len(inserted) - delete_length) / ref_len
        edit_num[slot, 4] = frameshift
        edit_num[slot, 5] = codon_aligned
        edit_num[slot, 6] = _op_code(delete_length, inserted) / 5.0
        edit_num[slot, 7] = float(alphabet_id)
        edit_mask[slot] = True
        inserted_ids[slot] = torch.tensor(_encode_text(inserted, INSERT_LEN, alphabet_id))
        deleted_ids[slot] = torch.tensor(_encode_text(deleted, DELETE_LEN, alphabet_id))
        window_ids[slot] = torch.tensor(_window_ids(reference, start, alphabet_id))

    return CodeFeatures(
        edit_num=edit_num,
        edit_mask=edit_mask,
        inserted_ids=inserted_ids,
        deleted_ids=deleted_ids,
        window_ids=window_ids,
        n_edits=torch.tensor(len(triples), dtype=torch.long),
        alphabet=alphabet_id,
    )
