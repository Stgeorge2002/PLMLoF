"""Code student: edit tokens, cache, one training step, predict reload."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from plmlof.code_data import (
    CodeCacheDataset,
    assign_splits,
    canonical_codes,
    collate_code_batch,
    dedup_rows,
    dedup_weight,
    iter_code_table,
    row_from_dna_codes,
    row_from_proteins,
    rows_to_cache,
    save_ref_store,
    split_name,
)
from plmlof.code_model import CodeStudent, CodeTrainer, load_code_students
from plmlof.code_predict import score_codes
from plmlof.code_tokens import apply_triples, diff_sequences, encode_chain, featurize
from plmlof.mutcode import parse_codes, sha256_seq


REF = "ACGTACGTACGTACGTACGTACGTACGTACGTACG"
CODES = '[[12,1,"T"],[20,0,"AC"],[30,3,""]]'


def test_protein_diff_roundtrip():
    reference = "MKTLLIL"
    variant = "MKALLILG"
    edits = diff_sequences(reference, variant)
    assert apply_triples(reference, edits) == variant
    assert diff_sequences(reference, reference) == []


def test_dna_features_match_the_edit_list():
    features = featurize(REF, parse_codes(CODES), alphabet="dna")
    assert int(features.n_edits) == 3
    assert int(features.edit_mask.sum()) == 3
    # Insertion of two bases is a frameshift. Column 4 is the frameshift flag.
    assert features.edit_num[1, 4].item() == 1.0
    # Deletion of 3 at a codon boundary is in frame.
    assert features.edit_num[2, 4].item() == 0.0
    assert features.edit_num[2, 5].item() == 1.0


def test_identity_has_no_edit_tokens():
    features = featurize("ACGTACGT", [], alphabet="dna")
    assert int(features.n_edits) == 0
    assert not bool(features.edit_mask.any())


def test_encoder_identity_and_edit_are_finite():
    torch.manual_seed(0)
    net = CodeStudent(hidden_size=16, d_model=32, n_layers=1, n_heads=4, head_hidden=8)
    identity = featurize("ACGTACGTACGT", [], alphabet="dna")
    edited = featurize("ACGTACGTACGT", [(2, 1, "T")], alphabet="dna")

    def batch(features):
        return {
            "edit_num": features.edit_num.unsqueeze(0),
            "edit_mask": features.edit_mask.unsqueeze(0),
            "inserted_ids": features.inserted_ids.unsqueeze(0),
            "deleted_ids": features.deleted_ids.unsqueeze(0),
            "window_ids": features.window_ids.unsqueeze(0),
            "n_edits": features.n_edits.unsqueeze(0),
            "ref_mean": torch.zeros(1, 16),
            "ref_max": torch.zeros(1, 16),
            "nucleotide_features": torch.zeros(1, 12),
        }

    for features in (identity, edited):
        score = net.score(batch(features))
        assert score.shape == (1,)
        assert torch.isfinite(score).all()
        assert 0.0 < float(score.detach()) < 1.0
    names = [name for name, _ in net.named_parameters()]
    assert names.count("head_net.head.mlp.0.weight") == 1
    assert not any(name.startswith("head.") for name in names)


def test_numeric_only_ignores_symbols():
    torch.manual_seed(0)
    net = CodeStudent(hidden_size=16, d_model=32, n_layers=1, n_heads=4, head_hidden=8, use_symbols=False)
    net.eval()
    features = featurize("ACGTACGT", [(1, 1, "G")], alphabet="dna")
    base = {
        "edit_num": features.edit_num.unsqueeze(0),
        "edit_mask": features.edit_mask.unsqueeze(0),
        "inserted_ids": features.inserted_ids.unsqueeze(0),
        "deleted_ids": features.deleted_ids.unsqueeze(0),
        "window_ids": features.window_ids.unsqueeze(0),
        "n_edits": features.n_edits.unsqueeze(0),
    }
    mean_a, max_a = net.encoder(
        base["edit_num"], base["edit_mask"], base["inserted_ids"], base["deleted_ids"], base["window_ids"], base["n_edits"],
    )
    scrambled = base["inserted_ids"].clone()
    scrambled.fill_(4)
    mean_b, max_b = net.encoder(
        base["edit_num"], base["edit_mask"], scrambled, base["deleted_ids"], base["window_ids"], base["n_edits"],
    )
    assert torch.equal(mean_a, mean_b)
    assert torch.equal(max_a, max_b)


def test_dedup_and_split():
    assert dedup_weight(1, 1.0) == 1.0
    assert dedup_weight(1000, 1.0) == 5.0
    reference = "MKTLLILAAAA"
    rows = []
    for _ in range(3):
        rows.append(
            row_from_proteins(
                reference, "MKTLLILAAAA", gene="g1", target=0.0, ref_mean=torch.zeros(4), ref_max=torch.ones(4),
            )
        )
    rows.append(
        row_from_proteins(
            reference, "MKTLLILAAAG", gene="g1", target=0.4, soft_target=0.5,
            is_missense=True, ref_mean=torch.zeros(4), ref_max=torch.ones(4),
        )
    )
    # The identity rows have no soft target. Give them one so the cache can mix.
    for row in rows[:3]:
        row["soft_target"] = 0.0
    collapsed = dedup_rows(rows)
    assert len(collapsed) == 2
    identity = next(row for row in collapsed if row["codes"] == "[]")
    assert identity["n_samples"] == 3
    assert identity["sample_weight"] > 1.0
    assign_splits(collapsed, "edit", seed=1)
    again = split_name("g1", collapsed[0]["codes"], "edit", seed=1)
    assert again == collapsed[0]["split"]
    assert canonical_codes([(1, 1, "G")]) == "[[1,1,\"G\"]]"


def test_train_and_reload(tmp_path: Path):
    torch.manual_seed(0)
    hidden = 16
    rows = []
    for index, (variant, target, wreck, miss) in enumerate(
        [
            ("MKTLLIL", 0.0, False, False),
            ("MKTLLIA", 0.2, False, True),
            ("MKTLLI", 0.9, True, False),
            ("MKALLIL", 0.3, False, True),
            ("MKTLLILG", 0.15, False, False),
            ("MKTALIL", 0.25, False, True),
        ]
    ):
        # Force a val row and a train row by writing the split after dedup is skipped.
        row = row_from_proteins(
            "MKTLLIL",
            variant,
            gene=f"g{index}",
            target=target,
            soft_target=target,
            is_wreck=wreck,
            is_missense=miss,
            ref_mean=torch.randn(hidden),
            ref_max=torch.randn(hidden),
            teacher_var_mean=torch.randn(hidden),
            teacher_var_max=torch.randn(hidden),
        )
        rows.append(row)
    for row, name in zip(rows, ["train", "train", "train", "train", "val", "val"]):
        row["split"] = name
    cache = rows_to_cache(rows, mask_leak=False, hidden_size=hidden)
    path = tmp_path / "codes.pt"
    torch.save(cache, path)
    train_ds = CodeCacheDataset(path, split="train")
    val_ds = CodeCacheDataset(path, split="val")
    net = CodeStudent(hidden_size=hidden, d_model=32, n_layers=1, n_heads=4, head_hidden=8, encoder_dropout=0.0, dropout=0.0)
    trainer = CodeTrainer(
        net,
        DataLoader(train_ds, batch_size=4, shuffle=True, collate_fn=collate_code_batch),
        DataLoader(val_ds, batch_size=4, shuffle=False, collate_fn=collate_code_batch),
        device="cpu",
        output_dir=tmp_path / "seed0",
        distill_alpha=1.0,
        embed_loss_weight=0.1,
        seed=0,
    )
    trainer.model_config["mask_leak"] = False
    trainer.train(max_epochs=1, learning_rate=1e-3, patience=2, warmup_ratio=0.0)
    checkpoint = tmp_path / "seed0" / "checkpoints" / "model_best.pt"
    assert checkpoint.is_file()
    loaded = load_code_students(tmp_path, torch.device("cpu"))
    assert len(loaded) == 1
    batch = collate_code_batch([train_ds[0]])
    score = loaded[0].score(batch)
    assert score.shape == (1,)
    assert torch.isfinite(score).all()


def test_predict_identity_and_snp(tmp_path: Path):
    torch.manual_seed(0)
    hidden = 16
    gene = "geneA"
    reference = "ATGGCTTAA"
    fasta = tmp_path / "ref.fa"
    fasta.write_text(f">{gene}\n{reference}\n")
    save_ref_store(
        tmp_path / "store.pt",
        {gene: (torch.randn(hidden), torch.randn(hidden))},
    )
    table = tmp_path / "codes.tsv"
    table.write_text(
        "gene\tsample\tcodes\treference_sha256\ttarget_sha256\n"
        f"{gene}\ts1\t[]\t{sha256_seq(reference)}\t{sha256_seq(reference)}\n"
        f"{gene}\ts2\t[[3,1,\"A\"]]\t{sha256_seq(reference)}\t\n"
    )
    # A checkpoint the predictor can load. One step is enough; scores only need to be finite.
    row = row_from_dna_codes(
        reference, "[]", gene=gene, target=0.0, soft_target=0.0,
        ref_mean=torch.zeros(hidden), ref_max=torch.zeros(hidden),
    )
    other = row_from_dna_codes(
        reference, '[[3,1,"A"]]', gene=gene, target=0.4, soft_target=0.4,
        is_missense=True, ref_mean=torch.zeros(hidden), ref_max=torch.zeros(hidden),
    )
    for item, name in ((row, "train"), (other, "val")):
        item["split"] = name
    # val and train both need a second sibling so the loader is non-empty after a real split,
    # but here splits are written directly.
    row2 = row_from_dna_codes(
        reference, '[[6,1,"C"]]', gene=gene, target=0.2, soft_target=0.2,
        ref_mean=torch.randn(hidden), ref_max=torch.randn(hidden),
    )
    row2["split"] = "train"
    other2 = row_from_dna_codes(
        reference, '[[6,1,"G"]]', gene=gene, target=0.3, soft_target=0.3,
        ref_mean=torch.randn(hidden), ref_max=torch.randn(hidden),
    )
    other2["split"] = "val"
    cache = rows_to_cache([row, row2, other, other2], mask_leak=False, hidden_size=hidden)
    cache_path = tmp_path / "cache.pt"
    torch.save(cache, cache_path)
    net = CodeStudent(hidden_size=hidden, d_model=32, n_layers=1, n_heads=4, head_hidden=8, dropout=0.0, encoder_dropout=0.0)
    trainer = CodeTrainer(
        net,
        DataLoader(CodeCacheDataset(cache_path, "train"), batch_size=2, collate_fn=collate_code_batch),
        DataLoader(CodeCacheDataset(cache_path, "val"), batch_size=2, collate_fn=collate_code_batch),
        device="cpu",
        output_dir=tmp_path / "model" / "seed0",
        distill_alpha=1.0,
        seed=0,
    )
    trainer.train(max_epochs=1, learning_rate=1e-3, patience=1, warmup_ratio=0.0)
    results = score_codes(table, fasta, tmp_path / "store.pt", tmp_path / "model", device=torch.device("cpu"))
    assert results[0]["route"] == "identity"
    assert results[0]["lof_score"] == "0.000000"
    assert results[0]["gene"] == "s1|geneA"
    assert results[1]["route"] == "model"
    assert 0.0 < float(results[1]["lof_score"]) < 1.0
    parsed = list(iter_code_table(table))
    assert parsed[1]["codes"] == '[[3,1,"A"]]'


def test_reference_sequence_changes_the_vector():
    torch.manual_seed(0)
    net = CodeStudent(
        hidden_size=16, d_model=32, n_layers=1, n_heads=4, head_hidden=8,
        encode_reference=True, ref_layers=1, ref_latents=4, ref_heads=4, dropout=0.0, encoder_dropout=0.0, ref_dropout=0.0,
    )
    net.eval()
    first, _ = net.reference(encode_chain("MKTLLILAAAA", alphabet="aa").unsqueeze(0))
    second, _ = net.reference(encode_chain("AAAAAAAAAAA", alphabet="aa").unsqueeze(0))
    assert first.shape == (1, 16)
    assert not torch.allclose(first, second)


def test_sequence_student_predicts_without_a_store(tmp_path: Path):
    torch.manual_seed(0)
    hidden = 16
    gene = "geneA"
    reference = "ATGGCTTAA"
    rows = []
    for codes, target, split in (
        ("[]", 0.0, "train"),
        ('[[6,1,"C"]]', 0.2, "train"),
        ('[[3,1,"A"]]', 0.4, "val"),
        ('[[6,1,"G"]]', 0.3, "val"),
    ):
        row = row_from_dna_codes(
            reference, codes, gene=gene, target=target, soft_target=target, encode_reference=True,
        )
        row["split"] = split
        rows.append(row)
    cache = rows_to_cache(rows, mask_leak=False, hidden_size=hidden, encode_reference=True)
    assert "ref_mean" not in cache
    path = tmp_path / "cache.pt"
    torch.save(cache, path)
    net = CodeStudent(
        hidden_size=hidden, d_model=32, n_layers=1, n_heads=4, head_hidden=8,
        dropout=0.0, encoder_dropout=0.0, encode_reference=True, ref_layers=1, ref_latents=4, ref_dropout=0.0,
    )
    trainer = CodeTrainer(
        net,
        DataLoader(CodeCacheDataset(path, "train"), batch_size=2, collate_fn=collate_code_batch),
        DataLoader(CodeCacheDataset(path, "val"), batch_size=2, collate_fn=collate_code_batch),
        device="cpu",
        output_dir=tmp_path / "model" / "seed0",
        distill_alpha=1.0,
        seed=0,
    )
    trainer.train(max_epochs=1, learning_rate=1e-3, patience=1, warmup_ratio=0.0)
    fasta = tmp_path / "ref.fa"
    fasta.write_text(f">{gene}\n{reference}\n")
    table = tmp_path / "codes.tsv"
    table.write_text(
        "gene\tsample\tcodes\treference_sha256\ttarget_sha256\n"
        f"{gene}\ts1\t[]\t{sha256_seq(reference)}\t{sha256_seq(reference)}\n"
        f"{gene}\ts2\t[[3,1,\"A\"]]\t{sha256_seq(reference)}\t\n"
    )
    results = score_codes(table, fasta, None, tmp_path / "model", device=torch.device("cpu"))
    assert results[0]["route"] == "identity"
    assert results[0]["lof_score"] == "0.000000"
    assert results[1]["route"] == "model"
    assert 0.0 < float(results[1]["lof_score"]) < 1.0
    loaded = load_code_students(tmp_path / "model", torch.device("cpu"))
    assert loaded[0].encode_reference
