"""Build and audit the bilingual SURT tokenizer from the frozen Train text."""

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import os
import shutil
import sys
import tempfile
import time
import uuid
import zipfile

import sentencepiece as spm
try:
    from streaming_asr.models.bilingual_tokenizer import (BilingualTokenizer, SPECIAL_IDS, BOUNDARY, check_reference,
        file_sha256, has_latin_letters, normalize_persian, read_local, require)
except ModuleNotFoundError:
    from bilingual_tokenizer import (BilingualTokenizer, SPECIAL_IDS, BOUNDARY, check_reference,
        file_sha256, has_latin_letters, normalize_persian, read_local, require)

GIB = 1024**3
GROUPS = ("FA-clean", "FA-noisy", "EN-clean", "EN-noisy")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def write_json(path, value):
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temp.write_bytes(canonical(value) + b"\n")
    os.replace(temp, path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def verify(path, expected):
    require(path.is_file() and file_sha256(path) == expected, f"Missing or altered input: {path.name}")


def verify_object(value, key):
    require(digest(canonical({k: v for k, v in value.items() if k != key})) == value[key], f"Invalid {key}")


def ensure_space(root, cfg):
    require(shutil.disk_usage(root).free >= int(cfg["reserve_gib"] * GIB), "Insufficient free space")


def discover_freeze(inputs, override, cfg):
    if override:
        candidates = [Path(override)]
    else:
        candidates = []
        for parent, directories, names in os.walk(inputs):
            directories[:] = [d for d in directories if d not in ("shards", "cv27-shards", "LibriSpeech", "review-batches", "source", "decisions", "PRIVATE-previews")]
            if "data-freeze.json" in names:
                candidates.append(Path(parent) / "data-freeze.json")
    matched = [path for path in candidates if path.is_file() and file_sha256(path) == cfg["data_freeze_report_sha256"]]
    require(matched, "Attach the final Notebook 41 output containing the pinned data-freeze.json")
    report_path = sorted(matched)[0]
    report = read_json(report_path)
    verify_object(report, "data_freeze_id")
    verify_object(report["training"], "freeze_id")
    require(report["data_freeze_id"] == cfg["data_freeze_id"] and report["train_freeze_id"] == cfg["train_freeze_id"]
            and report["manifests"] == cfg["manifest_sha256"] and report["global_split_frozen"] is True
            and report["ready_for_tokenizer"] is True and report["test_scored"] is False, "The verified data freeze is not ready")
    require(report["training"]["train_rows"] == cfg["expected_train_rows"] and
            report["training"]["unique_train_base_rows"] == cfg["expected_unique_train_base_rows"], "Unexpected frozen training coverage")
    panel_dir = report_path.parent
    train = panel_dir.parent / "PRIVATE-train.jsonl"
    dev, test = panel_dir / "PRIVATE-dev.jsonl", panel_dir / "PRIVATE-test.jsonl"
    for path in (train, dev, test):
        verify(path, cfg["manifest_sha256"][path.name])
    # Test is only byte-hashed to verify its identity. Its text is never parsed.
    return {"data_freeze_id": report["data_freeze_id"], "report": str(report_path), "train": str(train), "dev": str(dev),
            "test": str(test), "manifest_sha256": report["manifests"], "report_sha256": cfg["data_freeze_report_sha256"]}


def prepare_inputs(root, inputs, override, cfg, assets):
    source = discover_freeze(inputs, override, cfg)
    for group in ("english", "historical_persian"):
        for name, sha in cfg[group]["sha256"].items():
            verify(assets / group / name, sha)
    read_local(assets / "english", expected_size=cfg["english"]["size"], expected_type="UNIGRAM", normalizer="nmt_nfkc",
               disambiguation=cfg["english"]["disambiguation"])
    read_local(assets / "historical_persian", expected_size=cfg["historical_persian"]["size"], expected_type="BPE", normalizer="identity")
    write_json(root / "PRIVATE-inputs.json", source)
    print(f"Verified frozen Train ({cfg['expected_train_rows']:,} variants) and official English tokenizer", flush=True)
    print("Dev is reserved for post-fit coverage only; Test text has not been read.", flush=True)


def input_path(root, cfg, key):
    receipt = read_json(root / "PRIVATE-inputs.json")
    require(receipt["data_freeze_id"] == cfg["data_freeze_id"] and receipt["report_sha256"] == cfg["data_freeze_report_sha256"]
            and receipt["manifest_sha256"] == cfg["manifest_sha256"], "Input receipt differs from the frozen data pin")
    path = Path(receipt[key])
    verify(path, cfg["manifest_sha256"][path.name])
    return path


def check_row(row, split):
    require(row["split"] == split and row["language"] in ("fa", "en") and row["group"] in GROUPS,
            "Wrong split or language/group in a frozen reference")
    require(row["group"].startswith(row["language"].upper()+"-") and bool(row["base_id"]) and row["sample_rate"] == 16000
            and row["num_samples"] > 0, "Invalid frozen recording identity or audio metadata")
    text = row["text_normalized"]
    check_reference(text)
    require(bool(text) and "\n" not in text and "\r" not in text, "Empty or multiline reference")
    if row["language"] == "fa":
        require(text == normalize_persian(text), "Frozen Persian normalization differs from the audited rule")
    return text


def prepare_corpus(root, cfg):
    source = input_path(root, cfg, "train")
    corpus, receipt = root / "PRIVATE-persian-corpus.txt", root / "corpus-review.json"
    if receipt.is_file():
        info = read_json(receipt)
        require(info["data_freeze_id"] == cfg["data_freeze_id"] and info["train_manifest_sha256"] == cfg["manifest_sha256"][source.name],
                "Previous corpus receipt differs from this data freeze")
        verify(corpus, info["persian_corpus_sha256"])
        print("Reused verified private Persian corpus", flush=True)
        return
    start = time.monotonic()
    bases, sentences = {}, set()
    by_group, by_language, by_corpus = Counter(), Counter(), Counter()
    mixed_fa = 0
    rows = 0
    for row in records(source):
        text = check_row(row, "train")
        rows += 1
        by_group[row["group"]] += 1
        key = row["base_id"]
        value = (row["language"], digest(text.encode()), row["corpus"])
        if key in bases:
            require(bases[key] == value, "Variants of one frozen base have different references")
        else:
            bases[key] = value
            by_language[row["language"]] += 1
            by_corpus[row["corpus"]] += 1
            if row["language"] == "fa":
                require(len(text.encode()) <= cfg["persian_trainer"]["max_sentence_length"], "Persian Train sentence exceeds the configured SentencePiece limit")
                sentences.add(text)
                mixed_fa += has_latin_letters(text)
        if rows % 50000 == 0:
            print(f"Frozen Train {rows:,}/{cfg['expected_train_rows']:,} | {len(bases):,} base recordings | {len(sentences):,} distinct Persian prompts", flush=True)
    require(rows == cfg["expected_train_rows"] and len(bases) == cfg["expected_unique_train_base_rows"]
            and dict(by_group) == cfg["expected_train_by_group"] and dict(by_language) == cfg["expected_unique_train_by_language"],
            "Frozen reference counts differ from the approved report")
    require(sentences, "No eligible Persian training text")
    ensure_space(root, cfg)
    temp = root / f".persian-corpus-{uuid.uuid4().hex}.tmp"
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        for text in sorted(sentences):
            stream.write(text + "\n")
    os.replace(temp, corpus)
    info = {"data_freeze_id": cfg["data_freeze_id"], "train_manifest_sha256": cfg["manifest_sha256"][source.name],
            "train_variant_rows": rows, "unique_base_rows": len(bases), "unique_base_by_language": dict(by_language),
            "unique_base_by_corpus": dict(by_corpus), "train_variants_by_group": dict(by_group),
            "persian_unique_normalized_sentences": len(sentences), "persian_base_rows_with_latin_letters": mixed_fa,
            "persian_corpus_sha256": file_sha256(corpus), "persian_corpus_bytes": corpus.stat().st_size,
            "fit_policy": "Deduplicate base recording IDs, then sort and deduplicate exact normalized Persian sentences",
            "normalization": "Arabic Yeh/Kaf translation, NFC, collapse whitespace, preserve ZWNJ and punctuation",
            "fitted_splits": ["train"], "dev_text_used_for_fit": False, "test_text_read": False,
            "elapsed_seconds": time.monotonic()-start}
    write_json(receipt, info)
    print(json.dumps(info, indent=2), flush=True)


def dump_tokens(path, pieces, extras=()):
    table = [f"{piece} {i}\n" for i, piece in enumerate([*pieces, *extras])]
    path.write_text("".join(table), encoding="utf-8")


def build_map(english, persian, disambig):
    entries = [{"id": i, "piece": piece, "type": role, "english_id": i, "persian_id": None}
               for i, (piece, role) in enumerate(english)]
    symbols = {row["piece"]: row for row in entries}
    fa_to_global = []
    for local_id, (piece, role) in enumerate(persian):
        if piece in symbols:
            row = symbols[piece]
            require(row["type"] == role, f"Same piece has different semantic roles at Persian local ID {local_id}")
            row["persian_id"] = local_id
        else:
            row = {"id": len(entries), "piece": piece, "type": role, "english_id": None, "persian_id": local_id}
            entries.append(row)
            symbols[piece] = row
        fa_to_global.append(row["id"])
    require(all(piece not in symbols for piece in disambig), "New vocabulary collides with an auxiliary disambiguation symbol")
    require(fa_to_global[:3] == [0, 1, 2], "Special token ID mapping changed")
    maps = {"english_to_global": list(range(len(english))), "persian_to_global": fa_to_global,
            "global_to_english": [row["english_id"] for row in entries], "global_to_persian": [row["persian_id"] for row in entries]}
    return entries, maps


def train_tokenizer(root, cfg, assets, source_dir):
    corpus_review = read_json(root / "corpus-review.json")
    corpus = root / "PRIVATE-persian-corpus.txt"
    verify(corpus, corpus_review["persian_corpus_sha256"])
    require(corpus_review["data_freeze_id"] == cfg["data_freeze_id"] and corpus_review["fitted_splits"] == ["train"], "Invalid tokenizer fitting corpus receipt")
    artifact = root / "artifact"
    build_path = root / "build.json"
    build_identity = {"config_sha256": digest(canonical(cfg)), "data_freeze_id": cfg["data_freeze_id"],
                      "corpus_sha256": corpus_review["persian_corpus_sha256"], "builder_sha256": file_sha256(Path(__file__)),
                      "wrapper_sha256": file_sha256(source_dir / "bilingual_tokenizer.py")}
    if artifact.exists():
        recovered = BilingualTokenizer(artifact)
        require(recovered.metadata["build_identity"] == build_identity, "Existing tokenizer build differs; choose a fresh run ID")
        if not build_path.exists():
            write_json(build_path, {**build_identity, "tokenizer_sha256": file_sha256(artifact / "tokenizer.json"),
                                    "vocabulary_size": recovered.size, "shared_pieces": recovered.metadata["shared_pieces"],
                                    "appended_pieces": recovered.metadata["new_model_pieces"], "elapsed_seconds": None})
        build = read_json(build_path)
        require(all(build[key] == value for key, value in build_identity.items()), "Existing tokenizer build differs; choose a fresh run ID")
        verify(artifact / "tokenizer.json", build["tokenizer_sha256"])
        print("Reused verified bilingual tokenizer artifact", flush=True)
        return
    start = time.monotonic()
    english = assets / "english"
    for name, sha in cfg["english"]["sha256"].items():
        verify(english / name, sha)
    _, en_pieces, en_proto = read_local(english, expected_size=cfg["english"]["size"], expected_type="UNIGRAM",
                                       normalizer="nmt_nfkc", disambiguation=cfg["english"]["disambiguation"])
    observed = set()
    line_count = 0
    with corpus.open(encoding="utf-8") as stream:
        for line in stream:
            sentence = line.rstrip("\n")
            require(sentence, "Empty line in the Persian fitting corpus")
            observed.update(sentence)
            line_count += 1
    require(line_count == corpus_review["persian_unique_normalized_sentences"], "Persian corpus line accounting differs")
    trainer = dict(cfg["persian_trainer"])
    mandatory = cfg["mandatory_characters"]
    trainer["user_defined_symbols"] = [*trainer["user_defined_symbols"], *(char for char in mandatory if char not in observed)]
    trainer["required_chars"] = "".join(sorted(set(mandatory + cfg["preserve_if_observed"]) & observed))
    trainer["unk_surface"] = en_proto.trainer_spec.unk_surface
    ensure_space(root, cfg)
    writer = io.BytesIO()
    print(f"Training deterministic Persian BPE: {line_count:,} unique Train sentences | {trainer['vocab_size']} local pieces", flush=True)
    try:
        with corpus.open(encoding="utf-8") as stream:
            spm.SentencePieceTrainer.train(sentence_iterator=(line.rstrip("\n") for line in stream), model_writer=writer,
                                          minloglevel=2, **trainer)
    except RuntimeError as error:
        raise RuntimeError(f"Persian SentencePiece failed with pinned vocabulary size {trainer['vocab_size']}: {error}") from None
    temp = Path(tempfile.mkdtemp(prefix=".artifact-", dir=root))
    try:
        shutil.copytree(english, temp / "english")
        fa = temp / "persian"
        fa.mkdir()
        model_bytes = writer.getvalue()
        (fa / "bpe.model").write_bytes(model_bytes)
        fa_sp = spm.SentencePieceProcessor(model_proto=model_bytes)
        dump_tokens(fa / "tokens.txt", [fa_sp.id_to_piece(i) for i in range(fa_sp.get_piece_size())])
        _, fa_pieces, _ = read_local(fa, expected_size=trainer["vocab_size"], expected_type="BPE", normalizer="identity")
        entries, maps = build_map(en_pieces, fa_pieces, cfg["english"]["disambiguation"])
        size = len(entries)
        require(size > len(en_pieces), "No new Persian model pieces were added")
        write_json(temp / "vocab.json", entries)
        write_json(temp / "id_map.json", maps)
        pieces = [row["piece"] for row in entries]
        dump_tokens(temp / "tokens.txt", pieces)
        dump_tokens(temp / "tokens_with_disambig.txt", pieces, cfg["english"]["disambiguation"])
        shared = [{"piece": row["piece"], "role": row["type"], "english_id": row["english_id"],
                   "persian_id": row["persian_id"], "global_id": row["id"]} for row in entries
                  if row["english_id"] is not None and row["persian_id"] is not None]
        handoff = {"icefall_revision": cfg["icefall_revision"], "model_repo": cfg["english"]["repo"],
                   "model_revision": cfg["english"]["revision"], "english_base_checkpoint_sha256": cfg["english_surt_checkpoint_sha256"],
                   "official_single_speaker_checkpoint": cfg["official_single_speaker_checkpoint"],
                   "old_vocab_size": len(en_pieces), "new_vocab_size": size, "special_ids": SPECIAL_IDS,
                   "preserved_english_id_range": [0, len(en_pieces)-1], "appended_id_range": [len(en_pieces), size-1],
                   "new_model_pieces": size-len(en_pieces), "shared_piece_roles": shared,
                   "auxiliary_disambiguation_ids": {piece: size+i for i, piece in enumerate(cfg["english"]["disambiguation"])},
                   "recognizer_vocab_parameter_axes": {key: 0 for key in ("decoder.embedding.weight", "joiner.output_linear.weight",
                       "joiner.output_linear.bias", "simple_am_proj.weight", "simple_am_proj.bias", "simple_lm_proj.weight", "simple_lm_proj.bias")},
                   "full_surt_auxiliary_vocab_parameter_axes_to_verify": {"ctc_output.1.weight": 0, "ctc_output.1.bias": 0},
                   "transfer_policy": "Preserve all original English rows byte-for-byte; initialize only appended rows; verify every actual vocabulary-indexed tensor, independent parameters, strict reload and English-restricted logits in the pinned model runtime.",
                   "checkpoint_loaded": False, "strict_model_reload_verified": False}
        write_json(temp / "vocab-handoff.json", handoff)
        shutil.copyfile(source_dir / "bilingual_tokenizer.py", temp / "bilingual_tokenizer.py")
        shutil.copyfile(source_dir / "requirements-tokenizer.txt", temp / "requirements.txt")
        write_json(temp / "build-config.json", cfg)
        write_json(temp / "corpus-review.json", corpus_review)
        files = {path.relative_to(temp).as_posix(): file_sha256(path) for path in sorted(temp.rglob("*")) if path.is_file()}
        metadata = {"format": "surt_cft_bilingual_v1", "data_freeze_id": cfg["data_freeze_id"], "vocabulary_size": size,
                    "build_identity": build_identity,
                    "english_vocabulary_size": len(en_pieces), "persian_vocabulary_size": len(fa_pieces), "special_ids": SPECIAL_IDS,
                    "english_model_sha256": files["english/bpe.model"], "persian_model_sha256": files["persian/bpe.model"],
                    "shared_pieces": len(shared), "new_model_pieces": size-len(en_pieces), "sentencepiece_version": spm.__version__,
                    "persian_trainer": trainer, "corpus_sha256": corpus_review["persian_corpus_sha256"],
                    "encode_policy": "English mode uses the original SentencePiece unchanged; Persian uses NFC Yeh/Kaf and whitespace normalization; mixed words use exact English-compatible Latin words and Persian BPE otherwise.",
                    "decode_policy": "One vocabulary; homogeneous sequences use their original local decoder; mixed pieces are reconstructed with the shared whitespace marker; blank and SOS/EOS are removed from recognition output.",
                    "files": files}
        write_json(temp / "tokenizer.json", metadata)
        BilingualTokenizer(temp)
        temp.rename(artifact)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    build = {**build_identity, "tokenizer_sha256": file_sha256(artifact / "tokenizer.json"), "vocabulary_size": size,
             "shared_pieces": len(shared), "appended_pieces": size-len(en_pieces), "elapsed_seconds": time.monotonic()-start}
    write_json(build_path, build)
    print(f"Built {size} global model IDs | preserved English 0-499 | {len(shared)} shared, {size-len(en_pieces)} appended", flush=True)


def run_examples(tokenizer, mandatory):
    cases = {
        "english": ("THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG", "en", True),
        "english_apostrophe": ("I'M READING A BOOK", "en", True),
        "persian_zwnj": ("می‌روم و کتاب‌ها را می‌گیرم", "fa", True),
        "persian_numbers": ("سال ۱۴۰۵ و عدد ۱۲۳ و 2026", "fa", True),
        "mixed": ("مدل SURT با BPE کار می‌کند", "fa", True),
        "mixed_left_boundary": ("SURT سلام", "mixed", True),
        "mixed_right_boundary": ("سلام SURT", "mixed", True),
        "punctuation": ("سلام، خوبی؟ بله؛ ممنون!", "fa", False),
        "normalization": ("  يک   كتاب،   می‌روم. ", "fa", False),
        "intra_word_switch": ("مدلSURT را بررسی کردم", "mixed", False),
        "lowercase_switch": ("مدل kaggle را بررسی کردم", "mixed", False),
    }
    results = {}
    for key, (text, language, require_full_coverage) in cases.items():
        expected = tokenizer.english.decode(tokenizer.english.encode(text, out_type=int)) if language == "en" else normalize_persian(text)
        ids = tokenizer.encode(text, language)
        decoded = tokenizer.decode(ids)
        controls = sum(i in (0, 1) for i in ids)
        unknown = ids.count(2)
        valid = bool(ids) and all(0 <= i < tokenizer.size for i in ids) and not controls
        roundtrip = decoded == expected
        passed = valid and (roundtrip if not unknown else not require_full_coverage)
        if language == "en":
            passed = passed and ids == tokenizer.english.encode(text, out_type=int)
        results[key] = {"input": text, "normalized_expected": expected, "labels": ids, "decoded": decoded, "unknown_tokens": unknown,
                        "round_trip": roundtrip, "required_full_coverage": require_full_coverage, "passed": passed}
    characters = {}
    for char in mandatory:
        ids = tokenizer.encode(char, "fa")
        characters[f"U+{ord(char):04X}"] = bool(ids) and 2 not in ids and tokenizer.decode(ids) == char
    fa_ids = tokenizer.encode_persian("سلام")
    en_ids = tokenizer.encode_english("SURT")
    mixed_contract = (bool(fa_ids) and any(i >= tokenizer.english_size for i in fa_ids)
                      and bool(en_ids) and all(0 <= i < tokenizer.english_size for i in en_ids)
                      and tokenizer.encode_mixed("سلام SURT") == fa_ids + en_ids
                      and tokenizer.encode_mixed("SURT سلام") == en_ids + fa_ids
                      and tokenizer.decode(fa_ids + en_ids) == "سلام SURT"
                      and tokenizer.decode(en_ids + fa_ids) == "SURT سلام")
    controls_ok = (tokenizer.decode([0, 1]) == "" and tokenizer.unk_id() == 2
                   and tokenizer.decode([2]) == tokenizer.english.decode([2]))
    return {"cases": results, "mandatory_character_coverage": characters, "control_decode_valid": controls_ok,
            "mixed_global_boundary_and_english_ID_check": mixed_contract,
            "passed": all(case["passed"] for case in results.values()) and all(characters.values()) and controls_ok and mixed_contract}


def encode_facts(tokenizer, english_original, historical, row, text):
    language = row["language"]
    ids = tokenizer.encode(text, language)
    invalid = not ids or any(i < 0 or i >= tokenizer.size or i in (0, 1) for i in ids)
    unknown = ids.count(2)
    decoded = tokenizer.decode(ids) if not invalid else None
    if language == "en":
        expected = english_original.encode(text, out_type=int)
        en_decode = english_original.decode(expected)
        english_mismatch = ids != expected or decoded != en_decode or any(i >= tokenizer.english_size for i in ids)
        old_ids = expected
        old_exact = en_decode == text
    else:
        english_mismatch = False
        old_ids = historical.encode(text, out_type=int)
        old_exact = historical.decode(old_ids) == text
    return {"label_count": len(ids), "unknown_count": unknown, "exact": decoded == text, "invalid": invalid,
            "english_mismatch": english_mismatch, "persian_no_unk_mismatch": language == "fa" and not unknown and decoded != text,
            "appended_piece_count": sum(i >= tokenizer.english_size for i in ids),
            "mixed_reference": language == "fa" and has_latin_letters(text), "old_label_count": len(old_ids),
            "old_unknown_count": old_ids.count(2), "old_exact": old_exact}, ids, decoded


def update_stats(stats, facts, samples, shift):
    fbank = (samples + shift//2)//shift
    encoder = (((fbank-7)//2)+1)//2
    stats["rows"] += 1
    stats["label_tokens"] += facts["label_count"]
    stats["unknown_tokens"] += facts["unknown_count"]
    stats["rows_with_unknown"] += bool(facts["unknown_count"])
    stats["exact_round_trip_rows"] += facts["exact"]
    stats["invalid_label_rows"] += facts["invalid"]
    stats["english_ID_or_decode_mismatch_rows"] += facts["english_mismatch"]
    stats["persian_no_unk_round_trip_mismatch_rows"] += facts["persian_no_unk_mismatch"]
    stats["appended_piece_tokens"] += facts["appended_piece_count"]
    stats["rows_with_appended_pieces"] += bool(facts["appended_piece_count"])
    stats["persian_mixed_script_rows"] += facts["mixed_reference"]
    stats["reference_tokenizer_label_tokens"] += facts["old_label_count"]
    stats["reference_tokenizer_unknown_tokens"] += facts["old_unknown_count"]
    stats["reference_tokenizer_rows_with_unknown"] += bool(facts["old_unknown_count"])
    stats["reference_tokenizer_exact_round_trip_rows"] += facts["old_exact"]
    stats["max_label_tokens"] = max(stats["max_label_tokens"], facts["label_count"])
    stats["nonpositive_estimated_encoder_frames"] += encoder <= 0
    if encoder > 0:
        stats["estimated_encoder_frames"] += encoder
        stats["rows_above_one_token_per_estimated_encoder_frame"] += facts["label_count"] > encoder
        stats["max_labels_per_estimated_encoder_frame"] = max(stats["max_labels_per_estimated_encoder_frame"], facts["label_count"]/encoder)


def finish_stats(stats):
    result = dict(stats)
    result["unknown_token_rate"] = stats["unknown_tokens"]/stats["label_tokens"] if stats["label_tokens"] else None
    result["reference_tokenizer_unknown_token_rate"] = stats["reference_tokenizer_unknown_tokens"]/stats["reference_tokenizer_label_tokens"] if stats["reference_tokenizer_label_tokens"] else None
    result["mean_label_tokens"] = stats["label_tokens"]/stats["rows"] if stats["rows"] else None
    result["exact_round_trip_rate"] = stats["exact_round_trip_rows"]/stats["rows"] if stats["rows"] else None
    return result


def audit_split(root, cfg, split, tokenizer, english_original, historical, issues):
    input_file = input_path(root, cfg, split)
    expected_rows = cfg["expected_train_rows"] if split == "train" else cfg["expected_dev_rows"]
    by_group, by_language, by_corpus, by_prompt = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    seen, libri_cache = set(), {}
    issue_counts = Counter()
    count = 0
    shift = cfg["encoder_frame_estimate"]["fbank_shift_samples"]
    for row in records(input_file):
        count += 1
        text = check_row(row, split)
        base_id = row["base_id"]
        cached = libri_cache.get(base_id)
        if cached is None:
            facts, ids, decoded = encode_facts(tokenizer, english_original, historical, row, text)
            if row["corpus"] == "librispeech":
                # Clean and noisy variants use the exact same base reference.
                libri_cache[base_id] = (digest(text.encode()), facts, ids, decoded)
        else:
            text_sha, facts, ids, decoded = cached
            require(text_sha == digest(text.encode()), "Paired LibriSpeech references differ")
        group = row["group"]
        update_stats(by_group[group], facts, row["num_samples"], shift)
        if base_id not in seen:
            seen.add(base_id)
            update_stats(by_language[row["language"]], facts, row["num_samples"], shift)
            update_stats(by_corpus[row["corpus"]], facts, row["num_samples"], shift)
        if split == "dev":
            prompt_key = group + ("/seen" if row["prompt_seen_in_train"] else "/unseen")
            update_stats(by_prompt[prompt_key], facts, row["num_samples"], shift)
        if any(facts[key] for key in ("invalid", "english_mismatch", "persian_no_unk_mismatch", "unknown_count")):
            if issue_counts[group] < cfg["private_issue_examples_per_group"]:
                issues.write(canonical({"split": split, "group": group, "base_id": base_id, "text_normalized": text,
                                        "decoded": decoded, "ids": ids, "facts": facts}).decode()+"\n")
                issue_counts[group] += 1
        if count % 50000 == 0 or count == expected_rows:
            print(f"{split} tokenizer audit {count:,}/{expected_rows:,} | {len(seen):,} distinct base recordings", flush=True)
    require(count == expected_rows, f"Unexpected frozen {split} row count")
    if split == "train":
        require(len(seen) == cfg["expected_unique_train_base_rows"] and {g: s["rows"] for g, s in by_group.items()} == cfg["expected_train_by_group"], "Train audit coverage differs from freeze")
    else:
        require(all(by_group[group]["rows"] == expected_rows//len(GROUPS) for group in GROUPS), "Dev panel group coverage differs")
    return {"variant_rows": count, "unique_base_rows": len(seen), "by_group": {k: finish_stats(v) for k, v in by_group.items()},
            "unique_base_by_language": {k: finish_stats(v) for k, v in by_language.items()},
            "unique_base_by_corpus": {k: finish_stats(v) for k, v in by_corpus.items()},
            "by_prompt_status": {k: finish_stats(v) for k, v in by_prompt.items()}, "private_issue_examples": dict(issue_counts)}


def audit(root, cfg, assets):
    start = time.monotonic()
    artifact = root / "artifact"
    build = read_json(root / "build.json")
    verify(artifact / "tokenizer.json", build["tokenizer_sha256"])
    require(build["data_freeze_id"] == cfg["data_freeze_id"] and build["config_sha256"] == digest(canonical(cfg)), "Tokenizer build differs from the frozen specification")
    tokenizer = BilingualTokenizer(artifact)
    report_path = root / "tokenizer-review.json"
    if report_path.is_file():
        prior = read_json(report_path)
        require(prior["tokenizer_sha256"] == build["tokenizer_sha256"] and prior["data_freeze_id"] == cfg["data_freeze_id"],
                "Existing tokenizer review belongs to another build")
        if prior["technical_tokenizer_passed"]:
            print(f"Reused the completed tokenizer audit: {report_path}", flush=True)
            return
        shutil.copyfile(report_path, root / f"tokenizer-review-preserved-{uuid.uuid4().hex[:12]}.json")
    english_original, _, _ = read_local(assets / "english", expected_size=cfg["english"]["size"], expected_type="UNIGRAM",
                                       normalizer="nmt_nfkc", disambiguation=cfg["english"]["disambiguation"])
    historical, _, _ = read_local(assets / "historical_persian", expected_size=cfg["historical_persian"]["size"],
                                 expected_type="BPE", normalizer="identity")
    for folder in ("english", "historical_persian"):
        for name, sha in cfg[folder]["sha256"].items():
            verify(assets / folder / name, sha)
    verify(artifact / "english/bpe.model", cfg["english"]["sha256"]["bpe.model"])
    verify(artifact / "english/tokens.txt", cfg["english"]["sha256"]["tokens.txt"])
    examples = run_examples(tokenizer, cfg["mandatory_characters"])
    issue_path = root / f"PRIVATE-tokenizer-issues-{uuid.uuid4().hex[:12]}.jsonl"
    with issue_path.open("w", encoding="utf-8") as issues:
        coverage = {split: audit_split(root, cfg, split, tokenizer, english_original, historical, issues) for split in ("train", "dev")}
    mismatches = Counter()
    for split in coverage.values():
        for stats in split["by_group"].values():
            for key in ("invalid_label_rows", "english_ID_or_decode_mismatch_rows", "persian_no_unk_round_trip_mismatch_rows"):
                mismatches[key] += stats[key]
    passed = examples["passed"] and not any(mismatches.values())
    report = {"data_freeze_id": cfg["data_freeze_id"], "tokenizer_sha256": build["tokenizer_sha256"],
              "vocabulary_size": tokenizer.size, "english_model_vocabulary_size": tokenizer.english_size,
              "persian_local_vocabulary_size": tokenizer.persian.get_piece_size(), "shared_pieces": build["shared_pieces"],
              "appended_pieces": build["appended_pieces"], "special_ids": SPECIAL_IDS,
              "english_identity_rows_verified": tokenizer.english_size, "original_english_assets_sha256": cfg["english"]["sha256"],
              "persian_model_sha256": tokenizer.metadata["persian_model_sha256"],
              "corpus": read_json(root / "corpus-review.json"), "coverage": coverage, "fixed_examples": examples,
              "mismatch_counts": dict(mismatches), "technical_tokenizer_passed": passed,
              "reference_tokenizer_comparison": {"fa": "Previous 500-piece CV27-only BPE for coverage comparison", "en": "Original SURT English Unigram"},
              "encoder_frame_estimate": {**cfg["encoder_frame_estimate"], "scope": "Metadata formula only; no Fbank, checkpoint or encoder was executed. One-token greedy capacity is a diagnostic, not an RNN-T target-length restriction."},
              "fitted_splits": ["train"], "dev_used_only_after_fit": True, "test_text_read": False,
              "strict_checkpoint_reload_verified": False, "elapsed_seconds": time.monotonic()-start,
              "python": sys.version, "sentencepiece_version": spm.__version__}
    write_json(report_path, report)
    print(json.dumps({"vocabulary_size": tokenizer.size, "english_identity_rows_verified": tokenizer.english_size,
                      "technical_tokenizer_passed": passed, "mismatch_counts": dict(mismatches),
                      "train_unique_base_by_language": coverage["train"]["unique_base_by_language"],
                      "dev_by_group": coverage["dev"]["by_group"]}, indent=2), flush=True)
    print(f"Share only aggregate report: {root / 'tokenizer-review.json'}", flush=True)
    require(passed, "Tokenizer audit found a structural or round-trip failure; review the report before packaging")


def package(root, cfg):
    artifact = root / "artifact"
    report_path = root / "tokenizer-review.json"
    report = read_json(report_path)
    require(report["technical_tokenizer_passed"] is True and report["data_freeze_id"] == cfg["data_freeze_id"], "Complete the tokenizer audit before packaging")
    verify(artifact / "tokenizer.json", report["tokenizer_sha256"])
    BilingualTokenizer(artifact)
    members = {f"tokenizer/{path.relative_to(artifact).as_posix()}": path.read_bytes() for path in sorted(artifact.rglob("*")) if path.is_file()}
    members["tokenizer-review.json"] = report_path.read_bytes()
    members["SHA256SUMS.txt"] = "".join(f"{digest(data)}  {name}\n" for name, data in sorted(members.items())).encode()
    output = root / "bilingual-surt-tokenizer.zip"
    temp = root / f".tokenizer-{uuid.uuid4().hex}.zip"
    try:
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, data in sorted(members.items()):
                item = zipfile.ZipInfo(name)
                item.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(item, data)
        with zipfile.ZipFile(temp) as archive:
            require(set(archive.namelist()) == set(members) and archive.testzip() is None, "Portable ZIP inventory/CRC mismatch")
            require(all(archive.read(name) == data for name, data in members.items()), "Portable ZIP digest mismatch")
            with tempfile.TemporaryDirectory(prefix="cft-bilingual-reload-") as directory:
                archive.extractall(directory)
                copied = BilingualTokenizer(Path(directory) / "tokenizer")
                require(run_examples(copied, cfg["mandatory_characters"]) == report["fixed_examples"], "Reloaded tokenizer differs")
        if output.is_file():
            require(file_sha256(output) == file_sha256(temp), "Existing portable bundle differs; preserve it and use a new run ID")
            temp.unlink()
        else:
            temp.rename(output)
    finally:
        if temp.exists():
            temp.unlink()
    write_json(root / "package-review.json", {"file": output.name, "sha256": file_sha256(output), "bytes": output.stat().st_size,
                                              "tokenizer_report_sha256": file_sha256(report_path), "data_freeze_id": cfg["data_freeze_id"],
                                              "portable_reload_verified": True, "private_training_text_included": False})
    print(f"Portable tokenizer: {output} ({output.stat().st_size:,} bytes)", flush=True)
    print(f"Share only aggregate reports: {report_path} and {root / 'package-review.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", choices=("inputs", "corpus", "train", "audit", "package"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--freeze-override", default="")
    args = parser.parse_args()
    cfg = read_json(args.config)
    args.root.mkdir(parents=True, exist_ok=True)
    assets = args.source / "assets"
    if args.action == "inputs":
        prepare_inputs(args.root, args.inputs, args.freeze_override, cfg, assets)
    elif args.action == "corpus":
        prepare_corpus(args.root, cfg)
    elif args.action == "train":
        train_tokenizer(args.root, cfg, assets, args.source)
    elif args.action == "audit":
        audit(args.root, cfg, assets)
    else:
        package(args.root, cfg)


if __name__ == "__main__":
    main()
