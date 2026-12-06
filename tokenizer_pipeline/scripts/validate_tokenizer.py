"""Independently verify the exported model, vocabulary, and normalization behavior."""
import argparse
import platform
import unicodedata
from pathlib import Path

import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb

from common import (
    ALPHABET, CORPUS, DEFAULT_OUTPUT, MANIFEST, MODEL, MODEL_CONFIG, SPECIALS, TOKENS,
    PipelineError, config, read_json, sha256, stage, write_json, write_text,
)
from normalize_transcripts import ZWNJ, normalize_text, script_bucket
from train_tokenizer import ICEFALL_RECIPE, PERSIAN_ORTHOGRAPHY


EXAMPLES = {
    "simple": "من امروز به خانه رفتم.",
    "zwnj": "می‌روم و کتاب‌ها را می‌خوانم.",
    "punctuation": "سلام، خوبی؟ بله؛ ممنون!",
    "numbers": "سال ۱۴۰۵ و عدد ۱۲۳.",
    "mixed_technical": "مدل SURT با BPE کار می‌کند.",
    "long": "وقتی باران بند آمد، بچه‌ها از خانه بیرون رفتند و در کوچه‌های محله با هم بازی کردند.",
    "unseen_word": "پادواژه‌پردازیِ فراکهکشانی",
    "normalization": "  يک   كتاب،   می‌روم. ",
}
SPECS = {
    "<blk>": pb.ModelProto.SentencePiece.USER_DEFINED,
    "<sos/eos>": pb.ModelProto.SentencePiece.USER_DEFINED,
    "<unk>": pb.ModelProto.SentencePiece.UNKNOWN,
}


def icefall_checks(out, sp, model, expected_size):
    pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    expected_table = "".join(f"{piece} {i}\n" for i, piece in enumerate(pieces))
    seen = {piece: sp.piece_to_id(piece) for piece in SPECIALS}
    special_valid = {
        piece: 0 <= seen[piece] < len(pieces) and pieces[seen[piece]] == piece
        and model.pieces[seen[piece]].type == SPECS[piece] for piece in SPECIALS
    }
    table = (out / TOKENS).read_text(encoding="utf-8", errors="strict")
    checks = {
        "actual_size_matches_target": len(pieces) == expected_size,
        "unique_pieces": len(set(pieces)) == len(pieces),
        "no_whitespace_in_pieces": all(not any(c.isspace() for c in piece) for piece in pieces),
        "table_is_exact_id_ordered_model_mapping": table == expected_table,
        "special_ids_match_recipe": seen == SPECIALS,
        "special_piece_types_match_recipe": all(special_valid.values()),
        "unk_is_distinct": sp.unk_id() == seen["<unk>"] and sp.unk_id() not in {
            seen["<blk>"], seen["<sos/eos>"],
        },
        "bos_eos_pad_disabled": sp.bos_id() == sp.eos_id() == sp.pad_id() == -1,
        "bpe_model": model.trainer_spec.model_type == pb.TrainerSpec.BPE,
        "identity_normalizer": model.normalizer_spec.name == "identity",
    }
    return {"passed": all(checks.values()), "checks": checks, "special_ids": seen,
            "special_piece_types_valid": special_valid, "mapping_entries": len(pieces),
            "reference": ICEFALL_RECIPE,
            "scope": "Direct SentencePiece mapping; no lexicon/FST or checkpoint compatibility test."}


def analyze_vocabulary(sp, model):
    counts = dict(persian_script_pieces=0, latin_pieces=0, punctuation_pieces=0, zwnj_pieces=0)
    suspicious = []
    unknown = []
    for index, proto in enumerate(model.pieces):
        piece = sp.id_to_piece(index)
        categories = {script_bucket(c) for c in piece}
        if proto.type == pb.ModelProto.SentencePiece.UNKNOWN:
            unknown.append({"piece": piece, "id": index})
        if piece in SPECIALS:
            continue
        counts["persian_script_pieces"] += "arabic_script_letters" in categories
        counts["latin_pieces"] += "latin_letters" in categories
        counts["punctuation_pieces"] += "punctuation" in categories
        counts["zwnj_pieces"] += ZWNJ in piece
        reasons = []
        if "other_letters" in categories:
            reasons.append("other_script_letters")
        if any(unicodedata.category(c).startswith("C") and c != ZWNJ for c in piece):
            reasons.append("control_or_format")
        reserved_character = (piece in ALPHABET + PERSIAN_ORTHOGRAPHY
                              and proto.type == pb.ModelProto.SentencePiece.USER_DEFINED)
        if proto.type != pb.ModelProto.SentencePiece.NORMAL and not reserved_character:
            reasons.append("unexpected_piece_type")
        if reasons:
            suspicious.append({"piece": piece, "id": index, "reasons": reasons})
    return {"actual_vocab_size": sp.get_piece_size(), **counts,
            "unknown_piece_count": len(unknown), "unknown_pieces": unknown,
            "suspicious_piece_count": len(suspicious), "suspicious_pieces": suspicious}


def check_examples(sp):
    results = {}
    for label, raw in EXAMPLES.items():
        normalized = normalize_text(raw)
        proto = sp.encode_as_immutable_proto(normalized)
        ids = [piece.id for piece in proto.pieces]
        unknown = [piece.surface for piece in proto.pieces if piece.id == sp.unk_id()]
        permitted = {
            "mixed_technical": {"latin_letters"},
            "unseen_word": {"combining_marks"},
        }.get(label, set())
        unexpected = [surface for surface in unknown if not surface or
                      any(script_bucket(c) not in permitted for c in surface)]
        decoded = sp.decode(ids)
        bounds = bool(ids) and all(0 <= i < sp.get_piece_size() for i in ids)
        regular = all(i not in {sp.piece_to_id("<blk>"), sp.piece_to_id("<sos/eos>")} for i in ids)
        round_trip = normalized == decoded
        results[label] = {
            "input": raw, "normalized": normalized, "normalization_changed_input": raw != normalized,
            "token_ids": ids, "ids_in_bounds": bounds, "no_blank_or_sos_eos_emitted": regular,
            "unknown_count": len(unknown), "unknown_surfaces": unknown,
            "unexpected_unknown_surfaces": unexpected, "allowed_unknown_categories": sorted(permitted),
            "decoded": decoded, "round_trip": round_trip,
            "passed": bounds and regular and not unexpected and (round_trip or bool(unknown)),
        }
    return results


def corpus_coverage(path, sp):
    if not path.is_file():
        return None
    stats = dict(records=0, token_count=0, unknown_tokens=0, rows_with_unknown=0,
                 exact_round_trip_records=0)
    with path.open(encoding="utf-8", errors="strict") as stream:
        for line in stream:
            sentence = line.rstrip("\n")
            ids = sp.encode(sentence, out_type=int)
            unknown = ids.count(sp.unk_id())
            stats["records"] += 1
            stats["token_count"] += len(ids)
            stats["unknown_tokens"] += unknown
            stats["rows_with_unknown"] += bool(unknown)
            stats["exact_round_trip_records"] += sp.decode(ids) == sentence
    stats["unknown_token_rate"] = (stats["unknown_tokens"] / stats["token_count"]
                                   if stats["token_count"] else None)
    return stats


def validate(out, log, *, write_reports=True):
    settings = config()
    info = read_json(out / MODEL_CONFIG)
    manifest = read_json(out / MANIFEST)
    sp = spm.SentencePieceProcessor(model_file=str(out / MODEL))
    model = pb.ModelProto.FromString(sp.serialized_model_proto())
    checks = icefall_checks(out, sp, model, settings["trainer"]["vocab_size"])
    integrity = {
        "model_hash": info["model_sha256"] == sha256(out / MODEL),
        "tokens_hash": info["tokens_sha256"] == sha256(out / TOKENS),
        "dataset": info["dataset"] == manifest["dataset"] == settings["dataset"],
        "corpus_manifest": info["corpus_sha256"] == manifest["corpus_sha256"],
        "private_corpus": (not (out / CORPUS).exists()
                           or sha256(out / CORPUS) == manifest["corpus_sha256"]),
        "special_ids": info["special_ids"] == checks["special_ids"],
        "vocab_size": info["actual_vocab_size"] == sp.get_piece_size(),
        "sentencepiece_version": info["sentencepiece_version"] == spm.__version__,
    }
    vocabulary = analyze_vocabulary(sp, model)
    alphabet = {}
    for char in ALPHABET:
        ids = sp.encode(char, out_type=int)
        alphabet[char] = {"ids": ids, "covered": bool(ids) and sp.unk_id() not in ids and sp.decode(ids) == char}
    uncovered = [char for char, coverage in alphabet.items() if not coverage["covered"]]
    orthography = {char: sp.encode(char, out_type=int) for char in PERSIAN_ORTHOGRAPHY}
    uncovered_orthography = [char for char, ids in orthography.items()
                             if not ids or sp.unk_id() in ids or sp.decode(ids) != char]
    examples = check_examples(sp)
    coverage = corpus_coverage(out / CORPUS, sp)
    warnings = [f"{label}: {case['unknown_count']} encoded UNK"
                for label, case in examples.items() if case["unknown_count"]]
    if vocabulary["suspicious_piece_count"]:
        warnings.append(f"{vocabulary['suspicious_piece_count']} suspicious pieces were reported")
    report = {
        "passed": (checks["passed"] and not uncovered and not uncovered_orthography
                   and all(case["passed"] for case in examples.values())
                   and all(integrity.values())),
        "dataset": settings["dataset"], "counts": manifest["counts"],
        "retrieval_status": manifest["retrieval"]["status"],
        "training_status": "model loaded", "integrity": integrity,
        "vocab_size": sp.get_piece_size(), "special_ids": checks["special_ids"],
        "model_sha256": sha256(out / MODEL),
        "alphabet_covered": len(alphabet) - len(uncovered), "alphabet_total": len(alphabet),
        "persian_orthography_covered": not uncovered_orthography,
        "uncovered": uncovered, "examples_passed": sum(case["passed"] for case in examples.values()),
        "examples_round_tripped": sum(case["round_trip"] for case in examples.values()),
        "examples_total": len(examples), "icefall_compatible": checks["passed"],
        "training_corpus_coverage": coverage,
        "python_version": platform.python_version(), "sentencepiece_version": spm.__version__,
        "warnings": warnings,
    }
    if write_reports:
        save_reports(out, report, settings, manifest, checks, vocabulary,
                     {"alphabet": alphabet, "uncovered": uncovered, "orthography": orthography,
                      "uncovered_orthography": uncovered_orthography}, examples, warnings)
    log.info("Vocabulary=%s | alphabet=%s/%s | examples=%s/%s | Icefall=%s",
             report["vocab_size"], report["alphabet_covered"], report["alphabet_total"],
             report["examples_passed"], report["examples_total"], checks["passed"])
    for message in warnings:
        log.warning("%s", message)
    if not report["passed"]:
        raise PipelineError("Tokenizer validation failed. See reports/tokenizer_report.json and its companion reports.")
    return len(examples)


def save_reports(out, report, settings, manifest, checks, vocabulary, character_coverage, examples, warnings):
    for filename, data in {
        "tokenizer_report": report, "vocabulary_analysis": vocabulary,
        "character_coverage": character_coverage,
        "encode_decode_validation": examples, "icefall_compatibility_report": checks,
    }.items():
        write_json(out / "reports" / f"{filename}.json", data)
    write_text(out / "reports/tokenizer_report.md", "\n".join([
        "# CV27 Persian SentencePiece validation", "",
        f"- Overall result — {'PASS' if report['passed'] else 'FAIL'}",
        f"- Source — {settings['dataset']['release']} / fa / train.tsv",
        f"- Source transcripts — {manifest['counts']['original_records']:,}",
        f"- Normalized unique transcripts — {manifest['counts']['normalized_unique_records']:,}",
        f"- Vocabulary size — {report['vocab_size']}",
        f"- Special IDs — {checks['special_ids']}",
        f"- Alphabet coverage — {report['alphabet_covered']}/{report['alphabet_total']}",
        f"- Examples passing — {report['examples_passed']}/{len(examples)}",
        f"- Exact normalized round trips — {report['examples_round_tripped']}/{len(examples)}",
        f"- Icefall mapping — {'PASS' if checks['passed'] else 'FAIL'}",
        f"- Python {report['python_version']} and SentencePiece {report['sentencepiece_version']}", "",
        *[f"- Warning — {message}" for message in warnings], "",
        "The JSON reports contain the observed token IDs, unknown surfaces, and decoded text.",
        "",
    ]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    label = "check_tokenizer" if args.check_only else "validate_tokenizer"
    return stage(out, label, lambda log: validate(out, log, write_reports=not args.check_only))


if __name__ == "__main__":
    main()
