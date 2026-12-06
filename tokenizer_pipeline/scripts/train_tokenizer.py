"""Train a deterministic 500-piece SentencePiece BPE from the normalized corpus."""
import io
import platform

import sentencepiece as spm

from common import (
    ALPHABET, CORPUS, MANIFEST, MODEL, MODEL_CONFIG, SPECIALS, TOKENS,
    PipelineError, config, parse_args, read_json, sha256, stage, write_bytes,
    write_json, write_text,
)

ICEFALL_RECIPE = ("https://github.com/k2-fsa/icefall/blob/f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1/"
                  "egs/librispeech/ASR/local/train_bpe_model.py")
PERSIAN_ORTHOGRAPHY = "\u200c۰۱۲۳۴۵۶۷۸۹"
PRESERVE_IF_OBSERVED = (
    "آءأإؤئۀ\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652\u0653\u0654\u0655"
    "،؛؟«»٫٬.,;!?٠١٢٣٤٥٦٧٨٩0123456789"
)


def train(out, log):
    cfg = config()
    manifest = read_json(out / MANIFEST)
    if (manifest.get("dataset") != cfg["dataset"]
            or manifest.get("normalization") != cfg["normalization"]
            or manifest.get("corpus_sha256") != sha256(out / CORPUS)):
        raise PipelineError("The corpus does not match the CV27 normalization manifest.")
    settings = dict(cfg["trainer"])
    text = (out / CORPUS).read_text(encoding="utf-8", errors="strict")
    observed = set(text)
    mandatory = ALPHABET + PERSIAN_ORTHOGRAPHY
    settings["user_defined_symbols"] = [
        *settings["user_defined_symbols"], *(char for char in mandatory if char not in observed),
    ]
    settings["required_chars"] = "".join(
        char for char in mandatory + PRESERVE_IF_OBSERVED if char in observed)
    sentences = text.rstrip("\n").split("\n")
    if len(sentences) != manifest["counts"]["normalized_unique_records"]:
        raise PipelineError("The corpus line count differs from the normalization manifest.")
    if any(not line or len(line.encode("utf-8")) > settings["max_sentence_length"] for line in sentences):
        raise PipelineError("The corpus contains empty or excessively long lines for SentencePiece.")

    model_bytes = io.BytesIO()
    try:
        spm.SentencePieceTrainer.train(sentence_iterator=iter(sentences), model_writer=model_bytes,
                                      minloglevel=2, **settings)
    except RuntimeError as exc:
        raise PipelineError(f"SentencePiece failed with strict vocabulary size {settings['vocab_size']}: {exc}") from None
    processor = spm.SentencePieceProcessor(model_proto=model_bytes.getvalue())
    size = processor.get_piece_size()
    special_ids = {piece: processor.piece_to_id(piece) for piece in SPECIALS}
    if size != settings["vocab_size"] or special_ids != SPECIALS:
        raise PipelineError(f"Unexpected SentencePiece output: {size} pieces, special IDs {special_ids}.")
    write_bytes(out / MODEL, model_bytes.getvalue())
    write_text(out / TOKENS, "".join(f"{processor.id_to_piece(i)} {i}\n" for i in range(size)))
    write_json(out / MODEL_CONFIG, {
        "dataset": cfg["dataset"], "corpus_sha256": manifest["corpus_sha256"],
        "trainer": settings, "actual_vocab_size": size, "special_ids": special_ids,
        "python_version": platform.python_version(), "sentencepiece_version": spm.__version__,
        "icefall_recipe": ICEFALL_RECIPE, "model_sha256": sha256(out / MODEL),
        "tokens_sha256": sha256(out / TOKENS),
    })
    log.info("SentencePiece %s | vocabulary=%s | IDs=%s", spm.__version__, size, special_ids)
    return len(sentences)


def main(argv=None):
    out = parse_args(__doc__, argv)
    return stage(out, "train_tokenizer", lambda log: train(out, log))


if __name__ == "__main__":
    main()
