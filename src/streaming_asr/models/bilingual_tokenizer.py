"""English-ID-preserving tokenizer for the bilingual SURT recognition vocabulary.

The original English Unigram and Persian BPE remain separate SentencePiece
models. The network predicts one global space of pieces and semantic roles.
"""

import hashlib
import json
import operator
from pathlib import Path
import unicodedata

import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb

SPECIAL_IDS = {"<blk>": 0, "<sos/eos>": 1, "<unk>": 2}
SPECIAL_TYPES = ("USER_DEFINED", "USER_DEFINED", "UNKNOWN")
BOUNDARY = "▁"
LETTERS = str.maketrans({"ي": "ی", "ك": "ک"})


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalize_persian(text):
    """The same NFC, Yeh/Kaf and whitespace rules as the frozen CFT references."""
    return " ".join(unicodedata.normalize("NFC", text.translate(LETTERS)).split())


def has_arabic_script(text):
    return any(c == "\u200c" or "ARABIC" in unicodedata.name(c, "") for c in text)


def has_latin_letters(text):
    return any(c.isalpha() and "LATIN" in unicodedata.name(c, "") for c in text)


def check_reference(text):
    require(isinstance(text, str), "Tokenizer input must be text")
    require(not any(piece in text for piece in (*SPECIAL_IDS, BOUNDARY)), "Reserved symbol in a text reference")
    require(not any(unicodedata.category(c) in ("Cc", "Cs") and not c.isspace() for c in text),
            "Invalid reference control character")


def symbol_table(path):
    return [(piece, int(index)) for piece, index in (line.rsplit(maxsplit=1) for line in Path(path).read_text(encoding="utf-8").splitlines())]


def read_local(folder, *, expected_size, expected_type, normalizer, disambiguation=()):
    folder = Path(folder)
    raw = (folder / "bpe.model").read_bytes()
    model = pb.ModelProto.FromString(raw)
    processor = spm.SentencePieceProcessor(model_proto=raw)
    pieces = [(piece.piece, pb.ModelProto.SentencePiece.Type.Name(piece.type)) for piece in model.pieces]
    require(len(pieces) == processor.get_piece_size() == expected_size, "Local model vocabulary size differs")
    require(len({piece for piece, _ in pieces}) == len(pieces), "Duplicate local token symbols")
    require(all(piece and not any(c.isspace() for c in piece) for piece, _ in pieces), "Invalid local token symbol")
    require(pieces[:3] == list(zip(SPECIAL_IDS, SPECIAL_TYPES, strict=True)) and processor.unk_id() == 2,
            "Blank, SOS/EOS or UNK roles differ")
    require(all(processor.id_to_piece(i) == piece and processor.piece_to_id(piece) == i for i, (piece, _) in enumerate(pieces)),
            "SentencePiece processor and ModelProto ID mapping disagree")
    expected_table = [(piece, i) for i, (piece, _) in enumerate(pieces)]
    expected_table.extend((piece, len(pieces)+i) for i, piece in enumerate(disambiguation))
    require(symbol_table(folder / "tokens.txt") == expected_table, "Local token table differs from ModelProto")
    require(pb.TrainerSpec.ModelType.Name(model.trainer_spec.model_type) == expected_type
            and model.normalizer_spec.name == normalizer and not model.trainer_spec.byte_fallback,
            "Local tokenizer algorithm or normalization differs")
    require(model.normalizer_spec.add_dummy_prefix and model.normalizer_spec.escape_whitespaces,
            "Incompatible whitespace-marker contract")
    require(any(piece == BOUNDARY and role == "NORMAL" for piece, role in pieces), "Missing shared whitespace piece")
    return processor, pieces, model


class BilingualTokenizer:
    """Load a portable tokenizer artifact and verify the actual global ID table."""

    def __init__(self, directory):
        root = Path(directory)
        metadata = json.loads((root / "tokenizer.json").read_text(encoding="utf-8"))
        require(metadata["format"] == "surt_cft_bilingual_v1" and metadata["special_ids"] == SPECIAL_IDS,
                "Unsupported bilingual tokenizer contract")
        for name, sha in metadata["files"].items():
            relative = Path(name)
            require(not relative.is_absolute() and ".." not in relative.parts, "Invalid artifact path")
            require(file_sha256(root / relative) == sha, f"Artifact SHA-256 differs: {name}")
        self.english_size = metadata["english_vocabulary_size"]
        require(self.english_size == 500, "The English SURT vocabulary must retain its 500 model IDs")
        self.english, english_pieces, en_proto = read_local(root / "english", expected_size=self.english_size,
                                                            expected_type="UNIGRAM", normalizer="nmt_nfkc",
                                                            disambiguation=("#0", "#1"))
        self.persian, persian_pieces, fa_proto = read_local(root / "persian", expected_size=metadata["persian_vocabulary_size"],
                                                            expected_type="BPE", normalizer="identity")
        require((self.persian.bos_id(), self.persian.eos_id(), self.persian.pad_id()) == (-1, -1, -1),
                "Unexpected Persian BOS/EOS/pad IDs")
        require(en_proto.trainer_spec.unk_surface == fa_proto.trainer_spec.unk_surface, "UNK rendering differs across local models")
        self.unk_surface = en_proto.trainer_spec.unk_surface
        entries = json.loads((root / "vocab.json").read_text(encoding="utf-8"))
        maps = json.loads((root / "id_map.json").read_text(encoding="utf-8"))
        self.entries = entries
        self.size = len(entries)
        self.pieces = [row["piece"] for row in entries]
        self.roles = [row["type"] for row in entries]
        self.ids = {piece: i for i, piece in enumerate(self.pieces)}
        require(self.size == metadata["vocabulary_size"] and len(self.ids) == self.size
                and [row["id"] for row in entries] == list(range(self.size)), "Global vocabulary is not unique and contiguous")
        require(maps["english_to_global"] == list(range(self.english_size)), "English ID shifts are forbidden")
        self.fa_to_global = maps["persian_to_global"]
        require(len(self.fa_to_global) == len(persian_pieces) and len(set(self.fa_to_global)) == len(self.fa_to_global)
                and all(0 <= i < self.size for i in self.fa_to_global), "Invalid Persian to global ID map")
        self.global_to_fa = {global_id: local_id for local_id, global_id in enumerate(self.fa_to_global)}
        for i, pair in enumerate(english_pieces):
            require((self.pieces[i], self.roles[i]) == pair and entries[i]["english_id"] == i,
                    f"English model ID {i} changed")
        for i, global_id in enumerate(self.fa_to_global):
            require((self.pieces[global_id], self.roles[global_id]) == persian_pieces[i], f"Persian piece/type mismatch at {i}")
        for i, row in enumerate(entries):
            require(row["english_id"] == (i if i < self.english_size else None)
                    and row["persian_id"] == self.global_to_fa.get(i)
                    and (row["english_id"] is not None or row["persian_id"] is not None), "Invalid inverse ID mapping")
        require(maps["global_to_english"] == [row["english_id"] for row in entries]
                and maps["global_to_persian"] == [row["persian_id"] for row in entries], "Inverse ID tables differ")
        require(self.fa_to_global[:3] == [0, 1, 2] and all(self.ids[piece] == i for piece, i in SPECIAL_IDS.items()), "Global control ID mismatch")
        self.space_id = self.ids[BOUNDARY]
        require(self.fa_to_global[self.persian.piece_to_id(BOUNDARY)] == self.space_id == self.english.piece_to_id(BOUNDARY),
                "The global whitespace ID must preserve the English ID")
        expected = [(piece, i) for i, piece in enumerate(self.pieces)]
        require(symbol_table(root / "tokens.txt") == expected, "Global model token table differs")
        require(symbol_table(root / "tokens_with_disambig.txt") == expected + [("#0", self.size), ("#1", self.size+1)],
                "Auxiliary disambiguation IDs differ")
        require(not any(piece in self.ids for piece in ("#0", "#1")), "Auxiliary symbols collide with model IDs")
        self.metadata = metadata

    def get_piece_size(self):
        return self.size

    def vocab_size(self):
        return self.size

    def unk_id(self):
        return SPECIAL_IDS["<unk>"]

    def piece_to_id(self, piece):
        return self.ids.get(piece, self.unk_id())

    def id_to_piece(self, index):
        i = operator.index(index)
        require(0 <= i < self.size, "Token ID is out of the model vocabulary")
        return self.pieces[i]

    def encode_english(self, text):
        check_reference(text)
        return self.english.encode(text, out_type=int)

    def encode_persian(self, text):
        check_reference(text)
        normalized = normalize_persian(text)
        return [self.fa_to_global[i] for i in self.persian.encode(normalized, out_type=int)]

    def encode_mixed(self, text):
        """Route whitespace-delimited code-switch words with no case rewriting.

        English-compatible Latin words use the original English model. An
        intra-word script switch or a Latin word that the English model cannot
        reproduce exactly uses Persian BPE. A shared whitespace piece preserves
        the original word boundary between independently encoded words.
        """
        check_reference(text)
        ids = []
        for word in normalize_persian(text).split():
            english_ids = self.english.encode(word, out_type=int) if has_latin_letters(word) and not has_arabic_script(word) else []
            if english_ids and 2 not in english_ids and self.english.decode(english_ids) == word:
                word_ids = english_ids
            else:
                word_ids = [self.fa_to_global[i] for i in self.persian.encode(word, out_type=int)]
            require(word_ids, "A nonempty mixed-script word produced no labels")
            if ids and not self.pieces[word_ids[0]].startswith(BOUNDARY):
                ids.append(self.space_id)
            ids.extend(word_ids)
        return ids

    def encode(self, text, language="auto", *, out_type=int):
        require(out_type is int, "The model label interface returns global integer IDs")
        require(language in ("en", "fa", "mixed", "auto"), "Unexpected tokenizer language")
        check_reference(text)
        if language == "en" or (language == "auto" and not has_arabic_script(text)):
            return self.encode_english(text)
        if language == "mixed" or has_latin_letters(text):
            return self.encode_mixed(text)
        return self.encode_persian(text)

    def decode(self, ids):
        """Decode predicted global IDs without needing the reference language."""
        ids = [operator.index(i) for i in ids]
        require(all(0 <= i < self.size for i in ids), "Decoder emitted an out-of-vocabulary ID")
        ids = [i for i in ids if i not in (0, 1)]
        if not ids:
            return ""
        if all(i < self.english_size for i in ids):
            return self.english.decode(ids)
        if all(i in self.global_to_fa for i in ids):
            return self.persian.decode([self.global_to_fa[i] for i in ids])
        # For a genuinely mixed sequence, shared piece semantics permit one
        # continuous text reconstruction, retaining space boundaries and ZWNJ.
        text = "".join(self.unk_surface if i == 2 else self.pieces[i] for i in ids).replace(BOUNDARY, " ")
        return text.removeprefix(" ")

    def decode_batch(self, sequences):
        return [self.decode(ids) for ids in sequences]
