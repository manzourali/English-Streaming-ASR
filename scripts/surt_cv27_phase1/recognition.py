"""Use the pinned Icefall single-speaker loss with SURT Base recognition dimensions."""
import argparse
import ast
import importlib.util
import sys

import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb
import torch

from phase_common import BASE, CFG, EN, FA, FA_PIN, atomic, head, verify, write

SURT = "egs/libricss/SURT/dprnn_zipformer"
SINGLE = "egs/librispeech/ASR/pruned_transducer_stateless7"
STREAM = SINGLE + "_streaming"
DECODE = "egs/librispeech/ASR/pruned_transducer_stateless2/beam_search.py"
VOCAB = {
    "decoder.embedding.weight",
    "joiner.output_linear.weight", "joiner.output_linear.bias",
    "simple_am_proj.weight", "simple_am_proj.bias",
    "simple_lm_proj.weight", "simple_lm_proj.bias",
}
BASE_ONLY = ("mask_encoder.", "joint_encoder_layer.", "ctc_output.")
SPECIALS = FA_PIN["special_ids"]


def tokenizer(folder, pins, *, persian):
    for name in ("bpe.model", "tokens.txt"):
        verify(folder / name, pins[name])
    proto = pb.ModelProto.FromString((folder / "bpe.model").read_bytes())
    sp = spm.SentencePieceProcessor(model_file=str(folder / "bpe.model"))
    pieces = [piece.piece for piece in proto.pieces]
    table = [line.rsplit(maxsplit=1) for line in (folder / "tokens.txt").read_text().splitlines()]
    expected = [[piece, str(index)] for index, piece in enumerate(pieces)]
    expected += [] if persian else [["#0", "500"], ["#1", "501"]]
    if (len(pieces) != FA_PIN["vocabulary"] or len(set(pieces)) != len(pieces)
            or table != expected or pieces != [sp.id_to_piece(i) for i in range(sp.vocab_size())]
            or sp.unk_id() != 2 or any(pieces[i] != text for text, i in SPECIALS.items())):
        raise ValueError("Full tokenizer ID table differs from the pins")
    kind = pb.ModelProto.SentencePiece
    roles = [kind.Type.Name(piece.type) for piece in proto.pieces]
    if roles[:3] != ["USER_DEFINED", "USER_DEFINED", "UNKNOWN"]:
        raise ValueError("Special piece roles differ from the audited build")
    if persian and (proto.normalizer_spec.name != "identity"
                    or proto.trainer_spec.model_type != pb.TrainerSpec.BPE
                    or (sp.bos_id(), sp.eos_id(), sp.pad_id()) != (-1, -1, -1)):
        raise ValueError("Persian BPE model type or normalization drift")
    return sp, list(zip(pieces, roles, strict=True))


def persian_tokenizer():
    return tokenizer(FA, FA_PIN["sha256"], persian=True)


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def definitions(path):
    return {node.name: ast.dump(node) for node in ast.parse(path.read_bytes()).body
            if isinstance(node, ast.FunctionDef)}


class Recipe:
    def __init__(self, icefall):
        if head(icefall) != CFG["icefall_revision"] or head(icefall) != BASE["icefall_revision"]:
            raise ValueError("Icefall revision mismatch")
        import subprocess
        if subprocess.check_output(["git", "-C", str(icefall), "status", "--porcelain",
                                    "--untracked-files=no"], text=True).strip():
            raise ValueError("Icefall checkout differs from the pinned tree")
        for relative, digest in CFG["source_sha256"].items():
            verify(icefall / relative, digest)
        if (icefall / SURT / "zipformer.py").resolve() != (icefall / STREAM / "zipformer.py").resolve():
            raise ValueError("SURT and single-speaker Zipformer no longer resolve to the same source")
        base, single = (definitions(icefall / path / "train.py") for path in (SURT, STREAM))
        for name in ("get_encoder_model", "get_decoder_model", "get_joiner_model"):
            if base[name] != single[name]:
                raise ValueError(f"Single-speaker factory requires review: {name}")
        # Keep bare upstream imports (scaling, decoder, encoder_interface) in the
        # SURT recipe namespace so both model classes share the same interface.
        sys.path.insert(0, str(icefall / SURT))
        import train as upstream
        self.upstream = upstream
        self.transducer = import_file("cv27_icefall_transducer", icefall / SINGLE / "model.py").Transducer
        self.greedy = import_file("cv27_icefall_search", icefall / DECODE).greedy_search
        parser = argparse.ArgumentParser(allow_abbrev=False)
        upstream.add_model_arguments(parser)
        # Icefall registers the decoder context in its training parser, outside
        # add_model_arguments(). The Phase 1 config pins that value explicitly.
        parser.add_argument("--context-size", type=int, required=True)
        self.params = upstream.get_params()
        self.params.update(vars(parser.parse_args(CFG["base_args"])))
        self.params.update(blank_id=0, unk_id=2, vocab_size=500)

    def single(self):
        p = self.params
        model = self.transducer(
            encoder=self.upstream.get_encoder_model(p),
            decoder=self.upstream.get_decoder_model(p),
            joiner=self.upstream.get_joiner_model(p),
            encoder_dim=int(p.encoder_dims.split(",")[-1]), decoder_dim=p.decoder_dim,
            joiner_dim=p.joiner_dim, vocab_size=p.vocab_size,
        )
        model.unk_id = p.unk_id
        return model

    def full(self):
        return self.upstream.get_surt_model(self.params)


def contract(source, target):
    return dict(missing=sorted(target.keys() - source.keys()),
                unexpected=sorted(source.keys() - target.keys()),
                incompatible={key: dict(source_shape=list(source[key].shape),
                                        target_shape=list(target[key].shape),
                                        source_dtype=str(source[key].dtype),
                                        target_dtype=str(target[key].dtype))
                              for key in source.keys() & target.keys()
                              if (source[key].shape, source[key].dtype)
                              != (target[key].shape, target[key].dtype)})


def strict(model, state):
    difference = contract(state, model.state_dict())
    if any(difference.values()):
        raise ValueError(f"Checkpoint state incompatible: {difference}")
    if any(tensor.is_floating_point() and not torch.isfinite(tensor).all().item()
           for tensor in state.values()):
        raise ValueError("Nonfinite checkpoint state")
    model.load_state_dict(state, strict=True)


def initialize(recipe, checkpoint, out):
    en_pins = {name: BASE["assets"][f"data/lang_bpe_500/{name}"] for name in ("bpe.model", "tokens.txt")}
    _, en = tokenizer(EN, en_pins, persian=False)
    _, fa = persian_tokenizer()
    old_ids = {signature: i for i, signature in enumerate(en)}
    mapping = [dict(new_id=i, piece=signature[0], role=signature[1], old_id=old_ids.get(signature))
               for i, signature in enumerate(fa)]
    verify(checkpoint, BASE["assets"]["exp/surt_base/pretrained.pt"])
    source = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
    full = recipe.full()
    model = recipe.single()
    target = model.state_dict()
    retained_source = {key: value for key, value in source.items() if not key.startswith(BASE_ONLY)}
    differences = dict(full=contract(source, full.state_dict()),
                       recognition=contract(retained_source, target),
                       missing_row_contract=sorted(VOCAB - target.keys()),
                       unexpected_vocab_axis=sorted(key for key, tensor in target.items()
                                                    if 500 in tensor.shape and key not in VOCAB))
    write(out / "architecture-contract.json", differences)
    if any(differences["full"].values()) or any(differences["recognition"].values()) or any(
        differences[key] for key in ("missing_row_contract", "unexpected_vocab_axis")
    ):
        raise ValueError("Architecture incompatibility; review architecture-contract.json")
    strict(full, source)
    parameters = set(dict(model.named_parameters()))
    coverage = {}
    transferred = [row for row in mapping if row["old_id"] is not None]
    for key, tensor in target.items():
        if key in VOCAB:
            if tensor.shape[0] != 500:
                raise ValueError(f"Unexpected vocabulary axis for {key}")
            old = [row["old_id"] for row in transferred]
            new = [row["new_id"] for row in transferred]
            tensor[new] = source[key][old]
            loaded = len(new) * tensor[0].numel()
        else:
            tensor.copy_(source[key])
            loaded = tensor.numel()
        coverage[key] = dict(shape=list(tensor.shape), parameter=key in parameters,
                             loaded_elements=loaded, fresh_elements=tensor.numel() - loaded)
    strict(model, target)
    artifact = out / "warm-start.pt"
    atomic(artifact, lambda stream: torch.save({"model": target}, stream))
    strict(recipe.single(), torch.load(artifact, map_location="cpu", weights_only=True)["model"])
    write(out / "transfer.json", dict(tensors=coverage, vocabulary_rows=mapping,
          loaded_parameter_elements=sum(row["loaded_elements"] for row in coverage.values() if row["parameter"]),
          fresh_parameter_elements=sum(row["fresh_elements"] for row in coverage.values() if row["parameter"]),
          english_base_only=sorted(set(source) - set(target)), strict_reload=True))
    return artifact


def export(recipe, checkpoint, state, stream, *, scope):
    strict(recipe.single(), state)
    full = recipe.full()
    target = full.state_dict()
    expected = {key: value for key, value in target.items() if not key.startswith(BASE_ONLY)}
    if any(contract(state, expected).values()):
        raise ValueError("Handoff is incompatible with Base recognition state")
    # Verify a complete Persian-vocabulary recipient without distributing or
    # declaring its untouched two-branch/CTC parameters trained.
    strict(full, {**target, **state})
    torch.save({"model": state, "training_checkpoint_sha256": checkpoint,
                "icefall_revision": CFG["icefall_revision"], "model_args": CFG["base_args"],
                "tokenizer_sha256": FA_PIN["sha256"], "scope": scope}, stream)
    parameters = dict(full.named_parameters())
    return dict(strict_surt_recipient_load=True, strict_single_reload=True,
                exported={key: dict(shape=list(value.shape), elements=value.numel(),
                                    parameter=key in parameters) for key, value in state.items()},
                recipient_only=sorted(set(target) - state.keys()))
