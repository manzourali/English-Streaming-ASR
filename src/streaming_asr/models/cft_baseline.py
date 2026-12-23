"""Pinned native Icefall factories and English-ID-preserving weight expansion."""

import argparse
import ast
import hashlib
import importlib.util
import subprocess
import sys

import torch

SURT = "egs/libricss/SURT/dprnn_zipformer"
SINGLE = "egs/librispeech/ASR/pruned_transducer_stateless7"
STREAM = SINGLE + "_streaming"
SINGLE_SEARCH = "egs/librispeech/ASR/pruned_transducer_stateless2/beam_search.py"
RECOGNIZER_ROWS = {"decoder.embedding.weight", "joiner.output_linear.weight", "joiner.output_linear.bias",
                   "simple_am_proj.weight", "simple_am_proj.bias", "simple_lm_proj.weight", "simple_lm_proj.bias"}
CTC_ROWS = {"ctc_output.1.weight", "ctc_output.1.bias"}
SURT_ONLY = ("mask_encoder.", "joint_encoder_layer.", "ctc_output.")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def definitions(path):
    return {node.name: ast.dump(node) for node in ast.parse(path.read_bytes()).body if isinstance(node, ast.FunctionDef)}


class Recipe:
    def __init__(self, icefall, cfg):
        require(subprocess.check_output(["git", "-C", str(icefall), "rev-parse", "HEAD"], text=True).strip()
                == cfg["icefall_revision"], "Icefall checkout differs from the pin")
        require(not subprocess.check_output(["git", "-C", str(icefall), "status", "--porcelain", "--untracked-files=no"], text=True).strip(),
                "Icefall checkout has tracked changes")
        for relative, expected in cfg["source_sha256"].items():
            require(file_hash(icefall / relative) == expected, f"Icefall source mismatch: {relative}")
        require((icefall / SURT / "zipformer.py").resolve() == (icefall / STREAM / "zipformer.py").resolve(),
                "Native SURT and single-speaker Zipformer differ")
        full, single = (definitions(icefall / name / "train.py") for name in (SURT, STREAM))
        for name in ("get_encoder_model", "get_decoder_model", "get_joiner_model"):
            require(full[name] == single[name], f"Native model factory mismatch: {name}")
        sys.path.insert(0, str(icefall))
        sys.path.insert(0, str(icefall / SURT))
        import train
        from beam_search import greedy_search_batch
        self.train = train
        self.full_search = greedy_search_batch
        self.single_search = import_file("cft_single_search", icefall / SINGLE_SEARCH).greedy_search
        self.transducer = import_file("cft_native_transducer", icefall / SINGLE / "model.py").Transducer
        self.args = cfg["model_args"]

    def factory(self, size, architecture):
        parser = argparse.ArgumentParser(allow_abbrev=False)
        self.train.add_model_arguments(parser)
        parser.add_argument("--context-size", type=int, required=True)
        p = self.train.get_params()
        p.update(vars(parser.parse_args(self.args)))
        p.update(blank_id=0, unk_id=2, vocab_size=size)
        require(p.feature_dim == 80 and p.num_channels == 2, "Unexpected native Base architecture")
        if architecture == "full":
            model = self.train.get_surt_model(p)
        else:
            require(architecture == "single", "Unknown model architecture")
            model = self.transducer(encoder=self.train.get_encoder_model(p), decoder=self.train.get_decoder_model(p),
                    joiner=self.train.get_joiner_model(p), encoder_dim=int(p.encoder_dims.split(",")[-1]),
                    decoder_dim=p.decoder_dim, joiner_dim=p.joiner_dim, vocab_size=size)
        model.unk_id = p.unk_id
        return model

    def encode(self, model, architecture, x):
        length = torch.tensor([x.shape[1]], device=x.device)
        if architecture == "full":
            masks = model.mask_encoder(x).view(1, x.shape[1], 80, 2).unbind(-1)
            require(all(torch.isfinite(mask).all().item() for mask in masks), "Nonfinite SURT masks")
            x = torch.cat([x * mask for mask in masks], dim=0)
            length = length.repeat(2)
        encoded, lengths = model.encoder(x=x, x_lens=length)
        if architecture == "full" and model.joint_encoder_layer is not None:
            encoded = model.joint_encoder_layer(encoded)
        require(torch.isfinite(encoded).all().item() and len(lengths) == (2 if architecture == "full" else 1)
                and all(0 < n <= encoded.shape[1] for n in lengths.tolist()), "Invalid encoder output")
        return encoded, lengths

    def decode(self, model, architecture, encoded, lengths):
        if architecture == "full":
            ids = self.full_search(model=model, encoder_out=encoded, encoder_out_lens=lengths)
        else:
            ids = [self.single_search(model, encoded[:, :lengths.item()], max_sym_per_frame=1)]
        require(len(ids) == len(lengths), "Incomplete native decoder branches")
        return [[int(token) for token in branch] for branch in ids]


def strict_load(model, state):
    expected = model.state_dict()
    require(expected.keys() == state.keys(), f"Checkpoint key mismatch: missing {sorted(expected.keys()-state.keys())}; unexpected {sorted(state.keys()-expected.keys())}")
    for key, tensor in state.items():
        require(tensor.shape == expected[key].shape and tensor.dtype == expected[key].dtype, f"Checkpoint shape/dtype mismatch: {key}")
        require(not tensor.is_floating_point() or torch.isfinite(tensor).all().item(), f"Nonfinite state: {key}")
    model.load_state_dict(state, strict=True)
    return model


def bit_equal(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(
        a.reshape(-1).contiguous().view(torch.uint8), b.reshape(-1).contiguous().view(torch.uint8))


def recognizer_state(full_state):
    return {name: tensor for name, tensor in full_state.items() if not name.startswith(SURT_ONLY)}


def expand(full, official, old_size, new_size):
    target = full.state_dict()
    expected = RECOGNIZER_ROWS | CTC_ROWS
    require(target.keys() == official.keys() and expected <= target.keys(), "Unexpected Base model keys")
    changed = {key for key, tensor in target.items() if tensor.shape != official[key].shape}
    require(changed == expected, f"Unreviewed vocabulary-dependent tensor(s): {sorted(changed ^ expected)}")
    require(not any(old_size in tensor.shape for key, tensor in official.items() if key not in expected),
            "Unreviewed original vocabulary-sized tensor")
    parameters = dict(full.named_parameters())
    coverage = {}
    with torch.no_grad():
        for key, tensor in target.items():
            source = official[key]
            require(tensor.dtype == source.dtype, f"Tensor dtype differs: {key}")
            if key in expected:
                require(source.shape[0] == old_size and tensor.shape[0] == new_size and tensor.shape[1:] == source.shape[1:],
                        f"Unexpected vocabulary axis: {key}")
                tensor[:old_size].copy_(source)
                preserved = tensor[:old_size]
            else:
                tensor.copy_(source)
                preserved = tensor
            require(bit_equal(preserved, source), f"English or vocabulary-independent bytes changed: {key}")
            coverage[key] = {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "parameter": key in parameters,
                             "preserved_elements": source.numel(), "new_elements": tensor.numel()-source.numel(),
                             "preserved_byte_equal": True}
    strict_load(full, target)
    return coverage


def parity_logits(model, encoded, lengths):
    """Actual acoustic frames and fixed old-vocabulary predictor contexts."""
    context = torch.tensor([[0, 0, 3, 4, 498, 499]], device=encoded.device)
    predictor = model.joiner.decoder_proj(model.decoder(context)).unsqueeze(1)
    acoustic = model.joiner.encoder_proj(encoded[:, :min(8, int(lengths.min().item()))])
    logits = model.joiner(acoustic.unsqueeze(2), predictor, project_input=False)
    require(torch.isfinite(logits).all().item(), "Nonfinite joiner parity logits")
    return logits[..., :500].cpu()


def masked_decode(recipe, model, architecture, encoded, lengths):
    def mask_new_rows(module, inputs, output):
        # Slice the logits before native argmax; preserve all old IDs exactly.
        return output[..., :500]
    hook = model.joiner.output_linear.register_forward_hook(mask_new_rows)
    try:
        return recipe.decode(model, architecture, encoded, lengths)
    finally:
        hook.remove()
