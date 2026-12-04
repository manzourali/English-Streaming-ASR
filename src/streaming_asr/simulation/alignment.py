"""Persian CTC forced alignment, separate from the unchanged SURT tokenizer."""
from .contracts import normalize_for_alignment, validate_words


class PersianCTCAligner:
    def __init__(self, model_dir, device="cuda", min_word_score=0.15):
        import torch
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        self.torch = torch
        self.processor = Wav2Vec2Processor.from_pretrained(model_dir, local_files_only=True)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_dir, local_files_only=True).to(device).eval()
        self.device = device
        self.minimum = min_word_score

    def align(self, audio, sample_rate):
        raise TypeError("Use align_text(audio, sample_rate, original_transcript)")

    def align_text(self, audio, sample_rate, original):
        import numpy as np
        from torchaudio.functional import forced_align
        torch = self.torch
        if sample_rate != 16000 or audio.ndim != 1 or not np.isfinite(audio).all():
            raise ValueError("Aligner requires finite mono 16kHz audio")
        mapping = normalize_for_alignment(original)
        tokenizer = self.processor.tokenizer
        vocabulary = tokenizer.get_vocab()
        delimiter = tokenizer.word_delimiter_token
        targets, word_positions = [], []
        for index, word in enumerate(mapping["words"]):
            if index:
                targets.append(vocabulary[delimiter])
            positions = []
            for char in word["word"]:
                if char not in vocabulary or char in tokenizer.all_special_tokens:
                    raise ValueError("Unsupported alignment character; no UNK fallback")
                positions.append(len(targets))
                targets.append(vocabulary[char])
            word_positions.append(positions)
        blank = self.model.config.pad_token_id
        if any(t in (blank, tokenizer.unk_token_id) for t in targets):
            raise ValueError("Blank/UNK in alignment targets")
        inputs = self.processor(audio, sampling_rate=sample_rate, return_tensors="pt")
        with torch.inference_mode():
            logits = self.model(**{k: v.to(self.device) for k, v in inputs.items()}).logits
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite Persian alignment logits")
            log_probs = logits.log_softmax(-1).cpu()
            target_tensor = torch.tensor([targets], dtype=torch.int64)
            path, scores = forced_align(log_probs, target_tensor, blank=blank)
        # Collapse actual Viterbi runs. Each nonblank run corresponds to one
        # target occurrence; repeated labels require a blank between them.
        labels, spans = [], []
        for frame, token in enumerate(path[0].tolist()):
            if token == blank:
                continue
            if frame and token == int(path[0, frame - 1]):
                spans[-1][1] = frame + 1
            else:
                labels.append(token)
                spans.append([frame, frame + 1])
        if labels != targets:
            raise ValueError("Viterbi path does not cover every target occurrence")
        # Wav2Vec2 convolutions use a 320-sample stride, 400-sample receptive
        # field for this pinned model. Use actual config, not duration/T scaling.
        stride, receptive = 1, 1
        for kernel, step in zip(self.model.config.conv_kernel, self.model.config.conv_stride):
            receptive += (kernel - 1) * stride
            stride *= step
        duration = len(audio) / sample_rate
        words = []
        for mapped, positions in zip(mapping["words"], word_positions):
            first, last = spans[positions[0]][0], spans[positions[-1]][1]
            confidence = float(np.mean([scores[0, spans[p][0]:spans[p][1]].exp().mean().item()
                                        for p in positions]))
            words.append(dict(word=mapped["word"], start=first * stride / sample_rate,
                              end=min(duration, last * stride / sample_rate), score=confidence))
        validate_words(words, mapping["normalized"], duration, self.minimum)
        return dict(text=mapping, words=words, word_coverage=1.0,
                    confidence_definition="mean target-character Viterbi posterior, excluding blanks/delimiters; uncalibrated",
                    frame_stride_samples=stride, receptive_field_samples=receptive,
                    timing_uncertainty_seconds=receptive / sample_rate,
                    timing_origin="CTC convolution frame starts; no interpolated/uniform word boundaries")
