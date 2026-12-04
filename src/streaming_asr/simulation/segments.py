"""Word-boundary source views for comparable synthetic turn lengths."""
import math

from .contracts import validate_words
from .fastmss import source_cutset


def word_segment_plan(words, duration, maximum_seconds, padding_seconds):
    if (not words or not math.isfinite(maximum_seconds) or maximum_seconds <= 0
            or not math.isfinite(padding_seconds) or padding_seconds < 0):
        raise ValueError("Invalid word segmentation configuration")
    # Greedy contiguous groups; a single long word remains intact even when
    # longer than the target. No word removal or time compression is allowed.
    groups, first = [], 0
    for stop in range(1, len(words) + 1):
        if stop == len(words) or words[stop]["end"] - words[first]["start"] + 2 * padding_seconds > maximum_seconds:
            start = max(0.0, words[first]["start"] - padding_seconds)
            end = min(duration, words[stop - 1]["end"] + padding_seconds)
            if first:
                start = max(start, words[first - 1]["end"])
            if stop < len(words):
                end = min(end, words[stop]["start"])
            start = math.floor(start * 16000) / 16000
            end = min(duration, math.ceil(end * 16000) / 16000)
            groups.append(dict(first_word=first, stop_word=stop, start=start, end=end,
                               exceeds_target=end - start > maximum_seconds + 1 / 16000))
            first = stop
    return groups


def segmented_cutset(records, maximum_seconds, padding_seconds):
    from lhotse import CutSet, MonoCut, SupervisionSegment
    from lhotse.qa import validate_cut_set
    from lhotse.supervision import AlignmentItem
    # Keep the original acquisition/alignment contract and hashes unchanged.
    originals = {c.id: c for c in source_cutset(records)}
    cuts = []
    for row in records:
        original = originals[row["source_id"]]
        alignment = row["alignment"]
        words = alignment["words"]
        plan = word_segment_plan(words, original.duration, maximum_seconds, padding_seconds)
        for index, view in enumerate(plan):
            first, stop = view["first_word"], view["stop_word"]
            subset = words[first:stop]
            mapped = alignment["text"]["words"][first:stop]
            raw = alignment["text"]["original"][mapped[0]["original_start"]:mapped[-1]["original_end"]]
            start, duration = view["start"], view["end"] - view["start"]
            normalized = " ".join(w["word"] for w in subset)
            shifted = [dict(w, start=w["start"] - start, end=w["end"] - start) for w in subset]
            validate_words(shifted, normalized, duration)
            cut_id = f"{row['source_id']}--words-{first:04d}-{stop:04d}"
            supervision = SupervisionSegment(
                id=cut_id, recording_id=original.recording.id, start=0, duration=duration,
                channel=0, speaker=row["speaker"], language="Farsi", text=normalized,
                alignment={"word": [AlignmentItem(symbol=w["word"], start=w["start"],
                                    duration=w["end"] - w["start"], score=w["score"]) for w in shifted]},
                custom=dict(source_id=row["source_id"], original_text=raw, source_segment=view,
                            maximum_segment_seconds=maximum_seconds))
            cuts.append(MonoCut(id=cut_id, start=start, duration=duration, channel=0,
                                recording=original.recording, supervisions=[supervision]))
    result = CutSet.from_cuts(cuts)
    validate_cut_set(result)
    return result
