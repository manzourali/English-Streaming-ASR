"""Text/time contracts independent of the Persian experiment and ML runtime."""
import math
import re
import unicodedata


def normalize_for_alignment(original):
    """Keep source spans; join ZWNJ within words, remove punctuation/diacritics.

    Numbers and unsupported letters are deliberately not transliterated or
    expanded: the selected aligner's vocabulary must accept every target.
    """
    words = []
    for match in re.finditer(r"\S+", original):
        value = unicodedata.normalize("NFC", match.group()).translate(
            str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک"}))
        value = "".join(c for c in value if c not in "\u200c\u200dـ"
                        and unicodedata.category(c)[0] not in "PM")
        if value:
            words.append(dict(word=value, original=match.group(),
                              original_start=match.start(), original_end=match.end()))
    if not words:
        raise ValueError("Empty alignment transcript")
    return dict(original=original, normalized=" ".join(w["word"] for w in words),
                words=words, policy="fa-alignment-v1: NFC/Arabic-letter folding; ZWNJ joined; punctuation/marks removed")


def validate_words(words, normalized, duration, min_score=0.0):
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid source duration")
    if not words or not normalized.split() or [w["word"] for w in words] != normalized.split():
        raise ValueError("Alignment word coverage is not exactly 100%")
    previous = 0.0
    for word in words:
        start, end = word["start"], word["end"]
        score = word.get("score", 0.0)
        if not all(math.isfinite(x) for x in (start, end, score)):
            raise ValueError("Nonfinite alignment")
        if start < previous - 1e-6 or not 0 <= start < end <= duration + 1e-6:
            raise ValueError("Nonmonotonic/out-of-bounds alignment")
        if score < min_score:
            raise ValueError("Low confidence alignment")
        previous = end


def merge_intervals(intervals, duration):
    result = []
    for start, end in sorted(intervals):
        if not all(math.isfinite(t) for t in (start, end)) or not 0 <= start < end <= duration + 1e-5:
            raise ValueError("Invalid activity interval")
        end = min(end, duration)
        if result and start <= result[-1][1]:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([start, end])
    return result


def overlap_metrics(activity, duration):
    """Half-open intervals, union per speaker before summing activity.

    For N=2, overlap/activity = D2/(D1+2*D2). Also expose 2*D2/activity,
    the fraction of all active speaker-seconds that occurs in overlap.
    """
    if not math.isfinite(duration) or duration <= 0 or len(activity) < 2:
        raise ValueError("Need a positive mixture duration and >=2 speakers")
    merged = {s: merge_intervals(v, duration) for s, v in activity.items()}
    events = {}
    for intervals in merged.values():
        for start, end in intervals:
            events[start] = events.get(start, 0) + 1
            events[end] = events.get(end, 0) - 1
    previous, active, overlap, union, speaker_seconds, overlap_speaker_seconds = 0., 0, 0., 0., 0., 0.
    for position, delta in sorted(events.items()):
        width = position - previous
        speaker_seconds += active * width
        if active:
            union += width
        if active >= 2:
            overlap += width
            overlap_speaker_seconds += active * width
        active += delta
        previous = position
    if speaker_seconds <= 0:
        raise ValueError("No speaker activity")
    return dict(overlap_seconds=overlap, mixture_seconds=duration,
                speaker_activity_seconds=speaker_seconds, union_activity_seconds=union,
                overlap_timeline_ratio=overlap / duration,
                overlap_to_speaker_activity_ratio=overlap / speaker_seconds,
                overlapping_speaker_seconds_ratio=overlap_speaker_seconds / speaker_seconds,
                activity=merged,
                activity_definition="union of forced-aligned word intervals per speaker; not VAD or whole-utterance spans")
