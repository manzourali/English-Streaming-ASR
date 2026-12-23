"""Frozen single-speaker CFT scoring for one or two output channels."""

from collections import Counter
import unicodedata


def normalize(text, language):
    # Preserve text from both scripts so cross-language mistakes are scored.
    if language == "fa":
        text = unicodedata.normalize("NFC", text.translate(str.maketrans({"ي": "ی", "ك": "ک"})))
    elif language == "en":
        text = unicodedata.normalize("NFKC", text).upper().replace("’", "'")
        text = "".join(" " if unicodedata.category(char).startswith("P") and char not in "'⁇" else char
                       for char in text)
    else:
        raise ValueError(f"Unsupported scoring language: {language}")
    return " ".join(text.split())


def edits(reference, hypothesis):
    """Levenshtein counts; ties prefer diagonal, then deletion, then insertion."""
    previous = [(0, 0, i) for i in range(len(hypothesis) + 1)]
    for i, ref in enumerate(reference, 1):
        current = [(0, i, 0)]
        for j, hyp in enumerate(hypothesis, 1):
            s, d, ins = previous[j - 1]
            diagonal = (s + int(ref != hyp), d, ins)
            s, d, ins = previous[j]
            deletion = (s, d + 1, ins)
            s, d, ins = current[-1]
            insertion = (s, d, ins + 1)
            current.append(min((diagonal, deletion, insertion), key=sum))
        previous = current
    return previous[-1]


def counts(reference, hypotheses, assigned, unit):
    def units(text):
        return text.split() if unit == "word" else list("".join(text.split()))
    ref = units(reference)
    s, d, ins = edits(ref, units(hypotheses[assigned]))
    ins += sum(len(units(text)) for i, text in enumerate(hypotheses) if i != assigned)
    return {f"{unit}_substitutions": s, f"{unit}_deletions": d, f"{unit}_insertions": ins,
            f"{unit}_errors": s + d + ins, f"reference_{unit}s": len(ref)}


def score(reference, hypotheses, language):
    if len(hypotheses) not in (1, 2):
        raise ValueError("Expected one or two output streams")
    reference = normalize(reference, language)
    hypotheses = [normalize(hyp, language) for hyp in hypotheses]
    if not reference:
        raise ValueError("Empty normalized Dev reference")
    word_trials = [counts(reference, hypotheses, i, "word") for i in range(len(hypotheses))]
    assigned = min(range(len(hypotheses)), key=lambda i: word_trials[i]["word_errors"])
    result = {**word_trials[assigned], **counts(reference, hypotheses, assigned, "character"),
              "clips": 1, "empty_utterances": int(not any(hypotheses)),
              "empty_branches": sum(not hyp for hyp in hypotheses),
              "extra_nonempty_branches": sum(bool(hyp) for i, hyp in enumerate(hypotheses) if i != assigned),
              "exact_matches": int(hypotheses[assigned] == reference and not any(hyp for i, hyp in enumerate(hypotheses) if i != assigned))}
    if language == "fa":
        ref = reference.replace("\u200c", " ")
        hyps = [hyp.replace("\u200c", " ") for hyp in hypotheses]
        # Use the same assignment as the primary WER/CER.
        alternate = counts(ref, hyps, assigned, "word")
        result.update(zwnj_as_space_word_errors=alternate["word_errors"],
                      zwnj_as_space_reference_words=alternate["reference_words"])
    return reference, hypotheses, assigned, result


def aggregate(results):
    totals = Counter()
    for result in results:
        totals.update(result)
    if not totals["clips"] or not totals["reference_words"] or not totals["reference_characters"]:
        raise ValueError("Cannot score an empty panel")
    data = dict(totals, wer=totals["word_errors"] / totals["reference_words"],
                cer=totals["character_errors"] / totals["reference_characters"])
    if totals["zwnj_as_space_reference_words"]:
        data["zwnj_as_space_wer"] = totals["zwnj_as_space_word_errors"] / totals["zwnj_as_space_reference_words"]
    return data
