"""Utterance ORC-WER and explicitly defined two-speaker PI-WER.

PI concatenates each distinct reference speaker's complete utterances in start,
end, utterance-ID order and minimizes over the two branch permutations. It is
the two-speaker concatenated permutation formulation (a restricted cpWER), not
ORC. ORC may assign each reference utterance to a different output branch.
"""
import importlib.metadata

from eval_common import base_pi_score, normalized, ordered


def pi_wer(segments, hypotheses):
    speakers = sorted({s['speaker'] for s in segments})
    if len(hypotheses) != 2:
        raise ValueError('Exactly two output branches required')
    if len(speakers) != 2:
        return dict(wer=None, reason='PI-WER defined here only for exactly two distinct reference speakers',
                    reference_speakers=len(speakers))
    refs = [' '.join(s['raw_text'] for s in ordered(segments) if s['speaker'] == speaker)
            for speaker in speakers]
    result = base_pi_score(refs, hypotheses)
    result.update(metric='two-speaker chronological concatenation PI-WER',
                  reference_speaker_order=speakers,
                  assignment_role='scoring oracle only; not model diarization')
    return result


def orc_wer(segments, hypotheses):
    if importlib.metadata.version('meeteval') != '0.4.3':
        raise RuntimeError('MeetEval must be exactly 0.4.3')
    from meeteval.wer.wer import orc_word_error_rate
    rows = ordered(segments)
    # Same interface as pinned icefall.utils.write_surt_error_stats. Lists retain
    # utterance boundaries and chronological order; no speaker concatenation.
    refs = [normalized(s['raw_text']) for s in rows]
    hyps = [normalized(h) for h in hypotheses]
    if len(hyps) != 2 or not sum(len(r.split()) for r in refs):
        raise ValueError('Need nonempty utterance references and exactly two branches')
    er = orc_word_error_rate(refs, hyps)
    return dict(metric='ORC-WER; MeetEval 0.4.3; primary', wer=er.errors / er.length,
                errors=int(er.errors), substitutions=int(er.substitutions),
                deletions=int(er.deletions), insertions=int(er.insertions), words=int(er.length),
                oracle_assignment=list(er.assignment),
                oracle_utterance_ids=[s['utterance_id'] for s in rows],
                assignment_role='scoring oracle only; not model diarization')


def aggregate(scores, metric):
    eligible = [r[metric] for r in scores if r[metric]['wer'] is not None]
    totals = {key: sum(r[key] for r in eligible)
              for key in ('errors', 'substitutions', 'deletions', 'insertions', 'words')}
    return dict(**totals, wer=totals['errors'] / totals['words'] if totals['words'] else None,
                scored_samples=len(eligible), na_samples=len(scores) - len(eligible),
                aggregation='sum(errors)/sum(reference words), including failed decode as empty')
