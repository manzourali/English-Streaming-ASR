"""Compare saved CV27 transcripts against the frozen training text on CPU."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time


WORK = Path('/kaggle/working/surt-cv27-phase1')


def locate(override, local, marker, setting):
    if override:
        folder = Path(override)
    elif (local / marker).is_file():
        return local
    else:
        pattern = f'**/{local.name}/{marker}'
        hits = list(Path('/kaggle/input').glob(pattern))
        if len(hits) != 1:
            raise FileNotFoundError(f'Found {len(hits)} copies of {marker}. Set {setting} to its run directory.')
        folder = hits[0].parents[len(Path(marker).parts) - 1]
    if not (folder / marker).is_file():
        raise FileNotFoundError(f'Check {setting}. Expected {folder / marker}')
    return folder


def read_input(path, digests, expected=None):
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected and digest != expected:
        raise ValueError(f'Unexpected SHA-256 for {path.name}. Check the saved version.')
    digests[f'{path.parent.name}/{path.name}'] = digest
    return data


def indexed(data, count):
    rows = {}
    for line in data.splitlines():
        item = json.loads(line)
        key = item['source_id']
        if key in rows:
            raise ValueError('Repeated source ID')
        rows[key] = item
    if len(rows) != count:
        raise ValueError(f'Expected {count} records, found {len(rows)}')
    return rows


def alignment(ref, hyp):
    # Match paired_review.edits: prefer diagonal, then deletion, then insertion on ties.
    costs = [list(range(len(hyp) + 1))]
    for i, word in enumerate(ref, 1):
        prev = costs[-1]
        row = [i]
        for j, guess in enumerate(hyp, 1):
            row.append(min(prev[j - 1] + (word != guess), prev[j] + 1, row[-1] + 1))
        costs.append(row)
    i, j = len(ref), len(hyp)
    while i or j:
        if i and j and costs[i][j] == costs[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            i -= 1
            j -= 1
            yield ref[i], 'matched_words' if ref[i] == hyp[j] else 'substitutions'
        elif i and costs[i][j] == costs[i - 1][j] + 1:
            i -= 1
            yield ref[i], 'deletions'
        else:
            j -= 1
            yield None, 'insertions'


def character_distance(ref, hyp):
    prev = list(range(len(hyp) + 1))
    for i, char in enumerate(ref, 1):
        row = [i]
        for j, guess in enumerate(hyp, 1):
            row.append(min(prev[j - 1] + (char != guess), prev[j] + 1, row[-1] + 1))
        prev = row
    return prev[-1]


def band(value, bounds):
    low = 0
    for high in bounds:
        if value <= high:
            return str(low) if low == high else f'{low}-{high}'
        low = high + 1
    return f'{low}+'


def rates(counts):
    return dict(counts, wer=counts['word_errors'] / counts['reference_words'],
                cer=counts['character_errors'] / counts['reference_characters'])


def review_panel(label, clips, predictions, expected, sentences, vocabulary, config):
    if clips.keys() != predictions.keys():
        raise ValueError(f'Unmatched IDs in {label}')
    totals = Counter()
    speakers = defaultdict(Counter)
    strata = defaultdict(Counter)
    by_frequency = defaultdict(Counter)
    for index, (key, clip) in enumerate(clips.items(), 1):
        reference = clip['text_normalized']
        saved = predictions[key]
        if saved['reference'] != reference or not reference.strip():
            raise ValueError(f'Invalid reference in {label}')
        hypothesis = saved['hypothesis']
        ref, hyp = reference.split(), hypothesis.split()
        chars = ''.join(ref)
        score = Counter(clips=1, reference_words=len(ref), reference_characters=len(chars),
                        character_errors=character_distance(chars, ''.join(hyp)),
                        exact_matches=int(reference == hypothesis), empty_texts=int(not hypothesis),
                        unseen_words=sum(word not in vocabulary for word in ref))
        for word, operation in alignment(ref, hyp):
            score[operation] += 1
            if word is not None:
                group = by_frequency[band(vocabulary[word], config['word_frequency_upper_bounds'])]
                group['reference_words'] += 1
                group[operation] += 1
        score['word_errors'] = score['deletions'] + score['substitutions'] + score['insertions']
        totals.update(score)
        speakers[clip['speaker_hash']].update(score)
        strata['seen_sentence' if reference in sentences else 'new_sentence'].update(score)
        strata['has_unseen_word' if score['unseen_words'] else 'all_words_seen'].update(score)
        strata['length_' + band(len(ref), config['sentence_length_upper_bounds'])].update(score)
        if index % 512 == 0 or index == len(clips):
            print(f'{label} | {index}/{len(clips)} clips', flush=True)
    for name in ('word_errors', 'reference_words', 'exact_matches', 'substitutions', 'deletions',
                 'insertions', 'empty_texts', 'character_errors', 'reference_characters'):
        if name in expected and totals[name] != expected[name]:
            raise ValueError(f'{label} does not reproduce {name}')
    if 'empty_normalized_texts' in expected and totals['empty_texts'] != expected['empty_normalized_texts']:
        raise ValueError(f'{label} does not reproduce empty transcript count')
    for counts in by_frequency.values():
        counts['sd_rate'] = (counts['substitutions'] + counts['deletions']) / counts['reference_words']
    macro = sum(s['word_errors'] / s['reference_words'] for s in speakers.values()) / len(speakers)
    result = dict(overall=rates(totals), speakers=len(speakers), equal_speaker_wer=macro,
                  strata={k: rates(v) for k, v in strata.items()}, train_word_frequency=by_frequency)
    print(f"{label} | WER {result['overall']['wer']:.2%} | CER {result['overall']['cer']:.2%}", flush=True)
    return result


def gap(old, new):
    # Symmetric decomposition of the S+D rate. Insertions have no reference word.
    left, right = old['train_word_frequency'], new['train_word_frequency']
    a, b = old['overall'], new['overall']
    result = dict(wer_gap_pp=100 * (b['wer'] - a['wer']),
                  insertion_gap_pp=100 * (b['insertions']/b['reference_words'] - a['insertions']/a['reference_words']))
    if left.keys() != right.keys():
        return dict(result, frequency_mix_pp=None, within_frequency_pp=None)
    mix = within = 0.0
    for group in left:
        p = left[group]['reference_words'] / a['reference_words']
        q = right[group]['reference_words'] / b['reference_words']
        x, y = left[group]['sd_rate'], right[group]['sd_rate']
        mix += (q - p) * (x + y) / 2
        within += (y - x) * (p + q) / 2
    return dict(result, frequency_mix_pp=100 * mix, within_frequency_pp=100 * within)


def main(config, dev_dir, run_root, source_sha):
    start = time.monotonic()
    digests = {}
    attempt = config['attempt']
    review_root = locate(dev_dir, WORK / 'dev-reviews' / attempt, 'dev-review.json', 'DEV_DIR')
    report = json.loads(read_input(review_root / 'dev-review.json', digests, config['report_sha256']))
    if report['attempt'] != attempt or report['test_scored']:
        raise ValueError('Unexpected development review')
    arms = report['policy']['arms']
    root = locate(run_root, WORK / 'rnnt-epoch8', arms['B']['attempt'] + '/rnnt-epoch8.json', 'RUN_ROOT')
    print('Reading the saved development and validation transcripts', flush=True)
    dev = indexed(read_input(review_root / 'PRIVATE-dev.jsonl', digests, report['manifest_sha256']), 2048)
    saved = indexed(read_input(review_root / 'PRIVATE-dev-predictions.jsonl', digests), len(dev))
    if saved.keys() != dev.keys():
        raise ValueError('Saved development IDs differ from the manifest')
    training = {}
    for arm, pin in arms.items():
        folder = root / pin['attempt']
        training[arm] = json.loads(read_input(folder / 'rnnt-epoch8.json', digests, pin['report_sha256']))
    frozen = root / arms['B']['attempt'] / 'PRIVATE-parent/freeze'
    pins = training['B']['identity']
    validation = indexed(read_input(frozen / 'validation.jsonl', digests, pins['validation_sha256']), 256)
    train = indexed(read_input(frozen / 'train.jsonl', digests, pins['train_sha256']), 30411)
    sentences = set()
    vocabulary = Counter()
    for row in train.values():
        if row['split'] != 'train':
            raise ValueError('Unexpected training split')
        sentences.add(row['text_normalized'])
        vocabulary.update(row['text_normalized'].split())
    results = {}
    for arm, pin in arms.items():
        name = 'A_final' if arm == 'A' else 'B'
        last = training[arm]['history'][-1]
        if last['checkpoint']['sha256'] != report['checkpoints'][name]['sha256']:
            raise ValueError('Endpoint mismatch')
        path = root / pin['attempt'] / f"PRIVATE-val-{last['step']:06}.jsonl"
        old = review_panel(name + ' validation', validation, indexed(read_input(path, digests), 256),
                           last['validation'], sentences, vocabulary, config)
        predictions = {key: dict(reference=row['reference'], hypothesis=row['hypotheses'][name])
                       for key, row in saved.items()}
        new = review_panel(name + ' dev', dev, predictions, report['results'][name], sentences, vocabulary, config)
        results[name] = dict(validation=old, dev=new, dev_minus_validation=gap(old, new))
    base = WORK / 'dev-error-reviews'
    base.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='errors.', dir=base))
    result = dict(attempt=out.name, config=config, source_sha256=source_sha, python=sys.version,
                  input_sha256=digests, parent_attempt=report['attempt'], scorer=report['scorer'],
                  results=results, optimizer_updates=0, test_scored=False, elapsed_seconds=time.monotonic()-start,
                  limitations=report['limitations'] + ['Descriptive decomposition only. Word frequency uses normalized train words, not BPE IDs.'])
    target = out / 'dev-error-review.json'
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print('Share only the aggregate report', target, flush=True)


if __name__ == '__main__':
    here = Path(__file__).resolve()
    project = here.parents[2]
    config = json.loads((project / 'configs/surt_cv27_phase1/dev_error_review.json').read_bytes())
    source = here.read_text(encoding='utf-8').split("\nif __name__ ==", 1)[0]
    digest = hashlib.sha256(source.encode()).hexdigest()
    target = project / 'outputs/33_cv27_dev_error_review_cell.txt'
    target.parent.mkdir(exist_ok=True)
    header = ("# Paste this entire cell into a private Kaggle notebook. CPU only.\n"
              "DEV_DIR = ''  # Optional path to dev.eHGraT from Notebook 32.\n"
              "RUN_ROOT = ''  # Optional path to rnnt-epoch8 containing both arms from Notebook 31.\n\n")
    target.write_text(header + source + f"\nmain({config!r}, DEV_DIR, RUN_ROOT, {digest!r})\n", encoding='utf-8')
