# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "datasets>=4.7.0",
#   "Levenshtein",
#   "nltk",
#   "pyrallis",
#   "tqdm",
# ]
# ///
"""Apply span-boundary repair to all `shard_xxxx.jsonl` files under an annotations root.

Walks the input root recursively, finds every file matching `shard_<digits>.jsonl`
(skipping `index.jsonl` and previously-produced `*.jsonl.repaired`), and writes a
repaired counterpart next to each input named `shard_xxxx.jsonl.repaired`.

Each shard is written to `shard_xxxx.jsonl.repaired.tmp` and atomically renamed to
`shard_xxxx.jsonl.repaired` on completion, so an interrupted run leaves only complete
outputs. On rerun, shards whose final `.repaired` already exists are skipped.

Sharding is the unit of parallelism: a worker pool processes shards concurrently.
Each worker streams its shard line-by-line and is independent of the others.
"""
import json
import re
import string
import sys
from collections import Counter
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import nltk
import pyrallis
from Levenshtein import distance as _lev_distance
from nltk.corpus import stopwords as _nltk_stop
from nltk.stem import PorterStemmer
from tqdm import tqdm

from annotation.common import Annotation, extract_annotations

# ---------------------------------------------------------------------------
# NLTK resources (downloaded once in main before fork; workers inherit cache).
# ---------------------------------------------------------------------------
for _resource in ('corpora/stopwords', 'corpora/words',
                  'taggers/averaged_perceptron_tagger_eng', 'tokenizers/punkt_tab'):
    try:
        nltk.data.find(_resource)
    except LookupError:
        nltk.download(_resource.split('/')[-1], quiet=True)

from nltk.corpus import words as _nltk_words

STOPWORDS = set(_nltk_stop.words('english'))
PUNCT = set(string.punctuation)
_stemmer = PorterStemmer()
# NLTK's words corpus is mostly base forms — plurals/inflected forms (`levels`,
# `deputies`) aren't in it. Pre-stem the corpus so the concat-artifact vocab check
# below can match inflected forms via their Porter stem.
ENGLISH_WORDS = {w.lower() for w in _nltk_words.words()}
ENGLISH_STEMS = {_stemmer.stem(w) for w in ENGLISH_WORDS}


def _is_valid_english_word(w: str) -> bool:
    if not w:
        return False
    wl = w.lower()
    if wl in ENGLISH_WORDS:
        return True
    return _stemmer.stem(wl) in ENGLISH_STEMS

# ---------------------------------------------------------------------------
# Repair pipeline.
# ---------------------------------------------------------------------------

TRUNCATION_HEAD_WORDS = {
    'the', 'a', 'an',
    'and', 'or', 'but',
    'of', 'to', 'in', 'on', 'at', 'by', 'with', 'for', 'from', 'as', 'into', 'about',
    'is', 'was', 'were', 'are', 'be', 'been', 'being',
    'this', 'that', 'these', 'those',
    'it', 'its',
}
_word_token_re = re.compile(r"[A-Za-z0-9]+(?:[-'’][A-Za-z0-9]+)*")
WINDOW_CHARS = 80
MAX_REPAIRED_SPAN_CHARS = 200
MERGE_GAP_MAX = 12
QA_NEAR_DUP_Q_THRESH = 0.75
QA_NEAR_DUP_A_THRESH = 0.75


def _stems(words: list[str]) -> set[str]:
    return {_stemmer.stem(w.lower()) for w in words if w}


def content_tokens(s: str) -> list[str]:
    toks = [t.lower() for t in _word_token_re.findall(s)]
    return [t for t in toks if t not in STOPWORDS]


def is_word_char(c: str) -> bool:
    return ('a' <= c <= 'z') or ('A' <= c <= 'Z') or ('0' <= c <= '9') or c == '_'


def _alnum_run_left(text: str, pos: int) -> str:
    i = pos
    while i > 0 and is_word_char(text[i - 1]):
        i -= 1
    return text[i:pos]


def _alnum_run_right(text: str, pos: int) -> str:
    j = pos
    while j < len(text) and is_word_char(text[j]):
        j += 1
    return text[pos:j]


def _looks_like_concat_artifact(left: str, right: str) -> bool:
    if not left or not right:
        return False
    if len(left) >= 2 and left.isupper():
        if right[0].islower():
            return True
        if len(right) >= 2 and right[0].isupper() and right[1].islower():
            return True
    if left[-1].islower() and right[0].isupper():
        return True
    return False


def _has_letter_to_digit_boundary(left: str, right: str) -> bool:
    if not left or not right:
        return False
    return left[-1].isalpha() and right[0].isdigit()


def _has_digit_to_upper_boundary(left: str, right: str) -> bool:
    # digit -> lowercase (e.g. "100x", "42mm", "30yr") is a unit suffix worth keeping;
    # digit -> Uppercase (e.g. "2021Read", "1850Established") is a concat artifact.
    if not left or not right:
        return False
    return left[-1].isdigit() and right[0].isupper()


def _both_halves_in_answer(left: str, right: str, answer: str | None) -> bool:
    if not answer:
        return False
    a_lower = answer.lower()
    return left.lower() in a_lower and right.lower() in a_lower


def _looks_like_word_glued_concat(left: str, right: str, answer: str | None) -> bool:
    # Lowercase->lowercase or proper-noun->lowercase cuts where the right side is a real
    # English word but the run-on isn't. Catches `monkey|and`, `Schweitzer|paints`,
    # `Sturgess|portrayed`, `JohnstownFlood|that`. Skip when the merged form is itself a
    # valid word (`under|stand`), when the merged form appears in the answer (`Tah|iti`
    # for answer `Tahiti`), or when *both* halves appear in the answer separately
    # (answer `Schweitzer paints`) — there the run-on is just a missing-space surface form.
    if not left or not right:
        return False
    combined = (left + right).lower()
    if combined in ENGLISH_WORDS:
        return False
    if answer and combined in answer.lower():
        return False
    if _both_halves_in_answer(left, right, answer):
        return False
    if not _is_valid_english_word(right):
        return False
    # Block when left is also a vocab word (the original `monkey|and` rule) OR when
    # left isn't a vocab word but is a complete proper-noun-shaped fragment — i.e. the
    # cut sits at a clean word boundary and right is a normal English word that just
    # happens to be glued onto it. We treat any non-empty left as such a fragment when
    # right is a vocab word, since a real mid-word truncation would have the *combined*
    # form in vocab (already excluded above).
    return True


def _adjacent_token_after(text: str, pos: int):
    return _word_token_re.search(text, pos)


def _adjacent_token_before(text: str, pos: int):
    last = None
    for m in _word_token_re.finditer(text, 0, pos):
        last = m
    return last


def span_is_all_stopwords(span_text: str) -> bool:
    toks = [w.lower() for w in _word_token_re.findall(span_text)]
    return bool(toks) and all(w in STOPWORDS for w in toks)


@dataclass
class Suspicion:
    mid_word_left: bool = False
    mid_word_right: bool = False
    stop_only: bool = False
    prev_token_in_answer: bool = False
    next_token_in_answer: bool = False

    @property
    def any(self) -> bool:
        return any((self.mid_word_left, self.mid_word_right, self.stop_only,
                    self.prev_token_in_answer, self.next_token_in_answer))


def assess_span(text: str, ann: Annotation) -> Suspicion:
    s = Suspicion()
    if 0 < ann.span_start < len(text):
        s.mid_word_left = is_word_char(text[ann.span_start - 1]) and is_word_char(text[ann.span_start])
    if 0 < ann.span_end < len(text):
        s.mid_word_right = is_word_char(text[ann.span_end - 1]) and is_word_char(text[ann.span_end])
    span_inner = ann.annotated_text.strip().lower()
    s.stop_only = span_inner in TRUNCATION_HEAD_WORDS or (
        span_inner != '' and all(t in TRUNCATION_HEAD_WORDS for t in _word_token_re.findall(span_inner)))
    answer = ann.annotation_answer or ''
    if answer and span_is_all_stopwords(ann.annotated_text):
        ans_stems = _stems(_word_token_re.findall(answer))
        nxt = _adjacent_token_after(text, ann.span_end)
        if nxt and nxt.start() >= ann.span_end:
            tok = nxt.group(0).lower()
            if tok not in STOPWORDS and _stemmer.stem(tok) in ans_stems:
                s.next_token_in_answer = True
        prv = _adjacent_token_before(text, ann.span_start)
        if prv and prv.end() <= ann.span_start:
            tok = prv.group(0).lower()
            if tok not in STOPWORDS and _stemmer.stem(tok) in ans_stems:
                s.prev_token_in_answer = True
    return s


def _candidate_substrings(text: str, lo: int, hi: int, target: str):
    if not target:
        return
    needle = target.lower()
    hay = text.lower()
    i = lo
    while True:
        j = hay.find(needle, i, hi)
        if j == -1:
            return
        yield j, j + len(target)
        i = j + 1


def _closest_to(span_start: int, span_end: int, candidates):
    mid = (span_start + span_end) / 2
    best = None
    best_d = None
    for s, e in candidates:
        d = abs((s + e) / 2 - mid)
        if s <= span_start and e >= span_end:
            d -= 1.0
        if best_d is None or d < best_d:
            best, best_d = (s, e), d
    return best


def repair_by_answer_search(text: str, ann: Annotation):
    answer = ann.annotation_answer
    if not answer:
        return None
    lo = max(0, ann.span_start - WINDOW_CHARS)
    hi = min(len(text), ann.span_end + WINDOW_CHARS)
    cands = list(_candidate_substrings(text, lo, hi, answer))
    if cands:
        s, e = _closest_to(ann.span_start, ann.span_end, cands)
        return s, e, 'answer_exact'
    answer_stripped = re.sub(r'^\s*(the|a|an)\s+', '', answer, flags=re.IGNORECASE).strip()
    if answer_stripped and answer_stripped.lower() != answer.lower():
        cands = list(_candidate_substrings(text, lo, hi, answer_stripped))
        if cands:
            s, e = _closest_to(ann.span_start, ann.span_end, cands)
            return s, e, 'answer_no_article'
    return None


def repair_by_adjacent_answer_token(text: str, ann: Annotation):
    if not span_is_all_stopwords(ann.annotated_text):
        return None
    answer = ann.annotation_answer or ''
    if not answer:
        return None
    ans_stems = _stems(_word_token_re.findall(answer))
    if not ans_stems:
        return None
    s, e = ann.span_start, ann.span_end
    changed = False
    nxt = _adjacent_token_after(text, e)
    if nxt and nxt.start() >= e:
        tok = nxt.group(0).lower()
        if tok not in STOPWORDS and _stemmer.stem(tok) in ans_stems:
            e = nxt.end()
            changed = True
    prv = _adjacent_token_before(text, s)
    if prv and prv.end() <= s:
        tok = prv.group(0).lower()
        if tok not in STOPWORDS and _stemmer.stem(tok) in ans_stems:
            s = prv.start()
            changed = True
    if not changed:
        return None
    return s, e, 'adjacent_answer_token'


def repair_word_boundary(text: str, ann: Annotation):
    s, e = ann.span_start, ann.span_end
    changed = False
    if s > 0 and is_word_char(text[s - 1]) and is_word_char(text[s]):
        left_w = _alnum_run_left(text, s)
        right_w = _alnum_run_right(text, s)
        if not _looks_like_concat_artifact(left_w, right_w) and \
           not _has_letter_to_digit_boundary(left_w, right_w) and \
           not _has_digit_to_upper_boundary(left_w, right_w) and \
           not _looks_like_word_glued_concat(left_w, right_w, ann.annotation_answer):
            new_s = s - len(left_w)
            if new_s != s:
                s = new_s
                changed = True
    if e < len(text) and is_word_char(text[e - 1]) and is_word_char(text[e]):
        left_w = _alnum_run_left(text, e)
        right_w = _alnum_run_right(text, e)
        if not _looks_like_concat_artifact(left_w, right_w) and \
           not _has_letter_to_digit_boundary(left_w, right_w) and \
           not _has_digit_to_upper_boundary(left_w, right_w) and \
           not _looks_like_word_glued_concat(left_w, right_w, ann.annotation_answer):
            new_e = e + len(right_w)
            if new_e != e:
                e = new_e
                changed = True
    if not changed:
        return None
    return s, e, 'word_boundary'


NP_TAGS = {'JJ', 'JJR', 'JJS', 'NN', 'NNS', 'NNP', 'NNPS', 'CD', 'CC', 'IN', 'DT', 'POS'}
_word_with_offsets = re.compile(r"[A-Za-z0-9]+(?:[-'’][A-Za-z0-9]+)*")
_SENTENCE_BOUNDARY_RE = re.compile(r'[.!?\n]')


def _local_tokens(text: str, lo: int, hi: int):
    return [(m.group(0), m.start(), m.end()) for m in _word_with_offsets.finditer(text, lo, hi)]


def _next_sentence_boundary(text: str, start: int, end: int) -> int:
    m = _SENTENCE_BOUNDARY_RE.search(text, start, end)
    return m.start() if m else end


def _greedy_answer_extend(text: str, span_start: int, span_end: int, answer: str, sentence_end: int) -> int:
    """Walk forward token-by-token. Extend past each next token whose stem is in the
    answer's content (non-stopword) stems AND not already covered by the current span.
    Stops at sentence boundary or any token that adds no new coverage."""
    if not answer:
        return span_end
    ans_tokens = [t for t in _word_token_re.findall(answer) if t.lower() not in STOPWORDS]
    ans_stems = _stems(ans_tokens)
    if not ans_stems:
        return span_end
    covered = _stems(_word_token_re.findall(text[span_start:span_end]))
    new_end = span_end
    cursor = span_end
    while cursor < sentence_end:
        m = _word_token_re.search(text, cursor, sentence_end)
        if not m:
            break
        tok = m.group(0).lower()
        stem = _stemmer.stem(tok)
        if stem in ans_stems and stem not in covered:
            new_end = m.end()
            cursor = m.end()
            covered.add(stem)
        else:
            break
    return new_end


def repair_np_expansion(text: str, ann: Annotation):
    span_inner = ann.annotated_text.strip().lower()
    if span_inner not in TRUNCATION_HEAD_WORDS:
        return None
    lo = max(0, ann.span_start - 5)
    sentence_end = _next_sentence_boundary(text, ann.span_end, min(len(text), ann.span_end + 80))
    hi = sentence_end
    if hi <= ann.span_end:
        return None
    toks = _local_tokens(text, lo, hi)
    if not toks:
        return None
    tagged = nltk.pos_tag([t[0] for t in toks])
    start_idx = None
    for i, (_, ts, te) in enumerate(toks):
        if ts >= ann.span_start - 1 and ts <= ann.span_end:
            start_idx = i
            break
    if start_idx is None:
        return None
    end_idx = start_idx
    saw_noun = False
    for j in range(start_idx, min(len(toks), start_idx + 12)):
        tag = tagged[j][1]
        if tag not in NP_TAGS:
            break
        end_idx = j
        if tag.startswith('NN'):
            saw_noun = True
        if saw_noun and j + 1 < len(toks):
            next_tag = tagged[j + 1][1]
            if not (next_tag.startswith('NN') or next_tag.startswith('JJ') or next_tag in {'CC', 'IN'}):
                break
    if not saw_noun:
        return None
    # Trim trailing connector tokens so the span ends on a head noun or modifier.
    while end_idx > start_idx and tagged[end_idx][1] in {'IN', 'CC', 'DT', 'POS'}:
        end_idx -= 1
    new_start = ann.span_start
    new_end = toks[end_idx][2]
    if new_end > sentence_end:
        return None
    new_end = _greedy_answer_extend(text, new_start, new_end, ann.annotation_answer, sentence_end)
    if (new_start, new_end) == (ann.span_start, ann.span_end):
        return None
    return new_start, new_end, 'np_expansion'


def _norm(s: str) -> str:
    return re.sub(r'\s+', ' ', (s or '').strip().lower())


def _norm_lev_sim(a: str, b: str) -> float:
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return 0.0
    return 1.0 - _lev_distance(a, b) / max(len(a), len(b))


def _qa_near_duplicate(a: Annotation, b: Annotation) -> bool:
    if a.annotation_question is None or b.annotation_question is None:
        return False
    if a.annotation_answer is None or b.annotation_answer is None:
        return False
    return (_norm_lev_sim(a.annotation_question, b.annotation_question) >= QA_NEAR_DUP_Q_THRESH
            and _norm_lev_sim(a.annotation_answer, b.annotation_answer) >= QA_NEAR_DUP_A_THRESH)


def _crosses_distinct_sibling(ann: Annotation, s: int, e: int, other_spans) -> bool:
    for o in other_spans:
        if s < o.span_end and e > o.span_start:
            if not _qa_near_duplicate(ann, o):
                return True
    return False


def repair_span(text: str, ann: Annotation, suspicion: Suspicion, other_spans=()):
    if not suspicion.any:
        return None
    for fn in (repair_by_answer_search, repair_by_adjacent_answer_token,
               repair_word_boundary, repair_np_expansion):
        out = fn(text, ann)
        if out is None:
            continue
        s, e, kind = out
        if not (0 <= s < e <= len(text)):
            continue
        if e - s > MAX_REPAIRED_SPAN_CHARS:
            continue
        if e <= ann.span_start or s >= ann.span_end:
            continue
        s = min(s, ann.span_start)
        e = max(e, ann.span_end)
        if (s, e) == (ann.span_start, ann.span_end):
            continue
        if _crosses_distinct_sibling(ann, s, e, other_spans):
            continue
        return s, e, kind
    return None


def _gap_is_close(text: str, a_end: int, b_start: int) -> bool:
    if a_end >= b_start:
        return True
    gap = text[a_end:b_start]
    if len(gap) > MERGE_GAP_MAX:
        return False
    return all(c.isspace() or c in PUNCT for c in gap)


def _answers_share_content(a: Annotation, b: Annotation) -> bool:
    a_ct = set(content_tokens(a.annotation_answer or ''))
    b_ct = set(content_tokens(b.annotation_answer or ''))
    if not a_ct or not b_ct:
        return False
    return bool(a_ct & b_ct)


def _pick_better_qa(text: str, span_text: str, a: Annotation, b: Annotation) -> Annotation:
    span_ct = set(content_tokens(span_text))
    def score(ann: Annotation) -> float:
        ans_ct = set(content_tokens(ann.annotation_answer or ''))
        if not ans_ct:
            return 0.0
        return len(ans_ct & span_ct) / len(ans_ct)
    return a if score(a) >= score(b) else b


def merge_repaired_spans(text: str, anns: list[Annotation], repaired_idx: set[int]):
    if not anns:
        return anns
    paired = sorted(zip(anns, [i in repaired_idx for i in range(len(anns))]),
                    key=lambda pa: (pa[0].span_start, pa[0].span_end))
    merged = [paired[0]]
    for cur_ann, cur_rep in paired[1:]:
        prev_ann, prev_rep = merged[-1]
        overlaps = cur_ann.span_start < prev_ann.span_end
        either = prev_rep or cur_rep
        close = _gap_is_close(text, prev_ann.span_end, cur_ann.span_start)
        if overlaps:
            reason = 'overlap'
        elif close and either and _answers_share_content(prev_ann, cur_ann):
            reason = 'shared_answer_token'
        elif close and either and _qa_near_duplicate(prev_ann, cur_ann):
            reason = 'qa_near_duplicate'
        else:
            reason = None
        if reason:
            new_start = prev_ann.span_start
            new_end = max(prev_ann.span_end, cur_ann.span_end)
            new_text = text[new_start:new_end]
            keep = _pick_better_qa(text, new_text, prev_ann, cur_ann)
            merged[-1] = (Annotation(span_start=new_start, span_end=new_end,
                                     annotated_text=new_text,
                                     annotation_question=keep.annotation_question,
                                     annotation_answer=keep.annotation_answer), True)
        else:
            merged.append((cur_ann, cur_rep))
    return [p[0] for p in merged]


def _xml_attr_escape(s: str) -> str:
    # extract_annotations is a regex parser that does NOT decode XML entities, so any
    # `&amp;` we introduce would round-trip as the literal string "&amp;". Extracted q/a
    # values cannot contain unescaped `"` (the regex stops at the first `"`), so wrapping
    # in "..." is sufficient — no escaping needed.
    return s


def rebuild_annotated_text(text: str, anns: list[Annotation]) -> str:
    out = []
    cursor = 0
    for a in sorted(anns, key=lambda x: (x.span_start, x.span_end)):
        if a.span_start < cursor:
            continue
        out.append(text[cursor:a.span_start])
        attrs = []
        if a.annotation_question is not None:
            attrs.append(f' q="{_xml_attr_escape(a.annotation_question)}"')
        if a.annotation_answer is not None:
            attrs.append(f' a="{_xml_attr_escape(a.annotation_answer)}"')
        out.append(f'<FACT{"".join(attrs)}>{text[a.span_start:a.span_end]}</FACT>')
        cursor = a.span_end
    out.append(text[cursor:])
    return ''.join(out)


def repair_document(annotated_text: str) -> str:
    anns, text = extract_annotations(annotated_text)
    out_anns: list[Annotation] = []
    repaired_idx: set[int] = set()
    for i, a in enumerate(anns):
        s = assess_span(text, a)
        if not s.any:
            out_anns.append(a)
            continue
        others = [b for j, b in enumerate(anns) if j != i]
        repair = repair_span(text, a, s, others)
        if repair is None:
            out_anns.append(a)
            continue
        new_start, new_end, _ = repair
        out_anns.append(Annotation(
            span_start=new_start, span_end=new_end,
            annotated_text=text[new_start:new_end],
            annotation_question=a.annotation_question,
            annotation_answer=a.annotation_answer,
        ))
        repaired_idx.add(len(out_anns) - 1)
    merged = merge_repaired_spans(text, out_anns, repaired_idx)
    return rebuild_annotated_text(text, merged)


# ---------------------------------------------------------------------------
# Driver: walk shards, dispatch to a process pool.
# ---------------------------------------------------------------------------

SHARD_RE = re.compile(r'^shard_\d+\.jsonl$')


def find_shards(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob('shard_*.jsonl') if SHARD_RE.match(p.name))


def process_shard(shard_path: Path) -> dict:
    out_path = shard_path.with_name(shard_path.name + '.repaired')
    tmp_path = out_path.with_name(out_path.name + '.tmp')
    n_docs = 0
    n_changed = 0
    n_skipped = 0
    with shard_path.open() as fin, tmp_path.open('w') as fout:
        for line in fin:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                n_skipped += 1
                continue
            n_docs += 1
            repaired = repair_document(d['annotated_text'])
            if repaired != d['annotated_text']:
                n_changed += 1
            d['annotated_text'] = repaired
            fout.write(json.dumps(d) + '\n')
    tmp_path.replace(out_path)
    return {'shard': str(shard_path), 'docs': n_docs, 'changed': n_changed, 'skipped': n_skipped}


@dataclass
class Config:
    annotations_root: Path
    num_workers: int


@pyrallis.wrap()
def main(cfg: Config) -> None:
    all_shards = find_shards(cfg.annotations_root)
    shards = [s for s in all_shards if not s.with_name(s.name + '.repaired').exists()]
    skipped_existing = len(all_shards) - len(shards)
    print(f'Found {len(all_shards)} shards under {cfg.annotations_root}; '
          f'{skipped_existing} already repaired, {len(shards)} to process', flush=True)
    if not shards:
        return

    totals: Counter = Counter()
    with Pool(cfg.num_workers) as pool:
        with tqdm(total=len(shards), desc='shards', unit='shard') as pbar:
            for result in pool.imap_unordered(process_shard, shards):
                totals['docs'] += result['docs']
                totals['changed'] += result['changed']
                totals['skipped'] += result['skipped']
                pbar.update(1)
                pbar.set_postfix(docs=totals['docs'], changed=totals['changed'],
                                 bad_lines=totals['skipped'])

    print(f'Done. shards={len(shards)}  docs={totals["docs"]}  '
          f'changed_docs={totals["changed"]}  skipped_lines={totals["skipped"]}', flush=True)


if __name__ == '__main__':
    main()
