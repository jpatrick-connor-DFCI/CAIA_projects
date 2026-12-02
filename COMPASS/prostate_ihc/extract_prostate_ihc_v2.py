"""Step 1, v2: broader extraction of NE-positive and AR-axis-negative IHC for the same prostate cohort.

v1 (``extract_prostate_ihc``) is left unchanged. v2 reads **only v1's step-1 outputs** (``ihc_extraction/intermediate/``:
``prostate_cohort.parquet`` and ``prostate_ihc_long.parquet``), never the raw pathology extracts. The cohort is v1's.
The evidence is v1's long table: each stained report line (``RAW_TEXT``) and each stained part's structured histology
and diagnosis text. v2 widens it in five ways (user-approved 2026-12-01):

* **Synonyms.** The re-parse finds synaptophysin/SYP, chromogranin/CgA/CHGA, INSM1, CD56/NCAM, ASCL1/MASH1,
  NEUROD1, DLL3 (NE); AR/androgen receptor, PSA/KLK3, PSAP/PrAP/ACPP, NKX3.1, PSMA/FOLH1, prostein/P501S/SLC45A3,
  HOXB13 (AR axis); AMACR and PTEN, as in v1. ASCL1, NEUROD1, DLL3 (NE) and HOXB13 (AR axis) join the panels.
* **Group statements.** "positive for neuroendocrine markers" gives ``NE markers (group)``; "negative for prostatic
  markers" gives ``Prostate markers (group)``.
* **A fixed polarity parser** (:func:`polarity_v2`) replaces v1's ``polarity``. v1 read "PSMA staining is negative" as
  positive; v2 reads it as negative. "pending" / "ordered" / "noncontributory" give no call. Mentions about benign or
  background cells get ``target == 'background'``. Weak / focal / patchy staining is flagged (``weak_focal``). v1's
  ``supplement`` rows are dropped and re-derived by this parser from the same lines.
* **Diagnosis text.** The part's diagnosis text (carried on v1's long rows) is parsed sentence by sentence too
  (``source == 'v2_diagnosis'``). Sentences already in a stain line of the same accession are skipped, as are
  sentences about prior specimens.
* **NE histology.** Small cell or neuroendocrine carcinoma (also NE differentiation / features, NEPC, treatment-emergent
  NE) on the part's structured histology or diagnosis text gives a ``marker_norm == 'NE histology'`` row
  (``target == 'histology'``). Negated, differential, prior-history and non-prostate-primary (lung, bladder,
  urothelial, Merkel) mentions are skipped. Neuroendocrine *tumour* and carcinoid are not matched.

Coverage limit of the intermediate-only input (user-approved 2026-12-01): diagnosis text and histology exist only for
parts with at least one v1 panel stain row, and only lines on which v1 kept a stain row are re-parsed. A part with NE
histology but no stain is not seen.

Extractor rows keep their results and still win where the same line gave the same marker. The NE / AR-axis calls
are made in ``oncopanel_ihc_v2`` (per report part, then any part).

Outputs (``v2/intermediate``): ``prostate_cohort.parquet`` (v1's) and ``prostate_ihc_long.parquet`` (v1 columns plus
``parse_rule`` and ``weak_focal``).

Run: ``python -m COMPASS.prostate_ihc.extract_prostate_ihc_v2`` from the repo root.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from COMPASS.prostate_ihc import extract_prostate_ihc as ex
from COMPASS.prostate_ihc import paths as ihc_paths

V1_INTERMEDIATE_INPUTS = (ihc_paths.COHORT_FILE, ihc_paths.LONG_FILE)
V2_INTERMEDIATE_FILES = (ihc_paths.COHORT_FILE, ihc_paths.LONG_FILE)


# ---------------- paths ----------------
@dataclass(frozen=True)
class V2Paths:
    v1_intermediate_dir: Path   # v1 step-1 outputs (input to v2 step 1)
    v1_results_dir: Path        # v1 step-2 specimen CSV (OncoPanel matching only; input to v2 step 2)
    intermediate_dir: Path      # v2 step-1 outputs
    results_dir: Path           # v2 step-2 outputs


def default_paths_v2() -> V2Paths:
    """v1's ``intermediate/`` and ``results/`` as inputs; outputs under ``<v1 root>/v2``
    (env override ``COMPASS_IHC_EXTRACTION_V2_ROOT``)."""
    v1 = ihc_paths.default_paths()
    root = Path(os.environ.get("COMPASS_IHC_EXTRACTION_V2_ROOT", str(v1.results_dir.parent / "v2")))
    return V2Paths(v1_intermediate_dir=v1.intermediate_dir, v1_results_dir=v1.results_dir,
                   intermediate_dir=root / "intermediate", results_dir=root / "results")


# ---------------- markers ----------------
NE_GROUP = 'NE markers (group)'
AR_GROUP = 'Prostate markers (group)'
NE_V2 = ['Synaptophysin', 'Chromogranin', 'INSM1', 'CD56', 'ASCL1', 'NEUROD1', 'DLL3', NE_GROUP]
ARX_V2 = ['AR', 'PSA', 'NKX3.1', 'PSAP', 'PSMA', 'Prostein/P501S', 'HOXB13', AR_GROUP]
NE_HISTOLOGY = 'NE histology'

PANEL_V2 = {**ex.PANEL,
            'HOXB13': ('HOXB13', 'AR axis'), 'PSMA': ('PSMA', 'AR axis'), 'NCAM': ('CD56', 'NE'),
            'P501S': ('Prostein/P501S', 'AR axis'), 'AMACR': ('AMACR', 'lineage/other'),
            'PTEN': ('PTEN', 'tumour suppressor'), 'MASH1': ('ASCL1', 'NE')}

_I = re.I
MARKERS_V2 = [  # (normalised name, group, compiled regex)
    ('Synaptophysin', 'NE', re.compile(r'synaptophysin|\bSYP\b', _I)),
    ('Chromogranin', 'NE', re.compile(r'chromogranin(?:[- ]A\b)?|\bCgA\b|\bCHGA\b', _I)),
    ('INSM1', 'NE', re.compile(r'\bINSM-?1\b', _I)),
    ('CD56', 'NE', re.compile(r'\bCD ?56\b|\bNCAM\b', _I)),
    ('ASCL1', 'NE', re.compile(r'\bASCL-?1\b|\bMASH-?1\b', _I)),
    ('NEUROD1', 'NE', re.compile(r'\bNEUROD-?1\b|\bNeuroD\b', _I)),
    ('DLL3', 'NE', re.compile(r'\bDLL-?3\b', _I)),
    (NE_GROUP, 'NE', re.compile(r'neuro-?endocrine\s+(?:immuno)?(?:markers?|stains?|immunostains?)', _I)),
    ('AR', 'AR axis', re.compile(r'\bAR\b(?![- ]?(?:axis|V7|v7))|(?i:androgen[- ]receptor)')),  # "AR" case-sensitive
    ('PSA', 'AR axis', re.compile(r'\bPSA\b|prostate[- ]specific antigen|\bKLK3\b', _I)),
    ('PSAP', 'AR axis', re.compile(r'\bPSAP\b|\bPrAP\b|prostatic acid phosphatase|prostate[- ]specific acid phosphatase|\bACPP\b', _I)),
    ('NKX3.1', 'AR axis', re.compile(r'\bNKX[- ]?3[.\-]?1\b', _I)),
    ('PSMA', 'AR axis', re.compile(r'\bPSMA\b(?![- ]?PET)|prostate[- ]specific membrane antigen|\bFOLH1\b', _I)),
    ('Prostein/P501S', 'AR axis', re.compile(r'prostein|\bP501S?\b|\bSLC45A3\b', _I)),
    ('HOXB13', 'AR axis', re.compile(r'\bHOXB-?13\b', _I)),
    (AR_GROUP, 'AR axis', re.compile(
        r'prostat(?:e|ic)[- ](?:(?:specific|lineage)[- ])?(?:immuno)?(?:markers?|immunostains?|stains?)'
        r'|markers?\s+(?:of|for)\s+prostat\w*\s+(?:origin|differentiation|lineage)', _I)),
    ('AMACR', 'lineage/other', re.compile(r'\bAMACR\b|\bracemase\b|\bP504S?\b', _I)),
    ('PTEN', 'tumour suppressor', re.compile(r'\bPTEN\b', _I)),
]

# ---------------- polarity tokens ----------------
NEG_V2 = (r'\bnegativ\w*|\blost\b|\bloss\b|\babsen(?:t|ce)\b|\bnon-?(?:immuno)?reactiv\w*'
          r'|\bnot\s+(?:been\s+)?(?:express\w*|stain\w*|positive|reactive|identified|detected|seen|present|retained)'
          r'|\bno\s+(?:\w+\s+)?(?:staining|expression|immunoreactivity|reactivity)\b|\bnull\b|-ve\b')
PEND_V2 = (r'\bpending\b|\bordered\b|\bin progress\b|\bto follow\b|\bwill be (?:reported|issued|addended)\b|\brequested\b'
           r'|\battempted\b|\bnon-?contributory\b|\buninterpretable\b|\bnon-?diagnostic\b|\bequivocal\b|\bindeterminate\b'
           r'|\bfailed\b|\binconclusive\b')
POS_V2 = (r'\bpositiv\w*|\bexpress(?:es|ed|ing)?\b|\bretained\b|\bintact\b|\b(?:immuno)?reactive\b|\bhighlight\w*'
          r'|\blabel\w*|\bdecorat\w*|\+ve\b|\bstained\b(?=\s+(?:\w+\s+)?(?:for|with)\b)')
WEAKNEG_V2 = r'\bno\b|\bwithout\b|\black(?:s|ing)?\b|\bdevoid of\b'
TOKEN_V2 = re.compile(rf'(?P<neg>{NEG_V2})|(?P<pend>{PEND_V2})|(?P<pos>{POS_V2})|(?P<wneg>{WEAKNEG_V2})', _I)

_ADV = (r'strong(?:ly)?|weak(?:ly)?|focal(?:ly)?|diffuse(?:ly)?|patchy|faint(?:ly)?|moderate(?:ly)?|rare|scattered'
        r'|variabl[ey]|minimal|occasional|heterogeneous(?:ly)?|subset|completely|entirely|uniformly|essentially|only|very')
LIST_FILLER = re.compile(
    r'(?:[\s,/&:\-–(]|\b(?:and|or|nor|is|are|was|were|be|been|appears?|to|shows?|showed|demonstrat\w*|display\w*|reveal\w*'
    r'|staining|stains?|stained|expression|immunoreactivity|reactivity|immunostains?|immunohistochemistry|ihc|performed'
    r'|done|both|all|also|each|which|that|in|the|a|an|tumou?r|neoplastic|malignant|lesional|carcinoma|cells?|of|nuclear'
    rf'|cytoplasmic|membranous|majority|{_ADV})\b)*', _I)
GOV_FILLER = re.compile(
    r'(?:[\s,/&:\-–(]|\b(?:for|of|to|with|in|and|or|nor|the|a|an|stains?|staining|stained|immunostains?|immunohistochemical'
    r'|immunohistochemistry|ihc|markers?|neuroendocrine|prostatic|prostate|lineage|including|both|all|also|either|any|by'
    rf'|on|tumou?r|cells?|nuclear|cytoplasmic|{_ADV})\b)*', _I)
# "PSA expression", "AR shows weak focal staining": positive unless the clause says it was only performed / pending
NOUN = re.compile(r'\s*(?:(?:shows?|showed|demonstrat\w*|with|has|had)\s+)?(?:(?:' + _ADV + r')[\s,]+(?:and\s+)?)*'
                  r'(?:expression|immunoreactivity|positivity|reactivity|staining)\b', _I)
NOUN_GUARD = re.compile(r'\b(?:performed|done|ordered|attempted|requested|pending|not|no|without)\b', _I)
CLAUSE_BREAK = re.compile(r';|\b(?:but|while|whereas|however|although|though|except)\b', _I)
SENTENCE_SPLIT = re.compile(r'(?<=[.;])\s+|\n')
SYMBOL = re.compile(r'\s*(?:\(\s*(?P<s1>[+-])\s*\)|(?P<s2>\+)(?![\w])|(?P<s3>-)(?=[\s,;/)]|$))')

FOR_OF = re.compile(r'\s+(?:for|of)\b', _I)
QUAL_V2 = re.compile(r'\b(?:weak(?:ly)?|focal(?:ly)?|patchy|faint(?:ly)?|rare|scattered|equivocal|minimal|subset|occasional'
                     r'|heterogeneous(?:ly)?)\b', _I)
BACKGROUND_V2 = re.compile(
    r'\b(?:benign|normal|non-?neoplastic|background|entrapped|stroma\w*|internal (?:positive )?control|positive control'
    r'|adjacent (?:benign|normal)|native)\b|scattered\s+(?:\w+\s+)?neuro-?endocrine cells', _I)
HISTORY_V2 = re.compile(r'\bprevious(?:ly)?\b|\bprior\b|\bhistory of\b|\bcompar(?:ed|ison) (?:to|with)\b'
                        r'|\bsee (?:also )?(?:report|case|accession)\b', _I)
SERUM_PSA = re.compile(r'^\s*(?:level|value|of|was|is)?\s*[:=]?\s*(?:\d|<|>)|^[^.;]{0,15}ng/ml', _I)

# ---------------- NE histology ----------------
NE_HIST_V2 = re.compile(
    r'(?<!non-)(?<!non )\bsmall[- ]cell\b(?:\s+neuro-?endocrine)?\s+(?:carcinoma|type|variant|component|features|morphology'
    r'|differentiation)'
    r'|(?:high[- ]grade\s+|poorly[- ]differentiated\s+|large[- ]cell\s+)?neuro-?endocrine\s+(?:carcinoma|differentiation|features)'
    r'|\bNEPC\b|neuro-?endocrine prostat(?:e|ic) (?:cancer|carcinoma|adenocarcinoma)'
    r'|treatment[- ](?:emergent|related|induced)\s+neuro-?endocrine', _I)
NE_HIST_NEG_BEFORE = re.compile(
    r'\b(?:no|not|negative for|without|rule out|r/o|versus|vs\.?|differential|excluded?|unlikely|rather than)\b', _I)
NE_HIST_NEG_AFTER = re.compile(
    r'^[^.;]{0,40}\b(?:cannot be (?:entirely )?(?:excluded|ruled out)|(?:is|are) not (?:seen|identified|present)'
    r'|not identified|is excluded)', _I)
NE_HIST_OTHER_PRIMARY = re.compile(r'\b(?:lung|pulmonary|bladder|urothelial|merkel)\b', _I)

LONG_V2_EXTRA = ['parse_rule', 'weak_focal']


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #
def find_markers(sentence: str) -> list[tuple[int, int, str, str]]:
    """Non-overlapping marker mentions ``(start, end, name, group)``; overlaps go to the earliest, then longest."""
    hits = []
    for name, grp, rx in MARKERS_V2:
        for m in rx.finditer(sentence):
            hits.append((m.start(), m.end(), name, grp))
    hits.sort(key=lambda h: (h[0], -(h[1] - h[0])))
    out, last = [], -1
    for h in hits:
        if h[0] >= last:
            out.append(h)
            last = h[1]
    return out


def _clause(sentence: str, start: int, end: int) -> tuple[int, int]:
    lo, hi = 0, len(sentence)
    for b in CLAUSE_BREAK.finditer(sentence):
        if b.end() <= start:
            lo = b.end()
        elif b.start() >= end:
            hi = b.start()
            break
    return lo, hi


def _clean_gap(text: str, offset: int, spans) -> str:
    """Blank other marker spans and complete parentheticals inside a gap."""
    chars = list(text)
    for s, e in spans:
        for i in range(max(s - offset, 0), min(e - offset, len(chars))):
            chars[i] = ' '
    return re.sub(r'\([^()]*\)', ' ', ''.join(chars))


def _full(rx, text):
    return rx.fullmatch(text) is not None


def _kind(m):
    return next(k for k in ('neg', 'pend', 'pos', 'wneg') if m.group(k))


def polarity_v2(sentence: str, start: int, end: int, spans=None) -> dict | None:
    """Call for the marker mention at ``[start, end)``.

    Returns ``{'result': 'positive'|'negative', 'rule', 'weak_focal', 'background'}``, or None (no call / pending).
    ``spans`` are all marker mentions in the sentence (from :func:`find_markers`); others are skipped in gaps.
    Rules, in order: symbol ``(+)``/``(-)``; forward (next polarity word, list filler only in between, not a word that
    governs a later marker via "for"/"of"); governing (the last polarity word before the marker, governing filler only in
    between, incl. no/without/lack); noun ("PSA expression" = positive); fallback (last positive/negative word before).
    """
    spans = [(s, e) for s, e in (spans or []) if (s, e) != (start, end)]
    lo, hi = _clause(sentence, start, end)
    clause_after = sentence[end:hi]
    later_marker = any(s >= end and s < hi for s, _ in spans)

    def done(result, rule, win_lo, win_hi):
        tail = sentence[win_hi:hi]
        stop = re.search(r'[,.]|' + TOKEN_V2.pattern, tail, _I)
        tail = tail[:stop.start()] if stop else tail
        window = sentence[win_lo:win_hi] + tail
        par = re.match(r'\s*\([^()]*\)', sentence[win_hi:hi])
        qual_win = sentence[win_lo:win_hi] + (par.group(0) if par else '')
        return {'result': result, 'rule': rule, 'weak_focal': bool(QUAL_V2.search(qual_win)),
                'background': bool(BACKGROUND_V2.search(window))}

    # (b) symbol
    sm = SYMBOL.match(clause_after)
    if sm:
        sign = sm.group('s1') or sm.group('s2') or sm.group('s3')
        return done('positive' if sign == '+' else 'negative', 'symbol', start, end + sm.end())

    # (a) forward
    for t in TOKEN_V2.finditer(sentence, end, hi):
        k = _kind(t)
        if k == 'wneg':
            continue
        gap = _clean_gap(sentence[end:t.start()], end, spans)
        if not _full(LIST_FILLER, gap):
            break
        if k != 'pend' and later_marker and FOR_OF.match(sentence[t.end():hi]) \
                and any(s >= t.end() for s, _ in spans if s < hi):
            break  # this word governs a later marker ("... positive for X")
        if k == 'pend':
            return None
        return done('negative' if k == 'neg' else 'positive', 'forward', start, t.end())

    # (c) governing
    before = list(TOKEN_V2.finditer(sentence, lo, start))
    if before:
        t = before[-1]
        gap = _clean_gap(sentence[t.end():start], t.end(), spans)
        if _full(GOV_FILLER, gap):
            k = _kind(t)
            if k == 'pend':
                return None
            return done('positive' if k == 'pos' else 'negative', 'governing', max(t.start() - 20, lo), end)

    # (d) noun
    nm = NOUN.match(clause_after)
    if nm and not NOUN_GUARD.search(clause_after[nm.end():]):
        return done('positive', 'noun', start, end + nm.end())

    # (e) fallback: last strong positive / negative word before the marker in the clause
    strong = [t for t in before if _kind(t) in ('pos', 'neg')]
    if strong:
        t = strong[-1]
        return done('negative' if _kind(t) == 'neg' else 'positive', 'fallback', max(t.start() - 20, lo), end)
    return None


def parse_sentence(sentence: str, *, skip_serum_psa: bool = False) -> list[dict]:
    """All marker calls in one sentence: ``marker_norm, group, result, parse_rule, weak_focal, background``."""
    spans_full = find_markers(sentence)
    spans = [(s, e) for s, e, _, _ in spans_full]
    out = []
    for s, e, name, grp in spans_full:
        if skip_serum_psa and name == 'PSA' and (SERUM_PSA.match(sentence[e:e + 25])
                                                 or re.search(r'serum\s*$', sentence[max(0, s - 10):s], _I)):
            continue
        call = polarity_v2(sentence, s, e, spans)
        if call is None:
            continue
        res = call['result']
        if name == 'PTEN':
            res = 'retained' if res == 'positive' else 'lost'
        out.append({'marker_norm': name, 'group': grp, 'result': res, 'parse_rule': call['rule'],
                    'weak_focal': call['weak_focal'], 'background': call['background']})
    return out


def sentences(text: str | None) -> list[str]:
    return [s for s in SENTENCE_SPLIT.split(text or '') if s and s.strip()]


def ne_histology_text(text: str | None) -> bool:
    """True when a sentence states small cell / neuroendocrine carcinoma (not negated, differential, prior or non-prostate)."""
    for sent in sentences(text):
        if HISTORY_V2.search(sent) or NE_HIST_OTHER_PRIMARY.search(sent):
            continue
        for m in NE_HIST_V2.finditer(sent):
            if NE_HIST_NEG_BEFORE.search(sent[max(0, m.start() - 60):m.start()]):
                continue
            if NE_HIST_NEG_AFTER.match(sent[m.end():]):
                continue
            return True
    return False


def _norm_ws(s: str) -> str:
    return re.sub(r'\s+', ' ', s or '').strip().lower()


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
LINE_KEYS = ex.KEYS


def _line_rows(lines: pl.DataFrame) -> list[dict]:
    out = []
    for r in lines.iter_rows(named=True):
        txt = r['RAW_TEXT'] or ''
        for sent in sentences(txt):
            for c in parse_sentence(sent):
                target = 'background' if c['background'] else r['line_target']
                out.append({**{k: r[k] for k in LINE_KEYS}, 'target': target, 'marker_norm': c['marker_norm'],
                            'group': c['group'], 'result': c['result'], 'qualifier': None, 'pct': None, 'score': None,
                            'source': 'v2_line', 'RAW_TEXT': txt, 'parse_rule': c['parse_rule'],
                            'weak_focal': c['weak_focal']})
    return out


def _diagnosis_rows(S: pl.DataFrame, ihc_text_by_acc: dict) -> list[dict]:
    out = []
    for r in S.iter_rows(named=True):
        seen = ihc_text_by_acc.get(r['ACCESSION'], '')
        for sent in sentences(r['diagnosis_text']):
            ns = _norm_ws(sent)
            if HISTORY_V2.search(sent) or (ns and ns in seen):
                continue
            for c in parse_sentence(sent, skip_serum_psa=True):
                out.append({'MRN_INT': r['MRN_INT'], 'DFCI_MRN': r['DFCI_MRN'], 'ACCESSION': r['ACCESSION'],
                            'PART': r['PART'], 'SPEC_DATE': r['SPEC_DATE'],
                            'OUTSIDE_SPECIMEN_DATE': r['OUTSIDE_SPECIMEN_DATE'], 'RPT_DATE': None, 'DOC_ID': None,
                            'method': 'ihc', 'target': 'background' if c['background'] else 'lesional',
                            'marker_norm': c['marker_norm'], 'group': c['group'], 'result': c['result'],
                            'qualifier': None, 'pct': None, 'score': None, 'source': 'v2_diagnosis',
                            'RAW_TEXT': sent, 'parse_rule': c['parse_rule'], 'weak_focal': c['weak_focal']})
    return out


def _histology_rows(S: pl.DataFrame) -> list[dict]:
    out = []
    for r in S.iter_rows(named=True):
        hist = r['histology'] or ''
        hit_struct = bool(NE_HIST_V2.search(hist)) and not NE_HIST_OTHER_PRIMARY.search(hist)
        hit_text = ne_histology_text(r['diagnosis_text'])
        if not (hit_struct or hit_text):
            continue
        out.append({'MRN_INT': r['MRN_INT'], 'DFCI_MRN': r['DFCI_MRN'], 'ACCESSION': r['ACCESSION'], 'PART': r['PART'],
                    'SPEC_DATE': r['SPEC_DATE'], 'OUTSIDE_SPECIMEN_DATE': r['OUTSIDE_SPECIMEN_DATE'], 'RPT_DATE': None,
                    'DOC_ID': None, 'method': 'histology', 'target': 'histology', 'marker_norm': NE_HISTOLOGY,
                    'group': 'NE', 'result': 'positive', 'qualifier': None, 'pct': None, 'score': None,
                    'source': 'v2_histology', 'RAW_TEXT': hist if hit_struct else r['diagnosis_text'],
                    'parse_rule': 'structured_histology' if hit_struct else 'diagnosis_text', 'weak_focal': False})
    return out


PART_CONTEXT = ['site', 'organ', 'procedure', 'category', 'histology', 'metastatic', 'grade_gleason',
                'grade_grade_group', 'diagnosis_text']


def _read_v1(v1_intermediate_dir: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    missing = [f for f in V1_INTERMEDIATE_INPUTS if not (v1_intermediate_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing v1 step-1 outputs in {v1_intermediate_dir}: {missing}.")
    cohort = pl.read_parquet(v1_intermediate_dir / ihc_paths.COHORT_FILE)
    long = pl.read_parquet(v1_intermediate_dir / ihc_paths.LONG_FILE)
    need = [*ex.KEYS, 'marker_norm', 'group', 'result', 'qualifier', 'pct', 'score', 'source', 'RAW_TEXT', *PART_CONTEXT]
    lacking = [c for c in need if c not in long.columns]
    if lacking:
        raise ValueError(f"v1 {ihc_paths.LONG_FILE} lacks columns {lacking}")
    return cohort.drop('has_panel_ihc', strict=False), long


def run(v1_intermediate_dir=None, out_dir=None, *, write: bool = True) -> dict:
    """Build the v2 step-1 tables from v1's intermediate files; returns ``{'cohort', 'long'}`` and writes them to
    ``out_dir`` (v2 intermediate). No raw data is read."""
    d = default_paths_v2()
    v1_dir = Path(v1_intermediate_dir or d.v1_intermediate_dir)
    out_dir = Path(out_dir or d.intermediate_dir)
    cohort, v1 = _read_v1(v1_dir)
    v1 = v1.join(cohort.select('MRN_INT'), on='MRN_INT')

    # parts seen in v1 (any stain row), with their structured histology and diagnosis text
    S = (v1.sort('ACCESSION', 'PART', 'DOC_ID', nulls_last=True)
         .unique(subset=['ACCESSION', 'PART'], keep='first', maintain_order=True)
         .select('MRN_INT', 'DFCI_MRN', 'ACCESSION', 'PART', 'SPEC_DATE', 'OUTSIDE_SPECIMEN_DATE', *PART_CONTEXT))

    ext = v1.filter(pl.col('source') == 'extractor')
    main = (ext.with_columns(pl.lit('extractor').alias('parse_rule'),
                             pl.col('qualifier').cast(pl.Utf8).fill_null('').str.contains('(?i)' + QUAL_V2.pattern)
                             .alias('weak_focal'))
            .select(*ex.KEYS, 'marker_norm', 'group', 'result', 'qualifier', 'pct', 'score', 'source', 'RAW_TEXT',
                    *LONG_V2_EXTRA))
    main = main.with_columns(pl.col('weak_focal').fill_null(False))
    lines = (v1.group_by('DOC_ID', 'PART', 'RAW_TEXT', maintain_order=True)
             .agg(*[pl.col(k).first() for k in ex.KEYS if k not in ('DOC_ID', 'PART')],
                  pl.when((pl.col('target') == 'lesional').any()).then(pl.lit('lesional'))
                  .otherwise(pl.col('target').first()).alias('line_target')))
    reparse = _line_rows(lines)
    acc_text = v1.group_by('ACCESSION').agg(pl.col('RAW_TEXT').drop_nulls().unique().str.join(' \n '))
    ihc_text_by_acc = {a: _norm_ws(t) for a, t in acc_text.iter_rows()}
    reparse += _diagnosis_rows(S, ihc_text_by_acc)
    hist = _histology_rows(S)

    if reparse:
        rp = pl.DataFrame(reparse, schema_overrides={'pct': pl.Float64}, infer_schema_length=None)
        # weak/focal on an extractor row: the v2 parse of the same marker on the same line says so
        wf = (rp.filter(pl.col('source') == 'v2_line').group_by('DOC_ID', 'PART', 'RAW_TEXT', 'marker_norm', 'result')
              .agg(pl.col('weak_focal').all().alias('wf_line')))
        main = (main.join(wf, on=['DOC_ID', 'PART', 'RAW_TEXT', 'marker_norm', 'result'], how='left', nulls_equal=True)
                .with_columns((pl.col('weak_focal') | pl.col('wf_line').fill_null(False)).alias('weak_focal'))
                .drop('wf_line'))
        rp_line = rp.filter(pl.col('source') == 'v2_line').join(
            main.select('DOC_ID', 'PART', 'RAW_TEXT', 'marker_norm').unique(),
            on=['DOC_ID', 'PART', 'RAW_TEXT', 'marker_norm'], how='anti', nulls_equal=True)
        rp = pl.concat([rp_line, rp.filter(pl.col('source') == 'v2_diagnosis')])
        main = pl.concat([main, rp.select(main.columns).cast(main.schema)])
    if hist:
        main = pl.concat([main, pl.DataFrame(hist, schema_overrides={'pct': pl.Float64}, infer_schema_length=None)
                          .select(main.columns).cast(main.schema)])
    # one row per mention; a strong mention is kept over a weak one with the same call
    long = (main.sort('weak_focal')
            .unique(subset=['ACCESSION', 'DOC_ID', 'PART', 'marker_norm', 'result', 'target', 'RAW_TEXT'],
                    keep='first', maintain_order=True))

    ctx = S.select('ACCESSION', 'PART', *PART_CONTEXT)
    long = (long.join(ctx, on=['ACCESSION', 'PART'], how='left', nulls_equal=True)
            .join(cohort.select('MRN_INT', 'registry_dx_date', 'path_first_prostate_ca'), on='MRN_INT', how='left')
            .with_columns(pl.coalesce('OUTSIDE_SPECIMEN_DATE', 'SPEC_DATE').str.slice(0, 10).alias('specimen_date'))
            .sort('MRN_INT', 'specimen_date', 'ACCESSION', 'PART', 'group', 'marker_norm', nulls_last=True))

    cohort = cohort.with_columns(pl.col('MRN_INT').is_in(
        long.filter(pl.col('target') != 'histology')['MRN_INT'].unique().implode()).alias('has_panel_ihc'))
    if write:
        out_dir.mkdir(parents=True, exist_ok=True)
        cohort.write_parquet(out_dir / ihc_paths.COHORT_FILE)
        long.write_parquet(out_dir / ihc_paths.LONG_FILE)
    return {'cohort': cohort, 'long': long}


def load(intermediate_dir=None) -> dict:
    """Read the v2 step-1 tables already written to ``intermediate_dir``."""
    d = Path(intermediate_dir or default_paths_v2().intermediate_dir)
    missing = [f for f in V2_INTERMEDIATE_FILES if not (d / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing v2 step-1 outputs in {d}: {missing}. Run extract_prostate_ihc_v2.run().")
    return {'cohort': pl.read_parquet(d / ihc_paths.COHORT_FILE), 'long': pl.read_parquet(d / ihc_paths.LONG_FILE)}


def summary_tables(out: dict) -> dict:
    cohort, long = out['cohort'], out['long']
    return {
        'cohort': pl.DataFrame({'cohort': [cohort.height], 'with_panel_ihc': [int(cohort['has_panel_ihc'].sum())],
                                'long_rows': [long.height]}),
        'source': long.group_by('source', 'parse_rule').len().sort('source', 'parse_rule'),
        'markers': (long.filter(pl.col('group').is_in(['NE', 'AR axis']))
                    .group_by('group', 'marker_norm', 'result')
                    .agg(pl.col('MRN_INT').n_unique().alias('patients'), pl.len().alias('rows'))
                    .sort('group', 'marker_norm', 'result')),
    }


def main():
    pl.Config.set_tbl_rows(60); pl.Config.set_tbl_width_chars(200)
    for name, table in summary_tables(run()).items():
        print(f'--- {name}'); print(table)


if __name__ == '__main__':
    main()
