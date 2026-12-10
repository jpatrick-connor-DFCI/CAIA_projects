# Adapted from Desktop/stain_based_analysis/lib/lineage_regex.py (2026-12-10).
# Original SHA256: d6fea90665bfc09a4c33a05341b671ee286b432a85f9152ec873b59959e9085e
# Figure 6 changes: negative stain-list polarity; sentence boundaries after digit-ending markers; historical
# stain statements skipped; equivocal is uncalled; NE morphology requires a carcinoma diagnosis.
"""Rule-based (regex) detection of lineage plasticity in prostate-cancer pathology reports.

Pipeline per note
  1. CLEAN     drop genomic-panel text, stain-order lists, clinical-history lines
  2. SPLIT     split the report into specimen parts (A., B., C) ...) so a benign part's
               "negative for NKX3.1" is not mixed with a tumor part
  3. EXTRACT   (marker, result, qualifier) pairs from both list format
               ("Positive - AR, NKX3.1 / Negative - synaptophysin") and prose
               ("negative for NKX3.1", "AR (weak)", "nonreactive with antibodies to CD56")
               + neuroendocrine morphology statements with negation / uncertainty / history
               + context: tumor present?  prostate origin?  non-prostate primary?  origin uncertain?
  4. RULES     part status -> note status (lt > indeterminate > nlt > none)

Statuses
  lt             Lineage transformation indicated
  indeterminate  signal present but origin uncertain / focal or equivocal
  nlt            lineage-relevant markers/morphology reported, no transformation
  none           no marker indication

Only the Python standard library is used.
"""
import re

# ----------------------------------------------------------------------------- markers
MARKERS = {
    # name: (group, regex)
    "AR":     ("ar",    r"\bAR\b|androgen[- ]receptors?"),
    "NKX3.1": ("prost", r"NKX\s?3[.\-]?\s?1\b|NKX31\b"),
    "PSA":    ("prost", r"\bPS?A\b(?![-\s]*(?:level|value|of\s+\d|\d|ng|rise|doubl|progress|recurren))|\bPrSA\b|prostat(?:e|ic)[- ]specific[- ]antigen"),
    "PSAP":   ("prost", r"\bPSAP\b|\bPrAP\b|prostatic[- ]acid[- ]phosphatase"),
    "PSMA":   ("prost", r"\bPSMA\b(?![-\s]*(?:PET|avid|uptake|scan|imaging))|prostate[- ]specific[- ]membrane[- ]antigen"),
    "HOXB13": ("prost", r"HOXB-?13"),
    "P501S":  ("prost", r"\bp501s\b|prostein"),
    "PROSTATIC_MARKERS": ("prost", r"prostat(?:e|ic)[- ](?:lineage[- ])?markers?|prostate[- ]specific markers?"),
    "SYP":    ("ne",    r"synaptophysin"),
    "CHGA":   ("ne",    r"chromogranin(?:[- ]?A)?"),
    "INSM1":  ("ne",    r"INSM-?1"),
    # CD56 is mostly flow cytometry of NK cells in this corpus -> recorded, never used as NE evidence
    "CD56":   ("ne_weak", r"\bCD56\b"),
    "NE_MARKERS": ("ne", r"neuroendocrine (?:immuno)?(?:markers?|biomarkers?|stains?|immunostains?)"),
    # non-prostate lineage markers: positive with no positive prostate marker -> origin in doubt
    "CDX2":   ("other", r"\bCDX-?2\b"),
    "SATB2":  ("other", r"\bSATB-?2\b"),
    "GATA3":  ("other", r"\bGATA-?3\b"),
    "UROPLAKIN": ("other", r"uroplakin"),
    "NAPSIN": ("other", r"napsin(?:[- ]?A)?"),
    "PAX8":   ("other", r"\bPAX-?8\b"),
    "SOX10":  ("other", r"\bSOX-?10\b"),
    "ISL1":   ("other", r"\bISL-?1\b"),
}
MARKER_RE = re.compile("|".join(f"(?P<{k.replace('.', '_')}>{v[1]})" for k, v in MARKERS.items()), re.I)
GROUP = {k.replace(".", "_"): v[0] for k, v in MARKERS.items()}
NAME = {k.replace(".", "_"): k for k in MARKERS}

POS_CUE = (r"(?<!non)(?<!non-)(?<!im)positiv\w*(?:\s+staining)?(?:\s+(?:for|with))?|"
           r"(?<!non)(?<!non-)(?:immuno)?reactiv\w*(?:\s+(?:with|for))?(?:\s+antibod\w+\s+(?:to|against))?|"
           r"express(?:es|ed|ing|ion)?(?:\s+of)?|highlight\w*|stain(?:s|ed|ing)?\s+(?:(?:strongly|weakly|focally|diffusely)\s+)?(?:positive|for)|retain\w*|intact|"
           r"presence\s+of|(?:labels?|labeled|labelled)|"
           r"\+(?=\W)")
NEG_CUE = (r"negativ\w*(?:\s+(?:immuno)?stain\w*)?(?:\s+(?:for|with))?|non-?\s?(?:immuno)?reactiv\w*(?:\s+(?:with|for))?(?:\s+antibod\w+\s+(?:to|against))?|"
           r"do(?:es)?\s+not\s+(?:express|stain|show)|lack(?:s|ing)?(?:\s+of)?(?:\s+(?:expression|staining|immunoreactivity))?(?:\s+(?:for|with|of))?|"
           r"loss\s+of(?:\s+(?:expression|staining))?(?:\s+(?:for|of))?|lost|absen(?:t|ce)(?:\s+of)?|not\s+express\w*|"
           r"without\s+(?:expression|staining)(?:\s+(?:for|of))?|but\s+not(?:\s+for)?")
CUE_RE = re.compile(f"(?P<pos>{POS_CUE})|(?P<neg>{NEG_CUE})", re.I)
# result written right after the marker: "AR (negative)", "AR: neg", "AR-negative", "AR is negative", "AR (focal, weak)"
POST_RE = re.compile(
    r"\s*(?:\((?P<paren>[^)]{0,60})\)|(?P<pct>[<>~]?\s*\d+(?:\.\d+)?\s*%[^\n,;]{0,25}(?:,\s*\w+)?)|[:\-–—�]\s*(?P<word1>\w+)|\s+(?:(?:immuno)?stain(?:s|ing)?\s+)?"
    r"(?:is|are|was|were|shows?|showed|demonstrates?)?\s*(?P<word2>(?:diffusely\s+|strongly\s+|focally\s+|weakly\s+)?"
    r"(?:positiv\w*|negativ\w*|lost|retained|reactiv\w*|nonreactiv\w*|non-reactiv\w*|highlight\w*|label\w*|decorat\w*)))", re.I)
FAR_POST = re.compile(r"(?P<gap>[^.;:\n]{0,90}?)\b(?:is|are|was|were)\s+(?:also\s+)?(?P<q>(?:(?:diffusely|strongly|"
                      r"focally|weakly|patchy|only)\s+)*)(?P<r>positive|negative|non-?reactive)", re.I)
FOCAL_Q = re.compile(r"(?<!multi)focal|weak|rare|scattered|patchy|subset|few|minor|variable|equivocal|heterogen|isolated|"
                     r"individual|occasional|single\s+cells?|<\s*\d|modest|\b1\s*%", re.I)
NEG_Q = re.compile(r"\bneg|lost|loss|absent|null|nonreactive|non-reactive|\bno\s+(?:definite\s+)?(?:\w+\s+){0,2}"
                   r"(?:positiv|staining|express|reactiv)", re.I)
POS_Q = re.compile(r"\bpos|retained|intact|diffuse|strong|multifocal|reactive|highlight|label|decorat|\+", re.I)

LIST_HEADER = re.compile(r"^\s*(?P<h>positive|negative|reactive|non-?reactive|equivocal|non-?contributory|"
                         r"indeterminate|not\s+interpretable|uninterpretable)\s*(?:\(\w+\))?\s*(?:for)?\s*[:\-–—�]", re.I | re.M)

# ----------------------------------------------------------------------------- cleaning
GENOMIC_PROC = re.compile(r"ONCOPANEL|RAPID HEME|MOLECULAR|CYTOGENETICS|BCR/ABL|CLONALITY|ELECTROPHORESIS|COAGULATION|HLA|"
                          r"FLOW CYTOMETRY|INTERPRETIVE LAB", re.I)
# genomic reports restate the tissue diagnosis on one line, e.g. "Original Pathologic Diagnosis - PRNE; prostate"
ORIG_DX = re.compile(r"original\s+patholog\w*\s+diagnosis\s*[:\-–�]\s*([^\n]+(?:\n(?!\s*(?:estimated|tumor|specimen|block|test)\b)[^\n]{1,60})?)", re.I)
DROP_LINE = re.compile(
    r"\((?:Hornick|Quigley)[^)]*\)|-\s*BWH\s*$|RC-FH|-FH\s*$|\border for accession|"            # stain order lists
    r"\bc\.\d|\bp\.[A-Z*]\d|copy[- ]number|amplif|\bexon\b|encodes|PMID|tumor suppressor|"         # genomic text
    r"recurrently (?:altered|mutated)|tumor types|loss[- ]of[- ]function|\bgenes? (?:are|is)\b|"
    r"variant allele|structural (?:variant|rearrangement)|deletion\b|\bsomatic\b",
    re.I)
HISTORY_LINE = re.compile(r"^\s*(?:clinical\s+(?:data|history|information|indication)|history|indications?|"
                          r"pre-?op(?:erative)?\s+diagnosis|post-?op(?:erative)?\s+diagnosis|operation)\s*:", re.I)
HISTORY_SENT = re.compile(r"history of|\bh/o\b|\bhx\b|previously diagnosed|prior diagnosis|year-old|\bs/p\b|status post", re.I)

def is_gene_list(line):
    toks = [t.strip() for t in re.split(r"[,;]", line) if t.strip()]
    return len(toks) >= 10 and not re.search(r"positive|negative", line, re.I)

CLINICAL_FIELD = re.compile(r"(?:clinical\s+(?:diagnosis|data|history|information|indication)|operative\s+findings|"
                            r"pre-?op(?:erative)?\s+diagnosis|post-?op(?:erative)?\s+diagnosis|clinical\s+impression)"
                            r"\s*:[^\n]*", re.I)

def clean(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\\r\\n", "\n").replace("\\r", "\n")   # some reports contain a literal "\r" artifact
    text = CLINICAL_FIELD.sub(" ", text)   # clinical fields can sit mid-line in the report header
    keep = []
    for ln in text.split("\n"):
        if DROP_LINE.search(ln) or is_gene_list(ln) or HISTORY_LINE.search(ln):
            continue
        keep.append(ln)
    return "\n".join(keep)

# ----------------------------------------------------------------------------- parts
PART_RE = re.compile(r"^\s*(?:PART\s+)?(?:[A-Z]{1,2}\d?|\d{1,2})\s*[.)]\s+(?=[A-Z0-9][A-Z0-9 ,&/()'\-#.;]{3,}[:\n])", re.M)

def split_parts(text):
    idx = [m.start() for m in PART_RE.finditer(text)]
    if not idx:
        return [text]
    bounds = [0] + idx + [len(text)]
    return [text[a:b] for a, b in zip(bounds, bounds[1:]) if text[a:b].strip()]

# ----------------------------------------------------------------------------- clauses
def clauses(text):
    """Split into clauses; a list header starts a new clause; list continuation lines are joined."""
    text = LIST_HEADER.sub(lambda m: "\n " + m.group(0).lstrip("\n"), text)
    out = []
    for block in re.split(r" |\n\s*\n", text):
        # join wrapped lines, then split on sentence ends (not decimal points like NKX3.1) and semicolons
        b = re.sub(r"\s*\n\s*", " ", block)
        out += [c for c in re.split(r"\.(?=\s|$)|;\s|(?<=\))\.\s", b) if c.strip()]
    return out

def extract_markers(text):
    """Return list of dicts {marker, group, result: pos|neg|focal|None, qual, clause}."""
    res = []
    for cl in clauses(text):
        if PRIOR_SPEC.search(cl):
            continue
        hdr = LIST_HEADER.match(cl)
        hdr_pol = None
        if hdr:
            h = hdr.group("h").lower()
            if h.startswith("equivocal"):
                hdr_pol = "na"              # equivocal is neither positive nor weak/focal
            elif h.startswith(("non-c", "nonc", "indet", "not", "unint")):
                hdr_pol = "na"              # stain failed / not interpretable: no result
            elif h.startswith(("neg", "non")):
                hdr_pol = "neg"
            else:
                hdr_pol = "pos"
        if hdr_pol in ("focal", "na"):
            # the whole list has one non-result; skip postfix/cue parsing for it
            for m in MARKER_RE.finditer(cl):
                res.append({"marker": NAME[m.lastgroup], "group": GROUP[m.lastgroup],
                            "result": "focal" if hdr_pol == "focal" else None, "qual": hdr_pol, "clause": cl.strip()[:300]})
            continue
        cues = [(m.start(), "pos" if m.group("pos") else "neg", m.end()) for m in CUE_RE.finditer(cl)]
        for m in MARKER_RE.finditer(cl):
            key = m.lastgroup
            post = POST_RE.match(cl, m.end())
            pol, qual = None, ""
            if post:
                w = post.group("paren") or post.group("pct") or post.group("word1") or post.group("word2") or ""
                qual = w
                if NEG_Q.search(w):
                    pol = "neg"
                elif POS_Q.search(w) or FOCAL_Q.search(w):
                    pol = "pos"
                elif post.group("pct"):
                    # table cell "Synaptophysin  40% of tumor cells": 0% = negative, <10% = focal
                    v = float(re.search(r"\d+(?:\.\d+)?", w).group(0))
                    pol, qual = ("neg", w) if v == 0 else ("pos", w if v >= 10 else "focal " + w)
            if pol is None:
                prev = [c for c in cues if c[2] <= m.start() + 1]
                if prev:
                    pol = prev[-1][1]
                    # "focally and weakly positive for X": qualifier sits just before the cue
                    qual = qual or cl[max(0, prev[-1][0] - 50):prev[-1][2]]
                elif hdr_pol:
                    pol = hdr_pol
            if pol is None and not hdr_pol:
                # result further on in the same sentence: "An NKX3.1 immunostain performed at BWH is positive",
                # "Synaptophysin and chromogranin immunostains are positive"
                far = FAR_POST.match(cl, m.end())
                if far and not CUE_RE.search(far.group("gap")):
                    pol = "neg" if far.group("r").lower().startswith(("neg", "non")) else "pos"
                    qual = far.group("q") or ""
            if pol is None and FOCAL_Q.search(cl[max(0, m.start() - 15):m.start()]) and \
                    re.match(r"\s*(?:immuno)?(?:stain\w*|expression|immunoreactivity)", cl[m.end():], re.I):
                pol, qual = "focal", "focal"   # "with focal NKX3.1 staining"
            if hdr_pol and pol is None:
                pol = hdr_pol
            if re.search(r"equivocal|indeterminate|uninterpretable", qual, re.I):
                pol = None
            if pol == "pos" and FOCAL_Q.search(qual or ""):
                # "variable / heterogeneous" alongside "widespread / diffuse" (e.g. "AR (widespread, variable)")
                # is a positive stain, not focal
                only_var = not FOCAL_Q.search(re.sub(r"variabl\w*|heterogen\w*", " ", qual, flags=re.I))
                if not (only_var and re.search(r"widespread|diffuse", qual, re.I)):
                    pol = "focal"
            res.append({"marker": NAME[key], "group": GROUP[key], "result": pol, "qual": qual.strip(),
                        "clause": cl.strip()[:300]})
    return res

# ----------------------------------------------------------------------------- morphology / context
# NE differentiation/features alone are not a diagnosis of NE carcinoma.
NE_DX = re.compile(
    r"small[- ]cell\s+(?:neuroendocrine\s+)?carcinoma|"
    r"(?:high[- ]grade\s+)?neuroendocrine\s+(?:\(small[- ]cell\)\s+)?carcinoma|"
    r"large[- ]cell\s+neuroendocrine\s+carcinoma|"
    r"treatment[- ](?:related|emergent|induced)\s+neuroendocrine(?:\s+prostat\w+)?\s+carcinoma|"
    r"\bNEPC\b|neuroendocrine\s+prostat\w+\s+carcinoma|\bPRNE\b|\bPRSCC\b|"
    r"neuroendocrine\s+adenocarcinoma", re.I)
NE_NOT_PROSTATE = re.compile(r"well[- ]differentiated\s+(?:\w+\s+)?neuroendocrine|neuroendocrine\s+tumou?r,?\s+(?:WHO\s+)?grade|"
                             r"carcinoid|merkel|PanNET|PanNEC|pancreatic\s+(?:neuro)?endocrine|"
                             # stain review 2026-12-03: "metastatic endocrine tumor of the pancreas" (liver FNA, SYP+)
                                                      # "carcinoma" is left out: "NE carcinoma of the lung" is the differential of small-cell NEPC
                             r"(?:neuro)?endocrine\s+(?:tumou?r|neoplasm)\s+of\s+(?:the\s+)?(?:pancrea\w*|lung|"
                             r"small\s+(?:bowel|intestine)|ileum|jejunum|duodenum|stomach|rectum|colon|appendix)", re.I)
LYMPHOID = re.compile(r"B[- ]cells?|lymph|CD5\b|plasma cell|lymphoid", re.I)
NEGATION_PRE = re.compile(r"\bno\b|\bnot\b|without|negative for|absence of|\babsent\b|rule out|\br/o\b|argues?\s+against|"
                          r"do(?:es)?\s+not\s+support|lack(?:s|ing)?\b|exclude[sd]?\b|\bnor\b|free of", re.I)
# clinical questions are not findings: "C/F small cell transformation", "assess for small cell histology", "? aggressive variant"
QUESTION = re.compile(r"\bc/f\b|concern(?:ed)?\s+for|assess\s+for|evaluat\w+\s+for|to\s+exclude|\?|query|"
                      r"clinical(?:ly)?\s+(?:suspect|concern)", re.I)
NEGATION_POST = re.compile(r"(?:is|are|was|were)\s+not\s+(?:seen|identified|present|evident|appreciated)|not\s+identified|"
                           r"not\s+seen|is\s+absent|\babsent\b|not\s+present", re.I)
UNCERTAIN = re.compile(r"cannot\s+(?:be\s+)?(?:entirely\s+)?(?:ruled?\s+out|excluded?)|can\s*not\s+rule\s+out|possib\w+|"
                       r"suspicious|equivocal|differential|uncertain|indeterminate|questionable|\?|may\s+represent|"
                       r"cannot\s+(?:be\s+)?(?:definitively\s+)?(?:assess|determin)", re.I)

# ("staining profile in lesional cells" is boilerplate in every IHC paragraph, so it does not count)
TUMOR = re.compile(r"carcinoma|malignan\w*|neoplasm|metasta\w*|tumou?r cells|\bcancer\b", re.I)
NEG_TUMOR = re.compile(r"(?:\bno\b|negative for|without|free of|absence of)\s+(?:\w+\s+){0,3}(?:malignan\w*|carcinoma|tumou?r|neoplasm|metasta\w*|cancer)\b|"
                       r"(?:malignan\w*|carcinoma|tumou?r|neoplasm|metasta\w*)[^.]{0,40}?\b(?:is|are)\s+not\s+(?:seen|identified|present)|"
                       r"benign|non-?neoplastic", re.I)
# sentences that mention a tumor only as a reason / history ("performed to exclude involvement by the
# patient's known prostatic adenocarcinoma") do not make the part a tumor specimen
TUMOR_CONTEXT_ONLY = re.compile(r"exclude|rule\s+out|history|year-old|\bs/p\b|status post|known|previous|prior|"
                                r"clinical\s+suspicion", re.I)
TUMOR_CONTEXT_KEEP = re.compile(r"consistent|compatible|represent|spread|involv\w+\s+by", re.I)
TUMOR_UNCERTAIN = re.compile(r"suspicious\s+for|not\s+diagnostic|non-?diagnostic|precludes|atypical\s+cells|"
                             r"cannot\s+(?:be\s+)?(?:entirely\s+)?(?:ruled?\s+out|excluded?)|paucicellular|limited\s+by|"
                             r"significance\s+(?:of\s+these\s+cells\s+)?is\s+uncertain", re.I)
PROSTATE_ORIGIN = re.compile(
    r"prostat\w*\s+(?:acinar\s+|ductal\s+)?(?:adeno)?carcinoma|prostat\w*\s+cancer|acinar\s+adenocarcinoma|gleason|"
    r"(?:consistent|compatible)\s+with\s+(?:\w+\s+){0,4}prostat\w*|prostat\w*\s+(?:origin|primary)|"
    r"(?:origin|primary)\s+(?:in|from)\s+(?:the\s+)?prostat\w*|known\s+prostat\w*|grade\s+group\s+\d", re.I)
NOT_PROSTATE_ORIGIN = re.compile(r"(?:\bnot\b|rather than|other than|argues? against|exclud\w*|unusual for|atypical for|"
                                 r"not typical (?:of|for))\s+(?:\w+\s+){0,3}prostat\w*|"
                                 # manual review 2026-12: "lacks immunohistochemical features of prostate cancer",
                                 # "not a metastasis from the patient's prior prostate carcinoma"
                                 r"lacks?\s+(?:\w+\s+){0,3}features\s+of\s+(?:\w+\s+){0,2}prostat|"
                                 r"\bnot\s+(?:a\s+)?(?:metasta\w+|spread)\s+from\s+(?:\S+\s+){0,3}prostat", re.I)
NPP = re.compile(
    r"urothelial\s+carcinoma|squamous\s+cell\s+carcinoma|basal\s+cell\s+carcinoma|melanoma|lymphoma|leukemia|myeloma|"
    r"plasma\s+cell\s+neoplasm|(?:lung|pulmonary)\s+(?:adeno)?carcinoma|(?:pulmonary|lung)\s+(?:origin|primary)|"
    r"colorectal|colonic\s+adenocarcinoma|hepatocellular|renal\s+cell\s+carcinoma|merkel\s+cell|carcinoid|"
    r"well[- ]differentiated\s+neuroendocrine\s+tumou?r|pancreatic\s+(?:ductal\s+)?adenocarcinoma|"
    r"thyroid\s+carcinoma|seminoma|mesothelioma|sarcoma\b|glioma|cholangiocarcinoma|gastric\s+adenocarcinoma|"
    r"esophageal\s+adenocarcinoma|breast\s+carcinoma|breast\s+primary|mammary|(?:male\s+)?breast,?\s+[^.]{0,40}carcinoma|"
    r"pancreatico-?biliary|atypical\s+fibroxanthoma|actinic|keratoacanthoma|"
    r"(?:colonic|colon|colorectal|cecal|rectal|gastric|pancreatic|pancreas|lung|pulmonary|urothelial|bladder|"
    r"GI|gastrointestinal|appendiceal|small\s+bowel|biliary|hepatic|renal|thyroid|"
    r"esophageal|esophagus|breast|sinonasal|sinus|lower\s+GI|upper\s+GI)\s+(?:primary|origin)|"
    # manual review 2026-12: "suggestive of a GI (especially lower GI, including appendix) primary",
    # "immunoprofile shared by lower GI adenocarcinomas", carcinoma "arising in a background of" gastritis / colitis
    r"\bGI\s*\([^)]{0,60}\)\s*primary|immunoprofile\s+shared\s+by\s+(?:\w+\s+){0,3}(?:GI|gastrointestinal|colorectal|"
    r"lung|pulmonary|urothelial|breast)|arising\s+in\s+(?:a\s+)?background\s+of|"
    r"PanNET|PanNEC|invasive\s+(?:high[- ]grade\s+)?neuroendocrine\s+carcinoma|myeloid\s+sarcoma|"
    r"acute\s+myeloid|myelodysplastic|rosai[- ]dorfman", re.I)
# blood cancers often co-exist with prostate cancer (CLL, myeloma) in the same node / marrow: when the carcinoma
# itself is called prostatic, they are a second disease, not the carcinoma's primary
HEME_NPP = re.compile(r"lymphoma|leukemia|myeloma|plasma\s+cell|myeloid|myelodysplastic|rosai[- ]dorfman", re.I)

def npp_match(text):
    """First non-prostate-primary mention, ignoring blood cancers when the carcinoma is called prostatic."""
    prost = bool(PROSTATE_ORIGIN.search(text)) and not NOT_PROSTATE_ORIGIN.search(text)
    for m in NPP.finditer(text):
        if prost and HEME_NPP.search(m.group(0)):
            continue
        return m
    return None
ORIGIN_UNCERTAIN = re.compile(
    r"other\s+(?:potential\s+)?primary|primary\s+site|unknown\s+primary|origin\s+(?:is\s+)?(?:uncertain|unclear|indeterminate|"
    r"undetermined)|cannot\s+(?:be\s+)?(?:ruled?\s+out|excluded?)|differential|undifferentiated|"
    r"malignant\s+(?:epithelioid\s+)?neoplasm(?!\s+of\s+(?:the\s+)?prostat)|carcinoma\s+of\s+(?:uncertain|unknown)|"
    r"(?:rule|role)\s+out\s+(?:an?\s+)?other|other\s+sites?\s+of\s+origin", re.I)   # "role out" = common typo
# pathologist warns the stains may be unreliable (decalcification, fixative): marker loss is not trusted
TECH_CAVEAT = re.compile(r"(?:decalcif\w*|bouin\W*s?|fixati\w*|fixative)[^.]{0,80}(?:affect|antigen|false|immunoreactiv|reduc|decreas|diminish)|"
                         r"antigenicity|(?:decreased|reduced|diminished|weak)\s+(?:immuno)?reactivity\s+(?:\w+\s+){0,3}(?:to|from|by)\s+"
                         r"(?:\w+\s+){0,2}(?:decalcif|fixat|bouin)|due\s+to\s+(?:the\s+)?decalcif|"
                         r"technical(?:ly)?\s+(?:limited|suboptimal)|(?:stains?|staining)\s+(?:may\s+be|is|are)\s+"
                         r"(?:unreliable|suboptimal|uninterpretable)", re.I)
# a marker cited to show the lesion is NOT prostate cancer ("An immunostain for NKX3.1 is negative, confirming the
# absence of involvement by prostatic carcinoma"): the stain was done on benign / other tissue, not a loss in tumor
NOT_INVOLVED = re.compile(r"(?:confirm\w*|support\w*|consistent\s+with|compatible\s+with|indicat\w*|exclud\w*)\s+(?:the\s+)?"
                          r"(?:absence|lack)\s+of\s+(?:\w+\s+){0,4}prostat|"
                          r"no\s+(?:evidence|involvement)\s+(?:of|by)\s+(?:\w+\s+){0,3}prostat\w*\s+(?:adeno)?carcinoma|"
                          r"(?:excludes?|excluding|argues?\s+against)\s+(?:\w+\s+){0,4}prostat\w*\s+(?:adeno)?carcinoma", re.I)
LINEAGE_GROUPS = ("ar", "prost", "ne")
NE_FOCAL_STMT = re.compile(r"focal\s+neuroendocrine\s+(?:bio)?markers?\s+(?:expression|staining|positivity)|"
                           r"discrete\s+(?:\w+\s+){0,2}(?:of\s+(?:a\s+)?)?neuroendocrine\s+carcinoma\s+is\s+not|"
                           r"\bno\s+discrete\s+(?:\w+\s+){0,3}neuroendocrine", re.I)
# a sentence that reports what an EARLIER specimen showed ("A prior biopsy describes ... neuroendocrine features")
PRIOR_SPEC = re.compile(r"\b(?:prior|previous|earlier|outside)\s+(?:\w+\s+){0,4}(?:biops(?:y|ies)|specimens?|resection|"
                        r"reports?|case)\b[^.]{0,40}?\b(?:describe[sd]?|show(?:s|ed)|demonstrat\w+|report\w*|revealed)", re.I)

def sentences(text):
    t = re.sub(r"\s*\n\s*", " ", text)
    return [s for s in re.split(r"\.(?=\s|$)|;\s", t) if s.strip()]

def ne_statements(text):
    """Return list of (kind, snippet), kind in affirmed|negated|uncertain|question|history|other_organ.
    question = clinical question, not a finding ("C/F small cell"); history = earlier specimen / patient history."""
    out = []
    for s in sentences(text):
        for m in NE_DX.finditer(s):
            pre, post = s[max(0, m.start() - 90):m.start()], s[m.end():m.end() + 90]
            win = s[max(0, m.start() - 60):m.end() + 60]
            if re.match(r"small[- ]cell", m.group(0), re.I) and LYMPHOID.search(win):
                continue
            if NE_NOT_PROSTATE.search(win):
                kind = "other_organ"
            elif QUESTION.search(s[max(0, m.start() - 60):m.start()]):
                kind = "question"
            elif PRIOR_SPEC.search(s) or (
                    HISTORY_SENT.search(s) and not re.search(r"consistent|compatible|represent", s, re.I)):
                kind = "history"
            elif NEGATION_PRE.search(pre[-60:]) or NEGATION_POST.search(post):
                kind = "negated"
            elif UNCERTAIN.search(pre) or UNCERTAIN.search(post[:60]):
                kind = "uncertain"
            else:
                kind = "affirmed"
            out.append((kind, s.strip()[:300]))
    return out

def has_tumor(text):
    body = " ".join(s for s in sentences(text)
                    if not (TUMOR_CONTEXT_ONLY.search(s) and not TUMOR_CONTEXT_KEEP.search(s)))
    t = NEG_TUMOR.sub(" ", body)
    return bool(TUMOR.search(t))

def origin_flags(text):
    body = " ".join(s for s in sentences(text) if not HISTORY_SENT.search(s))
    not_prostate = bool(NOT_PROSTATE_ORIGIN.search(body))
    return {
        "prostate": bool(PROSTATE_ORIGIN.search(body)) and not not_prostate,
        "prostate_any": bool(PROSTATE_ORIGIN.search(text)) and not not_prostate,
        "npp": bool(npp_match(body)) or bool(NE_NOT_PROSTATE.search(body)),
        "uncertain": bool(ORIGIN_UNCERTAIN.search(body)) or not_prostate,
        "not_prostate": not_prostate,
        "tumor_uncertain": bool(TUMOR_UNCERTAIN.search(body)) or bool(TECH_CAVEAT.search(body)),
    }

# ----------------------------------------------------------------------------- rules
# lt            lineage transformation indicated, in a report with lineage stains read; lt_type splits it:
#                 nepc    the pathologist diagnoses NE / small-cell carcinoma (true NEPC)
#                 marker  AR loss / prostate-marker loss / NE markers fully positive, no NE carcinoma diagnosis
# origin_loss   AR and/or prostate-marker loss (no NE signal), in a stain workup done to establish tumor origin (origin_interp flag:
#               the pathologist reads the loss as a change of the tumor itself, e.g. "treatment effect")
# focal         focal / weak NE marker staining, or partial prostate-marker loss (weak/focal + negative)
# ar_weak       AR only weak / focal / patchy (partial AR loss)
# indeterminate origin in doubt, scant / non-diagnostic specimen, or stains declared unreliable (decalcification)
# no_stain      NE finding NOT from a stain read in this report (no_stain_source): restated diagnosis in a
#               genomic report, NE carcinoma on morphology with no lineage stain, or NE carcinoma as history / prior
# single_marker only ONE lineage marker (AR / prostate / NE) tested in the tumor: cannot determine
# nlt           lineage markers retained (no transformation)        none   no lineage information
RANK = {"lt": 8, "origin_loss": 7, "focal": 6, "ar_weak": 5, "indeterminate": 4, "no_stain": 3, "single_marker": 2,
        "nlt": 1, "none": 0}
POSITIVE = ("lt", "origin_loss", "focal", "ar_weak", "indeterminate", "no_stain")

# Was the staining done to answer "is this tumor prostatic?" (origin workup) rather than "has it transformed?"
# Signs: the pathologist reasons about the site of origin, attributing the tumor to the prostate "in context",
# "despite" the staining, by morphology / history. (Other-lineage markers in the panel are checked in classify_part.)
ORIGIN_WORKUP = re.compile(
    r"in\s+(?:the\s+)?context|despite|in\s+conjunction\s+with|not\s+site[- ]specific|unusual\s+for|"
    r"supports?\s+(?:a\s+)?prostat\w*\s+(?:origin|primary)|support\w*\s+prostatic\s+rather|rather\s+than|"
    r"primary\s+site|sites?\s+of\s+origin|morpholog\w*\s+(?:resemblance|similar)|resembl\w+\s+(?:the\s+)?prior|"
    r"similar\s+to\s+(?:the\s+)?(?:prior|previous)|(?:prior|previous)\s+(?:prostat\w+\s+)?(?:biopsy|primary)\s+\(|"
    # the pathologist's conclusion rests on something other than the markers: history, morphology, clinical
    # picture, or the origin is left open ("other primary sites cannot be ruled out")
    r"given\s+(?:the\s+)?(?:patient'?s\s+)?(?:clinical\s+)?history|clinical\s+(?:presentation|context)|"
    r"histolog\w*\s+(?:features|appearance)|other\s+(?:potential\s+)?primary|primary\s+(?:is\s+)?(?:unknown|uncertain)|"
    r"remains?\s+on\s+the\s+differential", re.I)
# the pathologist reads the marker loss as a change of the prostate tumor itself (not as a hint the tumor is
# from elsewhere): then the loss is a lineage signal even inside an origin workup
LINEAGE_INTERP = re.compile(
    r"treatment[- ]?(?:related\s+|induced\s+|emergent\s+)?(?:effect|change)|dedifferentiat\w*|"
    r"loss\s+of\s+(?:\w+\s+){0,2}(?:differentiation|lineage|phenotype)|aggressive[- ]variant|double[- ]negative|"
    r"(?:AR|androgen\s+receptor)[- ](?:negative|null|indifferent)\s+prostat|lineage\s+(?:plasticity|switch|change)", re.I)
# ...unless the question was explicitly about transformation
LINEAGE_QUESTION = re.compile(
    r"(?:c/f|concern\w*\s+for|assess\w*\s+for|evaluat\w+\s+for|r/o|rule\s+out|question\s+of)\s+(?:\w+\s+){0,3}?"
    r"(?:small[- ]cell|neuroendocrine|NEPC|transformation|aggressive|lineage|dedifferentiat)", re.I)

def lineage_marker_names(mk):
    """Distinct lineage markers (AR / prostate / NE) with a result; an umbrella term ("prostatic markers") counts 2."""
    names = set()
    for m in mk:
        if m["group"] in LINEAGE_GROUPS and m["result"] in ("pos", "neg", "focal"):
            if m["marker"] in ("PROSTATIC_MARKERS", "NE_MARKERS"):
                names |= {m["marker"] + "_1", m["marker"] + "_2"}
            else:
                names.add(m["marker"])
    return names

def classify_part(text):
    # markers cited only to show the lesion is NOT prostate cancer carry no lineage result
    mk = [m for m in extract_markers(text) if not NOT_INVOLVED.search(m["clause"])]
    ne = ne_statements(text)
    org = origin_flags(text)
    tumor = has_tumor(text) or any(k == "affirmed" for k, _ in ne)

    def res(group, *vals):
        return [m for m in mk if m["group"] == group and m["result"] in vals]
    ar_neg, ar_pos = res("ar", "neg"), res("ar", "pos", "focal")
    ar_full, ar_focal = res("ar", "pos"), res("ar", "focal")
    ne_pos, ne_focal, ne_neg = res("ne", "pos"), res("ne", "focal"), res("ne", "neg")
    pr_pos, pr_neg = res("prost", "pos", "focal"), res("prost", "neg")
    ne_aff = [s for k, s in ne if k == "affirmed"]
    ne_negd = [s for k, s in ne if k == "negated"]
    ne_unc = [s for k, s in ne if k == "uncertain"]

    f = {"ar_loss": False, "nepc_signal": False, "loss_adeno_diff": False, "ar_present": bool(ar_pos),
         "non_prostate_primary": False, "ne_focal": False, "ar_weak": False, "origin_interp": False}
    ev = []
    if not tumor:
        # benign / non-diagnostic part: markers are about normal tissue
        st = "none"
        return st, f, ev, {"tumor": False, "lineage_markers": set(), "ne_morph": False, **org}
    lin = lineage_marker_names(mk)
    # focal NE staining and weak AR are kept as flags even when a stronger signal decides the status
    if ne_focal and not ne_pos and not ne_negd:
        f["ne_focal"] = True
    if ar_focal and not ar_full:
        f["ar_weak"] = True

    pr_full = res("prost", "pos")
    other_pos = res("other", "pos")
    prostate_origin = org["prostate"] or bool(pr_pos) or (org["prostate_any"] and not org["npp"])
    npp = org["npp"] and not pr_full
    f["non_prostate_primary"] = npp
    # another lineage's marker is positive and no prostate marker is: origin is in doubt
    origin_doubt = org["uncertain"] or (bool(other_pos) and not pr_pos)

    # signals
    if ar_neg and not ar_pos:
        f["ar_loss"] = True; ev += [m["clause"] for m in ar_neg]
    ne_signal = bool(ne_aff) or (bool(ne_pos) and not ne_negd)
    if ne_signal:
        f["nepc_signal"] = True; ev += ne_aff + [m["clause"] for m in ne_pos]
    if pr_neg and not pr_pos:
        f["loss_adeno_diff"] = True; ev += [m["clause"] for m in pr_neg]

    signal = f["ar_loss"] or f["nepc_signal"] or f["loss_adeno_diff"]
    if NE_NOT_PROSTATE.search(text) and not pr_full:
        # well-differentiated NET / carcinoid / Merkel / pancreatic NE neoplasm: a different tumor
        f.update(non_prostate_primary=True, nepc_signal=False, ar_loss=False, loss_adeno_diff=False,
                 ne_focal=False, ar_weak=False)
        return "none", f, [], {"tumor": True, "lineage_markers": set(), "ne_morph": False, **org}
    ctx = {"tumor": True, "lineage_markers": lin, "ne_morph": bool(ne_aff), **org}
    if npp:
        st = "none"
        # manual review 2026-12: when the tumor is called another primary, only the pathologist's own doubt about the
        # origin (or a prostate attribution) keeps it open: other-organ markers being positive SUPPORT the other
        # primary, and an explicit "not prostate" ("lacks features of prostate cancer") settles it
        if f["nepc_signal"] or (signal and not org["not_prostate"] and (org["prostate"] or org["uncertain"])):
            # NE carcinoma in a tumor called non-prostate (e.g. lung small cell), or two tumors / origin unsettled
            st = "indeterminate"
        else:
            # AR / prostate-marker negativity in a tumor clearly diagnosed as another primary
            # (e.g. urothelial carcinoma, GATA3+, NKX3.1-) is expected, not plasticity
            f.update(ar_loss=False, loss_adeno_diff=False, ne_focal=False, ar_weak=False)
        m_npp = npp_match(text) or NPP.search(text) or NE_NOT_PROSTATE.search(text)
        ev += [m_npp.group(0)] if m_npp else []
    elif signal:
        # Read the pathologist's conclusion before the markers. Prostate-marker loss is the ONLY signal and the
        # stains were an origin workup (other-lineage markers in the panel, or the conclusion reasons about the
        # site of origin: "in context", "despite", "given the history", "other primary sites cannot be ruled
        # out"): the stain answered "is this prostate?", so it goes to the origin-workup group, whether or not the
        # origin was settled -- unless the question was transformation. When the pathologist reads the loss as a
        # change of the prostate tumor ("treatment effect", "dedifferentiated") it STAYS in the origin workup
        # (user decision 2026-12-02) and is flagged origin_interp, a subgroup of the origin-workup group
        # (user decision 2026-12-03) AR loss counts here too: AR is part of the "is this prostate?" panel, and
        # the pathologist's treatment-effect reading of an AR- / NKX3.1- tumor in an origin workup is the same case
        only_lad = (f["loss_adeno_diff"] or f["ar_loss"]) and not f["nepc_signal"]
        panel_other = any(m["group"] == "other" and m["result"] in ("pos", "neg", "focal") for m in mk)
        origin_purpose = (only_lad and (panel_other or ORIGIN_WORKUP.search(text) or org["uncertain"])
                          and not LINEAGE_QUESTION.search(text))
        if ne_aff and not origin_doubt:
            # NE carcinoma morphology called by the pathologist counts even if origin is not restated
            st = "lt"
        elif origin_purpose:
            # ...but focal NE staining in the same tumor keeps it in the focal subgroup
            st = "focal" if f["ne_focal"] else "origin_loss"
            f["origin_interp"] = st == "origin_loss" and bool(LINEAGE_INTERP.search(text))
            if f["ne_focal"]:
                ev += [m["clause"] for m in ne_focal]
        elif prostate_origin and not (origin_doubt and not pr_full) and not org["tumor_uncertain"]:
            # marker-only signals need prostate origin and no doubt about the origin
            st = "lt"
        else:
            st = "indeterminate"  # origin in doubt, or marker-only signal in a scant / non-diagnostic specimen
    elif f["ne_focal"]:
        # focal / weak NE marker staining only: own subgroup
        st = "focal"; ev += [m["clause"] for m in ne_focal]
    elif ne_unc:
        st = "indeterminate"; ev += ne_unc
    elif pr_neg and pr_pos and not pr_full:
        # only weak/focal prostate-marker staining plus a negative one: partial loss
        st = "focal"; ev += [m["clause"] for m in pr_neg + pr_pos][:2]
    elif f["ar_weak"]:
        # AR only weak / focal / patchy: partial AR loss, own subgroup
        st = "ar_weak"; ev += [m["clause"] for m in ar_focal][:2]
    elif ar_pos or pr_pos or ne_neg or ne_negd or ar_neg:
        st = "nlt"; ev += ne_negd[:1] + [m["clause"] for m in (ar_pos + pr_pos)[:1]]
    else:
        st = "none"
    if st == "nlt" and org["tumor_uncertain"]:
        st = "indeterminate"  # scant / suspicious specimen
    if st in ("focal", "ar_weak") and origin_doubt and not pr_pos:
        st = "indeterminate"  # focal change in a tumor whose origin is in doubt (e.g. CK20+/CDX2+ tumor)
    return st, f, ev, ctx

def classify_note(text, proc_desc=""):
    if GENOMIC_PROC.search(proc_desc or ""):
        # genomic / lab reports: only the restated tissue diagnosis is read
        out = {"status": "none", "source": "genomic/lab", "ar_loss": False, "nepc_signal": False,
               "loss_adeno_diff": False, "ar_present": False, "non_prostate_primary": False,
               "ne_focal": False, "ar_weak": False, "tech_caveat": False, "single_marker_from": "",
               "n_lineage_markers": 0, "evidence": "", "n_parts": 0, "tumor_tissue": False,
               "lt_type": "", "origin_interp": False, "no_stain_source": ""}
        for m in ORIG_DX.finditer((text or "").replace("\r\n", "\n")):
            dx = m.group(1)
            kinds = [k for k, _ in ne_statements(dx)]
            if "affirmed" in kinds and not npp_match(dx):
                # a restated diagnosis, not a stain read in this report: its own group
                out.update(status="no_stain", no_stain_source="restated", nepc_signal=True, tumor_tissue=True,
                           evidence="Original Pathologic Diagnosis - " + dx.strip()[:150])
                break
        return out
    t = clean(text)
    best, flags, evid, parts = "none", {}, [], split_parts(t)
    # a primary NE carcinoma of another organ anywhere in the report (e.g. colon resection) means the
    # lymph-node / liver parts of the same report are that tumor too
    note_npp_ne = bool(re.search(r"invasive\s+(?:high[- ]grade\s+)?neuroendocrine\s+carcinoma|"
                                 r"(?:colonic|colon|colorectal|cecal|gastric|pancreatic|lung|pulmonary|bladder|urothelial)"
                                 r"\s+(?:primary|origin)", t, re.I)) and not re.search(r"prostat\w*\s+(?:primary|origin)", t, re.I)
    # origin-workup wording often sits in a NOTE shared by all parts ("NKX3.1 is negative in part A ...
    # despite this limited staining, consistent with metastatic prostate adenocarcinoma"): check the whole report
    # ("treatment effect" / "dedifferentiated" wording no longer takes a report out: it flags origin_interp)
    note_origin_workup = (bool(ORIGIN_WORKUP.search(t)) or any(
        m["group"] == "other" and m["result"] in ("pos", "neg", "focal") for m in extract_markers(t))) \
        and not LINEAGE_QUESTION.search(t)
    note_interp = bool(LINEAGE_INTERP.search(t))
    # pathologist says the stains may be unreliable (decalcification, Bouin's fixative): negative / weak stains
    # are not trusted anywhere in the report (the caveat usually sits in a shared NOTE)
    note_tech = bool(TECH_CAVEAT.search(t))
    # pathologist calls the NE staining focal ("Although focal neuroendocrine biomarker expression is present, a
    # discrete component of a neuroendocrine carcinoma is not present"), often in a NOTE of another part
    note_ne_focal = bool(NE_FOCAL_STMT.search(re.sub(r"\s+", " ", t)))
    tumor_tissue, lin_all, ne_morph, lin_clauses = False, set(), False, []
    lt_nepc = False   # an lt part whose signal includes an NE carcinoma diagnosis by the pathologist
    for p in parts:
        st, f, ev, ctx = classify_part(p)
        tumor_tissue = tumor_tissue or ctx["tumor"]
        lin_all |= ctx["lineage_markers"]
        ne_morph = ne_morph or ctx["ne_morph"]
        if ctx["lineage_markers"]:
            lin_clauses += [m["clause"] for m in extract_markers(p)
                            if m["group"] in LINEAGE_GROUPS and m["result"] in ("pos", "neg", "focal")
                            and not NOT_INVOLVED.search(m["clause"])][:2]
        # (also when the part was left indeterminate because the origin is open: the purpose decides)
        if st in ("lt", "indeterminate") and note_origin_workup and (f["loss_adeno_diff"] or f["ar_loss"]) \
                and not f["nepc_signal"] and not f["non_prostate_primary"] \
                and not (st == "indeterminate" and npp_match(t)):   # NOTE favours another primary: stays open
            st = "focal" if f["ne_focal"] else "origin_loss"
            f["origin_interp"] = st == "origin_loss" and note_interp
        if (st == "lt" and note_ne_focal and f["nepc_signal"] and not ctx["ne_morph"]
                and not f["ar_loss"] and not f["loss_adeno_diff"]):
            st = "focal"; f.update(nepc_signal=False, ne_focal=True)
        if note_npp_ne and st == "lt":
            st = "indeterminate"; f["non_prostate_primary"] = True
        if note_tech and not f["nepc_signal"]:
            if st in ("lt", "origin_loss", "ar_weak"):
                st = "indeterminate"
            f.update(ar_loss=False, loss_adeno_diff=False, ar_weak=False)
        if st == "lt" and ctx["ne_morph"]:
            lt_nepc = True
        if RANK[st] > RANK[best]:
            best = st
        for k, v in f.items():
            flags[k] = flags.get(k, False) or v
        if st in POSITIVE:
            evid += ev
    # only ONE lineage marker was tested in the tumor (e.g. "lesional cells are positive for NKX3.1"): the panel
    # is too small to say whether the lineage changed, unless the pathologist describes NE morphology
    single_from = ""
    # (an origin workup keeps its label: the purpose of the stain is known; n_lineage_markers still says 1)
    if best in ("lt", "focal", "ar_weak", "indeterminate", "nlt") and len(lin_all) == 1 and not ne_morph:
        single_from, best = best, "single_marker"
        evid = lin_clauses[:2] + evid
    # findings NOT from a stain read in this report get their own group (user decision 2026-12-02):
    # NE carcinoma called on morphology with no lineage marker reported, or NE carcinoma only as history / prior
    no_stain_source, lt_type = "", ""
    if best == "lt" and not lin_all:
        best, no_stain_source = "no_stain", "morphology"
    elif best == "lt":
        lt_type = "nepc" if lt_nepc else "marker"
    if best == "none":
        other_site = re.compile(r"\b(?:of|in|from)\s+(?:the\s+)?(?:lung|pulmonary|bladder|colon|rectum|pancrea\w*|"
                                r"stomach|esophag\w*|cervix|skin|thyroid)|\b(?:lung|pulmonary|bladder|merkel)\b", re.I)
        hist = [s for k, s in ne_statements(t) if k == "history" and not npp_match(s) and not other_site.search(s)]
        if hist and not note_npp_ne and not any(k == "other_organ" for k, _ in ne_statements(t)):
            best, no_stain_source = "no_stain", "history"
            evid = hist[:1] + evid
    # de-duplicate evidence, keep short
    seen, ev_out = set(), []
    for e in evid:
        e = re.sub(r"\s+", " ", e).strip()
        if e and e not in seen:
            seen.add(e); ev_out.append(e[:200])
    return {"status": best, "source": "text", **{k: flags.get(k, False) for k in
            ("ar_loss", "nepc_signal", "loss_adeno_diff", "ar_present", "non_prostate_primary", "ne_focal", "ar_weak")},
            "tech_caveat": note_tech, "single_marker_from": single_from, "n_lineage_markers": len(lin_all),
            "evidence": " || ".join(ev_out[:4]), "n_parts": len(parts), "tumor_tissue": tumor_tissue,
            "lt_type": lt_type, "origin_interp": best == "origin_loss" and flags.get("origin_interp", False),
            "no_stain_source": no_stain_source}
