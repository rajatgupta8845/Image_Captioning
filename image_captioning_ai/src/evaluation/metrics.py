"""Captioning evaluation metrics: BLEU-1..4, METEOR, ROUGE-L, CIDEr, SPICE.

Every metric function takes the same shape of input -- references and
hypotheses keyed by image id -- matching the standard `coco-caption` (gts,
res) convention, so results are directly comparable to published numbers
computed the same way:

    references: Dict[image_id, List[str]]   # multiple ground-truth captions
    hypotheses: Dict[image_id, str]          # one generated caption

All functions operate on already-cleaned, whitespace-tokenizable text (see
`datasets.preprocessing.clean_caption`). Nothing here fabricates a score --
if an optional dependency (SPICE needs a JVM, METEOR needs NLTK corpora) is
unavailable, the corresponding function raises or returns `None` rather than
silently reporting 0.
"""
from __future__ import annotations

from typing import Dict, List, Optional

_NLTK_READY = False


def _ensure_nltk_resources() -> None:
    global _NLTK_READY
    if _NLTK_READY:
        return
    import nltk

    for resource in ("wordnet", "omw-1.4", "punkt", "punkt_tab"):
        try:
            nltk.data.find(f"corpora/{resource}")
        except LookupError:
            try:
                nltk.download(resource, quiet=True)
            except Exception:
                pass
    _NLTK_READY = True


def compute_bleu(references: Dict[str, List[str]], hypotheses: Dict[str, str]) -> Dict[str, float]:
    """Corpus-level BLEU-1 through BLEU-4 with NLTK's smoothing method 4
    (avoids zero scores from unmatched higher-order n-grams on short captions)."""
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu

    image_ids = list(hypotheses.keys())
    list_of_references = [[ref.split() for ref in references[iid]] for iid in image_ids]
    hypotheses_tokens = [hypotheses[iid].split() for iid in image_ids]

    smoothing = SmoothingFunction().method4
    scores = {}
    for n in range(1, 5):
        weights = tuple(1.0 / n for _ in range(n)) + tuple(0.0 for _ in range(4 - n))
        scores[f"bleu{n}"] = corpus_bleu(list_of_references, hypotheses_tokens, weights=weights, smoothing_function=smoothing)
    return scores


def compute_meteor(references: Dict[str, List[str]], hypotheses: Dict[str, str]) -> Optional[float]:
    try:
        _ensure_nltk_resources()
        from nltk.translate.meteor_score import meteor_score
    except ImportError:
        return None

    scores = []
    for image_id, hyp in hypotheses.items():
        refs = [ref.split() for ref in references[image_id]]
        scores.append(meteor_score(refs, hyp.split()))
    return sum(scores) / len(scores) if scores else 0.0


def compute_rouge_l(references: Dict[str, List[str]], hypotheses: Dict[str, str]) -> float:
    """ROUGE-L F1, averaged over the best-matching reference per image."""
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = []
    for image_id, hyp in hypotheses.items():
        best = max(scorer.score(ref, hyp)["rougeL"].fmeasure for ref in references[image_id])
        scores.append(best)
    return sum(scores) / len(scores) if scores else 0.0


def compute_cider(references: Dict[str, List[str]], hypotheses: Dict[str, str]) -> Optional[float]:
    """CIDEr via `pycocoevalcap` (TF-IDF-weighted n-gram consensus)."""
    try:
        from pycocoevalcap.cider.cider import Cider
    except ImportError:
        return None

    gts = {iid: refs for iid, refs in references.items() if iid in hypotheses}
    res = {iid: [hyp] for iid, hyp in hypotheses.items()}
    score, _ = Cider().compute_score(gts, res)
    return float(score)


def compute_spice(references: Dict[str, List[str]], hypotheses: Dict[str, str]) -> Optional[float]:
    """SPICE requires a local JVM (it shells out to a bundled Java tool via
    `pycocoevalcap`). Returns None (rather than raising) when unavailable so
    a full evaluation run can still report every other metric."""
    try:
        from pycocoevalcap.spice.spice import Spice
    except ImportError:
        return None

    gts = {iid: refs for iid, refs in references.items() if iid in hypotheses}
    res = {iid: [hyp] for iid, hyp in hypotheses.items()}
    try:
        score, _ = Spice().compute_score(gts, res)
        return float(score)
    except Exception:
        return None  # most commonly: no `java` executable on PATH


def compute_metrics(
    references: Dict[str, List[str]],
    hypotheses: Dict[str, str],
    metrics: Optional[List[str]] = None,
) -> Dict[str, Optional[float]]:
    """Dispatch over the requested metric names (as listed in a config's
    `evaluation.metrics`). Unknown or unavailable metrics are reported as
    `None` rather than omitted, so downstream logging/CSV columns stay stable."""
    metrics = metrics or ["bleu1", "bleu2", "bleu3", "bleu4", "meteor", "rouge_l", "cider", "spice"]
    results: Dict[str, Optional[float]] = {}

    bleu_needed = {f"bleu{n}" for n in range(1, 5)} & set(metrics)
    if bleu_needed:
        bleu_scores = compute_bleu(references, hypotheses)
        results.update({k: v for k, v in bleu_scores.items() if k in bleu_needed})

    if "meteor" in metrics:
        results["meteor"] = compute_meteor(references, hypotheses)
    if "rouge_l" in metrics:
        results["rouge_l"] = compute_rouge_l(references, hypotheses)
    if "cider" in metrics:
        results["cider"] = compute_cider(references, hypotheses)
    if "spice" in metrics:
        results["spice"] = compute_spice(references, hypotheses)

    return results
