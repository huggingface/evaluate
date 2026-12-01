# Copyright 2020 The HuggingFace Evaluate Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
""" BLEU metric. """

import collections
import math

import datasets

import evaluate

from .tokenizer_13a import Tokenizer13a


def _ngram_counts(segment, max_order):
    return collections.Counter(
        tuple(segment[i : i + order]) for order in range(1, max_order + 1) for i in range(len(segment) - order + 1)
    )


def _ngram_precisions(reference_corpus, translation_corpus, max_order=4, smooth=False):
    """Clipped n-gram precisions, as in https://github.com/tensorflow/nmt/blob/master/nmt/scripts/bleu.py"""
    matches_by_order = [0] * max_order
    possible_matches_by_order = [0] * max_order
    for references, translation in zip(reference_corpus, translation_corpus):
        merged_ref_ngram_counts = collections.Counter()
        for reference in references:
            merged_ref_ngram_counts |= _ngram_counts(reference, max_order)
        overlap = _ngram_counts(translation, max_order) & merged_ref_ngram_counts
        for ngram, count in overlap.items():
            matches_by_order[len(ngram) - 1] += count
        for order in range(1, max_order + 1):
            possible_matches_by_order[order - 1] += max(len(translation) - order + 1, 0)
    if smooth:
        return [(m + 1.0) / (p + 1.0) for m, p in zip(matches_by_order, possible_matches_by_order)]
    return [m / p if p > 0 else 0.0 for m, p in zip(matches_by_order, possible_matches_by_order)]


_CITATION = """\
@INPROCEEDINGS{Papineni02bleu:a,
    author = {Kishore Papineni and Salim Roukos and Todd Ward and Wei-jing Zhu},
    title = {BLEU: a Method for Automatic Evaluation of Machine Translation},
    booktitle = {},
    year = {2002},
    pages = {311--318}
}
@inproceedings{lin-och-2004-orange,
    title = "{ORANGE}: a Method for Evaluating Automatic Evaluation Metrics for Machine Translation",
    author = "Lin, Chin-Yew  and
      Och, Franz Josef",
    booktitle = "{COLING} 2004: Proceedings of the 20th International Conference on Computational Linguistics",
    month = "aug 23{--}aug 27",
    year = "2004",
    address = "Geneva, Switzerland",
    publisher = "COLING",
    url = "https://www.aclweb.org/anthology/C04-1072",
    pages = "501--507",
}
"""

_DESCRIPTION = """\
BLEU (Bilingual Evaluation Understudy) is an algorithm for evaluating the quality of text which has been machine-translated from one natural language to another.
Quality is considered to be the correspondence between a machine's output and that of a human: "the closer a machine translation is to a professional human translation, the better it is"
– this is the central idea behind BLEU. BLEU was one of the first metrics to claim a high correlation with human judgements of quality, and remains one of the most popular automated and inexpensive metrics.

Scores are calculated for individual translated segments—generally sentences—by comparing them with a set of good quality reference translations.
Those scores are then averaged over the whole corpus to reach an estimate of the translation's overall quality.
Neither intelligibility nor grammatical correctness are not taken into account.
"""

_KWARGS_DESCRIPTION = """
Computes BLEU score of translated segments against one or more references.
Args:
    predictions: list of translations to score.
    references: list of lists of or just a list of references for each translation.
    tokenizer : approach used for tokenizing `predictions` and `references`.
        The default tokenizer is `tokenizer_13a`, a minimal tokenization approach that is equivalent to `mteval-v13a`, used by WMT.
        This can be replaced by any function that takes a string as input and returns a list of tokens as output.
    max_order: Maximum n-gram order to use when computing BLEU score.
    smooth: Whether or not to apply Lin et al. 2004 smoothing.
Returns:
    'bleu': bleu score,
    'precisions': geometric mean of n-gram precisions,
    'brevity_penalty': brevity penalty,
    'length_ratio': ratio of lengths,
    'translation_length': translation_length,
    'reference_length': reference_length
Examples:

    >>> predictions = ["hello there general kenobi", "foo bar foobar"]
    >>> references = [
    ...     ["hello there general kenobi", "hello there!"],
    ...     ["foo bar foobar"]
    ... ]
    >>> bleu = evaluate.load("bleu")
    >>> results = bleu.compute(predictions=predictions, references=references)
    >>> print(results["bleu"])
    1.0

    With several references, the brevity penalty uses the reference closest in length to the prediction:

    >>> predictions = ["the cat sat on the mat today"]
    >>> references = [["the cat sat on the mat today in the sun", "the cat sat"]]
    >>> results = bleu.compute(predictions=predictions, references=references)
    >>> print(results["reference_length"], round(results["brevity_penalty"], 4))
    10 0.6514

    An empty alternate reference is allowed:

    >>> predictions = ["a valid four word answer"]
    >>> references = [["a valid four word answer", ""]]
    >>> results = bleu.compute(predictions=predictions, references=references)
    >>> print(results["bleu"], results["reference_length"])
    1.0 5
"""


@evaluate.utils.file_utils.add_start_docstrings(_DESCRIPTION, _KWARGS_DESCRIPTION)
class Bleu(evaluate.Metric):
    def _info(self):
        return evaluate.MetricInfo(
            description=_DESCRIPTION,
            citation=_CITATION,
            inputs_description=_KWARGS_DESCRIPTION,
            features=[
                datasets.Features(
                    {
                        "predictions": datasets.Value("string", id="sequence"),
                        "references": datasets.Sequence(datasets.Value("string", id="sequence"), id="references"),
                    }
                ),
                datasets.Features(
                    {
                        "predictions": datasets.Value("string", id="sequence"),
                        "references": datasets.Value("string", id="sequence"),
                    }
                ),
            ],
            codebase_urls=["https://github.com/tensorflow/nmt/blob/master/nmt/scripts/bleu.py"],
            reference_urls=[
                "https://en.wikipedia.org/wiki/BLEU",
                "https://towardsdatascience.com/evaluating-text-output-in-nlp-bleu-at-your-own-risk-e8609665a213",
            ],
        )

    def _compute(self, predictions, references, tokenizer=Tokenizer13a(), max_order=4, smooth=False):
        # if only one reference is provided make sure we still use list of lists
        if isinstance(references[0], str):
            references = [[ref] for ref in references]

        references = [[tokenizer(r) for r in ref] for ref in references]
        predictions = [tokenizer(p) for p in predictions]
        precisions = _ngram_precisions(references, predictions, max_order=max_order, smooth=smooth)
        translation_length = sum(len(p) for p in predictions)
        # The brevity penalty uses the reference whose length is closest to the prediction (ties go to
        # the shorter one), as in Papineni et al. (2002), multi-bleu.perl, sacrebleu and NLTK. The TF
        # nmt `compute_bleu` this metric used to call takes the *shortest* reference instead, and
        # divides by its length before returning, so an empty alternate reference made it crash.
        reference_length = sum(
            min((abs(len(r) - len(p)), len(r)) for r in refs)[1] for refs, p in zip(references, predictions)
        )
        geo_mean = math.exp(sum(math.log(p) for p in precisions) / max_order) if min(precisions) > 0 else 0.0
        ratio = translation_length / reference_length if reference_length > 0 else float("inf")
        bp = 1.0 if ratio > 1.0 else (math.exp(1 - 1.0 / ratio) if ratio > 0 else 0.0)
        bleu = geo_mean * bp
        return {
            "bleu": bleu,
            "precisions": precisions,
            "brevity_penalty": bp,
            "length_ratio": ratio,
            "translation_length": translation_length,
            "reference_length": reference_length,
        }
