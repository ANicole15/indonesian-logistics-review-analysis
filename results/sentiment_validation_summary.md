# Sentiment validation and error-analysis summary

## Purpose and scope

This file reports non-identifying aggregate results from the manual validation
of sentiment predictions. The validation sample contained 349 representative-
core records. The full human-annotation workbook, individual review text, and
record-level predictions are not deposited because they may contain
platform-derived content and user identifiers.

## Human versus model sentiment classification

The primary evaluation used 349 records from the representative core. Human
and model labels used the same three-class label space: Positive, Negative,
and Neutral.

| Human label / Model label | Positive | Negative | Neutral | Total |
|---|---:|---:|---:|---:|
| Positive | 249 | 21 | 0 | 270 |
| Negative | 13 | 42 | 1 | 56 |
| Neutral | 5 | 2 | 16 | 23 |
| **Total** | **267** | **65** | **17** | **349** |

| Metric | Result |
|---|---:|
| Accuracy (307 / 349 correct predictions) | 87.97% |
| Error rate | 12.03% |
| Cohen's kappa | 0.6791 |
| Expected agreement | 62.50% |
| Macro precision | 84.00% |
| Macro recall | 78.93% |
| Macro F1-score | 80.72% |
| Weighted precision | 88.72% |
| Weighted recall | 87.97% |
| Weighted F1-score | 88.16% |

| Sentiment class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Positive | 93.26% | 92.22% | 92.74% |
| Negative | 64.62% | 75.00% | 69.42% |
| Neutral | 94.12% | 69.57% | 80.00% |

Negative was the weakest-performing class by F1, while Positive had the largest
support. The class imbalance should be considered when interpreting accuracy;
macro-F1 is reported alongside weighted-F1 for this reason.

## Reproduction note

The scripts calculate validation statistics from a locally stored annotation
file containing `human_sentiment` and `model_sentiment` columns. See
`src/validation.py` and the Validation section of the repository README.
