# Indonesian Logistics Service Review Analysis

Computational materials for the logistics-service review analysis reported in
the study, *“Why Do Customers Leave?” Explaining Platform Switching Through
Emotional Frustration: Evidence from Sentiment Analysis and Survey Research.*

## Scope

The repository implements the documented sequence below:

1. Logistics-domain filtering using the versioned 122-expression domain dictionary.
2. Rule-based multi-label identification of three logistics service dimensions: Timeliness, Order condition, and Tracking and tracing.
3. Extractive context construction for each review–aspect record, followed by three-class sentiment prediction using
   `w11wo/indonesian-roberta-base-sentiment-classifier`.
4. Construction of review–aspect records from multi-label assignments for
   dimension-level sentiment distributions.
5. Optional calculation of sentiment-validation metrics from human annotations.

The public pipeline classifies the retained extractive context for each
review–aspect record. It does not claim that the classifier measures the survey
constructs or individual platform-switching intention.

## Repository structure

```text
.
├── src/
│   ├── logistics_domain_filter.py
│   ├── aspect_classification.py
│   ├── sentiment_analysis.py
│   └── validation.py
├── data/                         # Local input data, excluded from Git
├── outputs/                      # Generated outputs, excluded from Git
├── results/                      # Non-identifying aggregate study results
│   ├── sentiment_validation_summary.md
│   └── reported_aggregate_results.md
├── docs/CODE_AVAILABILITY.md
├── requirements.txt
└── run_pipeline.py
```

## Use the analysis

```bash
git clone https://github.com/ANicole15/indonesian-logistics-review-analysis.git
cd indonesian-logistics-review-analysis
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For Google Colab:

```python
!git clone https://github.com/ANicole15/indonesian-logistics-review-analysis.git
%cd indonesian-logistics-review-analysis
!pip install -r requirements.txt
```

## Run the workflow

Place an authorised review file in `data/`. The default workflow expects
`review_id` and `comments` columns.

```bash
python run_pipeline.py \
  --input data/reviews_7338.xlsx \
  --output outputs/run_YYYYMMDD
```

The final context-level sentiment outputs are written to
`outputs/run_YYYYMMDD/03_sentiment_analysis/`.

## Reported aggregate results

The repository does not publish raw reviews, record-level predictions, or the
human-annotation workbook. These files may contain platform-derived text and
user identifiers. Non-identifying aggregate results from the manual sentiment
validation and the reported study results are available in
[`results/sentiment_validation_summary.md`](results/sentiment_validation_summary.md).
The coverage counts, classifier summary, structural-model inputs, and IPA
values are also listed in
[`results/reported_aggregate_results.md`](results/reported_aggregate_results.md).

## Validation

After manually annotating a sample, calculate the sentiment confusion matrix
and per-class metrics as follows:

```bash
python src/validation.py \
  --input data/human_validation.csv \
  --output outputs/validation_YYYYMMDD \
  --human-column human_sentiment \
  --model-column model_sentiment
```

The script reports direct overall accuracy, direct error rate, per-class
precision/recall/F1, and the conventional macro-F1 (mean of class F1 scores).

## Model and method citations

W. Wongso, “indonesian-roberta-base-sentiment-classifier (Revision e402e46),”
Hugging Face, 2023, doi: 10.57967/hf/0644. Available:
https://huggingface.co/w11wo/indonesian-roberta-base-sentiment-classifier

Y. Liu *et al.*, “RoBERTa: A Robustly Optimized BERT Pretraining Approach,”
arXiv:1907.11692, 2019, doi: 10.48550/arXiv.1907.11692.

B. Wilie *et al.*, “IndoNLU: Benchmark and Resources for Evaluating Indonesian
Natural Language Understanding,” in *Proc. 1st AACL-IJCNLP*, 2020, pp. 843-857,
doi: 10.18653/v1/2020.aacl-main.85.

M. Sokolova and G. Lapalme, “A systematic analysis of performance measures for
classification tasks,” *Information Processing & Management*, vol. 45, no. 4,
pp. 427-437, 2009, doi: 10.1016/j.ipm.2009.03.002.

## Data and privacy

Raw reviews, usernames, human annotations, and generated model outputs are not
included in the public repository. This keeps the public release limited to
code, versioned dictionaries, and execution instructions. See
[`data/README.md`](data/README.md) for the local-data requirements.

An Excel workbook may be used locally for annotation or validation, but the
public repository should contain only an empty template or non-identifying
aggregate results. Keep the completed annotation workbook local.

## Reproducibility notes

- Run the workflow only with authorised local review data.
- Keep raw reviews, usernames, human annotations, and private survey data outside
  the repository.
- Use the aggregate result files as the public reference for the reported
  analysis.
