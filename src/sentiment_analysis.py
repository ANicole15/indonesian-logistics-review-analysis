"""Extract aspect contexts and classify their three-class sentiment.

The input must be aspect_classification_target_only.csv from the preceding
rule-based multi-label classification stage. Each review–aspect record is
given a deterministic extractive context containing the matched aspect
evidence. The pretrained model predicts sentiment for that context.
"""

from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path

import pandas as pd


MODEL_NAME = "w11wo/indonesian-roberta-base-sentiment-classifier"
ASPECT_ORDER = ["Timeliness", "Order condition", "Tracking and tracing"]
ASPECT_KEYWORD_COLUMNS = {
    "Timeliness": "matched_timeliness_keywords",
    "Order condition": "matched_order_condition_keywords",
    "Tracking and tracing": "matched_tracking_keywords",
}
LABEL_MAP = {
    "label_0": "negative",
    "label_1": "neutral",
    "label_2": "positive",
    "negative": "negative",
    "neutral": "neutral",
    "positive": "positive",
}


def parse_aspect_list(value: object) -> list[str]:
    if pd.isna(value) or value in ("", "Others", "[]"):
        return []
    if isinstance(value, list):
        return value
    try:
        parsed = ast.literal_eval(str(value))
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
    except (ValueError, SyntaxError):
        pass
    return [item.strip() for item in str(value).split(";") if item.strip()]


def normalise_label(label: object) -> str:
    key = str(label).strip().lower()
    if key not in LABEL_MAP:
        raise ValueError(
            f"Unexpected model label {label!r}. Confirm the checkpoint label mapping."
        )
    return LABEL_MAP[key]


def _contains_term(text: str, term: str) -> bool:
    return re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text, re.IGNORECASE) is not None


def extract_aspect_context(text: str, keyword_text: object, window_tokens: int = 18) -> str:
    """Return the shortest sentence or bounded extractive window with aspect evidence."""
    text = str(text or "").strip()
    keywords = [item.strip() for item in str(keyword_text or "").split(";") if item.strip()]
    if not text or not keywords:
        return ""

    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+|[\r\n]+", text) if part.strip()]
    matching_sentences = [
        sentence for sentence in sentences
        if any(_contains_term(sentence, keyword) for keyword in keywords)
    ]
    if matching_sentences:
        return min(matching_sentences, key=len)

    first_match = None
    for keyword in keywords:
        match = re.search(r"(?<!\w)" + re.escape(keyword) + r"(?!\w)", text, re.IGNORECASE)
        if match and (first_match is None or match.start() < first_match.start()):
            first_match = match
    if first_match is None:
        return ""

    token_spans = list(re.finditer(r"\S+", text))
    center = next((i for i, span in enumerate(token_spans) if span.start() <= first_match.start() < span.end()), 0)
    left = max(0, center - window_tokens)
    right = min(len(token_spans), center + window_tokens + 1)
    return text[token_spans[left].start():token_spans[right - 1].end()]


def main(args: argparse.Namespace) -> None:
    # These optional dependencies are installed through requirements.txt.
    # Importing them here keeps --help and static inspection available before
    # the research environment has been installed.
    import torch
    from transformers import pipeline

    source = Path(args.input)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    review_aspects = pd.read_csv(source)
    required = {args.id_column, args.text_column, "aspect_list"}
    missing = required - set(review_aspects.columns)
    if missing:
        raise KeyError(f"Missing columns: {sorted(missing)}")

    review_aspects["aspect"] = review_aspects["aspect_list"].apply(parse_aspect_list)
    review_aspects = review_aspects.explode("aspect").dropna(subset=["aspect"]).copy()
    review_aspects["record_id"] = range(1, len(review_aspects) + 1)
    review_aspects[args.text_column] = review_aspects[args.text_column].fillna("").astype(str)
    review_aspects["aspect_context"] = review_aspects.apply(
        lambda row: extract_aspect_context(
            row[args.text_column],
            row.get(ASPECT_KEYWORD_COLUMNS.get(row["aspect"], ""), ""),
            args.window_tokens,
        ),
        axis=1,
    )
    review_aspects["context_available"] = review_aspects["aspect_context"].ne("")
    classifiable = review_aspects[review_aspects["context_available"]].copy()
    if classifiable.empty:
        raise ValueError("No review–aspect record contains a usable aspect context.")

    device = 0 if torch.cuda.is_available() else -1
    classifier = pipeline(
        "sentiment-analysis",
        model=args.model,
        tokenizer=args.model,
        device=device,
    )
    predictions = classifier(
        classifiable["aspect_context"].tolist(),
        truncation=True,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )
    classifiable["model_sentiment"] = [
        normalise_label(item["label"]) for item in predictions
    ]

    review_aspects.to_csv(output / "review_aspect_contexts.csv", index=False)
    classifiable.to_csv(output / "review_aspect_contexts_with_sentiment.csv", index=False)

    counts = pd.crosstab(classifiable["aspect"], classifiable["model_sentiment"])
    counts = counts.reindex(index=ASPECT_ORDER, columns=["negative", "neutral", "positive"], fill_value=0)
    counts["total_n"] = counts.sum(axis=1)
    counts.to_csv(output / "sentiment_counts_by_aspect.csv")

    percentages = counts[["negative", "neutral", "positive"]].div(
        counts["total_n"].replace(0, pd.NA), axis=0
    ).mul(100).round(2)
    percentages.columns = ["negative_pct", "neutral_pct", "positive_pct"]
    percentages["total_n"] = counts["total_n"]
    percentages.to_csv(output / "sentiment_percentage_by_aspect.csv")

    print(f"Review–aspect records identified: {len(review_aspects)}")
    print(f"Aspect contexts classified: {len(classifiable)}")
    print(f"Records without a usable context: {len(review_aspects) - len(classifiable)}")
    print(f"Outputs written to: {output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="aspect_classification_target_only.csv")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--text-column", default="comments")
    parser.add_argument("--id-column", default="review_id")
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--window-tokens", type=int, default=18)
    main(parser.parse_args())
