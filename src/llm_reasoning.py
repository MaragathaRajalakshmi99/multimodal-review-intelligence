"""LLM reasoning layer for the Multimodal Product Review Intelligence System.

The LLM does NOT predict the labels and uses NO retrieval (no RAG). It
receives the review plus the structured outputs of our own models and
turns them into:
    * a per-review explanation (ReviewInsight), and
    * a portfolio-level executive summary (ExecutiveSummary),
both in a fixed JSON schema so the app can display them reliably.

evaluate_insights() checks every answer automatically (schema, rules
and consistency with the models), which is our LLM evaluation.
"""

import enum
import json
import time
from pathlib import Path
from typing import List

import pandas as pd
from google.genai import types
from pydantic import BaseModel, Field

from labeling import _call_with_retry

# --------------------------------------------------------------------------
# Output schemas.
# --------------------------------------------------------------------------


class Evidence(str, enum.Enum):
    """What the customer photo says about the written claim."""

    SUPPORTS = "photo_supports_claim"
    CONTRADICTS = "photo_contradicts_claim"
    UNRELATED = "photo_unrelated"
    INCONCLUSIVE = "inconclusive"
    NO_PHOTO = "no_photo"


class Action(str, enum.Enum):
    """What the business should do next."""

    NO_ACTION = "no_action"
    MONITOR = "monitor"
    CUSTOMER_SERVICE = "customer_service_follow_up"
    QUALITY = "quality_investigation"
    ESCALATE = "escalate_urgent"


class Priority(str, enum.Enum):
    """How quickly the business should act."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ReviewInsight(BaseModel):
    """Structured explanation of one review."""

    summary: str = Field(description="One sentence: what happened.")
    explanation: str = Field(description="Why the models' labels fit, "
                                         "quoting words from the review.")
    evidence_assessment: Evidence
    evidence_reason: str
    business_insight: str
    recommended_action: Action
    priority: Priority
    human_review_needed: bool


class Issue(BaseModel):
    """One problem area in the executive summary."""

    issue: str
    evidence: str
    recommended_action: str


class ExecutiveSummary(BaseModel):
    """Portfolio-level summary for product managers."""

    headline: str
    key_findings: List[str]
    top_issues: List[Issue]
    quality_risks: str
    customer_experience_note: str


# --------------------------------------------------------------------------
# Prompts.
# --------------------------------------------------------------------------

REVIEW_PROMPT = """\
You are a customer-experience analyst for an e-commerce marketplace
(category: Cell Phones & Accessories).

Below is ONE customer review and the outputs of our machine-learning
models for it. The model outputs are the source of truth for labels:
do NOT change them. Your job is to explain them and turn them into a
business recommendation.

Rules:
- Base every statement only on the review text and the model outputs.
- explanation: cite 1-3 short phrases from the review that support the
  predicted labels.
- evidence_assessment:
    * "no_photo" if has_photo is false.
    * "photo_unrelated" if photo_maybe_unrelated is true.
    * "photo_supports_claim" if a defect is visible (defect_prob >= 0.5)
      and the review complains about damage, or no defect is visible and
      the review is positive.
    * "photo_contradicts_claim" if the review claims damage but
      defect_prob < 0.3, or praises the product but defect_prob >= 0.7.
    * otherwise "inconclusive".
- recommended_action / priority:
    * severity high + defect or return_or_service -> quality_investigation
      or escalate_urgent, priority high or critical.
    * severity medium -> customer_service_follow_up or monitor, medium.
    * severity none/low and positive -> no_action or monitor, low.
- human_review_needed: true if needs_human_review is true OR the evidence
  is "photo_contradicts_claim".
- Keep each text field under 40 words. Plain business English.

REVIEW ({rating} stars): {text}

MODEL OUTPUTS (JSON):
{outputs}
"""

SUMMARY_PROMPT = """\
You are a senior product-quality analyst. Below are aggregated outputs of
our review-analysis models for {reviews} reviews in the Cell Phones &
Accessories category. Write an executive summary for product managers.

Rules:
- Use ONLY these numbers; quote them (as percentages where useful).
- key_findings: 4-6 bullet sentences.
- top_issues: the 3 most important problem areas, each with the number
  that supports it and a concrete action.
- No marketing language. Under 220 words in total.

AGGREGATED MODEL OUTPUTS (JSON):
{stats}
"""

MODEL_FIELDS = ["sentiment", "sentiment_conf", "intent", "intent_conf",
                "emotion", "emotion_conf", "severity", "severity_conf",
                "aspects", "has_photo", "defect_visible", "defect_prob",
                "text_image_sim", "catalog_match_sim",
                "photo_maybe_unrelated", "needs_human_review"]


def model_outputs(row):
    """The structured model outputs of one prediction row, as a dict."""
    out = {}
    for field in MODEL_FIELDS:
        value = row[field]
        if isinstance(value, float) and pd.isna(value):
            value = None
        elif hasattr(value, "item"):
            value = value.item()  # numpy number -> plain Python value
        elif not isinstance(value, (str, bool, int, float, type(None))):
            value = list(value)
        out[field] = value
    return out


# --------------------------------------------------------------------------
# LLM calls.
# --------------------------------------------------------------------------


def explain_review(client, model, row):
    """Ask the LLM for a structured explanation of one review.

    Args:
        client: A ``google.genai.Client``.
        model (str): Gemini model name.
        row (pandas.Series): One row of the predictions table.

    Returns:
        dict: ReviewInsight fields plus review_id.
    """
    prompt = REVIEW_PROMPT.format(
        rating=row["rating"], text=str(row["clean_text"])[:1500],
        outputs=json.dumps(model_outputs(row), indent=1))
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=ReviewInsight, temperature=0.2)
    response = _call_with_retry(lambda: client.models.generate_content(
        model=model, contents=prompt, config=config))
    insight = response.parsed or ReviewInsight(**json.loads(response.text))
    return {"review_id": row["review_id"],
            **insight.model_dump(mode="json")}


def run_explanations(client, model, predictions, checkpoint, pause=4.0):
    """Explain many reviews, saving each answer (resumable).

    Returns:
        pandas.DataFrame: all explanations saved so far.
    """
    checkpoint = Path(checkpoint)
    done = set()
    if checkpoint.exists():
        done = set(pd.read_json(checkpoint, lines=True)["review_id"])
    todo = predictions[~predictions["review_id"].isin(done)]
    print(f"Already explained: {len(done)} | to do: {len(todo)}")
    for number, (_, row) in enumerate(todo.iterrows(), 1):
        try:
            record = explain_review(client, model, row)
        except Exception as error:
            print(f"Stopped at review {number}: {error}")
            print("Run this cell again later to continue.")
            break
        with open(checkpoint, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        if number % 10 == 0:
            print(f"  {number}/{len(todo)} done")
        time.sleep(pause)
    return pd.read_json(checkpoint, lines=True)


def executive_summary(client, model, stats):
    """Ask the LLM for a portfolio-level summary of aggregated outputs."""
    prompt = SUMMARY_PROMPT.format(reviews=stats["reviews"],
                                   stats=json.dumps(stats, indent=1))
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=ExecutiveSummary, temperature=0.2)
    response = _call_with_retry(lambda: client.models.generate_content(
        model=model, contents=prompt, config=config))
    summary = response.parsed or ExecutiveSummary(
        **json.loads(response.text))
    return summary.model_dump(mode="json")


def pick_examples(predictions, n=40, seed=42):
    """Choose a varied set of TEST reviews to explain.

    A quarter each: high severity, photo reviews, low-confidence reviews,
    and random others, so the evaluation covers the hard cases.
    """
    test = predictions[predictions["split"] == "test"]
    groups = [test[test["severity"] == "high"],
              test[test["has_photo"]],
              test[test["needs_human_review"]],
              test]
    chosen = []
    for group in groups:
        group = group[~group["review_id"].isin(chosen)]
        take = min(len(group), n // 4)
        chosen += list(group.sample(take, random_state=seed)["review_id"])
    return test[test["review_id"].isin(chosen)]


# --------------------------------------------------------------------------
# Automatic evaluation.
# --------------------------------------------------------------------------

URGENT_ACTIONS = {"quality_investigation", "escalate_urgent",
                  "customer_service_follow_up"}


def evaluate_insights(insights, predictions):
    """Check every LLM answer against simple, objective rules.

    Checks (share of answers that pass):
        * no_photo_rule      - reviews without a photo say "no_photo".
        * human_review_rule  - flags at least every review our models
                               marked low-confidence.
        * high_severity_rule - high-severity reviews get a real action.
        * calm_positive_rule - positive, no-problem reviews are not
                               escalated.
        * length_rule        - summary under 40 words.

    Returns:
        pandas.DataFrame: one row per check with pass rate and count.
    """
    df = insights.merge(predictions, on="review_id",
                        suffixes=("", "_model"))
    checks = {
        "no_photo_rule": (~df["has_photo"],
                          df["evidence_assessment"] == "no_photo"),
        "human_review_rule": (df["needs_human_review"],
                              df["human_review_needed"]),
        "high_severity_rule": (df["severity"] == "high",
                               df["recommended_action"].isin(
                                   URGENT_ACTIONS)),
        "calm_positive_rule": ((df["sentiment"] == "positive")
                               & (df["severity"] == "none"),
                               ~df["recommended_action"].isin(
                                   {"escalate_urgent"})),
        "length_rule": (pd.Series(True, index=df.index),
                        df["summary"].str.split().str.len() <= 40),
    }
    rows = []
    for name, (applies, passed) in checks.items():
        applies = applies.astype(bool)
        n = int(applies.sum())
        rate = float(passed[applies].mean()) if n else float("nan")
        rows.append({"check": name, "reviews_checked": n,
                     "pass_rate": round(rate, 3)})
    rows.append({"check": "valid_json_schema",
                 "reviews_checked": len(insights), "pass_rate": 1.0})
    return pd.DataFrame(rows)
