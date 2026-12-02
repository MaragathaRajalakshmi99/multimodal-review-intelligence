"""LLM-assisted annotation for the Multimodal Product Review project.

Gemini acts as a fast "first annotator": it suggests labels for every
review, and a human then checks a sample. We measure how often the human
agrees with Gemini (inter-annotator agreement) to prove label quality.

Two kinds of labels are produced:
    * Text labels  - sentiment, aspects, intent, emotion, severity.
    * Image labels - image relevance, visible defect, defect type,
                     text-image consistency, catalog match.

All labelling runs are *resumable*: results are appended to a .jsonl
checkpoint file, so if Colab disconnects you simply run the cell again
and it continues where it stopped.
"""

import enum
import json
import time
from pathlib import Path
from typing import List

import pandas as pd
from google.genai import types
from pydantic import BaseModel, Field
from sklearn.metrics import cohen_kappa_score

# --------------------------------------------------------------------------
# Label definitions (the "annotation guidelines").
# --------------------------------------------------------------------------


class Sentiment(str, enum.Enum):
    """Overall opinion of the review."""

    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"


class Aspect(str, enum.Enum):
    """Product characteristics a customer can talk about."""

    BATTERY = "battery"
    CHARGING = "charging"
    DISPLAY = "display"
    CAMERA = "camera"
    BUILD_QUALITY = "build_quality"
    DURABILITY = "durability"
    DESIGN = "design"
    FIT = "fit"
    SOUND = "sound"
    CONNECTIVITY = "connectivity"
    EASE_OF_USE = "ease_of_use"
    PACKAGING = "packaging"
    DELIVERY = "delivery"
    PRICE_VALUE = "price_value"
    CUSTOMER_SERVICE = "customer_service"
    OTHER = "other"


class Intent(str, enum.Enum):
    """What the customer wants to achieve with the review."""

    PRAISE = "praise"
    COMPLAINT = "complaint"
    INQUIRY = "inquiry"
    REFUND_REQUEST = "refund_request"
    REPLACEMENT_REQUEST = "replacement_request"
    WARRANTY_SERVICE = "warranty_service"
    OTHER = "other"


class Emotion(str, enum.Enum):
    """Main feeling expressed in the review."""

    SATISFACTION = "satisfaction"
    EXCITEMENT = "excitement"
    NEUTRAL = "neutral"
    CONFUSION = "confusion"
    DISAPPOINTMENT = "disappointment"
    FRUSTRATION = "frustration"
    ANGER = "anger"


class Severity(str, enum.Enum):
    """How serious the reported problem is."""

    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class DefectType(str, enum.Enum):
    """Visible problem in the customer photo."""

    NONE = "none"
    SCRATCH = "scratch"
    CRACK = "crack"
    BROKEN_PART = "broken_part"
    DISCOLORATION = "discoloration"
    PEELING_BUBBLING = "peeling_bubbling"
    DEFORMATION = "deformation"
    PACKAGING_DAMAGE = "packaging_damage"
    WRONG_ITEM = "wrong_item"
    OTHER = "other"


class Consistency(str, enum.Enum):
    """Does the photo support what the text says?"""

    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    UNRELATED = "unrelated"


class CatalogMatch(str, enum.Enum):
    """Does the received product look like the catalog photo?"""

    MATCHES = "matches"
    DIFFERS = "differs"
    UNCLEAR = "unclear"


class AspectSentiment(BaseModel):
    """One aspect mentioned in a review and the opinion about it."""

    aspect: Aspect
    sentiment: Sentiment


class TextLabel(BaseModel):
    """All text labels for one review."""

    review_id: str
    sentiment: Sentiment
    aspects: List[AspectSentiment] = Field(default_factory=list)
    intent: Intent
    emotion: Emotion
    severity: Severity
    confidence: float = Field(description="0.0 to 1.0")


class ImageLabel(BaseModel):
    """All image labels for one review with a customer photo."""

    image_relevant: bool
    defect_visible: bool
    defect_type: DefectType
    text_image_consistency: Consistency
    catalog_match: CatalogMatch
    confidence: float = Field(description="0.0 to 1.0")


GUIDELINES = """\
# Annotation Guidelines

Category: Cell Phones & Accessories (cases, chargers, cables, screen
protectors, earphones, phones).

## Text labels
- **sentiment**: overall opinion. Mixed reviews -> the dominant feeling.
  Use the TEXT, not the star rating.
- **aspects**: every product characteristic clearly discussed, each with
  its own sentiment. Use [] if none. Choose from: battery, charging,
  display, camera, build_quality, durability (breaks/wears over time),
  design (looks/colour), fit (fits the phone or not), sound, connectivity
  (bluetooth/signal), ease_of_use, packaging, delivery, price_value,
  customer_service, other.
- **intent**:
  - praise = recommends / is happy.
  - complaint = reports a problem, no explicit request.
  - inquiry = asks a question.
  - refund_request = wants or got money back / returned it.
  - replacement_request = wants or got a new unit.
  - warranty_service = contacted seller/brand for repair or warranty.
  - other = none of the above.
- **emotion**: satisfaction (calm happy), excitement (very enthusiastic),
  neutral, confusion, disappointment (expected more, sad),
  frustration (annoyed by repeated trouble), anger (strong, hostile).
- **severity** of the problem described:
  - none = no problem.
  - low = cosmetic or minor annoyance, product still usable.
  - medium = feature partly fails, product hard to use.
  - high = product unusable, broken, unsafe (overheating, sharp glass,
    damaged the phone).
- **confidence**: your certainty from 0.0 to 1.0.

## Image labels (customer photo, optionally with catalog photo)
- **image_relevant**: false if the photo does not show the product
  (e.g. a random screenshot, a pet, blank image).
- **defect_visible**: true only if a defect is clearly VISIBLE.
- **defect_type**: none, scratch, crack, broken_part, discoloration,
  peeling_bubbling (screen protector bubbles/peeling), deformation
  (bent/warped/melted), packaging_damage, wrong_item, other.
- **text_image_consistency**: supports = photo shows what the text
  claims; contradicts = photo shows the opposite (text says broken,
  photo shows perfect item); unrelated = photo neither proves nor
  disproves the text.
- **catalog_match**: compare the received product with the catalog
  photo: matches / differs (colour, shape or parts differ) / unclear.
"""

TEXT_PROMPT = (
    "You are an expert annotator of e-commerce product reviews.\n"
    "Follow these guidelines exactly:\n\n{guidelines}\n\n"
    "Label EVERY review below. Return one JSON object per review, "
    "keeping its review_id.\n\nREVIEWS:\n{reviews}"
)

IMAGE_PROMPT = (
    "You are an expert annotator of e-commerce product reviews.\n"
    "Follow the IMAGE label guidelines:\n\n{guidelines}\n\n"
    "Image 1 is the CUSTOMER photo. {catalog_note}\n"
    "Review ({rating} stars): {text}"
)


# --------------------------------------------------------------------------
# Checkpoint and sampling helpers.
# --------------------------------------------------------------------------


def load_checkpoint(path):
    """Read all saved labels from a .jsonl checkpoint file.

    Returns:
        pandas.DataFrame: Saved labels (empty if the file does not exist).
    """
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_json(path, lines=True)


def _balanced_sample(df, per_star, seed=42):
    """Take up to ``per_star`` random rows for each star rating."""
    parts = [group.sample(min(len(group), per_star), random_state=seed)
             for _, group in df.groupby("rating")]
    return pd.concat(parts) if parts else df.head(0)


def _append(path, records):
    """Append label dictionaries to the checkpoint file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _call_with_retry(func, max_retries=6, wait_seconds=30):
    """Call ``func`` and retry when the API says "too many requests".

    The free Gemini tier limits requests per minute and per day. When we
    hit the per-minute limit we wait and try again. If the daily limit is
    reached, retries keep failing and the error is raised so you can
    continue tomorrow (the checkpoint keeps everything done so far).
    """
    for attempt in range(1, max_retries + 1):
        try:
            return func()
        except Exception as error:  # SDK raises several error classes.
            message = str(error)
            retryable = any(code in message for code in
                            ("429", "RESOURCE_EXHAUSTED", "500", "503",
                             "UNAVAILABLE", "timed out"))
            if not retryable or attempt == max_retries:
                raise
            wait = wait_seconds * attempt
            print(f"  API busy ({message[:60]}...). Waiting {wait}s")
            time.sleep(wait)


# --------------------------------------------------------------------------
# Text labelling.
# --------------------------------------------------------------------------


def _format_reviews(batch):
    """Turn a batch of reviews into numbered text for the prompt."""
    lines = []
    for row in batch.itertuples():
        text = row.clean_text[:1500]  # Very long reviews are cut.
        lines.append(f"review_id={row.review_id} | {text}")
    return "\n".join(lines)


def label_text_batch(client, model, batch):
    """Ask Gemini for text labels for a batch of reviews.

    Args:
        client: A ``google.genai.Client``.
        model (str): Gemini model name, e.g. "gemini-flash-latest".
        batch (pandas.DataFrame): Rows with review_id and clean_text.

    Returns:
        list[dict]: One label dictionary per review that came back.
    """
    prompt = TEXT_PROMPT.format(guidelines=GUIDELINES,
                                reviews=_format_reviews(batch))
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=list[TextLabel],
        temperature=0.0,  # Same input -> same labels (reproducible).
    )
    response = _call_with_retry(lambda: client.models.generate_content(
        model=model, contents=prompt, config=config))
    labels = response.parsed or [TextLabel(**item) for item in
                                 json.loads(response.text)]
    valid_ids = set(batch["review_id"])
    return [label.model_dump(mode="json") for label in labels
            if label.review_id in valid_ids]


def run_text_labelling(client, model, reviews, checkpoint,
                       batch_size=20, pause=4.0, max_batches=None):
    """Label all reviews in batches, skipping ones already labelled.

    Args:
        client: A ``google.genai.Client``.
        model (str): Gemini model name.
        reviews (pandas.DataFrame): Must contain review_id and clean_text.
        checkpoint (str | Path): .jsonl file where labels are saved.
        batch_size (int): Reviews sent in one request.
        pause (float): Seconds to wait between requests (rate limit).
        max_batches (int | None): Stop after this many batches (testing).

    Returns:
        pandas.DataFrame: All labels saved so far.
    """
    done = load_checkpoint(checkpoint)
    done_ids = set(done["review_id"]) if not done.empty else set()
    todo = reviews[~reviews["review_id"].isin(done_ids)]
    total = (len(todo) + batch_size - 1) // batch_size
    print(f"Already labelled: {len(done_ids):,} | to do: {len(todo):,} "
          f"({total} requests)")

    for number, start in enumerate(range(0, len(todo), batch_size), 1):
        if max_batches and number > max_batches:
            break
        batch = todo.iloc[start:start + batch_size]
        try:
            records = label_text_batch(client, model, batch)
        except Exception as error:
            print(f"Stopped at batch {number}: {error}")
            print("Run this cell again later to continue.")
            break
        _append(checkpoint, records)
        if number % 10 == 0 or number == total:
            print(f"  batch {number}/{total} done")
        time.sleep(pause)
    return load_checkpoint(checkpoint)


# --------------------------------------------------------------------------
# Image labelling.
# --------------------------------------------------------------------------


def label_image_review(client, model, row, image_dir):
    """Ask Gemini for image labels for one review with a customer photo.

    Args:
        client: A ``google.genai.Client``.
        model (str): Gemini model name.
        row: One review (namedtuple from DataFrame.itertuples()).
        image_dir (str | Path): Folder that holds customer/ and catalog/.

    Returns:
        dict: Image labels plus review_id.
    """
    image_dir = Path(image_dir)
    parts = [types.Part.from_bytes(
        data=(image_dir / row.customer_image_paths[0]).read_bytes(),
        mime_type="image/jpeg")]
    catalog_note = "No catalog photo is available: use 'unclear'."
    if isinstance(row.catalog_image_path, str):
        parts.append(types.Part.from_bytes(
            data=(image_dir / row.catalog_image_path).read_bytes(),
            mime_type="image/jpeg"))
        catalog_note = "Image 2 is the official CATALOG photo."
    prompt = IMAGE_PROMPT.format(guidelines=GUIDELINES,
                                 catalog_note=catalog_note,
                                 rating=row.rating,
                                 text=row.clean_text[:1500])
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=ImageLabel,
        temperature=0.0,
    )
    response = _call_with_retry(lambda: client.models.generate_content(
        model=model, contents=parts + [prompt], config=config))
    label = response.parsed or ImageLabel(**json.loads(response.text))
    return {"review_id": row.review_id, **label.model_dump(mode="json")}


def run_image_labelling(client, model, reviews, image_dir, checkpoint,
                        limit=800, pause=4.0):
    """Label up to ``limit`` photo reviews, balanced across star ratings.

    Each photo review needs its own request, so we label a balanced
    subset (``limit`` / 5 per star) to stay inside the free daily quota.

    Returns:
        pandas.DataFrame: All image labels saved so far.
    """
    photo = reviews[reviews["has_customer_image"]]
    per_star = limit // 5
    chosen = _balanced_sample(photo, per_star)
    done = load_checkpoint(checkpoint)
    done_ids = set(done["review_id"]) if not done.empty else set()
    todo = chosen[~chosen["review_id"].isin(done_ids)]
    print(f"Already labelled: {len(done_ids):,} | to do: {len(todo):,}")

    for number, row in enumerate(todo.itertuples(), 1):
        try:
            record = label_image_review(client, model, row, image_dir)
        except Exception as error:
            print(f"Stopped at review {number}: {error}")
            print("Run this cell again later to continue.")
            break
        _append(checkpoint, [record])
        if number % 50 == 0:
            print(f"  {number}/{len(todo)} done")
        time.sleep(pause)
    return load_checkpoint(checkpoint)


# --------------------------------------------------------------------------
# Human check and agreement.
# --------------------------------------------------------------------------

AGREEMENT_FIELDS = ["sentiment", "intent", "emotion", "severity"]


def make_review_sheet(reviews, text_labels, size=100, seed=42):
    """Create a sheet for a human to check Gemini's labels.

    The ``human_*`` columns start as a copy of Gemini's answer, so the
    reviewer only edits the cells they disagree with.

    Returns:
        pandas.DataFrame: review text, Gemini labels and human columns.
    """
    merged = reviews[["review_id", "rating", "clean_text"]].merge(
        text_labels, on="review_id")
    sample = _balanced_sample(merged, size // 5, seed)
    sheet = sample[["review_id", "rating", "clean_text"]
                   + AGREEMENT_FIELDS].copy()
    for field in AGREEMENT_FIELDS:
        sheet[f"human_{field}"] = sheet[field]
    return sheet.reset_index(drop=True)


def agreement_report(sheet):
    """Compare Gemini labels with human labels.

    Uses two numbers per field:
        * accuracy - share of rows where both agree.
        * Cohen's kappa - agreement corrected for lucky guesses
          (above 0.6 = substantial, above 0.8 = almost perfect).

    Returns:
        pandas.DataFrame: One row per label field.
    """
    rows = []
    for field in AGREEMENT_FIELDS:
        llm = sheet[field].astype(str).str.strip().str.lower()
        human = sheet[f"human_{field}"].astype(str).str.strip().str.lower()
        rows.append({
            "label": field,
            "accuracy": round((llm == human).mean(), 3),
            "cohen_kappa": round(cohen_kappa_score(llm, human), 3),
            "rows_changed_by_human": int((llm != human).sum()),
        })
    return pd.DataFrame(rows)
