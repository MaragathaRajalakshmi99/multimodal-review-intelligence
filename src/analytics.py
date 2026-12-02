"""Final predictions, storage and aggregation (Review Intelligence).

Contains:
    * build_predictions - combine every model into ONE row per review:
      sentiment, intent, emotion, severity (multimodal late fusion),
      aspects (TF-IDF), visible defect (photo classifier), photo
      similarity scores, confidence scores and a human-review flag.
    * save_to_sqlite / load_from_sqlite - store results in a small
      database file that the dashboard and API read from.
    * aggregate_stats - product-manager numbers (what customers complain
      about, how often photos show defects, ...).
"""

import json
import sqlite3

import numpy as np
import pandas as pd

TASK_ORDER = ["sentiment", "intent", "emotion", "severity"]
CONFIDENCE_THRESHOLD = 0.6   # Below this, a human should check the review.
LOW_PHOTO_SIMILARITY = 0.15  # Below this, the photo may be unrelated.
DEFECT_THRESHOLD = 0.5       # Defect probability above this = "defect".
BOOL_COLUMNS = ["has_photo", "defect_visible", "photo_maybe_unrelated",
                "needs_human_review"]


def _stack(column):
    return np.vstack(column.values).astype("float32")


def build_predictions(data, feats, tasks, aspect_names, fusion_models,
                      aspect_model, defect_model, image_x, predict_proba):
    """Combine all models into one prediction table.

    Args:
        data (pandas.DataFrame): Labels + text outputs (cell 4.1 ``data``).
        feats (pandas.DataFrame): Image features, same row order.
        tasks (dict): Task name -> class list (text_model.TASKS).
        aspect_names (list): Aspect names in training order
            (text_model.ASPECTS).
        fusion_models (dict): From cell 4.5 (image models + late weights).
        aspect_model: TF-IDF aspect pipeline from cell 3.8.
        defect_model: Defect classifier from cell 4.4.
        image_x (numpy.ndarray): image_model.image_matrix(feats).
        predict_proba (callable): image_model.predict_proba.

    Returns:
        pandas.DataFrame: one row per review with predictions and
        confidences (confidence = probability of the chosen class).
    """
    out = pd.DataFrame({
        "review_id": data["review_id"].values,
        "split": data["split"].values,
        "parent_asin": data["parent_asin"].values,
        "product_title": data.get("product_title",
                                  pd.Series([None] * len(data))).values,
        "rating": data["rating"].values,
        "clean_text": data["clean_text"].values,
    })
    low_conf = np.zeros(len(data), dtype=bool)
    for task in TASK_ORDER:
        classes = tasks[task]
        text_p = _stack(data[f"{task}_probs"])
        entry = fusion_models[task]
        image_p = predict_proba(entry["models"]["image_only"], image_x,
                                classes)
        weight = entry["late_weight"]
        # Late fusion: text opinion and image opinion, weighted.
        probs = weight * text_p + (1 - weight) * image_p
        out[task] = np.array(classes)[probs.argmax(1)]
        out[f"{task}_conf"] = probs.max(1).round(3)
        if task != "emotion":  # Emotion is subjective; not used for flag.
            low_conf |= probs.max(1) < CONFIDENCE_THRESHOLD

    names = np.array(aspect_names)
    binary = aspect_model.predict(data["clean_text"])
    out["aspects"] = [list(names[row.astype(bool)]) for row in binary]

    has_photo = feats["has_customer_img"].values.astype(bool)
    defect_p = np.full(len(data), np.nan)
    if has_photo.any():
        photo_x = _stack(feats.loc[has_photo, "customer_img_emb"])
        defect_p[has_photo] = predict_proba(defect_model, photo_x,
                                            [False, True])[:, 1]
    out["has_photo"] = has_photo
    out["defect_prob"] = np.round(defect_p, 3)
    out["defect_visible"] = np.where(has_photo,
                                     defect_p >= DEFECT_THRESHOLD, False)
    out["text_image_sim"] = feats["text_image_sim"].round(3).values
    out["catalog_match_sim"] = feats["catalog_match_sim"].round(3).values
    out["photo_maybe_unrelated"] = has_photo & (
        feats["text_image_sim"].fillna(1).values < LOW_PHOTO_SIMILARITY)
    out["needs_human_review"] = low_conf
    return out


def save_to_sqlite(predictions, db_path, table="predictions"):
    """Save predictions in a SQLite database (one file, no server).

    Lists (aspects) are stored as JSON text, because SQL tables hold
    simple values only.
    """
    table_df = predictions.copy()
    table_df["aspects"] = table_df["aspects"].apply(json.dumps)
    with sqlite3.connect(db_path) as conn:
        table_df.to_sql(table, conn, if_exists="replace", index=False)
    return len(table_df)


def load_from_sqlite(db_path, table="predictions", where=None):
    """Read predictions back (optionally with a SQL WHERE condition)."""
    query = f"SELECT * FROM {table}" + (f" WHERE {where}" if where else "")
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql(query, conn)
    df["aspects"] = df["aspects"].apply(json.loads)
    for column in BOOL_COLUMNS:  # SQLite stores True/False as 1/0.
        if column in df:
            df[column] = df[column].astype(bool)
    return df


def aggregate_stats(predictions, top_n=8):
    """Numbers a product manager needs, ready to hand to the LLM.

    Returns:
        dict: counts and shares, plus the aspects that appear most in
        negative reviews and the share of photo reviews with defects.
    """
    p = predictions
    negative = p[p["sentiment"] == "negative"]
    neg_aspects = pd.Series([a for lst in negative["aspects"] for a in lst])
    all_aspects = pd.Series([a for lst in p["aspects"] for a in lst])
    photos = p[p["has_photo"]]

    def shares(col):
        return p[col].value_counts(normalize=True).round(3).to_dict()

    return {
        "reviews": int(len(p)),
        "average_rating": round(float(p["rating"].mean()), 2),
        "sentiment_share": shares("sentiment"),
        "intent_share": shares("intent"),
        "emotion_share": shares("emotion"),
        "severity_share": shares("severity"),
        "top_aspects_overall": all_aspects.value_counts().head(
            top_n).to_dict(),
        "top_aspects_in_negative_reviews": neg_aspects.value_counts().head(
            top_n).to_dict(),
        "photo_reviews": int(len(photos)),
        "photo_defect_share": round(float(photos["defect_visible"].mean()),
                                    3) if len(photos) else 0.0,
        "high_severity_return_requests": int(
            ((p["severity"] == "high")
             & (p["intent"] == "return_or_service")).sum()),
        "share_needing_human_review": round(
            float(p["needs_human_review"].mean()), 3),
    }
