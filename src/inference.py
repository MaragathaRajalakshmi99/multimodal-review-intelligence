"""Analyse ONE new review with all trained models (used by the API).

ReviewAnalyzer loads every saved model once, then analyse() takes a
review text, an optional star rating, an optional customer photo and an
optional catalog photo, and returns the same structured outputs as the
prediction table of Part 5 - plus, if requested, the LLM explanation.

Missing or broken photos never cause a crash: the review is analysed
from its text and a warning explains what was skipped.
"""

import io
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError
from transformers import AutoTokenizer

import analytics as an
import image_model as im
import text_model as tm

MAX_IMAGE_BYTES = 8 * 1024 * 1024  # 8 MB per photo


class ReviewAnalyzer:
    """Loads all models from ``model_dir`` and analyses single reviews.

    Expected files (all produced by the notebook):
        text_model/model.pt, text_model/label_config.json, tokenizer files,
        text_model/aspect_tfidf.joblib, defect_classifier.joblib,
        fusion_models.joblib
    """

    def __init__(self, model_dir, device="cpu", clip_name=None):
        model_dir = Path(model_dir)
        text_dir = model_dir / "text_model"
        self.device = device
        self.config = json.loads((text_dir / "label_config.json").read_text())
        self.tasks = self.config["tasks"]
        self.aspects = self.config["aspects"]

        self.tokenizer = AutoTokenizer.from_pretrained(text_dir)
        self.text_model = tm.MultiTaskTextModel(self.config["model_name"])
        state = torch.load(text_dir / "model.pt", map_location=device)
        self.text_model.load_state_dict(state)
        self.text_model.to(device).eval()

        self.aspect_model = joblib.load(text_dir / "aspect_tfidf.joblib")
        self.defect_model = joblib.load(model_dir / "defect_classifier.joblib")
        self.fusion_models = joblib.load(model_dir / "fusion_models.joblib")
        clip_name = clip_name or os.environ.get("CLIP_NAME", im.CLIP_NAME)
        self.clip_model, self.clip_proc = im.load_clip(device, clip_name)

    # ------------------------------------------------------------------
    # Helpers.
    # ------------------------------------------------------------------

    @staticmethod
    def read_image(data):
        """Turn uploaded bytes into an RGB image, or explain why not.

        Returns:
            tuple: (PIL.Image or None, warning text or None)
        """
        if not data:
            return None, None
        if len(data) > MAX_IMAGE_BYTES:
            return None, "Photo larger than 8 MB was skipped."
        try:
            image = Image.open(io.BytesIO(data))
            image.verify()
            image = Image.open(io.BytesIO(data)).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError):
            return None, "Photo could not be read (corrupt or not an " \
                         "image) and was skipped."
        if min(image.size) < 32:
            return None, "Photo is too small to analyse and was skipped."
        return image, None

    @torch.no_grad()
    def _text_probs(self, text):
        """Probabilities for every text task from the fine-tuned model."""
        enc = self.tokenizer([text], truncation=True, padding=True,
                             max_length=self.config.get("max_length", 256),
                             return_tensors="pt").to(self.device)
        logits = self.text_model(enc["input_ids"], enc["attention_mask"])
        return {task: torch.softmax(logits[task], -1).cpu().numpy()
                for task in self.tasks}

    @torch.no_grad()
    def _clip_image(self, image):
        inputs = self.clip_proc(images=[image], return_tensors="pt").to(
            self.device)
        feats = im._normalise(im._as_tensor(
            self.clip_model.get_image_features(**inputs)))
        return feats.cpu().numpy()[0]

    # ------------------------------------------------------------------
    # Main entry point.
    # ------------------------------------------------------------------

    def analyse(self, text, rating=None, customer_image=None,
                catalog_image=None):
        """Analyse one review.

        Args:
            text (str): Review title + body.
            rating (int | None): Star rating 1-5, if known.
            customer_image (bytes | None): Photo uploaded by the customer.
            catalog_image (bytes | None): Official product photo.

        Returns:
            dict: predictions, confidences, photo checks, flags, warnings.
        """
        text = (text or "").strip()
        if len(text.split()) < 3:
            raise ValueError("Please enter a review of at least 3 words.")
        warnings = []
        cust_img, warn = self.read_image(customer_image)
        if warn:
            warnings.append(warn)
        cat_img, warn = self.read_image(catalog_image)
        if warn:
            warnings.append(warn)

        dim = self.clip_model.config.projection_dim
        cust_vec = self._clip_image(cust_img) if cust_img else np.zeros(dim)
        cat_vec = self._clip_image(cat_img) if cat_img else np.zeros(dim)
        text_vec = im.embed_texts([text], self.clip_model, self.clip_proc,
                                  self.device)[0]
        has_cust, has_cat = cust_img is not None, cat_img is not None
        feats = pd.DataFrame({
            "customer_img_emb": [cust_vec.astype("float32")],
            "catalog_img_emb": [cat_vec.astype("float32")],
            "clip_text_emb": [text_vec.astype("float32")],
            "has_customer_img": [has_cust],
            "has_catalog_img": [has_cat],
            "text_image_sim": [float(text_vec @ cust_vec)
                               if has_cust else np.nan],
            "catalog_match_sim": [float(cust_vec @ cat_vec)
                                  if has_cust and has_cat else np.nan],
            "text_catalog_sim": [float(text_vec @ cat_vec)
                                 if has_cat else np.nan],
        })

        probs = self._text_probs(text)
        data = pd.DataFrame({
            "review_id": ["new_review"], "split": ["new"],
            "parent_asin": [None], "product_title": [None],
            "rating": [rating if rating is not None else np.nan],
            "clean_text": [text],
        })
        for task in self.tasks:
            data[f"{task}_probs"] = [probs[task][0].astype("float32")]

        row = an.build_predictions(
            data, feats, self.tasks, self.aspects, self.fusion_models,
            self.aspect_model, self.defect_model, im.image_matrix(feats),
            im.predict_proba).iloc[0]

        result = {key: (value.item() if hasattr(value, "item") else value)
                  for key, value in row.items()
                  if key not in ("review_id", "split", "parent_asin",
                                 "product_title")}
        for key, value in result.items():
            if isinstance(value, float):
                result[key] = None if np.isnan(value) else round(value, 4)
        result["aspects"] = list(row["aspects"])
        result["probabilities"] = {
            task: dict(zip(self.tasks[task],
                           np.round(probs[task][0], 3).tolist()))
            for task in self.tasks}
        result["warnings"] = warnings
        return result
