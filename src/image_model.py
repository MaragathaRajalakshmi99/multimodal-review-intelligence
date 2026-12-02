"""Image features and multimodal fusion for the Review Intelligence System.

Contains:
    * load_clip / embed_images / embed_texts - turn photos and review text
      into CLIP vectors that live in the SAME space, so they can be
      compared directly.
    * build_image_features - customer photo, catalog photo and three
      similarity scores per review (missing photos handled safely).
    * zero_shot_defects - spot defects with no training, by comparing a
      photo with sentences like "a photo of a cracked phone case".
    * fusion helpers - text-only, image-only, late fusion and early
      fusion classifiers on top of the saved text and image vectors.
    * defect_classifier_cv - visible-defect classifier with k-fold
      cross-validation (only ~300 labelled photos).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from transformers import CLIPModel, CLIPProcessor

CLIP_NAME = "openai/clip-vit-base-patch32"

# Sentences CLIP compares a customer photo against (zero-shot defects).
DEFECT_PROMPTS = {
    "none": "a photo of a phone accessory in perfect condition",
    "scratch": "a photo of a scratched phone accessory",
    "crack": "a photo of a cracked phone case or cracked screen protector",
    "broken_part": "a photo of a broken phone accessory with a missing part",
    "discoloration": "a photo of a discolored or yellowed phone case",
    "peeling_bubbling": "a photo of a screen protector with bubbles or "
                        "peeling edges",
    "deformation": "a photo of a bent, warped or melted phone accessory",
    "packaging_damage": "a photo of a damaged product box or packaging",
    "wrong_item": "a photo of a product that does not match what was "
                  "ordered",
}


# --------------------------------------------------------------------------
# CLIP embeddings.
# --------------------------------------------------------------------------


def load_clip(device, name=CLIP_NAME):
    """Load the CLIP model and its processor (resizes images, tokenises)."""
    model = CLIPModel.from_pretrained(name).to(device).eval()
    processor = CLIPProcessor.from_pretrained(name)
    return model, processor


def _as_tensor(output):
    """CLIP returns a tensor in some library versions, an object in others."""
    if isinstance(output, torch.Tensor):
        return output
    return output.pooler_output


def _normalise(vectors):
    """Scale every vector to length 1, so a dot product = cosine."""
    return vectors / vectors.norm(dim=-1, keepdim=True).clamp(min=1e-8)


@torch.no_grad()
def embed_images(paths, model, processor, device, image_dir, batch_size=64):
    """Turn image files into CLIP vectors.

    Missing or unreadable images get a row of zeros and ``ok=False``, so
    one broken file never stops the whole run.

    Args:
        paths (list[str | None]): Image paths relative to ``image_dir``.
        image_dir (str | Path): Folder that holds customer/ and catalog/.

    Returns:
        tuple: (numpy array of shape (n, dim), numpy bool array ``ok``).
    """
    image_dir = Path(image_dir)
    dim = model.config.projection_dim
    vectors = np.zeros((len(paths), dim), dtype="float32")
    ok = np.zeros(len(paths), dtype=bool)
    for start in range(0, len(paths), batch_size):
        images, slots = [], []
        for i in range(start, min(start + batch_size, len(paths))):
            path = paths[i]
            if not isinstance(path, str) or not path:
                continue
            try:
                images.append(Image.open(image_dir / path).convert("RGB"))
                slots.append(i)
            except (OSError, ValueError):
                continue  # Unreadable image: keep zeros, ok stays False.
        if not images:
            continue
        inputs = processor(images=images, return_tensors="pt").to(device)
        feats = _normalise(_as_tensor(model.get_image_features(**inputs)))
        vectors[slots] = feats.cpu().numpy()
        ok[slots] = True
    return vectors, ok


@torch.no_grad()
def embed_texts(texts, model, processor, device, batch_size=128):
    """Turn texts into CLIP vectors (CLIP reads at most 77 tokens)."""
    out = []
    for start in range(0, len(texts), batch_size):
        batch = [str(t) for t in texts[start:start + batch_size]]
        inputs = processor(text=batch, return_tensors="pt", padding=True,
                           truncation=True, max_length=77).to(device)
        out.append(_normalise(
            _as_tensor(model.get_text_features(**inputs))).cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 0))


def _first_path(paths):
    """First customer image path of a review, or None."""
    if paths is None:
        return None
    paths = list(paths)
    return paths[0] if paths else None


def build_image_features(df, model, processor, device, image_dir):
    """Compute all image vectors and similarity scores for every review.

    Similarity scores (cosine, about -1 to 1; higher = more alike):
        * text_image_sim     - review text vs customer photo
                               (does the photo match what they wrote?)
        * catalog_match_sim  - customer photo vs catalog photo
                               (does the product look as advertised?)
        * text_catalog_sim   - review text vs catalog photo

    Returns:
        pandas.DataFrame: review_id, the three vectors, the scores and
        has_customer_img / has_catalog_img flags.
    """
    customer_paths = df["customer_image_paths"].apply(_first_path).tolist()
    catalog_paths = df["catalog_image_path"].tolist()
    print("Embedding customer photos...")
    cust, cust_ok = embed_images(customer_paths, model, processor, device,
                                 image_dir)
    print("Embedding catalog photos...")
    cat, cat_ok = embed_images(catalog_paths, model, processor, device,
                               image_dir)
    print("Embedding review texts...")
    txt = embed_texts(df["clean_text"].tolist(), model, processor, device)

    def rowwise(a, b, valid):
        sim = (a * b).sum(1)
        return np.where(valid, sim, np.nan)

    out = pd.DataFrame({"review_id": df["review_id"].values})
    out["customer_img_emb"] = list(cust)
    out["catalog_img_emb"] = list(cat)
    out["clip_text_emb"] = list(txt.astype("float32"))
    out["has_customer_img"] = cust_ok
    out["has_catalog_img"] = cat_ok
    out["text_image_sim"] = rowwise(txt, cust, cust_ok)
    out["catalog_match_sim"] = rowwise(cust, cat, cust_ok & cat_ok)
    out["text_catalog_sim"] = rowwise(txt, cat, cat_ok)
    return out


# --------------------------------------------------------------------------
# Zero-shot defect detection.
# --------------------------------------------------------------------------


def zero_shot_defects(image_vectors, model, processor, device,
                      prompts=DEFECT_PROMPTS, temperature=100.0):
    """Score each photo against every defect sentence, with no training.

    Returns:
        pandas.DataFrame: one probability column per defect type.
    """
    names = list(prompts)
    text = embed_texts(list(prompts.values()), model, processor, device)
    logits = temperature * image_vectors @ text.T
    logits = logits - logits.max(1, keepdims=True)
    probs = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    return pd.DataFrame(probs, columns=names)


# --------------------------------------------------------------------------
# Feature matrices and fusion.
# --------------------------------------------------------------------------


def _stack(column):
    return np.vstack(column.values).astype("float32")


def image_matrix(feats):
    """Image branch: customer photo, catalog photo, scores and flags.

    Missing values (no photo) become 0 and the flags tell the model the
    photo was missing, so text-only reviews are still handled.
    """
    scores = feats[["text_image_sim", "catalog_match_sim",
                    "text_catalog_sim"]].fillna(0).to_numpy("float32")
    flags = feats[["has_customer_img", "has_catalog_img"]].to_numpy(
        "float32")
    return np.hstack([_stack(feats["customer_img_emb"]),
                      _stack(feats["catalog_img_emb"]), scores, flags])


def text_matrix(feats):
    """Frozen text branch: the CLIP vector of the review text.

    CLIP was never trained on our labels, so (unlike the fine-tuned
    DistilRoBERTa vector) it is a fair partner for early fusion.
    """
    return _stack(feats["clip_text_emb"])


def fit_classifier(x_train, y_train, c=1.0):
    """Standardise features, then logistic regression (balanced classes).

    Returns:
        tuple: (scaler, classifier) - use with predict_proba below.
    """
    scaler = StandardScaler().fit(x_train)
    clf = LogisticRegression(max_iter=3000, C=c, class_weight="balanced")
    clf.fit(scaler.transform(x_train), y_train)
    return scaler, clf


def predict_proba(model, x, classes):
    """Class probabilities in the order of ``classes`` (0 if unseen)."""
    scaler, clf = model
    raw = clf.predict_proba(scaler.transform(x))
    probs = np.zeros((len(x), len(classes)), dtype="float32")
    for j, label in enumerate(clf.classes_):
        probs[:, classes.index(label)] = raw[:, j]
    return probs


def best_late_weight(p_text, p_image, y_true, classes):
    """Choose how much to trust text vs image (late fusion) on validation.

    Tries weights 0.0 .. 1.0 for the text branch and keeps the one with
    the best macro-F1. 1.0 means "ignore the image".
    """
    best_w, best_f1 = 1.0, -1.0
    for w in np.linspace(0, 1, 11):
        pred = np.array(classes)[(w * p_text + (1 - w) * p_image).argmax(1)]
        score = f1_score(y_true, pred, average="macro", zero_division=0)
        if score > best_f1:
            best_w, best_f1 = float(w), score
    return best_w


def score(y_true, probs, classes, model_name, task, subset):
    """Accuracy and macro-F1 for one model on one subset of reviews."""
    pred = np.array(classes)[probs.argmax(1)]
    return {"task": task, "model": model_name, "subset": subset,
            "n": len(y_true),
            "accuracy": accuracy_score(y_true, pred),
            "macro_f1": f1_score(y_true, pred, average="macro",
                                 zero_division=0)}


def compare_fusion(text_probs, clip_text_x, image_x, labels, split,
                   has_photo, task, classes, c=0.1):
    """Compare text-only, image-only, late fusion and early fusion.

    Two fair pairs are compared:

    * LATE FUSION (two experts voting):
        - text_finetuned : probabilities from the fine-tuned DistilRoBERTa
                           model of Part 3 (our best text model).
        - image_only     : logistic regression on the image features.
        - late_fusion    : weighted average of the two; the weight is
                           chosen on the validation set.
    * EARLY FUSION (one expert reading and looking at the same time):
        - text_frozen    : logistic regression on the CLIP text vector.
        - early_fusion   : ONE logistic regression on CLIP text + image
                           features joined together.

    Early fusion uses the frozen CLIP text vector because the
    DistilRoBERTa vector was trained on the training reviews: a
    classifier trained on it would trust it completely and ignore the
    photo, which would make the comparison unfair.

    Results are reported on all test reviews and on test reviews that
    have a customer photo (where images can actually help).

    Returns:
        tuple: (results DataFrame, dict of fitted models, late weight).
    """
    train, val, test = (split == "train"), (split == "val"), (split == "test")
    joint_x = np.hstack([clip_text_x, image_x])
    models = {
        "image_only": fit_classifier(image_x[train], labels[train], c),
        "text_frozen": fit_classifier(clip_text_x[train], labels[train], c),
        "early_fusion": fit_classifier(joint_x[train], labels[train], c),
    }
    inputs = {"image_only": image_x, "text_frozen": clip_text_x,
              "early_fusion": joint_x}
    probs = {"text_finetuned": np.asarray(text_probs, dtype="float32")}
    probs.update({name: predict_proba(m, inputs[name], classes)
                  for name, m in models.items()})
    weight = best_late_weight(probs["text_finetuned"][val],
                              probs["image_only"][val], labels[val], classes)
    probs["late_fusion"] = (weight * probs["text_finetuned"]
                            + (1 - weight) * probs["image_only"])

    rows = []
    for name, p in probs.items():
        rows.append(score(labels[test], p[test], classes, name, task,
                          "all test reviews"))
        mask = test & has_photo
        rows.append(score(labels[mask], p[mask], classes, name, task,
                          "test reviews with photo"))
    return pd.DataFrame(rows), models, weight


def defect_classifier_cv(x, y, folds=5, c=0.1, seed=42):
    """Train a "is there a visible defect?" classifier on photo vectors.

    Only ~300 photos have defect labels, which is too few for a fixed
    test split, so we use k-fold cross-validation: the data is cut into
    5 parts, and each part takes a turn as the test set. Every photo is
    scored exactly once by a model that never saw it.

    Args:
        x (numpy.ndarray): Customer-photo vectors of labelled reviews.
        y (numpy.ndarray): True/False defect labels.

    Returns:
        tuple: (results dict, final model fitted on all labelled photos,
        out-of-fold probabilities of "defect").
    """
    y = np.asarray(y).astype(bool)
    oof = np.zeros(len(y), dtype="float32")
    splitter = StratifiedKFold(n_splits=folds, shuffle=True,
                               random_state=seed)
    for train_idx, test_idx in splitter.split(x, y):
        model = fit_classifier(x[train_idx], y[train_idx], c)
        oof[test_idx] = predict_proba(model, x[test_idx], [False, True])[:, 1]
    pred = oof >= 0.5
    results = {"photos": len(y), "defect_share": round(float(y.mean()), 3),
               "accuracy": round(accuracy_score(y, pred), 3),
               "f1_defect": round(f1_score(y, pred, zero_division=0), 3),
               "macro_f1": round(f1_score(y, pred, average="macro",
                                          zero_division=0), 3)}
    return results, fit_classifier(x, y, c), oof
