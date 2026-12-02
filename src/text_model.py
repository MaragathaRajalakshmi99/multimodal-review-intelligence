"""Text models for the Multimodal Product Review Intelligence System.

Contains:
    * Label spaces and target encoding for every text task.
    * make_splits          - fixed train / validation / test split.
    * tfidf_baseline       - a simple classical baseline (TF-IDF + logistic
                             regression) to compare against.
    * MultiTaskTextModel   - one Transformer encoder shared by several
                             prediction heads (multi-task learning).
    * train_model / predict / evaluate_predictions.
"""

import copy

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from torch import nn
from torch.utils.data import Dataset
from transformers import AutoModel

# --------------------------------------------------------------------------
# Label spaces.
# --------------------------------------------------------------------------

# Rare intents are grouped: refund, replacement and warranty requests all
# mean "the customer wants the company to act" (business use case 4).
INTENT_GROUPS = {
    "praise": "praise",
    "complaint": "complaint",
    "refund_request": "return_or_service",
    "replacement_request": "return_or_service",
    "warranty_service": "return_or_service",
    "inquiry": "other",
    "other": "other",
}

TASKS = {
    "sentiment": ["negative", "neutral", "positive"],
    "intent": ["praise", "complaint", "return_or_service", "other"],
    "emotion": ["satisfaction", "excitement", "neutral", "confusion",
                "disappointment", "frustration", "anger"],
    "severity": ["none", "low", "medium", "high"],
}

ASPECTS = ["battery", "charging", "display", "camera", "build_quality",
           "durability", "design", "fit", "sound", "connectivity",
           "ease_of_use", "packaging", "delivery", "price_value",
           "customer_service", "other"]

IGNORE_INDEX = -100  # PyTorch skips targets with this value in the loss.


def prepare_labels(df):
    """Add the grouped intent column and a clean Python list of aspects.

    Args:
        df (pandas.DataFrame): Output of notebook 02 (reviews_labeled).

    Returns:
        pandas.DataFrame: Copy with ``intent_group`` and ``aspect_list``.
    """
    df = df.copy()
    df["intent_group"] = df["intent"].map(INTENT_GROUPS).fillna("other")
    df["aspect_list"] = df["aspect_list"].apply(
        lambda v: [a for a in list(v) if a in ASPECTS]
        if v is not None else [])
    return df


def task_column(task):
    """Return the DataFrame column that holds the labels for ``task``."""
    return "intent_group" if task == "intent" else task


def make_splits(df, seed=42, val_size=0.15, test_size=0.15):
    """Split reviews into train / val / test, stratified by star rating.

    The SAME split is used by every later notebook, so text-only and
    multimodal models are always compared on identical test reviews.

    Returns:
        pandas.Series: "train", "val" or "test" for each review_id.
    """
    train_ids, rest = train_test_split(
        df, test_size=val_size + test_size, stratify=df["rating"],
        random_state=seed)
    val_ids, test_ids = train_test_split(
        rest, test_size=test_size / (val_size + test_size),
        stratify=rest["rating"], random_state=seed)
    split = pd.Series("train", index=df["review_id"].values)
    split[val_ids["review_id"].values] = "val"
    split[test_ids["review_id"].values] = "test"
    return split


def encode_targets(df):
    """Convert text labels to numbers the model can learn from.

    Returns:
        dict: task name -> int array (single-label tasks) and
        "aspects" -> float multi-hot array of shape (n, len(ASPECTS)).
    """
    targets = {}
    for task, classes in TASKS.items():
        index = {name: i for i, name in enumerate(classes)}
        targets[task] = (df[task_column(task)].map(index)
                         .fillna(IGNORE_INDEX).astype(int).to_numpy())
    binarizer = MultiLabelBinarizer(classes=ASPECTS)
    targets["aspects"] = binarizer.fit_transform(
        df["aspect_list"]).astype("float32")
    return targets


def class_weights(targets, device="cpu"):
    """Give rare classes a bigger weight so the model does not ignore them.

    Uses the "balanced" formula n_samples / (n_classes * count), capped at
    10 so a class with only a handful of examples cannot dominate.
    """
    weights = {}
    for task, classes in TASKS.items():
        y = targets[task][targets[task] != IGNORE_INDEX]
        counts = np.bincount(y, minlength=len(classes)).astype(float)
        w = len(y) / (len(classes) * np.maximum(counts, 1))
        weights[task] = torch.tensor(np.minimum(w, 10.0),
                                     dtype=torch.float32, device=device)
    # Aspects: each aspect appears in only a few reviews, so "yes" answers
    # are rare. pos_weight = (#no / #yes) makes a missed "yes" cost more.
    y = targets["aspects"]
    positives = y.sum(axis=0)
    negatives = len(y) - positives
    pos_weight = np.minimum(negatives / np.maximum(positives, 1), 10.0)
    weights["aspects"] = torch.tensor(pos_weight, dtype=torch.float32,
                                      device=device)
    return weights


# --------------------------------------------------------------------------
# Classical baseline.
# --------------------------------------------------------------------------


def tfidf_baseline(train_df, test_df):
    """Train TF-IDF + logistic regression for every task.

    This is the "simple model" every project should compare against: if
    the Transformer cannot beat it, the Transformer is not worth its cost.

    Returns:
        pandas.DataFrame: accuracy and macro-F1 per task on test_df.
    """
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                 max_features=30000, sublinear_tf=True)
    x_train = vectorizer.fit_transform(train_df["clean_text"])
    x_test = vectorizer.transform(test_df["clean_text"])
    rows = []
    for task in TASKS:
        col = task_column(task)
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        clf.fit(x_train, train_df[col])
        pred = clf.predict(x_test)
        rows.append({"task": task, "model": "tfidf_logreg",
                     "accuracy": accuracy_score(test_df[col], pred),
                     "macro_f1": f1_score(test_df[col], pred,
                                          average="macro")})
    binarizer = MultiLabelBinarizer(classes=ASPECTS)
    y_train = binarizer.fit_transform(train_df["aspect_list"])
    y_test = binarizer.transform(test_df["aspect_list"])
    clf = OneVsRestClassifier(LogisticRegression(max_iter=2000,
                                                 class_weight="balanced"))
    clf.fit(x_train, y_train)
    pred = clf.predict(x_test)
    rows.append({"task": "aspects", "model": "tfidf_logreg",
                 "accuracy": f1_score(y_test, pred, average="micro",
                                      zero_division=0),
                 "macro_f1": f1_score(y_test, pred, average="macro",
                                      zero_division=0)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Transformer model.
# --------------------------------------------------------------------------


class ReviewTextDataset(Dataset):
    """Feeds (tokenised review, targets) pairs to the model."""

    def __init__(self, texts, targets, tokenizer, max_length=256):
        self.encodings = tokenizer(list(texts), truncation=True,
                                   max_length=max_length,
                                   padding="max_length",
                                   return_tensors="pt")
        self.targets = targets

    def __len__(self):
        return self.encodings["input_ids"].shape[0]

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.encodings.items()}
        for task in TASKS:
            item[task] = torch.tensor(self.targets[task][i])
        item["aspects"] = torch.tensor(self.targets["aspects"][i])
        return item


def mean_pool(hidden, mask):
    """Average the token vectors, ignoring padding tokens."""
    mask = mask.unsqueeze(-1).float()
    return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-6)


class MultiTaskTextModel(nn.Module):
    """One shared Transformer encoder with one small head per task.

    Analogy: one employee reads the review once (the encoder) and fills in
    five boxes on a form (the heads) instead of five employees each
    reading it separately. Tasks help each other: knowing a review is
    angry helps decide it is negative.
    """

    def __init__(self, model_name, dropout=0.2):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleDict({
            task: nn.Linear(hidden, len(classes))
            for task, classes in TASKS.items()})
        self.heads["aspects"] = nn.Linear(hidden, len(ASPECTS))

    def forward(self, input_ids, attention_mask):
        """Return a dict of logits per task plus the review embedding."""
        out = self.encoder(input_ids=input_ids,
                           attention_mask=attention_mask)
        embedding = mean_pool(out.last_hidden_state, attention_mask)
        x = self.dropout(embedding)
        logits = {task: head(x) for task, head in self.heads.items()}
        logits["embedding"] = embedding
        return logits


def multitask_loss(logits, batch, weights, task_weights=None):
    """Sum of the losses of all tasks (weighted).

    Single-label tasks use cross-entropy with class weights; aspects use
    binary cross-entropy because a review can mention several aspects.
    """
    task_weights = task_weights or {}
    total = 0.0
    for task in TASKS:
        loss_fn = nn.CrossEntropyLoss(weight=weights[task],
                                      ignore_index=IGNORE_INDEX)
        total = total + task_weights.get(task, 1.0) * loss_fn(
            logits[task], batch[task])
    aspect_loss = nn.BCEWithLogitsLoss(pos_weight=weights.get("aspects"))(
        logits["aspects"], batch["aspects"])
    return total + task_weights.get("aspects", 1.0) * aspect_loss


def _to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def predict(model, loader, device):
    """Run the model on a DataLoader.

    Returns:
        dict: task -> probability array, plus "embedding" -> (n, hidden).
    """
    model.eval()
    collected = {}
    for batch in loader:
        batch = _to_device(batch, device)
        logits = model(batch["input_ids"], batch["attention_mask"])
        for task in TASKS:
            probs = torch.softmax(logits[task], dim=-1)
            collected.setdefault(task, []).append(probs.cpu())
        collected.setdefault("aspects", []).append(
            torch.sigmoid(logits["aspects"]).cpu())
        collected.setdefault("embedding", []).append(
            logits["embedding"].cpu())
    return {k: torch.cat(v).numpy() for k, v in collected.items()}


def evaluate_predictions(probs, targets, model_name, threshold=0.5):
    """Accuracy and macro-F1 for each task.

    For aspects, "accuracy" holds micro-F1 (the usual multi-label score).
    ``threshold`` can be one number or one value per aspect (from
    tune_aspect_thresholds).
    """
    rows = []
    for task in TASKS:
        y = targets[task]
        keep = y != IGNORE_INDEX
        pred = probs[task].argmax(1)
        rows.append({"task": task, "model": model_name,
                     "accuracy": accuracy_score(y[keep], pred[keep]),
                     # Only classes that appear in the truth or the
                     # predictions are scored (same as the baseline).
                     "macro_f1": f1_score(
                         y[keep], pred[keep], average="macro",
                         labels=np.union1d(y[keep], pred[keep]),
                         zero_division=0)})
    y = targets["aspects"]
    pred = (probs["aspects"] >= threshold).astype(int)
    rows.append({"task": "aspects", "model": model_name,
                 "accuracy": f1_score(y, pred, average="micro",
                                      zero_division=0),
                 "macro_f1": f1_score(y, pred, average="macro",
                                      zero_division=0)})
    return pd.DataFrame(rows)


def tune_aspect_thresholds(probs, targets, grid=None):
    """Find the best yes/no cut-off for each aspect on the validation set.

    A single cut-off of 0.5 is too strict for rare aspects: the model may
    give "battery" a probability of 0.3 when the review clearly talks
    about the battery. For each aspect we try cut-offs from 0.05 to 0.90
    and keep the one with the highest F1 on validation reviews.

    Returns:
        numpy.ndarray: One threshold per aspect (same order as ASPECTS).
    """
    grid = np.arange(0.05, 0.91, 0.05) if grid is None else grid
    thresholds = []
    for j in range(len(ASPECTS)):
        y = targets["aspects"][:, j]
        if y.sum() == 0:
            thresholds.append(0.5)  # Aspect never appears: keep default.
            continue
        scores = [f1_score(y, probs["aspects"][:, j] >= t, zero_division=0)
                  for t in grid]
        thresholds.append(float(grid[int(np.argmax(scores))]))
    return np.array(thresholds)


def train_model(model, train_loader, val_loader, val_targets, device,
                epochs=4, lr=3e-5, weights=None, task_weights=None):
    """Fine-tune the model and keep the epoch with the best val score.

    The "val score" is the mean macro-F1 over all tasks. Keeping the best
    epoch protects against over-fitting (memorising the training data).

    Returns:
        tuple: (best model, history DataFrame).
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=0.01)
    steps = epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=steps, pct_start=0.1)
    best_score, best_state, history = -1.0, None, []

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for batch in train_loader:
            batch = _to_device(batch, device)
            logits = model(batch["input_ids"], batch["attention_mask"])
            loss = multitask_loss(logits, batch, weights, task_weights)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += loss.item()

        probs = predict(model, val_loader, device)
        thresholds = tune_aspect_thresholds(probs, val_targets)
        scores = evaluate_predictions(probs, val_targets, "val", thresholds)
        score = scores["macro_f1"].mean()
        history.append({"epoch": epoch,
                        "train_loss": running / len(train_loader),
                        "val_mean_macro_f1": score})
        print(f"Epoch {epoch}: train loss {history[-1]['train_loss']:.3f}"
              f" | val mean macro-F1 {score:.3f}")
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


def confidence_table(probs, targets, task="sentiment", threshold=0.6):
    """Compare accuracy on confident vs low-confidence predictions.

    If accuracy is much lower on low-confidence predictions, the
    confidence score is useful for sending those reviews to a human.
    """
    confidence = probs[task].max(1)
    correct = probs[task].argmax(1) == targets[task]
    low = confidence < threshold
    return pd.DataFrame({
        "group": [f"confident (>= {threshold})",
                  f"low confidence (< {threshold})"],
        "share_of_reviews": [(~low).mean(), low.mean()],
        "accuracy": [correct[~low].mean() if (~low).any() else np.nan,
                     correct[low].mean() if low.any() else np.nan],
    })
