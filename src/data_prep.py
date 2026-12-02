"""Data preparation for the Multimodal Product Review Intelligence System.

This module turns the huge Amazon Reviews 2023 file into a small, clean,
reproducible subset that has review text, ratings, customer images and
product (catalog) images.

Main steps:
    1. build_review_subset   - read the big .jsonl.gz file line by line and
                               keep a balanced sample (same count per star).
    2. clean_reviews         - remove empty, duplicate and too-short reviews.
    3. fetch_product_metadata - stream the product metadata file and keep
                               only the products in our subset.
    4. download_images       - download, verify and resize every image.
"""

import ast
import gzip
import hashlib
import html
import io
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

# Public URL of the product metadata file (catalog titles, prices, images).
META_URL = (
    "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/"
    "resolve/main/raw/meta_categories/meta_Cell_Phones_and_Accessories.jsonl"
)

# Pattern used to read the product id quickly without parsing the full line.
_PARENT_ASIN_PATTERN = re.compile(r'"parent_asin":\s*"([^"]+)"')

# Customer images on Amazon use this key for the 800-pixel version.
_CUSTOMER_IMAGE_KEY = "medium_image_url"


def _open_text(path):
    """Open a plain or gzip-compressed text file for reading.

    Args:
        path (str | Path): Location of a .jsonl or .jsonl.gz file.

    Returns:
        A text file handle.
    """
    path = str(path)
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def build_review_subset(path, image_per_rating=500, text_per_rating=300,
                        text_keep_prob=0.1, max_lines=5_000_000, seed=42):
    """Read the big review file and keep a balanced, reproducible sample.

    Reviews WITH customer images are the most valuable for this project,
    so we keep up to ``image_per_rating`` of them for every star rating
    (1 to 5). We also keep up to ``text_per_rating`` text-only reviews per
    star for the text-only baseline. Equal counts per star fix the class
    imbalance (in the raw data about 65% of reviews are 5 stars).

    Args:
        path (str | Path): Path to Cell_Phones_and_Accessories.jsonl.gz.
        image_per_rating (int): Max reviews with images per star rating.
        text_per_rating (int): Max text-only reviews per star rating.
        text_keep_prob (float): Chance of keeping a text-only review we
            pass, so text-only reviews are spread across the file.
        max_lines (int): Safety limit on how many lines to read.
        seed (int): Random seed so the same subset is produced every time.

    Returns:
        pandas.DataFrame: One row per selected review.
    """
    rng = random.Random(seed)
    image_counts = {star: 0 for star in range(1, 6)}
    text_counts = {star: 0 for star in range(1, 6)}
    kept = []
    lines_read = 0

    with _open_text(path) as handle:
        for line in handle:
            lines_read += 1
            if lines_read > max_lines:
                break
            try:
                review = json.loads(line)
                star = int(float(review.get("rating", 0)))
            except (json.JSONDecodeError, ValueError, TypeError):
                continue  # Skip broken lines instead of crashing.
            if star not in image_counts:
                continue

            has_image = bool(review.get("images"))
            if has_image and image_counts[star] < image_per_rating:
                image_counts[star] += 1
                kept.append(review)
            elif (not has_image and text_counts[star] < text_per_rating
                  and rng.random() < text_keep_prob):
                text_counts[star] += 1
                kept.append(review)

            image_full = all(c >= image_per_rating
                             for c in image_counts.values())
            text_full = all(c >= text_per_rating
                            for c in text_counts.values())
            if image_full and text_full:
                break  # We have everything we need, stop early.

    print(f"Lines read: {lines_read:,}")
    print(f"Image reviews per star: {image_counts}")
    print(f"Text-only reviews per star: {text_counts}")
    return pd.DataFrame(kept)


def _parse_images(value):
    """Return a list of customer image URLs from the raw ``images`` field.

    The field can be a real list (fresh from JSON) or a string that looks
    like a list (after a round trip through CSV).
    """
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return []
    if not isinstance(value, list):
        return []
    urls = []
    for item in value:
        if isinstance(item, dict):
            url = item.get(_CUSTOMER_IMAGE_KEY) or item.get("large_image_url")
            if url:
                urls.append(url)
    return urls


def clean_text(text):
    """Normalise review text: decode HTML, remove tags, tidy spaces.

    Example:
        >>> clean_text("Great case!<br />Fits well &amp; looks good")
        'Great case! Fits well & looks good'
    """
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def join_title_and_text(title, text):
    """Combine review title and body into one sentence-like string.

    Example:
        >>> join_title_and_text("Broke in a week", "Very poor quality")
        'Broke in a week. Very poor quality'
    """
    if not title:
        return text
    separator = " " if title[-1] in ".!?" else ". "
    return f"{title}{separator}{text}"


def make_review_id(row):
    """Build a short, stable id from user, product and time."""
    key = f"{row['user_id']}|{row['asin']}|{row['timestamp']}"
    return "R" + hashlib.md5(key.encode("utf-8")).hexdigest()[:10]


def clean_reviews(df, min_words=3, max_images=2):
    """Clean the review subset and add helpful columns.

    Removes: missing text, duplicate reviews (same user + product + text)
    and reviews shorter than ``min_words`` words.

    Adds: review_id, clean_text (title + body), word_count,
    customer_image_urls (max ``max_images`` per review), has_customer_image,
    sentiment_from_rating (weak label: 1-2 negative, 3 neutral, 4-5
    positive).

    Args:
        df (pandas.DataFrame): Output of build_review_subset.
        min_words (int): Minimum number of words to keep a review.
        max_images (int): Max customer images kept per review.

    Returns:
        pandas.DataFrame: Cleaned reviews.
    """
    start = len(df)
    df = df.copy()
    df["title"] = df["title"].apply(clean_text)
    df["text"] = df["text"].apply(clean_text)
    df = df[df["text"].str.len() > 0]
    df = df.drop_duplicates(subset=["user_id", "asin", "text"])

    df["clean_text"] = df.apply(
        lambda r: join_title_and_text(r["title"], r["text"]), axis=1)
    df["word_count"] = df["text"].str.split().str.len()
    df = df[df["word_count"] >= min_words]

    df["customer_image_urls"] = df["images"].apply(
        lambda v: _parse_images(v)[:max_images])
    df["has_customer_image"] = df["customer_image_urls"].str.len() > 0
    df["rating"] = df["rating"].astype(float).astype(int)
    df["sentiment_from_rating"] = pd.cut(
        df["rating"], bins=[0, 2, 3, 5],
        labels=["negative", "neutral", "positive"]).astype(str)
    df["review_id"] = df.apply(make_review_id, axis=1)
    df = df.drop_duplicates(subset="review_id")

    keep = ["review_id", "parent_asin", "asin", "user_id", "rating",
            "sentiment_from_rating", "title", "text", "clean_text",
            "word_count", "has_customer_image", "customer_image_urls",
            "helpful_vote", "verified_purchase", "timestamp"]
    print(f"Rows before cleaning: {start:,} | after: {len(df):,}")
    return df[keep].reset_index(drop=True)


def fetch_product_metadata(parent_asins, url=META_URL, timeout=60):
    """Stream the product metadata file and keep only our products.

    The metadata file is about 4 GB, so we never save it. We read it over
    the internet line by line and keep a line only when its product id is
    in ``parent_asins``. We stop as soon as every product has been found.

    Args:
        parent_asins (Iterable[str]): Product ids we need.
        url (str): Address of the metadata .jsonl file.
        timeout (int): Seconds to wait for the server before giving up.

    Returns:
        pandas.DataFrame: product_title, main_category, average_rating,
        price, store and catalog_image_url for each product found.
    """
    wanted = set(parent_asins)
    rows = []
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        for i, raw in enumerate(response.iter_lines()):
            line = raw.decode("utf-8", errors="ignore")
            match = _PARENT_ASIN_PATTERN.search(line)
            if not match or match.group(1) not in wanted:
                continue
            item = json.loads(line)
            rows.append({
                "parent_asin": item["parent_asin"],
                "product_title": item.get("title"),
                "main_category": item.get("main_category"),
                "average_rating": item.get("average_rating"),
                "price": item.get("price"),
                "store": item.get("store"),
                "catalog_image_url": _main_catalog_image(item.get("images")),
            })
            wanted.discard(item["parent_asin"])
            if not wanted:
                break
            if len(rows) % 500 == 0:
                print(f"  found {len(rows):,} products (line {i:,})")
    print(f"Products found: {len(rows):,} | not found: {len(wanted):,}")
    return pd.DataFrame(rows)


def _main_catalog_image(images):
    """Pick the main product photo URL from the metadata ``images`` list."""
    if not images:
        return None
    main = [img for img in images if img.get("variant") == "MAIN"]
    best = (main or images)[0]
    return best.get("large") or best.get("hi_res") or best.get("thumb")


def _download_one(url, save_path, max_side=384, timeout=15):
    """Download one image, check it opens, resize it and save it as JPEG.

    Returns:
        str: "ok", "skipped" (already on disk) or an error message.
    """
    save_path = Path(save_path)
    if save_path.exists():
        return "skipped"
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        image = Image.open(io.BytesIO(response.content))
        image.verify()  # Raises an error if the file is corrupt.
        image = Image.open(io.BytesIO(response.content)).convert("RGB")
        if min(image.size) < 32:
            return "error: image too small"
        image.thumbnail((max_side, max_side))
        save_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(save_path, "JPEG", quality=90)
        return "ok"
    except Exception as error:  # Any failure just marks the image as bad.
        return f"error: {type(error).__name__}"


def download_images(jobs, workers=16):
    """Download many images in parallel.

    Args:
        jobs (list[tuple[str, str]]): (url, save_path) pairs.
        workers (int): How many downloads run at the same time.

    Returns:
        list[str]: Status for each job, in the same order.
    """
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda job: _download_one(*job), jobs))
