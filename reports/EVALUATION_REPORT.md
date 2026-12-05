# Evaluation Report — Multimodal Product Review Intelligence System

Category: Amazon Reviews 2023, *Cell Phones & Accessories*.
All scores are on the held-out **test set (588 reviews, 357 with a customer
photo)** unless stated otherwise. Macro-F1 averages every class equally, so
rare classes (e.g. *anger*, *return_or_service*) count as much as common ones.

---

## 1. Data pipeline

| Step | Result |
|---|---|
| Lines read from the 2.35 GB reviews file | 165,540 (streamed, stopped once quotas were full) |
| Star-balanced subset | 4,000 (500 photo + 300 text-only reviews per star) |
| After cleaning (empty, duplicate, < 3-word reviews removed) | **3,914** |
| Products matched in the metadata file | 3,683 of 3,683 |
| Images downloaded and verified | 7,298 of 7,444 (98%) |
| Broken customer-image links removed | 140 (3.7% of customer images) |
| Reviews with customer photo + catalog photo | 2,397 |
| Train / validation / test (stratified by rating, seed 42) | 2,739 / 587 / 588 |

The subset is deliberately star-balanced (the raw data is ~65% 5-star), so
a model cannot score well by always predicting "positive".

## 2. Label quality (LLM-assisted annotation)

Gemini labelled all reviews from written guidelines
(`reports/annotation_guidelines.md`); 100 reviews (20 per star) were then
reviewed by the author with AI assistance.

| Label | Agreement | Cohen's κ | Rows corrected |
|---|---|---|---|
| Sentiment | 0.92 | 0.868 | 8 |
| Intent | 0.94 | 0.900 | 6 |
| Emotion | 0.91 | 0.876 | 9 |
| Severity | 0.95 | 0.932 | 5 |

All κ values are above 0.8 ("almost perfect" agreement). Emotion needed the
most corrections because *frustration*, *disappointment* and *anger* overlap.
Text sentiment often differs from the star rating (e.g. 4★ reviews
describing a disappointing purchase; 3★ reviews split 348 negative / 371
neutral / 72 positive), which is why star ratings were not used as labels.

## 3. Text models

| Task | TF-IDF acc. | TF-IDF macro-F1 | DistilRoBERTa acc. | DistilRoBERTa macro-F1 |
|---|---|---|---|---|
| Sentiment | 0.759 | 0.711 | **0.830** | **0.795** |
| Intent (4 grouped classes) | 0.820 | 0.591 | **0.871** | **0.734** |
| Emotion (7 classes) | 0.605 | 0.445 | **0.656** | **0.523** |
| Severity (4 classes) | 0.604 | 0.596 | **0.679** | **0.673** |
| Aspects (16, multi-label)* | **0.655** | **0.503** | 0.314 | 0.269 |

\*For aspects the "accuracy" column is micro-F1.

- **DistilRoBERTa** (multi-task: one encoder, four classification heads and
  a multi-label aspect head; 4 epochs, class-weighted loss, best epoch
  chosen on validation) improves every judgement task by **+0.08 to +0.14
  macro-F1**, the largest gain on intent.
- **Aspects:** a first run scored 0.064 because rare aspects were never
  predicted. Adding positive-class weighting and per-aspect thresholds tuned
  on validation raised it to 0.269, but TF-IDF stays best (0.503): aspects
  are keyword-driven ("battery", "charger"), and 2,739 training reviews are
  too few for 16 rare labels in a shared encoder. **The final system uses
  TF-IDF for aspects** — model selection per task.
- **Rare intents** (refund, replacement, warranty) were grouped into
  `return_or_service`, which the model caught in 33 of 36 test cases in the
  first training run.
- **Error analysis:** most confusions are *neutral* vs *negative* sentiment
  and *medium* vs *high* severity — boundaries where human annotators also
  disagree (`reports/figures/text_confusion.png`).
- **Confidence is informative:** in the first training run, predictions with
  confidence ≥ 0.6 (95% of reviews) were 84.8% accurate for sentiment,
  versus 48.3% below 0.6. The system therefore flags low-confidence reviews
  for human review (33.1% of all reviews with the current threshold on
  sentiment, intent and severity).

## 4. Image models

### Visible-defect detection (300 Gemini-labelled photos, 41.7% with a defect)

| Model | Accuracy | F1 (defect) | Macro-F1 |
|---|---|---|---|
| CLIP embeddings + logistic regression (5-fold CV) | **0.703** | **0.648** | **0.696** |
| Zero-shot CLIP (text prompts, no training) | 0.500 | 0.581 | 0.481 |

Training on only 300 labelled photos beats zero-shot CLIP by +0.22
macro-F1. Zero-shot guessed the exact defect type in only 22.3% of photos.

### Photo consistency checks (CLIP cosine similarity)

| Gemini label | Count | Mean text–photo similarity |
|---|---|---|
| supports | 283 | 0.263 |
| contradicts | 5 | 0.276 |
| unrelated | 12 | 0.237 |

| Gemini label | Count | Mean customer–catalog similarity |
|---|---|---|
| matches | 227 | 0.637 |
| differs | 68 | 0.657 |
| unclear | 5 | 0.458 |

Raw similarity does **not** separate subtle contradictions (too few
examples; CLIP reads only ~77 tokens of text; damaged and intact products
look alike). It **does** surface irrelevant photos: the lowest-similarity
photos (0.09–0.13) were a family photo, a party table and a box. The app
therefore uses similarity only to flag "photo may be unrelated".

## 5. Multimodal fusion

Macro-F1 on all test reviews / test reviews with a photo:

| Task | Text (fine-tuned) | Image only | **Late fusion** | Text (frozen CLIP) | Early fusion |
|---|---|---|---|---|---|
| Sentiment | 0.795 / 0.787 | 0.400 / 0.469 | 0.795 / 0.787 | 0.632 / 0.635 | 0.619 / 0.653 |
| Intent | 0.734 / 0.756 | 0.299 / 0.329 | 0.732 / 0.755 | 0.473 / 0.457 | 0.448 / 0.427 |
| Emotion | 0.523 / 0.530 | 0.167 / 0.190 | **0.527 / 0.531** | 0.353 / 0.326 | 0.325 / 0.307 |
| Severity | 0.673 / 0.680 | 0.331 / 0.372 | 0.673 / **0.686** | 0.537 / 0.539 | 0.510 / 0.524 |

Late-fusion weights chosen on validation (text share): sentiment 100%,
intent 90%, emotion 80%, severity 90%.

- **Late fusion** matches or slightly improves text-only results
  (emotion +0.004; severity on photo reviews +0.006).
- **Early fusion** was compared against the frozen CLIP-text baseline (the
  fine-tuned text vectors would leak training labels). It underperforms on
  most tasks: ~1,500 image features are too many for 2,739 training reviews,
  except sentiment on photo reviews (+0.018).
- **Conclusion:** these four targets were annotated from the review text,
  so text dominates. Images are most valuable for **image-grounded** tasks:
  defect detection (macro-F1 0.70 from photos alone) and flagging
  irrelevant photos.

## 6. LLM reasoning layer (Gemini, no RAG)

The LLM receives the review and the structured model outputs and must
return a fixed JSON schema (summary, explanation, evidence assessment,
business insight, recommended action, priority, human-review flag). It is
instructed never to change the model labels. 40 test reviews (high
severity, photo, low-confidence and random) were checked automatically:

| Check | Reviews | Pass rate |
|---|---|---|
| Valid JSON schema | 40 | 1.000 |
| "no_photo" when there is no photo | 12 | 1.000 |
| Flags every low-confidence review for a human | 20 | 1.000 |
| Real action for high-severity reviews | 18 | 0.944 |
| Does not escalate calm positive reviews | 5 | 1.000 |
| Summary ≤ 40 words | 40 | 1.000 |

The single "failure" is instructive: a 5★ review praising a screen
protector that saved the phone in a drop was labelled *high severity* by
the classifier, while the LLM, reading the whole context, correctly chose
*monitor / low priority*. The reasoning layer can catch classifier errors.

## 7. Portfolio insights (executive summary input)

From all 3,914 analysed reviews (star-balanced sample): durability is the
top issue in negative reviews (821), followed by build quality (513), design
(480) and fit (433); 46.0% of the 2,400 photo reviews show a visible defect;
186 reviews are high-severity return/service requests.

## 8. Performance and monitoring

| Measure (one request, CPU, Colab test) | Value |
|---|---|
| Model inference (text + CLIP + fusion + defect) | 829 ms |
| Total including Gemini explanation | 1,859 ms |

Every `/analyze` call logs latency, model version, confidences, the
human-review flag and errors; `GET /metrics` reports request counts, error
counts, median / p95 latency, mean confidence and the human-review rate, and
the dashboard shows them live.

## 9. Limitations

- Small data: 3,914 reviews, 300 labelled photos; one product category.
- Labels are LLM-generated and checked on a 100-review sample only.
- Fusion gains are small for text-defined labels (see section 5).
- Free hosting: limited memory, sleeps when idle, monitoring log resets on
  restart. The first-run figures quoted in section 3 come from the training
  run before the aspect-loss fix; final-model scores are in the tables.
