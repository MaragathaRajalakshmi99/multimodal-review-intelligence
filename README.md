# 🔍 Multimodal Product Review Intelligence System

Analyses e-commerce product reviews using **both the review text and the
customer's photos**, then turns the results into explanations and business
recommendations with an LLM — without RAG.

**Live app:** https://multimodal-review-intelligence-raji.streamlit.app
**Trained models:** https://huggingface.co/MaragathaRajalakshmi/review-intelligence-models
**Full evaluation:** [reports/EVALUATION_REPORT.md](reports/EVALUATION_REPORT.md)

> The free app sleeps after ~12 hours without visitors. If you see a
> "wake up" button, click it and wait 2–3 minutes.

---

## 1. The business problem

Marketplaces receive thousands of reviews a day, many with photos.
Star ratings alone hide what matters: a 4★ review can describe a broken
part, and a 1★ photo may show a perfectly fine product. Product,
quality and customer-service teams need to know, for every review:

- **What** is the problem about (battery, fit, durability…)?
- **What** does the customer want (refund, replacement, nothing)?
- **How** do they feel, and **how serious** is it?
- Does the **photo** show a defect, and does it **support** the text?
- **What should the business do next?**

This project answers those questions automatically and flags uncertain
cases for a human.

## 2. What the system does

| Capability | How |
|---|---|
| Sentiment, intent, emotion, severity | Fine-tuned **DistilRoBERTa** (one shared encoder, four heads) |
| 16 product aspects (battery, fit, durability…) | **TF-IDF + logistic regression** (beat the Transformer here) |
| Visible-defect detection | **CLIP** image embeddings + classifier |
| Photo ↔ text and photo ↔ catalog checks | CLIP cosine similarity |
| Multimodal fusion | **Late fusion** of text and image probabilities (early fusion also evaluated) |
| Explanations & recommendations | **Gemini** receives the structured model outputs and returns schema-validated JSON (no RAG) |
| Human-in-the-loop | Low-confidence predictions are flagged for review |
| Analytics & storage | **SQLite** database, dashboard, LLM executive summary |
| Serving | **FastAPI** backend + **Streamlit** frontend, request logging and `/metrics` monitoring |

## 3. Architecture

```mermaid
flowchart LR
    U[User: review text, rating, photos] --> S[Streamlit frontend]
    S -->|HTTP| A[FastAPI backend]
    A --> T[DistilRoBERTa<br/>sentiment / intent / emotion / severity]
    A --> F[TF-IDF<br/>aspects]
    A --> C[CLIP<br/>image + text embeddings]
    C --> D[Defect classifier]
    C --> X[Similarity checks]
    T --> L[Late fusion]
    C --> L
    L --> P[Structured prediction + confidence]
    D --> P
    X --> P
    F --> P
    P --> G[Gemini: explanation & action<br/>JSON schema, no RAG]
    P --> M[(Monitoring log)]
    DB[(SQLite: 3,914 analysed reviews)] --> A
    G --> S
```

## 4. Workflow (how the project was built)

All steps are in [`notebooks/multimodal_review_intelligence.ipynb`](notebooks/)
and call the reusable modules in `src/`.

| Part | Step | Module | Output |
|---|---|---|---|
| 1 | Stream the 2.35 GB Amazon file, build a **star-balanced** subset (500 photo + 300 text-only reviews per star), clean text, fetch product metadata, download and verify 7,444 images | `data_prep.py` | 3,914 clean reviews, 7,298 valid images |
| 2 | **LLM-assisted labelling** with written guidelines (Gemini), human check of 100 reviews | `labeling.py` | Labels with Cohen's κ 0.87–0.93 |
| 3 | Train/val/test split (2,739 / 587 / 588), TF-IDF baseline, **multi-task DistilRoBERTa** fine-tuning | `text_model.py` | Text model + review embeddings |
| 4 | CLIP embeddings, defect detection, similarity checks, **early vs late fusion** | `image_model.py` | Defect classifier, fusion models |
| 5 | Final predictions, SQLite storage, **LLM explanations** + automatic evaluation, executive summary | `analytics.py`, `llm_reasoning.py` | `review_intel.db`, LLM report |
| 6 | Single-review inference, API, app, **deployment** and monitoring | `inference.py`, `api/`, `app/` | Live app |

## 5. Key results (test set, 588 reviews)

| Task | TF-IDF macro-F1 | DistilRoBERTa macro-F1 | Final system |
|---|---|---|---|
| Sentiment | 0.711 | **0.795** | 0.795 (late fusion chose text 100%) |
| Intent | 0.591 | **0.734** | 0.732 (text 90% + image 10%) |
| Emotion | 0.445 | **0.523** | **0.527** (text 80% + image 20%) |
| Severity | 0.596 | **0.673** | 0.673, **0.686 on photo reviews** (text 90% + image 10%) |
| Aspects | **0.503** | 0.269 | TF-IDF |
| Visible defect (300 photos, 5-fold CV) | — | — | **0.696** (zero-shot CLIP: 0.481) |
| LLM rule compliance (40 reviews) | — | — | 99% overall, 100% valid JSON |

Main findings: the Transformer beats the word-count baseline on every
judgement task (+0.08 to +0.14 macro-F1); keyword-driven aspects stay with
TF-IDF; images add most value for **image-grounded** tasks (defects,
irrelevant photos) and only small gains for text-defined labels.
Details, error analysis and limitations are in the
[evaluation report](reports/EVALUATION_REPORT.md).

## 6. Project structure

```
├── app/
│   └── streamlit_app.py      # Streamlit UI (starts the API on Streamlit Cloud)
├── api/
│   └── main.py               # FastAPI: /analyze /stats /reviews /summary /metrics
├── src/
│   ├── data_prep.py          # Part 1: subset, cleaning, metadata, images
│   ├── labeling.py           # Part 2: guidelines, Gemini labelling, agreement
│   ├── text_model.py         # Part 3: baselines, multi-task Transformer
│   ├── image_model.py        # Part 4: CLIP, defects, fusion
│   ├── analytics.py          # Part 5: predictions, SQLite, aggregates
│   ├── llm_reasoning.py      # Part 5: LLM explanations + evaluation
│   └── inference.py          # Part 6: analyse one new review
├── data/
│   ├── review_intel.db       # 3,914 analysed reviews (SQLite)
│   └── executive_summary.json
├── reports/                  # metrics CSVs, figures, evaluation report,
│                             # annotation guidelines
├── notebooks/                # end-to-end Colab notebook
├── requirements.txt
└── .gitignore
```

Trained model files (~340 MB) are **not** in Git; they live in the
Hugging Face model repository and are downloaded at start-up.

## 7. Data

- **Source:** [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/)
  (McAuley Lab), category *Cell Phones & Accessories* — reviews file
  (`Cell_Phones_and_Accessories.jsonl.gz`, 2.35 GB) and product metadata
  (`meta_Cell_Phones_and_Accessories.jsonl`).
- **Subset:** the first matching reviews in file order with `seed=42`,
  capped per star rating, so `build_review_subset()` reproduces the exact
  sample. The raw files are not redistributed; `data/review_intel.db`
  holds the cleaned review text and all predictions.
- **Note:** the subset is **star-balanced** on purpose (the raw data is
  ~65% 5-star). Shares shown in the dashboard describe this sample, not the
  real marketplace mix.

## 8. Run it locally

```bash
git clone https://github.com/MaragathaRajalakshmi99/multimodal-review-intelligence.git
cd multimodal-review-intelligence
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt   # Python 3.13; on macOS remove "+cpu" from the torch line
```

Create `.streamlit/secrets.toml` (never commit it — it is in `.gitignore`):

```toml
MODEL_REPO = "MaragathaRajalakshmi/review-intelligence-models"
GEMINI_API_KEY = "your-gemini-key"   # optional: enables AI explanations
```

Then:

```bash
streamlit run app/streamlit_app.py
```

The app downloads the models (first run only), starts the FastAPI backend
in the background and opens at http://localhost:8501.

**Run the API on its own** (e.g. to call it from other tools):

```bash
# models downloaded to ./models_cache by the app, or set MODEL_DIR yourself
set MODEL_DIR=models_cache          # macOS/Linux: export MODEL_DIR=models_cache
uvicorn api.main:app --port 8000    # docs at http://localhost:8000/docs
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Service and model status |
| `POST /analyze` | Analyse one review (`text`, `rating`, `customer_image`, `catalog_image`, `explain`) |
| `GET /stats` | Aggregated portfolio numbers |
| `GET /reviews` | Stored reviews filtered by sentiment / intent / severity |
| `GET /summary` | LLM executive summary |
| `GET /metrics` | Monitoring: requests, errors, latency, confidence |

## 9. Reproduce the training

Open `notebooks/multimodal_review_intelligence.ipynb` in Google Colab and
run the parts in order. You need: the dataset in Google Drive, a free
Gemini API key (Colab secret `GEMINI_API_KEY`) for labelling and
explanations, and a **T4 GPU** for Part 3 (DistilRoBERTa, ~10 min) and
Part 4's CLIP embeddings (~3 min). Everything else runs on CPU.

## 10. Deployment

| Piece | Where |
|---|---|
| Code | This public GitHub repository |
| Model weights | Hugging Face model repository (free) |
| App (Streamlit + FastAPI in one process) | Streamlit Community Cloud, Python 3.13 |
| Secrets | Streamlit secrets (`MODEL_REPO`, `GEMINI_API_KEY`) |

Hugging Face Docker Spaces were the first choice, but since late 2026
they require a paid PRO plan, so the app runs on Streamlit Community Cloud
(one of the platforms named in the project brief).

## 11. Error handling

Too-short text and invalid ratings return clear messages; missing,
corrupt, oversized or tiny photos are skipped with a warning and the review
is analysed from text; a failed or missing LLM call still returns all model
predictions; every request, rejection and error is logged with latency and
model version.

## 12. Tech stack

Python 3.13 · PyTorch · Hugging Face Transformers (DistilRoBERTa, CLIP) ·
scikit-learn · pandas · Google Gemini (`google-genai`, structured output) ·
FastAPI · Streamlit · SQLite · Hugging Face Hub · Google Colab.
Code follows PEP 8 (checked with `pycodestyle`) with docstrings on every
function.

## 13. Limitations and next steps

- 3,914 reviews and 300 labelled photos are small; more labelled photos
  would improve defect detection most.
- Labels come from an LLM checked on a 100-review sample, not full manual
  annotation.
- Late-fusion gains are small because most targets were labelled from text;
  image-grounded labels would show the value of fusion more clearly.
- The free hosting has limited memory, sleeps when idle and resets the
  monitoring log on restart; production would use persistent logging and a
  GPU-backed service.

## Author

**Maragatha Rajalakshmi M** — [GitHub](https://github.com/MaragathaRajalakshmi99) ·
[LinkedIn](https://www.linkedin.com/in/maragatha-rajalakshmi-murugan-072b51244)
