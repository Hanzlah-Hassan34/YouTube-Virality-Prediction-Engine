# <p align="center">YouTube Virality Prediction Engine</p>

<p align="center">
  <b>Machine learning system for predicting high-impact YouTube content across US, GB, and CA trending markets.</b>
</p>

<p align="center">
  <img src="assets/project-banner.png" alt="Project banner placeholder" width="100%">
</p>

<p align="center">
  <a href="#problem-statement">Problem</a> |
  <a href="#solution-overview">Solution</a> |
  <a href="#system-architecture">Architecture</a> |
  <a href="#results--impact">Results</a> |
  <a href="#installation--setup">Setup</a>
</p>



---

## Project Overview

This project is an end-to-end AI analytics system that predicts whether a YouTube video is likely to become **viral** using metadata, early engagement signals, text features, country/category context, and ensemble learning. It transforms raw YouTube Trending data from the **United States, Great Britain, and Canada** into a production-style ML workflow covering data cleaning, feature engineering, class-imbalance handling, model comparison, temporal drift analysis, cross-country transfer learning, federated-style experimentation, and dashboard-ready reporting.

---

## Problem Statement

Creators, media teams, and growth-focused businesses need to understand which videos are likely to break out before investing more time, ad spend, or distribution effort. The challenge is that viral performance is:

- **Highly imbalanced:** only around 10% of videos are labelled viral.
- **Market-dependent:** content behavior differs across US, GB, and CA audiences.
- **Time-sensitive:** popularity patterns drift as viewer behavior changes.
- **Easy to overestimate:** models can look strong if they accidentally use post-outcome engagement signals.

This project addresses the real-world question:

> Can we predict YouTube virality in a reliable, explainable, and deployment-aware way across multiple countries and time periods?

---

## Solution Overview

The system builds a supervised binary classification pipeline where a video is labelled **viral** if its maximum view count reaches the **top 10% within its country and category cohort**.

It then compares multiple modeling strategies:

- Traditional baselines: Logistic Regression, Decision Tree, Naive Bayes
- Advanced models: Random Forest and XGBoost
- Imbalance strategies: SMOTE, random undersampling, and cost-sensitive learning
- Text modeling: TF-IDF over titles, tags, and descriptions
- Cross-country transfer: train on one market, test on another
- Temporal validation: compare random split vs chronological split
- Federated-style learning: FedAvg, FedProx, and country-level XGBoost ensembling
- Stacking ensemble: combines Logistic Regression, Random Forest, and XGBoost

The result is not just a model, but a complete analytics workflow that explains **what predicts virality, where the model generalizes, and how performance changes over time**.

---

## Key Features

- **Leakage-aware data design**
  - Collapses repeated trending-day rows into one row per video.
  - Uses first-trending-day features separately from maximum engagement targets.
  - Computes channel history using only earlier trending appearances.

- **Business-aligned target definition**
  - Defines virality as top-10% views inside each `(country, category)` cohort.
  - Avoids unfairly comparing small categories against massive entertainment/music categories.

- **Multiple feature families**
  - Publishing time, day, month, and year
  - Title length, word count, capitalization, punctuation, emoji, and number flags
  - Tag and description statistics
  - Category and country one-hot encoding
  - Early engagement ratios
  - TF-IDF features from title, tags, and description

- **Robust model benchmarking**
  - Evaluates accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix, and custom cost.
  - Uses 5-fold stratified cross-validation on the training split.
  - Penalizes false negatives more heavily because missing viral content is costly.

- **Deployment-focused experiments**
  - Cross-country transfer matrix for market generalization.
  - Temporal split to quantify concept drift.
  - FedProx experiment to simulate privacy-aware multi-country learning.
  - Stacking ensemble to test model diversity.

- **Portfolio-ready outputs**
  - Static HTML dashboard
  - EDA visualizations
  - ROC and precision-recall curves
  - Confusion matrix
  - Feature importance chart
  - Final report artifact

---

## System Architecture

The pipeline starts with raw YouTube Trending CSV/JSON files, converts them into a clean video-level dataset, engineers structured and text features, trains multiple models, evaluates them under several validation settings, and generates dashboard/report artifacts.

```mermaid
flowchart TD
    A[Raw YouTube Trending Data<br>US / GB / CA CSV + Category JSON] --> B[Data Loader]
    B --> C[Deduplicate Trending Rows<br>One Record per Video]
    C --> D[Target Builder<br>Top 10 Percent by Country + Category]
    C --> E[Feature Engineering]

    E --> E1[Metadata Features]
    E --> E2[Early Engagement Features]
    E --> E3[Text TF-IDF Features]
    E --> E4[Channel Prior Features]

    D --> F[Train/Test Splits]
    E1 --> F
    E2 --> F
    E3 --> F
    E4 --> F

    F --> G[Model Training]
    G --> G1[LogReg / Decision Tree / Naive Bayes]
    G --> G2[Random Forest / XGBoost]
    G --> G3[SMOTE / Undersampling / Cost-Sensitive Learning]
    G --> G4[FedAvg / FedProx / Stacking]

    G1 --> H[Evaluation]
    G2 --> H
    G3 --> H
    G4 --> H

    H --> I[Results Summary CSV]
    H --> J[Figures]
    H --> K[HTML Dashboard]
    H --> L[Final Report]
```

---

## Tech Stack

| Layer | Technologies | Purpose |
|---|---|---|
| Language | Python | Core ML pipeline and automation |
| Data Processing | pandas, NumPy | Cleaning, aggregation, feature preparation |
| Machine Learning | scikit-learn | Baselines, preprocessing, metrics, CV, stacking |
| Gradient Boosting | XGBoost | High-performing tree-based classifier |
| Imbalance Handling | imbalanced-learn | SMOTE and random undersampling |
| NLP | scikit-learn TF-IDF | Title, tag, and description vectorization |
| Visualization | Matplotlib, Seaborn | EDA, ROC, PR, heatmaps, feature importance |
| Reporting | python-docx | Final report generation support |
| Dashboard | HTML/CSS | Static model-results dashboard |

---

## Project Workflow

### 1. Data Ingestion

`src/data_loader.py` loads YouTube Trending CSV files and category metadata for:

- `US`
- `GB`
- `CA`

Each raw dataset contains repeated rows because the same video can trend across multiple days.

### 2. Video-Level Aggregation

The system collapses the raw data into one row per video:

- Keeps the **first trending snapshot** as the feature source.
- Aggregates maximum views, likes, dislikes, and comments for target creation.
- Tracks number of trending days and first/last trending dates.

### 3. Target Creation

`src/target.py` labels a video as viral when:

```text
max_views >= 90th percentile of max_views within the same country and category
```

This produces a realistic class distribution:

| Class | Count |
|---|---:|
| Viral | 3,426 |
| Non-viral | 30,624 |
| Viral Rate | 10.06% |

### 4. Feature Engineering

`src/features.py` creates four feature sets:

| Feature Set | Description | Used For |
|---|---|---|
| `minimal` | Pre-publication metadata only | Leakage-resistant virality prediction |
| `preview` | Metadata + first-trending-day engagement | Strong baseline comparison |
| `nlp` | Metadata + TF-IDF text features | Text contribution analysis |
| `full` | Metadata + engagement + NLP | Extended modeling option |

### 5. Model Training

`src/modeling.py` trains and evaluates multiple classifiers:

- Logistic Regression
- Decision Tree
- Bernoulli Naive Bayes
- Random Forest
- XGBoost

The training grid also tests:

- No rebalancing
- SMOTE
- Random undersampling
- Cost-sensitive weighting

### 6. Advanced Experiments

`src/experiments.py` orchestrates the main research experiments:

| Experiment | Goal |
|---|---|
| Baseline Preview | Benchmark common ML models using metadata + early engagement |
| Novelty A | Test pre-publication-only prediction without engagement leakage |
| Novelty B | Measure value of NLP features from title/tags/description |
| Novelty C | Evaluate cross-country transfer learning |
| Novelty D | Quantify temporal concept drift |
| Novelty E | Simulate federated learning with FedAvg, FedProx, and country-level ensembles |
| Novelty F | Compare stacking ensemble against individual cost-sensitive models |

### 7. Evaluation and Reporting

`src/evaluate.py` reports:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion matrix
- Custom cost where false negatives are weighted 5x more than false positives

`src/visualize.py` generates charts and the static dashboard.

---

## Results & Impact

### Dataset Summary

| Metric | Value |
|---|---:|
| Unique videos | 34,050 |
| Countries | US, GB, CA |
| Date range | Nov 14, 2017 to Jun 14, 2018 |
| Viral videos | 3,426 |
| Non-viral videos | 30,624 |
| Median max views | 331,391 |
| 90th percentile max views | 2,414,789 |
| Maximum observed views | 424,538,912 |

### Best Baseline/Preview Result

Using metadata plus early engagement signals, the strongest single-model result was:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost | 0.958 | 0.861 | 0.698 | 0.771 | 0.971 | 0.867 |

### Strong Cost-Sensitive Result

For a business scenario where missing potentially viral content is expensive, cost-sensitive XGBoost achieved:

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| XGBoost + cost-sensitive weighting | 0.671 | 0.832 | 0.743 | 0.971 | 0.863 |

### Stacking Ensemble Result

The stacking ensemble combined Logistic Regression, Random Forest, and XGBoost:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Stacking Ensemble | 0.954 | 0.793 | 0.739 | 0.765 | 0.971 | 0.857 |

### Temporal Drift Finding

The temporal experiment compared random split against chronological split:

| Split | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|
| Random | 0.743 | 0.971 | 0.863 |
| Temporal | 0.752 | 0.957 | 0.842 |

The model maintained similar F1 under chronological evaluation, while ROC-AUC and PR-AUC dropped slightly. This suggests that the model generalizes reasonably over time, but ranking quality still shifts as platform behavior changes.

### Visual Results

> Replace or supplement these with polished screenshots before publishing.

| Artifact | Preview |
|---|---|
| Methodology Diagram | `figures/methodology_diagram.png` |
| ROC Curves | `figures/preview_roc_curves.png` |
| Precision-Recall Curves | `figures/preview_pr_curves.png` |
| Feature Importance | `figures/feature_importance.png` |
| Cross-Country Heatmap | `figures/novelty_C_heatmap.png` |
| FedProx Comparison | `figures/novelty_E_fedprox.png` |
| Stacking Comparison | `figures/novelty_F_stacking.png` |

---

## Challenges & Engineering Decisions

### 1. Preventing Target Leakage

YouTube trending data includes repeated daily rows. A naive model could accidentally learn future engagement signals. To reduce this risk, the pipeline:

- Uses first-trending-day records as the primary feature snapshot.
- Uses maximum views only for target construction.
- Separates pre-publication experiments from preview-feature experiments.
- Computes channel prior from earlier trending appearances only.

### 2. Handling Severe Class Imbalance

Only about 10% of videos are viral. Accuracy alone would be misleading, so the project prioritizes:

- F1-score
- Recall
- PR-AUC
- Cost-sensitive evaluation

This is why SMOTE, undersampling, and class-weighted/cost-sensitive models are included.

### 3. Comparing Prediction Settings Fairly

The project separates:

- **Pre-publication prediction:** useful before a campaign launches.
- **Preview prediction:** useful once early engagement data is available.
- **Temporal validation:** useful for real deployment expectations.
- **Cross-country transfer:** useful when deploying into new markets.

### 4. Balancing Interpretability and Performance

The system includes both interpretable models and stronger ensemble methods:

- Logistic Regression for transparent baselines
- Random Forest and XGBoost for higher performance
- Feature importance charts for model inspection
- Stacking for model diversity

### 5. Privacy-Aware Multi-Market Learning

FedProx is included to simulate a scenario where each country acts as a separate client. This is relevant when raw market data cannot be centralized but global learning is still desirable.

---

## Repository Structure

```text
cnetproject/
|-- dashboard/
|   `-- index.html
|-- figures/
|   |-- eda_class_balance.png
|   |-- eda_views_dist.png
|   |-- methodology_diagram.png
|   |-- preview_roc_curves.png
|   |-- preview_pr_curves.png
|   |-- feature_importance.png
|   |-- novelty_C_heatmap.png
|   |-- novelty_E_fedprox.png
|   `-- novelty_F_stacking.png
|-- src/
|   |-- __init__.py
|   |-- config.py
|   |-- data_loader.py
|   |-- eda.py
|   |-- evaluate.py
|   |-- experiments.py
|   |-- features.py
|   |-- fedprox.py
|   |-- inspect_data.py
|   |-- modeling.py
|   |-- run_all.py
|   |-- target.py
|   `-- visualize.py
|-- eda_summary.json
|-- results_summary.csv
|-- Final_Report.docx
|-- requirements.txt
`-- README.md
```

> **Dataset Note:** The raw YouTube CSV/JSON files are expected in a local `data/` directory. They are not currently shown in this repository snapshot.

Expected data layout:

```text
data/
|-- USvideos.csv
|-- GBvideos.csv
|-- CAvideos.csv
|-- US_category_id.json
|-- GB_category_id.json
`-- CA_category_id.json
```

---

## Installation & Setup

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd cnetproject
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the Dataset

Create a `data/` directory and add the YouTube Trending files:

```text
USvideos.csv
GBvideos.csv
CAvideos.csv
US_category_id.json
GB_category_id.json
CA_category_id.json
```

---

## Usage

### Run Exploratory Data Analysis

```bash
python -m src.eda
```

### Run Model Experiments

```bash
python -m src.experiments
```

### Generate Figures and Dashboard

```bash
python -m src.visualize
```

### Run the Full Pipeline

```bash
python -m src.run_all
```

> `src.run_all` is designed as the one-shot orchestrator for EDA, experiments, visualizations, and report generation. If your local copy does not include the report-generation module, run `src.eda`, `src.experiments`, and `src.visualize` individually.

### View Existing Outputs

- Dashboard: `dashboard/index.html`
- Model summary: `results_summary.csv`
- EDA summary: `eda_summary.json`
- Final report: `Final_Report.docx`
- Figures: `figures/`

---

## Future Improvements

- Deploy the best model behind a FastAPI inference service.
- Add a Streamlit or React dashboard for interactive scenario analysis.
- Track experiment metadata with MLflow or Weights & Biases.
- Add SHAP explanations for local and global interpretability.
- Tune XGBoost and stacking models with Bayesian optimization.
- Add transformer-based title/description embeddings.
- Expand country coverage beyond US, GB, and CA.
- Evaluate newer YouTube datasets to measure long-term drift.
- Add CI checks for linting, testing, and reproducible pipeline execution.
- Package the pipeline with Docker for easier deployment.

---

## Author

Hanzlah Hassan
AI Engineer | Machine Learning | Computer Vision | NLP | Automation | Software Engineering

This project was designed as a professional AI portfolio system demonstrating:

- End-to-end machine learning engineering
- Real-world dataset preparation
- Leakage-aware experimentation
- Model benchmarking and evaluation
- Cross-market generalization analysis
- Dashboard/report generation

---

## Contact

| Platform | Link |
|---|---|
| GitHub | `https://github.com/Hanzlah-Hassan34` |
| LinkedIn | `https://www.linkedin.com/in/hanzlah-hassan` |
| Email | `hanzlahhassan3434@gmail.com` |



