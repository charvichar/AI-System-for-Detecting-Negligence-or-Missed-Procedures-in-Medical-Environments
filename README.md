# AI System for Detecting Negligence in Medical Environments

> \*\*Enhancing Patient Safety through Real-Time Surveillance by Leveraging Computer Vision and Machine Learning to Detect Procedural Lapses\*\*

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-yellowgreen?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)


\---

## Overview

Medical negligence and missed procedures remain a persistent challenge in healthcare settings. Manual monitoring systems are inconsistent, fatigue-prone, and fail to provide real-time corrective action. This project addresses that gap by applying **data science, statistical analysis, and AI-driven insights** to hand hygiene compliance data — a foundational step toward building a fully automated, computer-vision-based procedural monitoring system.

Using a structured dataset of 852 hand hygiene observations, we perform rigorous **feature engineering, descriptive analytics, and hypothesis testing** to identify behavioral patterns that differentiate compliant from non-compliant sessions.

\---

## Objective

* Detect patterns indicative of **missed or incomplete hand hygiene procedures**
* Statistically validate features (movement count, accessories, duration, balance) as predictors of compliance
* Lay the analytical foundation for a **real-time AI surveillance system** deployable in hospital environments
* Support evidence-based policy improvements in clinical hygiene protocols

\---

## Dataset

|Attribute|Details|
|-|-|
|**Source**|[Zenodo Hand Hygiene Dataset](https://zenodo.org/records/4537209)|
|**Records**|852 hand hygiene video episode observations|
|**Features**|22 total (15 numerical, 6 categorical)|
|**Missing Values**|< 0.5% (negligible)|
|**Target Variable**|`compliance\_level` (Full / Partial)|

### Key Features

|Feature|Type|Description|
|-|-|-|
|`compliance\_level`|Categorical|Full or Partial compliance classification|
|`washing\_ratio`|Continuous|Proportion of total duration spent washing|
|`efficiency\_score`|Continuous|Composite score of washing quality|
|`movements\_total`|Continuous|Total hand movements recorded|
|`distinct\_movements`|Continuous|Count of unique movement types performed|
|`accessory\_present`|Binary|Whether rings/armbands/long nails were present|
|`washing\_duration`|Continuous|Duration of active handwashing (seconds)|
|`total\_duration`|Continuous|Total session duration (seconds)|
|`balance`|Continuous|Distribution balance of hand movements|
|`mov\_mean`, `mov\_std`|Continuous|Statistical descriptors of movement patterns|

\---

## Methodology

### 1\. Data Processing Pipeline

```
Raw Input (.mp4 + JSON + CSV)
        ↓
Feature Extraction (Python — JSON parsing, CSV aggregation)
        ↓
Feature Engineering (compliance\_level, washing\_ratio, efficiency\_score, balance, etc.)
        ↓
Analysis-Ready Dataset (enriched CSV)
```

### 2\. Descriptive Analytics

* Distribution analysis of compliance levels, washing ratios, and efficiency scores
* Correlation heatmap of top 10 features
* Scatter plots and box plots for key variable relationships

### 3\. Hypothesis Testing

|#|Hypothesis|Test Used|Result|
|-|-|-|-|
|H1|Distinct movements → higher efficiency|Pearson Correlation|Reject H₀ (r = -0.09, p = 0.007) — negative relationship|
|H2|Accessories reduce handwashing efficiency|Independent Samples Z-Test|Reject H₀ (z = -2.38, p = 0.009) — significant reduction|
|H3|Annotator group \& compliance level affect washing duration|Two-Way ANOVA|Reject H₀ for both main effects; interaction not significant|
|H4|Balance predicts compliance (controlling for washing time)|Logistic Regression|Fail to reject H₀ (p = 0.9995) — no independent effect|

\---

## Technologies Used

|Category|Tools|
|-|-|
|**Language**|Python 3.9+|
|**Data Manipulation**|pandas, numpy|
|**Visualization**|matplotlib, seaborn|
|**Statistical Testing**|scipy, statsmodels|
|**Machine Learning**|scikit-learn|
|**Development Environment**|Jupyter Notebook|
|**Version Control**|Git, GitHub|

\---

## Project Structure

```
ai-medical-negligence-detection/
│
├── data/
│   ├── raw/                        # Original dataset files (CSV, JSON)
│   └── processed/                  # Cleaned and feature-engineered datasets
│
├── notebooks/
│   ├── 01\_data\_preprocessing.ipynb         # ETL pipeline \& feature engineering
│   ├── 02\_descriptive\_analytics.ipynb      # EDA, distributions, correlations
│   ├── 03\_hypothesis\_1\_pearson.ipynb       # H1: Movements vs Efficiency
│   ├── 04\_hypothesis\_2\_ztest.ipynb         # H2: Accessories vs Efficiency
│   ├── 05\_hypothesis\_3\_anova.ipynb         # H3: Annotators \& Compliance vs Duration
│   └── 06\_hypothesis\_4\_logistic.ipynb      # H4: Balance vs Compliance
│
├── src/
│   ├── data\_processing.py          # Feature extraction \& ETL functions
│   ├── visualization.py            # Reusable plotting utilities
│   └── statistical\_tests.py        # Hypothesis testing functions
│
├── reports/
│   └── figures/                    # Exported plots and charts
│
├── requirements.txt
├── .gitignore
└── README.md
```

\---

## Key Results

|Finding|Insight|
|-|-|
|**Movement ≠ Efficiency**|More distinct movements slightly *reduce* efficiency (r = -0.09), suggesting redundant steps hurt quality|
|**Accessories Reduce Compliance**|Presence of rings/armbands significantly lowers handwashing efficiency (z = -2.38)|
|**Duration Drives Compliance**|Full compliance sessions are consistently longer; annotator count also significantly affects duration|
|**Balance is Not Predictive**|After controlling for washing time, movement balance adds no predictive value for compliance|
|**High Compliance Rate**|99.7% of sessions are classified as compliant, but mostly *Partial* — indicating a quality gap|

\---

## Future Scope

* **Real-Time Computer Vision Model** — Deploy a live YOLOv8 / MediaPipe-based system to detect missed hand hygiene steps frame-by-frame
* **GenAI-Powered Reporting** — Use LLMs to auto-generate compliance summaries and personalized feedback for staff
* **Multimodal Integration** — Fuse video, depth sensor, and EHR data for richer compliance context
* **Expand to Other Procedures** — Extend the pipeline to surgical prep, PPE usage, and medication administration monitoring
* **Edge Deployment** — Optimize models for on-device inference (e.g., NVIDIA Jetson, Raspberry Pi)

\---

## References

1. Lindroth, H., et al. (2024). Applied artificial intelligence in healthcare: a review of computer vision technology application in hospital settings. *Journal of Imaging, 10*(4), 81.
2. Singh, A., et al. (2020). Automatic detection of hand hygiene using computer vision technology. *JAMIA, 27*(8), 1316–1320.
3. Xie, T., Tian, J., \& Ma, L. (2022). A vision-based hand hygiene monitoring approach using self-attention convolutional neural network. *Biomedical Signal Processing and Control, 76*, 103651.
4. Wang, C., et al. (2022). A system for computational assessment of hand hygiene techniques. *Journal of Medical Systems, 46*(6), 36.

\---

## 

