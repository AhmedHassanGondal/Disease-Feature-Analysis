# 🧬 Disease Feature Analysis

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)

Feature engineering and similarity analysis of a disease–symptom dataset. The
project compares **TF-IDF** and **one-hot** representations of clinical features,
visualises them with dimensionality reduction (**PCA** / **Truncated SVD**), and
benchmarks simple classifiers (**KNN**, **Logistic Regression**) under
Leave-One-Out evaluation — with an honest read on what is and isn't learnable
from the data.

## 🔍 What it does

1. **Feature extraction** — builds TF-IDF vectors and one-hot encodings from
   disease symptom/feature fields.
2. **Dimensionality reduction & visualisation** — projects both representations
   with PCA and SVD to inspect how diseases cluster.
3. **Modelling** — trains KNN (cosine, k=5) and Logistic Regression and evaluates
   with Leave-One-Out cross-validation.
4. **Interactive app** — a Streamlit dashboard to explore the features and
   visualisations.

## 📈 Key findings

The dataset has effectively **one sample per disease**, which makes conventional
classification ill-posed (Leave-One-Out leaves no same-class example). The
analysis therefore reframes the problem as **similarity-based disease profiling**
rather than classification:

- TF-IDF with 500 features produced tighter, more interpretable clusters than
  one-hot encoding.
- KNN (k=5, cosine) on TF-IDF is recommended as a **similarity / nearest-neighbour
  baseline**, not a classifier.
- Disease clusters align with medical categories, suggesting value for
  similarity-based diagnostic support.

See [`model_summary_and_recommendations.md`](model_summary_and_recommendations.md)
and [`disease_classification_blog.md`](disease_classification_blog.md) for the
full write-up.

## 🗂️ Repository structure

```
Disease-Feature-Analysis/
├── Disease_Feature_Analysis.py        # End-to-end analysis script
├── streamlit_app.py                   # Interactive Streamlit dashboard
├── medical_data.csv                   # Raw medical data
├── disease_features.csv               # Disease feature table
├── encoded_output2.csv                # Encoded features
├── model_results_loo.csv              # Leave-One-Out results
├── *_pca_vis.png / *_svd_vis.png      # PCA/SVD visualisations (TF-IDF & one-hot)
├── *_performance_comparison.png       # Model comparison plots
├── model_summary_and_recommendations.md
├── disease_classification_blog.md
└── critical_analysis.txt
```

## 🚀 Run it

```bash
pip install pandas numpy scikit-learn matplotlib seaborn scipy streamlit

# Reproduce the analysis and figures
python Disease_Feature_Analysis.py

# Or explore interactively
streamlit run streamlit_app.py
```

## 🖼️ Sample visualisations

| TF-IDF (PCA) | KNN performance |
| ------------ | --------------- |
| ![TF-IDF PCA](tfidf_pca_vis.png) | ![KNN](knn_performance_comparison.png) |

## 🧰 Tech stack

Python · pandas · NumPy · scikit-learn (TF-IDF, PCA, TruncatedSVD, KNN,
LogisticRegression) · Matplotlib · Seaborn · Streamlit
