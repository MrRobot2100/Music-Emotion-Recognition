# Music Emotion Recognition - End-to-End ML Pipeline 🎵🧠

## Overview

This project is a full machine learning pipeline that predicts the **emotion of a song** from its **audio**, **lyrics**,
**album cover** and **metadata**, developed in **Python** for the *Feature Engineering for Machine Learning* course
(ECAC) at the University of Coimbra. Each song is classified into one of the four quadrants of Russell's model of
emotion: **Q1** (happy, energetic), **Q2** (tense, angry), **Q3** (sad, calm) and **Q4** (calm, peaceful).

The data is the **MERGE Bimodal** dataset, extended with album covers and **deliberately damaged** for the course:
duplicated rows, missing values, impossible values, injected outliers and subsampled classes. The pipeline goes from
the raw damaged files to a deployed **Streamlit** application, with every decision justified by an honest,
artist-disjoint evaluation. The classifier is a **k-Nearest Neighbours** model on top of engineered features and
pre-trained embeddings.

Group project by **José Pedro**, **Francisco Bernardo** and **André Teixeira**.

## 📊 Results

| | macro F1 | accuracy |
|---|---|---|
| Majority class (always Q1) | 0.14 | 0.39 |
| Baseline kNN (raw numeric metadata) | 0.31 | 0.39 |
| **Final pipeline, validation** (nested CV, artist-disjoint) | **0.68** | 0.77 |
| **Final pipeline, test** (409 held-out songs, used once) | **0.63** [0.58; 0.68] | **0.73** |

- **Audio carries arousal, lyrics carry valence:** shuffling the audio embedding drops macro F1 by 0.33, the lyrics
  embedding by 0.08 and the cover embedding by only 0.04.
- **The hard pair is Q3 ↔ Q4:** calm songs sound alike, and only the meaning of the lyrics separates sad from peaceful.

## ⚙️ Key Features

### Data Cleaning & Quality

- **Duplicates:** identical rows, the same recording under different IDs, and covers/remixes, compared through four
  kinds of evidence (identifiers, artist and title, lyrics and audio).
- **Missing Values:** the mechanism of each column (MCAR / MAR / MNAR) is inferred from the data with permutation
  tests, and each column gets its own imputation method.
- **Errors vs Outliers:** impossible values are caught by rules (sentinels, future dates, cross-column checks), while
  rare values are compared with z-score, MAD and Tukey's fences, plus k-means and DBSCAN. Outliers are repaired, not
  deleted, so true extremes survive.
- **Cleaning Evaluated Against Ground Truth:** every detector is scored as a classifier against the log of injected
  defects (precision/recall per defect family).

### Features & Representations

- **Engineered Features (~50):** audio (rhythm, dynamics, tone colour, harmony), lyrics (vocabulary richness with
  MATTR, repetition/compression, first person, negation), covers (brightness, saturation, warm colours, edges,
  entropy, symmetry) and cleaned metadata. Each one is documented with the emotion axis it should inform and checked
  with Spearman correlation on the training songs.
- **Pre-trained Embeddings (frozen):** **CNN14** (AudioSet) for audio, **MiniLM** (Sentence-Transformers) for lyrics,
  **ResNet-50** (ImageNet) for covers. A content-hash cache (SHA-256) avoids recomputing them and keeps the file path
  (which contains the label) out of the features.
- **Tag Encoding:** genre and style lists become multi-hot vectors learned only on training folds. Mood and theme tags
  were identified as **target leakage** and removed.

### Selection, Reduction & Experiments

- **Feature Selection:** filter (ANOVA F), wrapper (sequential forward selection) and embedded (L1 logistic
  regression, random forest) methods compared, with their cost.
- **Dimensionality Reduction:** PCA vs LDA, motivated by the concentration of distances in high dimensions.
- **Representation × Treatment Grid:** engineered vs learned vs both, crossed with selection vs PCA vs LDA, at 3, 10,
  20 and 40 dimensions. Winner: **both representations + LDA to 3 dimensions**.
- **Class Balancing:** SMOTE, prior correction and a ceiling with the removed songs restored. Also shows how SMOTE
  applied before the split inflates the score (+0.055).

### Honest Evaluation

- **Nested Cross-Validation:** every hyperparameter (k, distance, weighting) is chosen inside each fold.
- **Artist-Disjoint Folds:** all songs of an artist stay in the same fold (`StratifiedGroupKFold`), so the score
  reflects new artists, which is what the app will face.
- **Leak-Free Pipeline:** imputation, scaling, vocabularies, selection and reduction live inside a scikit-learn
  `Pipeline`; the test partition is touched exactly once.
- **Interpretation:** grouped permutation importance computed out-of-fold, and individual predictions explained
  through their nearest neighbours.

### Deployment

- **Streamlit App:** upload an MP3, a lyrics file and a cover, type the metadata, and get the predicted quadrant with
  per-class probabilities.
- **Same Code, Same Predictions:** the app and the notebooks call the same feature functions and the same fitted
  pipeline; all 409 test songs give identical predictions in both.
- **Robust to Missing Inputs:** a missing field is imputed with the training median instead of refusing the song.

## 🛠️ Tech Stack

- **Language:** Python 3.12
- **Libraries:** scikit-learn, pandas, NumPy, SciPy, imbalanced-learn, PyTorch, torchvision, librosa,
  sentence-transformers, Pillow, Matplotlib, Seaborn, Streamlit, Jupyter
- **Tools:** Git, Conda, VS Code
- **Concepts:** Data Cleaning, Missing-Data Mechanisms, Outlier Detection, Feature Engineering, Transfer Learning
  (Embeddings), Feature Selection, PCA/LDA, kNN, Nested Cross-Validation, Group K-Fold, Class Imbalance (SMOTE),
  Permutation Importance, Data Leakage, Model Deployment.

## 🚀 How to Run

> The dataset (≈1 GB of audio, lyrics and covers) is **not included** in this repository. The notebooks and the app
> expect it in a `dataset/` folder at the root of the project (see [`docs/INSTRUCOES.md`](docs/INSTRUCOES.md),
> in Portuguese).

### 1. Install

```bash
conda create -n ecac python=3.12 -y
conda activate ecac
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 2. Run the Notebooks

Open the notebooks in order (`01_…` to `16_…`) and run them top to bottom. The numbers follow the sections of the
project: data understanding (01–03), cleaning (04), classes (05), evaluation of the cleaning (06), baseline and
validation protocol (07–09), representations (10), selection (11), grid (12), balancing (13), final model and test
(14), interpretation (15) and deployment (16).

### 3. Train and Start the App

```bash
cd base_app
python student_pipeline.py      # trains the final pipeline and saves model.joblib
streamlit run app.py
```

Then open **http://localhost:8501**.

## 📄 Documentation

- [`14_final.ipynb`](14_final.ipynb) - summary of the five experiments, final pipeline and test results
- [`12_grelha.ipynb`](12_grelha.ipynb) - representation × treatment grid
- [`15_interpretacao_ze.ipynb`](15_interpretacao_ze.ipynb) - what the model uses and why it fails
- [`base_app/student_pipeline.py`](base_app/student_pipeline.py) - the deployed pipeline
- [`docs/INSTRUCOES.md`](docs/INSTRUCOES.md) - setup notes and file ownership (Portuguese)

The notebooks are written in Portuguese.

## 👥 Authors

- **José Pedro** - missing values, errors and outliers; engineered features for metadata, lyrics and covers; tag
  encoding; feature selection and transformation; model interpretation
- **Francisco Bernardo** - data understanding, duplicates, cleaned dataset; baseline and validation protocol;
  preprocessing experiment; representation grid; final model, test and deployment
- **André Teixeira** - exploratory analysis, media inspection, evaluation of the cleaning against ground truth;
  audio features; pre-trained embeddings; class balancing

## 📚 Acknowledgements

- Dataset: P. L. Louro *et al.*, "MERGE: A Bimodal Audio-Lyrics Dataset for Static Music Emotion Recognition",
  *IEEE Transactions on Affective Computing*, 2026.
- The base Streamlit app (`base_app/app.py`, `contract.py`) and the pre-trained extractors (`base_app/ecac_extractors/`)
  were provided by the course teaching staff.
