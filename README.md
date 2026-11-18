# Statistical Machine Learning: Human Activity Recognition

## Project overview

Build and evaluate a human-activity-recognition pipeline using the WISDM v1.1
smartphone accelerometer dataset. The project uses three sensor axes and six
activities. It emphasizes sound experimental design: windowing within
participant/activity segments, participant-disjoint train/validation/test
partitions, interpretable features, and macro-F1 alongside accuracy.

The project is organized as seven stages plus one bonus stage:

1. Dataset exploration, windowing, the subject-wise split and two simple baselines.
2. Feature engineering, correlation, covariance and PCA.
3. Gaussian generative models and Bayesian classification.
4. Logistic regression and the decision boundary.
5. Gaussian mixture models, EM and BIC.
6. Sequences: Markov chain, forward, smoothing and Viterbi.
7. A 1-D CNN on raw windows, with the architecture given in the assignment.
8. Bonus: mobile deployment of the trained model.

The release contains the stages listed below. Reference implementations of the
models themselves are not published; you write them as the assignments require.

## Released stages

- PT1
- PT2
- PT3
- PT4
- PT5
- PT6
- PT7
- PT8

## Dashboard

The dashboard is a companion deliverable developed incrementally. Start with
dataset summaries and signal visualizations, then add feature and PCA views.
A hosted version is expected after PT2; later stages can add model comparisons.
The dashboard should load cached or precomputed results rather than retrain
models whenever a visitor opens the app.

## Repository layout

- Sol/notebooks/PTn/PTn_student.ipynb
- Sol/assignments/PTn_assignment.md
- Sol/assignments/FAQ.md (dataset counts, setup questions)
- Sol/src/har/: shared data, feature, split and plotting utilities
- Sol/configs/split_v1.json: frozen subject-wise split
- data/raw/: location for the WISDM raw file (not included)
- requirements.txt

## Setup

Use Python 3.10 or later.

    python -m venv .venv
    # Windows: .venv\Scripts\Activate.ps1
    # Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt

Place WISDM_ar_v1.1_raw.txt at data/raw/WISDM_ar_v1.1_raw.txt.
The dataset is not redistributed here. Do not commit raw data or
participant-level recordings to GitHub.

## Evaluation principles

- Keep windows within their original participant/activity segments.
- Use the frozen subject-wise split; do not modify Sol/configs/split_v1.json.
- Do not use the test partition for model selection.
- Report accuracy, macro-F1, per-class metrics and confusion matrices.
- Distinguish independent window classification from temporal decoding.
- Complete TODO cells and answer the analytical questions.
- The bonus stage (PT8) is optional and earns extra credit only.
