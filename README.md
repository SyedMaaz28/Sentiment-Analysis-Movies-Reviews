# Sentiment-Analysis-of-Movie-Reviews

This notebook classifies movie reviews as positive or negative using review text and associated movie metadata. It joins the review records with movie details by `movieid`, explores and cleans the data, builds sparse text and numerical features, compares classifiers, and generates a Kaggle submission.

## Repository contents

- [Sentiment Prediction on Movie reviews.ipynb](Sentiment%20Prediction%20on%20Movie%20reviews.ipynb): exploratory analysis, feature engineering, model training, tuning and prediction.
- `train.csv`, `test.csv`, `movies.csv`: the training reviews, held-out competition reviews and movie metadata used by the notebook.
- `requirements.txt`: the analysis and modeling dependencies. The notebook also includes a profiling step using `ydata-profiling`.

## Running the notebook

The original notebook was written for Kaggle and reads the CSVs from `/kaggle/input/sentiment-prediction-on-movie-reviews/`. Attach the corresponding dataset when running on Kaggle. For a local run, clone this repository, open a terminal in the project directory, and install the listed dependencies in an isolated Python environment with:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt jupyter
jupyter notebook "Sentiment Prediction on Movie reviews.ipynb"
```

Before running the cells locally, replace the three initial `pd.read_csv` paths with the checked-in filenames (`train.csv`, `test.csv`, `movies.csv`). Run the notebook in order. The final cell writes `submission.csv` with an `id` index and a `sentiment` column. The requirements are unpinned, so a fresh environment may need dependency compatibility adjustments. Local execution has not been re-verified.

## Modeling workflow

1. Explore and clean the input data; impute missing movie metadata and merge the review and movie tables.
2. Engineer features, including TF-IDF text vectors for review text (1–3 grams), movie and reviewer identifiers, scaled numerical features and a weighted genre feature.
3. Compare Logistic Regression, Multinomial Naive Bayes and Linear SVC. The notebook uses a stratified 80/20 split and grid searches scored with macro F1.
4. Generate predictions for the competition test file using the selected model.

## Recorded model comparison

The following are the original notebook's recorded submission scores (not newly reproduced validation metrics):

| Model | Recorded score |
| --- | ---: |
| Logistic Regression | 0.84474 |
| Multinomial Naive Bayes | 0.82351 |
| Linear SVC | 0.847 (rounded in the original README) |

**Selected model:** Linear SVC.

## Evaluation limitations

The notebook calculates the label-dependent genre weights on the full training data before splitting, and the grid searches use features transformed before cross-validation. This can leak validation-fold information and make offline estimates optimistic. For a stricter evaluation, compute all learned preprocessing and label-derived features within each training fold, then evaluate on data never used to fit the feature transforms or the classifier. The documented scores are historical; no new model training or benchmark was performed in this documentation update.
