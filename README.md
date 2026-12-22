# Beyond the Stars | Perfume Reviews Sentiment Analysis

Classifying Arabic Google Play reviews of five perfume store apps as positive, neutral, or negative. University team project, King Saud University (IT362).

## Data

We collected 2,642 reviews of Arabian Oud, Deraah, AlRehab, IBRAQ, and AlDakheelOud. Labels come from the star rating: 1 to 2 is negative, 3 is neutral, and 4 to 5 is positive. The split is 2,114 reviews for training and 528 for testing, with no review text in both.

## Results

| Model | Accuracy | Macro F1 |
|---|---|---|
| Logistic Regression (baseline) | 45.5% | 0.433 |
| Naive Bayes | 90.7% | 0.600 |
| **Linear SVM (C=1)** | **91.7%** | **0.658** |
| Linear SVM (C=0.1, tuned) | 90.9% | 0.652 |

All models use the same TF-IDF features and test set. Macro F1 counts the three classes equally.

## What we found

- 66.6% of reviews are positive, 31.7% are negative, and only 1.7% are neutral.
- Reviews that mention service or delivery are the most likely to be negative: 7.8 and 6.6 times the odds of a 1 to 2 star rating, within the same store. This is an association, not proof of cause.

## Limits

- The SVM found only 1 of the 9 neutral test reviews, because neutral examples are rare.
- Labels come from stars, not from people reading the reviews.
- IBRAQ makes up 1,000 of the reviews, and AlRehab only 42.

## Run it

```bash
pip install -r requirements.txt
python compare_models.py data
```

The `data` folder needs `train_shared.csv` and `test_shared.csv`, each with the columns `review_clean` and `rating`.

## Team

Raghad Alharbi, Ghadi Altamimi, Lina Alodhaybi, Aliyah Albelaihi, Reema Aldosari. Supervised by Entisaar Almuslem.
