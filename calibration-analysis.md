# Calibration Analysis

## Reliability diagram interpretation

The saved diagram (`figures/reliability-diagram.png`) shows a mostly over-confident model on the independent holdout set (`data/app_reviews_eval.csv`). The largest non-empty buckets all sit below the perfect-calibration diagonal. The 0.4-0.5 confidence bucket had accuracy 0.374 over 107 examples, with average confidence 0.473. The 0.5-0.6 bucket had accuracy 0.487 over 347 examples, with average confidence 0.551. The 0.7-0.8 bucket had accuracy 0.594 over 340 examples, with average confidence 0.750, which is a clear over-confidence gap.

The highest confidence bucket is better, but still over-confident: the 0.9-1.0 bucket had accuracy 0.867 over 413 examples, while its average confidence was 0.938. The only under-confident bucket was 0.3-0.4, where accuracy was 1.000, but that bucket had only 2 examples, so I would not treat it as a meaningful production pattern.

## Expected Calibration Error

ECE was 0.0998 with 10 equal-width confidence buckets. This means the model's predicted confidence differs from empirical accuracy by about 10 percentage points on average after weighting by bucket size.

For production use, that is a meaningful trust gap. The model can still be useful as a sentiment classifier, since holdout accuracy was 0.640 and macro-F1 was 0.641, but its raw probabilities should not be presented as calibrated probabilities. A 0.75 confidence score should not be interpreted as "about 75% likely to be correct" for this model, because that bucket was correct only 59.4% of the time.

## A specific calibration pattern

The strongest pattern is over-confidence near class boundaries, especially for neutral sentiment. The train and holdout label distributions are close to balanced, so this does not look like majority-class over-confidence. Instead, the neutral class is much less reliable: predicted neutral examples had accuracy 0.483 with average confidence 0.639. By comparison, predicted negative examples had accuracy 0.748 with average confidence 0.828, and predicted positive examples had accuracy 0.705 with average confidence 0.761.

This likely arose because app-review sentiment has fuzzy boundaries around neutral reviews. Short reviews, feature requests, bug reports without strong emotion, and mixed statements can sit between negative and neutral or between neutral and positive. Fine-tuning optimized cross-entropy for class accuracy, not calibrated confidence, so the model learned to make forced three-way decisions even when the text was ambiguous.

## A proposed engineering action

I would not ship the raw softmax scores directly. First, I would fit temperature scaling on a validation set and report the post-calibration ECE before exposing confidence scores. Second, I would add threshold-based abstention for low and mid confidence predictions: predictions below 0.8 should be routed to a fallback path such as human review, "mixed/uncertain sentiment", or a lower-stakes aggregate-only workflow. This threshold is justified by the diagram because the 0.4-0.8 buckets contain 1,127 examples and are consistently over-confident.

I would also collect more labeled examples around neutral boundaries, especially cases the model predicts as neutral with 0.5-0.8 confidence. That slice is both common and unreliable, so targeted data collection should improve the most production-relevant calibration failure.
