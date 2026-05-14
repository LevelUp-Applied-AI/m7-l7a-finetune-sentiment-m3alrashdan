# Adversarial Evaluation Analysis

## Per-hypothesis accuracy

| Hypothesis category | Correct | Total | Accuracy |
|---|---|---|---|
| negation | 3 | 6 | 0.500 |
| lexical_trigger | 1 | 7 | 0.143 |
| domain_shift | 3 | 7 | 0.429 |
| length_extreme | 2 | 6 | 0.333 |
| sarcasm | 1 | 6 | 0.167 |
| other | 3 | 3 | 1.000 |

Overall accuracy was 13/35 = 0.371 on this adversarial set.

## Confirmed hypotheses

The lexical-trigger hypothesis was strongly confirmed. Row 9, "Great job making login fail every single morning," was expected negative but predicted positive with probability 0.912. Row 10 was also expected negative but predicted positive with probability 0.914 because the sentence starts with "Beautiful interface" even though it complains about waiting forever. Row 13 repeated the pattern: "perfect" pushed the model to positive with probability 0.765 despite "fewer working buttons."

Sarcasm was also a clear failure mode. Row 27, "Fantastic, another update that deletes my settings," was predicted positive with probability 0.854. Row 30, "Love how the app waits until checkout to crash," was predicted positive with probability 0.777. Row 32, "Wonderful, it finally loads after only three tries," was predicted positive with probability 0.841. These are not low-confidence misses; the model often treats the surface praise as the decision signal.

Length extremes partially confirmed the hypothesis. Very short examples were brittle: row 21 "Works now." was expected positive but predicted neutral, row 22 "Still broken." was expected negative but predicted neutral, and row 23 "Meh" was expected neutral but predicted negative. The model seems to need more surrounding app-review context than these tiny inputs provide.

## Refuted hypotheses

Negation was less uniformly bad than expected. It correctly labeled row 1, "did not improve battery life," as negative with probability 0.783 and row 4, "would not recommend," as negative with probability 0.866. It also correctly labeled row 8, "not bad but still feels unfinished," as neutral with probability 0.790. The failures were concentrated in negation that should create a positive label, such as row 6 "does not crash anymore" and row 7 "not unhappy," both predicted neutral.

The `other` mixed-sentiment category was fully correct. Rows 33, 34, and 35 were all expected neutral and predicted neutral, even though each had both positive and negative clauses. That refutes my expectation that the classifier would simply latch onto the strongest positive or negative phrase in mixed app reviews.

Domain shift was also not a total collapse. It correctly predicted neutral for row 3 about a sports championship, row 15 about soup, and row 17 about a committee hearing. The model failed on other out-of-domain rows, but it did show some ability to treat clearly non-review prose as neutral.

## What the results reveal about the decision boundary

The decision boundary appears highly sensitive to local sentiment cue words when the sentence contains sarcasm or polarity-flipping context. Words like "great," "beautiful," "love," "fantastic," and "wonderful" often pushed the prediction positive even when the full sentence described failures, ads, removed features, or crashes. That suggests the model learned useful app-review correlations, but it does not reliably model pragmatic meaning when surface sentiment and intended sentiment disagree.

The boundary around neutral is different. Neutral is used when the model sees mixed evidence or insufficient context: rows 33-35 show that mixed app-specific clauses can land correctly in neutral, while rows 21 and 22 show that very short positive or negative reviews can also be pulled into neutral. This means neutral is acting partly as a real mixed-sentiment class and partly as an uncertainty bucket.

The negation results are more nuanced than a simple "misses negation" story. The model handled common negative constructions like "not improve" and "not recommend," but it struggled when negation should reverse a negative cue into a positive meaning, such as "does not crash anymore." In production, I would treat sarcastic praise, flipped lexical triggers, and short reviews as high-risk slices for additional evaluation or abstention.
