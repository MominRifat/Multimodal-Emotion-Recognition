| Model | Mode | Trainable params (M) | CV Accuracy (%) | CV Macro-F1 (%) | Test Accuracy (%) | Test Macro-F1 (%) | Test Precision (%) | Test Recall (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Text only (Bangla-BERT) | text_only | 1.65 | 72.80 ± 2.14 | 72.76 ± 2.18 | 71.67 | 71.68 | 71.70 | 71.67 |
| Audio only (Wav2Vec2) | audio_only | 1.65 | 75.99 ± 0.76 | 75.96 ± 0.73 | 75.71 | 75.66 | 75.79 | 75.71 |
| Concatenation fusion | concat_fusion | 2.04 | 79.61 ± 2.32 | 79.61 ± 2.33 | 77.77 | 77.74 | 77.75 | 77.77 |
| Late fusion | late_fusion | 2.11 | 77.27 ± 2.00 | 77.26 ± 1.97 | 75.32 | 75.25 | 75.73 | 75.32 |
| Cross-attention fusion (proposed) | full_model | 11.49 | 77.61 ± 1.78 | 77.59 ± 1.74 | 76.00 | 75.91 | 76.74 | 76.00 |
