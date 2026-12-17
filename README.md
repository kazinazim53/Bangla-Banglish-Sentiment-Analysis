# Bangla and Banglish Sentiment Analysis

Cross-script robustness of classical and transformer models for three-class sentiment classification (negative, neutral, positive).

**Course:** Artificial Intelligence Laboratory (Text Domain), Group Gr-02
**Institution:** Department of Computer and Communication Engineering, International Islamic University Chittagong (IIUC)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/YOUR_REPO/blob/main/Bangla_Banglish_Sentiment_AI_Lab.ipynb)

> Replace `YOUR_USERNAME` and `YOUR_REPO` in the badge link above with your GitHub username and repository name.

## Overview

Banglish (Bangla written in Latin letters, for example `khub bhalo laglo`) is widely used on social media, but existing Bangla sentiment datasets contain almost only Bangla script. This project asks:

1. How well do classical (TF-IDF) and transformer (BanglaBERT) models classify noisy Bangla sentiment?
2. How much does performance drop when the same test sentences are written in Banglish?
3. Does training with synthetic Banglish recover performance without hurting Bangla performance?

## Dataset

- **Name:** SentNoB (Sentiment Analysis on Noisy Bangla Texts), Islam et al., 2021
- **Source:** Hugging Face, `sustcsenlp/bn_sentiment_noisy_dataset` (downloaded automatically by the notebook)
- **Size:** 14,869 unique samples (14,866 after cleaning); classes: positive 6,103, negative 5,340, neutral 3,426
- **Finding:** 14,863 of 14,869 samples are in Bangla script and none are Banglish, so Banglish data was generated synthetically
- **Split:** stratified 80/10/10 (11,892 train, 1,487 validation, 1,487 test), seed 42

## Method

1. Load data and detect text and label columns automatically
2. Preprocess: remove URLs and mentions, shorten repeated characters, Unicode NFC normalization
3. Generate synthetic Banglish with a rule-based Bangla-to-Latin transliterator with spelling variation (bh/v, sh/s, i/ee, vowel drop)
4. Train models in two settings:
   - **Setting A:** Bangla only (11,892 samples)
   - **Setting B:** Bangla + synthetic Banglish (17,838 samples)
5. Evaluate every model on a Bangla test set and a paired Banglish test set (the same 1,487 sentences in both scripts)

Models: Logistic Regression, Linear SVM and Multinomial Naive Bayes (TF-IDF word and character n-grams), and BanglaBERT (`csebuetnlp/banglabert`) fine-tuned for 3 epochs.

## Results

Macro-F1 (primary metric) and accuracy on the held-out test sets.

| Model | Training data | F1 (Bangla test) | F1 (Banglish test) | Acc (Bangla test) | Acc (Banglish test) |
|---|---|---|---|---|---|
| Logistic Regression | Bangla only | 0.631 | 0.135 | 0.658 | 0.233 |
| Logistic Regression | Bangla + Banglish | 0.629 | 0.606 | 0.656 | 0.636 |
| Linear SVM | Bangla only | 0.637 | 0.136 | 0.666 | 0.232 |
| Linear SVM | Bangla + Banglish | 0.634 | 0.599 | 0.665 | 0.634 |
| Naive Bayes | Bangla only | 0.513 | 0.218 | 0.590 | 0.410 |
| Naive Bayes | Bangla + Banglish | 0.503 | 0.541 | 0.588 | 0.627 |
| BanglaBERT | Bangla only | 0.691 | 0.497 | 0.723 | 0.520 |
| **BanglaBERT** | **Bangla + Banglish** | **0.695** | **0.622** | **0.728** | **0.660** |

Key findings:

- Models trained only on Bangla script drop sharply on Banglish (Logistic Regression: 0.631 to 0.135 macro-F1).
- Adding synthetic Banglish improves Banglish macro-F1 by +0.125 (BanglaBERT) to +0.471 (Logistic Regression) while Bangla scores stay within 0.01.
- The neutral class is the hardest (BanglaBERT F1: 0.506 on Bangla, 0.431 on Banglish).

## How to run

1. Open the notebook in Google Colab (use the badge above).
2. Set the runtime to GPU: Runtime, Change runtime type, T4 GPU.
3. Run all cells. The dataset and the BanglaBERT model download automatically.
4. The last cells launch a Gradio web demo and save the trained model.

Total run time on a T4 GPU is roughly 15 to 25 minutes.

## Repository contents

| File | Description |
|---|---|
| `Bangla_Banglish_Sentiment_AI_Lab.ipynb` | Full Colab notebook (data, training, evaluation, demo) |
| `Bangla_Banglish_Sentiment_Presentation.pptx` | Project presentation slides |
| `README.md` | Project description |

The trained model file is not stored in this repository because of its size.

## Limitations

- Banglish is synthetic, and the same generator is used for training and testing, so Banglish scores are somewhat optimistic.
- Single run with one seed, no confidence intervals.
- Setting B uses 50% more training samples than Setting A.
- Neutral labels are noisy; no hyperparameter tuning was done.

## Future work

Collect real Banglish comments, learn transliteration from data, compare XLM-R and other models, repeat with multiple seeds and equal training sizes, and deploy the model as a service.

## Authors

- Kazi Mohammed Nazim Uddin (E231010)
- Muntasir Fahmid (E231006)

## References

- K. I. Islam, S. Kar, M. S. Islam and M. R. Amin, "SentNoB: A dataset for analysing sentiment on noisy Bangla texts," Findings of EMNLP, 2021.
- A. Bhattacharjee et al., "BanglaBERT: Language model pretraining and benchmarks for low-resource language understanding evaluation in Bangla," Findings of NAACL, 2022.
- J. Devlin et al., "BERT: Pre-training of deep bidirectional transformers for language understanding," NAACL-HLT, 2019.
