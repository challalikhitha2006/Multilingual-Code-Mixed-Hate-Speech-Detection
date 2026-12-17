# Multilingual and Code-Mixed Hate Speech Detection

A two-stage NLP pipeline for detecting hate speech in Hinglish (Hindi-English) and Telugu-English YouTube comments, followed by fine-grained identification of the identity groups targeted by hateful content.

**Models:** MuRIL, XLM-RoBERTa-base, Qwen3-1.7B  
**Frameworks:** Python, PyTorch, Hugging Face Transformers, scikit-learn  
**Project type:** B.Tech final-year project

---

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Project Pipeline](#project-pipeline)
- [Datasets](#datasets)
- [Stage 1: Binary Hate-Speech Detection](#stage-1-binary-hate-speech-detection)
- [Stage 2: LLM-Assisted Pseudo-Annotation](#stage-2-llm-assisted-pseudo-annotation)
- [Stage 3: Multi-Task MuRIL Classification](#stage-3-multi-task-muril-classification)
- [Results](#results)
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Setup and Execution](#setup-and-execution)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Responsible Use](#responsible-use)

## Overview

Online comments frequently combine regional languages, English, transliteration, informal spelling and slang. These characteristics make hate-speech detection challenging because harmful meaning may not be apparent from individual words alone. A binary Hate/Non-Hate prediction also does not identify which identity group is being targeted.

This project addresses these challenges through a two-stage workflow:

1. Fine-tune and compare multilingual Transformer models for binary Hate/Non-Hate classification.
2. Use an instruction-following LLM to generate structured pseudo-labels for seven identity-target categories, then train multi-task MuRIL models to predict the binary label and target labels.

The fine-grained task is **multi-label classification**: one comment can target more than one identity category.

## Problem Statement

Build a multilingual and code-mixed hate-speech analysis pipeline for:

- Binary classification: `Hate` or `Non-Hate`.
- Fine-grained target identification across seven categories.
- Comparison of pretrained and binary-task-fine-tuned MuRIL encoder initialisations.
- Evaluation using class-sensitive metrics, while examining the effect of severe label imbalance.

## Project Pipeline

```text
Stage 1: Binary classification
Hinglish + Telugu-English labelled datasets
                |
                v
     Data cleaning and 80:10:10 split
                |
          +-----+------+
          |            |
        MuRIL       XLM-RoBERTa
          |            |
          +-----+------+
                |
       Compare on same test set
                |
       Retain fine-tuned MuRIL
                |
                v
Stage 2: Fine-grained annotation
       YouTube top-level comments
                |
       Qwen3-1.7B annotation
                |
     JSON parsing and validation
                |
       12,655 valid annotations
                |
                v
Stage 3: Multi-task classification
          +--------------------+
          |                    |
   Model A                  Model B
   Pretrained MuRIL         Binary fine-tuned
   encoder                  MuRIL encoder
          |                    |
          +---------+----------+
                    |
             Shared encoder
                    |
          +---------+----------+
          |                    |
      Binary head          Target head
      Hate/Non-Hate        7 sigmoid outputs
```

## Datasets

### Stage 1: Binary-labelled datasets

| Source | Language | Records |
|---|---|---:|
| Kaggle Hinglish dataset | Hindi-English / Hinglish | 29,551 |
| Lidoma @ DravidianLangTech 2024 | Telugu-English code-mixed | 4,500 |
| **Combined total** | | **34,051** |

Each record has a binary label: `0 = Non-Hate`, `1 = Hate`.

The data was divided into training, validation and test subsets using an 80:10:10 split. Both models were compared on the same held-out test set of 3,343 comments.

### Stage 2: YouTube fine-grained dataset

- Approximately 100 YouTube videos from entertainment, news, education and social-issues topics.
- Top-level comments collected using YouTube Comment Downloader.
- Original workbook: 12,807 rows.
- After duplicate comment-ID removal: 12,736 unique comments.
- Valid Qwen3 annotations: 12,655.
- Invalid annotations excluded: 81.

The seven target categories are:

1. Race
2. Religion
3. Origin
4. Gender
5. Sexuality
6. Age
7. Disability

A comment may have multiple target labels. Caste is outside the scope of this project's target taxonomy and is not mapped to race.

The fine-grained data was split into 10,028 training, 1,289 validation and 1,338 test comments. Known `video_id` groups were kept together. When video IDs were unavailable, identical normalized comment texts were grouped as a fallback.

### Positive pseudo-label distribution

| Category | Positive comments |
|---|---:|
| Hate | 7,557 |
| Gender | 5,641 |
| Religion | 1,485 |
| Race | 278 |
| Age | 112 |
| Sexuality | 83 |
| Disability | 29 |
| Origin | 1 |

The target labels are highly imbalanced. This is important when interpreting the category-level results.

## Stage 1: Binary Hate-Speech Detection

Two pretrained Transformer encoders were fine-tuned for binary classification:

- **MuRIL** (`google/muril-base-cased`): multilingual representations designed for Indian languages.
- **XLM-RoBERTa-base** (`FacebookAI/xlm-roberta-base`): a multilingual Transformer baseline.

### XLM-RoBERTa training configuration

The uploaded XLM-R notebook specifies:

| Parameter | Value |
|---|---:|
| Maximum sequence length | 128 tokens |
| Epochs | 4 |
| Training batch size | 8 |
| Gradient accumulation steps | 2 |
| Effective batch size (train) | 16, subject to implementation details |
| Evaluation batch size | 16 |
| Learning rate | 2e-5 |
| Weight decay | 0.01 |
| Warmup ratio | 0.10 |
| Random seed | 42 |
| Model-selection metric | Validation macro F1 |

The best checkpoint is selected using validation macro F1. A separate probability threshold is selected using validation Hate F1; the held-out test set is not used to choose the threshold.

### MuRIL training

The uploaded MuRIL notebook invokes an external training script named `train_multilingual_hate.py`, using the Hinglish CSV and Telugu-English Excel dataset. The notebook command specifies:

- 4 epochs
- Training batch size 16
- Output directory for the fine-tuned model

**Reproducibility note:** `train_multilingual_hate.py` is referenced by the notebook but is not included among the uploaded files. Add this script to the repository if you have it. Do not claim the notebook alone contains the complete MuRIL training implementation.

## Stage 2: LLM-Assisted Pseudo-Annotation

**Qwen3-1.7B** (`Qwen/Qwen3-1.7B`) was used as the annotation teacher for the YouTube comments.

### Generation setup

| Setting | Value |
|---|---|
| Model | Qwen3-1.7B |
| Quantization | 4-bit NF4 with double quantization |
| Initial annotation batch size | 32 |
| Maximum new tokens | 80 |
| Random seed | 42 |
| Maximum attempts per comment | 3 |

The annotation prompt requests one JSON object containing eight integer fields:

`hate`, `race`, `religion`, `origin`, `gender`, `sexuality`, `age`, `disability`.

### Annotation rules and validation

The seven target categories are independent multi-label outputs. The prompt includes rules to distinguish targeted hostility from neutral identity mentions, ordinary disagreement, counterspeech and generic abuse. Generic hateful content can have `hate=1` while all seven target labels remain zero. If a target label is positive, the hate label must also be positive.

The notebook validates:

- Whether a JSON object can be parsed.
- Whether all eight required keys are present.
- Whether each value is an integer `0` or `1`.
- Whether label combinations satisfy the annotation consistency rules.

Invalid outputs are retried. Annotation progress is saved so that processing can resume, and invalid records remaining after retries are excluded rather than being converted to all-zero labels.

**Important:** These are LLM-generated pseudo-labels, not fully human-verified ground-truth annotations.

## Stage 3: Multi-Task MuRIL Classification

Two multi-task MuRIL models were implemented with the same architecture but different encoder initialisations.

### Shared architecture

- Shared MuRIL Transformer encoder.
- Dropout layer with probability 0.2.
- Binary hate head: one output logit.
- Target head: seven independent output logits.
- Sigmoid probabilities are used for the seven non-mutually-exclusive target categories.
- Combined objective: binary classification loss + `1.0 ×` weighted multi-label target loss.
- `BCEWithLogitsLoss` is used with positive-class weighting in the training implementation.

### Model initialisations

| Model | Encoder initialisation |
|---|---|
| Model A | Original pretrained `google/muril-base-cased` encoder |
| Model B | Encoder weights from the Stage 1 binary fine-tuned MuRIL checkpoint |

For Model B, the Stage 1 binary classification head is not reused. The multi-task binary head and seven-output target head are newly initialised.

### Training configuration

| Parameter | Value |
|---|---:|
| Maximum sequence length | 192 |
| Training batch size | 16 |
| Maximum epochs | 3 |
| Learning rate | 2e-5 |
| Weight decay | 0.01 |
| Early-stopping patience | 2 |
| Target-loss weight | 1.0 |
| Random seed | 42 |

Both initialisations use the same group-based train/validation/test split.

## Results

### Stage 1: MuRIL vs XLM-RoBERTa

Both models were evaluated on the same held-out test set of 3,343 comments. The thresholds used for the reported comparison were selected on validation data.

| Metric | MuRIL | XLM-RoBERTa |
|---|---:|---:|
| Accuracy | **71.40%** | 71.07% |
| Macro F1 | **71.22%** | 70.75% |
| Hate precision | **64.78%** | 63.93% |
| Hate recall | 84.95% | **87.32%** |
| Hate F1 | 73.50% | **73.82%** |
| Selected threshold | 0.26 | 0.19 |

**Interpretation:** MuRIL achieved higher accuracy, macro F1 and Hate precision. XLM-RoBERTa achieved higher Hate recall and Hate F1. MuRIL was retained for Stage 2 based on the overall balance and its relevance to Indian-language text.

#### Confusion matrices

Rows represent actual labels (`Non-Hate`, `Hate`); columns represent predicted labels in the same order.

MuRIL:

```text
              Predicted
              Non-Hate  Hate
Actual Non-Hate  1061    721
Actual Hate       235   1326
```

XLM-RoBERTa:

```text
              Predicted
              Non-Hate  Hate
Actual Non-Hate  1013    769
Actual Hate       198   1363
```

### Stage 2: Binary hate detection

| Metric | Model A | Model B |
|---|---:|---:|
| Accuracy | 79.67% | **81.24%** |
| Hate precision | **83.81%** | 82.98% |
| Hate recall | 83.61% | **88.04%** |
| Hate F1 | 83.71% | **85.43%** |

Model B achieved higher accuracy, Hate recall and Hate F1. Model A achieved slightly higher Hate precision.

### Stage 2: Seven identity-target categories

| Target category | Model A F1 | Model B F1 |
|---|---:|---:|
| Race | 0.1441 | **0.3429** |
| Religion | 0.6053 | **0.6951** |
| Origin | 0.0000 | 0.0000 |
| Gender | 0.7690 | **0.7737** |
| Sexuality | 0.0066 | **0.0154** |
| Age | 0.0184 | **0.0201** |
| Disability | 0.0000 | **0.0016** |

### Overall multi-label metrics

| Metric | Model A | Model B |
|---|---:|---:|
| Target macro F1 (7 labels) | 0.2205 | **0.2641** |
| Target micro F1 (7 labels) | **0.3359** | 0.3106 |
| Hamming loss (lower is better) | **0.2787** | 0.3204 |

**Interpretation:**

- Model B achieved the higher target macro F1, which gives equal weight to each of the seven categories.
- Model A achieved the higher target micro F1 and lower Hamming loss.
- Gender and Religion had the strongest target F1 scores.
- Sexuality, Age and Disability had very low F1 scores, consistent with their limited positive examples.
- Origin had only one positive example in the complete annotated dataset, so its performance cannot be meaningfully assessed.

The fine-grained evaluation measures agreement with Qwen-generated pseudo-labels. It should not be interpreted as independently verified real-world hate-detection accuracy.

## Technology Stack

- **Language:** Python
- **Deep learning:** PyTorch
- **NLP and pretrained models:** Hugging Face Transformers, MuRIL, XLM-RoBERTa, Qwen3
- **Data processing:** pandas, NumPy
- **Model evaluation:** scikit-learn
- **Data formats:** CSV, Excel, JSON
- **Development environments:** Google Colab and Kaggle notebooks
- **Quantization:** BitsAndBytes 4-bit NF4

## Repository Structure

A suggested repository layout:

```text
multilingual-code-mixed-hate-detection/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── Binary_Muril_Model_Fine_Tuning_.ipynb
│   ├── Copy_of_xlm_roberta_hate_detection_colab.ipynb
│   └── Final_project_code.ipynb
├── src/
│   └── train_multilingual_hate.py   # Add if available
├── results/
│   ├── confusion_matrix_muril.png
│   ├── confusion_matrix_xlm_roberta.png
│   └── model_comparison.png
└── docs/
    └── Project_Report.pdf
```

Only include files that are actually present. Add the figures after exporting them from the notebooks or report.

## Setup and Execution

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd multilingual-code-mixed-hate-detection
```

### 2. Create an environment

```bash
python -m venv .venv
```

Activate it:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the notebooks

The notebooks were developed for Google Colab and Kaggle GPU environments. Upload or attach the required datasets and model checkpoints using the relevant platform's file interface, then execute notebook cells in order.

The Qwen annotation and multi-task training notebook requires a compatible GPU. The Stage 2 workflow also expects the existing binary fine-tuned MuRIL checkpoint for Model B.

### Reproducibility and data requirements

The notebooks use external datasets and model checkpoints that are not bundled here. Obtain datasets from their original sources and follow their licences and terms. Update file paths and checkpoint locations for your environment.

The MuRIL training notebook calls `train_multilingual_hate.py`; this script must be added separately for the Stage 1 MuRIL training command to run from a fresh clone.

## Limitations

- Fine-grained labels are generated by Qwen3 and have not been fully human-verified.
- There is no full-scale human-annotated gold-standard test set for independent fine-grained evaluation.
- Severe class imbalance limits learning for rare categories, especially Origin, Disability, Sexuality and Age.
- Some YouTube video and language metadata is missing; text grouping was used as a fallback where video IDs were unavailable.
- Sarcasm, implicit hate and context-dependent comments may be difficult to classify from an isolated top-level comment.
- The dataset covers selected YouTube videos and two main code-mixed language settings; results may not generalise to other platforms or language varieties.

## Future Work

- Human-review a stratified sample of pseudo-labels and create a human-verified test set.
- Collect more examples for underrepresented target categories.
- Evaluate class-weighted loss, focal loss, oversampling and category-specific threshold tuning.
- Compare CNN, LSTM, BiLSTM, CNN-BiLSTM and attention-based approaches.
- Test hybrid Transformer and sequence-model architectures.
- Evaluate robustness on unseen videos, topics and additional Indian languages.
- Incorporate reply threads and parent-comment context.
- Improve explainability with evidence phrases and confidence scores.

## Responsible Use

This project is an academic research prototype, not a moderation authority or a definitive judgement about an individual. Automated predictions can be wrong, especially for sarcasm, counterspeech, context-dependent language and underrepresented categories. Human review is necessary before using predictions in consequential moderation decisions.

Do not publish private or identifying user information from collected comments. Check the original dataset licences and platform terms before redistributing data.

## Acknowledgements and References

- **MuRIL:** S. Khanuja et al., “MuRIL: Multilingual Representations for Indian Languages,” 2021. https://arxiv.org/abs/2103.10730
- **XLM-RoBERTa:** A. Conneau et al., “Unsupervised Cross-lingual Representation Learning at Scale,” ACL 2020.
- **Qwen3:** A. Yang et al., “Qwen3 Technical Report,” 2025. https://arxiv.org/abs/2505.09388
- **Telugu-English dataset:** Lidoma @ DravidianLangTech 2024, “Identifying Hate Speech in Telugu Code-Mixed.”
- **Hinglish dataset:** Kaggle Hinglish/Hindi-English hate-speech dataset used in the project.

---

**Note:** Reported fine-grained scores are computed against Qwen3-generated pseudo-labels. Human-verified evaluation is required before interpreting them as ground-truth performance.
