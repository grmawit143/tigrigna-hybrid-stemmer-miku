# tigrigna-hybrid-stemmer-miku
# Hybrid Tigrigna Stemming System

## 📌 Overview
This project presents a hybrid stemming algorithm for the Tigrigna language, integrating a context-free rule-based stemmer with a context-aware BiLSTM neural network enhanced with attention mechanisms.

The system is designed to address the challenges of Tigrigna morphology, including:
- Inflectional and derivational variations
- Reduplication (single, double, partial)
- Irregular word forms
- Context-dependent ambiguity

---

## 🎯 Objectives
- Improve stemming accuracy for Tigrigna text
- Combine linguistic rules with deep learning
- Handle both regular and complex morphological patterns
- Provide a reproducible NLP framework for low-resource languages

---

## ⚙️ Methodology

### 1. Rule-Based Component
- Removes prefixes and suffixes
- Handles reduplication patterns
- Processes regular and structured word forms

### 2. BiLSTM Model
- Uses character-level embeddings
- Incorporates sentence-level context
- Applies attention mechanisms
- Handles irregular and ambiguous words

### 3. Hybrid Strategy
- Sequential processing:
  1. Rule-based stemming
  2. BiLSTM refinement
- Adaptive decision based on confidence

---

## 📊 Dataset
- Total tokens: **32,151**
- Categories:
  - Regular
  - Irregular
  - Ambiguous
  - Stop words
  - Reduplicated forms (single, double, partial)

- Split:
  - 70% Training
  - 15% Validation
  - 15% Testing

---

## 📈 Results

| Model        | Accuracy | Precision | Recall | F1-score |
|-------------|----------|----------|--------|----------|
| Rule-Based  | 51.32%   | -        | -      | -        |
| BiLSTM      | 64.65%   | -        | -      | -        |
| Hybrid      | **90.71%** | 0.92+   | 0.90+  | 0.91+    |

✔ Significant improvement using hybrid approach

---

## 🔬 Reproducibility

- Random seed: **42**
- Deterministic operations enabled

```python
np.random.seed(42)
random.seed(42)
tf.random.set_seed(42)
