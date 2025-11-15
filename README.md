# 🚢 Titanic ML Project

Predicting survival using feature engineering, cross-validation, and model evaluation.

---

## 📚 Table of Contents
- [🎯 Project Goal]
- [📊 Baseline Model
- [🧪 Feature Engineering Experiments
- [✅ Final Model
- [📘 Lessons Learned

---

## 🎯 Project Goal

The objective was to build a classification model predicting survival on the Titanic dataset.  
We focused on **feature engineering**, **cross‑validation (CV)**, and **test evaluation** to balance generalization and practical performance.

---

## 📊 Baseline Model

**Features:** `Sex`, `Pclass`, `Age`, `Fare`, `SibSp`, `Parch`

### 🔹 Performance

| Metric   | CV Score | Test Score |
|----------|----------|------------|
| Accuracy | ~0.764   | ~0.735     |
| F1 Score | ~0.715   | ~0.642     |

> Stable generalization, but test F1 was relatively low. This motivated further feature engineering.

---

## 🧪 Feature Engineering Experiments

### 3.1 Title (from Name)
- Extracted titles (Mr, Mrs...) and other words from passenger names.
- Tried to analyze repeated words and their relation to survival.
- **Result:** No useful similarity patterns.
- **Conclusion:** Title extraction in this form was not effective.

---

### 3.2 Embarked
Tried three strategies:
- Mode imputation (`S`): CV stable (~0.831), test weaker (~0.810)
- Unknown category: CV dropped (~0.809), test slightly improved (~0.821)
- Dropped feature entirely: CV highest (~0.831), test balanced (~0.827)

> **Conclusion:** Embarked is weak. Best option was to drop it.

---

### 3.3 CabinLetter
- Extracted first letter of Cabin (A–G, T, Unknown)

#### 🔹 Performance

| Metric   | CV Score | Test Score |
|----------|----------|------------|
| Accuracy | ~0.803   | ~0.827     |
| F1 Score | ~0.752   | ~0.767     |

> **Conclusion:** Too sparse, added noise. Not useful in this form.

---

### 3.4 HasCabin (binary)
- Marked whether Cabin is known or missing.
- **Result:** Reduced both CV and test scores.
- **Conclusion:** Not useful. Best option was to drop Cabin entirely.

---

## ✅ Final Model (Best Trade‑off)

**Features Used:** `Sex`, `Pclass`, `Age`, `Fare`, `SibSp`, `Parch`  
**Dropped:** `Embarked`, `Cabin`, `Name`

### 🔹 Performance

| Metric   | CV Score | Test Score |
|----------|----------|------------|
| Accuracy | ~0.831   | ~0.827     |
| F1 Score | ~0.779   | ~0.770     |

> Balanced CV and test scores, with strong generalization and consistent performance.

---

## 📘 Lessons Learned

- ✅ `Sex` and `Pclass` are the most powerful features.
- ❌ `Embarked` and `Cabin` add little or negative value unless carefully engineered.
- 🧍 Title extraction from names did not provide useful similarity signals.
- 📐 Cross‑validation is the main guide — test set can fluctuate, but CV stability ensures generalization.
- 🧾 Documenting failed experiments is as important as reporting successes.

---

