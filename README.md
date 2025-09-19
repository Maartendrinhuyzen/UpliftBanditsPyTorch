````markdown
# UpliftBandits <span style="font-size:70%">(Causal Reward Modeling for Contextual Bandits)</span>

<p align="center">
  <a href="https://www.uva.nl/" target="_blank">
    <img src="https://upload.wikimedia.org/wikipedia/commons/6/6a/Universiteit_van_Amsterdam_logo.svg" alt="UvA Logo" height="60">
  </a>
  <a href="https://www.kpn.com/" target="_blank">
    <img src="https://upload.wikimedia.org/wikipedia/commons/7/7e/KPN_logo.svg" alt="KPN Logo" height="60">
  </a>
</p>

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12%2B-red?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

**Contextual bandit frameworks for uplift modeling on the Hillstrom marketing dataset**

[🛠️ Installation](#installation) • [🚀 Quick Start](#quick-start) • [📊 Bandits](#bandits) • [🔬 Reproducibility](#reproducibility)

</div>

---

## 🌟 Overview

This repository implements **uplift-focused contextual bandits**, optimized for marketing uplift:

- **Baseline** – simple reward-based bandit  
- **Zero-Inflated Baseline** – explicitly models spend zeros  
- **Zlift-bandit** – CEVIB-inspired uplift bandit  
- **ZI-Zlift-bandit** – Zero-inflated Zlift  
- **UpliFT-bandit** – Transformer-based uplift bandit  
- **ZI-UpliFT-bandit** – Zero-inflated UpliFT  

All evaluated on the **Hillstrom e-mail marketing dataset** with replay-based offline evaluation.

<p align="center">
  <img src="docs/figures/hillstrom.png" alt="Hillstrom Dataset Illustration" width="70%">
</p>

---

## Installation

Clone the repo and create a conda environment:

```bash
git clone https://github.com/yourusername/UpliftBandits.git
cd UpliftBandits

conda env create -f environment.yml
conda activate uplift-bandits
````

### Requirements

* Python 3.11
* NumPy < 2
* PyTorch ≥ 1.12.0
* pandas ≥ 1.3.0
* mlflow ≥ 2.0.0
* tqdm ≥ 4.62.0
* pydantic ≥ 2.0
* sentence\_transformers
* causalpfn

---

## 🚀 Quick Start

Run a baseline experiment on the Hillstrom dataset:

```python
from uplift_bandits.datasets import HillstromDataset
from uplift_bandits.bandits import BaselineBandit

# Load dataset
dataset = HillstromDataset("data/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv")
X, y, t = dataset.features, dataset.targets, dataset.treatment

# Initialize and train bandit
bandit = BaselineBandit(input_dim=X.shape[1])
bandit.fit(X, y, t)
```

---

## 📊 Bandits

The following bandit frameworks are available:

| Bandit               | Description                           |
| -------------------- | ------------------------------------- |
| **Baseline**         | Simple reward model with spend target |
| **ZI-Baseline**      | Zero-inflated reward regression       |
| **Zlift-bandit**     | VIB-based causal uplift bandit        |
| **ZI-Zlift-bandit**  | Zero-inflated Zlift                   |
| **UpliFT-bandit**    | Transformer-based uplift bandit       |
| **ZI-UpliFT-bandit** | Zero-inflated Transformer bandit      |

---

## 🔬 Reproducibility

All experiments can be reproduced using the scripts in the `experiments/` directory. Results are logged with MLflow for full transparency.

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

<div align="center">


Made with ❤️ at the University of Amsterdam & KPN

</div>
```
