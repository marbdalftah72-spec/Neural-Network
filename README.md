# 🧱 Structural Health Monitoring — Cracked vs Non-Cracked Surface Classification

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/Deep%20Learning-PyTorch%20%7C%20Torchvision-EE4C2C.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

End-to-end computer-vision pipeline for automated surface-crack identification in civil infrastructure (bridges, roadways, concrete walls), framed as **binary patch classification**:

- **Class 0** — intact, non-cracked concrete surface
- **Class 1** — cracked surface

Faculty of Engineering, **New Ismailia National University (NINU)** — Ammar Abdelfattah & project team.

> **Headline result:** pretrained **MobileNetV2** reached **>99.1% test accuracy** (ROC-AUC ≈ 0.99) and converged within 5 epochs, ahead of a custom CNN (≈0.98), a spatial BiLSTM (≈0.89) and an MLP baseline (≈0.84).

---

## 📌 Architecture benchmark

Four architectures were developed and compared on the same task, so the comparison isolates the representation — flattened pixels, scan-line sequence, learned spatial features, and transferred features:

| # | Architecture | Design | ROC-AUC |
|---|---|---|---:|
| 1 | Feedforward NN (MLP) | Flatten → Dense(512) → Dense(128) → Sigmoid | ≈ 0.84 |
| 2 | Spatial BiLSTM | Scan-lines as sequence → BiLSTM(128) → Dense(64) | ≈ 0.89 |
| 3 | Custom deep CNN | Conv-BN-ReLU ×4 → MaxPool → Dropout(0.4) → Dense | ≈ 0.98 |
| 4 | **MobileNetV2 (transfer learning)** | Pretrained backbone → inverted residuals → linear head | **≈ 0.99** |

Input patches are `227×227×3`.

```mermaid
graph TD
    Input["Input image patch (227x227x3)"]
    Input --> FFNN["1. MLP<br/>Flatten → Dense(512) → Dense(128) → Sigmoid"]
    Input --> RNN["2. Spatial BiLSTM<br/>Scan-lines → BiLSTM(128) → Dense(64)"]
    Input --> CNN["3. Custom CNN<br/>Conv-BN-ReLU x4 → MaxPool → Dropout(0.4)"]
    Input --> MobileNet["4. MobileNetV2 transfer learning<br/>Pretrained backbone → linear head"]
    FFNN --> Out1["ROC-AUC ≈ 0.84"]
    RNN --> Out2["ROC-AUC ≈ 0.89"]
    CNN --> Out3["ROC-AUC ≈ 0.98"]
    MobileNet --> Out4["ROC-AUC ≈ 0.99"]
```

## 🔬 Findings

- **Transfer learning wins clearly.** Pretrained MobileNetV2 converged within 5 epochs, with >99.1% test accuracy and near-zero false negatives — the failure mode that matters most for inspection, since a missed crack is costlier than a false alarm.
- **Spatial structure matters.** The jump from MLP (≈0.84) to CNN (≈0.98) shows crack evidence is local texture/edge structure that flattening destroys; the BiLSTM (≈0.89) recovers only part of it from scan-line order.
- **Regularisation:** dropout `p = 0.4`, AdamW (`weight_decay = 1e-4`) and a cosine-annealing learning-rate schedule stabilised validation loss.
- **Dataset:** Kaggle *Cracked vs Non-cracked Concrete Surface Dataset*.

## ⚠️ Limitations & honest scope

- This is **patch classification**, not detection/segmentation: it answers "does this patch contain a crack?", not where the crack is or how wide it is.
- Results are on one public dataset; performance on other concrete, lighting, cameras or crack types is not claimed.
- ROC-AUC values above are the benchmark figures recorded for this project; rerun the notebook to reproduce them on your split/hardware.

## 📁 Repository structure

```text
├── NN_Cracked_Classification.ipynb   # Reproducible PyTorch / scikit-learn notebook
├── Documentation.md                  # Mathematical & architectural report
├── Customer_Churn_Neural_Network.pdf # Initial project report
├── requirements.txt
└── README.md
```

## 🚀 Setup & execution

```bash
git clone https://github.com/marbdalftah72-spec/Neural-Network.git
cd Neural-Network
pip install -r requirements.txt
jupyter notebook NN_Cracked_Classification.ipynb
```

## 🔗 Related work

- [Advanced-Machine-Learning-Suite](https://github.com/marbdalftah72-spec/Advanced-Machine-Learning-Suite) — churn benchmark, Q-learning and DQN
- [inventory-optimization-rl](https://github.com/marbdalftah72-spec/inventory-optimization-rl) — RL agents written from scratch in NumPy
- [portfolio](https://github.com/marbdalftah72-spec/portfolio) — full project showcase

## 👨‍💻 Authors

**Ammar Abdelfattah & project team** — Faculty of Engineering, New Ismailia National University (NINU).


---

## 📸 Project Snapshot

<p align="center">
  <a href="https://marbdalftah72-spec.github.io/portfolio/">
    <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f172a,50:1e3a8a,100:2563eb&height=180&section=header&text=Neural%20Network&fontSize=38&fontColor=ffffff&fontAlignY=38&desc=PyTorch%20%7C%20CNN%20%7C%20BiLSTM%20%7C%20MobileNetV2&descAlignY=58&descSize=16" alt="Neural Network project cover" />
  </a>
</p>

<p align="center">
  <a href="https://github.com/marbdalftah72-spec/Neural-Network">
    <img src="https://github-readme-stats.vercel.app/api/pin/?username=marbdalftah72-spec&repo=Neural-Network&theme=tokyonight&hide_border=true" alt="Neural Network repository card" />
  </a>
</p>

<p align="center">
  <a href="https://marbdalftah72-spec.github.io/portfolio/">🌐 Portfolio</a> ·
  <a href="https://github.com/marbdalftah72-spec">🐙 GitHub Profile</a>
</p>
