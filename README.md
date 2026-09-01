# LGID: Damaged Chinese Character Zero-shot Recognition

Official PyTorch implementation of **"Damaged Chinese Character Zero-shot Recognition based on Lightweight Graph Information Distillation Framework"**, published in **Expert Systems with Applications (ESWA), 2026**.

[![Paper](https://img.shields.io/badge/Paper-ESWA-red)](https://doi.org/10.1016/j.eswa.2026.132610)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.eswa.2026.132610-blue)](https://doi.org/10.1016/j.eswa.2026.132610)
[![License](https://img.shields.io/badge/License-MIT-blue)](LICENSE)

## 📌 Overview

Damaged Chinese character recognition is an important problem in the digital preservation of cultural heritage, including ancient manuscripts, inscriptions, and historical documents. In practice, characters may contain **blurred strokes, missing components, structural corruption, and unseen categories**, making conventional supervised recognition difficult.

We propose **LGID (Lightweight Graph Information Distillation)**, a zero-shot recognition framework that transfers structural knowledge learned by a graph-based teacher model into a lightweight MLP student. The framework is designed to preserve graph reasoning capability during training while removing graph dependencies during inference.

### Key ideas

- **Graph-to-MLP Knowledge Transfer** — distills structural knowledge from a Bipartite Graph Network (BGN) teacher into a lightweight MLP student, enabling graph-free inference.
- **Component Self-Information (SI)** — assigns greater importance to rare and discriminative components to improve recognition under severe damage.
- **Hyperbolic Space Mapping (HSM)** — models hierarchical structural relationships in non-Euclidean space and improves separation between structurally similar characters.
- **Multi-level Distillation** — combines direct feature-level knowledge transfer with relational knowledge distillation so that the student learns both representations and structural relations.
- **Zero-shot Generalization** — targets recognition of damaged characters whose categories are not observed during training.

## 🧠 Framework Architecture

```mermaid
flowchart LR
    A[Damaged / Complete Chinese Characters] --> B[Component Representation]
    B --> C[Component Self-Information]

    subgraph T[Teacher Branch - Structural Knowledge Learning]
        C --> D[DynamicGrape / BGN Teacher]
        D --> E[Graph Structural Representation]
        E --> F[Hyperbolic Space Mapping]
    end

    subgraph KD[Graph Information Distillation]
        E --> G[Direct Distillation]
        F --> H[Relational Distillation]
    end

    B --> I[Lightweight MLP Student]
    G --> I
    H --> I

    I --> J[Graph-free Inference]
    J --> K[Damaged Chinese Character Zero-shot Recognition]
```

The main design principle is **"complex teacher during training, lightweight student during inference"**. The teacher captures character-component structural relationships with graph reasoning, while the student inherits this knowledge through distillation and performs prediction without graph construction or neighborhood aggregation at inference time.

## ✨ Method Highlights

### 1. Component Self-Information

Rare components usually carry stronger discriminative information than frequently occurring components. LGID introduces an information-theoretic weighting mechanism to emphasize informative components and reduce the impact of ambiguous or common structural patterns.

### 2. Hyperbolic Structural Representation

Chinese characters naturally contain hierarchical relationships between characters, radicals, and components. LGID maps structural representations into hyperbolic space to better preserve this hierarchy and alleviate representation confusion among visually or structurally similar characters.

### 3. Lightweight Graph Information Distillation

A pretrained **DynamicGrape/BGN teacher** learns structural relationships from the character-component graph. Structural knowledge is then transferred to a **3-layer MLP student** through complementary distillation objectives:

- **Direct Distillation**: aligns teacher and student representations.
- **Relational Distillation**: transfers structural relationships and relative similarity information learned by the graph teacher.

After training, only the lightweight MLP student is required for inference.

## 🚀 Performance Highlights

### Component-Code Dataset (Zero-shot)

| Model | Complete Acc (%) | Damaged Acc (%) | Average Acc (%) |
| :--- | :---: | :---: | :---: |
| DynamicGrape (Teacher) | 99.40 | 55.60 | 66.56 |
| **LGID (Ours)** | **99.18** | **64.97** | **73.98** |

### CTW Dataset (Real-world)

- **LGID Accuracy: 98.59%**
- Demonstrates robust generalization under real-world environmental degradation.

## 📁 Repository Structure

```text
GNN2MLP/
├── main.py                  # Main entry
├── train_student.py         # Student training / evaluation entry
├── trainer.py               # Training and evaluation pipeline
├── model.py                 # Teacher / student model definitions
├── RelationDistill.py       # Relational distillation implementation
├── criterion.py             # Loss functions
├── data.py                  # Dataset and data processing
├── util.py                  # Utility functions
├── translate.py             # Auxiliary conversion utilities
├── config/                  # Configuration files
├── pre_trained/             # Pretrained model resources
├── Poincare Embeddings/     # Hyperbolic / Poincare embedding components
└── node2vec-csdn/           # Node2Vec-related components
```

## 🔧 Installation & Usage

### Prerequisites

- Python 3.x
- PyTorch
- NVIDIA GPU (RTX 2080 Super or higher recommended)

### Running Modes

The script supports different running modes controlled by the `training` parameter:

- `training == 1`: **Training Mode** — train the model from scratch or resume training.
- `training == 0`: **Validation Mode** — evaluate the model on the validation set.
- Other values: **Testing Mode** — evaluate on the test set.

### Usage Examples

```bash
# Training
python train_student.py --training 1 --dataset component-code

# Validation
python train_student.py --training 0 --dataset component-code
```

## 📝 Citation

If you find this work helpful for your research, please cite our paper:

```bibtex
@article{peng2026damaged,
  title={Damaged Chinese Character Zero-shot Recognition based on Lightweight Graph Information Distillation Framework},
  author={Peng, Zhan and Lin, Guangfeng and Wu, Na},
  journal={Expert Systems with Applications},
  volume={325},
  pages={132610},
  year={2026},
  doi={10.1016/j.eswa.2026.132610}
}
```

## 📬 Contact

**Author:** Zhan Peng  
**Email:** 2240820005@stu.xaut.edu.cn  
**Affiliation:** Information Science Department, Xi'an University of Technology

GitHub Repository: https://github.com/Pengzhan-debug/GNN2MLP
