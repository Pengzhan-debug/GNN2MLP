# LGID: Damaged Chinese Character Zero-shot Recognition

Official PyTorch implementation of the research paper: **"Damaged Chinese Character Zero-shot Recognition based on Lightweight Graph Information Distillation Framework"**, published in **Expert Systems with Applications (ESWA), 2026**.

[![Paper](https://img.shields.io/badge/Paper-ESWA-red)](https://doi.org/10.1016/j.eswa.2026.132610)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.eswa.2026.132610-blue)](https://doi.org/10.1016/j.eswa.2026.132610)
[![License](https://img.shields.io/badge/License-MIT-blue)](LICENSE)

## 📖 Introduction
Damaged Chinese character recognition is a critical challenge in the digital preservation of cultural heritage, such as ancient manuscripts and stone inscriptions. These characters often suffer from blurred strokes, missing components, and lack of training samples (zero-shot scenarios).

**LGID (Lightweight Graph Information Distillation)** addresses these issues by:
* **Decoupling Inference from Graph Dependencies**: Distilling structural knowledge from a complex Bipartite Graph Network (BGN) into a lightweight MLP student, reducing inference latency and computational overhead.
* **Component Self-Information (SI)**: Using an information-theoretic approach to highlight rare or critical components, improving recognition in severely damaged cases.
* **Hyperbolic Space Mapping (HSM)**: Projecting character features into hyperbolic space to better distinguish structurally similar characters and avoid representation collapse in Euclidean space.

## 🛠️ Architecture
The LGID framework consists of a heterogeneous knowledge distillation pipeline:
1.  **Teacher Model (DynamicGrape)**: A pretrained BGN that models structural relationships between characters and components.
2.  **Student Model (MLP)**: A 3-layer MLP that inherits structural reasoning via multi-level distillation.
3.  **Distillation Mechanism**: Combines **Direct Distillation** (node and edge matching) with **Relational Distillation** (rank and distribution matching).

## 🚀 Performance Highlights
LGID achieves state-of-the-art results on both synthetic and real-world datasets.

### Component-Code Dataset (Zero-shot)
| Model | Complete Acc (%) | Damaged Acc (%) | Average Acc (%) |
| :--- | :---: | :---: | :---: |
| DynamicGrape (Teacher) | 99.40 | 55.60 | 66.56 |
| **LGID (Ours)** | **99.18** | **64.97** | **73.98** |

### CTW Dataset (Real-world)
* **LGID Accuracy**: **98.59%**.
* Demonstrates robust generalization in natural scene text with environmental degradation.

## 🔧 Installation & Usage

### Prerequisites
* Python 3.x
* PyTorch
* NVIDIA GPU (RTX 2080 Super or higher recommended)

### Running Modes
The script supports different running modes controlled by the `training` parameter:
* `training == 1`: **Training Mode** (Train the model from scratch or resume training).
* `training == 0`: **Validation Mode** (Evaluate the model on the validation set).
* `Others`: **Testing Mode** (Test the model performance on the test set).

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
Author: Zhan Peng (2240820005@stu.xaut.edu.cn)

Affiliation: Information Science Department, Xi'an University of Technology

GitHub Repository: https://github.com/Pengzhan-debug/GNN2MLP
