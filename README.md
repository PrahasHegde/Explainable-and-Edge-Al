# Applied Computer Vision: Explainable & Edge AI Portfolio

A comprehensive portfolio exploring critical frontiers in Applied AI:  Medical Interpretability and Industrial Edge Optimization.

**Project Contributors:** Prahas Hegde, Rohan Sanjay Patil, Vidya Padmanabha

**Academic Context:** Portfolio 2, Computer Vision

---

## 📋 Table of Contents

- [Overview](#overview)
- [Part I:  Explainable AI in Medical Imaging](#-part-i-explainable-ai-in-medical-imaging)
- [Part II: Edge AI for Industry 4.0](#-part-ii-edge-ai-for-industry-40)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Technologies](#technologies)
- [Results & Performance](#results--performance)
- [Contributing](#contributing)
- [License](#license)
- [Contact](#contact)

---

## Overview

This repository contains a two-part portfolio addressing critical challenges in modern AI:

1. **Explainable AI (XAI)**: Bridging the "trust gap" in medical imaging through interpretable deep learning
2. **Edge AI**: Compressing a model by pruning, and designing a system that could run it on a factory floor

The models and experiments were run in the notebooks. The factory system in Part II is a design concept and was not built or deployed.

---

## 🏥 Part I: Explainable AI in Medical Imaging

### The Challenge

Making opaque deep learning models transparent for clinicians in life-or-death medical decisions.  Trust in AI systems requires understanding *why* a prediction was made, not just *what* the prediction is.

### Technical Overview

**Model Architecture:**
- Base:  Fine-tuned ResNet50 for binary classification
- Task: Normal vs.  Pneumonia detection in chest X-rays
- Training Data: Public medical imaging datasets
- Framework: PyTorch

**Performance Metrics:**
- Overall Accuracy: **87%**
- Recall: **94%** (Critical:  ensures pneumonia cases are not missed)
- Precision: **86%** (62 of 234 healthy scans were flagged as pneumonia)

### Explainability Pipeline

Two complementary XAI methods integrated for comprehensive interpretation:

#### 1. **Grad-CAM (Gradient-weighted Class Activation Mapping)**
- **Approach**: "White-box" method using internal model gradients
- **How it works**: Computes gradients of the classification output with respect to feature maps
- **Output**: High-resolution attention maps showing discriminative regions
- **Advantages**: 
  - Reproducible and mathematically rigorous
  - Provides precise localization of decision factors
  - Works across different architectures

#### 2. **LIME (Local Interpretable Model-agnostic Explanations)**
- **Approach**: "Black-box" method that perturbs image regions locally
- **How it works**:  Generates synthetic data around the prediction to understand local decision boundaries
- **Output**: Superpixel-level feature importance highlighting
- **Advantages**:
  - Model-agnostic (works with any model)
  - Intuitive interpretation at human-understandable scale
  - No access to internal model parameters required

### Medical Imaging Workflow

```
Medical Image (Chest X-Ray)
        ↓
   ResNet50 Model
        ↓
   Classification Output + Confidence Score
        ↓
   ┌─────────────────┬──────────────────┐
   ↓                 ↓
Grad-CAM           LIME
(High-Res)      (Superpixel)
   ↓                 ↓
Attention Maps    Feature Maps
   └─────────────────┬──────────────────┘
        ↓
Clinician Decision Support

```

---

## 🏭 Part II: Edge AI for Industry 4.0

### The Challenge

The use case is automated quality inspection of beverage bottles. A line filling 500 bottles per minute leaves about 120 ms per bottle to spot fill-level, cap, label and glass defects without relying on the cloud. That calls for a small, fast model, so this part has two tasks:

1. **Model optimization (implemented):** prune a pre-trained ResNet18 by 50%.
2. **System design (concept only):** plan an edge system around the pruned model.

### Technical Overview

**Model Optimization:**
- Base Model: ResNet18, pre-trained on ImageNet and adapted to CIFAR-10
- Target Sparsity: **50%** of the convolutional filters
- Methods: L2-norm and first-order Taylor pruning, each one-shot and iterative (5 steps)

**Optimization Comparison** (from `EdgeAI_Pruning_Final.ipynb`):

| Method | Sparsity | Accuracy before → after | Compressed size before → after | Time per batch before → after |
|--------|----------|-------------------------|--------------------------------|-------------------------------|
| L2, one-shot | 50.00% | 70.33% → 69.66% | 39.62 → 21.53 MB | 29.1 → 28.7 ms |
| L2, iterative | 50.00% | 74.09% → 83.07% | 39.62 → 21.53 MB | 34.6 → 33.8 ms |
| Taylor, one-shot | 50.00% | 72.03% → 72.78% | 39.62 → 21.55 MB | 28.7 → 27.7 ms |
| **Taylor, iterative** | 49.52% | 74.76% → **85.55%** | 39.62 → 21.71 MB | 31.0 → 27.6 ms |

**How to read these numbers:**
- Accuracy is measured on the CIFAR-10 test set.
- Size is the zipped weights file. Pruned filters are set to zero, not removed, so the saving comes from compression.
- Time is the average per batch of 100 test images on the notebook machine, not on edge hardware.
- Each baseline had one epoch of fine-tuning. One-shot runs had one more epoch and iterative runs five more, so part of the iterative accuracy gain probably comes from the extra training.

**Best Method: Iterative Taylor Pruning**, with the highest accuracy (85.55%) and a 45% smaller compressed file.

### System Architecture

> **Design concept.** This system was planned on paper and was not built or tested. The full design is in `Assignment 2_Task_2.pdf`.

```
┌─────────────────────────────────────────────────┐
│  DECISION LAYER                                 │
│  PLC → pneumatic arm rejects defective bottles  │
└────────────────────────┬────────────────────────┘
                         ↑ Industrial Ethernet
┌─────────────────────────────────────────────────┐
│  EDGE LAYER                                     │
│  NVIDIA Jetson Orin Nano in a sealed enclosure  │
│  OpenCV → pruned ResNet18 → TensorRT            │
└────────────────────────┬────────────────────────┘
                         ↑ GigE Vision
┌─────────────────────────────────────────────────┐
│  SENSING LAYER                                  │
│  3 industrial cameras, LED backlight, triggers  │
└─────────────────────────────────────────────────┘
```

**Planned data flow:**
1. A sensor detects a bottle in position and triggers the cameras
2. The Jetson crops and resizes the images, then classifies them
3. The result goes to the PLC over Industrial Ethernet
4. The PLC triggers the pneumatic arm to remove a defective bottle
5. Results are logged locally, with periodic summaries sent to the cloud

---

## Project Structure

```
Explainable-and-Edge-Al/
├── README.md
├── Pneumonia_Detection .ipynb          # Part I: ResNet50, Grad-CAM and LIME, with results
├── index.py                            # Part I: short script version (ResNet50)
├── main.py                             # Part I: DenseNet121 variant with Grad-CAM++ and LIME
├── best_densenet_chestxray_final.pth   # Trained weights used by main.py
├── chest_xray/                         # Chest X-ray images (train, val, test)
├── EdgeAI_Pruning_Final.ipynb          # Part II: pruning experiments, with results
├── Assignment 2_Task_2.pdf             # Part II: edge system design
└── Portfolio_2_presentation.pptx       # Slides for both parts
```

---

## Installation

You need Python 3 and Git. A CUDA GPU is optional but makes training much faster.

```bash
git clone https://github.com/PrahasHegde/Explainable-and-Edge-Al.git
cd Explainable-and-Edge-Al

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

pip install torch torchvision numpy matplotlib pillow opencv-python scikit-image scikit-learn lime grad-cam jupyter
```

The dataset is part of the repository, so the clone takes a while.

---

## Usage

### Part I: Explainable AI in Medical Imaging

```bash
jupyter notebook "Pneumonia_Detection .ipynb"
```

Set `INPUT_PATH` in the notebook to `chest_xray` before running it. It trains the classifier, evaluates it on the test set and compares Grad-CAM with LIME.

The two scripts already use that folder:

```bash
python index.py   # ResNet50: trains for one epoch, then shows Grad-CAM and LIME
python main.py    # DenseNet121: loads the saved weights, then shows Grad-CAM++ and LIME
```

### Part II: Edge AI for Industry 4.0

```bash
jupyter notebook EdgeAI_Pruning_Final.ipynb
```

This downloads CIFAR-10, runs all four pruning experiments, and prints and plots the comparison.

---

## Technologies

### Part I: Medical XAI

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Model Architecture** | ResNet50 (PyTorch) | Feature extraction & classification |
| **XAI Method 1** | Grad-CAM | Gradient-based attention visualization |
| **XAI Method 2** | LIME | Local perturbation-based explanation |
| **Visualization** | Matplotlib | Result visualization |
| **Data Processing** | OpenCV, Pillow | Image preprocessing |
| **Evaluation** | scikit-learn | Metrics calculation |

### Part II: Edge AI

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Base Model** | ResNet18 | Pre-trained model used for the pruning experiments |
| **Pruning** | PyTorch Native | L2 & Taylor pruning implementation |
| **Dataset** | CIFAR-10 | Fine-tuning and evaluation |

The system design also proposes TensorRT, a Jetson Orin Nano, GigE Vision cameras and Industrial Ethernet. None of these were used in the experiments.

---

## Results & Performance

### Part I:  Explainable AI

**Classification Performance:**
```
Accuracy:   87%
Precision: 86%
Recall:    94% ✓ (Critical for medical imaging)
F1-Score:  90%
```

**Explainability Comparison:**

| Metric | Grad-CAM | LIME |
|--------|----------|------|
| **Resolution** | High (layer feature maps) | Medium (superpixels) |
| **Reproducibility** | ✓ Deterministic | ✗ Stochastic |
| **Interpretability** | Gradient-based (technical) | Intuitive (domain expert) |
| **Speed** | Fast (single pass) | Slower (multiple perturbations) |
| **Use Case** | Technical validation | Clinical explanation |

### Part II: Edge AI

**Model Optimization Summary:**

```
Baseline (ResNet18):     39.62 MB compressed, 74.76% accuracy
↓
Best Approach:           Iterative Taylor Pruning (49.52% sparsity)
↓
Pruned Model:            21.71 MB compressed, 85.55% accuracy
```

Measured on CIFAR-10. The accuracy gain includes five extra epochs of fine-tuning during iterative pruning.

---

## Key Insights & Learnings

### Medical XAI
1. **Trust through transparency**:  Combined Grad-CAM + LIME provides both technical rigor and clinical interpretability
2. **High recall priority**: Pneumonia detection prioritizes sensitivity to minimize missed cases
3. **Interpretability trade-offs**: Grad-CAM is precise but technical; LIME is intuitive but slower

### Edge AI
1. **Iterative pruning outperformed one-shot**: 85.55% (Taylor) and 83.07% (L2), against 72.78% and 69.66% one-shot, probably helped by more fine-tuning
2. **Half the filters can go**: the compressed file shrank by 45% with no loss of accuracy in the iterative runs
3. **Zeroing is not removing**: to run faster on a device, the pruned filters would have to be physically removed, which was not done here

---

## Contributing

This is an academic portfolio project. For suggestions or improvements: 

1. Fork the repository
2. Create a feature branch:  `git checkout -b improvement/your-improvement`
3. Make your changes and commit: `git commit -m "Add improvement description"`
4. Push to your fork: `git push origin improvement/your-improvement`
5. Open a Pull Request with a clear description

---

## License

This portfolio and all contained works are proprietary.  Please refer to the LICENSE file for usage terms and conditions.

---

## Contact

**Project Team:**
- **Prahas Hegde** - Lead Developer & Researcher
  - GitHub: [@PrahasHegde](https://github.com/PrahasHegde)
  - Email: [Add your email here]
  
- **Rohan Sanjay Patil** - Co-Researcher
- **Vidya Padmanabha** - Co-Researcher

**Portfolio Links:**
- GitHub Repository: [Explainable-and-Edge-Al](https://github.com/PrahasHegde/Explainable-and-Edge-Al)
- LinkedIn: [Add your LinkedIn profile here]

---

## Acknowledgments

This project was completed as part of Portfolio 2 for the Computer Vision course.  Special thanks to advisors, collaborators, and the open-source community for tools and resources. 

---

**Last Updated:** December 18, 2025

*Feel free to reach out with inquiries about this work, technical questions, or collaboration opportunities! *
