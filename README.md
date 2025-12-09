# DeepPromoter: Genomic AI

**Day 8 & 9 of #AdventOfHealthcareML**

A Deep Learning model (1D CNN) that predicts gene promoters directly from DNA sequences ("The Code of Life"). Trained on real *E. coli* genomic data.

## Problem
A promoter is a region of DNA that initiates transcription of a particular gene. Identifying them is crucial for understanding gene regulation. They usually contain specific motifs (like the TATA box) but are hard to find with simple rules.

## Approach
1. **Real Data**: Used the [E. coli Promoter Gene Sequences](https://archive.ics.uci.edu/ml/datasets/Molecular+Biology+(Promoter+Gene+Sequences)) dataset.
2. **DeepBind Architecture**: Implemented a 1D Convolutional Neural Network (CNN) inspired by the famous DeepBind paper.
    - **Conv1D Layer**: Acts as a "Motif Scanner", learning to recognize patterns like `TATAAA`.
    - **Pooling**: To find the motif anywhere in the sequence.
    - **Dense Layer**: Classification (Promoter vs Non-Promoter).
3. **Interpretability**: Extracted and visualized the learned convolutional filters to prove the AI discovered real biological signals.

## Results
- **Accuracy**: ~86% on held-out test set
- **Learned Motifs**: The model automatically rediscovered the TATA-box consensus sequence without being told what to look for!

## Installation
```bash
git clone https://github.com/Zeesky-code/deep-promoter.git
cd deep-promoter
pip install torch numpy pandas matplotlib
```

## Usage
1. **Train on Real Data**:
    ```bash
    python train_real_promoter.py
    ```
    This will automatically download the dataset, train the model, and save motif visualizations to `results/`.

## License
MIT
