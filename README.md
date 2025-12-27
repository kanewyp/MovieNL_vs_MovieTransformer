# MovieNL vs MovieTransformer: Comparing Nested Learning and Transformer Architectures

## Core Objective

**Can Nested Learning solve catastrophic forgetting better than Transformers?**

This experiment trains two architectures sequentially on movie tasks to test the hypothesis: **Transformers forget old knowledge when learning new tasks; Nested Learning doesn't.**

---

## The Problem: Transformer Stagnation

For 7 years, every "breakthrough" LLM has been a Transformer with minor tweaks—same core architecture, different optimizations. **All share a critical weakness: catastrophic forgetting.** When trained on multiple sequential tasks, they degrade on earlier tasks while learning new ones.

---

## The Solution: Nested Learning

Google's Nested Learning proposes a fundamentally different approach: instead of one fixed learning loop, it uses **multi-speed memory consolidation**—fast loops handle current context, slow loops store long-term knowledge. This mirrors biological memory and theoretically prevents forgetting.

**Community consensus:** Promising in theory, but empirical results are marginal and computational costs unclear.

---

## What We're Testing

### Setup
DistilBERT trained sequentially on two movie tasks:
1. **Task 1:** Sentiment Analysis (Movie Reviews)
2. **Task 2:** Genre Classification (Same Reviews)

### Metrics
After both tasks complete, measure:
- **Task 1 Performance Degradation:** How much does sentiment accuracy drop after genre training?
- **Training Time & Memory Efficiency:** Computational overhead comparison
- **Inference Speed & Accuracy:** Real-world deployment efficiency on both tasks

### Expected Outcome
Nested Learning maintains Task 1 performance better while remaining computationally competitive.

---

## Project Structure

```
MovieNL_vs_MovieTransformer/
├── README.md              # This file
├── requirements.txt       # Python dependencies
├── .gitignore            # Git ignore rules
├── setup.py              # Package setup (optional)
├── data/                 # Datasets
│   ├── raw/              # Original data
│   └── processed/        # Processed datasets
├── src/                  # Source code
│   ├── __init__.py
│   ├── transformer/      # Transformer implementations
│   ├── nested_learning/  # Nested Learning implementations
│   ├── data_loader.py    # Data loading utilities
│   ├── train.py          # Training pipeline
│   └── evaluate.py       # Evaluation metrics
├── models/               # Saved model checkpoints
├── configs/              # Configuration files (YAML/JSON)
├── results/              # Experiment results & metrics
├── logs/                 # Training logs
└── notebooks/            # Jupyter notebooks for analysis
```

---

## Getting Started

### Prerequisites
- Python 3.8+
- PyTorch 2.0+
- GPU (recommended)

### Installation

```bash
# Clone and navigate to project
cd /home/kanewyp/Projects/MovieNL_vs_MovieTransformer

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Running Experiments

```bash
# Train Transformer baseline
python src/train.py --config configs/transformer.yaml --model transformer

# Train Nested Learning model
python src/train.py --config configs/nested_learning.yaml --model nested_learning

# Evaluate and compare
python src/evaluate.py --results_dir results/
```

---

## Expected Deliverables

1. **Training Logs:** Per-task performance metrics over time
2. **Checkpoint Files:** Trained model weights
3. **Results Comparison:** Metrics comparing both architectures
4. **Analysis Notebook:** Visualizations and insights

---

## References

- **Nested Learning Paper:** Google Research
- **Reddit Discussion:** r/learnmachinelearning community perspectives
- **Original Transformer:** Vaswani et al., "Attention Is All You Need" (2017)

---

## Author

Experiment conducted as comparative analysis of sequential learning in NLP architectures.
