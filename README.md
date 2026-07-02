
# Adaptive Fraud Graph Lab

A lightweight research prototype for financial fraud detection using adaptive graph-based risk propagation.

## Project Overview
This project models financial transactions as a graph and compares:
- Baseline: Logistic Regression on engineered features
- Proposed: Temporal Risk Propagation (TRP) graph model

## Quick Start
```bash
pip install -r requirements.txt
python experiments/run_experiment.py
```

## Output
- AUC / F1 / Precision / Recall
- Risk visualization plot
