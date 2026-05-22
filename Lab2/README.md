# Assignment 2: Linear Models on MNIST

## Overview
This lab focuses on building linear classification models from scratch and validating results with PyTorch on the MNIST digits dataset.

## Contents
- [Lab2/Lab2_ML_new.ipynb](Lab2/Lab2_ML_new.ipynb)
- [Lab2/Lab2_ML_old.ipynb](Lab2/Lab2_ML_old.ipynb)
- [Lab2/mnsit_train.csv](Lab2/mnsit_train.csv)

## Key Topics
- Data loading, normalization, and train/validation/test splits
- Binary logistic regression (0 vs 1) from scratch
- Multiclass softmax regression from scratch
- PyTorch verification of model behavior

## Data
The notebook expects the MNIST CSV file in the same folder:
- [Lab2/mnsit_train.csv](Lab2/mnsit_train.csv)

## How to Run
1. Open [Lab2/Lab2_ML_new.ipynb](Lab2/Lab2_ML_new.ipynb).
2. Run all cells from top to bottom.

## Outputs
- Printed metrics and classification reports
- Confusion matrices and training curves
- Example visualizations of model performance

## Notes
If you see a file-not-found error, confirm the CSV name and location match the notebook cell that loads [Lab2/mnsit_train.csv](Lab2/mnsit_train.csv).