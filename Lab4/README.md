# Assignment 4: Dimensionality Reduction and Clustering

## Overview
This lab implements core unsupervised learning algorithms from scratch and evaluates how dimensionality reduction affects clustering quality.

## Contents
- [Lab4/notebooks/Part1_Implementation-from-Scratch.ipynb](Lab4/notebooks/Part1_Implementation-from-Scratch.ipynb)
- [Lab4/notebooks/Part2_Comprehensive-Exp.ipynb](Lab4/notebooks/Part2_Comprehensive-Exp.ipynb)
- [Lab4/notebooks/Part3_Evaluation-Analysis.ipynb](Lab4/notebooks/Part3_Evaluation-Analysis.ipynb)
- [Lab4/modules/classes.py](Lab4/modules/classes.py)
- [Lab4/modules/utils.py](Lab4/modules/utils.py)
- [Lab4/data.csv](Lab4/data.csv)

## Key Topics
- PCA with eigen-decomposition and reconstruction error
- Autoencoder training and reconstruction loss
- K-Means with random and k-means++ initialization
- GMM with EM and multiple covariance types
- Metrics: inertia, BIC/AIC, clustering tradeoffs across dimensions

## Data
The notebooks use the Wisconsin Breast Cancer dataset in:
- [Lab4/data.csv](Lab4/data.csv)

## How to Run
1. Start with [Lab4/notebooks/Part1_Implementation-from-Scratch.ipynb](Lab4/notebooks/Part1_Implementation-from-Scratch.ipynb).
2. Continue to [Lab4/notebooks/Part2_Comprehensive-Exp.ipynb](Lab4/notebooks/Part2_Comprehensive-Exp.ipynb).
3. Finish with [Lab4/notebooks/Part3_Evaluation-Analysis.ipynb](Lab4/notebooks/Part3_Evaluation-Analysis.ipynb).

## Outputs
- PCA projections and explained variance plots
- Autoencoder bottleneck visualizations and loss curves
- K-Means and GMM cluster assignments
- Evaluation metrics and comparison charts

## Notes
The notebooks import helper classes from [Lab4/modules/classes.py](Lab4/modules/classes.py) and plotting utilities from [Lab4/modules/utils.py](Lab4/modules/utils.py).
