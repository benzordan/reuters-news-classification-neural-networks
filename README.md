# Multi-Class News Classification Using Dense Neural Networks

CM3015 Machine Learning and Neural Networks coursework (BSc Computer Science, University of London).

## Overview

This project classifies Reuters newswires (11,228 articles, 46 topic classes) using dense neural networks built with TensorFlow/Keras. It follows Chollet's machine learning workflow: establish a naive baseline, build a model that beats it, deliberately overfit, then regularise and tune.

## Contents

- `MachineLearningAssignment.ipynb`: the full notebook with code, charts and written analysis.

## Workflow

1. Load the Reuters dataset from `keras.datasets` and encode each newswire as a multi-hot vector.
2. Examine class imbalance and choose weighted F1 and AUC alongside accuracy.
3. Set a naive most-frequent-class baseline.
4. Train a single-layer perceptron, then a higher-capacity model that overfits.
5. Apply dropout and L1/L2 regularisation, and tune hyperparameters with Keras Tuner (RandomSearch and Hyperband).
6. Retrain the tuned model and compare wider, deeper and narrower architectures.
7. Interpret results through the bias-variance tradeoff.

## Results

Test accuracy was about 0.80 for every tuned dense model, compared with 0.77 for the single-layer perceptron and 0.35 for the naive baseline.

## Tech stack

Python, TensorFlow/Keras, Keras Tuner, NumPy, pandas, scikit-learn, Matplotlib

## Running

    pip install tensorflow keras-tuner numpy pandas scikit-learn matplotlib jupyter
    jupyter notebook MachineLearningAssignment.ipynb

## Author

Ben Zordan
