# PCA from Scratch

This project is an implementation of the Principal Component Analysis (PCA) algorithm, written entirely from scratch in Python. 

Instead of relying on pre-built machine learning libraries (such as `scikit-learn`), this project demonstrates the mathematical foundation of dimensionality reduction step-by-step, utilizing matrix operations provided by the `numpy` library.

## Key Features
The project performs the complete PCA pipeline, which includes:
1. **Data Standardization** (Z-score normalization).
2. **Covariance Matrix Computation** for the standardized features.
3. **Eigen Decomposition** - calculating the eigenvalues and eigenvectors.
4. **Visualization** (Scree Plot) - generating a bar chart to show the amount of variance explained by each Principal Component (PC).
5. **Data Projection** - projecting the original data onto the new, lower-dimensional space using the dot product.

## File Structure
* `PCA_from_scratch.py` - The main Python script containing the functions and core logic of the algorithm.
* `PCA_from_scratch.ipynb` - A Jupyter Notebook containing the same code, ideal for interactive execution and visualizing outputs.
* `Wine.csv` - The classic wine dataset used to test the algorithm. The classification target column (`Customer_Segment`) is dropped prior to the analysis.
* `requirements.txt` - A text file containing the environment dependencies.

## Requirements and Installation

To run this project, make sure you have Python installed. The code primarily relies on the following libraries:
* `pandas` (for loading and handling the dataset)
* `numpy` (for mathematical and matrix operations)
* `matplotlib` (for plotting the results)

You can install the required packages using the provided `requirements.txt` file:

```bash
pip install -r requirements.txt
