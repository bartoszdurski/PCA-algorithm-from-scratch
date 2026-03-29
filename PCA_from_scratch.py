import pandas as pd
import numpy as np
from numpy.linalg._linalg import EigResult
import matplotlib.pyplot as plt

np.set_printoptions(linewidth=300, precision=4, suppress=True)  # Adjusting width of numpy output

vine_data = pd.read_csv('Wine.csv')

vine_data.drop(columns='Customer_Segment', axis = 1, inplace = True)
vine_data = vine_data.dropna()
vine_data = vine_data.to_numpy()

def standarize (data: np.ndarray) -> np.ndarray:
    data = (data - data.mean(axis=0)) / data.std(axis=0, ddof=1)
    return data

def compute_covariance_matrix (data: np.ndarray) -> np.ndarray:
    return np.cov(data, rowvar = False)

def eigen_decomposition (covariance_matrix: np.ndarray) -> EigResult:
    return np.linalg.eig(covariance_matrix)

def plot_eig_result (eig_result: EigResult):
    eigenvalues = eig_result.eigenvalues

    labels = [f"PC{i+1}" for i in range(len(eigenvalues))]

    plt.figure(figsize=(10, 6))
    plt.bar(labels, eigenvalues, color='royalblue', edgecolor='black')

    plt.title('Scree Plot - eigenvalues')
    plt.xlabel('Principal Components')
    plt.ylabel('Eigenvalue - variance amount')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.show()

def dot_product (standarized_data, projection_matrix) -> np.ndarray:
    return np.dot(standarized_data, projection_matrix)

standarized_data = standarize(vine_data)
covariance_matrix = compute_covariance_matrix(standarized_data)
eig_values = eigen_decomposition(covariance_matrix).eigenvalues
eig_vectors = eigen_decomposition(covariance_matrix).eigenvectors
plot_eig_result(eigen_decomposition(covariance_matrix))
best_eig_values = np.array(eig_values[:3])
best_eig_vectors = np.array(eig_vectors[:3]).T
data_after_PCA = dot_product(standarized_data, best_eig_vectors)

df_pca = pd.DataFrame(data_after_PCA, columns = ['PC1', 'PC2', 'PC3'])

print(df_pca.head())

explained_variance_percentage = sum(eig_values[:3]) / sum(eig_values) * 100
print(f"PC1, PC2 and PC3 explain {explained_variance_percentage} % of variance")