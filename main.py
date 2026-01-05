import numpy as np
from numpy.linalg import det, inv, eig


def gauss_seidel(A, b, tol=1e-10, max_iter=1000):
    n = len(A)
    x = np.zeros(n)

    for iteration in range(max_iter):
        x_new = np.copy(x)
        for i in range(n):
            s1 = sum(A[i, j] * x_new[j] for j in range(i)) #j < i
            s2 = sum(A[i, j] * x[j] for j in range(i + 1, n))  #j>i
            x_new[i] = (b[i] - s1 - s2) / A[i, i]
        if np.linalg.norm(x_new - x, ord=np.inf) < tol:
            break
        x = x_new
    return x

def main():
    A = np.array([[20, 1, -2],
                  [3, 20, -1],
                  [2, -3, 20]], dtype=float)

    b = np.array([17, -18, 25], dtype=float)

    print("Матрица A:\n", A)

    print("\n--- Direct Methods ---")
    print("Determinant:", det(A))
    print("Inverse of A:\n", inv(A))
    eigvals, eigvecs = eig(A)
    print("Eigenvectors:\n", eigvecs)

    x_direct = np.linalg.solve(A, b)  #Ax=b
    print("Solution (Direct method):", x_direct)

    print("\n--- Iterative Methods (Gauss-Seidel) ---")
    x_iter = gauss_seidel(A, b)
    print("Solution (Iterative method):", x_iter)

if __name__ == "__main__":
    main()
