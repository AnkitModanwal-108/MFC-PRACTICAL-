PRACTICAL – 1

Create and transform vectors and matrices (Transpose, Conjugate)

import numpy as np

print("---- Practical 1: Transpose & Conjugate ----")

# Vector
v = np.array([2+3j, 4+2j, 1-1j])
print("Vector v =", v)

# Transpose of vector
v_T = v.T
print("Transpose of vector v^T =", v_T)

# Conjugate of vector
v_conj = np.conjugate(v)
print("Conjugate of vector =", v_conj)

# Matrix
A = np.array([[1, 2, 3], [4, 5, 6]])
print("\nMatrix A =\n", A)

# Transpose
A_T = np.transpose(A)
print("\nTranspose of A =\n", A_T)

# Conjugate
A_conj = np.conjugate(A)
print("\nConjugate of A =\n", A_conj)


---

🧮 PRACTICAL – 2

Generate matrix into echelon form and find its rank

import sympy as sp

print("---- Practical 2: Echelon Form & Rank ----")

A = sp.Matrix([[1, 2, -1],
               [2, 3, 1],
               [3, 5, 0]])

print("Matrix A =")
sp.pprint(A)

# Echelon Form
E = A.echelon_form()
print("\nEchelon Form:")
sp.pprint(E)

# Rank
print("\nRank of A =", A.rank())


---

🧮 PRACTICAL – 3

Find Cofactors, Determinant, Adjoint and Inverse

import sympy as sp

print("---- Practical 3: Cofactors, Determinant, Adjoint & Inverse ----")

A = sp.Matrix([[2, -1, 0],
               [1, 2, 3],
               [0, 1, 1]])

print("Matrix A =")
sp.pprint(A)

print("\nDeterminant =", A.det())
print("\nCofactor Matrix =")
sp.pprint(A.cofactor_matrix())

print("\nAdjoint Matrix =")
sp.pprint(A.adjugate())

print("\nInverse of A =")
sp.pprint(A.inv())


---

🧮 PRACTICAL – 4

Solve Homogeneous & Non-Homogeneous system (Gauss Elimination)

import sympy as sp

print("---- Practical 4: Gauss Elimination ----")

A = sp.Matrix([[2, 1, -1],
               [-3, -1, 2],
               [-2, 1, 2]])
b = sp.Matrix([8, -11, -3])

print("Augmented Matrix [A|b] =")
sp.pprint(A.row_join(b))

sol = A.gauss_jordan_solve(b)
print("\nSolution (x, y, z) =", sol)


---

🧮 PRACTICAL – 5

Solve Homogeneous system using Gauss-Jordan method

import sympy as sp

print("---- Practical 5: Gauss-Jordan Method (Homogeneous) ----")

A = sp.Matrix([[1, 2, -1],
               [2, 3, 1],
               [1, -1, 2]])

print("Matrix A =")
sp.pprint(A)

# Homogeneous system => AX = 0
sol = A.nullspace()
print("\nSolution space of AX=0:")
sp.pprint(sol)


---

🧮 PRACTICAL – 6

Generate basis of Column, Row, Null & Left Null Space

import sympy as sp

print("---- Practical 6: Basis of Spaces ----")

A = sp.Matrix([[1, 2, 3],
               [2, 4, 6],
               [1, 1, 1]])

print("Matrix A =")
sp.pprint(A)

print("\nColumn Space Basis:")
sp.pprint(A.columnspace())

print("\nRow Space Basis:")
sp.pprint(A.rowspace())

print("\nNull Space Basis:")
sp.pprint(A.nullspace())

print("\nLeft Null Space Basis:")
sp.pprint(A.T.nullspace())


---

🧮 PRACTICAL – 7

Check Linear Dependence & Generate Linear Combination

import sympy as sp

print("---- Practical 7: Linear Dependence & Combination ----")

v1 = sp.Matrix([1, 2, 3])
v2 = sp.Matrix([2, 4, 6])
v3 = sp.Matrix([1, 0, 1])

M = sp.Matrix.hstack(v1, v2, v3)
print("Matrix formed by vectors =")
sp.pprint(M)

# Check dependence
print("\nRank =", M.rank())
if M.rank() < M.shape[1]:
    print("Vectors are Linearly Dependent")
else:
    print("Vectors are Linearly Independent")

# Linear combination example
a, b, c = sp.symbols('a b c')
comb = a*v1 + b*v2 + c*v3
print("\nLinear Combination =")
sp.pprint(comb)


---

🧮 PRACTICAL – 8

Orthonormal Basis using Gram-Schmidt Process

import sympy as sp

print("---- Practical 8: Gram-Schmidt Process ----")

v1 = sp.Matrix([1, 1, 0])
v2 = sp.Matrix([1, 0, 1])

B = [v1, v2]
Q, _ = sp.Matrix.hstack(*B).QRdecomposition()

print("Orthonormal Basis =")
sp.pprint(Q)


---

🧮 PRACTICAL – 9

Diagonalization & Cayley–Hamilton Theorem

import numpy as np
import sympy as sp

print("---- Practical 9: Diagonalization & Cayley–Hamilton ----")

A = np.array([[1, 3, 3],
              [3, 1, 3],
              [6, -3, 4]])

print("Matrix A =\n", A)

eigenvalues, eigenvectors = np.linalg.eig(A)
print("\nEigenvalues =", eigenvalues)
print("\nEigenvectors =\n", eigenvectors)

rank = np.linalg.matrix_rank(eigenvectors)
if rank == A.shape[0]:
    print("\nMatrix is Diagonalizable.")
else:
    print("\nMatrix is NOT Diagonalizable.")

# Cayley-Hamilton check
p = sp.Symbol('p')
A_sym = sp.Matrix(A)
char_poly = A_sym.charpoly(p)
print("\nCharacteristic Polynomial:", char_poly.as_expr())

sub_val = sum([
    coeff * (A_sym ** i)
    for i, coeff in enumerate(reversed(char_poly.all_coeffs()))
])

print("\nSubstituting A into polynomial gives:")
sp.pprint(sub_val)


---

🧮 PRACTICAL – 10

Application: Code & Decode message using Matrix

import numpy as np

print("---- Practical 10: Coding & Decoding ----")

message = "LINEAR"
print("Original Message:", message)

# Convert to numbers (A=1, B=2,..., Z=26)
msg_nums = [ord(c) - 64 for c in message]
print("Numeric Form:", msg_nums)

A = np.array([[2, 3], [1, 4]])  # Non-singular coding matrix
print("\nCoding Matrix =\n", A)

# Encode (2 letters at a time)
encoded = []
for i in range(0, len(msg_nums), 2):
    pair = np.array([[msg_nums[i]], [msg_nums[i+1]]])
    encoded_pair = np.dot(A, pair)
    encoded.append(encoded_pair)
print("\nEncoded Pairs:")
print(encoded)

# Decode
A_inv = np.linalg.inv(A)
decoded = []
for pair in encoded:
    dec = np.dot(A_inv, pair)
    decoded.extend(np.round(dec).astype(int))
print("\nDecoded Numeric:", decoded)
print("Decoded Message:", ''.join(chr(int(n) + 64) for n in decoded))


---

🧮 PRACTICAL – 11

Compute Gradient of Scalar Field

import sympy as sp

print("---- Practical 11: Gradient ----")

x, y, z = sp.symbols('x y z')
f = x**2 + y**2 + z**2
grad = [sp.diff(f, var) for var in (x, y, z)]
print("f =", f)
print("Gradient =", grad)


---

🧮 PRACTICAL – 12

Compute Divergence of Vector Field

import sympy as sp

print("---- Practical 12: Divergence ----")

x, y, z = sp.symbols('x y z')
F = (x*y, y*z, z*x)
div = sum(sp.diff(F[i], var) for i, var in enumerate((x, y, z)))
print("Vector Field F =", F)
print("Divergence =", div)


---

🧮 PRACTICAL – 13

Compute Curl of Vector Field

import sympy as sp

print("---- Practical 13: Curl ----")

x, y, z = sp.symbols('x y z')
F = (y*z, z*x, x*y)

curl = (sp.diff(F[2], y) - sp.diff(F[1], z),
        sp.diff(F[0], z) - sp.diff(F[2], x),
        sp.diff(F[1], x) - sp.diff(F[0], y))
print("Vector Field F =", F)
print("Curl =", curl)
