import numpy as np
import time

state = {
    0 : "City",
    1 : "Suburbs",
    #2 : "Rainy"
}
#states are C(M)

A = np.array([[.95, .03],
              [.05, .97]
            ])
# i, j row, col is depart vertex j -> arrive vertex i

#columns as rows sum to probability 1
M = np.transpose(A)

"""
Random Walk/Surfer
rng = np.random.default_rng()

n=15
start_state = 0
curr_state = start_state
print(state[curr_state], "-->", end=" ")

while n != 1:
    curr_state = rng.choice(2, p=M[curr_state])
    print(state[curr_state], "-->", end=" ")
    n-=1
print("STOP")
"""

"""
# steady state vector
# Monte Carlo Simulation rollout
steps = 10**6
start_state = 0 #arbitrary
curr_state = start_state
#M@pi = pi - ROUSSEAU, 2010 paper
pi = np.array([0, 0]) #pi is the principle eigenvector associated to \lamba = 1
pi[start_state] = 1

i = 0
while i<steps:
    curr_state = np.random.choice([0,1], p=M[curr_state])
    pi[curr_state]+=1
    i +=1

#normalized s.t. cols of pi sum to 1
print("π = ", pi/steps)
"""


# Matrix Powers vs Diagonalizing
k=1000000


start = time.perf_counter()
#result = np.linalg.matrix_power(M, k)
result = M
i=0

while i<k:
    result = M @ result
    i+=1


end = time.perf_counter()
elapsed = end - start


print(result)
print(f"Elapsed time: {elapsed:.4f} seconds")


start = time.perf_counter()

eigenvals, P = np.linalg.eig(M) #eigh for symmetric
print(eigenvals)
#D = np.diag(eigenvalues)
P_inv = np.linalg.inv(P)
#M_new = P @ D @ P_inv

eigenvals_k = eigenvals ** k
D = np.diag(eigenvals_k)
result = P @ D @ P_inv

end = time.perf_counter()
elapsed = end - start


print(result)
print(f"Elapsed time: {elapsed:.4f} seconds")




