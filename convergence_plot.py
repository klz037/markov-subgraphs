import pagerank as pg
import numpy as np
import matplotlib.pyplot as plt


A = np.array([
    [0, 1, 0, 0, 0],  # page A -> pages B
    [1, 0, 1, 0, 0],  
    [1, 1, 0, 0, 1],  
    [1, 0, 0, 0, 0], 
    [0, 1, 1, 1, 0],  
], dtype=float)

P = pg.build_markov_matrix(A)

G, Q = pg.build_regular_mm(P)
print("Teleportation matrix Q:")
print(Q)
print("Google matrix G:")
print(G)

ranks, errors = pg.pagerank(G)

print("PageRank steady state vector:")
print(ranks)


print("Iterations:", len(errors))
print("Final L1 error:", errors[-1])


iterations = np.arange(1, len(errors) + 1)
plt.semilogy(
    iterations,
    errors,
    marker="o",
    markersize=4,
    label="Observed L1 error"
)

plt.xlabel("Iteration $k$")
plt.ylabel(r"$\|x_{k+1} - x_k\|_1$")
plt.title("Convergence of PageRank Power Iteration")
plt.grid(True, which="both", linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.show()
