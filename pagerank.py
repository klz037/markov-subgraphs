import numpy as np


def build_markov_matrix(A):
    """
    input: human readable binary matrix A, adjacency matrix
    entry (i,j) is 1 when page i links to page j
    returns a regular Markov Matrix where
    M_transition[i, j] is the probability of departing from j, arriving to i
    """

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        # no way to check its binary or doesnt link to self
        raise ValueError("Adjacency Matrix must be square.")

    n = A.shape[0]

    if np.any(A < 0):
        raise ValueError("Adjacency weights cannot be negative.")
    
    M_transition = np.zeros((n, n), dtype=float)

    for source in range(n):
        outgoing_weights = A[source, :]
        total_weight = outgoing_weights.sum()

        if total_weight == 0:
            # dangling page (can transition to every page)
            M_transition[:, source] = 1 / n
        else:
            # A[j, i]  j links to i.
            M_transition[:, source] = (1/ total_weight) * outgoing_weights 
            
    #ENSURES cols sum to 1
    return M_transition



def build_regular_mm(P, beta=0.15):
    '''
    default damping factor in Google paper is 0.15
    allows random teleportation for blackhole pages
    '''
    if not 0 < beta < 1:
        raise ValueError("Beta must be betwen 0 and 1")
    
    n = P.shape[0]
    Q = np.ones((n,n)) / n

    G = (1.0-beta)*P + beta*Q
    #ENSURES G cols sum to 1, no negative entries,
    #eigenval of 1 is principle eigenvector, all other |eigenvals| <= 1
    return G, Q



def pagerank(G, ERR_BOUND=1e-7, max_iter=1000):
    '''
    power iteration to find principle eigenvector/steady state
    G is regular mm by the Google matrix, teleportation matrix can be personalized
    all other eigenvalues have magnitude strictly less than 1.
    '''
    if ERR_BOUND <= 0:
        raise ValueError("ERR_BOUND must be positive.")

    #normalize arbitrary starting vertex
    n = G.shape[0]
    x_0 = np.ones(n) / n
    errors = []
    
    while True:
        x_next = G @ x_0

        # we track errors for graphing the convergence in Experiment 1
        error = np.linalg.norm(x_next - x_0, ord=1)
        errors.append(error)
        if error < ERR_BOUND:
            break

        x_0 = x_next

    return x_0, np.array(errors)




A = np.array([
    [0, 1, 0, 0, 0],  # page A -> pages B
    [1, 0, 1, 0, 0],  
    [1, 1, 0, 0, 1],  
    [1, 0, 0, 0, 0], 
    [0, 1, 1, 1, 0],  
], dtype=float)

P = build_markov_matrix(A)

G, Q = build_regular_mm(P)
print("Teleportation matrix Q:")
print(Q)
print("Google matrix G:")
print(G)

ranks, errors = pagerank(G)

print("PageRank steady state vector:")
print(ranks)


print("Iterations:", len(errors))
print("Final L1 error:", errors[-1])








