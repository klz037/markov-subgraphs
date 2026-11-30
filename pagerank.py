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
    n = P.shape[0]
    Q = np.ones((n,n)) / n

    #ENSURES cols sum to 1, no negative entries,
    #eigenval of 1 is principle eigenvector, all other |eigenvals| <= 1
    return (1.0-beta)*P + beta*Q



A = np.array([
    [0, 1, 0, 0, 0],  # page A -> pages B
    [1, 0, 1, 0, 0],  
    [1, 1, 0, 0, 1],  
    [1, 0, 0, 0, 0], 
    [0, 1, 1, 1, 0],  
], dtype=float)
