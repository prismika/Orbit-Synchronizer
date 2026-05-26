"""
OrbitSynchronizer: Reconstruct finite group actions from noisy, unlabeled orbit data.
"""

import warnings

import numpy as np
import numpy.linalg as la
import cvxpy as cp
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans


class OrbitSynchronizer:
    """
    Reconstruct finite group actions from noisy orbits.

    Uses SDP + spectral clustering on seed orbits, then
    a linear program to extend the recovered action to remaining orbits.
    All orbits must have the same size, equal to the group order.

    Parameters
    ----------
    num_seed_orbits : int, default=None
        Number of orbits to use for the SDP. More seeds give a better signal
        but increase the SDP size.
    scs_eps : float, default=1e-2
        Convergence tolerance for the SCS solver.
    random_state : int, RandomState instance or None, default=None
        Seed passed through to the internal KMeans call in the group-recovery
        step, so that downstream results are deterministic within a run.

    Attributes (available after fit)
    --------------------------------
    action_tensor_ : ndarray of shape (n, n_orbits, n, n)
        Recovered action tensor V. action_tensor_[g, i] is the permutation
        matrix of shape (n,n) for group element g acting on orbit i.
    equivariance_tensor_ : ndarray of shape (D, D) where D = num_seed_orbits * n**2
        Equivariance tensor Q from the SDP solution, encoding the group action
        on the seed orbits only. The chapter defines Q as a 6-tensor
        (Q_i^j)_{a,b}^{c,d}; here it is stored in its flattened PSD-matrix form
        with rows/columns indexed by (i, a, b) → i * n**2 + a * n + b.
    multiplication_table_ : ndarray of shape (n, n)
        Group multiplication table. Entry (i, j) is the index of g_i * g_j.
    n_group_elements_ : int
        Group order |G| (= orbit size).
    errors_ : ndarray of shape (n,)
        Per-element equivariance error. That is, entry i reports the Frobenius distance
        between the full distance matrix on all orbits and the distance matrix with the
        rows and columns permuted by the ith group element.
    """

    def __init__(self, num_seed_orbits=None, scs_eps=1e-2, random_state=None):
        if num_seed_orbits is not None:
            if num_seed_orbits <= 0:
                raise ValueError("num_seed_orbits must be positive")
            if num_seed_orbits <= 1:
                warnings.warn(
                    "Group recovery is often impossible with only 1 seed orbit. "
                    "Consider using at least 2."
                )
        self.num_seed_orbits = num_seed_orbits
        self.scs_eps = scs_eps
        self.random_state = random_state

    def fit(self, X):
        """
        Fit the orbit synchronizer to orbit data.

        Parameters
        ----------
        X : ndarray of shape (n_orbits, n, n_features)
            Collection of noisy orbits. Each orbit X[i] contains n points
            in R^{n_features}. The points are unlabeled (arbitrary order).

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=float)
        if X.ndim != 3:
            raise ValueError(
                f"X must be a 3D array of shape (n_orbits, orbit_size, n_features), "
                f"got shape {X.shape}"
            )

        n_orbits, n, n_features = X.shape
        self.n_group_elements_ = n
        if self.num_seed_orbits is None:
            self.num_seed_orbits = n_orbits

        n_seed = min(self.num_seed_orbits, n_orbits)
        seed_orbits = [X[i] for i in range(n_seed)]

        K_flat = self._compute_K_tensor(seed_orbits, n)
        P_flat = self._solve_sdp(K_flat, n_seed, n)
        G = self._recover_group(P_flat, n_seed, n)

        # Annex remaining orbits via linear program
        processed_orbits = list(seed_orbits)
        for idx in range(n_seed, n_orbits):
            new_orbit = X[idx]
            K_column = self._compute_K_for_new_orbit(processed_orbits, new_orbit, n)
            G_new = self._annex_orbit(G, K_column, n)
            G = np.concatenate([G, G_new[:, np.newaxis, :, :]], axis=1)
            processed_orbits.append(new_orbit)

        self.action_tensor_ = G
        self.equivariance_tensor_ = P_flat
        self.multiplication_table_ = self._compute_multiplication_table(G, n)
        self.errors_ = self._compute_errors(processed_orbits, G, n)

        return self

    def _compute_K_tensor(self, seed_orbits, n):
        """
        Build the distance-based K tensor for seed orbits.

        K[i,j, a,b, c,d] = dist(x^i_a, x^j_c) * dist(x^i_b, x^j_d)

        Stored as a 2D matrix of shape (D, D) where D = n_seed * n^2,
        with flattening (i, a, b) -> i*n^2 + a*n + b.
        """
        n_seed = len(seed_orbits)
        D = n_seed * n * n
        K_flat = np.zeros((D, D))

        for i in range(n_seed):
            for j in range(n_seed):
                cross_dist = cdist(seed_orbits[i], seed_orbits[j])
                K_block = cross_dist[:, :, None, None] * cross_dist[None, None, :, :]
                K_block = K_block.transpose(0, 2, 1, 3).reshape(n * n, n * n)

                row_start = i * n * n
                col_start = j * n * n
                K_flat[row_start:row_start + n * n,
                       col_start:col_start + n * n] = K_block

        return K_flat

    def _solve_sdp(self, K_flat, n_seed, n):
        """
        Solve the orbit synchronizer SDP to find the equivariance tensor P.

        Maximizes tr(P @ K) subject to P >> 0, P >= 0, quadruple stochasticity,
        unit diagonal, and mapping constraints.
        """
        D = n_seed * n * n
        P_flat = cp.Variable((D, D), PSD=True)

        constraints = [P_flat >= 0]

        # Quadruple stochasticity: for each block, summing the 4-tensor
        # over any single index gives 1.
        for i in range(n_seed):
            for j in range(n_seed):
                row_start = i * n * n
                col_start = j * n * n
                block = P_flat[row_start:row_start + n * n,
                               col_start:col_start + n * n]

                for b in range(n):
                    row_indices = list(range(b, n * n, n))
                    constraints.append(
                        cp.sum(block[row_indices, :], axis=0) == 1
                    )

                for a in range(n):
                    constraints.append(
                        cp.sum(block[a * n:(a + 1) * n, :], axis=0) == 1
                    )

                for d in range(n):
                    col_indices = list(range(d, n * n, n))
                    constraints.append(
                        cp.sum(block[:, col_indices], axis=1) == 1
                    )

                for c in range(n):
                    constraints.append(
                        cp.sum(block[:, c * n:(c + 1) * n], axis=1) == 1
                    )

                for a in range(n):
                    for c in range(n):
                        # Theoretically the following constraint should be an
                        # equality constraint, but it is equivalent to enforce
                        # the following inequality given the other constraints.
                        constraints.append(block[a * n + a, c * n + c] >= 1)

        # Theoretically the following constraint should be an
        # equality constraint, but it is equivalent to enforce
        # the following inequality given the other constraints.
        constraints.append(cp.diag(P_flat) >= 1)

        objective = cp.Maximize(cp.trace(P_flat @ K_flat))
        problem = cp.Problem(objective, constraints)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="cvxpy")
            warnings.filterwarnings("ignore", category=UserWarning, module="scs")
            problem.solve(solver=cp.SCS, eps=self.scs_eps)

        self.sdp_status_ = problem.status

        if P_flat.value is None:
            raise RuntimeError("SDP solver failed to find a solution")

        return P_flat.value

    def _recover_group(self, P_flat, n_seed, n):
        """
        Recover group structure from the equivariance tensor P via spectral clustering.

        Eigendecomposes P and clusters the top-n eigenvectors with KMeans to
        locate n cluster centers in the spectral embedding. For each orbit i
        and each center c_k, builds the n×n cost matrix of squared distances
        from the embedded pair-indices (i, a, b) to c_k, then uses a
        linear sum assignment solver to pick the permutation
        minimizing the total cost. This guarantees each recovered slice is a
        valid permutation matrix.

        Returns G of shape (n, n_seed, n, n) where G[g, i, a, b] = 1 means
        element g maps point b to point a in orbit i.
        """
        eigvals, eigvecs = la.eigh(P_flat)
        cluster_embedding = eigvecs[:, -n:]

        kmeans = KMeans(n_clusters=n, n_init=10, random_state=self.random_state)
        kmeans.fit(cluster_embedding)
        centers = kmeans.cluster_centers_

        sq_dists = cdist(cluster_embedding, centers, metric='sqeuclidean')
        sq_dists = sq_dists.reshape(n_seed, n, n, n)

        G = np.zeros((n, n_seed, n, n))
        for i in range(n_seed):
            for k in range(n):
                row_ind, col_ind = linear_sum_assignment(sq_dists[i, :, :, k])
                G[k, i, row_ind, col_ind] = 1.0

        return G

    def _compute_K_for_new_orbit(self, processed_orbits, new_orbit, n):
        """
        Compute the K tensor column between all processed orbits and a new orbit.

        Returns K_column of shape (n_processed * n^2, n^2) where
        K_column[i*n^2 + a*n + b, c*n + d] = dist(x^i_a, x^new_c) * dist(x^i_b, x^new_d).
        """
        blocks = []
        for orbit in processed_orbits:
            cross_dist = cdist(orbit, new_orbit)
            K_block = cross_dist[:, :, None, None] * cross_dist[None, None, :, :]
            K_block = K_block.transpose(0, 2, 1, 3).reshape(n * n, n * n)
            blocks.append(K_block)
        return np.vstack(blocks)

    def _annex_orbit(self, G, K_column, n):
        """
        Annex a new orbit: extend the group action via linear program (the seed orbit heuristic).

        Given the current action G on processed orbits and the K tensor column
        for a new orbit, solves a linear program to find the action on the new orbit.

        Parameters
        ----------
        G : ndarray of shape (n, n_processed, n, n)
            Current group action on processed orbits.
        K_column : ndarray of shape (n_processed * n^2, n^2)
        n : int
            Group order.

        Returns
        -------
        G_new : ndarray of shape (n, n, n)
            Permutation matrices for the new orbit.
        """
        n_processed = G.shape[1]
        # G_flat: (n_processed * n^2, n) where column g holds the flattened
        # permutation matrices for group element g across all processed orbits.
        G_flat = G.transpose(1, 2, 3, 0).reshape(n_processed * n * n, n)

        V = cp.Variable((n, n, n))
        constraints = [
            V >= 0,
            V.sum(axis=0) == 1,  # each (a, b) pair assigned to exactly one g
            V.sum(axis=1) == 1,  # each g is a permutation: columns sum to 1
            V.sum(axis=2) == 1,  # each g is a permutation: rows sum to 1
        ]

        V_flat = cp.reshape(V, (n, n * n), order='C')  # (n, n^2)
        objective_matrix = K_column.T @ G_flat       # (n^2, n)
        objective = cp.Maximize(cp.trace(V_flat @ objective_matrix))

        problem = cp.Problem(objective, constraints)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            problem.solve()

        if V.value is None:
            raise RuntimeError("Linear program solver failed for orbit annexation")

        # Round to nearest permutation matrix. The linear relaxation optimizes
        # over triply stochastic tensors, whose vertices are not necessarily
        # binary, so we project each slice via linear assignment to
        # guarantee a valid permutation.
        V_rounded = np.zeros_like(V.value)
        for g in range(n):
            row_ind, col_ind = linear_sum_assignment(-V.value[g])
            V_rounded[g, row_ind, col_ind] = 1.0
        return V_rounded

    def _compute_multiplication_table(self, G, n):
        """
        Compute the group multiplication table from recovered permutations.

        Composes permutation pairs across all orbits and matches the result
        to the closest known element by L1 distance.
        """
        n_orbits = G.shape[1]
        perms = np.argmax(G, axis=2)  # (n, n_orbits, n)
        fingerprints = perms.reshape(n, n_orbits * n)

        table = np.zeros((n, n), dtype=np.int64)
        for g_idx in range(n):
            for h_idx in range(n):
                composed = np.concatenate([
                    perms[g_idx, i, perms[h_idx, i]]
                    for i in range(n_orbits)
                ])
                distances = np.sum(np.abs(fingerprints - composed), axis=1)
                table[g_idx, h_idx] = np.argmin(distances)

        return table

    def _compute_errors(self, orbits, G, n):
        """
        Compute per-element equivariance errors.

        For each group element, builds the global permutation across all orbit
        points and measures how well it preserves the pairwise distance
        matrix (Frobenius norm of the difference).
        """
        n_orbits = len(orbits)
        X = np.vstack(orbits)
        N = X.shape[0]
        D_mat = cdist(X, X)

        errors = np.empty(n)
        for g in range(n):
            perm = np.empty(N, dtype=int)
            for i in range(n_orbits):
                offset = i * n
                perm[offset:offset + n] = offset + np.argmax(G[g, i], axis=0)
            errors[g] = la.norm(D_mat[np.ix_(perm, perm)] - D_mat, 'fro')

        return errors
