"""Utilities for working with finite group multiplication tables."""

from collections import defaultdict

import numpy as np
from scipy.spatial.distance import cdist


def is_latin(table):
    """Check that every row and column is a permutation of range(n).

    A valid group multiplication table must be a Latin square.

    Parameters
    ----------
    table : ndarray of shape (n, n)
        Integer multiplication table.

    Returns
    -------
    bool
    """
    n = table.shape[0]
    expected = set(range(n))
    for i in range(n):
        if set(table[i]) != expected:
            return False
        if set(table[:, i]) != expected:
            return False
    return True


def element_orders(table):
    """Compute the order of each element from the multiplication table.

    The order of an element g is the smallest positive integer k such that
    g^k is the identity.

    Parameters
    ----------
    table : ndarray of shape (n, n)
        Integer multiplication table.

    Returns
    -------
    list of int
        Sorted list of element orders.
    """
    n = table.shape[0]
    orders = []
    for g in range(n):
        power = g
        for k in range(1, n + 2):
            if all(table[power, x] == x for x in range(n)):
                orders.append(k)
                break
            power = table[g, power]
        else:
            orders.append(-1)
    return sorted(orders)


def _find_identity(table):
    """Return the index of the identity element in a multiplication table."""
    n = table.shape[0]
    expected = np.arange(n)
    for e in range(n):
        if np.array_equal(table[e], expected):
            return e
    raise ValueError("No identity element found; table is not a valid group.")


def _element_order_array(table, identity):
    """Return an array of element orders (indexed by element)."""
    n = table.shape[0]
    orders = np.empty(n, dtype=int)
    for g in range(n):
        power = g
        for k in range(1, n + 1):
            if power == identity:
                orders[g] = k
                break
            power = table[g, power]
        else:
            orders[g] = -1
    return orders


def are_isomorphic(table1, table2):
    """Check whether two finite group multiplication tables are isomorphic.

    Uses element-order pruning and backtracking search.  Designed for small
    groups (n <= 12).

    Parameters
    ----------
    table1 : ndarray of shape (n, n)
        Integer multiplication table for the first group.
    table2 : ndarray of shape (m, m)
        Integer multiplication table for the second group.

    Returns
    -------
    bool
        True if there exists a group isomorphism between the two groups.
    """
    n = table1.shape[0]
    if n != table2.shape[0]:
        return False

    # Compute per-element orders
    e1 = _find_identity(table1)
    e2 = _find_identity(table2)
    orders1 = _element_order_array(table1, e1)
    orders2 = _element_order_array(table2, e2)

    # Early rejection: sorted order profiles must match
    if sorted(orders1) != sorted(orders2):
        return False

    # Partition elements by order
    parts1 = defaultdict(list)
    parts2 = defaultdict(list)
    for g in range(n):
        parts1[orders1[g]].append(g)
        parts2[orders2[g]].append(g)

    # Build search order: process elements with fewest candidates first
    search_order = sorted(range(n), key=lambda g: len(parts1[orders1[g]]))

    # Backtracking search
    phi = np.full(n, -1, dtype=int)       # phi[a] = image in group 2
    phi_inv = np.full(n, -1, dtype=int)   # inverse mapping
    assigned = np.zeros(n, dtype=bool)    # which elements of group 1 are assigned

    def backtrack(idx):
        if idx == n:
            return True

        a = search_order[idx]
        for b in parts2[orders1[a]]:
            if phi_inv[b] != -1:
                continue

            # Check consistency with all previously assigned elements
            ok = True
            for prev_idx in range(idx):
                x = search_order[prev_idx]
                # Left product: table1[a, x] -> should map to table2[b, phi[x]]
                c = table1[a, x]
                expected_c = table2[b, phi[x]]
                if phi[c] != -1 and phi[c] != expected_c:
                    ok = False
                    break
                # Right product: table1[x, a] -> should map to table2[phi[x], b]
                d = table1[x, a]
                expected_d = table2[phi[x], b]
                if phi[d] != -1 and phi[d] != expected_d:
                    ok = False
                    break
            if not ok:
                continue

            phi[a] = b
            phi_inv[b] = a
            assigned[a] = True
            if backtrack(idx + 1):
                return True
            phi[a] = -1
            phi_inv[b] = -1
            assigned[a] = False

        return False

    return backtrack(0)


def compute_signal_matrix(orbits):
    """Compute the signal matrix S from a collection of noiseless orbits.

    S_{i,j} = min_{g != h} (1/2) * (rho(x^i_e, x^j_g) - rho(x^i_e, x^j_h))^2

    For each pair of orbits (i, j), this is half the squared minimum gap
    between distances from a reference point in orbit i to all points in
    orbit j.  The choice of reference point is arbitrary since G <= O(d)
    acts by isometries.

    Parameters
    ----------
    orbits : ndarray of shape (m, n, d) or list of 2D arrays
        m orbits, each with n points in R^d. If a list, orbits[i] has shape
        (k_i, d) where k_i may vary.

    Returns
    -------
    S : ndarray of shape (m, m)
        The signal matrix.
    """
    if isinstance(orbits, np.ndarray) and orbits.ndim == 3:
        orbits = [orbits[i] for i in range(orbits.shape[0])]

    m = len(orbits)
    S = np.zeros((m, m))

    for i in range(m):
        ref = orbits[i][0:1]  # shape (1, d) — arbitrary reference point
        for j in range(m):
            dists = cdist(ref, orbits[j]).ravel()  # distances to all points in orbit j
            sorted_dists = np.sort(dists)
            gaps = np.diff(sorted_dists)
            if len(gaps) > 0:
                S[i, j] = 0.5 * np.min(gaps) ** 2

    return S


def compute_noise_matrix(orbits_clean, orbits_noisy, mult_table):
    """Compute the noise matrix N from noiseless orbits, noisy orbits, and
    the group multiplication table.

    N'_{i,j} := max_{a,b,g,h in G, g != h}
        (W_i^j)_{a,b}^{ag,bh} - (W_i^j)_{a,b}^{ag,bg}
    N = max(N,N^T)

    where W = K_noisy - K_clean is the noise tensor.
    The noise matrix measures the worst-case amount by
    which noise in an off-diagonal K entry exceeds noise in the
    corresponding on-diagonal entry.

    Parameters
    ----------
    orbits_clean : ndarray of shape (m, n, d) or list of 2D arrays
        m noiseless orbits, each with n = |G| points in R^d.
    orbits_noisy : ndarray of shape (m, n, d) or list of 2D arrays
        m noisy orbits, same structure as orbits_clean. Points must be
        in the same order (i.e., orbits_noisy[i][a] is the noisy version
        of orbits_clean[i][a]).
    mult_table : ndarray of shape (n, n), dtype int
        Group multiplication table: mult_table[a, g] = a * g (the index
        of the product of group elements a and g).

    Returns
    -------
    N : ndarray of shape (m, m)
        The noise matrix.
    """
    if isinstance(orbits_clean, np.ndarray) and orbits_clean.ndim == 3:
        orbits_clean = [orbits_clean[i] for i in range(orbits_clean.shape[0])]
    if isinstance(orbits_noisy, np.ndarray) and orbits_noisy.ndim == 3:
        orbits_noisy = [orbits_noisy[i] for i in range(orbits_noisy.shape[0])]

    m = len(orbits_clean)
    n = mult_table.shape[0]
    N_mat = np.zeros((m, m))

    idx = np.arange(n)

    for i in range(m):
        for j in range(m):
            # dists[a, c] = rho(x^i_a, x^j_c), shape (n, n)
            dists_c = cdist(orbits_clean[i], orbits_clean[j])
            dists_n = cdist(orbits_noisy[i], orbits_noisy[j])

            # rho_table[a, g] = rho(x^i_a, x^j_{ag}), shape (n, n)
            rho_c = dists_c[idx[:, None], mult_table]
            rho_n = dists_n[idx[:, None], mult_table]

            # val[a, b, g, h] = W_{a,b}^{ag,bh} - W_{a,b}^{ag,bg}
            #   = rho_n[a,g]*(rho_n[b,h] - rho_n[b,g])
            #     - rho_c[a,g]*(rho_c[b,h] - rho_c[b,g])
            rho_diff_n = rho_n[:, None, :] - rho_n[:, :, None]  # (n, n, n) [b, g, h]
            rho_diff_c = rho_c[:, None, :] - rho_c[:, :, None]

            val = (rho_n[:, None, :, None] * rho_diff_n[None, :, :, :]
                   - rho_c[:, None, :, None] * rho_diff_c[None, :, :, :])
            # shape (n, n, n, n) indexed [a, b, g, h]

            # Exclude g == h
            val[:, :, np.eye(n, dtype=bool)] = -np.inf

            N_mat[i, j] = np.max(val)

    # Symmetrize
    N_mat = np.maximum(N_mat, N_mat.T)

    return N_mat
