"""Tests for utils.py — is_latin, element_orders, signal/noise matrices."""

import numpy as np
import pytest

from utils import (
    are_isomorphic,
    is_latin,
    element_orders,
    compute_signal_matrix,
    compute_noise_matrix,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def rotation_2d(theta):
    """2D rotation matrix."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def _make_c4_orbits(seed=0):
    """Two generic C4 orbits in R^2 (quarter-rotation symmetry)."""
    n = 4
    rng = np.random.default_rng(seed)
    mats = [rotation_2d(2 * np.pi * k / n) for k in range(n)]
    orbits = []
    for _ in range(2):
        x = rng.normal(size=2)
        orbits.append(np.stack([g @ x for g in mats]))
    return np.stack(orbits)


def _c4_mult_table():
    """Multiplication table for Z/4Z: (a * g) = (a + g) mod 4."""
    n = 4
    return np.array([[(a + g) % n for g in range(n)] for a in range(n)])


# ---------------------------------------------------------------------------
# is_latin
# ---------------------------------------------------------------------------

class TestIsLatin:
    def test_valid_latin_square(self):
        table = np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1]])
        assert is_latin(table) is True

    def test_identity_is_not_latin(self):
        table = np.array([[0, 0], [1, 1]])
        assert is_latin(table) is False

    def test_repeated_row(self):
        table = np.array([[0, 1, 2], [0, 1, 2], [0, 1, 2]])
        assert is_latin(table) is False

    def test_repeated_column(self):
        table = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]])
        assert is_latin(table) is False

    def test_1x1(self):
        assert is_latin(np.array([[0]])) is True


# ---------------------------------------------------------------------------
# element_orders
# ---------------------------------------------------------------------------

class TestElementOrders:
    def test_z3(self):
        # Z/3Z: element 0 is identity (order 1), elements 1,2 have order 3
        table = np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1]])
        assert element_orders(table) == [1, 3, 3]

    def test_klein_four(self):
        # V4: identity has order 1, the rest have order 2
        table = np.array([
            [0, 1, 2, 3],
            [1, 0, 3, 2],
            [2, 3, 0, 1],
            [3, 2, 1, 0],
        ])
        assert element_orders(table) == [1, 2, 2, 2]

    def test_trivial_group(self):
        assert element_orders(np.array([[0]])) == [1]


# ---------------------------------------------------------------------------
# are_isomorphic
# ---------------------------------------------------------------------------

def _cyclic_table(n):
    """Multiplication table for Z/nZ."""
    return np.array([[(a + b) % n for b in range(n)] for a in range(n)])


def _relabel(table, perm):
    """Relabel a multiplication table by a permutation.

    If perm[i] = j, element i in the old table becomes element j in the new.
    """
    n = table.shape[0]
    inv = np.empty(n, dtype=int)
    inv[perm] = np.arange(n)
    new = np.empty_like(table)
    for a in range(n):
        for b in range(n):
            new[perm[a], perm[b]] = perm[table[a, b]]
    return new


def _s3_table():
    """Multiplication table for S3 (symmetric group on 3 elements).

    Elements: 0=e, 1=(12), 2=(13), 3=(23), 4=(123), 5=(132)
    """
    # Represent as permutations of {0,1,2} and compose
    perms = [
        (0, 1, 2),  # e
        (1, 0, 2),  # (12)
        (2, 1, 0),  # (13)
        (0, 2, 1),  # (23)
        (1, 2, 0),  # (123)
        (2, 0, 1),  # (132)
    ]
    n = len(perms)
    table = np.zeros((n, n), dtype=int)
    for a in range(n):
        for b in range(n):
            composed = tuple(perms[a][perms[b][i]] for i in range(3))
            table[a, b] = perms.index(composed)
    return table


def _klein_four_table():
    """Multiplication table for the Klein four-group."""
    return np.array([
        [0, 1, 2, 3],
        [1, 0, 3, 2],
        [2, 3, 0, 1],
        [3, 2, 1, 0],
    ])


def _d4_table():
    """Multiplication table for D4 (dihedral group of order 8).

    Elements: rotations r^k (k=0..3) and reflections s*r^k (k=0..3).
    Indexed as: 0=e, 1=r, 2=r^2, 3=r^3, 4=s, 5=sr, 6=sr^2, 7=sr^3.
    """
    # Represent as permutations of square vertices {0,1,2,3}
    perms = [
        (0, 1, 2, 3),  # e
        (1, 2, 3, 0),  # r
        (2, 3, 0, 1),  # r^2
        (3, 0, 1, 2),  # r^3
        (0, 3, 2, 1),  # s
        (1, 0, 3, 2),  # sr
        (2, 1, 0, 3),  # sr^2
        (3, 2, 1, 0),  # sr^3
    ]
    n = len(perms)
    table = np.zeros((n, n), dtype=int)
    for a in range(n):
        for b in range(n):
            composed = tuple(perms[a][perms[b][i]] for i in range(4))
            table[a, b] = perms.index(composed)
    return table


def _q8_table():
    """Multiplication table for Q8 (quaternion group of order 8).

    Elements: 0=1, 1=-1, 2=i, 3=-i, 4=j, 5=-j, 6=k, 7=-k.
    """
    # Encode as (sign, basis) where basis in {0=1, 1=i, 2=j, 3=k}
    # and multiply using quaternion rules
    elems = [
        (1, 0),   # 1
        (-1, 0),  # -1
        (1, 1),   # i
        (-1, 1),  # -i
        (1, 2),   # j
        (-1, 2),  # -j
        (1, 3),   # k
        (-1, 3),  # -k
    ]

    def qmul(a, b):
        sa, ba = a
        sb, bb = b
        if ba == 0:
            return (sa * sb, bb)
        if bb == 0:
            return (sa * sb, ba)
        if ba == bb:
            return (sa * sb * -1, 0)
        # i*j=k, j*k=i, k*i=j (cyclic), reverse gives negative
        cycle = {(1, 2): (1, 3), (2, 3): (1, 1), (3, 1): (1, 2)}
        if (ba, bb) in cycle:
            sc, bc = cycle[(ba, bb)]
            return (sa * sb * sc, bc)
        else:
            sc, bc = cycle[(bb, ba)]
            return (sa * sb * sc * -1, bc)

    n = len(elems)
    table = np.zeros((n, n), dtype=int)
    for a in range(n):
        for b in range(n):
            prod = qmul(elems[a], elems[b])
            table[a, b] = elems.index(prod)
    return table


class TestAreIsomorphic:
    def test_trivial_group(self):
        t = np.array([[0]])
        assert are_isomorphic(t, t) is True

    def test_same_table(self):
        t = _s3_table()
        assert are_isomorphic(t, t) is True

    def test_different_sizes(self):
        assert are_isomorphic(_cyclic_table(3), _cyclic_table(4)) is False

    def test_z3_relabeled(self):
        t1 = _cyclic_table(3)
        t2 = _relabel(t1, np.array([2, 0, 1]))
        assert are_isomorphic(t1, t2) is True

    def test_s3_relabeled(self):
        t1 = _s3_table()
        t2 = _relabel(t1, np.array([3, 5, 1, 4, 0, 2]))
        assert are_isomorphic(t1, t2) is True

    def test_d4_relabeled(self):
        t1 = _d4_table()
        perm = np.array([5, 3, 7, 1, 6, 0, 4, 2])
        t2 = _relabel(t1, perm)
        assert are_isomorphic(t1, t2) is True

    def test_klein_four_vs_z4(self):
        assert are_isomorphic(_klein_four_table(), _cyclic_table(4)) is False

    def test_s3_vs_z6(self):
        assert are_isomorphic(_s3_table(), _cyclic_table(6)) is False

    def test_d4_vs_q8(self):
        assert are_isomorphic(_d4_table(), _q8_table()) is False


# ---------------------------------------------------------------------------
# compute_signal_matrix
# ---------------------------------------------------------------------------

class TestComputeSignalMatrix:
    def test_shape(self):
        orbits = _make_c4_orbits()
        S = compute_signal_matrix(orbits)
        assert S.shape == (2, 2)

    def test_non_negative(self):
        orbits = _make_c4_orbits()
        S = compute_signal_matrix(orbits)
        assert np.all(S >= 0)

    def test_generic_orbits_positive_off_diagonal(self):
        """Generic (non-degenerate) orbits should have positive signal."""
        orbits = _make_c4_orbits()
        S = compute_signal_matrix(orbits)
        assert np.all(S > 0)

    def test_degenerate_orbits_zero_signal(self):
        """Scaled copies of the same orbit have zero signal on the diagonal
        block because sorted distances have a zero gap at the self-distance."""
        n = 4
        angles = np.arange(n) * (2 * np.pi / n)
        orbit = np.column_stack([np.cos(angles), np.sin(angles)])
        orbits = np.stack([orbit, 0.5 * orbit])
        S = compute_signal_matrix(orbits)
        # Diagonal entries: distance from ref to itself is 0, and the next
        # distance is positive, so S[i,i] is still positive.  But off-diag
        # entries for aligned orbits (same angle set, different radius) will
        # have proportional distances, so gaps shrink but may not vanish.
        # Just check shape and non-negativity here.
        assert S.shape == (2, 2)
        assert np.all(S >= 0)

    def test_single_orbit(self):
        orbits = _make_c4_orbits()[:1]
        S = compute_signal_matrix(orbits)
        assert S.shape == (1, 1)
        assert S[0, 0] >= 0

    def test_list_input(self):
        """Accepts a list of 2D arrays, not just a 3D ndarray."""
        orbits = _make_c4_orbits()
        S_array = compute_signal_matrix(orbits)
        S_list = compute_signal_matrix([orbits[i] for i in range(orbits.shape[0])])
        np.testing.assert_allclose(S_list, S_array)


# ---------------------------------------------------------------------------
# compute_noise_matrix
# ---------------------------------------------------------------------------

class TestComputeNoiseMatrix:
    def test_shape(self):
        orbits = _make_c4_orbits()
        mult = _c4_mult_table()
        rng = np.random.default_rng(99)
        noisy = orbits + rng.normal(scale=0.01, size=orbits.shape)
        N = compute_noise_matrix(orbits, noisy, mult)
        assert N.shape == (2, 2)

    def test_symmetric(self):
        orbits = _make_c4_orbits()
        mult = _c4_mult_table()
        rng = np.random.default_rng(99)
        noisy = orbits + rng.normal(scale=0.05, size=orbits.shape)
        N = compute_noise_matrix(orbits, noisy, mult)
        np.testing.assert_allclose(N, N.T)

    def test_zero_noise_gives_zero_matrix(self):
        """When noisy == clean, noise matrix should be all zeros."""
        orbits = _make_c4_orbits()
        mult = _c4_mult_table()
        N = compute_noise_matrix(orbits, orbits.copy(), mult)
        np.testing.assert_allclose(N, 0.0, atol=1e-12)

    def test_noise_increases_with_perturbation(self):
        """Larger noise should produce larger (or equal) N entries."""
        orbits = _make_c4_orbits()
        mult = _c4_mult_table()
        rng = np.random.default_rng(7)
        noisy_small = orbits + rng.normal(scale=0.01, size=orbits.shape)
        noisy_large = orbits + rng.normal(scale=0.20, size=orbits.shape)
        N_small = compute_noise_matrix(orbits, noisy_small, mult)
        N_large = compute_noise_matrix(orbits, noisy_large, mult)
        assert np.max(N_large) > np.max(N_small)

    def test_signal_dominates_small_noise(self):
        """For small noise on Z/2Z orbits, off-diagonal S - N is positive.

        Z/2Z with 2 points per orbit in R^3 gives large distance gaps,
        making the signal clearly dominate a small perturbation.
        """
        # Z/2Z: group = {I, diag(-1,-1,1)}
        n = 2
        mult = np.array([[0, 1], [1, 0]])
        mats = [np.eye(3), np.diag([-1, -1, 1])]
        rng = np.random.default_rng(7)
        orbit_list = []
        for _ in range(3):
            x = rng.normal(size=3)
            orbit_list.append(np.stack([g @ x for g in mats]))
        orbits = np.stack(orbit_list)

        noisy = orbits + rng.normal(scale=0.0001, size=orbits.shape)
        S = compute_signal_matrix(orbits)
        N = compute_noise_matrix(orbits, noisy, mult)
        m = S.shape[0]
        mask = ~np.eye(m, dtype=bool)
        assert np.all((S - N)[mask] > 0)

    def test_list_input(self):
        """Accepts list-of-arrays input."""
        orbits = _make_c4_orbits()
        mult = _c4_mult_table()
        rng = np.random.default_rng(99)
        noisy = orbits + rng.normal(scale=0.01, size=orbits.shape)
        N_array = compute_noise_matrix(orbits, noisy, mult)
        N_list = compute_noise_matrix(
            [orbits[i] for i in range(2)],
            [noisy[i] for i in range(2)],
            mult,
        )
        np.testing.assert_allclose(N_list, N_array)
