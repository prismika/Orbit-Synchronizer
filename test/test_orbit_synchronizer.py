"""Tests for OrbitSynchronizer."""

import numpy as np
import pytest

from orbit_synchronizer import OrbitSynchronizer
from utils import is_latin, element_orders


RNG_SEED = 4815


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def rotation_2d(theta):
    """2D rotation matrix."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def make_orbits(group_matrices, n_orbits, n_features, seed=0):
    """
    Generate noiseless orbits from a list of group action matrices.

    Each orbit is built by applying every group element to a random point,
    then shuffling the point order (to simulate unknown labeling).

    Returns ndarray of shape (n_orbits, |G|, n_features).
    """
    rng = np.random.default_rng(seed)
    n = len(group_matrices)
    orbits = np.empty((n_orbits, n, n_features))
    for i in range(n_orbits):
        x = rng.normal(size=n_features)
        orbit = np.stack([g @ x for g in group_matrices])
        orbits[i] = orbit[rng.permutation(n)]
    return orbits



# ---------------------------------------------------------------------------
# Group definitions
# ---------------------------------------------------------------------------

def _z3_group():
    """Z/3Z acting on R^2 by rotations."""
    return [rotation_2d(2 * np.pi * k / 3) for k in range(3)]


def _klein_four_group():
    """Klein four-group acting on R^2."""
    return [
        np.eye(2),
        np.diag([1, -1]),
        np.diag([-1, 1]),
        np.diag([-1, -1]),
    ]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def z3_orbits():
    return make_orbits(_z3_group(), n_orbits=5, n_features=2, seed=42)


@pytest.fixture
def klein_orbits():
    return make_orbits(_klein_four_group(), n_orbits=5, n_features=2, seed=42)


# ---------------------------------------------------------------------------
# Input validation tests
# ---------------------------------------------------------------------------

class TestValidation:
    def test_rejects_non_3d_input(self):
        sync = OrbitSynchronizer(random_state=RNG_SEED)
        with pytest.raises(ValueError, match="3D array"):
            sync.fit(np.zeros((4, 5)))

    def test_rejects_non_positive_seed_orbits(self):
        with pytest.raises(ValueError):
            OrbitSynchronizer(num_seed_orbits=0, random_state=RNG_SEED)

    def test_warns_single_seed_orbit(self):
        with pytest.warns(UserWarning, match="1 seed orbit"):
            OrbitSynchronizer(num_seed_orbits=1, random_state=RNG_SEED)


# ---------------------------------------------------------------------------
# K tensor tests
# ---------------------------------------------------------------------------

class TestKTensor:
    def test_shape(self, z3_orbits):
        sync = OrbitSynchronizer(random_state=RNG_SEED)
        n = z3_orbits.shape[1]
        n_seed = 3
        seed_orbits = [z3_orbits[i] for i in range(n_seed)]
        K = sync._compute_K_tensor(seed_orbits, n)
        D = n_seed * n * n
        assert K.shape == (D, D)

    def test_symmetry(self, z3_orbits):
        sync = OrbitSynchronizer(random_state=RNG_SEED)
        n = z3_orbits.shape[1]
        seed_orbits = [z3_orbits[i] for i in range(3)]
        K = sync._compute_K_tensor(seed_orbits, n)
        np.testing.assert_allclose(K, K.T, atol=1e-12)


# ---------------------------------------------------------------------------
# End-to-end tests
# ---------------------------------------------------------------------------

class TestZ3EndToEnd:
    """End-to-end test with Z/3Z (cyclic group of order 3)."""

    @pytest.fixture(autouse=True)
    def _fit(self, z3_orbits):
        self.sync = OrbitSynchronizer(num_seed_orbits=3, random_state=RNG_SEED)
        self.sync.fit(z3_orbits)

    def test_group_order(self):
        assert self.sync.n_group_elements_ == 3

    def test_group_shape(self):
        G = self.sync.action_tensor_
        assert G.ndim == 4
        assert G.shape[0] == 3
        assert G.shape[2] == 3
        assert G.shape[3] == 3

    def test_permutation_matrices(self):
        """Each action_tensor_[g, i] should be a {0,1} permutation matrix."""
        G = self.sync.action_tensor_
        for g in range(G.shape[0]):
            for i in range(G.shape[1]):
                mat = G[g, i]
                np.testing.assert_array_equal(mat, mat.astype(int))
                np.testing.assert_array_equal(mat.sum(axis=0), np.ones(3))
                np.testing.assert_array_equal(mat.sum(axis=1), np.ones(3))

    def test_multiplication_table_is_latin(self):
        assert is_latin(self.sync.multiplication_table_)

    def test_element_orders(self):
        orders = element_orders(self.sync.multiplication_table_)
        assert orders == [1, 3, 3]

    def test_errors_are_small(self):
        assert np.all(self.sync.errors_ < 1.0)


class TestKleinFourEndToEnd:
    """End-to-end test with the Klein four-group."""

    @pytest.fixture(autouse=True)
    def _fit(self, klein_orbits):
        self.sync = OrbitSynchronizer(num_seed_orbits=3, random_state=RNG_SEED)
        self.sync.fit(klein_orbits)

    def test_group_order(self):
        assert self.sync.n_group_elements_ == 4

    def test_multiplication_table_is_latin(self):
        assert is_latin(self.sync.multiplication_table_)

    def test_element_orders(self):
        orders = element_orders(self.sync.multiplication_table_)
        assert orders == [1, 2, 2, 2]

    def test_permutation_matrices(self):
        G = self.sync.action_tensor_
        n = G.shape[0]
        for g in range(n):
            for i in range(G.shape[1]):
                mat = G[g, i]
                np.testing.assert_array_equal(mat, mat.astype(int))
                np.testing.assert_array_equal(mat.sum(axis=0), np.ones(n))
                np.testing.assert_array_equal(mat.sum(axis=1), np.ones(n))

    def test_errors_are_small(self):
        assert np.all(self.sync.errors_ < 1.0)
