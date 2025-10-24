import numpy as np
from abc import ABC, abstractmethod


class Spin:
    """A single spin in n-dimensional space."""

    def __init__(self, n: int, dim: int):
        self.n = n                     # spin ID
        self.dim = dim                 # dimensionality
        self.direction = self.random_unit_vector()
        self.history = []              # list of direction vectors

    def random_unit_vector(self):
        """Generate a random unit vector in `dim` dimensions."""
        vec = np.random.normal(0, 1, self.dim)
        return vec / np.linalg.norm(vec)

    def record(self):
        """Save current direction to history."""
        self.history.append(self.direction.copy())

    def update(self, new_dir):
        """Update direction and record history."""
        self.direction = new_dir / np.linalg.norm(new_dir)
        self.record()

