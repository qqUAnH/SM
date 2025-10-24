import numpy as np
from .classical_spin_model import ClassicalSpinModel

class Heisenberg2D(ClassicalSpinModel):
    """2D classical Heisenberg model with nearest-neighbor interactions."""

    def __init__(self, L: int, J: float = 1.0):
        super().__init__(dim=3, n_spins=L * L)
        self.L = L
        self.J = J

    def idx(self, x, y):
        return x * self.L + y

    def neighbors(self, x, y):
        """Periodic boundary neighbors."""
        L = self.L
        return [
            ((x + 1) % L, y),
            ((x - 1) % L, y),
            (x, (y + 1) % L),
            (x, (y - 1) % L)
        ]

    def local_field(self, i):
        """Compute local field h_i = J * sum_j S_j for neighbors j."""
        x, y = divmod(i, self.L)
        h = np.zeros(3)
        for (nx, ny) in self.neighbors(x, y):
            j = self.idx(nx, ny)
            h += self.spins[j].direction
        return self.J * h

    def energy(self):
        """Total energy of the 2D lattice."""
        E = 0.0
        for x in range(self.L):
            for y in range(self.L):
                i = self.idx(x, y)
                Si = self.spins[i].direction
                for (nx, ny) in self.neighbors(x, y)[:2]:  # avoid double counting
                    j = self.idx(nx, ny)
                    Sj = self.spins[j].direction
                    E += -self.J * np.dot(Si, Sj)
        return E