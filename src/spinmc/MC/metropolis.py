import numpy as np
from ..classical_spin_model import ClassicalSpinModel
from ..spin import Spin

class Metropolis:
    """Metropolis Monte Carlo updater for classical spin models."""

    def __init__(self, delta_smax=0.1):
        self.delta_smax = delta_smax
        self.accepted = 0
        self.attempts = 0

    def random_delta(self, dim):
        """Generate small random vector |δs| ≤ δsmax."""
        while True:
            delta = np.random.uniform(-1, 1, dim)
            if np.linalg.norm(delta) <= 1.0:
                return self.delta_smax * delta

    def propose_update(self, spin: Spin):
        """Propose new spin direction: small random rotation."""
        new_dir = spin.direction + self.random_delta(spin.dim)
        return new_dir / np.linalg.norm(new_dir)

    def metropolis_update(self, model: ClassicalSpinModel, i: int, T: float):
        """Perform a single Metropolis update for spin i."""
        spin = model.spins[i]
        old_dir = spin.direction.copy()

        h = model.local_field(i)
        E_old = -np.dot(h, old_dir)

        new_dir = self.propose_update(spin)
        E_new = -np.dot(h, new_dir)
        dE = E_new - E_old

        self.attempts += 1
        if dE < 0 or np.random.rand() < np.exp(-dE / T):
            spin.update(new_dir)
            self.accepted += 1
        else:
            spin.update(old_dir)

    def sweep(self, model: ClassicalSpinModel, T: float):
        """Perform one full Metropolis sweep (update all spins)."""
        for i in range(model.n_spins):
            self.metropolis_update(model, i, T)

    def acceptance_rate(self):
        if self.attempts == 0:
            return 0.0
        return self.accepted / self.attempts

