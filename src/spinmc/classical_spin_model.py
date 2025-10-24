from abc import ABC, abstractmethod
from .spin import Spin

class ClassicalSpinModel(ABC):
    """Abstract base class for classical spin systems."""

    def __init__(self, dim: int, n_spins: int):
        self.dim = dim
        self.n_spins = n_spins
        self.spins = [Spin(i, dim) for i in range(n_spins)]

    @abstractmethod
    def energy(self):
        """Compute total energy of the configuration."""
        pass

    @abstractmethod
    def local_field(self, i):
        """Compute local effective field on spin i."""
        pass