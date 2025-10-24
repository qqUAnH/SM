import numpy as np
import matplotlib.pyplot as plt
from spinmc.heisenberg2d import Heisenberg2D
from spinmc.MC import Metropolis

# Parameters
L = 10
N = L*L
n_temps = 20
T_min = 0.01
T_max = 2.0
temperatures = np.logspace(np.log10(T_min), np.log10(T_max), n_temps)

n_eq_sweeps = 2000
n_meas_sweeps = 100
delta_smax = 0.2

# Storage
mean_energy = []
specific_heat = []
susceptibility = []

for T in temperatures:
    model = Heisenberg2D(L)
    mc = Metropolis(delta_smax=delta_smax)

    # Equilibration
    for _ in range(n_eq_sweeps):
        mc.sweep(model, T)

    # Measurement
    energies = []
    magnetizations = []

    for _ in range(n_meas_sweeps):
        mc.sweep(model, T)
        E = model.energy()
        energies.append(E)
        
        M_vec = np.sum([spin.direction for spin in model.spins], axis=0)
        M_mag = np.linalg.norm(M_vec)
        magnetizations.append(M_mag)

    energies = np.array(energies)
    magnetizations = np.array(magnetizations)

    # Mean energy per spin
    mean_E = np.mean(energies) / N
    mean_energy.append(mean_E)

    # Specific heat per spin
    Cv = (np.mean(energies**2) - np.mean(energies)**2) / (T**2 * N)
    specific_heat.append(Cv)

    # Susceptibility per spin
    chi = (np.mean(magnetizations**2) - np.mean(magnetizations)**2) / (T * N)
    susceptibility.append(chi)

# Convert to arrays
mean_energy = np.array(mean_energy)
specific_heat = np.array(specific_heat)
susceptibility = np.array(susceptibility)

plt.figure(figsize=(6,4))
plt.plot(np.log(temperatures), mean_energy, 'o-')
plt.xlabel("ln(T)")
plt.ylabel("Mean energy per spin")
plt.title("Mean energy per spin vs ln(T)")
plt.grid(True)
plt.show()

plt.figure(figsize=(6,4))
plt.plot(np.log(temperatures), specific_heat, 's-', color='red')
plt.xlabel("ln(T)")
plt.ylabel("Specific heat per spin")
plt.title("Specific heat vs ln(T)")
plt.grid(True)
plt.show()

plt.figure(figsize=(6,4))
plt.plot(np.log(temperatures), susceptibility, 'd-', color='green')
plt.xlabel("ln(T)")
plt.ylabel("Magnetic susceptibility per spin")
plt.title("Susceptibility vs ln(T)")
plt.grid(True)
plt.show()
