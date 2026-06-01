# CLASS setup and plotting based on the template provided in the project description
# Perturbation equations and initial conditions filled in by me

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from classy import Class


def solve_for_k(k, Omega_r, Omega_m, H0, n_eta=2000):
    H0 = H0 / 3e5
    Omega_L = 1 - Omega_r - Omega_m

    def perturb_derivs(eta, y):
        a, delta_r, theta_r, delta_m, theta_m, Phi = y

        rho = Omega_r/a**4 + Omega_m/a**3 + Omega_L
        calH = a * H0 * np.sqrt(rho)
        R_m = (Omega_m/a**3) / rho
        R_r = (Omega_r/a**4) / rho

        a_prime = a * calH
        Phi_prime = (-calH * (1 + (k/calH)**2 / 3) * Phi
                     + calH/2 * (delta_m*R_m + delta_r*R_r))
        delta_r_prime = -4/3 * theta_r - 4*Phi_prime
        theta_r_prime = k**2 * (delta_r/4 - Phi)
        delta_m_prime = -theta_m - 3*Phi_prime
        theta_m_prime = -calH*theta_m - k**2*Phi

        return [a_prime, delta_r_prime, theta_r_prime,
                delta_m_prime, theta_m_prime, Phi_prime]

    eta_ini, eta_end = 1e-4, 1.4e4
    a_ini = H0 * np.sqrt(Omega_r) * eta_ini
    Phi_ini = 2/3
    delta_r_ini = 2 * Phi_ini
    delta_m_ini = 0.75 * delta_r_ini
    theta_r_ini = -0.5 * k**2 * eta_ini * Phi_ini
    theta_m_ini = theta_r_ini
    y_ini = [a_ini, delta_r_ini, theta_r_ini,
             delta_m_ini, theta_m_ini, Phi_ini]

    eta = np.logspace(np.log10(eta_ini), np.log10(eta_end), n_eta)
    eta = np.clip(eta, eta_ini, eta_end)

    sol = solve_ivp(perturb_derivs, (eta_ini, eta_end), y_ini,
                    t_eval=eta, method='BDF', rtol=1e-6, atol=1e-10)
    return sol.t, sol.y


klist = [0.01, 0.1, 1.0, 10.0]

cosmo = Class()
cosmo.set({
    'output': 'mPk, dTk, vTk',
    'Omega_cdm': 0.25,
    'Omega_b': 0.05,
    'H0': 67.5,
    'k_output_values': ','.join(map(str, klist)),
    'gauge': 'Newtonian',
})
cosmo.compute()

Omega_M = cosmo.Omega_m()
Omega_R = cosmo.Omega_r()
H0 = cosmo.h() * 100
print("Cosmological parameters:")
print("Omega_M = {:.3f}, Omega_R = {:.3e}, H0 = {:.1f} km/s/Mpc".format(Omega_M, Omega_R, H0))

pts = cosmo.get_perturbations()['scalar']

plotdict = {'delta_g': 1, 'theta_g': 2, 'delta_cdm': 3, 'theta_cdm': 4, 'phi': 5}
tex_labels = {
    'delta_g': r'\delta_\mathrm{r}',
    'theta_g': r'\theta_\mathrm{r}',
    'delta_cdm': r'\delta_\mathrm{m}',
    'theta_cdm': r'\theta_\mathrm{m}',
    'phi': r'\Phi',
}

fig, axes = plt.subplots(5, 1, figsize=(6, 13), sharex=True)

for index_k, k in enumerate(klist):
    t, y = solve_for_k(k, Omega_R, Omega_M, H0)
    a = y[0]
    pts_k = pts[index_k]
    for index, (key, index_plot) in enumerate(plotdict.items()):
        ax = axes[index]
        l = ax.loglog(pts_k['a'], np.abs(pts_k[key]), label=f'$k={k}$ /Mpc')
        ax.loglog(a, np.abs(y[index_plot]), linestyle='--', color=l[0].get_color())
        ax.set_ylabel('$|' + tex_labels[key] + '|$')
        if index == 0:
            ax.legend(ncol=2, fontsize=9)

axes[-1].set_xlabel('$a$')
axes[-1].set_xlim(1e-9, 1.0)
fig.tight_layout()
fig.savefig('perturbations.pdf', bbox_inches='tight')
plt.show()

cosmo.struct_cleanup()
cosmo.empty()