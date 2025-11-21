import numpy as np
import matplotlib.pyplot as plt

from Functions import (
    solve_cauchy,
    harmonic_oscillator,
    euler_explicit,
    euler_implicit,
    crank_nicolson,
    rk4,
    leap_frog,
)

# ============================================================
# 1. Integración del oscilador lineal x'' + x = 0
# ============================================================

def integrate_oscillator():
    """
    Integrate the 1D harmonic oscillator with several time-stepping schemes
    and plot x(t) and the phase portrait (x, v).
    """

    # Initial condition: x(0) = 1, v(0) = 0
    U0 = np.array([1.0, 0.0])
    t0, tf = 0.0, 10.0
    N = 400
    t = np.linspace(t0, tf, N + 1)

    # Time integration methods
    schemes = {
        "Euler explicit":   euler_explicit,
        "Euler implicit":   euler_implicit,
        "Crank-Nicolson":   crank_nicolson,
        "RK4":              rk4,
        "Leap-Frog":        leap_frog,
    }

    solutions = {}
    for name, scheme in schemes.items():
        U = solve_cauchy(scheme, harmonic_oscillator, U0, t)
        solutions[name] = U

    # --- x(t) for all methods ---
    plt.figure(figsize=(8, 5))
    for name, U in solutions.items():
        plt.plot(t, U[:, 0], label=name)
    plt.xlabel("t")
    plt.ylabel("x(t)")
    plt.title("Harmonic oscillator: displacement vs time")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # --- Phase portraits ---
    plt.figure(figsize=(8, 5))
    for name, U in solutions.items():
        plt.plot(U[:, 0], U[:, 1], label=name)
    plt.xlabel("x")
    plt.ylabel("v")
    plt.title("Harmonic oscillator: phase portraits")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


# ============================================================
# 2. Amplification factors R(z) for one-step methods
# ============================================================

def R_euler_explicit(z):
    return 1 + z

def R_euler_implicit(z):
    return 1.0 / (1.0 - z)

def R_crank_nicolson(z):
    return (1.0 + 0.5*z) / (1.0 - 0.5*z)

def R_rk4(z):
    return 1.0 + z + z**2/2.0 + z**3/6.0 + z**4/24.0


def stability_region_one_step(R, N, x0, xf, y0, yf):
    """
    Compute |R(z)| on a grid z = x + i y.
    """
    x = np.linspace(x0, xf, N)
    y = np.linspace(y0, yf, N)
    rho = np.zeros((N, N))

    for i in range(N):
        for j in range(N):
            z = x[i] + 1j*y[j]
            rho[j, i] = abs(R(z))

    return x, y, rho


# ============================================================
# 3. Stability region for Leap-Frog (two-step method)
# ============================================================

def stability_region_leap_frog(N, x0, xf, y0, yf):
    """
    Compute stability indicator for Leap-Frog using
    the characteristic equation r^2 - 2 z r - 1 = 0.

    Stability if max(|r1|, |r2|) <= 1.
    """
    x = np.linspace(x0, xf, N)
    y = np.linspace(y0, yf, N)
    rho = np.zeros((N, N))

    for i in range(N):
        for j in range(N):
            z = x[i] + 1j*y[j]
            disc = np.sqrt(z**2 + 1.0)
            r1 = z + disc
            r2 = z - disc
            rho[j, i] = max(abs(r1), abs(r2))

    return x, y, rho


# ============================================================
# 4. Plot absolute stability regions
# ============================================================

def plot_stability_regions():
    """
    Plot the absolute stability regions of several time-stepping schemes
    for the test equation u' = lambda u.
    """

    N = 400
    x0, xf = -4.0, 2.0
    y0, yf = -4.0, 4.0

    methods = {
        "Euler explicit":  R_euler_explicit,
        "Euler implicit":  R_euler_implicit,
        "Crank-Nicolson":  R_crank_nicolson,
        "RK4":             R_rk4,
    }

    # One-step methods
    for name, R in methods.items():
        x, y, rho = stability_region_one_step(R, N, x0, xf, y0, yf)

        plt.figure(figsize=(6, 5))
        levels = np.linspace(0.0, 1.0, 11)
        cs = plt.contour(x, y, rho, levels=levels)
        plt.clabel(cs, inline=True, fontsize=8)

        # Boundary |R|=1
        plt.contour(x, y, rho, levels=[1.0], colors="red", linewidths=2)

        plt.axhline(0.0, color="black", linewidth=0.5)
        plt.axvline(0.0, color="black", linewidth=0.5)
        plt.xlabel("Re(z)")
        plt.ylabel("Im(z)")
        plt.title(f"Absolute stability region: {name}")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    # Leap-Frog (two-step)
    x, y, rho = stability_region_leap_frog(N, x0, xf, y0, yf)
    plt.figure(figsize=(6, 5))
    levels = np.linspace(0.0, 1.0, 11)
    cs = plt.contour(x, y, rho, levels=levels)
    plt.clabel(cs, inline=True, fontsize=8)
    plt.contour(x, y, rho, levels=[1.0], colors="red", linewidths=2)

    plt.axhline(0.0, color="black", linewidth=0.5)
    plt.axvline(0.0, color="black", linewidth=0.5)
    plt.xlabel("Re(z)")
    plt.ylabel("Im(z)")
    plt.title("Absolute stability region: Leap-Frog")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# ============================================================
# 5. Main
# ============================================================

if __name__ == "__main__":
    integrate_oscillator()
    plot_stability_regions()
