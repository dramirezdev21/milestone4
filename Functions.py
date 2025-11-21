import numpy as np
from numpy import linspace, zeros, concatenate, array, log10, float64
from numpy.linalg import norm
from scipy.optimize import root


# ----------------------------------------------------------------------
#   GENERAL CAUCHY PROBLEM SOLVER
# ----------------------------------------------------------------------

def solve_cauchy(scheme, f, u0, t_grid):
    """
    Integrates a first–order ODE system using a given one–step scheme.
    Supports Leap-Frog as a two-step method.
    """
    n_steps = len(t_grid) - 1
    U = zeros((n_steps + 1, len(u0)))
    U[0, :] = u0
    dt = t_grid[1] - t_grid[0]

    if scheme is leap_frog:
        # Need one initial Euler step
        U[1, :] = u0 + dt * f(u0, t_grid[0])
        for k in range(1, n_steps):
            U[k+1, :] = scheme(U[k-1, :], U[k, :], f, t_grid[k], dt)
        return U

    # One-step schemes
    for k in range(n_steps):
        U[k+1, :] = scheme(U[k, :], f, t_grid[k], dt)

    return U


# ----------------------------------------------------------------------
#   MODEL FUNCTIONS (RHS OF THE ODE)
# ----------------------------------------------------------------------

def kepler_rhs(U, t):
    r = U[0:2]
    v = U[2:4]
    acc = -r / norm(r)**3
    return concatenate((v, acc), axis=0)


def harmonic_oscillator(U, t):
    return array([U[1], -U[0]])


# ----------------------------------------------------------------------
#   TIME INTEGRATION SCHEMES
# ----------------------------------------------------------------------

def euler_explicit(U, f, t, dt):
    return U + dt * f(U, t)


def rk4(U, f, t, dt):
    k1 = f(U, t)
    k2 = f(U + 0.5*dt*k1, t + 0.5*dt)
    k3 = f(U + 0.5*dt*k2, t + 0.5*dt)
    k4 = f(U + dt*k3, t + dt)
    return U + dt*(k1 + 2*k2 + 2*k3 + k4)/6


def euler_implicit(U, f, t, dt):
    """
    Backward Euler using vector Newton.
    Works for real problems ONLY (not complex).
    """

    def G(X):
        return X - U - dt * f(X, t)

    sol = root(G, U)
    return sol.x


def crank_nicolson(U, f, t, dt):
    """
    Crank–Nicolson implicit scheme (vector Newton).
    """

    def G(X):
        return X - U - dt*(f(X, t) + f(U, t))/2

    sol = root(G, U)
    return sol.x


def leap_frog(U_prev, U_curr, f, t, dt):
    return U_prev + 2*dt*f(U_curr, t)


# ----------------------------------------------------------------------
#   RICHARDSON ERROR
# ----------------------------------------------------------------------

def error_richardson(U0, f, solver, scheme, t, order_q):
    N = len(t) - 1
    t_fine = linspace(t[0], t[-1], 2*N + 1)

    Uc = solver(scheme, f, U0, t)
    Uf = solver(scheme, f, U0, t_fine)

    err = zeros((len(t), len(U0)))
    factor = 1 - 1/2**order_q

    for i in range(len(t)):
        err[i, :] = (Uf[2*i, :] - Uc[i, :]) / factor

    return err


def error_for_convergence(U0, f, solver, scheme, t):
    N = len(t) - 1
    t2 = linspace(t[0], t[-1], 2*N + 1)

    U1 = solver(scheme, f, U0, t)
    U2 = solver(scheme, f, U0, t2)

    err = zeros((len(t), len(U0)))
    for i in range(len(t)):
        err[i, :] = U2[2*i, :] - U1[i, :]

    return err


# ----------------------------------------------------------------------
#   CONVERGENCE CURVE (dt vs global error)
# ----------------------------------------------------------------------

def convergence_curve(U0, f, error_func, solver, scheme, t):
    n_points = 20
    logE = zeros(n_points)
    logN = zeros(n_points)

    N = len(t) - 1
    t_current = t

    for i in range(n_points):
        E = error_func(U0, f, solver, scheme, t_current)
        logE[i] = log10(norm(E[-1, :]))
        logN[i] = log10(N)

        N *= 2
        t_current = linspace(t[0], t[-1], N+1)

    return logN, logE


# ----------------------------------------------------------------------
#   STABILITY REGIONS (ANALYTIC AMPLIFICATION FACTORS)
# ----------------------------------------------------------------------

def R_euler_explicit(z):
    return 1 + z

def R_euler_implicit(z):
    return 1/(1 - z)

def R_crank_nicolson(z):
    return (1 + 0.5*z)/(1 - 0.5*z)

def R_rk4(z):
    return 1 + z + z**2/2 + z**3/6 + z**4/24


def stability_region_one_step(R, N, x0, xf, y0, yf):
    """
    Computes |R(z)| on a grid of complex z = x + i y.
    """
    x = linspace(x0, xf, N)
    y = linspace(y0, yf, N)
    rho = zeros((N, N))

    for i in range(N):
        for j in range(N):
            z = x[i] + 1j*y[j]
            rho[j, i] = abs(R(z))

    return x, y, rho


def stability_region_leap_frog(N, x0, xf, y0, yf):
    """
    Leap–Frog is a multistep method: r^2 - 2 z r - 1 = 0.
    Stability if max(|r1|, |r2|) ≤ 1.
    """
    x = linspace(x0, xf, N)
    y = linspace(y0, yf, N)
    rho = zeros((N, N))

    for i in range(N):
        for j in range(N):
            z = x[i] + 1j*y[j]
            disc = np.sqrt(z**2 + 1)
            r1 = z + disc
            r2 = z - disc
            rho[j, i] = max(abs(r1), abs(r2))

    return x, y, rho
