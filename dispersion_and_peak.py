"""Checks adapted from Claude's second report.

Fourier tests of Proposition 2.3 and Sections 7 and 8. The peak table
uses the stationary equation dQ/dlambda=0 in the tridiagonal solver.
"""
from math import log, sqrt
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq
from spectral import setup, ground
from sodium import solve, RATIO


def dispersion():
    """Compare the lowest generalized eigenvalue to the two bounds."""
    lam = 4.0
    z, dx, H, _ = setup(2, 14, 448)
    state = None
    for t in np.linspace(0, lam, 9):
        state = ground(t, 2, z, dx, H, state)
    u, mu = state
    L = H + np.diag(lam*u*u - mu)
    gap = np.linalg.eigvalsh(L)[1]
    print(f"lambda = {lam}, gap = {gap:.6f}")
    for s in (1, RATIO, 1e-3):
        Ks = L + np.diag(2*s*lam*u*u)
        F = 1/(np.dot(u, np.linalg.solve(Ks, u))*dx)
        c = 2*s*lam*sqrt(np.sum(u**6)*dx)/gap
        print(f"s={s:.7f}, F(s)={F:.6f}, gap condition: {F <= gap}")
        assert (F <= gap) == (s < 1)
        for k in (0.05, 0.3, 1.0):
            eps = k*k/2
            shift = eps*np.eye(len(u))
            Linv = np.linalg.inv(L + shift)
            # Compute the largest reciprocal eigenvalue. The smallest
            # direct eigenvalue loses digits at very small s and k.
            last = len(u)-1
            w2 = 1/eigh((Linv+Linv.T)/2, Ks + shift, eigvals_only=True,
                        subset_by_index=[last, last])[0]
            lo = eps*(eps + F)
            hi = lo + eps*eps*c*c
            print(f"   k={k:<5} omega^2={w2:.14f}  "
                  f"comparison interval [{lo:.14f}, {hi:.14f}]")
            if F <= gap:
                assert lo-1e-12 <= w2 <= hi+1e-12
            elif k == 1:
                assert w2 < lo-1e-3

    def theta(test_lam):
        profile, chem = ground(test_lam, 2, z, dx, H, state)
        t0 = test_lam*profile[len(z)//2]**2
        return (2*chem - 2*t0)/t0

    switch = brentq(lambda x: theta(x)-1/3, 3.0, 3.5)
    print(f"theta(4) = {theta(lam):.8f}, theta = 1/3 near lambda = {switch:.6f}")


def envelopes():
    """Independent check of the first rows of the U(R) table."""
    z, dx, H, _ = setup(2, 20, 640)
    state = None
    prev = 0.05
    for R, expected in ((3, 1.18050245), (6, 1.19801054)):
        lam = 2*R**3/3
        for t in np.geomspace(prev, lam, 15):
            state = ground(t, 2, z, dx, H, state)
        prev = lam
        u, mu = state
        K1 = H + np.diag(3*lam*u*u - mu)
        mup = 1/(2*lam*np.dot(u, np.linalg.solve(K1, u))*dx)
        A = np.sum(u**4)*dx/mup
        print(f"R={R}: A_2 = {A:.8f}, U/log R = {R**4*(1.2-A)/log(R):.5f}")
        assert abs(A-expected) < 1e-8


def peak(r, h):
    """The selected stationary point is a local peak. Global uniqueness is open."""
    Lr = log(1/r)
    pred = (2/3)*(175*Lr/(8*r))**(3/8)
    deficit = 2*sqrt(8*r*Lr/4375)

    def evaluate(lam):
        return solve(2, lam, h=h, R=(1.5*lam)**(1/3)+9, r=r)

    found = brentq(lambda x: evaluate(x)['dQ'], 0.75*pred, 1.9*pred, xtol=1e-9)
    assert evaluate(0.99*found)['dQ'] > 0 > evaluate(1.01*found)['dQ']
    gap = 1.2-evaluate(found)['Q']
    assert gap > 0
    return found, pred, found/pred, gap/deficit


def peak_table():
    names = [r'r_{\rm Na}'] + [r'10^{-%d}' % j for j in range(2,7)]
    pairs = [RATIO] + [10.**(-j) for j in range(2,7)]
    changes = []
    print("r, computed density, leading density, position ratio, deficit ratio")
    for name, r in zip(names, pairs):
        fine = peak(r, 1/800)
        coarse = peak(r, 1/400)
        changes.append(np.abs(np.subtract(fine, coarse)))
        print(r"$%s$ & $%.4g$ & $%.4g$ & $%.3f$ & $%.3f$\\" % ((name,) + fine))
    maxdiff = np.max(changes, axis=0)
    print("Largest absolute mesh differences in the ratios:", maxdiff[2], maxdiff[3])
    assert max(maxdiff[2:]) < 1e-4


if __name__ == '__main__':
    dispersion()
    envelopes()
    peak_table()
