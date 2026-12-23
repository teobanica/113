"""Numerical checks of Theorem 7.1, adapted from Claude's Fourier tests.

The calculations are on a finite grid. They are diagnostics for the proof.
"""
import numpy as np
from spectral import setup, ground


def check(lam, z, dx, H, k, state):
    u, mu = state
    rho = u*u
    t = lam*rho
    average = lambda f: np.dot(f, rho)*dx

    def derivative(f):
        return np.fft.ifft(1j*k*np.fft.fft(f)).real

    K1 = H + np.diag(3*t-mu)
    F1 = 1/(np.dot(u, np.linalg.solve(K1, u))*dx)
    P = average(t)
    gap = F1/2 - 5*P/6
    assert gap > 0
    # The ratio -u'/u is unreliable where the Fourier tail reaches roundoff.
    up = derivative(u)
    active = u > 1e-6*u.max()
    keep = (z > 0) & active
    alpha = np.divide(-up, u, out=np.zeros_like(u), where=active)
    beta = alpha**2 + 2*mu - z**2 - 2*t
    center = len(z)//2
    theta = beta[center]/t[center]
    x, a, b, q = z[keep], alpha[keep], beta[keep], t[keep]
    assert np.all((0 <= a) & (a < x))
    assert np.all((0 < b) & (b <= 2*mu+1e-8))
    assert np.min(np.diff(a/x)) >= -1e-7
    assert np.min(x - a*(b+q)) >= -1e-7
    if theta < 1/3:
        # Trapezoidal integral from z to the right end, where t is negligible.
        tail = dx*(np.cumsum(t[::-1])[::-1] - t/2)[keep]
        Lf = 2*(x-a*b) - 4*theta*a*q + theta*(4*q-2*b)*tail
        assert np.min(2*q + 2*a*a - b) >= -1e-8
        assert np.min(3*q + a*a - b) >= -1e-8
        assert np.min(Lf - (2-6*theta)*a*q) >= -1e-6
    else:
        assert np.min(3*b - q) >= -1e-8

    # Cancel the ratios before summing, so the trial fields use the full grid.
    wrho = up**2 + (2*mu-z*z-2*t)*rho
    errors = []
    for X in (np.exp(-z*z/6)*np.sin(z), z*np.exp(-z*z/10),
              np.exp(-(z-0.7)**2)*np.cos(2*z)):
        Xp = derivative(X)
        Xpp = derivative(Xp)
        v = u*(1-Xp) - 2*up*X
        lhs = 0.5*np.dot(v,K1@v)*dx
        N = average(t*Xp)
        B = average(Xpp**2 + 4*t*Xp**2 + 4*X**2) + 6*dx*np.dot(wrho,Xp**2)
        D = dx*np.dot(wrho,Xp)
        N_alt = -4*dx*np.dot(up,u*t*X)
        errors.extend([lhs - (P-N+B/4), np.dot(u,v)*dx-1,
                       D-(average(2*z*X)-N_alt), N-N_alt])
    err = max(abs(e) for e in errors)
    assert err < 1e-8
    return 2*P/F1, gap, theta, err


if __name__ == '__main__':
    print(" lambda       A_2      lam mu'-5P/6    theta      transport error")
    z, dx, H, k = setup(2, 14, 448)
    state = None
    prev = 0.0
    for lam in [0.05, 0.3, 1, 2, 3, 3.5, 4, 6, 10, 20, 50, 120]:
        for s in np.linspace(prev, lam, 5)[1:]:
            state = ground(s, 2, z, dx, H, state)
        prev = lam
        A, gap, theta, err = check(lam, z, dx, H, k, state)
        print(f"{lam:7.2f}  {A:.8f}  {gap:+.6e}    {theta:9.6f}  {err:.1e}")
