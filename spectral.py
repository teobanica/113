# Independent check by Claude.
"""Independent check of the sodium manuscript with a different method: Fourier pseudo-spectral
discretization on [-Lb, Lb] (periodic, spectrally accurate for decaying profiles),
Newton iteration for (u, mu), dense solves for K_s x = u.

Outputs Q_p(lambda, r), A_p = I/mu', the virial identity A - C = 2(p+2) T'/((2p+1) mu'),
the low density slope, and Q at small r compared with A."""
import numpy as np

def setup(p, Lb, N):
    x = (np.arange(N) - N//2) * (2*Lb/N)
    k = 2*np.pi*np.fft.fftfreq(N, d=2*Lb/N)
    F = np.fft.fft(np.eye(N), axis=0)
    D2 = np.real(np.fft.ifft(-(k**2)[:, None]*F, axis=0))   # spectral second derivative
    H = -0.5*D2 + np.diag(0.5*np.abs(x)**p)
    return x, 2*Lb/N, H, k

def ground(lam, p, x, dx, H, u0=None):
    N = len(x)
    if u0 is None:
        w, V = np.linalg.eigh(H); u = np.abs(V[:, 0]); u /= np.sqrt(np.sum(u**2)*dx); mu = w[0]
    else:
        u, mu = u0[0].copy(), u0[1]
    for _ in range(60):
        res = H @ u + lam*u**3 - mu*u
        nres = np.sum(u**2)*dx - 1
        Jm = np.zeros((N+1, N+1))
        Jm[:N, :N] = H + np.diag(3*lam*u**2 - mu)
        Jm[:N, N] = -u
        Jm[N, :N] = 2*u*dx
        step = np.linalg.solve(Jm, -np.concatenate([res, [nres]]))
        u += step[:N]; mu += step[N]
        if np.max(np.abs(step)) < 1e-13: break
    residual = np.max(np.abs(H @ u + lam*u**3 - mu*u))
    if not (residual < 1e-7 and np.min(u) > -1e-8
            and abs(np.sum(u*u)*dx - 1) < 1e-10):
        raise RuntimeError(f"Fourier check failed at lambda={lam} with residual {residual}")
    return u, mu

def quantities(lam, p, r, x, dx, H, k, state=None):
    if state is None:
        # continuation in lambda from 0
        st = ground(0.0, p, x, dx, H)
        for t in np.linspace(0, lam, max(2, int(lam*4)+2))[1:]:
            st = ground(t, p, x, dx, H, st)
    else:
        st = ground(lam, p, x, dx, H, state)
    u, mu = st
    L = H + np.diag(lam*u**2 - mu)
    J = {}
    for s in (1.0, r):
        xs = np.linalg.solve(L + np.diag(2*s*lam*u**2), u)
        J[s] = np.sum(u*xs)*dx
    mup = 1/(2*lam*J[1.0])
    I = np.sum(u**4)*dx
    uh = np.fft.fft(u)
    T = 0.5*np.sum(np.abs(k*uh)**2)/len(u)*dx      # Parseval: (1/2) int |u'|^2
    return dict(Q=J[1.0]/(r*J[r]), A=I/mup, mup=mup, mu=mu, T=T, I=I, state=st)

if __name__ == '__main__':
    r_na = 3.76/105.32
    print("p=2 harmonic trap (Lb=12, N=384):")
    x, dx, H, k = setup(2, 12.0, 384)
    st = None
    for lam in [1, 4, 15.7912, 50]:
        q = quantities(lam, 2, r_na, x, dx, H, k, st); st = q['state']
        # virial check: T' by centered difference
        h = 1e-4
        Tp = (quantities(lam+h, 2, r_na, x, dx, H, k, st)['T'] - quantities(lam-h, 2, r_na, x, dx, H, k, st)['T'])/(2*h)
        C = 6/5
        print(f"  lambda={lam:8.4f}  Q={q['Q']:.7f}  gamma={np.sqrt(r_na*q['Q']):.7f}  A={q['A']:.7f}"
              f"  virial: A-C={q['A']-C:+.3e}  8T'/(5mu')={8*Tp/(5*q['mup']):+.3e}")
    print("p=13 (Lb=4, N=384):")
    x, dx, H, k = setup(13, 4.0, 384)
    q = quantities(8, 13, r_na, x, dx, H, k)
    print(f"  Q_13(8, r_Na) = {q['Q']:.10f}   A = {q['A']:.9f}   C = {28/27:.9f}")
    np.testing.assert_allclose(q['Q'], 1.04605376213, atol=1e-9, rtol=0)
    print("p=7 near the contact (Lb=4, N=384):")
    x, dx, H, k = setup(7, 4.0, 384)
    q = quantities(21.4, 7, r_na, x, dx, H, k)
    print(f"  A_7(21.4) - C_7 = {q['A'] - 16/15:+.3e}")
    np.testing.assert_allclose(q['A'] - 16/15, -4.08e-6, atol=1e-8, rtol=0)
    print("low density slope, p=2:")
    x, dx, H, k = setup(2, 12.0, 384)
    for lam in [1e-3, 1e-2]:
        q = quantities(lam, 2, 0.5, x, dx, H, k)
        print(f"  lambda={lam}: (Q-1)/lambda = {(q['Q']-1)/lam:.6f}   predicted {np.sqrt(2/np.pi)*0.5*np.log(8-4*np.sqrt(3)):.6f}")
    print("sup over r is the r->0 limit (p=2, lambda=4):")
    for r in [1e-2, 1e-4, 1e-6]:
        q = quantities(4, 2, r, x, dx, H, k)
        print(f"  r={r:g}: Q={q['Q']:.8f}   A={q['A']:.8f}")
