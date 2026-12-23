"""Balanced Gross-Pitaevskii mixture in a transverse power law trap."""
from pathlib import Path
import argparse
import csv
import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_bvp
from scipy.linalg.lapack import dgtsv
from scipy.optimize import brentq, root

BASE = Path(__file__).resolve().parent
# (54.54 - 50.78) / (54.54 + 50.78)
RATIO = 3.76 / 105.32


def solve(p, t, h=0.0025, R=None, r=RATIO, profiles=False):
    """Return observables at exponent p, lambda=t, mesh h and box radius R. Set profiles=True for x, rho, P_1, P_r."""
    if R is None:
        R = 16 if p == 2 else 4
    n = round(R / h)
    if n < 4 or p <= 0 or t <= 0 or not 0 < r < 1:
        raise ValueError("Check p, lambda, h, R and r.")
    h = R / n
    z = h * np.arange(n)
    V = z**p / 2
    b = -0.5 / h**2
    lower = np.full(n - 1, b)
    upper = lower.copy()
    upper[0] *= 2

    def integral(w):
        return 2*h * (np.sum(w) - 0.5*w[0])

    def kinetic(u):
        return b * np.diff(u, n=2, prepend=u[1], append=0.)

    def invert(diagonal, rhs):
        # The origin has the even-reflection stencil; the outer value is zero.
        _, _, _, x, info = dgtsv(lower, diagonal - 2*b, upper, rhs)
        if info != 0:
            raise RuntimeError(f"Tridiagonal solve failed ({info})")
        return x

    def newton(u, tau):
        u = u / np.sqrt(integral(u*u))
        mu = integral(u*(kinetic(u) + (V + tau*u*u)*u))
        for _ in range(32):
            a = V - mu + tau*u*u
            residual = kinetic(u) + a*u
            y, w = invert(a + 2*tau*u*u, np.column_stack((u, residual))).T
            dm = (0.5*(1-integral(u*u)) + integral(u*w)) / integral(u*y)
            du = dm*y - w
            u = u + du
            mu += dm
            if np.max(np.abs(du)) < 1e-11:
                if np.min(u) < -1e-10 or u[0] <= 0:
                    break
                return u, mu
        raise RuntimeError(f"Newton iteration at p={p}, lambda={tau}, h={h}")

    # Join a Thomas-Fermi initial guess to a smooth, weak-coupling tail.
    radius = (t*(1+1/p))**(1/(p+1))
    trial = np.sqrt(np.maximum(0, (1+1/p)/(2*radius) - V/t)
                    + np.exp(-z*z)/(1+t)**1.5)
    try:
        u, mu = newton(trial, t)
    except RuntimeError:
        # Continuation from a weakly interacting state if the direct guess fails.
        u = np.exp(-0.5*z*z) if p == 2 else np.maximum(0, np.cos(
            0.5*np.pi*np.minimum(1, z/1.5)))
        for tau in np.geomspace(min(0.25, t), t, max(2, 2+int(np.log2(1+4*t)))):
            u, mu = newton(u, tau)

    rho = u*u
    err = np.max(np.abs(kinetic(u) + (V + t*rho - mu)*u))
    if err > 2e-7 or abs(integral(rho)-1) > 2e-10:
        raise RuntimeError(f"Residual check failed ({p}, {t}, {h}, {err})")
    I = integral(rho*rho)
    T = np.sum(np.diff(u, append=0.)**2)/h
    x1, xr = [invert(V + (1+2*s)*t*rho - mu, u[:, None])[:, 0]
              for s in (1, r)]
    J1, Jr = integral(u*x1), integral(u*xr)
    mu1 = 1/(2*t*J1)
    u1 = (x1/J1-u)/(2*t)
    if min(J1, Jr) <= 0 or abs(integral(u*u1)) > 1e-9:
        raise RuntimeError("Response check failed.")

    if profiles:
        # Positive half-line in units of the Thomas-Fermi radius.
        return z/radius, radius*rho, radius*u*x1/J1, radius*u*xr/Jr

    def dJ(s, x):
        dk = (1+2*s)*(rho + 2*t*u*u1) - mu1
        return 2*integral(u1*x) - integral(dk*x*x)

    slope = dJ(1, x1)/J1
    A, Q = I/mu1, J1/(r*Jr)
    dA = A*(4*integral(rho*u*u1)/I + 1/t + slope)
    dQ = Q*(slope - dJ(r, xr)/Jr)
    # Differentiate the mesh kinetic energy directly, independently of virial.
    T1 = 2*np.sum(np.diff(u, append=0.)*np.diff(u1, append=0.))/h
    return dict(p=p, **{'lambda': t}, mu=mu, I=I, mu_prime=mu1, A=A, T=T,
                Q=Q, gamma=np.sqrt(r*Q), C=2*(p+1)/(2*p+1), T_prime=T1,
                dA=dA, dQ=dQ)


def diagnostics(h, R2=16, Rsteep=4):
    """Compute one local peak and two local contacts, without a global claim."""
    def tangency(observable, guess):
        def equations(pair):
            p, t = pair
            row = solve(p, t, h, Rsteep)
            return [row[observable] - row['C'], t*row['d' + observable]]

        res = root(equations, guess, options={'eps': 1e-8, 'xtol': 1e-8})
        p, t = res.x
        if np.max(np.abs(res.fun)) > 1e-9:
            raise RuntimeError(f"Tangency ({observable}): {res.message}")
        # A local maximum in lambda and a transverse crossing in p.
        left = solve(p, t*0.99, h, Rsteep)
        right = solve(p, t*1.01, h, Rsteep)
        beyond = solve(p+0.01, t, h, Rsteep)
        if not (left['d'+observable] > 0 > right['d'+observable]
                and beyond[observable] > beyond['C']):
            raise RuntimeError("Unexpected local contact geometry.")
        return p, t

    t2 = brentq(lambda t: solve(2, t, h, R2)['dQ'], 10, 25, xtol=2e-8)
    peak = solve(2, t2, h, R2)
    point = solve(13, 8, h, Rsteep)
    p0, t0 = tangency('A', (7., 21.))
    ps, ts = tangency('Q', (9., 10.))
    return dict(h=h, R2=R2, Rsteep=Rsteep, lambda2=t2, gamma2=peak['gamma'],
                Q2=peak['Q'], Q13=point['Q'], p_all=p0, lambda_all=t0,
                p_Na=ps, lambda_Na=ts)


def sweep():
    ts = sorted(set(np.geomspace(.3, 200, 101)) |
                {1., 2., 4., 5., 8., 10., 10.5, 15., 15.791, 20., 21.4, 50., 100.})
    return [solve(p, t) for p in (2, 7, 8, 9, 13) for t in ts]


def collocation():
    """Independent adaptive collocation at p=13, lambda=8 on [0,3]."""
    p, t, r = 13, 8, RATIO

    def ode(z, y, mu):
        # y consists of u, u_z, accumulated norm, x1, x1_z, xr, xr_z,
        # and the two partial integrals J1 and Jr.
        u, v, _, a, b, c, d, _, _ = y
        D = z**p - 2*mu[0] + 2*t*u*u
        return np.vstack((v, D*u, 2*u*u, b, (D+4*t*u*u)*a-2*u,
                          d, (D+4*t*r*u*u)*c-2*u, 2*u*a, 2*u*c))

    def bc(y, w, mu):
        return [y[1], y[2], y[4], y[6], y[7], y[8], w[0], w[2]-1, w[3], w[5]]

    z = np.linspace(0, 3, 121)
    u = .72*np.exp(-.4*z**4)
    N = 2*cumulative_trapezoid(u*u, z, initial=0)
    v = -1.6*z**3*u
    trial = np.vstack((u, v, N, .15*u, .15*v, 4*u, 4*v, .15*N, 4*N))
    result = solve_bvp(ode, bc, z, trial, p=[4.5], tol=1e-8, max_nodes=5000)
    if not result.success or result.y[0].min() < -1e-9:
        raise RuntimeError(f"Collocation failed: {result.message}")
    return result.y[7, -1]/(r*result.y[8, -1])


def check(rows, grids):
    for x in rows:
        if not (1 < x['Q'] < x['A']):
            raise RuntimeError("Envelope check failed.")
        p = x['p']
        virial = x['A'] - x['C'] - 2*(p+2)*x['T_prime']/((2*p+1)*x['mu_prime'])
        if abs(virial) > 2e-6:
            raise RuntimeError(f"Virial difference {virial} at {p}, {x['lambda']}")
    for p, t in [(2, 8.), (7, 15.), (13, 8.)]:
        dt = t*1e-4
        a, b, c = [solve(p, t+d) for d in (-dt, 0, dt)]
        for field, slope in [('mu', 'mu_prime'), ('A', 'dA'), ('Q', 'dQ'),
                             ('T', 'T_prime')]:
            observed = (c[field]-a[field])/(2*dt)
            np.testing.assert_allclose(observed, b[slope], atol=2e-8, rtol=2e-6)
    for k in list(grids[0])[3:]:
        np.testing.assert_allclose(grids[2][k], grids[-1][k], atol=1e-7, rtol=0)
        np.testing.assert_allclose(grids[4][k], grids[3][k], atol=5e-5, rtol=0)
    extrapolated = (4*grids[4]['Q13']-grids[3]['Q13'])/3
    comparison = collocation()
    print(f"Q_13(8) from collocation: {comparison:.11f}")
    np.testing.assert_allclose(comparison, extrapolated, atol=1e-9, rtol=0)
    if grids[4]['Q13'] <= 28/27:
        raise RuntimeError("No overshoot at p=13, lambda=8.")


def report(name, rows, verify):
    path = BASE/name
    keys = list(rows[0])
    if verify:
        with path.open(newline='') as fh:
            data = csv.DictReader(fh)
            if data.fieldnames != keys:
                raise RuntimeError(f"{name} has unexpected columns")
            expected = [[float(x[k]) for k in keys] for x in data]
        values = [[x[k] for k in keys] for x in rows]
        atol = 2e-9 if name == 'curves.csv' else 5e-7
        np.testing.assert_allclose(values, expected, rtol=1e-9, atol=atol)
        print(f"Checked {path.name} ({len(rows)} rows)")
    else:
        with path.open('w', newline='') as fh:
            writer = csv.DictWriter(fh, keys)
            writer.writeheader()
            writer.writerows([{k: format(x[k], '.13g') for k in keys}
                              for x in rows])
        print(f"Wrote {path.name} ({len(rows)} rows)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true',
                        help='recompute and compare to the included data without writing')
    args = parser.parse_args()
    rows = sweep()
    grids = [diagnostics(h) for h in (.01, .005, .0025, .00125, .000625)]
    grids.append(diagnostics(.0025, 20, 5))
    check(rows, grids)
    report('curves.csv', rows, args.check)
    report('convergence.csv', grids, args.check)
