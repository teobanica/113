"""Illustrative local ray model with a prescribed column density, not a fit."""
from math import sqrt
from numpy.polynomial.legendre import leggauss
from sodium import solve


def time_ratio(edge, order, h):
    # q is distance / in-plane radius, lambda(0)=4. The overall length cancels.
    x, w = leggauss(order)
    density_time, spin_time = 0., 0.
    for q, weight in zip(edge*(x+1)/2, w*edge/2):
        lam = 4*(1-q*q)**1.5
        row = solve(2, lam, h=h)
        dt = weight/sqrt(lam*row['mu_prime'])
        density_time += dt
        spin_time += dt/row['gamma']
    return density_time/spin_time


if __name__ == '__main__':
    print("q/R, t_plus/t_minus at two quadrature orders and mesh sizes")
    for t in (0.25, 0.50, 0.75, 0.90):
        a = time_ratio(t, 16, .0025)
        b = time_ratio(t, 32, .00125)
        print(f'{t:.2f} {a:.8f} {b:.8f}')
        if abs(a-b) > 5e-7:
            raise RuntimeError("Check quadrature and transverse mesh")
