"""Finite-density illustration in Section 8, including a mesh comparison."""
from math import log
from sodium import solve


def scaled(radius, mesh):
    lam = (2/3)*radius**3
    row = solve(2, lam, h=mesh, R=radius+9)
    assert row['T_prime'] < 0 and 1 < row['Q'] < row['A'] < 6/5
    return row['A'], radius**4 * (6/5 - row['A'])


def table(h):
    rows = []
    for R in (3, 6, 12, 24, 48):
        A, U = scaled(R,h)
        _, prev = scaled(R/2,h)
        rows.append((R, 2*R**3//3, A, U/log(R), (U-prev)/log(2), U-1.6*log(R)))
    return rows


if __name__ == '__main__':
    coarse = table(1/400)
    fine = table(1/800)
    for r, lam, a, quotient, slope, remainder in fine:
        print(r"$%d$ & $%d$ & $%.8f$ & $%.5f$ & $%.5f$ & $%.4f$\\" % (r, lam, a, quotient, slope, remainder))
    for j in (2,3,4,5):
        print('Largest absolute mesh difference in column',j+1,
              max(abs(x[j]-y[j]) for x,y in zip(fine,coarse)))
