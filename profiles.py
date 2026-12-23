"""Section 10: transverse response profiles, widths and overlap integrals."""
from math import sqrt
import numpy as np
from sodium import solve


def data(lam, h):
    x, rho, density, spin = solve(2, lam, h=h, profiles=True)
    stats = solve(2, lam, h=h)
    images = (rho, density, spin)

    def integral(values):
        return 2*x[1]*(values.sum()-values[0]/2)

    for p in images:
        assert abs(integral(p)-1) < 1e-10
    widths = [sqrt(integral(p*x**2)) for p in images]
    I, M1, Mr = (integral(rho*p) for p in images)
    assert abs(I/M1-stats['A']) < 1e-10
    assert abs(Mr/M1-stats['Q']) < 1e-10
    return (x, *images), (*widths, M1, Mr, Mr/M1)


def figure():
    print(r'\begin{tikzpicture}[x=1cm,y=1cm,font=\small]')
    styles = ('brown!80!black,dashed', 'blue!80!black', 'magenta!85!black')
    for lam, off in ((4, 0), (100, 7.7)):
        profiles, _ = data(lam, 1/800)
        x = profiles[0]
        print(r'\begin{scope}[xshift=%gcm]' % off)
        print(r'\node at (3.03,4.35) {$\lambda=%d$};' % lam)
        print(r'\draw[->] (0,0)--(6.32,0) node[right] {$x$};')
        print(r'\draw[->] (0,0)--(0,4.12);')
        for n in range(1,5):
            print(r'\draw[gray!25] (6,%g)--(0,%g) node[left,black] {$%.1f$};' % (n,n,n/5))
        for j in range(1,8):
            print(r'\draw[gray!20] (%.3f,4)--(%.3f,0);' % (.75*j,.75*j))
        for j in range(5):
            print(r'\draw (%g,0)--(%g,-.07) node[below] {$%d$};' % (1.5*j,1.5*j,j-2))
        u = np.linspace(-2,2,161)
        for style, ys in zip(styles, profiles[1:]):
            vals = np.interp(abs(u),x,ys)
            print(r'\draw[very thick,line join=round,%s] plot coordinates {'%style)
            for i in range(0,len(u),6):
                print(' '.join('(%.4f,%.4f)'%(3+1.5*t,5*v) for t,v in zip(u[i:i+6],vals[i:i+6])))
            print('};')
        print(r'\end{scope}')
    for X,style,name in zip([.7,5.25,9.95],styles,
                            [r'Equilibrium $\rho$',r'Density $P_1$',r'Spin $P_r$']):
        print(r'\draw[very thick,%s] (%g,-.95)--(%g,-.95) node[right,black] {%s};'%(style,X,X+.85,name))
    print(r'\end{tikzpicture}')


if __name__ == '__main__':
    figure()
    diffs = []
    for lam in (1,4,15.791,100,200):
        _, fine = data(lam, 1/800)
        _, coarse = data(lam, 1/400)
        diffs.append(max(abs(a-b) for a,b in zip(fine,coarse)))
        print(('$%g$'%lam)+''.join(' & $%.5f$'%v for v in fine)+r'\\')
    assert max(diffs) < 2e-6
