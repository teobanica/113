"""Generate the inline TikZ plots and reproduce the sodium scales of sections 10-11."""
import csv
from math import log, sqrt, pi
from pathlib import Path
import sys
from scipy.constants import hbar, physical_constants, atomic_mass
from sodium import solve, RATIO

BASE = Path(__file__).resolve().parent
with (BASE/'curves.csv').open(newline='') as f:
    data = [{k:float(v) for k,v in row.items()} for row in csv.DictReader(f)]

def xy(X,Y):
    return f'({X:.4f},{Y:.4f})'

def line(coords,color):
    print(r'\draw['+color+',very thick,line join=round] plot coordinates {')
    for i in range(0,len(coords),6):
        print(' '.join(coords[i:i+6]))
    print('};')

def harmonic():
    def X(t): return 12*log(t/.3)/log(200/.3)
    def Y(a): return 19*(a-1)
    print(r'\begin{tikzpicture}[x=1cm,y=1cm,font=\small]')
    for t in [.3,1,4,10,20,50,100,200]:
        print(r'\draw[gray!18] '+xy(X(t),3.8)+'--'+xy(X(t),0)+r' node[below,black] {$'+str(t)+'$};')
    for y in [1,1.05,1.1,1.15,1.2]:
        print(r'\draw[gray!30] '+xy(12,Y(y))+'--'+xy(0,Y(y))+r' node[left,black] {$'+f'{y:.2f}'+'$};')
    print(r'\draw[->] (0,0)--(12.55,0) node[right] {$\lambda$};')
    print(r'\draw[->] (0,0)--(0,4.2);')
    print(r'\draw[dashed,gray] (0,3.8)--(12,3.8);')
    for field,col in [('A','brown!85!black'),('Q','blue!80!black')]:
        line([xy(X(a['lambda']),Y(a[field])) for a in data if a['p']==2],col)
    for t in [4,15.791]:
        u=next(a for a in data if a['p']==2 and a['lambda']==t)
        x,y=X(t),Y(u['Q'])
        print(r'\draw[magenta!80!black,densely dotted] '+xy(x,0)+'--'+xy(x,y)+';')
        print(r'\fill[magenta!80!black] '+xy(x,y)+' circle(2pt);')
    print(r'\node[brown!85!black] at (6.2,3.54) {$A_2$};')
    print(r'\node[blue!80!black] at (9.85,1.72) {$Q_2(\lambda,r_{\rm Na})$};')
    print(r'\node[magenta!80!black] at (7.30,2.38) {$15.79$};')
    print(r'\node[gray] at (1.45,4.08) {$C_2=6/5$};')
    print(r'\end{tikzpicture}')

def contacts():
    def X(t): return 6.05*log(t/5)/log(10)
    def Y(a): return .13*(a+13)
    print(r'\begin{tikzpicture}[x=1cm,y=1cm,font=\small]')
    for field,off,title in [('A',0,r'10^3(A_p-C_p)'),('Q',7.75,r'10^3(Q_p-C_p)')]:
        print(r'\begin{scope}[xshift='+str(off)+'cm]')
        for t in [5,10,20,30,50]:
            print(r'\draw[gray!20] '+xy(X(t),3.52)+'--'+xy(X(t),0)+r' node[below,black] {$'+str(t)+'$};')
        for d in [-10,-5,0,5,10]:
            print(r'\draw['+('gray!85,dashed' if d==0 else 'gray!20')+'] '+xy(6.05,Y(d))+'--'+xy(0,Y(d))+r' node[left,black] {$'+str(d)+'$};')
        print(r'\draw[->] (0,0)--(6.42,0) node[right] {$\lambda$};')
        print(r'\draw[->] (0,0)--(0,3.72);')
        print(r'\node at (3.025,3.86) {$'+title+'$};')
        for p,col in [(7,'black'),(8,'blue!80!black,dashed'),(9,'brown!85!black'),(13,'magenta!80!black')]:
            line([xy(X(a['lambda']),Y(1000*(a[field]-a['C']))) for a in data
                  if a['p']==p and 5<=a['lambda']<=50],col)
        print(r'\end{scope}')
    for i,(p,col) in enumerate([(7,'black'),(8,'blue!80!black,dashed'),(9,'brown!85!black'),(13,'magenta!80!black')]):
        print(r'\draw[very thick,'+col+'] '+xy(1.7+2.9*i,-.88)+'--'+xy(2.4+2.9*i,-.88)+r' node[right,black] {$p='+str(p)+'$};')
    print(r'\end{tikzpicture}')

def tables():
    l=sqrt(hbar/(22.98977*atomic_mass*2*pi*571))
    speed=2*pi*571*l*1e3
    sigma=5*3e6/(2*pi*168*113)*1e12
    a0=physical_constants['Bohr radius'][0]
    lam=2*pi*105.32*a0*l*sigma
    print('l (um), c unit (mm/s), sigma (atoms/um^2), lambda, lambda from Rz')
    print(l*1e6,speed,sigma*1e-12,lam,2/3*(1.6e-6/l)**3)
    print('homogeneous gamma',sqrt(RATIO))
    print('lambda  c+  c-  gamma  Q  A')
    for t in (1,2,lam,4,8,15.791,20,50,100,200):
        row=solve(2,t,h=.00125)
        c=speed*sqrt(t*row['mu_prime'])
        print(f"{t:.5f} {c:.4f} {c*row['gamma']:.4f} {row['gamma']:.7f} {row['Q']:.7f} {row['A']:.7f}")
    print('p  lambda  C  A  Q  derivative T')
    for p,t in [(7,21.4),(8,15),(9,10.5),(13,8)]:
        row=solve(p,t,h=.00125)
        print(p,t,*(f'{row[k]:.9f}' for k in ('C','A','Q','T_prime')))
    with (BASE/'convergence.csv').open(newline='') as f:
        grid=list(csv.DictReader(f))
    for k in list(grid[0])[3:]:
        ans=(4*float(grid[4][k])-float(grid[3][k]))/3
        print(k,ans)
        if k=='Q2':
            print('relative increase (percent)',100*(sqrt(ans)-1))

if __name__=='__main__':
    commands={'harmonic':harmonic,'contacts':contacts,'tables':tables}
    commands[sys.argv[1] if len(sys.argv)>1 else 'tables']()
