"""Independent checks of the analytic bounds in the V8 forecast manuscript.
Uses the Python standard library only. Values in the paper are checked after computation.
"""
from math import log
from statistics import NormalDist


def kl(p, q):
    return p*log(p/q) + (1-p)*log((1-p)/(1-q))


def information(alpha=.05, power=.8):
    z = NormalDist().inv_cdf
    return 2*kl(power,alpha), (z(1-alpha)+z(power))**2


def years(r2, active, timing=1.):
    """Corollary 1, monthly observations and a zero break-even threshold."""
    rate = timing*active*r2/(1-r2)
    return [info/(12*rate) for info in information()]


def display(x):
    return round(x, 1) if x < 10 else round(x)


def verify(actual, target):
    if actual != target:
        raise ValueError((actual,target))


if __name__ == '__main__':
    table2 = [
        (.0025,[127,211,423,845,206,343,685,1370]),
        (.005,[63,105,211,422,103,171,342,684]),
        (.01,[31,52,105,210,51,85,170,340]),
        (.02,[16,26,52,104,25,42,84,168]),
        (.04,[7.6,13,25,51,12,21,41,82])]
    print('Table 2: R2, strict (p=1,.6,.3,.15), planning (same p)')
    for r2,target in table2:
        by_activity = [years(r2,p) for p in [1,.6,.3,.15]]
        row = [display(x) for group in zip(*by_activity) for x in group]
        verify(row,target)
        print(r2,*row)
    # For a perfect correction the two thresholds are 0 and 1/2.
    # For a useless correction the thresholds are 1/2 and 1/4.
    print('Table 4: analytic rows only')
    for info,target in zip(information(),[[3.8,15,15,61],[6.2,25,25,99]]):
        row = [display(info/(theta-tau)**2) for theta,tau in
               [(1,0),(1,.5),(0,.5),(0,.25)]]
        verify(row,target)
        print(*row)
    damage = [round(x,1) for x in (8*kl(.8,.1),8*log(1/.1))]
    verify(damage,[10.9,18.4])
    print('Corollary 4 and eventual exit (variance units):',*damage)
