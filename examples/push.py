"""Two coordinates that classify equally well, used in the same MetaD run.

The atom moves in U = 6(x^2-1)^2 with kT = 1. s = x has a slope everywhere, s = tanh(20x) is flat
at the bottom of both wells, so its bias grows without ever turning into a force.
"""
import numpy as np

SIGMA, W0, PACE, GAMMA, DT = .12, .25, 100, 6., 1e-3

def linear(x):
    return x, np.ones_like(x)

def sharp(x):
    s = np.tanh(20*x)
    return s, 20*(1-s*s)

def metad(cv, height=W0, nstep=200000, copies=8, seed=1, stride=20):
    rng = np.random.default_rng(seed)
    r, z = np.arange(copies), np.linspace(-3, 3, 601)
    x, V, G = -np.ones(copies), np.zeros((copies, 601)), np.zeros((copies, 601))
    log = []
    for k in range(nstep+1):
        s, ds = cv(x)
        i = ((s+3)*100).astype(int)
        w = (s+3)*100-i
        v = V[r, i]*(1-w)+V[r, i+1]*w
        f = -(G[r, i]*(1-w)+G[r, i+1]*w)*ds                     # chain rule, eq. (18)
        if k % stride == 0:
            log.append((x, v, f))
        if height and k and k % PACE == 0:
            u = (z-s[:, None])/SIGMA
            g = (height*np.exp(-v/(GAMMA-1)))[:, None]*np.exp(-u*u/2)
            V += g
            G -= g*u/SIGMA
        x = x + DT*(f-24*x*(x*x-1)) + np.sqrt(2*DT)*rng.standard_normal(copies)
    return np.array(log).transpose(1, 0, 2)

def passages(x):
    s = np.where(x < -.5, -1, np.where(x > .5, 1, 0))
    return [int((np.diff(q[q != 0]) != 0).sum()) for q in s.T]

if __name__ == "__main__":
    print("coordinate   passages between the wells, 8 runs    final bias   largest |bias force| within 0.3 of x = -1")
    for name, cv, height in (("none", linear, 0), ("x", linear, W0), ("tanh(20x)", sharp, W0)):
        x, v, f = metad(cv, height)
        print("%-10s   %-36s  %5.1f kT     %.2g kT" % (name, passages(x), v[-1].mean(), abs(f[abs(x+1) < .3]).max()))
