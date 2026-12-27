"""Train Deep-TDA coordinates on short unbiased runs, bias them, and test them with committors.

The C/E/F model is that of hidden.py in the MetaD notes: D is a distance in A, N an iodide count,
energies are in eV. The equilibrium weights can be evaluated directly on a grid.
"""
import numpy as np
from by_hand import Stream, new_net, train, loss, forward

KT = 8.617333262e-5*300
GAMMA, W0, PACE = 15., .02, 200                 # MetaD settings of hidden.py
MOVE_D, MOVE_N = 2e-3, 2.5e-4                   # diffusion constant times time step

def center(N):
    return 6.1 - (N-1) - .05*(N-1)*(N-2)        # 6.1, 5.1, 4.0 A in C, E, F

def energy(D, N):
    w = (N-1)*(N-2)*(N-3)
    return .6*(D-center(N))**2 + 2.43*w*w + .05*(N-1) - .035*(N-1)*(N-2)

def advance(D, N, rng, push=(0., 0.)):
    r, w = D-center(N), (N-1)*(N-2)*(N-3)
    gD = 1.2*r + push[0]
    gN = 1.2*r*(1+.05*(2*N-3)) + 4.86*w*(3*N*N-12*N+11) + .05 - .035*(2*N-3) + push[1]
    return (D - MOVE_D*gD/KT + np.sqrt(2*MOVE_D)*rng.standard_normal(D.shape),
            N - MOVE_N*gN/KT + np.sqrt(2*MOVE_N)*rng.standard_normal(N.shape))

# ---- training data and coordinates

def short_runs(copies=16, nstep=3000, seed=2):
    """Unbiased runs that stay in their basin. Every frame remembers which run it came from."""
    rng = np.random.default_rng(seed)
    y, run, x = np.repeat(np.arange(3), copies), np.tile(np.arange(copies), 3), []
    N = y+1.
    D = center(N)
    for k in range(1, nstep+1):
        D, N = advance(D, N, rng)
        if k > 500 and k % 100 == 0:
            x.append(np.c_[D, N])
    assert (np.round(N) == y+1).all()
    return np.concatenate(x), np.tile(y, len(x)), np.tile(run, len(x))

def distance(D, N):
    return D, np.ones_like(D), np.zeros_like(D)

def count(D, N):
    return N, np.zeros_like(N), np.ones_like(N)

def network(net):
    def cv(D, N):
        z = (np.stack([D, N], -1)-net["center"])/net["scale"]
        a = np.tanh(z@net["W"].T+net["b"])
        J = ((1-a*a)*net["v"])@net["W"]/net["scale"]            # eq. (17)
        return a@net["v"]+net["c"], J[..., 0], J[..., 1]
    return cv

# ---- biased dynamics

def metad(cv, sigma, lo, hi, nstep=200000, start=(1, 1, 1, 1, 3, 3, 3, 3), seed=1, stride=50):
    """One bias per copy. Returns D, N, V-c with shape (3, frames, copies)."""
    rng = np.random.default_rng(seed)
    N = np.array(start, float)
    D = center(N)
    r, z = np.arange(len(N)), np.arange(lo, hi, sigma/8)
    dz = z[1]-z[0]
    V, G, c = np.zeros((len(N), len(z))), np.zeros((len(N), len(z))), np.zeros(len(N))
    log = []
    for k in range(nstep+1):
        s, sD, sN = cv(D, N)
        i = ((s-lo)/dz).astype(int)
        w = (s-z[i])/dz
        v, g = V[r, i]*(1-w)+V[r, i+1]*w, G[r, i]*(1-w)+G[r, i+1]*w
        if k % stride == 0:
            log.append((D, N, v-c))
        if k and k % PACE == 0:
            u = (z-s[:, None])/sigma
            e = (W0*np.exp(-v/(KT*(GAMMA-1))))[:, None]*np.exp(-u*u/2)
            V += e
            G -= e*u/sigma
            m, a = V.max(1, keepdims=True), 1/(GAMMA-1)/KT
            c = m[:, 0] + KT*np.log(np.exp(GAMMA*a*(V-m)).sum(1)/np.exp(a*(V-m)).sum(1))
        D, N = advance(D, N, rng, (g*sD, g*sN))                 # chain rule, eq. (18)
    return np.array(log).transpose(1, 0, 2)

def changes(N):
    """Number of basin changes in each copy, counted only when N comes within 0.2 of 1, 2 or 3."""
    s = np.round(N)
    return np.array([(np.diff(q[m]) != 0).sum() for q, m in zip(s.T, (abs(N-s) < .2).T)])

def basin_error(N, rb, exact=.0316):
    """Root mean square error of F(E)-F(C) over the copies, infinite if a basin was missed."""
    w = np.exp((rb-rb.max(0))/KT)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = -KT*np.log((w*(abs(N-2) < .5)).sum(0)/(w*(N < 1.5)).sum(0))
    return np.sqrt(np.mean((d-exact)**2)) if np.isfinite(d).all() else np.inf

# ---- committor test between C and E

def committor(D, N, shots=100, seed=5):
    """Fraction of independent runs from each (D, N) that reach the core of E before that of C."""
    rng = np.random.default_rng(seed)
    D, N = np.repeat(D, shots), np.repeat(N, shots)
    who, hit = np.arange(len(D)), np.zeros(len(D))
    while len(who):
        inC = (abs(D-6.1) < .2) & (abs(N-1) < .05)
        inE = (abs(D-5.1) < .2) & (abs(N-2) < .1)
        hit[who[inE]] = 1
        go = ~(inC | inE)
        D, N = advance(D[go], N[go], rng)
        who = who[go]
    return hit.reshape(-1, shots).mean(1)

def barrier_top(cv, count=200, seed=3):
    """Value of cv at the maximum of F(cv) between C and E, and equilibrium configurations there."""
    d, n = np.meshgrid(np.arange(4., 7.2, .01), np.arange(.8, 2.4, .005), indexing="ij")
    d, n = d.ravel(), n.ravel()
    s, p = cv(d, n)[0], np.exp(-energy(d, n)/KT)
    ends = np.sort(cv(np.array([6.1, 5.1]), np.array([1., 2.]))[0])
    edges = np.linspace(*ends, 41)
    k = np.argmin(np.histogram(s, edges, weights=p)[0])
    top = (edges[k]+edges[k+1])/2
    p = p*(abs(s-top) < .01*(ends[1]-ends[0]))
    pick = np.random.default_rng(seed).choice(len(d), count, p=p/p.sum())
    return top, d[pick], n[pick]

def coordinates(widths=(.18, .1, .05)):
    x, y, run = short_runs()
    fit = run < 12                              # split by run, not by frame
    out = [("D", distance, .07, 2., 8.2, None)]
    for width in widths:
        net = train(new_net(x[fit], Stream(0)), x[fit], y[fit], width, steps=3001, report=0)
        L = loss(forward(net, x[fit])[2], y[fit], width)[0]
        s = forward(net, x[~fit])[2]
        right = (np.round(s/2)+1 == y[~fit]).mean()             # nearest target centre
        out.append(("s, width %.2f" % width, network(net), width/2, -8., 8., (L, right)))
    return out + [("N", count, .03, .2, 3.8, None)]

if __name__ == "__main__":
    print("%-14s %-9s %-8s  %-14s %-16s %-14s %s" % ("biased", "loss", "test", "slopes at", "basin changes", "rms error of", "committor at the barrier top"))
    print("%-14s %-9s %-8s  %-14s %-16s %-14s %s" % ("coordinate", "", "correct", "probe, D  N", "8 runs, mean", "F(E)-F(C)/eV", "mean, fraction in 0.2-0.8"))
    for name, cv, sigma, lo, hi, fit in coordinates():
        D, N, rb = metad(cv, sigma, lo, hi)
        m = len(D)*3//10
        # Fixed probe between C and E, distinct from the saddle.
        _, a, b = cv(np.array([5.6]), np.array([1.5]))
        q = committor(*barrier_top(cv)[1:])
        print("%-14s %-9s %-8s  %5.2f %5.2f    %5.0f            %-14s %.2f   %3.0f %%"
              % (name, "%.1e" % fit[0] if fit else "", "%.0f %%" % (100*fit[1]) if fit else "", a[0], b[0], changes(N).mean(),
                 "%.3f" % basin_error(N[m:], rb[m:]), q.mean(), 100*((q > .2) & (q < .8)).mean()))
