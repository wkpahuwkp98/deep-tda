"""train.py without PyTorch: eqs. (17), (24), (25) and (26) written out in NumPy.

The random stream behind torch.manual_seed(42) is reproduced, so both scripts start from
the same points and the same weights and should print the same table.
"""
import numpy as np

TARGET, WIDTH, ALPHA, BETA = (-2., 0., 2.), .18, 1., 4.

class Stream:
    """The part of torch's CPU generator that train.py uses."""
    def __init__(self, seed):
        self.bits = np.random.RandomState(seed)._bit_generator
    def uniform(self, n, half=None):
        u = (self.bits.random_raw(n) % 2**24)/2**24
        return u if half is None else (2*u-1)*half
    def normal(self, n):
        assert n % 16 == 0
        u = self.uniform(n).reshape(-1, 2, 8)
        r, a = np.sqrt(-2*np.log(1-u[:, 0])), 2*np.pi*u[:, 1]
        return np.stack([r*np.cos(a), r*np.sin(a)], 1).ravel()

def new_net(x, rng, hidden=12):
    """Input scaling from the training set, weights as nn.Linear draws them."""
    d = x.shape[1]
    a, b = d**-.5, hidden**-.5
    return dict(center=x.mean(0), scale=x.std(0), W=rng.uniform(hidden*d, a).reshape(hidden, d),
                b=rng.uniform(hidden, a), v=rng.uniform(hidden, b), c=rng.uniform(1, b)[0])

def forward(net, x):
    z = (x-net["center"])/net["scale"]
    a = np.tanh(z@net["W"].T+net["b"])
    return z, a, a@net["v"]+net["c"]

def jacobian(net, x):
    """ds/dx, eq. (17) summed over the hidden units."""
    a = forward(net, x)[1]
    return ((1-a*a)*net["v"])@net["W"]/net["scale"]

def moments(s, y):
    return [(s[y == k].mean(), np.sqrt(s[y == k].var()+1e-8)) for k in range(3)]

def loss(s, y, width=WIDTH):
    """Value of eq. (21) and its derivative with respect to every output, eq. (24)."""
    L, g = 0., np.empty_like(s)
    for k, (mu, sigma) in enumerate(moments(s, y)):
        i = y == k
        L += ALPHA*(mu-TARGET[k])**2 + BETA*(sigma-width)**2
        g[i] = 2*(ALPHA*(mu-TARGET[k]) + BETA*(sigma-width)*(s[i]-mu)/sigma)/i.sum()
    return L, g

def train(net, x, y, width=WIDTH, steps=801, lr=.01, report=200):
    keys = "W", "b", "v", "c"
    m, q = {k: 0. for k in keys}, {k: 0. for k in keys}
    for t in range(1, steps+1):
        z, a, s = forward(net, x)
        L, g = loss(s, y, width)
        if report and (t-1) % report == 0:
            print("%4d  %.6f" % (t-1, L))
        h = g[:, None]*net["v"]*(1-a*a)
        grad = dict(W=h.T@z, b=h.sum(0), v=g@a, c=g.sum())          # eq. (25)
        for k in keys:                                               # eq. (26)
            m[k] = .9*m[k] + .1*grad[k]
            q[k] = .999*q[k] + .001*grad[k]**2
            net[k] = net[k] - lr*m[k]/(1-.9**t)/(np.sqrt(q[k]/(1-.999**t))+1e-8)
    return net

def points(rng, n):
    y = np.repeat(np.arange(3), n)
    return np.array([[6.1, 1.], [5.1, 2.], [4., 3.]])[y] + rng.normal(6*n).reshape(-1, 2)*[.14, .12], y

def example():
    rng = Stream(42)
    x, y = points(rng, 256)
    test, label = points(rng, 128)
    return new_net(x, rng), x, y, test, label

if __name__ == "__main__":
    net, x, y, test, label = example()
    print("step  loss before update")
    train(net, x, y)
    for name, p, t in (("train", x, y), ("test", test, label)):
        print(name, "mean, std", *["%.4f %.4f " % ms for ms in moments(forward(net, p)[2], t)])
    probe = np.array([[5.6, 1.5], [5.1, 2.], [4.6, 2.5], [5.7, 2.8]])
    J = jacobian(net, probe)
    print("   D    N        s     ds/dD    ds/dN")
    for row in np.c_[probe, forward(net, probe)[2], J]:
        print("%.2f %.2f  %8.4f %8.4f %8.4f" % tuple(row))
    # the seven points checked by train.py, here in double precision
    p = np.array([[6.1, 1.], [5.6, 1.5], [5.1, 2.], [4.6, 2.5], [4., 3.], [5.7, 2.8], [0., 0.]])
    for h in (1e-2, 1e-3, 1e-4):
        fd = np.stack([(forward(net, p+e)[2]-forward(net, p-e)[2])/(2*h) for e in h*np.eye(2)], 1)
        print("h = %g  max |gradient - central difference| = %.1e" % (h, abs(fd-jacobian(net, p)).max()))
    assert abs(J-[[-1.1303, .9260], [-1.0775, .8436], [-1.1881, .6954], [-.8501, .8091]]).max() < 2e-4
