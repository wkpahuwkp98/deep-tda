"""Redraw every figure of DeepTDA.md from the scripts in ../examples. Needs numpy and matplotlib.

python plot.py [deriv map drive]
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, patheffects

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"examples"))
INK, BLUE, RUST, TEAL, GREY, SOFT = "#142f49", "#345cae", "#c54b1d", "#087f78", "#9fb0c0", "#e8edf3"

have = {f.name for f in font_manager.fontManager.ttflist}
font = next((f for f in ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "Noto Sans CJK JP",
                         "Source Han Sans SC", "SimHei") if f in have), "DejaVu Sans")
plt.rcParams.update({
    "font.family": [font, "DejaVu Sans"], "font.size": 11.5, "axes.unicode_minus": False, "mathtext.fontset": "dejavusans",
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#bdccdc", "xtick.color": "#436079", "ytick.color": "#436079",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": SOFT,
    "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2.2, "lines.solid_capstyle": "round"})

def panels(n, height=3.9, width=10.8, **kw):
    fig, ax = plt.subplots(1, n, figsize=(width, height), layout="constrained", **kw)
    fig.get_layout_engine().set(wspace=.06)
    return fig, ax

def title(ax, letter, text):
    ax.set_title(f"{letter}  {text}", loc="left", fontweight="bold", fontsize=13.5, pad=12)

def save(fig, name):
    fig.savefig(HERE/f"{name}.png", dpi=200, facecolor="white")
    plt.close(fig)
    print(name + ".png")

def halo(width=3.5):
    return [patheffects.withStroke(linewidth=width, foreground="white")]

def deriv():
    import push
    fig = plt.figure(figsize=(10.8, 4.0), layout="constrained")
    fig.get_layout_engine().set(wspace=.06)
    g = fig.add_gridspec(2, 3)
    ax = [fig.add_subplot(g[:, 0]), fig.add_subplot(g[:, 1])]
    strip = [fig.add_subplot(g[0, 2]), fig.add_subplot(g[1, 2])]
    x = np.linspace(-1.5, 1.5, 1201)
    ax[0].plot(x, np.sign(x), color=GREY, lw=1.6, ls="--", label="sgn(x)")
    ax[0].plot(x, x, color=BLUE, label="x")
    ax[0].plot(x, np.tanh(20*x), color=RUST, label="tanh(20x)")
    ax[0].legend(loc="upper left", fontsize=10.5)
    ax[0].set(xlabel="x", ylabel="变量 s", ylim=(-1.6, 1.9), yticks=(-1, 0, 1), xticks=(-1, 0, 1))
    title(ax[0], "A", "都能分开正负两类")
    ax[1].semilogy(x, np.ones_like(x), color=BLUE)
    ax[1].semilogy(x, 20/np.cosh(20*x)**2, color=RUST)
    for v in (-1, 1):
        ax[0].axvline(v, color=GREY, lw=1, ls=":")
        ax[1].axvline(v, color=GREY, lw=1, ls=":")
    low = 20/np.cosh(20)**2
    ax[1].plot([-1, 1], [low, low], "o", color=RUST)
    ax[1].annotate("势阱底部只剩\n" + r"$3\times10^{-16}$", (1, low), (0, 3e-13), ha="center", fontsize=10.5, color=RUST,
                   arrowprops=dict(arrowstyle="->", color=RUST, lw=1, shrinkB=5))
    ax[1].set(xlabel="x", ylabel="|ds/dx|，对数坐标", ylim=(1e-20, 1e4), yticks=(1e-20, 1e-15, 1e-10, 1e-5, 1), xticks=(-1, 0, 1))
    title(ax[1], "B", "偏置力传给原子的比例")
    n = 5000
    for a, cv, c, text in ((strip[0], push.linear, BLUE, "偏置 x"), (strip[1], push.sharp, RUST, "偏置 tanh(20x)")):
        q, v, f = push.metad(cv)
        a.plot(np.arange(n)*20*push.DT, q[:n, 3], color=c, lw=.6)
        a.set(ylabel="x", ylim=(-1.8, 2.7), yticks=(-1, 1), xlim=(0, n*20*push.DT))
        a.text(2, 2.05, text, color=c, fontweight="bold", va="center")
        print(text, "passages", push.passages(q), "bias %.1f kT" % v[-1].mean())
    strip[0].set_xticklabels([])
    strip[1].set_xlabel("t")
    title(strip[0], "C", "同样的高斯，不同的结果")
    save(fig, "deriv")

def map():
    import by_hand as b
    net, x, y, test, label = b.example()
    b.train(net, x, y, report=0)
    f = lambda D, N: b.forward(net, np.stack([D, N], -1))[2]
    colors = (BLUE, "#6f8296", TEAL)
    fig, ax = panels(3, 4.2)
    D, N = np.meshgrid(np.linspace(3.4, 6.8, 171), np.linspace(.4, 3.7, 166))
    cs = ax[0].contour(D, N, f(D, N), np.arange(-3, 3.1, 1), colors=INK, linewidths=1.1)
    ax[0].clabel(cs, fmt="%g", fontsize=10)
    for k, (c, name) in enumerate(zip(colors, "CEF")):
        ax[0].plot(*x[y == k].T, ".", ms=4, color=c, alpha=.45, mec="none")
        ax[0].text(*(x[y == k].mean(0)+[(-.42, .0, .42)[k], (-.42, -.55, .42)[k]]), name, color=c, fontweight="bold", fontsize=14, ha="center", va="center", path_effects=halo())
    ax[0].plot(5.7, 2.8, "x", color=RUST, ms=10, mew=3)
    ax[0].annotate("没有训练数据\ns 却也是 0.10", (5.7, 2.8), (5.7, 3.33), color=RUST, fontsize=10.5, ha="center", va="center", path_effects=halo())
    ax[0].grid(False)
    ax[0].set(xlabel="D (Å)", ylabel="N", xlim=(3.4, 6.8), ylim=(.4, 3.7), yticks=(1, 2, 3))
    title(ax[0], "A", "等值线与训练数据")
    e = np.linspace(-2.9, 2.9, 117)
    s, t = b.forward(net, x)[2], b.forward(net, test)[2]
    q = np.linspace(-2.9, 2.9, 800)
    for k, c in enumerate(colors):
        ax[1].hist(s[y == k], e, density=True, color=c, alpha=.35, label="训练集" if k == 0 else None)
        ax[1].hist(t[label == k], e[::2], density=True, histtype="step", color=c, lw=1.3, label="测试集" if k == 0 else None)
        ax[1].plot(q, np.exp(-(q-b.TARGET[k])**2/2/b.WIDTH**2)/b.WIDTH/np.sqrt(2*np.pi), color=RUST, lw=1.6, label="目标高斯" if k == 0 else None)
        ax[1].text(b.TARGET[k], 2.95, "CEF"[k], color=c, fontweight="bold", fontsize=14, ha="center")
    ax[1].set(xlabel="网络输出 s", ylabel="每一类的概率密度", ylim=(0, 4.1), xticks=(-2, 0, 2), yticks=(0, 1, 2, 3))
    ax[1].legend(loc="upper center", ncols=3, fontsize=10, columnspacing=1, handlelength=1.3)
    title(ax[1], "B", "输出分布与目标")
    u = np.linspace(0, 1, 101)[:, None]
    C, E, F = (np.array(v) for v in ((6.1, 1.), (5.1, 2.), (4., 3.)))
    path = np.r_[C+u*(E-C), (E+u*(F-E))[1:]]
    J = b.jacobian(net, path)
    p = np.linspace(0, 2, len(path))
    ax[2].axhline(0, color=GREY, lw=1)
    ax[2].plot(p, J[:, 0], color=BLUE)
    ax[2].plot(p, J[:, 1], color=TEAL)
    ax[2].text(1, -1.45, r"$\partial s/\partial D$  (Å$^{-1}$)", color=BLUE, ha="center")
    ax[2].text(1, 1.12, r"$\partial s/\partial N$", color=TEAL, ha="center")
    ax[2].set(xlabel="沿 C、E、F 中心的连线", ylabel="对输入的偏导", ylim=(-1.8, 1.8), xticks=(0, 1, 2), xticklabels=("C", "E", "F"))
    title(ax[2], "C", "全程没有接近零的导数")
    save(fig, "map")

def grid_committor(d):
    """Solve q = P q on a lattice with the detailed-balance rates of the model."""
    D, N = np.arange(4.5, 7.1, .05), np.arange(.85, 2.35, .025)
    u = d.energy(D[:, None], N[None])/d.KT
    n = np.arange(u.size).reshape(u.shape)
    K = np.zeros((u.size, u.size))
    for a, b, k in ((n[:-1], n[1:], d.MOVE_D/.05**2), (n[:, :-1], n[:, 1:], d.MOVE_N/.025**2)):
        a, b = a.ravel(), b.ravel()
        K[a, b], K[b, a] = k*np.exp((u.flat[a]-u.flat[b])/2), k*np.exp((u.flat[b]-u.flat[a])/2)
    K -= np.diag(K.sum(1))
    q = np.zeros(u.size)
    C = ((abs(D[:, None]-6.1) < .2) & (abs(N[None]-1) < .051)).ravel()
    E = ((abs(D[:, None]-5.1) < .2) & (abs(N[None]-2) < .1)).ravel()
    go = ~(C | E)
    q[E] = 1
    q[go] = np.linalg.solve(K[np.ix_(go, go)], -K[np.ix_(go, E)].sum(1))
    return D, N, q.reshape(u.shape)

def drive():
    import drive as d
    sets = d.coordinates()
    picked = {"D": (GREY, "D"), "s, width 0.18": (RUST, "s，目标宽度 0.18"), "s, width 0.10": (TEAL, "s，目标宽度 0.10")}
    fig = plt.figure(figsize=(10.8, 4.4), layout="constrained")
    fig.get_layout_engine().set(wspace=.06)
    g = fig.add_gridspec(3, 3, width_ratios=(1.15, 1, 1))
    ax = fig.add_subplot(g[:, 0])
    strip = [fig.add_subplot(g[k, 1]) for k in range(3)]
    bar = fig.add_subplot(g[:, 2])
    D, N = np.linspace(4.4, 6.9, 251), np.linspace(.75, 2.35, 161)
    DD, NN = np.meshgrid(D, N)
    ax.contourf(DD, NN, d.energy(DD, NN), np.arange(0, .61, .06), cmap="Blues_r", alpha=.75)
    x, y, _ = d.short_runs()
    ax.plot(*x[y < 2].T, ".", ms=2.2, color="white", alpha=.55, mec="none")
    gd, gn, q = grid_committor(d)
    ax.contour(gd, gn, q.T, [.5], colors=INK, linewidths=2.6)
    hop = []
    for name, cv, sigma, lo, hi, fit in sets:
        Dt, Nt, rb = d.metad(cv, sigma, lo, hi)
        hop.append((name, d.changes(Nt).mean()))
        if name not in picked:
            continue
        c, text = picked[name]
        top, a, b = d.barrier_top(cv)
        ax.contour(DD, NN, cv(DD, NN)[0], [top], colors=c if name != "D" else "#6f8296", linewidths=2.2, linestyles="--")
        p = d.committor(a, b)
        s = strip[list(picked).index(name)]
        s.hist(p, np.linspace(0, 1, 21), color=c, alpha=.85)
        s.set(ylim=(0, 165 if p.mean() > .7 else 62), xlim=(-.03, 1.03), xticks=(0, .5, 1), yticks=())
        s.grid(False)
        s.text(.5, .8, text, transform=s.transAxes, ha="center", color=c if name != "D" else "#6f8296", fontweight="bold")
        s.spines["left"].set_visible(False)
        if s is not strip[2]:
            s.set_xticklabels([])
    strip[2].set_xlabel(r"从势垒顶构型出发的 $p_{\rm B}$")
    ax.text(6.02, 1.1, "C", color="white", fontweight="bold", fontsize=15, ha="center", va="center")
    ax.text(5.14, 2.0, "E", color="white", fontweight="bold", fontsize=15, ha="center", va="center")
    ax.annotate(r"格点解 $p_{\rm B}=1/2$", (4.72, 1.375), (4.84, 1.17), color=INK, fontsize=10.2, ha="center",
                arrowprops=dict(arrowstyle="->", color=INK, lw=1, shrinkB=3))
    for tx, ty, tt, tc in ((5.46, 2.27, "D", "#6f8296"), (6.72, 2.24, "0.18", RUST), (6.74, 1.93, "0.10", TEAL)):
        ax.text(tx, ty, tt, color=tc, fontweight="bold", ha="center", va="center", path_effects=halo())
    ax.grid(False)
    ax.set(xlabel="D (Å)", ylabel="N", xlim=(4.4, 6.9), ylim=(.75, 2.35), yticks=(1, 1.5, 2))
    title(ax, "A", "各变量认定的势垒顶")
    title(strip[0], "B", "承诺概率检验")
    names = ["D", "s\n0.18", "s\n0.10", "s\n0.05", "N"]
    v = [h for _, h in hop]
    bar.bar(range(5), v, color=(GREY, RUST, TEAL, "#7fbdb8", INK), width=.66)
    for k, h in enumerate(v):
        bar.text(k, h+1, "%.0f" % h, ha="center")
    bar.set(xticks=range(5), ylabel="20 万步内的换态次数", ylim=(0, 62))
    bar.set_xticklabels(names)
    bar.set_xlabel("被偏置的变量，数字为目标宽度")
    title(bar, "C", "加偏置后的效率")
    save(fig, "drive")

if __name__ == "__main__":
    for name in sys.argv[1:] or ("deriv", "map", "drive"):
        globals()[name]()
