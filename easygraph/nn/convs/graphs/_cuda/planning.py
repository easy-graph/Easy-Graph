"""Select a CSR or hybrid schedule per distinct aggregation width."""

import itertools

import numpy as np

from .dispatch import ptr
from .native import native


def select(s, profile, info, budget, threads):
    lib = native()[0]
    lam = np.rint(
        np.array([profile["lam"][k] for k in ["16x8", "16x16", "16x32", "8x16"]]) * 256
    ).astype("i8")
    hs = np.array(list(s.hs), dtype="i4")
    nh = len(hs)
    if not (1 <= nh <= 5):
        raise ValueError("expected 1 to 5 aggregation widths")
    aux = np.zeros((3 * nh, 6), "i8")
    st = np.zeros((3 * nh, 16), "i8")
    takes = np.empty((len(s.rows), 3 * nh), "i4")
    bits = np.empty(len(s.c), dtype="u1" if nh <= 2 else "u2")
    lib.model(
        s.n,
        len(s.rows),
        *map(ptr, [s.rows, s.p, s.c, bits, st]),
        nh,
        ptr(hs),
        ptr(s.activewin),
        ptr(lam),
        ptr(aux),
        ptr(takes),
        info["sm_count"],
        threads,
    )
    return bits, unified(s, hs, st, aux, takes, lam, profile, info, budget)


def stream_choice(csr_ns, tc_ns, launch_ns, windows, remaining):
    # Optimistic screen. Even ideal overlap cannot save more than the shorter stage.
    # Require a nonempty pair, at least two panels and two extra launches covered.
    return int(windows > 1 and remaining > 0 and min(csr_ns, tc_ns) > 2 * launch_ns)


def unified(s, widths, st, aux, takes, lam, profile, info, budget):
    hs = list(map(int, widths))
    nh = len(hs)
    E = len(s.c)
    n = s.n
    beta = float(profile["beta_B_ns"])
    launch = float(profile["launch_ns"])
    prep = E * float(profile["pack_ns_edge"])
    # s.hs counts all invocations in the requested fit, including scheduled evals.

    plans = []
    for q, row in enumerate(st.tolist()):
        sp, u, split, done, t, e, a, b, ab, dr, nt, w, edges, rounds, lo, hi = row
        if not sp:
            continue
        mode = q // nh
        if any(
            st[j, 0] == sp and np.array_equal(takes[:, q], takes[:, j])
            for j in range(mode * nh, q)
        ):
            continue
        x, y, cols = ((t, 0, u), (0, e, u + ab), (a, b, u))[mode]
        tilebuf = 48 * (x + y) + (4 * n + 96) * ((x > 0) + (y > 0))
        meta = (24 * w + 4) if not mode else 40 * w
        size = 12 * (E - sp) + 8 * (n + 1) + 8 * n + n + tilebuf + meta
        plans.append(
            (q, mode, x, y, sp, split, size, nt + split - done + cols, w, done)
        )
    lists = []
    for idx, h in enumerate(hs):
        opts = [
            dict(
                q=-1,
                m=0,
                par=0,
                h=h,
                num=s.hs[h],
                sp=0,
                split=0,
                size=12 * E + 16 * n + 8,
                gain_ns=0.0,
                net_ns=0.0,
            )
        ]
        for q, mode, x, y, sp, split, size, io, w, done in plans:
            a = (h + 63) // 64
            F = 16 if mode else 8 if h <= 8 else 16 if h <= 16 else 32
            k = (h + F - 1) // F
            meta = [88 * w, int(aux[q, 1]), int(aux[q, 2])][mode]
            tile = x * int(lam[{8: 0, 16: 1, 32: 2}[F]]) + y * int(lam[3])
            score = 256 * ((4 * h + 12 * a) * sp - 4 * h * io - k * meta) - k * tile
            if q % nh == idx and score != aux[q, 0]:
                raise RuntimeError("Inconsistent local cost estimate")
            # The two side costs exactly reconstruct M3's analytically estimated gain.
            csr_B = (4 * h + 12 * a) * (E - sp) + 4 * h * (n - done)
            tc_B = 4 * h * (io + done) + k * (meta + tile / 256.0)
            assert 256 * ((4 * h + 12 * a) * E + 4 * h * n - csr_B - tc_B) == score
            par = stream_choice(csr_B / beta, tc_B / beta, launch, w, E - sp)
            gain = score / (256.0 * beta) - launch * ((sp < E) + 2 * par)
            if gain <= 0:
                continue
            opts.append(
                dict(
                    q=q,
                    m=mode,
                    par=par,
                    h=h,
                    num=s.hs[h],
                    sp=sp,
                    split=split,
                    size=size,
                    t16=x,
                    t8=y,
                    gain_ns=gain,
                    net_ns=gain * s.hs[h],
                    csr_ns=csr_B / beta,
                    tc_ns=tc_B / beta,
                    windows=w,
                )
            )
        lists.append(opts)

    def value(choices):
        distinct = {(c["q"], c["m"]): c["size"] for c in choices}
        if sum(distinct.values()) > budget:
            return -float("inf")
        return sum(c["net_ns"] for c in choices) - prep * sum(
            q >= 0 for q, m in distinct
        )

    # Share an encoded plan across widths and charge its setup only once.
    z = max(itertools.product(*lists), key=value)
    if not np.isfinite(value(z)):
        raise MemoryError("no feasible resident plan")
    info["bound"] = not np.isfinite(
        value([max(x, key=lambda r: r["net_ns"]) for x in lists])
    )
    info["net_estimate_s"] = value(z) * 1e-9
    info["prep_per_plan_s"] = prep * 1e-9
    info["gains_256B"] = aux[:, 0].tolist()
    return list(z)
