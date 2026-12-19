"""Pseudo-arclength continuation for folds of the finite-box equations."""

import time

import numpy as np

from gpu_fd_parquet.jfnk import _gmres_matrix_free


def follow(engine, z, lam, z_old, lam_old, gmres, log, max_steps=50, watchdog=False):
    """Follow the real solution curve from two points, finishing at lambda=1.

    The augmented variable is lambda times a fixed scale. Derivatives with
    respect to the field are analytic, only the scalar parameter is differenced.
    """
    bk = engine.bk
    scale = bk.norm(z) / lam
    stack = lambda x, v: bk.concat([x.reshape(-1), bk.asarray(np.array([v]))])
    chord = stack(z - z_old, (lam - lam_old) * scale)
    direction = chord / bk.norm(chord)
    ds = min(0.05 * scale, bk.norm(chord))
    base = stack(z, lam * scale)
    count = 0
    for k in range(max_steps):
        start = time.perf_counter()
        deadline = start + 235.0 if watchdog else None
        predicted = base + ds * direction
        u = predicted
        last = np.inf
        for it in range(7):
            if deadline is not None and time.perf_counter() > deadline:
                raise TimeoutError("Slow pseudo-arclength step")
            t = float(u[-1].real) / scale
            if t <= 0 or abs(t - lam) > 0.18:
                break
            field = u[:-1].reshape(z.shape)
            f, _, factors = engine.evaluate(field, t, True)
            count += 1
            r = stack(f, bk.vdot(direction, u - predicted).real)
            err = bk.norm(r) / scale
            if err < 2.0e-5:
                break
            if not err < last * 1.2 or it == 6:
                break
            last = err
            eps = 2e-6
            df = (
                engine.evaluate(field, t + eps)[0] - engine.evaluate(field, t - eps)[0]
            ) / (2 * eps * scale)
            count += 2

            def product(v):
                out = engine.tangent(v[:-1].reshape(z.shape), factors) + v[-1].real * df
                # The tangent is obtained by intersecting the curve with
                # a hyperplane perpendicular to the previous secant.
                phase = (v.conj() * direction).real.sum().reshape(1) + 0j
                return bk.concat([out.reshape(-1), phase])

            step, mv = _gmres_matrix_free(
                product, -r, bk, tol=0.002, max_iter=gmres, restarts=2, real_linear=True
            )
            count += mv
            u = u + step
            if watchdog and (time.perf_counter() - start) > 200:
                raise TimeoutError("Slow pseudo-arclength step")
        if not 0 < t or abs(t - lam) > 0.18 or not err < 2.0e-5:
            ds *= 0.5
            if log:
                log(f"[arc] retry near {lam:.6f} with ds={ds / scale:.4g}")
            if ds < 2.0e-4 * scale:
                raise RuntimeError("Arclength corrector stalled")
            continue
        chord = u - base
        length = bk.norm(chord)
        new = chord / length
        cosine = bk.vdot(new, direction).real
        if log:
            log(
                f"[arc] {k} lambda={t:.7f} ds={ds / scale:.3g} cos={cosine:.3g} "
                f"Newton={it} err={err:.3e} evaluations={count}"
            )
        if t >= 1.0:
            return (base[:-1] + chord[:-1] * ((1.0 - lam) / (t - lam))).reshape(
                z.shape
            ), count
        if length > 2 * ds:
            ds *= 0.5
            continue
        direction, base, lam = new, u, t
        ds = min(
            0.12 * scale,
            ds
            * (
                1.4
                if it <= 3 and cosine > 0.92
                else 0.8
                if it >= 5 or cosine < 0.8
                else 1.0
            ),
        )
    raise RuntimeError(f"Arclength limit at lambda={lam}")
