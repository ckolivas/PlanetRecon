"""Gate-1 known-transfer estimators: E1, E2a0, E2a, E2b."""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

from planetrecon import constants as C


def wiener_num_den(
    otfs: np.ndarray,
    images: np.ndarray,
    sigma2: np.ndarray,
    lam_f: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    ifs = np.fft.fft2(images, axes=(-2, -1))
    w = 1.0 / np.clip(sigma2.astype(np.float64), C.DEN_FLOOR, None)
    w = w[:, None, None]
    num = np.sum(np.conj(otfs) * ifs * w, axis=0)
    den = np.sum(np.abs(otfs) ** 2 * w, axis=0) + lam_f
    den = np.maximum(den, C.DEN_FLOOR)
    return num, den


def e1(
    otfs: np.ndarray,
    images: np.ndarray,
    sigma2: np.ndarray,
    lam_f: np.ndarray,
) -> np.ndarray:
    """Closed-form multi-frame quadratic/Wiener estimator (R9 §8.1)."""
    num, den = wiener_num_den(otfs, images, sigma2, lam_f)
    return np.fft.ifft2(num / den).real


def e2a0(
    otfs: np.ndarray,
    images: np.ndarray,
    sigma2: np.ndarray,
    lam_f: np.ndarray,
    tol: float = 1e-10,
    maxiter: int = C.E2A0_CG_MAXITER,
    x0: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Conjugate-gradient numerical realisation of the E1 objective (§8.2)."""
    w = (1.0 / np.clip(sigma2.astype(np.float64), C.DEN_FLOOR, None))[:, None, None]
    num = np.sum(np.conj(otfs) * np.fft.fft2(images, axes=(-2, -1)) * w, axis=0)
    den = np.sum(np.abs(otfs) ** 2 * w, axis=0) + lam_f
    b = np.fft.ifft2(num).real.ravel()
    shape = images.shape[-2:]
    n = int(np.prod(shape))

    def matvec(v):
        return np.fft.ifft2(den * np.fft.fft2(v.reshape(shape))).real.ravel()

    A = LinearOperator((n, n), matvec=matvec, dtype=np.float64)
    x0v = None if x0 is None else np.asarray(x0, dtype=np.float64).ravel()
    n_iter = 0

    def count_iteration(_x):
        nonlocal n_iter
        n_iter += 1

    x, info = cg(A, b, rtol=tol, maxiter=maxiter, x0=x0v, callback=count_iteration)
    recon = np.asarray(x, dtype=np.float64).reshape(shape)
    residual = float(np.linalg.norm(matvec(x) - b))
    relative_residual = residual / max(float(np.linalg.norm(b)), 1e-12)
    return recon, {
        "cg_info": int(info), "n_iter_cap": int(maxiter), "n_iter": n_iter,
        "normal_residual": residual, "normal_relative_residual": relative_residual,
        "converged": bool(info == 0),
        "termination_reason": "converged" if info == 0 else (
            "iteration_limit" if info > 0 else "solver_failure"
        ),
    }


def _apply_spectral_support(image: np.ndarray, support: np.ndarray) -> np.ndarray:
    of = np.fft.fft2(np.asarray(image, dtype=np.float64)) * support
    return np.fft.ifft2(of).real


def positivity_violation(image: np.ndarray) -> float:
    return float(max(0.0, -np.min(np.asarray(image, dtype=np.float64))))


def out_of_support_fraction(image: np.ndarray, support: np.ndarray) -> float:
    """Out-of-support Fourier norm / total Fourier norm."""
    freq = np.fft.fft2(np.asarray(image, dtype=np.float64))
    total = float(np.linalg.norm(freq))
    if total <= 0.0:
        return 0.0
    leaked = freq[np.asarray(support) < 0.5]
    return float(np.linalg.norm(leaked) / total)


def project_positivity_support(
    image: np.ndarray,
    support: np.ndarray,
    maxiter: int = C.DYKSTRA_MAXITER,
    tol: float = C.DYKSTRA_TOL,
    p: np.ndarray | None = None,
    q: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Euclidean projection onto {x ≥ 0} ∩ bandlimited(support) via Dykstra.

    Sequential clip-then-support-then-clip is not a projection onto the
    intersection: the final positivity clip restores out-of-support power.
    """
    x = np.asarray(image, dtype=np.float64).copy()
    support = np.asarray(support, dtype=np.float64)
    if x.ndim != 2 or x.shape != support.shape or not np.all(np.isfinite(x)):
        raise ValueError("projection requires a finite 2-D image and matching support")
    if not np.all((support == 0) | (support == 1)):
        raise ValueError("spectral support must be a binary mask")
    reflected = support[np.ix_((-np.arange(x.shape[0])) % x.shape[0],
                               (-np.arange(x.shape[1])) % x.shape[1])]
    if not np.array_equal(support, reflected):
        raise ValueError("real-image spectral support must be centrosymmetric in FFT order")
    if maxiter < 1 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("projection maxiter and tolerance must be positive")
    if p is None:
        p = np.zeros_like(x)
    else:
        p = np.asarray(p, dtype=np.float64).copy()
    if q is None:
        q = np.zeros_like(x)
    else:
        q = np.asarray(q, dtype=np.float64).copy()
    if any(v.shape != x.shape or not np.all(np.isfinite(v)) for v in (p, q)):
        raise ValueError("projection dual arrays must be finite and match the image")
    # Dykstra's invariant is target = x + p + q. Reusing dual corrections
    # without rebasing x instead projects target + p + q, a different problem.
    x -= p + q
    last = float("inf")
    dual_delta = float("inf")
    converged = False
    n_iter = 0
    pos = positivity_violation(x)
    leak = out_of_support_fraction(x, support)
    for n_iter in range(1, int(maxiter) + 1):
        old_p, old_q = p, q
        y = np.maximum(x + p, 0.0)
        p = x + p - y
        z = _apply_spectral_support(y + q, support)
        q = y + q - z
        denom = max(float(np.linalg.norm(z)), 1e-12)
        last = float(np.linalg.norm(z - x) / denom)
        dual_delta = float(
            max(np.linalg.norm(p - old_p), np.linalg.norm(q - old_q))
            / max(np.linalg.norm(z), np.linalg.norm(p), np.linalg.norm(q), 1e-12)
        )
        x = z
        pos = positivity_violation(x)
        if pos <= C.FEASIBLE_POS_TOL and last < tol and dual_delta < tol:
            leak = out_of_support_fraction(x, support)
            if leak <= C.FEASIBLE_SUPPORT_TOL:
                converged = True
                break
    if not converged:
        leak = out_of_support_fraction(x, support)
    info = {
        "n_iter": int(n_iter),
        "rel_delta": last,
        "converged": converged,
        "dual_rel_delta": dual_delta,
        "method": "dykstra",
        "positivity_violation": pos,
        "out_of_support": leak,
        "p": p,
        "q": q,
    }
    return x, info


def constraint_diagnostics(image: np.ndarray, support: np.ndarray) -> dict:
    pos = positivity_violation(image)
    leak = out_of_support_fraction(image, support)
    return {
        "positivity_violation": pos,
        "out_of_support": leak,
        "feasible": bool(pos <= C.FEASIBLE_POS_TOL and leak <= C.FEASIBLE_SUPPORT_TOL),
    }


def isotropic_tv_grad(image: np.ndarray, eps: float = C.E2B_TV_EPS) -> np.ndarray:
    """Gradient of :func:`isotropic_tv`."""
    o = np.asarray(image, dtype=np.float64)
    dx = np.zeros_like(o)
    dy = np.zeros_like(o)
    dx[:, :-1] = o[:, 1:] - o[:, :-1]
    dy[:-1, :] = o[1:, :] - o[:-1, :]
    nrm = np.sqrt(dx * dx + dy * dy + eps * eps)
    px = dx / nrm
    py = dy / nrm
    grad = np.zeros_like(o)
    grad[:, 1:] += px[:, :-1]
    grad[:, :-1] -= px[:, :-1]
    grad[1:, :] += py[:-1, :]
    grad[:-1, :] -= py[:-1, :]
    return grad


def e2a(
    otfs: np.ndarray,
    images: np.ndarray,
    sigma2: np.ndarray,
    lam_f: np.ndarray,
    support: np.ndarray,
    maxiter: int = C.E2A_FISTA_MAXITER,
    tol: float = C.E2A_FISTA_TOL,
    x0: np.ndarray | None = None,
    tv_mu: float = 0.0,
    tv_eps: float = C.E2B_TV_EPS,
    adaptive_restart: bool = True,
) -> tuple[np.ndarray, dict]:
    """Positivity + spectral-support reconstruction of the E1 quadratic (§8.3).

    Optional Charbonnier TV (``tv_mu``) is the E2b production prior. A1o must
    call this with ``tv_mu=0`` so it keeps E2a object assumptions (§8.6).
    """
    if maxiter < 1 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("positive iteration budget and finite positive tolerance required")
    num, den = wiener_num_den(otfs, images, sigma2, lam_f)
    support = np.asarray(support, dtype=np.float64)
    den = np.where(support > 0.5, den, 1.0)
    num = num * support
    start = np.fft.ifft2(num / den).real if x0 is None else np.asarray(x0, dtype=np.float64)
    o, proj_info = project_positivity_support(start, support, maxiter=max(C.DYKSTRA_MAXITER, 128))
    dual_p = proj_info["p"]
    dual_q = proj_info["q"]
    lip = float(np.max(den * support))
    if tv_mu > 0.0:
        lip = lip + 8.0 * float(tv_mu) / max(float(tv_eps), 1e-12)
    step = 1.0 / max(lip, C.DEN_FLOOR)

    def stationarity(image):
        grad = np.fft.ifft2((den * np.fft.fft2(image) - num) * support).real
        if tv_mu > 0.0:
            grad += float(tv_mu) * isotropic_tv_grad(image, tv_eps)
        # These duals belong to the most recent gradient-step projection.
        # Rebasing them onto this nearby target avoids a cold projection that
        # can exhaust its budget even when the outer point is already optimal.
        projected, info = project_positivity_support(image - step * grad, support,
                                                    p=dual_p, q=dual_q)
        residual = float(np.linalg.norm(projected - image) / max(np.linalg.norm(image), 1e-12))
        return residual, info, grad

    y = o.copy()
    t = 1.0
    last_delta = 0.0
    n_iter = 0
    stationarity_checks = 0
    inner_projection_failures = 0
    momentum_restarts = 0
    for n_iter in range(1, maxiter + 1):
        of = np.fft.fft2(y)
        grad = np.fft.ifft2((den * of - num) * support).real
        if tv_mu > 0.0:
            grad = grad + float(tv_mu) * isotropic_tv_grad(y, tv_eps)
        o_next, proj_info = project_positivity_support(
            y - step * grad,
            support,
            maxiter=C.DYKSTRA_WARM_MAXITER,
            p=dual_p,
            q=dual_q,
        )
        dual_p = proj_info["p"]
        dual_q = proj_info["q"]
        inner_projection_failures += int(not proj_info["converged"])
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        # Composite gradient restart (O'Donoghue/Candes, arXiv:1204.3982):
        # discard momentum when it points against the projected descent step.
        # This changes acceleration only, not the objective or stopping tests.
        if adaptive_restart and np.vdot(y-o_next, o_next-o).real > 0:
            t_next = 1.0
            y = o_next.copy()
            momentum_restarts += 1
        else:
            y = o_next + ((t - 1.0) / t_next) * (o_next - o)
        last_delta = float(np.linalg.norm(o_next - o) / max(np.linalg.norm(o_next), 1e-12))
        o = o_next
        t = t_next
        if last_delta < tol and proj_info["converged"]:
            # Acceleration can make successive iterates almost equal away from
            # an optimum. Spend the remaining budget unless the gradient mapping
            # also certifies stationarity with a converged constraint projection.
            residual, check, _ = stationarity(o)
            stationarity_checks += 1
            if residual < tol and check["converged"]:
                break
    o, proj_info = project_positivity_support(o, support)
    kkt, kkt_info, grad_o = stationarity(o)
    stationarity_checks += 1
    feas = constraint_diagnostics(o, support)
    converged = bool(
        last_delta < tol and feas["feasible"] and proj_info["converged"]
        and kkt_info["converged"] and kkt < tol
    )
    return o, {
        "n_iter": n_iter,
        "rel_delta": last_delta,
        "step": step,
        "converged": converged,
        "termination_reason": "converged" if converged else (
            "projection_not_converged" if not (proj_info["converged"] and kkt_info["converged"])
            else "iteration_limit" if n_iter == maxiter else "final_check_failed"
        ),
        "stationarity_checks": stationarity_checks,
        "inner_projection_failures": inner_projection_failures,
        "momentum_restarts": momentum_restarts,
        "adaptive_restart": bool(adaptive_restart),
        "tv_mu": float(tv_mu),
        "positivity_violation": feas["positivity_violation"],
        "out_of_support": feas["out_of_support"],
        "feasible": feas["feasible"],
        "kkt_residual": kkt,
        "grad_norm": float(np.linalg.norm(grad_o)),
        "projection_converged": proj_info["converged"],
        "kkt_projection_converged": kkt_info["converged"],
        "projection_iters": int(proj_info["n_iter"]),
        "projection_method": "dykstra",
        "estimator_operator_version": C.ESTIMATOR_OPERATOR_VERSION,
    }


def e2b(
    otfs: np.ndarray,
    images: np.ndarray,
    sigma2: np.ndarray,
    lam_f: np.ndarray,
    support: np.ndarray,
    mu: float | None = None,
    tv_eps: float = C.E2B_TV_EPS,
    maxiter: int = C.E2A_FISTA_MAXITER,
    tol: float = C.E2A_FISTA_TOL,
    x0: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """E2a plus the locked production object prior (R9 §8.5)."""
    tv_mu = C.E2B_TV if mu is None else float(mu)
    recon, info = e2a(
        otfs,
        images,
        sigma2,
        lam_f,
        support,
        maxiter=maxiter,
        tol=tol,
        x0=x0,
        tv_mu=tv_mu,
        tv_eps=tv_eps,
    )
    info = dict(info)
    info["prior"] = "charbonnier_isotropic_tv"
    info["tv_eps"] = float(tv_eps)
    return recon, info
