"""TRAIN-only T75 law. All five heads, mixtures and diagnostics use this class order."""

import numpy as np
from scipy.special import expit, logsumexp, softmax
from scipy.optimize import minimize

HEADS = ("A", "J", "U", "Rup", "Rdown")
ORDER = ("none", "up", "down", "up_down", "down_up", "same")
DAY = 86400 * 10**9
EPS = 1e-12
RIDGE = 0.25
GATE_RIDGE = 0.01
MAX_STEPS = 50


def need(ok, msg):
    if not ok:
        raise ValueError("HYBRID_" + msg)


def validate(x, cols, *, simplex=False):
    x = np.asarray(x, dtype=np.float64)
    need(
        x.ndim == 2
        and x.shape[1] == cols
        and np.isfinite(x).all()
        and (x >= 0).all()
        and (x <= 1).all(),
        "PROBABILITY",
    )
    if simplex:
        need(np.all(abs(x.sum(1) - 1) <= EPS), "MASS")
    return x


def labels(state):
    s = np.asarray(state)
    need(s.ndim == 1 and np.isin(s, range(-1, 6)).all(), "STATE")
    up, down = np.isin(s, (1, 3)), np.isin(s, (2, 4))
    return (
        np.column_stack((s > 0, s == 5, up, s == 3, s == 4)),
        np.column_stack((s >= 0, s > 0, up | down, up, down)),
    )


def law(q):
    a, j, u, ru, rd = validate(q, 5).T
    high, low = a * (1 - j) * u, a * (1 - j) * (1 - u)
    return validate(
        np.column_stack(
            (1 - a, high * (1 - ru), low * (1 - rd), high * ru, low * rd, a * j)
        ),
        6,
        simplex=True,
    )


def marginals(p):
    n, u, d, ud, du, j = validate(p, 6, simplex=True).T
    both = ud + du + j
    return dict(activity=1 - n, up=u + both, down=d + both, both=both, none=n)


def condition(p, base):
    n, u, d, ud, du, j = validate(p, 6, simplex=True).T
    high, low = u + ud, d + du
    unique = high + low
    den = np.column_stack((np.ones(len(p)), unique + j, unique, high, low))
    rare = den <= EPS
    ref = np.broadcast_to(base, den.shape).copy().astype(float)
    q = np.divide(
        np.column_stack((unique + j, j, high, ud, du)), den, where=~rare, out=ref
    )
    return validate(q, 5), rare


def prior(state):
    y, use = labels(state)
    cnt = use.sum(0)
    need((cnt > 0).all(), "EMPTY_PREFIX")
    return ((y & use).sum(0) + 0.5) / (cnt + 1)


def clock(year, issue, expected):
    end = np.datetime64(f"{year}-01-01", "ns").astype(np.int64)
    nxt = np.datetime64(f"{year + 1}-01-01", "ns").astype(np.int64)
    need(issue.dtype == np.int64 and np.all(np.diff(issue) > 0), "CLOCK")
    fit = np.flatnonzero(issue < end - DAY)
    score = np.flatnonzero((issue >= end) & (issue < nxt))
    need(
        (len(fit), len(score)) == expected
        and issue[fit[-1]] + DAY < end <= issue[score[0]],
        "PURGE",
    )
    return fit, score


def standardized(x):
    z = np.asarray(x, np.float64)
    need(z.ndim == 2 and len(z) > z.shape[1] and np.isfinite(z).all(), "DESIGN")
    mu, sd = z.mean(0), z.std(0)
    return mu, np.where(sd > 0, sd, 1.0)


def solve(objective, start):
    val, grad = objective(start)
    need(
        np.isfinite(val) and np.isfinite(grad).all() and np.linalg.norm(grad) > 0,
        "INITIAL",
    )
    opt = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=MAX_STEPS, gtol=1e-7, ftol=1e-13, maxls=30),
    )
    need(
        opt.success and opt.fun < val and np.max(abs(opt.jac)) < 1e-5,
        "FIT_" + str(opt.message),
    )
    return opt.x, dict(
        initial=float(val),
        initial_gradient=float(np.linalg.norm(grad)),
        final=float(opt.fun),
        steps=int(opt.nit),
        max_gradient=float(abs(opt.jac).max()),
    )


def binary_objective(beta, x, truth, offset):
    logits = x @ beta + offset
    loss = (
        np.logaddexp(0.0, np.where(truth, -logits, logits)).mean()
        + RIDGE * beta @ beta / 2
    )
    return loss, x.T @ (expit(logits) - truth) / len(x) + RIDGE * beta


def readout(x, state, issue):
    y, use = labels(state)
    mu, sd = standardized(x)
    z = (x - mu) / sd
    base = prior(state)
    offset = np.log(base) - np.log1p(-base)
    betas = np.zeros((z.shape[1], 5))
    need(len(issue) == len(x) == len(y) and np.all(np.diff(issue) > 0), "ROW_KEYS")
    weeks = (issue // DAY + 3) // 7
    traces = {}
    for k, head in enumerate(HEADS):
        select = use[:, k]
        a, b = z[select], y[select, k]
        supported = len(a) > z.shape[1] and all(
            m.sum() >= 100 and len(np.unique(weeks[select][m])) >= 8 for m in (b, ~b)
        )
        tr = traces[head] = dict(
            n=len(a), positive=int(b.sum()), prior=float(base[k]), reserve=not supported
        )
        if supported:
            betas[:, k], proof = solve(
                lambda v: binary_objective(v, a, b, offset[k]), betas[:, k]
            )
            tr.update(proof)
    return dict(mu=mu, sd=sd, offset=offset, beta=betas, prior=base), traces


def predict(x, ck):
    z = (x - ck["mu"]) / ck["sd"]
    logits = z @ ck["beta"] + ck["offset"]
    need(np.isfinite(logits).all(), "LOGITS")
    q = expit(logits)
    return q, law(q)


def combine(probs, weights):
    need(
        probs.ndim == 3 and probs.shape[2] == 6 and weights.shape == probs.shape[:2],
        "AXES",
    )
    validate(probs.reshape(-1, 6), 6, simplex=True)
    validate(weights, probs.shape[1], simplex=True)
    return validate(np.einsum("nk,nkj->nj", weights, probs), 6, simplex=True)


def gate_terms(probs, state):
    y, use = labels(state)
    hi, lo = probs[:, :, 1] + probs[:, :, 3], probs[:, :, 2] + probs[:, :, 4]
    truth = np.where(y[:, 2, None], hi, lo)
    need(
        np.all((hi + lo)[use[:, 2]] > EPS) and np.all(truth[use[:, 2]] > 0),
        "ZERO_GATE_TRAIN",
    )
    return use[:, 2], np.log(truth[use[:, 2]]), np.log((hi + lo)[use[:, 2]])


def gate_objective(vector, design, numer, denom):
    scores = design @ vector.reshape(design.shape[1], 3)
    loss = (
        logsumexp(scores + denom, axis=1) - logsumexp(scores + numer, axis=1)
    ).mean()
    grad = (
        design.T
        @ (softmax(scores + denom, axis=1) - softmax(scores + numer, axis=1))
        / len(scores)
    )
    return loss + GATE_RIDGE * vector @ vector / 2, grad.ravel() + GATE_RIDGE * vector


def gate_fit(probs, regime, state, issue, last_fit, year, dynamic):
    boundary = int(np.datetime64(f"{year}-01-01", "ns").astype(np.int64))
    dates = (
        issue.astype("datetime64[ns]")
        .astype("datetime64[Y]")
        .astype("datetime64[ns]")
        .astype(np.int64)
    )
    need(
        last_fit.shape == (len(issue), 3)
        and np.all(last_fit + DAY < dates[:, None])
        and np.all(np.diff(issue) > 0)
        and issue[-1] + DAY < boundary
        and year in (2023, 2024)
        and np.all(np.isfinite(regime)),
        "GATE_LINEAGE",
    )
    mu, sd = standardized(regime)
    z = (regime - mu) / sd
    use, numer, denom = gate_terms(probs, state)
    design = np.column_stack((np.ones(len(z)), z if dynamic else z[:, :0]))[use]
    v, proof = solve(
        lambda b: gate_objective(b, design, numer, denom), np.zeros(3 * design.shape[1])
    )
    return dict(mu=mu, sd=sd, coef=v.reshape(-1, 3)), dict(
        proof, n=len(design), last=int(issue[-1])
    )


def weights(ck, regime):
    z = (regime - ck["mu"]) / ck["sd"]
    b = ck["coef"]
    return validate(softmax(b[0] + z[:, : len(b) - 1] @ b[1:], axis=1), 3, simplex=True)
