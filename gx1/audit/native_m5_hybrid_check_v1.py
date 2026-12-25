"""Independent read-only checks on immutable, out-of-prefix TRAIN predictions."""

import numpy as np

from gx1.audit import native_m5_hybrid_experiment_v1 as ex
from gx1.audit import native_m5_h1_linear_host_v1 as boot

REPORT_SHA = "8fa7418e9d84a741e6f2a69589ef892a9c7f3ea28354c6a07ef36568e4073650"
DAY = 86_400_000_000_000
KEYS = ("A", "J", "U", "Rup", "Rdown")
MODELS = dict(ex.METHODS, hyfixed="fixed", hyconst="constant", hyregime="regime")
need = ex.need


def bindings(policy):
    lane = ex.parent_lane(policy, boot.HYBRID["hyreport"])
    need(
        lane["result"]["sha256"] == REPORT_SHA
        and lane["terminal"] == policy["current_work"]["latest_terminal"],
        "AUDIT_REPORT",
    )
    plan = ex.read(lane["plan"])
    keys = [ex.data.FILE] + [ex.filename(role, y) for role in MODELS for y in ex.COUNTS]
    return dict(
        inputs={k: plan["inputs"][k] for k in keys},
        headers={k: plan["headers"][k] for k in keys},
        report=lane["result"],
        evidence=[lane["result"]],
        output_names=[],
    )


def ledger(d):
    t, y = d["issue"], d["year"]
    step = DAY // 288
    need(
        (np.diff(t) >= step).all()
        and not np.any(t % step)
        and (np.diff(d["rows"]) == 1).all()
        and np.array_equal(t, d["last_input_ns"])
        and np.array_equal(t + 12 * step, d["mature_ns"])
        and np.array_equal(t + DAY, d["day_mature_ns"])
        and np.all(d["tf_closed_ns"] <= t[:, None])
        and np.array_equal(
            y, t.astype("datetime64[ns]").astype("datetime64[Y]").astype(int) + 1970
        ),
        "AUDIT_TIMES",
    )
    full = d["seen"].all(1)
    a, b = d["first"].astype(int).T
    # Rebuild the categories by attendance indicators, then precedence.
    s = (a > 0).astype(int) + 2 * (b > 0)
    both = s == 3
    s[both] += np.where(a[both] < b[both], 0, np.where(b[both] < a[both], 1, 2))
    s[~full] = -1
    first_up = (s == 1) | (s == 3)
    first_down = (s == 2) | (s == 4)
    use = np.stack([s >= 0, s > 0, first_up | first_down, first_up, first_down], axis=1)
    truth = np.stack([s > 0, s == 5, first_up, s == 3, s == 4], axis=1)
    need(
        np.array_equal(s, d["state"])
        and np.array_equal(full, d["full"])
        and np.array_equal(use, d["mask"])
        and np.array_equal(full, d["reason"] == 0),
        "AUDIT_MASKS",
    )
    # Forward fill event buckets from earlier anchors; neither a tie nor a conflict sets the side.
    buckets = np.zeros((len(s), 3), int)
    active = np.ones(len(s), bool)
    px = d["ohlc"]
    for j in range(1, 13):
        end = np.arange(j, len(t))
        i = end - j
        active[i] &= (y[i] == y[end]) & (t[end] - t[i] == step * j)
        hit = (px[end, 1] - px[i, 3] >= 0.75 * d["h1_atr"][i]).astype(int) + 2 * (
            px[i, 3] - px[end, 2] >= 0.75 * d["h1_atr"][i]
        )
        touch = active[i] & (hit != 0)
        buckets[end[touch], hit[touch] - 1] += 1
        active[i[touch]] = False
    carry = ((buckets[:, 0] > 0).astype(int) - (buckets[:, 1] > 0)) * (
        buckets[:, 2] == 0
    )
    need(
        np.array_equal(buckets, d["origins"]) and np.array_equal(carry, d["recheck"]),
        "AUDIT_RECHECK",
    )
    return s, use, truth


def verify(q, p, truth, use, s, row):
    need(
        q.shape == (len(s), 5)
        and p.shape == (len(s), 6)
        and all(np.all((x >= 0) & (x <= 1)) for x in (q, p))
        and np.max(abs(p.sum(1) - 1)) <= 1e-12,
        "AUDIT_SIMPLEX",
    )
    n, u, d, ud, du, j = p.T
    recovered = np.stack(
        [1 - n, j / (1 - n), (u + ud) / (1 - n - j), ud / (u + ud), du / (d + du)],
        axis=1,
    )
    need(np.max(abs(recovered - q)) <= 1e-12, "AUDIT_FACTOR")
    loss = -np.log(np.where(truth, q, 1 - q))
    for k, name in enumerate(KEYS):
        x = row["tasks"][name]
        t = use[:, k]
        need(
            int(t.sum()) == x["n"]
            and abs(loss[t, k].mean() - x["logloss"]) < 1e-12
            and abs(np.mean((q[t, k] - truth[t, k]) ** 2) - x["brier"]) < 1e-12,
            "AUDIT_SCORE_" + name,
        )
    take = s >= 0
    joint = -np.log(p[take, s[take]])
    need(
        len(joint) == row["six"]["n"]
        and abs(joint.mean() - row["six"]["logloss"]) < 1e-12
        and np.max(abs(joint - (loss * use).sum(1)[take])) < 1e-10,
        "AUDIT_CHAIN",
    )
    return loss[:, 2]


def resample(t, delta):
    # Rebuild the moving four-week blocks directly from start indices (no weight matrix).
    rng = np.random.default_rng(20261221)
    boot_sum = np.zeros((10000, 2))
    for clock, v in zip(t, delta, strict=True):
        week = (clock + 3 * DAY) // (7 * DAY)
        w = week - week[0]
        n = int(w[-1]) + 1
        starts = rng.integers(n - 3, size=(10000, (n + 3) // 4))
        if v is None:
            continue
        ix = (starts[:, :, None] + np.arange(4)).reshape(10000, -1)[:, :n]
        good = np.isfinite(v)
        by_week = np.array(
            [
                np.bincount(w[good], weights=values[good], minlength=n)
                for values in (v, np.ones(len(v)))
            ]
        ).T
        boot_sum += by_week[ix].sum(1)
    return np.quantile(boot_sum[:, 0] / boot_sum[:, 1], [0.025, 0.975])


def measure(p, guard):
    report = ex.read(p["report"])

    def load(k):
        return ex.a.load_named(p["inputs"][k], guard, p["headers"][k])

    d = load(ex.data.FILE)
    s, use, truth = ledger(d)
    clock, delta, months, checks = [], {"T1": [], "constant": []}, {}, {}
    for year, (nt, ns) in ex.COUNTS.items():
        cut = int(np.datetime64(str(year) + "-01-01", "ns").astype(int))
        tr = d["issue"] + DAY < cut
        v = d["year"] == year
        t = d["issue"][v]
        clock.append(t)
        end = d["issue"][tr][-1]
        need(tr.sum() == nt and len(t) == ns and end + DAY < cut <= t[0], "AUDIT_FOLD")
        prior = ((truth[tr] & use[tr]).sum(0) + 0.5) / (use[tr].sum(0) + 1)
        losses = {}
        page = report["windows"][str(year)]["models"]
        for role, name in MODELS.items():
            z = load(ex.filename(role, year))
            need(
                np.array_equal(z["issue"], t)
                and np.array_equal(z["rows"], d["rows"][v])
                and np.all(z["last_fit_ns"] == end)
                and np.all(z["base"] == prior),
                "AUDIT_MATCH",
            )
            if role in ("hys0", "hys", "hymr", "hyhydra"):
                need(
                    z["encoder_cutoff_ns"] == cut
                    and z["encoder_last_ns"][0] == end
                    and z["encoder_train_rows"] == nt
                    and z["encoder_first_ns"][0] == d["issue"][0],
                    "AUDIT_PREFIX",
                )
            if "weights" in z:
                need(
                    np.all(z["weights"] >= 0)
                    and np.all(abs(z["weights"].sum(1) - 1) < 1e-12)
                    and np.all(z["component_fit_ns"] == end),
                    "AUDIT_WEIGHT",
                )
            for tag in ["", "TS", "TR", "SR"] if role == "hyfixed" else [""]:
                pre = tag + "_" if tag else ""
                losses[tag or name] = verify(
                    z[pre + "q"],
                    z[pre + "p"],
                    truth[v],
                    use[v],
                    s[v],
                    page[tag or name],
                )
        for ref in delta:
            diff = np.where(use[v, 2], losses["regime"] - losses[ref], np.nan)
            delta[ref].append(None if year == 2022 and ref == "constant" else diff)
        levels = np.digitize(d["regime"][v, 0], np.log([0.8, 1.25]), right=False)
        levels[d["regime"][v, 0] == np.log(1.25)] = 1
        for half in (1, 2):
            sub = (t < int(np.datetime64(f"{year}-07-01", "ns").astype(int))) == (
                half == 1
            )
            months[f"{year}H{half}"] = np.bincount(levels[sub], minlength=3).tolist()
        checks[str(year)] = dict(
            issued=len(t), tasks=use[v].sum(0).tolist(), verified=len(losses)
        )
    uncertainty = {}
    for name, draws in delta.items():
        ci = resample(clock, draws)
        test = report["contrasts"]["regime_vs_" + name][
            "active" if name == "constant" else "pooled"
        ]["logloss"]
        need(np.max(abs(ci - [test["lo"], test["hi"]])) < 1e-12, "AUDIT_INTERVAL")
        uncertainty[name] = ci.tolist()
    need(
        set(guard["physical_payload_opens"])
        == {v["path"] for v in p["inputs"].values()}
        and not guard["denied_attempts"]
        and p["expected_boot"] == ex.h.current_live_boot(),
        "AUDIT_BOOKEND",
    )
    return dict(
        outputs={},
        decision=dict(status="VERIFIED", candidate_status=report["decision"]["status"]),
        checks=checks,
        relative_volatility=months,
        reproduced_intervals=uncertainty,
        optimizer_updates=0,
        model_forwards=0,
        gradient_calls=0,
        dev_fit=False,
        dev_scored=False,
        training_authorized=False,
        test_data_used=False,
        independent_confirmation=False,
        economic_edge_proven=False,
        selection=False,
        scaling_authorized=False,
    )
