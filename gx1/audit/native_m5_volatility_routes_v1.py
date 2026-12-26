"""Fixed historical substitutions within the frozen FXPROBE volatility route."""

from functools import lru_cache

import numpy as np

from gx1.audit import native_m5_passage_donors_v1 as donors


FAMILY = "family:vol_compression_encoder"
PROFILE = "a0fdaf47276ff11e2732dbbcf5bdc8e3f180f7a6cea06714464fb787a8f5b73a"
BATCH, HOUR = 256, 3_600_000_000_000
HOURS = (1, 168, 336)
FIELDS = {
    "atr": ("atr_z", "atr_bps_14"),
    "compression": (
        "bb_width_atr", "volatility.bars_in_squeeze", "volatility.squeeze_release_age_bars",
        "volatility.bandwidth_rel", "_v1_bb10_bandwidth_change_3", "_v1_bb_squeeze_20_2",
    ),
    "range": ("rvol_20", "_v1_pk_sigma20", "_v1_range_z", "_v1_kurt_r", "range_z20"),
}
GROUPS = ("whole", *FIELDS)


def _need(ok, reason):
    if not ok:
        raise ValueError("VOL_ROUTE_" + reason)


@lru_cache(maxsize=1)
def _layout():
    profile, routes, exact = donors._layout()
    _need(profile["contract_sha256"] == PROFILE, "PROFILE")
    names = profile["physical_field_names"]
    signal, mtf = names["signal"], names["mtf"]
    whole = routes[FAMILY]
    groups = {"whole": whole}
    # Each local volatility field is tied to exactly one TF alias. Derive all
    # local, snapshot and continuous context positions from these same links.
    for group, fields in FIELDS.items():
        selected = tuple(sorted(mtf.index(f) for f in fields))
        local = tuple(sorted(i for pairs in exact.values() for i, j in pairs if j in selected))
        ctx = tuple(i for i, f in enumerate(names["ctx_cont"])
                    if signal.index("ctx_cont." + f) in local)
        groups[group] = dict(seq_x=local, snap_x=local, ctx_cont=ctx, ctx_cat=(),
                             **{"seq_" + tf.lower(): selected for tf in donors.native.TIMEFRAMES})
    for key, columns in whole.items():
        merged = sorted(i for group in FIELDS for i in groups[group][key])
        _need(merged == list(columns) and len(set(merged)) == len(merged), "PARTITION_" + key)
    for tf, pairs in exact.items():
        key = "seq_" + tf.lower()
        for route in groups.values():
            _need(all((i in route["seq_x"]) == (j in route[key]) for i, j in pairs), "ALIAS_" + tf)
    overlap = {
        tag: sum(len(set(whole[k]).intersection(cols)) for k, cols in route.items())
        for tag, route in routes.items() if tag != FAMILY and tag.startswith("family:")
    }
    _need(len(overlap) == 7 and not any(overlap.values()), "OVERLAP")
    return profile, groups, exact, overlap


def protocol():
    """Fresh JSON values. No mutable route or provider object escapes."""
    p, groups, exact, overlap = _layout()
    names = p["physical_field_names"]
    tf_keys = {"seq_" + tf.lower(): tf for tf in donors.native.TIMEFRAMES}
    lengths = dict(seq_x=donors.native.MODEL_NATIVE_SEQ_LEN, snap_x=1, ctx_cat=1, ctx_cont=1,
                   **{k: donors.native.WINDOWS[tf] for k, tf in tf_keys.items()})
    surfaces = dict(seq_x="signal", snap_x="signal", ctx_cat="ctx_cat", ctx_cont="ctx_cont",
                    **dict.fromkeys(tf_keys, "mtf"))
    return dict(
        family=FAMILY, profile_sha256=PROFILE, hours=list(HOURS), batch=BATCH,
        donor="Last input-ready close at or before issue minus lag in UTC. Keep repeated donors.",
        substitution="Copy every timestep before normalization. Keep every unselected column.",
        lengths=lengths,
        groups={
            group: {key: dict(indices=list(cols), names=[names[surfaces[key]][i] for i in cols])
                    for key, cols in route.items()} for group, route in groups.items()
        },
        cells_per_row={g: sum(len(c)*lengths[k] for k, c in route.items())
                       for g, route in groups.items()},
        exact_signal_mtf_pairs={tf: [[i, j] for i, j in pairs if i in groups["whole"]["seq_x"]]
                                for tf, pairs in exact.items()},
        other_family_overlap_columns=dict(overlap),
        retained=dict(
            categories=[*donors.native.norm.CTX_CAT_DOMAINS,
                        *donors.native.norm.SIGNAL_SEMANTIC_CATEGORICAL_DOMAINS,
                        *donors.native.norm.MTF_SEMANTIC_CATEGORICAL_DOMAINS],
            xau_daily=list(p["native_xau_d1_context_fields"]),
            examples=["bb_position", "spread_bps", "close_range_observed", "mom_5_atr"],
            limits="Other families still carry ATR-scaled distances, returns and native daily volatility.",
        ),
    )


def _rows(rows):
    r = np.asarray(rows)
    _need(r.ndim == 1 and r.dtype == np.int64 and len(r) and (r >= 0).all(), "ROWS")
    return r


def donor_rows(provider, rows, hours):
    """Only the input-ready axis and UTC issue clock participate in selection."""
    from gx1.audit import native_m5_post_hit_h1_t75_equal_paths_v1 as paths

    _need(type(hours) is int and hours in HOURS, "LAG")
    r = _rows(rows)
    t, ready = provider.issue_ns, provider.input_ready
    delay = hours * HOUR
    _need(t.dtype == np.int64 and t.ndim == 1 and ready.dtype == np.bool_
          and ready.shape == t.shape and np.all(t[1:] > t[:-1])
          and r.max() < len(t) and ready[r].all()
          and t[r].min() >= np.iinfo(np.int64).min + delay, "CLOCK")
    available = np.flatnonzero(ready)
    pos = np.searchsorted(t[available], t[r] - delay, side="right") - 1
    _need((pos >= 0).all(), "HISTORY")
    out = available[pos]
    if hours == 168:
        _need(np.array_equal(out, paths.donors(provider, r)), "FXPROBE")
    return out


def gather(provider, rows):
    """Read unique donor rows once and restore their original multiplicity."""
    from gx1.audit import native_m5_hybrid_fair_report_v1 as fair

    r = _rows(rows)
    _need(len(r) <= BATCH == fair.ex.a.B, "BATCH")
    return fair._donor_batch(provider, r)


def replace(current, donor, group):
    """Use the original whole-family checks and restore its unselected columns."""
    profile, groups, exact, _ = _layout()
    _need(isinstance(group, str) and group in groups, "GROUP")
    whole = groups["whole"]
    out = donors.replace(current, donor, whole)
    if group == "whole":
        return out
    for key, columns in whole.items():
        restore = tuple(i for i in columns if i not in groups[group][key])
        if restore:
            values = current[key][..., restore]
            _need(np.isfinite(values).all(), "NONFINITE_" + key)
            out[key][..., restore] = values
    donors._check(out, profile, exact)
    return out
