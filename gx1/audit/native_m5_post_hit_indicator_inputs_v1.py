"""Current closed technical inputs on the frozen sequence's issue axis."""

from functools import lru_cache

import numpy as np

from gx1.audit import native_m5_passage_donors_v1 as donors
from gx1.contracts import market_state_native_m5_feature_inputs_v1 as native
from gx1.features.micro_structure_v1 import range_observation_masking_pairs

WIDTH = 1350


def _need(ok, reason):
    if not ok:
        raise ValueError("INDICATOR_INPUTS_" + reason)


@lru_cache(maxsize=1)
def _layout():
    """Keep the local copy of every declared same-clock alias. Never select on values."""
    profile, routes, exact = donors._layout()
    fields = profile["physical_field_names"]
    names, blocks, pairs, owners_by_column = [], {}, [], []
    families = {f: dict.fromkeys(native.TIMEFRAMES, 0) for f in profile["local_specialists"]}
    for lane, key, domains, owners in (
        ("signal", "signal", native.norm.SIGNAL_SEMANTIC_CATEGORICAL_DOMAINS,
         profile["local_signal_indices_by_specialist"]),
        ("ctx_cat", "ctx_cat", native.norm.CTX_CAT_DOMAINS,
         native.owners.model_native_context_specialist_routing_contract()["ctx_cat_indices"]),
        *((tf, "mtf", native.norm.MTF_SEMANTIC_CATEGORICAL_DOMAINS,
           profile["mtf_indices_by_specialist"]) for tf in native.TIMEFRAMES),
    ):
        omitted = {j for _, j in exact.get(lane, ())}
        first = len(names)
        indices, nominal, offsets = [], [], {}
        for i, field in enumerate(fields[key]):
            if i in omitted:
                continue
            family, = (f for f in families if i in owners[f])
            clock = lane
            if lane in ("signal", "ctx_cat"):
                source = "snap_x" if lane == "signal" else lane
                clock, = (tf for tf in native.TIMEFRAMES if i in routes["tf:" + tf][source])
            offsets[i] = len(names)
            for level in domains.get(field, (None,)):
                if level is not None:
                    nominal.append((len(names), i, level))
                names.append(lane + ":" + field + ("" if level is None else f"={level}"))
                indices.append(i)
                owners_by_column.append((family, clock))
                families[family][clock] += 1
        blocks[lane] = (slice(first, len(names)), indices, nominal)
        for value, mask in range_observation_masking_pairs(fields[key]):
            _need((value in omitted) == (mask in omitted), "PARTIAL_MASK_ALIAS")
            if value not in omitted:
                pairs.append((offsets[value], offsets[mask]))
    _need(len(names) == len(set(names)) == WIDTH and len(pairs) == 5
          and len(families) == 8 and all(all(v.values()) for v in families.values()), "COVERAGE")
    return tuple(names), tuple(pairs), blocks, families, tuple(owners_by_column)


def column_names():
    return _layout()[0]


def range_pairs():
    """Encoded (value, observation mask) positions, one for each physical clock."""
    return _layout()[1]


def coefficient_coverage(beta, daily):
    """A nonzero fitted coefficient documents use, not later predictive value."""
    names, _, _, families, grouping = _layout()
    _need(beta.shape == (len(names),) and np.isfinite(beta).all(), "COEFFICIENTS")
    used = {f: dict.fromkeys(native.TIMEFRAMES, 0) for f in families}
    inactive = []
    for j, (family, clock) in enumerate(grouping):
        if beta[j] != 0:
            used[family][clock] += 1
        else:
            inactive.append(names[j])
    return dict(nonzero=used, inactive=inactive,
                d1_nonzero=[name for name, j in sorted(daily.items(), key=lambda pair: pair[1]) if beta[j] != 0])


def _clocks(provider, rows, issue):
    tails, proof = {}, {}
    for tf in native.TIMEFRAMES:
        ts = provider.tf_times[tf]
        length = int(native.htf.MULTI_TF_SHIFT[tf].value)
        tail = provider.tf_tails[tf][rows]
        begin = tail - native.WINDOWS[tf] + 1
        owner = provider.tf_source_rows[tf]
        _need((begin >= 0).all() and (tail < len(ts)).all()
              and np.array_equal(tail, np.searchsorted(ts + length, issue, side="right") - 1)
              and (owner[tail] - owner[begin] == native.WINDOWS[tf] - 1).all(), "ASOF_" + tf)
        closed = ts[tail] + length
        age = issue - closed
        _need((age >= 0).all() and (tf != "M5" or not age.any()), "CLOSE_" + tf)
        tails[tf] = tail
        proof[tf] = dict(distinct=int(1 + np.count_nonzero(np.diff(tail))),
                         max_age_ns=int(age.max()), same_close=int(np.count_nonzero(age == 0)),
                         close_sha256=native._array_sha(closed, "<i8"),
                         owner_sha256=native._array_sha(owner[tail], "<i8"))
    return tails, proof


def indicator_matrix(provider, rows, issue):
    """Project snapshots only, in bounded chunks. All scaling belongs to the earlier fit."""
    profile, _, exact = donors._layout()
    surface = provider.surfaces
    _need(provider.profile == profile and rows.dtype == issue.dtype == np.int64
          and rows.shape == issue.shape and rows.ndim == 1 and len(rows)
          and 0 <= rows[0] <= rows[-1] < len(provider.issue_ns)
          and (np.diff(rows) > 0).all() and (np.diff(issue) > 0).all()
          and np.array_equal(rows, provider.source_row[rows])
          and np.array_equal(issue, provider.issue_ns[rows])
          and np.array_equal(issue, provider.bar_start_ns[rows] + native.BAR_NS)
          and issue[0] >= surface["parameter_available_ns"]
          and provider.input_ready[rows].all(), "AXIS")
    positions = provider._feature_positions(rows)
    first = positions - native.MODEL_NATIVE_SEQ_LEN + 1
    _need((first >= 0).all() and np.array_equal(provider.retained_source_rows[first],
                                              rows - native.MODEL_NATIVE_SEQ_LEN + 1), "LOCAL")
    tails, clocks = _clocks(provider, rows, issue)
    names, pairs, blocks, families, _ = _layout()
    x = np.empty((len(rows), WIDTH), dtype=np.float32)
    for start in range(0, len(rows), 4096):
        sl = slice(start, start + 4096)
        pos = positions[sl]
        values = {"signal": surface["signal"][pos], "ctx_cat": surface["ctx_cat"][pos]}
        values.update({tf: provider.tf_values[tf][tail[sl]] for tf, tail in tails.items()})
        # Check actual snapshot bytes, nominal domains and masked storage before deduplication.
        donors._check(dict(
            seq_x=values["signal"][:, None], snap_x=values["signal"],
            ctx_cont=surface["ctx_cont"][pos], ctx_cat=values["ctx_cat"],
            **{"seq_" + tf.lower(): values[tf][:, None] for tf in tails},
        ), profile, exact)
        for lane, (block, indices, nominal) in blocks.items():
            x[sl, block] = values[lane][:, indices]
            for dst, src, level in nominal:
                x[sl, dst] = values[lane][:, src] == level
        _need(np.isfinite(x[sl]).all(), "NONFINITE")

    # Reconcile every encoded input with first/middle/last full sequence gathers.
    probes = np.unique([0, len(rows) // 2, len(rows) - 1])
    batch = provider.gather(rows[probes], max_rows=3)
    donors._check(batch, profile, exact)
    for lane, (block, indices, nominal) in blocks.items():
        key = {"signal": "snap_x", "ctx_cat": "ctx_cat"}.get(lane, "seq_" + lane.lower())
        raw = batch[key] if batch[key].ndim == 2 else batch[key][:, -1]
        expected = raw[:, indices].astype(np.float32)
        for dst, src, level in nominal:
            expected[:, dst - block.start] = raw[:, src] == level
        _need(np.array_equal(x[probes, block], expected), "GATHER_" + lane)

    # The four own-XAU daily fields must not move between consecutive closed daily bars.
    daily = profile["native_xau_d1_context_fields"]
    cols = [names.index("signal:ctx_cont." + name) for name in daily]
    same = np.diff(tails["D1"]) == 0
    _need(len(cols) == 4 and (np.diff(x[:, cols], axis=0)[same] == 0).all()
          and surface["d1_technical_binding"]["external_macro_sources_read"] is False,
          "DAILY_CONTEXT")
    return x, dict(
        rows=len(rows), width=WIDTH, full_gathers=len(probes), column_sha256=native._sha(names),
        issue_sha256=native._array_sha(issue, "<i8"), rows_sha256=native._array_sha(rows, "<i8"),
        profile_sha256=profile["contract_sha256"], clocks=clocks, families=families,
        d1=dict(columns=dict(zip(daily, cols, strict=True)),
                binding_sha256=surface["d1_technical_binding"]["binding_sha256"]),
        verified_aliases=dict(context=len(profile["temporal_alias_signal_indices"]),
                              **{tf: len(p) for tf, p in exact.items()}),
        range_observed={names[v]: int(np.count_nonzero(x[:, m])) for v, m in pairs},
    )
