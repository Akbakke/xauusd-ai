"""Frozen TRAIN input substitutions on raw NativeM5FeatureProvider.gather batches.

The caller binds row identity and earlier donor time before gathering. These are
input routes, not recomputed market paths or mutually independent causes.
"""

from functools import lru_cache

import numpy as np

from gx1.contracts import market_state_native_m5_feature_inputs_v1 as native
from gx1.features import htf_features as htf
from gx1.features.micro_structure_v1 import range_observation_masking_pairs


def _need(ok, why):
    if not ok:
        raise ValueError("PASSAGE_DONOR_" + why)


@lru_cache(maxsize=1)
def _layout():
    profile = native.owners.compile_technical_only_entry_execution_profile()
    fields = profile["physical_field_names"]
    signal, mtf = fields["signal"], fields["mtf"]
    families = profile["local_specialists"]
    daily = profile["native_xau_d1_context_fields"]
    context = native.owners.model_native_context_specialist_routing_contract()
    clocks = {
        name: tf
        for tf, names in htf.MODEL_NATIVE_MTF_SCALAR_FIELDS_BY_TIMEFRAME_V4.items()
        for name in names
    }
    clocks.update(dict.fromkeys(daily, "D1"))
    exact = {}
    links = []
    for tf in native.TIMEFRAMES:
        if tf == "M5":
            pairs = [
                (x, y)
                for x, y in native.layers.model_native_m5_local_per_bar_exact_aliases()
                if x in signal and y in mtf
            ]
        else:
            scalars = (
                *htf.MODEL_NATIVE_MTF_SCALAR_PER_BAR_EXACT_ALIASES_V4[tf],
                (tf.lower() + "_trend_state_age_bars_v2", "trend_state_age_bars"),
                (tf.lower() + "_ema_stack_aligned_v2", "ema_stack_aligned_v2"),
            )
            pairs = [("ctx_cont." + x, y) for x, y in scalars]
            clocks.update({x: tf for x, _ in scalars})
        exact[tf] = tuple((signal.index(x), mtf.index(y)) for x, y in pairs)
        links.extend({("signal", i), (tf, j)} for i, j in exact[tf])
        # Raw RSI and centered RSI are affine equivalents, not byte aliases.
        raw = signal.index("ctx_cont." + tf.lower() + "_rsi14_canon_v2")
        links.append({("signal", raw), (tf, mtf.index("rsi14_centered"))})
        # CHoCH and range identities are checked by historical_path_decomposition.
        # The undirected event and its two directions have different owners.
        links.append(
            {
                (tf, mtf.index(n))
                for n in ("smc_choch", "mtf_smc_choch_up", "mtf_smc_choch_down")
            }
        )
        for value, mask in range_observation_masking_pairs(mtf):
            links.append(
                {
                    (tf, value),
                    (tf, mask),
                    *(
                        (tf, mtf.index("mtf_candle_raw_" + n))
                        for n in (
                            "upper_wick_share",
                            "lower_wick_share",
                            "body_signed_range",
                        )
                    ),
                }
            )
    _need(len(exact["M5"]) == 187 and sum(map(len, exact.values())) == 215, "ALIASES")

    # Snapshot and context are projections of the local sequence. Build them
    # after alias closure so a second specialist cannot leak the original value.
    groups = {}
    for family in families:
        groups["family:" + family] = {
            *(
                ("signal", i)
                for i in profile["local_signal_indices_by_specialist"][family]
            ),
            *(("ctx_cat", i) for i in context["ctx_cat_indices"][family]),
            *(
                (tf, i)
                for tf in native.TIMEFRAMES
                for i in profile["mtf_indices_by_specialist"][family]
            ),
        }
    for tf in native.TIMEFRAMES:
        group = {(tf, i) for i in range(len(mtf))}
        group.update(
            ("signal", i)
            for i, name in enumerate(signal)
            if clocks.get(name.removeprefix("ctx_cont."), "M5") == tf
        )
        if tf == "M5":
            group.update(("ctx_cat", i) for i in range(len(fields["ctx_cat"])))
        groups["tf:" + tf] = group
    groups["native_D1"] = {
        ("signal", signal.index("ctx_cont." + name)) for name in daily
    }

    specs = {}
    for name, group in groups.items():
        size = -1
        while size != len(group):
            size = len(group)
            for link in links:
                if not group.isdisjoint(link):
                    group.update(link)
        local = tuple(i for i in range(len(signal)) if ("signal", i) in group)
        specs[name] = {
            "seq_x": local,
            "snap_x": local,
            "ctx_cont": tuple(
                i
                for i, field in enumerate(fields["ctx_cont"])
                if signal.index("ctx_cont." + field) in local
            ),
            "ctx_cat": tuple(
                i for i in range(len(fields["ctx_cat"])) if ("ctx_cat", i) in group
            ),
            **{
                "seq_" + tf.lower(): tuple(
                    i for i in range(len(mtf)) if (tf, i) in group
                )
                for tf in native.TIMEFRAMES
            },
        }
    return profile, specs, exact


def routes(profile):
    """Return the eight specialist routes, five physical clocks and own-XAU D1."""
    canonical, specs, _ = _layout()
    _need(profile == canonical, "PROFILE")
    return {name: dict(spec) for name, spec in specs.items()}


def _check(out, profile, exact):
    fields = profile["physical_field_names"]
    local = out["seq_x"]
    _need(
        np.array_equal(local[:, -1].view(np.uint32), out["snap_x"].view(np.uint32)),
        "SNAP",
    )
    _need(
        np.array_equal(
            out["snap_x"][:, profile["temporal_alias_signal_indices"]].view(np.uint32),
            out["ctx_cont"][:, profile["temporal_alias_ctx_cont_indices"]].view(
                np.uint32
            ),
        ),
        "CONTEXT",
    )
    for tf, pairs in exact.items():
        # Higher TF scalar aliases are only synchronous on the current snapshot.
        seq = out["seq_" + tf.lower()]
        window = min(seq.shape[1], local.shape[1]) if tf == "M5" else 1
        i, j = zip(*pairs)
        _need(
            np.array_equal(
                local[:, -window:, i].view(np.uint32),
                seq[:, -window:, j].view(np.uint32),
            ),
            "ALIAS_" + tf,
        )
    for key, names, domains in (
        ("ctx_cat", fields["ctx_cat"], native.norm.CTX_CAT_DOMAINS),
        ("seq_x", fields["signal"], native.norm.SIGNAL_SEMANTIC_CATEGORICAL_DOMAINS),
        *(
            (
                "seq_" + tf.lower(),
                fields["mtf"],
                native.norm.MTF_SEMANTIC_CATEGORICAL_DOMAINS,
            )
            for tf in native.TIMEFRAMES
        ),
    ):
        for name, domain in domains.items():
            _need(
                np.isin(out[key][..., names.index(name)], domain).all(),
                "CATEGORY_" + key,
            )
        for value, mask in range_observation_masking_pairs(names):
            observed = out[key][..., mask]
            _need(
                np.all(
                    (observed == 1) | ((observed == 0) & (out[key][..., value] == 0))
                ),
                "RANGE_" + key,
            )


def replace(current, donor, route):
    """Copy complete raw donor histories for one predeclared route, row by row."""
    profile, specs, exact = _layout()
    _need(route in specs.values(), "ROUTE")
    _need(set(current) == set(donor) == set(route), "KEYS")
    widths = profile["physical_widths"]
    shapes = {
        "seq_x": (native.MODEL_NATIVE_SEQ_LEN, widths["signal"]),
        "snap_x": (widths["signal"],),
        "ctx_cont": (widths["ctx_cont"],),
        "ctx_cat": (widths["ctx_cat"],),
        **{
            "seq_" + tf.lower(): (native.WINDOWS[tf], widths["mtf"])
            for tf in native.TIMEFRAMES
        },
    }
    out = {}
    for key, shape in shapes.items():
        a, b = current[key], donor[key]
        dtype = np.int64 if key == "ctx_cat" else np.float32
        _need(
            isinstance(a, np.ndarray)
            and isinstance(b, np.ndarray)
            and a.dtype == b.dtype == dtype
            and a.shape == b.shape
            and a.shape[1:] == shape
            and len(a) == len(current["seq_x"]) > 0,
            "BATCH_" + key,
        )
        cols = route[key]
        out[key] = a.copy()
        if cols:
            out[key][..., cols] = b[..., cols]
        _need(np.isfinite(out[key]).all(), "FINITE_" + key)
    _check(out, profile, exact)
    return out
