"""Exact model-native seq513 feature-to-specialist contract.

Every seq/snap field is owned by one of eight trainable evidence specialists.
The retired seven-field external bridge is detected only to fail closed; it is
never an encoder group, model input, prior, or compatibility route.
"""
from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from typing import Iterable, Mapping

from gx1.contracts.entry_model_native_signal_v1 import (
    FORBIDDEN_LEGACY_BRIDGE_FIELDS,
    MODEL_NATIVE_CONTRACT_MODE,
    MODEL_NATIVE_CTX_CAT_DIM,
    MODEL_NATIVE_CTX_CAT_FIELDS,
    MODEL_NATIVE_CTX_CAT_DOMAINS,
    MODEL_NATIVE_CTX_CAT_FIELDS_SHA256,
    MODEL_NATIVE_CTX_CONT_DIM,
    MODEL_NATIVE_CTX_CONT_FIELDS,
    MODEL_NATIVE_CTX_CONT_FIELDS_SHA256,
    RETIRED_MODEL_NATIVE_SIGNAL_FIELDS,
    MODEL_NATIVE_SELECTED_FEATURE_COUNT,
    MODEL_NATIVE_SIGNAL_DIM,
    MODEL_NATIVE_AVAILABLE_CANDIDATE_FIELDS,
    MODEL_NATIVE_MANDATORY_SELECTED_FIELDS,
    ordered_model_native_signal_fields,
)
from gx1.features.entry_model_native_feature_layers_v1 import (
    CANDLE_PRIMITIVE_MANDATORY_FEATURE_NAMES,
    FOUNDATION_STRUCTURE_FEATURE_NAMES,
    LEVEL_REGISTRY_M5_LAYER_FEATURE_NAMES,
    MODEL_NATIVE_MANDATORY_FAMILY_FEATURES,
    MODEL_NATIVE_MANDATORY_SELECTED_FEATURE_COUNT,
    MOMENTUM_EVENT_M5_LAYER_FEATURE_NAMES,
    PRICE_DERIVED_FEATURE_NAMES,
    RAW_MTF_TREND_LAYER_FEATURE_NAMES,
    SMC_LOCAL_EVENT_LAYER_FEATURE_NAMES,
    SWING_EVENT_LAYER_FEATURE_NAMES,
    TRENDLINE_REGISTRY_M5_LAYER_FEATURE_NAMES,
    VOLATILITY_SQUEEZE_LOCAL_LAYER_FEATURE_NAMES,
)
from gx1.features.micro_structure_v1 import MICRO_FEATURE_NAMES_V1
from gx1.features.volume_features import VOLUME_FEATURE_NAMES


SPECIALIST_GROUPS: "OrderedDict[str, dict[str, str]]" = OrderedDict(
    [
        (
            "structure_swing_encoder",
            {
                "encoder": "structure_swing_encoder",
                "role": "HH/HL/LH/LL, BOS/CHoCH age, swing structure, impulse and pullback phase.",
            },
        ),
        (
            "smc_liquidity_encoder",
            {
                "encoder": "smc_liquidity_encoder",
                "role": "Sweep/reclaim, false breakout, S/R, level proximity, wick liquidity and premium/discount.",
            },
        ),
        (
            "trend_ema_encoder",
            {
                "encoder": "trend_ema_encoder",
                "role": "EMA stack, slope, trend proxy, price-vs-EMA and multi-timeframe trend agreement.",
            },
        ),
        (
            "vol_compression_encoder",
            {
                "encoder": "vol_compression_encoder",
                "role": "ATR, volatility regime, range compression, squeeze, expansion and release.",
            },
        ),
        (
            "momentum_flow_encoder",
            {
                "encoder": "momentum_flow_encoder",
                "role": "Returns, impulse follow-through, dip confirmation, CLV and recent directional flow.",
            },
        ),
        (
            "session_regime_encoder",
            {
                "encoder": "session_regime_encoder",
                "role": "Asia/EU/US/overlap, session boundary, time pockets and session x structure interactions.",
            },
        ),
        (
            "chart_geometry_encoder",
            {
                "encoder": "chart_geometry_encoder",
                "role": "Identified trendlines, channels and level-registry geometry.",
            },
        ),
        (
            "price_action_candle_encoder",
            {
                "encoder": "price_action_candle_encoder",
                "role": "Candle body/wick/range shape when it is not already a liquidity or structure interaction.",
            },
        ),
    ]
)

MODEL_NATIVE_TRAINING_SPECIALISTS = tuple(SPECIALIST_GROUPS)

# Exact all-eight-family routing for the per-resolution V4 surface.  This is a
# second use of the same eight semantic owners, not a parallel specialist
# taxonomy.  The HTF feature contract owns ordered emission; this owner binds
# every emitted name to exactly one specialist and rejects older 6/8 surfaces
# when explicit family×timeframe routing is requested.
from gx1.features.htf_features import (  # noqa: E402
    LOCAL_MOMENTUM_V30_PRIMITIVE_FEATURES,
    MULTI_TF_PER_BAR_FEATURES_V4,
    MULTI_TF_V4_FULL_PRIMITIVE_FEATURES,
    MULTI_TF_V4_FULL_PRIMITIVE_SPECIALISTS,
    MULTI_TF_TIMEFRAMES_LOWER_M5_LAST,
    MULTI_TF_V4_CANDLE_PRIMITIVE_FEATURES,
    MULTI_TF_V4_LEVEL_REGISTRY_FEATURES,
    MULTI_TF_V4_MOMENTUM_EVENT_FEATURES,
    MULTI_TF_V4_SWING_FEATURES,
    MULTI_TF_V4_TREND_EVENT_FEATURES,
    MULTI_TF_V4_TRENDLINE_REGISTRY_FEATURES,
    MULTI_TF_V4_VOLUME_FEATURES,
    MULTI_TF_V4_VOLATILITY_SQUEEZE_FEATURES,
)
from gx1.features.smc_v1 import (  # noqa: E402
    SMC_MTF_FEATURE_NAMES_V1,
    SMC_MTF_GEOMETRY_FEATURE_NAMES_V1,
)

MULTI_TF_SPECIALIST_ROUTING_SCHEMA_VERSION = (
    "entry_multi_tf_eight_family_specialist_routing_v10"
)
MULTI_TF_SPECIALIST_FEATURE_GROUPS_V4 = OrderedDict(
    [
        (
            "structure_swing_encoder",
            tuple(MULTI_TF_V4_SWING_FEATURES),
        ),
        (
            "smc_liquidity_encoder",
            tuple(SMC_MTF_FEATURE_NAMES_V1)
            # V29 Phase A: the per-TF immutable pivot-anchor registry block
            # (design doc §1.4 routing: level identity/touch/break/retest is
            # liquidity-level evidence).
            + tuple(MULTI_TF_V4_LEVEL_REGISTRY_FEATURES),
        ),
        (
            "trend_ema_encoder",
            (
                "ema20_dist_atr",
                "ema50_dist_atr",
                "ema100_dist_atr",
                "ema200_dist_atr",
                "ema20_slope_atr",
                "ema50_slope_atr",
                # 2026-09-21 (F-22): ema100 finally has its slope on the lanes.
                "ema100_slope_atr",
                "ema200_slope_atr",
                "ema50_200_spread_delta_5_atr",
                "ema_stack_aligned_v2",
                "adx14",
                # V30 (2026-08-13): signed DI spread from the same _adx14
                # producer as raw adx14 — trend-direction evidence.
                "di_spread_signed",
                "trend_state_age_bars",
            )
            # V29 Phase A: EMA50/200 spread/state/cross events + price-vs-EMA
            # cross events and ages (trend_ema GAP-1/2/3).
            + tuple(MULTI_TF_V4_TREND_EVENT_FEATURES),
        ),
        (
            "vol_compression_encoder",
            (
                "atr_bps_14",
                "bb_width_atr",
            )
            + tuple(MULTI_TF_V4_VOLATILITY_SQUEEZE_FEATURES),
        ),
        (
            "momentum_flow_encoder",
            (
                "rsi14_centered",
                # 2026-09-21 (F-11): ``rsi14_delta_5`` retired with the per-TF
                # surface — exactly 50*(rsi14_centered[t]-rsi14_centered[t-5]).
                "mom_5_atr",
                "mom_20_atr",
                "bb_position",
            )
            # V29 Phase A: RSI threshold/divergence and mom20 sign-flip
            # events (momentum_flow G1/G2).
            + tuple(MULTI_TF_V4_MOMENTUM_EVENT_FEATURES)
            # Raw tick-count activity on each TF's own closed OHLCV bars.
            + tuple(MULTI_TF_V4_VOLUME_FEATURES),
        ),
        (
            "session_regime_encoder",
            (
                # 2026-09-21 (F-24): renamed with the operand it has had
                # since D-4 (5-bar rolling VWAP distance).
                "vwap_rolling5_dist_atr",
                "vwap20_dist_atr",
                "vwap96_dist_atr",
                # 2026-08-18 (V30 wave 2): renamed with its repair — the slope
                # now differences a rolling 5-bar VWAP instead of a cumulative
                # session VWAP. Same specialist, same position.
                "vwap_rolling5_slope_atr",
            ),
        ),
        (
            "chart_geometry_encoder",
            tuple(SMC_MTF_GEOMETRY_FEATURE_NAMES_V1)
            # V29 Phase A: the per-TF trendline/channel registry block
            # (design doc §2: sloped-line evidence is chart geometry).
            + tuple(MULTI_TF_V4_TRENDLINE_REGISTRY_FEATURES),
        ),
        (
            "price_action_candle_encoder",
            (
                "close_open_atr",
                # ``body_pct`` left this group on 2026-08-19 with the per-TF
                # surface: it was exactly
                # ``abs(mtf_candle_raw_body_signed_range)`` on every row of
                # every lane, and that signed twin is already routed here by
                # MULTI_TF_V4_CANDLE_PRIMITIVE_FEATURES below, so the
                # specialist keeps the same evidence with the sign added.
                *MULTI_TF_V4_CANDLE_PRIMITIVE_FEATURES,
            ),
        ),
    ]
)

for _specialist, _fields in tuple(MULTI_TF_SPECIALIST_FEATURE_GROUPS_V4.items()):
    MULTI_TF_SPECIALIST_FEATURE_GROUPS_V4[_specialist] = _fields + tuple(
        name for name in MULTI_TF_V4_FULL_PRIMITIVE_FEATURES
        if MULTI_TF_V4_FULL_PRIMITIVE_SPECIALISTS[name] == _specialist
    )


def require_multi_tf_specialist_routing_v4(
    feature_names: Iterable[str],
) -> "OrderedDict[str, tuple[int, ...]]":
    """Bind the exact V4 field order to all eight non-empty specialists."""
    ordered = tuple(str(name) for name in feature_names)
    if ordered != tuple(MULTI_TF_PER_BAR_FEATURES_V4):
        raise RuntimeError(
            "ENTRY_MULTI_TF_SPECIALIST_FEATURE_CONTRACT_INVALID"
        )
    if tuple(MULTI_TF_SPECIALIST_FEATURE_GROUPS_V4) != (
        MODEL_NATIVE_TRAINING_SPECIALISTS
    ):
        raise RuntimeError("ENTRY_MULTI_TF_SPECIALIST_ORDER_INVALID")
    flattened = tuple(
        name
        for names in MULTI_TF_SPECIALIST_FEATURE_GROUPS_V4.values()
        for name in names
    )
    if (
        len(flattened) != len(set(flattened))
        or set(flattened) != set(ordered)
        or any(not names for names in MULTI_TF_SPECIALIST_FEATURE_GROUPS_V4.values())
    ):
        raise RuntimeError("ENTRY_MULTI_TF_SPECIALIST_COVERAGE_INVALID")
    index = {name: position for position, name in enumerate(ordered)}
    return OrderedDict(
        (
            specialist,
            tuple(sorted(index[name] for name in names)),
        )
        for specialist, names in MULTI_TF_SPECIALIST_FEATURE_GROUPS_V4.items()
    )


# Import-time proof: a contract edit cannot silently orphan, duplicate or
# reorder one family×timeframe input.
MULTI_TF_SPECIALIST_INDICES_V4 = require_multi_tf_specialist_routing_v4(
    MULTI_TF_PER_BAR_FEATURES_V4
)

MODEL_NATIVE_EXPECTED_SIGNAL_DIM = MODEL_NATIVE_SIGNAL_DIM
MODEL_NATIVE_EXPECTED_SELECTED_FEATURE_COUNT = MODEL_NATIVE_SELECTED_FEATURE_COUNT
MODEL_NATIVE_EXPECTED_SPECIALIST_FEATURE_COUNT = (
    MODEL_NATIVE_MANDATORY_SELECTED_FEATURE_COUNT
)
MODEL_NATIVE_CONTEXT_SPECIALIST_ROUTING_SCHEMA_VERSION = (
    "entry_model_native_context_specialist_routing_v7"
)
MODEL_NATIVE_CONTEXT_TEMPORAL_ALIAS_POLICY_SCHEMA_VERSION = (
    "entry_model_native_context_temporal_alias_policy_v1"
)
MODEL_NATIVE_NOMINAL_CTX_CONT_FIELDS: tuple[str, ...] = ()
MODEL_NATIVE_NOMINAL_CTX_CONT_CARDINALITY = 0
SPECIALIST_FUSION_ACTIVE_HEADS = (
    "entry_action_q",
    "position_size",
    "dip",
    "forecast",
    "timing",
    "tail_risk",
    "vol_forecast",
    "side_mae",
    "trendline_event",
)

SPECIALIST_FUSION_BLOCKED_HEADS = (
    "hold_horizon",
    "direction",
    "tradable",
    "path_quality",
    "mfe_first_n",
    "bad_path",
    "clean_edge",
    "survival",
    "path_quality_log_var",
    "mtf_direction",
    "trade_side_hierarchy",
    "side_validity",
)
SPECIALIST_SHARED_REACHABLE_HEADS = SPECIALIST_FUSION_ACTIVE_HEADS

FORBIDDEN_LEGACY_BRIDGE_SPECIALIST = "forbidden_legacy_bridge"
_FORBIDDEN_LEGACY_BRIDGE_FIELDS = frozenset(FORBIDDEN_LEGACY_BRIDGE_FIELDS)

from gx1.features.d1_macro_context_v1 import D1_MACRO_CONTEXT_FIELDS as _D1_MACRO_CONTEXT_FIELDS  # noqa: E402

# 2026-10-11 (operator decision): the D1 macro/positioning family (COT, cross-asset
# panel, macro drivers) is regime context. The model contract requires every
# specialist to own sequence, multi-timeframe and context partitions, so a
# context-only encoder would be new architecture; the session/regime specialist
# is the one declared owner of all 61 fields.
D1_MACRO_CONTEXT_SPECIALIST = "session_regime_encoder"
# Keys are stored lower-cased because the classifier normalizes names that way.
_D1_MACRO_CONTEXT_OVERRIDES = {
    **{f"ctx_cont.{name}".lower(): D1_MACRO_CONTEXT_SPECIALIST for name in _D1_MACRO_CONTEXT_FIELDS},
    **{name.lower(): D1_MACRO_CONTEXT_SPECIALIST for name in _D1_MACRO_CONTEXT_FIELDS},
}

from gx1.features.gc_native_field_catalog_v1 import SPECIALIST_OWNERS as _GC_OWNERS
from gx1.features.gc_native_field_catalog_v1 import catalog_contract as _gc_field_catalog_contract  # noqa: E402

CONTEXT_FEATURE_SPECIALIST_OVERRIDES = {
    **_D1_MACRO_CONTEXT_OVERRIDES,
    **{key: owner for name, owner in _GC_OWNERS.items() for key in (name.lower(), 'ctx_cont.' + name.lower())},
    # Distance from the D1 EMA200 is trend alignment evidence.  The ``_atr``
    # suffix denotes normalization only and must not transfer semantic
    # ownership to the volatility specialist.
    "ctx_cont.d1_dist_from_ema200_atr": "trend_ema_encoder",
    "d1_dist_from_ema200_atr": "trend_ema_encoder",
    # Raw one-observation change in EMA200 distance is directional momentum;
    # ATR only supplies the unit and must not route it to volatility.
    "ctx_cont.d1_dist_change_1bar_atr_v4": "momentum_flow_encoder",
    "d1_dist_change_1bar_atr_v4": "momentum_flow_encoder",
    # 2026-08-18 (V30 wave 2): the D1 five-bar return. It reached the momentum
    # owner through the ``pct_change`` lexical token, which the rename to
    # ``d1_change_5_bps_canon_v2`` removes (pandas' pct_change is a FRACTION and
    # the producer multiplies by 1e4, so ``pct`` was the wrong word). Routed
    # EXPLICITLY here, exactly like its ``d1_dist_change_1bar_atr_v4`` sibling
    # above, rather than adding a ``change`` token that would also claim
    # ``session_change_flag`` and every ``*_change_local_geometry`` candle field.
    "ctx_cont.d1_change_5_bps_canon_v2": "momentum_flow_encoder",
    "d1_change_5_bps_canon_v2": "momentum_flow_encoder",
    "ctx_cont.m15_ema5_20_spread_atr_canon_v2": "trend_ema_encoder",
    "m15_ema5_20_spread_atr_canon_v2": "trend_ema_encoder",
    "ctx_cont.h4_mid_ema50_dist_atr_canon_v2": "trend_ema_encoder",
    "h4_mid_ema50_dist_atr_canon_v2": "trend_ema_encoder",
    # D1 close location inside the trailing 20-day range is range-location
    # structure evidence: the chart-geometry layer declares it as a source
    # field and consumes it as its D1 range-location input.  The trailing
    # ``range`` token names the structure, not candle body/wick shape, and
    # must not fall through to the price-action owner.
    "ctx_cont.d1_close_pct_in_20day_range_canon_v2": "chart_geometry_encoder",
    "d1_close_pct_in_20day_range_canon_v2": "chart_geometry_encoder",
    "ctx_cont.spread_bps": "session_regime_encoder",
    "spread_bps": "session_regime_encoder",
    # V30 package 4 (2026-08-13): the quote/spread-dynamics block joins its
    # level sibling ``spread_bps`` in the execution/session-regime specialist.
    # Two of the three names would reach that encoder through the broad
    # ``spread`` lexical rule anyway; ``quote_range_asymmetry_bps`` would not
    # (``range`` is claimed earlier by the volatility owner), so all three are
    # routed EXPLICITLY here rather than depending on keyword precedence.
    # Semantics: how expensive and how disorderly the quote is at the decision
    # bar — abstention/execution-regime evidence, never direction evidence.
    "ctx_cont.spread_bps_delta_1": "session_regime_encoder",
    "spread_bps_delta_1": "session_regime_encoder",
    "ctx_cont.spread_extremes_sum_bps": "session_regime_encoder",
    "spread_extremes_sum_bps": "session_regime_encoder",
    "ctx_cont.quote_range_asymmetry_bps": "session_regime_encoder",
    "quote_range_asymmetry_bps": "session_regime_encoder",
    # V30 package 8A (2026-08-13): the two swing-structure "level intact"
    # flags (swing_structure_v1.SWING_V29_ADDITION_NAMES_V1) name the state of
    # the last CONFIRMED SWING PIVOT, i.e. structure, not a horizontal S/R
    # level.  The substring ``level`` is claimed earlier by the liquidity
    # owner, so — exactly like the quote/spread block above — they are routed
    # EXPLICITLY here instead of depending on keyword precedence.
    "swing_high_level_intact": "structure_swing_encoder",
    "swing_low_level_intact": "structure_swing_encoder",
    "ctx_cont.swing_high_level_intact": "structure_swing_encoder",
    "ctx_cont.swing_low_level_intact": "structure_swing_encoder",
    "ctx_cat.session_id": "session_regime_encoder",
    "session_id": "session_regime_encoder",
}

FOUNDATION_REQUIREMENT_PATTERNS = OrderedDict(
    [
        (
            "bos_choch_age",
            {
                "expected_specialist": "structure_swing_encoder",
                "tokens": ("foundation_bos_", "foundation_choch_", "foundation_bars_since_structure_break"),
            },
        ),
    ]
)

FOUNDATION_OBJECTIVE_SPECIALISTS = OrderedDict(
    [
        ("bos_choch_age", "structure_swing_encoder"),
    ]
)

MODEL_NATIVE_SPECIALIST_MODEL_CONTRACT = OrderedDict(
    [
        (
            "structure_swing_encoder",
            {
                "model_role": "market_structure_sequence_ai",
                "owned_objectives": ("bos_choch_age",),
                "primary_signal_families": (
                    "HH/HL/LH/LL state",
                    "BOS/CHoCH age",
                    "swing distance",
                    "impulse/pullback phase",
                    "structure break recency",
                ),
                "supports_heads": SPECIALIST_SHARED_REACHABLE_HEADS,
            },
        ),
        (
            "smc_liquidity_encoder",
            {
                "model_role": "smc_liquidity_sequence_ai",
                "owned_objectives": (),
                "primary_signal_families": (
                    "sweep reclaim",
                    "false breakout",
                    "support/resistance proximity",
                    "wick liquidity",
                    "premium/discount",
                ),
                "supports_heads": SPECIALIST_SHARED_REACHABLE_HEADS,
            },
        ),
        (
            "trend_ema_encoder",
            {
                "model_role": "trend_alignment_sequence_ai",
                "owned_objectives": (),
                "primary_signal_families": (
                    "EMA stack",
                    "EMA slope",
                    "price-vs-EMA",
                    "trend age",
                    "multi-timeframe agreement",
                ),
                "supports_heads": SPECIALIST_SHARED_REACHABLE_HEADS,
            },
        ),
        (
            "vol_compression_encoder",
            {
                "model_role": "volatility_regime_sequence_ai",
                "owned_objectives": (),
                "primary_signal_families": (
                    "ATR percentile",
                    "range compression",
                    "squeeze",
                    "compression release",
                    "expansion direction",
                ),
                "supports_heads": SPECIALIST_SHARED_REACHABLE_HEADS,
            },
        ),
        (
            "momentum_flow_encoder",
            {
                "model_role": "momentum_followthrough_sequence_ai",
                "owned_objectives": (),
                "primary_signal_families": (
                    "recent returns",
                    "impulse direction",
                    "acceleration",
                    "CLV",
                    "volatility-adjusted follow-through",
                ),
                "supports_heads": SPECIALIST_SHARED_REACHABLE_HEADS,
            },
        ),
        (
            "session_regime_encoder",
            {
                "model_role": "session_regime_sequence_ai",
                "owned_objectives": (),
                "primary_signal_families": (
                    "Asia/EU/US/overlap",
                    "session boundary",
                    "session age",
                    "spread bucket",
                    "session x structure interactions",
                ),
                "supports_heads": SPECIALIST_SHARED_REACHABLE_HEADS,
            },
        ),
        (
            "chart_geometry_encoder",
            {
                "model_role": "identified_chart_object_sequence_ai",
                "owned_objectives": (),
                "primary_signal_families": (
                    "identified support/resistance levels",
                    "persistent trendline state",
                    "line and level touch history",
                    "break and retest events",
                    "channel geometry",
                ),
                "supports_heads": SPECIALIST_SHARED_REACHABLE_HEADS,
            },
        ),
        (
            "price_action_candle_encoder",
            {
                "model_role": "raw_closed_bar_geometry_sequence_ai",
                "owned_objectives": (),
                "primary_signal_families": (
                    "signed body geometry",
                    "upper/lower wick shares",
                    "close location and zero-range identity",
                    "open/close change versus previous bar",
                    "high/low/range/body change versus previous bar",
                ),
                "supports_heads": SPECIALIST_SHARED_REACHABLE_HEADS,
            },
        ),
    ]
)

MODEL_NATIVE_SMART_FAMILY_CONTRACT = OrderedDict(
    [
        (
            "foundation_cross_family_layer",
            {
                "expected_feature_count": len(FOUNDATION_STRUCTURE_FEATURE_NAMES),
                "expected_specialist_counts": {
                    "structure_swing_encoder": len(
                        FOUNDATION_STRUCTURE_FEATURE_NAMES
                    ),
                },
                "owned_specialists": ("structure_swing_encoder",),
                "purpose": (
                    "Exact stateful local BOS-up, BOS-down and CHOCH ages; "
                    "all former foundation scorebooks are retired."
                ),
            },
        ),
        (
            "raw_mtf_trend_layer",
            {
                "expected_feature_count": len(RAW_MTF_TREND_LAYER_FEATURE_NAMES),
                "expected_specialist_counts": {
                    "trend_ema_encoder": len(RAW_MTF_TREND_LAYER_FEATURE_NAMES)
                },
                "owned_specialists": ("trend_ema_encoder",),
                "purpose": (
                    "Raw M15/H1/H4/D1 trend direction evidence; independently "
                    "computed per closed timeframe with no hand-weighted score."
                ),
            },
        ),
        (
            "price_action_candle_raw_layer",
            {
                "expected_feature_count": len(
                    CANDLE_PRIMITIVE_MANDATORY_FEATURE_NAMES
                ),
                "expected_specialist_counts": {
                    "price_action_candle_encoder": len(
                        CANDLE_PRIMITIVE_MANDATORY_FEATURE_NAMES
                    ),
                },
                "owned_specialists": ("price_action_candle_encoder",),
                "purpose": (
                    "Raw closed-bar body/wick/location and one-bar relative "
                    "geometry; the temporal model learns named patterns."
                ),
            },
        ),
        (
            "price_ema50_200_layer",
            {
                # V30 (2026-08-13): counts DERIVED from the owner tuple (the
                # layer gained chart.local_kama_efficiency_30, then the GAP-2/3
                # age fields and the four price-vs-EMA cross events; prefer
                # derive-from-owner over restated literals).
                "expected_feature_count": len(PRICE_DERIVED_FEATURE_NAMES),
                "expected_specialist_counts": {
                    "trend_ema_encoder": len(PRICE_DERIVED_FEATURE_NAMES),
                },
                "owned_specialists": ("trend_ema_encoder",),
                "purpose": (
                    "Exact local-resolution EMA50/200 state, crosses, "
                    "price-vs-EMA crosses, side/cross durations, slopes, "
                    "price location and the window-30 Kaufman "
                    "efficiency ratio; M5 for Entry and M1 for Exit."
                ),
            },
        ),
        # ── V29 Phase A stage 2 event families (counts DERIVED from the
        # declared owner tuples; docs/V29_EVENT_SURFACE_DESIGN_20260811.md) ──
        (
            "level_registry_m5_layer",
            {
                "expected_feature_count": len(
                    LEVEL_REGISTRY_M5_LAYER_FEATURE_NAMES
                ),
                "expected_specialist_counts": {
                    "smc_liquidity_encoder": len(
                        LEVEL_REGISTRY_M5_LAYER_FEATURE_NAMES
                    ),
                },
                "owned_specialists": ("smc_liquidity_encoder",),
                "purpose": (
                    "Persistent immutable-pivot level identity: nearest "
                    "above/below slots, touch/reaction memory, break and "
                    "signed retest events."
                ),
            },
        ),
        (
            "trendline_registry_m5_layer",
            {
                "expected_feature_count": len(
                    TRENDLINE_REGISTRY_M5_LAYER_FEATURE_NAMES
                ),
                "expected_specialist_counts": {
                    "chart_geometry_encoder": len(
                        TRENDLINE_REGISTRY_M5_LAYER_FEATURE_NAMES
                    ),
                },
                "owned_specialists": ("chart_geometry_encoder",),
                "purpose": (
                    "Real two-point-anchored trendline/channel registry on the "
                    "entry M5 clock: slot projections, touch/break/retest "
                    "events and channel/triangle state."
                ),
            },
        ),
        (
            "swing_structure_event_layer",
            {
                "expected_feature_count": len(SWING_EVENT_LAYER_FEATURE_NAMES),
                "expected_specialist_counts": {
                    "structure_swing_encoder": len(
                        SWING_EVENT_LAYER_FEATURE_NAMES
                    ),
                },
                "owned_specialists": ("structure_swing_encoder",),
                "purpose": (
                    "Confirmed-swing break events with displacement, break "
                    "ages and pivot-sequence deltas/run counts (G1/G2/G4)."
                ),
            },
        ),
        (
            "momentum_event_m5_layer",
            {
                "expected_feature_count": len(
                    MOMENTUM_EVENT_M5_LAYER_FEATURE_NAMES
                ),
                "expected_specialist_counts": {
                    "momentum_flow_encoder": len(
                        MOMENTUM_EVENT_M5_LAYER_FEATURE_NAMES
                    ),
                },
                "owned_specialists": ("momentum_flow_encoder",),
                "purpose": (
                    "RSI extreme age/side and confirmed-pivot regular/hidden "
                    "RSI divergence plus continuous momentum "
                    "on the native M5 Entry or M1 Exit clock (G1/G2)."
                ),
            },
        ),
        (
            "smc_local_event_layer",
            {
                "expected_feature_count": len(
                    SMC_LOCAL_EVENT_LAYER_FEATURE_NAMES
                ),
                "expected_specialist_counts": {
                    # 2026-09-21 (F-18): the sided CHoCH flags join the BOS
                    # displacement on the structure side (3 = displacement +
                    # choch_up + choch_down); everything sweep-shaped stays
                    # liquidity, including the F-19 last-event-side.
                    "structure_swing_encoder": 3,
                    "smc_liquidity_encoder": (
                        len(SMC_LOCAL_EVENT_LAYER_FEATURE_NAMES) - 3
                    ),
                },
                "owned_specialists": (
                    "structure_swing_encoder",
                    "smc_liquidity_encoder",
                ),
                "purpose": (
                    "Native M5/M1 BOS displacement, sided CHoCH flags, "
                    "sided sweep depth, level-identity sweep events and the "
                    "last sweep side plus independent up/down event-anchored "
                    "price, dispersion, level, age and activity memory. "
                    "No field supplies trade direction or an entry veto."
                ),
            },
        ),
        (
            "volatility_squeeze_local_layer",
            {
                "expected_feature_count": len(
                    VOLATILITY_SQUEEZE_LOCAL_LAYER_FEATURE_NAMES
                ),
                "expected_specialist_counts": {
                    "vol_compression_encoder": len(
                        VOLATILITY_SQUEEZE_LOCAL_LAYER_FEATURE_NAMES
                    ),
                },
                "owned_specialists": ("vol_compression_encoder",),
                "purpose": (
                    "TRAIN-fitted native-clock squeeze carriers: raw "
                    "in-squeeze duration, left-censored release age and relative bandwidth "
                    "(D-3 2026-09-20: the active flag, release edge and "
                    "duration-at-release are exact functions of these two "
                    "and are no longer emitted)."
                ),
            },
        ),
    ]
)

if tuple(SPECIALIST_GROUPS) != MODEL_NATIVE_TRAINING_SPECIALISTS:
    raise RuntimeError("MODEL_NATIVE_SPECIALIST_GROUP_ORDER_MISMATCH")
if tuple(MODEL_NATIVE_SPECIALIST_MODEL_CONTRACT) != MODEL_NATIVE_TRAINING_SPECIALISTS:
    raise RuntimeError("MODEL_NATIVE_SPECIALIST_MODEL_CONTRACT_ORDER_MISMATCH")
if sum(
    int(spec["expected_feature_count"])
    for spec in MODEL_NATIVE_SMART_FAMILY_CONTRACT.values()
) != MODEL_NATIVE_EXPECTED_SPECIALIST_FEATURE_COUNT:
    raise RuntimeError("MODEL_NATIVE_SPECIALIST_FEATURE_COUNT_MISMATCH")
if tuple(MODEL_NATIVE_SMART_FAMILY_CONTRACT) != tuple(
    family for family, _features in MODEL_NATIVE_MANDATORY_FAMILY_FEATURES
):
    raise RuntimeError("MODEL_NATIVE_SPECIALIST_FAMILY_REGISTRY_ORDER_MISMATCH")
for _family, _features in MODEL_NATIVE_MANDATORY_FAMILY_FEATURES:
    if int(MODEL_NATIVE_SMART_FAMILY_CONTRACT[_family]["expected_feature_count"]) != len(
        _features
    ):
        raise RuntimeError(
            f"MODEL_NATIVE_SPECIALIST_FAMILY_COUNT_MISMATCH: {_family}"
        )

SPECIALIST_CONTRACT_MODES = (MODEL_NATIVE_CONTRACT_MODE,)


def require_model_native_specialist_contract_mode(mode: object) -> str:
    """Return the exact active mode or reject historical/blank aliases."""

    if not isinstance(mode, str) or mode != MODEL_NATIVE_CONTRACT_MODE:
        raise ValueError(
            "model-native specialist contract mode required: "
            f"observed={mode!r} expected={MODEL_NATIVE_CONTRACT_MODE!r}"
        )
    return mode


def required_training_specialists_for_mode(mode: str) -> tuple[str, ...]:
    require_model_native_specialist_contract_mode(mode)
    return MODEL_NATIVE_TRAINING_SPECIALISTS


def specialist_model_contract_for_mode(
    mode: str,
) -> "OrderedDict[str, dict[str, object]]":
    require_model_native_specialist_contract_mode(mode)
    return MODEL_NATIVE_SPECIALIST_MODEL_CONTRACT


def specialist_contract_training_allowed_for_mode(mode: str) -> bool:
    require_model_native_specialist_contract_mode(mode)
    return True


def model_native_recommended_fusion_metadata() -> dict[str, object]:
    return {
        "type": "cross_attended_dynamic_gated_specialists_plus_five_tf_cooperation",
        "gate_context": list(MODEL_NATIVE_CTX_CAT_FIELDS),
        "heads": list(SPECIALIST_FUSION_ACTIVE_HEADS),
        "active_heads": list(SPECIALIST_FUSION_ACTIVE_HEADS),
        "blocked_heads": list(SPECIALIST_FUSION_BLOCKED_HEADS),
        "direction_path": (
            "family context -> pre-cross specialist token -> specialist "
            "cross-attention -> dynamic specialist gate -> specialist+four-Entry-TF "
            "cross-attention -> 128-value learned evidence fusion -> fitted-Q "
            "LONG/SHORT/FLAT action-value head"
        ),
        "independent_timeframe_only_head": None,
        "independent_timeframe_only_head_allowed": False,
    }


def _norm(name: str) -> str:
    return str(name or "").strip().lower()


def _contains_any(name: str, tokens: Iterable[str]) -> bool:
    n = _norm(name)
    return any(token in n for token in tokens)


_PRICE_DERIVED_TREND_FIELDS = frozenset(
    _norm(field) for field in PRICE_DERIVED_FEATURE_NAMES
)
_BASIC_V1_TREND_FIELDS = frozenset(
    {
        # 2026-08-19: renamed with its volatility-coupling repair in
        # gx1.features.basic_v1 (price-fraction -> ATR multiple). The name must
        # be routed exactly here: it still contains "spread", and the lexical
        # fallback below maps "spread" to session_regime_encoder, so a stale
        # literal in this set would SILENTLY move an EMA trend field into the
        # execution/session specialist.
        "_v1_ema3_ema6_spread_atr",
        "_v1_kama30_change_5_atr",
        "_v1_tema20_change_3_atr",
    }
)

# The tick-volume family is declared PARTICIPATION evidence by its owner
# (gx1.features.volume_features): surge detection, fast-vs-slow activity,
# percentile rank of price-update activity are quote-activity quantities,
# not observed aggressor flow or volatility magnitudes. Routing through the
# lexical "vol" matcher handed them to the volatility specialist; the exact
# declared field set belongs to the momentum/flow owner.
_VOLUME_PARTICIPATION_FIELDS = frozenset(
    _norm(field) for field in VOLUME_FEATURE_NAMES
)
_RETIRED_MODEL_NATIVE_SIGNAL_FIELDS = frozenset(
    _norm(field) for field in RETIRED_MODEL_NATIVE_SIGNAL_FIELDS
)
_LOCAL_NATIVE_MOMENTUM_FIELDS = frozenset(
    _norm(field) for field in LOCAL_MOMENTUM_V30_PRIMITIVE_FEATURES
)
# The local price/quote primitives are ONE producer module
# (gx1.features.micro_structure_v1) but not one specialist concept.  Each name
# is routed to the specialist whose declared role in
# MODEL_NATIVE_SPECIALIST_MODEL_CONTRACT above matches the formula that module
# declares for it, not to whichever encoder the producer happens to live next
# to.  Routing them as one block sent three returns, one price-vs-EMA distance
# and two single-bar close-location fields to chart_geometry_encoder, whose
# declared role is "identified support/resistance levels, persistent trendline
# state, line and level touch history, break and retest events, channel
# geometry" -- none of which any of the six computes.  Splitting one PRODUCER
# across specialists is required here; the rule these sets exist to enforce is
# that a UNIT suffix (``_atr``, ``_bps``, ``spread``) must not decide the owner,
# not that a module's outputs must stay together.
#
# close_return_3_bps[t]      = (close[t]/close[t-3]-1)*10000
# close_return_5_bps[t]      = (close[t]/close[t-5]-1)*10000
# close_return_acceleration_1_bps[t]
#                            = ((close[t]/close[t-1]-1)-(close[t-1]/close[t-2]-1))*10000
# -> momentum_flow_encoder declares "recent returns" and "acceleration".
_LOCAL_MICRO_MOMENTUM_FIELDS = frozenset(
    {
        "close_return_3_bps",
        "close_return_5_bps",
        "close_return_acceleration_1_bps",
    }
)
# close_distance_from_ema5_bps[t] = (close[t]-classic_sma_seeded_ema5[t])/close[t]*10000
# -> trend_ema_encoder declares "price-vs-EMA".
_LOCAL_MICRO_TREND_FIELDS = frozenset({"close_distance_from_ema5_bps"})
# close_distance_below_high_range_fraction[t] = (high[t]-close[t])/(high[t]-low[t])
# close_range_observed[t]                     = 1 iff high[t] > low[t]
# Both are computed from ONE bar's own high/low/close with no reference to any
# earlier bar, and price_action_candle_encoder declares exactly
# "close location and zero-range identity".  The second field is the first
# one's zero-range validity flag, so the pair stays with one owner.
_LOCAL_MICRO_CANDLE_FIELDS = frozenset(
    {
        "close_distance_below_high_range_fraction",
        "close_range_observed",
    }
)
_LOCAL_MICRO_STRUCTURE_FIELDS = (
    _LOCAL_MICRO_MOMENTUM_FIELDS
    | _LOCAL_MICRO_TREND_FIELDS
    | _LOCAL_MICRO_CANDLE_FIELDS
)
# Fail closed on a producer change: a seventh local primitive must be
# adjudicated here rather than fall through to the lexical rules below.
if _LOCAL_MICRO_STRUCTURE_FIELDS != frozenset(
    _norm(field) for field in MICRO_FEATURE_NAMES_V1
):
    raise RuntimeError("LOCAL_MICRO_STRUCTURE_SPECIALIST_ROUTING_INCOMPLETE")

# One emitted name must reach ONE specialist whichever lane it arrives on.
# ``MULTI_TF_SPECIALIST_FEATURE_GROUPS_V4`` above is the executing authority for
# the family x timeframe lane; this map DERIVES from that owner (rule 13: no
# restated literal) so the classifier cannot contradict it.  Without it the
# lexical rules answered ``ema20_slope_atr`` -> vol_compression_encoder, because
# the ATR DENOMINATOR is matched before the EMA SUBJECT, and returned
# ``unmapped`` for ``adx14``, ``bb_position`` and ``mtf_smc_structure_bias``.
_MULTI_TF_V4_DECLARED_SPECIALIST = {
    _norm(name): specialist
    for specialist, names in MULTI_TF_SPECIALIST_FEATURE_GROUPS_V4.items()
    for name in names
}
# The per-timeframe projection emits ``f"{tf_lower}_{output_name}_v2"``
# (htf_features._project / MODEL_NATIVE_CONTEXT_MTF_PROJECTION), which is how
# ``m15_ema20_slope_atr_v2`` reaches a caller.  Timeframes come from the same
# owner as the lane itself.
_MULTI_TF_V4_LANE_PREFIXES = tuple(
    f"{timeframe}_" for timeframe in MULTI_TF_TIMEFRAMES_LOWER_M5_LAST
)


def _multi_tf_v4_declared_specialist(bare: str) -> str | None:
    """Return the V4-declared owner for a bare or per-timeframe lane name."""

    declared = _MULTI_TF_V4_DECLARED_SPECIALIST.get(bare)
    if declared is not None:
        return declared
    if not bare.endswith("_v2"):
        return None
    for prefix in _MULTI_TF_V4_LANE_PREFIXES:
        if not bare.startswith(prefix):
            continue
        inner = bare[len(prefix) : -len("_v2")]
        for candidate in (inner, f"{inner}_v2"):
            declared = _MULTI_TF_V4_DECLARED_SPECIALIST.get(candidate)
            if declared is not None:
                return declared
    return None


def classify_entry_specialist_feature(name: str) -> str:
    """Return the primary specialist group for one emitted seq/snap feature."""
    n = _norm(name)
    bare = n
    for prefix in ("chart.", "ctx_cont.", "ctx_cat.", "snap.", "seq."):
        if bare.startswith(prefix):
            bare = bare[len(prefix) :]
            break

    if bare in _FORBIDDEN_LEGACY_BRIDGE_FIELDS:
        return FORBIDDEN_LEGACY_BRIDGE_SPECIALIST
    if bare in _RETIRED_MODEL_NATIVE_SIGNAL_FIELDS:
        return FORBIDDEN_LEGACY_BRIDGE_SPECIALIST
    if n.startswith("momentum.flow_") or bare.startswith("momentum.flow_"):
        return "momentum_flow_encoder"
    if n in CONTEXT_FEATURE_SPECIALIST_OVERRIDES:
        return CONTEXT_FEATURE_SPECIALIST_OVERRIDES[n]
    if bare in CONTEXT_FEATURE_SPECIALIST_OVERRIDES:
        return CONTEXT_FEATURE_SPECIALIST_OVERRIDES[bare]

    if n.startswith("candle.raw_") or bare.startswith("candle.raw_"):
        return "price_action_candle_encoder"

    # These eleven fields are one local-resolution EMA formula family.  Route
    # the exact emitted fields before broad lexical rules: four names contain
    # ``spread`` as an EMA spread, not execution/session spread evidence.
    if n in _PRICE_DERIVED_TREND_FIELDS:
        return "trend_ema_encoder"
    # Exact basic-v1 trend formulas. Their fidelity names expose either the
    # fractional spread or ATR normalization; broad lexical routing would
    # otherwise mistake ``spread`` for execution context and ``atr`` for a
    # volatility target even though ATR is only the unit denominator.
    if bare in _BASIC_V1_TREND_FIELDS:
        return "trend_ema_encoder"
    # The local-price primitives are routed by declared formula, one field at a
    # time, before any lexical matcher can decide them on a unit suffix.
    if bare in _LOCAL_MICRO_MOMENTUM_FIELDS:
        return "momentum_flow_encoder"
    if bare in _LOCAL_MICRO_TREND_FIELDS:
        return "trend_ema_encoder"
    if bare in _LOCAL_MICRO_CANDLE_FIELDS:
        return "price_action_candle_encoder"

    if n.startswith("chart.structure_swing_") or bare.startswith("structure_swing_"):
        return "structure_swing_encoder"

    # Every exact owner above still wins.  Only a LEXICAL decision may be
    # overridden by the family x timeframe owner.
    _declared = _multi_tf_v4_declared_specialist(bare)
    if _declared is not None:
        return _declared

    if _contains_any(
        n,
        (
            "geometry_",
            "fib_",
            "fibonacci",
            "trendline",
            "channel_",
            "triangle",
            "flag_pullback",
            "ema_cross",
            "line_pattern",
            # V29 trendline/channel registry emissions (design doc §2): the
            # The local M5 lane carries them as chart.geomline_*/chart.geomchan_*.
            "geomline_",
            "geomchan_",
        ),
    ):
        return "chart_geometry_encoder"

    # Session x structure is intentionally owned by the session encoder even
    # when the name also contains BOS/HH/sweep. The point is regime conditioning.
    if _contains_any(
        n,
        (
            "foundation_asia_x_",
            "foundation_eu_x_",
            "foundation_us_x_",
            "foundation_overlap_x_",
            "session_regime.",
            "session_regime_",
            "is_asia",
            "asia",
            "eu_x_",
            "us_x_",
            "overlap",
            "session",
            "session_id",
            "hour_",
            "dow_",
            "spread",
            "regime",
            "dist_to_boundary",
        ),
    ):
        return "session_regime_encoder"

    if _contains_any(
        n,
        (
            "foundation_sweep",
            "foundation_false_breakout",
            "sweep",
            "liquidity",
            "sr_",
            "support",
            "resistance",
            "premium_discount",
            "premium_state",
            "premium_extreme",
            "level",
            "pivot",
            "dist_to_r",
            "dist_to_s",
            "dist_to_m5_hi",
            "dist_to_m5_lo",
            "dist_to_m15_hi",
            "dist_to_m15_lo",
            "dist_to_h1_hi",
            "dist_to_h1_lo",
            "dist_to_h4_hi",
            "dist_to_h4_lo",
            "dist_to_d1_hi",
            "dist_to_d1_lo",
            "wick_level",
            "major_level",
        ),
    ):
        return "smc_liquidity_encoder"

    if _contains_any(
        n,
        (
            "foundation_hh_state",
            "foundation_hl_state",
            "foundation_lh_state",
            "foundation_ll_state",
            "foundation_structure",
            "foundation_bos",
            "foundation_choch",
            "foundation_bars_since_structure_break",
            "foundation_impulse",
            "foundation_pullback",
            "retracement_from_last_impulse",
            "smc_swing",
            "smc_bos",
            "smc_choch",
            "bos",
            "choch",
            "swing",
            "pullback",
            "struct_",
            "near_recent_swing",
            "lh_x_",
            "hh_x_",
            "hl_x_",
            "ll_x_",
            # V29 structure_swing G4 run counts (swing_structure_v1
            # SWING_V29_ADDITION_NAMES_V1): pivot-sequence structure evidence.
            # V30 package 8A completed the set with the two MISSING counters.
            "consecutive_higher_lows",
            "consecutive_lower_highs",
            "consecutive_higher_highs",
            "consecutive_lower_lows",
        ),
    ):
        return "structure_swing_encoder"

    # The three raw tick-volume activity primitives are flow evidence. Keep
    # this exact owner set before the generic "vol" matcher; the retired
    # signed-volume composite is rejected above rather than routed.
    if bare in _VOLUME_PARTICIPATION_FIELDS:
        return "momentum_flow_encoder"
    if bare in _LOCAL_NATIVE_MOMENTUM_FIELDS:
        return "momentum_flow_encoder"
    if _contains_any(
        n,
        (
            "foundation_compression",
            "foundation_expansion",
            "atr",
            "vol",
            "rvol",
            "range_compression",
            "range_z",
            "squeeze",
            "bb_bandwidth",
            "bandwidth",
            "sigma",
            "kurt",
        ),
    ):
        return "vol_compression_encoder"

    if _contains_any(
        n,
        (
            "ema",
            "kama",
            "tema",
            "trend",
            "slope",
            "pos_vs_ema",
            "price_vs_ema",
        ),
    ):
        return "trend_ema_encoder"

    if _contains_any(
        n,
        (
            "ret_",
            "mom",
            "momentum",
            "dip_confirmed",
            "dip_proximity",
            "acceleration",
            "clv",
            "followthrough",
            "rsi",
            "pct_change",
            "dist_roc",
            # V29 momentum_flow G1 divergence events (bear/bull divergence and
            # age).
            "divergence",
        ),
    ):
        return "momentum_flow_encoder"

    if _contains_any(n, ("body", "wick", "range", "candle")):
        return "price_action_candle_encoder"

    return "unmapped"


def group_features_by_specialist(features: Iterable[str]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {name: [] for name in SPECIALIST_GROUPS}
    grouped[FORBIDDEN_LEGACY_BRIDGE_SPECIALIST] = []
    grouped["unmapped"] = []
    for feature in features:
        group = classify_entry_specialist_feature(str(feature))
        grouped.setdefault(group, []).append(str(feature))
    return grouped


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def model_native_context_specialist_routing_contract() -> dict[str, object]:
    """Return the exact one-owner routing for every declared context field."""

    ctx_cont_indices = {name: [] for name in MODEL_NATIVE_TRAINING_SPECIALISTS}
    ctx_cat_indices = {name: [] for name in MODEL_NATIVE_TRAINING_SPECIALISTS}
    ctx_cont_names = {name: [] for name in MODEL_NATIVE_TRAINING_SPECIALISTS}
    ctx_cat_names = {name: [] for name in MODEL_NATIVE_TRAINING_SPECIALISTS}
    for index, field in enumerate(MODEL_NATIVE_CTX_CONT_FIELDS):
        owner = classify_entry_specialist_feature(f"ctx_cont.{field}")
        if owner not in ctx_cont_indices:
            raise RuntimeError(
                "MODEL_NATIVE_CONTEXT_CONT_SPECIALIST_OWNER_INVALID: "
                f"field={field} owner={owner}"
            )
        ctx_cont_indices[owner].append(index)
        ctx_cont_names[owner].append(field)
    for index, field in enumerate(MODEL_NATIVE_CTX_CAT_FIELDS):
        owner = classify_entry_specialist_feature(f"ctx_cat.{field}")
        if owner not in ctx_cat_indices:
            raise RuntimeError(
                "MODEL_NATIVE_CONTEXT_CAT_SPECIALIST_OWNER_INVALID: "
                f"field={field} owner={owner}"
            )
        ctx_cat_indices[owner].append(index)
        ctx_cat_names[owner].append(field)

    nominal_set = set(MODEL_NATIVE_NOMINAL_CTX_CONT_FIELDS)
    ctx_cont_numeric_indices = {
        name: [
            index
            for index in indices
            if MODEL_NATIVE_CTX_CONT_FIELDS[index] not in nominal_set
        ]
        for name, indices in ctx_cont_indices.items()
    }
    ctx_cont_nominal_indices = {
        name: [
            index
            for index in indices
            if MODEL_NATIVE_CTX_CONT_FIELDS[index] in nominal_set
        ]
        for name, indices in ctx_cont_indices.items()
    }
    routing_payload = {
        "ctx_cont_indices": ctx_cont_indices,
        "ctx_cat_indices": ctx_cat_indices,
        "ctx_cont_names": ctx_cont_names,
        "ctx_cat_names": ctx_cat_names,
        "ctx_cont_numeric_indices": ctx_cont_numeric_indices,
        "ctx_cont_nominal_indices": ctx_cont_nominal_indices,
    }
    return {
        "schema_version": MODEL_NATIVE_CONTEXT_SPECIALIST_ROUTING_SCHEMA_VERSION,
        "ctx_cont_dim": MODEL_NATIVE_CTX_CONT_DIM,
        "ctx_cat_dim": MODEL_NATIVE_CTX_CAT_DIM,
        "ctx_cont_fields_sha256": MODEL_NATIVE_CTX_CONT_FIELDS_SHA256,
        "ctx_cat_fields_sha256": MODEL_NATIVE_CTX_CAT_FIELDS_SHA256,
        **routing_payload,
        "routing_sha256": _canonical_sha256(routing_payload),
        "family_context_injection": "pre_cross_specialist_token",
        "global_context_source": "family_context_tokens",
        "independent_raw_global_context_projection": False,
        "all_context_fields_have_exactly_one_owner": True,
        "nominal_ctx_cont_fields": list(MODEL_NATIVE_NOMINAL_CTX_CONT_FIELDS),
        "nominal_ctx_cont_cardinality": (
            MODEL_NATIVE_NOMINAL_CTX_CONT_CARDINALITY
        ),
        "nominal_ctx_cont_representation": "none",
        "nominal_ctx_cont_hard_integer_domain_check": True,
        "nominal_ctx_cont_excluded_from_numeric_projection": True,
        "ctx_cat_domains": {
            name: list(domain)
            for name, domain in MODEL_NATIVE_CTX_CAT_DOMAINS.items()
        },
        "ctx_cat_embedding_scope": "separate_table_per_field",
        "numeric_ctx_cont_pre_projection_normalization": (
            "frozen_train_per_field_robust_only"
        ),
        "family_ctx_cont_layer_norm": False,
        "forward_identity_guards": [
            "seq_last_equals_snap_bit_identical",
            "snap_alias_equals_ctx_cont_bit_identical",
        ],
    }


MODEL_NATIVE_CONTEXT_SPECIALIST_ROUTING_CONTRACT = (
    model_native_context_specialist_routing_contract()
)


def model_native_context_temporal_alias_policy(
    ordered_signal_names: Iterable[str],
) -> dict[str, object]:
    """Derive the exact temporal/context overlap owned by one signal artifact."""

    signal_fields = tuple(str(field) for field in ordered_signal_names)
    if len(signal_fields) != len(set(signal_fields)):
        raise RuntimeError("MODEL_NATIVE_CONTEXT_TEMPORAL_ALIAS_SIGNAL_DUPLICATE")
    ctx_index = {
        field: index for index, field in enumerate(MODEL_NATIVE_CTX_CONT_FIELDS)
    }
    aliases: list[dict[str, object]] = []
    for signal_index, signal_field in enumerate(signal_fields):
        if not signal_field.startswith("ctx_cont."):
            continue
        ctx_field = signal_field.removeprefix("ctx_cont.")
        if ctx_field not in ctx_index:
            continue
        owner = classify_entry_specialist_feature(f"ctx_cont.{ctx_field}")
        if owner not in MODEL_NATIVE_TRAINING_SPECIALISTS:
            raise RuntimeError(
                "MODEL_NATIVE_CONTEXT_TEMPORAL_ALIAS_OWNER_INVALID: "
                f"field={signal_field} owner={owner}"
            )
        aliases.append(
            {
                "signal_field": signal_field,
                "signal_index": signal_index,
                "ctx_cont_field": ctx_field,
                "ctx_cont_index": ctx_index[ctx_field],
                "specialist": owner,
            }
        )
    alias_fields = [str(alias["signal_field"]) for alias in aliases]
    return {
        "schema_version": (
            MODEL_NATIVE_CONTEXT_TEMPORAL_ALIAS_POLICY_SCHEMA_VERSION
        ),
        "derivation": (
            "ordered_signal_names_intersection_exact_ordered_ctx_cont_names"
        ),
        "alias_count": len(aliases),
        "signal_fields": alias_fields,
        "signal_fields_sha256": _canonical_sha256(alias_fields),
        "signal_indices": [int(alias["signal_index"]) for alias in aliases],
        "ctx_cont_indices": [int(alias["ctx_cont_index"]) for alias in aliases],
        "aliases": aliases,
        "aliases_sha256": _canonical_sha256(aliases),
        "signal_role": "temporal_sequence_only",
        "generic_snap_projection_excludes_aliases": True,
        "current_bar_context_source": "owner_family_context_token",
        # The executable owner is ``share_temporal_alias_stats_from_signal``
        # (entry_v10_input_normalization -> entry_model_native_input
        # _normalization_v1): the shared local signal population fits each
        # duplicated temporal field once and the ctx_cont surface receives a
        # bit-identical copy.  The declaration must name that direction.
        "statistics_owner": "signal",
        "signal_alias_statistics_policy": (
            "bit_identical_copy_from_signal_train_stats"
        ),
        "forward_identity_guard": (
            "snap_alias_equals_ctx_cont_bit_identical_before_transform"
        ),
    }


def require_model_native_context_specialist_routing(
    value: object,
    *,
    ordered_signal_names: Iterable[str],
    context: str,
) -> dict[str, object]:
    if not isinstance(value, Mapping) or not value:
        raise RuntimeError(f"[{context}_CONTEXT_SPECIALIST_ROUTING_MISSING]")
    observed = dict(value)
    expected = MODEL_NATIVE_CONTEXT_SPECIALIST_ROUTING_CONTRACT
    for key in (
        "schema_version",
        "ctx_cont_dim",
        "ctx_cat_dim",
        "ctx_cont_fields_sha256",
        "ctx_cat_fields_sha256",
        "ctx_cont_indices",
        "ctx_cat_indices",
        "ctx_cont_names",
        "ctx_cat_names",
        "ctx_cont_numeric_indices",
        "ctx_cont_nominal_indices",
        "routing_sha256",
        "family_context_injection",
        "global_context_source",
        "independent_raw_global_context_projection",
        "all_context_fields_have_exactly_one_owner",
        "nominal_ctx_cont_fields",
        "nominal_ctx_cont_cardinality",
        "nominal_ctx_cont_representation",
        "nominal_ctx_cont_hard_integer_domain_check",
        "nominal_ctx_cont_excluded_from_numeric_projection",
        "ctx_cat_domains",
        "ctx_cat_embedding_scope",
        "numeric_ctx_cont_pre_projection_normalization",
        "family_ctx_cont_layer_norm",
        "forward_identity_guards",
    ):
        if observed.get(key) != expected.get(key):
            raise RuntimeError(
                f"[{context}_CONTEXT_SPECIALIST_ROUTING_MISMATCH] field={key}"
            )
    alias_policy_raw = observed.get("temporal_alias_policy")
    if not isinstance(alias_policy_raw, Mapping):
        raise RuntimeError(f"[{context}_CONTEXT_TEMPORAL_ALIAS_POLICY_MISSING]")
    expected_alias_policy = model_native_context_temporal_alias_policy(
        ordered_signal_names
    )
    if dict(alias_policy_raw) != expected_alias_policy:
        raise RuntimeError(f"[{context}_CONTEXT_TEMPORAL_ALIAS_POLICY_INVALID]")
    normalized = json.loads(json.dumps(observed))
    # Immutable JSON events serialize with sorted keys, so a mapping keyed by
    # specialist cannot carry the canonical registry order through disk. The
    # equality checks above prove exact content identity against the
    # code-owned contract; re-key the specialist-owned index maps in exact
    # registry order so every consumer receives the one canonical ordering.
    for key in (
        "ctx_cont_indices",
        "ctx_cat_indices",
        "ctx_cont_nominal_indices",
    ):
        mapping = normalized.get(key)
        if isinstance(mapping, dict):
            normalized[key] = {
                str(name): mapping[str(name)]
                for name in MODEL_NATIVE_TRAINING_SPECIALISTS
            }
    return normalized


for _family, _features in MODEL_NATIVE_MANDATORY_FAMILY_FEATURES:
    _observed_specialist_counts: dict[str, int] = {}
    for _feature in _features:
        _specialist = classify_entry_specialist_feature(_feature)
        _observed_specialist_counts[_specialist] = (
            _observed_specialist_counts.get(_specialist, 0) + 1
        )
    _expected_specialist_counts = {
        str(name): int(count)
        for name, count in (
            MODEL_NATIVE_SMART_FAMILY_CONTRACT[_family].get(
                "expected_specialist_counts"
            )
            or {}
        ).items()
    }
    if _observed_specialist_counts != _expected_specialist_counts:
        raise RuntimeError(
            "MODEL_NATIVE_MANDATORY_FAMILY_SPECIALIST_ROUTING_MISMATCH: "
            f"family={_family} observed={_observed_specialist_counts} "
            f"expected={_expected_specialist_counts}"
        )


# One pre-scoped Entry execution view. Physical features and their frozen TRAIN
# normalization remain complete; these gathers run only after full validation.
COMPACT_ENTRY_EXECUTION_PROFILE_NAME = (
    "compact_mbp_smc_ema_atr_clock_macro_entry_v1"
)
_COMPACT_ENTRY_PROFILE_PROPOSAL_SHA256 = (
    "3721f91ef255bad08b450f15c862f12f90cf6734c269471479b782af9e1590b4"
)
_COMPACT_LOCAL_TREND_PARKED = frozenset((
    "_v1_kama30_change_5_atr",
    "_v1_tema20_change_3_atr",
    "chart.local_kama_efficiency_30",
))
_COMPACT_LOCAL_ATR_FIELDS = frozenset((
    "atr_z", "ctx_cont.atr_bps", "ctx_cont._v1h1_atr_bps",
    "ctx_cont._v1h4_atr_bps", "ctx_cont.d1_atr14_bps_canon_v2",
))
_COMPACT_MTF_TREND_PARKED = frozenset((
    "adx14", "di_spread_signed", "_v1_tema20_change_3_atr",
    "_v1_kama30_change_5_atr", "chart.local_kama_efficiency_30",
    "macd_line_atr_change_3", "macd_line_atr_change_5",
))
_COMPACT_MTF_CLOCK_FIELDS = frozenset((
    "spread_bps", "spread_bps_delta_1", "spread_extremes_sum_bps",
    "quote_range_asymmetry_bps", "session_change_flag",
))


def compile_compact_entry_execution_profile() -> dict[str, object]:
    """Compile the single approved view from source-owned ordered surfaces.

    Every index addresses the FULL physical tensor, never an already gathered
    view. No artifact, model, data or normalization fit is read here. The
    proposal digest is provenance for this fixed selection, not a runtime path.
    """
    signal = ordered_model_native_signal_fields((
        *MODEL_NATIVE_MANDATORY_SELECTED_FIELDS,
        *MODEL_NATIVE_AVAILABLE_CANDIDATE_FIELDS,
    ))
    ctx_cont = tuple(MODEL_NATIVE_CTX_CONT_FIELDS)
    ctx_cat = tuple(MODEL_NATIVE_CTX_CAT_FIELDS)
    mtf = tuple(MULTI_TF_PER_BAR_FEATURES_V4)
    full_mtf_routes = require_multi_tf_specialist_routing_v4(mtf)
    signal_owner = tuple(classify_entry_specialist_feature(n) for n in signal)

    def keep_local(name: str, owner: str) -> bool:
        if name.removeprefix("ctx_cont.") in _GC_OWNERS:
            return True
        if owner in (
            "structure_swing_encoder", "smc_liquidity_encoder",
            "session_regime_encoder",
        ):
            return True
        if owner == "trend_ema_encoder":
            return name not in _COMPACT_LOCAL_TREND_PARKED
        if owner == "vol_compression_encoder":
            return name in _COMPACT_LOCAL_ATR_FIELDS
        return owner == "momentum_flow_encoder" and name == "ret_1"

    signal_indices = tuple(i for i, (name, owner) in enumerate(
        zip(signal, signal_owner)
    ) if keep_local(name, owner))
    selected_signal = tuple(signal[i] for i in signal_indices)
    selected_signal_set = set(selected_signal)
    ctx_indices = tuple(i for i, name in enumerate(ctx_cont)
                        if "ctx_cont." + name in selected_signal_set)
    selected_ctx = tuple(ctx_cont[i] for i in ctx_indices)
    ctx_owners = tuple(classify_entry_specialist_feature("ctx_cont." + n)
                       for n in ctx_cont)
    local_routes = {
        family: tuple(i for i in signal_indices if signal_owner[i] == family)
        for family in MODEL_NATIVE_TRAINING_SPECIALISTS
    }
    local_routes = {family: indices for family, indices in local_routes.items()
                    if indices}
    ctx_routes = {
        family: tuple(i for i in ctx_indices if ctx_owners[i] == family)
        for family in local_routes
    }
    selected_mtf_routes = {}
    for family, indices in full_mtf_routes.items():
        if family in ("structure_swing_encoder", "smc_liquidity_encoder"):
            chosen = indices
        elif family == "trend_ema_encoder":
            chosen = tuple(i for i in indices
                           if mtf[i] not in _COMPACT_MTF_TREND_PARKED)
        elif family == "vol_compression_encoder":
            chosen = tuple(i for i in indices if mtf[i] in ("atr_bps_14", "atr_z"))
        elif family == "session_regime_encoder":
            chosen = tuple(i for i in indices if mtf[i] in _COMPACT_MTF_CLOCK_FIELDS)
        else:
            chosen = ()
        if chosen:
            selected_mtf_routes[family] = chosen
    selected_mtf_set = {i for indices in selected_mtf_routes.values() for i in indices}
    mtf_indices = tuple(i for i in range(len(mtf)) if i in selected_mtf_set)
    selected_mtf = tuple(mtf[i] for i in mtf_indices)
    # Current aliases already have one family context projection. Preserve
    # their complete temporal sequence while excluding a generic snap copy.
    alias_indices = set(model_native_context_temporal_alias_policy(signal)["signal_indices"])
    generic_snap_indices = tuple(i for i in signal_indices if i not in alias_indices)
    gc_ctx = tuple(n for n in ctx_cont if n in _GC_OWNERS)
    expected_local = tuple(f for f in MODEL_NATIVE_TRAINING_SPECIALISTS
                           if f != "chart_geometry_encoder")
    expected_mtf = (
        "structure_swing_encoder", "smc_liquidity_encoder", "trend_ema_encoder",
        "vol_compression_encoder", "session_regime_encoder",
    )
    if (
        (len(signal), len(ctx_cont), len(ctx_cat), len(mtf)) != (2728, 2542, 1, 256)
        or (len(signal_indices), len(ctx_indices), len(mtf_indices),
            len(generic_snap_indices)) != (2623, 2525, 140, 98)
        or tuple(local_routes) != expected_local
        or tuple(selected_mtf_routes) != expected_mtf
        or len(gc_ctx) != 2410 or set(gc_ctx) != set(_GC_OWNERS)
        or not set(gc_ctx).issubset(selected_ctx)
        or not {"ctx_cont." + n for n in gc_ctx}.issubset(selected_signal_set)
        or len(_D1_MACRO_CONTEXT_FIELDS) != 61
        or not set(_D1_MACRO_CONTEXT_FIELDS).issubset(selected_ctx)
        or not {"ctx_cont." + n for n in _D1_MACRO_CONTEXT_FIELDS}.issubset(selected_signal_set)
    ):
        raise RuntimeError("COMPACT_ENTRY_EXECUTION_PROFILE_SOURCE_DRIFT")
    payload = {
        "schema_version": "gx1_compact_entry_execution_profile_v1",
        "name": COMPACT_ENTRY_EXECUTION_PROFILE_NAME,
        "proposal_sha256": _COMPACT_ENTRY_PROFILE_PROPOSAL_SHA256,
        "gather_stage": (
            "after_complete_current_055_normalization_and_input_alias_domain_validation_before_projection"
        ),
        "physical_field_names": {
            "signal": signal, "ctx_cont": ctx_cont, "ctx_cat": ctx_cat, "mtf": mtf,
        },
        "active_field_names": {
            "signal": selected_signal, "ctx_cont": selected_ctx,
            "ctx_cat": ctx_cat, "mtf": selected_mtf,
        },
        "signal_indices": signal_indices,
        "ctx_cont_indices": ctx_indices,
        "generic_snap_signal_indices": generic_snap_indices,
        "local_specialists": tuple(local_routes),
        "mtf_specialists": tuple(selected_mtf_routes),
        "local_signal_indices_by_specialist": local_routes,
        "ctx_cont_indices_by_specialist": ctx_routes,
        "mtf_indices_by_specialist": selected_mtf_routes,
        "mtf_indices": mtf_indices,
        "gc_context_fields": gc_ctx,
        "macro_context_fields": tuple(_D1_MACRO_CONTEXT_FIELDS),
    }
    return {**payload, "contract_sha256": _canonical_sha256(payload)}


GC_MTF_ENTRY_EXECUTION_PROFILE_NAME = "compact_mbp_gc_mtf_support_entry_v1"


def compile_gc_mtf_entry_execution_profile(
    gc_mtf_history: Mapping[str, object], *, unobserved_units_profile=None,
) -> dict[str, object]:
    """Bind one additive GC view to the unchanged compact base and TRAIN stats."""
    from gx1.contracts.entry_gc_mtf_history_v1 import require_gc_mtf_history, gc_mtf_model_layout

    units_kwargs = ({} if unobserved_units_profile is None
                    else {"unobserved_units_profile": unobserved_units_profile})
    history = require_gc_mtf_history(gc_mtf_history, **units_kwargs)
    layout = gc_mtf_model_layout(history, **units_kwargs)
    base = compile_compact_entry_execution_profile()
    base_families = tuple(base["mtf_specialists"])
    gc_families = {
        family
        for tf in layout["timeframes"]
        for family, indices in layout["family_indices"][tf].items()
        if indices
    }
    families = tuple(
        family for family in MODEL_NATIVE_TRAINING_SPECIALISTS
        if family in base_families or family in gc_families
    )
    # This fixed package needs no synthetic empty family×TF token.
    if any(
        family not in base_families and not layout["family_indices"][tf][family]
        for tf in layout["timeframes"] for family in families
    ):
        raise RuntimeError("GC_MTF_ENTRY_EXECUTION_PROFILE_EMPTY_FAMILY_TF")
    payload = {
        key: value for key, value in base.items() if key != "contract_sha256"
    }
    payload.update({
        "schema_version": "gx1_compact_gc_mtf_entry_execution_profile_v1",
        "name": GC_MTF_ENTRY_EXECUTION_PROFILE_NAME,
        "base_entry_execution_profile": {
            "name": base["name"], "contract_sha256": base["contract_sha256"],
        },
        "base_mtf_specialists": base_families,
        "mtf_specialists": families,
        "gc_mtf_history": {
            "layout_sha256": layout["contract_sha256"],
            "normalization_sha256": history["normalization"]["contract_sha256"],
        },
        "gc_mtf_field_names": layout["field_names"],
        "gc_mtf_family_indices": layout["family_indices"],
        "gc_mtf_widths": layout["widths"],
        "gc_mtf_window_rows": layout["window_rows"],
    })
    return {**payload, "contract_sha256": _canonical_sha256(payload)}


GC_MTF_GEOMETRY_ENTRY_EXECUTION_PROFILE_NAME = "compact_mbp_gc_mtf_geometry_entry_research_v1"


def compile_gc_mtf_geometry_entry_execution_profile(
    gc_mtf_history: Mapping[str, object], *, unobserved_units_profile=None,
) -> dict[str, object]:
    """Restore the omitted chart family to the compact GC research view.

    The physical input, normalization, prior compact features and GC history are
    unchanged. This is an opt-in research view, not a new training authority or
    proof that chart fields add predictive value.
    """
    base = compile_gc_mtf_entry_execution_profile(gc_mtf_history,
        **({} if unobserved_units_profile is None else {"unobserved_units_profile": unobserved_units_profile}))
    fields = base["physical_field_names"]
    signal, ctx, mtf = (fields[key] for key in ("signal", "ctx_cont", "mtf"))
    family = "chart_geometry_encoder"
    signal_extra = tuple(i for i, name in enumerate(signal) if classify_entry_specialist_feature(name) == family)
    ctx_extra = tuple(i for i, name in enumerate(ctx) if classify_entry_specialist_feature("ctx_cont." + name) == family)
    mtf_extra = tuple(require_multi_tf_specialist_routing_v4(mtf)[family])
    if ((len(signal_extra), len(ctx_extra), len(mtf_extra)) != (34, 1, 41)
        or set(signal_extra) & set(base["signal_indices"])
        or set(ctx_extra) & set(base["ctx_cont_indices"])
        or set(mtf_extra) & set(base["mtf_indices"])):
        raise RuntimeError("GC_MTF_GEOMETRY_ENTRY_PROFILE_SOURCE_DRIFT")
    signal_set = set(base["signal_indices"]) | set(signal_extra)
    ctx_set = set(base["ctx_cont_indices"]) | set(ctx_extra)
    mtf_set = set(base["mtf_indices"]) | set(mtf_extra)
    signal_indices = tuple(i for i in range(len(signal)) if i in signal_set)
    ctx_indices = tuple(i for i in range(len(ctx)) if i in ctx_set)
    mtf_indices = tuple(i for i in range(len(mtf)) if i in mtf_set)
    local = tuple(MODEL_NATIVE_TRAINING_SPECIALISTS)
    mtf_families = tuple(f for f in MODEL_NATIVE_TRAINING_SPECIALISTS
                         if f in set(base["mtf_specialists"]) | {family})
    base_mtf = tuple(f for f in MODEL_NATIVE_TRAINING_SPECIALISTS
                     if f in set(base["base_mtf_specialists"]) | {family})
    local_routes = {f: tuple(i for i in signal_indices if classify_entry_specialist_feature(signal[i]) == f) for f in local}
    ctx_routes = {f: tuple(i for i in ctx_indices if classify_entry_specialist_feature("ctx_cont." + ctx[i]) == f) for f in local}
    full_mtf = require_multi_tf_specialist_routing_v4(mtf)
    mtf_routes = {f: tuple(i for i in full_mtf[f] if i in mtf_set) for f in base_mtf}
    aliases = set(model_native_context_temporal_alias_policy(signal)["signal_indices"])
    if (mtf_families != local or any(not local_routes[f] for f in local)
        or any(not mtf_routes[f] for f in base_mtf)
        or any(local_routes[f] != base["local_signal_indices_by_specialist"][f] for f in base["local_specialists"])
        or any(ctx_routes[f] != base["ctx_cont_indices_by_specialist"][f] for f in base["local_specialists"])
        or any(mtf_routes[f] != base["mtf_indices_by_specialist"][f] for f in base["base_mtf_specialists"])):
        raise RuntimeError("GC_MTF_GEOMETRY_ENTRY_PROFILE_PARTITION_DRIFT")
    payload = {key: value for key, value in base.items() if key != "contract_sha256"}
    payload.update({"schema_version": "gx1_compact_gc_mtf_geometry_entry_research_profile_v1",
        "name": GC_MTF_GEOMETRY_ENTRY_EXECUTION_PROFILE_NAME,
        "research_parent_entry_execution_profile": {"name": base["name"], "contract_sha256": base["contract_sha256"]},
        "active_field_names": {"signal": tuple(signal[i] for i in signal_indices),
            "ctx_cont": tuple(ctx[i] for i in ctx_indices), "ctx_cat": fields["ctx_cat"],
            "mtf": tuple(mtf[i] for i in mtf_indices)},
        "signal_indices": signal_indices, "ctx_cont_indices": ctx_indices, "mtf_indices": mtf_indices,
        "generic_snap_signal_indices": tuple(i for i in signal_indices if i not in aliases),
        "local_specialists": local, "mtf_specialists": mtf_families, "base_mtf_specialists": base_mtf,
        "local_signal_indices_by_specialist": local_routes, "ctx_cont_indices_by_specialist": ctx_routes,
        "mtf_indices_by_specialist": mtf_routes})
    return {**payload, "contract_sha256": _canonical_sha256(payload)}



FULL_GC_MTF_ENTRY_EXECUTION_PROFILE_NAME = "full_xau_gc_mtf_entry_research_v1"


def compile_full_gc_mtf_entry_execution_profile(
    gc_mtf_history: Mapping[str, object], *, unobserved_units_profile=None,
) -> dict[str, object]:
    """Use every declared XAU field and GC history coordinate, without parking.

    This is a distinct research input function, not a change to old compact
    profiles. Full physical TRAIN normalization, original masks, unique family
    ownership and existing temporal-alias handling remain the same owners.
    GC coordinates follow the caller's explicitly bound raw/relative history;
    no coordinate conversion or normalization fit is performed here.
    """
    base = compile_gc_mtf_entry_execution_profile(gc_mtf_history,
        **({} if unobserved_units_profile is None else {"unobserved_units_profile": unobserved_units_profile}))
    fields = base["physical_field_names"]
    signal, ctx, mtf = (fields[key] for key in ("signal", "ctx_cont", "mtf"))
    families = tuple(MODEL_NATIVE_TRAINING_SPECIALISTS)
    local_routes = {family: tuple(i for i, name in enumerate(signal)
        if classify_entry_specialist_feature(name) == family) for family in families}
    ctx_routes = {family: tuple(i for i, name in enumerate(ctx)
        if classify_entry_specialist_feature("ctx_cont." + name) == family) for family in families}
    mtf_routes = require_multi_tf_specialist_routing_v4(mtf)
    for width, routes in ((len(signal), local_routes), (len(ctx), ctx_routes), (len(mtf), mtf_routes)):
        if tuple(routes) != families or sorted(i for indices in routes.values() for i in indices) != list(range(width)):
            raise RuntimeError("FULL_GC_MTF_PROFILE_FAMILY_PARTITION")
    if any(not local_routes[family] or not mtf_routes[family] for family in families):
        raise RuntimeError("FULL_GC_MTF_PROFILE_EMPTY_XAU_FAMILY")
    for tf, width in base["gc_mtf_widths"].items():
        routes = base["gc_mtf_family_indices"][tf]
        if set(routes) != set(families) or sorted(i for indices in routes.values() for i in indices) != list(range(width)):
            raise RuntimeError("FULL_GC_MTF_PROFILE_GC_PARTITION:" + tf)
    aliases = set(model_native_context_temporal_alias_policy(signal)["signal_indices"])
    payload = {
        "schema_version": "gx1_full_gc_mtf_entry_research_profile_v1",
        "name": FULL_GC_MTF_ENTRY_EXECUTION_PROFILE_NAME,
        "gather_stage": base["gather_stage"],
        "physical_field_names": fields, "active_field_names": dict(fields),
        "physical_widths": {key: len(names) for key, names in fields.items()},
        "timeframes": tuple(gc_mtf_history["layout"]["timeframes"]),
        "signal_indices": tuple(range(len(signal))),
        "ctx_cont_indices": tuple(range(len(ctx))),
        "mtf_indices": tuple(range(len(mtf))),
        "generic_snap_signal_indices": tuple(i for i in range(len(signal)) if i not in aliases),
        "local_specialists": families, "mtf_specialists": families, "base_mtf_specialists": families,
        "local_signal_indices_by_specialist": local_routes,
        "ctx_cont_indices_by_specialist": ctx_routes, "mtf_indices_by_specialist": mtf_routes,
        "gc_context_fields": base["gc_context_fields"], "macro_context_fields": base["macro_context_fields"],
        **{key: base[key] for key in ("gc_mtf_history", "gc_mtf_field_names", "gc_mtf_family_indices",
            "gc_mtf_widths", "gc_mtf_window_rows")},
    }
    return {**payload, "contract_sha256": _canonical_sha256(payload)}


FULL_TA_ENTRY_EXECUTION_PROFILE_NAME = "full_xau_ta_mtf_entry_research_v1"
FULL_TA_ENTRY_FEATURE_KEYS = frozenset((
    "seq_x", "snap_x", "ctx_cat", "ctx_cont",
    "seq_m5", "seq_m15", "seq_h1", "seq_h4", "seq_d1",
))


def compile_full_ta_entry_execution_profile() -> dict[str, object]:
    """Project the existing physical library to every canonical non-GC field.

    GC ownership, including observation masks, is decided by the existing
    registry. Source tensors/statistics remain immutable; the TA model receives
    the projected ordered surfaces before normalization or device transfer.
    """
    source = compile_compact_entry_execution_profile()["physical_field_names"]
    source_signal, source_ctx = source["signal"], source["ctx_cont"]
    signal_take = tuple(i for i, name in enumerate(source_signal)
                        if name.removeprefix("ctx_cont.") not in _GC_OWNERS)
    ctx_take = tuple(i for i, name in enumerate(source_ctx) if name not in _GC_OWNERS)
    fields = {
        "signal": tuple(source_signal[i] for i in signal_take),
        "ctx_cont": tuple(source_ctx[i] for i in ctx_take),
        "ctx_cat": tuple(source["ctx_cat"]), "mtf": tuple(source["mtf"]),
    }
    if (len(source_signal) - len(signal_take) != len(_GC_OWNERS)
            or len(source_ctx) - len(ctx_take) != len(_GC_OWNERS)
            or not set(_D1_MACRO_CONTEXT_FIELDS).issubset(fields["ctx_cont"])):
        raise RuntimeError("FULL_TA_CANONICAL_GC_EXCLUSION")
    families = tuple(MODEL_NATIVE_TRAINING_SPECIALISTS)
    local = {family: tuple(i for i, name in enumerate(fields["signal"])
                          if classify_entry_specialist_feature(name) == family)
             for family in families}
    context = {family: tuple(i for i, name in enumerate(fields["ctx_cont"])
                             if classify_entry_specialist_feature("ctx_cont." + name) == family)
               for family in families}
    mtf = require_multi_tf_specialist_routing_v4(fields["mtf"])
    for width, routes in ((len(fields["signal"]), local),
                          (len(fields["ctx_cont"]), context),
                          (len(fields["mtf"]), mtf)):
        if sorted(i for indices in routes.values() for i in indices) != list(range(width)):
            raise RuntimeError("FULL_TA_FAMILY_PARTITION")
    if any(not local[f] or not mtf[f] for f in families):
        raise RuntimeError("FULL_TA_EMPTY_FAMILY")
    old_aliases = model_native_context_temporal_alias_policy(source_signal)
    signal_map = {old: new for new, old in enumerate(signal_take)}
    ctx_map = {old: new for new, old in enumerate(ctx_take)}
    alias_pairs = tuple((signal_map[a], ctx_map[b]) for a, b in zip(
        old_aliases["signal_indices"], old_aliases["ctx_cont_indices"])
        if a in signal_map and b in ctx_map)
    if len(alias_pairs) != len(ctx_take):
        raise RuntimeError("FULL_TA_CONTEXT_ALIAS_COVERAGE")
    alias_signal = tuple(a for a, _ in alias_pairs)
    payload = {
        "schema_version": "gx1_full_ta_mtf_entry_research_profile_v2",
        "gc_exclusion_catalog": _gc_field_catalog_contract(),
        "name": FULL_TA_ENTRY_EXECUTION_PROFILE_NAME,
        "gather_stage": "canonical_non_gc_columns_before_normalization_and_device_transfer",
        "source_field_names": source,
        "source_signal_indices": signal_take, "source_ctx_cont_indices": ctx_take,
        "physical_field_names": fields, "active_field_names": dict(fields),
        "physical_widths": {key: len(names) for key, names in fields.items()},
        "timeframes": ("M5", "M15", "H1", "H4", "D1"),
        "feature_keys": tuple(sorted(FULL_TA_ENTRY_FEATURE_KEYS)),
        "signal_indices": tuple(range(len(fields["signal"]))),
        "ctx_cont_indices": tuple(range(len(fields["ctx_cont"]))),
        "mtf_indices": tuple(range(len(fields["mtf"]))),
        "generic_snap_signal_indices": tuple(i for i in range(len(fields["signal"]))
                                             if i not in set(alias_signal)),
        "temporal_alias_signal_indices": alias_signal,
        "temporal_alias_ctx_cont_indices": tuple(b for _, b in alias_pairs),
        "local_specialists": families, "mtf_specialists": families,
        "base_mtf_specialists": families,
        "local_signal_indices_by_specialist": local,
        "ctx_cont_indices_by_specialist": context, "mtf_indices_by_specialist": mtf,
        "gc_context_fields": (), "macro_context_fields": tuple(_D1_MACRO_CONTEXT_FIELDS),
    }
    return {**payload, "contract_sha256": _canonical_sha256(payload)}


TECHNICAL_ONLY_ENTRY_EXECUTION_PROFILE_NAME = "entry_only_native_xau_technical_mtf_v1"
NATIVE_XAU_D1_TECHNICAL_FIELDS = (
    "XAU_USD_logret_1D", "XAU_USD_logret_5D", "XAU_USD_logret_20D", "XAU_USD_rv_20D",
)


def compile_technical_only_entry_execution_profile() -> dict[str, object]:
    """All genuine XAU technical fields; external context is explicitly deferred.

    The four own-XAU daily fields retain their names, but their value authority
    is native M5 aggregated by the canonical closed-D1 owner, never the panel.
    """
    base = compile_full_ta_entry_execution_profile()
    own = set(NATIVE_XAU_D1_TECHNICAL_FIELDS)
    deferred = set(_D1_MACRO_CONTEXT_FIELDS) - own
    if len(deferred) != 57 or not own.issubset(_D1_MACRO_CONTEXT_FIELDS):
        raise RuntimeError("TECHNICAL_ONLY_CONTEXT_CATALOG")
    source = base["source_field_names"]
    signal_take = tuple(i for i in base["source_signal_indices"]
                        if source["signal"][i].removeprefix("ctx_cont.") not in deferred)
    ctx_take = tuple(i for i in base["source_ctx_cont_indices"]
                     if source["ctx_cont"][i] not in deferred)
    fields = {"signal": tuple(source["signal"][i] for i in signal_take),
              "ctx_cont": tuple(source["ctx_cont"][i] for i in ctx_take),
              "ctx_cat": tuple(source["ctx_cat"]), "mtf": tuple(source["mtf"])}
    if {k: len(v) for k, v in fields.items()} != {"signal": 261, "ctx_cont": 75, "ctx_cat": 1, "mtf": 256}:
        raise RuntimeError("TECHNICAL_ONLY_WIDTHS")
    families = tuple(base["local_specialists"])
    local = {f: tuple(i for i, n in enumerate(fields["signal"])
                     if classify_entry_specialist_feature(n) == f) for f in families}
    context = {f: tuple(i for i, n in enumerate(fields["ctx_cont"])
                       if classify_entry_specialist_feature("ctx_cont." + n) == f) for f in families}
    mtf = base["mtf_indices_by_specialist"]
    for names, routes in ((fields["signal"], local), (fields["ctx_cont"], context), (fields["mtf"], mtf)):
        if sorted(i for indices in routes.values() for i in indices) != list(range(len(names))):
            raise RuntimeError("TECHNICAL_ONLY_PARTITION")
    if len(families) != 8 or any(not local[f] or not mtf[f] for f in families):
        raise RuntimeError("TECHNICAL_ONLY_ALL_EIGHT_FAMILIES")
    signal_map = {n: i for i, n in enumerate(fields["signal"])}
    aliases = tuple(sorted((signal_map["ctx_cont." + n], i) for i, n in enumerate(fields["ctx_cont"])))
    alias_signal = tuple(a for a, _ in aliases)
    payload = {**{k: v for k, v in base.items() if k != "contract_sha256"},
        "schema_version": "gx1_native_xau_technical_only_entry_research_profile_v1",
        "name": TECHNICAL_ONLY_ENTRY_EXECUTION_PROFILE_NAME,
        "source_signal_indices": signal_take, "source_ctx_cont_indices": ctx_take,
        "physical_field_names": fields, "active_field_names": dict(fields),
        "physical_widths": {k: len(v) for k, v in fields.items()},
        "signal_indices": tuple(range(len(fields["signal"]))),
        "ctx_cont_indices": tuple(range(len(fields["ctx_cont"]))),
        "generic_snap_signal_indices": tuple(i for i in range(len(fields["signal"])) if i not in set(alias_signal)),
        "temporal_alias_signal_indices": alias_signal,
        "temporal_alias_ctx_cont_indices": tuple(b for _, b in aliases),
        "local_signal_indices_by_specialist": local,
        "ctx_cont_indices_by_specialist": context,
        "macro_context_fields": (), "native_xau_d1_context_fields": NATIVE_XAU_D1_TECHNICAL_FIELDS,
        "deferred_external_context_fields": tuple(n for n in _D1_MACRO_CONTEXT_FIELDS if n in deferred),
        "own_d1_value_authority": "native_M5_to_canonical_closed_D1_log_returns_and_sample_std_v1",
        "external_macro_inputs_consumed": False,
    }
    return {**payload, "contract_sha256": _canonical_sha256(payload)}


def require_compact_entry_execution_profile_reference(
    value: object, *, context: str = "ENTRY_EXECUTION_PROFILE",
    gc_mtf_history: Mapping[str, object] | None = None,
    unobserved_units_profile=None,
) -> dict[str, str] | None:
    """Accept full, unchanged compact, or the fully bound additive GC candidate."""
    if value is None:
        if gc_mtf_history is not None or unobserved_units_profile is not None:
            raise RuntimeError(f"{context}_GC_MTF_EXECUTION_PROFILE_REQUIRED")
        return None
    if not isinstance(context, str) or not context.strip():
        raise RuntimeError("COMPACT_ENTRY_EXECUTION_PROFILE_CONTEXT_INVALID")
    if not isinstance(value, Mapping) or set(value) != {"name", "contract_sha256"}:
        raise RuntimeError(f"{context}_COMPACT_ENTRY_EXECUTION_PROFILE_REFERENCE_INVALID")
    units_kwargs = ({} if unobserved_units_profile is None
                    else {"unobserved_units_profile": unobserved_units_profile})
    if value["name"] == TECHNICAL_ONLY_ENTRY_EXECUTION_PROFILE_NAME:
        if gc_mtf_history is not None or unobserved_units_profile is not None:
            raise RuntimeError(f"{context}_TECHNICAL_ONLY_GC_HISTORY_FORBIDDEN")
        compiled = compile_technical_only_entry_execution_profile()
    elif value["name"] == FULL_TA_ENTRY_EXECUTION_PROFILE_NAME:
        if gc_mtf_history is not None or unobserved_units_profile is not None:
            raise RuntimeError(f"{context}_TA_GC_HISTORY_FORBIDDEN")
        compiled = compile_full_ta_entry_execution_profile()
    elif value['name'] == NATIVE_M5_FULL_GC_ENTRY_EXECUTION_PROFILE_NAME:
        if unobserved_units_profile is not None:
            raise RuntimeError(context + '_NATIVE_GC_LEGACY_UNITS_FORBIDDEN')
        compiled = compile_native_m5_full_gc_entry_execution_profile(gc_mtf_history)
    elif value["name"] == FULL_GC_MTF_ENTRY_EXECUTION_PROFILE_NAME:
        compiled = compile_full_gc_mtf_entry_execution_profile(gc_mtf_history, **units_kwargs)
    elif value["name"] == GC_MTF_GEOMETRY_ENTRY_EXECUTION_PROFILE_NAME:
        compiled = compile_gc_mtf_geometry_entry_execution_profile(gc_mtf_history, **units_kwargs)
    elif value["name"] == GC_MTF_ENTRY_EXECUTION_PROFILE_NAME:
        compiled = compile_gc_mtf_entry_execution_profile(gc_mtf_history, **units_kwargs)
    else:
        if gc_mtf_history is not None or unobserved_units_profile is not None:
            raise RuntimeError(f"{context}_GC_MTF_EXECUTION_PROFILE_REQUIRED")
        compiled = compile_compact_entry_execution_profile()
    expected = {"name": compiled["name"], "contract_sha256": compiled["contract_sha256"]}
    if any(type(value[key]) is not str or value[key] != expected[key] for key in expected):
        raise RuntimeError(f"{context}_COMPACT_ENTRY_EXECUTION_PROFILE_REFERENCE_MISMATCH")
    return expected


NATIVE_M5_FULL_GC_ENTRY_EXECUTION_PROFILE_NAME = 'native_m5_full_xau_gc_mtf_bar_direction_v1'
NATIVE_M5_FULL_GC_FEATURE_KEYS = FULL_TA_ENTRY_FEATURE_KEYS | frozenset(
    'gc_seq_' + tf for tf in ('m5','m15','h1','h4','d1'))


def compile_native_m5_full_gc_entry_execution_profile(gc_mtf_history):
    """Append every fresh native GC value/mask to the canonical TA surfaces."""
    from gx1.contracts.entry_gc_mtf_history_v1 import require_gc_mtf_history, NATIVE_M5_LAYOUT_SCHEMA
    from gx1.features.gc_native_m5_features_v1 import native_m5_field_catalog
    history = require_gc_mtf_history(gc_mtf_history)
    if history['layout']['schema_version'] != NATIVE_M5_LAYOUT_SCHEMA:
        raise RuntimeError('NATIVE_M5_FULL_GC_LEGACY_HISTORY_FORBIDDEN')
    catalog, ta = native_m5_field_catalog(), compile_full_ta_entry_execution_profile()
    base_fields = [item for item in catalog['fields']
                   if item['availability_field'] == item['name'] + '_observed']
    gc_names = tuple(name for item in base_fields for name in (item['name'],item['availability_field']))
    gc_owners = {name:item['owner'] for item in base_fields
                 for name in (item['name'],item['availability_field'])}
    fields = dict(ta['physical_field_names'])
    fields['signal'] = tuple(fields['signal']) + tuple('ctx_cont.'+name for name in gc_names)
    fields['ctx_cont'] = tuple(fields['ctx_cont']) + gc_names
    families = tuple(MODEL_NATIVE_TRAINING_SPECIALISTS)
    def owner(name):
        plain = name.removeprefix('ctx_cont.')
        return gc_owners[plain] if plain in gc_owners else classify_entry_specialist_feature(name)
    local = {family:tuple(i for i,name in enumerate(fields['signal']) if owner(name)==family) for family in families}
    context = {family:tuple(i for i,name in enumerate(fields['ctx_cont']) if owner('ctx_cont.'+name)==family) for family in families}
    lookup = {name:i for i,name in enumerate(fields['ctx_cont'])}
    aliases = [(i,lookup[name[9:]]) for i,name in enumerate(fields['signal']) if name.startswith('ctx_cont.')]
    payload = {'schema_version':'gx1_native_m5_full_gc_bar_direction_profile_v1',
        'name':NATIVE_M5_FULL_GC_ENTRY_EXECUTION_PROFILE_NAME,
        'source_clock_contract':'native_m5_and_closed_higher_no_m1_v1',
        'native_field_catalog_sha256':catalog['contract_sha256'],
        'gather_stage':'native_TA_then_native_GC_on_identical_closed_source_axes',
        'physical_field_names':fields,'active_field_names':dict(fields),
        'physical_widths':{key:len(names) for key,names in fields.items()},
        'timeframes':tuple(history['layout']['timeframes']),
        'feature_keys':tuple(sorted(NATIVE_M5_FULL_GC_FEATURE_KEYS)),
        'signal_indices':tuple(range(len(fields['signal']))),
        'ctx_cont_indices':tuple(range(len(fields['ctx_cont']))),
        'mtf_indices':tuple(range(len(fields['mtf']))),
        'generic_snap_signal_indices':tuple(i for i in range(len(fields['signal'])) if i not in {a for a,b in aliases}),
        'temporal_alias_signal_indices':tuple(a for a,b in aliases),
        'temporal_alias_ctx_cont_indices':tuple(b for a,b in aliases),
        'local_specialists':families,'mtf_specialists':families,'base_mtf_specialists':families,
        'local_signal_indices_by_specialist':local,'ctx_cont_indices_by_specialist':context,
        'mtf_indices_by_specialist':ta['mtf_indices_by_specialist'],
        'gc_context_fields':gc_names,'macro_context_fields':ta['macro_context_fields'],
        'gc_mtf_history':{'layout_sha256':history['layout']['contract_sha256'],
                          'normalization_sha256':history['normalization']['contract_sha256']},
        'gc_mtf_field_names':history['layout']['field_names'],
        'gc_mtf_family_indices':history['layout']['family_indices'],
        'gc_mtf_widths':history['layout']['widths'],'gc_mtf_window_rows':history['layout']['window_rows']}
    return {**payload,'contract_sha256':_canonical_sha256(payload)}


def native_m5_gc_comparison_projection(*, ta_profile_sha256: str) -> dict[str, object]:
    """Bind an isolated GC column contrast to the actual technical snapshot.

    This is metadata, deliberately not an executable profile. No historical
    full-GC tensor can supply the technical prefix, including the four D1 values.
    """
    import numpy as np
    from gx1.contracts import gc_source_disposition_v1 as timing
    from gx1.contracts import market_state_native_m5_feature_inputs_v1 as native
    from gx1.contracts.entry_gc_mtf_history_v1 import native_gc_mtf_history_layout
    from gx1.features.gc_native_m5_features_v1 import native_m5_field_catalog

    ta = compile_technical_only_entry_execution_profile()
    if type(ta_profile_sha256) is not str or ta_profile_sha256 != ta["contract_sha256"]:
        raise ValueError("GC_COMPARISON_TECHNICAL_PROFILE")
    d1 = native.native_xau_d1_technical_contract()
    fields = ta["physical_field_names"]
    families = tuple(ta["local_specialists"])
    if (
        families != MODEL_NATIVE_TRAINING_SPECIALISTS
        or len(families) != 8
        or ta["external_macro_inputs_consumed"] is not False
        or ta["macro_context_fields"]
        or ta["active_field_names"] != fields
        or tuple(d1["fields"]) != ta["native_xau_d1_context_fields"]
        or d1["external_source_dependencies"]
        or any(n not in fields["ctx_cont"] or "ctx_cont." + n not in fields["signal"] for n in d1["fields"])
    ):
        raise ValueError("GC_COMPARISON_NATIVE_D1_AND_FAMILIES")

    catalog = native_m5_field_catalog()
    layout = native_gc_mtf_history_layout()
    for contract in (ta, catalog, layout):
        if (
            _canonical_sha256({k: v for k, v in contract.items() if k != "contract_sha256"})
            != contract["contract_sha256"]
        ):
            raise ValueError("GC_COMPARISON_IDENTITY")
    if (
        layout["native_field_catalog_sha256"] != catalog["contract_sha256"]
        or tuple(layout["timeframes"]) != tuple(native.TIMEFRAMES)
        or tuple(layout["families"]) != families
        or layout["source_clock_contract"] != native.CLOCK_CONTRACT
    ):
        raise ValueError("GC_COMPARISON_LAYOUT")

    # Exactly the existing local value/mask pairs. Trailing support belongs
    # only to its native history and uses the existing observed BBO gate.
    pairs = [
        (v["name"], v["availability_field"], v["owner"])
        for v in catalog["fields"]
        if v["availability_field"] == v["name"] + "_observed"
    ]
    local = tuple(name for value, mask, _ in pairs for name in (value, mask))
    projected = {
        **fields,
        "ctx_cont": fields["ctx_cont"] + local,
        "signal": fields["signal"] + tuple("ctx_cont." + n for n in local),
    }
    excluded = set(ta["deferred_external_context_fields"])
    if (
        len(pairs) != catalog["base_value_fields"]
        or any(len(set(names)) != len(names) for names in projected.values())
        or any(n.removeprefix("ctx_cont.") in excluded for names in projected.values() for n in names)
        or any(owner not in families for _, _, owner in pairs)
    ):
        raise ValueError("GC_COMPARISON_COLUMN_OVERLAP")
    lookup = {n: i for i, n in enumerate(projected["signal"])}
    aliases = tuple((lookup["ctx_cont." + n], j) for j, n in enumerate(projected["ctx_cont"]))
    old = tuple(zip(ta["temporal_alias_signal_indices"], ta["temporal_alias_ctx_cont_indices"], strict=True))
    if set(aliases[: len(old)]) != set(old) or len(old) != len(fields["ctx_cont"]):
        raise ValueError("GC_COMPARISON_ALIASES")
    shared = 0
    for tf in layout["timeframes"]:
        names = layout["field_names"][tf]
        slots = layout["family_indices"][tf]
        sources = [v for v in catalog["fields"] if v["timeframe"] == tf]
        structural = {v["name"]: v["owner"] for v in sources if v["structural_mask_value"]}
        for item, (value, mask) in zip(sources, layout["value_mask_pairs"][tf], strict=True):
            # Trailing-support fields use a structural mask owned by another
            # family. Preserve that single owner instead of inventing a duplicate.
            mask_owner = item["owner"]
            if item["availability_field"] != item["name"] + "_observed":
                mask_owner = structural.get(item["availability_field"])
                shared += 1
            if (
                names[value] != item["name"]
                or names[mask] != item["availability_field"]
                or names[mask] not in layout["binary_fields"][tf]
                or value not in slots[item["owner"]]
                or mask_owner not in slots
                or mask not in slots[mask_owner]
            ):
                raise ValueError("GC_COMPARISON_HISTORY_MASK_OWNER")
    if shared != catalog["additional_native_support_values"]:
        raise ValueError("GC_COMPARISON_SHARED_SUPPORT")

    projection = {
        "technical": ta_profile_sha256,
        "d1": d1["contract_sha256"],
        "local_append": pairs,
        "aliases": aliases,
        "history": layout["contract_sha256"],
    }
    start = np.datetime64(timing.STUDY_START_NS, "ns").astype("datetime64[M]")
    end = np.datetime64(timing.WINDOW_END_NS, "ns").astype("datetime64[M]")
    return {
        "ta_profile_sha256": ta_profile_sha256,
        "projection_sha256": _canonical_sha256(projection),
        "native_field_catalog_sha256": catalog["contract_sha256"],
        "gc_layout_sha256": layout["contract_sha256"],
        "technical_widths": ta["physical_widths"],
        "projected_widths": {k: len(v) for k, v in projected.items()},
        "gc_history_widths": layout["widths"],
        "local_gc_value_mask_pairs": len(pairs),
        "shared_support_masks": shared,
        "native_d1_fields": d1["fields"],
        "d1_contract_sha256": d1["contract_sha256"],
        "external_macro_added": 0,
        "months_required": len(np.arange(start, end)),
        "eligible": False,
        "gc_inputs_consumed": False,
        "blockers": ["metadata_only_no_paired_gc_consumption_or_matched_fit"],
    }
