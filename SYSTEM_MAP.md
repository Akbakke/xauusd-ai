# Kart over koden

Hva som er i arbeidsmappen, og hva det gjør. Status står i [STATUS.md](STATUS.md). At en fil finnes, betyr ikke at den er
godkjent for kjøring. Kart over alt som er arkivert, finnes i samme fil i taggen `archive/full-codebase-before-cleanup-20261230`.

## Retningsmodellene med trær

- `gx1/gbdt/` – modellen på de 61 feltene: felt, fasit, delinger i tid, LightGBM og CatBoost, dom.
- `gx1/setups/close_model.py` – hvor slutter prisen, regnet fra neste stolpes åpning.
- `gx1/setups/three_gates.py` – tre små modeller med hver sin oppgave, og en fast regel som krever ja fra alle tre.
- `gx1/setups/leads.py`, `rate_model.py`, `rate_agreement.py` – leder dollar, renter og sølv gull?
- `gx1/setups/macro.py` – store bevegelser med og uten planlagte nyheter.
- `gx1/setups/rules.py`, `setup_scanner.py`, `market.py`, `swing.py`, `swing_scanner.py`, `swing_panel.py` – oppsett med faste regler.
- `gx1/models/native_m5_selective_direction_v1.py` og `_v2.py`, `gx1/scripts/build_selective_direction_v2.py`,
  `run_selective_direction_v1.py` – den selektive modellen (opp, ned eller usikker).

## Data, fasit og dommer

- `gx1/data/` – gullbåndet fra 2006 uten døde helgestolper, statsnoten, euro og nyhetskalenderen. Alt leses med SHA-256 og stopper ved
  1. juli 2026.
- `gx1/labels/net_move.py` – bevegelsen fra neste stolpes åpning til en senere slutt, i H1-ATR, og hva spreaden koster.
- `gx1/labels/hundred_pips.py` – hvilken vei prisen går minst 100 pips først, og hvor langt den går imot før det.
- `gx1/judge/right_way.py` – dommeren for retning på slike bevegelser. Den godkjenner ingenting for handel.
- `gx1/judge/net_move.py` – den eneste dommeren for handel. Dommer i eldre verktøy og studier svarer bare på egne spørsmål. `gx1/gbdt/evaluate.py` har `auc` og trekkingen av uker.
- `gx1/features/new_york.py` – klokke, handelsdag og gårsdagens topp og bunn i New York-tid.

## De fire feltmodulene

- `gx1/features/structure_smc.py`, `price_action.py`, `trend_anchor.py` og `regime_macro.py` – feltene til hver sin fagfelt-modell.
- `gx1/features/connected.py` – den låste listen over hva som er koblet på. `closed_bars.py` gir lukkede M15-, H1- og H4-stolper.
- Beskrevet i [docs/FEATURE_MODULES_V1.md](docs/FEATURE_MODULES_V1.md).
- `gx1/models/four_experts.py` – de fire modellene, én per modul, og hvordan svarene legges sammen. Plan, krav og resultat står i
  [docs/FOUR_EXPERTS_V1.md](docs/FOUR_EXPERTS_V1.md).
- `gx1/models/hundred_pips.py` – de fire fagfeltene med logistisk regresjon, LightGBM og CatBoost, der hver modell tunes på årene før og så samkjøres.
  Den spør hvilken vei gull går minst 100 pips. Plan, krav og resultat står i [docs/HUNDRED_PIPS_V1.md](docs/HUNDRED_PIPS_V1.md).

## Mappene

`gx1/data`, `features`, `labels`, `models` og `judge` er byggeklossene. `gx1/studies/` er for engangsspørsmål. En studie kan bruke alt i
`gx1/`, men ingenting i `gx1/` kan bruke en studie.

## Grunnmuren på 256 felt per tidsramme

- `gx1/features/htf_features.py` bygger M15, H1, H4 og D1 av lukkede stolper. Formlene ligger i `smc_v1`, `level_registry_v1`,
  `trendline_registry_v1`, `volatility_squeeze_state_v1`, `entry_candle_primitives_v1`, `technical_indicators_v1`, `event_age_v1`,
  `swing_structure_v1`, `micro_structure_v1`, `volume_features` og `basic_v1`.
- `gx1/scripts/prebuild_multi_tf_cache_v4.py` skriver feltene på alle tidsrammene til disk.
- `gx1/scripts/research_entry_pattern_primitives_v1.py` – fair value gap, ordreblokker, like topper og bunner, flagg og utbrudd. De er ikke blant
  de 256.
- `gx1/features/lean_direction_inputs_v1.py` – 200 av feltene, uten kopier, til nye nett.
- `gx1/features/direction_foundation_v1.py` – økt, handelsdag og uke.
- `gx1/audit/build_native_m5_ta_feature_cache_v1.py`, `qualify_market_state_native_m5_pipeline_v1.py`,
  `build_native_m5_direction_targets_v1.py` og `gx1/contracts/market_state_native_m5_*` – slik feltene og fasiten ble bygget.

## Nettene

- `gx1/audit/joined_network_v1.py` med `joined_network_report_v1.py` og `gx1/features/joined_bars_v1.py` – ett nett over fem tidsrammer.
- `gx1/audit/long_history_networks_v1.py` – Transformer og TS2Vec. `long_history_banks_v1.py` – MultiRocket og HYDRA.
  `long_history_report_v1.py` sammenligner dem med trærne. `shared_direction_network_v1.py` – ett felles nett.
- `gx1/audit/native_m5_hybrid_encoders_v1.py` og `native_m5_hybrid_original_ts_v1.py` – de første utgavene av TS2Vec, MultiRocket og HYDRA.
- Den store Transformeren (`entry_v10_ctx_hybrid_transformer.py`) og nettene som bygger på den, ligger bare i taggen.

## Ordreflyt fra gullfutures (GC)

- Henting og kilde: `gx1/scripts/gc_order_flow_download_v1.py`, `gc_source_disposition_v1.py`, `gc_continuous_source_v1.py` og
  `gx1/contracts/gc_*`.
- Felt: `gx1/features/gc_order_flow_v1.py`, `gc_native_*`, `gc_flow_windows_v1.py`, `gx1/scripts/gc_order_flow_features_v1.py`,
  `rebuild_native_gc_inputs_v1.py` og `gx1/audit/build_native_m5_gc_raw_components_v1.py`, `assemble_native_m5_gc_inputs_v1.py`.
- `gx1/contracts/entry_closed_m1_ofi_window_v1.py` – ubalansen mellom kjøp og salg i de fem siste lukkede minuttene.
- Studier: `gx1/audit/gc_flow_study_v1.py` og `gc_minute_decay_v1.py`.

## Studier som fortsatt er med

`gx1/audit/`: `chart_setup_study_v1`, `level_test_study_v1`, `longer_horizon_study_v1`, `mirrored_direction_study_v1` og
`ride_the_move_study_v1`. `gx1/scripts/research_ta_campaign_v1.py` er med fordi andre filer låner av den. Flere av delene i den trenger
arkivert kode og kan ikke kjøres.

## Deler som ikke kan kjøres

Noen filer er med fordi andre låner av dem, men har funksjoner som trenger arkivert kode. De stopper med en feil:

- `gx1/audit/qualify_market_state_native_m5_pipeline_v1.py`: `build_plan` og `qualify_physical_pipeline`.
- `gx1/audit/build_native_m5_ta_feature_cache_v1.py`: de tre som lager planer (`build_plan`, `cot_build_plan`, `cot_norm_build_plan`).
- `gx1/contracts/gc_price_coordinate_contract_v1.py` og `gc_relative_price_coordinates_v1.py`: kildekontrakten for relative GC-priser. Den virket
  ikke før arkiveringen heller.
- `gx1/contracts/entry_direction_snapshot_data_v1.py`: det som skriver øyeblikksbilder og mål.
- `gx1/contracts/entry_model_native_training_objective_v1.py`, `entry_model_native_aux_targets_v3.py` og `entry_causal_m1_outcomes_v1.py`: hver
  sin del av de gamle treningsmålene.
- `gx1/contracts/local_random_access_campaign_v2.py` og de gamle rutene i `gx1_capped_execution_v1.py`.

## Priser, kjøring og vakter

- Priser fra OANDA: `gx1/scripts/fetch_*_v1.py`, `backfill_xauusd_m5_from_oanda.py`, `gx1/execution/oanda_*.py`. Bare lesing.
- Tunge jobber: `scripts/gx1_capped_run.sh`, én om gangen, med `gx1/contracts/gx1_capped_execution_v1.py`. Filene nevner mange
  arkiverte engangsruter. De er stengt.
- Maskinvakter: `scripts/windows/` og `scripts/gx1_host_telemetry_bridge_query.sh`. Målemodusen i `GX1-GpuPowerAndIdleGuard.ps1` trenger et
  arkivert skript og er stengt.
- Sletting: `gx1/scripts/cleanup_gx1_evidence_v1.py` med `gx1/contracts/evidence_retention_v1.py`.
- Overtakelse: `bash scripts/gx1_handover.sh`.
- Commit-sjekken ligger i `.claude/git-hooks/pre-commit`.
