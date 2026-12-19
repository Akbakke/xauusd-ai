# SYSTEM MAP — beholdt offline kjede

Gjeldende bindinger eies av NEXT_RUN_POLICY.json; dokumentet er ikke en recipe.

I første-treff-studien sammenlignes en kompakt modell og en sekvensmodell
på de samme utstedelsene. Ved lukket M5 varsles første passering opp, ned
eller på begge sider i samme bar, samt fortsatt fravær av treff. Den eksakte
sluttkursen ved +5 minutter er anker i fasiten. Første mulige treff er ved
+10 minutter. Det er 287 mulige steg til og med +24 timer. En kjent
enkelside, en ukjent side og en rolig markedstilstand har ulike betydninger.
Prognosen gir ingen Entry-, Entry-Q- eller Exit-beslutning.

Profilvalget29.11.2026 beholder åtte genuine XAUUSD-tekniske familier, alle
fem tidsrammer og fire egne native D1-logret-/volatilitetsfelt. GC og57 eksterne
makro-/kryssmarkedsfelt er utsatt. Deres kilde/kode/bevis beholdes; historisk
makrotilgjengelighet er fortsatt uavklart utenfor den aktive profilen.

```text
native XAUUSD M5 og kausalt lukkede M15/H1/H4/D1
  → genuine indikatorer/masker, fire native D1-felt og TRAIN-normalisering
  → åtte spesialistfamilier, TF-representasjoner og MTF-kontekst
  → kompakt representasjon eller sekvensmodellens sammensmeltede M5-representasjon
  → delt tidsform for fire konkurrerende utfall på hvert steg
  → observerte risikosteg, betinget retning og egen evaluering av tid og størrelse
  → egen INITIAL, mekanikk/resume, TRAIN-læring og senere DEV er ulike bevis
```

Retningsinputs, fasit, masker, akser, priorer, tap og evaluering bygges
fra native M5/høyere med egen kildeidentitet. M1 er for senere oppfølging
av åpne handler. Eldre M1-baserte mål og dataklargjøring er sperret.

Den utsatte GC-kjeden beholder MBP-1 trades/BBO, prisgrid, footprint, kontrakt og
faktisk dekning i egen native feature- og modellrute; den er ikke TA-input.

## Eiere

- Barfasit og framtidige TF-koblinger: market_state_native_m5_targets_v1.
  build_native_m5_direction_targets_v1 kontrollerer hele tillatte native
  historikken med eksplisitte første-forgjenger- og grensemasker.
- Native M5-featurebygging, egne akser og fysiske normaliseringspopulasjoner:
  market_state_native_m5_feature_inputs_v1. Ingen gammel M1-view eller statistikk.

- Feltorden/familier: gx1/contracts/entry_model_native_signal_v1.py og
  gx1/features/entry_model_native_feature_layers_v1.py.
- GC-kilde/flow/profil: gc_continuous_source_v1, gc_order_flow_v1,
  rebuild_native_gc_inputs_v1 og gc_native_context_v1. Komplette og observerte
  domener holdes atskilt; ukjent aggressor og faktisk coverage følger verdien.
- Featureformler: gx1/features; HTF beregnes på lukkede native candles, ikke
  ved resampling av ferdige indikatorer. SMC sweep-AVWAP er markedsevidens,
  aldri en separat handelsregel.
- Normalisering på TRAIN for første treff: `native_m5_first_passage_initial_v1`
  for kompakte felt og `market_state_native_m5_feature_inputs_v1` for den
  native sekvensmodellen. Opprinnelig populasjon bindes før utvalg.
- Modeller: `CompactPassage` i `native_m5_first_passage_initial_v1` og
  `SequencePassage` i `native_m5_first_passage_sequence_v1`. Sistnevnte
  bruker `market_state_ta_integrated_model_v1` for den felles representasjonen.
- Fasit: `native_m5_first_side_diagnostic_v1.competing_passage` med forskjøvet
  anker. `gx1/models/native_m5_first_passage_risk_v1.py` eier
  `SharedTimePassageReadout`, tap over observert prefiks og kumulative sannsynligheter.
- Kjøring: `native_m5_first_passage_training_run_v1` binder policy, kilde,
  plan og maskinvakter. `native_m5_first_passage_training_v1` eier oppdateringer,
  kontrollpunkt og fryst evaluering. Overlevering gir ingen kjøreautoritet.
- Separat heldøgnsstudie: `NativeM5PriceFactDirectionModel` med 7 250 utganger
  for prismidler, fortegn og tilstandsmål. `native_m5_price_fact_targets_v1`,
  `native_m5_price_fact_objective_v1`, `native_m5_price_fact_study_v1` og
  `native_m5_price_fact_execution_v1` gjelder den studiens egne bindinger.
- Beholdte tidligere tilstandskampanjer: NativeFutureStateModel/Readout,
  native_future_state_m5_side_mean_campaign_v1 og tilhørende engine/full/resume.
  De beholdes for egne målinger og som byggeklosser.
  scripts/gx1_native_ta_campaign_ops.py/controller.py eier fortsatt avgrenset
  metadata/backup/utførelse for sine eksakte scopes. Kald mekanikkbevaring
  beviser ikke TRAIN-nytte eller senere generalisering.
- Fysisk ny native rute: qualify_market_state_native_m5_pipeline_v1,
  med eksakte ferske parameterplaner og uavhengig priskontroll før modellbaseline.
- Entry-observerte markedsmål: entry_observed_market_horizons_v1; aktuelt
  h20-terminalmål må ikke beskrives som en måling av M5-MAE/MFE-path-quality.
- Fitted-Q/handlinger: entry_fitted_q_v1, unified_exit_fitted_q_v1 og
  modellens eksisterende native trenings-/forwardeiere under gx1/models/entry_v10.
- Kostnader, kapitalhurdle og lazy steg: unified_exit_*economic*,
  unified_exit_prospective_cost_policy_v1 og hash-bundne splitautoritetene.
- Datasett/indekser/sampler: eksisterende materialize/build/benchmark-eiere
  under gx1/scripts; fryste outputs gjenbrukes, ikke parallelle implementasjoner.
- Native kjøreautoritet: run_unified_exit_native_candidate_window_v1 og
  native campaign-eiere; training_enabled=false holder dem lukket.
- Kapasitet: scripts/gx1_capped_run.sh, gx1_guarded_trainer_exec.sh,
  signert host-telemetri og den native Windows clock/profile-launcheren.
- Nåstatus: scripts/collect_gx1_handover_readonly.py og gx1_handover.sh;
  ingen historisk checkpointfallback.
- Retention: gx1/contracts/evidence_retention_v1.py og
  gx1.scripts.cleanup_gx1_evidence_v1. .env/.venv/.git er ikke oppryddingsfyll.

Offline serving/paritets- og persistenseiere beholdes for samme bundletilstand;
de gir ingen adgang til live/paper/broker. Fokuserte tester ligger under tests/.
Eksisterende research_ta_campaign-eier beholdes for det separate full-B-målet.
En beholdt CLI er ikke autorisert bare fordi filen finnes.
