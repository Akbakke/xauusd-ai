# GX1 · Teknisk profil og datadekning i hybridforsøket

**Resultat.** Alle åtte spesialistfamiliene og alle fem tidsrammene hadde målbar kontakt med den fryste Transformerens opprinnelige prognose. Det er påvist følsomhet for faktiske inngangsverdier. Den selvstendige prognoseverdien av hver indikator er fortsatt ukjent.

## Fra pris til prognose

[Datakontrollen](../gx1/audit/native_m5_hybrid_data_v1.py) bandt 16 kildedeler fra 2009–2024, 1 109 657 observerte native XAUUSD M5-stolper. Nøkkelen er `rows` i den opprinnelige kilden med entydig `issue` ved M5-slutt, i UTC-nanosekunder. `last_input_ns` angir siste observerte input. `HYBRID_M5.npz` inneholder 283 363 rader fra 2021–2024, hvorav 70 855 i 2021. Det følger med 96 tidligere M5-stolper slik at også første avkastning i første 96-vindu har en tidligere sluttkurs.

[Dataleverandøren](../gx1/contracts/market_state_native_m5_feature_inputs_v1.py) velger siste publiserte stolpe med slutt senest ved vurderingen. M15 og H1 følger UTC-kvarter og hele timer. H4 stenger kl. 02, 06, 10, 14, 18 og 22 UTC, D1 kl. 22 UTC. Kontrollen rekonstruerte tidsgrensene fra M5, sammenholdt åpning og slutt med råpris og kontrollerte fortegn mot forrige observerte stolpe. `tf_known` var sann på alle 283 363 × 5 posisjoner.

| Klokke | Sekvenslengde i T | Lukkede stolper ved første vurdering | Lik åpning | Lik slutt | `tf_gap` |
|---|---:|---:|---:|---:|---:|
| M5 | 16 | 826 030 | 960 | 928 | 1 052 |
| M15 | 64 | 276 257 | 453 | 496 | 3 147 |
| H1 | 96 | 69 875 | 192 | 239 | 12 545 |
| H4 | 96 | 17 932 | 48 | 227 | 49 942 |
| D1 | 252 | 2 999 | 0 | 0 | 283 363 |

Første vurdering var 3. januar 2021 kl. 23.05 UTC. Tabellen teller likhet og brudd per M5-vurdering. Flere rader kan bruke samme lukkede stolpe. `tf_gap` markerer avbrudd i M5-kilden eller manglende tidsintervall. Alle vurderingene arvet et slikt D1-flagg. Forrige observerte åpning og slutt var fortsatt kjent. Den lokale `seq_x` har i tillegg 96 trinn.

**Kaldstart.** [EMA-kontrakten](../gx1/features/htf_features.py) og `paired_path_goal.evidence.fresh_d1_history` gir 200 − 1 + 20 = 219 utilgjengelige D1-rader før `ema200_slope_atr` kan bli kjent. Med 252 brukbare rader kreves minst **471 lukkede D1**. Øvrige gyldighetskrav gjelder i tillegg. De fire egne feltene `XAU_USD_logret_1D`, `XAU_USD_logret_5D`, `XAU_USD_logret_20D` og `XAU_USD_rv_20D` bygger på lukket XAUUSD-historikk. M1, GC og eksterne makrofelt er utenfor profilen.

Regimet bruker logaritmen av H1 ATR14 i basispunkter delt på medianen av 120 tidligere lukkede H1, absolutt nettoendring delt på samlet absolutt bevegelse over 12 intervaller, fortegnet på nettoendringen og logaritmen av forholdet mellom kvadratiske middelverdier (RMS) av loggavkastning over 6 og 24 intervaller. Historikken følger observerte H1-stolper med faktisk tidsavstand lagret. Udefinerte forhold har egen maske. Alle fire felt var beregnbare på samtlige rader.

## Indikatorer og forbrukere

[Profilen](../gx1/features/entry_specialist_feature_groups_v1.py) `entry_only_native_xau_technical_mtf_v1` (`a0fdaf47276f`) har 261 lokale signaloppføringer, 75 kontinuerlige kontekstfelt, én `session_id` og 256 felt på hver av fem tidsrammer. Hvert felt i de to kolonnegruppene nedenfor har én eier i `local_signal_indices_by_specialist` eller `mtf_indices_by_specialist`.

| Spesialist i T | Lokalt | Per tidsramme | Eksempler fra profilen |
|---|---:|---:|---|
| `structure_swing_encoder` | 30 | 24 | Strukturbrudd, avstand til siste svingtopp |
| `smc_liquidity_encoder` | 69 | 76 | `smc_sweep_up_state`, `mtf_smc_choch_up` |
| `trend_ema_encoder` | 41 | 40 | EMA-helning og avstand for 20/50/100/200, kryss 20/50 og 50/200 |
| `vol_compression_encoder` | 16 | 13 | `atr_bps_14`, `bb_width_atr` |
| `momentum_flow_encoder` | 35 | 29 | `rsi14_centered`, `rsi14_z48`, `mom_20_atr` |
| `session_regime_encoder` | 13 | 9 | Sesjon, `spread_bps`, `vwap20_dist_atr` |
| `chart_geometry_encoder` | 34 | 41 | `mtf_geometry_support_dist_atr` |
| `price_action_candle_encoder` | 23 | 24 | `mtf_candle_raw_body_signed_range`, skyggeandeler |
| Sum | 261 | 256 | |

**Aliasregnskap.** Av 1 617 feltoppføringer er 75 kontekstkopier fra det lokale signalet. `snap_x` gjentar siste `seq_x`. [Aliaskontrollen](../gx1/audit/native_m5_passage_donors_v1.py) binder ytterligere 215 eksakte par mellom signal og tidsramme, fordelt på 187, 4, 7, 8 og 9 i tabellens klokkerekkefølge. For eksempel svarer `ctx_cont.m15_ema5_20_spread_atr_canon_v2` til `ema5_20_spread_atr` på siste lukkede M15. Dette gir 1 327 posisjoner i et øyeblikksbilde etter oppgitte kopier. Rå og sentrert RSI er fortsatt lineært beslektet. Historisk IREAD erstattet seks kategoriske felt med 29 indikatorvariabler og fikk dermed 1 350 verdier. Ingen av antallene måler uavhengig informasjon.

## Fryst Transformer og direkte kontroller

[CLOCK_GRAD 002 og årsmodellene](../gx1/audit/native_m5_hybrid_transformer_v1.py) bruker `recent` fra 2021, uten varmstart. Siste TRAIN-vurdering pluss 24 timer ligger strengt før årsgrensen i alle tre tilfeller. Hashene er de første tolv tegnene av SHA-256 for henholdsvis checkpointfil, modelltilstand og normalisering.

| År / modell | TRAIN-rader | Siste TRAIN-vurdering UTC | Steg | Fil | Tilstand | Normalisering |
|---|---:|---|---:|---|---|---|
| 2022 F22R | 70 590 | 2021-12-30 23.55 | 276 | `0181d334f085` | `842689023812` | `47174da7f5cb` |
| 2023 F23R | 141 736 | 2022-12-30 22.00 | 554 | `7598e0e9ad33` | `0b820e2744d7` | `04643b40b165` |
| 2024 F24R | 212 420 | 2023-12-29 22.00 | 831 | `b766aca7218a` | `9c9cc5c639d7` | `9dfbd84c9da4` |

T-kontrollen beregnet 424 746 representasjoner på overlappende TRAIN-prefikser. Senere prognoser ble gjenbrukt fra `CLOCK_HEAD_ÅR.npz`. [T0](../gx1/audit/native_m5_first_passage_sequence_v1.py) gir lik, høyere eller lavere sluttkurs fra +5 til +60 minutter. T0 gir ingen direkte fordeling over T75-utfall. [T1](../gx1/audit/native_m5_hybrid_experiment_v1.py) mottar bare `entry_q_timeframe_hidden[:,0,:]`, 128 FP32-verdier. Transformerens interne samspill og vekter er beholdt.

- **Alle rader.** `audit_source` kontrollerte `input_ready`, nøkkel, klokke, alle fem tidsrammenes siste slutt, M5 og H1 Wilder ATR14 × 10 000 / sluttkurs samt M5-kropp og begge skygger delt på spennet. Disse prisavledningene stemte eksakt som FP32, med null ved null spenn for lysgeometrien.
- **Tre faktiske rader per år.** På åtte numeriske tensorer ble årsmodellens transformasjon kontrollert mot `asinh((x−senter)/skala)` i FP64 avrundet til FP32. Binærverdier og kategorier ble bevart. [Masken](../gx1/features/micro_structure_v1.py) nullstiller normalisert spenn der observasjonen mangler. Tillatt avvik var ett FP32-representasjonstrinn. De eksakte aliasene ble kontrollert på prøver og givere.
- **Kontakt.** [Gradientkontrollen](../gx1/audit/native_m5_post_hit_restore_v1.py) på forskjellen mellom T0-logitene for høyere og lavere ga kontakt på 1 795 av 1 795 numeriske inngangsposisjoner per år, fordelt på 260 lokale, 185 i øyeblikksbildet, 75 kontekst og 5 × 255 per tidsramme. Alle 48 kombinasjoner av åtte spesialister og seks inngangsveier hadde kontakt. Observerte kategorirader med kontakt var 26/26, 25/25 og 27/27. Henholdsvis 105, 113 og 118 numeriske posisjoner var konstante i prøvene.
- **Faktiske bytter.** For hvert år ble tre vurderinger prøvd med tidligere givere for åtte familier, fem tidsrammer og D1-gruppen. Alle 126 av 126 bytter påvirket både representasjonen og T0. Gruppene omfatter tilknyttede aliaser og kan overlappe. Eksempelvis ble kilderad 1 109 391 ved siste vurdering i 2024 sammenholdt med giver 1 108 326. Normaliseringshasher, giverpar og endringer står under `pages.2024` i T-resultatet.
- **Gjenkjøring.** Første, midtre og siste batch per år gjenga representasjoner og T0 eksakt på 737 + 540 + 543 = 1 820 rader. Første vurdering ble også kontrollert alene gjentatt til 256 rader for å bevare batchformen. T-kontrollen brukte 1 678 modellkall, tre gradientberegninger og null vektoppdateringer.

Kontrollen gir ingen fullstendig uavhengig rekonstruksjon fra råpris av hver enkelt indikatorcelle. Øvrige felt bygger på bundne indikatorartefakter, ruting og stikkprøver. Gradientene gjelder T0 samlet over prøvene. Enkeltfeltenes bidrag til retning, gevinst ved å inkludere dem og T1-følsomhet per felt er uavklart.

## Utfall og masker

`resolve` legger til fasit etter at vurderingsaksen er bestemt. Øvre og nedre grense er sluttkurs ± 0,75 × sist lukkede H1 Wilder ATR14, låst ved vurderingen. Rå M5-baner ble kontrollert mot eksisterende mål og årlige kontrollsummer. Tabellen gir **fasitstøtte** per oppgave. Den [separate kontrollen](NATIVE_M5_HYBRID_RESULTS_V1.md) bekreftet prognosedekning på alle disse radene.

| År | Vurderinger | Ufullstendige | A | J | U | Ropp | Rned |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2022 | 70 881 | 3 141 | 67 740 | 27 987 | 27 928 | 13 789 | 14 139 |
| 2023 | 70 684 | 3 084 | 67 600 | 27 083 | 26 928 | 13 322 | 13 606 |
| 2024 | 70 943 | 3 096 | 67 847 | 28 053 | 27 940 | 14 116 | 13 824 |
| Samlet | 212 508 | 9 321 | 203 187 | 83 123 | 82 796 | 41 227 | 41 569 |

De komplette timene fordelte seg på 120 064 uten treff, 39 069 bare opp, 39 353 bare ned, 2 158 opp så ned, 2 216 ned så opp og 327 samtidig i første treffstolpe. Begge grenser ble nådd i 4 701 timer. Den separate lokale ro-masken med spenn under 0,5 ATR omfattet 30 244 timer. Av ufullstendige timer hadde 1 800 ukestenging og 7 521 manglet observasjon i forventet åpent intervall. Ingen hadde begge årsaker. Mer presis årsak til manglende observasjoner er ukjent.

| År | Ingen | Bare opp | Bare ned | Opp så ned | Ned så opp | Samme M5 | Ukestengt | Mangler i åpningstid | Mål-SHA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2022 | 39 753 | 13 147 | 13 417 | 642 | 722 | 59 | 600 | 2 541 | `9a9a82fd73b3c3` |
| 2023 | 40 517 | 12 554 | 12 775 | 768 | 831 | 155 | 600 | 2 484 | `c8bfd70184abed` |
| 2024 | 39 794 | 13 368 | 13 161 | 748 | 663 | 113 | 600 | 2 496 | `262947fb9d2aa9` |

`seen` og `opened` beskriver hvert av de tolv tidsintervallene. `reason` er 0 ved komplett time, 1 ved ukestenging, 2 ved manglende observasjon i forventet åpent marked og 3 hvis begge årsaker gjelder. Fra henholdsvis 93, 73 og 103 starter var et treff allerede observert før datamangel. Slike hendelser kan bidra til klokken for en ny vurdering ved treff. Ingen ufullstendig time får en konstruert klasse eller et tap i seksutfallsmodellen. Alle historiske inputsekvenser innenfor prefikset var tilgjengelige for selvveiledet trening.

Siste vurdering var 30. desember 2024 kl. 23.55 UTC, med timesfasit 31. desember kl. 00.55 og døgnmodning kl. 23.55. Alle 203 187 komplette vinduer går inn under tidskravet før 2025. De 265 siste råstolpene lå allerede utenfor den opprinnelige vurderingsaksen. [Eksisterende banekontrakt](../gx1/contracts/market_state_native_m5_targets_v1.py) beholder 288 horisonter fra 5 minutter til 24 timer. Hybridens seks utfall gjelder første time. Denne kontrollen trente ingen nye hoder for 288 horisonter.

## Etterprøving

Lokal rot er `/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/`. Begge kjøringer brukte kilde `18663ce57af9`. Referansene finnes i `NEXT_RUN_POLICY.json` under `paired_path_goal.evidence.post_hit_hybrid_data` og `post_hit_hybrid_t`.

| Kjøringsnavn | `RESULT.json` | Lokale NPZ-filer og SHA-256-prefiks |
|---|---|---|
| `M5_FIRST_PASSAGE_POST_HIT_HYBRID_DATA_20261225_001` | `a2c8a447fbb2` | `HYBRID_M5.npz` • `96498dd6a144` |
| `M5_FIRST_PASSAGE_POST_HIT_HYBRID_T_20261225_001` | `813c84666398` | `HYBRID_T_2022.npz` • `3a0826472e30`, 2023 • `69b9f6bd88e1`, 2024 • `74f601843474` |

Kildemanifestet `XAU_M5_NATIVE_2009_20260701_PAIR_WEEKCLOSED_20260927/MANIFEST.json` har prefiks `ca0012e5e30f`. Indikatorreferansen `M5_FIRST_PASSAGE_POST_HIT_DECADE_20261221_001/FEATURE_INPUTS.json` har `9c42ad51168f`. Plan, terminal, resultat og sluttkvittering er kontrollert på nytt mot policy og SHA-256. Begge terminaler viste `COMPLETE`, returkode 0 og ingen gjenstående kjøringer. Sluttkvitteringene bekrefter gjenlesing av henholdsvis 6 og 13 arkivmedlemmer på samme disk. Rapporten bygger på kode og verifiserte kvitteringer. Binærdata ble liggende urørt under dokumentkontrollen. Ingen DEV- eller TEST-resultater inngår her.
