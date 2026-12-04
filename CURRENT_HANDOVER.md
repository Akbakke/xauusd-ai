# CURRENT HANDOVER — GX1, 04.12.2026

## Start her

Autoritativt arbeidssted: `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
Mac-checkout/andre worktrees er lagring, aldri arbeidssteder. Start med `git branch
--show-current`, `git log -5`, les GX1_RULES.md helt og kjør
`bash scripts/gx1_handover.sh --check`. Deretter denne filen og aktuelle felter i
NEXT_RUN_POLICY.json. Eksakte prosesser/terminalkvitteringer overstyrer prosa.

Bruker har bedt om overlevering og pause i denne chatten når den er klar.
Alle jobber er terminale, alle seks globale treningsporter er false, ingen aktiv
eller forberedt plan. Ingen ny studiedesign/implementasjon/kjøring er startet.
Målet er uoppnådd: meningsfulle OPP/NED-bevegelser med liten konservativ preMFE-MAE,
fra minutter til timer/dager, som grunnlag for senere handler. Lite retning/støy er
ikke målmuligheter. Teknisk PASS er ikke læring, markedsedge eller profitt.

Status: DIRECTION_LOW_ADVERSE_HANDOVER_READY_PREFIX_MECHANICS_QUALIFIED.
Gjeldende policy-eier: `current_work.direction_low_adverse_work`.
Nyeste kildecommit: `7e0b97432`; senere commit i loggen inneholder denne overleveringen.
Bevar 33 utrackede `configs/research/NATIVE_TA_OOF_*`. Generisk sourcegate viser
BLOCK_DIRTY_WORKTREE pga disse; OPEN_QUALIFICATION_REQUIREMENTS består. Det er ingen
universell main-fit-PASS. Målet/pause-status i Codex og runtime-portene er separate.

## Det konkrete problemet

Siste vitenskapelige forsøk, NATIVE_FULL_DIRECTION_CUDA_SCI_20261204_002, blandet kun
treningsrekkefølgen. Samme fulle FIT2021/60215 kjente, to pass/1256 updates, samme
modell/loss/recipe/normalisering/prior. FIT2 betinget UP/DOWN-AUC0,834442, men senere
utviklings-SCORE2022 AUC0,498816. JointNLL1,126540 mot prior1,050737; betingetNLL
0,832023 mot0,693075. Begge NLL verre enn kronologisk kontroll i alle12måneder.
På alle7679kjente valgte retninger +1884UNKNOWN var ingen bedre MFE/MAE-kombinasjon
bevist. AlltidDOWN slo modellens gjennomsnittlige MFE og MAE i samme observerte
cohort. Dette er en fast referanse, ingen ny sideregel.
Se policy `H4_factored_issue_mix_scientific_review`. Ingen årsak til svak overføring
er fastslått; ikke velg tidligere epoch, ny terskel, motsatt retning eller perioder
fra SCORE. Eldre fullførte/avbrutte planer er konsumert og skal aldri relanseres.

Eksisterende mål/prisbane-diagnose viste at ekte UP/DOWN-klasser har lavere MAE-
profiler enn UNRES på alle fire faste størrelsesnivåer. Behold H4-målet nå.
UNRES betyr relativ avveining/likhet, aldri automatisk støy/FLAT. Detaljer ved behov:
policy `FIT_level_class_path_review` og `saved_FIT_steps_review`; historikken i Git.
Ikke gjenta gamle undersøkelser eller beståtte tester uten et konkret avvik.

## Ny tidsdeling og egne statistikker — ferdig

Fast cutoff01.07.2021UTC innen eksisterende F1-FIT2021:
- Tidligere FIT:34926 issues/29774 kjent/5152UNKNOWN, UP7296/DOWN7890/UNRES14588.
- Senere CONTROL:35653 issues/30418 kjent/5235UNKNOWN, UP7880/DOWN8063/UNRES14475.
- 23 gamle kjente grenseutfall(0UP/6DOWN/17UNRES) er UNKNOWN i tidligere view.
  Fasit må være strengt `issue+240min<cutoff`; likhet avvises. Ingen ekstra D1-embargo.

CONTROL2021 er allerede eksponert utviklings-FIT, aldri urørt TEST. Eksisterende akse
slutter30.12.2021kl22UTC; ikke hevde komplett kalenderår. Hele ytre akser og kausale
historier beholdes. H4 er beregningshorisont, ingen maksimal holdetid/tapsgrense.

DIRECTION_H4_TEMPORAL_DATA_20261204_002 COMPLETE/19,246250917s. Én normalisering kun
fra34926 tidligere issues og deres fulle kausale historievinduer; én H4prior kun fra
29774 kjente. F64prior[0,2450460133001948,0,2649963055014442,0,489957681198361].
Samme statistikk brukes i CONTROL. To cached target-splitter, ingen feature-/truth-
arkivkopier; ingen modell/NN. Manifest SHA3167eeb4742dc966eeeaec0d81b3707694bd90e9fc53671db00f17c3de3bd0a9.
Data-helper `materialize_h4_temporal_data` og eksplisitt manifest/context-gren finnes
i `gx1/audit/native_future_state_oof_prefix_data_v1.py`. Original F1truth projiseres
iRAM med delvis modne TF-flagg; ingen fremtidig målmetadata blir features.
40 datatester og27JSON/SHA-kontroller bestått. SOURCE5263837B/FINAL4362778B på separatMac.
Se policy `statistics_manifest`, `statistics_review` under temporal-noden.

## Egen INITIAL og ekte WARM/COLD — ferdig

Temporal-node: `current_work.direction_low_adverse_work.next_FIT_temporal_generalization_diagnosis`.
- INITIAL: NATIVE_FULL_DIRECTION_CUDA_INITIAL_20261204_002,364forwards/34926rader,
  0updates,148,977823481s. F32komponenter bitlike egenprior, state/RNG/modes/buffers
  før/etter eksakt. Egen CP skrevet/lest/restaurert1/1/1. JointNLL1,046089589,
  Brier0,629670880, betingetNLL0,692381995/AUC0,5 er referanseverdier, ikke læring.
- WARM: NATIVE_FULL_DIRECTION_CUDA_WARM_20261204_002,2forwards/96+14rader/2updates,
  36,081087329s. Readout endret begge steg; body endret steg2. To CP/readbacks.
- COLD: NATIVE_FULL_DIRECTION_CUDA_COLD_20261204_002,nyprosess,1forward/14rader/
  1update,32,453671196s. Restore CURSOR001 og replay neste steg. Alle10 proof-
  komponenter og outside-state bitlike WARM REFERENCE_CURSOR002. Cold-historikken
  har2steg fordi første steg er restaurert; bare én update ble kjørt i COLD.

UNKNOWN har null direkte komponentgradient; kjentUNRES har eventgradient og null
sidegradient. Ingen norm/prior-refit/CONTROL/SCORE/TEST i kvalifikasjonen. Egen factory
SHA d397a0cb00f8b6a79ef65848ec0e08001a7f9376de25a69a1e7a0e39b9bda979.
Alle tre bruker samme prefix model_contract; gamle fullårsdata er ikke ommerket.
Gammel96+23full10 beholdes bare som opprinnelig kodebevis. Ny norm/prior krevde egen
binding: NATIVE_LEARNING234/570 og592; ingen bred gjenbruksunntaksregel er innført.

Samlet akseptanse: `H4_TEMPORAL_MODEL_MECHANICS_ACCEPTANCE_001.json`.
Samlet actual-review: `H4_TEMPORAL_MECHANICS_REVIEW_001.json` (29kontroller/14JSON,
ingenPT/NPZ hosreviewer). SOURCE/FINAL fysiskverifisert avroot med fullfsync og
uavhengig medlemsreadback: INITIAL5139350/38814742B, WARM5351400/112991865B,
COLD5380707/77642973B. Originale logger/admittedsnapshots/checkpoints beholdes.
Alle tre porter er CLOSED_CONSUMED_COMPLETE,1claim/1complete/0remaining.
Dette kvalifiserer mekanikk, ikke vedvarende læring, overføring, lavMAE eller økonomi.
Kvalifikasjonsvekter/optimizer/RNG skal aldri brukes som initializer i hovedfit.

Kilde/test:188fokusertecasePASS(31nyeworker+42nyevakt+115regresjoner), canonical WARM
og faktisk COLD-metadata PASS, obligatoriske model-native precommitkontrakter PASS.
231sourceowners inkluderer nå faktisk `tests/test_gx1_capped_execution.py` i SOURCE;
historiske230-scope beholdes uendret. Modell/forward/loss/AdamW/clip/full10/datahelper
er uendret; bare eksplisitte rolle-/metadata-/referansevalg og qualificationguard.
Arbeidsfiler: eksisterende worker+test og capped-contract+test, ingen nyCLI/rammeverk.
Alle hardware-/memory-/CPU-/temperatur-/effekt-/tidsgrenser er bevart.
Første2s-helseforespørsel kan timeoute; varm helse-recheck bestod uten grenseendring.
Bevar feilet originalkvittering; ikke omgå vakt eller relansere en claimet plan.

## Neste agent: én direkte tidskontroll

Ingen studiedesign eller ny SOURCE-kode/plan er adoptert/implementert for dette ennå.
Eksakt overtakelsesscope finnes i policy `next_temporal_scientific_study`.
1. Bind ny eksplisitt scientific-design til egen akseptanse og publiserte data.
   Samme factoredmodell/recipe/seed20260911, to issue-mixedpass,311batcher/pass,
   hale14,622updates. Frys alle takes før fit; ingen threshold/seed/epochvalg på CONTROL.
2. Minste opt-in i eksisterende SCI-worker/guard/tests: inputs/metadata/freshfactory,
   trajectory/referanser, CONTROL-context og rapportvalg. Reuse generiske schedule-
   /validate-/batchfunksjoner, forward/loss/optimizer/checkpoint og pure scorematematikk.
   `scientific()` hardkoder nå1256/gammel diagnostikk; ikke relansere gammel plan.
3. Reuse cached CONTROL via `data.load_context(population='score',shared_provider=...)`
   og `ctx.h4_targets`, først etterupdate622. Ingen ny targetprojeksjon/statistikkfit.
   Med toFITreadouts og én sluttCONTROL:1722forwards/165053rader/622updates.
4. Rapporter treklasse+conditionalUPDOWN NLL/Brier/AUC mot egenprior/encodedINITIAL,
   fullsupport/UNKNOWN og alle6UTC-måneder. Reuse `h4_factored_preference_score_sums`,
   `h4_factored_preference_forecast`, `_direction_summary` uten matematikkendring.
5. Behold alle prognosevalgteUP/DOWN og negativeMFE. Slice originalF1FIT-prisbane via
   autentisert cohortbinding, aldri ommerke70579som35653. Vis UNKNOWN/missing og egne
   masker:ATR=path&scale,bps=path. Samme observerbarecohort for egen/LONGprimary/DOWNsecondary.
   Gamle SCORE2022-prediksjonspakker er ikke paired2021-kontroller. Helårs-q90/legs kan
   ikke kalles strictprefix; lead/dependence og mer generalisering gjenstår før edgeclaim.
6. Kvalifiser bare berørte stier; gjenbruk bestått numerikk/bevis. Fersk runtime,
   nøyaktig engangsplan, preflight, separat fysiskSOURCE, eksplisitt policyadmisjon,
   én capped tungjobb og fryst kilde. Ingen ny fit er innrømmet av denne handoveren.

## Faste grenser og praktisk drift

Bevar hele nativeM5/MTF/26månedersMBP-målet; denne H4diagnosen er ingen generell dom
over andreTF. Alle8genuinefamilier/5TF/fireownD1felt/fullehistorier beholdes.
TEST frajuli2026 er forseglet; bare månedlig forward-journal etterGX1_RULES scorer.
Juni2026 er gjenbrukt utviklingsVAL. IngenM1/GC/eksternmakro/Entry/Exit/broker/ordre/
live/paper/demo/spending/promotion. QuoteMFE/MAE beviser ikke fills/slippage/nettoøkonomi.
Én tungCURRENTjobb gjennom cappedrunner/allevakter. Stabil kjøring observeres ca
15–30min, gjerne sjeldnere; ingen minuttvise modellrunder/fyllarbeid. Ingen endring
av fryst kode eller relansering av forbrukte/avbrutte engangsplaner.
PC sistrestartet03.12kl15:32:59,5Z,Windowsboot7/WSLcb61ee66… . Omstart bare ved
alleprosjekteridle og kontrollert lagring/Git/separatbackup/ulagretarbeid, aldri force.
DATA/RUNS ryddes bare med retention-eier. Stående pushautorisasjon gjelder ferdig
kode/docs/interne refs/aggregertebevis tilAkbakke/xauusd-ai work/gx1-current; aldri
rådata/vekter/hemmeligheter/forcepush. Ingen opprydding er utført her.

WSL-evidens: `/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
Separat Mac: `/Users/andrekildalbakke/GX1_BACKUP/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
Git er historikkilden; ikke opprett daglige historikkvedlegg eller gjenta uendrede steg.
