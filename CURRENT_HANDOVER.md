# CURRENT_HANDOVER — GX1

## Autoritet og arbeidssted

- Bare `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
- Les `GX1_RULES.md` helt; uendret SHA256
  `2c7f0fc9e564d5986db59157dee6cc947bdfd3260f742bacc464853a28683a58`.
- `NEXT_RUN_POLICY.json` er eneste arbeidsstatus. Originale terminaler,
  prosessobservasjon og hashbundne kvitteringer overstyrer prosa.
- Overtakelse: branch/log, `bash scripts/gx1_handover.sh --check`, dette
  dokumentet og aktuelle policyfelt. Eldre bevis åpnes bare ved konkret behov.
- Root eier policy, launch og integrasjon; agenter har avgrenset fileierskap.
  Historikk ligger i Git/originalkvitteringer, uten nye historikkmapper.

## Gjeldende status og neste arbeid

`native_v3_m5_side_mean_initial_20261128_001` er CLOSED_CONSUMED_COMPLETE,
remaining_invocations=0, relaunch/execution/training/optimizer=false. Alle seks
globale flagg er false. Ingen NN-jobb kjører. Egen full INITIAL er faktisk kjørt
og råreview, FINAL-backup og sluttbinding er verifisert i policy før videre NN. Originale planer og kvitteringer beholdes; ingen relansering.
Edge-målet er aktivt og uoppfylt. Denne INITIAL har null vektoppdateringer.

Neste felt er `native_v3_m5_side_mean_cold_qualification_20261128_001`, kun
SOURCE_QUALIFIED_REFERENCE_PLAN_PENDING/remaining0, execution/training/optimizer=false.
Design `V3_M5_SIDE_MEAN_COLD_QUALIFICATION_DESIGN_20261128_001.json`, SHA
`1b10885407e98ea07f639c50524997b894d4cc0bdb6cdb0b319dbbfeb8bee714`.
Etter verifisert INITIAL-FINAL-backup: gjenbruk step-/checkpoint-/observer-/
inputeiere til egen R1/C2-kald kvalifisering. Ingen ny NN eller216stegsfit er
innrømmet. Neste source/plan/CLI-host-preflight/backup/snapshot må kvalifiseres.

## Faktisk egen INITIAL

Frosset kildecommit `ac542b58a`, plan-SHA
`c3341341fc8f03cdd0e62d2491d80fb1bbca3b22f5e61c583962b1e89669d41b`.
Faktisk1003.892618s, indre/ytreexit0, COMPLETE og alle seks bookends PASS.
Alle26tellere eksakt:1385model/backbone/readout-forwards over354550TRAIN-rader,
20727kohortrader samlet fra samme capture, én modell/cache/targetload og14truth-
arrays. Null optimizerkonstruksjoner/-steg, backward/autograd, gamleCPloads,
modelrestores, fits, skips eller CONTROL/VAL/TEST-rader. Én egen INITIAL.pt/
JSON med prepublication- og diskreadback; to F32-logitarkiver/readbacks.

Alle8genuine familier, M5/M15/H1/H4/D1 og D1/makro inngår. M5 får høyere-TF-
hjelp før sitt head gjennom familie-/TF-attention, kryss-TF-blanding og delt
representasjon. `backbone_gradient_policy=None` består. Egne outputs betyr
ikke uavhengige modeller. Ny `training_objective='M5_side_mean'` gir M5-side
middelverdi over kjent støtte og beholder de andre ni oppgavenes A_b-nevner.
Ved null M5-støtte bevares grafkoblet nullgradient, øvrige oppgaver fortsetter;
bare A_b=0 skipper en hel batch. Ingen feature-/TF-fjerning eller terskelfit.

Egen kandidatmodell har SHA`fca8f06b...`, egen stateSHA`6e9f38dd...` og fullRNG
`343bc9e441680c73e99ed7fe89595ed2d423ac91b7f2071cb19d74043494305d`.
Før forward ble bare tre identitetsbuffere erstattet i en separat dict-visning;
legacyview traff autentisk gammel INITIAL-state`be5b6266...`, mens kandidaten
var uendret. Ingen gammel parametercheckpoint eller ekstra modell ble lastet.
Egen INITIAL.pt SHA`c0734c006812721f718a6d800ff5666c6464d078ac4fce9f1b0d313bda50ab18`
og receipt`99c0c591...` bevarer de faktiske nye vektene/identitetene og RNG.

Faktisk EVAL/no_grad/equalTF B256/siste246 gjennom alle354550rader, ingen ekstra
81NN-forwards. Kohortjoin bruker eksakt V3 searchsorted mot provider-globale
full_context.positions, med ranger/issue-/kildehash og frossent medlemskap.
Alle625EVAL-modi/fullRNG/60ikke-persistente buffere/gradNone ble kontrollert per
forward; fullmodellhash før/etter og sisteforward før scorercleanup. Bare modi/
RNG restaureres; ingen parameter-/optimizerreload. STATE PASS og alle egne
start-/sluttilstander er uendret. Konstruktør-/parameterparitet er runtimeattestert;
uavhengig review lastet ikke tensorcheckpointet på nytt.

Uavhengig review verifiserte alle107kilder/26tellere/seksbookends og1385batch-
F32hasher. Bare to egne NPZ/seksarrays/18013296bytes ble dekodet på cappedCPU;
null modeller/optimizer/PT/target-/gammelNPZ/autograd/CUDA-aktivitet, også under
prosjektimport. Full tidsakse354550 og kohort20727,1377kildevalgte22h-buckets,
frosne linspace-ranger og byteeksakt delmengde ble gjenberegnet fra issueklokken.
Dette er ikke offisiell markedskalender- eller vintagekompletthet.

Alle faktiske F32logits er byteeksakte frosne fabrikkprior-logits. Nytt kohort-
arkiv SHA`4401733dc4dc86851e662413f83b96cde7ad0c4287c819df7b66360ed92cd69b`
er identisk med original INITIAL. Canonical/pooled/år/støtte/låste verdicts er
eksakt gammel INITIAL-JSON; ingen target-/gammelNPZ-dekoding for denne kontrollen.
Full/kohort bruker uendret legacy-prior-/proper-/review-matematikk; faktisk ny
modellidentitet er merket separat. Review.candidate_phase=PASS2 er det gamle
låste statistikkfeltet, ikke faktisk ny PASS2. Faktisk fase er INITIAL/0updates.
Lik startbaseline er ikke bevis for læringsgevinst av det nye tapet.

642signerte maskinvaremålinger,34telemetrirader og guardexit0; ingen stop/fatal
eller vedlikehold/rebootflag. PeaksGPU62C/minne70C/189.31W/1924MiB, CPU45C/
31.120573W. Minhostledig54516748288bytes, commitmargin57211318272bytes; fysisk
200W. Alle20G/512M/GPU12GiB/CPU-/temperatur-/effekt-/hostvakter og INITIAL3600/
3570s uendret. Windowsboot4 og WSLboot5e297a5c-dffd-4219-9c59-a944fe992542
uendret; PID1505389/start50704085 er bekreftet borte. Oppstart og senere første
manuelle15min-kontroll ble brukt; maskinvarevakten overvåket hele tiden.

107eiere/110nye fokuserte CPU-tester PASS; tidligere115 gjenbrukes. Alle102
ikke-guard-eiere er byte-uendret fra den kvalifiserte M5-side-mean-funksjonen;
guard/shell-tillegg reverseres byteeksakt tilf465f445d. Før110PASS stoppet første
pakke på gammel CLI i ny matcher/dispatch; bare disse nye fragmentene/bridge-
kopiene ble rettet. Original feil001 beholdes. Faktisk preflight001 avviste min
relative Python-sti;002 stoppet før CLAIM ved utilgjengelig signert telemetri.
Ny samme2s-måling og faktisk kanonisk003 bestod uten vakt-/timeoutendring.
SOURCE-backup158filer/3475786bytes er F_FULLFSYNC/allemedlemmer-verifisert på
separat Mac. Alle seks globale flagg var false ved admission, CLAIM og lukking.
FINAL-backup187filer/42749557arkivbytes er fysisk F_FULLFSYNC/allemedlemmer-
verifisert på separat Mac, med egen INITIAL.pt, begge F32-arkiver, alle ROOT-/
metodebevis,107kilder og lukket neste cold-design. Arkiv-SHA
`1b5c3542dd92566c26e27f97409b9cf6093b940c60b809864dd4c3bdad65c80b`.
Sluttbindingen kontrollerte alle filer/kilder mot manifestet; etterfølgende
policy-/overleveringsbinding beholdes i Git uten selvrefererende arkivhash.

## Kald replay: kilde kvalifisert, ennå ikke kjørt

Ny eier `gx1/audit/native_future_state_m5_side_mean_cold_v1.py`, kun egen R1/C2.
110kildeeiere:107fra akseptert INITIAL + denne eieren og to tester. Alle105
ikke-guard-eiere er byte-uendret; guard/shell-tillegg reverseres byteeksakt til
ca47a5014.120nye fokuserte CPU-tester PASS på første kjøring; tidligere115+110
beståtte kontroller gjenbrukes. AST/bash-n/stale-CLI/diff-kontroller bestått.
Fersk faktisk reference-metadata-/planbuilderkontroll inkl.prosjektimport har
0modeller/optimizer/PT-/NPZ-dekoding/CUDA-init, alle6globale flagg false, ingen
ROOT/CLAIM. Ny COLD-parentmetadata kan først kvalifiseres etter faktisk egen R1;
syntetiske tester er ikke denne faktiske kvitteringen.

Begge baner binder nøyaktig25forhåndsvalgte tellere. B96-recipe er akseptert
INITIAL.training_recipe; INITIAL.recipeB256 er bare EVAL. Decoder-wrapper tillater
kun to inputNPZ og egne nye checkpoint-readbacks; COLD får i tillegg bare egen
R1C1. INITIAL.pt kan hashes for integritet, men dekodes aldri; R1C2 dekodes ikke
for cold-sammenligning. Ingen gammel IO-/modelleier endret. Begge ferske fabrikker
må også matche akseptert INITIALs625modi/60NP/navn/gradNone før optimizer, i tillegg
til egen full modellstate/RNG. Full10 og eksterne step-observasjoner holdes adskilt.

Foreldrens active_lane settes bare ved faktisk admission, ellers None; toppens
autorisasjoner/teller speiler aktuell lane. Andre lane beholdes deaktivert0.
Referanse må være avsluttet og dens egne CP1/CP2 fysisk FINAL-backupverifisert
før COLD-planen kan bindes. Ingen kodeendring mellom de to kjøringene.

## Egen kald replay før læring

Neste R1 bygger én fersk kandidat, verifiserer egen akseptert INITIAL-state/RNG,
konstruerer egen AdamW og tar nøyaktig originale takes0+1 (96rader hver), med
observer OFF og egne CP1/CP2. COLD bygger fersk kandidat i ny prosess, verifiserer
samme INITIAL, laster bare egen R1CP1 gjennom full10/header/slot-prechecks og
replayer kun take1 med observer ON til eksakt egen C2full10 før ny publisering.
Det gir også faktisk OFF/ON-nonmutasjon og NativeF32 M5-denominatorvitne.
Totalt3forwards/backward/tekniske oppdateringer; ingen ekstra skåring/logit-
forwards, autogradprober eller læringspåstand. INITIAL.pt har INITIAL-onlyschema,
ikke trenings-checkpointschema; bruk ikke train.strict_restore direkte på den.

Bruk B96/AdamW/klipp1 fra INITIALplan.training_recipe, aldri B256EVAL-recipe.
Felles teknisk prefiks har2batcher men batches_per_pass216:completed_passes0,
next_batch2 ved cursor2. COLD kopierer autentisk R1trajektorie eksakt; ikke
rekonstruer den fra COLDs ekstra inputreferanser. Begge bruker R1originalplanref,
samme numeriske steps/takebindings og frossen egen INITIAL-kohortskårmappe.
Full10 suppleres med625modes/60NP/gradNone; tekniske CP1/CP2 blir aldri MAIN-
initialisator. Senere216stegsfit starter fra fersk egen INITIAL-factoryproof.

Alle seks globale flagg er false under forberedelse og etter lukking. Før en
kvalifisert faktisk teknisk optimizerkjøring må training_enabled og
native_training_enabled være TRUE i dens egen eksakte admission; øvrige fire
forblir FALSE, som eksisterende validate_training_flags/development_validate_flags.
Ingen optimizer-unntaksrute rundt training_enabled=false. Hvert R1/COLD-løp får
egen fryst plan/runtime/CLI-host-preflight/backup/snapshot og engangsadmisjon;
R1 må være avsluttet før COLD. Ingen automatisk MAIN, TEST, Entry/Exit eller handel.

Første senere læringsbudsjett forblir låst til én20727kohortpassering/216steg,
originale takes0..215/batch96/samme AdamW/klipp. Alle5TF vurderes med rad-/målbar-
NLL/Brier, kalibrering/rangering/aktivitet/25målår/spec/masker/UNKNOWN. Egen INITIAL,
frosne priors og autentisert originalPASS1 ved samme216budsjett er referanser.
Aldri1080 som matchet216referanse. Ingen automatisk andre passering/viderefit.

Ekte FINAL1080 er fortsatt M5TRAINFAIL på proper scores. Ny kandidat har kun
bekreftet startbaseline; cold og læring gjenstår. Senere kronologisk generalisering
og økonomisk edge er ikke målt; TEST er forseglet og juni2026 gjenbrukt utviklingsVAL.

## Kvalifisert datagrunnlag og funksjon

- Native OANDA practice/XAU_USD M5 MBA finnes fra 2009 til juni 2026.
  Alle kildeår/TF er skannet. Separat rettet provider-observasjonsreferanse
  har 542 753 høyere-TF-barer og 7 055 789 eksakte feltsammenligninger uten avvik.
- 1 410 restaurerte M5-observasjoner er utenfor vedtatt PAIR_WEEKCLOSED-domene.
  Referansen er ikke innført som modellinput eller ny featurehistorikk.
- 354 550 TRAIN-rader (2021–2025) har null tapte/ekstra rader fra lagret råkilde til
  canonical/CAPTURE. Alle 17 870 ukentlig-grid-fravær er allerede fravær i råsvar;
  ingen priser skal oppdiktes eller gap automatisk klassifiseres som stengt.
- V3 har 1 772 410 modne, kjente aktivitetsceller og 340 umodne haler
  (M5/M15/H1/H4/D1: 1/3/12/48/276). Tvetydig side blir aldri FLAT.
  Originale nominal-/kompletthets-/sourcegap-/kausale ATR-masker beholdes.
- Full fersk V3 INITIAL på 354 550 rader og egen C2-kald replay er kvalifisert.
  Låst COHORT-scoring skiller factoryreferanse, INITIAL og COHORT-prior;
  alle fem TF vurderes med rad-/målbarvekting, kalibrering og 25 tidsblokker.
- Åtte genuine spesialistfamilier og D1/makro samarbeider med M5 som hovedklokke
  og M15/H1/H4/D1-kontekst. M30 trenger egen kontrakt-/nyttevurdering.
- De 18 interne recurrence-/squeeze-prefixfunnene ble avkreftet før faktisk
  konsumhistorikk. Ingen ny inputbit eller gjentatt full replay er begrunnet.

## Fortsatt ubevist

13/3/4-statusen er ikke oppgradert av teknisk logging, dataparitet eller replay.
Historiske V1/V2 FAIL er ikke gjeldende V3-nevnere eller nye V3-læringsresultater.

- 03/07: historisk samme-feed markedskalender/quote-tilgjengelighet og relevant
  source-known/asof er uavklart. Fravær alene beviser ikke markedsstenging.
- 09: relevant publisering/revisjonsvintage for makro er fortsatt uavklart.
  44 av 61 felt er OANDA-prisderivater fra 11 instrumenter; øvrige 17 er
  COT4/Treasury9/VIX2/GLD2. Ingen aktuell OANDA44-lookahead er målt.
  May18 Treasury er kjent 2467 s før første faktiske input; Apr1 før faktisk
  input 2022-04-03T22:05Z er UNKNOWN. Deklarert 2022-04-03T04:00Z er et separat,
  sterkere klokkekrav; begge publiseringspåstander er ubevist.
  Ingen automatisk arkiv-/HTTP-retry.
- 11/12: provider-HLC-observasjon er ikke ubetinget markedskompletthet eller
  representativitet. Nominal klokke og observerte providerbarer er ulike bevis.
- 15/19: V3-læring og senere generalisering er ikke kvalifisert. TRAIN-år med
  whole-TRAIN-statistikk er ikke kronologisk OOF eller uavhengig senere evaluering.

Full kalender/vintage er ikke et universelt hinder for alle lokale tekniske
kontroller. En avgrenset fit trenger egen eksakt admission; læring og senere
generalisering må måles som utfall, ikke antas bevist før første fit.

## Varige kjøre- og oppryddingsgrenser

- Det varige M5/MTF/26-måneders-MBP-målet i `GX1_RULES.md` består.
  Målet er nyttige tosidige prognoser og senere LONG/SHORT med liten MAE før MFE;
  GC/orderbok er utsatt, ikke slettet. Metode: `docs/NATIVE_LEARNING.md`.
  Én tung CURRENT-jobb via `scripts/gx1_capped_run.sh`, lås og eksisterende
  hardware-/hostvakter; frosne kilder/policy under kjøring. Stabile lange
  kjøringer kontrolleres omtrent hvert 15.–30. minutt, ikke minuttvis.
- Ingen TEST-tilpasning, M1-retningsinput/fasit/normalisering/utvalg, GC,
  Entry/Exit, broker/live/paper/ordre/spending/promotion i denne bølgen.
  TEST er forseglet; juni 2026 er gjenbrukt utviklings-VAL.
- Ingen fast tapsgrense/maksimal holdetid eller fjerning av genuine familier/TF.
  Teknisk PASS, alltid FLAT/HOLD og TRAIN-score beviser ikke handelsnytte.
- Alle originale MAIN-/recovery-checkpoints, kvitteringer, inputs og backuper
  beholdes. Intet nytt slettevedtak foreligger.
  `full_project_retention_cleanup_20261120_001` er forbrukt med resterende 0.
  DATA/RUNS ryddes bare av `gx1.scripts.cleanup_gx1_evidence_v1` etter regel 9,
  med fersk dry-run, kanonisk prosjektlås, verifisert eierskap/referanseomfang
  og eksakt godkjent inventar.

## Bevis som åpnes ved konkret behov

E = /home/andre2/GX1_RUNS/GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001.
Policy binder eksakte SHA/originalkvitteringer.

- V3_M5_SIDE_MEAN_INITIAL_ACCEPTANCE/ACTUAL_REVIEW_20261128_001.json:
  faktisk COMPLETE/all26/all6, kilder/F32/stater/egen INITIAL, ingen læring.
- V3_M5_SIDE_MEAN_INITIAL_SOURCE/FINAL_BACKUP_20261128_001.json:
  separate fysiske Mac-backuper; aktuell fullføringsstatus/manifest i policy.
- V3_M5_SIDE_MEAN_COLD_SOURCE_QUALIFICATION_20261128_001.json:
 110eiere/120nye tester/faktiskreference-metadata/0payload-model-CUDA; ingen R1 ennå.
- V3_M5_SIDE_MEAN_COLD_QUALIFICATION_DESIGN_20261128_001.json:
  lukket kildeklargjøring for R1OFF2/COLDON1, ingen ny NN-admisjon.
- V3_M5_SIDE_MEAN_INITIAL_SOURCE_QUALIFICATION/PREFLIGHT_20261128_001.json:
 107eiere/110nye tester/0metadata-model/payload og faktisk host/CLI-preflight.
- V3_M5_PRIMARY_SIDE_MEAN_DESIGN_20261128_003.json:
  enkeltkandidat/låst216budsjett, egen INITIAL/cold kreves før fit.

ROOT /home/andre2/GX1_RUNS/NATIVE_V3_M5_SIDE_MEAN_INITIAL_20261128_001 har
COMPLETE-terminal og er forbrukt. Alle originaler beholdes. Eldre bevis åpnes
bare ved konkret avvik eller ny gatekontroll via policy/Git, aldri for relansering.
