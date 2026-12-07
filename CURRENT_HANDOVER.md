# CURRENT HANDOVER — GX1, 08.12.2026

## Aktivt mål og tilstand

`M5_FIRST_SIDE_CONDITIONAL_DATA_QUALIFIED_NEXT_INITIAL`.
Målet er aktivt og ikke oppnådd: kausale M5-prognoser for senere LONG i oppgang,
SHORT i nedgang og avståelse ved FLAT, med liten preMFE-MAE. Alle åtte genuine
tekniske familier og M15/H1/H4/D1 skal støtte M5. Fysisk PC restartes ved verifisert
helmaskin-tomgang før HVER optimizerjobb, også WARM/COLD. Nullupdate-DATA,
evaluering og INITIAL er ikke trening.

NEXT_RUN_POLICY er eneste statuseier under `current_work.direction_low_adverse_work`;
goal-thread `01a25206-3249-7293-8631-98f004d96d84`. Ingen aktiv/prepared jobb.
Alle seks globale porter er false. Konsumerte engangsplaner relanseres aldri.
Arbeid bare `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`; Mac er lagring.
Start branch/log5, hele GX1_RULES og `bash scripts/gx1_handover.sh --check`.
Bevar33private untracked OOF-planer. BLOCK_DIRTY_WORKTREE/bred
OPEN_QUALIFICATION_REQUIREMENTS er forventet observasjon, aldri launchadmisjon.

E: `/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
Mac: `/Users/andrekildalbakke/GX1_BACKUP/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.

## Målt mangel og én valgt forbedring

Forrige første-treff SCI3694 og frozenJune002 er fullført/konsumert. Juni6024issues:
properloss2,03143%bedre, hazard0,51951%bedre, mark-SSE24,12602%bedre mot egenINITIAL;
76,06%av gevinst fra markleddet. Ingen TEST eller økonomikvalifikasjon.
[Juni](docs/M5_FIRST_HIT_DEV_JUNE_REVIEW_20261207.json).
[A/D-audit](docs/M5_FIRST_HIT_ACTIVITY_DIRECTION_REVIEW_20261207.json) viste
sidekontrast verre47/48DEV-H, men D=0 ved både ingen og begge treff.

Faktisk første-side-audit på354550TRAIN/6024DEV/48H/3refs er fullført utenNN/fit.
Juni-AUC0,49783–0,51338;47/48H bedre enn INITIAL, samlet løft lite. Senere-BOTH
juni-AUC0,47154–0,49994,44/47målbare H verre enn INITIAL. Score var kalender-only
CDF_UP−CDF_DOWN, ikke P(førstUP). Ingen generell dom over alle features/spikes.
[AlleH/strata/blokker](docs/M5_FIRST_HIT_FIRST_SIDE_REVIEW_20261207.json).

Én forbedring: direkte supervisjon av første side på ALLE kjente førsteutfall,
inkludert senere-BOTH.48betingede første-UP-logits5–240min, egen forseglet
`native_m5_first_side_conditional`-task/statistikk/modelidentity. Ordinær maskert
BCE med fast TRAIN-M og NTRAIN/B96-skala; ingen klasse-/horizon-/utilityvekter.
Samme fulle native8familier/5TF/normalisering/seed/kronologiskeB96/AdamW beholdes.
Komponenten predikerer betinget side, ikke aktivitet/FLAT. Ny geometri endrer
RNG-forbruk; sammenligningen isolerer ikke tapet alene.

Kildekomponent består20metoder; integrasjonsfilene149tester og siste scope-lukking
46fokuserte tester. Uendret bestått kilde/tester gjenbrukes med AST-bevis;
ikke gjenta uendrede suiter. Gate-/proveniensfeil er rettet, negative kvitteringer
bevart, uavhengig review består. Ingen nyMLkode trengs for INITIAL.
[Kildebevis](docs/M5_FIRST_SIDE_CONDITIONAL_SOURCE_REVIEW_20261208.json).

## Nytt fullført: ekte DATA-kvalifikasjon

`M5_FIRST_SIDE_CONDITIONAL_DATA_20261207_001`: COMPLETE/QUALIFIED/konsumert1/1/0.
Én capped4G/512M/1tråd-jobb på frystd03ba7492/296eiere. Worker17,419962s,
actualparent18,940134s. Eksakte1NPZ/9arrays/3åpninger/1targetstatfit; null nye
targetarkiv, NN, modellkonstruksjoner, optimizer, normaliseringsfit eller TEST.
Original kompaktledgerb60c74… gjenbrukes. Alle kilde/plan/Q/input/policybokender består.

Alle354550issues/48H beholdes. M=15612859kjente issue-horizonceller:
7813432UP+7799427DOWN, begge klasser ved alle48H. Alle48tellinger er eksaktlike
forrige første-side-audit.3694/3694B96batcher har støtte; hale22rader/996kjente celler.
TRAIN-priorUP0,50030846–0,50062724 uten smoothing/clipping. F64ratio og egenF32
factorylogit føres separat. M er gjentatte celler, ingen uavhengig sampletelling.
Uavhengig JSONreview av seals/hashkjede/aksene/tellinger/priorer/F32/støtte består;
reviewet er ingen ny råarrayreplay.
[DATA-bevis](docs/M5_FIRST_SIDE_CONDITIONAL_DATA_REVIEW_20261208.json).

FysiskSOURCE321/FINAL9 er fullsync/SHA/uavhengig readback-verifisert på separatMac.
Nye SOURCE bevarer eksakte kontrollerbytes45da25de fra faktisk Mac/tmp;
Macadapteren sjekker runtimefilen før import. Gamle arkiver/frosne kjerner urørt.
FINAL inneholder egne7JSON+plan/lukketpolicy, ingenNPZ/PT. Originalpreflight er
bevart; backupadapteren følger faktisk schema/CLI, ingen oppdiktede ekstra tellere.

## Neste konkrete arbeid

Forbered én egen fullTRAIN INITIAL; ingen ny modell-/treningsplan er admitert.
15eksakte inputs:3scopeJSON,7DATArefs,4originale feature-/normaliseringsrefs og
original recipe_reference. Bruk nye DATA-outputrefs/FINAL fra policy. Egen fersk
sourceQ/HEAD, faktiskF32factory, fersk signertCUDA/NVML-runtime og uendrede vakter
kreves. INITIAL:3694B96forwards/354550rader/hale22, null backward/optimizer/statrefit.
Uendret trainer20G/512M/8tråder/1800s; payloadbudsjett12åpninger og5outputs.

Fysisk dekning: featurecache parentFINAL, original FIRST_HIT_DATA_FINAL og
historisk HORIZON_PATH_INITIAL_FINAL for recipe_reference. Gammel FIRST_HIT_INITIAL_FINAL
inneholder ikke riktig recipe_reference. Ny egen DATA_FINAL dekker de nyeJSONene.
Bruk eksisterende scope.reuse og manifestrefs; ingen ny råkopi eller ny DATA-kjøring.

Etter INITIAL kreves egen WARM/COLD/full10 før SCI fra ferskfactory; tekniske
vekter initialiserer aldri SCI. Actualtrening feiler eksplisitt lukket fordi
helmaskin-omstartsruten ikke er kvalifisert mot dagens kilde. Gammel privat helper
ble ikke funnet i avgrenset oppslag. Kvalifiser minste nødvendige protokoll med
feiltilfeller: andreprosjekter/ukjente prosesser/ulest åpentarbeid blokkerer;
aldri force. GPU-idle-powerguard er ikke helmaskin-tomgang. Bekreft fysisk ny
Windowsboot og alle vakter før HVER optimizerjobb;07/19-skjema eller bare WSL-boot
oppfyller ikke alene kravet. Ingen PC-omstart er gjort i nullupdatefasen.

Senere uendret juni måles mot egenINITIAL og gamle rangscore ved alle48H,
inkludert negative funn/senere-BOTH; ingen horizon-/terskelutvalg. Juni er gjenbrukt
utviklings-VAL. TEST er forseglet, bare månedlig forwardjournal etter GX1_RULES uten
refit. Ingen live/paper/broker/ordre/spending/promotion. M1 stengt; GC/MBP/eksternmakro
utsatt i aktiv renTA-profil, D1 beholdes. DATA/RUNS ryddes bare med retention-eier.

## Ubeviste grenser

DATA-PASS er ikke prognoseverdi. Ny modell er ennå ikke konstruert/kjørt/trent.
Nyttig feature-/timeframesamvirke, aktivitet/FLAT, kalibrering, seneregeneralisering
og økonomi er ubevist. Samebarorden/gap/modning som ikke kan bevises forblir UNKNOWN,
aldri gjettet side/FLAT. Kjent ingen0,5ATR-treff er ikke automatisk markedstilstand
FLAT. Horisont er ingen holdetids-/stopregel. Allbar-prisfortegn og første-treff er
ulike sannheter. [Allbar/kildebro](docs/M5_ALL_BAR_TRUTH_ALIGNMENT_REVIEW_20261207.json)
er metadata/AST-bro med354550M5/118207M15/29567H1/7733H4/1290D1TRAIN-barer med kjent
forgjenger, ikke fersk råreplay. Bevar genuinefeatures, kausalitet og alle vakter.
