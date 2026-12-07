# CURRENT HANDOVER — GX1, 08.12.2026

## Aktivt mål og statuseier

`M5_FIRST_SIDE_CONDITIONAL_SOURCE_FOCUSED_PASS_NEXT_DATA_QUALIFICATION`.
Det langsiktige målet er aktivt og ikke oppnådd: nyttige kausale M5-prognoser
for senere LONG i oppgang, SHORT i nedgang og avståelse ved FLAT. Alle genuine
tekniske familier og M15/H1/H4/D1 skal støtte M5. Fysisk PC restartes ved
verifisert tomgang før HVER ny trening; ny Windows-boot og alle vakter bekreftes.
Frossen nulloppdaterings-evaluering er ikke trening.

NEXT_RUN_POLICY er eneste statuseier under
`current_work.direction_low_adverse_work`; goal-thread
`01a25206-3249-7293-8631-98f004d96d84`. Ingen aktiv tung jobb eller modellplan.
Alle seks globale porter er false. Engangsplaner relanseres aldri.

Arbeidssted er bare `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
Mac er lagring. Start branch/log5, hele GX1_RULES og
`bash scripts/gx1_handover.sh --check`. Bevar de33private untracked OOF-planene.
BLOCK_DIRTY_WORKTREE/bred OPEN_QUALIFICATION_REQUIREMENTS er forventet
observasjon, aldri en launchadmisjon. Ikke gjenta gamle uendrede kontroller.
Evidensrot E: `/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
Mac: `/Users/andrekildalbakke/GX1_BACKUP/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.

## Fullført: første-treff TRAIN og frossen juni

Egen SCI ble trent fra fersk factory på alle354550TRAIN-issues2021–25,
3694updates. Egen INITIAL/WARM/COLD/full10-kaldreplay er kvalifisert og forbrukt;
tekniske initializervekter ble ikke brukt til SCI. TRAIN-properloss forbedret
2,8324%, hazard-NLL0,90505%, normalisert mark-SSE21,95802%. Dette er fittedTRAIN.
[TRAIN-bevis](docs/M5_FIRST_HIT_NATIVE_TRAINING_REVIEW_20261207.json).

Ny frozen002 er COMPLETE/exit0, forbrukt1/1/0. Alle6024June2026-issues,
63B96-forwards/hale72, én modell-only restore fra egen SCI-FINAL003694.
Worker58,364150s; actualparent66,196363s. Null optimizer/backward/refit/statfit,
null nye checkpoint, ingen TEST. Full10/RNG/modes, kilde/plan/Q/input/policy-
bokender og alle48horisonter/begge sider er kontrollert.

| Juni, samme DEV-kohorter/egen2N12048 | Egen INITIAL-F32 | Sluttmodell |
|---|---:|---:|
| Proper objective |2,394816716109067|2,346167698680103|
| Hazard-NLL |27004,8299508668|26864,5366159831|
| Normalisert mark-SSE |3695,8436896306|2804,1836354295|

Forbedring2,03143%/0,51951%/24,12602%. Hazard56/96bedre,40verre;
mark178/192bedre,14verre. DOWN har32/48verre hazardceller, UP8/48.
Alle celler beholdes. Omtrent76,06% av totalgevinst er markleddet.
[Juni integrert alle48H](docs/M5_FIRST_HIT_DEV_JUNE_REVIEW_20261207.json).
Uavhengig review gjenskapte referanse-NLL fra frosne prior/factory og DEV-tellinger
uten avvik; ingen råpayload/nyNN ble brukt til review.

Fysisk SOURCE356 og FINAL15 er fullsync/SHA/uavhengig readback-verifisert på
separatMac. Et separat fysisk2medlemmers SOURCE_ADMIT_REPAIR001 bevarer
rettet privat admiter og inversjonsbevis; originalSOURCE og feilet admiter er
urørt. Eksakte refs/SHA står i policy og integrertreview. frozen001 er fortsatt
FAILED_CONSUMED; ingen juni-score eller prosess fra001 er ommerket.

## Fullført: skille aktivitet fra sidekontrast

A/Daudit001 er COMPLETE/exit0 og forbrukt1/1/0. Alle354550TRAIN- og6024DEV-issues,
alle48H og3refs er kontrollert på samme dobbeltside-known-kohort perH. Null NN/
modellimport/fit. Eksakte4NPZ/26arrays/8SHA/12åpninger; parent235,837048s.
CDF brukte bare erklært kausal ukeklokke. FysiskSOURCE322/FINAL5 er fullsync/
SHA/uavhengig readback-verifisert på separatMac. 24fokuserte CPU-tester består;
parent-inputmapping og direkte firewall-eier ble rettet før test/kildefrys.

| Bedre enn egenINITIAL, av48H | TRAIN | JuniDEV |
|---|---:|---:|
| MarginalBrier |48|27|
| Aktivitet A |48|33|
| Sidekontrast D |11|1|

D er punktmessig verre ved37/48TRAIN og47/48DEV. All-H/common-cell-vektet
D-MSE er0,00754%verre påTRAIN og0,35542%verre påDEV; aktivitet er2,56950% og
1,25888%bedre. Dette er beskrivende gjentatte horizon/issueceller, ingenCI.
1553TRAIN-/26DEV-UTCdager og262/5ukeblokker lukker nøyaktig i tellere og innen
F64-grense for feil. Uavhengig JSONreview av hashkjede/cohort/algebra består.
[Alle48H/refs/blokker](docs/M5_FIRST_HIT_ACTIVITY_DIRECTION_REVIEW_20261207.json).

Viktig avgrensning: D=(YU−YD)/2 er0 både ved begge treff og ingen treff.
Ved240min er begge observert på272642/330422TRAIN-commonknown og4619/5578DEV.
Store gyldige spikes i begge retninger kanselleres derfor i denne kontrasten.
Resultatet kvalifiserer ikke stabil sidekontrast, men er heller ingen full dom
over markedsretning, første treffrekkefølge, alle spike-muligheter eller signal.
Riktig neste kontroll skal bevare denne forskjellen før ny modell/loss velges.

## Kontrollerte feil og grenser

Runtimefeilen i001 ble rettet med kun korrekt komplett plan.metadata.runtime
som restoreargument. Tre reelle schema-tester og tidligere32metoder/51subtester
ble gjenbrukt. Nye v021-backupvakter er kvalifisert som fire unike metoder etter
bevarte konkrete Mac-hook-/testfixture-rettelser; ingen modellmatematikk endret.

Første002-preflight stoppet før payload ved telemetritimeout. Ny signert/NVML-
kontroll og ny preflight bestod eksakt200W uten endret tjeneste eller vakter.
Privat opptakshjelper hadde én gammel launcher001-reference; den stoppet før
admisjon/CLAIM. Korrigert helper003 krever originalSOURCE for alle runtime-
avhengigheter og separat fysiskaddendum for egne bytes; uavhengig review består.
En avslutningsstatus ble rettet til backupgatens eksakte lukkede status før
FINAL; ingen actualNN-kjøring ble gjentatt. Originale feilbevis bevares.

Juni er gjenbrukt utviklings-VAL. Propergevinst beviser ikke selektiv sideretning,
FLAT-kvalitet, ubetinget kalibrering, indikatorers merverdi eller handelsøkonomi.
Ved240min har kilde-fullpath5086kjente/938ukjente av6024; det er ikke automatisk
hendelses-UNKNOWN etter et tidligere kjent treff. UNKNOWN beholdes.

## Mål-/inputbetydning og fasit

Én kausalt lukket issue-M5-WilderATR14 og issue-close gir samme0,5ATR-grense
på begge sider gjennom alle48horisonter5–240min. Close-retur kansellerer ikke
high/low-treff. Beregningshorisonten er ingen holdetids- eller stopregel.
Mark-L/U er konservative OHLC-grenser for motbevegelse før første treff.
Separate marginaler tillater begge sider; ingen ubevist uavhengighet eller
unik felles FLAT-sannsynlighet antas. Ingen0,5-treff innenH er ikke automatisk
lokal markedstilstand FLAT. D1 er inputkontekst, ikke et eget dagsmål i H48.

Alle åtte genuine tekniske familier og fulle native M5/M15/H1/H4/D1-sekvenser
beholdes. GC/MBP og eksternmakro er utsatt. Kilde-/gradientkontakt beviser ikke
prediktiv merverdi eller nyttig samvirke. Metoden står i docs/NATIVE_LEARNING.md.
[Allbar-fasit/kildebro](docs/M5_ALL_BAR_TRUTH_ALIGNMENT_REVIEW_20261207.json):
TRAIN2021–25 har354550M5/118207M15/29567H1/7733H4/1290D1-barer, alle med kjent
forgjenger og bevarte årsskifter. Dette er metadata-/kildebro, ingen fersk råreplay.
Rå åpning-/sluttfortegn per observerte TF-bar er separat fra første-treff- og
FLAT-fasit. Alle barer med kjent forgjenger skal ha slike sanne prisfakta;
ukjent kilde/orden/målmodning fylles aldri som gjettet side eller FLAT.

## Fullført: faktisk første treffside

Første-side-audit001 er COMPLETE/exit0 og forbrukt1/1/0. Alle354550TRAIN- og
6024DEV-issues/48H/3refs, kalender-only CDF_UP−CDF_DOWN som rangeringsscore.
Actualparent190,983208s, null NN/modellimport/fit; eksakte4NPZ/26arrays/8SHA/
12åpninger. FysiskSOURCE322/FINAL5 er fullsync/SHA/uavhengig readback-verifisert
på separatMac.9nye fokuserte metoder består;24uendrede tester og tidligere
CDF-/IO-/metadatakjerner gjenbrukes med AST-bevis. Uavhengig kilde- og JSONreview
lukker tellere, strata, dag/uke og konservative prehit-MAE-bounds.
[Alle48H/refs/strata/blokker](docs/M5_FIRST_HIT_FIRST_SIDE_REVIEW_20261207.json).

| Første-side-AUC | TRAIN | JuniDEV |
|---|---:|---:|
| Samlet spenn alle48H |0,50619–0,51395|0,49783–0,51338|
| Bedre enn egenINITIAL |48/48|47/48|
| Senere begge treff, AUC-spenn |0,48969–0,50355|0,47154–0,49994|
| Senere begge, bedre/verre enn INITIAL |18/29|3/44|

Samlet rangløft er lite, og senere-BOTH-rekkefølge er svak. Juni har26dager/
5uker: ved5min er10/1/15dager bedre/lik/verre; ved60min16/0/10 og240min19/0/7.
Alle5uker er bedre ved60/240min, bare2av5ved5min. Gjentatte blokker/horisonter
er ikke uavhengige tester. Ingen kilde eller features er generelt dømt uten signal.

Første side er kjent bare når motsatt kjent prefix dekker det tidligere treffet.
Treff i samme M5-bar har ukjent intern orden; ukjente gap forblir UNKNOWN. Kjent
ingen treff er separat, aldri automatisk FLAT. Senere-begge og prehit-MAE er
beskrivende fasitgrupper, aldri framtidsfilter eller input. Score er ikke
P(førstUP); ingen cross-side-uavhengighet er antatt.

## Neste konkrete arbeid

Én valgt forbedring: direkte supervisjon av første side på ALLE identifiserte
første-side-utfall, inkludert senere-begge.48betingede første-UP-sannsynligheter
ved5–240min får egen forseglet task/statistikk/modelidentity. Bruk ordinær
maskert BCE med fast fullTRAIN-denominator, ingen utility-/klasse-/horizonvekter.
Samme fulle native8familier/5TF, normalisering, kronologiskB96, seed og AdamW
beholdes. Denne komponenten predikerer betinget side, ikke aktivitet/FLAT.

Minste nødvendige endring er ny sidefasit/tap/readout i eksisterende eiere;
bevar fungerende marginal-hazard/marktask og alle konsumertplaner. Ny fersk
fullTRAIN INITIAL og egen mekanikk/full10-kaldreplay kreves før SCI. Fysisk PC
restartes ved verifisert tomgang før HVER jobb med optimizeroppdateringer.
Ny source-only scope og avgrenset integrasjonsscope er registrert i policy;
bare kildearbeid og syntetiskeCPU-
kontroller er åpnet. Ingen ekte payload/NN eller actualmodell-/treningsplan er admitert. Ikke gjenta fullførte auditer.
Egen første-side-fasit/task/statistikk/readout/tap er implementert.20fokuserte
metoder består (11nye og9delt-fasit); uendret gammel kilde/tester gjenbrukes
med AST-bevis. Uavhengig review består. Integrasjon i eksisterende study/
execution er nå rettet og fokusert kvalifisert:149tester i de to berørte filene
består; siste parent-/reuse-scope-lukking består46fokuserte tester. Tidligere20
modell-/fasitmetoder gjenbrukes uendret. Tallene er ikke uavhengige forsøk.
Uavhengig review av eksakte bytes består. Første3historiske source-/prefixfeil
og alle kvitteringer bevares. Konkrete gatehull er rettet: kryss-task-schemaalias,
original feature-/normaliseringsbinding, eksakt DATA-kernelgrense, claimlenker,
delt AUC-eier og deklarerte parent/reuse-JSON-inputs med SOURCE/bokender.
Gamle livekildesperrer og originale produsenthashes er bevart.

Ingen ekte nydata-/modelljobb er kjørt eller admitert. Neste steg er én eksakt
ny DATA-sourceQ/plan og ekte kjent/ukjent-fasit, masker, støtte og priorer fra
eksisterende kompaktledger. Ingen ny råkilde eller targetNPZ skal produseres.
Deretter egen fullTRAIN INITIAL, egen WARM/COLD/full10 og SCI fra ferskfactory.
Actualtrening feiler eksplisitt lukket inntil fysisk omstartsrute er kvalifisert.
[Komponentkvalifikasjon](docs/M5_FIRST_SIDE_CONDITIONAL_SOURCE_REVIEW_20261208.json).

Eksisterende omstartsprecheck er bundet til eldre kilde, og eksakt privat helper
ble ikke funnet i avgrenset kilde-/sesjonsoppslag. Kvalifiser minste nødvendige
gjenbruk av eksisterende protokoll/vakter før neste trening; fysisk nyWindowsboot og alle vakter må
bekreftes. Tidligere07/19-skjema oppfyller ikke alene kravet før hver trening.
Senere uendret juni sammenlignes mot kandidatens egenINITIAL og gamle rangscore;
ingen horisontvalg eller terskelsøk basert på resultatet.

TEST, M1, live/paper, broker/ordre/spending/promotion er fortsatt stengt.
DATA/RUNS ryddes bare med retention-eier. Ingen sletting eller PC-omstart var
nødvendig i nulloppdateringskontrollene. Målet er aktivt og ikke oppnådd.
