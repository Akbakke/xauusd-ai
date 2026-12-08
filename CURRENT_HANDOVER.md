# CURRENT HANDOVER — GX1, 08.12.2026

## Aktivt mål og tilstand

`M5_FIRST_SIDE_CONDITIONAL_FROZEN_JUNE_SOURCE_QUALIFIED_METADATA_PREPARATION`.
Målet er aktivt og ikke oppnådd: kausale M5-prognoser for senere LONG i oppgang,
SHORT i nedgang og avståelse ved FLAT, med liten preMFE-MAE. Alle åtte genuine
tekniske familier og M15/H1/H4/D1 skal støtte M5. Fysisk PC restartes ved verifisert
helmaskin-tomgang før HVER optimizerjobb, også WARM/COLD. Nullupdate-DATA,
evaluering og INITIAL er ikke trening.

NEXT_RUN_POLICY er eneste statuseier under `current_work.direction_low_adverse_work`;
goal-thread `01a25206-3249-7293-8631-98f004d96d84`. SCI er fullført/kvalifisert/konsumert; ingen aktiv ellerklargjortjobb. DATA, INITIAL, WARM og COLD
er fullført, kvalifisert og konsumert.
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

## Nytt fullført: egen INITIAL

`M5_FIRST_SIDE_CONDITIONAL_INITIAL_20261207_001`: COMPLETE/QUALIFIED/konsumert1/1/0.
Fryst0c084ec57/296kildeeiere,15eksakte inputs.3694B96forwards/354550rader/hale22;
null backward, optimizer, targetstat-/normaliseringsrefit eller TEST. Actualparent
1331,894019s, worker1323,873042s. Alle kilde/input/policy/plan/Q-bokender består.
FaktiskeF32factorylogits er eksaktlike på hver forward; state/RNG/modi urørt.

ProperBCE0,6931467753598762 på M15612859 kjente celler. Alle48H har AUC0,5 ved
egenINITIAL og konstant TRAIN-F64-referanse. Dette er en utrent startreferanse.
EgenINITIAL.pt203c0ad7… og prediksjonsarkiv1e425b5b… er disk-roundtrip-verifisert.
FysiskSOURCE341/FINAL7 er fullsync/SHA/uavhengig readback-verifisert på separatMac.
Guard avsluttet rent:837samples, GPUcore62C/minne70C/185,79W, CPU46C;
minste hostavailable57,43GB. Trainer20G/512M/8tråder, signert200W beholdt.
Uavhengig JSON-/closedformkontroll består; ingen ny PT/NPZ-replay i reviewet.
[INITIAL-bevis](docs/M5_FIRST_SIDE_CONDITIONAL_INITIAL_REVIEW_20261208.json).

Originale metadatafeil er bevart: telemetritimeout, deretter seks blokkerte NumBa-
cacheprober. Separat recovery med ekstern cache verifiserte uendrede Q/plan,
296kilder/15inputs og målte null payload/NN/prosjektskriving; den ommerker ikke
original compiler til PASS. Første preflight-recorder leste feil stdout fordi
worker bruker skjult trainerlogg; fersk preflight002 fanget riktig JSON og
uendret policy. Begge negative kvitteringer bevares. Ingen modellendring var nødvendig.

## Nytt fullført: WARM etter fysisk PC-omstart

`M5_FIRST_SIDE_CONDITIONAL_WARM_20261207_001`: COMPLETE/QUALIFIED/konsumert1/1/0.
Frystab7c1540b/296eiere, egenQf16daeb0 og plan4c69fb69. Actualparent53,990471s,
worker45,657494s. Eksakt2optimizerupdates/3forwards214rader/3backwards/én direkte
lossgradientprobe, ingen modellrestore/refit/SCORE/DEV/TEST. Egenfactory er eksakt
lik egenINITIAL; alle kilde/policy/input/plan/Q-bokender består. Alle seks porter
ble lukket ved terminal. Ingen gammel WARM-plan kan relanseres.

Første96rader/4214kjente celler: skalertloss0,6908750856337318. Siste22/996kjente:
0,1632113282236655. FastnominalB96/TRAIN-M15612859 beholdes også i halen; dette er
ulike batcher, ingen påvist læringsgevinst. Alle48 direkte kjente gradientkoordinater
er endelige/ikke-null, utenforstøtte eksaktnull.36trainablerøtter har endelig/ikke-null
gradient, aggregateencoderL2=0,004219611881389676. Fellesrøtter isolerer ikke nytte
perfeature/familie/TF. Begge egne checkpointkvitteringer har alle10state/RNG-felt.
Uavhengig JSON-/aritmetikkreview består; ingen ny PT/NPZ-replay i reviewet.
[WARM og omstartsbevis](docs/M5_FIRST_SIDE_CONDITIONAL_WARM_REVIEW_20261208.json).

FysiskSOURCE369/FINAL9 er F_FULLFSYNC/SHA/uavhengig readback-verifisert på separatMac;
FINAL bevarer begge egnePT/full10kvitteringer. Guard33samples/exit0: GPUcore47C,
minne48C/163,7W/9731MiB, CPU39C/29,10W, minstehostavailable57,10GB. Signert200W,
20G/512M/8tråder og alle eksisterende maskinvaregrenser er beholdt.

Fysiskomstart1 boot8→9 ble aldri treningsklarering: PackageKit var verifisert
fraværende etterboot, AppXSvc/Codex krevde målte eksakte SCM/signatur/tomgangsbevis.
Minste collectorrettelser og19feiltilfeller/7bindinger består; PID0-selektormangel
ble målt/rettet med11nye rene tilfeller. Originale kilder/negativekvitteringer bevares.
Windows Update ble observert og fikk fullføre; ingenforce/service-stop/prosessdrap.
NyQ/collector krevde nyfysiskomstart2 boot9→10, nyWindowsUTC/bootevent/WSLUUID.
Oppstartstjenester avsluttet utenkildeendring; ferskpost004 er COMPLETE/0ukjente/
0aktive/0lesefeil. Kvalifisert8fad11d6 binder egenplan og eksakt dispatch.pre50ea3f91.
Begge omstartsnavnerom er konsumert; aldri redispatch. Telemetritimeout førplan
og Mac/tmp-argumentfeil førtransfer bevares; uendret metadataretry og kanonisk
/private/tmp-argument består. Ingen nyMLkode var nødvendig.

## Nytt fullført: COLD/full10 etter ny fysisk omstart

`M5_FIRST_SIDE_CONDITIONAL_COLD_20261207_001`: COMPLETE/QUALIFIED/konsumert1/1/0.
Frystdaf60bd7a/296eiere, egenQc0e4b2e9 og planadcc7338. Parent49,059786s,
worker41,081969s. Énload/restore av egenWARM-CURSOR001, én tail22-update/forward/
backward på kanoniskbatch3693; nøyaktig13payloadopens og ingen refit/DEV/TEST.
Alle kilde/policy/input/plan/Q-bokender består; alle seksporter er lukket.

Actualworker viser ferskprosess, full10_bitexact og outside_bitexact mot egen
WARM-REFERENCE_CURSOR002. Alle10felt inkludert RNG matcher; gjenopprettetførstesteg
ognyhalen er eksaktlikeWARM sine2steg. Tail996kjente celler/NLL689,9640774413926 gir
loss0,1632113282236655 medfastB96/TRAIN-M15612859. Replaykvitteringens plan er WARM-
opprinnelsen somcheckpointkontrakten krever; nyCOLDparent/boot er separatbevist.
ContainerSHA er ulik, logiskstate erlik. Uavhengig27JSON/hash-/aritmetikkreview består;
ingen nycheckpointreplay ireviewet. [COLD-bevis](docs/M5_FIRST_SIDE_CONDITIONAL_COLD_REVIEW_20261208.json).

FysiskSOURCE378/FINAL7 er F_FULLFSYNC/SHA/uavhengigreadback-verifisert på separatMac.
Ferskpre008/POST006 består COMPLETE/0ukjente/0aktive/0lesefeil/ingenupdater. Ettnonforce-
rebootRUN001 gavboot10→11, nyWindowsUTC/bootevent/WSLUUID; omstart7ce1172e er konsumert.
Transienttimedated fikk15min tilåavslutte utenkildeendring. Førstemetadataeffektquery
3f384f42timeoutet, uendretmetadataretry13b0ace6 består; beggeoriginalerbevares.
Eksakte23inputs, compiler451b45ef, fireadaptere oguendredefrosnearkivkjerner består.
IngenMLkode bleendret. NyeSCIforberedelser endrerikkeWARM/COLD-originaler.

## Nytt fullført: én full SCI-fit

`M5_FIRST_SIDE_CONDITIONAL_SCI_20261207_001`: COMPLETE/QUALIFIED/konsumert1/1/0.
Fryst144eba514/296eiere, Qb9fd9876/plan d02f04ac. Parent5398,455219s/worker5389,884037s,
exit0. Ferskfactory er eksakt egenINITIAL, nulltekniske/andrecheckpointloads/restores.
Alle3694kronologiskeupdates/B96/hale22,7388forwards709100rader,15checkpoints og34outputs
består; énfullTRAIN-pass ogénfullTRAIN-readout. Nullrefit/EMA/HPO/M1/GC/TEST.
Alle kilde/input/policy/plan/Q-bokender består; alle seksporter erlukket.

Hele354550TRAIN-barer fra2021-01-03T23:05Z tilfør2026-01-01 er med. Alle48horisonter/
M15612859kjente issue-horizonceller og1405541ukjente/nohit/ordreuløste celler beholdes.
M erikkeuavhengige samples. ActualTRAIN-NLL0,6927594143232144 motegenINITIAL
0,6931467753598762:0,0558844%relativgevinst. AUC0,51388995–0,51833145 mot0,5; globalBrier
0,249806216 mot0,249999797. Alle48bedre påsammeTRAIN-koorter, menliteutslag ogingen
påvistsenereverdi. Uavhengig45JSON/hash-/aritmetikkreview består; råmodell erikke
replayet avrevieweren. [SCI-bevis](docs/M5_FIRST_SIDE_CONDITIONAL_SCI_REVIEW_20261208.json).

FysiskSOURCE390/FINAL36 er F_FULLFSYNC/SHA/uavhengigreadback-verifisert påseparatMac;
alle15egnePT/full10kvitteringer ogTRAIN_FINAL.npz bevart. Guard3406samples/exit0:
GPUcore63C/minne72C/196,95W/9780MiB, CPU49C/43,40W, minstehostavailable55,47GB.
Signert200W/20G/512M/8tråder ogsamtligevakter erbeholdt. Nyfysiskomstartboot11→12
varverifisert førSCI, omstart0337f8e1 erkonsumert. Timedated/ClipSVC fikkstabilisere
utenkildeendring; telemetritimeout oguendretmetadataretry eroriginalbevart.
Allefireomstartsnavnerom ogallefemDATA/INITIAL/WARM/COLD/SCI-planer erkonsumert.
Ingenrelansering. Modellenpredikererbetingetførsteside, ikkeaktivitet/FLAT/økonomi.

## Neste konkrete arbeid

Egenfrystjuni2026-evaluering, alle6024issues/48H/senereBOTH/UNKNOWN beholdes; ingen
fit/refit/terskel-/horisontutvalg. TRAINnorm/prior/alle genuinefeatures/5TF gjenbrukes.
EgenFINAL003694 er påforhånd valgt, aldribestecheckpointutvalg. GammelJune002 er
konsumert/urørt ogkanikkecheckpoint-swappes: guard/worker binderførste-treff-hazard/
markmodell oggammelscope. EksisterendeTRAIN-bundnefirst_side_scores kanikke ommerkes
tilDEV. Minsteførstesideadapter/scopedguard trengs, meduendretbinary_summary/exact_auc
ogdenalleredekvalifisertejunicachen/targets/provider/full10auth. Ingennymaterialisering.
NySCI-læring/ONLINEfunksjon ellerHPO erikkevedtatt; model/target/training beholdes.
EvalueringtrengerikkenyPC-omstart; ingenoptimizer. SourceScope erpublisert for2eksisterendeevalfiler+2tester ogprivatkernel5856531e;
Nytt, ubrukt studienavn M5_FIRST_HIT_DEV_JUNE_FROZEN_20261208_003 bruker en distinkt
first_side-modell, schema og scope. Ingenmodellalias/oldJune002-swap. Capped91425693
forblirbyteuendret. Plan/admisjon/NN-eval finnesikkeennå; SourceScope girbare
kilde-/fokusertsyntetiskCPU-testautorisasjon.
Toevalfiler+tester erkvalifisert: contractf86b277d/workerf9dcfb29, testb779295d/df1698eb.
29gamlefunksjoner permodul erAST-like etterfjerning avbareénstrengdispatchprefix;
capped/model/targets/TRAIN-worker og292andreeiere erbyteuendret. Root00283b7f2aa
består40metoder (15nye/25gamle, subcasesikkeuavhengige). Root0014a318915 bevares:
togamlepositivefixtures traffkonsumertemapper; barefixture bruker nåekteTempDirectory.
Productionguard ersamme. [Kildebevis](docs/M5_FIRST_SIDE_CONDITIONAL_DEV_JUNE_SOURCE_REVIEW_20261208.json).
Privatkernel5856531e ogsaved-outputCPUaudit53c5cfcd erkildevurdert, ikkeNN/auditkjørt.
Eneprediksjonsartefakten skalderetterscores eksplisittpåsenereBOTH/alle48/dager/uker,
ingenekstraforwards ellerutvalg. Model/targets/training ogONLINEfunksjon eruendret;
ingenfreshINITIAL nødvendigforevaluering. Metadata/plan/fysiskSOURCE/admisjongjenstår.

Gjenbruk fullført DATA/INITIAL, inputs, fysisk dekning og uendrede beståtte tester.
Bare konkret execution-/omstartsblokkering rettes nå; ingen ny MLdesign eller HPO.
Fysisk originaldekning: featurecache parentFINAL, FIRST_HIT_DATA_FINAL,
historisk HORIZON_PATH_INITIAL_FINAL for recipe_reference og egenDATA_FINAL.

Senere uendret juni måles mot egenINITIAL og gamle rangscore ved alle48H,
inkludert negative funn/senere-BOTH; ingen horizon-/terskelutvalg. Juni er gjenbrukt
utviklings-VAL. TEST er forseglet, bare månedlig forwardjournal etter GX1_RULES uten
refit. Ingen live/paper/broker/ordre/spending/promotion. M1 stengt; GC/MBP/eksternmakro
utsatt i aktiv renTA-profil, D1 beholdes. DATA/RUNS ryddes bare med retention-eier.

## Ubeviste grenser

DATA/INITIAL/WARM/COLD/SCI-TRAIN-PASS er ikke prognoseverdi. Énvitenskapeligfit erfullført,
senerejuniverdi ogøkonomi erfortsattubevist.
Nyttig feature-/timeframesamvirke, aktivitet/FLAT, kalibrering, seneregeneralisering
og økonomi er ubevist. Samebarorden/gap/modning som ikke kan bevises forblir UNKNOWN,
aldri gjettet side/FLAT. Kjent ingen0,5ATR-treff er ikke automatisk markedstilstand
FLAT. Horisont er ingen holdetids-/stopregel. Allbar-prisfortegn og første-treff er
ulike sannheter. [Allbar/kildebro](docs/M5_ALL_BAR_TRUTH_ALIGNMENT_REVIEW_20261207.json)
er metadata/AST-bro med354550M5/118207M15/29567H1/7733H4/1290D1TRAIN-barer med kjent
forgjenger, ikke fersk råreplay. Bevar genuinefeatures, kausalitet og alle vakter.
