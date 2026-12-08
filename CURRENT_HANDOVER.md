# CURRENT HANDOVER — GX1, 08.12.2026

## Aktivt mål og tilstand

`M5_FIRST_SIDE_CONDITIONAL_IDLE_PROTOCOL_QUALIFIED_NEXT_WARM`.
Målet er aktivt og ikke oppnådd: kausale M5-prognoser for senere LONG i oppgang,
SHORT i nedgang og avståelse ved FLAT, med liten preMFE-MAE. Alle åtte genuine
tekniske familier og M15/H1/H4/D1 skal støtte M5. Fysisk PC restartes ved verifisert
helmaskin-tomgang før HVER optimizerjobb, også WARM/COLD. Nullupdate-DATA,
evaluering og INITIAL er ikke trening.

NEXT_RUN_POLICY er eneste statuseier under `current_work.direction_low_adverse_work`;
goal-thread `01a25206-3249-7293-8631-98f004d96d84`. Ingen aktiv eller klargjort jobb. DATA og INITIAL er fullført, kvalifisert og konsumert.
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

## Neste konkrete arbeid

Kvalifiser minste nødvendige helmaskin-tomgangs- og fysisk omstartsprotokoll med
feiltilfeller, deretter egen WARM/COLD/full10 før én SCI fra ferskfactory.
Tekniske vekter initialiserer aldri SCI. Actualtrening feiler fortsatt eksplisitt
lukket uten kvalifisert engangs-omstartskvittering. Ny executionguard består25nye
syntetiske tester;14uendrede legacytester gjenbrukes. Modell/target/worker/capped
er urørt. Nytestfixtures Path/str-feil er rettet; originalfeilen bevares.
[Operasjonelt kildebevis](docs/M5_FIRST_SIDE_PHYSICAL_REBOOT_SOURCE_REVIEW_20261208.json).
Korrigert privatadaptere700 består26syntetiske grupper og uavhengig kilde-review:
fersk innsamling under dispatch-lås, fersk pre-ref i INTENT/dispatch, kanoniskUTC
og full runtime/type-kontroll. Rootverify må bruke `dispatch.pre_inspection`.
[Adapter/aktuell inspeksjon](docs/M5_FIRST_SIDE_PHYSICAL_REBOOT_ADAPTER_REVIEW_20261208.json).
Inventar004 på frystcollector2a47 er COMPLETE/0lesefeil/0ukjente/0aktivearbeidslaster,
39Linuxprosesser/toidleprompts, eksakténHCS-VM eierWSL og full gjesteprosessdekning.
[Nyeste protokollbevis](docs/M5_FIRST_SIDE_HOST_IDLE_PROTOCOL_REVIEW_20261208.json).
Nativeimage/SCM/signatur/registreringsbevis avklarer de målte Windows-rollene.
47queuede signerte OS-actionmaler og to eksakte COM-registreringer kontrolleres med
ferske AdminGetInstances(0). Trailingfolder-feilen er målt/rettet; null instanser
ved beggeCOM-probene. COM-binæridentitet/nytte er fortsatt uavklart, ikke aktivejobber.
Tre kernelroller følger av målte Session0/System4-parent/identitet; vmmemWSL og
Cowork kvalifiseres bare med eksaktWSL/HCS-eier og fullgjestedekning. Alle nye,
endrede eller uavklarte arbeidslaster blokkerer. Ready/Disabled er ikke utførelse.

Tolv rene negative bindingstester består på faktiske PowerShell-funksjoner; første
fixture-scopefeil er bevart. Adapterens26grupper og guardens25nye/14legacy gjenbrukes.
Windows lange kommandotekst bruker målt stdin/gzip-overføring; ingen lange encodedargs.
Ingen faktisk PC-omstart, WARM-plan eller optimizerjobb er utført/admitert ennå.
Inventar004 er tidsavgrenset observasjon, ikke framtidig dispatchklarering.

Neste: kjør kun egen WARM-kildeQ før fysiskomstart. Metadatakompilatora2a0 har
rettet de to målte feltene (INITIAL_PLAN.metadata.runtime og3ps1eiere); øvrig
plan/spec/17inputs/2oppdateringer er uendret. EtterQ: verifisert fysiskbevaring,
fersk helmaskin-kontroll under lås, én `shutdown.exe /r /t 0`, nyWindowsBootId/
bootevent/UTC og nyWSLUUID. Deretter ferskpostinspeksjon, runtime/signert200W,
WARM-plan+runtimeproof, preflight/fysiskSOURCE/engangsadmisjon. WARM-arkivene er
kildevurdert, ikke kjørt: pack4f611574/Maccb22a449, FINAL9; frosne kjerner beholdt.
Ingen force/prosessdrap eller gammel engangsplan relanseres. Før HVER optimizerjobb,
også COLD/SCI, kreves egen ny fysisk oppstart. Alle grenser og TEST-seglet beholdes.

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

DATA/INITIAL-PASS er ikke prognoseverdi. Ny modell er kjørt utrent, aldri trent.
Nyttig feature-/timeframesamvirke, aktivitet/FLAT, kalibrering, seneregeneralisering
og økonomi er ubevist. Samebarorden/gap/modning som ikke kan bevises forblir UNKNOWN,
aldri gjettet side/FLAT. Kjent ingen0,5ATR-treff er ikke automatisk markedstilstand
FLAT. Horisont er ingen holdetids-/stopregel. Allbar-prisfortegn og første-treff er
ulike sannheter. [Allbar/kildebro](docs/M5_ALL_BAR_TRUTH_ALIGNMENT_REVIEW_20261207.json)
er metadata/AST-bro med354550M5/118207M15/29567H1/7733H4/1290D1TRAIN-barer med kjent
forgjenger, ikke fersk råreplay. Bevar genuinefeatures, kausalitet og alle vakter.
