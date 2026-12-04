# CURRENT HANDOVER — GX1, 04.12.2026

## Start her

Eneste arbeidsrepo er `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
Mac og andre worktrees er lagring. Start med branch/log, les GX1_RULES.md helt,
kjør `bash scripts/gx1_handover.sh --check`, og les aktuelle policyfelt.
Terminalkvitteringer og prosesser overstyrer prosa. NEXT_RUN_POLICY eier arbeidsstatus.

Status: H4_LINEAR_PUBLISHER_FIX_SOURCE_QUALIFIED.
Bruker bestilte04.12 mål og gjennomføring av den avgrensede tidskontrollen. Den er
fullført og kontrollert. Bruker har deretter bestilt én regularisert lineær kontroll.
Ny H4_LINEAR_CONTROL_DESIGN_001.json er adoptert for kildeforberedelse, ikke kjøring.
Alle seks globale treningsporter er false; ingen aktiv eller forberedt plan. Kildebølge `5f0874fff` er pushet; senere commit inneholder sluttstatus.

Bevar33utrackede `configs/research/NATIVE_TA_OOF_*`. De forklarer generisk
BLOCK_DIRTY_WORKTREE; OPEN_QUALIFICATION_REQUIREMENTS består. Ingen universell main-fit-PASS.
Prosjektmålet er fortsatt uoppnådd: meningsfulle OPP/NED-bevegelser med liten konservativ
preMFE-MAE fra minutter til timer/dager, som grunnlag for senere handler.

## Ny lineær kontroll — INITIAL ferdig, teknisk publiseringsfeil

INITIAL_20261204_001 er COMPLETE:364 viewbatcher/34926 rader/0 fits,311,416s;
state og to diskreadbacks bestod, null-INITIAL holdt atskilt fra priorinitial.
Det tekniske110-utvalget har UP45/DOWN11/UNRES54. SOURCE/FINAL er verifisert.
WARM_20261204_001 er FAILED_CONSUMED og fysisk FINAL-bevart. Ingen CONTROL/mainfit.
Ved FIT_SCORE-publisering traff tilfeldig stagingnonce muo0t_m1 den uendrede
M1-vakten. Ingen M1-data ble brukt. Alle porter er false; ingen jobb kjører.
Minste rettelse er hex-only stagingnonce med samme eksklusive opprettelse,
0644/fsync/atomisk no-replace/cleanup. Firewall og modell/view/solver beholdes.
INITIAL gjenbrukes bare via eksakt publisher-only metadata/kildebro; aldri failed
WARM-vekter. Ny WARM002 krever ny kvalifisert plan; WARM001 relanseres aldri.

Publisherrettelsen og INITIAL-only metadata-broen er nå kildekvalifisert i
H4_LINEAR_SOURCE_QUALIFICATION_002.json:67 worker/reusecase og9+26 konkrete
publisherregresjoner bestod; originale logger/kvitteringer er bevart.234 sourceowners.
H4_LINEAR_PUBLISHER_INITIAL_REUSE_001.json binder eksakt fullført INITIAL og
uendret kontrakt72be512e. Worker rekonstrueres eksakt mot2e51 og30cc; numeriske
inputs, pureowner, view og alle vakter er uendret. Uavhengig review fant ingen
bred foreldregatelemping. WARM001 står konsumert i consumed_attempts og egen gate.
Neste er ny WARM002, så nyprosess-COLD. Ingen mainfit er ennå innrømmet.

## Opprinnelig lineær klargjøring


H4_LINEAR_CONTROL_DESIGN_001.json er adoptert under next_H4_linear_control.
Fast eksisterende L2/C1/LBFGS-oppskrift, tol1e-4/maks500, uten klassevekter/warmstart.
To binærfits: event på alle29774 kjente, side på15186 UP/DOWN; UNKNOWN ute av begge,
UNRES bare event. Ingen indre hyperparametervalidering eller CONTROL-basert valg.
Dette er én fast oppskriftskontroll, ikke optimal regularisering eller en ren
kapasitetsisolasjon. Viewet beholder6264 felt og alle familier/TF, men bare fire
observerte landmarks per strøm. Bare egen prefix-normalisering brukes, i RAM.
Linear INITIAL har nullkoeffisienter/nullintercepts, ulikt native prior-bias.
Begge INITIAL-referanser holdes adskilt i samme uendrede proper-scoreeier.

71 integrerte nye tester bestod. Actual canonical INITIAL-metadata bestod med
233 sourceowners og0 payload/state/classifierfit/CUDA/CLAIM. Gamle workerbytes og
hele gamle probability-reference-fil er eksakt gjenopprettet/bevart; C1-opphavet
bevises mot30cc. Ingen gammel binærstate ommerkes til H4. Normalizer/datahelper/view,
native modell/forward/loss og alle ressurs-/shellvakter er uendret. 12G/512M CPU-
producer og900s intern grense gjenbrukes. Se H4_LINEAR_SOURCE_QUALIFICATION_001.json.

Neste er separat INITIAL, WARM og COLD med egne immutable planer og SOURCE/FINAL.
INITIAL måler full34926 FIT og faktisk støtte for første96+siste14 kjente rader.
WARM fitter disse110 og sjekker publisert state; COLD gjentar prediksjon i ny prosess.
Dette er primitive-state/prediksjonsparitet, ikke LBFGS-optimizerresume. Kvalifikasjons-
vekter brukes aldri til main. Først etter dette kan én ny scientific-plan innrømmes.
Direkte lineær/native-prisbanepar sammenlignes på begge modellvalgte retninger i
samme observerbare intersection, i tillegg til alle egne valg mot LONG/DOWN.
Tomt intersection gir0/None; ingen side gis til UNRES. Alle seks måneder beholdes.

## Resultat: svak overføring også innen2021

NATIVE_FULL_DIRECTION_CUDA_SCI_20261204_003 er CLOSED_CONSUMED_COMPLETE, exit0.
Policy: current_work.direction_low_adverse_work.next_FIT_temporal_generalization_diagnosis
og dens next_temporal_scientific_study. Samlet bevis: H4_TEMPORAL_SCIENTIFIC_REVIEW_001.json.

Samme factored H4-modell, loss, recipe og seed20260911. Egne tidligere statistikker
og fersk factory;311 blandede batcher/pass, hale14, to pass og622 updates. Bare én
slutt-CONTROL etter update622. Ingen valg av epoch, seed, terskel, fortegn eller periode.
Alle åtte familier, fem TF, fire egne D1-felt og fulle historier beholdt. Forsøket trener
ett H4-forskningsmål; fem inputstrømmer er ikke fem trente prognoseheads.

| Måling | FIT pass2 | CONTROL2021 | CONTROL egen prior |
|---|---:|---:|---:|
| Betinget UP/DOWN-AUC |0,859114|0,499744|0,5|
| Betinget NLL |0,485585|0,895396|0,693464|
| Joint NLL |0,931038|1,161968|1,055845|
| Joint Brier |0,572898|0,673245|0,636569|

Joint og betinget NLL/Brier er verre enn både egen prior og encoded INITIAL i alle
seks CONTROL-måneder. Kjederegelen fordeler99,732% av økt joint-tap til sidedelen;
dette lokaliserer prognosefeilen, ikke årsaken. Modellen tilpasser FIT, men overfører
ikke til senere2021. Svikt er dermed ikke bare et2021→2022-problem. Memorering,
tidsustabilt signal, representasjon og andre overføringsårsaker er fortsatt ikke isolert.
Ingen generell dom over XAUUSD/andre TF, blind ekstraepoch eller tapsendring følger.

CONTROL:35653 issues,30418 kjente og5235 UNKNOWN. Betinget sideskår bruker15186 kjente
UP/DOWN i FIT og15943 i CONTROL. Prognoser:UP870/DOWN4028/UNRES30755.
Alle4898 valgte retninger beholdt:4506 observerbare og392 UNKNOWN/manglende;43 negative
egne MFE. Samme4506 rader for egen, LONG og DOWN og for begge enheter.
Gjennomsnittlig MFE/MAE-upper i ATR: egen0,557006/0,215219;
LONG-primary0,538744/0,219639; DOWN-secondary0,569163/0,214836.
Egen er bedre enn LONG på snittene, mens DOWN er bedre enn egen på begge.
Dette beviser ingen stabil lav-MAE-edge eller handelsøkonomi. UNRES betyr relativ
MFE/MAE-avveining/likhet, aldri automatisk støy eller FLAT.

Runtime1540,536891s;1722 forwards/165053 rader/622 updates. Tre checkpoints ved256/512/622
med tre full10-publiserings-/diskreadbacks. Null checkpoint-load, restore, refit,
gamle2022-prognosepakker og TEST. Source/policy/input/boot-bookends bestod.
Hardwareguard exit0, ingen stop/fatal: peak GPU core62C/memory70C,187,15W,9914MiB;
CPU47C/35,954W. Alle grenser beholdt.

SOURCE5826825B og FINAL269903301B er fysisk verifisert på separat Mac med fullfsync og
uavhengig medlemsreadback. FINAL har33 medlemmer, inkludert tre checkpoints, egne
prognoser, originale stdio-/guardlogger og admitted-policy-snapshot. Originaler beholdt.
Første2s helsesjekk timeoutet før preflight/CLAIM; varm kontroll bestod med samme grense.
Ingen vaktomgåelse. Porten er lukket:1 claim/1 complete/0 remaining.
Uavhengig sluttkontroll:14 JSON-filer,11 forventede SHA-bindinger og23 scopebetingelser
bestod. Reviewer åpnet ingen NPZ/PT/arkiver; root verifiserte fysisk SOURCE/FINAL.

## Tidsdeling og gjenbrukt kvalifikasjon

Fast cutoff01.07.2021UTC innen eksponert F1-FIT2021:
- FIT:34926 issues/29774 kjente/5152 UNKNOWN;UP7296/DOWN7890/UNRES14588.
- CONTROL:35653/30418/5235;UP7880/DOWN8063/UNRES14475.
- 23 grenseutfall(0UP/6DOWN/17UNRES) ble UNKNOWN i FIT. Strengt issue+240min<cutoff;
  likhet avvises. Fulle kausale historier beholdes, ingen ekstra D1-embargo.

Aksen slutter30.12.2021kl22UTC, ikke hele kalenderåret. CONTROL er allerede eksponert
utvikling, aldri urørt TEST. Normalisering bruker bare de34926 tidligere issues med
fulle historievinduer; prior bruker29774 kjente. Samme statistikker brukes i CONTROL.
Manifest: DIRECTION_H4_TEMPORAL_DATA_20261204_002/H4_TEMPORAL_MANIFEST.json,
SHA3167eeb4742dc966eeeaec0d81b3707694bd90e9fc53671db00f17c3de3bd0a9.

INITIAL_20261204_002 målte364 forwards/34926 rader/0 updates med bitlik egen F32-prior
og uendret state/RNG/modes. Factory-SHA d397a0cb00f8b6a79ef65848ec0e08001a7f9376de25a69a1e7a0e39b9bda979.
WARM96+14/2 updates og nyprosess-COLD14/1 update ga alle ti proof-komponenter og outside
bitlikt. H4_TEMPORAL_MODEL_MECHANICS_ACCEPTANCE_001.json ble gjenbrukt innen eksakt scope.
Kvalifikasjonsvekter, optimizer og RNG ble aldri initializer i vitenskapelig fit.

Minste SCI-opt-in bruker eksisterende worker/guard/tester.76 samlede berørte case bestod;
242 guardcase og21 nye workercase fra avgrensede kontroller gjenbrukes, ikke additiv
unik telling. Faktisk canonical metadata bestod med0 payload/NN/CUDA/CLAIM.
13 numeriske/factory-funksjoner er byteidentiske; kildebro rekonstruerer ec2 og beviser
uendret shell/HW.231 sourceowners. Modell, forward, loss, AdamW, clip, skårmatematikk og
datahelper er uendret. Parent-/factorybindinger og decode-telling ble rettet før fit.
H4_TEMPORAL_SCIENTIFIC_SOURCE_QUALIFICATION_001.json binder metadata, testlogg og XML.

Cached CONTROL og samme råprovider brukes først etter update622, uten targetprojeksjon
eller refit. Originale70579 F1-FIT-prisbaner valideres før autentisert CONTROL-slice;
de ommerkes aldri. ATR-maske=path&scale, bps-maske=path. Original dataeier har maskert
endpoint<01.01.2022, samme sluttgrense som CONTROL. Ingen2022-prognoser/helårslegs/q90
brukes som strict-prefix-kontroller.

## Ikke gjort og neste grense

Den avgrensede tidskontrollen er ferdig. En lineær C1/L2-kontroll med egen identitet
er nå i kildeforberedelse under next_H4_linear_control. Ingen ny plan eller fit
er innrømmet. Den bruker fire ekte landmarks per strøm, ikke native fulle historier.
Oppskriften er arvet og forhåndslåst, ikke optimert ved indre validering eller CONTROL. Årsaken til svak overføring er ikke isolert. En eventuell ny bølge må
først avgrense ett målt, falsifiserbart spørsmål og gjenbruke lagrede outputs. Ingen
automatisk serie, modellsøk eller terskel-/epochvalg på CONTROL. Avhengighet, ledetid,
kausal hendelsesfangst, stabil generalisering og økonomi gjenstår før edgeclaim.
Behold det målte H4-målet og genuine inputs.

## Faste grenser

GX1_RULES.md gjelder. Hele M5/MTF/26-månedersmålet beholdes. TEST fra juli2026 er forseglet;
bare vedtatt månedlig forward-journal scorer. Juni2026 er utviklings-VAL.
Ingen M1/GC/ekstern makro/Entry/Exit/broker/ordre/live/paper/demo/spending/promotion.
Ingen fast tapsgrense eller maksimal holdetid; H4 er beregningshorisont.
Én tung CURRENT-jobb via capped runner og alle vakter, med fryst kilde. Stabil drift
observeres ca15–30min; ingen minuttpolling. Omstart bare ved alle prosjekter idle og
kontrollert lagring, aldri force. DATA/RUNS ryddes bare med retention-eier; ingen rydding
ble utført her. Stående pushautorisasjon gjelder ferdig kode/docs/interne refs/aggregerte
bevis til Akbakke/xauusd-ai work/gx1-current; aldri rådata/vekter/hemmeligheter/force-push.

WSL-evidens: `/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
Separat Mac: `/Users/andrekildalbakke/GX1_BACKUP/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
Git er historikkilden; ingen daglige historikkvedlegg.
