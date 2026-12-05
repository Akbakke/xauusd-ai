# CURRENT HANDOVER — GX1, 05.12.2026

## Start her

Eneste arbeidsrepo er `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
Start med branch/log, les GX1_RULES.md helt, kjør `bash scripts/gx1_handover.sh --check`.
Les aktuelle policyfelt. Terminalkvitteringer og prosesser overstyrer prosa;
NEXT_RUN_POLICY eier arbeidsstatus. Mac og andre worktrees er bare lagring.

Status: H4_STABILITY_SOURCE_QUALIFIED. Nytt brukerautorisert null-fitmål undersøker
tidsstabilitet/overkonfidens i lagrede H4-prognoser. Den bestilte avgrensede
C1-lineær/native/prior-kontrollen er FULLFØRT, med negativ senere generalisering.
Prosjektets edge-/handelsmål er fortsatt UOPPNÅDD. Alle seks globale porter er false;
ingen aktiv/forberedt plan, ingen nyfit eller automatisk serie.33 utracked
`configs/research/NATIVE_TA_OOF_*` beholdes; de forklarer BLOCK_DIRTY_WORKTREE.
OPEN_QUALIFICATION_REQUIREMENTS består; teknisk PASS er ingen universell mainfit-PASS.

## Aktuell null-fitgrense

H4_STABILITY_DESIGN_20261205_001.json, SHA23bb553dd77ca75583f9123edb8886b9c88d6611bdc7240a90570a1145049614,
er adoptert for kildeforberedelse. Bare6eksakte NPZ/26felt:fire lagrede prognosepakker
(lineær/native FIT/CONTROL) ogtocachedH4fasitpakker. Ingenfeaturecache/state/vekter,
2022SCOREepisodes ellerTEST. Alle treningsporter forblirfalse, ogsåunderreplay.
Metodeprotokollc4c133… brukerfaste10reliabilitybins, sammepropermasker/prior, alle12
UTCmåneder, korrekte Brier-momenter m/klasseskift, confidence/tapsfordeling,eksakte
nativeTF-lagpar, labelruns medUNKNOWN/gap-brudd, alle48UnixUTCfaser ogukesletting.
Dette erbeskrivende avhengighets-/kalibreringsdiagnostikk, aldri uavhengigehendelser,
markedsledetid, CI, temperaturfit eller terskel-/modell-/CONTROL-utvalg.
Kildekvalifikasjon001 består:19pure+156workercase og faktiskcanonicalmetadata med
np.load/evaluator sperret.17eiere,36inputs(30JSON+6NPZ),26felt; gamleworkerbytes og
pureprefix erbevartuendret, uavhengigkildefunnPASS. Neste: eksaktplan,
preflight/fysiskSOURCE og én audit4G/512M/900s/tråd1 medprosjektlås. Ingenfit åpnes.

## Målt resultat — sterk FIT, svak overføring

H4_LINEAR_CONTROL_SCIENTIFIC_20261204_002 er CLOSED_CONSUMED_COMPLETE, exit0.
Samlet bevis: H4_LINEAR_SCIENTIFIC_REVIEW_002.json, SHAfe9a887c9ec738311b1258eaf24993b903360915069b662f4f96c0fd3b1875e8.
Egen tidligere normalisering/prior, C1/L2/LBFGS/tol1e-4/no weights/no warmstart.
To ferske fits konvergerte uten warning: event1359 ogside344 iterasjoner innen2000.
Runtime908,129065s innen forhåndslåst4479s. Først sluttFIT, deretter én sluttCONTROL;
ingen modell-, terskel-, fortegns-, måneds- eller oppskriftsvalg på CONTROL.

| Måling | Lineær FIT | Lineær CONTROL | Native CONTROL | Egen FIT-prior CONTROL |
|---|---:|---:|---:|---:|
| Betinget UP/DOWN AUC |1,000000|0,486125|0,499744|0,500000|
| Betinget NLL |0,021941|9,260804|0,895396|0,693464|
| Joint NLL |0,504003|7,531641|1,161968|1,055845|
| Joint Brier |0,322977|1,176299|0,673245|0,636569|

Brier er summen av tre kvadratfeil, uten divisjon med3. Lineær conditional/joint
NLL og Brier er verre enn både prior og native i ALLE6 CONTROL-måneder. Måneds-AUC
for lineærside spenner0,457339–0,532669. Native FIT-AUC var0,859114, jointNLL0,931038.
Den faste lineære modellen kan tilpasse FIT meget sterkt, men forholdet overføres
ikke til senere2021. Dette er målt generaliseringssvikt, ingen isolert årsaksforklaring.
Tidsustabilitet, avhengighet, representasjon og regulariseringens egnethet er fortsatt
uisolert. C1 er ikke hevdet optimalt. Ingen generell dom over alle XAUUSD/TF følger.

H4_LINEAR_INDEPENDENT_SCORE_CHECK_001.json gjenberegnet FIT/CONTROL direkte fra
lagrede primitive logits og bundne cachedlabels: separat float64 BCE/logaddexp,
Brier/expit og sklearn-AUC ga maksimal absolutt differanse0,0 for alle10 skårer.
Uavhengig lesende sluttreview verifiserte44JSON/SHA-bindinger og32propersegl utenavvik.
Kun små egne prognose-/state-/labelarkiver ble åpnet avroot, ingen feature-/råcache, fit
eller modellforward. Source/policy/input-bookends bestod; alle faktiske tellere
matcher plan:2fits,736views/70579rader,2predictions/70579,1statewrite/2readbacks,
0state-load/NN/normaliseringsfit/targetstatfit/TEST. Native referanse2pakker/8arrays;
prisbanekilde1NPZ/15arrays. Originale stdout/guardlogger og admitted-policy er bevart.
SOURCE6202474B og FINAL4688472B er fysisk verifisert på separat Mac med fullfsync
og uavhengig medlemsreadback. Port1claim/1complete/0remaining; aldri relaunch.

## Samme prisbanecohort og fulle utvalg

CONTROLprognoser lineær:UP10920/DOWN10139/UNRES14594; native:UP870/DOWN4028/UNRES30755.
Alle21059 lineære retningsvalg beholdes:17494observerbare+3565UNKNOWN/manglende;
181negative egneMFE er med. Native4898=4506observerbare+392UNKNOWN/manglende.
Retningsunion23104, begge2853, kunlineær18206, kunnative2045. Direkte sammenligning
bruker samme2538observerbare rader fra begge2853valg;315UNKNOWN/manglende beholdes
som egne supporttall. Ingen side gis tilUNRES. Alle4referanser og beggeenheter
har samme observerbare mask; bps/ATR fullrapporten beholder også MAE-lower/kvantiler.

| Referanse på samme2538 | MFE-snitt ATR | preMFE-MAE-upper ATR |
|---|---:|---:|
| Lineær valgt side |0,507498|0,218374|
| Native valgt side |0,606273|0,207672|
| Alltid-LONG, primary |0,472472|0,219920|
| Alltid-DOWN, secondary |0,618862|0,201196|

Lineær har svakere snitt enn native på begge mål i dette matchede utvalget.
Alltid-DOWN har høyere MFE og lavere MAE enn begge, uten at dette velges som nyregel.
Lineær/native negativeMFE29/21 er beholdt. Overlappende H4issues er avhengige;
disse beskrivende quote-/prisbanetallene beviser ingen lavMAE- eller handelsøkonomi.

## Identitet, tidsdeling og representasjonsgrenser

Strengt tidligere2021 FIT/senere2021 CONTROL, identisk SCI003-fasit/sanne masker:
FIT34926 issues/29774kjente/5152UNKNOWN; UP7296/DOWN7890/UNRES14588, side15186.
CONTROL35653/30418/5235; UP7880/DOWN8063/UNRES14475, side15943.
Cutoff01.07.2021UTC, strengt issue+240min<cutoff, likhet avvist;23grenseutfall ble
UNKNOWN iFIT. Aksen slutter30.12.2021kl22UTC. Fulle kausale historier beholdes;
ingen ekstraD1embargo. CONTROL er eksponert utvikling, aldri urørt TEST.
Manifest DIRECTION_H4_TEMPORAL_DATA_20261204_002/H4_TEMPORAL_MANIFEST.json,
SHA3167eeb4742dc966eeeaec0d81b3707694bd90e9fc53671db00f17c3de3bd0a9.

Lineærview6264F32felt:fire observerte kvartvindu-landmarks per lokal+5TF-strøm,
alle8genuinefamilier/femTF/fireegneD1felt,75bitlikekontekstaliaser ikke duplisert.
Native bruker fulle opprinnelige sekvenser; komprimeringen er ikke samme
informasjonstetthet. F64L2/LBFGS versus nativeAdamW/to pass og forskjellig
INITIAL(null versus prior-bias) hindrer ren kapasitets-/arkitekturårsaksisolasjon.
UNRES er relativ MFE/MAE-konflikt/likhet, ikke automatisk støy, FLAT eller tålmodighet.

## Målt teknisk feil og minste rettelse

OriginalSCI001 ble konsumert på generisk FIT-warning uten bevart varseltekst;
den opprinnelige kategorien forblir UNKNOWN. Separat FIT_DIAGNOSTIC002 målte
faktisk eventConvergenceWarning ved500iterasjoner, TOTAL ITERATIONS LIMIT, førCONTROL.
H4_LINEAR_FIT_WARNING_DIAGNOSTIC_REVIEW_001.json bevarer det; failedFINAL er intakt.
Kun fast numerisk max_iter ble endret500→2000 i H4_LINEAR_CONTROL_DESIGN_002.json,
SHAf4c614a33e0ac2bf1272aa1ed6bde241e34d1daf10d4db9f9e6f5fec608b2375, før nyCONTROL.
4479s er konservativt målt-envelope, ikke garantert ETA. CPUproducer12G/512M,
affinitet0–7/tråd1 og alle eksisterende vakter beholdes. Gamle binære500-kontrakter
har uendret oppførsel. Ingen gammel state ommerkes eller gjenbrukes.

Nycontract852f8454d1079c58bd2265598d039e1d60da00f2db9c873125aeca8d4a3761f0 fikk
fersk INITIAL002(320,080s/34926/0fits), WARM003(16,459s/110/2fits/readback) og
COLD002(16,094s/110/0fits/freshprocessbitexact). AlleSOURCE/FINAL verifisert;
H4_LINEAR_MODEL_MECHANICS_ACCEPTANCE_002.json binder3ferskeforeldre. Primitive-state/
prediksjonsparitet er kvalifisert, aldri LBFGSoptimizerresume. SOURCE_QUALIFICATION_005
binder234eiere,31pure+132workertester og faktiskcanonicalmetadata0payload/state/fit/CLAIM.
Utførelses-/data-/skåringskode ble bevart byteidentisk. Kildecommitbee9eeec8 er pushet.
Tidligere publiseringsnoncefeil og canonical-parentpreflightfeil ble rettet minimalt;
brukte/avviste planer og originalkvitteringer er bevart i policy/Git, aldri relansert.

## Ikke gjort og neste grense

Den avgrensede lineære kontrollen er ferdig, uten senereedge. Neste eventuelle
forslag bør isolere tidsmessig generalisering/overkonfidens med lagrede outputs
før ny modell-/oppskriftsendring. Ingen automatiskfitserie, nyttC-søk, terskelvalg,
fortegnsvalg eller nyepoke følger. Optimalregularisering, hendelsesavhengighet,
ledetid, kausal hendelsesfangst, stabil edge, øvrigeTF og realisert økonomi gjenstår.
Stående16.11-autorisasjon gir integrator nye kvalifiserte lokale ikkeGC-planer innen
aktivt mål uten gjentattja; hvernyplan trenger fortsatt eksaktadmisjon og alle vakter.
Brukte engangsplaner relanseres aldri. Prosjektets M5/MTF/26månedersmål bevares.

## Faste grenser

GX1_RULES.md gjelder. TEST fra juli2026 er forseglet, bare vedtatt månedlig
forward-journal scorer; juni2026 er utviklingsVAL. IngenM1/GC/eksternmakro/Entry/Exit/
broker/ordre/live/paper/demo/spending/promotion. Ingen fasttap-/holdetidsgrense;
H4 er beregningshorisont. Én tungCURRENTjobb med cappedrunner, kildefrys og alle
vakter; stabilobservasjon15–30min, ingenminuttpolling. DATA/RUNS bare med retention-
eier etterregel9; ingen sletting er utført. Stående push gjelder ferdig kode/docs/
interne refs/aggregertebevis til Akbakke/xauusd-ai work/gx1-current, aldri rådata/
vekter/hemmeligheter/forcepush. Git er historikkilden; ingen daglige vedlegg.

WSL: `/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
Mac: `/Users/andrekildalbakke/GX1_BACKUP/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
