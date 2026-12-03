# CURRENT HANDOVER — GX1, 03.12.2026

Gjeldende status er i NEXT_RUN_POLICY.json. Faktiske prosesser, terminaler og
policy overstyrer prosa; overleveringen gir ingen launchautoritet.

## Startpunkt og aktivt mål

Arbeid bare i `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
Mac-checkout og andre worktrees er lagring. SSH fra Mac: `gx1-3090`, deretter
`wsl.exe -d Ubuntu-22.04 -u andre2 -- bash -lc`.

Start med `git branch --show-current`, `git log -5 --oneline`, hele
`GX1_RULES.md` og `bash scripts/gx1_handover.sh --check`.
Les så denne filen og aktuelle felt i
`current_work.direction_low_adverse_work`: `status`, `current_stage`,
`next_action`, `active_stage`, `active_plan`, `diagnostic_summary`,
`next_candidate`, samt de seks globale treningsflaggene.
Denne blokken er eneste aktuelle arbeidsstatuseier. Gamle
`current_work.twelve_point_research` og `oof_prefix_work` er avsluttet.
Eldre kvitteringer åpnes bare ved konkret avvik eller nødvendig ny gate.

Brukeren har 03.12 godkjent den trinnvise planen og bestilt et aktivt mål:
meningsfulle OPP/NED-bevegelser med liten konservativ MAE før gunstig MFE,
fra minutter til timer/dager, som grunnlag for senere handler. Lite retning/
støy er ikke ønskede muligheter. Ingen MAE-/støyterskel eller nyttevekt gjettes.
Goal-thread: `01a23a8f-9fcd-7702-a730-f73fb275203a`, fortsatt aktivt/ikke oppnådd.

Status:
`DIRECTION_LOW_ADVERSE_GPU_PROBE_SOURCE_READY`.
Ingen CURRENT-forskningsjobb er aktiv; `active_stage`/`active_plan` er null,
alle seks treningsflagg false og ingen ny modellplan er innrømmet.
De 33 utrackede `configs/research/NATIVE_TA_OOF_*`-planene beholdes. Ikke slett,
stage, push eller relanser dem for å få et rent arbeidstre. `--check` kan
avslutte0 med `BLOCK_DIRTY_WORKTREE`/`OPEN_QUALIFICATION_REQUIREMENTS`; dette
åpner ingen generell modelladmisjon. Nye funksjoner trenger egne eksakte porter.

## Gjort og målt

Den gamle F1–F4/META-kampanjen og12punktpakken er fullført/konsumert; ingen
ble relansert. Fem direkte H1-q90 first-cause SIDE-kontroller bruker FIT 2021
og allerede eksponert SCORE 2022. Kontrollene har alle genuine familier/femTF,
men bare fire historikkpunkter per vindu; de tester ikke fullnative historie.

Ny output-only diagnose001 og korrigert kohort-/vektingsdiagnose002 er COMPLETE,
konsumert og har fysisk verifiserte SOURCE/FINAL på separat Mac-disk.
Ingen modellforward, fit, optimizersteg, featuregather eller TEST-lesing.
Aktuelle eksakte refs står i policyens `latest_readout` og `jobs`.
Terminalen har ikke eget `source_unchanged`-felt; den eksakt bundne RESULT
beviser source/policy/input-bookends. Policyens terminalfelt er derfor ukjent
(`null`), mens `source_bookend_witness` peker til faktisk resultatbevis.
58 integrasjonstester bestått før001;14 endrede conditional-tester bestått før002.
Uendrede runner-/episode-/path-kontroller ble gjenbrukt. Syntaks/diff bestått.

Hele SCORE-aksen er 70 881 issues; 13 203 har kjent betinget første-SIDE.
Disse deler 4 846 første native treffrader; 8 357 er gjentatte issuevarsler,
maks 12 per treffrad. 9 579 kjente issues er tilknyttet 890 komplette H1-episoder;
alle 954 komplette H1-episoder og 434 sensurerte fragmenter føres separat.
Ingen kjent hendelse/komplett bane brukes som kausalt prognosefilter.

NLL-forskjell mot frossen FIT-prior (negativ er beskrivende bedre):

| Kontroll | Alle 13 203 | Lik førstetreffvekt, samme 13 203 | Samme 9 579 uvektet | Lik vekt per 890 tilknyttede episoder |
|---|---:|---:|---:|---:|
| Lineær | -0,000248 | -0,000148 | -0,000175 | +0,000028 |
| TCN | -0,002787 | -0,001083 | -0,002180 | +0,002899 |
| Patch | -0,002465 | -0,000877 | +0,000863 | +0,008404 |
| Fryst AE-probe | -0,001215 | +0,000065 | -0,001114 | +0,002389 |
| LightGBM | +0,011957 | +0,013738 | +0,010397 | -0,004569 |

Dette skiller utvalgsendring fra vekting. Ingen vinner er valgt. TCNs pooled
NLL er bedre i 10/12 måneder og ved sletting av hver enkelt uke, men episodene
viser annen vektfølsomhet. Ingen CI, IID-antakelse eller signifikans er hevdet.

Retningshodets fortegn er også beskrivende sammenholdt med issue-relativ
signert MFE, konservativ preMFE-MAE nedre/øvre og terminal på alle femTF.
Alle modell-/motsatt-/alltidUP-/alltidDOWN-referanser har samme observerte
utvalg. H1 har 68 290 komplette baner: TCN signert MFE 13,610809 bps og konservativ
preMAE-upper 5,929029 bps; alltidDOWN 13,555012/5,927563 bps. Dette kvalifiserer
ingen lav-MAE-fordel. AlltidUP 13,359309/6,028833 bps. Ingen av tallene er fills.
Komplette baner: M5 70 614, M15 70 190, H1 68 290, H4 60 694, D1 13 680.

Rapport001 manglet uvektet sammenligning på nøyaktig episodekohorten.
Det konkrete gapet er rettet med 12 kodelinjer og manuell orakeltest i002;
original001 og alle engangsplaner/kvitteringer er bevart.

## Neste minste steg

Kvalifiser én avgrenset fullnative kandidat: eksisterende pure-XAU-provider/
encodere og ferskt eget issue-relativt H1-q90 SIDE-hode. Eksisterende
`build_native_bar_direction_model(return_backbone_only=True)` gir dagens
pure-XAU-kropp; `research_timeframe_representations=True` gir
`entry_q_timeframe_hidden[:,0]`. Den tidligere IntegratedTA/SF-wrapperen var
ikke dagens native fabrikk. Minimal ny forskningsmodell og CPU-probe har bestått36 fokuserte tester
og faktisk metadata-only-kontroll uten arrays/modell/CUDA. CPU-proben er COMPLETE/konsumert med97 ekte FIT-forwardrader og null
optimizer/backward/CUDA. Fysisk FINAL er verifisert; egen INITIAL/mekanikk gjenstår;
ingen fit er innrømmet. Ny funksjonskontrakt: d563fe40d12b191c6dfe99ec39f79398f40627b9a29521a21cf2ab77a1fd8374.
Bevar samme mål/prior/populasjon for matchet sammenligning; bevar fem-TF-state
og fem-TF-prisbane som egne mål-/måledomener. Ny arkitektur/historie sammen
isolerer ikke historikklengde alene. Ingen ny indikator-/terskel-/tapsvektsøking.

Første nye engangskontroll er CPU-only, ekte første1/første96 kjente FIT-SIDE-
rader; null CUDA/optimizer/backward. Mål forward/preparering/minne og behold
hel-70579-inputnormalisering. Ingen liten probe hevdes å være INITIAL/fit.

CPU-proben brukte13,831s til inputs og1,353s til fabrikk. Ekte B1-forward
tok0,281s og B96 tok9,428s; peakRSS2,446GB. Modell/RNG/modi/buffere var
uendret. Hel-FIT-INITIAL trenger736 B96-forwards; CPU-raten tilsier om lag
to timer bare til forward. Dette er en estimert skala, ikke en kjøretidsgaranti.
Neste kontroll er derfor en ny eksplisitt GPU-probe gjennom uendrede native
hardwaregrenser/signert200W-bevis/boot-idle/policy/engangsporter. Den gamle
CPU-planen forblir konsumert. Ingen optimizer/backward/trening åpnes.
Ny GPU-rute har75 fokuserte integrasjonstester, syntaks og reversibel
kildebro bestått. De gamle vaktrutene og telemetry-wrapperens bytes er bevart.
Fersk faktisk idle/runtime/power-preflight og fysisk SOURCE gjenstår før
GPU-proben. `trainer` er bare eksisterende ressursinnpakning; alle seks
treningsflagg forblir false og proben tillater bare2forwards/97rader.

Før vitenskapelig fit: eksakt ny kontrakt/funksjonsidentitet, faktisk
feature-/normalizer-compat, egen INITIAL, faktisk gradient-/strict-load-/kaldt
neste-steg-bevis og målt genuine throughput/ressursbudsjett. Gamle INITIAL/
mekanikkvekter kvalifiserer ikke nytt hode. Gjenbruk uendrede inputs/statistikker
bare på eksakt samme tidligere FIT-populasjon. Ingen ny output-only løkke,
automatisk ekstra epoke eller F1–F4-omkjøring. FIT-læring alene eller bedre
retning uten kvalifisert motbevegelsesprofil oppfyller ikke målet.

## Bevis, grenser og gjenbruk

WSL: `/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
Mac: `/Users/andrekildalbakke/GX1_BACKUP/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
`DIRECTION_PATH_READOUT_002_RESULT.json` på Mac er SHA-verifisert kopi.
SOURCE/FINAL har F_FULLFSYNC og uavhengig medlemsreadback. Eldre input-/target-/
modelloutputs gjenbrukes fra12punktroten som står i policy; ingen gather trengs.

Radvise FIT-prognoser finnes ikke for NN-kontrollene; bare aggregerte kurver.
H1-hodets bruk over hele issueaksen/andre måledomener er beskrivende, ikke
ubetinget retningssannsynlighet. Known SIDE, UNKNOWN/noevent, FLAT-marked og
senere FLAT-handling er forskjellige. D1-kalender/sensurering og intrabarorden
er uavklart. Quote-markout/MFE er ikke fills/nettoøkonomi; kostnader/latens/
slippage/finansiering/likviditet/impact/fill_probability er fortsatt UNKNOWN.
2022 og senere tidligere brukte år er utvikling, aldri urørt bekreftelse.

TEST fra juli2026 er forseglet; juni2026 er gjenbrukt utviklings-VAL.
Ingen M1-retning, Entry/Exit, live/paper/demo, broker/ordre, spending eller
promotion. Alle åtte familier, M5/M15/H1/H4/D1 og fire native D1-felt beholdes.
GC/57 eksterne makrofelt er utsatt. Ingen fast tapsgrense/maks holdetid.
Alle eksisterende vakter og én tung jobb består. DATA/RUNS ryddes bare via
retention-eieren; originalkvitteringer og checkpoints slettes ikke.
