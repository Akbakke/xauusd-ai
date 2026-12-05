# CURRENT HANDOVER — GX1, 05.12.2026

## Start her og gjeldende grense

Eneste arbeidsrepo er `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
Les GX1_RULES.md helt, branch/log og kjør `bash scripts/gx1_handover.sh --check`.
NEXT_RUN_POLICY er eneste statuseier; prosesser og faktiske kvitteringer vinner.
Mac og andre worktrees er lagring. Bevar 33 untracked `configs/research/NATIVE_TA_OOF_*`.
Disse gir forventet BLOCK_DIRTY_WORKTREE. OPEN_QUALIFICATION_REQUIREMENTS gir
ikke generell fit-autorisasjon. Ingen brukt engangsplan må relanseres.

Brukerens langsiktige mål er AKTIVT, edge er UOPPNÅDD. Siste avgrensede null-fit-
diagnose er fullført. Full2021-FIT→2022-SCORE
kilde-/data-/nullfit-ressursforberedelse er bestått. Brukeren har nå godkjent én
fast kandidat,2småWARM+2hovedfits etter beståttCOLD. Ingen aktiv/prepared plan;
alle seks globale porter false. Den tidligere kandidatens treningsbudsjett er
forbrukt. Ny scope er gitt ved «Ja, kjør test trening» for det konkrete forslaget;
ingen flere kandidater eller øvrigeTFfits følger. Modellkilde og funksjon er uendret.
TEST er forseglet. Ingen fireårsdiagnostikkløkke er innrømmet; hver ny rolle
krever egen eksakt engangsplan/admisjon etter kvalifisering.

Eiere: current_work.direction_low_adverse_work.long_term_edge_goal,
next_H4_support_signal og next_H4_full_prefix_preparation.

## Fullført null-fit-diagnose

H4_FROZEN_SUPPORT_SIGNAL_20261205_001 er CLOSED_CONSUMED_COMPLETE, exit0,
888,650 s; peakRSS 4082392 KiB. Kildecommit
`b368f2b55755d609db78454b9456f7abd703f27b` er pushet. 234 kildeeiere og alle
kilde/policy/input-bookends bestod. 7 NPZ-stier, 8 åpninger, 78 dekodinger,
70579 rader / 736 batcher. Alle ni zero_work-tellere er 0, inkludert classifierfit,
NN/optimizer/checkpoint/statewrite/normaliseringsfit/targetfit/featurebuild/TEST.
To frosne lineære prediksjonskall med bitidentiske publiserte F32-logits;
8 ekstra F64-komponentreplays totalt, ikke nye modeller eller fits.

Alle 6264 faktisk konsumerte flatkolonner, 49 grupper, åtte familier, fem TF og
alle 12 UTC-måneder er beholdt. Flatkolonner inkluderer lag, aliaser og onehot;
de er ikke 6264 ulike indikatorformler. UNKNOWN/UNRES og ekte komponentmasker
bevares. Datagrunnlaget er tidlig2021 FIT / senere2021 CONTROL, ikke urørt TEST.

| Nominell H4-støtte | FIT | CONTROL |
|---|---:|---:|
| Alle issues |34926|35653|
| Kjente event-rader |29774|30418|
| Kjente UP/DOWN-rader |15186|15943|
| Maksimalt ikke-overlappende alle-issue-vinduer |760|776|
| Maksimalt ikke-overlappende kjente event-vinduer |654|669|
| Maksimalt ikke-overlappende kjente side-vinduer |650|667|
| Binære event-label-fragmenter |8507|8771|
| Binære side-label-fragmenter |4692|4893|

Dette er nominelle halvåpne [issue,issue+H)-intervaller og kjente label-fragmenter
på M5-klokken. Kjent availability=issue+H, UNKNOWN=-1. Det beviser IKKE fysisk
kildebar-/prisbanedeling, uavhengige markedshendelser eller n_eff. Greedy kjent-
maskepakking er en deskriptiv støtteberegning, ingen ny trenings-/handelsutvalgsregel.
Månedsvinduer klippes ikke; lokal pakking/union er ikke additive mellom måneder.
Eksisterende 48 fase-/27 ukeslettingsskår er gjenbrukt, ikke gjentatt.

Uvektet pooled kovarians med fasit har samme FIT/CONTROL-fortegn i 3563 event-
og3001 sidekolonner; 2610/3171 reverserer. Resterende91/92 har ikke løst fortegn
i begge perioder. Samme løste fortegn i alle12måneder:39event/21side; begge
fortegn over månedene:6127/6141. Dette er numerisk klassifisering mot F64-
avrundingsgrenser, IKKE statistisk signifikans eller bevis på indikatorverdi.

Side-logit/fasit-kovarians 4,309748→−0,142700. De pooled fortegnsreverserende
kolonnene står for −3,641064 (81,78 %) av samlet endring −4,452448. Samme-
fortegn-kolonner bidrar fortsatt +1,341972 påCONTROL, mens reverserende bidrar
−1,484550. Delvise vedvarende råassosiasjoner finnes altså samtidig som den
samlede frosne kombinasjonen feiler. Ingen kolonner er valgt bort/til modell.
Ni sidekolonner har samme månedsfortegn, men reverserer pooled fortegn;
pooled og månedlig sammenheng må ikke blandes. 37 eksakte nullvekter beholdes.

Dette skiller råassosiasjon fra lært kombinasjon deskriptivt. Memorering,
estimatvarians, tidsendring i P(y|x), ikke-lineær representasjon og full rotårsak
er fortsatt ikke isolert. Native Transformer, stabil edge og handelsøkonomi
bevises ikke av denne lineære diagnosen. Ingen fravær-av-markedssignal-konklusjon.

## Kvalifisering og bevis

86 scoped kildekontroller bestod:41pure/45worker, inkludert gjenbrukte kildebroer.
Gamle43pure-produksjonsfunksjoner og hele før-prefikset er byteidentiske; bare
nødvendige metadata-testforventninger følger den nye strengere projeksjonen.
En reell provenanceblokkering ble rettet: historisk parentvitne må kjøres før
nye metadatarefs legges på. Egen regresjon og faktisk metadataløp med alle
payloads sperret bestod. Ingen kilde-/capped-/vaktendringer under kjøring.

Fysisk SOURCE5656183B ogFINAL36060233B er verifisert på separatMac med
F_FULLFSYNC og uavhengig medlemsreadback. Uavhengig sluttsjekk kontrollerte
62JSON-bindinger,234kildehasher,42støttekohorter,28run-paneler,175392kolonne×
kohort-koordinater og2800β-broer. Største rest i Cov=p0p1Δmean5,043e−14,
gruppeβ-kov2,844e−13 ogkanoniskβ-kov1,103e−14, innen opprinnelige grenser.
Reviewerne leste JSON/kilde; faktisk binærreplay og fysisk arkivkontroll er roots
kjørings-/backupbevis. Engangsport1claim/1complete/0remaining; ingen prosess aktiv.

Evidensrot WSL: `/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
SeparatMac: `/Users/andrekildalbakke/GX1_BACKUP/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.

- H4_SUPPORT_SIGNAL_INTEGRATED_REVIEW_20261205_001.json — SHA
  39f6b024454df19b131c111a7aa07ee1832800876548f7a85ef74832ab01290f.
- H4_SUPPORT_SIGNAL_SCIENTIFIC_DIAGNOSIS_20261205_001.json — SHA
  baf170c495f70bb3df7f6f027d79b2e967f2d27eb9c4ab777aaf076d33ba83d2.
- H4_SUPPORT_SIGNAL_INDEPENDENT_CHECK_20261205_001.json — SHA
  46e67c6b423a9d436788ba0b26a7ffdb451efcacf970a4f4fff415b79979d0aa.
- H4_FROZEN_SUPPORT_SIGNAL_20261205_001/RESULT.json — SHA
  bb00d78d2b2543133276020408fb15e6e004408f68f4a740a35eac534e98f890.

## Full2021→2022: INITIAL bestått, én ny kandidat godkjent

Den faste protokollen bruker samme C=1/48 og alle6264kolonner/femTF, full2021
FIT70579issues og forhåndsvalgt2022SCORE70881issues. Den tester bredere historisk
TRAIN; datamengde og tidskomposisjon endres samtidig. Ingen ren kausal separasjon
av drift/memorering, nyC/HPO/kalibrator/klassevekt eller CONTROL-utvalg.

Eksisterende STUDY_F1_TCN_FEATURES_001 FIT_FLAT/SCORE_FLAT gjenbrukes direkte.
Begge har egen fysiskfilSHA og F32-arraySHA, samme fullF1normalisering,
inputbinding, akser, view og tekniske profil. Ingen råprovider, featurebygging,
ny SCOREcache, normaliseringsfit, targetfit eller priorfit trengs. Den faste
forskningsvisningen bruker fire observerte rader fra hver av de seks sekvensene;
alle genuine felt/tidsrammer er med, men IKKE samme historikkmengde som hele
native encoderen. Native sammenligning er derfor ikke lik informasjonsmengde.
Tidlig2021-komparatoren utelates i denne minste hovedprotokollen; den krever
egen korrekt H1-normalisering/matrise dersom den senere særskilt kvalifiseres.

H4_FULL_PREFIX_CACHE_REUSE_REVIEW_20261205_001.json SHA
137545956d1eb03ecf722d3fa1a41e454016d4f85d6f6c3a14d55d3a8eff9d04.
H4_FULL_PREFIX_LINEAR_DESIGN_20261205_001.json SHA
786b8a4b0ab1e8474531403f9e75a63101e24bdc958a720c8c51e02d7fad3fef.
H4_FULL_PREFIX_SOURCE_METADATA_20261205_001.json SHA
dce760d5661b802cd2447108a20b62e562ead81178481efbfccc6f40a997b6b8.
H4_FULL_PREFIX_SOURCE_QUALIFICATION_20261205_001.json SHA
956991e37bd9e722308cbe22564f1384cb7b12547ca77e9158ae238e1b84063e.

101 fokuserte tilfeller bestod:23pure(12nye/11broer),78worker. Første75worker
har bevart100%passprogresjon, men separat exitkode ble ikke fanget; siste3har
exit0. Originale logger og kildebevis er bevart. Eksakt faktisk metadata med
alle payloadåpninger sperret,234kildeeiere, gamle kildebroer, syntaks,
stale-path ogdiffcheck bestod. Ingen numerisk solverendring, ekte payloadlesing,
modellfit, planadmisjon eller TEST-lesing i kildekvalifiseringen.

H4_LINEAR_CONTROL_INITIAL_20261205_002 er nå CLOSED_CONSUMED_COMPLETE,
1claim/1complete/0remaining, exit0,29,871s. Kildecommit
c93cac98379d9bb1f720432dcf191cc6758f0b71 er pushet. PlanSHA
c437f74d4e32bb2641b9412837abe46053bfd7f2731f6d7546722b7a089f14d3;
resultSHA85efbb413b7bf93592d3795072e24c557cf131db5c3f243adfb3fc3c1e53fb2b.
Ingen aktiv/preparedplan, alle6globaleporter false. Ingen relaunch.

Begge F32cachefiler/arraySHA/akser og ekte H4targets ble faktisk kontrollert:
FIT70579known60215,klasser15176/15959/29080;SCORE70881known60694/UNKNOWN10187.
SCORE-sertifikatet er helt likt tidligere kvalifisert inlineprojeksjon. Ingen
halvårskonkatenering. Nativekildens ekte rolle erSCORE_predictions;CONTROL er
bevart rapportnavn. To frosne nativepakker dekodet uten nativeforward/vekter.
2nullprediksjoner141460rader,2cacheloads,1FIT5decode,1SCORE15decode,8nativefelt;
alle eksakte tellere bestod. Fit/NN/norm/targetstats/featurebuild/TEST=0.

Faktisk dominant F64-radkopiprøve:base3536854848B+event3017494080B+ny
side1560237120B=8114586048B samtidig. sklearnvalidering deler identisk lagring.
Før-SCORE-probens cgrouppeak10140307456B, cap12884901888B, margin2744594432B;
alle observerte memoryevents0 ogswap0; anon før/etter identisk. Fire snapshots
omfatter FIT-kopiprøven FØR SCORE, ikke helejobb-/postSCOREpeak eller solver-
arbeidsminne/runtime/konvergens. Hele cappedINITIAL fullførte innen uendrede
producer12G/512M/900s-vakter. Weakrefbeviser FITF64frigitt før SCOREF64.

Uavhengig54metadata- og95resultatkontroller bestod:10resultatJSON, tellere,
full sertifikatlikhet, analytiske nullbyte-/valid-/lossidentiteter ogminnebytes.
234kildeeiere/policy/input-bookends bestod; claimedPID avsluttet. Fysisk SOURCE
6022502B ogFINAL4397663B på separatMac har F_FULLFSYNC/uavhengigmemberreadback.
H4_FULL_PREFIX_INITIAL_FINAL_REVIEW_20261205_001.json SHA
9c8bb2caa67c6be7fe16e3d398b377fbc73fc207fa412f0a8b26683c62e2c15d.

Konkret godkjent forslag, ikke automatisk jobbadmisjon:
H4_FULL_PREFIX_NEXT_FIT_SCOPE_PROPOSAL_20261205_001.json SHA
b727ab3b3a18a21230680355c786617c88d5aeba8171b725bb89cb5e09dbb4b3.
Én fast C1/48,maxiter2000,full2021FIT→forhåndsvalgt2022developmentSCORE-
kandidat,2små110radersWARMkomponentfits+2hovedkomponentfits, COLD0fit.
WARMmetadatautkast med faktisk lukketINITIAL/FINAL-forelder bestod utenpayload.
Ingen nye fitplaner/claims publisert eller innrømmet. WARM/COLD cap900s og
scientificcap4479s er faste tak, ikke målt konvergens-/runtimekvalifikasjon.
Stopp ved varsel/nonfinite/paritet/source/guardfeil; ingen automatiskretry eller
øktegrenser. Egen WARM/COLD må bestå førhovedfit. Den gamle kandidatporten er
forbrukt. Ny brukerautorisasjon er nå gitt for disse4modelltilpasningene:
H4_FULL_PREFIX_FIT_AUTHORIZATION_20261205_001.json SHA
c934444c7606f6ad15752db3a4839c6d6d9c542983071b79560fb443379111a6.
Scopeporten er åpen; alle6globaleporter er fortsatt false mellom faktiske jobber.
Stopp ved første konkret avvik, ingen relaunch eller ekstrafit. Root eier
policy/launch; agenter leser kun plan- ogresultatJSON under fryst kjøring.

Metodevedlegg førfit:H4_FULL_PREFIX_PREDECLARED_SENSITIVITY_20261205_001.json
SHA21017113f601723f6527565072be303bb00c9066c4510ceefd5a1a4e6c50569e.
Nødvendig pooledgate:sideAUC>0,5, sideNLL/toklasseBrier ogjointNLL/
multiclassBrier bedre enn egen full2021prior. Likhet/udefinert girikkePASS.
Alle12måneder,48pooledUnixM5/H4faser og53MondayUTCkalenderuker/leaveoneweek
rapporteres utenfase-/ukeutvalg,CI,n_eff eller ekstraall48avvisningsgate.
Dette betyr12vanlige månedsrapporter+48pooledfaser, ikke48×12grid.
2022 erallerede eksponert utvikling, ikkeurørtbekreftelse. Positivpooledtest
beviserikkeedge; eventuell stabilitetstolkning kreveregenkvalifisert nullfit-
kalenderlesing. Gammel2021halvårswrappermåikkekjøresuendret. Ingen ny kilde-
endring er nødvendig nå; numerikk/funksjon ogbeståttINITIAL beholdes.

Eldre H4_LINEAR_CONTROL_SCIENTIFIC_20261204_001 var tidlig/senere2021,
C1/max_iter500 og FAILED_CONSUMED, ikke full2021→2022. Eldre
STUDY_F1_LINEAR_LOGISTIC_SCIENTIFIC_001 var annen oppgave:35prisbanemål+40hitBCE,
2passSGD. Ingen full2021 C1/48-preferansefit er funnet i disse forgjengerne.

## Tidligere avvist kandidat og varige grenser

Mål1–4 ble avsluttet med C1/48-kandidaten trent tidlig2021: senere sideAUC
0,483151 motC1 0,486125 ogprior0,5; sideNLL2,609045 motC1 9,260804 ogprior
0,693464; alle6måneder tapte motprior. Lavere feil ennC1 var ingen rettelse.
Originalrapport H4_GOAL_1_4_FINAL_REVIEW_20261205_001.json/SHA
0c80ecf6e429ea00d187ca8a72b7e17fbb9fa97a99d2fc9e18a74816aba3a198 er bevart.
Tidligere frossen par-/klasse-/månedsdiagnose viste97,87%avsidekoblingstap innen
måneder, ikke månedsblanding; det var ingen bevist data-/label-/join-/normfeil.
Alle originale checkpoints, arkiver ognegative kvitteringer beholdes.

## Omstart av 3090-PC

App-vedlikehold `trygg-omstart-av-3090-pc` er AKTIVT kl07:00/19:00 Europe/Oslo,
kun ved maskinfelles idle; opptatt/ukjent betyr utsatt, aldri avbrudd av arbeid.
Første omstart i denne bølgen er faktisk utført: WindowsBootId7→8,
nyboot05.12 kl15:49:01,500UTC, WSLboot17186d7d-f395-4462-b8d2-9351b41298bd.
234kildeeiere uendret; begge små lineærestates SHA-verifisert utenmodellast.
Alle prosjekters prosesser/skriveFD/låser, GPU ogpendinglaunch/oppgaver ble
kontrollert somroot uten /proc-hull; kjent prosjektlås bleholdt tilshutdown.
Ingen jobb ble avbrutt. Ingen /f eller tvungenrestart.

Etterboot manglet den privateV4portproxyens listener. Kun eksisterende regel
172.30.224.1:38128→127.0.0.1:38127 ble slettet/gjenopprettet med sammeverdier.
To tidlige2sprober timedout; etterpå varforbindelsen tilgjengelig og eksisterende
avgrensede signertebootprobe bestod. Ingen certifikat/nonce/guard/endepunkt ble
endret. GX1GpuPowerLimit ogGX1HostTelemetryBridge kjører; CPU-cappedpreflight
og faktiskdiagnose bestod. Ny nativeGPU-trening hevdes ikke kvalifisert.
Kvittering H4_IDLE_MAINTENANCE_20261205_001_REVIEW.json/SHA
4ad1895145bbd0837b75497424267d6cb2e32d8b4a0661f80482d69a7ee533a3.
Siste planlagte kontroll05.12 kl19Oslo er UTSATT uten shutdown/retry:
H4_IDLE_MAINTENANCE_20261205_002_REVIEW.json. Den avsluttende Windows-
idleforespørselen returnerte exit1 før komplett PRE-kvittering. Statisk finnes
en feil med doble separatorer i det nye taskfilteret; stderr ble ikke bevart,
så eksakt runtimeårsak hevdes ikke. Ingen host-/forskningsfeil er bevist.
002 er forbrukt og skal ikke kjøres igjen. Neste planlagte kontroll må bruke
fersk kontekst, korrekt kanonisk tasksti og bevart stdout/stderr. Ingen ekstra
forsøk i samme heartbeat. Siste verifiserte faktiske omstart er fortsatt001.
Fremtidig vedlikehold følger samme vern; ingen gamle kampanjeadmisjoner,
automatisk shutdownretry, forskning eller åpning av trenings-/TESTporter.

Varig M5/MTF/26-månedersmål, åttefamilier og niendeD1/makrokontekst består.
GC/ekstern makro fortsatt utsatt; M1 forbudt i retning. Ingen Entry/Exit/broker/
ordre/live/paper/demo/spending/promotion. Ingen fast tapsgrense/holdetid.
TEST frajuli2026 erforseglet; juni2026 ergjenbrukt utviklingsVAL. Nåværende
historiskeutviklingstall er ikke uavhengigbekreftelse eller realisertøkonomi.
Én tungCURRENTjobb gjennomcappedrunner/vakter, frystkilde ogpolicy; stabilkontroll
omtrent15–30min, ingenminuttpolling. DATA/RUNS bareviaretentioneieren, ingensletting.
Push avferdigkode/docs/internepaths/aggregertebevis erautorisert; aldri rådata,
vekter,secrets ellerforcepush. Git erhistorikkilden.
