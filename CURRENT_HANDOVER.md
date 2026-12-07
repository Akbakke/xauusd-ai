# CURRENT HANDOVER — GX1, 07.12.2026

## Aktivt mål og statuseier

`M5_FIRST_HIT_DEV_JUNE_HANDOVER_READY_RUNTIME_FIX_QUALIFIED_FROZEN002_PENDING`.
Brukeren ba om overlevering. Hovedmålet er fortsatt aktivt og ikke oppnådd.
NEXT_RUN_POLICY er eneste statuseier, under `current_work.direction_low_adverse_work`.
Ingen aktiv jobb eller plan; alle seks globale porter er false. Ingen ny kjøring
skal utledes fra gamle godkjenninger. frozen001 er mislykket og forbrukt.

Arbeidssted: `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
Mac-mappen er lagring. Start med branch/log5, `bash scripts/gx1_handover.sh --check`,
hele GX1_RULES og dette dokumentet. Ikke start en ny gjennomgang av gamle bevis.
Evidensrot E: `/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
Eksakte referanser, status og videre rekkefølge står i
`E/M5_FIRST_HIT_DEV_JUNE_HANDOVER_20261207_001.json` (SHA 8107efeed42dff84a0bdab288a6d653d2b2633ac39b68211a3597f1cc3f1795b).

## Bekreftet gjort

- FullTRAIN2021–25/354550issues ga2,8324% lavere proper loss mot egenINITIAL-F32.
  Hazard-NLL forbedret0,90505%; normalisert mark-SSE21,95802%. Dette er fitted
  TRAIN-læring, ingen senere prognose-/tradingverdi. [Alle48H og bevis](docs/M5_FIRST_HIT_NATIVE_TRAINING_REVIEW_20261207.json).
- DATA001 er kvalifisert på alle6024June2026-issues: full kausal M5/M15/H1/H4/D1,
  frosne inputtransformer, korrekt issue-close/lukket M5-WilderATR14, UNKNOWN og
  cutoffJul1.63B96/hale72 er innen fryst TRAIN-støtte. Ingen modell/refit/TEST.
  Egne9outputs er fysisk FINAL19-bevart; JSON-review14/14 og integrert review
  `E/M5_FIRST_HIT_DEV_JUNE_DATA_INTEGRATED_REVIEW_20261207_001.json` består.
- frozen001 feilet etter36,659673s ved runtime-skjema før modellkopiering:
  modellkonstruksjon1/checkpointlast1/restore0/forward0/score0/optimizer0.
  CLAIM/TERMINAL/logger og SOURCE403 er bevart. Gate FAILED_CONSUMED1/0/0;
  `E/M5_FIRST_HIT_DEV_JUNE_FROZEN_RUNTIME_FAILURE_REVIEW_20261207_001.json`.
- Årsaken er isolert: aktive CUDA-/FP32-flagg ble sendt til kompatibilitets-
  kontrollen, som krever komplett `plan.metadata.runtime`. Produksjonsrettelsen
  endrer bare dette ene kallargumentet. Aktivt utførelsesbevis bevares.
  Kontraktnavnet og én testforventning flyttes001→002, siden001 er forbrukt.
- Tre fokuserte CPU-tester består med reell runtime-/skjemavalidering, ikke
  no-op-mock.294kildebookends like, ingen genuin payload/CUDA/forward/optimizer.
  Kvittering `E/M5_FIRST_HIT_DEV_JUNE_RUNTIME_REPAIR_FOCUSED_20261207_001_RECEIPT.json`
  SHA3fbe070ae9c010f1378203f07c84cc217f5e3954acacadfacd79b1bf407340d1.
  Originale32metoder/51undertester og øvrige beståtte kontroller gjenbrukes.

## Ikke gjort og neste nødvendige steg

Ingen juni-prognose eller juni-score finnes ennå. frozen002 har ingen plan,
ny source-Q, preflight, SOURCE eller engangsadgang. Tidligere Qb22 tilhører
kilden før rettelsen og må ikke brukes mot nåværende kilde.

1. Lag **bare private backupv021** fra fungerende v020. v021 er ikke implementert;
   de tre hjelper-/testfilene og gjenbruksbeviset er bekreftet fraværende.
   Bevar alle v020-bytes/roller og fysiske/numeriske kjerner via inversjonsbevis.
   Legg til bare eksakt frozen002 og de fire navn-/pin-avhengige inngangsvaktene.
   Original Scope840/proposed_names001 og DATA001-seals beholdes; amendment002
   autoriserer002 via obligatorisk `Q.source_amendment`. DATA-parent bruker
   opprinnelig v020-sti/pins. Kvalifiser bare nye fokuserte metadatavakter i4G-cap.
2. Publiser faktisk source-Q for gjeldende endelige HEAD/294eiere med
   `source_amendment` = amendment002 SHA8d32cc5ab89c537bf6c4661a1d32664b23229c7096c05cf9aff11754b4ebd280.
   De290andre eierne og alle modell-/loss-/statistikk-/normaliseringsfunksjoner
   er uendret. Bare fire kildepins er oppdatert; eksakte verdier finnes i JSON-overleveringen.
3. Gjenbruk ferdig, **ukjørt** `E/gx1_first_hit_dev_june_frozen_plan_payload_20261207_002.py`
   SHA6a22af896d15ef52f636280fd6b9738e88f129de9f89d0208976e417b5ba4861.
   AST/inversjonsbevis finnes, men ingen import/kompilering/kjøring er utført.
   Kjør én faktisk metadatakompilering i audit4G med ekte ny Q/HEAD, registrer
   frozen002 PREPARED, og kvalifiser eksakt20G-preflight/fersk signert+NVML200W,
   fysisk SOURCE og ny engangsadgang. Ingen gammel plan relanseres.
4. Les egen SCI-FINAL3694 modell-only på alle6024June-issues:63B96forwards,
   25inputs/14åpninger/7outputs, null optimizer/backward/refit. Bevar FINAL og
   sammenlign alle48H/begge sider med begge frosne referanser på samme DEV-kohorter.

Dette ligger innen stående lokal autoritet; neste integrator trenger ikke spørre
brukeren på nytt om allerede autorisert klargjøring. Én capped tung CURRENT-jobb,
alle vakter/TF/genuine indikatorer bevares. Juni er gjenbrukt utviklings-VAL;
TEST/live/paper/broker/ordre/spending/promotion og ekstra trening er stengt.
Én issue-M5-ATR14/close gjelder alle48horisonter5–240min; ingen TF-spesifikke
fem grenser. Beregningshorisonten er ingen holdetids-/stopregel.

Detaljert SCI er COMPLETE/exit0, forbrukt1/1/0, modellfit fra fersk factory;
FINAL58 og integrert review er bevart. Ingen ekstra epoch eller relansering.

COLD er COMPLETE/exit0 og forbrukt1/1/0. Eget CURSOR001 ble gjenopptatt i en
ny prosess; ett tail22-steg ga eksakt full10-/outside-paritet mot eget
REFERENCE_CURSOR002. Worker45,293600s,1forward/1backward/1update/22rader,
eksakte38tellere/13åpninger. Egne outputs er fysisk FINAL28-bevart og uavhengig
review12/12 består. COLD-gaten er stengt. SCI er senere fullført fra fersk factory uten tekniske initializervekter.

WARM er COMPLETE/exit0 og forbrukt1/1/0. To genuine AdamW-steg og én
etterfølgende gradientprobe fullførte49,600244s, med3forwards/214rader og
eksakte38tellere/11payloadåpninger. Alle direkte gradienter er finite og null
utenfor støtte; encodergradientens L2=0,030629749096. To egne full10-checkpoints
er skrevet og lest tilbake. Dette beviser teknisk kontakt, ikke prognoseforbedring.
WARM-gaten er stengt. Egne outputs er fysisk
FINAL30-bevart og uavhengig review15/15 består. Egen COLD er nå fullført, se
over. SCI fullTRAIN-fit er også fullført.

WARM/COLD/SCI-kildeutvidelsen er kvalifisert:56/56nyeCPUtilfeller og uavhengig
statisk review15/15. INITIAL-funksjonene og modell/targets/loss/oppskrift er
bevart. Bare additiv treningrute i capped-script; gamle bytes/vakter gjenskapes
eksakt. Gamle59+63kvalifiseringer gjenbrukes. WARM er senere gjennomført som
oppsummert over. COLD er også fullført; vitenskapelig fullTRAIN-fit er nå fullført og forbrukt over.


Ny native INITIAL fullførte1385,471942s: modell1/3694B96-forwards/all354550rader,
oppdateringer0. Råfactoryutganger og state/RNG/modes er eksakt bevart.
ModelF32-score2,4745342042900424 mot frosset F64-konstant2,4745342042900567;
dette er fabrikkbaseline, ingen læringsforbedring. Egne INITIAL.pt/råprediksjoner
er fysisk FINAL25 fullsync/hash/readback-bevart og uavhengig review15/15 består. INITIAL-gaten er stengt.


INITIAL-planen er fullført og forbrukt1/1/0. Source95fd bandt290eiere/38tellere/12åpninger.
Metadata-preflight og SOURCE339 er kvalifisert og fysisk bevart. Første
telemetritimeout er bevart; ny signert lesing og preflight bestod uten endring
av tjeneste, kilde eller vakter. INITIAL-gaten er stengt; ingen relansering.

DATA-plan `M5_FIRST_HIT_TASK_DATA_20261207_001` er COMPLETE/exit0, forbrukt 1/1/0.
Privat produsent/backup har 13 unike fokuserte metoder kvalifisert som 8 første
PASS og 5 separat rettede TEST-forventninger; produksjonskoden er uendret.
Metadata-preflight og uavhengig 11-punkts planreview består; fysisk SOURCE326 er fullsync/hash/readback-bevart.
286 kildeeiere er bundet til ef019c3bf. Alle seks globale porter er stengt.
Kjøringen brukte 71,304916 s i audit4G; NN/optimizer=0. Egne åtte outputs er FINAL24-bevart.


Den nye første-treff-oppgavens opt-in-kilde er uavhengig gjennomgått.
50 unike fokuserte syntetiske CPU-tilfeller er kvalifisert: 49 opprinnelige PASS
og én konkret testisolasjon rettet og bestått separat; ingen produksjonskode
ble endret for testrettelsen. Original FAIL-kvittering er bevart. Én issue-M5-Wilder ATR14 og startpris gir samme
0,5-ATR-prisgrense gjennom alle 48 horisonter; M5/M15/H1/H4/D1 er fortsatt
fulle genuine inputs, ikke fem terskelskalaer. Eget kompakt ledger og nye
TRAIN-statistikker er nå kvalifisert på alle 354550 rader og 96 hazardhoder. [DATA-bevis](docs/M5_FIRST_HIT_TASK_DATA_REVIEW_20261207.json). Ny native INITIAL er nå gjennomført;
læring og senere generalisering er ikke testet. Ingen DATA-/treningsjobb er
admittert av SOURCE-scope alene. DATA-planen er nå forbrukt; ingen jobb kjører. Metoden står i [NATIVE_LEARNING](docs/NATIVE_LEARNING.md).

Forrige selector-terminal: `M5_H48_JOINT_SELECTOR_05ATR_20261207_002`, COMPLETE/exit0,
155,566713s.3NPZ/12felt/6SHA/9åpninger;nullNN/fit.288kandidat-/96fullakse-/960par-/
384beholdt-/avstått-grupper målt på alle48H/begge modeller.96førstehit-referanser
er eksakt uendret og C=B-side på felles valgte issues. Plan forbrukt1/1/0; alle
seks globale porter og joint-gaten stengt. SOURCE67 og FINAL22 er fysisk fullsync/hash/readback-bevart; review15/15 består.
Integrert sluttbevis og all48H-vurdering er registrert i policy. Ingen aktivjobb eller adopsjon av ny selector.001forblir retired0claims.

FastParetoC gir ingen konsistent felles kvalitetsforbedring. Dekning normal
41,820–74,185%, reverse72,896–99,015%; ingen ugyldige/negativeMAE-/ordensbrudd.
CvsB på felles issues er identisk0 og er ingen forbedring. Beholdt mot avstått B
har blandede treff-/risikofunn. På samme C-valgte issues mot terminalA er event-
forskjellens øvre identifikasjonsgrense<0 ved14normal/21reversehorisonter, aldri
nedre>0. Pairedriskens OHLC-mean-differansebounds omfatter0 vedalle48/beggemodeller.
Dette gjelder én fast regel på TRAIN, ikke alle mulige felles metoder eller
årsaken til hele treningssvikten. Ingen selector er promotert.
[Alle48H](docs/M5_H48_JOINT_SELECTOR_05ATR_REVIEW_20261207.json).

Forrige førstehitterminal: `M5_H48_FIRST_HIT_RISK_05ATR_20261207_001`, COMPLETE/exit0,
259,810914 s; 3NPZ/12felt/6SHA/9åpninger; nullNN/fit. Alle48H/begge sider,
96wholeaxis-/5760frosnebin-paneler er målt. Plan forbrukt1/1/0; alle seks globale
porter og firsthit-gaten er stengt. SOURCE57 og FINAL22 er fysisk fullsync/hash/readback-bevart; review15/15 består.
Integrert sluttbevis og all48H-vurdering er registrert i policy.
På samme275977kjente4timeUP-treff: øvre MAE-mean1,79037global mot0,95907førstehit
(−46,432%); DOWN1,75175mot0,93444(−46,657%,273699rader). Første5min er identisk;
gjennomsnittene for begge bounds er lavere før førstehit ved alle47lengrehorisonter. Dette korrigerer
tidsmålet i vurderingen, ikke prognosene eller modellen.

Ved240min bevares37643UP/37386DOWN tidligere sikre førstehit der originalHmasken
er UNKNOWN. OriginalUNKNOWN50783 er uendret; avledet uavklart13140/13397.
Førstetid-uidentifisert=0 på alle48H i dette datasettet; ingen generell imputering.
Alle48H/4modell-sidegrupper har høyere gjennomsnittlig førstehit-L/U i topp enn bunn
for egen og motsatt MFE-rangering; ingen-treff-adverse er også høyere i topp.
Dette støtter aktivitets-/risikoutveksling, ikke en kausal dom over alle modellhoder.
Denne førstehitkontrollen rangerte MFE; felles MAE-sidevalg er senere vurdert i002 over.
[Alle48H](docs/M5_H48_FIRST_HIT_RISK_05ATR_REVIEW_20261207.json).

Intrabar L/U er konservative bounds; ingen-treff-adverse gjennomH er ikke realisert
tap. WholeTRAIN-desiler er retrospektive, ikke kvalifiserte inngangsgrenser.
Ingen ny modell/fit eller aktivjobb. Generalisering/økonomi/edge er ubevist.

Brukeren presiserer nå: en stor nok framtidig high/low-spike er et positivt utfall
selv når close returnerer omtrent til utstedelsesprisen. Hovedkriteriet er derfor
kausalt forutsagt gunstig MFE over støysperren, helst liten pre-MFE-MAE, ved alle
5-minutterssteg til flere timer. Terminal/netto-close er støtte, ikke eneste dom.
Siste vurdering la for stor vekt på terminalretning. Modellenes forbedrede MFE/MAE
må nå vurderes mot dette primærkriteriet. Opp/ned-hendelser kan begge inntreffe;
ukjent OHLC-rekkefølge og konservative MAE-grenser beholdes. Framtidig high/low
kan aldri være input til selve prognosen eller bevise inngang/fylling/profitt.
Brukeren har valgt 0,5 ATR14 som første forskningsgrense for gunstig issue-relativ
MFE på hver side, med kausal M5-WilderATR14 ved utstedelsen. Event=MFE>=0,5;
close-retur kansellerer ikke eventet, begge sider kan inntreffe. Modellenes
MFE-middelverdier er ikke kalibrerte event-sannsynligheter. Eksisterende MAE-mål
gjelder før første gunstige ekstrempunkt, ikke nøyaktig risiko til første0,5-treff.

Forrige eventterminal: `M5_H48_MFE_EVENT_05ATR_20261207_001`, COMPLETE/exit0,
167,859161s. Tre NPZ/12felt/6SHA/9åpninger; nullNN/model/fit. Alle48horisonter,
begge sider/modeller og tre prognoserangeringer med ti desiler er rapportert.
Plan er forbrukt1/1/0; alle seks globale porter og eventporten er stengt.
SOURCE57 og FINAL22 er fysisk fullsync/hash/readback-bevart; uavhengig12/12 består.
Integrert sluttbevis og alle48horisonter er registrert i policy. Ingen aktivjobb.

Direkte funn på alle48horisonter: begge MFE-prognoser rangerer samme sides0,5-event
nesten like godt. Gjennomsnittlig absolutt AUC-forskjell er0,00075–0,00123. Dette
er konsistent med felles aktivitetslæring, ikke bevis for bare volatilitet.
Normal5minUP: eventrate39,1569%, øverste egenMFE-desil53,1934%. Alle fire modell-/
sidegrupper har høyere topdesil-eventrate enn egenprevalens ved alle48horisonter.
Men både lower/upper-MAE før globalt gunstig ekstrempunkt er høyere i top enn bunn
overalt. Første0,5-treff-risiko ble ikke målt i denne eventauditen; senerekontroller er oppsummert over.

Opp/ned-kontrastens rangering bytter mønster ved ALLE48horisonter: normalUP-AUC
0,5204–0,5947/DOWN0,4096–0,4732, reverseUP0,4468–0,4723/DOWN0,5325–0,5523.
Besøksordrefølsom sidekvalitet er målt; ren årsaksforklaring/forgetting er ikke isolert.
Begge0,5-events inntreffer i5,689%/61,081%/80,979% ved5/60/240min på egneknown-kohorter.
Det er ingen felleskohort-/uavhengig-stikprøve-påstand eller bevist handelsøkonomi.

[Alle48horisonter](docs/M5_H48_MFE_EVENT_05ATR_REVIEW_20261207.json). Resultatene er
fittedTRAIN. WholeTRAIN-desilene er retrospektive, ikke kvalifiserte inngangsgrenser.
Samme kausale M5-ATR14 ved issue brukes for alle48horisonter. Alle femTF er inputs,
ingen egen ATR/terskel per input-TF. Ingen ny modellendring/trening eller aktivplan.

Forrige nullNN årsaudit002 er uavhengigreviewet og SOURCE53/FINAL22 bevart.
Kontinuerlig MFE/MAE-læring og stokastisk besøksordrefølsomhet er målt;
terminalfeil alene avviser ikke brukerens spike-muligheter.
[Primærvurdering](docs/M5_H48_MATCHED_YEAR_PATH_PRIMARY_REVIEW_20261207.json).

Begge fulle TRAIN-fits er bevart: normalSOURCE338/FINAL55, reverseSOURCE347/FINAL57.
Reverse besøksrekkefølge endret signskjevhet kraftig og svekket pooledterminal-MSE,
men forbedret samlet MFE/MAE-dominert336head-feil ytterligere0,5008% motnormal.
Det er ikke en tilstrekkelig dom over spike-/mulighetsprognosene. Alle fem år erTRAIN;
generalisering, gjennomførbar handel og edge er fortsatt ubevist.

## Påviste forhold i den aktive modellen

Den opprinnelige modellen brukte fem TF-inputs, men bare sju M5/300s-mål.
Høyere-TF-inputs betyr ikke at prognoser over timer/dager er trent eller kvalifisert.
FINAL/TRAIN96-auditene fant kontakt fra alle seks tapsgradienter til 88 familie-/TF-
ruter og 557 tensorer. Ingen genuine kontinuerlige felt var frakoblet på panelet;
82 nullpartials var 75 dedupliserte kontekstaliaser og 7 nominelle kategorier.
Dette beviser kontakt, ikke individuell indikator-/TF-nytte.

LowerMAE og kontrast motvirket hverandre lokalt i 30/35 backbonegrupper, men samlet
F64-AdamW-forslag støttet kontrast. 99,9853% av forslagsnorm² var backbone; rå
readoutgradientdominans beviser ikke stillestående backbone. Ingen parameter ble
oppdatert i denne diagnosen. Native endelig steg/historisk årsak er ikke isolert.
[Gradient](docs/M5_FINAL_TRAIN96_GRADIENT_REVIEW_20261206.json),
[optimizer](docs/M5_FINAL_TRAIN96_OPTIMIZER_REVIEW_20261206.json).

## Matchet lower-supervisjonskontroll er fullført

Én ny arm fjernet bare direkte lowerUP/DOWN-loss: ACTIVE(0,1,3,4,6)/original7.
Samme genuine inputs/TF, factory/RNG/seed, targets/masker/RMS, physicaldecode,
batchorden, AdamW/clipping og to F1-pass/1472updates. Egen INITIAL matchet originalens
hele FIT-prognoser bitidentisk; WARM/COLD beviste headmasker, kontakt og full10-paritet.
Originalkontrollen ble gjenbrukt, ingen ekstra controlfit eller tekniske initializervekter.

| Q/A MSE-endring ny−original, ATR²; positivt er verre | Q | A |
|---|---:|---:|
| FIT pass2 |+0,000533449645|+0,000785339193|
| SCORE2022 |+0,000276689405|+0,000461349593|
| SCORE2023 |+0,000230335871|+0,000486846838|

Begge kontraster forverres på alle tre populasjoner. Begge er også verre enn egen
FIT-konstant i 2022/2023. Dette svekker den konkrete hypotesen om at direkte lower-
supervisjon er hovedårsaken i dette ene matchede oppsettet; det opphever ikke lokal
motvirkning eller beviser generell indikatorunyttighet. Common-feil kan falle mens
kontrastfeil øker: MSE(eU−eD)=MSE(eU)+MSE(eD)−2E[eUeD].

Frossen egenFINAL2023: COMPLETE181,819988s, 277B256/tail28, 70684 issues med
70427 known/257 UNKNOWN beholdt. Null updates/optimizer/refit; full10/RNG/modes og
alle bokender bevart. Vitenskapelig NOT_QUALIFIED: 6 gunstige punktfortegn, men bare
4/12 intervaller støtter, alle mot egenT; ingen mot LONG/SHORT. Gamle/nye selekterte
pathmidler ble ikke sammenlignet på ulike kohorter. 2022/2023 er eksponert utvikling.
[Samlet årsakskontroll](docs/M5_MATCHED_LOWER_SCIENTIFIC_REVIEW_20261206.json).
Science SOURCE382/FINAL136 og frozen2023 SOURCE447/FINAL183 er fysisk verifisert.
Ingen adopsjon, TEST, handelsøkonomi eller stabil edge er kvalifisert.

## TRAIN-støtteauditen er nå gjennomført

[Samlet bevis](docs/M5_TRAIN_ISSUE_RELATIVE_5TF_TARGET_SUPPORT_REVIEW_20261206.json).
Én eksisterende F1_NPZ, bare issue_ns/source_rows/regression/regression_mask/
regression_available_ns: 1NPZ/5 arrays/2 SHA-bokender/3 åpninger, null NN/model/fit/
features/PT/SCORE/TEST. 70579 issues og alle UNKNOWN beholdt. 35 kolonner, header-
hasher, akser, known-domener, UNKNOWN NaN/−1 og endpoint=issue+varighet<foldcutoff
bestod. Rene issue-vinduer på 5/15/60/240/1440min, ikke neste hele native TF-bar.
ATR er per TF etter deklarert kontrakt; den ble ikke rekonstruert fra rådata.

| TF | Terminal known | Alle seks path known | Alle sju samtidig | Nullbatcher terminal / hvert path-hode |
|---|---:|---:|---:|---:|
| M5 |70311|70311|70311|0 / 0|
| M15 |69794|69871|69775|0 / 0|
| H1 |67486|67901|67373|0 / 0|
| H4 |65429|60215|57959|0 / 1, kun tailbatch735|
| D1 |56483|13002|0|94 / 552|

736 B96-batcher/tail19: bare 95 har positiv støtte for alle35; 641 har minst ett
nullhode. 3412 hode/batch-par har null støtte: 3406 D1 og 6 H4. D1 terminal/path-
kjente sett er helt disjunkte; 1094 issues har ingen av dem. Derfor er også all35-
radinterseksjonen null. D1 har ingen terminal- eller path-støtte i batchene
181,667,668,721,722. Alle heltallslukkinger stemmer; uavhengig review1612/0avvik.

Viktig: dagens WIDTH7 maskedMSE krever positiv knowncount per hode/batch, ikke
samme kjent rad for alle hoder. Radinterseksjon0 alene forbyr ikke koordinatvisloss.
Det konkrete hinderet for en utvidelse med samme støttekrav er de 641 nullbatchene.
Dagens M5-only-loss har støtte i alle batcher; dette forklarer ikke M5-fit-svikten.
Ingen 35-outputmodell, ny loss eller ny trening er kvalifisert.

SOURCE297/FINAL29 er F_FULLFSYNC/hash/uavhengig readback-verifisert på separatMac.
Inputarkivet ae5ba534… er allerede dekket av EVENTS_001_FINAL; ingen ny råkopi.
Støttefunksjonen er additiv i eksisterende metrics-eier, gammelt funksjonsprefiks er
byteuendret. 61metrics-,20metadata-/operator- og37backupguard-cases bestod. Første
57-feltsforventning ble rettet før plan/payload til certens faktiske56 felt; feillogg
bevart. Ingen masker, censor, priser, kalender eller modell ble endret i auditen.

## Råklokkeaudit er fullført; D1-støtten er forklart

[Samlet bevis](docs/M5_F1_TEMPORAL_GAP_CLOCK_REVIEW_20261206.json).
Plan d801f839… brukte 2NPZ/16felt/4SHA/6åpninger/1replay og null pris/ATR/features/
NN/model/fit/SCORE/TEST. Alle70579 issues og UNKNOWN beholdt. Kilde/API/operator/
policy/inputbokender bestod. Alle12 temporalfelt/3952424celler ble gjenskapt uten
ett avvik: endpoints, maturity, terminal/pathmasker, censor, expected/observed/
missing, firstgap/prefix og referenceavailability. Ingen temporal off-by-one eller
projeksjonsfeil er påvist. 99metrics-/50operator-/48backupguard-cases bestod.

F1-klokken:104243 BARSTARTslots =29988ukestengt+74255forventetåpne. 3401forventede
slots mangler; ingen observerte barstarter er ukestengt. 2496/3401 (73,3902%) er
mandag–torsdag17:00–17:55 America/New_York,48faser med52forekomster hver.905andre
mangler er UNKNOWN. Gjentakelse er ikke en autorisert kalenderregel.

D1:56483terminal-only/13002path-only/0begge/1094ingen; alle modne, alle savedscale
kjente. Alle terminal-only har et hull;54360 (96,2413%) har første hull kl17NY.
Alle path-only har endepunktets BARSTART i deklarert ukestenging. Dette forklarer
D1-disjunktheten under dagens ukeklokke, uten pris-/ATR-/kalenderreparasjon.
M5 har70311/70579kjente (99,6203%);268UNKNOWN =48ukestengte endpoints+220neste-slot-hull.
Dette forklarer ikke svak M5-FIT-læring.

Kilde er autentisert OANDApractice XAU_USD/M5 MBA, bar_start_utc. Manifestca0012e5…
og to produsentsnapshots har bare ukestenging [fredag17,søndag18)NY; rå plan/result
har closure_authority=null. Ingen historisk daglig-/helligdagsregel er bundet.
Nåværende offentlige OANDA/Canada-tider og API-definisjoner er sett som primær
kontekst, ikke datert2021-autoritet for denne practice-tapen. Ingen kalenderendring.

F1 EVENTS er allerede ownfold-projisert til2022Jan1, ikke urørt RAWglobal2026Jan.
Alle klokke-/histspørringer var F1-only; fullråissue_ns på1215513strengt førseglede
verdier ble autentisert separat. Endpointslot er endpoint−300s. D1 betyr1440min.
F1ae5ba534… er fysisk dekket av EVENTS_001_FINAL. Rå49be65ca… er separat Mac-bevart
som den opprinnelige20261119-produsentens eget output, femmedlemmer og ingen omkjøring.
Ny klokkeSOURCE/FINAL kopierer ingen råinputs. Begge fikk F_FULLFSYNC/hash/uavhengig
medlemsreadback. Ingen checkpoints eller mål ble skrevet.

## M5-geometri er allerede målt; ingen duplikataudit

[Revidert kilde-/bevislesning](docs/M5_SINGLE_BAR_TARGET_GEOMETRY_REVIEW_20261206.json).
Eksisterende FIT_PASS002_DIAGNOSTIC679c5f26… fra lukket M5_DIRECTION_PATH_DIAG ble
SHA-autentisert og gjenbrukt, ingen NPZ eller nye tester. For én framtidig bar er
U=(H-r)/s,D=(r-L)/s; upperUP=D+,upperDOWN=U+, lower er åpningsgapets ±positive deler.
Q=U-D og A=U+−D+ har samme realiserte fortegn, men er bare numerisk like når
L<=r<=H. Av70311kjente ligger4759referanser overH og4667underL;60885har Q=A.
Målidentiteter og alle13lineære ulikheter hadde0avvik. Ikke tving ikke-lineære
radidentiteter eller samme Q/A-fortegn på betingede modellmidler.

Original FIT_PASS002 har derimot17292brudd på upperUP>=MFE_DOWN og8664på
upperDOWN>=MFE_UP, utover F32operandavrunding; maks0,03204/0,03346ATR. Ytterligere
1097/513brudd finnes på motsatte øvre grenser. Dette er målt inkonsistens, ikke
påvist læringsårsak. Eksisterende13lineære mean-begrensninger er forventningsgyldige.

## Convex-FIT-kontrollen er gjennomført

[Samlet bevis](docs/M5_FIT_CONVEX_MEAN_COHERENCE_REVIEW_20261206.json).
Én capped CPUaudit4G/512M,2NPZ/9felt/4SHA/6åpninger/1projection. Null NN/
updates/model/fit/features/PT/pris/ATR/SCORE/TEST. Alle70579valid/projectable;70311kjente
og268UNKNOWN beholdt i samtlige koordinat-/Q/A-sammenlikninger. 23061rader flyttet,
47518allerede feasible. Én sweep,0unconverged; største relative KKT-rest2,382e−16.
Alle13brudd utover operandavrunding forsvant. Mål/originalprognoser er uendret.

| FIT MSE,ATR² | Original | Projisert | FrossenFITkonstant |
|---|---:|---:|---:|
| Q |0,746130738031|0,746138440377|0,747618604787|
| A |0,731293758754|0,731275666935|0,732612604356|

Mean7normalisert0,573312402208→0,573307554213, mekanisk forbedring4,848e−6.
Q ble7,702e−6verre; A1,809e−5bedre. Fortegnriktig falt14Q-/16A-rader. Dette er ingen
felles Q/A-redning. Inkonsistens i frosne outputs er utilstrekkelig som forklaring/
løsning alene; ny gradienttrent coherenthead, komplett convexhull og generalisering
ble ikke testet. Ingen ONLINE-adopsjon eller endring i modell/vekter/loss/kalender.

120metrics-/77operator-/56backup-cases kvalifiserte. Første119PASS/1historiskprefix-
fixtureFAIL og fokusert rettelse1PASS er bevart. Kun13map-literal ble delt somkonstant;
AST-verdien er identisk og opprinnelig historiskhash beholdt ved tilbakeføring.
SOURCE306/FINAL27 er F_FULLFSYNC/hash/uavhengig medlemsreadback-verifisert. Nye
backups kopierer ingen inputarkiver; eksisterende DATA/SCI-finaler dekker inputs.

## Brukeravklart hovedoppgave: retning med liten motbevegelse over flere timer

[Input-/horisontgjennomgang](docs/M5_SEQUENTIAL_AND_MULTI_HOUR_ALIGNMENT_REVIEW_20261206.json).
Brukeren presiserte nå at prognosen gjelder5,10,15…minutter og videreflere timer.
Oppgang etterén time er korrekt timeutfall selv om én tidlig5minbar falt; en liten
motbevegelse er akseptabel men skal helst unngås og teller i kvaliteten før MFE.
Første konkrete arbeidsprofil er48horisonter5–240min, konfigurerbar; firetimer er
et teknisk første arbeidsområde, ikke maksimalholdetid eller hevdet brukergrense.

Ved den opprinnelige gjennomgangen hadde modellen bare sjuM5/300s-utganger.
Dette supervisjonsmismatchet er siden adressert med H48; stabil sidekvalitet og
generalisering er fortsatt ikke kvalifisert. Dette er ikke et bevis for at
indikatorene mangler signal eller en komplett forklaring på svakM5-læring.

Sekvenskonsum er faktisk tilstede: local96×261, M5TF16×256,M15=64×256,H1=96×256,
H4=96×256,D1=252×256. Alle75kontinuerligectx-felt finnes også i lokalhistorikken.
Provider holderstigendeorden ogclose<=issue. Heleposisjonskodede vinduer gårgjennom
Transformer førmean+last-pooling ogfamilie/TF-fusion. Ingen vedvarendehidden/KV/
BPTT-graf mellom issuebatcher; vekter/AdamW fortsettermellombatcher/pass. Finitte
vinduer er ikke snapshot-only.26måneder gjelder datasettdekning, ikke26måneders
énforward. GC/MBP/eksternmakro er fortsatt utsatt i aktivpureXAU-profil.

## Neste arbeid: måle læring på første-treff-oppgaven

Egen fullTRAIN INITIAL er gjennomført og kvalifisert. SOURCE339 og FINAL25
er fysisk fullsync/hash/readback-bevart; uavhengig review15/15 består.
[Baselinebevis](docs/M5_FIRST_HIT_NATIVE_INITIAL_REVIEW_20261207.json).

Neste nødvendige kildeendring er en avgrenset WARM/COLD/SCI-utvidelse i de
eksisterende første-treff worker-/eksekveringseierne og deres tester, med
separat treningsschema/rute. Modell, targets, proper loss, genuine inputs,
backbone, normalisering og AdamW-oppskrift beholdes. Ny egen SOURCE-scope tillater kun denne kildeutvidelsen og fokuserte CPU-kontroller;
ingen faktisk WARM/COLD/SCI-plan eller trening er admittert.

Gjenbruk full10/checkpoint/cursor-mekanikken fra gammel horizon-eier. Nytt tap
og rapporter bruker NLL/exposure/events/mark-SSE; de gamle syvhodetensorene
og target_mask kan ikke brukes. SCI starter fra fersk egen factory, aldri
INITIAL- eller WARM/COLD-vekter. Helt tomme batcher forbruker cursor uten
optimizer/scheduler/EMA. Alle3694rader av batchstøtte er kjent fra eget DATA.

Finalreadout forblir B96: én full passering gir3694train+3694score =7388forwards
og709100forwardrader. All score summerer komponenter før divisjon på egen2N.
Framtidig faktisk WARM/COLD og fit krever ny konkret SOURCE-Q/plan/preflight/
fysisk SOURCE/éngangsadmisjon; alle seks globale porter er nå stengt.

Kalibrering, senere generalisering, indikatorenes merverdi og økonomisk edge
er ubevist. TEST forblir forseglet.

## Arbeidsgrenser

Bare `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`; Mac er lagring.
Les GX1_RULES.md helt, branch/log og `bash scripts/gx1_handover.sh --check`.
Bevar33 private untracked NATIVE_TA_OOF-planer. BLOCK_DIRTY_WORKTREE og bredere
OPEN_QUALIFICATION_REQUIREMENTS er forventet observasjon, ingen admission.
Eksakt kvalifisert lokalt steg kan registreres under stående autoritet uten nye
rutinespørsmål. Én capped tungjobb; kilde/policy fryses under faktisk kjøring.
Stabil langkjøring sjekkes omtrent15–30minutt, ingen minuttvis modellpolling.
Ingen M1/GC/ekstern makroinnføring, TEST, broker/handel/spending/promotion.
DATA/RUNS ryddes bare med retention-eier. Ingen sletting eller omstart inngår her.
Evidensrot `/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001`;
Mac `/Users/andrekildalbakke/GX1_BACKUP/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
Indikator-/TF-verdi, timer/dager-prognoser, generalisering og handelsnytte gjenstår.
