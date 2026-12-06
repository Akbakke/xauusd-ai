# CURRENT HANDOVER — GX1, 06.12.2026

## Aktivt mål og statuseier

`M5_CAUSE_DIAGNOSIS_ACTIVE_F1_TEMPORAL_GAP_CLOCK_PREPARED`.
Brukeren ba 06.12 om å avdekke hvorfor genuine indikatorer på fem tidsrammer
ikke gir stabile prognoser om nyttige markedssvingninger med liten konservativ
MAE før MFE. Målet er aktivt og ikke oppnådd. Teknisk PASS er ikke prognosenytte.
NEXT_RUN_POLICY er eneste statuseier; prosess og eksakte kvitteringer overstyrer prosa.

Siste ekte terminal: `M5_ISSUE_RELATIVE_5TF_TARGET_SUPPORT_20261206_001`,
COMPLETE/exit0, forbrukt 1/1/0. Den har eksplisitt source_unchanged=true og
TEST=false. Ingen aktiv jobb; én ny separat klokkeplan er forberedt, ikke admitted. Alle seks globale treningsporter false.
Alle tidligere fit-/inference-/auditplaner er fortsatt lukket og forbrukt.
Klokkekilden er kvalifisert. Én fersk clockplan er forberedt; metadata-only exit0/0binary og SOURCE304 er fysisk verifisert; admission gjenstår.

## Påviste forhold i den aktive modellen

Modellen bruker fem TF som inputs, men superviseres bare på sju M5/300s-mål.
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

## Neste falsifiserbare kontroll: uavhengig tids-/gapklokke

Statuseier: `next_F1_temporal_gap_clock_audit`. Scope og metadataproveniens ligger i
policy. Kilde og fokuserte vakter er kvalifisert. Ny separat one-use plan er forberedt; ingen payload/admission ennå.
Plan d801f839… binder 274eiere, 2NPZ/16felt/4SHA/6åpninger/1replay og null NN/fits.
Metadata-only exit0 uten CLAIM/binary. SOURCE304 er fysisk Mac/F_FULLFSYNC/readback-
verifisert; inputarkivene er ikke kopiert i den nye jobbens SOURCE/FINAL.
D1-mønsteret må avklares før et større treningsmål tas i bruk.

Additiv temporal-only replay i eksisterende metrics-eier er statisk kontrollert mot
gather_issue_path og project_raw. Gammelt funksjonsprefiks er byteuendret. 99metrics-,
50operator- og48backupguard-cases bestod under capped4G/512M; 274kildeeiere inkluderer
ukeklokken eksplisitt. To rapportfeil ble rettet før ekte payload: saved-cohort
firstgap bruker lagret felt, og observerte ukestengte slots bruker samme gridgrenser.
Rå TARGETS49be65ca… fra den opprinnelige, lukkede20261119-produsenten er nå separat
Mac-bevart med fem medlems-hasher/F_FULLFSYNC/uavhengig readback. Dette er bevaring
av produsentens eget output uten omkjøring; ingen ny klokkeaudit kopierer råinputs.
F1ae5ba534… er fortsatt dekket av EVENTS_001_FINAL. Faktisk replay er ennå uprøvd.

Kildekontrakten ekskluderer bare ukestenging [fredag17:00,søndag18:00) America/New_York,
ikke deklarerte daglige pauser/helligdager. Expected/missing gjelder BARSTART; riktig
endpoint-slot er endpoint−300s. Full path kan være kjent når endpointet ligger i
ukestenging, mens eksakt terminal forblir UNKNOWN. Daglige kildehull kombinert med
ukestengte endpoints er en plausibel forklaring, ikke en bevist feil eller off-by-one.

Neste minimum er temporal-only replay av de eksisterende F1-tids-/censor-/tellefeltene
mot bare issue_ns fra den autentiserte råtapen. Ingen pris-/ATR-/featuredekoding,
regenerering, maskereparasjon eller ny læring. Sammenlikn expected/observed/missing,
firstgap/prefix, eksakt terminal og originale masker/censor. Gjentakende hull er
ikke automatisk autorisert markedslukking. Klokkeeieren må bindes eksplisitt; den
ligger utenfor de tidligere273 jobbeierne.

F1 i EVENTS_001 er fold-projisert til 2022-01-01, inkludert path_mature og censor,
ikke urørt RAW_001 med global2026-01-cutoff. Endpoint er uendret. Reproduser samme
project_raw-semantikk og spør aldri etter F1-observasjoner ved/etter cutoff.
Rå issue_ns-feltet har 1215513 elementer fra 2009-06-01T00:05Z til
2026-06-30T23:55Z ifølge autentisert originalprodusent. Siste verdi er strengt før
forseglingen2026-07-01. Rawcertens2026-01-cutoff avgrenser bare avledet prefix,
ikke hele råfeltet. Hele klokkeinputen er derfor førseglet kontekst, ikke kun2021;
alle replay-/histogramspørringer skal begrenses til F1. Ingen SCORE/TEST-utfall leses.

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
