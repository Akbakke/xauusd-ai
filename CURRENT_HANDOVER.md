# CURRENT HANDOVER — GX1, 06.12.2026

## Aktivt mål og statuseier

`M5_H48_ORDER_ONLY_SOURCE_AND_BACKUP_QUALIFIED`.
Målet er nyttig retning5minutter–flere timer medliten konservativ preMFE-MAE.
Målet er aktivt/ikkeoppnådd. NEXT_RUN_POLICY er eneste statuseier.

Siste ekte terminal: `M5_H48_FROZEN_PREDICTION_DISPERSION_20261207_001`,
COMPLETE/exit0 etter91,315250s. Ny2ceb00e7…-plan er forbrukt1/1/0.
Alle seks globale porter og auditporten er stengt; ingen aktivplan eller nyadmisjon.
Statistikk på to bevarte TRAIN-NPZ:8felt/4SHA/6åpninger, nullNN/fit.
672SCI-SSE-regresjoner/4032algebraidentiteter består; alle akser/masker beholdt.
Alle336prognoser er ikke-konstante. Terminalkorrelasjon er bare0,003–0,033;
prognose-/fasit-std2,15–3,78% er beskrivende, ikke krav om kunstig variasjonsøkning.
Retningsfeil verre2021–2023, bedre2024–2025; samletprisbanemål forbedres allefemår.
Dette beviser ikke forgetting/rekkefølgeårsak. SOURCE44 er fysiskbevart; review14/14
består og FINAL21 er fysiskbevart/fullsync/medlemsreadback. Auditen er lukket.
Dette er ikke nytrening eller generalisering. Faktiske teller-/regresjonsbevis overstyrer prosa.

FullH48TRAIN-fit er tidligere ferdig/pushet/bevartSOURCE338/FINAL55:
354550rader/3694updates, samlet336head-feil−5,6214% fraMFE/preMAE-midler,
terminalfeil+0,03163% verre. Skårbar85–240min bareOPP;5min49,6651% treff motLONG50,2786%.
EgenINITIAL/WARM/COLD ogDATA002 er bevart. Énpass beviser ikke konvergens/umulighet.
[SCI-resultat](docs/M5_H48_FULL_TRAIN_SCI_REVIEW_20261207.json).
5–240min er første konfigurerbare beregningsprofil, ingen holdregel.
Neste vedtatte falsifiserbare design: én freshfactory order-only-kontroll medhele
TRAIN-batcher besøkt3693..0, menallebarsekvenserinniinputvinduer beholderkronologi.
Samme data/masker/norm/RMS/336vekter/model/seed/AdamW/3694updates/ettpass.
Originale ferdigeSCI er kontroll; ingen nyplan er publisert/fit admittedennå.
Ny immutable order-only-scope tillater kun fireR-eiere (worker/execution/deres2tester)
og privatbackupadapter. Kildeendringen er kvalifisert:86fokuserte tester og
15uavhengige statiske kontroller består, alle278beskyttedeeiere uendret.
Modeller/targets/provider/cap/sharedfull10 endresikke. Privatv011-backup er kvalifisert4faeeb12…:7nyeguardmetoder bestått/2berørteQ-bindingsjekker.
Kun nye reverse_documents hadde kopiertgammelQ/schema; minimalrettelse i nygren
besto berørteomkjøringer. Senereharness-tagfeil ble bare rettetiharness; kvitteringerbevart.
Alle gamlebackupgrener/stream/fullsync/readback er uendret.
Ferske rollemetadata/preflight/SOURCE/engangsadmisjon gjenstår før ekteNN.
[Kildevurdering](docs/M5_H48_REVERSE_ORDER_SOURCE_REVIEW_20261207.json).
Ny schema skiller reversevariant fra gammel; WARM/COLD/SCI_20261207_002
er bare fremtidigenavn. Egen INITIAL_001 gjenbrukes kunmed uendretONLINE og
fersk bitidentisk fullfactory; ingen tekniske initializervekter. Ny scope,
kilde-/mekanikkvalifisering, fysiskSOURCE og eksakt engangsadmisjon kreves.
[Diagnose](docs/M5_H48_FROZEN_PREDICTION_DIAGNOSIS_REVIEW_20261207.json).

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

Bekreftet mismatch: dagensmodell/tap har bare sjuM5/300s-utganger. Den har ikke
lært eller kvalifisert time-/fleretimersprognoser. Dette er ikke et bevis for at
indikatorene mangler signal eller en komplett forklaring på svakM5-læring.

Sekvenskonsum er faktisk tilstede: local96×261, M5TF16×256,M15=64×256,H1=96×256,
H4=96×256,D1=252×256. Alle75kontinuerligectx-felt finnes også i lokalhistorikken.
Provider holderstigendeorden ogclose<=issue. Heleposisjonskodede vinduer gårgjennom
Transformer førmean+last-pooling ogfamilie/TF-fusion. Ingen vedvarendehidden/KV/
BPTT-graf mellom issuebatcher; vekter/AdamW fortsettermellombatcher/pass. Finitte
vinduer er ikke snapshot-only.26måneder gjelder datasettdekning, ikke26måneders
énforward. GC/MBP/eksternmakro er fortsatt utsatt i aktivpureXAU-profil.

## Neste arbeid: bevare COLD, så forberede ett nytt fullTRAIN-pass

Statuseier `multi_hour_path_alignment.next_native_runtime`: COLD full10-paritet
COMPLETE, FINAL og uavhengigJSON-review underarbeid. Privat SCI-metadatabygger er
skrevet/AST-kontrollert, ikke kjørt. IngenSCI-plan ellertrening er admitted.
Datakjede/normalisering/genuinefeatures/48horisonter/modell/tap og282kildefiler er uendret.

Et fremtidig nyttSCI skal starte ferskegenmodell med samme kvalifiserte seed/fabrikk
somINITIAL, ingen INITIAL-/WARM-/COLDvekter som vitenskapeliginitializer. EgenINIT,
WARM-genuingradient ogCOLDfull10 må bindes ogfysiskbevares i eksaktplan/gate førlaunch.
Hovedpasset skal brukealle354550kronologisk/B96/3694/tail22/ettpass, ingen shuffle/drop.
Frosset heltTRAIN-scorekort etterpasset brukerB256/1385forwards ogalle48horisonter,
sammeegenINITIAL/FIT-konstant/alwaysLONG-referanse ogegneknown-kohorter.2022/2023 erTRAIN,
ikke generalisering. Ingen ekstraepoch/autorefit/SCORE/TEST er gitt autoritet av dette.

[WARMkontroll](docs/M5_H48_BOUNDED_WARM_REVIEW_20261207.json): begge ekteupdatessteg
og336head-gradienter fungerte; encoderL2=0,0182219. Probenpå96haddeingenUNKNOWN,
såunknownzero-vurderingen varvakuøs; tailens189nullhoder hadde0rå/normalisertSSE.
To tapgjelderulikekohorter ogbeviserikke konvergens elleredge. Tekniske [0,3693]-
checkpoints erikke vitenskapeligTRAINprefix, ogskal aldri brukes somSCIinitializer.

[DATA](docs/M5_H48_FULL_TRAIN_DATA_REVIEW_20261207.json):354550/H48/4anchor0avvik,
fullTRAINstatistikk, alleissues/UNKNOWNbeholdt. Korteremål kanlæres ved null langehoder.
[INITIAL](docs/M5_H48_OWN_INITIAL_REVIEW_20261207.json): egenF32baseline, all48Tpositive/
alltidLONG-lik retning; ingen læring bevist. Originalfeaturecache ogalleegneNPZ/PT erbevart.
Ingen Hmaxtrim/completecase, framtidsinput, kalenderreparasjon, stoppregel eller makshold.
Ingen M1/GC/eksternmakroinnføring, TEST, broker/ordre/spending/promotion. Hovedmålet eraktivt.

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
