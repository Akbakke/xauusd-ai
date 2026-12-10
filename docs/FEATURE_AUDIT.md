# Feature- og konsumrevisjon

`NEXT_RUN_POLICY.json` er arbeidsstatus; `CURRENT_HANDOVER.md` er overleveringen.
En teknisk PASS beviser ikke bedre retning, generalisering eller økonomisk edge.

## Aktiv teknisk profil 29.11.2026

Profilen er `entry_only_native_xau_technical_mtf_v1`, kontrakt
`a0fdaf47276ff11e2732dbbcf5bdc8e3f180f7a6cea06714464fb787a8f5b73a`.
Den faktiske bundne `NORMALIZATION.json` og `SCOPE_CLEARANCE.json` i
`/home/andre2/GX1_RUNS/NATIVE_M5_TECHNICAL_ONLY_CACHE_20261129_001` bekrefter
261 signalfelt, 75 kontinuerlige kontekstfelt, ett kategorisk felt og 256 felt
på hver av M5/M15/H1/H4/D1: 1617 feltposter. Alle 75 kontekstaliaser er
registrert i normaliseringen; øvrige 186 signalfelt følger generisk snapshotbane.

Alle åtte spesialistfamilier beholdes: struktur/swing, SMC/likviditet, trend/EMA,
volatilitet/kompresjon, momentum/flow, sesjon/regime, chartgeometri og
prisaksjon/candles. Den eksakte profil- og partisjonseieren er
[`compile_technical_only_entry_execution_profile`](../gx1/features/entry_specialist_feature_groups_v1.py).
Fire egne XAU-D1-felt beholdes og beregnes fra bundet native M5 på lukket D1-klokke:
logavkastning 1/5/20d og 20d realisert volatilitet. GC og 57 eksterne makrofelt
inngår ikke. Ingen indikatorers prediktive nytte er bevist av kildekoblingen.

Ny materialisering og fersk normalisering dekker alle 354550 valgte TRAIN-rader
fra 2021–2025, med cutoff 2026-01-01. Target/prior/populasjon er uendret.
Aktuell INITIAL002 er en separat teknisk nullstegsmåling: 1385 B256-forwards
på hele TRAIN, null CONTROL/VAL/TEST og null optimizersteg. Kvalifisert REF/COLD
har bare 2+1 tekniske oppdateringer og er aldri MAIN-initialisatorer.
Bindinger, faktiske terminaler og begrensninger står i siste overlevering.
Denne oppdateringen kontrollerer metadata/kilde og gjenbruker uendrede
numeriske bevis; den er ingen ny arraydekoding, fit eller verdimåling.

## Gjenbrukt foreldreprofil og historiske målinger

Følgende inventar, 318/132/61-feltprofil og målinger ble verifisert
20.11.2026 i `/home/andre2/src/GX1_CURRENT`, `work/gx1-current`.
Tallene beskriver foreldreprofilen før ekstern makro ble utsatt; de er ikke
nåværende feltbredder, kildefiltall eller en ny kvalifikasjon av TA-profilen.

CURRENT har 1402 Python-filer og 20251 funksjonsdefinisjoner. Hele kilden er
AST-inventert med import-/kallgraf og dynamiske koblingskandidater. Featureeierne
har 396 funksjoner i 24 moduler. Dette er en eksplisitt nevner for gjennomgangen,
ikke påstand om bevist oppførsel for hver historisk funksjon.

| Modellflate | Feltposter |
|---|---:|
| Signal | 318 |
| Kontinuerlig kontekst | 132 |
| Kategorisk kontekst, session_id | 1 |
| M5/M15/H1/H4/D1, 256 hver | 1280 |
| Sum | 1731 |

Alle signal-/kontekst-/MTF-indekser rutes én gang til de åtte spesialistene.
Alle 132 tidsaliaser beholdes; den generiske snapshotbanen bruker øvrige 186
signalfelt. Alle 61 D1/makrofelt beholdes både i signal og kontekst via
`session_regime_encoder`. Den niende kontekstfamilien er ikke en niende
spesialistencoder. Ingen utilsiktet urutet aktiv feature ble funnet. GC/MBP er
bevart separat og inngår ikke i gjeldende TA-profil.

## Uavhengige tall og klokker

I den historiske worker-kvitteringen betyr taggen `LOCAL_GENUINE_OBSERVED` at
den lagrede signalmatrisen er finite. Providerens `observed` beregnes som
`isfinite(signal)` og er ingen uavhengig kilde-/known-maske. Taggen og
originalkvitteringen bevares. Ekte struktur-/undefined-sertifikater og
historisk førstevintage må vurderes separat.

Bevisrot: `/home/andre2/GX1_RUNS/GX1_FULL_PROJECT_AUDIT_20261120_001`.

- `FULL_NATIVE_NUMERIC001`: alle 256 felt på alle fem tidsrammer, samt lokale
  ikke-makrofelt; 1609 råfeltposter. Hele beholdte rader: M5 389579, M15 129916,
  H1 32575, H4 8590, D1 1669. Finite-/NaN-masker, eksplisitte struktur-/undefined-representasjoner,
  diskrete domener og kausale koblinger, alle 27 arrayheaders/bytebindinger og faktisk normaliseringsaritmetikk
  er kontrollert. Fullført exit0 på 5078,675 sekunder.
- `FULL_MACRO_NUMERIC001`: 61 uavhengig beregnede makroformler og erklært
  tilgjengelighet, 122 feltposter/47528638 celler over 389579 lokale rader.
  Samlet er numerikken og de kontrollerte representasjonsreglene for alle
  1731 råfeltposter kvalifisert; dette beviser ikke full kildeobserverbarhet. Hele de eksplisitt bundne
  offentlige kildecontainerne ble hashet, også bytes etter forseglingen;
  etterforseglede observasjoner/tilgjengelighet inngikk ikke i feltberegningen.
  Ingen native TEST-fil ble lest. En komplett historisk vendor-/revisjonsledger
  er fortsatt ikke bevist.
- `FROZEN_TRAIN_STATS003`: uavhengig rekonstruksjon av hele input-TRAIN før
  målmasker, vindusunioner, kvartiler/skala, domener og alias-eierskap. Alle
  1730 skalaer og float64-ekstrema er bitlike. 1729 sentre er bitlike; ett
  navngitt D1-center er numerisk identisk +0/-0, dokumentert av
  `D1_STATS_DIAG001`. Den uendrede lagrede representasjonen brukes til kontroll
  av faktisk transform. Ingen fit-API, parameteroppdatering eller nye
  modellparametre er brukt. Originale mislykkede auditkvitteringer er bevart.

TRAIN har 354550 issues i 2021–2025; utviklings-VAL har 34934 issues i første
halvår 2026. Native TEST fra 01.07.2026 er forseglet. Retningsruten bruker native
M5 med lukket M15/H1/H4/D1, uten M1-data eller M1-metadata.

## Formelkontrakter og observasjon

Feltvis kildeavstemming dekker 19 produsentgrupper, 388 selvstendige regler og
1731 feltforekomster. FIELD_CONTRACTS001 i den aktive 20-stegs bevisroten binder
formler, enheter, parametre, warmup og known/undefined-policy. Alle 388 reglers deklarerte kildekontrakt er avstemt. FIELD_UNIT_AUTHORITY002
lukker det tidligere enhetsspørsmålet for seks realrate-/breakeven-regler ved
å binde den deklarerte Treasury-serien til Federal Reserves eksplisitte
[prosentenhet i H.15](https://www.federalreserve.gov/releases/h15/). Nivå er prosent per år; differanser og breakeven er prosentpoeng.
Det tidligere UNKNOWN-supplementet bevares. MACRO_ORIGIN_VINTAGE_PATH_REVIEW001 viser nå at alle36registrerte Treasury-
råhasher matcher originale DIRECT_HTTPS-kvitteringer; relé alene gir derfor
ingen ukjent opprinnelse. Historiske førstevintager/revisjoner er fortsatt åpne.
Numerisk finitthet er fortsatt ikke bevis for en kjent indikatorverdi eller
historisk tilgjengelighet. Aktiv kvalifikasjonsstatus eies bare av policy.

To eldre inlinekommentarer beskriver ikke faktisk kode korrekt:

- I `entry_candle_primitives_v1.py` er body-direction duration definert som 1
  på første observerte bar. Relasjoner til forrige bar har én NaN-prefiksrad;
  range-relation duration krever et barpar.
- I `trendline_registry_v1.py` bestemmer fitted band re-entry-geometrien, mens
  `TRENDLINE_RETEST_WINDOW_BARS_V1=2*SWING_LOOKBACK+1=7` separat begrenser
  BROKEN-periodens retestmulighet.

FIELD_COMMENT_CORRECTIONS_REVERTED001 binder eksakte symboler/linjer og
originale fil-/AST-hasher. Inlinekommentarene står igjen fordi de komplette
filene inngår i den fryste kildeidentiteten. Denne dokumentasjonen korrigerer
fortolkningen; snapshot, normalisering, beregninger og vekter er uendret.

## Fysisk input- og råkilderegnskap

INPUT_OBSERVATION_ACCEPTANCE001 måler alle 1731 feltforekomster på eksakte
wholeTRAIN-konsumunioner og 86 navngitte verdi-/predikatrelasjoner. Ingen
kontraktbrudd ble målt. 76 fraværsbetingelser er utøvd og 10 er ikke utøvd;
kildeobserverbarhet for uklassifiserte forhold er fortsatt ukjent. Micro-range
har 98 udefinerte nuller og 10719 gyldige presente nuller i kontekstflaten.
Normaliseringsmasken bevarer de foreskrevne hardnullene. Dette endrer ikke
providerens finitthetsmaske til en uavhengig source-known-maske.

FULL_SOURCE_INTEGRITY_ACCEPTANCE001 binder full gjenbruk av eksisterende
rå-MBA-validator: 416 svar, 18 årparts, 13 tallkolonner og tid. Den rekonstruerer
1215514 canonicalrader og det deklarerte ukesfilterets 1410 eksklusjoner.
En siste grensecandle forblir utenfor de 1215513 aktive før-cutoff-radene.
Historisk markedsstenging er ikke bevist av denne reproduksjonen.
TF_CLOCK_CRITERION_RECONCILIATION002 kvalifiserer den uendrede analytiske
UTC22-/H4UTC02-fasen med uavhengig heltallsfase-/OHLC-orakel og faktisk kausalt
TRAIN-konsum. Kriteriet krever ingen NY-brokerdag. Historisk markedskalender
er fortsatt åpen separat; ingen fase eller numerisk funksjon er endret.

OBSERVATION_ENCODING_SCOPE_REVIEW003 (SHA31f1e777) avløser002 for de18
interne tilfellene:12level-recurrencefelt og6squeeze-release-agefelt.
OBSERVATION_PREFIX_ACCEPTANCE001 (SHAf9a64e51) og
OBSERVATION_D1_FOLLOWUP_ACCEPTANCE001 (SHA081da887) utelukker alle18
tvetydige førsteanker-/første-release-tilfeller før faktisk TRAIN-konsum på
femTF. D1-oppfølgingen gjenskapte153foreldrebarer eksakt og fortsatte8barer
til begge førsteankre var irreversibelt terminale. Produsentene er uendret;
ingen ny inputbit eller numerisk rettelse er begrunnet av disse tilfellene.
Inlinekommentarens `release_event==age0` krever fortsatt gyldig tidligere
tilstand; første varme rad er ikke en release.

`observed=isfinite(signal)` er en deklarert numerisk maske, ingen uavhengig
source-known-maske. Globalt krav07 står UNKNOWN for kildeekte tilgjengelighet/
asof; de18interne PASS-tilfellene beviser ikke komplett historisk markedskalender
eller alle andre fraværsforhold. En avledet indikator trenger ingen egen
vendorfeed. Den aktive tekniske profilens uendrede femTF-/ikke-makroverdier
gjenbruker dette interne beviset; utsatt ekstern makro inngår ikke. Ingen
prediktiv nytte eller ny trening følger av denne dokumentrettelsen.

## Historisk kjøring og ubeviste grenser

Foreldreprofilens initialbaseline kjørte én modell og 6086 forwards over
hele TRAIN/utviklings-VAL, uten optimizersteg. Initiallogits var lik ny TRAIN-
prior. Dette beviser kjøring gjennom profilen; nullstilte sluttvekter gjør det
uegnet som per-felt sensitivitetsbevis. Den kvalifiserte mekanikkprøven beviser
kald bitlik gjenopptakelse, forventet auxiliary detach og positiv samlet M5-
backbone-gradient etter første head-oppdatering. Den beviser ikke nytte eller
gradient fra hvert felt. Originalkvitteringen beholder sin fryste kildeidentitet.
CURRENT har senere avgrensede vakt-/gjenopptakelsesutvidelser; helfilhashene
er derfor ikke generelt identiske med originalMAIN. Makronøkkelkvalifikasjonen
endrer ingen eksisterende modell-, taps-, input- eller vaktkode.

Det opprinnelige konsumkartet finnes i `CURRENT_FEATURE_CONSUMPTION_CLAIMS001.json`;
dets tidligere auditstatus er historisk. De tre COMPLETE-kvitteringene ovenfor
gir dagens numeriske kvalifikasjon. `CURRENT_CODE_FINAL_STATIC_INDEX001.json`
og sju komplette modulutskiftninger gir dagens kildeinventar:311888 AST-kall
og19693importer, inkludert2538definisjonsheaderkall.
komprimerte funksjons-/avhengighetsregistre finnes via
`CODE_AND_FEATURE_INVENTORY_ARCHIVE.json` under bevisroten. Datert
`FEATURE_AUDIT_INVENTORY_20261017.json` beholdes uendret som historisk kildebevis,
med Git-gjenoppretting for senere pensjonerte kilder. Det er ikke dagens inventar.

Ingen per-felt økonomisk nytte, uavhengig senere generalisering, handelsregel,
live/paper-resultat eller profitt følger av disse kontrollene. Ukjente utfall og
0,3 ATR som nettoendringsproxy beholder sine erklærte begrensninger.
