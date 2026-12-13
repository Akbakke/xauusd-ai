# CURRENT HANDOVER — Fem tidsrammer målt, H1/M5-referanse verifisert

Kun `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
NEXT_RUN_POLICY.json eier status og admisjon. Root eier policy, launch og Git.
E=/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001.

## Aktivt mål 13.12.2026

Fem kausale strømmer, M5, M15, H1, H4 og D1, skal bidra til sannsynligheter
for OPP, NED og QUIET. Hver ramme trenger særskilt fasit og målt gevinst.
Uenighet mellom tidsrammer er tillatt og kan selv være informativ.
Alle åtte genuine familier og D1-konteksten bevares. Samspill er målt
deskriptivt på alle tidsrammene, mens den fryste prognosegevinsten så langt
gjelder M5-kontekst i H1-prognosen. Treningsportene er lukket.
Juli 2026-TEST er forseglet. Ingen handel eller økonomisk kontroll.

## Krysskontroll av alle fem tidsrammer

212 284 modne issues i 2023–2025 med felles 1 440-minutters purge.
Brukte de kanoniske framtidige tilstandene ved 5, 15, 60, 240 og 1 440
minutter. Alle 20 rettede par sammenlignes innen kjent aktiv nåside
på målt TF. Differansen er framtidig OPP-andel med kontekst i OPP
minus samme andel med kontekst i NED. Det ble verifisert eksakte
framtidige endepunkter og separate aktivitets-/sidemasker.

| Målt TF | Horisont i minutter | OPP | NED | QUIET | Aktiv, side ukjent | Aktivitet ukjent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M5 | 5 | 99932 | 94690 | 16278 | 602 | 782 |
| M15 | 15 | 95618 | 88543 | 24994 | 805 | 2324 |
| H1 | 60 | 93491 | 82171 | 25561 | 1786 | 9275 |
| H4 | 240 | 91203 | 73221 | 10773 | 12889 | 24198 |
| D1 | 1440 | 41714 | 34943 | 0 | 86248 | 49379 |


Ti av 20 par hadde samme fortegn i alle tre år og begge nåsider.
Ni hadde også flertall i sammenlignbare uker i hvert av de seks
år–nåside-strataene. Eksempler på min–maks over de seks strataene

| Kontekst → målt TF | Endring i OPP-andel |
| --- | ---: |
| H4 → M5 | -2,12 til -0,30 pp |
| M5 → M15 | +11,94 til +14,95 pp |
| M15 → H1 | +4,10 til +8,37 pp |
| H4 → H1 | -6,10 til -1,20 pp |
| H1 → H4 | +1,76 til +5,55 pp |


D1 hadde 771 kjente QUIET-nåtilstander, men null kjente QUIET-utfall
ved +1 440 min i skåringspopulasjonen. Ingen D1-kobling hadde stabilt
fortegn i alle tre år og begge nåsider. D1 beholdes. Skill uløste
endepunkter fra gap-sensur og skalaeffekt før denne fasiten endres.
De 20 sammenhengene er observasjoner. Prognosegevinst for en
lært fem-TF-modell må fortsatt måles med fryste foldreferanser.

## H1/M5-prognose og hvorfor den eldre piloten feilet

En separat empirisk prognose justerte H1-persistens med fire M5/H1-sidepar.
H1-aktivitet og QUIET-sannsynlighet var identiske med persistens.
Opptelling fra tidligere modne rader ga gevinst mot begge referanser i
alle tre utviklingsår 2023–2025. Frosne sannsynligheter lært gjennom
2024 ble deretter brukt uten refit på 28 874 rader januar–mai 2026.
Perioden var ny for disse parameterne og tidligere brukt som DEV
for prosjektets andre fasit og epokevalg.

| Januar–mai 2026, kjent aktiv side | Fryst prior | H1-persistens | H1 med M5 |
| --- | ---: | ---: | ---: |
| AUC | 0,50000 | 0,54522 | 0,55695 |
| OPP AP | 0,53612 | 0,56094 | 0,57527 |
| NED AP | 0,46388 | 0,49161 | 0,50278 |
| Log loss | 0,69140 | 0,68782 | 0,68609 |
| Brier | 0,24913 | 0,24734 | 0,24648 |


Alle sju forhåndsbundne kriterier samlet bestod. Retnings-NLL og Brier
slo persistens i fem av fem måneder og retnings-NLL i 17 av 22 uker.
Harde felles klassevalg var fortsatt 74,35 % OPP og 0 % QUIET.
M5/H1-referansen kvalifiserer som en liten prognoseforbedring på
gjenbrukt DEV. Handelskvalitet, uavhengig bekreftelse og sammenlignbar
gevinst på alle fem tidsrammer er ubevist.

- På identisk kjent støtte hadde den dynamiske H1-tilstanden motsatt
  fortegn av netto M5-prisforandring gjennom neste time i 19,2–20,6 %
  av de sammenhengende, ikke-null tilfellene i hvert år.
- Den logistiske snapshot-piloten ga 75 eksakte kontekstduplikater.
  L2-straffen for samlet koeffisient på hvert slikt felt ble halvert.
  Seks SMC-tilstander ble dessuten lagt inn som ordnede tallkoder.
  Retningsfit traff 500 iterasjoner i alle år. Effektene av å rette
  disse konkrete input- og solverbegrensningene er ikke isolert.
- Selv en etterpå optimalisert konstant sannsynlighetsjustering per
  uke ville gitt dårligere retnings-Brier enn persistens alle tre år.
  Aktivitet forklarte 64,5 % av ekstra felles NLL i 2023.
  Retningshodet forklarte 96,1 % i 2024 og 86,1 % i 2025.
- Native AUX0s 100 % OPP i juni besto ved autentisert gate- og
  biasinngrep. Projeksjonen av lært representasjon bidro med +0,142057
  logit etter gateinngrepet. Kalenderfletting dempet nivåskiftet
  og svekket rangeringen. AUX0s dynamiske H1-hode hadde null
  hjelpetapsgradient. Se [matchet AUX0](docs/PRICE_FACT_AUX0_CONTROL_20261213.md).

## Verifiserte kvitteringer

Alle kjøringer er komplette og forbrukt. Fullstendige hasher og
stier står i NEXT_RUN_POLICY.json. Lokale SOURCE- og FINAL-arkiv ble
verifisert ved fysisk tilbakelesing, på samme disk i WSL.

| Kjøring | Resultat | Terminal | SOURCE / FINAL | Jobbtid |
| --- | --- | --- | --- | ---: |
| H1 mål og feil | `95e3f4ec` | `f8c331f6` | `ebce083b` / `69b8a217` | 15.1 s |
| H1/M5 prefix-opptelling | `17d416db` | `5b95c0a6` | `fdfb6f2a` / `bab82a00` | 23.1 s |
| H1/M5 frossen senere DEV | `30131bf1` | `dda340ae` | `be034869` / `a386a0c4` | 28.5 s |
| Fem TF, 20 par | `8f977b05` | `8eaccbc5` | `6bf2832f` / `b87e1911` | 12.0 s |


H1/M5-fitten hadde eksakt fysisk boot 37 med godkjent tomgang.
De øvrige tre kontrollene hadde null fit og null modellforwards.
H1-auditens originale prosesslogg er bevart ved siden av FINAL,
som inneholder de immutabelt verifiserte JSON-resultatene.

## Neste avgrensede beslutning

Bruk alle fire andre tidsrammers kausale kontekst per prognosehode
i én forhåndsbundet, enkel fem-TF-kontroll. Fryst egen-persistens
og prior på samme rader er referansene. Sammenlign probabilistisk
gevinst per TF og mål hver kontekststrøms bidrag med samme oppsett.
Skår både fortsettelse og vending sammen med separat prisfortegn.
Ingen ny native fit er innrømmet. Fem native query-punkter er en
kortkontroll. Fullt 5–1 440-minutters domene og genuine sekvenser
forblir del av målet. Metoden eies av [NATIVE_LEARNING.md](docs/NATIVE_LEARNING.md).

M1 er utenfor scope. GC/MBP og eksterne makrovariabler er utsatt.
EXACT_ZERO, QUIET/FLAT og UNKNOWN holdes atskilt. Historisk kalender
og første publiserte makroversjon har ukjent dekning. Beregningshorisont
styrer ingen handel. TEST, live/paper, broker/ordre, spending og promotion
er stengt.

## Oppryddingsgrense og drift

13.12 verifiserte vi ytterligere 2 153 slettede filer på 59 552 493
logiske byte og 27 tomme mapper. WSL 2 094 filer (inkludert 2 080
regenererbare cacher og ti ubrukte COLD003-utkast), Windows C to
duplikater og Mac 57 filer. Retention-eieren bekreftet DELETE_COMPLETE
for utkastene etter full prosessinnsyn. Første forsøk stanset før staging.
Kvittering i `/home/andre2/GX1_RUNS/GX1_CLEANUP_20261213_002/CLEANUP_SUMMARY.json`.

Opprydding verifisert:251,164116610GB logiske filer på3090,68,497764751GB
påMac og9,927538353GB WindowsC. Ikke lik målt fysisk friøkning.
Retention004 DELETE_COMPLETE d9978f6c/originaleb63903e,30619filer/1006mapper,
174547651438logiskeB; målt friøkning145239592960B. Tre/karantene er borte.
Ti linkedworktrees fjernet. Alle238 kandidater og180 komponenter uten aktive
innkommende referanser er borte (indeks9669cd37). Gjenværende15kallested/
93testkomponenter har levende eiere eller trenger konkret vurdering; ingen
flere slettinger er bevist trygge. DATA/RUNS ryddes bare via retentioneieren.
Bevar GX1_ENGINE/.git (CURRENTs fellesGit), SOURCE_DESIGNf4addbf1,
originalMacSOURCE7,79MB, seks andre aktiveSOURCE-par, sourcegapFINAL/produsent,
controller45da, aktive tmpkilderbc07/e64 og alle originalkvitteringer.

Én tung CURRENT-jobb gjennom capped runner med eksisterende vakter.
Kilde, policy og HEAD fryses under kjøring. Stabil langjobb sjekkes
etter omtrent 15–30 minutter eller sjeldnere. Oppstartsprosesser
må avslutte ordinært. SOURCE og FINAL verifiseres lokalt på 3090.
Pushautorisasjon gjelder kode, dokumentasjon, interne stier og
aggregerte bevis. Rådata, vekter og hemmeligheter forblir lokale.
