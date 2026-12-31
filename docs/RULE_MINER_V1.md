# Finnes det en enkel regel som tjener i alle fire epoker? RULE_MINER_V1

Bestilt 31. desember 2026. **Planen, listen over regler og kravet låses og legges på GitHub før noe utfall er lest.** Resultatet føres inn nederst, og planen
endres ikke etterpå. Den låses samtidig med [US10Y_LEAD_V1](US10Y_LEAD_V1.md), så svaret der ikke kan forme den.

## Bestillingen

En streng skanner over M5-dataene. Hver regel har høyst tre betingelser: én fra tiårsnoten eller makrokalenderen, én fra tid eller volum, og én fra nivåer eller prisform.
Bare regler som tjener etter spread i alle fire epoker, og som slår et tak fra stokkede data, godkjennes. Listen over betingelser og grensene i dem har agenten valgt.

## Reglene

En regel må ha én betingelse fra `MACRO`. Den kan ha én fra `TIME` og én fra `LEVEL`. Den skrives for kjøp, og salg er samme regel med noten og gull opp ned. En betingelse med
side kan peke **med** (`+`) eller **mot** (`-`) handelen. Minst én må ha side, ellers vet ikke regelen hvilken vei den skal. Alt er kjent når M5-stolpen lukker, og klokkeslett
gjelder når stolpen lukker. Noen betingelser har flere krav i seg. De teller som én.

**`MACRO` med side** (for kjøp):

| Navn | Betingelse |
|---|---|
| `NOTE_5M`, `NOTE_15M` | Noten har steget minst 4 ganger sin vanlige bevegelse på 5 eller 15 minutter |
| `NOTE_1H` | Minst 3 ganger på en time |
| `NOTE_4H` | Minst 2 ganger på fire timer. Kan gå over dagens pause på en time, men ikke en helg |
| `NOTE_BEYOND_YESTERDAY` | Noten står over alt den lukket på i går |
| `NOTE_TREND` | Noten står over snittet for 20 dager (EMA over 5 520 stolper) og høyere enn for 1 380 stolper siden |
| `NOTE_LEADS_15M`, `NOTE_LEADS_30M` | Den bekreftede renteregelen, uendret |
| `GOLD_WENT_OTHER_WAY` | Noten har steget minst 1,5 ganger det vanlige på fire timer, og gull har falt. Pausen som for `NOTE_4H` |
| `NOTE_SINCE_RELEASE` | Et slipp kom for høyst to timer siden, og noten har siden da steget minst 3 ganger sine vanlige 15 minutter. Det sier hvilken vei tallet overrasket |

**`MACRO` uten side:** `RELEASE_LAST_30M`, `RELEASE_30_TO_120M`, `RELEASE_NEXT_2H`, `RELEASE_DAY`, `NO_RELEASE_DAY`. Et kommende slipp brukes bare når det sto i planene da
stolpen lukket.

**`TIME`:** ingen, `ASIA` (fra 18:00 i New York til London åpner), `LONDON` (08:00 i London til 08:20 i New York), `NEW_YORK_MORNING` (til 12:00), `NEW_YORK_AFTERNOON` (til og
med 15:00), `LONDON_FIRST_HOUR`, `NEW_YORK_OPENINGS` (08:20–10:30), `VOLUME_HIGH` og `VOLUME_LOW` (siste 15 minutter mot samme klokkeslett de 20 dagene før, minst 1,5 eller
høyst 0,67), `ATR_HIGH` og `ATR_LOW` (H1-ATR i prosent av prisen mot snittet for 20 dager, minst 1,25 eller høyst 0,8).

**`LEVEL`** (for kjøp; `unit` er H1-ATR):

| Navn | Betingelse |
|---|---|
| `ABOVE_PDH` | Lukket over gårsdagens topp |
| `BREAKS_PDH` | Lukket 0,1 `unit` over gårsdagens topp, og lå ikke over den for 15 minutter siden |
| `SWEPT_PDL` | Var under gårsdagens bunn og lukket over igjen innen 30 minutter. Teller i 15 minutter |
| `CLOSE_UNDER_PDH` | Høyst 0,25 `unit` under gårsdagens topp |
| `UPPER_THIRD_OF_YESTERDAY` | Under gårsdagens topp med høyst en tredel av gårsdagens område |
| `ABOVE_ASIA`, `ABOVE_LONDON` | Over toppen av Asia- eller London-økten. Asias område regnes fra 00:00 UTC |
| `SWEPT_ASIA_LOW` | Som `SWEPT_PDL`, med Asias bunn, fra London åpner til 08:20 i New York |
| `TREND_UP` | D1 over EMA20, H4-EMA50 stiger, og prisen er over den |
| `FAR_OVER_VWAP` | Over 1,5 `unit` over snittprisen for 24 timer, vektet med volum |
| `ROSE_LAST_HOUR` | Steg minst 1 `unit` den siste timen |
| `NEW_24H_HIGH` | Lukket over høyeste pris i de 276 stolpene før. Teller i 15 minutter |
| `REJECTS_LOWER` | Stolpen steg, lukket i øvre tredel og over forrige slutt, og er minst 0,2 `unit` høy |

Det gir **7 370 regler**. Med tre utganger er det **22 110 forsøk**. Grensene er valgt én gang, uten å se utfall, og skannes ikke. Høyst én handel per to timer i hver regel.

## Utganger, måling og epoker

Helt som i [US10Y_LEAD_V1](US10Y_LEAD_V1.md): `1H`, `2H` og `BREAKOUT`, ekte bud og salg uten glidning, `LEFT` i H1-ATR etter spread og uten gulloppgangen, og de fire epokene.

## Kravet

Min-epoke-scoren og de tre svarene er de samme som der:

| Svar | Krever |
|---|---|
| **`APPROVED`** | Minst 40 handler i 20 uker i hver epoke, score over 0 (altså tjent i alle fire epoker), og score over **taket** |
| **`SURE`** | `APPROVED`, og også over taket når spreaden er gratis, med begge måtene å trekke fra gulloppgangen på |
| `DIRECTION` | Nok handler, og scoren før spread er over 0 og over det samme taket |

**Taket** er det beste av **alle** forsøkene med nok handler når hele skannet gjøres på stokkede data, i 95 av 100 kjøringer. `FLIP` gjøres 2 000 ganger og `MOVE` 300 ganger, og det
høyeste gjelder. Er retningen ren flaks, godkjennes altså minst én regel i omtrent 5 av 100 slike skann.

**Like regler telles som ett funn.** De godkjente forsøkene tas fra høyeste score og ned. Et forsøk hører til et tidligere funn når over halvparten av dets egne handler, samme
stolpe og samme vei, finnes i den første regelen i funnet. De tre utgangene av en regel er alltid ett funn.

## Hva svaret betyr

Bestemt på forhånd:

- **Ingen `APPROVED`:** Skannet fant ingen regel som er bedre enn flaks etter spread. Da legges ikke flere betingelser til, og grensene flyttes ikke på de samme prisene.
- **`APPROVED` uten `SURE`:** Et spor, ikke mer. Det viser bare at regelen er bedre enn flaks som betaler spread. Har mange regler en ekte, men for liten fordel, kan skannet
  godkjenne en som egentlig taper: omtrent ett av åtte skann når fordelen er 0,03 H1-ATR før spread, og to av fem når den er 0,05. Regelen låses uendret og kan følges på nye priser.
- **`SURE`:** Et sterkt spor. Regelen låses uendret og følges på priser fra 2027. `1H` og `2H` prøves også mot `gx1/judge/net_move.py`. Dommeren kan ikke dømme `BREAKOUT`.
- `SURE` gjelder alle epokene samlet. Intervallet for hver epoke leses derfor også.
- Reglene er valgt på alle fire epokene. **De er derfor ikke prøvd på noe de ikke har sett, og ingenting er godkjent for handel.** Bare priser fra 2027 kan gjøre det.

## Hvor mye prøven kan se

Målt på stokkede uker. Av de 22 110 forsøkene har 10 500 nok handler, og bare de kan bestå. Taket ble 0,78 med spread og 1,76 uten.

| Fordel før spread, H1-ATR per handel | Slipper gjennom `APPROVED` | Slipper gjennom `SURE` |
|---|---:|---:|
| 0,00 | 0 % | 0 % |
| 0,05 | 0,0 % | 0 % |
| 0,10 | 0,5 % | 0 % |
| 0,15 | 14,4 % | 2,5 % |
| 0,20 | 47,9 % | 20,0 % |
| 0,30 | 82,2 % | 60,6 % |

- På stokkede data ligger 8 forsøk i snitt over null i alle fire epoker, og 20 i det 95. av 100 skann. Så mange kan altså vente på oss uten at det betyr noe.
- **Skannet ser bare store fordeler.** Det er prisen for å prøve 22 110 ting på én gang.

## Vist ved siden av

Uten å avgjøre noe: hvor mange forsøk som ligger over null i alle epoker mot hvor mange flaks gir, de 20 beste uansett svar, inngang én stolpe senere, og **`UNSEEN`**: de 20 beste
forsøkene fra tre epoker, prøvd på den fjerde, mot det samme på 200 stokkinger. Det siste er det nærmeste vi kommer en ærlig prøve på gamle priser.

## Slik kjøres den

```
bash scripts/gx1_capped_run.sh --class producer --mem 8G -- .venv/bin/python -m gx1.studies.rule_miner_v1 --rehearse
bash scripts/gx1_capped_run.sh --class producer --mem 8G -- .venv/bin/python -m gx1.studies.rule_miner_v1 --out NY_MAPPE
```

`--rehearse` viser antall, tak og kraft, og aldri et ekte utfall. Målingen med `--out` kjøres én gang. Koden er `gx1/studies/rule_miner_v1.py`, med 20 tester i
`tests/test_rule_miner_v1.py`. Kontrollene før kjøringen gjaldt begge studiene og står i [US10Y_LEAD_V1](US10Y_LEAD_V1.md#kontroller-før-kjøringen).

## Resultat

Kjørt én gang, 31. desember 2026 kl. 19.11–19.13, etter at begge planene var låst i commit `d12b49e9c`. Mappen er `RULE_MINER_V1_20261231_001`.

**Ingen regel er vist å tjene penger.** Ett av 22 110 forsøk er `APPROVED`, altså et spor. Ingen er `SURE`.

### Regelen

`+GOLD_WENT_OTHER_WAY & +SWEPT_PDL`, ut etter én time (`1H`):

- Gull har vært under gårsdagens laveste pris og lukket over den igjen innen 30 minutter. Signalet gjelder i 15 minutter, også om prisen lukker på feil side igjen. Det skjedde i 58 av
  526 handler.
- De siste fire timene har noten steget minst 1,5 ganger det vanlige, mens gull har falt.
- Da kjøpes gull når neste 5-minuttersstolpe åpner. Det selges etter en time, senest 17:00 i New York.
- Salg er motsatt: Gull har vært over gårsdagens høyeste pris og lukket under den igjen. Noten har falt minst 1,5 ganger det vanlige, mens gull har steget.

Scoren ble 0,91 mot et tak på 0,78. For `SURE` måtte den vært over 1,76. Tallene er H1-ATR per handel, uten gulloppgangen:

| Epoke | Handler | Etter spread | Før spread |
|---|---:|---|---:|
| 2011–2015 | 180 | +0,097 [−0,111, +0,312] | +0,204 |
| 2016–2021 | 189 | +0,061 [−0,064, +0,186] | +0,177 |
| 2022–2024 | 104 | +0,165 [−0,002, +0,342] | +0,231 |
| 2025–juni 2026 | 53 | +0,226 [−0,136, +0,620] | +0,285 |
| **Alle** | 526 | +0,110 [+0,013, +0,208] | +0,208 |

**Tallet for alle årene viser ikke at regelen tjener.** Intervallet ligger over 0, men det er regnet som om vi bare hadde prøvd denne ene regelen. Vi prøvde 22 110 forsøk og plukket ut det
som så best ut. Da blir både tallet og intervallet for høyt.

### Hvorfor det bare er et spor

1. **Den er den beste av 10 500.** Taket viser bare at regelen er bedre enn å handle på måfå og betale spread. En like god vinner dukket opp i 2,3 % av de stokkede skannene. Det betyr ikke at
   regelen er 97,7 % sikker:
   - Tallet teller ikke med at de samme årene er brukt mange ganger før, og at både noten og gårsdagens bunn var prøvd på dem.
   - Gull heller litt den veien noten peker. Det alene får rundt 10 av 100 skann til å godkjenne en regel som egentlig taper.
   - Hvis alle forsøkene egentlig gikk nøyaktig i null, ville den beste sett minst så bra ut hver gang (20 000 av 20 000 stokkinger).
2. **Regelen taper trolig litt.** Den så best ut av mange, og da er tallet nesten alltid for høyt. Når vi retter for det, er beste anslag rundt −0,05, ikke +0,11. Sjansen for at den tjener, er
   anslått til 5–20 %. Anslaget er usikkert. Med andre forutsetninger går sjansen fra 0 til 60 %.
3. **Den hviler på få handler.** Uten den beste handelen, 31. august 2012, faller scoren til 0,53, og regelen er ikke godkjent. De 17 beste av 526 handler står for hele gevinsten.
   Ingen epoke er sikker alene.
4. **Den første epoken hviler på 2012.** De 75 handlene til 29. november 2012, da bud og salg på noten var like, ga +0,208. De andre 105 i epoken ga +0,017.
5. **Den tåler lite.** Rundt 3 cent ekstra kostnad per unse, og regelen er ikke lenger godkjent. Åpnes den fem minutter senere, gir den +0,088 samlet og bare +0,009 i 2016–2021.
6. **Godkjenningen henger på detaljer planteksten ikke nevner.** To av dem: Notens vanlige bevegelse teller ikke hopp over helger og andre pauser på
   mer enn 75 minutter. En stolpe som var forbi både toppen og bunnen fra i går, gir ikke signal. Det siste gjelder én eneste handel. Med begge lest motsatt blir scoren 0,67 og ingenting godkjent. Koden var låst først, så svaret står.
7. **Delene virker ikke hver for seg.** Kravet om at noten stiger mens gull faller, ga alene +0,030 før spread og −0,062 etter. Bruddet på gårsdagens bunn ga alene +0,023 før spread, og
   spreaden er rundt 0,10. En nær slektning med sterkere note, `+NOTE_4H & +SWEPT_PDL`, ga −0,004 etter spread. Det høye tallet finnes bare i akkurat denne kombinasjonen, og den er plukket ut
   etterpå.
8. **Dommeren `net_move.py` slipper den gjennom, men det teller ikke som bestått.** Planen sender bare `SURE`-regler til dommeren. En kontrollagent prøvde den likevel etterpå, og den ga +0,117 [+0,011, +0,221] for 2016–juni 2026 og +0,185 [+0,017, +0,365] fra 2022.
   Regelen er valgt på de samme årene, og med så mange forsøk slipper minst ett gjennom dommeren ved ren flaks i rundt 40 av 100 stokkinger. Med 5 cent glidning per unse er svaret nei.

### Hva skannet ellers viser

- **16 forsøk lå over null etter spread i alle fire epoker.** Flaks gir 8 i snitt, og 16 eller flere i rundt 10 av 100 skann. Antallet viser altså ingenting.
- **Før spread var det 1 244.** Flaks gir 808 i snitt, og over 990 bare i 5 av 100 skann. Det er mer enn flaks, og én ting er nok til å forklare det: Gull heller litt den veien noten
  peker. For regler som peker med noten, er retningen verdt +0,026 før spread, og spreaden kostet 0,103. Fordelen var størst før 2016 (+0,052) og nesten borte i 2022–2024 (+0,004).
- **Regler valgt på tre epoker tapte i den fjerde, alle fire gangene** (`UNSEEN`). De gjorde det i snitt 0,036 bedre enn flaks, men det er ikke
  sikkert: Flaks alene gjør det minst like bra i rundt 16 av 100 tilfeller.

| Holdt utenfor | De 20 beste der | Midten av flaks | 95 % av flaks |
|---|---:|---:|---|
| 2011–2015 | −0,078 | −0,105 | [−0,218, −0,010] |
| 2016–2021 | −0,037 | −0,113 | [−0,194, −0,035] |
| 2022–2024 | −0,032 | −0,068 | [−0,208, +0,103] |
| 2025–juni 2026 | −0,044 | −0,052 | [−0,232, +0,137] |

- **Tre forsøk er `DIRECTION`**, alle med `BREAKOUT`: `+NOTE_TREND & +TREND_UP` om morgenen og ved åpningene i New York, og `+NOTE_BEYOND_YESTERDAY & VOLUME_HIGH & +FAR_OVER_VWAP`. De to første
  er samme funn. Alle tre taper etter spread, fra −0,062 til −0,045.

De 16 som lå over null i alle epoker. **Plusstallene betyr ikke at reglene virker, og ingen av dem skal handles.** Mange ligner hverandre, og bare den første er godkjent:

| Regel | Utgang | Handler | 2011–15 | 2016–21 | 2022–24 | 2025–26 | Alle, etter spread | Score |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `+GOLD_WENT_OTHER_WAY & +SWEPT_PDL` | `1H` | 526 | +0,097 | +0,061 | +0,165 | +0,226 | +0,110 | 0,91 |
| `+NOTE_5M & LONDON & +ROSE_LAST_HOUR` | `2H` | 429 | +0,214 | +0,142 | +0,156 | +0,332 | +0,180 | 0,62 |
| `+NOTE_4H & ATR_HIGH & +ABOVE_ASIA` | `2H` | 983 | +0,075 | +0,026 | +0,054 | +0,149 | +0,055 | 0,45 |
| `+NOTE_1H & ATR_HIGH & +ABOVE_ASIA` | `2H` | 737 | +0,038 | +0,073 | +0,144 | +0,051 | +0,080 | 0,40 |
| `+GOLD_WENT_OTHER_WAY & +SWEPT_PDL` | `2H` | 526 | +0,117 | +0,026 | +0,167 | +0,326 | +0,115 | 0,25 |
| `+NOTE_TREND & ATR_HIGH & +ABOVE_ASIA` | `2H` | 1 357 | +0,008 | +0,062 | +0,097 | +0,030 | +0,051 | 0,17 |
| `+NOTE_LEADS_30M & NEW_YORK_OPENINGS & +FAR_OVER_VWAP` | `1H` | 690 | +0,018 | +0,010 | +0,090 | +0,055 | +0,036 | 0,14 |
| `+NOTE_4H & ATR_HIGH & +FAR_OVER_VWAP` | `2H` | 1 003 | +0,039 | +0,009 | +0,009 | +0,146 | +0,027 | 0,12 |
| `+NOTE_15M & ASIA & +REJECTS_LOWER` | `1H` | 499 | +0,240 | +0,043 | +0,007 | +0,296 | +0,085 | 0,10 |
| `+NOTE_4H & ATR_HIGH & +ABOVE_PDH` | `2H` | 817 | +0,097 | +0,007 | +0,011 | +0,109 | +0,041 | 0,09 |
| `+NOTE_15M & +CLOSE_UNDER_PDH` | `2H` | 407 | +0,313 | +0,012 | +0,052 | +0,413 | +0,132 | 0,08 |
| `+NOTE_15M & VOLUME_HIGH & +ROSE_LAST_HOUR` | `2H` | 1 553 | +0,149 | +0,005 | +0,037 | +0,164 | +0,057 | 0,07 |
| `+NOTE_5M & LONDON & +ROSE_LAST_HOUR` | `1H` | 429 | +0,112 | +0,044 | +0,011 | +0,156 | +0,066 | 0,05 |
| `+NOTE_BEYOND_YESTERDAY & ATR_HIGH & +ABOVE_ASIA` | `2H` | 1 146 | +0,036 | +0,002 | +0,064 | +0,051 | +0,031 | 0,04 |
| `-NOTE_LEADS_30M & ATR_HIGH & +FAR_OVER_VWAP` | `1H` | 594 | +0,042 | +0,013 | +0,033 | +0,001 | +0,026 | 0,01 |
| `+NOTE_LEADS_30M & ATR_LOW & +FAR_OVER_VWAP` | `1H` | 610 | +0,000 | +0,026 | +0,012 | +0,058 | +0,017 | 0,00 |

### Feil og hull i planen

- **«Ett av åtte» og «to av fem» var for lavt.** Målt med `FLIP` godkjenner skannet en regel som egentlig taper, i 23 og 55 av 100 tilfeller hvis alle regler hadde en fordel på 0,03 og 0,05. Men det kan
  ikke skje, for hver regel har et speilbilde som taper like mye. Med fordelen som faktisk ble funnet, skjer det i rundt 10 av 100 skann.
- `SWEPT_ASIA_LOW` følger klokken når stolpen åpner, ikke når den lukker. `NOTE_4H` og `GOLD_WENT_OTHER_WAY` tåler 75 minutters pause, ikke 60. Ingen av delene endrer et svar.

### Kontrollert

- **Regnet på nytt:** En uavhengig agent bygde hele skannet med egen kode. Først ut fra teksten alene: Da kom samme regel først, men med score 0,71 og uten godkjenning. Med kodens valg ble
  alle 22 110 forsøkene like.
- **Handlene:** Alle 526 er laget på nytt fra råprisene. 36 er sett på enkeltvis. Ingen feil i prisene og ingen bruk av framtiden er funnet.
- **Ikke kontrollert:** ekte fyllinger og glidning, og om prisene på noten i 2011 og 2012 er laget i ettertid. Anslaget over ekte verdi bygger på forutsetninger som ikke kan bevises.

### Videre

Etter planen låses regelen uendret og kan følges på priser fra 2027. Den handler rundt 35 ganger i året. Selv om fordelen virkelig er 0,11, trengs det 15–19 år for å vise det.
**Å følge den gir derfor ikke noe svar i praksis.** Flere betingelser eller andre grenser prøves ikke på de samme prisene.
