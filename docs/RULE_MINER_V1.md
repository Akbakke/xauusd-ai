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
