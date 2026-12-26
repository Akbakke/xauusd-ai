# Andre markeder, lengre tid og få oppsett, v1

26. desember 2026. Tre forsøk med låste regler på gjenbrukte år, 2016–2026H1.
Bare historiske beregninger. Ingen TEST, ordre eller endring av aktiv modell.

**Konklusjon.** Retning finnes i de sikreste tilfellene over én og fire timer,
men prisen går for ofte ingen steder, og spreaden tar fordelen. Ingen av de tre
kravene ble nådd. De beste firetimersoppsettene er svakt positive, men ikke
bevist.

## 1. Dollar, yen, tiårsrente, sølv og S&P 500

Brukerens ja: «Ja, test det». Timepriser fra `OANDA_PANEL_DAILY_20261011`, brukt
først når timen er slutt. Gull i samme pakke er lik egen serie i alle 99 914
timer. 26 felt lagt til de 61.

| Modell | 10 % sikreste | Mot trærne |
|---|---|---|
| Trærne | 60,2 | |
| Med andre markeder | 58,7 | −1,54 [−2,85, −0,16] |
| Samme felt, 28 dager forsinket | 59,6 | −0,56 [−1,72, +0,63] |
| Bare andre markeder og klokke | 54,8 | −5,45 [−7,52, −3,40] |

Forkastet. Prisene er 0–55 minutter gamle, så raskere utslag er ikke testet.

## 2. Retning over fire timer, døgn og uke

Ferdighet er treff minus det samme andel oppvarsler ville truffet ved flaks.
Avstanden til nivåene vokser med kvadratroten av tiden.

| Tid | Treff, 10 % sikreste | Ferdighet | Spread i R | Snitt per oppsett etter spread |
|---|---|---|---|---|
| 1 time | 60,8 | 10,6 [8,9, 12,4] | 0,13 | −0,093 R |
| 4 timer | 61,1 | 10,9 [7,7, 13,8] | 0,06 | −0,019 R |
| 1 døgn | 55,5 | 6,0 [1,3, 10,4] | 0,02 | +0,025 R [−0,021, +0,070] |
| 1 uke | 49,8 | 3,2 [−6,0, 13,0] | | +0,039 R [−0,059, +0,133] |

Treffene gjelder bare når et nivå nås. Det skjer i omtrent 30 % av de sikre
varslene på én time. Fordelen før spread er rundt 0,05 R på alle tre korte
tider. Over døgn og uke er den ikke bedre enn å alltid kjøpe.

## 3. Lære verdien av et oppsett etter spread

Trærne lærer resultatet i R med ekte bud og salg, for kjøp og salg hver for
seg. Én posisjon om gangen.

| Tid | Utvalg | Oppsett | Snitt R | 97,5 % intervall |
|---|---|---|---|---|
| 4 timer | 10 % høyeste (kravet) | 4 583 | −0,018 | [−0,040, +0,003] |
| 4 timer | 2 % høyeste | 1 078 | +0,033 | [−0,019, +0,089] |
| 1 døgn | 10 % høyeste (kravet) | 1 104 | −0,017 | [−0,070, +0,039] |
| 1 døgn | 2 % høyeste | 339 | +0,013 | [−0,086, +0,100] |

Etterkontroll av 2 % over fire timer, ikke forhåndssatt: tilfeldig side ga
−0,053 R og motsatt side −0,139 R på de samme tidspunktene. Sju av elleve år
var positive. Én stolpe senere eller 50 % høyere spread ga +0,021 R. Med rundt
100 oppsett i året trengs omtrent 2 150 oppsett for å bekrefte en så liten
fordel. En prognoselogg kan derfor ikke avgjøre det i rimelig tid.

Finansiering, glidning og nyheter er ikke med. De gjør tallene dårligere.

Bevis under `GX1_RUNS`: `OUTSIDE_MARKETS_STUDY_20261226_001`,
`LONGER_HORIZON_STUDY_20261226_001`, `SETUP_VALUE_STUDY_20261226_001`. Kode:
`gx1/features/outside_markets_v1.py` og tilsvarende moduler i `gx1/audit`.
