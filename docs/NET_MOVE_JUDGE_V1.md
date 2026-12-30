# Den nye dommeren og rettelsene C1–C8

Bestilt og bygget 30. desember 2026.

## Hva som avgjør nå

En modell består bare hvis den tjener mer enn spreaden, uten hjelp av at gull har steget. For hvert varsel regnes det i H1-ATR:

    igjen = retning × (bevegelse − gulloppgang) − spread

- **Bevegelsen** går fra åpningen av neste M5-stolpe til sluttprisen når tiden er ute.
- **Gulloppgangen** er snittet av alle stolpene i samme år. En modell får ikke noe for at gull har steget.
- **Spreaden** er halve spreaden ved åpningen og halve ved slutten, slik OANDA oppga dem.
- **H1-ATR** er den siste som var kjent da varselet ble gitt.

Kravet heter `EARNS_AFTER_SPREAD`. Snittet må ligge over 0 med et 95 %-intervall helt over 0, både for 2016–juni 2026 og for 2022–juni 2026
alene. Intervallet lages ved å trekke hele uker 4 000 ganger. Treffandelen vises ved siden av og avgjør ingenting. Finansiering over natten og
dårligere pris enn oppgitt er ikke med. Kravet gjelder de 10 % sikreste varslene fra begge trærne sammen, som før.
I `three_gates.py` gjelder det varslene der alle tre portene er åpne.

To vern kom til etter kontrollen, for uten dem kunne noen få heldige varsler bestå:

- **Hele perioden må være testet.** Et hull på mer enn en uke, også i starten eller slutten, gir nei. Det gjør også en test av under
  99,9 % av stolpene, eller en stolpe som er med to ganger.
- **Nok varsler.** Det må være minst ett varsel i hvert år, og til sammen må de veie minst 30 uker både i 2016–2021 og fra 2022. Fire fulle uker og mange uker
  med ett varsel veier fire. Disse kravene er valgt her og sto ikke i bestillingen.

Noen varsler kan ikke dømmes, og de er ikke med i tallene. Det er de som ville gått inn i helgen. For versjon 3 er det 2 % på én time og 3 % på
fire. Et varsel rett før den daglige pausen går inn når markedet åpner igjen, omtrent en time senere. Det gjelder 0,3 % av stolpene.

Eldre verktøy har egne krav fra da spørsmålet ble stilt, for eksempel `setup_scanner`, `leads`, `macro`, `rate_model`, `rate_agreement`,
`swing_scanner`, `swing_panel` og studiene i `gx1/audit`. Hver dom utenfor `gx1/judge/net_move.py` svarer bare på sitt eget spørsmål og gjør
ingen modell godkjent.

Ved siden av står også resultatet med gulloppgangen inne. En modell som mest selger i et stigende marked, kan bestå kravet og likevel ha tapt
penger, fordi den får tilbake gullets oppgang.

## Modellene vi allerede har

De lagrede varslene er dømt på nytt. Ingenting er trent.

| Modell | Horisont | Igjen 2016–juni 2026 | Igjen 2022–juni 2026 | Bevegelse etter 2022 | Spread etter 2022 | Riktig mot flaks, hele perioden |
|---|---|---|---|---|---|---|
| Selektiv modell, versjon 2 | 1 time | −0,066 [−0,080, −0,052] | −0,033 [−0,056, −0,007] | +0,032 | 0,065 | 49,5 % mot 50,0 % |
| Selektiv modell, versjon 2 | 4 timer | −0,044 [−0,091, +0,003] | −0,006 [−0,083, +0,069] | +0,054 | 0,060 | 48,6 % mot 49,9 % |
| Versjon 3 (MOVE) | 1 time | −0,047 [−0,060, −0,033] | −0,040 [−0,059, −0,021] | +0,026 | 0,066 | 55,5 % mot 50,1 % |
| Versjon 3 (MOVE) | 4 timer | −0,000 [−0,067, +0,065] | +0,016 [−0,100, +0,132] | +0,084 | 0,068 | 54,0 % mot 51,3 % |
| Versjon 4 (MOVE) | 30 min | −0,065 [−0,074, −0,057] | −0,060 [−0,071, −0,048] | +0,007 | 0,067 | 55,0 % mot 50,1 % |
| Versjon 4 (MOVE) | 2 timer | −0,018 [−0,045, +0,007] | −0,007 [−0,050, +0,036] | +0,059 | 0,066 | 54,6 % mot 50,5 % |
| Versjon 8, med statsnoten, fra 2018 | 1 time | −0,048 [−0,063, −0,033] | −0,041 [−0,060, −0,022] | +0,024 | 0,065 | 54,9 % mot 50,2 % |
| Versjon 10, ren slutt | 15 min | −0,086 [−0,091, −0,081] | −0,063 [−0,069, −0,057] | +0,004 | 0,067 | 49,1 % mot 50,1 % |
| Versjon 10, ren slutt | 30 min | −0,075 [−0,084, −0,067] | −0,062 [−0,073, −0,051] | +0,003 | 0,065 | 53,6 % mot 50,2 % |
| Versjon 10, ren slutt | 1 time | −0,055 [−0,068, −0,042] | −0,043 [−0,060, −0,025] | +0,022 | 0,064 | 56,6 % mot 50,2 % |
| Versjon 10, ren slutt | 4 timer | −0,045 [−0,086, −0,003] | −0,026 [−0,095, +0,040] | +0,035 | 0,062 | 56,3 % mot 50,7 % |
| Versjon 11, tre porter | 1 time | −0,067 [−0,087, −0,046] | −0,050 [−0,084, −0,014] | +0,014 | 0,064 | 56,8 % mot 50,3 % |
| Versjon 11, tre porter | 4 timer | −0,041 [−0,102, +0,022] | −0,032 [−0,140, +0,081] | +0,033 | 0,065 | 56,7 % mot 50,6 % |

**Ingen består.** Den gamle dommeren sa at versjon 3 på én time, versjon 4 på 30 minutter og 2 timer, versjon 10 på tre horisonter og versjon 11 på
to fant retning. Treffandelen var over flaks, men bevegelsen var mindre enn spreaden.

## Ny måling med de rettede dataene

| Modell | Horisont | Igjen 2016–juni 2026 | Igjen 2022–juni 2026 | Bevegelse etter 2022 | Spread etter 2022 | Riktig mot flaks, hele perioden |
|---|---|---|---|---|---|---|
| Alle 61 felt, trærne fra den låste metoden (ALL_61) | 1 time | −0,096 [−0,108, −0,084] | −0,076 [−0,093, −0,059] | −0,010 | 0,066 | 47,4 % mot 50,1 % |
| Alle 61 felt, trærne fra den låste metoden (ALL_61) | 4 timer | −0,073 [−0,114, −0,033] | −0,063 [−0,119, −0,006] | +0,000 | 0,063 | 47,9 % mot 49,8 % |
| 61 felt, store hopp teller mer (MOVE, som versjon 3) | 1 time | −0,048 [−0,061, −0,034] | −0,046 [−0,065, −0,028] | +0,020 | 0,066 | 55,7 % mot 50,0 % |
| 61 felt, store hopp teller mer (MOVE, som versjon 3) | 4 timer | +0,019 [−0,048, +0,081] | +0,092 [−0,012, +0,197] | +0,158 | 0,066 | 54,6 % mot 51,2 % |
| `close_model`, filter 0 | 15 min | −0,081 [−0,087, −0,074] | −0,066 [−0,074, −0,058] | −0,001 | 0,065 | 52,7 % mot 50,0 % |
| `close_model`, filter 0 | 30 min | −0,072 [−0,081, −0,062] | −0,062 [−0,076, −0,048] | +0,003 | 0,064 | 53,2 % mot 50,1 % |
| `close_model`, filter 0,4 | 1 time | −0,062 [−0,080, −0,044] | −0,080 [−0,104, −0,056] | −0,009 | 0,070 | 52,1 % mot 50,3 % |
| `close_model`, filter 0,25 | 1 time | −0,054 [−0,072, −0,037] | −0,048 [−0,073, −0,024] | +0,019 | 0,067 | 53,2 % mot 50,2 % |
| `close_model`, filter 0 | 1 time | −0,049 [−0,067, −0,032] | −0,053 [−0,077, −0,029] | +0,013 | 0,066 | 53,3 % mot 50,3 % |
| `close_model`, filter 0,4 | 4 timer | +0,036 [−0,028, +0,101] | +0,058 [−0,032, +0,148] | +0,126 | 0,067 | 52,9 % mot 50,9 % |
| `close_model`, filter 0,25 | 4 timer | +0,048 [−0,018, +0,108] | +0,063 [−0,024, +0,152] | +0,131 | 0,068 | 52,7 % mot 50,9 % |
| `close_model`, filter 0 | 4 timer | +0,020 [−0,053, +0,093] | +0,044 [−0,054, +0,145] | +0,112 | 0,068 | 52,6 % mot 50,8 % |
| Tre porter, B og C lærer bevegelsen | 1 time | −0,058 [−0,080, −0,035] | −0,024 [−0,060, +0,011] | +0,038 | 0,063 | 52,2 % mot 50,6 % |
| Tre porter, B og C lærer bevegelsen | 4 timer | −0,003 [−0,079, +0,073] | +0,028 [−0,098, +0,150] | +0,090 | 0,062 | 51,2 % mot 51,1 % |

**Ingen av de ti prøvene består.** Heller ikke de fire kontrollene med andre støyfiltre gjør det, når begge trærne brukes sammen slik kravet sier.
Mappene heter `BASELINE_ALL_61`, `BASELINE_MOVE`, `BASELINE_CLOSE` og `BASELINE_GATES`, alle med dato 30. desember 2026.

- **15 minutter, 30 minutter og 1 time** ligger under 0 i begge periodene i alle oppsettene. Bevegelsen er mindre enn spreaden.
- **ALL_61** er en endret utgave av den låste metoden fra 27. desember. Den har de samme grunne trærne og vekt for overlapp, men bruker alle 61 felt og
  lærer av alt siden 2010, der eldre år teller mindre. Den låste metoden velger 18 felt i hver runde og lærer av de siste 24 eller 60 månedene. Den er
  ikke målt med den nye dommeren. ALL_61 lærer hvilken side prisen når først, og ligger under 0 også på 4 timer.
  Snittet er lavere enn for versjon 2 av den selektive modellen, som koden kaller `TODAY` og som står i tabellen over. Det er sikkert på 1 time
  (−0,030 [−0,043, −0,017]), men ikke på 4 timer (−0,029 [−0,079, +0,019]).
- **4 timer, når størrelsen på bevegelsen teller i læringen** (MOVE og `close_model`), ligger over 0 i begge periodene i alle fire oppsettene. Alle
  intervallene går også under 0, så det kan være flaks.
- **MOVE på 4 timer, +0,092 etter 2022, er skjørt.** 80 % av varslene var kjøp. Hadde vi bare kjøpt i de samme stolpene, var tallet +0,059, og forskjellen
  på +0,032 [−0,034, +0,099] er ikke sikker. For hele perioden er den sikker: +0,088 [+0,029, +0,148]. Av årene fra 2022 ligger bare 2025 og 2026 over 0, og uten dem er tallet −0,061. Fem av 139 uker står for 95 % av
  summen. Modellen varslet bare i 6 % av stolpene.
- **MOVE og ALL_61 skiller seg i mer enn målet.** MOVE har dypere trær, bruker alle feltene i hvert tre, lærer av flere rader, vekter alle år likt og
  har ingen vekt for overlapp. MOVE lærer opp eller ned der store hopp teller mer. Bare `close_model` og portene B og C lærer selve bevegelsen.
- **De tre portene** er bygget om og kjørt på nytt. En time ligger under 0 i begge periodene, men ikke sikkert i begge. På fire timer er tallet −0,003 [−0,079, +0,073] for hele perioden og +0,028 [−0,098, +0,150] fra 2022.

**To treff vi ikke regner som bestått.** De tre første resultatfilene inneholder 84 kombinasjoner av modell, horisont, filter og nivå, når `TODAY` ikke
telles med. To av dem oppfyller tallkravet. Begge er LightGBM alene i `close_model` på 4 timer, der det er seks kombinasjoner:

| Kombinasjon | 2016–juni 2026 | 2022–juni 2026 | Hele perioden med 99 % | 2016–2025 |
|---|---|---|---|---|
| Filter 0,25, de 10 % sikreste | +0,071 [+0,008, +0,136] | +0,124 [+0,037, +0,209] | [−0,011, +0,157] | +0,056 [−0,006, +0,121] |
| Filter 0,4, de 5 % sikreste | +0,106 [+0,007, +0,212] | +0,166 [+0,033, +0,304] | [−0,022, +0,239] | +0,093 [−0,010, +0,199] |

Ingen av dem var valgt på forhånd, og CatBoost med samme filter er ikke sikkert over 0. De kan låses som et spørsmål til de urørte prisene fra 1. januar 2027.

## Hva som er rettet

| Punkt | Hva | Hvor |
|---|---|---|
| C1 | Ny dommer. Kravet på ren treffprosent er fjernet | `gx1/judge/net_move.py`, brukt i `close_model.py`, `three_gates.py` og `gx1/gbdt/pipeline.py` |
| C2 | `lightgbm==4.6.0` og `catboost==1.2.10` er låst | `requirements.txt` |
| C3 | Målet er selve bevegelsen fra neste stolpes åpning, ikke bare opp eller ned. Den kuttes på 3 H1-ATR i treningen, men dømmes uten kutt | `gx1/labels/net_move.py`, `close_model.py`, `three_gates.py` |
| C4 | 15 og 30 minutter lærer av alle bevegelser. 1 og 4 timer har fortsatt 0,4 H1-ATR, med 0,25 og 0 som kontroll | `close_model.py` |
| C5 | Rensede priser uten døde helgestolper, oppvarming fra 2006, klokke i New York-tid, og minst 100 M5-stolper i gårsdagen | `gx1/data/gold.py`, `gx1/features/new_york.py`, `gx1/gbdt/data.py` |
| C6 | `auc` er flyttet, og like prognoser får lik rang | `gx1/gbdt/evaluate.py` |
| C7 | SHA-256 kontrolleres før gull, statsnoten, euro og nyhetskalenderen leses | `gx1/data/checked.py`, `gx1/data/outside.py` |
| C8 | `ALL_FIELDS` heter `ALL_61` | `gx1/gbdt/config.py` |

I `three_gates.py` lærer modell B og C bevegelsen. Modell A svarer fortsatt ja eller nei, fordi den ser etter fare og ikke retning.

## Grenser

- Årene 2016–juni 2026 er brukt mange ganger. En modell som består her, er ikke bevist. Det kan bare urørte priser gjøre, og de starter
  1. januar 2027.
- Lagrede varsler fra før 30. desember 2026 teller stolper i det gamle båndet. `gx1.gbdt.data.same_bars` finner samme stolpe i det nye.
