# Regelbaserte gulloppsett, skanner v1

28. desember 2026. Brukerens ordre: søk bredt etter faste oppsett uten maskinlæring, med New York- og London-tid.
Priser fra 2016 til og med juni 2026. Senere priser er forseglet og leses ikke.

**Status:** kjørt én gang 28.12. og talt på nytt med egen kode. **Ingen av de 23 oppsettene besto.**

## Sommertid

Gull våkner etter lokal tid, ikke UTC. Snitt utslag per M5-bar i H1-ATR, 2016–juni 2026:

| UTC | Vinter | Sommer | Åpning |
|---|---:|---:|---|
| 07:00 | 0,34 | **0,41** | London 08:00 om sommeren |
| 08:00 | **0,42** | 0,35 | London 08:00 om vinteren |
| 12:20 | 0,29 | **0,59** | New York 08:20 om sommeren |
| 13:20 | **0,58** | 0,44 | New York 08:20 om vinteren |
| 13:30 | 0,87 | 0,61 | 08:30 om vinteren, 09:30 om sommeren |
| 14:30 | **0,61** | 0,47 | New York 09:30 om vinteren |

Skanneren bruker derfor `America/New_York` og `Europe/London`. Også ukene der bare USA har skiftet blir riktige.
Asia begynner 00:00 UTC (09:00 i Tokyo, uten sommertid) og varer til London åpner. Handelsdøgnet snur 17:00 i New York.
Som sammenligning kjøres sesjonsoppsettene også med faste UTC-tider, bare for å vise hva feilen koster.

Eldre kode: `session_detector` og klokkefeltene `hs`, `hc`, `pdh` og `pdl` i de 61 feltene til trærne går på fast UTC.
Tidligere chart-oppsett og nivåtester brukte New York-tid.

## Oppsettene

23 regler i `gx1/setups/rules.py`, skrevet for kjøp og brukt speilvendt for salg. u er siste lukkede H1-ATR14.

| Familie | Regler |
|---|---|
| Falske brudd | `DAY_SWEEP` (tilbake innen 6 barer), `DAY_SWEEP_DEEP` (minst 0,25 u under), `ASIA_SWEEP`, `LONDON_SWEEP`, `ROUND_25`, `ROUND_50` |
| Utbrudd | `ASIA_BREAK`, `ASIA_BREAK_NARROW` (< 1,3 u), `ASIA_BREAK_QUIET` (under medianen for 20 dager), `SHARES_ORB_15`, `SHARES_ORB_30`, `METALS_ORB_30`, `SQUEEZE_12`, `SQUEEZE_24` |
| Overreaksjon | `PARABOLIC_18`, `PARABOLIC_22`, `PARABOLIC_18_M15`, `STRETCH_VWAP`, `STRETCH_EMA20` |
| Med trenden | `PULLBACK_EMA20`, `PULLBACK_DAY_CLOSE`, `ASIA_RETEST`, `LONDON_RETEST` |

Mine valg der bestillingen var åpen: et brudd må være 0,1 u klart. En avvisning stiger, lukker i øverste tredel og over
forrige bar, og er minst 0,2 u høy. En retest må ha vært 0,3 u unna. Det siste ble satt etter antallet, ikke etter treffet.

Hendelser i epokene 2016–2021, 2022–2024 og 2025–juni 2026, talt før utfallene er lest: `ASIA_BREAK_NARROW` gir 23, 15 og 1. En
Asia-range under 1,3 H1-ATR finnes nesten ikke. `ASIA_BREAK_QUIET` (119 i siste) og `SQUEEZE_24` (56 og 33) er også for sjeldne.
De 20 andre har minst 150 i hver epoke.

## Måling

- Sperretid 2 timer per oppsett. Alt en regel bruker, er kjent når baren lukker.
- **Riktig** teller alle hendelser: hvilken side nås først, eller hvor prisen sto da tiden var ute. Grenser på 1,0 og
  1,5 u, 1 og 4 timer. Treff bare der en grense ble nådd, oppgis ved siden av.
- **Flaks** er samme tall for alle øyeblikk i samme måned, New York-time og retning. Da teller ikke gulloppgangen.
- **Netto R:** inn på neste åpning, ekte bud og salg, stopp og mål like langt unna. 95 % intervall med uker som blokker.

## Krav, låst

Hovedmålet er 1,0 u innen 4 timer. Et oppsett **HOLDS** når alle tre er sanne:

1. Minst 150 hendelser i hver epoke.
2. Bedre enn flaks i alle tre epoker.
3. Bedre enn flaks over alle år med 99,78 % intervall (5 % delt på 23 forsøk).

Tabellen rangeres etter den svakeste epoken. Netto R i hver epoke oppgis, men avgjør ikke retningen. I tillegg trekkes
hendelsene blindt fra samme måned og time 2 000 ganger, for å se hvor mange av reglene flaks alene ville latt se gode ut.

Alle årene er sett i tidligere studier. Bestått er et spor, ikke et bevis. Ingen ordre, og ingen aktiv profil endres.

## Resultat

Grenser på 1,0 u innen 4 timer. Epokene viser antall og poeng over flaks. Rangert etter den svakeste epoken, for sjeldne sist.

| Oppsett | Riktig % | 2016–2021 | 2022–2024 | 2025–2026H1 | Netto R | Netto R siste |
|---|---:|---:|---:|---:|---:|---:|
| `SHARES_ORB_15` | 51,3 | 1433: +0,2 | 745: +0,5 | 363: +1,3 | −0,079 | −0,018 |
| `SQUEEZE_12` | 51,2 | 839: +0,2 | 270: −0,7 | 156: +5,4 | −0,131 | +0,020 |
| `DAY_SWEEP_DEEP` | 51,0 | 1247: +2,0 | 626: +1,2 | 294: −0,8 | −0,103 | −0,099 |
| `SHARES_ORB_30` | 50,8 | 1275: −1,0 | 659: +2,8 | 329: −0,2 | −0,090 | −0,065 |
| `METALS_ORB_30` | 50,4 | 1422: −0,8 | 731: +1,2 | 373: −1,1 | −0,090 | −0,044 |
| `PARABOLIC_22` | 51,1 | 1566: −1,2 | 816: +5,7 | 360: +4,0 | −0,099 | −0,030 |
| `DAY_SWEEP` | 51,1 | 2602: +3,0 | 1283: +0,4 | 618: −1,6 | −0,106 | −0,127 |
| `ASIA_RETEST` | 49,8 | 829: −1,3 | 459: −2,0 | 186: +7,7 | −0,108 | +0,100 |
| `PARABOLIC_18` | 49,2 | 2665: −2,2 | 1385: +2,2 | 626: +0,6 | −0,130 | −0,084 |
| `ASIA_BREAK` | 48,5 | 941: −2,2 | 521: −1,2 | 191: −1,9 | −0,148 | −0,090 |
| `LONDON_SWEEP` | 50,3 | 1552: +2,2 | 802: −0,1 | 386: −2,2 | −0,119 | −0,155 |
| `ROUND_25` | 49,1 | 797: −0,2 | 557: −0,6 | 721: −2,8 | −0,112 | −0,087 |
| `PARABOLIC_18_M15` | 47,8 | 845: −2,9 | 507: +0,5 | 202: −2,1 | −0,146 | −0,128 |
| `LONDON_RETEST` | 49,3 | 661: −2,9 | 345: +0,7 | 172: +1,7 | −0,095 | +0,029 |
| `ASIA_SWEEP` | 49,4 | 1683: +1,0 | 835: −1,9 | 358: −3,0 | −0,156 | −0,133 |
| `PULLBACK_DAY_CLOSE` | 49,1 | 1876: −3,0 | 878: −2,9 | 454: −1,5 | −0,134 | −0,019 |
| `STRETCH_VWAP` | 50,5 | 992: +0,9 | 513: +2,2 | 263: −3,6 | −0,144 | −0,112 |
| `STRETCH_EMA20` | 50,3 | 967: +0,8 | 493: +2,3 | 244: −4,6 | −0,140 | −0,141 |
| `ROUND_50` | 48,9 | 344: +2,3 | 226: +0,4 | 359: −5,9 | −0,100 | −0,144 |
| `PULLBACK_EMA20` | 48,9 | 2306: −2,6 | 1148: −3,0 | 596: −6,3 | −0,136 | −0,143 |
| `ASIA_BREAK_QUIET` | 48,7 | 561: −1,0 | 291: −1,4 | 119: −3,2 | −0,155 | −0,075 |
| `ASIA_BREAK_NARROW` | 41,0 | 23: −9,8 | 15: −3,4 | 1: – | −0,225 | – |
| `SQUEEZE_24` | 52,2 | 256: −0,8 | 56: +12,1 | 33: +1,4 | −0,142 | +0,056 |

- **Ett av 20 slo flaks i alle tre epoker**, `SHARES_ORB_15` med +0,5 poeng. Trekkes hendelsene blindt, klarer vanligvis
  2–3 det. Den beste svakeste epoken er 0,2 poeng, mot 0,9 ved ren flaks.
- **Ingen hadde positiv netto R i alle tre epoker**, på noen av de fire målene. Kostnaden er rundt 0,1 R per handel.
- **Beste i 2025–2026H1:** `ASIA_RETEST` 59,1 % riktig og +0,100 R, men bare 186 hendelser, og 48,5 og 48,4 % i de to
  epokene før. Det skifter altså fortegn.
- **Beste spor i ettertid:** `PARABOLIC_22`, vending etter en bevegelse på over 2,2 u på under en time. Med 1,5 u og 1 time var
  den over flaks i alle epoker: +1,5, +6,2 og +6,3 poeng, 53,4 % riktig. Netto R var −0,10, +0,01 og +0,01. Dette var ikke
  hovedmålet, og er plukket ut blant 92 kombinasjoner. Fordelen lå mest i kjøp etter fall.
- Kjøp på tilbaketrekking i trend så klart dårligere ut enn flaks (−3,3 og −2,8 poeng). Mye av det er målestokken: måneden
  hendelsen ligger i, rommer også oppgangen før den. Med hele epoken som målestokk er det −1,2 og −1,0, som kan være
  tilfeldig. Ingen av de 20 består med den målestokken heller.
- Timer på døgnet står i `RESULT.json`. De beste timene, som `DAY_SWEEP` kl. 01 UTC (57,4 % av 244), er plukket ut blant
  over 100 felt og er ikke funn.

**Sommertid:** ekte lokal tid flytter klokken riktig, men endret ikke svaret. Med faste UTC-tider ble de samme oppsettene 0–2
poeng bedre eller dårligere, uten mønster. Feil klokke er altså ikke grunnen til at de ikke virker.

## Kontroll

Egen kode regnet alle 49 247 hendelser på nytt på alle fire mål, uten avvik i retning eller netto R. Sju av reglene ble
skrevet på nytt som enkle løkker: fem like, to med henholdsvis én og to grensetilfeller av flere tusen. Alle regler er
testet på at de ikke ser fremover og er like for kjøp og salg.

## Bruk

    python -m gx1.setups.setup_scanner --count            # antall, uten utfall
    python -m gx1.setups.setup_scanner --out KJØREMAPPE   # alt

Et nytt oppsett er en funksjon med `@setup(...)` i `rules.py`. Testene sjekker at den ikke ser fremover og er lik begge veier.
