# Oppsett over dager, makroslipp og andre markeder v1

28. desember 2026. Brukerens ordre: tre spor uten maskinlæring. Gull 2016 til og med juni 2026. Priser fra 1. juli 2026 er
forseglet og leses ikke.

**Status:** planen for spor 1 og 3 er låst. Bare antall hendelser er talt. Ikke kjørt.

## Data vi har

| Hva | Lokalt | Kvalitet |
|---|---|---|
| Euro mot dollar | M1 bud og salg, 2003–juni 2026 | Klar til 15–120 minutter |
| Yen, tiårsrente (`USB10Y`), sølv, S&P 500 | H1 bud og salg, 2009–juni 2026 | For grovt til 15–30 minutter |
| Dollarindeks (DXY) | Bare Feds brede indeks, én gang i døgnet | Ikke DXY. Euro er 58 % av DXY |
| US10Y, realrente, VIX | FRED, én gang i døgnet | Bare til dagsnivå |
| Makrokalender | Jobbtall, KPI, PPI, detaljsalg, BNP og Fed-møter 2009–juni 2026 | Klar |

Kalenderen er hentet fra ALFRED (St. Louis Fed) og federalreserve.gov, uten konto. Revisjoner innen ti dager er fjernet.
Datoene er sjekket mot gullprisen: M5-baren på slippet er 2–10 ganger så stor som samme minutt andre dager. Kalenderen sier
når tallet kom, ikke om det overrasket. Konsensustall er betalt og er ikke hentet.

## Spor 1: 1–20 dager

H4-barer fra 17:00 i New York. Handelsdøgnet snur 17:00 der. Trend opp: siste D1 lukket over EMA50, og EMA50 har steget i fem
dager. Alle regler er speilvendt for salg. Sperretid fem handelsdager per regel.

| Regel | Når | 2016–21 | 2022–24 | 2025–26H1 |
|---|---|---:|---:|---:|
| `DONCHIAN_10` | Første H4-lukk over høyeste siste 10 dager, med trenden | 112 | 65 | 36 |
| `DONCHIAN_20` | Samme, 20 dager | 95 | 52 | 29 |
| `DONCHIAN_50` | Samme, 50 dager | 69 | 39 | 21 |
| `PULLBACK_H4` | Trend, fra 1 H4-ATR over H4-EMA20 og ned til den, så H4-lukk over forrige topp | 186 | 93 | 47 |
| `PULLBACK_D1` | Samme mot D1-EMA20, fra 1 D1-ATR over | 88 | 54 | 22 |
| `COMPRESSION_H4` | H4-ATR blant laveste 25 % av 250, så en bar på 1,75 ATR som lukker ytterst | 126 | 54 | 16 |
| `COMPRESSION_D1` | D1-ATR blant laveste 25 % av 250 dager, så en dag på 1,5 ATR som lukker ytterst | 45 | 14 | 2 |
| `COMPRESSION_BREAK` | Mens D1 er stille, første H4-lukk ut av siste fem dager | 90 | 30 | 9 |

Utganger, i D1-ATR14:

- `FIXED`: stopp 1,0, mål 2,5, lukkes etter fem handelsdager.
- `CHANDELIER`: stopp 3,0 under beste pris, flyttes ved hvert H4-lukk, uten mål, lukkes etter 20 dager.
- `TIME`: stopp 1,0, uten mål, lukkes etter fem dager.

**Kostnad:** ekte bud og salg, 1 basispunkt glidning per markedsordre, stopp fylles på åpningen ved gap. Natt betales per
kalenderdøgn: styringsrenten pluss 2,5 % i året for kjøp, 2,5 % minus styringsrenten for salg. Satsene er antakelser, ikke
OANDAs egne.

**Flaks** er samme handel etter hvert eneste H4-lukk i epoken, samme retning. Gull steg mye, så et kjøp skal tjene uten evne.
Tallet er også gitt bare mot øyeblikk med samme trend, for å se om inngangen gir noe utover trendfilteret.

En regel med én utgang **HOLDS** når alle er sanne:

1. Minst 20 hendelser i hver epoke. Satt etter antallet, før utfallene. 150 er umulig på denne horisonten.
2. Positiv netto R i hver epoke.
3. Bedre enn flaks i hver epoke.
4. Bedre enn flaks over alle år med 99,79 % intervall (5 % delt på 24 forsøk), med måneder som blokker.

Retning etter fem dager og 2011–2015 oppgis ved siden av. Med så få hendelser kan bare en stor fordel bevises, rundt
0,3 R per handel. **Stryk betyr derfor ikke bevist, ikke at regelen er motbevist.**

## Spor 3: store bevegelser med og uten makroslipp

En bevegelse er over 2,2 H1-ATR på under tolv M5-barer. `NEWS`: et slipp kom inne i de tolv barene. `SAME_DAY`: et slipp kom
ellers samme handelsdøgn. `QUIET`: ingen slipp. `REVERSAL` er `PARABOLIC_22` fra skanneren, altså mot bevegelsen etter en
avvisning. `MOMENTUM` følger bevegelsen fra første bar over 2,2.

| Antall | 2016–21 | 2022–24 | 2025–26H1 |
|---|---:|---:|---:|
| REVERSAL, NEWS | 194 | 120 | 28 |
| REVERSAL, SAME_DAY | 236 | 132 | 58 |
| REVERSAL, QUIET | 1136 | 564 | 274 |
| MOMENTUM, NEWS | 202 | 139 | 37 |
| MOMENTUM, SAME_DAY | 300 | 154 | 67 |
| MOMENTUM, QUIET | 1369 | 688 | 332 |

Hypotesen har to deler: `REVERSAL` virker i `QUIET`, og `MOMENTUM` virker i `NEWS`. Hovedmålet er 1,5 H1-ATR hver vei innen én
time, der sporet ble funnet. Flaks, netto R og uker som blokker er som i skanneren. Hver del **HOLDS** når den har minst
20 hendelser per epoke, slår flaks og har positiv netto R i hver epoke, og slår flaks over alle år med 98,75 % intervall
(fire forsøk). Forskjellen `QUIET` minus `NEWS` oppgis med 95 % intervall.

Vendingen ble plukket ut på de samme årene. Selv et bestått `REVERSAL` i `QUIET` er derfor et spor, ikke et bevis.

## Bruk

    python -m gx1.setups.swing_scanner --count     # antall, uten utfall
    python -m gx1.setups.swing_scanner --out KJØREMAPPE
    python -m gx1.setups.macro --count
    python -m gx1.setups.macro --out KJØREMAPPE

Ingen ordre, og ingen aktiv profil endres.
