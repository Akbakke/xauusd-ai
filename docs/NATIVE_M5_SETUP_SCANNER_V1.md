# Regelbaserte gulloppsett, skanner v1

28. desember 2026. Brukerens ordre: søk bredt etter faste oppsett uten maskinlæring, med New York- og London-tid.
Priser fra 2016 til og med juni 2026. Senere priser er forseglet og leses ikke.

**Status:** planen er låst. Bare antall hendelser er talt. Ikke kjørt.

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

## Bruk

    python -m gx1.setups.setup_scanner --count            # antall, uten utfall
    python -m gx1.setups.setup_scanner --out KJØREMAPPE   # alt

Et nytt oppsett er en funksjon med `@setup(...)` i `rules.py`. Testene sjekker at den ikke ser fremover og er lik begge veier.
