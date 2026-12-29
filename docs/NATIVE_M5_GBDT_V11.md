# Tre modeller med hver sin oppgave, v11

29. desember 2026. Fortsetter [v10](NATIVE_M5_GBDT_V10.md). Bare retning, ingen handler.

**Status:** låst, ikke kjørt.

## Bestillingen

v10 traff best når prisen flyttet seg lite, og bommet på de store bevegelsene. Brukeren ba 29.12. om tre små modeller i stedet for én stor, uten felles felt,
og en fast regel som bare slipper fram et varsel når alle tre er enige.

| Modell | Spørsmål | Lærer av | Felt |
|---|---|---|---|
| A, vokteren | Går prisen mer enn 1,8 H1-ATR fra neste åpning innen en time, opp eller ned? | alle barer | ATR for M15 mot H1 og H1 mot D1, volum mot vanlig på samme klokkeslett, klokke og ukedag i New York (9) |
| B, kompasset | `Close[t+48]` mot `Open[t+1]` | bevegelser over 0,35 H1-ATR | tiårsrenten over 1 time til 20 dager, trend på H4 og D1, gårsdagens topp og bunn, plassen i de siste 50 dagene (25) |
| C, timingen | `Close[t+12]` mot `Open[t+1]` | bevegelser over 0,25 H1-ATR | avstand til snitt på M15 og H1, RSI, barformer, lokale topper og bunner (27) |

Høy og lav i A dekker også sluttkursen, så den trenger ikke egen prøve. Ingen felt går til to modeller. C får verken klokke eller avkastninger, siden de ikke
sto i bestillingen. v10 brukte begge mye.

## Plan

- **Rullerende:** alt siden 2010 fram til prøven, ny runde annenhver måned, tomrom på 96 barer mellom delene. B og C lærer også speilede rader.
- **Hver modell stilles inn for seg:** seks innstillinger av både LightGBM og CatBoost går hele veien fra 2013. For hvert prøveår brukes den som hadde best
  snitt-AUC de tre årene før. Prøveåret er aldri med på valget. Rangene fra LightGBM og CatBoost slås sammen.
- **Regelen,** med grenser fra de tre månedene før hver prøve: A er under medianen, B og C er begge blant sine 20 % sikreste, og de peker samme vei.
  15 % vises ved siden av. Ingenting læres av hvordan de tre passer sammen.
- Én kjøring. Kode: `gx1/setups/three_gates.py`.

## Krav, låst

Gjelder 20 %. Intervallene er 97,5 %, med uker som blokker. Alle krav gjelder i 2016–2021, 2022–2024 og 2025–juni 2026 hver for seg, og med intervall for alle år.

- **WEEDS_OUT_BIG_LOSSES:** blant de sikre varslene fra C er tap over 2 H1-ATR sjeldnere ved grønt lys enn ved rødt.
- **GREEN_IS_WORTH_MORE:** de samme varslene går lenger riktig vei ved grønt lys. A kan luke bort store tap og like mange store gevinster, og da er ingenting vunnet.
- **FINDS_DIRECTION:** alle tre enige, 1 og 4 timer: treff over flaks.
- **PAYS_SPREAD:** alle tre enige, 1 og 4 timer: bevegelsen er større enn spreaden.

Hver port vises også alene og to og to, så vi ser hva den tilfører. Varsler per uke telles både som barer og ett om gangen. v10 bak samme lys vises til
sammenligning og avgjør ingenting.

**Årene er brukt mange ganger.** Bestått er et spor som må prøves på nye priser, ikke et bevis. Prisene fra 1. juli 2026 er forseglet og leses ikke.
Koden er prøvd på januar og februar 2015, utenfor prøven.
