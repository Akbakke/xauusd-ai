# De fire feltmodulene

Bestilt og bygget 30. desember 2026. Hver modul er feltlisten til én av de fire fagfelt-modellene. De fire ble trent
og målt én gang natt til 31. desember, og ingen besto: [FOUR_EXPERTS_V1.md](FOUR_EXPERTS_V1.md).
Alt annet blant de 256 feltene er koblet ut, men koden er beholdt.

```python
from gx1.data import gold
from gx1.features import connected
felt = connected.fields(gold.load())  # {"structure_smc": ..., "price_action": ..., "trend_anchor": ..., "regime_macro": ...}
```

## Hva hver modul ser

| Modul | Fil | Beregnet | Koblet på |
|---|---|---|---|
| 1 Struktur | `gx1/features/structure_smc.py` | 24 | 20 |
| 2 Prisform | `gx1/features/price_action.py` | 18 | 18 |
| 3 Trend | `gx1/features/trend_anchor.py` | 6 | 6 |
| 4 Regime og makro | `gx1/features/regime_macro.py` | 15 | 15 |

Bestillingen sa omtrent 26 felt. Navnene i den blir 63 kolonner, fordi mange av dem finnes på både H1 og H4 eller M15 og H1.
59 av dem er koblet på.

**1 Struktur**, på H1 og H4: avstand til nærmeste nivå over og under, avstand til nærmeste runde 50 og 100 dollar, retning på strukturen,
størrelsen på strukturbrudd, dybden på sveip opp og ned, og avstand til snittprisen siden sist sveip. Fra de 61 feltene: `pdh`, `pdl`,
`donch_h4` og `donch_d1`.

**2 Prisform**: avstand til siste topp og bunn på H1 og H4, øvre og nedre veke og kroppens overlapp med forrige stolpe på M15 og H1, `body_h1`
og `clv_h1`. To samspill er laget her:

- `channel` er (avstand opp − avstand ned) / (avstand opp + avstand ned), slik bestillingen skrev den. Den sier hvor i kanalen prisen står, ikke
  hvor trang kanalen er. Verdien er 1 ved bunnen, 0 midt i og −1 ved toppen, og den er kuttet på 10.
- `rejection` er vekens andel av stolpen ganger nærhet til gårsdagens topp eller bunn. Nærheten er 1 når veken når nivået og 0,37 når det er én
  H1-ATR igjen. Nivået er det som gjaldt da stolpen åpnet, så en stolpe måles aldri mot en topp den laget selv.

**3 Trend**: `ema20_h1`, `ema50_h1`, `ema20_h4`, `ret12`, `ret48` og `ret276`. Ingen D1 EMA200 og ingen `ret17000`.

**4 Regime og makro**: `v12_276`, `v276_5520`, Bollinger-bredde og ATR-z på H1, time og minutt i New York, tid siden økten åpnet, time og ukedag
som sirkel, volum mot vanlig volum på samme klokkeslett, statsnoten over 1 og 4 timer, og minutter til neste og fra forrige store nyhet
(CPI, NFP, FOMC, GDP, PPI og detaljhandel).

## Slik er de kontrollert

- **Manglende nivå er tomt, aldri 0.** Regnemaskinen for de 256 feltene skriver 0 når det ikke er noe nivå over eller under. En modell leser
  det som at prisen står på nivået. Her er det tomt.
- **0 betyr 0.** Bare sveipdybde og strukturbrudd er 0 det meste av tiden, og der betyr det at ingenting skjedde på stolpen. Avstanden til
  snittprisen etter et sveip er 0 på selve sveipstolpen, fordi snittet starter på sluttprisen der.
- **Likt grunnmuren.** På ti år, 2015–2024, er alle feltene som også finnes i grunnmuren like bit for bit. Bollinger-bredde og ATR-z er like
  innen to milliondeler. Forskjellen er bare der verdien manglet.
- **Ingen fremtid.** Feltene er like når båndet kuttes midt i, og når alt etter et tidspunkt byttes ut. En H1-, H4- eller M15-stolpe teller
  først når den er lukket.
- **Ingen epokedrift.** Verdiene i 2015–2017 er sammenlignet med 2022–2024. Avviket (Kolmogorov-Smirnov) er høyst 0,10 for alle felt som er
  koblet på. Grensen var 0,12. Tomme verdier er ikke med i sammenligningen. H4-nivået over mangler oftere når gull står på nye topper: på
  2 % av stolpene i 2015–2017, 5 % i 2022–2024 og 12 % i 2025–juni 2026.
- **2025–juni 2026 er annerledes.** Målt alene mot 2015–2017 ligger sju felt over 0,12: `donch_d1` 0,19, H4-nivået under 0,15, snittprisen etter
  sveip ned på H4 0,14, kroppsoverlapp på H1 0,14 og M15 0,12, `donch_h4` 0,13 og `ema20_h4` 0,12. De fleste følger den sterke
  gulloppgangen. Ingen felt er valgt bort på grunn av dette, for de årene brukes også til å dømme modellene.
- **Nyhetsdatoene er rettet.** Kilden førte opp 14 revisjonsdager som om de var nye tall, og fem GDP-datoer var feil. Rentemøtet
  30. januar 2013 sto et kvarter for tidlig. Rettelsene står i `gx1/data/outside.py`. Kildefilen er urørt.
- **Neste nyhet er den neste med kjent dato den dagen.** Da staten stengte i 2013, 2018, 2019, 2025 og 2026, visste ingen når de stengte kontorene
  ville komme med tallene. Da teller feltet til neste nyhet som hadde en dato, ofte et rentemøte. De nye datoene teller fra dagen etter at
  de ble kunngjort. Den lengste ventetiden er 42 dager, etter rentemøtet 29. oktober 2025. En snøstorm i februar 2010 er behandlet likt.

Testene ligger i `tests/test_feature_modules_v1.py`.

## Avvik fra bestillingen

1. **De fire feltene for runde tall er regnet ut, men ikke koblet på.** Avviket mellom epokene er 0,17–0,19. Rutenettet er i dollar, og ATR har
   vokst med gullprisen, så samme avstand betyr noe annet i 2016 enn i 2024. De kan kobles på hvis avstanden regnes som andel av ruten i
   stedet.
2. **`volz_tod` er antall standardavvik, slik z-en i navnet sier.** Feltet er logaritmen av volumet mot snittet for samme minutt i New York de
   siste 20 dagene, delt på spredningen der. Rått volum delt på snittet ga et avvik på 0,13 mellom epokene.
3. **De fire klokkefeltene fra kontekst-settet er regnet på nytt i New York-tid.** Der sto de i UTC. Øktene starter 18, 03, 08 og 12 i New York,
   og klokken er den stolpen åpner på. London åpner egentlig 04 i New York noen uker i mars og rundt 1. november, når landene stiller klokken
   på ulike dager. Det er ikke rettet for.

## Grenser

- FOMC står i kalenderen fra januar 2013, og bare planlagte møter. Hastemøtene i mars 2020 mangler. De andre nyhetene er med fra juni 2009, og
  nyhetsfeltene er tomme før det.
- Statsnoten starter i november 2011. Feltene er tomme før det, og når siste pris er eldre enn 20 minutter.
- Avstandene til nivåer, topper, bunner og sveip på H1 og H4 er målt fra sluttprisen på siste lukkede stolpe, ikke fra prisen akkurat nå. Slik
  er det i grunnmuren også. Feltene fra de 61 er målt fra prisen nå, over et fast antall M5-stolper: fra 12 (`body_h1`) til 5 520
  (`donch_d1` og `v276_5520`). `pdh` og `pdl` bruker siste hele handelsdag.
- H4-stolpene følger grunnmuren og åpner 02, 06, 10, 14, 18 og 22 UTC. I New York flytter de seg derfor en time mellom sommer og vinter.
