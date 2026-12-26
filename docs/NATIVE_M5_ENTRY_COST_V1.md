# Lønner det seg med OANDAs kostnader? v1

26. desember 2026. Brukeren valgte OANDA som megler. Prisene i prosjektet er
OANDAs egne bud og salg. Regler og krav låst før tallene ble lest, men etter at
spread per time og år var sett. Gjenbrukte år 2016–2026H1, ingen TEST eller ordre.

**Konklusjon.** Ingen av de seks testene besto. Å gå inn bare når spreaden er
liten hjalp mest på én time med bekreftelse, men løftet er ikke sikkert.

## OANDAs kostnad

- Median spread i prisene: 0,25 dollar i 2022, 0,63 i 2025 og 0,79 i 2026.
- Den er nesten flat over døgnet. I timen fra kl. 17 New York er den 40–60 % høyere.
- [OANDAs EU-side](https://cloudflare-www.oanda.com/eu-en/trading/our-pricing) oppgir XAU/USD fra 25 cent med bare spread.
- Andre OANDA-selskaper har en modell med lavere spread og kurtasje, for eksempel
  [Asia](https://www.oanda.com/assets/documents/1992/Q425_offer__OANDA_Asia_Pacific_Core_spreads__Commissions_Price_Sheet_.pdf). Om den tilbys brukeren, er ikke avklart.
- Finansiering er [størrelse × årsrate / 365](https://oanda.com/uk-en/trading/financing-fees). Raten for gull er ikke funnet. Her brukes 6 %
  per år på kjøp og ingenting på salg, som er en antakelse.

## Resultat etter spread og finansiering

R per handel. 1 R er første stoppavstand. 99,17 % intervall for seks tester.

| Inngang | Alltid | Ikke 16–19 New York | Bare lav spread |
|---|---|---|---|
| 4 timer, første varsel | +0,038 | +0,051 [−0,029, +0,136] | +0,050 [−0,038, +0,142] |
| 1 time, ekstra sikkert | +0,035 | +0,005 [−0,088, +0,102] | +0,017 [−0,103, +0,143] |
| 1 time, bekreftelse | +0,046 | +0,047 [−0,043, +0,140] | **+0,088 [−0,035, +0,215]** |

Lav spread betyr spread delt på H1-ATR under medianen året før.

Bekreftelse med lav spread har 776 handler. Kjøp ga +0,113 og salg +0,069, og den
slo tilfeldige innganger med 95 % intervall [+0,038, +0,224]. 2022–2024 ga −0,008.
Forskjellen mot å gå inn alltid er +0,042 [−0,012, +0,095], altså ikke sikker.

## Hva det betyr på en konto

Sum R per år etter spread og finansiering. Med 1 % av kontoen per R er 1 R omtrent
1 %. Regnet ut etterpå, som beskrivelse.

| Regler | Handler i året | R i året, 95 % | R i året 2016–2024 | Største fall |
|---|---|---|---|---|
| 1 time, bekreftelse, lav spread | 74 | +6,5 [−0,2, +13,7] | +3,2 | 16 R |
| 4 timer, første varsel | 110 | +4,2 [−2,4, +10,8] | +2,2 | 24 R |
| Begge samtidig | 184 | +10,7 [+0,4, +22,0] | +5,4 | 34 R |

Mye kommer fra 2025 og 2026. Begge samtidig ga tap i fire av elleve år (2017, 2018,
2022 og 2023). Reglene er valgt på de samme årene, så dette er for pent.

## Kontroll og grenser

- Egen kode ga de samme 776 handlene og samme snitt for den beste regelen.
- `TRADES.npz` er lagret før finansiering. `after_financing` trekker den fra.
- Glidning, nyheter og avviste ordre er ikke med.
- Seks måneder nye priser ville gitt under hundre handler. Det er for lite til å
  skille +0,09 R fra null.

## Bruk

`python -m gx1.audit.entry_cost_study_v1 --forecasts <SELECTIVE_DIRECTION_V2> --out <mappe>`
gjennom `gx1_capped_run.sh --class audit --mem 4G`.
