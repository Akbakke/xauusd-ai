# Ren retning fra neste åpning til slutt, v10

29. desember 2026. Fortsetter [v3](NATIVE_M5_GBDT_V3.md) og [v9](NATIVE_M5_GBDT_V9.md). Bare retning, ingen handler.

**Status:** låst, ikke kjørt.

## Bestillingen

Brukeren nullstilte fasiten 29.12.: ingen grenser, ingen topp eller bunn, ingen stopp. På hver M5-bar `t` skal modellen si hvilken vei det går fra
`Open[t+1]` til `Close[t+H]`, uansett hva prisen gjør underveis.

| Horisont | H |
|---|---:|
| 15 minutter | 3 |
| 30 minutter | 6 |
| 1 time | 12 |
| 4 timer | 48 |

**Hva er nytt mot v3?** END i v3 hadde nesten samme fasit for én og fire timer, fra sluttkursen i `t`. Den traff 57,2 % og 55,3 %, men prisen gikk bare
0,035 og 0,033 H1-ATR riktig vei. Nytt nå er start på neste åpning, støyfilteret, 15 og 30 minutter, renten, og at bevegelsen måles mot ekte spread.

## Plan

- **Støyfilter bare i læringen:** barer der `|delta|` er over 0,4 H1-ATR. 0,25 kjøres også, og 0 som kontroll på om filteret hjelper. Filteret gjelder
  delene trærne læres av og stoppes på. Prøven og grensene for sikre varsler bruker alle barer.
- **Felt:** de 61 for gull og ni for tiårsrenten (`USB10Y`). Renten starter i november 2011. Eldre rader har tomme rentefelt.
- **Hver runde:** tvillinger ut (rangkorrelasjon over 0,85), CatBoost-SHAP velger 18 felt, LightGBM og CatBoost lærer på dem, og rangene slås sammen.
- **Læring:** alt siden 2010 fram til prøven, ny runde annenhver måned, høyst 100 000 rader jevnt i tid, med speilede rader. Tomrom på 96 barer mellom delene.
  Lang historikk er valgt fordi den var best i v1 og v2.
- **Grenser:** topp 10 % og 5 % settes på alle barer i de tre månedene før prøven.
- Barer der tiden går over en helg, har ingen fasit og måles ikke. Døgnpausen er med.
- Én kjøring. Kode: `gx1/setups/close_model.py`.

## Hva som måles

2016–2021, 2022–2024 og 2025–juni 2026, for topp 10 % og topp 5 %:

- **Treff:** andel varsler der prisen lukket riktig vei. Uendret pris teller som feil.
- **Flaks:** samme vei på en tilfeldig bar samme år. Gull steg, så kjøp treffer litt over halvparten uten evne.
- **Bevegelse:** snitt varslets vei i dollar og i H1-ATR, i midtpris, mot ekte spread: halve spreaden på åpningen og halve på slutten.

## Krav, låst

Gjelder filter 0,4, begge trær samlet, topp 10 %. Intervallene er 98,75 % (fire horisonter), med uker som blokker.

- **FINDS_DIRECTION:** treff over flaks i alle tre perioder, og intervallet over alle år er over null.
- **PAYS_SPREAD:** bevegelsen er større enn spreaden i alle tre perioder, og intervallet for det som er igjen er over null.

Topp 5 %, de andre filtrene og hvert tre for seg avgjør ingenting.

**Årene er brukt mange ganger.** Bestått er et spor som må prøves på nye priser, ikke et bevis. Prisene fra 1. juli 2026 er forseglet og leses ikke.
Koden er prøvd på andre halvår 2015, utenfor prøven.
