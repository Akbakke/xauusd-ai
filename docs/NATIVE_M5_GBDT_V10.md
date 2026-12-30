# Ren retning fra neste åpning til slutt, v10

> **30. desember 2026:** Dømt etter den gamle regelen om treffandel. Etter den nye dommeren tjener varslene herfra ikke mer enn spreaden, se [NET_MOVE_JUDGE_V1.md](NET_MOVE_JUDGE_V1.md).

29. desember 2026. Fortsetter [v3](NATIVE_M5_GBDT_V3.md) og [v9](NATIVE_M5_GBDT_V9.md). Bare retning, ingen handler.

**Status:** kjørt én gang 29.12. og talt på nytt med egen kode. **30 minutter, 1 time og 4 timer finner retning. 15 minutter gjør det ikke.
Ingen horisont betaler spreaden.** Kjøringen gjentas ikke.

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

## Resultat

| Topp 10 %, filter 0,4 | Over flaks, poeng [98,75 %] | FINDS_DIRECTION | Igjen etter spread, ATR [98,75 %] | PAYS_SPREAD |
|---|---|---|---|---|
| 15m | −1,0 [−1,6, −0,4] | nei | −0,086 [−0,093, −0,080] | nei |
| 30m | 3,4 [2,8, 4,1] | ja | −0,074 [−0,084, −0,064] | nei |
| 1h | 6,4 [5,4, 7,4] | ja | −0,053 [−0,069, −0,038] | nei |
| 4h | 5,5 [3,9, 7,3] | ja | −0,028 [−0,083, 0,025] | nei |

### Topp 10 %, filter 0,4

| Horisont | Periode | Varsler | Treff % | Flaks % | Bevegelse $ | Spread $ | Bevegelse ATR | Spread ATR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 15m | 2016–2021 | 42036 | 49,0 | 50,0 | 0,04 | 0,39 | 0,014 | 0,118 |
| 15m | 2022–2024 | 20625 | 48,6 | 50,0 | 0,02 | 0,31 | 0,003 | 0,071 |
| 15m | 2025–juni 2026 | 10544 | 50,2 | 50,4 | 0,05 | 0,70 | 0,009 | 0,059 |
| 15m | Alle år | 73205 | 49,1 | 50,1 | 0,04 | 0,41 | 0,010 | 0,096 |
| 30m | 2016–2021 | 42197 | 54,3 | 50,0 | 0,13 | 0,41 | 0,034 | 0,119 |
| 30m | 2022–2024 | 21526 | 52,6 | 50,2 | −0,00 | 0,32 | 0,002 | 0,068 |
| 30m | 2025–juni 2026 | 10348 | 53,0 | 50,8 | 0,15 | 0,75 | 0,012 | 0,058 |
| 30m | Alle år | 74071 | 53,6 | 50,2 | 0,09 | 0,43 | 0,022 | 0,096 |
| 1h | 2016–2021 | 41751 | 57,9 | 50,0 | 0,23 | 0,44 | 0,052 | 0,117 |
| 1h | 2022–2024 | 21665 | 55,8 | 50,2 | 0,13 | 0,34 | 0,029 | 0,068 |
| 1h | 2025–juni 2026 | 11498 | 53,6 | 51,1 | 0,13 | 0,78 | 0,022 | 0,059 |
| 1h | Alle år | 74914 | 56,6 | 50,2 | 0,19 | 0,46 | 0,041 | 0,094 |
| 4h | 2016–2021 | 43958 | 56,7 | 50,0 | 0,23 | 0,45 | 0,056 | 0,116 |
| 4h | 2022–2024 | 23104 | 54,1 | 50,9 | 0,06 | 0,34 | 0,008 | 0,064 |
| 4h | 2025–juni 2026 | 10634 | 59,2 | 53,5 | 2,85 | 0,78 | 0,223 | 0,058 |
| 4h | Alle år | 77696 | 56,3 | 50,7 | 0,54 | 0,46 | 0,065 | 0,092 |

### Topp 5 %, filter 0,4

| Horisont | Periode | Varsler | Treff % | Flaks % | Bevegelse $ | Spread $ | Bevegelse ATR | Spread ATR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 15m | 2016–2021 | 21120 | 48,7 | 50,0 | 0,04 | 0,38 | 0,015 | 0,118 |
| 15m | 2022–2024 | 10334 | 48,3 | 50,0 | 0,02 | 0,31 | 0,004 | 0,071 |
| 15m | 2025–juni 2026 | 5315 | 50,3 | 50,4 | 0,10 | 0,71 | 0,011 | 0,060 |
| 15m | Alle år | 36769 | 48,8 | 50,1 | 0,05 | 0,41 | 0,011 | 0,096 |
| 30m | 2016–2021 | 20771 | 55,3 | 50,1 | 0,15 | 0,42 | 0,041 | 0,120 |
| 30m | 2022–2024 | 10702 | 52,8 | 50,2 | −0,04 | 0,32 | −0,002 | 0,068 |
| 30m | 2025–juni 2026 | 5234 | 54,4 | 50,9 | 0,31 | 0,77 | 0,021 | 0,058 |
| 30m | Alle år | 36707 | 54,4 | 50,2 | 0,12 | 0,44 | 0,026 | 0,096 |
| 1h | 2016–2021 | 21118 | 59,0 | 50,0 | 0,26 | 0,45 | 0,056 | 0,118 |
| 1h | 2022–2024 | 10592 | 57,7 | 50,2 | 0,17 | 0,34 | 0,037 | 0,068 |
| 1h | 2025–juni 2026 | 5972 | 54,3 | 51,2 | 0,31 | 0,79 | 0,033 | 0,059 |
| 1h | Alle år | 37682 | 57,9 | 50,2 | 0,24 | 0,47 | 0,047 | 0,095 |
| 4h | 2016–2021 | 22919 | 58,4 | 50,1 | 0,27 | 0,46 | 0,077 | 0,115 |
| 4h | 2022–2024 | 12556 | 55,5 | 51,1 | 0,31 | 0,34 | 0,043 | 0,062 |
| 4h | 2025–juni 2026 | 5573 | 60,9 | 53,7 | 3,56 | 0,80 | 0,296 | 0,057 |
| 4h | Alle år | 41048 | 57,8 | 50,9 | 0,73 | 0,47 | 0,096 | 0,091 |

### Topp 10 %, filter 0,25

| Horisont | Periode | Varsler | Treff % | Flaks % | Bevegelse $ | Spread $ | Bevegelse ATR | Spread ATR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 15m | 2016–2021 | 42153 | 56,6 | 50,0 | 0,12 | 0,44 | 0,029 | 0,121 |
| 15m | 2022–2024 | 21422 | 52,9 | 50,0 | 0,01 | 0,32 | 0,003 | 0,068 |
| 15m | 2025–juni 2026 | 10746 | 52,8 | 50,2 | −0,05 | 0,76 | −0,005 | 0,057 |
| 15m | Alle år | 74321 | 55,0 | 50,0 | 0,06 | 0,45 | 0,017 | 0,096 |
| 30m | 2016–2021 | 42918 | 57,6 | 50,0 | 0,15 | 0,43 | 0,036 | 0,119 |
| 30m | 2022–2024 | 20975 | 54,8 | 50,2 | 0,07 | 0,33 | 0,017 | 0,068 |
| 30m | 2025–juni 2026 | 11359 | 53,7 | 50,8 | 0,03 | 0,80 | 0,010 | 0,056 |
| 30m | Alle år | 75252 | 56,2 | 50,2 | 0,11 | 0,46 | 0,027 | 0,095 |
| 1h | 2016–2021 | 43707 | 58,8 | 50,0 | 0,23 | 0,43 | 0,055 | 0,118 |
| 1h | 2022–2024 | 21476 | 56,4 | 50,3 | 0,11 | 0,34 | 0,027 | 0,068 |
| 1h | 2025–juni 2026 | 11102 | 54,2 | 50,8 | 0,14 | 0,80 | 0,018 | 0,059 |
| 1h | Alle år | 76285 | 57,4 | 50,2 | 0,18 | 0,46 | 0,042 | 0,095 |
| 4h | 2016–2021 | 41846 | 56,2 | 50,0 | 0,26 | 0,47 | 0,048 | 0,118 |
| 4h | 2022–2024 | 22617 | 54,7 | 50,6 | 0,09 | 0,33 | 0,017 | 0,062 |
| 4h | 2025–juni 2026 | 9046 | 59,3 | 52,9 | 2,66 | 0,79 | 0,223 | 0,055 |
| 4h | Alle år | 73509 | 56,1 | 50,6 | 0,50 | 0,47 | 0,060 | 0,093 |

### Hjelper støyfilteret? Alle år, topp 10 %, treff / bevegelse i ATR

| Horisont | Uten filter | 0,25 | 0,4 |
|---|---:|---:|---:|
| 15m | 54,6 % / 0,009 | 55,0 % / 0,017 | 49,1 % / 0,010 |
| 30m | 55,8 % / 0,019 | 56,2 % / 0,027 | 53,6 % / 0,022 |
| 1h | 57,0 % / 0,033 | 57,4 % / 0,042 | 56,6 % / 0,041 |
| 4h | 55,5 % / 0,044 | 56,1 % / 0,060 | 56,3 % / 0,065 |

0,25 gir større bevegelse enn uten filter på alle fire horisonter, men forskjellen er 0,008 til 0,016 ATR og spreaden er rundt 0,095.
0,4 ødelegger 15 minutter: bare 17 % av barene er da igjen til læring.

## Sett etterpå, avgjør ingenting

- **Hvorfor treff ikke blir penger:** modellen har oftest rett når lite skjer. På én time med filter 0,4 treffer den 59,8 % når prisen flytter seg
  0,25–1 ATR, 50,3 % ved 1–2 ATR og 39,5 % over 2 ATR. Et riktig varsel gir 0,46 ATR i snitt, et galt koster 0,50. Slik er det på alle horisonter unntatt 15 minutter med 0,4.
- **Fordelen krymper:** én time var 7,9 poeng over flaks i 2016–2021, 5,6 i 2022–2024 og 2,5 i 2025–juni 2026.
- **Fire timer i 2025–juni 2026 er ikke et funn.** Bevegelsen var 2,85 dollar mot 0,78 i spread, men 95 % av varslene var kjøp mens gull steg.
  - Trekker vi fra det gull steg samme måned, og spreaden, er 0,082 ATR igjen, og intervallet går fra −0,034 til +0,198 (95 %).
  - Med ett varsel om gangen er det 607 varsler, 0,064 ATR etter spread, fra −0,048 til +0,182.
  - Fem uker av 79 står for 78 % av gevinsten. I 2022–2024 ga samme modell 0,06 dollar per varsel mot 0,34 i spread.
- **Ett varsel om gangen, alle år:** 1 time treffer 56,4 % og 4 timer 54,6 %. Etter spread er det −0,051 og −0,080 ATR.

## Forbehold

- Årene er brukt mange ganger. At retning finnes på 30 minutter til 4 timer, er ikke bekreftet på nye priser. Timemodellen i v3 besto også her og strøk på
  juli–desember 2026.
- Spreaden er leverandørens egen, uten glidning og kommisjon.
- Egen kode fant samme antall varsler i alle rader. Største avvik i de andre tallene var 0,002.
