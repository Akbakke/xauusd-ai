# Tre modeller med hver sin oppgave, v11

> **30. desember 2026:** Dømt etter den gamle regelen om treffandel. Etter den nye dommeren tjener varslene herfra ikke mer enn spreaden, se [NET_MOVE_JUDGE_V1.md](NET_MOVE_JUDGE_V1.md).

29. desember 2026. Fortsetter [v10](NATIVE_M5_GBDT_V10.md). Bare retning, ingen handler.

**Status:** kjørt én gang 29.12. og talt på nytt med egen kode. **Vokteren stopper 90 % av de store tapene, men varslene blir ikke sikkert mer verdt.
Alle tre enige finner retning på 1 og 4 timer, men betaler ikke spreaden.** Kjøringen gjentas ikke.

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

## Resultat

| Krav | Svar | Tall for alle år [97,5 %] |
|---|---|---|
| WEEDS_OUT_BIG_LOSSES | **ja** | 2,1 poeng færre store tap [1,9, 2,4] |
| GREEN_IS_WORTH_MORE | **nei** | 0,017 ATR mer per varsel [−0,001, 0,036], og under null i 2025–juni 2026 |
| FINDS_DIRECTION, 1 time | **ja** | 6,5 poeng over flaks [4,5, 8,5] |
| FINDS_DIRECTION, 4 timer | **ja** | 6,2 poeng over flaks [3,3, 9,1] |
| PAYS_SPREAD, 1 time | **nei** | −0,063 ATR igjen etter spread [−0,087, −0,039] |
| PAYS_SPREAD, 4 timer | **nei** | −0,026 ATR igjen etter spread [−0,094, 0,045] |

### Vokteren på de sikre varslene fra C, 1 time

| Periode | Tap over 2 ATR, grønt % | rødt % | Store tap stoppet % | Varsler stoppet % | Gevinst over 2 ATR, grønt % | rødt % | Treff grønt % | rødt % | Bevegelse grønt, ATR | rødt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2016–2021 | 0,3 | 2,5 | 91,1 | 55,5 | 0,1 | 1,4 | 55,8 | 54,0 | 0,032 | 0,007 |
| 2022–2024 | 0,3 | 2,5 | 90,1 | 54,2 | 0,1 | 1,7 | 54,2 | 52,2 | 0,017 | 0,003 |
| 2025–juni 2026 | 0,4 | 2,2 | 85,0 | 51,2 | 0,2 | 1,3 | 51,5 | 52,8 | 0,002 | 0,007 |
| Alle år | 0,3 | 2,5 | 90,0 | 54,5 | 0,1 | 1,5 | 54,7 | 53,3 | 0,023 | 0,006 |

### Alle tre enige, 20 % sikreste, hver bar

| Horisont | Periode | Varsler | Per uke | Treff % | Flaks % | Bevegelse $ | Spread $ | Bevegelse ATR | Spread ATR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1h | 2016–2021 | 7722 | 24,6 | 58,5 | 50,1 | 0,16 | 0,41 | 0,036 | 0,112 |
| 1h | 2022–2024 | 3573 | 22,6 | 53,1 | 50,2 | −0,04 | 0,32 | −0,003 | 0,065 |
| 1h | 2025–juni 2026 | 1326 | 16,8 | 56,7 | 52,0 | 1,24 | 0,75 | 0,086 | 0,061 |
| 1h | Alle år | 12621 | 23,0 | 56,8 | 50,3 | 0,22 | 0,42 | 0,030 | 0,093 |
| 4h | 2016–2021 | 7189 | 22,9 | 57,9 | 50,2 | 0,37 | 0,40 | 0,068 | 0,108 |
| 4h | 2022–2024 | 3225 | 20,4 | 51,6 | 50,3 | −0,10 | 0,32 | −0,041 | 0,066 |
| 4h | 2025–juni 2026 | 1255 | 15,9 | 63,5 | 53,4 | 4,88 | 0,74 | 0,324 | 0,060 |
| 4h | Alle år | 11669 | 21,3 | 56,7 | 50,6 | 0,73 | 0,42 | 0,066 | 0,092 |

### Alle tre enige, 20 % sikreste, ett varsel om gangen

| Horisont | Periode | Varsler | Per uke | Treff % | Flaks % | Bevegelse $ | Spread $ | Bevegelse ATR | Spread ATR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1h | 2016–2021 | 1764 | 5,6 | 57,3 | 50,1 | 0,08 | 0,39 | 0,022 | 0,110 |
| 1h | 2022–2024 | 854 | 5,4 | 52,5 | 50,3 | 0,08 | 0,33 | 0,015 | 0,065 |
| 1h | 2025–juni 2026 | 353 | 4,5 | 55,5 | 51,9 | 0,81 | 0,79 | 0,051 | 0,059 |
| 1h | Alle år | 2971 | 5,4 | 55,7 | 50,4 | 0,17 | 0,42 | 0,023 | 0,091 |
| 4h | 2016–2021 | 948 | 3,0 | 55,9 | 50,3 | 0,10 | 0,38 | −0,003 | 0,108 |
| 4h | 2022–2024 | 476 | 3,0 | 52,3 | 50,6 | 0,15 | 0,32 | 0,015 | 0,064 |
| 4h | 2025–juni 2026 | 217 | 2,8 | 58,1 | 53,4 | 0,32 | 0,77 | 0,129 | 0,057 |
| 4h | Alle år | 1641 | 3,0 | 55,1 | 50,8 | 0,15 | 0,42 | 0,020 | 0,089 |

### Alle tre enige, 15 % sikreste, hver bar

| Horisont | Periode | Varsler | Per uke | Treff % | Flaks % | Bevegelse $ | Spread $ | Bevegelse ATR | Spread ATR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1h | 2016–2021 | 4669 | 14,9 | 60,5 | 50,1 | 0,21 | 0,43 | 0,056 | 0,112 |
| 1h | 2022–2024 | 2260 | 14,3 | 52,9 | 50,1 | −0,06 | 0,32 | −0,005 | 0,064 |
| 1h | 2025–juni 2026 | 737 | 9,3 | 58,8 | 52,1 | 1,62 | 0,77 | 0,123 | 0,060 |
| 1h | Alle år | 7666 | 14,0 | 58,1 | 50,3 | 0,27 | 0,43 | 0,044 | 0,093 |
| 4h | 2016–2021 | 4331 | 13,8 | 60,5 | 50,2 | 0,58 | 0,41 | 0,130 | 0,109 |
| 4h | 2022–2024 | 2016 | 12,8 | 50,2 | 50,2 | −0,17 | 0,32 | −0,064 | 0,066 |
| 4h | 2025–juni 2026 | 688 | 8,7 | 65,0 | 53,5 | 5,99 | 0,75 | 0,392 | 0,060 |
| 4h | Alle år | 7035 | 12,8 | 58,0 | 50,5 | 0,90 | 0,42 | 0,100 | 0,092 |

### Hva hver port tilfører, alle år, 20 % sikreste

| Porter | Varsler per uke | 1 time: treff % | bevegelse | etter spread | 4 timer: treff % | bevegelse | etter spread |
|---|---:|---:|---:|---:|---:|---:|---:|
| C | 269 | 54,0 | 0,013 | −0,081 | 51,7 | −0,006 | −0,100 |
| B | 272 | 52,0 | 0,003 | −0,085 | 52,7 | −0,016 | −0,104 |
| A + C | 122 | 54,7 | 0,023 | −0,069 | 52,1 | 0,016 | −0,074 |
| A + B | 134 | 52,7 | 0,012 | −0,075 | 54,1 | 0,024 | −0,062 |
| B + C | 52 | 55,2 | 0,020 | −0,074 | 54,4 | −0,007 | −0,101 |
| A + B + C | 23 | 56,8 | 0,030 | −0,063 | 56,7 | 0,066 | −0,026 |

## Hva det betyr

- **Vokteren virker, men store tap var ikke hovedproblemet.** Bare 2,5 % av varslene ved rødt lys taper over 2 ATR, og 1,5 % vinner like mye. Når begge stoppes, blir lite igjen.
  AUC for A er 0,82.
- **Den er for en stor del en klokke.** Fra 07 til 11 i New York er lyset nesten alltid rødt, fra 14 til 01 for det meste grønt. Klokketimen alene gir AUC 0,79, regnet på de samme årene.
  Innenfor samme time er AUC for A 0,68, så den ser også noe mer.
- **Spreaden er hovedproblemet.** Ved grønt lys gir et riktig varsel fra C 0,36 ATR, et galt koster 0,38 og spreaden er 0,09. Da må rundt 64 % være riktige. C traff 54,7 %.
- **Kompasset er svakt.** AUC er rundt 0,51. I 16 av 63 runder lærte minst én av de to B-modellene nesten ingenting, og en fjerdedel av varslene kommer fra slike runder.
- **2022–2024 er svakest.** Treffet er 53,1 % på 1 time og 51,6 % på 4 timer, og prisen gikk i snitt feil vei når hver bar telles.
- **Fire timer i 2025–juni 2026 er ikke et funn.** Bevegelsen er 4,88 dollar mot 0,74 i spread, men 91 % av varslene er kjøp mens gull steg. Med ett varsel om gangen er det
  217 varsler, 58,1 % treff og 0,072 ATR etter spread, fra −0,120 til +0,255 (95 %).
- **Én modell slår tre.** v10 bak samme lys traff 57,9 % og ga 0,048 ATR på 77 varsler i uka. De tre enige ga 56,8 % og 0,030 ATR på 23. Heller ikke v10 betaler
  spreaden: −0,044 ATR igjen. v10 ser klokke og korte avkastninger, som C ikke fikk.

## Forbehold

- **Årene er brukt mange ganger.** At retning finnes, er ikke bekreftet på nye priser.
- **En feil i målingen av B:** prosjektets AUC rangerer like prognoser etter rekkefølge. Det ga en annen innstilling for LightGBM i B i 2022 og 2026 enn rettferdig rangering ville gitt.
  Regnet om med rettferdig rangering blir treffet 56,7 % på 1 time og 56,6 % på 4 timer, og ingen svar endres. Tabellene over er fra den låste kjøringen.
- Spreaden er leverandørens egen, uten glidning og kommisjon.
- Egen kode fant samme antall varsler i alle rader, og samme lys og samme sikre varsler fra C. Største avvik i de andre tallene var 0,005.
