# GX1 · selektiv retningsmodell v1 · 26.12.2026

Modellen svarer OPP, NED eller USIKKER ved hver lukket native M5. Målet er
retning, ikke handel. Ingen kostnader, ordre, M1, GC eller ekstern makro.

**Spørsmål.** Hvilken side av close ± 0,75 × siste lukkede H1 ATR14 nås først
innen tolv sammenhengende M5? Samme fasit som T1. Begge sider i samme stolpe
eller ingen side gir ikke noe utfall.

**Modell.** Snitt av to like tremodeller (HGB) på 61 kausale pristrekk fra
M5 til 60 dager. Den ene lærer av fem år, den andre av alt fra 2010.
«Sikker» er de 10 % eller 2 % mest bestemte prognosene. Grensene settes av
tidligere prognoser utenfor treningen, aldri av perioden som måles.

## Målt, årlig fremover 2016–2026H1

| Utvalg | Alle | 2016–21 | 2022–24 | 2025–26H1 |
|---|---|---|---|---|
| Alle stolper | 52,8 % | 53,2 | 52,0 | 53,1 |
| 10 % sikreste | 60,2 % [58,6–61,9] | 61,1 | 56,9 | 61,7 |
| 2 % sikreste | 66,9 % [63,8–69,9] | 65,4 | 66,1 | 72,5 |

Svakeste år er 2023 med 51 % og 56 %. OPP og NED treffer omtrent likt, men
modellen velger OPP for sjelden: 30 % av de 2 % sikreste mot 44 % faktiske.
T1 treffer 51,1 % totalt og 53,6 % på sine 2 % sikreste i 2022–24.

## Grenser

- Treff gjelder kall der en side ble nådd. Det skjer for 31 % av de
  sikreste kallene. Resten beveger seg for lite.
- Kallene klumper seg på få dager. Ett kall per episode ga 64, 66 og 57 %
  i de tre periodene i forstudien, som brukte en litt annen ATR.
- 2025–26H1 er gjenbrukt DEV, og oppsettet er valgt etter flere forsøk på
  disse årene. Ingen urørt bekreftelse finnes.
- Et marked med tilfeldig fortegn ga omtrent 50 % med samme prosess.
- For bevegelser over ett til fem døgn var treffene omtrent 50 %.

## Bruk

`python -m gx1.scripts.run_selective_direction_v1 build|issue|score`, gjennom
`gx1_capped_run.sh --class audit`. `issue` nekter prognoser som ikke skrives
innen fem minutter etter stolpens slutt. Loggen er hashkjedet, og `score`
stopper hvis logg eller priser er endret.

`log_selective_direction_v1` henter nye lukkede M5 og logger én prognose.
Den kjøres hvert femte minutt av `scripts/systemd/gx1-selective-direction-log.timer`
etter operatørvedtaket 26.12.2026 i GX1_RULES. Logg og priser ligger i
`GX1_RUNS/SELECTIVE_DIRECTION_V1_LOG_20261226_001`. En stolpe som ble
misset, får ingen prognose. Bare prognoser logget før utfallet teller. Ingen ny tilpasning på loggede
utfall. Vurder først etter minst 200 nådde utfall blant de 10 % sikreste,
fordelt på minst åtte uker. Kravet er nedre 95 %-grense over 50 %.
