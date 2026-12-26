# Selektiv retningsmodell, versjon 2

26. desember 2026. Brukeren sa ja til å trene neste retningsmodell med speilet
trening. Bare lukkede M5-stolper til og med juni 2026. Ingen TEST eller ordre.

**Konklusjon.** Versjon 2 besto kravet som ble låst før byggingen, og er neste
modell. Løftet er lite: rundt ett poeng. Etter spread er den fortsatt ikke
bevist lønnsom.

## Hva er nytt

- Halvparten av trærne ser hver treningsrad to ganger, også snudd opp ned med
  motsatt svar. Den andre halvparten trenes som før. Varselet er snittet.
- Fire timer (1,5 H1-ATR) er med ved siden av én time (0,75 H1-ATR).
- Søndagskvelden regnes som mandag i «gårsdagens topp og bunn». I versjon 1 så
  mandagen bare på noen få timer fra søndagen.

## Treff

Trent på nytt for hvert år, 2016–2026H1. Treff utover flaks mot dagens modell,
98,75 % intervall over blokker på fire uker:

| Tid | Utvalg | I dag | Versjon 2 | Forskjell |
|---|---|---|---|---|
| 1 time | alle | 52,9 % | 53,2 % | +0,4 [+0,1, +0,7] |
| 1 time | 10 % sikreste | 60,8 % | 61,9 % | +1,3 [+0,2, +2,4] |
| 4 timer | alle | 53,1 % | 54,1 % | +1,0 [+0,4, +1,7] |
| 4 timer | 10 % sikreste | 61,1 % | 62,0 % | +1,1 [−1,3, +3,4] |

De sikreste, per periode, i dag og versjon 2:

| Tid | 2016–2021 | 2022–2024 | 2025–2026H1 |
|---|---|---|---|
| 1 time | 61,9 / 62,7 | 56,9 / 59,2 | 62,0 / 62,5 |
| 4 timer | 62,6 / 63,6 | 55,6 / 56,6 | 65,4 / 65,8 |

Dagens modell varsler ned i 66 % av de sikre timesvarslene. Versjon 2 er
nærmere balanse med 58 %. Opp og ned treffer omtrent likt, 61,6 % og 62,2 %.

## Kritisk kontroll

- Egen kode for 2022, én time, ga samme varsler som bygget.
- Med like mange varsler per år i begge modeller er løftet blant de sikreste
  +0,9 [−0,3, +2,1] på én time og +0,4 [−1,9, +2,8] på fire. Det er altså ikke sikkert.
- Søndagsrettingen alene ga ikke målbart løft. Den er med fordi den er riktig.
- **Treffene kommer i klynger.** Tas bare det første varselet i hver serie,
  treffer det 59,4 % på én time (i dag 58,9) og 64,9 % på fire (i dag 58,0).
  Omtrent 70 % av de første varslene når ingen av grensene i tide og er ikke med i
  tallet. Rettet samme dag: 53,9 og 58,1 % sto her først. De var talt blant bare
  varsler som senere fikk et utfall, og 58–59 % av dem var ikke det første.
  Se [når boten bør gå inn](NATIVE_M5_ENTRY_TIMING_V1.md).
- Svakeste år: 2023 med 52,7 % på én time, og 2023 med 53,2 % på fire.
- Når én time peker samme vei som et sikkert firetimersvarsel, treffer det 62,1 %.
  Det gjelder 97 % av dem, så det skiller lite.
- Speilingen ble valgt fordi den hjalp på de samme årene. Dette er en kontroll av
  bygget, ikke nytt bevis.

## Etter spread

Samme regler som i [studien av følgende stopp](NATIVE_M5_ALL_FIELDS_AND_TURNS_V1.md):
inn når varselet er sikkert og bevegelsen er i gang, ut når stoppen tas. 1 R er
avstanden til første stopp.

| Varsel, stopp | Handler | I dag | Versjon 2 | Kjøp / salg, versjon 2 |
|---|---|---|---|---|
| 1 time, 1,5 ATR | 2 858 | +0,015 | −0,009 | +0,038 / −0,044 |
| 4 timer, 1,5 ATR | 1 821 | −0,014 | +0,015 | +0,067 / −0,035 |
| 4 timer, 3 ATR | 1 140 | +0,032 | +0,063 | +0,156 / −0,027 |

Fire timer med 3 ATR er i pluss i alle tre perioder, men 98,75 % intervallet er
[−0,012, +0,145], så kravet er ikke nådd. Etter 6 % årlig finansiering av kjøp er
det +0,044 [−0,016, +0,105], og med 50 % høyere spread i tillegg +0,029. Største fall var
23 R. Tilfeldige kjøp i samme måned og time ga +0,125, så mye av plusset er
gullets oppgang.

## Bruk

`python -m gx1.scripts.build_selective_direction_v2 --forecasts <LONGER_HORIZON_STUDY>
--out <mappe>` gjennom `gx1_capped_run.sh --class producer --mem 16G`, fem minutter.
`newest(mappe, stolper)` gir varselet for siste lukkede stolpe. Den fryste modellen
ligger i `GX1_RUNS/SELECTIVE_DIRECTION_V2_20261226_001`. Endres modellkoden,
nekter den å lastes.
