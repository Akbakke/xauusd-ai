# Vet ordreboken hvor gull skal? v1

26. desember 2026. Brukerens ordre: «fortsett på ordrebok». Kilden er de 26
månedene med GC-futures (Databento MBP-1, mai 2024–juni 2026) som alt lå på
disk. Ingen nye kjøp, TEST eller ordre. Alle månedene er brukt i utvikling før.

**Konklusjon.** Ordreflyten forklarer bevegelsen mens den skjer, men nesten
ingenting av det som kommer etterpå. Ingen av seks tester slo dagens modell.

## Kontroll av kilden

Egen opptelling fra råfilene, 180 minutter i mai 2024 og 180 i juni 2026, ga
nøyaktig samme antall handler, kjøpt, solgt, ukjent side og ordreflyt (OFI) i alle
minutter. Ordreflyten henger tett sammen med spotprisen i samme vindu:
rangkorrelasjon 0,65 på 15 minutter og 0,55 på en time. Klokke og fortegn stemmer.

## Felt

12 mål over 15 minutter, 1 time, 4 timer og et døgn, 48 felt: kjøpt minus
solgt, OFI, ubalanse i antall kontrakter og ordrer, vektet midtpris, påfyll og
uttak, basis mot spot, avstand til VWAP, volum, handelsstørrelse og spread. Bare
lukkede bøtter brukes. Timer uten futureshandel er ukjente, ikke nøytrale.

## Retning

Dagens 61-felts prognose alene (TODAY) mot samme prognose pluss ordreflyt, i
trær (TREES) og en lineær modell (LINE). Tidsfoldene er de fra 15. oktober.
Bedømt mai 2025–juni 2026, 62 uker, ett varsel hvert 15. minutt. AUC er i poeng, 50
er flaks. Intervallene er 99,17 % over uker.

| Tid | AUC TODAY | TREES mot TODAY | LINE mot TODAY | 10 % sikreste: TODAY / TREES / LINE |
|---|---|---|---|---|
| 15 minutter | 52,3 | +0,1 [−1,5, +1,7] | +0,0 [−1,3, +1,4] | 56,7 / 55,0 / 57,9 |
| 1 time | 53,8 | −1,2 [−4,1, +1,6] | −0,3 [−2,4, +1,8] | 60,1 / 56,1 / 56,8 |
| 4 timer | 55,0 | −3,4 [−7,8, +1,1] | −1,1 [−4,7, +2,1] | 65,5 / 57,8 / 57,9 |

Ingen test nådde kravet. Mot samme modell med 28 dager gammel ordreflyt var
forskjellen heller ikke målbar. Tilleggsmodellene lærte av bare 11–23 måneder,
og det kan ha gjort dem dårligere enn TODAY.

Uten modell: 36 felt ble målt mot spotbevegelsen de neste 15 minuttene, timen og
fire timene, etter at det prisen selv forklarer var tatt ut. To av 108 skilte
seg fra null, begge prisfelt og begge svake: VWAP-avstand 15 minutter (−0,020)
og basis 1 time mot fire timer (+0,020). Ingen handelsflyt gjorde det.

## Hvor lenge varer et trykk?

Målt etterpå, som forklaring. Futures mot futures, minutt for minutt:

| OFI siste minutt mot | Rangkorrelasjon, 95 % |
|---|---|
| samme minutt | 0,765 [0,754, 0,775] |
| neste minutt | 0,010 [0,007, 0,012] |
| neste 5 minutter | 0,008 [0,005, 0,010] |
| neste 60 minutter | 0,004 [0,001, 0,008] |

Etter den sterkeste tidelen av minuttene går prisen i snitt 0,009 dollar videre
neste minutt. Futuresspreaden i de samme minuttene er 0,39 dollar.

## Grenser

- MBP-1 viser bare beste kjøp og salg. Dypere bok er ikke prøvd.
- Store enkelthandler, volum per prisnivå og flyt akkurat ved kjente nivåer er
  ikke prøvd her.
- 14 bedømte måneder er lite. En sammenheng under omtrent 0,03 på en time og
  0,04 på fire timer kan ikke utelukkes.
- TODAY traff 82 % av 372 sikre firetimersvarsler fra desember 2025 til juni
  2026. 107 av dem er fra to dager, 29. og 30. januar. Snittet per dag er 72 % over
  50 dager. Det er ikke et bevis.

## Bruk

`python -m gx1.audit.gc_flow_study_v1 --forecasts <LONGER_HORIZON_STUDY> --out <mappe>`
gjennom `gx1_capped_run.sh --class producer --mem 16G`, og
`python -m gx1.audit.gc_minute_decay_v1 --out <mappe>` med `--class audit --mem 4G`.
