# Når i en varselserie bør boten gå inn? v1

26. desember 2026. Brukerens svar: «Ja, test det». Varsler fra versjon 2, 10 %
sikreste, 2016–2026H1. Regler og krav låst før tallene ble lest. Gjenbrukte år,
ingen TEST eller ordre.

**Konklusjon.** På fire timer hjelper det ikke å vente. Gå inn på det første
varselet. På én time treffer de ekstra sikre varslene klart bedre, men ingen
inngang er bevist lønnsom etter spread.

## Regler

En serie er sikre varsler samme vei. Den slutter når det ikke har kommet noe på én
time eller fire timer, eller når et sikkert varsel går motsatt vei. Halvparten av
seriene varer under 0,8 timer på én time og 3,2 timer på fire. Høyst én inngang
per serie. Grensen er 0,75 H1-ATR på én time og 1,5 på fire.

## Treff

Bare innganger der en av grensene ble nådd, omtrent 30 %. Forskjellen er treff
utover flaks mot første varsel, 99,58 % intervall for tolv tester.

| Inngang | 1 time | Forskjell | 4 timer | Forskjell |
|---|---|---|---|---|
| Første varsel | 59,4 % | | 64,9 % | |
| Vent 15 minutter | 61,3 % | +1,8 [−2,9, +6,4] | 63,3 % | −1,8 [−6,4, +2,9] |
| Vent 1 time | 63,0 % | +3,6 [−3,6, +10,7] | 63,7 % | −1,4 [−8,5, +5,5] |
| Vent 4 timer | 55,1 % | −4,1 [−13,9, +5,6] | 59,4 % | −5,5 [−17,8, +6,2] |
| Rekyl, en halv grense | 61,3 % | +1,8 [−6,5, +10,2] | 59,7 % | −5,2 [−16,1, +5,6] |
| Bekreftelse, en halv grense | 62,9 % | +3,4 [−2,6, +9,7] | 62,0 % | −3,0 [−13,6, +7,6] |
| Ekstra sikkert, 2 % | **70,7 %** | **+11,3 [+4,1, +18,6]** | 63,4 % | −1,6 [−12,7, +9,4] |

Ekstra sikkert på én time besto kravet. Det bygger på 351 avgjorte innganger, og
løftet er svakest i 2025–2026H1: 62,8 % av 43.

## Verdi etter spread

Én handel om gangen, stopp som følger to grenser bak. 1 R er første stoppavstand.
95 % intervall:

| Inngang | Handler | Som i dag | Uten spread | Kjøp / salg |
|---|---|---|---|---|
| 1 time, første | 3 081 | −0,019 [−0,058, +0,021] | +0,047 | +0,029 / −0,056 |
| 1 time, bekreftelse | 1 326 | +0,054 [−0,014, +0,123] | +0,127 | +0,096 / +0,023 |
| 1 time, ekstra sikkert | 1 141 | +0,044 [−0,024, +0,114] | +0,113 | +0,087 / +0,008 |
| 4 timer, første | 1 151 | +0,059 [−0,001, +0,121] | +0,089 | +0,143 / −0,029 |

Ingen besto kravet. Uten spread er alle fire klart over null. Retningen er altså
ekte på disse årene, men omtrent like liten som kostnaden. Med halv spread er
bekreftelse +0,090 [+0,024, +0,158], ekstra sikkert +0,079 [+0,010, +0,147] og fire
timer +0,074 [+0,014, +0,136]. Median spread i prisene var 0,63 dollar i 2025 og 0,79 i
2026. Halv spread er et regnestykke, ikke et tilbud som er sjekket.

De to beste på én time er valgt etter at tolv regler ble sett. Uten de ti beste
handlene er de +0,013 og −0,001 R.

## Kritisk kontroll

- Egen kode med enkle løkker ga samme antall serier, avgjorte og treff for første
  og ekstra sikkert varsel på begge horisonter.
- Regnes alle innganger med, også de uten nådd grense, gir første varsel på én
  time +0,030 grenser før spread og −0,105 etter. På fire timer er det +0,058 og −0,006.
- Finansiering trekker omtrent 0,01 R på én time og 0,02 R på fire.

## Bruk

`python -m gx1.audit.entry_timing_study_v1 --forecasts <SELECTIVE_DIRECTION_V2> --out <mappe>`
gjennom `gx1_capped_run.sh --class audit --mem 4G`.
