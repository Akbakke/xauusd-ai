# Holder nivået, eller ryker det? v1

26. desember 2026. Brukerens ordre: «Test nivåene først». Regler og krav låst
før tallene ble lest. Gjenbrukte år 2010–2026H1, bare historiske beregninger.
Ingen TEST eller ordre, aktiv modell er uendret.

**Konklusjon.** Kjente nivåer ryker litt oftere enn de holder, men det er for
lite til å tjene på. Felt om nivået gjorde ikke retningen bedre. Et snitt av to
modeller nådde kravet på fire timer, men uten nivåfeltene ble det like godt.

## Nivåene

71 997 tester av gårsdagens og ukens topp og bunn, øktenes topp og bunn,
svingpunkter på H1 og H4 og runde tall. En test er første berøring på minst en
time, når prisen kommer fra minst 0,5 H1-ATR unna. Falske nivåer er de samme,
flyttet 1 ATR til siden.

Andel brudd når et utfall nås, 95 % intervall:

| Nivå | 1 time, ekte | 1 time, falske | 4 timer, ekte | 4 timer, falske |
|---|---|---|---|---|
| Alle | 51,7 [51,2, 52,3] | 50,8 [50,3, 51,3] | 51,5 [50,9, 52,1] | 50,7 [50,1, 51,2] |
| Dag | 52,8 [52,0, 53,5] | 50,9 [50,2, 51,6] | 52,0 [51,2, 52,9] | 50,3 [49,5, 51,1] |
| Uke | 52,7 [51,4, 53,9] | 51,2 [50,2, 52,3] | 52,7 [51,4, 54,0] | 50,5 [49,3, 51,8] |
| Økt | 51,9 [51,0, 52,8] | 50,1 [49,2, 51,0] | 51,9 [50,9, 53,0] | 49,9 [48,9, 51,0] |
| Rundt tall | 55,1 [53,8, 56,4] | 51,8 [50,6, 53,0] | 54,1 [52,9, 55,5] | 52,0 [50,4, 53,5] |

Kjente nivåer ryker altså litt oftere enn de holder. Utslaget er 1–3 poeng.

## Egen modell for nivåtester

LEVELS lærer bare av testene, med 61 felt og 24 felt om nivået, alt sett i
prisens retning. PLAIN er samme modell uten nivåfeltene. TODAY er dagens
modell. MIX er snittet av TODAY og LEVELS. Treff, 10 % sikreste, 2016–2026H1:

| Tid | TODAY | LEVELS | PLAIN | MIX | MIX mot TODAY, 99,2 % |
|---|---|---|---|---|---|
| 1 time | 61,1 | 60,0 | 59,7 | 61,8 | +0,7 [−2,0, +3,8] |
| 4 timer | 59,0 | 61,5 | 60,3 | 62,9 | +3,7 [+0,3, +7,3] |

MIX på fire timer nådde det låste kravet. Etterkontrollen viser likevel at
nivåfeltene ikke er årsaken:

- Snittet av TODAY og PLAIN ga også 62,9. MIX mot det snittet er
  −0,2 [−1,8, +1,3], og −0,2, +0,1 og +1,3 med tre andre startpunkter.
- Forspranget på TODAY var +3,2 til +4,7 med de andre startpunktene, men bare
  0,0 til +1,6 i 2025–2026H1. Blant de 20 % sikreste var det +1,3 [−0,4, +3,0].
- Egen omregning av utfall, grenser og treff ga de samme tallene.

Verdi etter spread for LEVELS, 10 % sikreste, følgende stopp: −0,006 R på én
time [−0,064, +0,057] og +0,028 R på fire timer [−0,047, +0,111]. Kravet ble
ikke nådd. MIX ga +0,012 og +0,033 R, omtrent som TODAY med +0,017 og +0,017 R.

## Opp og ned som speilbilder

Modellen for nivåtester så opp og ned som speilbilder. Derfor ble det prøvd på
alle M5-stolper: hver treningsrad gis to ganger, også snudd med motsatt svar.
Kravet gjaldt de 10 % sikreste, 98,75 % intervall. Treff utover flaks mot TODAY:

| Tid | Utvalg | TODAY treff | Speilet treff | Speilet mot TODAY | Snitt mot TODAY |
|---|---|---|---|---|---|
| 1 time | alle | 52,9 | 53,2 | +0,4 [−0,1, +0,8] | +0,4 [+0,2, +0,7] |
| 1 time | 10 % sikreste | 60,8 | 60,7 | +0,1 [−1,6, +1,9] | +0,9 [−0,2, +1,9] |
| 4 timer | alle | 53,1 | 54,1 | +1,0 [+0,1, +2,0] | +0,7 [+0,2, +1,3] |
| 4 timer | 10 % sikreste | 61,1 | 61,9 | +1,2 [−2,5, +5,0] | +1,2 [−0,8, +3,4] |

Kravet ble ikke nådd. Løftet på alle varsler over fire timer var positivt i
alle tre perioder, men var ikke det som skulle avgjøre. I 2025–2026H1 var de
sikreste litt dårligere. Speilet trening er en kandidat til neste modell, ikke
et bevis.

## Neste hypotese

Tremodeller, nettverk, 1 177 felt og nivåer stopper alle rundt 60–62 % blant de
10 % sikreste. Mer av den samme prisen ser ikke ut til å flytte det. Neste er
informasjon som ikke ligger i prisen, først tidspunkter for nyheter og
rentemøter. Det krever brukerens ja, siden kilden er ekstern.

Finansiering, glidning og nyheter er ikke med. Bevis under `GX1_RUNS`:
`LEVEL_TEST_STUDY_20261226_001` og `MIRRORED_DIRECTION_STUDY_20261226_001`. Kode:
`gx1/features/level_tests_v1.py` og tilsvarende moduler i `gx1/audit`.
