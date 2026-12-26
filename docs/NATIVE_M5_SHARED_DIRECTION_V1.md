# Transformer, TS2Vec og felles nett for retning, v1

26. desember 2026. Alle nett er trent direkte på første side av ±0,75 H1-ATR
innen tolv M5-stolper, med historikk fra 2010 og årlig prognose 2015–2026H1.
2015 setter bare grenser. 2025–2026H1 er gjenbrukt DEV. Ingen TEST.

**Konklusjon.** Ingen nett slo den selektive tremodellen. Behold trærne. Flere
nett på de samme prisene bør ikke prioriteres. Neste hypotese er ny
informasjon, og den krever brukerens beslutning.

| Modell | 10 % sikreste | Mot trærne | 2 % sikreste | AUC |
|---|---|---|---|---|
| Trærne | 60,2 | | 66,9 | 0,5413 |
| Transformer, ny hvert år | 58,2 | −2,03 [−3,68, −0,32] | 62,7 | 0,5316 |
| TS2Vec | 55,2 | −5,00 [−6,78, −3,00] | 57,2 | 0,5272 |
| TS2Vec-nettet uten trening | 56,6 | −3,60 [−5,61, −1,74] | 58,1 | 0,5252 |
| Felles nett (hovedkandidat) | 57,4 | −2,79 [−4,80, −0,83] | 59,6 | 0,5308 |
| Felles nett uten steg 1 | 58,9 | −1,30 [−3,18, +0,46] | 63,0 | 0,5353 |
| Felles nett, seks ganger større | 54,5 | −5,72 [−7,75, −3,73] | 57,4 | 0,5236 |
| STACK, trær og alle nett | 59,5 | −0,75 [−2,18, +0,73] | 61,7 | 0,5394 |
| Trær og felles nett likt vektet | 60,5 | +0,31 [−1,20, +1,78] | 64,9 | 0,5405 |

Begge forhåndssatte krav feilet: STACK mot trærne, og felles nett mot trærne
og Transformer. Felles nett er svakest mot trærne i 2025–2026H1, 55,5 mot 61,7.

## Hva forsøkene viste

- **Nettene pugger.** Ny Transformer hvert år hadde best AUC etter 3 runder,
  0,5319, og 0,5178 etter 12. 465 000 rader tilsvarer omtrent 56 000
  uavhengige, fordi nabostolper deler utfall.
- **Større nett ble dårligere.** 0,84 millioner parametere mot omtrent seks
  ganger flere. Treningstapet falt til 0,51, mens AUC falt på nye år.
- **Å lære prismønstre uten fasit hjalp ikke.** Det gjelder både TS2Vec og
  utfylling av skjulte prisbiter.
- **Videreføring fra år til år** ga et like godt eller bedre nett enn trærne i
  2016 og 2017, men ikke senere. Det passer med at pugging hoper seg opp.
  Årsaken er ikke testet for seg.

## Trening

Felles nett leser 64 steg på hver av fem tidsrammer og de 61 feltene i ett
nett. Det lærer 2010–2014 og fortsetter årlig på de to nyeste årene og like
mange eldre rader. Støttemål er treff innen timen og kursendring etter 12 og
48 stolper. Treningsmengden kom bare fra 2015. Vektene lagres hvert år, og
gjenopptak gir samme prognose. Én full gjennomgang tok under 5 minutter, mot
omtrent 45 minutter per startpunkt med nytt nett hvert år.

Kortet er strømbegrenset på 200 W. Minnet nådde 80 °C, som er vaktens grense.

## Kontroll

Hele utregningen er gjentatt med egen fasit, egne grenser og egen AUC fra de
lagrede prognosene. Tallene var like. To lagringsfeil i rapportkoden ble rettet
etter kjøring, uten endring i målereglene. Felles nett startes gjennom
`long_history_networks_v1 --kind shared`, samme modul som kjørevakten tillater.

Bevis under `GX1_RUNS`: `LONG_HISTORY_TRANSFORMER_*_20261226_001`,
`LONG_HISTORY_TS2VEC_2015_2026_20261226_001`,
`LONG_HISTORY_NETWORKS_REPORT_20261226_001`, `SHARED_DIRECTION_*_20261226_001`.
