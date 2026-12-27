# Dyp TS2Vec på chartbarer, v1

27. desember 2026. Brukeren: TS2Vec har ikke fått mange epoker eller dyp læring. Det stemmer.
Forrige gang fikk nettet 20 minutter på rullende barer og ble aldri lært opp på retning.

**Status:** stanset 27.12. etter første av to startpunkter. Brukeren gikk over til trær. Ikke bestått, ikke ferdig dømt.

- **Inngang:** OHLC fra M5, gruppert til 64 chartbarer av M5, M15, H1, H4 og D1, pluss de 61 tallene.
- **Steg 1, uten fasit:** 30 epoker på 2015–2023. To utsnitt av samme vindu med ulike barer skjult
  skal beskrives likt, og ulikt andre vinduer. Omtrent 370 000 steg, mot 22 500 forrige gang.
- **Steg 2, med fasit:** en transformer setter de fem tidsrammene sammen, og hele nettet lærer
  retning over én og fire timer, også TS2Vec. Høyst 15 epoker, stopp etter tre uten bedring.
- **Kontroll:** TS_PLAIN er samme nett uten steg 1. To startpunkter av hver.
- **Dommer:** 2024–2025, samme rader som [vinduene](NATIVE_M5_TEN_YEAR_TRANSFORMER_V1.md). 2026 leses ikke.
- **Bestått:** lavere tap enn transformeren med 64 chartbarer, trærne og TS_PLAIN, alle med 95 %
  intervall over uker under null. Slår den bare TS_PLAIN, hjelper forhåndstreningen, men ikke nok.

2024–2025 er brukt før og stopper treningen. Bestått krever en ny prøve på senere priser.

## Stanset

Første startpunkt, 2024–2025: TS_DEEP 0,69067, TS_PLAIN 0,69069, transformeren uten TS2Vec 0,69033.
Forhåndstreningen ga ingen gevinst, og nettet pugget raskere: beste epoke var 2, og tapet på nye priser steg så til
over 0,8. Koderen for startpunkt 2 ligger lagret i `ENCODER_TS_DEEP_2_20261227_003` og kan fortsette.
GC i nettet og Hydra sammen med TS2Vec er bygget utenfor prosjektet, men ikke trent.
