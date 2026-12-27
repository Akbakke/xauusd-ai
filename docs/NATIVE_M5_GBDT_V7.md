# Én test på priser modellen aldri har sett, v7

27. desember 2026. Fortsetter [v6](NATIVE_M5_GBDT_V6.md). Bare retning, ingen handler.

**Status:** planen er låst før noen av prisene er lest. Ikke kjørt.

Brukeren sa ja 27. desember 2026 til å hente M5-gullpriser for september–desember fra OANDA, bare lesing, og til å bruke
de forseglede prisene fra 1. juli til 24. desember 2026 til én test av modellen på én time.

## Plan

- Modellen er MOVE på én time fra v3, uendret. Som i alle år før læres den opp på nytt annenhver måned, på alt siden 2010
  fram til et mellomrom før testmånedene: juli, september og november.
- Juli og august kommer fra den forseglede serien, resten hentes én gang.
- Bedømmes på snittet av de to trærne, de 10 % sikreste, alle varsler, etter hvor prisen står en time senere.

## Krav

- **SUPPORTED:** hele 95 % intervallet for treff over flaks, med uker som blokker, er over null, og prisen går i snitt
  varslets vei.
- **FAILED:** treff over flaks er null eller mindre. Da legges modellen bort.
- **UNCLEAR:** alt imellom. Da forblir den en kandidat uten bevis.
- Modellen justeres ikke på disse prisene uansett utfall. Det blir ingen ny kjøring.

Perioden er 25 uker, og feilmarginen er rundt ±4,5 poeng. Har modellen en ekte fordel på 4 poeng, blir den SUPPORTED
omtrent fire av ti ganger og FAILED omtrent én av tjue. Kan den ingenting, blir den FAILED annenhver gang og SUPPORTED
omtrent én av førti.

Kode: `gx1/audit/gbdt_sealed_test_v1.py`. Generalprøven på januar–juni 2026 skal gi samme varsler som v3.
