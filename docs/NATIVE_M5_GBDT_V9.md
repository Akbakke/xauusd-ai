# Er sikre varsler bedre når renten er enig? v9

28. desember 2026. Fortsetter [v8](NATIVE_M5_GBDT_V8.md). Bare retning, ingen handler.

**Status:** låst, ikke kjørt.

## Hvilke priser er nye?

Brukeren ba 28.12. om å teste enigheten på nye priser.

- **Priser fra 1. juli 2026 brukes ikke.** Brukeren har forseglet dem. Modellen er dessuten alt prøvd der (v7), med bare 1 321 sikre varsler. Med samme andel
  som før gir det rundt 60 tilfeller av enighet, altså for få til å vise noe.
- **2012–2015 brukes.** MOVE er valgt på 2016–juni 2026 og har aldri vært prøvd før 2016. Renteregelen er funnet på de samme årene, og
  renten per fem minutter før oktober 2015 har aldri vært lest. Gullprisene fra 2012–2015 har vært med som læring i senere år, men ikke som prøve for noen av de to.
- Dette er altså eldre priser ingen av delene er valgt på. Det sier om sammenhengen er ekte, ikke om den lever i dag.

Tiårsnoten hentes én gang, 1. november 2011 til 30. september 2015, bare lesing, fra OANDAs øvingsserver: `configs/research/NOTES_M5_20261228_002.json`.

## Plan

- **Modellen:** MOVE på én time fra v3, uendret og uten rentefelt. Læres opp på nytt annenhver måned på alt siden 2010. Den har kortere historie her
  enn i 2018, og kan derfor være svakere.
- **Renteregelen:** `LEAD` fra spor 2, uendret. 15-minuttersregelen gjelder, og 30-minuttersregelen når den første er taus.
- Én kjøring. Kode: `gx1/setups/rate_agreement.py`. På 2018–juni 2026 gir den samme tall som v8 og spor 2.

## Krav

**Enighet**, begge trær samlet, de 10 % sikreste, alle varsler, etter hvor prisen sto en time senere, 95 % intervall, uker som blokker:

- **HELPS:** varslene der renten er enig, er over flaks og bedre enn de andre sikre varslene. Begge intervaller over null.
- **NO_HELP:** de er ikke bedre enn de andre.
- **UNCLEAR:** alt imellom, eller færre enn 200 slike varsler.

**Renteregelen alene**, som i spor 2 (1,0 H1-ATR, to timer), for 15 og 30 minutter:

- **REPEATS:** over flaks, 97,5 % intervall over null. **GONE:** ikke over flaks. **UNCLEAR:** alt imellom.

**Hva testen kan vise.** Regnet på 2018–juni 2026 på forhånd: er enighet verdt 2,7 poeng, som der, blir svaret HELPS omtrent én av tre ganger, NO_HELP
én av fjorten, og ellers UNCLEAR. Et uklart svar er derfor det mest sannsynlige, også om sammenhengen er ekte. Renteregelen alene har flere hendelser og
gir et klarere svar.
