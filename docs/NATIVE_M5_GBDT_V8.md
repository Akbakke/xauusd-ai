# Tiårsrenten inn i retningsmodellen, v8

28. desember 2026. Fortsetter [v7](NATIVE_M5_GBDT_V7.md) og [spor 2](NATIVE_M5_SWING_AND_MACRO_V1.md). Bare retning, ingen handler. Priser
til og med juni 2026.

**Status:** låst, ikke kjørt.

## Hvorfor

Brukeren ba 28.12. om å bygge US10Y inn i retningsmodellen. Spor 2 viste at gull følger etter når renten går først, 2,2 poeng
over flaks innen to timer. v6 prøvde renten som timepris sammen med fire andre markeder, og det hjalp ikke. Nå er prisene per fem minutter,
og feltene sier rett ut hva gull har igjen å gjøre.

## Plan

- Modellen er **MOVE på én time fra v3**, uendret, med ni felt i tillegg til de 61. Uten de ni gir koden nøyaktig samme varsler som v3, prøvd på
  tre av 51 runder. v3 er derfor sammenligningen.
- Feltene: rentens bevegelse siste 15, 30 og 60 minutter og fire timer mot sin vanlige bevegelse, hvor mye gull har igjen etter 15, 30 og 60
  minutter i H1-ATR, hvor tett de to følger hverandre, og alderen på renteprisen. En pris brukes først når baren er lukket.
- Renten starter i oktober 2015. Eldre rader har tomme felt og læres av som før. Prøven starter i januar 2018, når modellen har to år med rente.
- Læres opp på nytt annenhver måned på alt siden 2010. Én kjøring. Kode: `gx1/setups/rate_model.py`.

## Krav, begge trær samlet, de 10 % sikreste, alle varsler

**RATES_HELP** når alle er sanne:

1. Flere poeng over flaks enn v3 i alle år samlet, 95 % intervall over null, med uker som blokker.
2. Ikke færre poeng i verken 2018–2021 eller 2022–juni 2026.
3. Over flaks i begge periodene, 95 % intervall over null.
4. Bedre enn samme modell med 28 dager gammel rente. Den kjøres bare hvis 1–3 er sanne.

Ved siden av, uten å avgjøre noe: hvert tre for seg, hvert år, alle barer, og hvor ofte modellen heller riktig akkurat når renteregelen slår til.

**Årene er brukt.** Renteregelen ble funnet på de samme årene, og v3 er valgt på dem og strøk på nye priser i juli–desember 2026. Bestått her er derfor
et spor som må prøves på nye priser, ikke et bevis. Prisene fra 1. juli 2026 leses ikke.
