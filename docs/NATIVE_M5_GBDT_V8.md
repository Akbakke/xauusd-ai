# Tiårsrenten inn i retningsmodellen, v8

28. desember 2026. Fortsetter [v7](NATIVE_M5_GBDT_V7.md) og [spor 2](NATIVE_M5_SWING_AND_MACRO_V1.md). Bare retning, ingen handler. Priser
til og med juni 2026.

**Status:** kjørt én gang 28.12. på brukte år og talt på nytt med egen kode. **RATES_DO_NOT_HELP.** Renten gjør ikke modellen bedre.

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

## Resultat

De 10 % sikreste, alle varsler, etter hvor prisen sto en time senere. Forskjellen er i poeng over flaks.

| Trær | År | Riktig % med rente | Uten (v3) | Over flaks med rente | Uten | Forskjell [95 %] |
|---|---|---:|---:|---:|---:|---|
| Begge | Alle år | 54,9 | 55,0 | +4,7 | +4,8 | −0,2 [−0,8, +0,5] |
| Begge | 2018–2021 | 56,0 | 55,6 | +5,9 | +5,5 | +0,4 [−0,3, +1,2] |
| Begge | 2022–2026H1 | 53,6 | 54,2 | +3,2 | +3,9 | −0,7 [−1,7, +0,3] |
| LightGBM | Alle år | 55,2 | 55,1 | +5,0 | +4,9 | +0,1 [−0,5, +0,7] |
| LightGBM | 2018–2021 | 55,9 | 55,6 | +5,7 | +5,5 | +0,2 [−0,5, +1,0] |
| LightGBM | 2022–2026H1 | 54,4 | 54,4 | +4,0 | +4,0 | −0,0 [−1,0, +0,9] |
| CatBoost | Alle år | 55,0 | 55,0 | +4,7 | +4,8 | −0,1 [−0,8, +0,6] |
| CatBoost | 2018–2021 | 56,2 | 55,7 | +6,1 | +5,6 | +0,4 [−0,5, +1,4] |
| CatBoost | 2022–2026H1 | 53,6 | 54,0 | +3,1 | +3,8 | −0,6 [−1,6, +0,3] |

- **Krav 1 og 2 er ikke oppfylt.** Modellen er like god med og uten rente. Krav 3 er oppfylt. Krav 4 ble derfor ikke kjørt.
- Over alle barer er AUC 0,5175 med rente og 0,5170 uten.
- Modellen bruker renten: bevegelsen over fire timer er det sjette viktigste av 70 felt. De andre åtte ligger på plass 34 eller lavere.

### Hvorfor

Sett etterpå. Det forklarer, men avgjør ingenting.

- **Renteregelen slår til i bare 8 % av barene**, og på én time er den alene 1,3 poeng over flaks (95 % 0,7 til 1,9).
- På de samme barene er modellen 1,7 poeng over flaks med rente og 1,1 uten. Fordelen er der, men så liten og sjelden at den forsvinner i de
  sikreste varslene.
- Når de sikreste varslene fra v3 og renteregelen peker samme vei, er 57,6 % av 2 260 varsler riktige. Når de er uenige, er 53,2 % av 1 198 riktige.
  Dette er plukket ut i ettertid på brukte år og må prøves på nye priser før det betyr noe.

Egen kode fant samme antall varsler og samme treff i alle ni rader. Forskjellen ble −0,1 poeng (−0,8 til +0,5) for begge trær samlet, med en litt
annen utregning av flaks.
