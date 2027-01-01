# Skyver valutafiksene prisen én vei, og snur den etterpå? FX_FIXES_V1

Bestilt 1. januar 2027 som en sidestudie ved siden av gull. **Planen låses og legges på GitHub før noe retningstall er lest.** Resultatet føres inn nederst, og planen endres ikke etterpå.

## Bestillingen

Gir to kjente fikser en retning som er statistisk sikker og gjentar seg: Tokyo-fiksen kl. 09:55 i USDJPY på gotobi-dager, og London-fiksen kl. 16:00 i EURUSD og GBPUSD ved månedsslutt?
**Ingen handel, stopp, mål, størrelse eller penger.** Bare hvor ofte og hvor langt. Hovedvekten ligger på **2022–2024 og 2025–30. juni 2026**. Oktober 2015–2021 er historisk referanse. Ingen priser fra 1. juli 2026 eller senere leses.

## Priser og klokke

- **USDJPY og GBPUSD:** M5 fra OANDA, oktober 2015–juni 2026, i `OANDA_OUTSIDE_M5_2015_2026H1`.
- **EURUSD:** M5 fra OANDA ligger ikke i `GX1_DATA`, slik bestillingen sa. Den ligger i `/home/andre2/GX1_EURUSD_DATA` (`EURUSD_M5_NATIVE_20030102_20260701_WEEKCLOSED_V1`). Den brukes fra 1. oktober 2015. Ingenting er hentet på nytt.
- **Prisen kl. X** er midtprisen (mellom bid og ask) ved åpningen av M5-stolpen som begynner nøyaktig kl. X. Finnes ikke stolpen, faller dagen ut av de målingene som trenger den.
- **Klokken** er alltid lokal: `Asia/Tokyo` og `Europe/London`, regnet om for hver enkelt dag. Datoen er den lokale datoen, og bare mandag–fredag er med.
- **H1-ATR** er prosjektets vanlige: Wilder over 14 timer, av den siste H1-stolpen som var lukket. Én verdi per dag: den som var kjent kl. 08:30 i Tokyo, eller en halv time før den hele timen i London (15:30 for fiksen).
- **Pip** er 0,01 i USDJPY og 0,0001 i de to andre.

**To rettelser til bestillingen.** 08:30–09:55 i Tokyo er 18:30–19:55 i New York bare om vinteren. Om sommeren er det 19:30–20:55. Tokyo-klokken brukes. I ukene der bare USA eller bare Storbritannia har stilt klokken, er 16:00 i London 12:00 i New York.

## Del 1: Tokyo-fiksen og gotobi

**Gotobi-dager, slik de er bestilt (`ORDERED`):** den 5., 10., 15., 20., 25. og den siste dagen i måneden. Faller dagen på lørdag eller søndag, flyttes den til fredagen før. Alle andre hverdager er kontrollgruppen (`ORDINARY`). Den 30. i måneder med 31 dager er altså en vanlig dag.

**Med bankkalenderen i Tokyo (`BANK`), vist ved siden av:** På japanske helligdager og 31. desember–3. januar er bankene stengt, og da settes det ingen fiks. Her er de dagene tatt ut av begge gruppene, og en gotobi-dato på en slik dag flyttes til nærmeste åpne bankdag før.
Listen er lik den fra det japanske regjeringskontoret.

| Navn | Fra | Til | Ventet vei |
|---|---|---|---|
| `RISE_0830_0955` | 08:30 | 09:55 | opp |
| `RISE_0900_0955` | 09:00 | 09:55 | opp |
| `FALL_0955_1030`, `FALL_0955_1100` | 09:55 | 10:30, 11:00 | ned |
| `…_AFTER_RISE` | som over | | ned, bare dager der prisen steg fra 08:30 til 09:55 |
| `…_AFTER_RISE_FROM_0900` | som over | | ned, bare dager der prisen steg fra 09:00 til 09:55 |
| `FALL_1000_…_AFTER_RISE` | 10:00 | 10:30, 11:00 | ned, bare dager der prisen steg fra 08:30 til 09:55. Her er det ingen felles pris i de to bevegelsene |

## Del 2: London-fiksen

**Månedsslutt (`MONTH_END`)** er den siste bankdagen i måneden i England. **Vanlige dager (`ORDINARY`)** er de andre bankdagene. Engelske helligdager er ikke med.

- **Siste halvtime og dagen før den:** går prisen samme vei fra 15:30 til 16:00 som den har gått tidligere på dagen? Dagen er 08:00–15:30 (`WITH_DAY_FROM_0800`). Ved siden av vises bevegelsen siden fiksen bankdagen før
  (`WITH_MOVE_SINCE_LAST_FIX`). Vises som andel samme vei, snittbevegelse den veien dagen gikk, og rangkorrelasjon (Spearman) mellom de to bevegelsene i H1-ATR.
- **Rekylen:** bevegelsen etter 16:00, regnet **mot** veien prisen gikk fra 15:30 til 16:00. Pluss betyr at den snudde.

| Navn | Fra | Til | Dager |
|---|---|---|---|
| `TURN_1600_1615_BIG`, `TURN_1600_1630_BIG` | 16:00 | 16:15, 16:30 | prisen gikk minst 0,3 H1-ATR fra 15:30 til 16:00 |
| `TURN_1600_…_ANY` | 16:00 | 16:15, 16:30 | alle dager der prisen gikk noe |
| `TURN_1605_…_BIG` | 16:05 | 16:15, 16:30 | som den første. Fiksen regnes av priser fra 15:57:30 til 16:02:30, så her er den over |

**Er det fiksen, eller bare klokken?** Den samme målingen gjøres på vanlige dager rundt 10, 11, 12, 13, 14, 15, 17, 18 og 19 i London (`OTHER_HOURS`), der det ikke er noen slik fiks. Snur prisen like ofte der, er det ikke fiksen som gjør det.

## Nyheter

Dager med et slipp i `events.csv` (rettet som i `gx1.data.outside.events`) tas ut når slippet er i vinduet: 08:30–11:00 i Tokyo, 15:00–16:30 i London, og fra en time før til en halv time etter de andre hele timene.

**Filteret fjerner ingen dager i noen av de to fiksene.** Filen har bare NFP, CPI, PPI, detaljhandel, BNP og Fed, og de kommer 12:30–13:30 og 18:00–19:15 i London. Den har ikke ISM, forbrukertillit, boligtall eller JOLTS, som ofte kommer 15:00 i London, og ingen japanske
tall. Den har heller ikke hastekuttet 3. mars 2020 kl. 15:00 i London. De dagene er altså med.

## Det som måles

For hver gruppe og periode: antall dager, andel dager den ventede veien med 95 % intervall (Wilson), snitt og median i pips og i prosent av H1-ATR. Dager der prisen er nøyaktig lik før og etter, teller med i snittet, men ikke i andelen. Intervallene for
snittene kommer av 2000 trekninger av hele uker. Forskjellen mellom to grupper trekker de samme ukene for begge.
Spreaden hos OANDA på de samme klokkeslettene vises, så rekylen kan settes ved siden av den. Det er en måling, ikke et regnskap.

## Når er det et funn?

**Elleve hovedspørsmål er bestemt på forhånd:**

1. Gotobi, USDJPY: `RISE_0830_0955`, `FALL_0955_1030` og `FALL_0955_1030_AFTER_RISE` (`ORDERED`), mot vanlige hverdager.
2. EURUSD og GBPUSD: `TURN_1600_1615_BIG` og `TURN_1600_1630_BIG`, ved månedsslutt mot vanlige dager, og på vanlige dager mot de andre timene.

| Svar | Krav |
|---|---|
| `SURE` | Andelen er over 50 % både i 2022–2024 og i 2025–juni 2026, med minst 30 dager i hver. For de to samlet er sjansen for at det er flaks under 0,05 delt på 11 (binomisk, tosidig), og intervallet for snittbevegelsen er over 0 |
| `TRACE` | Andelen er over 50 % i begge periodene, hele 95 %-intervallet er over 50 % samlet, og snittbevegelsen er over 0 |
| `NO` | Alt annet |
| `TOO_FEW` | Under 30 dager samlet fra 2022 |

**Er det fiksen som gjør det?** Bare når andelen også er sikkert høyere enn i kontrollgruppen: 95 %-intervallet for forskjellen fra 2022 er over 0 (`better_than_other`). Om det var likt før, i 2015–2021, vises ved siden av.
Alt annet enn de elleve vises, men dømmes ikke.

## Hvor stor må en fordel være for å bli funnet?

Regnet ut av antall dager, uten å se på retningen. Tallet er den sanne andelen, like stor i begge perioder.

| Spørsmål | Dager 2022–24 / 2025–26 | `TRACE` i 50 / 80 av 100 | `SURE` i 50 / 80 av 100 |
|---|---:|---:|---:|
| Gotobi, alle dager | 214 / 107 | 56 % / 58 % | 58 % / 61 % |
| Gotobi, bare der den steg (anslått til halvparten) | 110 / 55 | 58 % / 62 % | 62 % / 65 % |
| EURUSD månedsslutt, minst 0,3 ATR | 27 / 14 | 65 % / 72 % | kan ikke bli `SURE` |
| GBPUSD månedsslutt, minst 0,3 ATR | 31 / 17 | 64 % / 70 % | kan ikke bli `SURE` |
| EURUSD vanlige dager, minst 0,3 ATR | 487 / 222 | 54 % / 56 % | 56 % / 57 % |
| GBPUSD vanlige dager, minst 0,3 ATR | 453 / 233 | 54 % / 56 % | 56 % / 57 % |

**Månedsslutt er en svak prøve.** Det er bare 54 månedsslutter fra 2022, og 41–48 av dem har en stor nok bevegelse. Et nei der betyr bare at rekylen ikke kommer i to av tre ganger eller oftere.
Flaks gir `TRACE` på hvert spørsmål i 2–3 av 100 ganger. Med elleve spørsmål kommer minst ett falskt spor i rundt 20 av 100 slike studier. `SURE` er laget for å tåle det.

## Kontroller før låsingen

Gjort uten å lese retning.

| Spørsmål | Svar |
|---|---|
| Stemmer klokken? | Ja. Antall prisendringer i USDJPY topper seg i stolpene 09:50 og 09:55 i Tokyo, og i EURUSD og GBPUSD i 15:55 og 16:00 i London. Det gjelder sommer, vinter og ukene der bare USA har stilt klokken |
| Mangler det priser? | Bare jul og nyttår, og fire enkeltdager i Tokyo før kl. 10. Ingen dager mangler i fiksene ellers |
| Finner koden det som er der? | Ja. En innlagt stigning på gotobi-dager og en innlagt rekyl i London blir funnet, og bare der de er lagt inn. Det er 37 tester i `tests/test_fx_fixes_v1.py` |
| Leses noe etter 30. juni 2026? | Nei. Priser fra 1. juli 2026 kuttes der filene leses |

## Slik kjøres den

```
.venv/bin/python -m gx1.studies.fx_fixes_v1 --rehearse
.venv/bin/python -m gx1.studies.fx_fixes_v1 --out NY_MAPPE
```

`--rehearse` viser bare antall. Målingen med `--out` kjøres én gang og tar noen sekunder. Etterpå regnes alt på nytt fra råprisene av en annen, ut fra denne teksten og uten å se koden.

## Resultatet, 1. januar 2027

Kjørt én gang på seks sekunder, etter at planen var låst i `ae3f71de9`. Mappen er `FX_FIXES_V1_20270101_001`. Målingene som ikke står her, finnes i [FX_FIXES_V1_TABLES](FX_FIXES_V1_TABLES.md).

**Tokyo: Ja, USDJPY faller etter fiksen på gotobi-dager.** Fra 09:55 til 10:30 falt den i 62,6 % av dagene fra 2022 [57,1, 67,7], i snitt 4,5 pips. På vanlige dager var det 51,8 % og 0,7 pips. I 2015–2021 var det 63,2 %. Det er det klareste funnet her. Mest kommer de første fem minuttene.
**Stigningen før fiksen er derimot ikke noe eget for gotobi-dager etter 2022**: 53,4 % mot 55,6 % på vanlige dager.

**London: EURUSD snur litt oftere enn en mynt ville gjort, men nesten ikke langt.** På vanlige dager snur den i 57,1 % av tilfellene de første 15 minuttene, i snitt 0,7 pips. Spreaden er 1,5. **Ved månedsslutt** er GBPUSD et spor (75 % på 30 minutter, 48 dager), men det fantes ikke før 2022. For EURUSD ved månedsslutt er det ikke vist noe.

| Hovedspørsmål | 2022–2024 | 2025–juni 2026 | Samlet fra 2022 | Sjanse for flaks | Snitt, pips | Bedre enn kontrollen? | Svar |
|---|---:|---:|---:|---:|---:|---|---|
| USDJPY, gotobi: stiger 08:30–09:55 | 55,9 % av 214 | 48,6 % av 107 | 53,4 % [48,0, 58,8] | 0,2404 | +1,6 [−0,9, +3,8] | nei | `NO` |
| USDJPY, gotobi: faller 09:55–10:30 | 64,8 % av 214 | 58,1 % av 107 | 62,6 % [57,1, 67,7] | under 0,0001 | +4,5 [+2,7, +6,3] | ja | **`SURE`** |
| USDJPY, gotobi: faller 09:55–10:30 etter stigning | 63,6 % av 119 | 54,9 % av 52 | 60,9 % [53,4, 68,0] | 0,0055 | +4,0 [+1,7, +6,4] | ja | **`TRACE`** |
| EURUSD, månedsslutt: snur 16:00–16:15 | 51,9 % av 27 | 64,3 % av 14 | 56,1 % [41,0, 70,1] | 0,5327 | +1,0 [−1,1, +3,0] | nei | `NO` |
| EURUSD, månedsslutt: snur 16:00–16:30 | 51,9 % av 27 | 85,7 % av 14 | 63,4 % [48,1, 76,4] | 0,1173 | +1,6 [−1,1, +4,3] | nei | `NO` |
| EURUSD, vanlige dager: snur 16:00–16:15 | 56,8 % av 487 | 57,5 % av 222 | 57,1 % [53,4, 60,7] | 0,0002 | +0,7 [+0,2, +1,3] | ja | **`SURE`** |
| EURUSD, vanlige dager: snur 16:00–16:30 | 54,2 % av 487 | 57,3 % av 222 | 55,2 % [51,5, 58,8] | 0,0067 | +0,8 [0,0, +1,6] | ja | **`TRACE`** |
| GBPUSD, månedsslutt: snur 16:00–16:15 | 61,3 % av 31 | 76,5 % av 17 | 66,7 % [52,5, 78,3] | 0,0293 | +1,9 [−0,5, +4,2] | nei | **`TRACE`** |
| GBPUSD, månedsslutt: snur 16:00–16:30 | 74,2 % av 31 | 76,5 % av 17 | 75,0 % [61,2, 85,1] | 0,0007 | +4,7 [+2,1, +7,3] | ja | **`TRACE`** |
| GBPUSD, vanlige dager: snur 16:00–16:15 | 50,9 % av 453 | 55,9 % av 233 | 52,6 % [48,8, 56,3] | 0,1919 | +0,6 [−0,2, +1,3] | nei | `NO` |
| GBPUSD, vanlige dager: snur 16:00–16:30 | 51,2 % av 453 | 53,4 % av 233 | 52,0 % [48,2, 55,7] | 0,3198 | +0,8 [−0,2, +1,8] | nei | `NO` |

`SURE` krever en sjanse for flaks under 0,0045 (0,05 delt på 11), og minst 30 dager i hver periode.

## Del 1: Tokyo

### Før fiksen

**08:30–09:55: stiger den?**

| Dager | Periode | Antall | Stiger, % [95 %] | Snitt, pips [95 %] | Median, pips | Snitt, % av H1-ATR | Median, % av H1-ATR |
|---|---|---:|---:|---:|---:|---:|---:|
| Gotobi | okt. 2015–2021 | 444 | 59,8 [55,2, 64,3] | +2,9 [+1,5, +4,4] | +2,0 | +20 | +18 |
| Gotobi | 2022–2024 | 214 | 55,9 [49,2, 62,4] | +2,4 [−0,6, +5,2] | +3,1 | +12 | +20 |
| Gotobi | 2025–juni 2026 | 107 | 48,6 [39,3, 58,0] | 0,0 [−3,8, +3,6] | −0,4 | +8 | −3 |
| Gotobi | **2022–juni 2026** | 321 | 53,4 [48,0, 58,8] | +1,6 [−0,9, +3,8] | +1,8 | +11 | +9 |
| Vanlige | okt. 2015–2021 | 1171 | 51,5 [48,7, 54,4] | −0,3 [−1,1, +0,5] | +0,4 | −1 | +2 |
| Vanlige | 2022–2024 | 564 | 57,8 [53,7, 61,8] | +2,4 [+0,6, +4,2] | +2,5 | +14 | +13 |
| Vanlige | 2025–juni 2026 | 280 | 51,3 [45,4, 57,1] | −0,8 [−3,5, +1,6] | +0,7 | 0 | +4 |
| Vanlige | **2022–juni 2026** | 844 | 55,6 [52,3, 59,0] | +1,3 [−0,1, +2,8] | +2,1 | +10 | +11 |

**09:00–09:55: stiger den?**

| Dager | Periode | Antall | Stiger, % [95 %] | Snitt, pips [95 %] | Median, pips | Snitt, % av H1-ATR | Median, % av H1-ATR |
|---|---|---:|---:|---:|---:|---:|---:|
| Gotobi | okt. 2015–2021 | 445 | 57,8 [53,1, 62,3] | +2,4 [+1,1, +3,7] | +2,0 | +16 | +18 |
| Gotobi | 2022–2024 | 214 | 54,9 [48,2, 61,5] | +1,2 [−1,8, +4,2] | +3,5 | +6 | +16 |
| Gotobi | 2025–juni 2026 | 107 | 48,6 [39,3, 58,0] | −0,1 [−3,4, +3,1] | −0,6 | +9 | −3 |
| Gotobi | **2022–juni 2026** | 321 | 52,8 [47,3, 58,2] | +0,8 [−1,5, +2,9] | +1,8 | +7 | +11 |
| Vanlige | okt. 2015–2021 | 1172 | 51,8 [48,9, 54,7] | +0,1 [−0,6, +0,8] | +0,4 | +2 | +3 |
| Vanlige | 2022–2024 | 564 | 55,1 [50,9, 59,1] | +2,3 [+0,6, +4,1] | +2,0 | +13 | +11 |
| Vanlige | 2025–juni 2026 | 280 | 51,4 [45,6, 57,2] | −0,8 [−3,4, +1,6] | +1,3 | +1 | +5 |
| Vanlige | **2022–juni 2026** | 844 | 53,9 [50,5, 57,2] | +1,3 [−0,2, +2,6] | +1,7 | +9 | +9 |

I 2015–2021 steg USDJPY klart oftere før fiksen på gotobi-dager enn ellers (59,8 mot 51,5 %). Det er borte etter 2022. I 2022–2024 steg den før 09:55 på **alle** slags dager, mens yenen falt. I 2025–juni 2026 var det som en mynt.
Med bankkalenderen i Tokyo er gotobi-tallet fra 2022 litt høyere, 57,5 % [52,0, 62,8], men vanlige dager er det også (56,9 %).

### Etter fiksen

**09:55–10:30: faller den?**

| Dager | Periode | Antall | Faller, % [95 %] | Snitt, pips [95 %] | Median, pips | Snitt, % av H1-ATR | Median, % av H1-ATR |
|---|---|---:|---:|---:|---:|---:|---:|
| Gotobi | okt. 2015–2021 | 445 | 63,2 [58,6, 67,6] | +2,7 [+1,7, +3,6] | +2,1 | +19 | +17 |
| Gotobi | 2022–2024 | 214 | 64,8 [58,2, 70,9] | +5,2 [+3,1, +7,3] | +5,2 | +21 | +23 |
| Gotobi | 2025–juni 2026 | 107 | 58,1 [48,5, 67,1] | +3,3 [+0,4, +6,0] | +2,2 | +18 | +13 |
| Gotobi | **2022–juni 2026** | 321 | 62,6 [57,1, 67,7] | +4,5 [+2,7, +6,3] | +4,3 | +20 | +19 |
| Vanlige | okt. 2015–2021 | 1173 | 54,0 [51,2, 56,9] | +0,6 [+0,1, +1,2] | +0,6 | +6 | +5 |
| Vanlige | 2022–2024 | 564 | 52,0 [47,8, 56,1] | +0,9 [−0,3, +2,2] | +0,4 | +6 | +2 |
| Vanlige | 2025–juni 2026 | 280 | 51,4 [45,6, 57,3] | +0,3 [−1,4, +2,0] | +0,7 | +3 | +4 |
| Vanlige | **2022–juni 2026** | 844 | 51,8 [48,4, 55,2] | +0,7 [−0,3, +1,7] | +0,5 | +5 | +2 |

**09:55–11:00: faller den?**

| Dager | Periode | Antall | Faller, % [95 %] | Snitt, pips [95 %] | Median, pips | Snitt, % av H1-ATR | Median, % av H1-ATR |
|---|---|---:|---:|---:|---:|---:|---:|
| Gotobi | okt. 2015–2021 | 445 | 62,5 [57,9, 66,8] | +3,0 [+1,8, +4,3] | +2,2 | +22 | +17 |
| Gotobi | 2022–2024 | 214 | 62,9 [56,2, 69,1] | +5,2 [+2,4, +7,9] | +3,4 | +22 | +17 |
| Gotobi | 2025–juni 2026 | 107 | 52,3 [43,0, 61,6] | +2,8 [−0,5, +5,9] | +0,8 | +15 | +4 |
| Gotobi | **2022–juni 2026** | 321 | 59,4 [53,9, 64,6] | +4,4 [+2,1, +6,7] | +2,4 | +19 | +14 |
| Vanlige | okt. 2015–2021 | 1173 | 53,9 [51,1, 56,8] | +1,1 [+0,3, +2,1] | +0,9 | +8 | +7 |
| Vanlige | 2022–2024 | 564 | 54,1 [50,0, 58,2] | +1,1 [−0,6, +2,8] | +1,3 | +8 | +7 |
| Vanlige | 2025–juni 2026 | 280 | 51,4 [45,6, 57,2] | +0,2 [−2,2, +2,5] | +0,9 | +1 | +4 |
| Vanlige | **2022–juni 2026** | 844 | 53,2 [49,8, 56,6] | +0,8 [−0,6, +2,2] | +1,1 | +6 | +6 |

**09:55–10:30, bare dager den steg fra 08:30**

| Dager | Periode | Antall | Faller, % [95 %] | Snitt, pips [95 %] | Median, pips | Snitt, % av H1-ATR | Median, % av H1-ATR |
|---|---|---:|---:|---:|---:|---:|---:|
| Gotobi | okt. 2015–2021 | 265 | 62,7 [56,8, 68,4] | +2,2 [+1,0, +3,5] | +2,1 | +16 | +17 |
| Gotobi | 2022–2024 | 119 | 63,6 [54,6, 71,7] | +5,0 [+2,2, +7,9] | +4,2 | +20 | +19 |
| Gotobi | 2025–juni 2026 | 52 | 54,9 [41,4, 67,7] | +1,8 [−2,3, +6,4] | +1,8 | +16 | +12 |
| Gotobi | **2022–juni 2026** | 171 | 60,9 [53,4, 68,0] | +4,0 [+1,7, +6,4] | +4,0 | +19 | +19 |
| Vanlige | okt. 2015–2021 | 601 | 57,4 [53,4, 61,3] | +0,8 [0,0, +1,6] | +1,2 | +7 | +10 |
| Vanlige | 2022–2024 | 326 | 52,6 [47,2, 58,0] | +0,7 [−0,8, +2,2] | +1,1 | +5 | +5 |
| Vanlige | 2025–juni 2026 | 143 | 52,1 [43,9, 60,2] | −0,5 [−2,9, +2,1] | +0,6 | 0 | +4 |
| Vanlige | **2022–juni 2026** | 469 | 52,5 [47,9, 57,0] | +0,3 [−1,0, +1,7] | +1,0 | +3 | +5 |

**09:55–11:00, bare dager den steg fra 08:30**

| Dager | Periode | Antall | Faller, % [95 %] | Snitt, pips [95 %] | Median, pips | Snitt, % av H1-ATR | Median, % av H1-ATR |
|---|---|---:|---:|---:|---:|---:|---:|
| Gotobi | okt. 2015–2021 | 265 | 63,0 [57,1, 68,6] | +3,0 [+1,4, +4,8] | +2,2 | +22 | +17 |
| Gotobi | 2022–2024 | 119 | 63,0 [54,1, 71,2] | +5,7 [+1,7, +9,7] | +3,0 | +23 | +17 |
| Gotobi | 2025–juni 2026 | 52 | 55,8 [42,3, 68,4] | +3,0 [−1,5, +7,9] | +3,0 | +18 | +14 |
| Gotobi | **2022–juni 2026** | 171 | 60,8 [53,3, 67,8] | +4,9 [+1,9, +7,9] | +3,0 | +21 | +15 |
| Vanlige | okt. 2015–2021 | 601 | 56,9 [52,9, 60,8] | +1,4 [+0,2, +2,9] | +1,2 | +10 | +10 |
| Vanlige | 2022–2024 | 326 | 55,6 [50,1, 60,9] | +0,5 [−1,9, +2,7] | +2,0 | +7 | +10 |
| Vanlige | 2025–juni 2026 | 143 | 53,1 [45,0, 61,1] | +1,8 [−1,6, +5,3] | +1,3 | +8 | +7 |
| Vanlige | **2022–juni 2026** | 469 | 54,8 [50,3, 59,3] | +0,9 [−1,0, +2,7] | +1,4 | +8 | +9 |

### Gotobi mot vanlige dager, forskjell i prosentpoeng [95 %]

| | okt. 2015–2021 | 2022–2024 | 2025–juni 2026 | **2022–juni 2026** |
|---|---:|---:|---:|---:|
| Stiger 08:30–09:55 | +8,3 [+2,9, +13,6] | −1,9 [−9,9, +5,6] | −2,7 [−14,0, +7,5] | −2,2 [−8,6, +4,3] |
| Faller 09:55–10:30 | +9,2 [+4,0, +14,5] | +12,8 [+5,0, +20,4] | +6,7 [−3,6, +17,1] | +10,8 [+4,5, +16,9] |
| Faller 09:55–10:30 etter stigning | +5,4 [−2,2, +12,8] | +10,9 [+0,9, +20,2] | +2,8 [−11,8, +17,6] | +8,5 [+0,2, +16,2] |
| Faller 09:55–11:00 | +8,5 [+3,0, +14,0] | +8,8 [+1,4, +15,7] | +0,9 [−10,5, +11,9] | +6,2 [−0,1, +12,3] |

### Hva som skjer, og når

Dette er regnet ut etter kjøringen for å forstå funnet. Det var ikke med i planen og dømmes ikke.

| USDJPY, snitt i pips mot prisen 09:55 | 08:30 | 09:45 | 09:50 | 09:55 | 10:00 | 10:05 | 10:15 | 10:30 | 11:00 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gotobi, okt. 2015–2021 | −2,9 | −1,2 | −1,2 | 0 | −1,6 | −2,2 | −2,4 | −2,7 | −3,0 |
| Gotobi, 2022–2024 | −2,4 | −0,5 | −0,9 | 0 | −2,5 | −3,7 | −5,1 | −5,2 | −5,2 |
| Gotobi, 2025–juni 2026 | 0,0 | −0,6 | −0,5 | 0 | −3,5 | −3,5 | −4,1 | −3,3 | −2,8 |
| Vanlige, 2022–juni 2026 | −1,3 | −1,4 | −1,0 | 0 | −0,9 | −0,9 | −1,1 | −0,7 | −0,8 |

- **Det meste kommer i de første fem minuttene.** Fra 09:55 til 10:00 falt USDJPY i 68,3 / 64,3 / 70,1 % av gotobi-dagene, i snitt 2,9 pips fra 2022 [+2,2, +3,6]. Fra 10:00 til 10:30 er det 54,5 % og 1,7 pips [+0,1, +3,4] fra 2022, og i 2025–juni 2026 ingenting (48,6 %).
- **Den faller like ofte når den ikke har steget først.** Den falt i 60,9 % av dagene der den steg fra 08:30, og i 64,4 % av de andre. Det er altså ikke morgenens stigning som snur, men noe som skjer ved selve fiksen. Å vente på en stigning hjelper ikke.
- **Det er ikke spreaden som lurer oss.** Regnet bare på bid er fallet 4,5 pips fra 2022, og bare på ask 4,6. Spreaden er 1,7 pips kl. 09:55 og 10:30.
- **Det er ikke bare et blaff kl. 09:55.** Målt fra 09:50 til 10:30 er fallet 3,8 pips fra 2022 [+1,9, +5,7].
- **Datoene:** Fra 2022 falt den i 53–63 % den 5., 10., 15. og 20., i 73 % den 25. og i 76 % den siste dagen i måneden. Det er 51–54 dager av hver, så forskjellene mellom dem er ikke sikre.

## Del 2: London

### Siste halvtime og dagen før den

**EURUSD 15:30–16:00 mot dagen fra 08:00: går den samme vei?**

| Dager | Periode | Antall | Samme vei, % [95 %] | Snitt, pips [95 %] | Median, pips | Snitt, % av H1-ATR | Median, % av H1-ATR | Rangkorrelasjon [95 %] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Månedsslutt | okt. 2015–2021 | 75 | 54,7 [43,4, 65,4] | −1,5 [−6,7, +3,4] | +1,0 | −16 | +7 | +0,09 [−0,15, +0,31] |
| Månedsslutt | 2022–2024 | 36 | 30,6 [18,0, 46,9] | −6,9 [−12,4, −0,7] | −10,6 | −44 | −58 | −0,39 [−0,64, −0,06] |
| Månedsslutt | 2025–juni 2026 | 18 | 38,9 [20,3, 61,4] | −4,2 [−10,9, +3,0] | −5,8 | −25 | −34 | −0,05 [−0,51, +0,44] |
| Månedsslutt | **2022–juni 2026** | 54 | 33,3 [22,2, 46,6] | −6,0 [−10,4, −1,2] | −7,8 | −37 | −43 | −0,26 [−0,50, +0,02] |
| Vanlige | okt. 2015–2021 | 1506 | 44,9 [42,4, 47,4] | −0,7 [−1,2, −0,1] | −1,1 | −5 | −8 | −0,10 [−0,15, −0,05] |
| Vanlige | 2022–2024 | 718 | 50,3 [46,6, 53,9] | +0,6 [−0,2, +1,4] | +0,1 | +3 | +1 | +0,02 [−0,05, +0,10] |
| Vanlige | 2025–juni 2026 | 359 | 49,3 [44,2, 54,5] | 0,0 [−1,0, +1,1] | −0,3 | −1 | −2 | −0,04 [−0,15, +0,06] |
| Vanlige | **2022–juni 2026** | 1077 | 50,0 [47,0, 52,9] | +0,4 [−0,3, +1,0] | 0,0 | +2 | 0 | 0,00 [−0,06, +0,06] |

**GBPUSD 15:30–16:00 mot dagen fra 08:00: går den samme vei?**

| Dager | Periode | Antall | Samme vei, % [95 %] | Snitt, pips [95 %] | Median, pips | Snitt, % av H1-ATR | Median, % av H1-ATR | Rangkorrelasjon [95 %] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Månedsslutt | okt. 2015–2021 | 75 | 48,0 [37,1, 59,1] | −2,8 [−10,8, +4,4] | −3,3 | −14 | −8 | +0,02 [−0,21, +0,26] |
| Månedsslutt | 2022–2024 | 36 | 27,8 [15,8, 44,0] | −9,3 [−16,3, −1,9] | −8,1 | −45 | −41 | −0,37 [−0,63, −0,03] |
| Månedsslutt | 2025–juni 2026 | 18 | 33,3 [16,3, 56,3] | −8,0 [−20,2, +4,4] | −11,6 | −48 | −63 | +0,08 [−0,41, +0,54] |
| Månedsslutt | **2022–juni 2026** | 54 | 29,6 [19,1, 42,8] | −8,9 [−15,4, −2,6] | −8,6 | −46 | −45 | −0,26 [−0,50, +0,01] |
| Vanlige | okt. 2015–2021 | 1506 | 51,4 [48,8, 53,9] | +1,4 [+0,5, +2,3] | +0,4 | +6 | +2 | +0,07 [+0,02, +0,12] |
| Vanlige | 2022–2024 | 717 | 47,8 [44,2, 51,5] | +0,1 [−0,9, +1,2] | −0,7 | +1 | −4 | +0,01 [−0,06, +0,09] |
| Vanlige | 2025–juni 2026 | 358 | 51,0 [45,8, 56,1] | −0,2 [−1,7, +1,3] | +0,3 | −1 | +2 | −0,04 [−0,14, +0,07] |
| Vanlige | **2022–juni 2026** | 1075 | 48,9 [45,9, 51,9] | 0,0 [−0,8, +0,9] | −0,4 | 0 | −2 | 0,00 [−0,07, +0,06] |

- **Vanlige dager: ingen sammenheng etter 2022.** Andelen er 50,0 % i EURUSD og 48,9 % i GBPUSD, og rangkorrelasjonen er 0. I 2015–2021 gikk EURUSD litt oftere mot dagen.
- **Månedsslutt fra 2022: siste halvtime går oftest mot dagen.** EURUSD gikk samme vei i bare 33 % [22, 47] og GBPUSD i 30 % [19, 43], i snitt 6 og 9 pips imot. Det var ikke et av de elleve spørsmålene, det er 54 dager, og i 2015–2021 var det ikke slik (55 og 48 %).
  De to parene går samme vei i 78 % av tilfellene, for begge er dollaren, så dette er ett funn og ikke to. Det er noe å følge, ikke noe som er vist.

### Rekylen etter 16:00

**EURUSD 16:00–16:15, etter minst 0,3 H1-ATR: snur den?**

| Dager | Periode | Antall | Snur, % [95 %] | Snitt, pips [95 %] | Median, pips | Snitt, % av H1-ATR | Median, % av H1-ATR |
|---|---|---:|---:|---:|---:|---:|---:|
| Månedsslutt | okt. 2015–2021 | 57 | 56,1 [43,3, 68,2] | +2,1 [−0,2, +4,5] | +0,4 | +10 | +3 |
| Månedsslutt | 2022–2024 | 27 | 51,9 [34,0, 69,3] | 0,0 [−2,3, +2,3] | +0,5 | −1 | +2 |
| Månedsslutt | 2025–juni 2026 | 14 | 64,3 [38,8, 83,7] | +3,0 [−1,0, +6,7] | +6,0 | +24 | +47 |
| Månedsslutt | **2022–juni 2026** | 41 | 56,1 [41,0, 70,1] | +1,0 [−1,1, +3,0] | +1,0 | +8 | +7 |
| Vanlige | okt. 2015–2021 | 1004 | 55,6 [52,5, 58,6] | +0,7 [+0,3, +1,2] | +0,7 | +5 | +5 |
| Vanlige | 2022–2024 | 487 | 56,8 [52,4, 61,2] | +0,7 [0,0, +1,3] | +0,7 | +5 | +5 |
| Vanlige | 2025–juni 2026 | 222 | 57,5 [50,9, 63,9] | +0,8 [−0,2, +1,8] | +1,1 | +5 | +8 |
| Vanlige | **2022–juni 2026** | 709 | 57,1 [53,4, 60,7] | +0,7 [+0,2, +1,3] | +0,8 | +5 | +6 |
| Andre hele timer | okt. 2015–2021 | 6678 | 52,9 [51,7, 54,1] | 0,0 [−0,1, +0,2] | +0,3 | 0 | +2 |
| Andre hele timer | 2022–2024 | 3183 | 50,7 [48,9, 52,4] | 0,0 [−0,3, +0,2] | +0,1 | 0 | 0 |
| Andre hele timer | 2025–juni 2026 | 1551 | 51,3 [48,8, 53,8] | +0,2 [−0,1, +0,5] | +0,2 | +2 | +2 |
| Andre hele timer | **2022–juni 2026** | 4734 | 50,9 [49,4, 52,3] | 0,0 [−0,2, +0,2] | +0,1 | 0 | +1 |

**EURUSD 16:00–16:30, etter minst 0,3 H1-ATR: snur den?**

| Dager | Periode | Antall | Snur, % [95 %] | Snitt, pips [95 %] | Median, pips | Snitt, % av H1-ATR | Median, % av H1-ATR |
|---|---|---:|---:|---:|---:|---:|---:|
| Månedsslutt | okt. 2015–2021 | 57 | 55,4 [42,4, 67,6] | +1,5 [−1,6, +4,9] | +1,7 | +5 | +7 |
| Månedsslutt | 2022–2024 | 27 | 51,9 [34,0, 69,3] | +0,1 [−2,9, +3,4] | +0,5 | 0 | +3 |
| Månedsslutt | 2025–juni 2026 | 14 | 85,7 [60,1, 96,0] | +4,6 [+0,6, +8,8] | +3,5 | +36 | +26 |
| Månedsslutt | **2022–juni 2026** | 41 | 63,4 [48,1, 76,4] | +1,6 [−1,1, +4,3] | +1,2 | +12 | +6 |
| Vanlige | okt. 2015–2021 | 1004 | 54,8 [51,7, 57,9] | +0,8 [+0,2, +1,4] | +1,1 | +5 | +8 |
| Vanlige | 2022–2024 | 487 | 54,2 [49,8, 58,6] | +0,8 [−0,2, +1,7] | +1,0 | +5 | +6 |
| Vanlige | 2025–juni 2026 | 222 | 57,3 [50,7, 63,6] | +0,9 [−0,7, +2,4] | +1,9 | +5 | +12 |
| Vanlige | **2022–juni 2026** | 709 | 55,2 [51,5, 58,8] | +0,8 [0,0, +1,6] | +1,1 | +5 | +9 |
| Andre hele timer | okt. 2015–2021 | 6677 | 51,5 [50,3, 52,7] | 0,0 [−0,3, +0,2] | +0,2 | 0 | +2 |
| Andre hele timer | 2022–2024 | 3183 | 50,7 [49,0, 52,5] | +0,2 [−0,1, +0,4] | +0,1 | +1 | +1 |
| Andre hele timer | 2025–juni 2026 | 1551 | 48,6 [46,2, 51,1] | +0,1 [−0,4, +0,5] | −0,2 | +1 | −2 |
| Andre hele timer | **2022–juni 2026** | 4734 | 50,0 [48,6, 51,5] | +0,1 [−0,1, +0,4] | 0,0 | +1 | 0 |

**GBPUSD 16:00–16:15, etter minst 0,3 H1-ATR: snur den?**

| Dager | Periode | Antall | Snur, % [95 %] | Snitt, pips [95 %] | Median, pips | Snitt, % av H1-ATR | Median, % av H1-ATR |
|---|---|---:|---:|---:|---:|---:|---:|
| Månedsslutt | okt. 2015–2021 | 68 | 51,5 [39,8, 62,9] | +0,2 [−2,7, +3,1] | +0,4 | +1 | +2 |
| Månedsslutt | 2022–2024 | 31 | 61,3 [43,8, 76,3] | +0,8 [−2,0, +3,6] | +0,8 | +2 | +5 |
| Månedsslutt | 2025–juni 2026 | 17 | 76,5 [52,7, 90,4] | +3,9 [+0,5, +7,8] | +2,8 | +20 | +21 |
| Månedsslutt | **2022–juni 2026** | 48 | 66,7 [52,5, 78,3] | +1,9 [−0,5, +4,2] | +1,6 | +8 | +10 |
| Vanlige | okt. 2015–2021 | 1007 | 60,8 [57,8, 63,8] | +1,8 [+1,2, +2,4] | +2,1 | +8 | +10 |
| Vanlige | 2022–2024 | 453 | 50,9 [46,3, 55,5] | +0,7 [−0,2, +1,7] | +0,2 | +3 | +1 |
| Vanlige | 2025–juni 2026 | 233 | 55,9 [49,4, 62,2] | +0,3 [−0,9, +1,6] | +1,1 | +2 | +7 |
| Vanlige | **2022–juni 2026** | 686 | 52,6 [48,8, 56,3] | +0,6 [−0,2, +1,3] | +0,4 | +3 | +2 |
| Andre hele timer | okt. 2015–2021 | 6809 | 53,7 [52,5, 54,8] | +0,2 [0,0, +0,5] | +0,6 | +1 | +3 |
| Andre hele timer | 2022–2024 | 3275 | 51,3 [49,5, 53,0] | +0,1 [−0,3, +0,4] | +0,2 | 0 | +1 |
| Andre hele timer | 2025–juni 2026 | 1554 | 51,6 [49,1, 54,0] | +0,2 [−0,2, +0,5] | +0,2 | +1 | +1 |
| Andre hele timer | **2022–juni 2026** | 4829 | 51,4 [49,9, 52,8] | +0,1 [−0,1, +0,4] | +0,2 | 0 | +1 |

**GBPUSD 16:00–16:30, etter minst 0,3 H1-ATR: snur den?**

| Dager | Periode | Antall | Snur, % [95 %] | Snitt, pips [95 %] | Median, pips | Snitt, % av H1-ATR | Median, % av H1-ATR |
|---|---|---:|---:|---:|---:|---:|---:|
| Månedsslutt | okt. 2015–2021 | 68 | 53,7 [41,9, 65,1] | +1,2 [−2,7, +4,9] | +0,8 | +4 | +5 |
| Månedsslutt | 2022–2024 | 31 | 74,2 [56,8, 86,3] | +4,0 [+0,7, +7,2] | +3,7 | +15 | +23 |
| Månedsslutt | 2025–juni 2026 | 17 | 76,5 [52,7, 90,4] | +6,0 [+1,9, +10,3] | +4,4 | +34 | +26 |
| Månedsslutt | **2022–juni 2026** | 48 | 75,0 [61,2, 85,1] | +4,7 [+2,1, +7,3] | +4,0 | +22 | +25 |
| Vanlige | okt. 2015–2021 | 1007 | 58,4 [55,3, 61,4] | +1,7 [+1,0, +2,5] | +2,2 | +8 | +10 |
| Vanlige | 2022–2024 | 453 | 51,2 [46,6, 55,8] | +1,3 [+0,1, +2,7] | +0,2 | +5 | +1 |
| Vanlige | 2025–juni 2026 | 233 | 53,4 [47,0, 59,8] | −0,2 [−1,9, +1,5] | +0,7 | 0 | +5 |
| Vanlige | **2022–juni 2026** | 686 | 52,0 [48,2, 55,7] | +0,8 [−0,2, +1,8] | +0,3 | +3 | +2 |
| Andre hele timer | okt. 2015–2021 | 6809 | 52,9 [51,8, 54,1] | +0,1 [−0,2, +0,5] | +0,7 | +1 | +4 |
| Andre hele timer | 2022–2024 | 3275 | 50,4 [48,7, 52,1] | +0,2 [−0,2, +0,7] | +0,1 | 0 | 0 |
| Andre hele timer | 2025–juni 2026 | 1554 | 48,9 [46,4, 51,4] | −0,2 [−0,7, +0,3] | −0,2 | 0 | −1 |
| Andre hele timer | **2022–juni 2026** | 4829 | 49,9 [48,5, 51,3] | +0,1 [−0,3, +0,4] | 0,0 | 0 | 0 |

### Forskjell i prosentpoeng [95 %]

| | okt. 2015–2021 | 2022–2024 | 2025–juni 2026 | **2022–juni 2026** |
|---|---:|---:|---:|---:|
| EURUSD, månedsslutt mot vanlige dager, 16:00–16:15 | +0,6 [−14,0, +13,7] | −5,0 [−24,9, +15,0] | +6,8 [−20,4, +33,0] | −1,0 [−16,8, +14,6] |
| EURUSD, månedsslutt mot vanlige dager, 16:00–16:30 | +0,5 [−14,2, +14,3] | −2,4 [−22,4, +17,6] | +28,4 [+6,8, +45,9] | +8,2 [−6,5, +23,6] |
| EURUSD, vanlige dager mot andre timer, 16:00–16:15 | +2,7 [−0,6, +6,0] | +6,2 [+1,4, +11,1] | +6,2 [−1,1, +13,4] | +6,2 [+2,2, +10,3] |
| EURUSD, vanlige dager mot andre timer, 16:00–16:30 | +3,3 [−0,3, +7,0] | +3,5 [−1,6, +8,8] | +8,6 [+1,4, +15,4] | +5,1 [+1,1, +9,3] |
| GBPUSD, månedsslutt mot vanlige dager, 16:00–16:15 | −9,3 [−21,3, +2,7] | +10,4 [−7,4, +28,2] | +20,6 [−3,4, +40,9] | +14,1 [−0,8, +28,0] |
| GBPUSD, månedsslutt mot vanlige dager, 16:00–16:30 | −4,7 [−16,8, +7,5] | +23,0 [+5,4, +39,1] | +23,0 [−1,9, +44,8] | +23,0 [+8,9, +35,7] |
| GBPUSD, vanlige dager mot andre timer, 16:00–16:15 | +7,2 [+3,7, +10,4] | −0,4 [−5,4, +4,6] | +4,3 [−3,1, +11,2] | +1,2 [−3,1, +5,4] |
| GBPUSD, vanlige dager mot andre timer, 16:00–16:30 | +5,5 [+2,3, +8,7] | +0,8 [−4,6, +6,1] | +4,5 [−3,3, +12,2] | +2,0 [−2,6, +6,6] |

- **EURUSD på vanlige dager:** Rekylen er statistisk sikker og finnes ikke ved andre hele timer (50,9 %). Men den er 0,7 pips i snitt [+0,2, +1,3] og 0,8 i median. Det er halvparten av spreaden. Målt fra 16:05 er den nesten borte (52,5 %), så det meste skjer mens fiksen regnes ut.
- **GBPUSD på vanlige dager:** Tydelig i 2015–2021 (60,8 %, 1,8 pips), ikke vist etter 2022 (52,6 %, 0,6 pips).
- **GBPUSD ved månedsslutt, 30 minutter:** 74 % og 76 % i de to siste periodene, og 4,7 pips i snitt [+2,1, +7,3]. Det er mer enn spreaden. Men det er 48 dager, og i 2015–2021 var det 53,7 % av 68 dager, ikke bedre enn vanlige dager. Derfor bare et spor.
- **EURUSD ved månedsslutt:** 63 % av 41 dager. Det kan være flaks, og prøven er for liten til å si nei.

### Rekylen mot spreaden

| Fra 2022 | Snitt, pips [95 %] | Median | Spread hos OANDA på samme tid |
|---|---:|---:|---:|
| USDJPY, gotobi, 09:55–10:30 | +4,5 [+2,7, +6,3] | +4,3 | 1,7 |
| EURUSD, vanlige dager, 16:00–16:15 | +0,7 [+0,2, +1,3] | +0,8 | 1,5 |
| GBPUSD, vanlige dager, 16:00–16:15 | +0,6 [−0,2, +1,3] | +0,4 | 1,7 |
| EURUSD, månedsslutt, 16:00–16:30 | +1,6 [−1,1, +4,3] | +1,2 | 1,5 |
| GBPUSD, månedsslutt, 16:00–16:30 | +4,7 [+2,1, +7,3] | +4,0 | 1,7 |

Dette er en sammenligning av størrelser. Ingen handel er regnet på.

## Kontroll etter kjøringen

**Regnet på nytt av en annen.** En egen kontrollør regnet alt fra råprisene, ut fra planteksten alene og uten å se koden. Alle 304 rader finnes i begge, og svaret er det samme på alle elleve hovedspørsmål.
Av 3072 tall er 25 ulike, med høyst 1 dag, 0,1 prosentpoeng og 0,03 pips. Forskjellen i antall dager er 1. oktober 2015, der prisfilen for USDJPY begynner kl. 09:00 i Tokyo. Den dagen mangler altså i tillegg til dem planen nevner. Ingen av ulikhetene gjelder gotobi-dagene eller GBPUSD.
I første runde var 100 tall litt ulike, fordi jeg hadde beskrevet helgestengingen feil for kontrolløren. Prisfilen stenger til søndag kl. 17:00 i New York, ikke 18:00. Kontrolløren fant det selv også, og rettet det.

**Prisene og klokken.** Svarene rett fra OANDA er like M5-filen for EURUSD, pris for pris. Timesfilen viser samme pris kl. 16:00 i London på alle 2714 dager og kl. 10:00 i Tokyo på alle 2785. Handelen er tettest 09:50–09:55 i Tokyo og 15:55–16:00 i London, både sommer, vinter og i ukene der bare USA har sommertid. Siste pris som er lest, er fra 30. juni 2026.

**Forsøk på å velte funnene:**

- **Uten de fem største dagene fra 2022** er fallet på gotobi-dager 3,8 pips, EURUSD-rekylen 0,5 og GBPUSD ved månedsslutt 2,7.
- **Uten ett og ett år fra 2022** faller USDJPY i 60–64 % av gotobi-dagene. Ikke noe enkelt år bærer funnet.
- **Dagene ved siden av:** En eller to virkedager før eller etter en gotobi-dag faller den i 48–55 %. Utslaget følger altså datoen.

**År for år.** Andel den ventede veien, snitt i pips og antall dager i parentes:

| År | USDJPY faller 09:55–10:30, gotobi | Bare 09:55–10:00, gotobi (sett på etterpå) | 09:55–10:30, vanlige dager | EURUSD snur 16:00–16:15, vanlige dager | GBPUSD snur 16:00–16:30, månedsslutt |
|---|---:|---:|---:|---:|---:|
| 2015, okt.–des. | 65 % / +1,4 (17) | 65 % / +1,2 (17) | 53 % / +0,8 (47) | 53 % / +0,1 (45) | 50 % / −0,7 (3) |
| 2016 | 72 % / +5,4 (72) | 67 % / +3,1 (72) | 53 % / −0,1 (187) | 60 % / +1,7 (163) | 36 % / −4,6 (11) |
| 2017 | 62 % / +3,0 (71) | 76 % / +1,7 (71) | 56 % / +0,6 (187) | 63 % / +1,2 (147) | 67 % / +1,3 (12) |
| 2018 | 52 % / +0,8 (71) | 76 % / +1,8 (71) | 48 % / +0,2 (188) | 52 % / −0,3 (171) | 50 % / +2,5 (12) |
| 2019 | 61 % / +2,2 (71) | 65 % / +1,4 (71) | 54 % / +0,3 (187) | 52 % / +0,3 (157) | 100 % / +11,5 (8) |
| 2020 | 64 % / +3,1 (71) | 61 % / +1,0 (71) | 60 % / +2,3 (189) | 56 % / +1,3 (158) | 42 % / +1,0 (12) |
| 2021 | 68 % / +1,9 (72) | 66 % / +1,0 (72) | 54 % / +0,4 (188) | 52 % / +0,5 (163) | 40 % / −1,7 (10) |
| 2022 | 72 % / +7,0 (72) | 62 % / +2,4 (72) | 56 % / +2,8 (187) | 54 % / +0,3 (164) | 82 % / +8,2 (11) |
| 2023 | 60 % / +2,8 (71) | 63 % / +2,8 (71) | 51 % / +0,3 (188) | 57 % / +1,0 (164) | 80 % / +2,0 (10) |
| 2024 | 62 % / +5,7 (71) | 68 % / +2,4 (71) | 49 % / −0,3 (189) | 60 % / +0,7 (159) | 60 % / +1,4 (10) |
| 2025 | 60 % / +5,5 (71) | 72 % / +3,8 (71) | 48 % / +0,2 (188) | 53 % / −0,1 (149) | 73 % / +5,4 (11) |
| 2026, jan.–juni | 54 % / −1,1 (36) | 67 % / +2,8 (36) | 58 % / +0,4 (92) | 67 % / +2,7 (73) | 83 % / +7,1 (6) |

Målt til 10:30 var snittet et fall hvert år fra 2015 til 2025, men ikke i første halvår 2026: 54 % og −1,1 pips på 36 dager. **De første fem minuttene falt den likevel som før, 67 % og 2,8 pips.** Så steg den 3,9 pips fra 10:00 til 10:30.
Fem-minutters-fallet har vært der hvert eneste år, i 61–76 % av dagene. Det ble sett på etter kjøringen og er derfor en ledetråd, ikke en bestått prøve.

## Hva det betyr

- **Ett funn er verdt å ta videre: fallet i USDJPY rett etter 09:55 i Tokyo på gotobi-dager.** Det er sikkert fra 2022, det er sterkere enn på vanlige dager, og det var der også i 2015–2021. Det er også større enn spreaden.
- **Forbeholdene:** 2025–juni 2026 alene er 58,1 % av 107 dager [48,5, 67,1]. Det er samme vei, men for få dager til å være sikkert alene. I første halvår 2026 kom fallet de første fem minuttene, men var hentet inn igjen til 10:30 (54 %, −1,1 pips, 36 dager). Mest skjer på fem minutter: 2,9 pips i snitt og 2,0 i median, knapt mer enn spreaden på 1,7. Det er også sårbart for forsinkelse. Gotobi er godt kjent fra før, så årene er ikke urørte i den forstand. Neste prøve må være på priser
  ingen har sett på, med regelen låst først.
- **London-fiksen på vanlige dager er et ekte, men lite utslag.** Den er mindre enn spreaden og kan ikke brukes alene.
- **Månedsslutt kan ikke avgjøres** med 54 måneder. GBPUSD og «mot dagen» kan følges uendret, men det kommer bare tolv nye i året.
- Datoer, klokkeslett og grensen på 0,3 justeres ikke på de samme årene.

**Prøvd videre samme dag:** Gotobi-regelen ble låst og kjørt uendret på januar 2005–september 2015, og den holdt: 63,8 % av 770 dager. Fallet var mindre, 2,6 pips i snitt. De fem første minuttene besto også, men tålte ikke etterprøvingen.
For årene her, oktober 2015–juni 2026, er forskjellen fra vanlige dager +9,6 poeng [+4,9, +14,3] når gruppene har like mange av hver ukedag. Se [GOTOBI_OLD_V1](GOTOBI_OLD_V1.md).
