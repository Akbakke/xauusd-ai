# Faller USDJPY etter Tokyo-fiksen på gotobi-dager også før oktober 2015? GOTOBI_OLD_V1

Bestilt 1. januar 2027, etter [FX_FIXES_V1](FX_FIXES_V1.md). **Planen låses og legges på GitHub før prisene er hentet.** Resultatet føres inn nederst, og planen endres ikke etterpå.

## Spørsmålet

FX_FIXES_V1 fant at USDJPY falt fra 09:55 til 10:30 i Tokyo i 62,6 % av gotobi-dagene fra 2022, og i 63,2 % i oktober 2015–2021. **Gjelder den samme regelen, uten en eneste endring, i januar 2005–september 2015?**
Bare retning og lengde. Ingen handel, stopp, mål, størrelse eller penger.

**Hva prøven er verdt:** Ingen i dette prosjektet har sett på disse klokkeslettene i disse årene. Men mønsteret er ikke ukjent. Krohn, Mueller og Whelan (Journal of Finance, 2024) skriver at dollaren stiger før de store fiksene og faller etterpå, målt over 21 år fra 1999.
Består regelen, viser det at funnet gjentar seg i OANDAs priser og at gotobi-dagene skiller seg ut. Det viser ikke at det varer framover. Det kan bare nye priser vise.

## Prisene

M5 for USDJPY fra OANDA (practice), 1. januar 2005 til 1. oktober 2015, hentet én gang med `gx1.scripts.fetch_outside_m5_v1` etter `configs/research/USDJPY_M5_20270101_001.json`. De slutter der den første studien begynte, så ingen dag er med i begge.
Starten er satt til 2005 fordi OANDAs M5 for EURUSD først er tett fra da av. I 2003–2004 er det bare én stolpe per dag.
Stolper mellom fredag kl. 17:00 og søndag kl. 17:00 i New York tas bort, for eldre filer har døde stolper i helgene.

Alt annet er som i FX_FIXES_V1 og bruker den samme koden: prisen kl. X er midtprisen ved åpningen av M5-stolpen som begynner da, klokken er `Asia/Tokyo`, og H1-ATR er den som var kjent kl. 08:30.
Nyhetsfilteret fjernet ingen dager der og kan ikke gjøre det her heller: ingen av slippene i kalenderen kommer om formiddagen i Tokyo. Det er derfor utelatt.

## Dagene

- **Gotobi (`ORDERED`):** den 5., 10., 15., 20., 25. og siste dag i måneden. Lørdag og søndag flyttes til fredagen før. Alle andre hverdager er kontrollgruppen.
- **Med bankkalenderen i Tokyo (`BANK`):** vist ved siden av, uten dom. Listen kommer fra det japanske regjeringskontoret på samme måte som før.

Det er 774 gotobi-dager og 2029 vanlige hverdager i kalenderen: 360 gotobi-dager i 2005–2009 og 414 i 2010–september 2015.

## To spørsmål er bestemt på forhånd

| Navn | Fra | Til | Hvorfor |
|---|---|---|---|
| `FALL_0955_1030` | 09:55 | 10:30 | Funnet i FX_FIXES_V1, uendret |
| `FALL_0955_1000` | 09:55 | 10:00 | De fem minuttene som sto for det meste av fallet. De ble sett først etter kjøringen, og dette er deres første prøve |

| Svar | Krav |
|---|---|
| `HOLDS` | USDJPY faller i mer enn 50 % av gotobi-dagene både i 2005–2009 og i 2010–2015. For hele perioden er sjansen for flaks under 0,05 delt på 2 (binomisk, tosidig), intervallet for snittet er over 0, **og** andelen er sikkert høyere enn på vanlige dager (95 %-intervallet for forskjellen er over 0) |
| `TRACE` | Over 50 % i begge deler, hele 95 %-intervallet over 50 % samlet, og snittet er et fall. Men ett av de andre kravene mangler |
| `NO` | Alt annet |

Intervallene er som før: Wilson for andelen, og 2000 trekninger av hele uker for snittene og forskjellen.

**Vises, men dømmes ikke:** stigningen før 09:55, 10:00–10:30, 09:55–11:00, fallet bare på dager etter en stigning, år for år, hver av de seks datoene, hverdagene en og to dager før og etter, tallet uten de fem største dagene, og spreaden på de samme klokkeslettene.

## Hvor stor må forskjellen være?

Regnet ut av antall dager, uten priser. Tallet er hvor ofte prøven gir `HOLDS`.

| Sann andel på gotobi-dager | Vanlige dager 50 % | Vanlige dager 52 % | Vanlige dager 54 % |
|---:|---:|---:|---:|
| 50 % | 1 av 100 | 0 av 100 | 0 av 100 |
| 56 % | 78 av 100 | 48 av 100 | 16 av 100 |
| 58 % | 96 av 100 | 82 av 100 | 48 av 100 |
| 60 % | 100 av 100 | 97 av 100 | 82 av 100 |
| 63 % | 100 av 100 | 100 av 100 | 99 av 100 |

Er mønsteret like sterkt som i 2015–2026, blir det nesten sikkert funnet. Et nei vil derfor bety noe.

## Hva svaret skal brukes til

- **`HOLDS` på det første spørsmålet:** mønsteret er eldre enn årene det ble funnet i. Da er neste steg å låse én regel, med kostnad og forsinkelse, for priser ingen har sett.
- **Ikke `HOLDS`:** funnet fra 2015–2026 svekkes, og det skal stå sammen med det.
- Datoer, klokkeslett og krav endres ikke etterpå.

## Slik kjøres den

```
.venv/bin/python -m gx1.scripts.fetch_outside_m5_v1 --manifest configs/research/USDJPY_M5_20270101_001.json --sha256 SUMMEN
.venv/bin/python -m gx1.studies.gotobi_old_v1 --rehearse
.venv/bin/python -m gx1.studies.gotobi_old_v1 --out NY_MAPPE
```

`--rehearse` viser bare antall dager og spread. Mellom henting og kjøring kontrolleres klokken, hull og helgestolper, uten å lese retning. Må noe rettes da, føres det inn og legges på GitHub før kjøringen. Målingen kjøres én gang.
Etterpå regnes alt på nytt fra råprisene av en annen, ut fra denne teksten og uten å se koden.

## Kontroller etter hentingen, før kjøringen

Gjort uten å lese retning. Koden og kravene er ikke endret.

| Spørsmål | Svar |
|---|---|
| Kom alt? | Ja: 814 522 stolper fra 2. januar 2005 til 30. september 2015. 12 916 døde helgestolper er tatt bort |
| Mangler det priser? | 17 av 2803 hverdager mangler prisen 09:55, 10:00 eller 10:30. Tolv av dem er jul og nyttår, og fem er enkeltdager. Det blir 770 gotobi-dager og rundt 2018 vanlige |
| Stemmer klokken? | Ja. Stolpen 09:55 er den tetteste eller blant de tetteste i Tokyo-morgenen hvert eneste år, sommer og vinter |
| Stemmer prisene? | Ja. Timesfilen fra 2009 har samme pris kl. 10:00 på alle 1644 dager og kl. 11:00 på alle 1645 |
| Hvor stor er spreaden? | I median 2,0 pips i 2005–2009 og 1,2 i 2010–2015 kl. 09:55 |

**Sett før kjøringen:** Japan grep inn i valutamarkedet 15. september 2010, 18. mars, 4. august og 31. oktober 2011 og 1.–4. november 2011. Den 31. oktober 2011, som er en gotobi-dag, er det et hopp på 221 pips kl. 10:30. Slike dager betyr lite for andelen, men mye for snittet i pips.
Dagene er med, og kravene gjelder som de står. Tallet uten dem vises i tillegg, uten dom.

## Resultatet, 1. januar 2027

Kjørt én gang på 3 sekunder, etter at planen var låst i `e0e843bfb` og kontrollene lagt ut i `06e3291fc`. Mappen er `GOTOBI_OLD_V1_20270101_001`.

**Ja. Regelen holder uendret på de nesten elleve årene før den ble funnet.** USDJPY falt fra 09:55 til 10:30 i 63,8 % av 770 gotobi-dager [60,4, 67,2], mot 55,8 % på vanlige dager. Andelen er nesten den samme som i 2015–2026.
**Men fallet var lite:** +2,6 pips i snitt, mot en spread på 1,8 kl. 09:55. Og det var mye svakere i 2010–2015 enn i 2005–2009.
**De fem første minuttene besto etter kravene, men tåler ikke etterprøvingen** og bør ikke brukes som et eget funn.

| Spørsmål | 2005–2009 | 2010–sept. 2015 | Samlet [95 %] | Vanlige dager, samlet | Forskjell [95 %] | Snitt, pips [95 %] | Sjanse for flaks | Svar |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 09:55–10:30, faller | 67,6 % av 360 | 60,5 % av 410 | 63,8 % [60,4, 67,2] | 55,8 % | +8,0 [+3,8, +12,3] | +2,6 [+1,6, +3,5] | under 0,0001 | **`HOLDS`** |
| 09:55–10:00, faller | 64,7 % av 360 | 57,2 % av 410 | 60,7 % [57,1, 64,1] | 56,2 % | +4,5 [+0,2, +8,6] | +1,1 [+0,8, +1,5] | under 0,0001 | **`HOLDS`** |

## Tallene

**09:55–10:30, faller**

| Dager | Periode | Antall | Andel, % [95 %] | Snitt, pips [95 %] | Median, pips | Snitt, % av H1-ATR | Median, % av H1-ATR | Forskjell i andel [95 %] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gotobi | 2005–2009 | 360 | 67,6 [62,6, 72,3] | +4,3 [+3,1, +5,5] | +3,9 | +23 | +18 | +11,4 [+5,3, +17,6] |
| Gotobi | 2010–sept. 2015 | 410 | 60,5 [55,7, 65,2] | +1,2 [−0,4, +2,4] | +1,6 | +8 | +13 | +5,1 [0,0, +10,1] |
| Gotobi | **2005–sept. 2015** | 770 | 63,8 [60,4, 67,2] | +2,6 [+1,6, +3,5] | +2,4 | +15 | +16 | +8,0 [+3,8, +12,3] |
| Vanlige | 2005–2009 | 939 | 56,2 [53,0, 59,3] | +1,6 [+0,8, +2,4] | +1,1 | +8 | +7 |  |
| Vanlige | 2010–sept. 2015 | 1078 | 55,4 [52,4, 58,4] | +0,7 [+0,1, +1,3] | +0,8 | +5 | +6 |  |
| Vanlige | **2005–sept. 2015** | 2017 | 55,8 [53,6, 58,0] | +1,1 [+0,6, +1,6] | +1,0 | +6 | +6 |  |

**09:55–10:00, faller**

| Dager | Periode | Antall | Andel, % [95 %] | Snitt, pips [95 %] | Median, pips | Snitt, % av H1-ATR | Median, % av H1-ATR | Forskjell i andel [95 %] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gotobi | 2005–2009 | 360 | 64,7 [59,5, 69,5] | +1,4 [+0,8, +2,1] | +1,0 | +7 | +6 | +12,2 [+6,2, +18,1] |
| Gotobi | 2010–sept. 2015 | 410 | 57,2 [52,3, 62,0] | +0,9 [+0,5, +1,2] | +0,7 | +6 | +5 | −2,2 [−7,9, +3,7] |
| Gotobi | **2005–sept. 2015** | 770 | 60,7 [57,1, 64,1] | +1,1 [+0,8, +1,5] | +1,0 | +7 | +6 | +4,5 [+0,2, +8,6] |
| Vanlige | 2005–2009 | 940 | 52,4 [49,1, 55,7] | +0,6 [+0,2, +0,9] | 0,0 | +2 | 0 |  |
| Vanlige | 2010–sept. 2015 | 1078 | 59,4 [56,4, 62,3] | +0,6 [+0,4, +0,9] | +0,6 | +5 | +4 |  |
| Vanlige | **2005–sept. 2015** | 2018 | 56,2 [54,0, 58,4] | +0,6 [+0,4, +0,8] | +0,4 | +4 | +2 |  |

**10:00–10:30, faller**

| Dager | Periode | Antall | Andel, % [95 %] | Snitt, pips [95 %] | Median, pips | Snitt, % av H1-ATR | Median, % av H1-ATR | Forskjell i andel [95 %] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gotobi | 2005–2009 | 360 | 62,2 [57,0, 67,1] | +2,8 [+1,8, +4,0] | +2,8 | +16 | +13 | +6,4 [+0,2, +12,5] |
| Gotobi | 2010–sept. 2015 | 411 | 55,9 [51,0, 60,7] | +0,4 [−1,1, +1,5] | +0,6 | +2 | +6 | +3,3 [−2,3, +8,9] |
| Gotobi | **2005–sept. 2015** | 771 | 58,8 [55,3, 62,3] | +1,5 [+0,6, +2,3] | +1,5 | +9 | +10 | +4,7 [+0,5, +9,0] |
| Vanlige | 2005–2009 | 940 | 55,8 [52,6, 59,0] | +1,1 [+0,4, +1,8] | +1,0 | +6 | +5 |  |
| Vanlige | 2010–sept. 2015 | 1078 | 52,6 [49,6, 55,6] | +0,1 [−0,5, +0,6] | +0,4 | 0 | +3 |  |
| Vanlige | **2005–sept. 2015** | 2018 | 54,1 [51,9, 56,3] | +0,5 [+0,1, +1,0] | +0,7 | +3 | +5 |  |

**09:55–11:00, faller**

| Dager | Periode | Antall | Andel, % [95 %] | Snitt, pips [95 %] | Median, pips | Snitt, % av H1-ATR | Median, % av H1-ATR | Forskjell i andel [95 %] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gotobi | 2005–2009 | 360 | 65,5 [60,5, 70,3] | +4,8 [+3,3, +6,3] | +4,2 | +26 | +21 | +11,4 [+5,0, +17,9] |
| Gotobi | 2010–sept. 2015 | 410 | 58,4 [53,5, 63,1] | +0,8 [−1,3, +2,5] | +2,4 | +7 | +20 | +4,3 [−1,1, +9,8] |
| Gotobi | **2005–sept. 2015** | 770 | 61,7 [58,2, 65,1] | +2,7 [+1,4, +3,8] | +2,9 | +16 | +21 | +7,6 [+3,4, +12,0] |
| Vanlige | 2005–2009 | 938 | 54,2 [50,9, 57,4] | +1,4 [+0,5, +2,3] | +1,2 | +8 | +6 |  |
| Vanlige | 2010–sept. 2015 | 1079 | 54,1 [51,1, 57,1] | +1,1 [+0,3, +1,8] | +1,0 | +7 | +7 |  |
| Vanlige | **2005–sept. 2015** | 2017 | 54,1 [51,9, 56,3] | +1,2 [+0,6, +1,8] | +1,0 | +8 | +6 |  |

**09:55–10:30 etter stigning fra 08:30, faller**

| Dager | Periode | Antall | Andel, % [95 %] | Snitt, pips [95 %] | Median, pips | Snitt, % av H1-ATR | Median, % av H1-ATR | Forskjell i andel [95 %] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gotobi | 2005–2009 | 199 | 68,0 [61,2, 74,1] | +4,2 [+2,7, +5,8] | +3,8 | +22 | +19 | +10,8 [+2,2, +19,2] |
| Gotobi | 2010–sept. 2015 | 226 | 62,2 [55,7, 68,3] | +1,5 [+0,1, +2,9] | +1,8 | +12 | +14 | +7,4 [+0,2, +14,7] |
| Gotobi | **2005–sept. 2015** | 425 | 64,9 [60,3, 69,3] | +2,8 [+1,7, +3,8] | +2,4 | +17 | +16 | +9,0 [+3,6, +14,6] |
| Vanlige | 2005–2009 | 496 | 57,2 [52,8, 61,5] | +1,6 [+0,5, +2,6] | +2,0 | +6 | +9 |  |
| Vanlige | 2010–sept. 2015 | 546 | 54,8 [50,6, 58,9] | +0,4 [−0,4, +1,3] | +0,7 | +2 | +6 |  |
| Vanlige | **2005–sept. 2015** | 1042 | 55,9 [52,9, 58,9] | +1,0 [+0,3, +1,6] | +1,0 | +4 | +7 |  |

**08:30–09:55, stiger**

| Dager | Periode | Antall | Andel, % [95 %] | Snitt, pips [95 %] | Median, pips | Snitt, % av H1-ATR | Median, % av H1-ATR | Forskjell i andel [95 %] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gotobi | 2005–2009 | 360 | 56,1 [50,9, 61,1] | +1,4 [−0,6, +3,5] | +2,2 | +7 | +12 | +3,0 [−3,1, +9,3] |
| Gotobi | 2010–sept. 2015 | 410 | 55,4 [50,5, 60,1] | +1,8 [0,0, +3,5] | +1,4 | +9 | +11 | +4,2 [−1,2, +9,9] |
| Gotobi | **2005–sept. 2015** | 770 | 55,7 [52,2, 59,2] | +1,6 [+0,3, +2,8] | +1,8 | +8 | +12 | +3,6 [−0,6, +7,5] |
| Vanlige | 2005–2009 | 940 | 53,0 [49,8, 56,2] | +1,3 [0,0, +2,6] | +1,1 | +4 | +6 |  |
| Vanlige | 2010–sept. 2015 | 1076 | 51,2 [48,2, 54,2] | +0,8 [+0,1, +1,6] | +0,3 | +4 | +3 |  |
| Vanlige | **2005–sept. 2015** | 2016 | 52,0 [49,9, 54,2] | +1,0 [+0,3, +1,7] | +0,8 | +4 | +5 |  |

**09:00–09:55, stiger**

| Dager | Periode | Antall | Andel, % [95 %] | Snitt, pips [95 %] | Median, pips | Snitt, % av H1-ATR | Median, % av H1-ATR | Forskjell i andel [95 %] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gotobi | 2005–2009 | 360 | 56,7 [51,6, 61,8] | +1,8 [0,0, +3,5] | +2,5 | +9 | +13 | +2,8 [−2,9, +8,9] |
| Gotobi | 2010–sept. 2015 | 410 | 53,4 [48,6, 58,2] | +1,4 [−0,2, +2,8] | +0,8 | +8 | +6 | +0,2 [−5,3, +5,7] |
| Gotobi | **2005–sept. 2015** | 770 | 55,0 [51,4, 58,5] | +1,6 [+0,4, +2,6] | +1,4 | +8 | +9 | +1,4 [−2,7, +5,6] |
| Vanlige | 2005–2009 | 940 | 53,9 [50,7, 57,1] | +1,5 [+0,5, +2,7] | +1,1 | +6 | +6 |  |
| Vanlige | 2010–sept. 2015 | 1079 | 53,2 [50,2, 56,2] | +1,0 [+0,3, +1,6] | +0,6 | +5 | +5 |  |
| Vanlige | **2005–sept. 2015** | 2019 | 53,5 [51,4, 55,7] | +1,2 [+0,6, +1,8] | +0,9 | +5 | +6 |  |

### År for år

Andel dager den falt, og snitt i pips. Det er 70–72 gotobi-dager i året og 54 i 2015.

| År | 09:55–10:30, gotobi | 09:55–10:30, vanlige | 09:55–10:00, gotobi | 09:55–10:00, vanlige |
|---|---:|---:|---:|---:|
| 2005 | 76 % / +5,8 | 51 % / +0,1 | 62 % / +2,0 | 54 % / +0,3 |
| 2006 | 72 % / +5,1 | 56 % / +0,7 | 56 % / +0,7 | 50 % / +0,2 |
| 2007 | 61 % / +3,1 | 56 % / +1,4 | 62 % / +0,7 | 54 % / +0,4 |
| 2008 | 61 % / +2,8 | 63 % / +4,1 | 76 % / +2,4 | 52 % / +1,0 |
| 2009 | 68 % / +4,4 | 55 % / +1,8 | 67 % / +1,4 | 52 % / +0,8 |
| 2010 | 62 % / +2,7 | 59 % / +0,5 | 67 % / +1,4 | 56 % / +0,5 |
| 2011 | 67 % / +0,4 | 62 % / +1,2 | 60 % / +1,1 | 66 % / +0,8 |
| 2012 | 57 % / +0,5 | 53 % / +0,7 | 42 % / +0,3 | 61 % / +0,5 |
| 2013 | 61 % / +2,8 | 56 % / +1,4 | 65 % / +1,7 | 65 % / +1,1 |
| 2014 | 62 % / +0,9 | 48 % / −0,2 | 54 % / +0,4 | 53 % / +0,1 |
| 2015, jan.–sept. | 51 % / −0,9 | 54 % / +0,7 | 55 % / +0,2 | 54 % / +0,6 |

### Hver dato, 09:55–10:30

| Dato | 2005–sept. 2015 | 2022–juni 2026 |
|---|---:|---:|
| 5. | 58 % / +2,1 | 53 % / +3,1 |
| 10. | 73 % / +3,7 | 58 % / +1,9 |
| 15. | 63 % / +3,6 | 63 % / +3,8 |
| 20. | 65 % / +2,7 | 54 % / +5,6 |
| 25. | 58 % / +2,0 | 72 % / +6,0 |
| siste | 66 % / +1,5 | 76 % / +7,0 |

Rekkefølgen er en annen i de to periodene. I 2022–2026 så den 25. og den siste best ut, og i 2005–2015 den 10. **Det tyder på at forskjellen mellom datoene mest er flaks, så ingen av dem bør plukkes ut.**

## Hva tallene sier

- **Fallet kommer etter fiksen på alle slags dager, men oftere på gotobi-dager.** Også vanlige dager falt i 55,8 % [53,6, 58,0]. Gotobi legger 8 prosentpoeng til.
- **2010–sept. 2015 er den svake delen.** Andelen er 60,5 %, men snittet er +1,2 pips [−0,4, +2,4], og forskjellen fra vanlige dager er så vidt ikke sikker alene (+5,1 [−0,03, +10,12]).
  Uten dagene da Japan grep inn, er snittet der +1,6 pips [+0,7, +2,6], og +2,9 [+2,1, +3,6] for hele perioden. Én dag, 31. oktober 2011, ga 209 pips feil vei. Tre andre av dagene var også gotobi: 15. september 2010, 18. mars og 4. november 2011.
- **De fem første minuttene er ikke alltid noe eget for gotobi.** I 2010–2015 falt USDJPY i 57,2 % av gotobi-dagene og i 59,4 % av de vanlige. I 2012 falt den i bare 42 % av gotobi-dagene. Det er det eneste året fra 2005 til 2026 under 50 %.
- **Stigningen før fiksen** var 55,7 % på gotobi-dager og 52,0 % på vanlige. Forskjellen er ikke sikker (+3,6 [−0,6, +7,5]). Med bankkalenderen er den det: 57,7 %, +5,4 poeng [+1,2, +9,4].
- **Alle årene samlet, januar 2005–juni 2026:** 1536 gotobi-dager, 63,4 % [60,9, 65,8] og +3,0 pips [+2,4, +3,7]. Vanlige dager: 54,4 % og +0,9 pips. Forskjellen er +9,0 poeng [+6,1, +11,7].

## Fallet mot spreaden

| Gotobi, 09:55–10:30 | Snitt, pips | Median, pips | Spread kl. 09:55 / 10:30 | Fra bid 09:55 til ask 10:30, snitt [95 %] |
|---|---:|---:|---:|---:|
| 2005–2009 | +4,3 | +3,9 | 2,0 / 2,0 | +1,9 [+0,7, +3,2] |
| 2010–sept. 2015 | +1,2 | +1,6 | 1,2 / 1,1 | −0,2 [−1,7, +1,1] |
| Okt. 2015–2021 (FX_FIXES_V1) | +2,7 | +2,1 | 1,6 / 1,4 | +1,0 [0,0, +1,9] |
| 2022–juni 2026 (FX_FIXES_V1) | +4,5 | +4,3 | 1,7 / 1,7 | +2,8 [+0,9, +4,5] |

Den siste kolonnen er regnet ut etter kjøringen. Den viser hva som er igjen av fallet når hele spreaden trekkes fra, uten forsinkelse og uten andre kostnader. Det er en sammenligning av størrelser, ikke et regnskap.

## Kontroll etter kjøringen

**Regnet på nytt av en annen,** fra råprisene og planteksten alene, uten å se koden eller resultatet. Alle 84 radene er like innenfor avrunding, og svaret er det samme på begge spørsmålene. Fem tilfeldige gotobi-dager er lest for hånd i råprisene, og klokken stemmer.
Koden gir også nøyaktig de samme radene som FX_FIXES_V1 på årene fra oktober 2015, så regelen er den samme.

**Forsøk på å velte funnet.** Gjort etter kjøringen, av kontrolløren og av meg. Dømmes ikke. Pluss foran poengene er forskjellen fra vanlige dager:

| Forsøk | 09:55–10:30 | 09:55–10:00 |
|---|---|---|
| Ett og ett år tas bort | 62,6–64,8 %. Forskjellen er sikker hver gang | 59,1–62,6 %. Forskjellen er ikke sikker uten 2005, 2007, 2008, 2009 eller 2010 |
| Uten de fem største fallene og de fem største stigningene | 64,0 %, +8,2 [+4,2, +12,3] | 60,8 %, +4,6 [+0,6, +8,7] |
| Bare bid / bare ask | 63,4 / 64,4 % | 59,7 / 61,8 % |
| Målt fra 09:50 i stedet for 09:55 | 59,0 %, +4,9 [+0,7, +9,2] | **49,8 %, +1,2 [−2,7, +5,7]** |
| Like mange av hver ukedag i begge grupper | +7,0 [+2,5, +11,6] | **+2,3 [−2,5, +6,8]** |

- **Ukedagene hadde planen oversett.** 43 % av gotobi-dagene er fredager, mot 11 % av de vanlige, fordi helgedatoer flyttes til fredag. Med like ukedager er forskjellen for 09:55–10:30:
  +11,2 poeng i 2005–2009 [+4,1, +18,1], +3,3 i 2010–sept. 2015 [−2,7, +8,9], +5,9 i okt. 2015–2021 [−0,1, +11,9] og +14,7 fra 2022 [+8,0, +21,4].
- **De fem første minuttene tåler ikke etterprøvingen.** I snitt gir de bare tilbake oppgangen fra 09:50 til 09:55. De besto fordi planen ikke krevde en forskjell i hver halvdel. Kravene endres ikke i ettertid, men svaret bør ikke brukes som et eget funn.
- **Hverdagene ved siden av** ligger på 55–58 %. Alle vanlige dager er høyst to hverdager fra en gotobi-dag, så det er bare de vanlige dagene delt opp, og ikke en egen prøve.

## Hva det betyr

- **Retningen er vist to ganger med samme regel.** Den gjelder i alle fire deler av 21 år: 2005–2009, 2010–2015, 2015–2021 og fra 2022. Kravene var satt på forhånd begge ganger. Den tåler også at ukedagene gjøres like, men da er 2010–2015 og 2015–2021 ikke sikre hver for seg.
- **Om den kan brukes, er ikke vist.** I 2010–sept. 2015 var fallet omtrent like stort som spreaden, ellers rundt dobbelt så stort. Snittet fra 2022 er det største, men i første halvår 2026 var fallet hentet inn igjen til 10:30.
- **Bruk 09:55–10:30, ikke bare de fem første minuttene.** I 2005–2015 ga fem-minutters-fallet bare tilbake det som steg fra 09:50, og det var ikke noe eget for gotobi når ukedagene var like. Fra 2022 er det mer igjen: 59,7 % og 2,1 pips fra 09:50 til 10:00. Men det er de årene det ble sett i.
- **Mønsteret er kjent** og omtalt i forskning på omtrent disse årene. Prøven bekrefter det i OANDAs priser. Den sier ikke at det varer.
- **Neste steg** er å låse én regel, med kostnad og forsinkelse, før den prøves på priser ingen har sett.
- Datoer, klokkeslett og krav endres ikke på de samme årene.
