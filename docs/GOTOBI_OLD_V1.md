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

## Resultatet

Ikke kjørt ennå.
