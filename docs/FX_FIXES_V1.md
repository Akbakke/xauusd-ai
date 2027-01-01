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

## Resultatet

Ikke kjørt ennå.
