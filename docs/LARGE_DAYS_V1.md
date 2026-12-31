# Fortsetter de største døgnbevegelsene? Versjon 1

Bestilt 31. desember 2026. **Planen og kravet låses og legges på GitHub før regelen prøves på de nye prisene.** Resultatet føres inn nederst, og
planen endres ikke etterpå.

## Bestillingen

Etter [HUNDRED_PIPS_V1](HUNDRED_PIPS_V1.md) var spørsmålet: Skal regelen «følg de største døgnbevegelsene» prøves på ti andre markeder og på gull fra 2006 til 2015?
Brukeren svarte: «Ja, prøv den».

Den samkjørte modellen der fulgte nesten bare det siste døgnet. De 10 % største døgnbevegelsene alene, uten modell, ga rundt +4 poeng på gull. Men det ble funnet etter at
svaret var kjent, blant flere regler. Et ekte mønster bør finnes i flere markeder og i eldre gullpriser. Et heldig funn gjør det ikke.

Bare retning måles. Spread, kostnad og handel er ikke med.

## Regelen

Den er slik den ble funnet på gull:

1. **Døgnbevegelsen** er prisendringen i prosent (logaritmisk) over de siste 23 timene med åpent marked, altså 276 M5-stolper eller 23 timestolper.
2. **Stor** er den når den er større enn grensen som 10 % av stolpene passerte de tre kalendermånedene før. Grensen settes på nytt hver måned, bare av tidligere bevegelser.
3. **Varselet** går samme vei som døgnbevegelsen.

Ingenting tunes. Strekker de 23 timene seg over mer enn fem kalenderdøgn på grunn av et hull i prisene, gis det ikke noe varsel.

**Riktig eller galt** avgjøres som før: Fra neste åpning ligger det en grense 2 H1-ATR over og en like langt under. Den som nås først innen fem handelsdøgn, avgjør. For gull
er avstanden i tillegg minst 10 dollar (100 pips). De andre markedene har ikke pips på samme måte, så der gjelder bare 2 H1-ATR.

- H1-ATR er Wilder 14 av siste lukkede time.
- Nås ingen av grensene, teller det som en halv. Det gjør det også når begge nås i samme stolpe, med mindre stolpen åpnet forbi den ene. Da gjelder den.

**Poeng** er andelen riktige minus det samme varsel ville fått på et tilfeldig tidspunkt de neste tolv månedene, eller til prisene slutter 30. juni 2026. Et marked som bare
stiger, gir altså ingenting for å kjøpe. Varsler de siste fem handelsdøgnene får ikke noe svar.

## Prisene

| Prøve | Priser | Periode |
|---|---|---|
| `OTHERS` | Sølv, platina, palladium, kobber, WTI-olje, Brent-olje, S&P 500, amerikansk tiårsnote, euro og yen, timepriser fra OANDA | 2010–juni 2026 |
| `OLD_GOLD` | Gull, M5 | Juli 2006–2015 |

- **Hva som er nytt:** Vi har ikke målt hva regelen gir på noen av disse prisene. Men prisene er brukt til andre spørsmål. Trendregler over 10–50 dager er prøvd på de ti
  markedene før, og den beste var nær, men ikke sikker. De ti markedene er også brukt til en modell som strøk på nye priser. Modellene i HUNDRED_PIPS_V1 har lært av gull fra 2010.
- **Metallene er ikke uavhengige.** Sølv og platina følger ofte gull, og regelen ble funnet på gull i 2016–2026. Derfor har kravet egne punkter for de andre markedene og for
  årene før 2016.
- **Hull:** Platina og palladium mangler 19 døgn ved årsskiftet 2010/2011, 7 døgn i oktober 2021 og 20 døgn i november 2021, og mange kveldstimer i 2020. Ellers er det lengste
  hullet en langhelg. Kobber har få noteringer i 2010–2012.
- **Helger** tas ut etter samme klokke som for gull, fredag 17 til søndag 18 i New York. For euro og yen går da også noen åpne søndagstimer tapt.
- **Feil klokke:** Platina og palladium er stemplet 4–5 timer for sent til rundt 1. mai 2012, så der kuttes de siste åpne timene hver fredag. Rekkefølgen er riktig, og ingen
  framtid lekker inn. På tilfeldige priser endret det ikke svaret målbart, så prisene er ikke rettet.
- **Forseglet:** Ingen priser fra 1. juli 2026 leses.

## Kravet

Regelen holder (`HOLDS`) bare hvis **begge** prøvene består.

**For hver prøve:**

1. Snittet av alle varslene er over 0, og 95 %-intervallet ligger helt over 0. Det lages ved å trekke blokker på fire hele uker 4 000 ganger. Alle markedene trekkes sammen, så
   ti markeder som beveger seg likt, teller ikke som ti bevis. Blokkene ligger fast i kalenderen: Ukene går fra lørdag til fredag, og fire og fire telles fra
   3. januar 1970. Bare denne inndelingen avgjør.
2. Kjøpene alene og salgene alene ligger over 0, og hver side er minst en tidel av varslene.
3. Det er varsler i alle årene, og de veier til sammen minst 30 uker, regnet som i `net_move.py`.

**For `OTHERS` i tillegg:**

4. Minst seks av ti markeder ligger over 0, som i prøven av trendreglene 28. desember.
5. De seks markedene som ikke er metaller, får samlet mer enn halvparten av poengene til alle ti. Ellers kan metallene bære svaret alene.
6. 2010–2015 alene ligger over 0. Ellers kan svaret komme bare fra de årene der regelen ble funnet på gull.

## Hva svaret betyr

Bestemt på forhånd:

| De ti andre | Gammelt gull | Det betyr |
|---|---|---|
| Består | Består | Mønsteret er mer enn et heldig funn på gull. Regelen låses uendret og blir grunnlaget det neste bygges på |
| Består | Over 0, men ikke sikkert | Mønsteret finnes i andre markeder. Gammelt gull er for kort til å avgjøre det. Regelen låses uendret og følges på nye priser |
| Består | 0 eller under | Det taler mot mønsteret i gull. Regelen brukes ikke på gull |
| Stryker | Består | Det kan være noe eget ved gull, men støtten er svak. Regelen låses uendret og følges på nye priser, og ingenting bygges på den |
| Stryker | Stryker | Regelen legges bort. Funnet på gull var da trolig mest flaks, eller noe som bare gjaldt de årene |

- **Størrelsen går foran tabellen.** Får `OTHERS` under +2 poeng, halvparten av det gull viste, bygges ingenting på regelen, heller ikke om begge består. Så lite kan komme av
  vanlige, langsomme trender og trenger ikke ha noe med store døgn å gjøre.
- **Et bestått krav kan komme fra én gruppe.** Et mønster bare i olje, eller bare etter oppgang, kan bestå. Derfor leses hvert marked, og kjøp og salg hver for seg, før
  noe sies om hvor mønsteret finnes.
- **Et bestått krav er ikke bevis for framtiden** og godkjenner ingenting for handel. Alle prisene er gamle.
- **Stryker den,** prøves ikke andre grenser, døgnlengder eller avstander på de samme prisene for å få et bedre tall.

## Hvor mye prøven kan se

Målt på oppdiktede priser, der en mynt bestemte retningen på hver stolpe. Størrelsene, klokken og samspillet mellom markedene var de ekte.

| Ekte fordel | `OTHERS` består | `OLD_GOLD` består | Gammelt gull 0 eller under |
|---|---:|---:|---:|
| Ingen, bare flaks | 2 av 100 | 3 av 100 | 49 av 100 |
| +2 poeng | 92 av 100 | 19 av 100 | 13 av 100 |
| +4 poeng | alle | 49 av 100 | 1 av 100 |

- **De ti andre er den sterke prøven.** Usikkerheten er rundt ±1 poeng. Stryker de, er et mønster så stort som på gull så godt som utelukket i disse markedene.
- **Gammelt gull er en svak prøve.** Usikkerheten er rundt ±3,6 poeng. Et ekte mønster på +4 stryker annenhver gang. Derfor skiller tabellen mellom «ikke sikkert» og «0 eller under».
- **Regelen får ingenting gratis.** På ren flaks ga den 0,0 poeng på de ti markedene og +0,1 på gull. En jevn oppgang ga heller ingenting.

## Vist ved siden av

Uten å avgjøre noe: hvert marked og hver periode (2010–2015, 2016–2021, 2022–juni 2026), metallene for seg, de 5 og 20 % største, alle stolper, størrelsen målt i H1-ATR i stedet for
prosent, hvor langt prisen går imot, svaret når prisen bare får gå halvveis imot, og gull i årene der regelen ble funnet.

## Slik kjøres den

```
bash scripts/gx1_capped_run.sh --class producer --mem 8G -- .venv/bin/python -m gx1.studies.large_days_v1 --out NY_MAPPE
```

Målingen kjøres én gang. Koden er `gx1/studies/large_days_v1.py`, med testene i `tests/test_large_days_v1.py`.

## Kontroller før kjøringen

Ingen av dem viste hvordan regelen gjør det på prisene den skal prøves på.

- **Koden måler det samme som før.** På gull fra 2016 gir den samme fasit på alle stolper og samme varsler som den låste koden: +3,95 poeng i 2016–2021 og +4,18 fra 2022.
- **Timepriser er gode nok.** Samme regel på gull med timepriser gir +3,81 og +3,96.
- **Skrevet på nytt fra teksten.** Hele målingen ble laget en gang til uten å se koden. Varslene er de samme på gull fra 2016 og på sju sett med oppdiktede priser, bortsett fra ett
  varsel helt sist. Ni av rundt 438 000 utfall skilte seg, og de som ble sjekket, var stolper der begge grensene ble nådd. Regelen for dem står nå i teksten.
  Ingen bruk av framtiden ble funnet ved 390 kutt.
- **Prisene er gode nok.** Falske hopp som tas tilbake, står bak 70 av 107 547 varsler i de ti markedene og ingen i gammelt gull. Slike feil trekker svaret ned eller ingen vei, aldri opp.
- **Testene:** 90 feil ble plantet i koden, og 24 av dem slapp gjennom de første testene. Det er skrevet egne tester for alle 24. Etter rettelsene ble
  29 feil plantet på nytt, også i det nye kravet, og alle fanges.
- **Endret etter kontrollene, før låsingen:** Punkt 5 og 6 i kravet er nye. Uten dem besto et mønster som bare fantes i metallene, 53 av 100 ganger, og et som bare fantes fra 2016, 99 av 100
  ganger. Nå er det 3 og 45 av 100. Tabellen over hva svaret betyr, fikk en egen rad for gammelt gull som er over 0, men ikke sikkert.

## Resultat

Kjørt én gang, 31. desember 2026 kl. 17.04–17.05, etter at planen var låst i commit `89e3ba3b4`. Mappen er `LARGE_DAYS_V1_20261231_001`.

**Regelen holder ikke etter kravet.** De ti andre markedene består så vidt, og bare når punkt 5 i kravet leses som snitt per varsel. Gammelt gull ligger over 0, men ikke sikkert. De
ti andre får bare +1,05 poeng, altså under grensen på +2, så ingenting bygges på regelen. Regnet ut etterpå: Den som handler straks varselet dukker opp, er ikke vist å gjøre det
bedre enn flaks.

Poeng er prosentpoeng bedre enn flaks. Intervallene er på 95 %. Når ingen av grensene nås, teller det som en halv, så poengene er ikke helt lik riktig minus flaks.

| Prøve | Poeng | Riktig vei | Flaks | Kjøp / salg | Svar |
|---|---:|---:|---:|---:|---|
| **Ti andre markeder, 2010–juni 2026** (`OTHERS`) | **+1,05 [+0,03, +2,09]** | 50,9 % | 50,1 % | +0,5 / +1,5 | Består så vidt |
| **Gull, juli 2006–2015** (`OLD_GOLD`) | **+3,42 [−0,12, +6,85]** | 52,6 % | 49,9 % | +4,2 / +2,7 | Over 0, ikke sikkert |

### Svarene

1. **De ti andre markedene består uten margin.** Ni av ti ligger over 0. Men nedre ende av intervallet er +0,03, og med andre tilfeldige trekninger havner den under 0 i rundt 15 av
   100 tilfeller. Uten platina og palladium er svaret +0,61 [−0,49, +1,73]. Anslaget er mindre enn på gammelt gull, men forskjellen er ikke sikker.
2. **Punkt 5 i kravet kan leses på to måter.** Koden, testene og tabellen over hvor mye prøven kan se, bruker snitt per varsel. Da er det oppfylt: +0,71 for de seks som ikke er
   metaller, mot +0,52, som er halvparten av alle ti. Regnet som sum har de seks bare 41 % av poengene, med 61 % av varslene. Da ville `OTHERS` strøket, og regelen skulle legges
   bort. Teksten burde sagt hvilket. `HOLDS` er nei begge veier, og ingenting bygges på regelen uansett.
3. **Gammelt gull ligner på nyere gull, men er ikke sikkert.** Blokkene på fire uker kan starte i fire ulike uker, og alle fire gir en nedre
   ende under 0. Med blokker på 1, 2, 8 eller 13 uker ligger den over 0 i 10 av 24 tilfeller. Det er altså nær, men planen bestemte inndelingen på forhånd, og med den er svaret nei.
4. **Det første varselet er ikke vist å være bedre enn flaks.** Varslene kommer i klynger. En klynge er varsler samme vei på stolper rett etter hverandre, og de lange klyngene veier
   mest i snittet over. Den som handler straks varselet dukker opp, får tallene i de to siste kolonnene:

   | | Alle varsler | Bare det første i hver klynge | Ett om gangen, nytt når svaret er kommet |
   |---|---:|---:|---:|
   | Gull, juli 2006–2015 | +3,42 [−0,12, +6,85] | +0,23 [−3,58, +3,82] | +0,27 [−2,56, +3,02] |
   | Gull, 2016–2021 | +3,95 [−0,19, +8,28] | +0,70 [−4,13, +5,44] | +1,24 [−2,41, +4,58] |
   | Gull, 2022–juni 2026 | +4,18 [−0,45, +8,83] | +1,32 [−3,84, +5,93] | +1,28 [−2,78, +4,86] |
   | Ti andre markeder | +1,05 [+0,03, +2,09] | +0,01 [−0,93, +0,93] | +0,13 [−0,71, +0,99] |

   Regnes pauser på opptil ett døgn med i samme klynge, gir det første varselet +0,5 både på gammelt gull og i de ti markedene, og det er heller ikke sikkert. Den som i stedet ser
   etter til ett fast klokkeslett hver dag, får i snitt omtrent det samme som alle varslene: +3,3 [−0,4, +6,9] på gammelt gull. Men det svinger fra −3,3 til +7,4 etter hvilken time
   som velges. Svaret avhenger altså av hvordan varslene telles. Hvorfor forskjellen er så stor, er ikke funnet.
5. **Trender over 20 og 60 handelsdager forklarer det ikke.** Å følge dem på alle stolper gir rundt 0 i de ti markedene. Andre lengder er ikke prøvd her, og grensen på +2 gjelder
   likevel. Det er heller ikke vist at store døgn er noe eget: Resten av stolpene gir +0,19, og forskjellen er +0,85 [−0,14, +1,88].
6. **Kjøp og salg er ikke vist å være ulike** i de ti markedene samlet eller i gammelt gull. I de seks markedene som ikke er metaller, er de ulike: Salgene gir +2,07 [+0,23, +3,91]
   og kjøpene −0,86 [−2,49, +0,73]. Forskjellen er +2,93 [+0,48, +5,32] og kommer mest fra euro og tiårsnoten. Der er altså fortsettelse bare vist etter fall.

### Hvert marked og hver periode

| Marked | Poeng | Kjøp / salg |
|---|---:|---:|
| Palladium | +3,25 [+0,74, +5,73] | +4,2 / +2,3 |
| Platina | +2,46 [+0,15, +4,87] | +3,6 / +1,4 |
| Sølv | +1,34 [−1,50, +3,97] | +4,0 / −1,4 |
| Yen | +1,14 [−1,43, +3,49] | +1,1 / +1,2 |
| Euro | +0,98 [−1,55, +3,43] | −2,4 / +4,0 |
| Brent-olje | +0,58 [−2,28, +3,17] | −0,6 / +1,5 |
| WTI-olje | +0,54 [−1,75, +2,86] | −0,5 / +1,4 |
| Amerikansk tiårsnote | +0,54 [−2,04, +2,99] | −2,6 / +3,5 |
| S&P 500 | +0,48 [−1,87, +2,86] | −0,3 / +1,1 |
| Kobber | −0,76 [−3,08, +1,47] | −1,6 / +0,0 |

| Periode | Ti andre markeder | Gull |
|---|---:|---:|
| Juli 2006–2009 | – | +3,62 [−1,47, +7,90] |
| 2010–2015 | +0,83 [−0,77, +2,47] | +3,31 [−1,67, +8,09] |
| 2016–2021 | +0,94 [−0,89, +2,72] | +3,95 [−0,19, +8,28] |
| 2022–juni 2026 | +1,47 [−0,28, +3,13] | +4,18 [−0,45, +8,83] |

Gull ligger mellom +3,3 og +4,2 i alle fire periodene, men ingen av dem er sikker alene. Enkeltårene svinger fra −2,4 i 2018 til +15,8 i 2017. De to siste periodene er årene der
regelen ble funnet, og de teller ikke som prøve.

### Andre måter å velge på, bare vist

| | Ti andre markeder | Gull, juli 2006–2015 |
|---|---:|---:|
| De 5 % største | +1,32 [−0,04, +2,61] | +2,25 [−2,23, +6,39] |
| De 20 % største | +0,62 [−0,15, +1,42] | +1,62 [−1,27, +4,38] |
| Alle stolper | +0,29 [−0,06, +0,66] | +1,06 [−0,24, +2,36] |
| De 10 % største, målt i H1-ATR | +1,33 [+0,37, +2,34] | +5,05 [+1,50, +8,36] |

**Målt i H1-ATR ser regelen bedre ut, men det er ikke et bestått krav.** Det var bestemt på forhånd at denne raden ikke avgjør noe, og den er en av fire. Den er heller ikke sikkert
bedre enn regelen: +1,62 [−0,96, +4,14] på gammelt gull. Med bare det første varselet i hver klynge er den +0,64 [−2,36, +3,52].

### Hvor langt prisen går imot

Gull, i pips, målt på midtprisen uten spread. De tre siste kolonnene gjelder bare varslene som fikk rett, og det vet ingen på forhånd.

| Periode | Avstand til målet, midterste | Imot, midterste | Imot, tre av fire under | Imot, ni av ti under |
|---|---:|---:|---:|---:|
| Juli 2006–2015 | 100 | 42 | 72 | 95 |
| 2016–2021 | 100 | 40 | 71 | 95 |
| 2022–juni 2026 | 158 | 56 | 110 | 237 |
| Bare første halvår 2026 | 725 | 250 | 417 | 603 |

- **Mer enn halvveis imot først:** 37, 35 og 31 % av de riktige varslene i de tre første radene. Får prisen bare gå halvveis imot, er regelen ikke sikkert bedre enn flaks i noen av dem.
- **Varselet kommer sent.** Når det gis, har gull alt gått 251, 227 og 465 pips det siste døgnet, regnet som det midterste i de samme periodene.

### Hva det betyr

- **Regelen er ikke et grunnlag å bygge på.** Størrelsen går foran tabellen, og +1,05 er under +2. Regelen ligger låst i koden slik den er, og justeres ikke på de samme prisene. Det
  gjelder også varianten målt i H1-ATR.
- **Etter tabellen i planen skal den følges uendret på nye priser.** Hvordan det skal gjøres, er ikke bestemt og må låses før første varsel leses. Leses punkt 5 som en sum, skal
  regelen legges bort i stedet.
- **Nye gullpriser avgjør den ikke på lenge.** Er fordelen virkelig +3,4, tar det rundt ni år før intervallet ligger over 0 i halvparten av tilfellene. Dette er et anslag.
- **Den samkjørte modellen får ingen sikker støtte herfra.** Den fulgte nesten bare det siste døgnet. Forskjellen mellom regelen og modellen er heller ikke sikker:
  +0,74 [−2,75, +4,36] fra 2022. Den sammenligningen er til fordel for regelen, som ble funnet på de samme årene.

### Kontrollert

- **Regnet på nytt med egen kode** fra planen og råprisene, uten å se koden først. Svaret var kjent, og prisfilene ble lest med prosjektets egne lesere. Det ga de samme 107 547 og 72 227 varslene, med
  samme retning, svar og poeng. Alle tallene i `RESULT.json` stemmer.
- **Rekkefølgen:** Planen lå på GitHub 17.04.30, og kjøringen startet 17.04.37. Kildefilene er de samme som i den låste planen.
- **Forseglet:** Siste stolpe som avgjorde noe varsel i de to prøvene, er fra 24. juni 2026. Ingen priser fra 1. juli 2026 er lest.
- **Ikke kontrollert:** Prisene er ikke sammenlignet med OANDA på nytt.

**Gjort etter at svaret var kjent, og ikke med i planen:** det første varselet i hver klynge, ett varsel om gangen, ett fast klokkeslett per dag, andre
tilfeldige trekninger, andre inndelinger av ukene, punkt 5 regnet som sum, forskjellen mellom kjøp og salg, svaret uten enkelte markeder, sammenligningen med 20 og 60 dager, med resten
av stolpene, med varianten målt i H1-ATR og med den samkjørte modellen, hvor langt gull alt hadde gått, og anslaget over hvor lang tid nye priser tar. De beskriver svaret og er ikke
egne prøver.
