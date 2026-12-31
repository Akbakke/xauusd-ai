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
