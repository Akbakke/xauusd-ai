# Hva driver de store bevegelsene i gull utenfra: andre markeder, faste klokkeslett og nyheter. BIG_MOVES_DRIVERS_V1

Bestilt 1. januar 2027, som den tredje av tre studier. De to andre er [BIG_MOVES_V1](BIG_MOVES_V1.md) (pris) og [BIG_MOVES_BOOK_V1](BIG_MOVES_BOOK_V1.md) (ordrebok).
**Planen låses og legges på GitHub før noe retningstall er lest.** Resultatet føres inn nederst, og planen endres ikke etterpå.

## Bestillingen

Mål hvordan det som ikke er teknisk analyse påvirker og avslører retningen på store bevegelser i gull: andre markeder, de faste klokkeslettene for fiks, åpning og oppgjør, og amerikanske nyheter.
**Ingen handler, stopp, mål, spread eller kostnad.** Alt måles for hver av epokene 2011–2015, 2016–2021, 2022–2024 og 2025–30. juni 2026. Ingenting fra 1. juli 2026 eller senere leses, og ingen
kode slettes. Ingen tekniske indikatorer er med. H1-ATR er bare målestokken for hvor langt gull gikk.

## Steg 1: Hva som finnes

| Hva | Fra | Brukes til |
|---|---|---|
| **M5-stolper:** statsnoten `USB10Y_USD` | nov. 2011 | Alle fire epoker |
| **M5-stolper:** euro `EURUSD` (ligger i `GX1_EURUSD_DATA`, lagt sammen fra minutter) | 2010 | Alle fire epoker |
| **M5-stolper:** yen `USD_JPY`, sølv `XAG_USD`, pund `GBP_USD`, canadisk dollar `USD_CAD` | **okt. 2015** | Bare de tre siste epokene |
| **Timestolper:** note, euro, yen, sølv, platina, palladium, kobber, aksjer `SPX500_USD`, olje `WTICO_USD` og `BCO_USD` | 2009 | Alle fire epoker, men bare på hele timer. Platina og palladium fra mai 2012, for før det er de stemplet 4–5 timer for sent |
| **Daglig:** VIX og realrente (`DFII10`) fra FRED | før 2009 | Alle fire epoker. VIX regnes som kjent 17:00 i New York samme dag, realrenten 17:00 neste dag som ikke er helg eller amerikansk helligdag |
| **Kalenderen** `events.csv`: cpi, nfp, ppi, retail, gdp og fomc (Fed fra 2013) | 2010 | Alle fire epoker |

**Finnes, men er ikke brukt:** FRED-filene `DGS10` (tiårsrenten, den samme som noten) og `DTWEXBGS` (bred dollarindeks, bare daglig; euroen, yenen, pundet og den canadiske dollaren er brukt i stedet).

**Finnes ikke i mappen:** COT (mappene er tomme), US30, og M5-stolper for aksjer og olje. For 2011–2015 finnes yen og sølv bare som timestolper. Ingenting nytt er hentet. Filer som inneholder priser etter
30. juni 2026 er ikke åpnet.

## Hva som er likt de to andre, og hva som er nytt

Likt: hver M5-stolpe er en start, bevegelsen er 60 eller 120 minutter, stor er over 2 og ekstrem over 3 H1-ATR, uken er én observasjon, treffprosent og poeng regnes likt, og det motsatte av hvert tegn prøves.
Det er den samme koden. Første start er 1. desember 2011, for noten må ha en måned bak seg.

**Hvert marked er snudd slik at «opp» er det som vanligvis er opp for gull:** dyrere note (lavere rente), dyrere euro, pund og sølv, svakere dollar mot yen og canadisk dollar, fallende aksjer, dyrere olje og
metaller, høyere VIX og lavere realrente. `YEN_15M` opp betyr altså at `USD_JPY` falt. Det motsatte prøves alltid også, så lesemåten avgjør ikke hva som finnes, bare hva det heter. Tre ting er verdt å vite:

- **I 2011 og 2012 gikk noten og gull oftest hver sin vei** (−0,28 og −0,16 i samme fem minutter, mot +0,1 til +0,5 i hvert år etterpå). Første epoke blander derfor to forhold, og det kan felle et notetegn som
  virker fra 2013. `LEADS` viser de to delene hver for seg.
- **Siden 2022 har gull oftest gått sammen med stigende aksjer**, ikke fallende.
- WTI og Brent er nesten samme marked, og fallende aksjer går sjelden sammen med dyrere kobber og olje. `MOST` (åtte av ti) er derfor som oftest metallene, oljen og euroen.

**Seks familier, hver med sitt eget tak:**

| Familie | Hva den spør om | Epoker | Måles på |
|---|---|---|---|
| `FIXED_TIMES` | De faste klokkeslettene og runde priser | 4 | Alle bevegelser etterpå, store, ekstreme |
| `WITH_MARKETS` | De samme tegnene når noten, euroen eller begge har gått med eller mot de siste 15 minuttene, uansett hvor langt | 4 | Alle, store |
| `NEWS` | Timen før et slipp og det første svaret | 4 | Alle, store, ekstreme |
| `MARKETS` | Note og euro på M5 | 4 | Store, ekstreme |
| `HOURS` | Alle ti markedene på hele timer, VIX og realrente | 4 | Store, ekstreme |
| `MARKETS_FROM_2016` | Yen, sølv, pund og canadisk dollar på M5, og alle sammen | **3** | Store, ekstreme |

- **Alle bevegelser:** Et tegn som bare taler én gang om dagen eller ved et slipp, har for få store bevegelser etter seg. Derfor måles de tre første familiene også på om gull gikk opp eller ned uansett hvor langt.
- **`WITH` og `AGAINST` leses begge som gulls retning.** `UP_`-tegnene er ikke med i `WITH_MARKETS`.
- **Tre epoker er mindre enn fire.** Markedene fra oktober 2015 er tomme i første epoke, for elleve uker er ikke fire år. Det som er stabilt i `MARKETS_FROM_2016`, kalles stabilt i tre epoker og holder ikke bestillingens krav om fire.
- **Taket** er det beste av alle forsøkene i 99,2 av 100 kjøringer der det som kom etterpå snus i tilfeldige uker. De seks familiene finner da til sammen noe i omtrent én av tjue kjøringer når det ikke er noe å
  finne. Kravene til antall er de samme: 25 atskilte bevegelser i 20 uker i hver epoke.

## Steg 2: De faste klokkeslettene

| Navn | Tid |
|---|---|
| `LBMA_AM` | 10:30 i London, som oftest 05:30 i New York |
| `COMEX_OPEN` | 08:20 i New York |
| `LBMA_PM` | 15:00 i London, som oftest 10:00 i New York |
| `SETTLEMENT` | 13:30 i New York |

Fiksene følger klokken i London. I 3–4 uker av året, når bare det ene landet har stilt klokken, er de en time senere i New York. På 2–3 av 100 dager er det helligdag og ingen fiks eller oppgjør. De er
regnet med.

**`LBMA_PM` er også «kl. 10:00 i New York».** Da kommer amerikanske tall som ikke står i kalenderen (ISM, boligsalg og andre). I ukene da fiksen er kl. 11:00, er gulls stolpe kl. 10:00 nesten like stor som
ellers. Det som skjer ved `LBMA_PM`, er altså ikke bevis for at fiksen gjør det. `AT_FIXED_TIMES` og `WHEN` viser derfor de ukene for seg, men de er for få til å måle retning på.

**«Uten tall» er delt i to.** Ukens ledighetstall kommer hver torsdag kl. 08:30 og står ikke i kalenderen. `NEWS_DAY` er dager med ett av de fem tallene, `CLAIMS_DAY` er torsdager uten, og `QUIET_DAY` er resten.
Andre tall kan fortsatt komme på en `QUIET_DAY`.

**Hvor ofte kommer store bevegelser?** Løftet regnes på fire måter som i prisstudien, for hvert kvarter fra en time før til to timer etter hvert klokkeslett, og for 13:00–13:35. Klokkeslettene er selv
klokken, så for dem gjelder bare de to måtene som ikke måler mot samme halvtime. `MINUTES` viser i tillegg hver femte minutt av døgnet: hvor langt gull går da, og hvor ofte den største stolpen i en stor
bevegelse kom akkurat der. Den er beskrivende.

`AT_FIXED_TIMES` tar hver dag som én observasjon og viser hvor langt gull gikk timen og halvtimen før hvert klokkeslett, de første 5 og 15 minuttene og de neste to timene, og **hvor ofte det som kom etterpå gikk
samme vei som det som kom før**. Det er svaret på om prisen presses inn mot 10:00 og så snur. Også den er beskrivende.

**Hvilken vei?**

| Tegn | Leses slik |
|---|---|
| `UP_HOUR_BEFORE_…`, `UP_AFTER_…` | Alltid opp fra nøyaktig en time før, og fra klokkeslettet. Viser om gull pleier å gå én vei der. Over 120 minutter tar det første også med den første timen etterpå |
| `INTO_…_30M`, `_60M` | Gull har gått minst 0,25 H1-ATR inn mot klokkeslettet de siste 30 eller 60 minuttene: fortsetter. Det motsatte er at prisen snur etter fiksen. `_CLEAR` krever 0,75 og 1,0 |
| `FIRST_5M_AFTER_…`, `_15M` | Det første svaret etter klokkeslettet (minst 0,1 og 0,25): fortsetter |
| `GOES_ON_AFTER_…`, `TURNS_AFTER_…` | Det første kvarteret (minst 0,25) fortsatte eller snudde den siste halvtimen før (minst 0,25): det nye gjelder |
| `FROM_0820_TO_0830` | Fra COMEX åpner til tallene kommer, minst 0,1: fortsetter. Delt etter hva slags dag det er, og det er også `INTO_COMEX_OPEN_30M` og `FIRST_5M_AFTER_COMEX_OPEN` |
| `CROSSED_50`, `_100` | Har krysset en rund pris siste kvarter: fortsetter |
| `TOWARDS_50`, `_100` | Er 0,05–0,5 H1-ATR fra en rund pris: trekkes mot den |
| `TURNED_50`, `_100` | Var høyst 0,05 fra en rund pris siste halvtime, sto på samme side for 30 minutter siden, og er minst 0,25 unna igjen: går videre bort |
| `…_AT_FIXED_TIME` | Det samme, høyst 30 minutter fra et av de fire klokkeslettene |

Tegnene taler på flere stolper på rad: `INTO` og `UP_AFTER` fra 0 til 15 minutter etter klokkeslettet, `FIRST_5M` fra 5 til 15, `FIRST_15M`, `GOES_ON` og `TURNS` fra 15 til 25, og `FROM_0820_TO_0830` bare kl. 08:30.
Ved slipp taler de på én stolpe.

50 dollar var mange H1-ATR i 2011–2021 og er få nå. Derfor krysser gull en rund 50-pris fem ganger så ofte i den siste epoken: i 7 % av kvarterene mot 1,4 %.

## Steg 3: Hvem går først?

Et marked har gått **klart** når det har gått minst 1,5 ganger det vanlige for like lang tid (snittet av 20 handelsdager). En gruppe er klar når alle går samme vei og snittet av dem er minst 1,5.

| Tegn, for 5, 15 og 60 minutter | Betyr |
|---|---|
| `NOTE_15M`, `NOTE_15M_CLEAR` | Markedet gikk den veien, og gikk den veien klart |
| `NOTE_15M_FIRST` | Markedet gikk klart, og gull sto omtrent stille: mindre enn halvparten av sitt vanlige, begge veier. **Dette er «går først»** |
| `NOTE_15M_OTHER_WAY` | Markedet gikk klart, og gull gikk minst halvparten av sitt vanlige **motsatt** vei: gull snur etter markedet |
| `PAIR`, `TRIO`, `FOUR`, `SIX` | Note og euro; note, yen og sølv (bestillingens eksempel); note, euro, yen og sølv; alle seks: alle går samme vei |
| `…_GOLD_NOT`, `…_OTHER_WAY` | Alle går samme vei, og gull står omtrent stille, eller har gått motsatt |
| `GOLD_15M_WITH_PAIR`, `…_ALONE_PAIR`, `…_AGAINST_PAIR` | Gull har gått klart **sammen med alle** i gruppen, mens **færre enn halvparten** gikk samme vei, eller mens **mer enn halvparten** gikk motsatt. Alle leses som at gull fortsetter. `OPPOSITE OF (… ALONE …)` er altså at gull snur når det går alene |
| `GOLD_2ATR_WITH_…`, `_ALONE_…`, `_AGAINST_…` | Det samme når gull alt har gått minst 2 H1-ATR på en time |

Hvert av dem prøves også i timen før og etter hvert klokkeslett, og før og etter slipp. `HOURS` taler bare på hele timer, med 1, 4 og 24 timer
(24 går over helgen) og gruppene `TRIO`, `FOUR` og `MOST`, som er minst åtte av de ti markedene. VIX og realrente leses som endringen siste dag (`DAY`) og siste fem (`WEEK`), og gjelder hver time til neste verdi.

Fire tabeller viser resten. De er beskrivende og har ikke noe tak:

- **`LEADS`:** hvor godt gulls femminutter følger hvert markeds femminutter 5, 10 og 15 minutter tidligere, samtidig, og senere. Noten har ingen ny pris i en firedel av stolpene, og det alene lager små tall etter null. Leder et marked, er tallet **før**
  klart større enn på myntmarkedene, det samme i alle epoker, og større enn tallet etter.
- **`ORDER`:** rundt den første starten av hver store bevegelse: hvor ofte hvert marked hadde gått samme vei 5–60 minutter før, og om det første klare femminuttet kom før, samtidig med eller etter gulls. Her er
  fasiten kjent når starten velges, og starten er derfor en bunn eller en topp. Alt som følger gull, ser da ut til å ha gått feil vei før starten, også når ingen leder. Hvert tall står derfor
  ved siden av det samme tallet fra 20 markeder valgt av en mynt (også i `LEADS` og `CLEAN`), og bare avstanden fra dem sier noe. Det er rundt 2 600 avstander. Uten at noen leder er rundt 130 over 2 og noen få over
  3. Bare det som er over 2 samme vei i alle epoker, eller over 4, er verdt å nevne.
- **`WHEN`:** kommer store bevegelser oftere når markedene er enige (`AGREES`) enn når de går hver sin vei (`OPPOSITE`) eller minst ett står stille (`STILL`)? Over 5 minutter står noten helt stille i 4 av 10 stolper, så
  der betyr «ikke enig» mest at det er rolig.
- **`CLEAN`:** hvor rett de store bevegelsene gikk, fra 0 til 1, der 1 er uten et eneste skritt tilbake. Delt etter om gull gikk sammen med de andre eller alene, før starten og underveis. Det siste er ikke et varsel, og
  også på myntmarkedene er bevegelser der alle går sammen underveis rettere. Der er det bare avstanden fra mynten som svarer på spørsmålet.

## Steg 4: Nyhetene

Tidspunktet er når tallet faktisk kom. `NEWS` er alle seks samlet, `NUMBERS` er de fem tallene kl. 08:30, og Fed kommer 14:00. Et slipp regnes som én observasjon. Det første svaret har ingen minstegrense.
`_CLEAR` krever her 0,5 H1-ATR i gull og 3 ganger det vanlige i noten og euroen, for alt er stort rett etter et slipp.

| Tegn | Leses slik |
|---|---|
| `UP_HOUR_BEFORE_NEWS`, `UP_AFTER_NEWS` | Alltid opp fra nøyaktig en time før, og fra slippet |
| `PRE_NEWS` | Gull gikk minst 0,25 H1-ATR timen før slippet: fortsetter etter det |
| `GOLD_5M_AFTER_…`, `_15M` | Det første svaret i gull: fortsetter de neste 60 eller 120 minuttene |
| `NOTE_…`, `EURO_…`, `GOLD_NOTE_EURO_…` | Det første svaret i noten og euroen, og når alle tre svarte samme vei |
| `PAIR_…_GOLD_NOT` | Note og euro svarte samme vei, og gull ikke |
| `…_AS_BEFORE`, `…_NOT_AS_BEFORE` | Svaret gikk samme vei som timen før, eller motsatt |
| `YEN_…`, `SILVER_…`, `FOUR_…` | Det samme for markedene fra 2016. De står i den familien |

`RELEASES` viser for de fem tallene samlet og for hvert av de seks: hvor langt gull gikk timen før, de første 5 og 15 minuttene og de neste to timene, hvor ofte det ble en stor bevegelse, og hvor ofte timene
etterpå gikk samme vei som timen før og som de første fem minuttene. De samme klokkeslettene på dager uten et slipp, og som ikke er torsdager, står ved siden av. Hvert av de fem tallene har bare 16–18 slipp i siste
epoke, og Fed 12. Det er for få til å prøve dem hver for seg, så de er bare beskrevet.

## Alt samlet

Små trær får bevegelsene i gull og de seks markedene med M5-stolper, og klokken, på én gang, slik som i prisstudien. Timemarkedene, VIX, realrenten og runde priser er ikke med der. Trærne ser også hvert øyeblikk opp ned, og de har funnet en retning bare etter det samme kravet.

## Hva dette kan vise

Forsøk og tak, regnet uten å lese retningen:

| Familie | Forsøk | Tak | For få til å prøves: 60 min over 2 / 120 min over 2 |
|---|---|---|---|
| `FIXED_TIMES` | 348 | 1,51 | 43 / 35 av 62 |
| `WITH_MARKETS` | 1 304 | 1,63 | 291 / 234 av 324 |
| `NEWS` | 186 | 1,35 | 116 / 115 av 116 |
| `MARKETS` | 1 130 | 1,66 | 360 / 275 av 528 |
| `HOURS` | 554 | 1,54 | 116 / 72 av 191 |
| `MARKETS_FROM_2016` (tre epoker) | 2 204 | 2,27 | 1 026 / 825 av 1 348 |

Så mange poeng over flaks må et tegn ha i hver epoke for å bli `STABLE` i 50 / 80 av 100 tilfeller. Det midterste tegnet i hver familie, regnet på markeder valgt av en mynt. Den beste tidelen av tegnene, de som
taler ofte, trenger omtrent halvparten:

| Familie | Alle bevegelser etterpå | 120 minutter, over 2 ATR | 60 minutter, over 2 ATR |
|---|---|---|---|
| `FIXED_TIMES` | 6 / 8 | 12 / 16 | 15 / 22 |
| `WITH_MARKETS` | 9 / 12 | 17 / 23 | 17 / 23 |
| `NEWS` | 10 / 14 | 15 / 20 | kan ikke prøves |
| `MARKETS` | | 10 / 13 | 10 / 14 |
| `HOURS` | | 11 / 14 | 13 / 18 |
| `MARKETS_FROM_2016` | | 14 / 18 | 14 / 19 |

Ved nyhetene må altså det første svaret ha rett i rundt 60 av 100 i alle epoker før vi kan si at det holder. De som har for få, står i `TOO_FEW` i resultatet. De er ikke prøvd, og det er ikke det samme som at de
ikke virker.

## Når er noe et funn, og hva betyr svaret?

Som i [BIG_MOVES_V1](BIG_MOVES_V1.md): bare `STABLE` er et funn i retning. Tegnet vises alltid også på alle starter, slik man møter det når ingen vet at en stor bevegelse kommer. Årene er brukt mange ganger
før, så det som er stabilt her er et spor å følge på nye priser, ikke et bevis. Ingenting er godkjent for handel.

[US10Y_LEAD_V1](US10Y_LEAD_V1.md) fant at noten går litt foran gull. Den studien spurte om noe annet (alle bevegelser, netto etter kostnad), og kjøres ikke på nytt. Blir noten stabil her, er det samme spor på de
samme årene og ikke en ny bekreftelse.

## Kontroller før kjøringen

Gjort på antall, størrelser, tilstander og markeder valgt av en mynt. Ingen retning etter starten er lest i de virkelige prisene.

| Spørsmål | Svar |
|---|---|
| Ser noe fremover? | Nei. De rå filene er kuttet 29 steder, også ved slipp, ved fiksene og i ukene da bare det ene landet har stilt klokken. 800 tegn, tilstander og felt er sammenlignet på rundt 81 000 stolper hvert sted. 0 er ulike. Åtte feil som ble lagt inn med vilje, ble funnet |
| Stemmer klokkene? | Ja. M5-filene og timefilene har samme pris på hver hele time. Markedene og gull beveger seg mest i samme stolpe i alle år. Tallene kl. 08:30 ligger riktig i alle epoker, også i ukene rundt klokkestillingen |
| Gjør koden det planen sier? | Skrevet på nytt av en annen ut fra planen. Rundt 87 000 tegnverdier som taler, er sammenlignet. 6 er ulike, trolig av avrunding ved grensen på 2,0. Kontrollen fant 27 steder der et navn, en tabell eller planen kunne villede. De er rettet eller skrevet inn over |
| Finner den noe når det ikke er noe der? | I 2 av 60 markeder valgt av en mynt. Det skal være rundt 1 av 20 |
| Fanger testene feil? | Ja. 264 feil er lagt inn én om gangen. 131 slapp gjennom de første testene. De 18 nye testene tar alle |

## Slik kjøres den

```
bash scripts/gx1_capped_run.sh --class producer --mem 16G -- .venv/bin/python -m gx1.studies.big_moves_drivers_v1 --rehearse
bash scripts/gx1_capped_run.sh --class producer --mem 16G -- .venv/bin/python -m gx1.studies.big_moves_drivers_v1 --coins 10
bash scripts/gx1_capped_run.sh --class producer --mem 16G -- .venv/bin/python -m gx1.studies.big_moves_drivers_v1 --out NY_MAPPE
```

Med `--coins` velger en mynt om hver gullstolpe gikk opp eller ned, og de andre markedene snus i de samme fem minuttene. De følger fortsatt gull, men ingen leder. Målingen med `--out` kjøres én gang. Koden er
`gx1/studies/big_moves_drivers_v1.py` og `gx1/studies/big_moves_drivers_state_v1.py`, med tester i `tests/test_big_moves_drivers_v1.py` og
`tests/test_big_moves_drivers_by_hand_v1.py`.

## Resultatet, 1. januar 2027

Kjørt én gang fra `290bcbda4`. Mappen er `/home/andre2/GX1_RUNS/BIG_MOVES_DRIVERS_V1_20270101_001`. Fire tall med skråstrek er alltid epokene 2011–2015 / 2016–2021 / 2022–2024 / 2025–juni 2026. Der det første er «–», begynner dataene i oktober 2015.

**Kort sagt:**

1. **Klokken sier når, ikke hvilken vei.** Store bevegelser kommer 2–6 ganger så ofte rundt COMEX-åpningen og ettermiddagsfiksen. Men gull verken snur eller skyter fart kl. 10:00.
2. **Ingen av de andre markedene går først på en måte vi kan bruke.** Sammenhengen med gull ligger nesten helt i de samme fem minuttene. Fem minutter før er den rundt null.
3. **Samstemte markeder gir flere store bevegelser, men ikke renere.** Retningen blir ikke lettere å se.
4. **Det første svaret på nyhetene sier ikke hvor gull er en eller to timer etter.** Det er rundt 50/50.
5. 4 av 5 726 forsøk er stabile. De gjelder bare når bevegelsen blir stor, og på alle starter er de rundt 50 %. De tre med euro og sølv er mest gulls
   egen bevegelse som fortsetter, ikke noe de andre markedene avslører.

### Hva som er stabilt

Riktig i de store bevegelsene. Siste kolonne er det samme tegnet når ingen vet at det blir stort.

| Tegn | Bevegelse | Riktig, % | Når det sier opp, % | Når det sier ned, % | Atskilte bevegelser | **På alle starter, %** |
|---|---|---|---|---|---|---|
| De første 5 minuttene etter COMEX-åpningen fortsetter (`FIRST_5M_AFTER_COMEX_OPEN`) | 120 min over 2 ATR | 55,6 / 54,3 / 56,6 / 58,9 | 57 / 55 / 55 / 53 | 54 / 54 / 58 / 65 | 272 / 371 / 220 / 75 | 54,2 / 51,3 / 50,8 / 50,0 |
| Euroen har gått klart siste 15 min og gull **motsatt** vei: gull fortsetter sin egen vei (`OPPOSITE OF (EURO_15M_OTHER_WAY)`) | 60 min over 2 ATR | 55,3 / 56,6 / 58,4 / 64,3 | 51 / 55 / 57 / 64 | 60 / 59 / 60 / 65 | 311 / 352 / 216 / 86 | 48,3 / 48,9 / 50,0 / 49,2 |
| Det samme i 5 min (`OPPOSITE OF (EURO_5M_OTHER_WAY)`) | 60 min over 3 ATR | 57,9 / 58,5 / 60,9 / 65,7 | 62 / 56 / 61 / 54 | 54 / 61 / 61 / 73 | 146 / 123 / 79 / 27 | 48,1 / 49,1 / 49,3 / 49,3 |
| Sølv har gått klart siste 5 min: gull går samme vei (`SILVER_5M_CLEAR`) | 60 min over 2 ATR | – / 53,8 / 54,1 / 55,9 | – / 54 / 53 / 44 | – / 53 / 55 / 66 | – / 1 092 / 648 / 252 | – / 48,6 / 49,4 / 49,8 |

| Familie | Forsøk | Stabile | Beste score / tak |
|---|---|---|---|
| `FIXED_TIMES` | 348 | 1 | 1,56 / 1,51 |
| `WITH_MARKETS` | 1 304 | 0 | 1,49 / 1,63 |
| `NEWS` | 186 | 0 | 0,77 / 1,35 |
| `MARKETS` | 1 130 | 2 | 2,01 / 1,66 |
| `HOURS` | 554 | 0 | 1,50 / 1,54 |
| `MARKETS_FROM_2016` | 2 204 | 1 | 2,87 / 2,27 |

**Hva de egentlig sier** (regnet av kontrollen etterpå): Gull som har gått minst halvparten av det vanlige på 15 minutter, fortsetter i 56 / 57 / 55 / 54 % av de store bevegelsene uansett hva euroen gjør. Når euroen går motsatt, er det 55 / 57 / 58 / 64 %. Bare den
siste epoken skiller seg ut. Når sølv har gått klart og gull nesten har stått stille, har sølv rett i 50 / 51 / 52 %, altså flaks.

### Steg 2: De faste klokkeslettene

Hvor mange ganger så ofte som vanlig starter en stor bevegelse (60 minutter over 2 ATR) her?

|  | 60 min før | 30 min før | 15 min før | Ved klokkeslettet | 15 min etter | 30 min etter | 60 min etter | 90 min etter |
|---|---|---|---|---|---|---|---|---|
| LBMA morgen (10:30 London) | 0,6 / 0,3 / 0,6 / 0,5 | 0,5 / 0,4 / 0,4 / 0,2 | 0,5 / 0,3 / 0,3 / 0,3 | 0,6 / 0,2 / 0,3 / 0,4 | 0,6 / 0,2 / 0,2 / 0,7 | 0,6 / 0,3 / 0,5 / 0,8 | 0,9 / 0,7 / 0,4 / 0,7 | 1,2 / 1,0 / 0,4 / 0,7 |
| COMEX åpner 08:20 | 2,2 / 1,8 / 0,9 / 1,2 | 5,2 / 5,2 / 5,4 / 3,2 | 5,4 / 5,7 / 5,5 / 3,3 | 5,1 / 5,5 / 5,2 / 3,6 | 3,7 / 4,4 / 4,8 / 3,6 | 3,7 / 4,6 / 5,4 / 3,6 | 3,6 / 4,7 / 5,9 / 4,2 | 3,5 / 3,4 / 4,3 / 4,0 |
| LBMA ettermiddag (15:00 London) | 3,3 / 4,1 / 4,8 / 4,2 | 3,8 / 4,3 / 5,6 / 4,6 | 3,6 / 3,9 / 4,6 / 3,8 | 2,7 / 2,4 / 3,3 / 2,7 | 1,8 / 2,0 / 2,5 / 1,6 | 1,4 / 1,8 / 1,7 / 1,9 | 0,9 / 1,0 / 0,7 / 1,0 | 0,8 / 0,6 / 0,5 / 0,8 |
| Oppgjør 13:30 | 0,5 / 0,5 / 0,3 / 0,4 | 0,8 / 0,8 / 0,4 / 0,5 | 0,9 / 1,1 / 0,6 / 0,6 | 1,0 / 1,2 / 0,7 / 0,4 | 0,9 / 1,2 / 0,8 / 0,9 | 0,7 / 1,0 / 0,8 / 0,7 | 0,4 / 0,9 / 0,8 / 0,8 | 0,2 / 0,2 / 0,3 / 0,3 |

Hele vinduet 13:00–13:35: 0,9 / 1,0 / 0,6 / 0,5 ganger det vanlige.

**Presses prisen inn mot klokkeslettet, og snur den så?** Hver dag er én observasjon. Under 50 betyr at den snur oftere enn den fortsetter.

|  | Neste 15 min samme vei som halvtimen før, % | Det samme etter et klart press, % | Neste time samme vei etter et klart press, % | Neste time samme vei som timen før, % | Neste time samme vei som de første 5 min, % | Gull steg neste time, % |
|---|---|---|---|---|---|---|
| LBMA morgen (10:30 London) | 44 / 47 / 47 / 43 | 39 / 37 / 45 / 40 | 45 / 44 / 48 / 48 | 48 / 49 / 49 / 42 | 45 / 47 / 50 / 42 | 54 / 54 / 51 / 54 |
| COMEX åpner 08:20 | 46 / 46 / 47 / 48 | 46 / 48 / 48 / 47 | 47 / 52 / 50 / 45 | 48 / 48 / 50 / 49 | 52 / 50 / 48 / 48 | 47 / 52 / 50 / 52 |
| LBMA ettermiddag (15:00 London) | 49 / 49 / 48 / 51 | 43 / 46 / 47 / 51 | 46 / 47 / 49 / 50 | 52 / 48 / 50 / 51 | 48 / 48 / 52 / 51 | 53 / 52 / 48 / 53 |
| Oppgjør 13:30 | 43 / 45 / 47 / 54 | 37 / 41 / 44 / 57 | 44 / 39 / 47 / 50 | 43 / 44 / 48 / 48 | 52 / 48 / 50 / 48 | 49 / 50 / 52 / 56 |

Etter et klart press inn mot 10:00 snur prisen litt oftere enn den fortsetter det første kvarteret, i de tre første epokene. Etter oppgjøret snur den litt oftere den neste timen. Ingen av delene er sterke nok til å være et funn. Etter 10:00 blir store bevegelser sjeldnere, ikke vanligere.

**COMEX-åpningen og tallene kl. 08:30.** En stor bevegelse innen en time etter 08:20 kommer i 26 / 25 / 27 / 14 % av dagene med tall, 18 / 7 / 15 / 2 % av torsdagene med bare ledighetstall og 11 / 9 / 8 / 4 % av resten.

**Runde priser**

|  | Store bevegelser, ganger det vanlige | Riktig i de store, % | Atskilte bevegelser | **På alle starter, %** |
|---|---|---|---|---|
| Har krysset en rund 50: fortsetter | 1,9 / 1,7 / 2,2 / 1,7 | 57,1 / 63,2 / 58,1 / 54,4 | 88 / 104 / 100 / 90 | 50,4 / 49,4 / 50,1 / 49,8 |
| Nærmer seg en rund 50: trekkes mot den | 1,0 / 1,0 / 1,1 / 1,0 | 54,4 / 57,0 / 53,5 / 56,4 | 133 / 168 / 150 / 147 | 49,5 / 48,9 / 49,8 / 48,8 |
| Snudde ved en rund 50: går videre bort | 1,8 / 1,5 / 2,4 / 1,6 | 44,9 / 45,6 / 49,1 / 38,7 | 82 / 90 / 98 / 83 | 49,2 / 48,1 / 48,5 / 49,9 |
| Har krysset en rund 100 | 1,9 / 1,6 / 2,8 / 1,5 | 58,8 / 59,8 / 57,9 / 53,3 | 54 / 51 / 46 / 44 | 51,4 / 49,7 / 49,8 / 49,4 |
| Nærmer seg en rund 100 | 1,0 / 1,0 / 1,3 / 0,9 | 57,3 / 52,4 / 54,2 / 60,6 | 71 / 94 / 74 / 81 | 49,5 / 48,9 / 50,8 / 48,0 |
| Krysset en rund 50, høyst 30 min fra et fast klokkeslett | 3,3 / 3,1 / 4,4 / 2,8 | 58,4 / 65,0 / 54,8 / 59,0 | 50 / 51 / 65 / 37 | 48,6 / 51,4 / 50,2 / 46,9 |

Blir det stort når gull står ved et rundt tall, går det oftest gjennom. Det er ikke sterkt nok til å være stabilt, og på alle starter er det ingen forskjell.

### Steg 3: Hvem går først?

For hver stor bevegelse (60 minutter over 2 ATR): når gikk markedet klart første gang, målt mot gull? Og hvor tett følger markedet gull i den samme stolpen og stolpen før?

|  | Klart **før** gull, % | Samtidig, % | Etter, % | Gikk samme vei 15 min før start, % (mynt) | Gikk samme vei de første 5 min, % (mynt) | Sammenheng i samme stolpe | Sammenheng når markedet er én stolpe foran |
|---|---|---|---|---|---|---|---|
| Statsnoten | 38 / 33 / 34 / 40 | 12 / 23 / 26 / 14 | 26 / 27 / 23 / 24 | 48 / 43 / 40 / 47 (49 / 41 / 40 / 46) | 51 / 56 / 57 / 60 (51 / 57 / 56 / 53) | 0,09 / 0,33 / 0,37 / 0,13 | 0,006 / 0,006 / 0,009 / 0,002 |
| Euro | 33 / 34 / 33 / 31 | 20 / 23 / 24 / 19 | 26 / 26 / 29 / 29 | 45 / 43 / 42 / 44 (43 / 40 / 40 / 43) | 56 / 58 / 56 / 50 (55 / 57 / 56 / 54) | 0,29 / 0,38 / 0,39 / 0,30 | 0,006 / −0,006 / 0,003 / 0,015 |
| Yen | – / 25 / 29 / 29 | – / 26 / 23 / 17 | – / 28 / 27 / 28 | – / 41 / 40 / 44 (– / 38 / 39 / 44) | – / 58 / 55 / 52 (– / 58 / 57 / 55) | – / 0,46 / 0,40 / 0,22 | – / −0,001 / 0,004 / 0,014 |
| Sølv | – / 22 / 26 / 26 | – / 48 / 49 / 40 | – / 21 / 19 / 19 | – / 36 / 36 / 39 (– / 32 / 32 / 34) | – / 62 / 61 / 58 (– / 62 / 62 / 62) | – / 0,75 / 0,76 / 0,69 | – / −0,014 / −0,002 / 0,017 |
| Pund | – / 33 / 35 / 33 | – / 18 / 26 / 20 | – / 28 / 27 / 28 | – / 44 / 41 / 44 (– / 43 / 40 / 43) | – / 53 / 55 / 48 (– / 55 / 56 / 55) | – / 0,25 / 0,39 / 0,30 | – / −0,005 / 0,002 / 0,014 |
| Canadisk dollar | – / 34 / 34 / 37 | – / 19 / 24 / 20 | – / 27 / 29 / 23 | – / 47 / 42 / 48 (– / 44 / 40 / 43) | – / 53 / 57 / 48 (– / 54 / 56 / 55) | – / 0,23 / 0,38 / 0,27 | – / −0,003 / 0,001 / 0,012 |
| *Gull selv* |  |  |  | 36 / 33 / 31 / 36 (29 / 27 / 27 / 27) | 61 / 64 / 64 / 62 (64 / 65 / 64 / 67) |  |  |

Tallene før start er under 50 fordi en atskilt bevegelse regnes fra sin første start, og den ligger ofte der prisen har snudd. Slik er det også på markeder valgt av en mynt (i parentes), så det er forskjellen til dem som teller. Ingen går
klart før gull oftere enn der i alle epoker. Sølv har gått litt oftere samme vei kvarteret før, men det har gull selv også.

**Hvor ofte gir markedene riktig retning?** 60 minutter over 2 ATR:

|  | Riktig i de store, % | Når det sier opp, % | Når det sier ned, % | Atskilte bevegelser | **På alle starter, %** |
|---|---|---|---|---|---|
| Noten, siste 15 min | 52,1 / 54,4 / 51,7 / 52,6 | 49 / 54 / 53 / 43 | 55 / 54 / 50 / 63 | 1 208 / 1 467 / 863 / 347 | 50,1 / 49,9 / 49,5 / 50,3 |
| Noten klart først, gull står stille | 57,2 / 51,8 / 47,0 / 55,7 | 54 / 50 / 51 / 37 | 60 / 54 / 43 / 69 | 395 / 401 / 238 / 98 | 50,3 / 51,2 / 49,0 / 51,2 |
| Euroen, siste 15 min | 51,7 / 52,6 / 52,0 / 49,8 | 48 / 53 / 53 / 40 | 55 / 53 / 51 / 58 | 1 255 / 1 538 / 899 / 368 | 49,7 / 49,5 / 49,8 / 50,2 |
| Yenen, siste 15 min | – / 53,4 / 50,8 / 47,9 | – / 53 / 52 / 39 | – / 53 / 49 / 57 | 1 533 / 904 / 367 | – / 49,6 / 49,6 / 49,7 |
| Sølv, siste 15 min | – / 53,8 / 52,8 / 53,3 | – / 54 / 54 / 44 | – / 54 / 51 / 62 | 1 542 / 905 / 368 | – / 49,0 / 49,3 / 49,5 |
| Note og euro samme vei | 53,7 / 56,4 / 52,8 / 52,4 | 51 / 57 / 54 / 40 | 56 / 56 / 51 / 63 | 956 / 1 150 / 720 / 302 | 49,8 / 49,5 / 49,4 / 50,6 |
| **Note, yen og sølv samme vei** (bestillingens eksempel) | – / 58,1 / 53,0 / 55,2 | – / 58 / 54 / 48 | – / 58 / 52 / 62 | 1 092 / 672 / 237 | – / 49,0 / 48,9 / 49,9 |
| – klart | – / 63,0 / 53,3 / 56,0 | – / 63 / 55 / 48 | – / 63 / 51 / 63 | 715 / 476 / 142 | – / 48,8 / 48,3 / 50,1 |
| – mens gull står stille | – / 50,2 / 49,3 / 59,5 | – / 48 / 47 / 45 | – / 52 / 52 / 70 | 385 / 235 / 90 | – / 50,7 / 49,9 / 50,3 |
| Alle seks samme vei | – / 59,7 / 52,0 / 57,1 | – / 59 / 54 / 47 | – / 60 / 49 / 65 | 606 / 480 / 168 | – / 48,5 / 49,0 / 50,2 |
| Aksjer ned, siste time (hele timer) | 49,1 / 53,8 / 52,9 / 48,5 | 45 / 55 / 54 / 39 | 54 / 53 / 52 / 62 | 553 / 600 / 352 / 135 | 50,9 / 50,0 / 49,7 / 50,4 |
| Olje opp, siste time (hele timer) | 52,5 / 47,0 / 53,0 / 47,9 | 48 / 48 / 54 / 37 | 57 / 46 / 52 / 61 | 582 / 611 / 359 / 137 | 49,3 / 49,7 / 50,2 / 49,6 |
| Sølv, siste 4 timer (hele timer) | 56,7 / 55,2 / 55,9 / 58,1 | 53 / 56 / 57 / 44 | 59 / 55 / 55 / 68 | 575 / 606 / 350 / 133 | 48,5 / 49,5 / 49,7 / 49,7 |
| VIX opp siste dag | 56,0 / 50,8 / 52,1 / 52,5 | 52 / 52 / 54 / 42 | 59 / 50 / 51 / 65 | 578 / 615 / 358 / 138 | 50,4 / 49,5 / 49,8 / 50,2 |
| Realrenten ned siste dag | 46,8 / 50,6 / 44,4 / 42,0 | 42 / 51 / 45 / 32 | 51 / 50 / 44 / 55 | 528 / 547 / 335 / 128 | 50,0 / 50,3 / 49,1 / 49,6 |

**Er bevegelsene renere når alle drar sammen?** «Rett» er hvor stor del av veien som går samme vei (1 er en rett strek).

| 60 minutter over 2 ATR | Andel av de store, % | Rett | Gull fortsatte sin vei fra før, % |
|---|---|---|---|
| Note og euro gikk med gull siste 15 min | 13 / 18 / 22 / 14 | 0,60 / 0,61 / 0,61 / 0,66 | 63 / 62 / 55 / 53 |
| Gull gikk alene | 5 / 3 / 4 / 7 | 0,61 / 0,62 / 0,61 / 0,65 | 57 / 51 / 58 / 67 |
| De gikk mot gull | 4 / 2 / 3 / 6 | 0,60 / 0,63 / 0,61 / 0,66 | 59 / 48 / 58 / 68 |
| Note, yen og sølv med gull siste 15 min | – / 21 / 23 / 14 | – / 0,60 / 0,61 / 0,66 | – / 63 / 56 / 52 |
| Gull alene | – / 6 / 7 / 12 | – / 0,62 / 0,62 / 0,65 | – / 56 / 62 / 63 |
| Note, yen og sølv med gull **underveis** | – / 72 / 74 / 55 | – / 0,64 / 0,65 / 0,67 | – / – / – / – |
| Gull alene underveis | – / 7 / 9 / 17 | – / 0,61 / 0,62 / 0,66 | – / – / – / – |

- **Flere når markedene er enige:** når note og euro har gått klart samme vei siste time, kommer store bevegelser 1,9 / 2,1 / 2,4 / 2,2 ganger så ofte som ellers (1,1 / 1,2 / 1,2 / 1,4 mot samme klokkeslett). For note, yen og sølv er det – / 2,1 / 2,5 / 2,0.
- **Ikke renere:** bevegelsene er litt rettere når alle går sammen underveis, men ikke mer enn på markeder valgt av en mynt. Går gull alene før start, fortsetter det like ofte.

### Steg 4: Nyhetene, før og etter

|  | Slipp | Stor bevegelse timen før, % | Stor innen 1 time, % | Stor innen 2 timer, % | Gull steg timen før, % | Timen etter går samme vei som timen før, % | **Første 5 min peker riktig vei for neste time, %** | **… for neste to timer, %** |
|---|---|---|---|---|---|---|---|---|
| Alle fem kl. 08:30 | 228 / 330 / 173 / 80 | 6 / 4 / 1 / 2 | 26 / 22 / 29 / 14 | 40 / 29 / 41 / 24 | 46 / 48 / 44 / 48 | 52 / 50 / 46 / 45 | 48 / 44 / 52 / 52 | 50 / 50 / 51 / 48 |
| NFP | 48 / 71 / 35 / 16 | 8 / 3 / 0 / 0 | 66 / 39 / 43 / 31 | 81 / 49 / 57 / 62 | 38 / 39 / 37 / 44 | 49 / 38 / 46 / 62 | 49 / 42 / 46 / 56 | 53 / 56 / 54 / 56 |
| CPI | 49 / 70 / 36 / 17 | 4 / 1 / 3 / 0 | 12 / 27 / 50 / 12 | 22 / 34 / 64 / 6 | 43 / 54 / 47 / 53 | 57 / 46 / 47 / 41 | 47 / 41 / 53 / 47 | 49 / 49 / 47 / 41 |
| PPI | 49 / 72 / 36 / 17 | 8 / 7 / 0 / 12 | 16 / 15 / 19 / 0 | 37 / 21 / 22 / 12 | 53 / 50 / 44 / 29 | 53 / 54 / 58 / 41 | 54 / 50 / 58 / 53 | 50 / 49 / 50 / 65 |
| Detaljhandel | 49 / 71 / 36 / 18 | 6 / 6 / 0 / 0 | 20 / 23 / 14 / 0 | 29 / 30 / 28 / 17 | 49 / 49 / 42 / 39 | 43 / 54 / 44 / 33 | 53 / 55 / 42 / 61 | 47 / 51 / 42 / 39 |
| BNP | 49 / 70 / 36 / 17 | 6 / 3 / 0 / 0 | 16 / 13 / 19 / 24 | 33 / 16 / 31 / 24 | 51 / 44 / 47 / 76 | 55 / 53 / 42 / 47 | 39 / 34 / 61 / 47 | 49 / 44 / 64 / 47 |
| Fed | 24 / 47 / 24 / 12 | 0 / 0 / 0 / 0 | 46 / 53 / 43 / 42 | 48 / 64 / 65 / 58 | 54 / 57 / 38 / 50 | 46 / 45 / 52 / 17 | 67 / 57 / 48 / 58 | 74 / 57 / 61 / 50 |

Regnet fra fem minutter etter slippet. Det første svaret fra de andre markedene gjør det heller ikke bedre, målt på alle slipp uansett hvor langt gull gikk:

| Alle slipp | Riktig neste time, % | Riktig neste to timer, % | Slipp |
|---|---|---|---|
| Gull, første 5 min | 50,0 / 45,4 / 51,5 / 53,3 | 51,8 / 51,2 / 52,5 / 47,8 | 250 / 377 / 196 / 92 |
| Noten, første 5 min | 51,6 / 46,1 / 49,7 / 49,4 | 52,7 / 49,2 / 53,9 / 46,1 | 244 / 356 / 193 / 89 |
| Euroen, første 5 min | 49,6 / 44,3 / 49,5 / 48,9 | 49,4 / 53,9 / 51,5 / 47,8 | 250 / 375 / 196 / 92 |
| Alle tre samme vei | 50,6 / 44,5 / 50,3 / 51,5 | 51,9 / 52,0 / 52,8 / 47,0 | 162 / 256 / 161 / 66 |
| Note og euro enige, gull har ikke gått | 53,6 / 33,3 / 40,0 / 35,7 | 53,6 / 53,3 / 53,3 / 50,0 | 28 / 15 / 15 / 14 |
| Gull, første 15 min | 51,4 / 45,9 / 44,9 / 58,7 | 53,4 / 49,1 / 42,6 / 55,4 | 251 / 377 / 196 / 92 |
| Driften timen før fortsetter | 50,5 / 51,5 / 44,1 / 38,2 | 52,4 / 48,5 / 52,2 / 48,5 | 188 / 262 / 136 / 68 |

Til sammenligning kommer det en stor bevegelse innen en time etter 08:30 i 9 / 7 / 7 / 7 % av dagene uten slipp, og i 2 / 1 / 0 / 1 % etter 14:00.

Etter Fed har gull oftere fortsatt (se tabellen), men det er bare 107 møter på fire epoker. Det er for få til å prøve, og kan være flaks. `NEWS` ville bare fanget et tegn med rett i rundt 60 av 100 i alle epoker. En svakere
sammenheng kan finnes uten å bli funnet.

### Hva som mangler

Yen og sølv har ikke M5-stolper for 2011–2015, og aksjer og olje har det ikke i det hele tatt. Bestillingens eksempel med note, yen og sølv er derfor bare målt i tre epoker.

### Kontrollert etterpå

- **Regnet på nytt:** En uavhengig agent regnet de stabile tegnene, nyhetene, klokkeslettene, rekkefølgen og sammenhengen mellom markedene på nytt fra rådata med egen kode. Alle tallene ble like.
- **`FIRST_5M_AFTER_COMEX_OPEN` går så vidt gjennom:** score 1,56 mot et tak på 1,51, og kontrollens eget tak er 1,50. Det er det beste av 45 klokkeslett den prøvde. På alle starter er det over flaks bare i 2011–2015.
- **Noten foran gull:** Alle år samlet er det et lite spor av at noten går fem minutter foran (sammenheng 0,006). Det er sikkert mer enn flaks, men altfor lite til å bruke, og det er borte fra 2025.
- **«Ingen går først»** betyr at ingen gjør det klart oftere enn på markeder valgt av en mynt i alle epoker. Enkelte epoker ligger over, og i snitt ligger markedene 1–2 prosentpoeng over.
- **Avvik fra planen:** Planen sier at første start er 1. desember 2011. Koden tar hele uken, så 804 starter fra 27. november er med. Ingenting flytter seg mer enn 0,2 poeng.
- **Ikke kontrollert:** `HOURS`, `NEWS` og `WITH_MARKETS` som familier, `WHEN`, `CLEAN` og trærne.
