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
