# Hvilken vei går gull minst 100 pips? Versjon 1

Bestilt 31. desember 2026. **Planen og kravet låses og legges på GitHub før modellene tunes på ekte svar.** Resultatet føres inn nederst, og
planen endres ikke etterpå.

## Bestillingen

Brukerens ord, 31. desember 2026:

- «Vi skal IKKE kjøpe/selge nå, vi skal finne markedsretning først … Vi må finne hvor markedet beveger seg mer enn 100 pips i retningen vi forventer.»
- «Vi kan godt gå litt i mot også, og det trenger ikke være nøyaktig 100 pips, men minimum 100 pips … da må vi tune en hver modell til sitt ytterste.»
- «Så lenge en bevegelse på 100 pips … det er gode bevegelser uten for mye støy. Vi kan godt ha litt Mae i starten …, men dette må vi kunne
  dokumentere. Og om markedet endret seg kraftig i 2022 kan vi f eks trene fra 2022 … Modellene må kunne tunes en og en til sitt ytterste og
  samkjøres på det nye oppsettet.»

Derfor måles bare retning her. Spread, kostnad og handel er ikke med, og et bestått krav godkjenner ingenting for handel.

## Bevegelsen

Én pip er 0,10 dollar, så 100 pips er 10 dollar. Fra åpningen av neste M5-stolpe ligger det en grense like langt over og under:

    avstand = det største av 10 dollar og 2 H1-ATR

- **Riktig:** Prisen når grensen i varselets retning før den andre grensen. **Galt:** Den andre nås først.
- **Verken eller:** Ingen av dem nås innen fem handelsdøgn (1 380 stolper), eller begge nås i samme stolpe. Det teller som en halv.
- **Hvorfor 2 H1-ATR i tillegg:** 10 dollar var 3–4 H1-ATR i 2016–2019, rundt 2 i 2020–2023 og bare 0,46 i første halvår 2026. Da gikk gull 10 dollar
  på en halvtime, og det er støy. Med regelen er bevegelsen alltid minst 100 pips, og større når gull svinger mye. 20 bps er det samme som 100 pips
  bare når gull står i 5 000. I 2022 var 100 pips omtrent 55 bps.
- **Hvor langt det er i praksis:** Midterste avstand var 100 pips i 2022 og 2023, 117 i 2024, 202 i 2025 og 435 i første halvår 2026. Det tok vanligvis
  7–12 timer med åpent marked.
- **Prisen kan gå imot, men ikke like langt som bevegelsen selv.** I 2026 betyr det opptil rundt 435 pips imot, og det er ikke litt. Derfor måles det for alle
  riktige varsler hvor langt prisen går imot før den får rett. Vi viser også hvor mange som får rett hvis prisen bare får gå halvparten så langt imot.

## Modellene

De fire fagfeltene fra `gx1/features/connected.py`, med de samme feltene som før: struktur (20), prisform (18), trend (6), regime og makro (15).
Trenden får to felt til, gullets egen bevegelse over 5 og 20 døgn, fordi 100 pips kan ta et døgn. En kontroll ser alle 61.
I regime og makro er det bare statsnoten (to felt) som peker opp eller ned. De andre sier når den teller, og det kan bare trærne bruke.

Hvert fagfelt får tre slags modeller, som tunes hver for seg:

| Slag | Lærer | Innstillinger som prøves |
|---|---|---:|
| Logistisk regresjon | opp eller ned, der store bevegelser teller mer | 48 |
| LightGBM | hvor langt prisen drar på 4 og 12 timer, stoppet ved 2 H1-ATR | 192 |
| CatBoost | det samme | 192 |

- **Hvorfor ikke lære selve kappløpet mot grensen:** Svaret er da bare +2 eller −2 H1-ATR, og det har omtrent dobbelt så mye støy. Bevegelsen underveis spør om
  det samme med mindre støy.
- **Trærne stoppes ikke lenger på tre måneder.** I de lagrede kjøringene på fire timer hadde minst ett av de to treslagene under fem trær i 27–44 % av rundene.
  Tre måneder er for lite til å avgjøre det. Nå er antall trær en innstilling som tunes på flere år.
- **Historikken tunes også.** Hvert oppsett prøves med fire lengder: alt siden 2010 og de siste åtte, fem og tre årene.

## Hjelper eller skader de gamle årene?

Vi viser de tolv modellene samkjørt når de bare lærer av de tre siste årene (`THREE_YEARS`), og når de lærer av alt siden 2010 (`SINCE_2010`). En modell som bare er
trent fra 2022, kan først prøves på 2025 og første halvår 2026. Halvannet år er for kort til å avgjøre noe alene, så dette er en pekepinn og ikke en dom.

## Tuningen

1. Alle innstillingene trekkes én gang, før noe svar er sett. De er like for alle fagfelt og år.
2. Hver innstilling trenes på nytt for hvert år fra 2013 til 2026, bare på det som kom før året, med 1 428 tomme stolper imellom. Slik får hver
   innstilling et varsel for hvert år som er laget uten å kjenne året.
3. For hvert prøveår velges de fem innstillingene som fulgte bevegelsen best **de fem årene før** (2016 og 2017 har bare tre og fire år å velge på). Snittet av dem
   brukes, for den aller beste er ofte bare heldig. De 1 428 siste stolpene i hvert år teller ikke når vi velger, for svarene deres går inn i neste år.
4. **Samkjøringen:** De tolv modellene (fire fagfelt, tre slag) teller så mye som de har vist de fem årene før. En modell som ikke har vist noe, teller ikke med. Har ingen
   vist noe, teller alle likt. Vekten er den midterste innstillingens samsvar med bevegelsen, og ikke den bestes, så flaks i tuningen gir ikke vekt.
5. **De 10 % sikreste** er de som ligger over grensen som ville gitt 10 % de tre månedene før. Grensen settes på nytt hver måned, bare av varslene selv og
   aldri av svarene. Andelen vil derfor svinge litt: mellom 9 og 13 % i året for den samkjørte i øvelsene.

Ingen svar fra prøveåret eller senere brukes til å velge noe. Selve feltlisten ble låst tidligere, blant annet ved å se på feltenes verdier i 2015–2017 og 2022–2024, men
aldri på svarene.

## Kravet

Dommeren er `gx1/judge/right_way.py`. For hvert varsel, i prosentpoeng:

    poeng = andelen riktige (verken eller teller halvt) − det flaks gir

**Flaks** er det samme varselet på et tilfeldig tidspunkt de neste tolv månedene. Stiger gull, får kjøp altså ingenting for det. Vi bruker ikke kalenderåret, for det
inneholder også tiden før varselet. På oppdiktede bånd der fortiden ikke sier noe, ga det 1,0–1,6 poeng gratis til modeller som varsler mot de siste ukene og månedene,
og trakk like mye fra dem som følger dem. Med de neste tolv månedene er 0,2–0,4 poeng igjen.

**`POINTS_THE_WAY`, for januar 2022 til juni 2026, krever alt dette:**

1. Snittet er over 0, og intervallet ligger helt over 0. Det lages ved å trekke blokker på fire hele uker 4 000 ganger.
2. Både kjøpene alene og salgene alene ligger over 0, og hver side er minst en tidel av varslene. Å bare kjøpe når gull stiger, er ikke retning.
3. Hele perioden er prøvd (ingen hull over sju døgn, og 99,9 % av stolpene er med), med varsler hvert år som til sammen veier minst 30 uker.

**Prøvene:**

- **Hovedprøven er de tolv modellene samkjørt** (`JOINED`), med 95 %. Den alene avgjør kjøringen.
- **Fem prøver til:** hvert av de fire fagfeltene alene og kontrollen med alle feltene, med 99 %, siden fem prøver gir fem sjanser til flaks. Stryker hovedprøven mens
  en av disse består, er kjøringen strøket. Den ene føres som et spor, låses uendret og følges på priser fra 1. januar 2027.
- 2016–2021 vises ved siden av etter samme regel (`HELD_BEFORE_2022`), men avgjør ikke. Det er vårt valg, siden markedet kan ha endret seg i 2022. Kravet er mildere
  enn i regel 5, som krever begge periodene. Ren flaks består hovedprøven i 2–4 av 100 tilfeller.

**Et eget spørsmål er når bevegelsen kommer** (`KNOWS_WHEN`): Hvor sannsynlig er det at grensen nås, opp eller ned, innen åtte timer? Svaret må være sikkert bedre enn en
tabell over klokkeslett og avstand. Det må også love minst 50 % for minst én av hundre stolper, og da må det skje minst halvparten av gangene. Kravet gjelder begge
periodene. Svaret endrer aldri et retningsvarsel.

Vist ved siden av, uten å avgjøre noe: hvert år, de 5 % sikreste, alle tolv med lik vekt, 100 pips uten kravet om 2 H1-ATR, hvor langt prisen går imot, tre år
mot alt siden 2010, og den lagrede `close_model` på de samme stolpene. Målingen kjøres én gang.

## Hva svaret betyr

- **Består den**, er den ikke bevist. Årene er brukt mange ganger, og målet på 2 H1-ATR ble valgt etter at vi så de gamle varslene målt slik. Da låses den uendret og følges på
  priser fra 1. januar 2027.
- **Stryker den**, endres ikke innstillinger, felt eller nivå på de samme årene for å få et bedre tall.
- **Hva som er realistisk:** Et godt svar er rundt 53–56 % riktige, ikke 70 %. Usikkerheten fra 2022 er rundt 2 prosentpoeng.
- **Et stryk er ikke bevis for at det ikke er noe der.** En samkjøring som i virkeligheten er 4 poeng bedre enn flaks, består omtrent annenhver gang når varslene varer noen timer,
  og omtrent hver fjerde gang når de varer et døgn. For de fem prøvene med 99 % er det omtrent hver fjerde gang i beste fall.

## Slik kjøres den

```
bash scripts/gx1_capped_run.sh --class producer --mem 16G -- .venv/bin/python -m gx1.models.hundred_pips --out NY_MAPPE --workers 8
```

## Kontroller før kjøringen

Ingen av dem så hvordan et varsel gjorde det mot et ekte svar.

- **Fire uavhengige kontroller** av lekkasje, dommer, opplegg og tester. De fant disse feilene, som er rettet:
  - Karakteren som velger innstillinger for et år, brukte bevegelser som gikk 12 timer inn i det samme året.
  - Flaks ble regnet fra kalenderåret, som også inneholder tiden før varselet.
  - Grensen for de 10 % sikreste ble satt én gang i året. I en testverden ga den samkjørte modellen da ingen varsler i to av årene.
  - Hver historikklengde fikk sine egne trær, så lengdene kunne ikke sammenlignes.
- **Fasiten og dommeren er skrevet på nytt uavhengig** ut fra teksten og sammenlignet på 13 128 ekte stolper. Det eneste avviket var 16 stolper der begge grensene ligger i samme
  stolpe. Der er bevegelsen satt til 0.
- **Øvelse med oppdiktede svar på de ekte feltene**, med fire innstillinger per slag: Med ren støy ga den samkjørte −0,8 poeng [−4,5, +3,1] og strøk. Med et innlagt
  mønster ga den +8,4 poeng [+5,1, +11,7] og besto. Disse tallene er fra grensen på tolv måneder. Med tre måneder ble de 0,0 og +8,5.
- **Testene:** 48 tester. Den første utgaven fanget 62 av 129 innplantede feil. To av resten endret ingenting, og for de andre 65 er det skrevet egne tester. Etter
  rettelsene ble 20 nye feil plantet i den endrede koden, og alle fanges.
