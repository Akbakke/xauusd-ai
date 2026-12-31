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

## Resultat

Kjørt én gang, 31. desember 2026 kl. 10.38–11.50, etter at planen var låst i commit `47c73198e`. Mappen er `HUNDRED_PIPS_V1_20261231_001`.

**Hovedprøven består, men så vidt.** 96 % av varslene peker samme vei som gull gikk det siste døgnet, og regelen «følg det siste døgnet» gir like mye på de samme
stolpene. Modellen er altså ikke vist å kunne mer om retningen enn det. Men stolpene er det modellen som har valgt. På alle stolper gir regelen bare +0,7 [−0,7, +2,2].
Ingen av de fem sideprøvene består, og 2016–2021 støtter ikke svaret.

De 10 % sikreste varslene, i prosentpoeng bedre enn flaks. Intervallene er på 95 %.

| Modell | 2022–juni 2026 | Riktig vei | Kjøp / salg | 2016–2021 |
|---|---:|---:|---:|---:|
| **Samkjørt (hovedprøven)** | **+3,4 [+0,2, +6,4]** | 53,4 % | +5,4 / +1,0 | +1,2 [−2,4, +4,7] |
| Lik vekt | +3,4 [−0,3, +6,9] | 53,3 % | +4,9 / +1,4 | +1,2 [−2,5, +5,0] |
| Struktur | +2,0 [−2,5, +6,4] | 52,0 % | +3,8 / −0,6 | −1,2 [−5,0, +2,6] |
| Prisform | +2,4 [−1,6, +6,6] | 52,5 % | +3,1 / +1,6 | +2,7 [−0,3, +5,7] |
| Trend | +2,5 [−3,0, +7,7] | 53,0 % | +2,3 / +3,0 | −0,4 [−5,4, +4,3] |
| Regime og makro | +0,0 [−2,3, +2,3] | 50,1 % | +1,6 / −1,4 | +1,6 [−0,5, +3,8] |
| Alle feltene samlet (kontroll) | +2,7 [−1,4, +6,7] | 52,6 % | +3,4 / +1,7 | +0,9 [−2,6, +4,2] |
| Bare de tre siste årene | +2,8 [−0,6, +6,0] | 52,6 % | +4,9 / +0,0 | +2,1 [−1,3, +5,3] |
| Alt siden 2010 | +3,8 [+0,4, +7,0] | 53,6 % | +5,5 / +1,6 | +1,4 [−2,1, +4,8] |
| `close_model` på de samme stolpene | +3,5 [−0,1, +7,2] | 54,3 % | +4,1 / +1,3 | +0,2 [−4,3, +4,8] |

De fem sideprøvene krever 99 %, og med det er intervallene enda bredere.

### Svarene

1. **Kravet er oppfylt, med nesten ingen margin.** 53,4 % av varslene fikk rett, mot 50,0 % ved flaks. Uten den ene beste uken er det +3,0 [−0,2, +6,0], og uten både den
   beste og den verste +3,4.
2. **Retningen er trenden.** På de samme stolpene gir «følg det siste døgnet» +3,5 [+0,4, +6,5], og modellen minus regelen er −0,1 [−0,7, +0,6].
3. **Det modellen kan ha lagt til, er valget av tidspunkt.** Regelen gir 3,1 poeng mer på stolpene modellen valgte enn på resten [+0,5, +5,7]. Men modellen velger gjerne
   stolper etter store døgnbevegelser. Mot like store døgnbevegelser ellers i året er forskjellen +2,0 [−0,4, +4,4] og ikke sikker, og i 2016–2021 er den −0,1.
4. **Nesten alt kommer fra 2025 og første halvår 2026:** +7,9 poeng. 2022–2024 gir +0,7 [−3,6, +4,9]. Året for året: +0,7 i 2022, +3,7 i 2023, −2,2 i 2024,
   +7,2 i 2025 og +9,3 i 2026. Før det: +3,2 i 2016, +1,3 i 2017, +0,5 i 2018, −2,1 i 2019, +7,1 i 2020 og −2,3 i 2021.
5. **Salgene er ikke vist å virke.** De gir +1,0 [−4,1, +5,4]. I 2025 og første halvår 2026, der nesten alt kommer fra, ga kjøpene +12,2 og salgene −1,3. Kravet spør bare om
   snittet er over 0.
6. **Alltid kjøp fikk rett like ofte.** På de samme stolpene ga det 54,1 %, fordi gull steg. Forskjellen er −0,7 [−4,8, +3,6]. Trekkes flaks fra begge, ligger modellen 0,8 poeng
   foran [−3,2, +5,1]. Det er heller ikke sikkert.
7. **Samkjøringen er ikke vist å hjelpe.** Mot lik vekt er den +0,0 [−1,9, +1,9]. Mot kontrollen, de samme tre slagene med alle feltene samlet, er den +0,7 [−1,9, +3,6]. De tolv
   nye modellene er heller ikke bedre enn den gamle `close_model`: −0,0 [−3,9, +3,7].
8. **De gamle årene er ikke vist å skade.** Bare de tre siste årene minus alt siden 2010 er −1,1 [−4,5, +2,5]. I 2025, der de tre siste årene er 2022–2024, ga tre år +3,1 og alt
   siden 2010 +10,6. I første halvår 2026 var det omvendt, +12,4 mot +8,4. Det er ikke avgjort.
9. **De 5 % sikreste** gir +4,2 [+0,8, +7,4], med +4,6 for kjøp og +3,5 for salg. I 2016–2021 gir de +1,5 [−2,9, +6,0].
10. **Uten kravet om 2 H1-ATR**, altså nøyaktig 100 pips, er svaret +2,1 [−0,7, +4,8].

### Hvor langt prisen går imot

Den samkjørte modellen, 2022–juni 2026, i pips før prisen når målet. Målt på midtprisen, uten spread. De tre siste kolonnene gjelder bare varslene som fikk rett, og det vet
ingen på forhånd.

| År | Avstand til målet, midterste av alle varsler | Imot, midterste av de riktige | Imot, tre av fire riktige under | Imot, ni av ti riktige under |
|---|---:|---:|---:|---:|
| 2022 | 100 | 40 | 63 | 88 |
| 2023 | 100 | 32 | 64 | 85 |
| 2024 | 124 | 37 | 66 | 98 |
| 2025 | 203 | 64 | 112 | 169 |
| Første halvår 2026 | 446 | 123 | 230 | 370 |
| Hele perioden | 125 | 48 | 88 | 145 |

- **Alle varslene, også de som tok feil:** Det midterste gikk 105 pips imot, og 315 i første halvår 2026.
- **Noe imot er det vanlige.** 49 % av de riktige varslene gikk først minst 50 pips imot, og 20 % minst 100 pips.
- **Det verste kommer ofte tidlig, men ikke alltid.** Hos halvparten av de riktige varslene kom det innen 1,6 timer, og hos én av fire først etter 5,8 timer eller mer. Halvparten av
  bevegelsene var ferdige innen 8,4 timer.
- **Prisen går like langt imot som ved flaks.** Riktige varsler gikk vanligvis 32 % av avstanden imot. Det gjør også en tilfeldig stolpe som får rett samme vei.
- **Får prisen bare gå halvparten så langt imot,** får 36,7 % rett mot 34,2 % ved flaks. Forskjellen er +2,5 [−0,4, +5,2] og ikke sikker.
- **Planen sier «opptil rundt 435 pips imot» i 2026.** Det er den midterste avstanden og ikke et tak. Varsler som tok feil, gikk vanligvis 528 pips imot i 2026, og én av ti over 1 070.

### Når bevegelsen kommer

`KNOWS_WHEN` består i begge periodene. Når modellen lover minst 50 % sjanse for at grensen nås innen åtte timer, skjer det i 68 % av tilfellene fra 2022. Men det meste er
klokken og avstanden, og en enkel tabell over de to ville også holdt løftet (67 %). Modellen skiller litt bedre enn tabellen (0,739 mot 0,713, der 0,5 er gjetting). I 2026 er den svak:
0,593, og bommen er større enn om den hadde sagt det samme tallet hele tiden. Den sier ingenting om opp eller ned, og retningen ble ikke bedre når den lovet bevegelse.

### Etterprøving

- **Regnestykket stemmer.** ATR, fasit og dommer ble skrevet på nytt, og alle 3 238 tall som ble sammenlignet, er like.
- **Varslene stemmer.** Den samkjørte modellen ble bygget på nytt for 2022–juni 2026, med prosjektets egne felt. Alle 318 630 stolpene fikk samme svar. Sideprøvene og 2016–2021 er ikke
  bygget på nytt.
- **Ingen bruk av framtiden funnet.** Feltene ble like da prisene ble kuttet på 456 tidspunkter i 2025–2026. Da fasiten fra og med 2022, 2025 og 2026 ble laget av omstokkede priser, mens
  feltene var de samme, ble varslene for de samme årene uendret. Modellen har altså ikke sett svarene på forhånd.
- **Ren flaks består kravet i 3–6 av 100 tilfeller.** Varslene ble flyttet i tid, fikk tilfeldig fortegn eller ble stokket om. Det er omtrent så sjeldent som et krav på 95 %
  tilsier, og ikke sjeldnere.
- **Årene er brukt mange ganger.** Prosjektet har stilt godt over hundre spørsmål til dem før. En tidligere modell besto alle kravene sine på brukte år og fikk så bare 45,5 % rett på nye
  priser i juli–desember 2026.
- **Svaret avhenger av hvordan ukene deles.** Nedre grense er +0,2 med blokkene i planen, men mellom −0,5 og +0,8 med andre lengder og startuker. 17 av 28 inndelinger holder
  seg over 0.
- **Svaret avhenger av hva flaks er.** Med kalenderåret i stedet for de neste tolv månedene blir det +2,6 [−0,5, +5,6]. Planen forklarer hvorfor vi ikke bruker det.
- **32 448 varsler er få hendelser.** De er verdt omtrent 1 000 uavhengige kast. Bare det første varselet hver dag gir +5,0 [+1,5, +8,7], og det taler for modellen. Bare det første i hver
  rekke av varsler gir +0,8 [−2,7, +4,4], og det taler imot.

**Gjort etter at svaret var kjent, og ikke med i planen:** sammenligningen med det siste døgnet, delingen i 2022–2024 og 2025–2026, intervallet for salgene alene, svaret uten enkelte
uker, det første varselet hver dag, andre inndelinger av ukene og flaks fra kalenderåret. De beskriver svaret og er ikke egne prøver.

### Hva det betyr

- **Det er et spor, ikke et bevis.** På stolpene modellen valgte, fortsatte gull oftere samme vei som det siste døgnet, særlig oppover og særlig fra 2025. Ingenting er godkjent for handel.
- **Oppskriften låses slik den er.** Felt, innstillinger og nivå justeres ikke på de samme årene, og planen kjøres ikke på nytt. De trente modellene er ikke lagret. De lages på nytt med
  den låste koden når oppskriften skal følges.
- **Nye priser gir svar sakte.** Er modellen i virkeligheten 3,4 poeng bedre enn flaks, tar det rundt fire år med nye priser før den består i halvparten av tilfellene. Er den
  8 poeng bedre, som i 2025 og 2026, tar det under ett år. Dette er et anslag.
- **Ikke bestemt:** Oppfølgingen kan ikke starte uendret 1. januar 2027. Oppskriften trenger høsten 2026, som er forseglet: Feltene ser opptil fire måneder bakover, grensen for de 10 %
  sikreste bruker varslene fra de tre siste månedene, og modellene trenes på nytt hvert år på alt som kom før. Regel 1 og koden stopper i dag også prisene fra 2027. Hvordan den skal følges,
  må låses før første varsel leses.
- **Mulig neste spørsmål:** De 10 % største døgnbevegelsene alene, uten modell, gir +4,2 fra 2022 og +3,9 til +5,6 i 2016–2021, etter hvordan bevegelsen måles. Bare ett av de
  fire intervallene ligger over 0. Dette ble funnet blant flere regler etter at svaret var kjent, og må prøves på priser det ikke er funnet på.
  **Prøvd samme dag, og regelen holdt ikke:** [LARGE_DAYS_V1](LARGE_DAYS_V1.md).
