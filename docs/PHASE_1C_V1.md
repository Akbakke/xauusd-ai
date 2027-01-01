# Hvordan beveger gull seg rundt slipp, åpninger og brudd, og over dager? PHASE_1C_V1

Bestilt 1. januar 2027. Den samler Fase 1B (utslag rundt slipp og åpninger) og Fase 1C (tre spor og en sjekk av klokkene). **Planen låses og legges på GitHub før noe svar er lest.** Resultatet føres inn nederst, og planen endres ikke etterpå.

## Bestillingen

Letingen etter en retnings-spåkule på M5 og H1 er avsluttet. Før noen modell trenes på nytt, kartlegges fire ting i én samlet analyse:

| Del | Spørsmål | Kode |
|---|---|---|
| 0 | Går klokkene i gullfilene, kalenderen og statsnoten likt? | `clock_check_v1.py` |
| 1 | Hvor store er bevegelsene etter slipp og åpninger, og hvilken form har de? | `range_anatomy_v1.py` |
| 2 | Hvor langt løper gull hver vei etter et brudd av gårsdagen eller de siste 12 timene, og hvilken vei først? | `break_race_v1.py` |
| 3 | Sier renter, andre markeder eller gulls egen trend hvilken vei gull går de neste 1, 3 og 5 dagene? | `multi_day_v1.py` |

**Ingen handel, ordre, stopp, mål, størrelse, spread eller penger.** Grensene i del 2 (+1,5 og −0,5) er målestreker, ikke mål og stopp. Hovedvekten ligger på **2022–2024 og 2025–30. juni 2026**, og 2011–2021 er en historisk
referanse. Ingen priser fra 1. juli 2026 eller senere leses.

**Det vi vet fra før:** Disse årene er brukt mange ganger. Steg 1 viste at store bevegelser kommer 07–11 i New York og rundt slipp. Steg 2 viste at brudd med trenden treffer 46–52 % etter 60 og 120 minutter. Kalenderen er sjekket mot
gullprisen en gang før. Alt under er derfor en kartlegging, ikke et bevis på nye priser.

## Felles regler

- **H1-ATR** er snittet av de siste 14 timenes utslag (Wilder). Den siste timen som var lukket da vinduet startet, er den nyeste som er med. 1,0 er altså omtrent en vanlig time.
- **Klokken** er New York-tid med sommertid, slik bestillingen sier. Noen uker i året er London fire timer foran New York i stedet for fem. Derfor vises London-åpningen, PM-fix og London-slutt også etter klokken i London (`_BY_LONDON`).
- **Epokene** vises alltid hver for seg. Filene i del 1 og 2 har også en rad for de to nye sammen (`2022-2026H1`). Den gir aldri noen dom.
- **Uten slipp** betyr at ingen av de seks i kalenderen kom fra en time før start til to timer etter.
- **Kalenderen har bare seks slags tall.** Jobbkrav (torsdager 08:30), PCE og ISM (10:00) er ikke med. For slipp blir forskjellene derfor litt for små, siden slike tall ligger i det vanlige. For COMEX, aksjeåpningen, PM-fix og brudd i New York blir de litt for
  store, for der ligger tallene inne i vinduet. Fed er med fra 2013, så Fed-dagene i 2011 og 2012 teller som dager uten slipp.
- **Usikkerhet:** en uke er én observasjon. For andeler av slipp er hvert slipp én. For andeler av brudd brukes det bredeste av de to. I del 3 er fire uker én, siden dagene ligger oppå hverandre.
  Mot mynten er usikkerheten hvor mye svaret svinger i 300 myntkast over de samme vinduene.
- **`CLEAR`:** 95 %-intervallet ligger på samme side i **både** 2022–2024 og 2025–juni 2026. Det gis ikke for færre enn 10 tilfeller.
- **Mynten (`COIN`):** de samme vinduene der hver M5-stolpe er like stor som den var, men en mynt velger om den gikk opp eller ned. Det viser hva størrelsen på stolpene gir av seg selv.
- `low` og `high` i filene er alltid intervallet for forskjellen (`gap`).
- Hovedspørsmålene er satt på forhånd (`MAIN`). Resten av tallene vises, men gir ingen dom.

**To slags spørsmål.** «Mot det vanlige» viser om noe er større eller skjer oftere enn ellers. Det kan komme av større stolper alene. Bare «mot mynten» og «mot speilet» (del 2) viser om **formen** eller **nivået** betyr noe.

## Del 0: klokkene

- **Slipp:** utslaget i hver ettminutts stolpe fra 90 minutter før til 90 minutter etter hvert slipp, delt på det midterste i samme tidsrom. Profilen er det midterste over alle slippene.
- **Hopp:** det største av de to første minuttene delt på snittet av de ti før. Det regnes ved T, en time før og en time etter. `away` er andelen slipp der hoppet en time unna er mer enn dobbelt så stort som det ved T.
- **Noten:** femminutters bevegelser i gull og `USB10Y_USD` fra 30 minutter før til 60 minutter etter slipp. Samvariasjonen regnes i samme stolpe og med noten forskjøvet opptil en time hver vei. Noten finnes bare i femminutter. Prøven
  avslører en feil på rundt tre minutter eller mer, men ikke på ett eller to. Samvariasjonen i stolpene rett før og rett etter vises derfor også.
- **Årstider:** sommer, vinter og ukene der bare én av byene har sommertid.

**Bestått (`PASSED`)** når alt dette stemmer:

1. Fra 75 minutter før til 29 etter er profilen høyest i minutt 0 eller 1, og M5-profilen i stolpen ved T. Hoppet ved T er minst 1,5 ganger det en time unna. Det gjelder KPI, jobbtall og Fed i hver epoke, og alle seks samlet i hver årstid.
   Grensen på 29 minutter er satt fordi Fed har pressekonferanse etter 30.
2. `away` er høyst en tredel pluss én standardfeil (48 % ved 17 slipp, 41 % ved 36, 37 % ved 130). Det gjelder hvert slag slipp i hver epoke, hver årstid i hver epoke og hvert år, der det er minst 8 slipp. For 08:30 er timen etter
   aksjeåpningen, så små slipp kan ha et like stort hopp der.
3. Gull og noten går mest likt i samme stolpe, i hver epoke, hver årstid og begge notefilene (de er skjøtt 1. oktober 2015).
4. Gull var åpent ved minst 97 % av slippene.

**Stryker del 0, stopper kjøringen før del 1–3 er regnet.** Da leses bare klokketabellene. Årsaken føres inn her før noe kjøres på nytt i en ny mappe.

Ettminutts stolper leses bare her. De brukes aldri til retning. Delen forteller når utslaget er størst, ikke hvor stort det er. En feil i noten som bare varer en vinter, blir ikke sett.

## Del 1: slipp og åpninger

**Start:** `P0` er åpningen av M5-stolpen som begynner i slipp-minuttet eller ved åpningen. Vinduene er 15, 60 og 120 minutter. En start teller bare når stolpen før, de to første og den siste i hvert vindu finnes, og høyst
to av de 24 mangler. Radene gjelder derfor de samme dagene.

| Navn | Hva det er, i H1-ATR |
|---|---|
| Totalt utslag (`total`) | høyeste minus laveste |
| Dominerende / motsatt (`dominant`, `opposite`) | den lengste og den korteste av de to veiene fra `P0` |
| Whipsaw | mer enn 0,5 **begge** veier fra `P0` |
| Netto (`net`) | avstanden fra `P0` når vinduet er over |
| Holdt (`held`) | netto delt på dominerende, slik bestillingen sier |
| Holdt med fortegn (`kept`) | det samme, men under 0 når gull endte på den andre siden. Det er hovedtallet, for uten fortegn ser en full vending ut som om bevegelsen holdt |
| Etter 5 minutter (`after5`) | det samme fra `P5` til T+60. `P5` er åpningen av den andre stolpen. Sparket (`kick`) er avstanden fra `P0` til `P5` |
| Tilbake (`back`) | etter `P5` har prisen vært på den andre siden av `P0`. Hovedtallet gjelder spark over 0,5, for små spark krysser nesten alltid |

**Hva som vises:** median og øvre fjerdedel (75-persentil) av hver størrelse, og andelen over 1,5 og 2,0. Mot det vanlige er en størrelse **median delt på median** («ganger det vanlige»). Holdt er median minus median, og andelene er
prosentpoeng.

- **Slipp:** KPI, jobbtall, Fed, PPI, detaljsalg og BNP. Flere tall kommer ofte samtidig. Rader med `_ALONE` har bare dem som kom alene. `ANY_0830` er alle 08:30 samlet.
- **Åpninger uten slipp:** London 03:00, COMEX 08:00 og 08:20, aksjer 09:30, PM-fix 10:00 og London-slutt 11:00. Vinduene ligger delvis oppå hverandre. Rader med `_NO_RELEASE_ALL_DAY` har bare dager helt uten slipp. Rader med `_QUIET` er
  uten torsdager og uten de fem første ukedagene i måneden, der jobbkrav og ISM kommer.
- **Det vanlige for slipp** er samme klokkeslett på dager uten slipp (`CLOCK_0830`, `CLOCK_1400`).
- **Det vanlige for åpninger** er vanlige timer (`ORDINARY`): hver hele og halve time der verken en åpning eller et slipp kom fra en time før til to timer etter. Det er 18:30–01:00, 04:30–06:00 og 12:30–15:00. I stedet for å trekke
  tilfeldige timer brukes alle, som gir det samme med mindre støy. Tre av fem er asiatisk tid, som er rolig, så de tre delene vises også hver for seg.

**Hovedspørsmål (78):**

| | Mot det vanlige | Mot mynten |
|---|---|---|
| Seks slag slipp | Totalt utslag 60 min og etter 5 min, whipsaw, holdt med fortegn, tilbake | Whipsaw, holdt med fortegn, tilbake |
| Seks åpninger | Totalt utslag 60 min, whipsaw, holdt med fortegn | Whipsaw, holdt med fortegn |

**Tolv slipp er ikke med.** Åtte av dem kom på helligdager da gull var stengt: jobbtall 3.4.2015, 2.4.2021, 7.4.2023 og 3.4.2026, KPI 14.4.2017 (med detaljsalg) og 10.4.2020, og BNP 25.3.2016. For fire mangler prisfilen stolper i vinduet:
jobbtall 6.4.2012 (langfredag), Fed 31.7.2013 og 4.5.2022 og KPI 13.10.2022. De to i 2022 mangler fordi prisene ble borte etter slippet. Det kan ha vært store bevegelser, og ettminuttsfilen har de samme hullene.
**Hvilken vei som er dominerende, vet vi først når vinduet er over.** Ingenting her sier hvilken vei gull kommer til å gå.

## Del 2: brudd

- **Brudd:** en M5-stolpe lukker utenfor nivået. Gårsdagen er den siste hele handelsdagen (17:00–17:00), og en av de tre lukkene før var på innsiden. 12 timer er de 144 stolpene før. Ingen av de 12 stolpene før brøt samme vei. Bare det
  første hver vei i hvert vindu teller, blant stolpene som er uten slipp. En dag med slipp 08:30 kan altså ha brudd etter 09:30. `P` er den lukkekursen.
- **Vinduer:** London 03:00–05:00 og New York 08:00–10:30, New York-tid, uten slipp.
- **Løpet** de neste 60 og 120 minuttene, i H1-ATR fra `P`. Fram er den veien bruddet gikk:

| Navn | Hva som skjer |
|---|---|
| `RAN` | 1,5 fram **før** 0,5 imot. Bestillingens «rene utbrudd» |
| `RAN_LATE` | først 0,5 imot, og så 1,5 fram før 1,5 imot. Ristet ut først, og så riktig |
| `HUNT` | først 0,5 imot, og så 1,5 imot før 1,5 fram. Bestillingens «falske brudd» |
| `FELL_BACK` | først 0,5 imot, og så ingen av endene i tide |
| `STILL` | ingenting av dette i tide. De fem til hit er alt som kan skje |
| `MIRROR` | 1,5 imot før 0,5 fram. Det samme løpet som `RAN`, bare den andre veien |
| `WENT_ON` | 1,5 fram før 1,5 imot, altså `RAN` og `RAN_LATE` sammen. Det samme løpet som `HUNT`, bare den andre veien. Når én stolpe når 1,5 begge veier, teller bruddet både som `HUNT` og `WENT_ON`, så de behandles likt |
| `HUNT_FAR` | som `HUNT`, men 2,0 imot, altså 1,5 videre fra der det snudde |
| MFE og MAE | lengst fram og lengst imot. `FURTHER` er andelen som gikk lengst fram |
| `ENDED` | hvor langt fram vinduet endte, under 0 når det endte imot. Snittet er 0 når bruddet ikke betyr noe |

- Når en stolpe når begge strekene, vet vi ikke hvilken som kom først. Da teller den som imot først, både her og i alt det sammenlignes med.
- **`HUNT` og `RAN` kan ikke sammenlignes direkte.** `HUNT` tåler at prisen svinger 1,5 den andre veien. `RAN` tåler bare 0,5. Derfor er `HUNT` vanligere også når det ikke er noe der.
- **Speilet er den rette prøven.** `RAN` holdes mot `MIRROR`, og `HUNT` mot `WENT_ON`, på de samme bruddene. Betyr bruddet ingenting, er de to like vanlige, uansett hvor store
  stolpene er, så lenge de er like store på begge sider av nivået. Er de større utenfor enn innenfor, blir `RAN` og `WENT_ON` vanligere uten at prisen heller noen vei. Derfor leses de sammen med `ENDED`, som da fortsatt er 0 i snitt.
- **Kontroll-timene** er de samme vanlige timene som i del 1 (`ORDINARY`), der hver start teller som et brudd begge veier. **De er roligere enn London og New York, og stolpene er store rett etter et brudd. Derfor ventes både `RAN` og `HUNT` å
  være vanligere etter brudd, også om nivået ikke betyr noe.** `SAME_CLOCK` er alle stolpene i samme vindu. I svarene teller hver halvtime like mye som blant bruddene, mens raden i `BREAKS.csv` er uvektet.
- Brudd opp (`HIGH`) og ned (`LOW`) vises også hver for seg. Rader med `_TOUCH` har brudd der stolpen bare har handlet utenfor nivået. For gårsdagen må da ingen av de
  tre stolpene før ha handlet utenfor, og en stolpe som er utenfor på begge sider, teller ikke. Alle bruddene ligger i `BREAKS_WINDOWS.csv.gz`.

**Hovedspørsmål (48):** to nivåer × to vinduer × 60 og 120 minutter: `RAN` og `HUNT`, hver mot kontroll-timene (16), mynten (16) og speilet (16). Bare de 32 siste sier noe om nivået.

## Del 3: 1, 3 og 5 dager

- **Dag:** en handelsdag slutter 17:00 i New York. Alle dager er en start. Bevegelsen er lukkekursen 1, 3 eller 5 handelsdager senere minus lukkekursen nå, i D1-ATR (14 dager, Wilder) slik den var kjent da. Helger telles ikke, så «72 timer» er tre
  handelsdager. På 113 dager siden 2011 stengte gull over en time tidlig. Da kan noen få tegn være litt nyere enn gullprisen, for de leses 17:00.
- **Tegnene** (33) leses slik at OPP er det som vanligvis går sammen med høyere gull. Virker det motsatt, vises det som færre riktige enn flaks.

| Navn | Peker opp når |
|---|---|
| `REAL_YIELD_1D/3D/5D` | realrenten (`DFII10`) har falt. Tallet for en dag regnes som kjent 17:00 neste virkedag |
| `NOTE_1D/3D/5D` | `USB10Y_USD` har steget |
| `VIX_HIGH`, `VIX_1D/3D/5D` | VIX er over sitt midterste for 250 dager, eller har steget |
| `SILVER_`, `COPPER_`, `OIL_1D/3D/5D` | sølv, kobber eller olje har gjort det bedre enn gull |
| `STOCKS_1D/3D/5D` | S&P 500 har gjort det **dårligere** enn gull |
| `GOLD_1D/3D/5D/20D` | gull har steget |
| `OVER_20D`, `OVER_50D`, `TREND_D1` | gull er over snittet av 20 dager, 50 dager, eller begge |
| `TREND_W1` | gull er over snittet av de 20 siste hele ukene |
| `TREND_WILD`, `TREND_CALM` | `TREND_D1` mens D1-ATR i prosent av prisen er over eller under sitt midterste for 250 dager |
| `VOTE` | minst to flere av `REAL_YIELD_5D`, `NOTE_5D`, `SILVER_5D` og `TREND_D1` peker opp enn ned |

- **Hva som vises:** antall, treffprosent for OPP og NED hver for seg, og snittbevegelsen i D1-ATR etter OPP (`up_move`), etter NED (`down_move`) og samlet når NED er snudd
  (`mean_move`), for hver epoke. `all_mean` er snittet av alle dager.
- **Poeng** er treffprosent minus det like mange OPP og NED får ved flaks i samme epoke. Gull steg kraftig, så «alltid OPP» treffer langt over 50 %. Treffprosenten alene sier derfor lite. Andelen OPP vises ved siden av.
- **`STABLE`:** alle 99 rutene (33 tegn × 3 lengder) prøves, så den beste vil alltid se god ut. Score er den laveste av poeng ÷ usikkerhet i de to siste epokene, 0 hvis de er uenige om siden. Den må være over **taket**: det den beste av
  alle rutene holder seg under i 95 av 100 kjøringer der bevegelsene er skjøvet i tid. I tillegg må 2011–2021 være på samme side.
- Gulls egne trendtegn havner 1–2 poeng under flaks i siste epoke selv når det ikke er noe der. Et lite minus der betyr derfor ingenting.

## Hva planen kan og ikke kan vise

Regnet ut før låsing, uten at noe svar er vist:

| | 2022–2024 | 2025–juni 2026 |
|---|---:|---:|
| Antall KPI, jobbtall, PPI, detaljsalg, BNP (hver) | 35–36 | 16–18 |
| Antall Fed | 23 | 12 |
| Intervallet for «ganger det vanlige» for ett slag slipp | ±0,21 | ±0,24 |
| Intervallet for whipsaw for ett slag slipp | ±15 poeng | ±18 poeng |
| Brudd av gårsdagen, London / New York | 143 / 259 | 53 / 105 |
| Brudd av 12 timer, London / New York | 316 / 437 | 101 / 197 |
| Intervallet for `RAN` på 60 min, gårsdagen, London / New York | ±4 / ±5 poeng | ±5 / ±6 poeng |
| Del 3: intervallet for poeng på 1 / 3 / 5 dager | ±3,5 / 4,6 / 4,8 | ±5,2 / 6,5 / 7,5 |

- Tallene for slipp gjelder når slippet er som en vanlig dag. Er det 2,5 ganger så stort, er intervallet rundt 2,5 ganger så bredt. Ligger whipsaw nær halvparten, er det rundt ±16 og ±22.
- **Størrelser kan vises godt, form dårligere.** Med 16–18 slipp i siste epoke må whipsaw skille seg med rundt 20 poeng.
- **«Tilbake»** krever 10 spark over 0,5 i hver epoke, både for slippet og for det vanlige. For Fed mot det vanlige finnes ikke det, så det ene spørsmålet kan ikke få noen dom.
- **Del 3 er grov.** Et ekte tegn må treffe rundt 5–8 poeng bedre enn flaks i siste epoke. «Ikke bevist» betyr ikke at det ikke er noe der. Overlappende dager gir mange rader, men få uavhengige: 21 blokker på fire uker i siste epoke.
- **Falske utslag for slipp:** vanlige dager kalt KPI ga 2–7 % utslag i hver epoke for seg, og høyst 0,7 % `CLEAR`. «Tilbake» hadde for få tilfeller til å prøves slik.
- **Falske utslag for brudd:** tilfeldige stolper kalt brudd ga 1–6 % i hver epoke og ingen `CLEAR`.
- **Myntmarkeder:** hele målingen er kjørt på 12 markeder der en mynt har valgt veien på hver stolpe. Del 1 ga 0 falske `CLEAR` av 360 spørsmål mot mynten. Del 2 ga 3 av 384 mot mynten og speilet. Del 3 ga
  0 `STABLE`, og den beste scoren var 1,1–2,0 mot et tak på 2,2–2,4.
- **Ventet antall falske `CLEAR`:** under ett blant spørsmålene om slipp, form og nivå. Det gjelder ikke åpninger og brudd mot vanlige timer, for der er stolpene større uansett.
- **Klokkesjekken er prøvd på oppdiktede markeder** med pressekonferanse og aksjeåpning. Riktige klokker besto. En time feil ble funnet både for alt, for ett slag slipp, for tre år og for vintrene i én epoke.
- Spread øker i slipp-minuttet. Prisene er midt mellom kjøp og salg, så utslaget i de første minuttene er ikke nødvendigvis mulig å handle på.

## Gjennomgang før låsing

Fire kontrollører gikk gjennom plan og kode uten å se noe svar. Én bygget del 1 og 2 på nytt fra planen, én del 0 og 3, én leste mot bestillingen, og én plantet 226 feil for å prøve testene. Ingen tall var regnet feil. Dette ble endret: MFE og
MAE i kontroll-timene, klokkesjekkens regel, stopp når klokkene ikke stemmer, `RAN_LATE` og speilet til `HUNT`, bredere intervaller for sjeldne brudd, og flere tall i filene.

To nye kontrollører så på endringene. Én regnet del 2 på nytt med egen kode: 11 657 brudd og alle tabellene uten mynten, uten avvik. Også svarene mot det vanlige i del 1 stemte. Den andre prøvde klokkesjekken på oppdiktede markeder. Den kunne
stryke riktige klokker når små slipp hadde mye støy, så `away` fikk én standardfeil i slingringsmonn. Ingen av dem så noe svar.

## Slik kjøres den

1. `python -m gx1.studies.phase_1c_v1 --rehearse` viser antall og falske utslag, og `--coins 12` myntmarkedene. Ingen av dem viser svar.
2. Planen, koden og testene låses i én commit og legges på GitHub.
3. `python -m gx1.studies.phase_1c_v1 --out /home/andre2/GX1_RUNS/PHASE_1C_V1_20270101_001`, én gang.
4. Hovedtallene regnes på nytt fra rådata med egen kode, av noen som ikke har skrevet denne.

## Resultatet, 1. januar 2027

Kjørt én gang på 71 sekunder, etter at planen var låst i `758cf25b4`. Mappen er `PHASE_1C_V1_20270101_001`. Alle tabellene fra kjøringen står i [PHASE_1C_V1_TABLES](PHASE_1C_V1_TABLES.md).

**Slik leses tallene:**

- Tre tall etter hverandre er alltid 2011–2021 / 2022–2024 / 2025–juni 2026. Hakeparenteser er 95 %-intervaller.
- **ja** (`CLEAR`) betyr at forskjellen er sikker og på samme side i både 2022–2024 og 2025–juni 2026.
- H1-ATR er et vanlig timeutslag: 2,0 er omtrent to vanlige timer. Whipsaw betyr at prisen gikk mer enn 0,5 begge veier.
- **(etterpå)** betyr at kontrollørene regnet det ut etter kjøringen. Det var ikke planlagt, og det står bare her.

**Vi vet når gull beveger seg mest. Hvor mye, skifter fra år til år. Ingenting her viser sikkert hvilken vei.**

- **Klokkene stemmer.** Slippene treffer på minuttet, sommer og vinter, og gull og statsnoten går i takt.
- **KPI, jobbtall og Fed gir store utslag i alle epokene.** I siste epoke er de 2,0, 2,7 og 2,7 H1-ATR på en time (median). Samme klokkeslett uten slipp gir 1,3 kl. 08:30 og 0,6 kl. 14:00. For PPI og detaljsalg er det da ikke vist at timen er større enn på
  en vanlig dag.
- **Det er ikke vist at formen er noe annet enn et myntkast:** hvor ofte prisen går begge veier, hvor mye som holder seg, og hvor ofte den kommer tilbake. 0 av 30 spørsmål mot mynten er `CLEAR`. Fire av dem hadde for få tilfeller til å kunne bli det.
- **Brudd i New York gir større bevegelser enn rolige timer. For London er det ikke sikkert i siste epoke. Ingen av stedene viser en sikker vei.** 0 av 32 spørsmål om nivået er `CLEAR`. Det er ikke vist at stop-hunt er vanligere enn det like lange løpet i
  bruddretningen.
- **Ingen av tegnene for 1, 3 og 5 dager består.** 0 av 99 ruter er stabile. Prøven er grov: et ekte tegn på 3–5 poeng ville vi oftest ikke ha sett.

### Del 0: klokkene, bestått

- Den største ettminuttsstolpen i profilen er minutt 0 for hvert av de seks slagene i hver epoke. Det samme gjelder alle seks samlet, i hver årstid og hvert år fra 2011.
- Fra 75 minutter før til 29 minutter etter kom det største minuttet akkurat i minutt 0 ved 88 % av KPI-slippene, 94 % av jobbtallene og 50 % av Fed-møtene i siste epoke. Med 90 minutter hver vei er det 76, 88 og 42 %, for da er pressekonferansen og
  aksjeåpningen med (etterpå).
- Hoppet ved slippet er 7–8 ganger minuttene før i siste epoke. En time før og en time etter er det 1,2–1,7.
- Gull og `USB10Y_USD` går mest likt i samme femminutter: 0,56 / 0,69 / 0,44. Fem minutter før og etter er samvariasjonen høyst 0,04. Det er også slik sommer, vinter, i ukene imellom og i begge notefilene.
- **Grensen for sjekken:** For gull og kalenderen er klokken sjekket på minuttet. Noten finnes bare i femminutter. Der ville en feil på tre minutter eller mer blitt sett, men ikke en på ett eller to. En feil i noten som bare varte én vinter, ville heller ikke
  blitt sett.
- Ved seks av rundt 1 000 slipp var hoppet en time unna mer enn tre ganger så stort som ved slippet. En kontrollør så på hvert av dem og fant ingen feil i klokkeslettet. Det bygger på prisene og kjente sliptider, ikke på en ny kilde.

### Del 1: slipp

| 60 min fra T | Antall | Totalt, median | Totalt, 75 % | Over 1,5, % | Over 2,0, % |
|---|---:|---:|---:|---:|---:|
| KPI | 130 / 35 / 17 | 2,03 / 5,49 / 1,96 | 3,09 / 6,40 / 2,84 | 78 / 97 / 76 | 52 / 91 / 47 |
| Jobbtall | 129 / 35 / 16 | 4,61 / 4,71 / 2,66 | 6,72 / 6,14 / 4,15 | 100 / 97 / 88 | 97 / 97 / 75 |
| Fed | 70 / 23 / 12 | 4,48 / 4,46 / 2,71 | 5,99 / 5,72 / 3,52 | 99 / 96 / 92 | 93 / 96 / 58 |
| PPI | 132 / 36 / 17 | 1,89 / 2,31 / 1,33 | 2,66 / 3,26 / 1,72 | 70 / 89 / 47 | 44 / 64 / 12 |
| Detaljsalg | 131 / 36 / 18 | 2,20 / 2,32 / 1,29 | 2,95 / 3,05 / 1,91 | 80 / 86 / 44 | 55 / 69 / 22 |
| BNP | 130 / 36 / 17 | 2,09 / 2,35 / 2,12 | 2,87 / 3,57 / 2,32 | 80 / 81 / 65 | 52 / 61 / 53 |
| *Vanlig dag 08:30* | 2231 / 601 / 305 | 1,54 / 1,60 / 1,27 | 2,12 / 2,22 / 1,62 | 52 / 55 / 31 | 29 / 34 / 12 |
| *Vanlig dag 14:00* | 2678 / 725 / 360 | 0,66 / 0,60 / 0,62 | 0,91 / 0,80 / 0,80 | 7 / 4 / 2 | 4 / 2 / 2 |

- **Jobbtall og Fed er de sikreste store.** I siste epoke gikk 75 % av jobbtallene og 58 % av Fed-møtene over 2,0 på en time. Begge var større enn vanlig i hvert eneste år (etterpå).
- **KPI er ikke alltid stor (etterpå).** Den var som en vanlig dag i 2013 og 2020, og rundt 3–4 ganger det vanlige i 2021–2024. Siden har den falt til 2,1 ganger i 2025 og 1,4 i første halvår 2026, med bare seks slipp. Tallet for 2022–2024 skal ikke brukes
  som dagens størrelse.
- **Utslagene er mindre i H1-ATR enn før, men ikke i dollar (etterpå).** Fra 2022–2024 til siste epoke gikk medianen fra 20 til 23 dollar for KPI, fra 20 til 31 for jobbtall og fra 19 til 36 for Fed. Gull svinger mer til vanlig nå.
- **PPI og detaljsalg var større enn vanlig til og med 2024.** Etterpå er det ikke vist på 60 minutter.
- **BNP** er 1,7 ganger det vanlige i siste epoke, men medianen er ikke sikker med 17 slipp. Andelen over 2,0 er høyere enn vanlig i alle tre epokene (53 mot 12 % i siste), men det var ikke et hovedspørsmål og gir ingen dom.

| Totalt utslag, median | 15 min | 60 min | 120 min | Whipsaw 15 min, % | Whipsaw 120 min, % | Holdt m/fortegn 15 min | Holdt m/fortegn 120 min |
|---|---:|---:|---:|---:|---:|---:|---:|
| KPI | 1,58 / 5,06 / 1,50 | 2,03 / 5,49 / 1,96 | 3,08 / 5,71 / 2,78 | 22 / 46 / 12 | 57 / 63 / 65 | 0,61 / 0,76 / 0,59 | 0,58 / 0,63 / 0,44 |
| Jobbtall | 3,81 / 3,43 / 2,13 | 4,61 / 4,71 / 2,66 | 5,62 / 5,98 / 4,05 | 36 / 31 / 25 | 57 / 54 / 38 | 0,62 / 0,68 / 0,52 | 0,66 / 0,63 / 0,75 |
| Fed | 3,33 / 2,14 / 1,37 | 4,48 / 4,46 / 2,71 | 5,04 / 4,91 / 3,57 | 53 / 35 / 17 | 67 / 70 / 50 | 0,63 / 0,45 / 0,71 | 0,77 / 0,71 / 0,80 |
| PPI | 1,19 / 1,59 / 0,88 | 1,89 / 2,31 / 1,33 | 2,67 / 2,78 / 2,01 | 16 / 31 / 18 | 52 / 61 / 53 | 0,51 / 0,57 / 0,23 | 0,58 / 0,43 / 0,45 |
| Detaljsalg | 1,48 / 1,60 / 0,82 | 2,20 / 2,32 / 1,29 | 2,87 / 3,27 / 2,22 | 15 / 31 / 17 | 50 / 72 / 56 | 0,60 / 0,67 / 0,66 | 0,54 / 0,44 / 0,39 |
| BNP | 1,41 / 1,64 / 0,94 | 2,09 / 2,35 / 2,12 | 2,79 / 3,15 / 2,92 | 16 / 19 / 6 | 56 / 53 / 29 | 0,55 / 0,68 / 0,63 | 0,54 / 0,55 / 0,71 |
| *Vanlig dag 08:30* | 0,82 / 0,87 / 0,65 | 1,54 / 1,60 / 1,27 | 2,40 / 2,73 / 2,14 | 6 / 7 / 2 | 50 / 52 / 46 | 0,55 / 0,59 / 0,59 | 0,56 / 0,61 / 0,62 |
| *Vanlig dag 14:00* | 0,35 / 0,32 / 0,34 | 0,66 / 0,60 / 0,62 | 0,93 / 0,83 / 0,92 | 1 / 1 / 1 | 7 / 4 / 6 | 0,55 / 0,59 / 0,56 | 0,54 / 0,58 / 0,61 |

| 60 min fra T | Dominerende, median | 75 % | Over 1,5, % | Over 2,0, % | Motsatt, median | Whipsaw, % | Holdt | Holdt med fortegn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| KPI | 1,64 / 3,84 / 1,52 | 2,82 / 5,57 / 2,33 | 56 / 91 / 53 | 39 / 89 / 41 | 0,37 / 0,53 / 0,36 | 38 / 51 / 41 | 0,51 / 0,52 / 0,47 | 0,49 / 0,52 / 0,44 |
| Jobbtall | 3,80 / 3,50 / 2,03 | 6,03 / 5,08 / 3,27 | 94 / 97 / 88 | 87 / 86 / 56 | 0,60 / 0,35 / 0,32 | 52 / 46 / 38 | 0,63 / 0,46 / 0,76 | 0,63 / 0,45 / 0,76 |
| Fed | 3,07 / 3,46 / 2,06 | 4,92 / 5,01 / 2,70 | 89 / 91 / 58 | 79 / 78 / 50 | 0,80 / 0,79 / 0,51 | 64 / 57 / 50 | 0,67 / 0,76 / 0,86 | 0,61 / 0,76 / 0,86 |
| PPI | 1,44 / 1,79 / 0,82 | 2,24 / 2,59 / 1,18 | 48 / 61 / 12 | 33 / 44 / 6 | 0,38 / 0,46 / 0,43 | 34 / 44 / 41 | 0,56 / 0,57 / 0,43 | 0,55 / 0,57 / 0,38 |
| Detaljsalg | 1,68 / 1,82 / 1,20 | 2,73 / 2,26 / 1,46 | 56 / 69 / 28 | 44 / 39 / 17 | 0,27 / 0,51 / 0,41 | 33 / 50 / 33 | 0,61 / 0,40 / 0,54 | 0,59 / 0,40 / 0,49 |
| BNP | 1,67 / 1,90 / 1,68 | 2,37 / 2,57 / 2,29 | 55 / 64 / 59 | 34 / 42 / 41 | 0,37 / 0,27 / 0,13 | 41 / 31 / 12 | 0,47 / 0,52 / 0,71 | 0,46 / 0,52 / 0,71 |
| *Vanlig dag 08:30* | 1,17 / 1,27 / 0,88 | 1,71 / 1,81 / 1,32 | 33 / 38 / 19 | 17 / 19 / 10 | 0,31 / 0,32 / 0,27 | 26 / 26 / 16 | 0,56 / 0,60 / 0,58 | 0,55 / 0,58 / 0,55 |
| *Vanlig dag 14:00* | 0,50 / 0,47 / 0,45 | 0,74 / 0,66 / 0,62 | 5 / 2 / 2 | 3 / 1 / 2 | 0,14 / 0,13 / 0,15 | 3 / 2 / 2 | 0,57 / 0,61 / 0,57 | 0,54 / 0,58 / 0,53 |

- **Det dominerende utslaget er 4–10 ganger det motsatte** for de tre store, median mot median. På vanlige dager er det 3–4 ganger, så Fed og KPI i siste epoke ligger nær det vanlige. Hvilken vei som dominerer, vet vi først etterpå.
- **Whipsaw skjer i 38–64 % av de tre store.** Det er mer enn på vanlige dager, men ikke sikkert mer enn mynten gir, så størrelsen kan forklare det meste. Ett tall peker den andre veien: vanlige dager med like stor time gikk sjeldnere begge veier enn
  KPI-dagene, 15 mot 51 % i 2022–2024 og 22 mot 41 % i siste epoke (etterpå). Det er ikke et bevis.
- **Tallene bak whipsaw i siste epoke er små:** 7 av 17 for KPI og PPI og 6 av 16 for jobbtall. For jobbtall ville ett tilfelle færre tatt bort `CLEAR`.
- **Omtrent halvparten til tre fjerdedeler av det dominerende utslaget er igjen etter en time.** Mynten gir rundt 0,6. Fed holdt mer i siste epoke (0,86), men det er tolv møter, og i 2022–2024 er forskjellen fra mynten ikke sikker.

| T+5 til T+60 | Spark de 5 første | Totalt etterpå, median | 75 % | Over 1,5, % | Over 2,0, % | Spark over 0,5 | Tilbake over P0, % av dem |
|---|---:|---:|---:|---:|---:|---:|---:|
| KPI | 0,58 / 1,90 / 0,87 | 1,78 / 3,65 / 1,71 | 2,47 / 4,59 / 2,48 | 62 / 91 / 65 | 41 / 86 / 41 | 69 / 31 / 12 | 38 / 29 / 42 |
| Jobbtall | 1,73 / 1,51 / 0,92 | 3,16 / 3,71 / 2,08 | 4,46 / 4,50 / 3,38 | 99 / 97 / 81 | 90 / 91 / 50 | 110 / 27 / 12 | 39 / 44 / 50 |
| Fed | 0,89 / 1,16 / 0,34 | 3,24 / 4,32 / 2,43 | 4,37 / 4,87 / 3,12 | 93 / 96 / 75 | 81 / 91 / 58 | 48 / 19 / 5 | 42 / 58 / 60 |
| PPI | 0,39 / 0,59 / 0,22 | 1,63 / 1,77 / 1,33 | 2,16 / 2,61 / 1,48 | 57 / 72 / 24 | 28 / 44 / 6 | 51 / 19 / 3 | 29 / 42 / 67 |
| Detaljsalg | 0,56 / 0,64 / 0,29 | 1,80 / 2,05 / 1,25 | 2,28 / 2,76 / 1,59 | 66 / 83 / 33 | 36 / 56 / 17 | 69 / 25 / 5 | 33 / 68 / 60 |
| BNP | 0,41 / 0,62 / 0,22 | 1,72 / 1,85 / 1,89 | 2,52 / 2,66 / 2,19 | 72 / 72 / 53 | 35 / 44 / 41 | 59 / 21 / 5 | 47 / 24 / 0 |
| *Vanlig dag 08:30* | 0,23 / 0,25 / 0,19 | 1,42 / 1,47 / 1,17 | 1,93 / 2,00 / 1,55 | 45 / 48 / 27 | 23 / 25 / 10 | 411 / 130 / 17 | 45 / 45 / 41 |
| *Vanlig dag 14:00* | 0,09 / 0,09 / 0,09 | 0,62 / 0,56 / 0,59 | 0,85 / 0,76 / 0,77 | 6 / 3 / 2 | 3 / 2 / 2 | 76 / 16 / 4 | 36 / 31 / 0 |

- **For jobbtall og KPI kommer det meste først, men ikke alt.** I siste epoke er rundt 60 % av timens utslag gjort på fem minutter, mot en tredel på vanlige dager (etterpå). Likevel er utslaget fra T+5 til T+60 2,1 for jobbtall og 1,7 for KPI. For
  jobbtall og Fed er det `CLEAR` mer enn vanlig. For KPI er siste epoke akkurat ikke sikker.
- **Fed er to hendelser (etterpå).** Den andre kommer med pressekonferansen 14:30. I siste epoke er stolpen kl. 14:35 6,8 ganger så stor som vanlig, mot 4,7 for stolpen kl. 14:00.
- **Etter et spark over 0,5 kommer prisen tilbake gjennom P0 i 29–60 % av de tre store.** Det er ikke vist at sparket sier om bevegelsen fortsetter eller snur. For Fed i siste epoke er 60 % bare 3 av 5.

Mot det vanlige og mot mynten:

| Slipp | Totalt 60 min, ganger det vanlige | Etter 5 min, ganger | Whipsaw mot det vanlige, poeng | Whipsaw mot mynten, poeng | Holdt m/fortegn mot mynten | Tilbake mot mynten, poeng |
|---|---:|---:|---:|---:|---:|---:|
| KPI | 1,32 / 3,42 / 1,55 **ja** | 1,26 / 2,49 / 1,46 | +11 / +25 / +25 **ja** | +0 / −2 / +14 | −0,10 / −0,07 / −0,15 | −2 / −6 / +7 |
| Jobbtall | 2,99 / 2,94 / 2,10 **ja** | 2,23 / 2,53 / 1,78 **ja** | +26 / +19 / +22 **ja** | +3 / +2 / −2 | +0,03 / −0,14 / +0,17 | +3 / +8 / +16 |
| Fed | 6,81 / 7,44 / 4,39 **ja** | 5,20 / 7,67 / 4,12 **ja** | +61 / +55 / +48 **ja** | −1 / +3 / +4 | +0,03 / +0,15 / +0,28 | −9 / +9 / +4 |
| PPI | 1,22 / 1,44 / 1,05 | 1,15 / 1,21 / 1,14 | +8 / +18 / +25 **ja** | −5 / −4 / +8 | −0,04 / +0,00 / −0,17 | −19 / −2 / +3 |
| Detaljsalg | 1,43 / 1,45 / 1,02 | 1,27 / 1,40 / 1,07 | +7 / +24 / +18 | −4 / +1 / +4 | −0,01 / −0,19 / −0,11 | −5 / +16 / +20 |
| BNP | 1,36 / 1,46 / 1,67 | 1,21 / 1,26 / 1,62 | +14 / +4 / −4 | +3 / −10 / −15 | −0,12 / −0,09 / +0,14 | +4 / −15 / −60 |

### Del 1: åpninger uten slipp

| 60 min fra åpningen | Antall | Totalt, median | Totalt, 75 % | Over 1,5, % | Over 2,0, % |
|---|---:|---:|---:|---:|---:|
| London 03:00 | 2835 / 773 / 384 | 1,12 / 1,12 / 0,95 | 1,46 / 1,42 / 1,26 | 23 / 20 / 11 | 9 / 7 / 3 |
| COMEX 08:00 | 2229 / 601 / 305 | 1,61 / 1,60 / 1,21 | 2,18 / 2,18 / 1,61 | 57 / 57 / 29 | 31 / 31 / 13 |
| COMEX 08:20 | 2231 / 601 / 305 | 1,65 / 1,70 / 1,29 | 2,25 / 2,27 / 1,67 | 59 / 61 / 34 | 33 / 37 / 13 |
| Aksjer 09:30 | 2230 / 601 / 305 | 1,70 / 1,93 / 1,66 | 2,26 / 2,58 / 2,15 | 62 / 73 / 59 | 35 / 47 / 32 |
| PM-fix 10:00 | 2835 / 774 / 385 | 1,45 / 1,60 / 1,38 | 1,97 / 2,20 / 1,76 | 47 / 57 / 41 | 24 / 31 / 17 |
| London-slutt 11:00 | 2836 / 774 / 384 | 1,05 / 1,06 / 1,01 | 1,41 / 1,40 / 1,35 | 21 / 19 / 18 | 9 / 7 / 6 |
| *Kontroll-timer* | 66158 / 18110 / 8966 | 0,70 / 0,70 / 0,78 | 0,96 / 0,95 / 1,06 | 7 / 6 / 9 | 3 / 2 / 3 |

| 60 min fra åpningen | Dominerende | Motsatt | Whipsaw, % | Holdt med fortegn | Totalt, ganger det vanlige | Whipsaw mot mynten, poeng | Holdt m/fortegn mot mynten |
|---|---:|---:|---:|---:|---:|---:|---:|
| London 03:00 | 0,87 / 0,84 / 0,73 | 0,21 / 0,23 / 0,19 | 9 / 10 / 6 | 0,56 / 0,60 / 0,57 | 1,58 / 1,59 / 1,22 **ja** | −2 / −1 / +1 | −0,04 / −0,00 / −0,04 |
| COMEX 08:00 | 1,22 / 1,20 / 0,93 | 0,32 / 0,32 / 0,24 | 28 / 30 / 14 | 0,54 / 0,59 / 0,56 | 2,28 / 2,28 / 1,55 **ja** | +0 / +2 / −0 | −0,06 / −0,01 / −0,04 |
| COMEX 08:20 | 1,27 / 1,35 / 0,97 | 0,30 / 0,31 / 0,26 | 27 / 27 / 14 | 0,55 / 0,58 / 0,60 | 2,35 / 2,42 / 1,66 **ja** | −2 / −2 / −3 | −0,05 / −0,02 / +0,00 |
| Aksjer 09:30 | 1,30 / 1,46 / 1,29 | 0,33 / 0,38 / 0,32 | 29 / 35 / 29 | 0,56 / 0,57 / 0,57 | 2,41 / 2,75 / 2,12 **ja** | −2 / −2 / −0 | −0,05 / −0,03 / −0,03 |
| PM-fix 10:00 | 1,12 / 1,23 / 1,01 | 0,28 / 0,32 / 0,30 | 21 / 24 / 17 | 0,54 / 0,58 / 0,55 | 2,05 / 2,28 / 1,76 **ja** | −2 / −4 / −3 | −0,07 / −0,02 / −0,05 |
| London-slutt 11:00 | 0,80 / 0,82 / 0,80 | 0,22 / 0,22 / 0,21 | 9 / 7 / 8 | 0,53 / 0,60 / 0,59 | 1,49 / 1,51 / 1,29 **ja** | −2 / −3 / −0 | −0,07 / −0,01 / −0,00 |
| *Kontroll-timer* | 0,53 / 0,53 / 0,60 | 0,14 / 0,14 / 0,16 | 2 / 2 / 4 | 0,55 / 0,57 / 0,58 |  |  |  |

- **På 60 minutter er aksjeåpningen 09:30 den største** i alle tre epokene. I siste epoke går 59 % over 1,5 og 32 % over 2,0. På 120 minutter er COMEX 08:20 større, men da er også 09:30 med i vinduet. COMEX 08:00 får mye av størrelsen fra det som skjer
  08:20 og 08:30 (etterpå).
- **COMEX er roligere enn før:** 29–34 % over 1,5 i siste epoke, mot 57–61 %.
- **Medianen er større enn i kontroll-timene for alle seks** i begge de nye epokene. For London-åpningen er det i siste epoke ikke vist at store timer er vanligere: 11 mot 9 % over 1,5 og 3 mot 3 % over 2,0. Tre av fem kontroll-timer er asiatisk tid. Mot
  rolige London-timer er London-åpningen og London-slutt 1,2–1,3 ganger så store (etterpå).
- **Formen er nær mynten.** Etter PM-fix og London-slutt gikk prisen litt sjeldnere begge veier enn mynten gir i 2022–2024 (3–4 poeng), men det er ikke sikkert i siste epoke. I 2011–2021 holdt bevegelsen etter åpningene seg litt dårligere enn mynten
  gir (0,04–0,07). Det er ikke sikkert fra 2022 og utover.

### Del 2: brudd

| 60 min etter bruddet | Antall | `RAN`, % | `MIRROR`, % | `HUNT`, % | `WENT_ON`, % | MFE, median | MAE, median | Endte, snitt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gårsdagen, London | 491 / 143 / 53 | 10,8 / 5,6 / 5,7 | 6,9 / 6,3 / 0,0 | 7,5 / 7,0 / 0,0 | 11,8 / 7,0 / 5,7 | 0,47 / 0,53 / 0,53 | 0,52 / 0,41 / 0,38 | +0,00 / +0,06 / +0,07 |
| Gårsdagen, New York | 783 / 259 / 105 | 20,4 / 20,1 / 18,1 | 17,2 / 14,7 / 14,3 | 22,5 / 24,3 / 15,2 | 24,4 / 23,2 / 20,0 | 0,72 / 0,81 / 0,63 | 0,79 / 0,76 / 0,72 | −0,05 / +0,06 / +0,18 |
| 12 timer, London | 1091 / 316 / 101 | 8,8 / 9,2 / 5,9 | 4,7 / 3,5 / 1,0 | 5,0 / 4,1 / 1,0 | 9,8 / 9,8 / 5,9 | 0,47 / 0,47 / 0,43 | 0,49 / 0,52 / 0,45 | −0,02 / +0,05 / +0,00 |
| 12 timer, New York | 1530 / 437 / 197 | 17,4 / 16,5 / 16,2 | 15,2 / 14,4 / 12,2 | 19,9 / 21,1 / 16,2 | 22,5 / 23,6 / 20,8 | 0,73 / 0,84 / 0,70 | 0,79 / 0,86 / 0,71 | −0,01 / +0,06 / +0,08 |
| *Alle stolper, London* | 68060 / 18563 / 9224 | 4,5 / 4,0 / 3,0 | 4,5 / 4,0 / 3,0 | 4,7 / 4,2 / 3,1 | 4,7 / 4,2 / 3,1 | 0,40 / 0,43 / 0,38 | 0,40 / 0,43 / 0,38 | +0,00 / −0,00 / +0,00 |
| *Alle stolper, New York* | 74176 / 20106 / 10110 | 13,3 / 15,4 / 11,3 | 13,3 / 15,4 / 11,3 | 16,2 / 19,1 / 13,0 | 16,2 / 19,1 / 13,0 | 0,66 / 0,71 / 0,60 | 0,66 / 0,71 / 0,60 | −0,00 / −0,00 / −0,00 |
| *Kontroll-timer* | 66158 / 18110 / 8966 | 2,1 / 1,8 / 2,6 | 2,1 / 1,8 / 2,6 | 2,2 / 1,9 / 2,8 | 2,2 / 1,9 / 2,8 | 0,30 / 0,30 / 0,34 | 0,30 / 0,30 / 0,34 | −0,00 / −0,00 / +0,00 |

| 120 min etter bruddet | Antall | `RAN`, % | `MIRROR`, % | `HUNT`, % | `WENT_ON`, % | MFE, median | MAE, median | Endte, snitt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gårsdagen, London | 491 / 143 / 53 | 16,1 / 12,6 / 13,2 | 14,1 / 12,6 / 3,8 | 15,1 / 14,7 / 9,4 | 19,1 / 17,5 / 17,0 | 0,64 / 0,71 / 0,69 | 0,67 / 0,63 / 0,59 | +0,03 / +0,04 / +0,18 |
| Gårsdagen, New York | 783 / 259 / 105 | 23,1 / 23,9 / 26,7 | 23,5 / 20,8 / 18,1 | 34,7 / 35,5 / 23,8 | 31,7 / 34,7 / 35,2 | 0,91 / 1,05 / 0,96 | 1,11 / 1,08 / 0,97 | −0,07 / +0,21 / +0,15 |
| 12 timer, London | 1091 / 316 / 101 | 13,5 / 13,9 / 7,9 | 11,3 / 9,2 / 5,9 | 12,5 / 11,4 / 10,9 | 16,1 / 15,8 / 11,9 | 0,64 / 0,66 / 0,62 | 0,62 / 0,65 / 0,62 | −0,01 / +0,08 / +0,01 |
| 12 timer, New York | 1530 / 437 / 197 | 21,8 / 19,7 / 22,3 | 21,9 / 18,3 / 17,3 | 33,2 / 32,3 / 24,4 | 31,6 / 34,8 / 32,0 | 0,97 / 1,15 / 0,94 | 1,07 / 1,10 / 0,85 | −0,00 / +0,19 / +0,00 |
| *Alle stolper, London* | 68060 / 18563 / 9224 | 10,0 / 10,1 / 7,2 | 10,0 / 10,1 / 7,2 | 11,2 / 11,1 / 7,9 | 11,2 / 11,1 / 7,9 | 0,56 / 0,58 / 0,51 | 0,56 / 0,58 / 0,51 | +0,00 / +0,00 / −0,00 |
| *Alle stolper, New York* | 74176 / 20106 / 10110 | 19,3 / 21,0 / 18,2 | 19,3 / 21,0 / 18,2 | 27,1 / 30,6 / 24,3 | 27,1 / 30,6 / 24,3 | 0,89 / 0,97 / 0,83 | 0,89 / 0,97 / 0,83 | +0,00 / −0,00 / −0,00 |
| *Kontroll-timer* | 66158 / 18110 / 8966 | 5,5 / 5,3 / 6,9 | 5,5 / 5,3 / 6,9 | 6,1 / 5,8 / 7,8 | 6,1 / 5,8 / 7,8 | 0,44 / 0,44 / 0,49 | 0,44 / 0,44 / 0,49 | −0,00 / +0,00 / −0,00 |

Poeng forskjell:

| Poeng | `RAN` mot kontroll-timer | `RAN` mot mynten | `RAN` mot speilet | `HUNT` mot kontroll-timer | `HUNT` mot mynten | `HUNT` mot speilet |
|---|---:|---:|---:|---:|---:|---:|
| Gårsdagen, London, 60 min | +8,7 / +3,8 / +3,1 | +3,0 / −0,7 / +3,2 | +3,9 / −0,7 / +5,7 | +5,3 / +5,1 / −2,8 | −1,5 / +0,0 / −2,5 | −4,3 / +0,0 / −5,7 |
| Gårsdagen, London, 120 min | +10,6 / +7,3 / +6,3 | +2,4 / −0,3 / +4,8 | +2,0 / +0,0 / +9,4 | +9,0 / +8,9 / +1,6 | −2,2 / −0,6 / +0,0 | −4,1 / −2,8 / −7,5 |
| Gårsdagen, New York, 60 min | +18,4 / +18,3 / +15,5 **ja** | +4,0 / +2,3 / +2,5 | +3,2 / +5,4 / +3,8 | +20,3 / +22,5 / +12,5 **ja** | +0,0 / +0,4 / −3,1 | −1,9 / +1,2 / −4,8 |
| Gårsdagen, New York, 120 min | +17,6 / +18,6 / +19,8 **ja** | +1,7 / +1,6 / +5,0 | −0,4 / +3,1 / +8,6 | +28,6 / +29,7 / +16,0 **ja** | +1,1 / +0,7 / −5,6 | +3,1 / +0,8 / −11,4 |
| 12 timer, London, 60 min | +6,7 / +7,4 / +3,4 | +2,3 / +3,8 / +1,5 | +4,1 / +5,7 / +5,0 | +2,8 / +2,3 / −1,8 | −2,4 / −2,0 / −3,9 | −4,8 / −5,7 / −5,0 |
| 12 timer, London, 120 min | +8,0 / +8,6 / +1,0 | +0,8 / +1,9 / −2,2 | +2,2 / +4,7 / +2,0 | +6,3 / +5,6 / +3,1 | −3,2 / −3,1 / −0,7 | −3,7 / −4,4 / −1,0 |
| 12 timer, New York, 60 min | +15,3 / +14,7 / +13,7 **ja** | +1,3 / −1,0 / +2,1 | +2,2 / +2,1 / +4,1 | +17,7 / +19,2 / +13,5 **ja** | −1,6 / −2,4 / −0,7 | −2,6 / −2,5 / −4,6 |
| 12 timer, New York, 120 min | +16,3 / +14,4 / +15,4 **ja** | +0,2 / −2,6 / +1,9 | −0,1 / +1,4 / +5,1 | +27,1 / +26,5 / +16,5 **ja** | −0,1 / −2,9 / −4,2 | +1,6 / −2,5 / −7,6 |

- **Rent utbrudd (`RAN`), 60 minutter:** 16–20 % av bruddene i New York og 6–11 % i London. Kontroll-timene gir 2–3 %. Men alle stolper i New York-vinduet gir 11–15 %, og mynten på de samme bruddene 14–18 %.
- **Falskt brudd (`HUNT`) i New York:** 15–24 % på 60 minutter og 24–36 % på 120. Mynten gir omtrent like mye. Det like lange løpet i bruddretningen (`WENT_ON`) er omtrent like vanlig på 60 minutter. På 120 minutter i siste epoke var det vanligere enn falskt
  brudd, 32–35 mot 24 %, men forskjellen er ikke sikker.
- **Det meste av forskjellen fra kontroll-timene ser ut til å komme av klokkeslett og uro.** Mot alle stolper på samme klokkeslett er `RAN` etter brudd av gårsdagen i New York fortsatt litt vanligere på 60 minutter: +7,0 / +4,7 / +7,1 poeng. Det er `CLEAR`,
  men var ikke et hovedspørsmål. Mot stolper som også var like store rett før, er ingen forskjell i New York på 60 minutter sikker i noen av de nye epokene (etterpå).
- **Hvor bruddene endte, 60 minutter:** −0,05 til +0,18 H1-ATR fram i snitt, og alle intervallene dekker null.
- **En liten helning i bruddretningen kan ikke utelukkes.** På 120 minutter endte brudd av gårsdagen i New York +0,21 og +0,15 fram i de to nye epokene, samlet +0,19 [−0,00, +0,40]. Det er så vidt ikke sikkert. 12-timers brudd i New York endte +0,19
  [+0,03, +0,35] fram i 2022–2024, men +0,00 i siste epoke.
- **Det nærmeste vi kom et funn:** Etter brudd av de siste 12 timene i London er `RAN` vanligere enn `MIRROR` på 60 minutter i alle epokene: +4,1 [+1,9, +6,5] / +5,7 [+1,9, +9,7] / +5,0 [−0,5, +11,4] poeng. Siste epoke har bare 6 mot 1 tilfeller.
  Snittet viser likevel ingen vei: 49 % gikk lengst fram fra 2022, og det endte på +0,03 [−0,04, +0,11]. Omtrent halvparten til tre fjerdedeler kan forklares med at stolpene er større utenfor nivået enn innenfor (etterpå). På 120 minutter er det ikke
  sikkert i noen epoke.

### Del 3: 1, 3 og 5 dager

Alltid OPP treffer 52,0 / 52,5 / 55,7 % på 1 dag, 51,8 / 51,8 / 58,6 % på 3 dager og 53,2 / 54,3 / 61,1 % på 5 dager. Derfor leses et tegn i poeng over flaks. Her er 20 av de 33 tegnene, resten står i tabellfilen.

| 1 dag | Antall | OPP riktig, % | NED riktig, % | Riktig i alt, % | Poeng over flaks | Snitt med tegnet, D1-ATR | Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| `REAL_YIELD_1D` | 2456 / 702 / 333 | 53,2 / 48,8 / 54,1 | 49,5 / 44,4 / 44,2 | 51,4 / 46,4 / 49,2 | +1,3 / −3,4 / −0,9 | +0,01 / −0,05 / −0,01 | 0,31 |
| `REAL_YIELD_3D` | 2676 / 739 / 355 | 54,0 / 51,9 / 55,5 | 50,0 / 47,0 / 42,8 | 52,1 / 49,1 / 49,3 | +2,0 / −0,6 / −0,8 | +0,03 / −0,01 / −0,03 | 0,30 |
| `REAL_YIELD_5D` | 2686 / 750 / 365 | 53,1 / 53,6 / 54,2 | 49,0 / 49,4 / 41,7 | 51,2 / 51,2 / 48,2 | +1,1 / +1,5 / −2,0 | +0,02 / +0,02 / −0,05 | 0,00 |
| `NOTE_1D` | 2836 / 774 / 380 | 52,0 / 49,3 / 50,0 | 47,9 / 44,9 / 37,9 | 49,9 / 46,9 / 43,9 | −0,1 / −2,9 / −6,1 | +0,02 / −0,02 / −0,10 | 1,74 |
| `NOTE_3D` | 2837 / 773 / 384 | 53,3 / 52,3 / 55,5 | 49,4 / 47,5 / 44,0 | 51,5 / 49,5 / 49,7 | +1,4 / −0,1 / −0,2 | +0,03 / −0,00 / −0,00 | 0,05 |
| `NOTE_5D` | 2837 / 773 / 384 | 52,9 / 54,6 / 55,8 | 48,9 / 48,9 / 44,4 | 51,0 / 51,2 / 50,3 | +0,9 / +1,7 / +0,1 | +0,02 / +0,03 / +0,02 | 0,04 |
| `VIX_HIGH` | 2833 / 774 / 383 | 52,7 / 50,7 / 52,4 | 48,5 / 46,2 / 39,5 | 50,3 / 48,2 / 47,3 | +0,6 / −1,5 / −3,9 | +0,02 / −0,04 / −0,01 | 1,14 |
| `VIX_5D` | 2832 / 773 / 384 | 52,2 / 54,6 / 58,8 | 48,2 / 49,2 / 47,0 | 50,0 / 51,6 / 52,6 | +0,2 / +1,8 / +2,9 | +0,01 / −0,00 / +0,03 | 1,07 |
| `STOCKS_5D` | 2838 / 774 / 384 | 51,0 / 51,6 / 55,4 | 47,1 / 46,6 / 43,9 | 48,8 / 49,1 / 50,3 | −0,9 / −0,9 / −0,4 | +0,01 / +0,02 / +0,03 | 0,15 |
| `COPPER_5D` | 2838 / 774 / 384 | 53,0 / 54,6 / 53,5 | 48,9 / 49,4 / 41,9 | 50,9 / 51,8 / 47,9 | +0,9 / +2,0 / −2,3 | −0,00 / +0,02 / −0,05 | 0,00 |
| `OIL_5D` | 2838 / 774 / 384 | 52,8 / 50,1 / 53,9 | 48,8 / 45,5 / 43,1 | 50,9 / 47,7 / 47,4 | +0,8 / −2,2 / −1,4 | +0,01 / −0,04 / −0,07 | 0,59 |
| `SILVER_5D` | 2838 / 774 / 384 | 52,9 / 54,7 / 58,4 | 48,7 / 49,5 / 47,9 | 50,7 / 51,9 / 53,9 | +0,8 / +2,1 / +3,0 | +0,01 / +0,05 / +0,09 | 1,18 |
| `GOLD_5D` | 2838 / 774 / 384 | 51,8 / 52,8 / 55,3 | 47,6 / 47,9 / 43,5 | 49,8 / 50,5 / 50,8 | −0,3 / +0,3 / −0,6 | +0,02 / +0,04 / +0,05 | 0,00 |
| `OVER_20D` | 2838 / 774 / 384 | 51,4 / 51,0 / 55,3 | 47,3 / 45,7 / 43,4 | 49,4 / 48,7 / 51,6 | −0,7 / −1,6 / −0,5 | +0,01 / +0,01 / +0,06 | 0,22 |
| `OVER_50D` | 2838 / 774 / 384 | 52,0 / 52,8 / 57,6 | 47,9 / 48,1 / 50,0 | 49,9 / 50,9 / 55,7 | −0,0 / +0,4 / +2,8 | +0,01 / +0,03 / +0,12 | 0,28 |
| `TREND_D1` | 2270 / 637 / 318 | 52,0 / 51,9 / 57,2 | 47,1 / 46,7 / 45,3 | 49,6 / 49,8 / 54,4 | −0,4 / −0,7 / +1,4 | +0,01 / +0,02 / +0,11 | 0,00 |
| `TREND_W1` | 2838 / 774 / 384 | 52,0 / 53,9 / 56,9 | 47,9 / 51,1 / 50,9 | 50,0 / 53,1 / 56,0 | −0,1 / +2,1 / +2,0 | +0,01 / +0,04 / +0,12 | 0,97 |
| `TREND_WILD` | 905 / 311 / 218 | 46,4 / 52,7 / 50,7 | 44,7 / 42,6 / 47,0 | 45,5 / 48,6 / 49,5 | −4,4 / −1,9 / −2,7 | −0,04 / −0,02 / +0,04 | 0,80 |
| `TREND_CALM` | 1365 / 326 / 100 | 55,6 / 51,0 / 68,1 | 48,8 / 50,8 / 33,3 | 52,3 / 50,9 / 65,0 | +2,2 / +0,4 / +10,3 | +0,04 / +0,07 / +0,26 | 0,16 |
| `VOTE` | 1818 / 524 / 244 | 53,2 / 55,5 / 54,1 | 48,4 / 48,8 / 45,9 | 50,9 / 51,7 / 51,6 | +0,8 / +2,0 / −0,6 | +0,03 / +0,06 / +0,06 | 0,00 |

| 3 dager | Antall | OPP riktig, % | NED riktig, % | Riktig i alt, % | Poeng over flaks | Snitt med tegnet, D1-ATR | Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| `REAL_YIELD_1D` | 2456 / 702 / 331 | 52,6 / 52,4 / 56,0 | 49,9 / 49,2 / 37,4 | 51,3 / 50,7 / 46,8 | +1,2 / +0,8 / −3,3 | +0,04 / +0,00 / −0,05 | 0,00 |
| `REAL_YIELD_3D` | 2676 / 739 / 353 | 52,8 / 52,8 / 55,6 | 49,9 / 49,4 / 37,6 | 51,5 / 50,9 / 46,7 | +1,4 / +1,1 / −3,4 | +0,03 / +0,08 / −0,08 | 0,00 |
| `REAL_YIELD_5D` | 2686 / 750 / 363 | 51,5 / 55,4 / 53,7 | 49,0 / 51,3 / 36,0 | 50,3 / 53,1 / 45,2 | +0,2 / +3,3 / −5,1 | +0,01 / +0,12 / −0,11 | 0,00 |
| `NOTE_1D` | 2836 / 774 / 378 | 53,8 / 49,9 / 54,5 | 50,4 / 46,6 / 38,1 | 52,1 / 48,1 / 46,3 | +2,1 / −1,8 / −3,7 | +0,05 / −0,04 / −0,13 | 1,06 |
| `NOTE_3D` | 2837 / 773 / 382 | 53,3 / 51,4 / 59,8 | 49,9 / 48,0 / 42,5 | 51,7 / 49,4 / 51,0 | +1,6 / −0,3 / +1,1 | +0,05 / +0,06 / +0,00 | 0,00 |
| `NOTE_5D` | 2837 / 773 / 382 | 52,8 / 53,6 / 57,4 | 49,3 / 49,6 / 40,1 | 51,1 / 51,2 / 49,0 | +1,0 / +1,6 / −1,2 | +0,05 / +0,06 / +0,00 | 0,00 |
| `VIX_HIGH` | 2833 / 774 / 381 | 52,9 / 52,5 / 55,9 | 49,0 / 48,7 / 36,8 | 50,7 / 50,4 / 48,3 | +0,9 / +0,6 / −3,5 | +0,03 / −0,06 / −0,05 | 0,00 |
| `VIX_5D` | 2832 / 773 / 382 | 51,1 / 50,9 / 65,6 | 47,7 / 47,3 / 47,5 | 49,3 / 48,9 / 56,0 | −0,6 / −0,9 / +6,5 | +0,01 / −0,06 / +0,20 | 0,00 |
| `STOCKS_5D` | 2838 / 774 / 382 | 52,8 / 52,6 / 60,4 | 49,0 / 49,0 / 43,5 | 50,7 / 50,8 / 52,9 | +0,9 / +0,8 / +1,9 | +0,05 / +0,02 / +0,16 | 0,35 |
| `COPPER_5D` | 2838 / 774 / 382 | 52,0 / 53,5 / 54,3 | 48,4 / 49,6 / 36,8 | 50,2 / 51,4 / 45,8 | +0,2 / +1,6 / −4,5 | −0,03 / +0,00 / −0,13 | 0,00 |
| `OIL_5D` | 2838 / 774 / 382 | 51,4 / 49,6 / 57,9 | 47,7 / 46,2 / 40,9 | 49,7 / 47,8 / 47,6 | −0,4 / −2,1 / −0,6 | −0,01 / −0,08 / −0,17 | 0,17 |
| `SILVER_5D` | 2838 / 774 / 382 | 54,5 / 58,1 / 62,9 | 50,6 / 53,6 / 47,2 | 52,4 / 55,7 / 56,3 | +2,5 / +5,8 / +4,9 | +0,04 / +0,11 / +0,21 | 1,42 |
| `GOLD_5D` | 2838 / 774 / 382 | 52,4 / 55,4 / 59,5 | 48,8 / 52,4 / 42,8 | 50,7 / 54,0 / 53,1 | +0,6 / +3,9 / +1,1 | +0,03 / +0,13 / +0,13 | 0,29 |
| `OVER_20D` | 2838 / 774 / 382 | 51,5 / 50,6 / 60,3 | 47,9 / 46,6 / 45,0 | 49,8 / 48,8 / 55,5 | −0,3 / −1,4 / +2,3 | +0,05 / +0,03 / +0,20 | 0,00 |
| `OVER_50D` | 2838 / 774 / 382 | 51,4 / 53,5 / 62,1 | 47,8 / 50,6 / 52,2 | 49,5 / 52,3 / 59,7 | −0,4 / +2,0 / +5,2 | +0,02 / +0,09 / +0,32 | 0,83 |
| `TREND_D1` | 2270 / 637 / 316 | 51,9 / 51,1 / 61,7 | 47,3 / 50,2 / 50,7 | 49,6 / 50,7 / 59,2 | −0,4 / +0,4 / +4,5 | +0,04 / +0,07 / +0,32 | 0,14 |
| `TREND_W1` | 2838 / 774 / 382 | 51,2 / 54,1 / 61,8 | 47,5 / 53,8 / 60,0 | 49,4 / 54,0 / 61,5 | −0,7 / +3,2 / +5,4 | +0,01 / +0,14 / +0,35 | 1,42 |
| `TREND_WILD` | 905 / 311 / 216 | 47,7 / 47,8 / 55,3 | 44,9 / 51,9 / 53,1 | 46,3 / 49,5 / 54,6 | −3,7 / −0,8 / +1,1 | −0,04 / −0,00 / +0,18 | 0,00 |
| `TREND_CALM` | 1365 / 326 / 100 | 54,5 / 54,1 / 72,5 | 48,9 / 48,5 / 33,3 | 51,8 / 51,8 / 69,0 | +1,7 / +1,5 / +11,9 | +0,10 / +0,14 / +0,61 | 0,40 |
| `VOTE` | 1818 / 524 / 244 | 52,1 / 56,8 / 57,6 | 49,6 / 52,5 / 43,2 | 50,9 / 54,4 / 53,3 | +0,8 / +4,6 / −0,1 | +0,06 / +0,17 / +0,16 | 0,00 |

| 5 dager | Antall | OPP riktig, % | NED riktig, % | Riktig i alt, % | Poeng over flaks | Snitt med tegnet, D1-ATR | Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| `REAL_YIELD_1D` | 2456 / 702 / 329 | 54,3 / 55,5 / 58,1 | 48,5 / 46,8 / 35,2 | 51,6 / 50,9 / 46,8 | +1,4 / +1,1 / −3,4 | +0,05 / +0,01 / −0,11 | 0,00 |
| `REAL_YIELD_3D` | 2676 / 739 / 351 | 53,0 / 56,8 / 56,7 | 47,1 / 47,7 / 34,5 | 50,2 / 51,7 / 45,9 | +0,0 / +2,2 / −4,4 | +0,03 / +0,15 / −0,11 | 0,00 |
| `REAL_YIELD_5D` | 2686 / 750 / 362 | 53,1 / 54,8 / 55,9 | 47,1 / 47,1 / 33,9 | 50,3 / 50,4 / 45,3 | +0,1 / +1,0 / −5,1 | +0,02 / +0,14 / −0,13 | 0,00 |
| `NOTE_1D` | 2836 / 774 / 376 | 54,1 / 53,3 / 63,1 | 47,7 / 44,9 / 41,3 | 51,0 / 48,7 / 52,1 | +0,9 / −0,9 / +2,2 | +0,02 / −0,05 / −0,14 | 0,00 |
| `NOTE_3D` | 2837 / 773 / 380 | 54,1 / 55,0 / 59,4 | 47,9 / 46,4 / 37,3 | 51,2 / 50,1 / 48,2 | +1,0 / +0,7 / −1,7 | +0,07 / +0,08 / −0,10 | 0,00 |
| `NOTE_5D` | 2837 / 773 / 380 | 53,9 / 55,5 / 57,0 | 47,5 / 46,7 / 34,8 | 50,9 / 50,3 / 46,1 | +0,7 / +1,1 / −4,1 | +0,05 / +0,10 / −0,15 | 0,00 |
| `VIX_HIGH` | 2833 / 774 / 379 | 53,5 / 55,1 / 57,3 | 47,0 / 46,4 / 32,9 | 49,8 / 50,3 / 47,5 | +0,2 / +0,7 / −4,7 | +0,04 / −0,10 / −0,12 | 0,00 |
| `VIX_5D` | 2832 / 773 / 380 | 52,4 / 51,4 / 68,0 | 46,0 / 43,3 / 45,0 | 49,0 / 47,0 / 55,8 | −0,8 / −2,6 / +6,5 | +0,01 / −0,13 / +0,33 | 0,00 |
| `STOCKS_5D` | 2838 / 774 / 380 | 54,4 / 54,1 / 65,1 | 47,8 / 45,6 / 44,0 | 50,8 / 49,9 / 55,8 | +1,1 / −0,1 / +4,5 | +0,08 / +0,00 / +0,32 | 0,00 |
| `COPPER_5D` | 2838 / 774 / 380 | 53,7 / 55,4 / 59,2 | 47,3 / 46,7 / 37,0 | 50,5 / 50,8 / 48,4 | +0,5 / +1,1 / −1,9 | −0,04 / −0,04 / −0,11 | 0,00 |
| `OIL_5D` | 2838 / 774 / 380 | 52,2 / 53,4 / 61,8 | 45,7 / 45,0 / 39,5 | 49,2 / 49,0 / 48,4 | −1,0 / −0,8 / +0,6 | −0,02 / −0,12 / −0,23 | 0,00 |
| `SILVER_5D` | 2838 / 774 / 380 | 56,3 / 59,4 / 63,8 | 49,5 / 50,2 / 42,8 | 52,7 / 54,5 / 55,0 | +2,9 / +4,8 / +3,2 | +0,06 / +0,11 / +0,25 | 1,19 |
| `GOLD_5D` | 2838 / 774 / 380 | 52,7 / 56,6 / 61,6 | 46,2 / 48,5 / 39,9 | 49,6 / 52,8 / 53,4 | −0,6 / +2,5 / +0,7 | +0,05 / +0,18 / +0,22 | 0,16 |
| `OVER_20D` | 2838 / 774 / 380 | 52,9 / 54,0 / 62,6 | 46,4 / 45,5 / 42,4 | 49,8 / 50,3 / 56,3 | −0,3 / −0,2 / +2,1 | +0,07 / +0,04 / +0,35 | 0,00 |
| `OVER_50D` | 2838 / 774 / 380 | 51,9 / 55,7 / 64,8 | 45,5 / 47,8 / 51,1 | 48,6 / 52,5 / 61,6 | −1,3 / +1,7 / +5,8 | +0,04 / +0,10 / +0,52 | 0,53 |
| `TREND_D1` | 2270 / 637 / 314 | 52,8 / 54,2 / 64,2 | 45,1 / 47,9 / 49,3 | 49,0 / 51,6 / 60,8 | −1,0 / +0,9 / +4,8 | +0,07 / +0,09 / +0,53 | 0,25 |
| `TREND_W1` | 2838 / 774 / 380 | 51,7 / 56,8 / 65,7 | 45,2 / 52,0 / 67,9 | 48,6 / 55,4 / 66,1 | −1,5 / +3,6 / +8,1 | +0,01 / +0,23 / +0,59 | 1,43 |
| `TREND_WILD` | 905 / 311 / 214 | 44,6 / 47,3 / 54,6 | 41,2 / 48,1 / 53,2 | 42,9 / 47,6 / 54,2 | −7,1 / −3,1 / −0,4 | −0,08 / +0,01 / +0,30 | 0,06 |
| `TREND_CALM` | 1365 / 326 / 100 | 58,0 / 60,7 / 80,2 | 47,9 / 47,7 / 22,2 | 53,1 / 55,5 / 75,0 | +3,0 / +4,7 / +15,9 | +0,16 / +0,17 / +1,02 | 0,94 |
| `VOTE` | 1818 / 524 / 243 | 53,8 / 56,8 / 56,5 | 47,3 / 50,8 / 46,6 | 50,8 / 53,4 / 53,5 | +0,6 / +4,0 / −0,9 | +0,08 / +0,23 / +0,22 | 0,00 |

- **Høy treff for OPP er mest at gull steg (etterpå).** I snitt over de 33 tegnene er minst 93 % av det som ligger over 50 %, selve oppgangen i siste epoke. I 2022–2024 var det alt på 1 dag, 67 % på 3 dager og 83 % på 5. Etter NED var 41–44 % riktig i siste
  epoke.
- **Den ruten som skiller seg mest fra flaks, traff dårligere enn flaks.** Det er `NOTE_1D` på 1 dag: −0,1 / −2,9 / −6,1 poeng. Score er 1,74, og taket er 2,26.
- **Renter ellers:** Ingen rute holder. Poengene for realrenten og noten er små eller skifter side mellom epokene.
- **VIX og andre markeder:** Ingen holder. Best over alle årene er `SILVER_5D` på 3 dager: +2,5 / +5,8 / +4,9 poeng. Siste epoke er ikke sikker, og den beste av 99 blir så god i 8 av 100 tilfeldige forsøk (etterpå).
- **Trend:** `TREND_W1` treffer 66 % på 5 dager i siste epoke. Flaks gir 58 %, for tegnet pekte opp 327 av 380 dager. I 2011–2021 var det samme tegnet 1,5 poeng under flaks.
- **Gull snudde litt oftere dagen etter enn flaks gir** (`GOLD_1D`: −2,4 / −1,7 / −6,2 poeng), men bevegelsen var null i snitt. Mye av utslaget i `NOTE_1D` er trolig det samme (etterpå).
- **Et spor som er funnet etterpå:** `TREND_CALM` på 1 dag, altså trenden når gull er rolig. I treffprosent, som planen dømmer på, består det ikke: +2,2 / +0,4 / +10,3 poeng. Målt i **størrelse** er det over flaks i alle epokene, +0,04 / +0,06 / +0,18 D1-ATR
  per dag, og over taket (2,36 mot 2,22). Regnes treff og størrelse sammen som 198 forsøk, er det så vidt under (2,36 mot 2,39). Det er funnet etter rundt ti måter å regne på, bare OPP bærer det, og siste epoke er 100 dager i 2025, 91 av dem OPP. Det er et
  spor, ikke et bevis.

### Hvor skarp var prøven?

- **Del 3 er grovere enn planen sier (etterpå).** Planen sa 5–8 poeng i siste epoke, men det er bare bredden på ett intervall. For å bestå halvparten av gangene må et ekte tegn ha rundt 6 poeng på 1 dag, 7,6 på 3 dager og 8,5 på 5 dager, i begge de nye
  epokene. For å bestå åtte av ti ganger trengs rundt 8, 10 og 11–12. Et ekte tegn på 3 poeng består i 1–6 % av tilfellene. Store utslag er altså lite trolige, men mindre kan ikke utelukkes.
- **Del 1 og 2 har få tilfeller i siste epoke:** 12–18 av hvert slipp og 53–197 brudd. Størrelsen på 60 minutter er sikker for de tre store. For KPI er den ikke sikker i siste epoke etter de fem første minuttene, og heller ikke på 120 minutter (1,30 ganger
  det vanlige [0,93, 1,73]). Form og vei er ikke sikkert for noen.

### Kontroll etter kjøringen

Tre kontrollører regnet tallene på nytt fra råfilene med egen kode. De leste ikke målekoden før deres egne tall var klare, men rettelsene i kalenderen hentet de fra prosjektets egen fil.

| Del | Regnet på nytt | Avvik |
|---|---|---|
| 0 og 1 | Alle 29 308 vinduer for slipp, åpninger og de to klokkene, 26 tall i hvert, og minuttprofilen for alle seks slag | Ingen etter at to definisjoner var avklart |
| 2 | Alle 5 506 brudd rad for rad, og 144 forskjeller mot kontroll-timer, mynt og speil | Ingen etter at kalenderen og kontroll-timene var avklart. Før det 5 502 brudd. Egen mynt ga høyst 0,4 poeng forskjell |
| 3 | Alle 297 rader og taket | Ingen etter at definisjonene under var avklart. Før det høyst 0,9 poeng |

**Det de ikke kunne lese ut av planen:** Kalenderen har 19 feil datoer for BNP og detaljsalg og ett feil klokkeslett for Fed, som rettes i `gx1/data/outside.py` før bruk. Kontroll-timene holder også avstand til åpningene etter klokken i London. Åtte
handelsdager med under 100 stolper er ikke med i del 3. Realrenten regnes som kjent neste dag som ikke er amerikansk helligdag. `TREND_W1` teller ikke med uken som pågår, heller ikke fredag kl. 17:00. Ingen av disse endrer et svar.

**De prøvde å velte svarene:**

- Uten de tre største slippene er KPI, jobbtall og Fed fortsatt større enn vanlig. Det er de også i dollar og i dagens ATR, da med alle slippene. Tas den største tredelen bort, er KPI ikke lenger sikkert større i siste epoke (1,29 [0,96, 1,60]).
- 108 oppdelinger av bruddene (side, ukedag, bredde, klokkeslett, trend) ga ingen som er sikre i begge de nye epokene og på samme side i den gamle.
- Del 3 gir 0 stabile også når ett og ett av årene 2022–2026 tas bort.

**Ikke regnet på nytt:** sideradene i del 1 (slipp alene, rolige dager, London-klokken), årstider og år i del 0, og `_TOUCH` i del 2. Rettelsene i kalenderen ser riktige ut, men er ikke sjekket mot en kilde utenfra.

To andre lesere gikk gjennom denne teksten før den ble lagt ut. Alle 2 619 tall i tabellene stemte med filene. De rettet formuleringer som sa mer enn tallene tåler.

### Hva det betyr for modellene

- **Modell 1 (slipp) og modell 2 (åpninger og brudd) har noe å lære om tidspunkt og størrelse, ikke vist noe om vei.** Klokkeslettet, og om det er KPI, jobbtall eller Fed, henger sammen med hvor stor den neste timen blir i alle epokene.
- **Modell 3 (1–5 dager) har ikke et bevist tegn å lære av.** En modell som trenes på disse tegnene, vil trolig mest lære at gull steg.
- Skal ikke gjøres: kjøre planen på nytt, eller endre nivåer, grenser, vinduer og tegn på de samme årene. `TREND_CALM` og London-sporet kan bare prøves på priser som ikke er brukt, med en ny plan låst først.
