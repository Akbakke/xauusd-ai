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
