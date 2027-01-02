# Kan en modell si når gull kommer til å gå langt og rent? PHASE_1D_V1

Bestilt 1. januar 2027, etter PHASE_1C_V1. **Planen låses og legges på GitHub før noen av modellene er kjørt på årene fra 2015.** Resultatet føres inn nederst, og planen endres ikke etterpå.

## Bestillingen

Fase 1C viste at vi vet når gull beveger seg mest, men ikke hvilken vei. Nå trenes en modell på **hvor mye** gull går, ikke hvilken vei: Hva er sjansen for en stor og ren bevegelse de neste 60 minuttene, og ikke småstøy eller sving begge veier (whipsaw)?

Tre slags modeller brukes: en HMM som skiller rolige og urolige perioder, LightGBM (mange små beslutningstrær) og et nett som leser stolpene i rekkefølge (TCN). HMM, andre markeder og nettet blir med videre bare når de gjør varselet bedre.

**Ingen handel, ordre, stopp, mål, lotstørrelse, spread eller penger.** Ingen priser fra 1. juli 2026 eller senere leses. Hovedvekten ligger på **2022–2024 og 2025–juni 2026**. 2011–2021 er en historisk referanse.

**Det vi vet fra før:** Disse årene er brukt i mange tidligere tester, og Fase 1C viste hvor store bevegelsene var da. Et ja her er derfor ikke et bevis for at det holder på nye priser. Fase 1C fant heller ikke at bevegelsene etter slipp og åpninger har en annen
form enn om hver stolpe gikk tilfeldig opp eller ned. Vi venter derfor at modellen kan lære **hvor mye** gull går. Om den kan lære at bevegelsen blir **ren**, er usikkert. Det har fått et eget spørsmål, nr. 8.

## Hva modellen skal svare på

`T` er starten på vinduet, og `P0` er prisen da: åpningen av M5-stolpen som begynner ved `T`. Alle priser er midt mellom kjøp og salg. Alt måles i **H1-ATR** etter Wilder med 14 timer: et snitt av utslagene i de hele klokketimene som var ferdige ved `T`, der de siste timene teller mest. 1,0 er omtrent en vanlig time.

| Navn | Hva det er |
|---|---|
| `size` | høyeste minus laveste i vinduet |
| `clean` | 1 når prisen gikk minst **1,5** fra `P0` den ene veien og under **0,5** den andre, i hele vinduet. Ellers 0. Før 2015 var rundt én av ti timer ren |

- **Starter:** hver hele og halve time, 60 minutter fram. I tillegg fem minutter over hel og halv, 55 minutter fram. Etter et slipp er det fra fem til 60 minutter etter slippet. Da er både `T` og `P0` fem minutter etter slippet.
- En start teller bare når stolpen rett før og den siste i vinduet finnes, og høyst én mangler imellom. Derfor går ingen vinduer over stengetiden 17:00–18:00 i New York. Unntaket er 148 vinduer til og med 5. juli 2012, for da var gull av og til åpent i den timen.
- Går prisen 1,5 én vei, men også 0,5 eller mer den andre, er svaret 0. Det gjelder også når den snur etter at 1,5 er nådd, slik bestillingen sier.

## Hva modellen får se

Bare det som var kjent ved `T`. Modellene får ikke vite hvilken vei prisene gikk, med to unntak: De ser om VIX steg eller falt, og nettet ser gullstolpene slik de gikk.

| Gruppe | Felter |
|---|---|
| Klokke (`CLOCK`) | minutt i New York og London, ukedag, hvilken ukedag i måneden det er, lengden på vinduet, og minutter til neste og fra forrige åpning eller fix, høyst tre timer: Tokyo 09:00 (Tokyo-tid), London 08:00, fix 10:30 og 15:00 og slutt 16:00 (London-tid), COMEX 08:20 og aksjer 09:30 (New York-tid) |
| Kalender (`CALENDAR`) | minutter til neste (høyst tre døgn) og fra forrige (høyst ett døgn) KPI, jobbtall, Fed, PPI, detaljsalg og BNP, og hvor mange av dem som kommer i vinduet. Modellen ser datoene slik de var planlagt da, også når amerikanske myndigheter var stengt og datoer ble flyttet. Fed-møtene er med fra 2013 |
| Uro i gull og aksjer (`VOLATILITY`) | H1-ATR og D1-ATR mot prisen, mot hverandre og mot de siste ukene, utslaget så langt i døgnet, i går og de siste 5 til 240 minuttene, hvor mye gull pleier å gå på samme klokkeslett målt mot H1-ATR nå (20 siste dager), hvor ofte det ble rent da (60 siste dager), VIX og endringen i den |
| HMM (`REGIME`) | sjansen for rolig og urolig neste time, ventet uro, og timer siden perioden skiftet |
| Andre markeder (`CROSS`) | bevegelse og uro siste 15 og 60 minutter i `USB10Y_USD`, sølv, USDJPY og EURUSD, mot det vanlige for hvert av dem |

- **HMM** deler timene i tre slag, fra rolig til urolig. Den ser på hvor stor timen var mot det vanlige på samme klokkeslett de siste 60 dagene. Den lærer bare av årene før testen. Når den varsler, bruker den bare timer som var ferdige, aldri senere timer.
  Timer med under seks M5-stolper, som på helligdager, hopper den over.
- **Sølv** i femminutter finnes fra oktober 2015 og statsnoten fra november 2011. Før det er feltene tomme. 2011–2021 sier derfor mindre om andre markeder.
- **Nettet** ser også de 96 siste M5-stolpene (åtte timer) i rekkefølge. For gull ser det størrelse og vei. For de fire andre markedene ser det bare størrelsen. Hvert varsel er snittet av gull slik det gikk og gull snudd opp ned. Derfor kan det ikke si noe om vei.

## Modellene

| Navn | Hva den ser | Hvorfor |
|---|---|---|
| `TABLE` | hvor ofte det ble rent før, på samme halvtime. Kommer det et slipp i vinduet, eller kom det for fem minutter siden, telles bare vinduer med samme slag slipp like langt unna. Er det få av dem, trekkes tallet mot snittet | enkel sammenligning, uten maskinlæring |
| `CLOCK` | klokke og kalender | **sammenligningen bestillingen ber om**, med samme læremetode som de andre |
| `MEMORY` | klokke, kalender og hvor ofte det ble rent på samme klokkeslett de siste 60 dagene | vises ved siden av: hvor mye av løftet kommer bare av at klokken er ferskere? |
| `HMM` | klokke, kalender og HMM | hva HMM gir i tillegg til klokke og kalender |
| `VOL` | klokke, kalender og uro | hva uro i gull og VIX gir |
| `NO_HMM`, `NO_CROSS` | alt uten HMM, alt uten andre markeder | hva hver av dem legger til når alt annet er med |
| `FULL` | alt | **hovedmodellen** |
| `TCN` | alt, og de siste åtte timene i rekkefølge | nettet alene |
| `BLEND` | snittet av varslene fra `FULL` og `TCN` | brukes bare hvis den slår `FULL`. To ulike læremetoder retter noe av hverandres feil, så et ja betyr at **to er bedre enn én**, ikke at rekkefølgen av stolpene gir noe |

Innstillingene er faste. Hver modell læres tre ganger med ulik tilfeldig start, og snittet brukes. For `size` varsler `CLOCK`, `FULL`, `TCN` og `BLEND` tre grenser: 50, 75 og 90 % av timene skal holde seg under dem. Der læres trærne én gang.

## Validering: alltid framover i tid

- **Ett testår om gangen, fra 2010 til juni 2026.** Modellen lærer av alt fra juni 2009 til fem døgn før 1. januar i teståret. Så varsler den hele året. Året etter lærer den på nytt, med ett år mer. Årene deles aldri tilfeldig. 2010 brukes bare til å rette sjansene og vises ikke.
- **Hvor lenge modellen lærer** (antall trær eller runder) velges på det siste året før testen, også med fem døgn mellom. For 2010–2012 er det den siste fjerdedelen av tiden før. Så lærer den på nytt av alt.
- **Kalibrering:** Er sjansene jevnt over for høye eller for lave, rettes de. Rettingen er lært av modellens egne varsler fra inntil tre testår før, for de svarene var kjent da. Alle modellene får samme behandling. Grensene for `size` flyttes på samme måte, etter hvor mye de bommet
  de tre årene før.
- **Sjansene for 2011 er dårlige hos alle modellene som lærer.** Rettingen det året er lært av varslene for 2010, og de kom fra modeller som bare hadde sett sju måneder. Det gjør løftet i Brier mot `CLOCK` for stort det året, og mot `TABLE` for lite. Hovedtallene for 2011–2021 vises
  derfor også uten 2011. Det rører ingen av kravene.

## Innstillingene

De er valgt med priser til og med 2014. 2011–2014 var testår da, så tallene for de fire årene kan bli litt for gode. Modellene i denne planen er ikke kjørt på årene fra 2015. Selve prisene fra de årene er likevel brukt i mange tidligere tester.

- **Trærne:** Seks sett ble prøvd: 7, 15 eller 31 blader i hvert tre, og minst 300 eller 1 000 starter i hvert blad. 31 blader og 1 000 starter ble valgt. Forskjellene er små: Brier for `FULL` i 2012–2014 gikk fra 0,0799 til 0,0797. Alle modellene har de samme innstillingene.
  Ellers: læringstakt 0,03, halvparten av feltene og 70 % av startene i hvert tre, 20 til 1 500 trær, og stopp når 60 nye trær ikke har hjulpet.
- **Nettet:** Bare én innstilling er prøvd: 96 stolper, seks lag, 32 kanaler, 20 % frafall og høyst 12 runder.
- **Reglene** i denne planen ble strammet inn etter fire uavhengige gjennomganger og generalprøven på 2011–2014. Målet er det samme som i bestillingen.

## Hva som måles

Hver for seg i 2011–2021, 2022–2024 og 2025–juni 2026:

- **ROC-AUC:** Ta én ren og én ikke-ren time på måfå. Hvor ofte hadde den rene fått høyest sjanse? 0,50 er ren gjetning, 1,00 er feilfritt. Før 2015 fikk klokken alene rundt 0,74, så det er den en modell må slå.
- **Brier:** hvor langt sjansene bommer i snitt. Ble timen ren, var riktig svar 1, ellers 0. Store bom teller mest. Lavere er bedre. Vises også som prosent bedre enn `CLOCK`.
- **Presisjon i topp 10 % og 20 %:** Av timene med høyest sjanse, hvor mange ble rene? Ved siden av står andelen for alle timer. Hvem som er blant de øverste, regnes på hele epoken og er først kjent etterpå. Derfor vises presisjonen, og prøven mot mynten, også med grensen fra året før, som var kjent på forhånd.
- **Kalibrering:** Sa modellen 20 %, og ble det 20 %? Timene deles i ti like store grupper, fra lavest til høyest sjanse, og lovet og sett vises for hver. **Helningen** er 1 når forskjellene modellen lover, er like store som dem vi ser. Under 1 er modellen for skråsikker:
  de høye sjansene er for høye og de lave for lave. Over 1 er den for forsiktig.
- **Størrelse (`size`):** Modellen gir tre grenser som 50, 75 og 90 % av timene skal holde seg under. **Kvantiltapet** er hvor mye de tre grensene bommer i snitt, regnet på logaritmen av `size` så store timer ikke teller alt. Lavere er bedre. Det vises også hvor mange som faktisk holdt seg under hver grense.
- **Hva de øverste 10 % og 20 % ble:** ren, stor men 0,5 eller mer også den andre veien, sving (0,5 eller mer begge veier uten å nå 1,5), eller rolig.
- **Ren eller whipsaw (`INSIDE_LARGE`):** Blant timene som gikk minst 1,5 én vei: får de rene høyere sjanse enn de andre? Hvilke timer det er, vet vi først etterpå. Tallet kan komme under 0,50, for de aller største timene går ofte begge veier. Før 2015 var det 0,31. Høy sjanse
  betyr altså oftere stor, men også oftere begge veier. Under 0,50 er modellen **ikke** et filter mot whipsaw. Det gir ingen dom.
- **Målestokken (`IN_PRICE`):** «Stor» er målt mot de siste 14 timene. Etter en rolig stund er H1-ATR lav, og da teller en mindre bevegelse i dollar som stor. Derfor vises også hvor langt de øverste gikk i prosent av prisen, mot de øverste hos `CLOCK`, og de samme varslene mot en
  roligere målestokk: snittet av H1-ATR de siste 20 dagene (`STEADY_RULER`). **Et `LIFT` i `clean` kan komme av at H1-ATR er lav. Vi sier at gull faktisk går lenger bare når de
  øverste 10 % hos `FULL` går lenger enn de øverste 10 % hos `CLOCK` på den rolige målestokken (`steady` i `IN_PRICE`), med hele intervallet over 0 i begge de nye epokene.** Forskjellen i prosent av prisen, de øverste 20 % og hvor mange som ble rene på den rolige målestokken, vises
  ved siden av. Det gir ingen dom, men fortelles alltid sammen med svaret på nr. 1.
- **Mot mynten (`COIN`):** Vi tar de samme vinduene med like store stolper i samme rekkefølge, men kaster mynt om hver stolpe gikk opp eller ned (200 ganger). Da ser vi hvor ofte det blir rent av tilfeldighet alene. I alle timer samlet var gull litt renere enn mynten før 2015
  (9,8 mot 9,1 %). Derfor må de øverste 10 % også slå dette vanlige forspranget.
- **Hvor:** alle 60-minutters starter (`ALL60`), slipp (`RELEASE`), fem minutter etter slipp (`AFTER5`), og i New York-tid: 03:00 (London-åpningen), 08:30 uten slipp, 09:30 (aksjer), 10:00 (London-fix 15:00) og 14:00 (Fed). Resten av timene vises samlet (`REST`).
  Noen uker i mars og oktober stiller USA og Europa klokken på ulik dato. 6–9 % av dagene er 03:00 og 10:00 derfor en time feil for London.

**Usikkerhet:** Vi trekker ukene i epoken på nytt 2 000 ganger og ser hvor mye svaret svinger. Intervallet er der 95 av 100 svar havner. Alle modellene får de samme ukene. Rolige og urolige tider varer ofte lenger enn en uke, så intervallene er for smale, særlig for Brier (rundt halvannen gang i 2012–2014). Derfor regnes
alle spørsmålene unntatt nr. 7 også med **åtte uker på rad** trukket samlet. **Et ja må holde på begge måter.** Siste epoke har bare ti slike blokker, så også det er en grov prøve.

**Små regler som ellers kunne leses på to måter:**

- Rettingen av sjansene læres på alle starter, også dem på 55 minutter. Grensene for topp 10 % og 20 % settes blant timene tabellen handler om. Har flere timer samme sjanse ved grensen, deler de plassene likt.
- `BLEND` er snittet av de urettede varslene (log-odds). Så rettes det som de andre.
- En uke begynner søndag 17:00 i New York. Åtte uker på rad er faste blokker fra første uke i epoken.
- Mynten snur hoppet mellom to stolper sammen med stolpen.
- I prøven mot mynten, i `IN_PRICE`, med grensen fra året før og i de ti gruppene for kalibrering er timene de samme i alle trekk. Topp 10 % og 20 % med grensen satt på hele epoken finnes på nytt i hvert trekk.
- Er det rene timer i færre enn ti uker, får tabellen intet svar.

## Kravene

**`LIFT`** betyr at den ene modellen er sikkert bedre enn den andre. Den må være bedre på **både** AUC og Brier, i **både** 2022–2024 og 2025–juni 2026, og hele intervallet for forskjellen må ligge på den gode siden av 0. Forskjellen i AUC må også være **minst 0,002** i begge epokene,
for den samme modellen lært med andre tilfeldige starter skilte seg med opptil rundt 0,001 i enkeltårene 2011–2014, og en så liten forskjell skal ikke telle. `WORSE` betyr sikkert dårligere på alle fire, også med minst 0,002 i AUC. Alt annet er «ikke vist». `LIFT` sier at forskjellen er sikker, ikke at den er stor. Hvert ja fortelles derfor sammen med presisjonen i topp 10 % og 20 % for begge modellene. Forskjellen i topp 10 % er sikker bare når hele intervallet ligger over 0 i begge de nye epokene, både med enkeltuker og med åtte uker på rad, og mot hver modell spørsmålet nevner. Grensen settes på hele epoken, som i nr. 8. Ellers heter det «bedre sjanser, men ikke vist bedre signaler».

**Hovedspørsmål, alle på `ALL60`. Nr. 1–8 gjelder `clean`, nr. 9 gjelder `size`:**

| Nr. | Spørsmål | Ja betyr |
|---|---|---|
| 1 | Vet hovedmodellen noe som klokke og kalender ikke vet? | `FULL` har `LIFT` mot **både** `CLOCK` og `TABLE` |
| 2 | Vet HMM noe som klokke og kalender ikke vet? | `HMM` har `LIFT` mot **både** `CLOCK` og `TABLE` |
| 3 | Vet uro i gull og VIX noe som klokke og kalender ikke vet? | `VOL` har `LIFT` mot **både** `CLOCK` og `TABLE` |
| 4 | Trengs HMM når alt annet er med? | `FULL` har `LIFT` mot `NO_HMM`. Bare da blir HMM med videre |
| 5 | Trengs de andre markedene når alt annet er med? | `FULL` har `LIFT` mot `NO_CROSS`. Bare da blir de med videre |
| 6 | Hjelper det å ha nettet ved siden av trærne? | `BLEND` har `LIFT` mot `FULL`. Bare da blir det med videre |
| 7 | Kan prosentene tas på ordet? | For `FULL`, i begge de nye epokene: helningen er mellom 0,8 og 1,25, og sjansene er i snitt høyst 20 % for høye eller for lave. Ble 10 % av timene rene, må snittet altså ligge mellom 8 og 12 %. Her teller tallet selv, ikke intervallet |
| 8 | Blir de øverste 10 % **renere** enn tilfeldige bevegelser med like store stolper? | For `FULL`, i begge de nye epokene: andelen rene er høyere enn mynten gir, **og** forspranget på mynten er større enn for alle timer samlet. Hele intervallet må ligge over 0 for begge |
| 9 | Kan `size` varsles bedre enn klokke og kalender gjør? | `FULL` bommer mindre enn `CLOCK` (lavere kvantiltap) i begge de nye epokene, og hele intervallet viser det |

**Slik leses svarene samlet:**

- **Nr. 1 nei:** Det er ikke vist at modellen vet mer enn klokken og kalenderen. Fase 1D er ikke bestått, uansett hva de andre svarene er.
- **Nr. 1 ja, nr. 8 ikke vist:** Modellen varsler bedre enn klokken og kalenderen. Men det kan være bare fordi den vet når det blir stort. Det er ikke vist at den kjenner igjen rene bevegelser.
- **Nr. 1 ja, nr. 8 ja:** De øverste 10 % ble også renere enn tilfeldige bevegelser med like store stolper.
- **Nr. 7 nei:** Rekkefølgen kan fortsatt være riktig, men prosentene kan ikke tas på ordet.
- **Nr. 2 og 3** viser bare hva en del gir over klokken. Nr. 4, 5 og 6 avgjør om den blir med videre.
- «Ikke vist» betyr ikke at det ikke er noe der. Det kan være for lite til å ses.

**Så små forskjeller kan prøven se** (regnet på årene før 2015 og på oppdiktede tall, i 2025–juni 2026 som er den korteste epoken):

| Spørsmål | Må være omtrent så stor for å bli funnet sikkert |
|---|---|
| Nr. 1 og 3, mot `CLOCK` og `TABLE` | 0,013–0,018 i AUC |
| Nr. 2, HMM | 0,005 i AUC mot `CLOCK` og 0,008 mot `TABLE` |
| Nr. 4 og 5 | 0,003–0,004 i AUC. Er den virkelige forskjellen bare 0,002, blir den funnet omtrent hver fjerde gang, for den må måles til minst 0,002 i begge epokene |
| Nr. 6, nettet | 0,003–0,004 i AUC |
| Nr. 8, mot mynten | 3 prosentpoeng. Er forskjellen 2 poeng, blir den funnet omtrent annenhver gang |

`RELEASE` og `AFTER5` har 195 vinduer hver i 2022–2024 og 92 i 2025–juni 2026, og bare 12–36 av hvert slag slipp. De vises med tall og intervaller. De får ingen dom, for bare store forskjeller ville synes.

Et ja godkjenner ingen modell for handel. Det krever `gx1/judge/net_move.py`, nye priser og ditt vedtak.

## Det dette ikke kan vise

- **En stor bevegelse er ikke det samme som penger.** Planen sier ikke hvilken vei gull går. Et ja på nr. 1 eller nr. 8 endrer ikke det, og det er ikke et tegn på at noe kan tjenes.
- **«Stor» er ikke alltid mange dollar.** Modellen kan gi høy sjanse fordi det har vært stille, uten at gull går lenger i dollar enn vanlig på det klokkeslettet.
- Kalenderen har bare seks slags tall. Jobbkrav (torsdager) og ISM kan modellen bare ane gjennom ukedag og dato.
- Prisene er midt mellom kjøp og salg. Rett etter et slipp er de mer usikre enn ellers, og noen slipp mangler stolper, slik Fase 1C forteller.
- Vinduene ligger delvis oppå hverandre. Intervallene tar hensyn til det ved å trekke hele uker.

## Generalprøven på 2011–2014

Alt er kjørt fra ende til annen med priser til og med 2014. Tallene gjelder 45 243 timer, og 9,7 % av dem var rene. De er sett mens reglene ble laget, så de er **ikke** et resultat.

| | AUC | Brier | Rene i topp 10 % | Rene i topp 20 % |
|---|---|---|---|---|
| `TABLE` | 0,740 | 0,0819 | 28,0 % | 23,7 % |
| `CLOCK` | 0,740 | 0,0835 | 27,8 % | 23,9 % |
| `FULL` | 0,762 | 0,0813 | 30,3 % | 24,8 % |
| `TCN` | 0,762 | 0,0802 | 30,2 % | 24,8 % |
| `BLEND` | 0,764 | 0,0803 | 30,4 % | 25,0 % |

- **Målestokken:** De øverste 10 % hos `FULL` kom når H1-ATR var 10 % lavere enn vanlig. I prosent av prisen gikk de 0,48 %, mot 0,54 % hos `CLOCK`. Målt på den rolige målestokken var `FULL` ikke bedre enn `CLOCK` (AUC −0,001 [−0,007, +0,006]).
- **Mynten:** De øverste 10 % hos `FULL` var ikke renere enn mynten gir (−0,2 prosentpoeng [−1,3, +0,9]).
- **Whipsaw:** Av de store bevegelsene i de øverste 10 % gikk hver fjerde også langt den andre veien. I alle timer var det hver sjuende.

**Kontroller før låsing:**

- **Lekkasje:** Alt etter et tidspunkt ble ødelagt eller kuttet bort, på seks tidspunkter i 2011–2014. Alle varsler fram til da ble helt like.
- **Falske ja:** I 258 kjøringer med oppdiktede tall der det ikke var noe å finne, ble ingen bestått. Nr. 8 og 9 sa aldri ja der. Det var før kravene ble strengere.
- **Ombyttede uker:** Hver uke fikk svarene fra en annen uke på samme klokkeslett. Ingen spørsmål ga ja. Det viser at læringen og regnestykket ikke finner på et løft. Det viser ikke at feltene er uten lekkasje.
- **Kontrollregning:** En annen kode, skrevet fra planen og råfilene, ga de samme tallene for generalprøven.
- **Timer som måles:** 124 129 i 2011–2021, 33 904 i 2022–2024 og 16 862 i 2025–juni 2026.

## Kjøring

Fra mappen `/home/andre2/src/GX1_CURRENT`:

```
O=/home/andre2/GX1_RUNS/PHASE_1D_V1_20270101_001
scripts/gx1_capped_run.sh --class producer --mem 16G -- .venv/bin/python -m gx1.studies.phase_1d_v1 --trees $O
scripts/gx1_capped_run.sh --class producer --mem 12G --cuda-producer -- /home/andre2/src/GX1_CURRENT/.venv/bin/python -m gx1.audit.long_history_networks_v1 --kind expansion --device cuda --out-dir $O/NET_1 --years 2010-2026 --seed 1
(det samme for NET_2 med --seed 2 og NET_3 med --seed 3)
scripts/gx1_capped_run.sh --class producer --mem 16G -- .venv/bin/python -m gx1.studies.phase_1d_v1 --score $O
```

Den første lærer trærne, de tre neste nettet, og den siste regner svarene. De første lagrer varslene, men sier ikke hvor godt de traff. Den siste stopper hvis ett av nettene eller ett eneste varsel mangler, eller hvis målet, feltene eller modellene er endret etter læringen. Den svarer bare én gang.

Alt kjøres én gang fra den låste koden. Stopper noe av tekniske grunner, føres årsaken inn her, og steget kjøres på nytt uten endringer. Etterpå regnes hovedtallene på nytt fra råfilene av andre, med egen kode.

## Resultatet, 2. januar 2027

Kjørt én gang, etter at planen var låst i `007a80119`. Mappen er `PHASE_1D_V1_20270101_001`. Alle tabellene står i [PHASE_1D_V1_TABLES](PHASE_1D_V1_TABLES.md).

Kort om ordene: En **ren** time går minst 1,5 H1-ATR én vei og under 0,5 den andre. `FULL` er trærne (LightGBM) som ser alt, og `CLOCK` er de samme trærne med bare klokke og kalender. Nettet er et TCN. AUC på 0,50 er ren gjetning, og 1,00 er feilfritt. Lavere Brier er bedre. Topp 10 % er timene som fikk høyest sjanse.

**Modellen varsler litt bedre enn klokken og kalenderen (nr. 1: ja). Fase 1D er dermed bestått, for bare nr. 1 avgjør det.** Men det kan være bare fordi den vet når det blir stort, målt mot de siste 14 timene. **Det er ikke vist at den kjenner igjen rene bevegelser (nr. 8), og heller ikke at gull gikk lenger i timene den valgte enn i dem klokken valgte.**

| | 2011–2021 (referanse) | 2022–2024 | 2025–juni 2026 |
|---|---:|---:|---:|
| Antall timer | 124 129 | 33 904 | 16 862 |
| Rene, alle timer, % | 8,7 | 8,3 | 7,8 |
| AUC, `CLOCK` | 0,751 [0,744, 0,759] | 0,783 [0,770, 0,795] | 0,711 [0,691, 0,730] |
| AUC, `FULL` | 0,773 [0,766, 0,779] | 0,803 [0,792, 0,813] | 0,757 [0,741, 0,771] |
| AUC, forskjell | **+0,021** [+0,018, +0,025] | **+0,020** [+0,014, +0,026] | **+0,046** [+0,033, +0,058] |
| Brier, `CLOCK` | 0,0743 | 0,0682 | 0,0682 |
| Brier, `FULL` | 0,0728 | 0,0672 | 0,0663 |
| Brier, `FULL` bedre med | **0,0015** [0,0012, 0,0018] | **0,0010** [0,0007, 0,0014] | **0,0019** [0,0012, 0,0025] |
| Rene i topp 10 %, `CLOCK`, % | 27,7 | 31,6 | 24,2 |
| Rene i topp 10 %, `FULL`, % | 29,4 | 32,8 | 26,1 |
| Forskjell i topp 10 %, poeng | **+1,7** [+1,1, +2,3] | **+1,2** [+0,3, +2,2] | **+1,9** [+0,3, +3,2] |
| Rene i topp 20 %, `CLOCK`, % | 22,6 | 24,3 | 18,1 |
| Rene i topp 20 %, `FULL`, % | 23,5 | 24,7 | 19,8 |
| Forskjell i topp 20 %, poeng | **+0,9** [+0,6, +1,2] | +0,4 [−0,1, +0,9] | **+1,7** [+0,9, +2,6] |
| `FULL`: lovet i snitt, og ble rene, % | 8,6 og 8,7 | 7,6 og 8,3 | 7,4 og 7,8 |

**Det viktigste** (to tall med skråstrek er alltid 2022–2024 / 2025–juni 2026):

- **Forskjellen er sikker, men liten.** I topp 10 % gir `FULL` ett til to rene timer mer per hundre varsler enn klokken. Selv der ble omtrent to av tre og tre av fire timer ikke rene.
- **På en roligere målestokk, snittet av H1-ATR de siste 20 dagene, er det ikke vist noe forsprang i topp 10 %.** Der ble 30,4 / 22,8 % rene hos `FULL`, mot 30,1 / 23,2 % hos `CLOCK`. Over alle timer sorterer `FULL` fortsatt litt bedre: AUC +0,009 [+0,001, +0,017] / +0,020 [+0,003, +0,037].
- **Modellen er ikke et filter mot whipsaw.** Av de store bevegelsene i topp 10 % gikk 30,3 / 18,7 % også minst 0,5 H1-ATR den andre veien. Hos klokken var det omtrent likt, 30,4 / 17,6 %, og i alle timer 18,5 / 11,6 %.
- **Prosentene kan tas på ordet for alle timer samlet (nr. 7).** Ved slipp lovet `FULL` for lite: 33,7 / 27,0 %, og det ble 42,1 / 33,7 %. Det er tydelig i 2022–2024, men kan være tilfeldig i 2025–juni 2026. Fra fem minutter etter slippet er det ikke vist noen bom. Dette er sett på etterpå, og slippene får ingen dom.
- **Ja også på** uro i gull og VIX (nr. 3), nettet ved siden av trærne (nr. 6) og hvor stor timen blir (nr. 9).
- **Ikke vist:** HMM (nr. 2 og 4) og andre markeder (nr. 5). De blir ikke med videre.

**Bestått betyr bare at nr. 1 ble ja.** Det betyr ikke at modellen finner rene bevegelser, at gull går lenger i dollar eller at noe kan tjenes, og den sier ikke hvilken vei gull går. Årene er brukt i mange tester før, så det er heller ikke et bevis for at det holder på nye priser.
Ingen modell er godkjent for handel. Det krever `gx1/judge/net_move.py`, nye priser og ditt vedtak.

### De ni spørsmålene

| Nr. | Spørsmål | Svar | 2022–2024 | 2025–juni 2026 |
|---|---|---|---|---|
| 1 | Vet hovedmodellen noe som klokke og kalender ikke vet? | **ja** |  |  |
|  | `FULL` mot `CLOCK` | ja | AUC **+0,020**, Brier **+0,0010** | AUC **+0,046**, Brier **+0,0019** |
|  | `FULL` mot `TABLE` | ja | AUC **+0,033**, Brier **+0,0014** | AUC **+0,074**, Brier **+0,0025** |
| 2 | Vet HMM noe som klokke og kalender ikke vet? | ikke vist |  |  |
|  | `HMM` mot `CLOCK` | ikke vist | AUC **+0,0042**, Brier +0,0002 | AUC +0,0041, Brier −0,0000 |
|  | `HMM` mot `TABLE` | ikke vist (holdt bare med enkeltuker) | AUC **+0,017**, Brier **+0,0006** | AUC **+0,033**, Brier +0,0006 |
| 3 | Vet uro i gull og VIX noe som klokke og kalender ikke vet? | **ja** |  |  |
|  | `VOL` mot `CLOCK` | ja | AUC **+0,018**, Brier **+0,0009** | AUC **+0,045**, Brier **+0,0018** |
|  | `VOL` mot `TABLE` | ja | AUC **+0,031**, Brier **+0,0013** | AUC **+0,073**, Brier **+0,0024** |
| 4 | Trengs HMM når alt annet er med? `FULL` mot `NO_HMM` | ikke vist | AUC −0,0005, Brier −0,0001 | AUC −0,0015, Brier −0,0001 |
| 5 | Trengs de andre markedene når alt annet er med? `FULL` mot `NO_CROSS` | ikke vist | AUC +0,0017, Brier +0,0001 | AUC +0,0010, Brier +0,0001 |
| 6 | Hjelper det å ha nettet ved siden av trærne? `BLEND` mot `FULL` | **ja** | AUC **+0,0030**, Brier **+0,0002** | AUC **+0,0067**, Brier **+0,0002** |
| 7 | Kan prosentene tas på ordet? `FULL` | **ja** | helning 0,96, lovet 7,6, ble 8,3 % | helning 0,95, lovet 7,4, ble 7,8 % |
| 8 | Blir topp 10 % renere enn mynten gir? `FULL` | ikke vist | +1,0 [−0,4, +2,5] poeng | +1,8 [−0,2, +4,0] poeng |
|  | Samme, minus forspranget alle timer har | ikke vist | +0,3 [−1,0, +1,7] poeng | +0,8 [−1,1, +2,6] poeng |
| 9 | Kan `size` varsles bedre enn klokke og kalender gjør? `FULL` mot `CLOCK` | **ja** | bommer **7,2** % [6,5, 7,9] mindre | bommer **10,1** % [9,0, 11,4] mindre |

**Slik leses tallene:**

- En time er et vindu på 60 minutter. Det begynner et nytt hver hele og halve time, så de ligger delvis oppå hverandre.
- **ja** på nr. 1 til 6 krever at modellen er sikkert bedre på både AUC og Brier i begge de nye epokene, med enkeltuker og med åtte uker på rad, og med minst 0,002 i AUC. Nr. 7, 8 og 9 har egne krav. Alt annet er «ikke vist». Det kan være noe der som er for lite til å ses.
- Pluss er alltid bedre for den som står først, også for Brier. **Uthevet** betyr at forskjellen er sikker på begge måter. For nr. 9 og i tabellen øverst gjelder det samme.
- Hakeparenteser er 95 %-intervaller med enkeltuker. De er litt for smale, for rolige og urolige tider varer lenger enn en uke. 2025–juni 2026 har bare ti blokker på åtte uker, så også den prøven er grov.

### Hva hver del gir

- **Det meste av AUC kommer av å vite hva klokken er.** Klokke og kalender alene gir 0,783 / 0,711, og `FULL` gir 0,803 / 0,757. På ett og samme klokkeslett er modellen mye svakere. Klokken 03:00, 08:30, 09:30 og 10:00 ligger AUC mellom 0,52 og 0,64, og på ingen av dem er `FULL` sikkert bedre enn `CLOCK` i begge de nye epokene. Klokken 14:00 er AUC høyere, 0,81 / 0,71, men der er det mest Fed-dagene som skiller seg ut.
- **Uro i gull og VIX (nr. 3) står for nesten hele løftet.** Med bare den i tillegg til klokke og kalender er AUC 0,801 / 0,756. I den gruppen er det også to tall om klokkeslettet: hvor langt gull pleier å gå da (siste 20 dager), og hvor ofte det ble rent da (siste 60 dager). Hva VIX gir alene, er ikke målt. I topp 10 % ble 32,7 / 25,5 % rene hos `VOL`, mot 31,6 / 24,2 % hos `CLOCK` og 30,9 / 23,9 % hos `TABLE`. I topp 20 % var det 24,6 / 20,1 %, mot
  24,3 / 18,1 % og 23,6 / 17,3 %. Forskjellen til `CLOCK` i topp 10 % er ikke sikker i 2025–juni 2026: +1,3 [−0,2, +2,8] poeng. Derfor heter det bedre sjanser, men ikke vist bedre signaler.
- **HMM er ikke vist å gi noe.** Mot `CLOCK` holder det ikke på noen av måtene. Når alt annet er med, er forskjellen omtrent 0.
- **Andre markeder (den tiårige statsnoten, sølv, USDJPY og EURUSD) er ikke vist å gi noe** når uro i gull er med.
- **Nettet blir med videre (nr. 6), men det gir lite.** I topp 10 % ble 33,3 / 25,9 % rene hos `BLEND`, mot 32,8 / 26,1 % hos `FULL`. I topp 20 % var det 25,0 / 20,1 %, mot 24,7 / 19,8 %. Også her heter det bedre sjanser, men ikke vist bedre signaler. Et ja betyr at to læremetoder
  sammen er bedre enn én. Det viser ikke at rekkefølgen av stolpene gir noe.
- **Hver for seg mot klokke og kalender:** trærne med alt ga AUC +0,020 / +0,046, nettet alene +0,022 / +0,053 og HMM +0,004 / +0,004. De to første er sikre.
- **`MEMORY`**, der klokken også vet hva som skjedde på samme klokkeslett de siste 60 dagene, henter bare inn +0,004 / +0,011. Løftet er altså ikke bare en ferskere klokke.

### Gikk gull faktisk lenger?

**Et ja på nr. 1 kan komme av at H1-ATR er lav. Etter planen sier vi at gull faktisk går lenger bare når topp 10 % hos `FULL` går lenger enn topp 10 % hos `CLOCK` på den rolige målestokken, med hele intervallet over 0 i begge de nye epokene.** Kravet er ikke nådd, så vi sier det ikke. Det betyr ikke at timene var små: I topp 10 % gikk gull 0,49 / 0,62 % av prisen hos `FULL` og 0,49 / 0,61 % hos `CLOCK`, mot 0,25 / 0,41 % i alle timer. I 2011–2021 gikk gull litt kortere hos `FULL` enn hos `CLOCK`.

| `FULL` minus `CLOCK` | 2011–2021 | 2022–2024 | 2025–juni 2026 |
|---|---:|---:|---:|
| Topp 10 %, hvor langt, rolig målestokk | −0,04 [−0,06, −0,01] | +0,00 [−0,03, +0,03] | +0,05 [−0,01, +0,13] |
| Topp 10 %, hvor langt, prosent av prisen | −0,030 [−0,038, −0,023] | −0,006 [−0,015, +0,002] | +0,003 [−0,022, +0,029] |
| Topp 20 %, hvor langt, rolig målestokk | −0,01 [−0,03, +0,00] | +0,00 [−0,02, +0,02] | +0,03 [−0,02, +0,10] |
| Topp 20 %, hvor langt, prosent av prisen | −0,011 [−0,016, −0,005] | +0,001 [−0,004, +0,006] | +0,020 [+0,003, +0,041] |
| Topp 10 %, rene på den rolige målestokken, poeng | −0,8 [−1,4, −0,2] | +0,3 [−0,6, +1,3] | −0,4 [−2,3, +1,2] |
| Topp 20 %, rene på den rolige målestokken, poeng | −0,5 [−0,8, −0,1] | −0,3 [−0,9, +0,3] | +0,1 [−0,9, +1,2] |
| AUC, rolig målestokk | +0,006 [+0,001, +0,010] | +0,009 [+0,001, +0,017] | +0,020 [+0,003, +0,037] |

Den rolige målestokken er snittet av H1-ATR de siste 20 dagene. Tabellen er bare regnet med enkeltuker. Hvor mye av løftet som kommer av lav H1-ATR, ble undersøkt etterpå og står under «Kontroll etter kjøringen».

### Rent eller bare stort?

- **Mynten (nr. 8):** Vi tar de samme timene med like store stolper, og lar en mynt bestemme om hver stolpe går opp eller ned. Topp 10 % hos `FULL` ble ikke sikkert renere enn det. Prøven finner sikkert bare forskjeller på rundt 3 poeng, så en mindre fordel kan finnes.
  I 2011–2021 lå topp 10 % sikkert under forspranget alle timer har: −1,0 [−1,7, −0,3] poeng.
- **Alle timer samlet** ble litt renere enn mynten gir, i alle tre epokene: +0,6 [+0,4, +0,7] / +0,7 [+0,4, +0,9] / +1,1 [+0,7, +1,5] poeng.
- **Ren mot whipsaw:** Blant timene som gikk minst 1,5 H1-ATR én vei, er AUC for `FULL` 0,27 [0,25, 0,29] / 0,31 [0,26, 0,36]. Det er under 0,50. De store som også gikk minst 0,5 H1-ATR den andre veien, fikk altså oftest høyere sjanse enn de rene. Høy sjanse betyr oftere stor, men også oftere begge veier.
- **Topp 10 % hos `FULL`:** 33 / 26 % ble rene, 14 / 6 % gikk minst 1,5 H1-ATR den ene veien og minst 0,5 den andre, 21 / 19 % gikk minst 0,5 begge veier uten å nå 1,5, og resten, 32 / 49 %, ble rolige.

### Slipp

«Slipp» er de 60 minuttene fra selve slippet. «T+5 til T+60» er vinduet bestillingen ba om: fra fem til 60 minutter etter slippet, målt fra prisen fem minutter etter. Slippene er få, og de får ingen dom.

| | 2011–2021 | 2022–2024 | 2025–juni 2026 |
|---|---:|---:|---:|
| Antall | 676 | 195 | 92 |
| Slipp: ble rene, % | 38,9 [35,4, 42,5] | 42,1 [35,5, 48,7] | 33,7 [23,3, 44,3] |
| Slipp: `FULL` lovet, % | 30,8 | 33,7 | 27,0 |
| Slipp: AUC, `FULL` | 0,54 [0,50, 0,59] | 0,52 [0,44, 0,61] | 0,59 [0,46, 0,72] |
| T+5 til T+60: ble rene, % | 32,4 [29,1, 35,6] | 31,8 [25,8, 37,9] | 26,1 [15,9, 36,6] |
| T+5 til T+60: `FULL` lovet, % | 31,1 | 35,1 | 24,1 |
| T+5 til T+60: AUC, `FULL` | 0,57 [0,53, 0,62] | 0,53 [0,44, 0,62] | 0,58 [0,44, 0,70] |

Ved et slipp er sjansen for en ren time fire til fem ganger så høy som i alle timer samlet. Mye av det er klokkeslettet: Klokken 08:30 ble 42 / 34 % rene med slipp og 29 / 17 % uten. Det vet klokke og kalender alene. **Hvilke slipp som blir rene, er det ikke vist at modellen vet i de nye epokene.** 0,50 er ren gjetning.

### Hvor stor timen blir

- `FULL` bommer 7,2 / 10,1 % mindre enn `CLOCK` (nr. 9). Av timene holdt 48 / 49 % seg under 50 %-grensen, 73 / 74 % under 75 %-grensen og 89 / 89 % under 90 %-grensen. Grensene holder altså godt.
- **Dette svaret kommer ikke av målestokken.** H1-ATR er kjent når timen begynner, og bommen regnes på logaritmen. Derfor blir bommen den samme enten størrelsen måles i H1-ATR eller i prosent av prisen.

### Kontroll etter kjøringen

Hovedtallene ble regnet på nytt fra råfilene med egen kode: 98 499 tall, ingen avvik. Så prøvde fire kontrollører å velte svaret, hver på sin måte. **Nr. 1 står.** Resten av denne delen er regnet etter at svaret var kjent. Det var ikke bestilt i planen, og det gir ingen dom.

**Lekkasje:** Ingen funnet.

- Alt etter 13 tidspunkter i 2022–juni 2026 ble ødelagt eller kuttet bort, og alt modellene ser ble regnet på nytt. Alt fram til da ble helt likt. Seks slike tidspunkter i 2011–2014 var prøvd før låsing.
- Trærne for hvert år fra 2022 ble lært på nytt med data som sluttet i teståret, og ett av de tre nettene for 2023 og ett for 2025. Varslene ble helt like dem i kjøringen.
- **VIX** brukes fra klokken 17:00 i New York samme dag. Da er tallet kjent på børsen, men FRED, der filen er hentet, legger det ut først neste morgen. Med VIX først fra klokken 10:00 neste hverdag ble svaret det samme: AUC +0,020 [+0,014, +0,027] / +0,046 [+0,034, +0,059].
- **Modellen bruker stolpen som lukket akkurat da timen begynte.** Med fem minutter eldre markedsdata er løftet litt mindre, men fortsatt sikkert: +0,018 [+0,012, +0,025] / +0,041 [+0,028, +0,053].

**Hvor løftet kommer fra:**

- **Lite av løftet i AUC kommer av at H1-ATR var lav da timen begynte.** Blant timer med like høy H1-ATR mot snittet av 20 dager er forskjellen like stor som før: +0,019 mot +0,020 og +0,047 mot +0,046. I 2011–2021 kom omtrent en sjuendedel derfra.
- **Planens forbehold står likevel.** Måles de rene timene på den rolige målestokken, er løftet i AUC under halvparten så stort (+0,009 / +0,020), og i topp 10 % er det ikke vist. Modellen er lært på H1-ATR og gir høyere sjanse når den er lav. Blant timer med like høy H1-ATR er løftet på den rolige målestokken +0,020 / +0,043.
- **Hvorfor er det ikke vist at gull går lenger hos `FULL` enn hos `CLOCK` i topp 10 %?** `FULL` velger oftere timer der H1-ATR er lav. Det spiser opp nesten hele gevinsten i 2022–2024 og rundt halvparten i 2025–juni 2026. Får `CLOCK` velge like mange timer på samme halvtime og med like høy H1-ATR, gikk gull omtrent 3 / 6 % lenger hos `FULL` på den rolige målestokken. Lar vi klokkens timer styre fordelingen i stedet, er det bare 1,3 / 2,5 %. I prosent av prisen er forskjellen omtrent 1 / 3 % og ikke sikker.
- **Omtrent halvparten** av løftet i AUC kommer av hvor mye gull svingte de siste 15 til 60 minuttene, målt mot H1-ATR. En enkel regel med fem tall, der klokkens sjanse er ett av dem, gir rundt 60 % av løftet. Får regelen også bøye seg, gir de samme tallene rundt 80 %. Resten får vi bare med trærne eller nettet.
- **Det meste ligger i å kjenne igjen de rolige timene**, ikke i topp 10 %. I 2025–juni 2026 lå 83 % av de rene timene i den øverste halvdelen hos `FULL`, mot 74 % hos `CLOCK`. I topp 10 % var det 34 mot 31 %. I 2022–2024 var forskjellen mindre: 87 mot 84 % og 39 mot 38 %.

**Hvor jevnt det er:**

- `FULL` hadde høyere AUC enn `CLOCK` i alle ni halvår fra 2022, og bommet mindre i 66 / 75 % av ukene. Løftet i AUC og Brier er sikkert også uten de ti beste ukene. Forskjellen i topp 10 % er da ikke lenger sikker.
- **Løftet er større i 2025–juni 2026 fordi klokken ble dårligere, ikke fordi modellen ble bedre.** Begge falt, men klokken mest: `FULL` fra 0,803 til 0,757 og klokken fra 0,783 til 0,711. Starter fra 08:00 til 10:30 i New York ble rene i 21 % av tilfellene, mot 29 % i 2022–2024. Mellom 19:30 og 22:00, når Asia åpner, steg andelen fra 5 til 10 %.
  På samme halvtime er forspranget likt i de to epokene: +0,059 / +0,056.
- **Topp 10 % er for det meste morgenen i New York.** 94 / 89 % av timene begynner mellom 08:00 og 11:30. En fast regel uten modell, de fem startene fra 08:00 til 10:00 hver hverdag, ga 30,6 / 23,0 % rene. Like mange timer valgt av `FULL` ga 32,2 / 25,1 %.
- **82 / 74 % av topp 10 % er de samme timene som hos klokken.** De `FULL` bytter inn, ble oftere rene enn dem den slipper: 28 mot 21 % og 23 mot 15 %. På den rolige målestokken er det ikke vist.

**Slipp, 2022–juni 2026:**

- **Akkurat ved Fed-vedtaket sier `FULL` altfor lave sjanser:** 7 %, og 13 av 35 (37 %) ble rene. Den enkle tabellen sa 34 % og nettet 33 %. Trærne må ha minst 1 000 starter i hvert blad, og Fed har bare rundt åtte møter i året. Trolig blandes derfor vedtaket med de rolige timene rett før.
- **Fem minutter etter vedtaket** traff den bedre: 30 %, og 10 av 35 (29 %) ble rene.
- **Ved jobbtall** sa den også for lite: 35 %, og 27 av 51 (53 %) ble rene. Ved de andre slippene stemte det: 35 %, og 73 av 201 (36 %) ble rene.

Til slutt leste fire andre gjennom denne teksten. To av dem regnet tallene i denne delen på nytt med egen kode, unntatt lekkasjeprøvene. De rettet to avrundinger og flere setninger som sa mer enn tallene tåler.

### Om kjøringen

- **Steget for det tredje nettet stoppet én gang av tekniske grunner.** Vakten som måler varmen på skjermkortet, fikk ikke svar i tide og avbrøt. Kortet hadde 63 grader, og grensen er 65. Steget ble kjørt på nytt uten endringer, med samme låste kode og samme tilfeldige start. Ingen svar var regnet da. Den stoppede mappen er `PHASE_1D_V1_20270101_001_STOPPED_004545`.
- **En feil i planteksten over:** I generalprøven står AUC for `BLEND` som 0,764. Det riktige er 0,763. Den låste teksten er ikke endret, og ingen krav bygger på tallet.
- **Sjansene for 2011 er dårlige hos alle modellene som lærer**, slik planen sa på forhånd. Derfor er løftet i Brier i 2011–2021 for stort mot `CLOCK` (+0,0015, og +0,0012 uten 2011) og for lite mot `TABLE` (+0,0011, og +0,0014 uten 2011). AUC endrer seg nesten ikke.
- Hvert testår er varslet av modeller som bare hadde lært av årene før, med minst fem døgn mellom. Ingen priser fra 1. juli 2026 eller senere er lest.
- **Ikke kontrollert:** om kildefilene er rettet i ettertid, og nøyaktig hvilken dag nye slippdatoer ble kjent da USA stengte statsapparatet i 2025 og 2026.

### Hva det betyr for modellene

- **Videre blir trærne uten HMM og uten andre markeder, og nettet ved siden av.** Slike trær er `VOL`, og de traff nesten like godt som `FULL`. Men snittet av `VOL` og nettet er ikke målt, og nettet som ble prøvd, så også HMM og de andre markedene. Koden for alt blir stående.
- **Modellen sier litt bedre enn klokken hvor stor den neste timen trolig blir.** Det er ikke vist at den vet om bevegelsen blir ren, og den sier ikke hvilken vei.
- **Skal ikke gjøres:** kjøre planen på nytt, eller endre mål, felter og innstillinger og prøve igjen på de samme årene til noe består.
- **Kan bare prøves med en ny plan låst først:** det samme målet på den rolige målestokken, egne sjanser for slipp, eller den låste modellen uendret på nye priser. Nye priser betyr priser fra 1. januar 2027, og de krever ditt vedtak.
