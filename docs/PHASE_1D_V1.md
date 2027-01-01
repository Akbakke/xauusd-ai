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
