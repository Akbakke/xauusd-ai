# Kan en modell si når gull svinger mye og rent, målt med en rolig målestokk? PHASE_1D_V2

Bestilt 2. januar 2027, etter [PHASE_1D_V1](PHASE_1D_V1.md). **Planen låses og legges på GitHub før noen av de nye modellene er kjørt på årene fra 2015.** Resultatet føres inn nederst, og planen endres ikke etterpå.

## Hvorfor en ny plan

Modellen i PHASE_1D_V1 varslet litt bedre enn klokke og kalender. Men to ting var ikke gode nok:

1. **Målestokken.** «Stor» var målt mot H1-ATR akkurat da, altså de siste 14 timene. Etter en rolig stund teller da en liten bevegelse som stor. Det ble ikke vist at gull faktisk svingte mer i timene modellen valgte, enn i dem klokken valgte.
2. **Slipp.** Ved slipp av amerikanske tall lovet modellen for lite. Ved selve Fed-vedtaket sa trærne 7 %, og 13 av 35 (37 %) ble rene.

Nå måles alt mot en **rolig målestokk**: snittet av H1-ATR de siste 20 handelsdagene. Og slippene får **egne sjanser**. Ellers er målet det samme som i bestillingen av Fase 1D.

**Ingen handel, ordre, stopp, mål, lotstørrelse, spread eller penger.** Ingen priser fra 1. juli 2026 eller senere leses. Hovedvekten ligger på **2022–2024 og 2025–juni 2026**. 2011–2021 er en historisk referanse.

## Det vi vet på forhånd

**Dette kan ikke bli et bevis, og et ja vil ikke overraske.** Årene er de samme som i PHASE_1D_V1, og endringene er valgt fordi vi så hva som gikk galt der. Dette vet vi alt om 2022–2024 / 2025–juni 2026:

- **Nr. 1, 2 og 3:** Den gamle modellen sorterte litt bedre enn klokken på den rolige målestokken (AUC +0,009 / +0,020). Det var ikke vist i de øverste 10 %. Men blant timer med like høy H1-ATR var løftet +0,020 / +0,043, og gull svingte omtrent 3 / 6 % mer. Den nye modellen får lære nettopp dette.
- **Nr. 6:** Modellen lovet for lite ved slipp.
- **Nr. 7 og 10:** Nettet ved siden av trærne ga et lite løft, og størrelsen ble varslet 8 / 11 % bedre enn hos klokken.
- **Nr. 9:** En formel med fem tall, nesten lik `RULE`, ga rundt 80 % av løftet. Den ble laget etter at svarene var sett.

Bare nye priser kan vise at noe holder.

## Hva modellen skal svare på

`T` er starten på vinduet, og `P0` er prisen da: åpningen av M5-stolpen som begynner ved `T`. Alle priser er midt mellom kjøp og salg.

**Målestokken** er snittet av H1-ATR (Wilder, 14 timer) over de 5 520 siste M5-stolpene som var ferdige ved `T`, som er 20 handelsdager. Helt i begynnelsen av 2009 holder det med halvparten. Den er kjent ved `T` og flytter seg lite fra dag til dag.

| Navn | Hva det er |
|---|---|
| `size` | høyeste minus laveste i vinduet, delt på målestokken |
| `clean` | 1 når prisen gikk minst **1,5** ganger målestokken fra `P0` den ene veien og under **0,5** den andre, i hele vinduet. Ellers 0 |

Grensene 1,5 og 0,5, startene, vinduene på 60 minutter og vinduet fra fem til 60 minutter etter et slipp er de samme som i PHASE_1D_V1. Der står det også at et vindu bare teller når stolpene finnes. Det vet man først når vinduet er over. Fra den kjøringen (`STEADY_RULER.csv`) vet vi at 8,7 / 8,3 / 8,9 % av timene er rene på denne målestokken i 2011–2021 / 2022–2024 / 2025–juni 2026.

## Hva modellen får se

Det samme som i PHASE_1D_V1, unntatt det som ikke var vist å gi noe der: HMM og de fire andre markedene er tatt ut. Koden for dem blir stående.

| Gruppe | Felter |
|---|---|
| Klokke og kalender | som før |
| Uro i gull og VIX | som før, men utslagene de siste 5 til 240 minuttene, og hvor mye gull pleier å svinge på samme klokkeslett, måles med den rolige målestokken. Ett felt sier hvor høy H1-ATR er nå mot målestokken. Hvor ofte det ble rent på samme klokkeslett de siste 60 dagene, gjelder det nye målet |

VIX regnes som kjent fra klokken 17:00 i New York samme dag, som før. Filen vi har, legges ut først neste morgen. I PHASE_1D_V1 ble svaret det samme med VIX først fra neste morgen.

Nettet ser de 96 siste gullstolpene, målt med den samme målestokken, og de samme feltene som trærne.

## Modellene

| Navn | Hva det er | Hvorfor |
|---|---|---|
| `TABLE` | hvor ofte det ble rent før på samme halvtime, og ved samme slag slipp | enkel sammenligning, uten maskinlæring |
| `RULE` | en enkel formel (logistisk regresjon) med fem tall: sjansen `TABLE` gir, hvor mye gull svingte de siste 3 og de siste 12 stolpene (15 og 60 minutter), hvor mye det pleier å svinge på samme klokkeslett, og hvor høy H1-ATR er nå mot målestokken. Alle fem regnes som logaritmer. Hvert tall får én vekt, og kvadratet av det får én til, så linjen kan bøye seg. Mangler et tall, regnes det som vanlig | er maskinlæring bryet verdt, eller holder en formel? |
| `CLOCK` | trær som bare ser klokke og kalender | **sammenligningen bestillingen ber om** |
| `TREES` | trær som også ser uro i gull og VIX | |
| `NET` | nettet (TCN) | |
| `MODEL` | snittet av `TREES` og `NET`, med egne sjanser for slipp | **hovedmodellen** |
| `PLAIN` | `MODEL` uten egne sjanser for slipp | hva slippdelen gir |
| `V1` | varslene fra `BLEND` i PHASE_1D_V1, slik de ble lagret. De får i tillegg vite hvor høy H1-ATR er mot målestokken, for det er kjent ved `T`. Det skjer med en logistisk regresjon på varselet, dette tallet og kvadratet av det, lært på de samme varslene fra inntil tre testår før. Så rettes sjansene som hos de andre. `BLEND` så også HMM og andre markeder | lønner det seg å lære direkte på den rolige målestokken? |

Alle innstillinger for trærne og nettet er uendret fra PHASE_1D_V1. Ingenting er prøvd på nytt.

Når `RULE` lærer hvor mye den skal stole på `TABLE`, deles læringsårene i fem deler etter tid. Hver del får tallene fra en `TABLE` som er telt uten den delen. Ellers ville formelen stolt for mye på `TABLE`.

**Egne sjanser for slipp:**

- Et vindu har med et slipp å gjøre når slippet kommer akkurat ved `T` (`AT`), kom fem minutter før (`AFTER`) eller kommer senere i vinduet (`BEFORE`). Vinduene på 55 minutter er med. Ett slipp gir derfor vanligvis fire vinduer: to før, ett ved og ett etter. De telles hver for seg, selv om de ligner på hverandre.
- Flyttingen har to deler: én for tidspunktet (tre tall), og én for hvert slag slipp ved hvert tidspunkt (seks slag ganger tre, altså 18 tall). Alle 21 læres samlet av hvor mye den samme modellen bommet på slike vinduer i testårene før. Er det to slipp samtidig, telles tidspunktet én gang, og begge slagene legges til.
- Få tilfeller flytter mindre enn mange. For det som er særskilt for ett slag, flyttes sjansen omtrent en tredel av bommen etter 8 ganger, rundt 60 % etter 30 og nesten 80 % etter 60. Er heller ikke tidspunktet sett før, flyttes den rundt 70 % alt etter 8 ganger. For den som vil regne etter: Det er en logistisk regresjon som starter fra modellens egen sjanse. Hver flytting holdes mot null med standardavvik 1 for tidspunktet og 0,5 for slaget, i log-odds.
- Det læres av testårene fra 2012 og fram til året før. 2011 og 2012 får selv ingen flytting. 2011 er ikke med i læringen, for ved slipp lovet alle modellene for mye det året. Sjansene var rettet etter varsler fra 2010, og de kom fra modeller som bare hadde sett noen måneder. Det ble valgt etter generalprøven på årene før 2015.
- **Alle modellene får det samme**, også `CLOCK`, `TABLE`, `RULE` og `V1`. Det kan likevel endre forskjellen mellom dem litt. Derfor vises `MODEL` mot `CLOCK`, `TABLE` og `RULE` også uten noen flytting (`AGAINST_UNMOVED.csv`).

## Validering

Som i PHASE_1D_V1: ett testår om gangen fra 2010 til juni 2026, lært bare av årene før, med minst fem døgn mellom. Aldri tilfeldig deling. Sjansene rettes etter modellens egne varsler fra inntil tre testår før. Etterpå flyttes de for slippene. Modellene skifter år etter UTC, og tabellene etter New York.

AUC, Brier, presisjon i topp 10 % og 20 %, kalibrering, kvantiltap, mynten, de faste klokkeslettene og usikkerheten regnes som i PHASE_1D_V1, hver for seg i 2011–2021, 2022–2024 og 2025–juni 2026. Mynten bruker også den rolige målestokken. Den kastes 200 ganger for hvert vindu, og i kontrollen regnes den helt nøyaktig. Ligger en grense i nr. 4 så nær 0 at det avgjør svaret, vises begge. Alle spørsmål unntatt nr. 5 regnes både med enkeltuker og med åtte uker på rad. **Et ja må holde på begge måter.**

Nytt er `BEFORE30`, vinduer på 60 minutter der et slipp kommer senere i vinduet, nesten alltid etter 30 minutter, og `ANY_RELEASE`, som er `RELEASE`, `AFTER5` og `BEFORE30` samlet.

**Kort om ordene:**

- **AUC:** Ta én ren og én annen time på måfå. Hvor ofte fikk den rene høyest sjanse? 0,50 er ren gjetning, 1,00 er feilfritt.
- **Brier:** hvor mye sjansene bommer i snitt. Lavere er bedre.
- **Kvantiltap:** hvor mye varselet om størrelsen bommer. Lavere er bedre.
- **Helningen** er 1 når forskjellene modellen lover, er like store som dem vi ser.
- **Mynten:** Vi lar hver av stolpene i vinduet gå opp eller ned på måfå, med samme størrelse som i virkeligheten, og teller hvor ofte det blir rent da.
- **Intervallet** er der 95 av 100 svar havner når ukene trekkes på nytt. «Sikkert bedre» betyr at hele intervallet ligger på den gode siden av 0.

## Kravene

`LIFT` er som før: sikkert bedre på **både** AUC og Brier i **både** 2022–2024 og 2025–juni 2026, og minst 0,002 i AUC i begge.

Alle spørsmål unntatt nr. 6 gjelder `ALL60`, altså alle 60-minutters starter.

| Nr. | Spørsmål | Ja betyr |
|---|---|---|
| 1 | Vet modellen noe som klokke og kalender ikke vet? | `MODEL` har `LIFT` mot **både** `CLOCK` og `TABLE` |
| 2 | Blir flere av de øverste 10 % rene enn hos klokken? | andelen rene i topp 10 % hos `MODEL` er høyere enn hos **både** `CLOCK` og `TABLE`. Hele intervallet må ligge over 0 i begge de nye epokene |
| 3 | Svinger gull mer i dem, målt mot de siste 20 dagene? | snittet av `size` (høyeste minus laveste, altså begge veier) i topp 10 % hos `MODEL` er større enn hos `CLOCK`. Hele intervallet må ligge over 0 i begge de nye epokene |
| 4 | Blir de øverste 10 % **renere** enn tilfeldige bevegelser med like store stolper? | andelen rene er høyere enn mynten gir, **og** forspranget på mynten er større enn for alle timer samlet. Hele intervallet må ligge over 0 for **begge**, i begge de nye epokene |
| 5 | Kan prosentene tas på ordet? | i begge de nye epokene er helningen mellom 0,8 og 1,25, og sjansene er i snitt høyst 20 % for høye eller for lave. Her teller tallet selv |
| 6 | Blir sjansene bedre av at slipp får sine egne? | for slippene samlet (`ANY_RELEASE`, 2022–juni 2026) bommer `MODEL` mindre enn `PLAIN` (lavere Brier), og hele intervallet for forbedringen ligger over 0. **I tillegg**, der tallet selv teller: `MODEL` bommer mindre i hver av de to epokene, og sjansene er samlet i snitt høyst 20 % for høye eller for lave |
| 7 | Hjelper nettet ved siden av trærne? | `MODEL` har `LIFT` mot `TREES`. Bare da blir det med videre |
| 8 | Lønte det seg å lære på den rolige målestokken? | `MODEL` har `LIFT` mot `V1` |
| 9 | Trengs maskinlæring, eller holder en formel? | `MODEL` har `LIFT` mot `RULE` |
| 10 | Kan størrelsen varsles bedre enn klokke og kalender gjør? | `MODEL` har lavere kvantiltap enn `CLOCK` i begge de nye epokene, og hele intervallet viser det |

**Bestått betyr at nr. 1, 2 og 3 alle er ja. Det sier bare at uro varer litt.** Er gull mer urolig enn vanlig nå, svinger det ofte mye den neste timen også. Modellen ser det, men klokken gjør ikke det. Kravene er prøvd på oppdiktede markeder der hver stolpe er et rent myntkast, så ingen kan vite når det blir rent, bare når det blir stort:

| Oppdiktet marked | Nr. 4 ja | Nr. 1, 2 og 3 alle ja |
|---|---:|---:|
| To like gode modeller | 0 av 237 | 0 av 237 |
| `RULE` mot `CLOCK` og `TABLE`, sterk uro som varer | 0 av 118 | 107 av 118 |
| `RULE` mot `CLOCK` og `TABLE`, svak uro som varer | 0 av 119 | 13 av 119 |

`RULE` er her formelen slik den var før den siste rettingen.

Av bare flaks kom det altså ingen ja. Men bestått betyr **ikke** at modellen kjenner igjen rene bevegelser (det er nr. 4), og **ikke** at maskinlæring trengs (det er nr. 9). De tre svarene fortelles alltid sammen.

**Slik leses svarene:**

- **Nr. 1 ja, men ikke nr. 2 eller 3:** Modellen sorterer timene bedre, men det er ikke vist at timene den velger er bedre enn klokkens. Ikke bestått.
- **Nr. 3** gjelder målestokken, altså mot de siste 20 dagene. Et ja betyr ikke at gull gikk lenger **én** vei, og ikke at det ble flere dollar. Forskjellen i prosent av prisen vises ved siden av. Vi sier «mer også i prosent av prisen» bare når det intervallet også er over 0 i begge de nye epokene, på begge måter.
- **Nr. 4 ikke vist:** Det kan være at modellen bare vet når det blir stort, ikke når det blir rent. **Nr. 4 ja, men med lite forsprang:** Det kan komme av at alle timer er litt renere enn mynten. I oppdiktede markeder der alle timer var like mye renere enn mynten, sa nr. 4 ja i 6 av 122.
- **Nr. 6** prøves på de samme slippene der vi så feilen, så et ja er ventet og er ikke et bevis. Ikke vist sier lite: Er bommen så liten som i PHASE_1D_V1 og bare akkurat ved slippet, blir den nesten aldri funnet (14 av 400 oppdiktede forsøk).
- **Nr. 7 ja** betyr at to læremetoder sammen er bedre enn én, ikke at rekkefølgen av stolpene gir noe. **Nr. 7 ikke vist:** Nettet blir ikke med videre. «Bestått» gjelder da bare snittet som ble prøvd, ikke trærne alene.
- **Nr. 8 ikke vist er ventet.** Da `V1` fikk vite hvor høy H1-ATR var mot målestokken, var forskjellen i generalprøven nesten borte. Et ja betyr bare at modellen slår de gamle varslene slik vi har oversatt dem. `V1` får ikke bruke sine egne varsler om størrelsen. Med dem sorterte den litt bedre enn `MODEL` i 2012–2014 (AUC 0,003).
- **Nr. 9 ja** betyr at modellen slår akkurat denne enkle formelen, ikke at ingen formel holder. I generalprøven falt forspranget i AUC fra 0,011 til 0,007 da formelen også fikk gange de fem tallene med hverandre, og i topp 10 % var det da ikke vist.
- **Nr. 9 ikke vist:** Da er det ikke vist at maskinlæring gir noe mer enn formelen. Er `RULE` selv sikkert bedre enn både `CLOCK` og `TABLE`, bør den foretrekkes, for den er enklest.
- «Ikke vist» betyr ikke at det ikke er noe der. Det kan være for lite til å ses.

`RELEASE`, `AFTER5` og `BEFORE30` vises hver for seg, og hvert slag slipp vises med lovet og sett. De får ingen egen dom, for de er for få. **Hvilke** slipp som blir rene, er ikke et eget krav, men AUC vises.

**Så små forskjeller kan prøven se**, grovt regnet. Intervallene fra PHASE_1D_V1 på denne målestokken er ganget med hvor mye bredere de ble i generalprøven (1,1 til 4,5 ganger, mest i det urolige 2013). Er forskjellen så stor, blir den funnet omtrent fire av fem ganger **i én epoke**. Et ja krever begge epokene, og da er det høyst rundt to av tre:

| Spørsmål | 2022–2024 | 2025–juni 2026 |
|---|---:|---:|
| Nr. 1, AUC mot `CLOCK` | 0,017–0,040 | 0,034–0,079 |
| Nr. 2, rene i topp 10 % mot `CLOCK` | 1,5–2,4 poeng | 2,8–4,7 poeng |
| Nr. 3, `size` i topp 10 % mot `CLOCK` | 0,05–0,18 | 0,12–0,45 |

Et ja godkjenner ingen modell for handel. Det krever `gx1/judge/net_move.py`, nye priser og ditt vedtak.

## Det dette ikke kan vise

- **At det holder på nye priser.** Det kan bare priser fra 2027 vise.
- **Hvilken vei gull går.** Modellen sier det aldri.
- **At noe kan tjenes.** En stor bevegelse er ikke det samme som penger.
- **Målestokken er rolig, ikke fast, og den henger etter.** De første dagene etter at gull blir urolig, er den for lav. Da teller flere timer som store. Modellen ser dette, men klokken gjør det ikke. Varer uroen i flere uker, blir målestokken høyere, og «stor» krever da flere dollar.
- Hvilke timer som er blant de øverste 10 % i en epoke, vet man først når epoken er over. Derfor vises presisjonen og mynten også med grensen fra året før.
- Prisene rett etter et slipp er mer usikre enn ellers, og noen slipp mangler stolper.

## Generalprøven på 2011–2014

Alt er kjørt fra ende til ende på 2010–2014 før låsingen, i `/home/andre2/GX1_RUNS/PHASE_1D_V2_DEV_20270102_002`. Tallene gjelder 45 243 timer i 2011–2014, og 9,6 % av dem var rene. **Dette er ikke et resultat:** Årene er brukt til å rette koden og planen.

| Modell | AUC | Brier | Rene i topp 10 %, % | Rene i topp 20 %, % | `size` i topp 10 % |
|---|---:|---:|---:|---:|---:|
| *Alle timer* | | | 9,6 | 9,6 | 1,05 |
| `TABLE` | 0,722 | 0,0816 | 26,7 | 23,8 | 1,91 |
| `RULE` | 0,775 | 0,0788 | 30,5 | 25,3 | 2,13 |
| `CLOCK` | 0,712 | 0,0839 | 26,2 | 23,3 | 1,86 |
| `TREES` | 0,780 | 0,0786 | 30,7 | 25,9 | 2,11 |
| `NET` | 0,786 | 0,0776 | 31,7 | 26,4 | 2,18 |
| `MODEL` | 0,785 | 0,0778 | 31,5 | 26,3 | 2,17 |
| `V1` | 0,766 | 0,0792 | 30,7 | 26,0 | 2,14 |

- **Mot klokken:** `MODEL` hadde AUC +0,074 [+0,056, +0,093], +5,4 poeng [+3,8, +6,9] flere rene i topp 10 %, og `size` var +0,31 [+0,21, +0,43] større der.
- **I prosent av prisen** var det siste ikke sikkert: +0,022 [−0,008, +0,058].
- **`RULE` alene** slo også klokken klart: AUC +0,064, +4,3 poeng og +0,27. Nr. 1 til 3 er derfor lette å få ja på med denne målestokken. `MODEL` var litt bedre enn `RULE`: AUC +0,010 [+0,006, +0,013].
- **Mynten (nr. 4):** De øverste 10 % hos `MODEL` lå 1,3 poeng **under** forspranget alle timer har [−2,4, −0,3]. De ble altså oftere store, men ikke renere.
- **Helningen** var 0,80, altså helt på grensen. De øverste 10 % fikk i snitt 33,7 % sjanse, og 31,5 % ble rene.
- **Den gamle modellen** (`V1`) var like god så langt vi kan se, når den fikk vite hvor høy H1-ATR var mot målestokken. Uten 2011 var forskjellen i AUC +0,002 [−0,000, +0,005].
- **Slipp:** Flyttingen er bare prøvd i 2013 og 2014, for det er de eneste årene med noe å lære av. Der bommet `MODEL` litt mindre enn `PLAIN`. Det sier lite om hvordan det går med mange år bak seg.
- **Lekkasje:** Alle priser, svar, VIX-tall og kalenderlinjer etter et tidspunkt ble ødelagt, og trærne ble lært på nytt. Ingen sjanse før tidspunktet flyttet seg.
- **Regnet på nytt** av andre med egen kode: 100 555 tall sammenlignet, ingen avvik.
- **Størrelsen** ble varslet 14 % bedre enn hos klokken.
- **Første generalprøve** (`…_DEV_20270102_001`) brukte en eldre kode. Etter den ble fire ting rettet: 2011 ble tatt ut av slippdelen, `V1` fikk vite H1-ATR mot målestokken, `RULE` lærer av en `TABLE` som ikke har sett svarene, og tabellene med mynten og grensen fra året før kom med.

## Kjøring

Fra mappen `/home/andre2/src/GX1_CURRENT`:

```
O=/home/andre2/GX1_RUNS/PHASE_1D_V2_20270102_001
scripts/gx1_capped_run.sh --class producer --mem 16G -- .venv/bin/python -m gx1.studies.phase_1d_v2 --trees $O
scripts/gx1_capped_run.sh --class producer --mem 12G --cuda-producer -- /home/andre2/src/GX1_CURRENT/.venv/bin/python -m gx1.audit.long_history_networks_v1 --kind steady --device cuda --out-dir $O/NET_1 --years 2010-2026 --seed 1
(det samme for NET_2 med --seed 2 og NET_3 med --seed 3)
scripts/gx1_capped_run.sh --class producer --mem 16G -- .venv/bin/python -m gx1.studies.phase_1d_v2 --score $O
```

Den første lærer `TABLE`, `RULE` og trærne, de tre neste nettet, og den siste regner svarene. De første lagrer varslene, men sier ikke hvor godt de traff. Den siste stopper hvis noe mangler, eller hvis målet, feltene eller modellene er endret etter læringen. Den svarer bare én gang.

Alt kjøres én gang fra den låste koden. Stopper noe av tekniske grunner, føres årsaken inn her, og steget kjøres på nytt uten endringer. Etterpå regnes hovedtallene på nytt fra råfilene av andre, med egen kode.
