# Holder det på nye priser? PHASE_1D_2027_V1

Bestilt 2. januar 2027, etter [PHASE_1D_V2](PHASE_1D_V2.md). **Planen og modellene låses nå, før en eneste pris fra 2027 er lest.** Resultatet føres inn nederst når prøven er gjort, og planen endres ikke etterpå.

## Kort fortalt

- **Hva:** Modellen `PLAIN` og formelen `RULE` fra PHASE_1D_V2 er lært en siste gang, på gullpriser til og med 25. juni 2026, og låst. De prøves **én gang** på gullpriser fra 2027.
- **Når:** Det som teller, er **78 hele uker**, fra mandag **8. mars 2027** til fredag 1. september 2028. Svaret kan tidligst regnes ut **9. september 2028**.
- **Hvorfor så lenge:** Etter ett år ville en modell som er like god som før, fått ja i omtrent tre av fire prøver. Med 78 uker ble det ja i 96–98 av 100 strekk på de gamle årene.
- **Hva et ja betyr:** at modellen også på nye priser vet mer enn klokke og kalender om **når gull svinger mye**, målt mot de siste 20 dagene. Den sier aldri hvilken vei, og et ja viser ikke at noe kan tjenes.

**Et ja nå låser bare planen.** Å hente og lese prisene krever et eget ja fra deg når tiden er inne. Til da hentes ikke en eneste gullpris fra 2027 til denne prøven, heller ikke for å telle stolper.

**Ingen handel, ordre, stopp, mål, lotstørrelse, spread eller penger.**

### Hva du må gjøre, og når

| Når | Hva |
|---|---|
| Nå | Kopier mappen `C:\Users\Andre\GX1_2027_MODELLER` til en disk utenfor PC-en. Uten modellene kan ikke prøven kjøres |
| Desember 2027 | Be om at slippdatoene for 2028 føres inn. Det trengs ingen priser til det |
| 9. september 2028 eller senere | Skriv ja eller nei til å hente og lese prisene. Ingenting minner deg på det |

- **Svarer du senere**, er det fortsatt de samme 78 ukene som teller. **Svarer du nei**, skrives det her, og prisene forblir ulest.
- Hvordan gull har gått i mellomtiden, skal ikke avgjøre om prøven kjøres.
- `GX1_RULES.md` stenger i dag alle priser fra 1. juli 2026. Ditt ja i 2028 er et unntak som gjelder bare denne prøven, og det skrives inn der før noe hentes. Juli–desember 2026 forblir stengt.

## Det vi vet på forhånd

- På 2022–2024 og 2025–juni 2026 slo modellen klokke og kalender, mest fordi uro varer. De årene er brukt opp: Vi valgte målestokk og modell etter å ha sett dem. Derfor trengs nye priser.
- Det er ikke vist at timene modellen velger, er **renere** enn tilfeldige bevegelser med like store stolper. Vi venter ikke at det blir vist nå heller.
- Formelen `RULE`, med fem tall, er nesten like god i timene med høyest sjanse. Over alle timer er `PLAIN` litt bedre.
- Egne sjanser for slipp var ikke vist å hjelpe. De er tatt ut hos alle. Kjent svakhet: Ved Fed-vedtaket lover `PLAIN` for lite.

## Ordene

| Ord | Betydning |
|---|---|
| Stolpe | fem minutter med priser (M5) |
| Slipp | når USA legger fram tall som KPI og jobbtall, eller Fed sitt vedtak |
| H1-ATR | hvor mye gull vanligvis svinger på en time, regnet av de siste 14 |
| AUC | Ta én ren og én annen time på måfå. Hvor ofte fikk den rene høyest sjanse? 0,50 er gjetning, 1,00 er feilfritt |
| Brier | hvor mye sjansene bommer. Lavere er bedre |
| Kvantiltap | hvor mye varselet om størrelsen bommer. Lavere er bedre |
| Topp 10 % | den tidelen av timene som fikk høyest sjanse |
| Mynten | hvor ofte det ville blitt rent om hver stolpe gikk opp eller ned på måfå |
| Helningen | 1 når forskjellene modellen lover, er like store som dem vi ser |
| Intervallet | der 95 av 100 svar havner når ukene trekkes på nytt |

## Det som måles

Målestokken, `size` og `clean` regnes helt likt som i PHASE_1D_V2. Nytt er hvordan modellene er låst, hvor prisene leses fra, og hvordan ja avgjøres.

| Navn | Hva det er |
|---|---|
| Målestokken | snittet av H1-ATR de siste 20 handelsdagene, kjent når timen begynner |
| `size` | høyeste minus laveste i timen, delt på målestokken |
| `clean` | 1 når prisen gikk minst 1,5 ganger målestokken den ene veien og under 0,5 den andre. Ellers 0 |
| En time | et vindu på 60 minutter. Det begynner et nytt hver hele og halve time |

## Modellene

| Navn | Hva det er |
|---|---|
| `PLAIN` | **hovedmodellen:** snittet av trærne (`TREES`) og nettet (`NET`, tre utgaver) |
| `RULE` | formelen med fem tall. Den varsler bare rene timer, ikke størrelsen |
| `CLOCK` | trær som bare ser klokke og kalender |
| `TABLE` | en enkel telling av hvor ofte det ble rent på samme halvtime, og ved samme slag slipp |

- **Lært på:** alle vinduer som var ferdige senest 26. juni 2026 kl. 00:00 UTC, altså fem døgn før 1. juli. Innstillingene er de samme som i PHASE_1D_V2. Ingenting er prøvd på nytt eller valgt på nytt.
- **Sjansene** rettes med en linje som er lært av modellenes egne varsler for 2024, 2025 og første halvår 2026, slik de ble lagret i PHASE_1D_V2. Det samme gjelder grensene for størrelsen. Også dette er låst.
- **Modellene endres ikke av prisene fra 2027 og 2028.** De ser, som før, hvor ofte det ble rent på samme klokkeslett de siste 60 dagene. Hvordan de bruker det, og linjen som gjør det om til prosent, ligger fast.
- **Blir gull mye roligere eller villere enn før**, kan prosentene derfor bli feil selv om sorteringen er god. Det kan også felle nr. 2 under, for Brier teller hvor riktige sjansene er. På de gamle årene ble nr. 2 aldri stoppet av Brier alene.
- **Modellene blir 8 til 26 måneder gamle** i prøven, og `CLOCK` og `TABLE` eldes litt mer enn de andre. I generalprøven under tapte `PLAIN` 0,0005 i AUC på alderen, nettet alene 0,0009 og `CLOCK` 0,0029. På 13 gamle strekk endret alderen forspranget til trærne og formelen med mellom −0,010 og +0,007, og i snitt omtrent null. Forspranget selv var 0,03–0,11.

### Det som er låst

Modellene ligger i `/home/andre2/GX1_RUNS/PHASE_1D_2027_V1_MODELS`. De legges ikke på GitHub, men sjekksummene gjør det:

| Fil | SHA-256 |
|---|---|
| `LOCK.json` | `e9be92efc83679b23c51876c6ca0f4c6ae9f1b88dadc13fdb3c2d94222021e25` |
| `KEPT.json` | `1a886ef3a4500430c527e062388e9d7d63f14de574be8efa77c37c2423d7da13` |
| `NET_1/FROZEN_1.npz` | `b995e2056b557587e580e49ad431bcd98486ade8a806fd09bdeaca5387e88787` |
| `NET_1/FROZEN_1.json` | `69e1497535b099f505b6660ded5f9c43737458dfcaba10fa8351118a6eaba700` |
| `NET_2/FROZEN_2.npz` | `a79cdfdea2c1515a661e0451b277e72384ae7565aa3082cae93a80bb2b9833c8` |
| `NET_2/FROZEN_2.json` | `fefda4fa284182cfb743b09be683d018dab44aa743dac2409a4d91b2f4c2f7cd` |
| `NET_3/FROZEN_3.npz` | `a782ac0c6f0e01a66ab26867b3502db0b286052705c070c57a9ad787d804c2a3` |
| `NET_3/FROZEN_3.json` | `93d3bd2379b9e212672b0ab14ebdbffebaa315c7a16c4566591be138ce993e58` |

`LOCK.json` har sjekksummene til de sju andre filene. Den har også linjen som gjør hvert varsel om til prosent, hvor mye de tre grensene for størrelsen flyttes, hvor høyt varselet måtte være for å havne i topp 10 og 20 % det siste året, sjekksummen til all kode som er brukt, og versjonen av hver pakke.

- **Koden nekter å svare** hvis en av filene er endret, eller hvis den selv er en annen enn da modellene ble låst. Bare `gx1/data/checked.py` holdes utenfor. Der skal det bare komme nye sjekksummer, og forskjellen fra den låste commiten (`git diff`) legges ved svaret.
- **Mappen slettes aldri.** En kopi ligger i `C:\Users\Andre\GX1_2027_MODELLER`, sammen med generalprøven, den uavhengige kontrollen og filene de trenger. Den ligger på samme PC, så du trenger også en kopi et annet sted.

## Prisene

- **Nye priser for seg.** Juli–desember 2026 leses fortsatt ikke. Den nye tabellen begynner 1. januar 2027, og ingen gamle stolper skjøtes på.
- **Oppvarming.** Snitt over de siste dagene begynner derfor på null. Det tregeste feltet har sitt første tall etter 43 hele handelsdager. Derfor teller ingenting før **mandag 8. mars**. Prøvd på 2012–2026 sorterer trærne og formelen da like godt som med full historie. I generalprøven gjorde nettet det også.
- **45 hele dager er ventet før 8. mars.** Blir det færre enn 43, begynner tellingen den første mandagen det er nok. En hel dag har minst 100 stolper.
- **Slutten flyttes aldri.** Den er lørdag 2. september 2028 kl. 00:00 UTC (02:00 norsk tid). Da har gull alt stengt for helgen.
- **Er det priser i færre enn 70 uker, kjøres ikke prøven.**

### Kildene

De tre filene legges i `/home/andre2/GX1_DATA/research/GOLD_2027_V1`:

| Fil | Kilde | Regel |
|---|---|---|
| `XAU_USD_M5.parquet` | OANDA, øvelseskontoens tjener, `XAU_USD`, M5, kjøp, salg og midt | samme kilde og kolonner som før. Bare ferdige stolper |
| `VIXCLS.csv` | FRED, `VIXCLS` | bare dagene fra 1. januar 2027 til 1. september 2028. Regnes som kjent fra 17:00 i New York samme dag, som før, selv om filen kommer først neste morgen |
| `EVENTS.csv` | BLS, BEA, Census og Fed | når tallene var ventet, og når det ble kjent |

**Kontrollen teller, men viser aldri en pris.** Den heter `python -m gx1.data.vault`, og alt den krever, står i `gx1/data/vault.py`:

- Stolper fra fredag 17:00 til søndag 18:00 i New York tas ut, som i de gamle prisene. Antallet skrives ned.
- **Klokken:** Kontrollen sier i hvor stor del av ukene den første stolpen begynner søndag 18:00 og den siste fredag 16:55 i New York. Hvert år fra 2010 har minst 82 % av begge. Er en av dem under 70 %, finner vi ut hvorfor. Er klokken i filen feil, regnes kontrollen som ikke bestått. Er årsaken en annen, for eksempel helligdager eller at OANDA har endret åpningstidene, teller det ikke mot filen.
- **Ødelagte stolper** mangler tall, har åpning eller slutt over høyeste eller under laveste, har kjøpskurs (bid) over salgskurs (ask), en midtpris som ikke ligger imellom, eller er over 10 % lange eller over 10 % unna den forrige gode stolpen. Inntil 20 tas ut og telles. Er det flere, feiler kontrollen. Et så stort hopp etter et opphold på en time eller mer kan være ekte. Det beholdes, telles (`jumps`) og sies ved siden av svaret. Ingen stolpe repareres eller lages.
- Filen må ha begynnelsen og slutten, og høyst 10 % av stolpene på vanlige dager kan mangle. Mangler over 0,6 %, sies det ved siden av svaret. Det verste halvåret siden 2016 manglet 0,3 %. Vinduene det gjelder, faller ut av seg selv, som før.
- VIX må finnes for minst 95 % av vanlige hverdager. Mangler ett tall, brukes det forrige, men aldri et som er mer enn ti døgn gammelt.

**Hvilken henting gjelder?** Det hentes høyst to ganger. Består den første kontrollen og mangler høyst 2 % av stolpene (`share`), gjelder den. Ellers hentes det én gang til. Da gjelder den som består og mangler minst, og er de like, den første. Består ingen, kjøres ikke prøven. OANDA retter av og til gamle stolper. Derfor hentes det først en uke etter slutten, og en senere henting erstatter aldri den som gjelder.

**Det som kan gå galt med kildene, er avgjort nå:**

- **Kilden svarer ikke:** Det prøves igjen i inntil 60 dager. Etter det regnes kilden som borte. Dette teller ikke som en henting. Det gjør heller ikke en feil i vårt eget skript eller i kalenderen. Den rettes etter de samme reglene.
- **Øvelseskontoen er borte:** Den vanlige tjeneren til samme OANDA-selskap brukes, med samme `XAU_USD` og M5. Gir OANDA ikke gullpriser tilbake til januar 2027, kjøres ikke prøven. Ingen annen megler brukes.
- **FRED er borte:** CBOEs egen fil med VIX brukes. De to var like alle dager fra 2009 til juni 2026. Den filen har alle år, så den kuttes på dato før noe tall leses. Bare dagene fra 1. januar 2027 til 1. september 2028 lagres, på samme form som FREDs.
- **Sommertiden i USA endres:** Da oppdateres bare pakkene `pytz` og `tzdata`. Slippene kommer til samme klokkeslett i New York som før, og føres opp i UTC etter den nye tiden.

### Kalenderen

De 67 slippene som er varslet for 2027, ligger på GitHub fra i dag, i `configs/research/US_RELEASES_2027_AS_PUBLISHED_20270102.csv`: jobbtall, KPI, PPI, detaljsalg og BNP (tolv av hvert) og sju Fed-vedtak. Sjekksummen er `c1461ab5ca431a4d629d304b65f074b7a5ff25fec7f29205fdc85027a4211acb`. Ett Fed-vedtak i 2028 er også varslet: 26. januar kl. 14:00 i New York. Resten av 2028 føres i en ny fil ved siden av når kontorene har kunngjort dem. 2027-filen endres aldri. Koden stopper hvis en av disse datoene mangler, hvis 2028 er nesten tomt, eller hvis et vanlig slipp står til feil klokkeslett.

**`EVENTS.csv` gjøres ferdig og legges på GitHub før gullprisene hentes.** Den har fem kolonner: `release_utc` (når tallet var ventet), `event`, `known_from` (når datoen ble kjent, vanligvis 1990-01-01), `seen_to` (når den sluttet å gjelde, vanligvis 2028-09-05) og `came` (`True` hvis tallet kom da, ellers `False`). Tider skrives i UTC, som `2027-01-08 13:30:00+00:00`. Slagene heter `nfp`, `cpi`, `ppi`, `retail`, `gdp` og `fomc`. Bare slipp til og med 1. september 2028 tas med. Kommer to slipp av samme slag til samme tid, føres de som ett. Lenke og dato for hver endring skrives i en egen fil ved siden av, ikke i `EVENTS.csv`. Reglene er de samme som for de gamle årene:

- **Kom slippet som varslet**, endres ingenting. Datoene for 2028 regnes som kjent hele tiden, slik alle vanlige datoer gjorde i læreårene. Er et slipp varslet til et annet klokkeslett enn 08:30 i New York (Fed 14:00), settes `known_from` til dagen etter at det ble varslet.
- **Ble det flyttet eller avlyst**, står den gamle datoen til midnatt UTC etter dagen det ble fortalt. Den nye står fra samme tidspunkt, men aldri senere enn slippet selv.
- **Vet vi ikke når det ble fortalt**, står den gamle datoen til sitt eget tidspunkt, og den nye først fra det minuttet slippet kom.
- **Er et kontor stengt**, skjules alle kommende datoer for det kontoret fra kl. 00:00 i New York den første stengte dagen, også de som senere flyttes eller avlyses. Denne regelen går foran de to over. De nye, og de som ikke ble endret, står fra midnatt UTC etter dagen de ble fortalt, men aldri senere enn slippet selv. En dato som skjules og kommer igjen, får to linjer: én til den skjules, og én fra den står igjen. `came` er likt på begge. BLS har jobbtall, KPI og PPI, BEA har BNP, og Census har detaljsalg. Fed stenger aldri. Har kontoret egne penger, skjules ingenting.
- **Ekstra Fed-vedtak** utenom planen føres ikke inn.
- Ingen får bruke en bevegelse i gull som tegn på at et slipp kom.

### Hvem kan lese gullpriser fra 2027 før prøven?

- **Ingen uten eget ja fra deg.** Det gjelder også de andre studiene. LARGE_DAYS_V1 og HUNDRED_PIPS_V1 er skrevet for å følges på nye priser, og det tryggeste er at de venter.
- Leser en annen studie dem likevel, tåler denne prøven det, for modeller og krav er låst. Da skrives det her hvem som leste hva, og når.
- **Ingen får se hva disse modellene sier om 2027 og 2028 før tiden.**
- Du kan følge gullkursen selv som før.

## Hvordan ja avgjøres

Hele perioden regnes som én. Ukene trekkes på nytt 2 000 ganger, og forspranget regnes ut hver gang. Intervallet går fra 2,5 til 97,5 % av svarene.

**Et ja krever at nedre ende av intervallet ligger over halve forspranget.** Forspranget er det vi ser i prøven selv, ikke det gamle. Er det 0,040, må nedre ende altså være over 0,020. I PHASE_1D_V2 holdt det at den lå over 0, både med enkeltuker og med åtte uker på rad. Også den regelen sier for ofte ja av flaks, for rolige og ville tider varer i måneder.

Det betyr også at et stort forsprang som hviler på få ville uker, kan få nei der et lite og jevnt får ja.

### Kravene

| Nr. | Spørsmål | Ja betyr | Avgjør? |
|---|---|---|---|
| 1 | Varsler modellen **størrelsen** bedre enn klokke og kalender? | `PLAIN` har lavere kvantiltap enn `CLOCK` | **ja** |
| 2 | Sorterer den **rene timer** bedre enn klokke og kalender, og treffer sjansene bedre? | `PLAIN` har bedre AUC **og** bedre Brier enn **både** `CLOCK` og `TABLE`. Forspranget i AUC må være minst 0,002 | **ja** |
| 3 | Blir flere av de øverste 10 % rene? | andelen er høyere enn hos både `CLOCK` og `TABLE` | nei, vises |
| 4 | Svinger gull mer i dem? | `size` i topp 10 % er større enn hos `CLOCK` | nei, vises |
| 5 | Blir de **renere** enn mynten gir? | andelen rene er høyere enn mynten gir, og forspranget på mynten er større enn for alle timer samlet | nei, vises |
| 6 | Kan prosentene tas på ordet? | helningen er mellom 0,8 og 1,25, og sjansene er i snitt høyst 20 % for høye eller lave. Her brukes ikke intervallet, bare tallene | nei, vises |
| 7 | Trengs maskinlæring? | `PLAIN` har bedre AUC og Brier enn `RULE`, og minst 0,002 i AUC | nei, vises |
| 8 | Holder formelen alene? | `RULE` har bedre AUC og Brier enn både `CLOCK` og `TABLE`, og minst 0,002 i AUC | nei, vises |

I nr. 3 finnes de øverste 10 % på nytt i hver trekning. I nr. 4 og 5 finnes de én gang.

**Bestått betyr at nr. 1 og 2 begge er ja. Det er ikke det samme som i PHASE_1D_V2.** Der måtte også de øverste 10 % bli oftere rene og svinge mer enn klokkens. Det er nr. 3 og 4 her, og de avgjør ikke nå, for 78 uker er for lite til å se nr. 3 sikkert. Bestått sier derfor mindre enn før om de beste timene.

### Hvor ofte blir det ja?

Regnet på de gamle årene, med 78 uker om gangen og reglene over:

| Nr. | Alle strekk fra 2011 | Strekk fra 2017 |
|---|---:|---:|
| 1 | 100 % | 100 % |
| 2 | 98 % | 96 % |
| **Bestått** | **98 %** | **96 %** |
| 3 | 33 % | 44 % |
| 4 | 81 % | 91 % |
| 6 | 82 % | 100 % |
| 7 | 65 % | 87 % |
| 8 | 49 % | 45 % |

- **Tallene er grove.** Strekkene begynner hver fjerde uke og ligger oppå hverandre. Bare rundt ti av dem er helt ulike. Regelen er dessuten valgt på de samme årene, så tallene er trolig litt for gode. Nr. 5 er ikke regnet.
- **Er alle ukene som i 2018**, blir nr. 2 bare ja omtrent én av sju ganger. Er de som i 2017 eller 2023, blir det ja 84–90 av 100 ganger.
- **Av flaks:** Når vi tar bort forspranget, men beholder svingningene fra uke til uke, blir det bestått i 0,5–2 % av forsøkene. I en hardere prøve, der hele forspranget bytter side tilfeldig hvert kvartal, er det 4–5 %. Bytter det hvert halvår, er det 10 %. Nr. 1 alene blir ja i 10–14 % av de harde forsøkene.

## Slik leses svarene

- **Nr. 1 og 2 ja:** Det holdt også på uker modellen ikke hadde sett. Da har vi god grunn til å tro at modellen vet når gull svinger mye, målt mot de siste 20 dagene. Mest sannsynlig er det fortsatt fordi uro varer. Det sier ikke flere dollar.
- **Nr. 1 ja, nr. 2 ikke vist:** Ikke bestått. Hvorfor leses bare slik: På 2022–2024 var forspranget på `CLOCK` 0,059 i AUC og 0,0030 i Brier. Ligger hele intervallet fra prøven under tallet i minst én av dem, er modellen blitt dårligere. I alle andre tilfeller sier prøven for lite. At perioden var rolig, er ingen forklaring i seg selv.
- **Nr. 1 ikke vist:** Ikke bestått, uansett nr. 2. Det var ja i alle de gamle strekkene, så det er et sterkt tegn på at noe er blitt annerledes, men ikke et bevis.
- **Nr. 3 ikke vist** er det vi venter.
- **Nr. 4 ja:** Gull svingte mer i modellens beste timer enn i klokkens. Det betyr ikke lenger én vei.
- **Nr. 5 ikke vist** er også ventet. Da kan det være at modellen bare vet når det blir stort, ikke når det blir rent.
- **Nr. 6 nei:** Bruk bare rekkefølgen, altså hvilke timer som er mest urolige. Ikke stol på selve prosenten.
- **Nr. 7 og 8** gjelder bare sjansen for rene timer. Nr. 7 ja: `PLAIN` er bedre enn formelen. Nr. 7 ikke vist og nr. 8 ja: Velg formelen for rene timer, for den er enklest. Ingen av dem: Prøven sier ikke hvilken som bør velges.
- «Ikke vist» betyr aldri at det er vist at det ikke er noe der.

Ved siden av vises, uten dom: åtte uker på rad, hver måned for seg, hvert slag slipp, hvordan det gikk når grensen for topp 10 % var satt på forhånd, og trærne og nettet hver for seg. I `RESULT.json` betyr 1 ja og 0 ikke vist. `2a` og `8a` er mot `CLOCK`, `2b` og `8b` mot `TABLE`, og `PASSED` er svaret på hele prøven.

**Etter prøven er prisene brukt opp for spørsmål om størrelse.** Prøven sier ingenting om retning, og den skriver ikke ut noe om det. Om de samme prisene kan brukes til å prøve retning senere, må du bestemme da.

**Bestått godkjenner ingen modell for handel.** Det krever `gx1/judge/net_move.py`, en egen plan og ditt vedtak.

## Det dette ikke kan vise

- Hvilken vei gull går, eller at noe kan tjenes.
- At det holder etter september 2028, eller i et marked som ikke ligner noe fra 2009 til 2028.
- At modellen er den beste. Bare disse fire er prøvd mot hverandre.

## Generalprøven på gamle priser

Alt er kjørt som om **2024 var 2027**: Modellene lærte på priser til og med 25. juni 2023, og linjene som retter sjansene, på varsler til og med 30. juni. Det siste halvåret før 2024 ble hoppet over, og de nye prisene begynte på null 1. januar 2024. Så ble 78 uker fra 11. mars 2024 til 5. september 2025 regnet som én prøve, 16 914 timer.

**Dette er ikke et resultat.** Årene er brukt før, og et ja var ventet. Generalprøven viser at hele veien virker, fra låste filer til svar. Den er kjørt fire ganger. Modellene ble lært på nytt underveis, og alle tall ble de samme. En kontroll med egen kode fikk de samme svarene.

| Modell | AUC | Brier | Rene i topp 10 %, % | `size` i topp 10 % | Lovet i snitt, % |
|---|---:|---:|---:|---:|---:|
| *Alle timer* | | | 8,7 | | |
| `TABLE` | 0,691 | 0,0751 | 28,0 | 1,85 | 7,8 |
| `CLOCK` | 0,717 | 0,0752 | 27,6 | 1,85 | 8,0 |
| `RULE` | 0,783 | 0,0720 | 30,3 | 1,98 | 7,8 |
| `PLAIN` | 0,803 | 0,0701 | 32,7 | 2,08 | 8,2 |

| Nr. | Svar | Tall |
|---|---|---|
| 1 | ja | bommer 19,1 % mindre enn `CLOCK` [15,6, 22,9] |
| 2 | ja | AUC +0,086 [+0,062, +0,110] mot `CLOCK` og +0,112 [+0,090, +0,134] mot `TABLE`. Brier bedre mot begge |
| 3 | ikke vist | +5,1 [+2,8, +7,0] poeng mot `CLOCK` holdt, men +4,8 [+2,3, +6,9] mot `TABLE` var så vidt for lite |
| 4 | ja | `size` +0,23 [+0,16, +0,29] |
| 5 | ikke vist | +2,0 [−0,2, +4,4] poeng mot mynten |
| 6 | ja | helning 0,92. Lovet 8,2 %, og 8,7 % ble rene |
| 7 | ja | AUC +0,020 [+0,014, +0,025] mot `RULE` |
| 8 | ja | AUC +0,066 [+0,042, +0,089] mot `CLOCK` og +0,092 [+0,072, +0,113] mot `TABLE` |

Med åtte uker på rad ble svarene de samme, unntatt nr. 8, som da ikke er vist.

Modellene ligger i `/home/andre2/GX1_RUNS/PHASE_1D_2027_V1_DEV_20270102_004`, og svaret i mappen ved siden av, `…_004_ANSWER`. Ingen av dem slettes før prøven er gjort. `LOCK.json` der har sjekksummen `16fb75071076ea06a165aaf95a0ba2d008231d7d9c88b1816515d6912ea63578`.

## Slik åpnes prisene, når du har sagt ja

Etter hvert steg legges skript, tellinger og sjekksummer på GitHub før det neste begynner. Selve prisene og modellene legges aldri der.

1. **Ja-et ditt skrives her**, og unntaket skrives i `GX1_RULES.md`. Så hentes den låste koden fram. Det er commiten som la inn denne filen: `git log --diff-filter=A --format=%H -- docs/PHASE_1D_2027_V1.md`. Har `gx1` endret seg siden, brukes en egen arbeidskopi av den commiten, og alle kommandoer under kjøres fra den.
2. **Generalprøven kjøres på nytt.** Alle ja og nei må bli de samme, og AUC og Brier må være like til fjerde desimal. Må den kjøres flere ganger, får hver kjøring sin egen mappe, med `_2`, `_3` og så videre etter navnet:

```
/home/andre2/src/GX1_CURRENT/scripts/gx1_capped_run.sh --class producer --mem 16G -- /home/andre2/src/GX1_CURRENT/.venv/bin/python -m gx1.studies.phase_1d_2027_v1 --rehearse 2024 --kept /home/andre2/GX1_RUNS/PHASE_1D_2027_V1_DEV_20270102_004 --score /home/andre2/GX1_RUNS/PHASE_1D_2027_V1_REHEARSAL_2028
```

3. **Kalenderen** gjøres ferdig etter reglene over. Den prøves alene med `python -m gx1.data.vault --calendar EVENTS.csv`, og det kan gjøres når som helst. Linjene sjekkes på nytt hvis det er under 15 dager mellom to slipp av samme slag, et slipp i en helg, et uvanlig klokkeslett (`other_clock`), eller flere nye datoer (`new_dates`) enn slipp som ikke kom (`not_come`). Når den godtas, legges en lik kopi i `configs/research/` på GitHub, med `git add -f`.
4. **Et eget skript** skrives for hentingen. Det prøves først på juni 2026, som vi har fra før. Minst 99,5 % av stolpene må være helt like, ingen må være forskjøvet i tid, og antallet ulike skrives ned. Er skriptet riktig og det likevel er færre like, kjøres ikke prøven. Så hentes gull og VIX fra 1. januar 2027, tidligst 9. september 2028.
5. **Kontrollen** kjøres, etter regelen over. Sjekksummene til de tre filene legges inn i `gx1/data/checked.py`.
6. **Prøven kjøres én gang:**

```
/home/andre2/src/GX1_CURRENT/scripts/gx1_capped_run.sh --class producer --mem 16G -- /home/andre2/src/GX1_CURRENT/.venv/bin/python -m gx1.studies.phase_1d_2027_v1 --score /home/andre2/GX1_RUNS/PHASE_1D_2027_V1_ANSWER
```

7. **Alt regnes på nytt** med det uavhengige programmet som ligger i kopien av modellene, `KONTROLL/control_2027.py` (sjekksum `e18fc3e73c7dd2ddcbeae7a4e7c3a85933a7c282c7003962b6b1f6a58f2af8f8`). Kommandoene står i `KONTROLL/README.txt`. Prøv det først på generalprøven. Der skal siste linje være `AGREES`. Det leser priser, kalender og nett med prosjektets kode, så feil der kan det ikke finne. Sier det `DIFFERS`, skrives forskjellene ved siden av svaret.

**Stopper noe underveis:** Ingenting skrives før alt er regnet ut. Finnes ikke mappen `PHASE_1D_2027_V1_ANSWER`, er svaret ikke sett. Da føres årsaken inn her, og steget kjøres på nytt uten endringer i modeller, krav eller regler.

- **Ligger det igjen en mappe som slutter på `.part`**, får den navnet `STOPPED_PHASE_1D_2027_V1`, og steget kjøres én gang til med samme kode og filer. Regningen gir samme svar hver gang, så ingenting kan velges.
- **Er det koden som stopper**, rettes bare den feilen. Bare filen med feilen får avvike fra den låste koden, og linjen som slipper den gjennom i sjekken av koden (`same()` i `gx1/studies/phase_1d_2027_v1.py`). Rettingen legges på GitHub, generalprøven må gi de samme svarene, og det skrives her at svaret kom fra rettet kode.

**Finnes det en feil i koden eller kalenderen etterpå**, blir det første svaret stående som prøvens svar. Det rettede vises ved siden av, med hva som var galt. Det kan ikke gjøre et nei til bestått.

### Hvis PC-en eller pakkene er byttet

- Koden hentes fra GitHub og filene fra kopien. Blir ikke generalprøven den samme, brukes pakkene fra i dag: Python 3.10.12, numpy 2.2.6, pandas 2.3.3, scipy 1.15.3, lightgbm 4.6.0, torch 2.6.0+cu124, numba 0.65.0, pyarrow 23.0.1, pytz 2025.2, tzdata 2025.3. Resten står i `LOCK.json`.
- Nekter `gx1_capped_run.sh` å starte på en ny PC, kan det som står etter `--`, kjøres alene. Det endrer ikke svaret.
- **Er både mappen og kopien borte, kan ikke prøven kjøres.** Modellene læres ikke på nytt, for da er de ikke lenger låst på forhånd. Det skrives i så fall her.

## Resultatet

*Ikke regnet ennå. Tidligst 9. september 2028.*
