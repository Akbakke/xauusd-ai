# Hvor og når starter de store bevegelsene i gull, og hva avslører retningen? BIG_MOVES_V1

Bestilt 1. januar 2027. **Planen låses og legges på GitHub før noe retningstall er lest.** Resultatet føres inn nederst, og planen endres ikke etterpå. Den samme analysen på ordreboken
står i [BIG_MOVES_BOOK_V1](BIG_MOVES_BOOK_V1.md).

## Bestillingen

Kartlegg fingeravtrykket til de store bevegelsene i gull: når de kommer, hva som kjennetegner starten, og hva som avslører om de går opp eller ned. Bare statistikk.
**Ingen handler, stopp, mål, spread eller kostnad.** Alt måles for hver av de fire epokene: **2011–2015, 2016–2021, 2022–2024 og 2025–30. juni 2026**. En uke hører til året onsdagen
ligger i. Ingen priser fra 1. juli 2026 eller senere leses.

Feltene er den vaskede listen i [`gx1/features/connected.py`](FEATURE_MODULES_V1.md) (bestillingens rundt 26 navn blir 63 kolonner), `rsi_m15` og `rsi_h1`, statsnoten `USB10Y_USD`,
kalenderen `events.csv`, og elleve mål som er laget her av gullprisen og noten. Andre markeder er ikke med.

## Steg 1: Bevegelsene

| Ord | Betyr |
|---|---|
| **Start** | Slutten av en M5-stolpe. **Alle stolper er en start** |
| **Bevegelse** | Prisen 60 eller 120 minutter senere minus prisen nå, delt på H1-ATR slik den var kjent ved starten. Mangler det stolper, brukes siste pris fra høyst 15 minutter før slutten. Det gjelder rundt 1 av 1 000 starter |
| **Stor** / **ekstrem** | Over 2,0 / over 3,0 H1-ATR |
| **Stille** | Under 0,5 H1-ATR |
| **Atskilt bevegelse** | Store starter samme vei, med høyst ett vindu fra den ene starten til den neste, er samme bevegelse |

- Hele vinduet ligger inne i samme handelsdag (17:00–17:00 i New York). Hopp over pausen og helgen er derfor ikke med. Første start er 18:05.
- **Hvorfor alle stolper er med:** Å plukke ut én start per bevegelse, for eksempel bunnen før en oppgang, krever at vi kjenner fasiten. Da ser det ut som om et fall varsler
  oppgang, også når prisen er ren flaks. Med alle stolper skjer ikke det. Ulempen er at en lang bevegelse teller flere ganger. Derfor er **uken** alltid én observasjon
  når usikkerheten regnes, og antall atskilte bevegelser vises.
- **Det betyr også at de fleste startene ligger inne i en bevegelse som alt er i gang:** rundt 8 av 10 på 60 minutter og 9 av 10 på 120. Høy volatilitet og gull i bevegelse betyr derfor like
  gjerne «bevegelsen fortsetter» som «en bevegelse kommer». Det som skal til for at noe starter fra ro, leses av tilstanden `GOLD_STILL`.
- Gull måles fra 1. januar 2011. Statsnoten finnes fra november 2011, og Fed-møtene i kalenderen fra januar 2013.
- Kontrollert før låsing, bare antall: 1,8–2,7 % av startene er store på 60 minutter og 5,2–6,8 % på 120. Det er 372–1 546 atskilte bevegelser per epoke på 60 minutter og 553–2 137 på 120.
  Ekstreme er det få av i siste epoke: 97 og 180.

## Steg 2: Når kommer de?

For hver tilstand måles hvor ofte en stor bevegelse følger, mot hvor ofte den følger etter alle starter i samme epoke, tilstanden selv medregnet (**løft**). 1,0 er som vanlig, 2,0 er dobbelt
så ofte. Løftet regnes på fire måter, for to ting kan lure oss:

1. **Klokken.** Lav volatilitet kommer ofte rett før London åpner. Derfor regnes løftet også mot samme halvtime på døgnet.
2. **Målestokken.** Når H1-ATR er lav, er det lettere å bevege seg 2 ganger H1-ATR. Da ser det ut som om store bevegelser kommer ut av ro, selv om de er små i dollar. Derfor regnes løftet
   også når størrelsen måles i snittet av ATR de siste 20 handelsdagene, med like mange store bevegelser.

**En tilstand holder bare når alle fire måtene er sikkert over 1 (eller sikkert under 1) i alle fire epoker**, med intervaller på 95 %. Delene av døgnet, timene og de fire merkene er selv klokken. For dem
gjelder bare de to måtene som ikke måler mot samme halvtime. Går de to målestokkene hver sin vei, er svaret «større mot sin egen ATR, mindre i dollar», ikke «ut av ro». Løftet mot samme halvtime er
10–20 % for lavt for slipp, fordi slippene selv er med i halvtimen de måles mot.

| Gruppe | Tilstander |
|---|---|
| Tid | Hver time i New York. Seks deler av døgnet: `ASIA`, `ASIA_TO_LONDON` (07:00–09:00 i London), `LONDON`, `LONDON_TO_NEW_YORK` (07:30–09:00 i New York), `NEW_YORK_MORNING` (til 12:00), `NEW_YORK_AFTERNOON`. ±15 minutter rundt COMEX-åpning (08:20), aksjeåpning (09:30) og gullfixene i London (10:30 og 15:00). ±15 minutter rundt et slipp, samlet og for hvert av de seks tallene. Slipp om 16–60 og 61–120 minutter. Ukedag |
| Volatilitet | Laveste og høyeste femdel av `atr_z_h1`, `bb_width_atr_h1`, høyeste minus laveste pris siste time og siste tre timer, snittstolpen på M5 siste time og M15 (tre og tre M5-stolper) siste tre timer, og H1-ATR i prosent av prisen mot snittet for 20 dager |
| Regime | Laveste og høyeste femdel av `v12_276` og `v276_5520`. Strukturen på H1 og H4 peker samme vei, hver sin vei, eller minst én er uten retning |
| Sammenfall | Spennet mellom pris, `ema20_h1`, `ema50_h1` og `ema20_h4` (laveste femdel er en tett klynge). Prisen på samme side av alle tre, eller ikke. Alle tre peker samme vei (endring siste time). `rsi_m15` og `rsi_h1` samstemte (begge over 0,55 eller under 0,45) eller hver sin vei. Hvor mange **ulike priser** med nivåer det er innen 0,25 H1-ATR: gårsdagens topp og bunn, 20 H4-stolper, 20 D1-stolper (områdene slutter for en halvtime siden), nærmeste H1-nivå, nærmeste H4-nivå og runde 50 dollar. Nivåer nærmere hverandre enn 0,05 H1-ATR er én pris. Hvert nivå vises også for seg, og runde 100 |
| Ellers | Gull har stått stille (høyst 0,25 H1-ATR siste time) eller er alt i gang (minst 1). Noten står stille (høyst 0,5 ganger det vanlige siste time) eller er i gang (minst 1,5). Hvor tett gull har fulgt noten de siste 20 dagene. Volum mot samme klokkeslett |

Femdelene har de samme grensene i alle år. De er satt av feltenes verdier, aldri av det som kom etterpå.

- For hver tilstand vises også hvor mange atskilte bevegelser den har, og hvor mange av dem som gikk opp, når det er minst 25.
- **Timene:** et vindu åpner opptil to timer før selve bevegelsen. Derfor vises også i hvilken time den største M5-stolpen i vinduet kom, og hvor lenge det tok før halve bevegelsen var gjort.
- **Tid sammen med tilstand** (`BEST_TIMES`): de seks delene, de fire merkene og ±15 minutter rundt et slipp, med hver tilstand. Timer, ukedager, hvert enkelt tall, hvert enkelt nivå og «akkurat ett nivå»
  er ikke med her. Listen sorteres etter det laveste av 16 løft (fire måter, fire epoker). Et løft under 1,3 i den svakeste fortelles ikke som et funn, for så mye kan de beste av mange få ved flaks.
- **De ti beste** tas fra toppen av den listen. En rad hoppes over når minst halvparten av de store startene alt er dekket av en rad over. Inne i hver av de ti måles alle tegnene fra steg 3.

## Steg 3: Hvilken vei?

**Treffprosent** er andelen av de store bevegelsene som gikk den veien tegnet pekte. **Poeng** er treffprosenten minus det like mange opp- og ned-varsler ville fått ved flaks i samme epoke.
Går 54 % av de store bevegelsene opp, får «alltid opp» 54 % treff og 0 poeng.

Hvert tegn er skrevet slik det vanligvis leses. **Det motsatte prøves også**, så et tegn som virker omvendt blir funnet, og da står det `OPPOSITE OF` foran navnet. Tegnene:

| Gruppe | Tegn |
|---|---|
| Statsnoten | Siste 5 og 15 minutter, 1 time (`note_1h`) og 4 timer (`note_4h`), hver i tre styrker: enhver bevegelse, minst 1,5 og minst 3 ganger det vanlige. Forbi gårsdagens område, 20-dagerstrenden, den gamle renteregelen på 15 minutter, retningen siden et slipp, og noten sterkt én vei mens gull gikk den andre. Også gull siden et slipp |
| Utbrudd | Gull har gått minst 0,25 H1-ATR de siste 1, 2 eller 3 M5-stolpene. Alene, og ut av en EMA-klynge, smale Bollinger-bånd, tre stille timer (laveste femdel) eller minst to nivåer, slik det var før stolpene begynte |
| Lysestaker | `clv_h1` (over 0,8 / under 0,2), `body_h1` (0,6), lange veker på M15 og H1 (halve stolpen), `rsi_m15` og `rsi_h1` (over 0,65 / under 0,35) |
| Sveip og brudd | Sveip av siste topp eller bunn på H1 og H4, av gårsdagens topp eller bunn, og av området for 20 H4- og 20 D1-stolper. Rene brudd av de samme. Forbi gårsdagens område. Avvisning ved gårsdagens topp og bunn (0,3) |
| Trend | Gull siste 15 minutter (minst 1 H1-ATR), time (enhver, og minst 1), fire timer og døgn. Prisen på samme side av de tre EMA-ene, og alle tre peker samme vei. Strukturen, kanalen på H1 (0,6), og kanten av området for 20 H4-stolper (0,9 / 0,1) |

Detaljer som avgjør hva et tegn betyr:

- **«Det vanlige»** for noten er snittet av 20 handelsdager for 5 og 15 minutter, og de siste 14 bevegelsene for 1 og 4 timer.
- **Over pausen og helgen:** `GOLD_1H`, `GOLD_4H`, `GOLD_DAY`, `note_1h`, `note_4h` og utslagene teller stolper og går over pausen. De andre tier de første stolpene etter pausen.
- **Gårsdagens topp og bunn** følger reglene i [RULE_MINER_V1](RULE_MINER_V1.md): et nytt brudd eller et nytt stikk det siste kvarteret. For områdene på 20 stolper gjelder området slik det var for en
  halvtime siden. Brudd er 0,1 H1-ATR utenfor. Sveip var utenfor den siste halvtimen og er inne igjen.
- **Sveip og brudd på H1 og H4** varer til neste stolpe på samme tidsramme er ferdig.
- **Siden et slipp** gjelder i to timer, når bevegelsen er minst tre ganger det vanlige på 15 minutter. Renteregelen på 15 minutter er fra [US10Y_LEAD_V1](US10Y_LEAD_V1.md).
- **Klokkefeltene** i den vaskede listen er stolpens åpning, fem minutter før starten.
- De to tallene som avgjør når et H1- eller H4-nivå teller, er satt på årene 2009–2012 og er de samme i alle år.

Det som måles:

- **Alle 76 feltene** hver for seg, uten grenser: hvor godt verdien skiller store bevegelser fra resten og fra stille timer, og opp fra ned (AUC, der 0,50 er flaks). Tegnet til et felt er plassen verdien har blant
  de store bevegelsene i epoken, fra −1 til 1. Poengene er da halvparten av avstanden fra AUC 50.
- **Kombinasjoner:** ett tegn × tid × tilstand, og to tegn × enten tid eller én av fire tilstander (høyt volum, EMA-klynge, smale Bollinger-bånd, minst to nivåer). De to tegnene er enten enige (`WITH`) eller
  peker hver sin vei (`AGAINST`). I tillegg «opp» i hver time på døgnet. Det gir 93 175 for hvert vindu. Bare 8 556 av dem på 60 minutter (9 %) og 16 692 på 120 (18 %) har nok bevegelser
  til å bedømmes. Bare store bevegelser over 2,0 er med her, for ekstreme er det for få av.
- **Alt samlet:** små trær (LightGBM) får alle feltene på én gang. De lærer på tre epoker og prøves på den fjerde, og i tillegg bare på epokene før. Det er ikke en handelsmodell, men
  svarer på om det finnes noe i feltene som listen over tegn ikke fanger. De har funnet en retning bare når poengene er over 0 i alle fire epoker **og** intervallet på 97,5 % for «bare epokene før» samlet er
  over 0. For den siste epoken er de to samme kjøring.
- **Det som skjer samtidig** vises for seg: hvor ofte noten gikk samme vei i løpet av bevegelsen, og hvor mye av bevegelsen som var unnagjort etter 5, 15 og 30 minutter. Det er ikke varsler.

### Når er et tegn stabilt?

**`STABLE`** krever alt dette:

1. minst 25 atskilte store bevegelser i 20 uker i hver epoke
2. flere riktige enn flaks i **alle fire epoker**
3. scoren er over **taket**. Scoren er den laveste av fire tall: poeng ÷ usikkerhet i hver epoke

Taket er det beste av alle forsøkene når det som kom etterpå snus opp ned i tilfeldige uker, mens tegnene står, i 98,3 av 100 kjøringer. Det er ett tak for feltene, ett for tegnene og ett for
kombinasjonene. Til sammen finner de noe i mellom én av tjue og én av tolv kjøringer når det ikke er noe å finne.

Tegn med for få bevegelser er **ikke prøvd**. De listes opp i resultatet (`TOO_FEW`), så taushet ikke leses som «prøvd og funnet svakt». Mange stabile kombinasjoner kan være samme idé. De samles derfor i
**funn**: en kombinasjon hører til et tidligere funn når over halvparten av startene er de samme.

Ved siden av vises:

- **På alle starter:** det samme tegnet når ingen vet at en stor bevegelse kommer. Hvor ofte kommer en stor bevegelse riktig vei, og hvor ofte feil vei? Det er slik man møter tegnet i
  virkeligheten, og treffprosenten i de store bevegelsene alene kan ikke brukes uten dette tallet.
- **`UNSEEN`:** de 20 beste kombinasjonene fra tre epoker, prøvd på den fjerde.

**Bare `STABLE` er et funn i retning.** `UNSEEN` og trærne støtter eller svekker det. Felt som ser 20 dager eller mer tilbake, heller opptil et halvt poeng mot «snur» uten at det er noe der.

### Hvor stor må en fordel være for å bli funnet?

Poeng over flaks, like mange i alle fire epoker, før tegnet blir `STABLE` i 50 / 80 av 100 tilfeller. Regnet på gull valgt av en mynt:

| | Tegnet er alltid på | På i én av fem | På i én av tjue |
|---|---|---|---|
| 120 minutter, over 2 ATR | 4 / 6 | 7 / 10 | 10 / 14 |
| 60 minutter, over 2 ATR | 5 / 7 | 8 / 12 | 14 / 20 |
| 120 minutter, over 3 ATR | 7 / 10 | 12 / 18 | 17 / 24 |
| 60 minutter, over 3 ATR | 10 / 14 | 19 / 27 | kan ikke prøves |

En kombinasjon må ha 1–6 poeng mer. «Ingenting stabilt» betyr altså ikke at det ikke finnes noe, men at det ikke er noe så stort som dette i alle fire epokene.

## Hva svaret betyr

- Årene er brukt mange ganger før. Det som er stabilt her, er et spor å følge på nye priser, ikke et bevis.
- Er ingenting stabilt i retning, sier vi det, og viser hva som er nærmest. Grenser og tegn endres ikke på de samme årene for å få et bedre tall.
- Ingenting her er godkjent for handel. Kostnad, stopp og mål kommer senere, slik bestillingen sier.

## Kontroller før kjøringen

Gjort på antall, felt og på markeder valgt av en mynt. Ingen retning i de virkelige prisene er lest.

| Spørsmål | Svar |
|---|---|
| Ser noe fremover? | Nei. Dataene er kuttet 43 steder, også midt i timer og rundt stilling av klokken, og rundt 350 millioner verdier er sammenlignet. 0 er ulike |
| Gjør koden det planen sier? | Skrevet på nytt av en annen ut fra planen alene. Uenighetene er rettet eller skrevet inn i planen |
| Finner den noe når det ikke er noe der? | Ikke oftere enn den skal: 2 av 60 markeder valgt av en mynt ga noe over taket. På 247 oppdiktede og vanskeligere markeder var det 21, altså 8,5 % |
| Fanger testene feil? | 174 feil er lagt inn med vilje, én om gangen. De første testene fanget 46. 28 nye tester fanger de 127 andre som endrer et tall |
| Tak | Felt 1,44 (608 forsøk), tegn 1,41 (416) og kombinasjoner 2,04 (50 496) |
| For få til å prøves | På 60 minutter over 2 ATR: `OUT_OF_QUIET_3H_5M`, `SWEPT_SWING_H4`, `BROKE_SWING_H4` og `SWEPT_RANGE_D1`. Over 3 ATR: 29 av 64 tegn på 60 minutter og 11 på 120 |

## Slik kjøres den

```
bash scripts/gx1_capped_run.sh --class producer --mem 16G -- .venv/bin/python -m gx1.studies.big_moves_v1 --rehearse
bash scripts/gx1_capped_run.sh --class producer --mem 16G -- .venv/bin/python -m gx1.studies.big_moves_v1 --coins 15
bash scripts/gx1_capped_run.sh --class producer --mem 16G -- .venv/bin/python -m gx1.studies.big_moves_v1 --out NY_MAPPE
```

`--rehearse` viser bare antall og tak. `--coins` gjør hele studien på gull der en mynt har valgt om hver stolpe gikk opp eller ned. Målingen med `--out` kjøres én gang. Koden er
`gx1/studies/big_moves_v1.py` og `gx1/studies/big_moves_state_v1.py`, med tester i `tests/test_big_moves_v1.py` og `tests/test_big_moves_by_hand_v1.py`.

## Resultatet, 1. januar 2027

Kjørt én gang fra `290bcbda4`. Mappen er `/home/andre2/GX1_RUNS/BIG_MOVES_V1_20270101_001`. Fire tall med skråstrek er alltid epokene 2011–2015 / 2016–2021 / 2022–2024 / 2025–juni 2026. Alle klokkeslett er New York-tid.

**Kort sagt:**

1. **Når:** store bevegelser kommer oftest fra 07 til 11, rundt nyheter og når gull alt er i bevegelse. De kommer **ikke** ut av lav volatilitet.
2. **Hvilken vei:** de går oftest **med** trenden og den siste bevegelsen, i alle fire epoker. 31 felt, 26 tegn og 195 kombinasjoner er stabile. De fleste er samme sak med ulike navn.
3. **Forbeholdet:** det gjelder bare når bevegelsen blir stor, og det vet ingen på forhånd. På alle starter er trendtegnene riktige i 46–50 %, for de små bevegelsene snur litt oftere enn de fortsetter. Av
   103 kombinasjoner som er målt slik, er 0 bedre enn flaks i alle fire epoker. **Treffprosentene under er altså ikke treffprosenten til et signal.**
4. **Kontrollen etterpå** fant ingen feil i tallene. Den viste at de beste stedene bør ventes å gi 60–70 % på nye priser, ikke 70–83 %.

### Hvor mange store bevegelser er det?

|  | 60 min over 2 ATR | 60 min over 3 ATR | 120 min over 2 ATR | 120 min over 3 ATR |
|---|---|---|---|---|
| Andel av alle starter, % | 2,7 / 2,1 / 2,4 / 1,8 | 0,9 / 0,6 / 0,8 / 0,4 | 6,8 / 5,7 / 6,5 / 5,2 | 2,7 / 2,0 / 2,4 / 1,5 |
| Atskilte bevegelser | 1 536 / 1 546 / 908 / 372 | 575 / 468 / 302 / 97 | 1 996 / 2 137 / 1 235 / 553 | 835 / 791 / 478 / 180 |
| I uken | 5,9 / 4,9 / 5,8 / 4,7 | 2,2 / 1,5 / 1,9 / 1,2 | 7,7 / 6,8 / 7,9 / 7,0 | 3,2 / 2,5 / 3,1 / 2,3 |
| Gikk opp, % av de atskilte | 46 / 49 / 49 / 44 | 47 / 51 / 51 / 37 | 47 / 51 / 51 / 50 | 46 / 49 / 49 / 45 |
| Gikk opp, % av alle store starter | 46 / 50 / 51 / 41 | 48 / 50 / 51 / 37 | 46 / 50 / 50 / 47 | 47 / 50 / 53 / 44 |
| Midterste størrelse, dollar | 9 / 8 / 12 / 34 | 12 / 11 / 16 / 46 | 9 / 8 / 12 / 33 | 13 / 11 / 17 / 48 |
| Noten gikk samme vei underveis, % | 60 / 80 / 82 / 68 | 65 / 84 / 86 / 66 | 59 / 78 / 79 / 65 | 62 / 82 / 82 / 66 |

### Når kommer de?

Sjansen for en stor bevegelse de neste 60 minuttene er til vanlig 2,7 / 2,1 / 2,4 / 1,8 %. «Ganger det vanlige» viser hvor mye oftere det skjer. «Samme klokkeslett» er det samme mot samme halvtime på andre dager. «Holder» betyr at alle fire måtene å regne på er enige i alle fire epoker.

| Øyeblikk | Sjanse, % | Ganger det vanlige | Mot samme klokkeslett | Gikk opp, % | Holder |
|---|---|---|---|---|---|
| ±15 min rundt et slipp i `events.csv` | 21,8 / 23,2 / 27,8 / 14,9 | 8,0 / 11,2 / 11,5 / 8,3 | 2,0 / 2,4 / 2,4 / 2,6 | 54 / 56 / 50 / 43 | Ja |
| – NFP | 50,5 / 36,4 / 38,0 / 26,8 | 18,6 / 17,6 / 15,7 / 14,9 | 4,3 / 3,5 / 3,0 / 4,1 | 52 / 54 / 48 / – | Ja |
| – Fed | 35,7 / 44,7 / 47,3 / 29,8 | 13,1 / 21,6 / 19,6 / 16,6 | 17,1 / 20,2 / 25,2 / 20,2 | – / 62 / – / – | Ja |
| – CPI | 12,1 / 20,4 / 45,2 / 12,6 | 4,5 / 9,9 / 18,7 / 7,0 | 1,0 / 1,9 / 3,6 / 1,9 | – / 66 / 46 / – | Nei |
| Slipp om 16–60 min | 22,9 / 21,4 / 24,9 / 11,0 | 8,4 / 10,3 / 10,3 / 6,1 | 2,0 / 2,4 / 2,5 / 2,3 | 47 / 55 / 49 / 55 | Ja |
| Start kl. 07 | 7,8 / 5,5 / 5,6 / 3,2 | 2,9 / 2,6 / 2,3 / 1,8 | 1,0 / 1,0 / 1,0 / 1,0 | 47 / 49 / 49 / 50 | Nei |
| Start kl. 08 | 12,0 / 10,6 / 12,8 / 6,4 | 4,4 / 5,1 / 5,3 / 3,6 | 1,0 / 1,0 / 1,0 / 1,0 | 51 / 48 / 51 / 43 | Ja |
| Start kl. 09 | 10,2 / 8,9 / 12,9 / 7,5 | 3,8 / 4,3 / 5,4 / 4,2 | 1,0 / 1,0 / 1,0 / 1,0 | 48 / 47 / 51 / 40 | Ja |
| Start kl. 10 | 5,4 / 4,1 / 5,6 / 4,0 | 2,0 / 2,0 / 2,3 / 2,2 | 1,0 / 1,0 / 1,0 / 1,0 | 44 / 54 / 50 / 45 | Ja |
| London → New York | 11,9 / 10,0 / 11,9 / 5,9 | 4,4 / 4,9 / 4,9 / 3,3 | 1,0 / 1,0 / 1,0 / 1,0 | 49 / 49 / 51 / 46 | Ja |
| COMEX åpner (08:20) | 13,0 / 11,3 / 12,9 / 6,2 | 4,8 / 5,4 / 5,3 / 3,4 | 1,0 / 1,0 / 1,0 / 1,0 | 52 / 50 / 53 / 43 | Ja |
| Aksjene åpner (09:30) | 10,5 / 9,3 / 13,8 / 7,8 | 3,9 / 4,5 / 5,7 / 4,3 | 1,0 / 1,0 / 1,1 / 1,0 | 49 / 48 / 51 / 41 | Ja |
| Fiksen 15:00 i London | 8,1 / 6,1 / 9,1 / 5,5 | 3,0 / 3,0 / 3,8 / 3,1 | 1,0 / 1,0 / 1,0 / 1,0 | 47 / 52 / 51 / 43 | Ja |
| Fiksen 10:30 i London | 1,6 / 0,5 / 0,6 / 0,7 | 0,6 / 0,2 / 0,3 / 0,4 | 1,1 / 1,0 / 0,7 / 0,8 | 46 / – / – / – | Ja, færre |
| Asia → London | 2,5 / 1,5 / 1,7 / 1,0 | 0,9 / 0,7 / 0,7 / 0,6 | 1,0 / 1,0 / 1,0 / 1,0 | 45 / 51 / 47 / 31 | Nei |
| London | 2,0 / 0,9 / 0,9 / 0,9 | 0,7 / 0,4 / 0,4 / 0,5 | 1,0 / 1,0 / 1,0 / 1,0 | 47 / 41 / 55 / 41 | Ja, færre |
| Asia | 0,7 / 0,6 / 0,6 / 1,1 | 0,3 / 0,3 / 0,2 / 0,6 | 1,0 / 1,0 / 1,0 / 1,0 | 40 / 59 / 59 / 48 | Ja, færre |
| Ettermiddag i New York | 1,4 / 1,3 / 1,0 / 0,8 | 0,5 / 0,6 / 0,4 / 0,5 | 1,0 / 1,0 / 1,0 / 1,0 | 44 / 55 / 57 / 30 | Ja, færre |
| Store M5-stolper siste time | 7,1 / 5,6 / 7,2 / 4,8 | 2,6 / 2,7 / 3,0 / 2,7 | 1,3 / 1,3 / 1,2 / 1,5 | 48 / 49 / 51 / 40 | Ja |
| Små M5-stolper siste time | 0,5 / 0,3 / 0,2 / 0,4 | 0,2 / 0,2 / 0,1 / 0,2 | 0,5 / 0,5 / 0,4 / 0,4 | 40 / 59 / 52 / – | Ja, færre |
| Store M15-stolper siste 3 timer | 5,8 / 4,5 / 5,3 / 3,4 | 2,1 / 2,2 / 2,2 / 1,9 | 1,3 / 1,3 / 1,3 / 1,5 | 46 / 48 / 49 / 35 | Ja |
| Små M15-stolper siste 3 timer | 0,6 / 0,5 / 0,4 / 0,7 | 0,2 / 0,2 / 0,2 / 0,4 | 0,6 / 0,6 / 0,5 / 0,5 | 31 / 57 / 57 / – | Ja, færre |
| Gull har alt gått langt siste time | 6,4 / 5,4 / 6,6 / 4,3 | 2,3 / 2,6 / 2,7 / 2,4 | 1,4 / 1,5 / 1,4 / 1,7 | 48 / 50 / 52 / 49 | Ja |
| `v12_276` høy | 6,3 / 5,1 / 6,3 / 4,2 | 2,3 / 2,5 / 2,6 / 2,3 | 1,3 / 1,3 / 1,2 / 1,5 | 47 / 50 / 49 / 45 | Ja |
| `v276_5520` høy | 1,9 / 1,7 / 2,1 / 1,3 | 0,7 / 0,8 / 0,9 / 0,7 | 0,7 / 0,8 / 0,9 / 0,8 | 45 / 41 / 50 / 38 | Nei |
| `v276_5520` lav | 3,8 / 2,8 / 2,8 / 2,4 | 1,4 / 1,3 / 1,2 / 1,4 | 1,4 / 1,3 / 1,2 / 1,4 | 46 / 51 / 66 / 49 | Nei |
| `atr_z` H1 høy | 2,4 / 1,8 / 2,3 / 1,7 | 0,9 / 0,9 / 1,0 / 1,0 | 0,8 / 0,8 / 0,9 / 1,0 | 48 / 48 / 50 / 24 | Nei |
| `atr_z` H1 lav | 2,2 / 1,9 / 2,1 / 2,0 | 0,8 / 0,9 / 0,9 / 1,1 | 1,1 / 1,1 / 1,2 / 1,1 | 49 / 49 / 59 / 50 | Nei |
| `bb_width_atr` H1 smal | 3,7 / 2,6 / 3,9 / 2,6 | 1,4 / 1,3 / 1,6 / 1,4 | 1,1 / 1,0 / 1,2 / 1,3 | 45 / 46 / 54 / 47 | Nei |
| `bb_width_atr` H1 bred | 1,4 / 1,4 / 1,4 / 1,2 | 0,5 / 0,7 / 0,6 / 0,7 | 0,8 / 1,0 / 0,9 / 0,7 | 38 / 45 / 44 / 35 | Nei |
| Volum over det vanlige (`volz_tod`) | 3,7 / 3,0 / 3,7 / 2,9 | 1,4 / 1,5 / 1,5 / 1,6 | 1,4 / 1,5 / 1,5 / 1,6 | 48 / 50 / 48 / 40 | Ja |
| Pris og EMA-er i tett klynge | 2,4 / 1,6 / 1,9 / 1,4 | 0,9 / 0,8 / 0,8 / 0,8 | 0,9 / 0,8 / 0,8 / 0,8 | 49 / 49 / 55 / 34 | Nei |
| EMA-ene peker samme vei | 2,8 / 2,1 / 2,4 / 1,8 | 1,0 / 1,0 / 1,0 / 1,0 | 1,0 / 1,0 / 1,0 / 1,0 | 45 / 50 / 53 / 43 | Nei |
| Prisen på én side av alle EMA-er | 2,8 / 2,2 / 2,5 / 1,8 | 1,0 / 1,0 / 1,0 / 1,0 | 1,0 / 1,0 / 1,0 / 1,0 | 45 / 50 / 53 / 43 | Nei |
| `rsi_m15` og `rsi_h1` enige | 3,3 / 2,4 / 2,9 / 1,9 | 1,2 / 1,2 / 1,2 / 1,1 | 1,1 / 1,1 / 1,1 / 1,1 | 45 / 49 / 50 / 39 | Nei |
| `rsi_m15` og `rsi_h1` hver sin vei | 1,7 / 1,4 / 1,6 / 1,4 | 0,6 / 0,7 / 0,7 / 0,8 | 0,7 / 0,8 / 0,8 / 0,8 | 51 / 48 / 53 / 47 | Nei |
| Minst to nivåer like ved | 2,9 / 2,0 / 2,3 / 2,2 | 1,1 / 1,0 / 1,0 / 1,2 | 1,1 / 1,0 / 1,0 / 1,2 | 43 / 56 / 45 / 41 | Nei |
| Strukturen på H1 og H4 enig | 2,8 / 2,1 / 2,8 / 1,9 | 1,0 / 1,0 / 1,1 / 1,1 | 1,0 / 1,1 / 1,2 / 1,1 | 45 / 45 / 57 / 40 | Nei |

- **Ut av kompresjon? Nei.** Etter en rolig time er sjansen 0,2 / 0,2 / 0,1 / 0,2 ganger det vanlige. Smale Bollinger-bånd ser ut til å gi litt flere (1,4 / 1,3 / 1,6 / 1,4) når bevegelsen måles i timens egen ATR, men det er mest fordi
  målestokken da er liten. Målt med ATR over 20 dager og mot samme klokkeslett er det 0,8 / 0,8 / 1,0 / 0,9. Lav `atr_z` gir 0,7 / 0,7 / 0,7 / 0,5, altså færre.
- **Sammenfall av EMA-er og nivåer gir ikke flere.** Når `rsi_m15` og `rsi_h1` går hver sin vei, er det litt færre (0,6 / 0,7 / 0,7 / 0,8), men det holder ikke på alle måtene å regne på.
- **Klokken er det viktigste.** Små trær som får alle feltene, skiller store bevegelser fra resten med AUC 0,82 / 0,85 / 0,87 / 0,80. Klokken alene gir 0,77 / 0,80 / 0,82 / 0,72. I de 5 % av tiden
  der de mener det er mest sannsynlig, er sjansen 17 / 16 / 19 / 11 %, og der ligger 31 / 38 / 39 / 31 % av de store startene.

### Hvilken vei? Ett tegn om gangen

Riktig retning i de store bevegelsene, 60 minutter over 2 ATR når ikke annet står. «Opp» og «ned» er treffprosenten når tegnet peker den veien. **Siste kolonne er det samme tegnet på alle starter**, altså når ingen vet at det blir stort.

**Gulls egen bevegelse og trend**

| Tegn | Riktig, % | Når det sier opp, % | Når det sier ned, % | Atskilte bevegelser | Stabil | **På alle starter, %** |
|---|---|---|---|---|---|---|
| `GOLD_5M`: siste 5 min fortsetter | 57,6 / 55,9 / 53,2 / 55,7 | 55 / 57 / 54 / 48 | 60 / 55 / 53 / 62 | 1 036 / 1 016 / 643 / 237 | **Ja** | 46,9 / 47,3 / 47,8 / 49,0 |
| `GOLD_15M`: siste 15 min | 57,9 / 58,4 / 55,5 / 57,4 | 55 / 58 / 57 / 49 | 61 / 58 / 53 / 65 | 1 253 / 1 237 / 744 / 297 | **Ja** | 47,0 / 47,6 / 48,4 / 48,9 |
| `GOLD_1H`: siste time | 57,6 / 57,3 / 54,7 / 54,9 | 54 / 57 / 56 / 46 | 61 / 57 / 53 / 64 | 1 536 / 1 546 / 907 / 372 | **Ja** | 47,5 / 48,2 / 48,9 / 49,0 |
| `GOLD_4H`: siste fire timer | 60,2 / 56,8 / 53,1 / 58,5 | 58 / 57 / 54 / 49 | 62 / 57 / 52 / 68 | 1 536 / 1 546 / 908 / 372 | **Ja** | 47,9 / 49,4 / 49,6 / 49,7 |
| `GOLD_DAY`, 120 min: siste døgn | 59,0 / 53,7 / 53,9 / 56,7 | 56 / 54 / 54 / 53 | 62 / 53 / 54 / 60 | 1 996 / 2 137 / 1 235 / 553 | **Ja** | 49,2 / 49,3 / 49,4 / 50,6 |
| `EMAS_SIDE`: over eller under alle tre EMA-er | 62,4 / 57,0 / 53,2 / 56,1 | 59 / 57 / 55 / 49 | 65 / 57 / 51 / 65 | 1 357 / 1 374 / 805 / 319 | **Ja** | 47,8 / 49,4 / 49,6 / 50,2 |
| `EMAS_SIDE`, 120 min | 60,7 / 54,9 / 53,1 / 60,0 | 56 / 55 / 54 / 57 | 64 / 55 / 52 / 64 | 1 770 / 1 917 / 1 106 / 495 | **Ja** | 48,1 / 49,4 / 49,2 / 50,5 |
| `EMAS_POINT`, 120 min: EMA-ene peker samme vei | 60,3 / 54,3 / 53,5 / 59,4 | 56 / 54 / 54 / 56 | 63 / 55 / 53 / 63 | 1 716 / 1 874 / 1 062 / 480 | **Ja** | 48,5 / 49,7 / 49,4 / 50,8 |
| `STRUCTURE_H1`: `mtf_smc_structure_bias` | 56,0 / 52,0 / 53,2 / 54,9 | 53 / 54 / 55 / 45 | 59 / 50 / 51 / 70 | 930 / 931 / 537 / 228 | Nei | 49,6 / 50,1 / 49,5 / 51,6 |
| `RSI_M15`: strukket, fortsetter | 64,9 / 60,4 / 54,2 / 60,4 | 64 / 61 / 55 / 56 | 65 / 60 / 53 / 65 | 824 / 839 / 487 / 194 | **Ja** | 46,2 / 48,4 / 49,0 / 49,5 |
| `RSI_H1`, 120 min | 62,3 / 58,0 / 55,2 / 55,1 | 60 / 58 / 53 / 52 | 64 / 58 / 57 / 58 | 1 011 / 1 124 / 629 / 291 | **Ja** | 48,6 / 49,0 / 48,3 / 50,6 |
| `BODY_H1`: stor kropp siste time | 65,8 / 63,7 / 57,0 / 57,3 | 63 / 63 / 59 / 57 | 68 / 64 / 54 / 58 | 903 / 906 / 543 / 201 | **Ja** | 45,6 / 46,5 / 48,0 / 48,6 |
| `CLV_H1`: lukket nær topp eller bunn | 61,7 / 60,5 / 57,9 / 54,1 | 59 / 59 / 60 / 49 | 65 / 62 / 55 / 61 | 1 093 / 1 097 / 684 / 274 | **Ja** | 46,6 / 46,8 / 48,2 / 48,9 |
| `OUT_OF_NARROW_BB_15M`, 120 min: ut av smale bånd | 54,3 / 54,5 / 52,7 / 56,8 | 50 / 51 / 56 / 55 | 58 / 58 / 49 / 59 | 570 / 501 / 296 / 97 | **Ja** | 47,7 / 48,7 / 49,0 / 49,4 |
| `UP`: alltid opp | 46,5 / 49,9 / 51,4 / 41,0 | 46 / 50 / 51 / 41 | – / – / – / – | 1 536 / 1 546 / 908 / 372 | Nei | 50,0 / 50,5 / 50,5 / 52,0 |

**Statsnoten (`USB10Y_USD`)**

| Tegn | Riktig, % | Når det sier opp, % | Når det sier ned, % | Atskilte bevegelser | Stabil | **På alle starter, %** |
|---|---|---|---|---|---|---|
| `NOTE_5M` | 51,3 / 53,4 / 50,3 / 51,7 | 48 / 54 / 52 / 43 | 54 / 53 / 49 / 61 | 1 175 / 1 383 / 825 / 334 | Nei | 50,1 / 49,9 / 49,8 / 50,4 |
| `NOTE_15M` | 52,0 / 54,4 / 51,7 / 52,6 | 49 / 54 / 53 / 43 | 55 / 54 / 50 / 63 | 1 218 / 1 467 / 863 / 347 | Nei | 50,1 / 49,9 / 49,5 / 50,3 |
| `NOTE_15M_STRONG` | 62,2 / 61,6 / 50,4 / 55,1 | 63 / 61 / 50 / 48 | 61 / 62 / 51 / 61 | 392 / 483 / 354 / 128 | Nei | 51,4 / 49,9 / 48,6 / 50,9 |
| `NOTE_1H` | 53,4 / 54,5 / 50,8 / 54,0 | 50 / 54 / 52 / 44 | 56 / 55 / 49 / 64 | 1 254 / 1 498 / 889 / 360 | Nei | 50,5 / 49,8 / 49,2 / 50,6 |
| `NOTE_1H_STRONG` | 60,0 / 59,7 / 52,7 / 57,1 | 59 / 60 / 53 / 48 | 61 / 60 / 52 / 64 | 454 / 526 / 348 / 127 | Nei | 51,9 / 49,9 / 50,1 / 52,6 |
| `NOTE_4H` | 53,4 / 55,3 / 50,7 / 52,0 | 50 / 56 / 52 / 42 | 57 / 55 / 49 / 61 | 1 270 / 1 519 / 902 / 364 | Nei | 50,4 / 50,1 / 50,2 / 50,0 |
| `NOTE_4H_STRONG` | 58,9 / 59,2 / 45,4 / 61,9 | 62 / 62 / 48 / 45 | 56 / 56 / 43 / 74 | 218 / 210 / 170 / 63 | Nei | 51,0 / 49,2 / 51,1 / 51,3 |

`STRONG` er at noten har gått tre ganger så langt som vanlig. Noten peker riktig vei litt oftere enn flaks i de fleste epoker, og mer når den har gått langt. Men i 2022–2024 var det nesten borte, og derfor er ingen av dem stabile alene.

**Sveip, avvisning og brudd, 120 minutter over 2 ATR**

| Tegn | Riktig, % | Når det sier opp, % | Når det sier ned, % | Atskilte bevegelser | Stabil | **På alle starter, %** |
|---|---|---|---|---|---|---|
| `REJECTS_YESTERDAY_M15`: avvist ved gårsdagens topp/bunn, snur | 31,7 / 44,0 / 45,7 / 36,3 | 31 / 49 / 51 / 28 | 32 / 39 / 42 / 43 | 457 / 522 / 274 / 119 | Nei | 51,8 / 51,9 / 50,7 / 50,5 |
| `SWEPT_YESTERDAY`: sveip av gårsdagens topp/bunn, snur | 42,1 / 46,3 / 47,6 / 39,4 | 46 / 49 / 43 / 29 | 38 / 44 / 53 / 50 | 359 / 397 / 230 / 87 | Nei | 51,8 / 51,4 / 51,4 / 48,5 |
| `SWEPT_SWING_H1`: sveip av svingpunkt på H1, snur | 47,1 / 42,5 / 47,4 / 38,5 | 43 / 41 / 45 / 29 | 53 / 44 / 50 / 46 | 323 / 309 / 179 / 80 | Nei | 51,2 / 50,8 / 49,6 / 50,6 |
| `BROKE_YESTERDAY`: brudd, fortsetter | 62,8 / 54,3 / 51,3 / 57,3 | 68 / 55 / 51 / 63 | 57 / 53 / 52 / 49 | 358 / 356 / 209 / 87 | Nei | 48,2 / 47,6 / 49,0 / 51,5 |
| `BROKE_RANGE_H4`: brudd av `donch_h4`, fortsetter | 62,8 / 56,0 / 51,7 / 55,3 | 64 / 52 / 51 / 55 | 62 / 60 / 53 / 57 | 282 / 291 / 158 / 72 | Nei | 47,2 / 48,1 / 48,6 / 52,9 |
| `EDGE_OF_RANGE_H4`: ved kanten av `donch_h4`, bryter ut | 65,9 / 59,6 / 54,1 / 57,6 | 59 / 60 / 55 / 54 | 72 / 59 / 53 / 66 | 680 / 789 / 467 / 219 | Nei | 46,4 / 49,5 / 49,0 / 53,1 |
| `WICK_H1`: lang veke på H1, snur | 51,3 / 49,0 / 52,9 / 53,0 | 46 / 49 / 52 / 51 | 56 / 48 / 54 / 56 | 1 118 / 1 135 / 682 / 279 | Nei | 50,4 / 49,4 / 49,4 / 50,1 |
| `WICK_M15`: lang veke på M15, snur | 48,5 / 50,1 / 50,0 / 48,2 | 45 / 49 / 51 / 44 | 53 / 51 / 49 / 53 | 1 406 / 1 497 / 835 / 360 | Nei | 50,5 / 50,3 / 49,6 / 50,2 |

Å satse på at prisen snur etter et sveip eller en avvisning er oftest **feil** i de store bevegelsene. De går gjennom nivået. Ingen av dem er stabile alene på 120 minutter, men `EDGE_OF_RANGE_H4` er det på 60 (71,5 / 63,7 / 56,0 / 55,5 %). Lange veker sier ingenting.

### Hvilken vei? To og tre ting sammen

195 av 50 496 forsøk er stabile. De 20 beste fra tre epoker, prøvd på den fjerde, ga 15,7 / 13,2 / 11,2 / 5,2 poeng over flaks (i snitt 11,3, der flaks gir [−2,9, +4,3]). Sammenhengen i de store bevegelsene holder altså også der den ikke er valgt, men den er mindre enn i tabellen. Dette er de tydeligste, én eller to fra hver familie:

| Kombinasjon | Min | Riktig i de store, % | Atskilte bevegelser | Stor riktig/feil vei, % av alle slike øyeblikk | **På alle starter, %** |
|---|---|---|---|---|---|
| **Rolig Asia, med trenden:** `EMAS_SIDE & ASIA & M5_BARS_1H_LOW` | 120 | 79,5 / 69,4 / 72,1 / 80,9 | 187 / 148 / 78 / 43 | 1,5/0,4 · 1,2/0,5 · 1,0/0,4 · 2,4/0,6 | 50,2 / 49,2 / 47,7 / 47,8 |
| **Flere nivåer, med trenden:** `RSI_M15 WITH EMAS_SIDE & LEVELS_2_OR_MORE` | 60 | 70,7 / 69,5 / 70,2 / 82,9 | 94 / 83 / 53 / 34 | 2,6/1,1 · 1,6/0,7 · 1,7/0,7 · 2,5/0,5 | 45,0 / 49,4 / 50,3 / 53,4 |
| `CLV_H1 WITH EDGE_OF_RANGE_H4 & LEVELS_2_OR_MORE` | 120 | 71,5 / 66,0 / 67,5 / 71,1 | 85 / 109 / 66 / 46 | 6,0/2,4 · 4,7/2,4 · 4,5/2,2 · 5,1/2,1 | 47,4 / 48,1 / 52,4 / 58,9 |
| **Ut av smale bånd, med trenden:** `OUT_OF_NARROW_BB_10M WITH EMAS_POINT & BB_WIDTH_LOW` | 60 | 63,1 / 62,1 / 63,3 / 71,6 | 238 / 176 / 137 / 37 | 4,6/2,7 · 2,8/1,7 · 5,0/2,9 · 3,3/1,3 | 46,1 / 48,3 / 49,3 / 53,7 |
| **Noten og gull enige i London:** `NOTE_5M WITH GOLD_4H & LONDON` | 60 | 66,4 / 69,9 / 67,9 / 75,0 | 148 / 105 / 53 / 25 | 1,4/0,7 · 0,7/0,3 · 0,7/0,3 · 0,9/0,3 | 48,4 / 49,0 / 49,3 / 48,8 |
| **Noten, trenden og nivåer:** `NOTE_15M WITH EMAS_SIDE & LEVELS_2_OR_MORE` | 120 | 65,3 / 60,4 / 64,6 / 68,5 | 140 / 202 / 117 / 69 | 5,1/2,7 · 4,3/2,8 · 4,2/2,3 · 3,7/1,7 | 45,3 / 50,6 / 49,7 / 52,4 |
| `NOTE_15M_CLEAR WITH CLV_H1` | 60 | 68,8 / 64,4 / 58,5 / 61,1 | 330 / 506 / 351 / 117 | 3,7/1,7 · 2,4/1,3 · 2,9/2,0 · 2,1/1,4 | 48,3 / 47,4 / 48,5 / 50,5 |
| `GOLD_15M & EMAS_POINT_ONE_WAY` | 60 | 58,2 / 58,3 / 55,8 / 59,8 | 1 045 / 1 048 / 631 / 243 | 2,5/1,8 · 2,0/1,4 · 2,2/1,8 · 1,6/1,1 | 47,0 / 47,4 / 48,5 / 49,0 |

- **Bestillingens eksempel, sesjon + kompresjon + notens retning, er ikke stabilt.** Det beste er `NOTE_BEYOND_YESTERDAY & LONDON_TO_NEW_YORK & EMA_CLUSTER_LOW` på 120 minutter: 63,7 / 57,6 / 64,7 / 59,1 % riktig, men med score 0,85 mot et tak på 2,04.
- **Noten er med i 35 av de stabile.** I alle står den sammen med gulls egen bevegelse eller trend, og i noen av dem er poenget at noten står stille.
- **På alle starter** er 0 av 103 bedre enn flaks i hver epoke. 59 er klart dårligere enn flaks samlet, og 1 er klart bedre (`OPPOSITE OF (BODY_H1 AGAINST EMAS_SIDE) & ASIA`, 120 minutter, +1,4 poeng).

### Alt samlet

| Små trær med alle feltene | Riktig i de store, % | I den sikreste femdelen, % | Stor riktig/feil vei når en stor er mest sannsynlig, % |
|---|---|---|---|
| 60 min, lært på de tre andre | 62,8 / 59,9 / 55,9 / 59,6 | 77 / 68 / 66 / 84 | 9/8 · 9/7 · 10/9 · 6/5 |
| 60 min, lært bare på tidligere | – / 60,3 / 55,5 / 59,6 | – / 66 / 67 / 84 | – · 9/6 · 10/9 · 6/5 |
| 120 min, lært på de tre andre | 60,3 / 56,3 / 54,5 / 58,7 | 71 / 64 / 59 / 79 | 16/15 · 15/13 · 17/16 · 10/11 |
| 120 min, lært bare på tidligere | – / 55,9 / 54,5 / 58,7 | – / 64 / 60 / 79 | – · 14/13 · 17/16 · 10/11 |

Trærne finner en retning etter planens krav på begge vinduer. Men i de 5 % av tiden da en stor bevegelse er mest sannsynlig, er de bare riktige i 48–58 % av de store. **Retningen er lettest å se der det sjelden skjer noe, og vanskeligst der det skjer.**

### Kontrollert etterpå

To uavhengige agenter regnet hovedtallene på nytt fra rådata med egen kode. Den ene prøvde å motbevise tolkningen. **Ingen tall var feil.** Alt i tabellen under er sett på etter at svaret var kjent. Det er ikke nye funn.

| Kan det komme av noe annet? | Svar |
|---|---|
| At hver M5-stolpe er en start | Nei. 40 markeder valgt av en mynt gir rundt 50 % |
| At gull har steget | Nei. Både opp- og ned-tegn treffer bedre enn andelen som gikk den veien, i hver epoke. Ett unntak er `BODY_H1` ned i den siste |
| Noen få uker eller ett år | Nei. `GOLD_15M` på 60 minutter er over flaks i alle 16 årene. Men trenden fra EMA-ene tok feil i 2022 |
| At bevegelsen alt var i gang | **Delvis.** Har gull stått stille siste time, er `GOLD_1H` nesten borte (51 / 53 / 52 / 52 %), og `GOLD_15M` mister halvparten eller mer av poengene i de tre første epokene. Trenden (EMA, døgnet, fire timer) og den rolige Asia-økten holder |
| H1-ATR som målestokk | **Delvis.** Med ATR over 20 dager gir den rolige Asia-økten 72 / 63 / 59 / 67 % og stedet med flere nivåer 69 / 67 / 67 / 60 % |
| At lange bevegelser teller mange ganger | **Delvis.** Teller hver bevegelse én gang, blir de to stedene 74 / 62 / 63 / 67 % og 69 / 63 / 64 / 74 % |

- **Vent 60–70 % på nye priser på de to beste stedene, ikke 70–83 %.** De er plukket ut som de beste av 50 496.
- **Hvor snur det?** Bevegelser under 1 ATR går litt oftere mot trenden og den siste bevegelsen. Fra rundt 1,5 ATR går de oftere med.
- **Blir det lettere når en stor bevegelse er ventet?** Nei. Kl. 08–10 og rundt slipp er trendtegnene riktige i 46–53 % på alle starter.
- **Snittet er et annet svar enn treffprosenten.** For `GOLD_15M` går gull i snitt ingen vei på alle starter. For trenden heller snittet ørlite med: `EMAS_SIDE` +0,009 H1-ATR [+0,003, +0,014] på 60 minutter og +0,020 [+0,009, +0,031] på 120. De store
  bevegelsene veier altså litt mer enn de mange små. Det er ujevnt, nesten null i 2022–2024, og altfor lite til å kalles et signal.
- **Avvik fra planen:** Koden dropper en start når neste stolpe kommer mer enn 15 minutter etter. Det sto ikke i planen. Det gjelder 50 av rundt en million starter og én stor bevegelse, og endrer ingen konklusjon.
- **Ikke kontrollert:** trærne, takene og intervallene. H1- og H4-nivåene kommer fra prosjektets egen kode.
