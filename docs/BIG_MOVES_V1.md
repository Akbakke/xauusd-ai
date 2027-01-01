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
