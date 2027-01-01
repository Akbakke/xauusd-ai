# Sier en utløser sammen med trenden hvilken vei gull går? EXPANSION_V1

Bestilt 1. januar 2027 som steg 2 etter [BIG_MOVES_V1](BIG_MOVES_V1.md). **Planen låses og legges på GitHub før noe retningstall er lest.** Resultatet føres inn nederst, og planen endres ikke etterpå.

## Bestillingen

Gi signal (OPP eller NED) bare når **både** en utløser går av **og** trenden peker samme vei. Ellers `WAIT`. Mål retningen på **alle** utløste signaler, ikke bare på dem som ble store.
**Ingen stopp, mål, størrelse, spread eller penger.** Hovedvekten ligger på **2022–2024 og 2025–30. juni 2026**. 2011–2021 er en kontroll på at det samme holdt før. Ingen priser fra 1. juli 2026 eller senere leses.

**Det vi bygger på:** I steg 1 gikk store bevegelser med trenden i 70–83 % på to steder som var plukket ut som de beste av mange. For trenden alene var det 53–60 % etter 2022. På **alle** starter traff trenden
49–51 %, og de to stedene 48–53 %. Spørsmålet nå er om en utløser kan skille de ekte bevegelsene fra resten på forhånd.

## Utløserne

Alt er kjent når M5-stolpen lukker. En utløser går av på **én** stolpe. Den samme utløseren går ikke av igjen samme vei før den har vært stille den veien i en time. En serie nye topper er altså ett brudd.
`ANY` og `TWO_OR_MORE` har ingen egen stillhet, og går av hver gang en av de åtte gjør det. Alle signaler er uansett stille i to timer etterpå (se under).

| Navn | Går av når M5-stolpen |
|---|---|
| `ASIA` | lukker utenfor høyeste eller laveste pris fra 18:00 til 02:00 i New York, låst kl. 02:00. Minst 72 av de 96 stolpene må finnes |
| `ASIA_HARD` | det samme, og stolpen er **hard** |
| `YESTERDAY` | lukker utenfor høyeste eller laveste pris i forrige hele handelsdag (17:00–17:00, minst 100 stolper) |
| `YESTERDAY_EXPANDING` | det samme mens utslagene **øker** |
| `RANGE_4H`, `RANGE_12H` | lukker utenfor området for de 48 eller 144 stolpene før denne |
| `RANGE_4H_EXPANDING`, `RANGE_12H_EXPANDING` | det samme mens utslagene øker |
| `VALUE` | er nummer to på rad som lukker utenfor gårsdagens verdiområde (VAH/VAL), og den før dem lukket innenfor |
| `LVN` | har gått tvers gjennom en luftlomme i volumet for de fem siste hele dagene på høyst 15 minutter |
| `EVENT_5`, `EVENT_10` | er den første hver vei som lukker utenfor området for de første 5 eller 10 minuttene etter et slipp i `events.csv`, høyst en time etter slippet |
| `BURST` | er hard mens utslagene øker, uten noe nivå. Den viser om det er **nivået** eller bare **farten** som teller |
| `ANY` | utløser minst én av de åtte i bestillingens form: `ASIA_HARD`, de tre `_EXPANDING`, `VALUE`, `LVN`, `EVENT_5`, `EVENT_10`. Peker de hver sin vei, er det ikke noe signal |
| `TWO_OR_MORE` | som `ANY`, og minst to av seks slag (Asia, gårsdagen, rullende område, verdiområdet, luftlomme, slipp) har gått av samme vei de siste 15 minuttene |
| `VALUE_FUTURES`, `LVN_FUTURES` | `VALUE` og `LVN` med virkelige kontrakter fra ordreboken. Bare mai 2024–juni 2026 |

- **Hard:** kroppen er minst halve stolpen og minst 0,15 H1-ATR, og volumet er over det vanlige for klokkeslettet (`volz_tod` over 0). Kroppen må peke
  samme vei som bruddet. For `BURST` er det kroppen som gir retningen.
- **Øker:** utslaget de siste 15 minuttene er minst 1,5 ganger snittet av de tolv kvarterene før, og utslaget siste time er større enn timen før den.
- **Brudd av et fast nivå:** én av de tre forrige lukkene var på innsiden av det nivået, og alle fire stolpene er fra samme handelsdag. Da teller også et brudd som først blir hardt på andre eller tredje stolpe.
- **Verdiområdet** er radene rundt den travleste prisen som har 70 % av volumet. En rad er en tidel av snittet av H1-ATR over 20 dager,
  avrundet til et odde antall tidels dollar. Den travleste raden kan begynne hvor som helst, og området vokser én rad om gangen på den siden som har mest.
- **Luftlomme:** minst to rader på rad (jevnet over tre) med høyst halvparten av volumet i den laveste av de to haugene på hver side. De tynne endene av profilen teller ikke.
  Radene begynner på den laveste prisen i de fem dagene. **Begynner de ett hakk lavere, er en tredel av `LVN`-signalene andre**, så `LVN` må leses med det i tankene.
- **Volum for alle årene:** futures finnes bare fra mai 2024. `VALUE` og `LVN` bruker derfor tick-volumet i gull, der hver M5-stolpe fordeles jevnt fra laveste til høyeste pris. På dagene der begge finnes, er
  midterste avstand mellom de to VAH-ene 0,2 H1-ATR, men på hver femte dag over 0,6.

## Filtrene

| Navn | Peker opp eller ned når |
|---|---|
| `NONE` | utløseren alene |
| `TREND` | prisen er på samme side av `ema20_h1`, `ema50_h1` og `ema20_h4` |
| `NOTE` | statsnoten har gått den veien de siste 15 minuttene |
| `QUIET_NIGHT` | **filter 1:** natten var rolig, og `TREND`. Rolig er når Asia-området, delt på snittet av H1-ATR over 20 dager, er blant den laveste tredelen av de 60 handelsdagene før (minst 30 hele netter) |
| `LEVELS_RSI` | **filter 2:** minst to ulike nivåer innen 0,25 H1-ATR, og `rsi_m15` (over 0,65 / under 0,35) og `TREND` samme vei. Nøyaktig som i steg 1 |
| `NOTE_GOLD_4H` | **filter 3:** statsnoten siste 5 minutter og gull siste fire timer samme vei. Nøyaktig som i steg 1 |
| `ANY_FILTER` | minst ett av filter 1, 2 og 3. Peker de hver sin vei, er det ikke noe signal |
| `QUIET_NOW` | **filter 1 slik steg 1 fant det:** det er Asia nå, M5-stolpene siste time er i snitt høyst 0,178 H1-ATR (`M5_BARS_1H_LOW`), og `TREND` |

**Filter 1 måtte oversettes.** Steg 1 fant det *mens* Asia var rolig. Da kan det aldri være sant i London eller New York. `QUIET_NIGHT` tar det med seg inn i vinduene, og `QUIET_NOW` prøves i Asia med
utløserne som kan gå av der. Grensen på 0,178 er den laveste femdelen over alle årene, som i steg 1. Den sier hvor mye gull rører seg og ikke hvilken vei, men den er strengt tatt ikke kjent i 2012.
Med en grense fra årene før ville 3–4 % av signalene etter 2022 vært andre.

## Vinduene

Etter når stolpen lukker. `NEW_YORK` er 07:30–10:30 i New York. `LONDON` er 08:00 i London til 07:30 i New York, altså en time før vinduet i steg 1. `RELEASE` er 5–15 minutter etter et slipp. `ALL_THREE` er de tre samlet. Utløserne etter slipp prøves
i `RELEASE` og i `RELEASE_HOUR` (5–60 minutter), fordi et brudd av de første 10 minuttene ellers bare har én stolpe på seg. `ASIA` er 18:00 i New York til 07:00 i London, bare med `QUIET_NOW`.

## Det som måles

- **Signal:** utløser, filter og vindu stemmer. Den samme regelen er så stille samme vei i to timer (24 stolper).
- **Riktig:** prisen 60 eller 120 minutter etter stolpens slutt er på den siden signalet sa. **Alle signaler teller.**
- **Poeng:** treffprosenten minus det like mange opp- og ned-signaler ville fått ved flaks i samme vindu og epoke. I en epoke der gull steg, får «opp» ikke noe gratis.
  For 2022–juni 2026 samlet brukes flaksen i hver epoke for seg. En trend på noen måneder tas ikke bort av dette. Løftet er der for det.
- **Blir det stort?** Andelen av signalene der prisen har gått over 1,5 og over 2,0 H1-ATR når tiden er ute, riktig vei og feil vei, mot alle starter på **de samme halvtimene** av døgnet. Brede stolper kommer etter
  brede stolper også når en mynt velger retningen. Derfor vises tallet fra myntmarkedene ved siden av (tabellen under kontrollene).
- **Løft (ablasjonen):** poengene minus poengene til filteret **alene** på de samme halvtimene, altså på alle stolper der filteret peker. Uten filter måles det mot at de siste 15 minuttene fortsetter, når gull har gått
  minst 0,25 H1-ATR. Trenden alene i hele vinduet og hele døgnet, altså tallet fra steg 1, vises også.
- **Snittbevegelsen** i H1-ATR den veien signalet sa vises ved siden av. Et brudd kan ta feil oftere enn det har rett og likevel gå lengst når det har rett.
- **Hyppighet:** signaler i uken.
- **Utløserne fra ordreboken** måles bare mot ukene fra 1. mai 2024, også når det gjelder flaks, løft og hyppighet.

Alt vises for 2011–2021, 2022–2024, 2025–juni 2026 og for 2022–juni 2026 samlet. **Uken** er alltid én observasjon når usikkerheten regnes. En uke hører til året onsdagen ligger i.

## Når er det et funn?

**Fire hovedspørsmål er bestemt på forhånd** (`MAIN`): `ANY` med `TREND`, og `ANY` med `ANY_FILTER`, i `ALL_THREE`, på 60 og 120 minutter. Svaret er **ja** når poengene er over 0 i alle tre epokene og intervallet på 98,75 %
for 2022–juni 2026 samlet er over 0. Dette er selve ideen i bestillingen, og den slipper taket fordi den ikke er plukket ut av mange.
**Utløseren virker** først når også løftet har et intervall på 98,75 % over 0 (`ADDS`). Et ja uten det betyr at det er trenden som gjør jobben, og at utløseren ikke trengs.
Filtrene i `ANY_FILTER` ble plukket som de beste i steg 1 på de samme årene. Det er verdt 0,2–0,4 poeng gratis, så et knapt ja der teller mindre enn et ja med `TREND`.

**Alle de andre rutene** (utløser × filter × vindu × tid, 922 i alt) er **`STABLE`** bare når

1. de har minst 40 signaler i 20 uker i hver av de to siste epokene
2. scoren er over **taket**. Scoren er den laveste av poeng ÷ usikkerhet i 2022–2024 og i 2025–juni 2026. Taket er det beste av alle rutene når gull snus opp ned i tilfeldige uker, i 95 av 100 kjøringer
3. poengene er over 0 også i 2011–2021. Rutene fra ordreboken har ikke de årene, og det står da ved dem

En rute er **bevist bedre enn filteret alene** (`BETTER_THAN_FILTER`) bare når den er `STABLE` og løftet for 2022–juni 2026 har et intervall på 95 % over 0. 498 av de 922 rutene har nok
signaler til å dømmes. Resten er **ikke prøvd**. De vises, men dømmes ikke.
Bare den veien utløseren peker, prøves. Er en rute like klart **dårligere** enn flaks, føres det som det (`CLEARLY_WORSE`), for da snur bruddene.

Ved siden av vises:

- **`CARRIES_ON`:** de 20 beste rutene fra årene før, og hva de ga i årene etter.
- **`SORTER`:** små trær (LightGBM) ser alle feltene fra steg 1, hvilke utløsere som gikk av og hva filtrene sier, og lærer av bruddene i årene før hvilke som fortsetter. De svarer på om det finnes **noe** i feltene som skiller
  ekte ekspansjon fra støy. Svaret er ja når den sikreste femdelen gjør det **bedre enn alle bruddene** i begge epokene, og intervallet på 97,5 % for forskjellen samlet er over 0. Femdelen rangeres inne i epoken som prøves, så det er en prøve på
  informasjon og ikke en regel å følge.

## Hvor stor må en fordel være for å bli funnet?

Regnet ved å snu tilfeldige uker, uten å se på retningen. Tallet er poeng over flaks, like mye i begge de siste epokene.

| | Finnes i 50 av 100 | Finnes i 80 av 100 |
|---|---:|---:|
| **Hovedspørsmålene** (rundt 8–9 signaler i uken etter 2022) | **2,7–2,8** | **3,6–3,8** |
| En rute med over 10 signaler i uken | 3,9 | 5,2 |
| En rute med 5–10 i uken | 5,8 | 7,6 |
| En rute med 2–5 i uken | 8,7 | 11,5 |
| En rute med 1–2 i uken | 13 | 17 |
| En rute med under 1 i uken | 17 | 23 |

Hovedspørsmålene finner altså en treffprosent på rundt 54. Sjeldne utløsere som `LVN` og `EVENT` må treffe 65–70 % eller mer før de kan skilles fra flaks.
**Filter 2 er for sjeldent til å dømmes i noe vindu:** rundt 100 signaler med `ANY` på fire og et halvt år.

## Hva svaret betyr

- Årene er brukt mange ganger før. Et ja er et spor å følge på nye priser, ikke et bevis, og ikke en tillatelse til å handle.
- Finnes det ingenting, kommer likevel minst én av `STABLE`, `CLEARLY_WORSE` og et ja på hovedspørsmålene i rundt 7 av 100 slike studier. `SORTS` kommer i tillegg.
- Et nei betyr at fordelen ikke er så stor som i tabellen over. Grenser, utløsere og filtre endres ikke på de samme årene for å få et bedre tall.

## Kontroller før kjøringen

Gjort på antall, størrelser og markeder valgt av en mynt. Ingen retning etter utløserne er lest i de virkelige prisene. Fire kontrollører gikk gjennom planen og koden hver for seg.

| Spørsmål | Svar |
|---|---|
| Ser noe fremover? | Nei. Prisene, statsnoten, kalenderen og ordreboken er kuttet på over 1 100 steder, også kl. 02:00 i New York, ved klokkestilling, rett etter slipp og ved kontraktsbytter. 0 utløsere, filtre eller vinduer er ulike. Feil som ble lagt inn med vilje, ble funnet. Ingenting fra 1. juli 2026 eller senere kan leses |
| Gjør koden det planen sier? | Skrevet på nytt av en annen ut fra planen. Alle utløsere, filtre og vinduer ble like stolpe for stolpe da ordene var gjort tydelige nok. De stedene er skrevet inn over |
| Finner den noe når det ikke er noe der? | I 49 markeder valgt av en mynt: én falsk `STABLE` i 2 av dem, én falsk `CLEARLY_WORSE` i ett, og ingen ja på de fire hovedspørsmålene eller i sorteringen |
| Kan den gi et falskt ja? | Ja, slik den først var skrevet. Et ja på hovedspørsmålene kunne komme av trenden alene, og sorteringen kunne si ja når alle bruddene var like gode. Derfor kom `ADDS` og sammenligningen på samme halvtime til. Begge deler er prøvd på markeder med en kjent fordel |
| Fanger testene feil? | Ja. 224 feil er lagt inn én om gangen. De som slapp gjennom og ville endret et tall, har fått egne tester |

**Så mye oftere enn vanlig på samme tid av døgnet blir det stort når en mynt velger retningen** (midterste av 18 markeder, 2022–juni 2026). Et tall fra de virkelige prisene må være klart over dette før utløseren kan sies å
finne en ekspansjon som fortsetter:

| Utløser med `TREND` | Over 1,5 på 60 min | Over 2,0 på 60 min | Over 1,5 på 120 min | Over 2,0 på 120 min |
|---|---:|---:|---:|---:|
| `ASIA` | 1,2 | 1,4 | 1,1 | 1,2 |
| `ASIA_HARD` | 1,4 | 1,5 | 1,2 | 1,2 |
| `YESTERDAY` | 1,3 | 1,3 | 1,1 | 1,2 |
| `YESTERDAY_EXPANDING` | 1,4 | 1,5 | 1,2 | 1,3 |
| `RANGE_4H` | 1,2 | 1,2 | 1,1 | 1,1 |
| `RANGE_4H_EXPANDING` | 1,2 | 1,3 | 1,1 | 1,2 |
| `RANGE_12H` | 1,3 | 1,4 | 1,1 | 1,2 |
| `RANGE_12H_EXPANDING` | 1,3 | 1,4 | 1,2 | 1,2 |
| `VALUE` | 1,2 | 1,3 | 1,1 | 1,2 |
| `LVN` | 1,4 | 1,4 | 1,2 | 1,3 |
| `EVENT_5` | 1,0 | 1,0 | 1,0 | 1,0 |
| `EVENT_10` | 1,0 | 1,0 | 1,0 | 1,0 |
| `BURST` | 1,2 | 1,3 | 1,1 | 1,2 |
| `ANY` | 1,2 | 1,2 | 1,1 | 1,1 |
| `TWO_OR_MORE` | 1,4 | 1,5 | 1,2 | 1,3 |
| `VALUE_FUTURES` | 1,2 | 1,3 | 1,1 | 1,1 |
| `LVN_FUTURES` | 1,3 | 1,4 | 1,2 | 1,3 |

Kjente småting: 6 av 18 331 `ANY`-signaler faller ut fordi det er hull i prisene etter dem. Kalenderen har ikke rentemøtene i 2011 og 2012 og ikke de to hastekuttene i mars 2020. `LEVELS_RSI` bruker to levetider for nivåer som er satt
på årene til og med 2012. Ingen av delene rører 2022–2026, bortsett fra 2 av de 6 signalene.

## Slik kjøres den

```
bash scripts/gx1_capped_run.sh --class producer --mem 16G -- .venv/bin/python -m gx1.studies.expansion_v1 --rehearse
bash scripts/gx1_capped_run.sh --class producer --mem 16G -- .venv/bin/python -m gx1.studies.expansion_v1 --coins 18 --workers 3
bash scripts/gx1_capped_run.sh --class producer --mem 16G -- .venv/bin/python -m gx1.studies.expansion_v1 --out NY_MAPPE
```

`--rehearse` viser bare antall, tak og styrke. `--coins` gjør hele studien på gull der en mynt har valgt om hver stolpe gikk opp eller ned. Målingen med `--out` kjøres én gang. Koden er
`gx1/studies/expansion_v1.py` og `gx1/studies/expansion_state_v1.py`, med tester i `tests/test_expansion_v1.py` og `tests/test_expansion_more_v1.py`.

## Resultatet, 1. januar 2027

Kjørt én gang på 87 sekunder, etter at planen var låst i `42a9d261d`. Mappen er `EXPANSION_V1_20270101_001`. Alle 922 kombinasjonene står i [EXPANSION_V1_TABLES](EXPANSION_V1_TABLES.md).
Tre tall etter hverandre er alltid 2011–2021 / 2022–2024 / 2025–juni 2026. H1-ATR er det vanlige utslaget på en time. Poeng er treffprosent over flaks. Løft er poeng over filteret alene på de samme halvtimene.

**Nei. Vi fant ingen utløser som sammen med trenden sier hvilken vei gull går.** På alle utløste signaler er retningen riktig i 46–52 %. Det er ikke bedre enn flaks, og ikke bedre enn trenden alene.

| Hovedspørsmål | Signaler i uken | Blir over 1,5 H1-ATR, % | Over 2,0, % | **Riktig på alle, %** | Svar |
|---|---:|---:|---:|---:|---|
| `ANY` med `TREND`, 60 min | 8,9 / 8,9 / 7,7 | 14,4 / 14,9 / 10,5 | 8,8 / 8,2 / 5,6 | 47,1 / 47,4 / 49,6 | **Nei** |
| `ANY` med `TREND`, 120 min | 8,9 / 8,9 / 7,7 | 25,7 / 26,5 / 19,6 | 16,5 / 17,8 / 12,8 | 47,3 / 48,6 / 52,2 | **Nei** |
| `ANY` med `ANY_FILTER`, 60 min | 7,8 / 9,2 / 6,7 | 15,2 / 16,2 / 11,8 | 9,1 / 8,7 / 5,8 | 46,1 / 47,5 / 48,6 | **Nei** |
| `ANY` med `ANY_FILTER`, 120 min | 7,8 / 9,2 / 6,7 | 27,0 / 29,4 / 22,1 | 17,4 / 19,5 / 13,9 | 46,6 / 50,1 / 50,3 | **Nei** |

| | Poeng over flaks | Samlet 2022–juni 2026 | Løft mot filteret alene | Samlet 2022–juni 2026 | Snittbevegelse, H1-ATR |
|---|---:|---:|---:|---:|---:|
| `ANY` med `TREND`, 60 min | −2,9 / −2,6 / −0,7 | −2,0 [−4,8, +0,7] | −1,7 / −2,1 / −1,7 | −2,0 [−4,5, +0,6] | +0,02 / −0,05 / +0,04 |
| `ANY` med `TREND`, 120 min | −2,7 / −1,5 / +1,9 | −0,5 [−3,3, +2,5] | −2,0 / −0,6 / −0,5 | −0,6 [−2,9, +1,8] | +0,04 / +0,00 / +0,08 |
| `ANY` med `ANY_FILTER`, 60 min | −3,9 / −2,5 / −1,6 | −2,3 [−4,8, +0,3] | −2,4 / −2,0 / −2,5 | −2,1 [−4,5, +0,3] | −0,01 / −0,03 / +0,04 |
| `ANY` med `ANY_FILTER`, 120 min | −3,4 / +0,0 / +0,1 | +0,1 [−2,6, +2,8] | −2,5 / +0,7 / −1,6 | +0,1 [−2,2, +2,5] | +0,02 / +0,02 / +0,07 |

Intervallene her er på 98,75 %. Ingen av de fire er `ADDS`.

- **Ingen av de 498 rutene med nok signaler er `STABLE`**, og derfor er ingen bevist bedre enn filteret alene. Den beste har score 1,75, og taket er 2,31. I markedene valgt av en mynt er den beste oftest rundt 1,6.
- **424 av de 922 rutene hadde for få signaler** og er ikke prøvd.
- **Hvor skarp er prøven?** For `ANY` med `TREND`, 2022–juni 2026 samlet, er en fordel over 0,7 poeng på 60 minutter og 2,5 på 120 lite sannsynlig. En innlagt fordel på 4 poeng ble funnet i rundt 85 av 100 forsøk. For siste epoke alene, og for de
  fleste enkeltutløserne, er prøven grovere. Der kan en fordel på noen få poeng finnes uten at vi ser den.
- **I 2011–2021 var bruddene klart dårligere enn flaks.** Bare 17 av 466 ruter er over flaks i de årene. Gull gikk likevel ikke imot i snitt: bruddene tok oftere feil med små bevegelser og hadde oftere rett i de store. 47 % riktig betyr altså ikke
  at det hjelper å snu signalet. Etter 2022 ses ikke dette tydelig.
- Av 498 ruter er 80 over flaks i begge de siste epokene, og 4 er det i alle årene de har. I markedene valgt av en mynt er det 33–151 som er over flaks i alle årene.

### Løfter utløseren noe? (ablasjonen)

| Riktig retning, % (2011–21 / 2022–24 / 2025–26) | 60 minutter | 120 minutter |
|---|---:|---:|
| Trenden alene, hele døgnet (som i steg 1) | 48,7 / 49,6 / 50,4 | 48,8 / 49,2 / 50,5 |
| Trenden alene, de tre vinduene | 48,8 / 49,6 / 50,9 | 49,3 / 48,9 / 52,1 |
| Utløseren alene (`ANY`) | 46,7 / 48,2 / 49,1 | 47,0 / 49,3 / 49,1 |
| **Utløser og trend** | 47,1 / 47,4 / 49,6 | 47,3 / 48,6 / 52,2 |
| Trenden alene, på de samme halvtimene | 48,8 / 49,6 / 51,4 | 49,3 / 49,2 / 52,8 |
| **Utløser og minst ett av filter 1–3** | 46,1 / 47,5 / 48,6 | 46,6 / 50,1 / 50,3 |
| Minst ett av filter 1–3 alene, på de samme halvtimene | 48,5 / 49,5 / 51,3 | 49,1 / 49,4 / 52,0 |

Nei. I 2022–2024 og 2025–juni 2026 treffer utløser og trend sammen litt dårligere enn trenden alene på de samme halvtimene, på begge tidene. I steg 1 var det siste tallet for trenden hele døgnet 50,2 på 60 minutter. Her er noen færre starter med.

### Hver utløser med trenden, 60 minutter

| Utløser | Signaler i uken | Blir over 1,5 H1-ATR, % | Over 2,0, % | **Riktig på alle, %** | Poeng 2022–26 | Løft 2022–26 |
|---|---:|---:|---:|---:|---:|---:|
| `ANY` | 8,9 / 8,9 / 7,7 | 14,4 / 14,9 / 10,5 | 8,8 / 8,2 / 5,6 | 47,1 / 47,4 / 49,6 | −2,0 [−4,1, +0,1] | −2,0 [−3,8, −0,1] |
| `TWO_OR_MORE` | 4,1 / 4,1 / 3,0 | 18,3 / 21,5 / 16,5 | 12,5 / 13,0 / 8,0 | 46,4 / 48,1 / 54,0 | −0,4 [−3,5, +2,8] | −0,5 [−3,5, +2,7] |
| `ASIA` | 4,8 / 5,1 / 3,9 | 15,1 / 15,2 / 10,3 | 9,0 / 8,6 / 5,4 | 46,9 / 47,5 / 54,8 | −0,6 [−3,4, +2,1] | −0,5 [−3,1, +2,1] |
| `ASIA_HARD` | 4,0 / 3,9 / 3,4 | 16,4 / 17,0 / 12,1 | 10,5 / 9,5 / 6,0 | 47,2 / 49,4 / 50,6 | −0,4 [−3,5, +2,9] | −0,3 [−3,4, +2,9] |
| `YESTERDAY` | 3,2 / 3,4 / 2,7 | 19,2 / 21,4 / 13,8 | 11,6 / 14,0 / 6,5 | 46,4 / 51,8 / 53,5 | +2,1 [−1,4, +5,7] | +2,1 [−1,4, +5,5] |
| `YESTERDAY_EXPANDING` | 2,6 / 2,6 / 2,0 | 22,2 / 24,9 / 16,9 | 14,3 / 15,4 / 9,4 | 47,1 / 48,9 / 55,0 | +0,5 [−3,5, +4,9] | +0,5 [−3,3, +4,8] |
| `RANGE_4H` | 6,6 / 6,9 / 6,3 | 15,1 / 14,4 / 11,9 | 9,7 / 8,7 / 5,6 | 46,3 / 47,6 / 48,4 | −2,3 [−4,8, +0,1] | −2,2 [−4,5, +0,1] |
| `RANGE_4H_EXPANDING` | 5,9 / 5,8 / 4,8 | 16,5 / 16,3 / 14,2 | 10,6 / 9,6 / 7,6 | 46,8 / 48,2 / 48,7 | −1,8 [−4,4, +1,0] | −1,7 [−4,3, +1,0] |
| `RANGE_12H` | 5,4 / 5,5 / 4,5 | 16,9 / 17,8 / 14,3 | 10,8 / 10,6 / 6,7 | 45,4 / 48,8 / 51,7 | −0,5 [−3,2, +2,1] | −0,5 [−2,9, +2,1] |
| `RANGE_12H_EXPANDING` | 4,8 / 4,6 / 3,6 | 18,2 / 21,4 / 16,5 | 11,6 / 12,6 / 8,8 | 45,9 / 48,0 / 51,6 | −1,1 [−4,1, +2,0] | −1,1 [−3,9, +1,9] |
| `VALUE` | 3,1 / 3,3 / 2,4 | 15,3 / 18,5 / 15,4 | 9,6 / 11,0 / 6,9 | 45,2 / 49,2 / 51,6 | −0,2 [−3,8, +3,5] | −0,2 [−3,5, +3,3] |
| `LVN` | 1,0 / 1,0 / 0,6 | 18,7 / 23,2 / 12,2 | 12,1 / 13,5 / 2,0 | 43,2 / 41,9 / 65,3 | −2,7 [−10,3, +4,8] | −2,5 [−10,3, +4,8] |
| `EVENT_5` | 0,6 / 0,7 / 0,7 | 25,3 / 50,9 / 27,1 | 16,5 / 30,6 / 13,6 | 46,0 / 49,1 / 54,2 | +0,9 [−6,3, +8,2] | −1,6 [−7,0, +4,0] |
| `EVENT_10` | 0,6 / 0,6 / 0,6 | 23,4 / 45,0 / 19,6 | 15,3 / 29,0 / 13,7 | 46,4 / 46,0 / 58,8 | +0,4 [−7,4, +8,1] | −2,1 [−8,3, +4,4] |
| `BURST` | 6,5 / 5,9 / 5,6 | 15,1 / 17,1 / 13,3 | 9,0 / 10,0 / 6,3 | 48,0 / 47,3 / 51,7 | −1,4 [−4,0, +1,2] | −1,3 [−3,8, +1,2] |
| `VALUE_FUTURES` | 0,0 / 3,5 / 2,5 | – / 14,8 / 13,8 | – / 7,4 / 5,6 | – / 52,5 / 46,9 | −1,2 [−6,7, +4,7] | −1,9 [−7,1, +3,3] |
| `LVN_FUTURES` * | 0,0 / 0,8 / 0,6 | – / 22,2 / 12,2 | – / 14,8 / 6,1 | – / 55,6 / 57,1 | +7,0 [−4,9, +18,3] | +5,4 [−6,8, +16,6] |

`*` betyr at det er for få signaler til å dømme. Intervallene er på 95 %. Vinduet er de tre samlet, men `EVENT_5` og `EVENT_10` er målt 5–60 minutter etter slipp. Utløserne fra ordreboken har bare mai–desember 2024 i den midterste epoken.

### Hver utløser med trenden, 120 minutter

| Utløser | Signaler i uken | Blir over 1,5 H1-ATR, % | Over 2,0, % | **Riktig på alle, %** | Poeng 2022–26 | Løft 2022–26 |
|---|---:|---:|---:|---:|---:|---:|
| `ANY` | 8,9 / 8,9 / 7,7 | 25,7 / 26,5 / 19,6 | 16,5 / 17,8 / 12,8 | 47,3 / 48,6 / 52,2 | −0,5 [−2,6, +1,7] | −0,6 [−2,3, +1,2] |
| `TWO_OR_MORE` | 4,1 / 4,1 / 3,0 | 30,9 / 33,3 / 24,1 | 21,5 / 23,7 / 13,9 | 47,5 / 47,7 / 53,2 | −0,9 [−4,1, +2,4] | −1,2 [−4,2, +1,7] |
| `ASIA` | 4,8 / 5,1 / 3,9 | 25,8 / 27,8 / 22,1 | 17,4 / 19,5 / 14,1 | 48,1 / 49,6 / 54,6 | +0,8 [−2,0, +3,8] | +0,8 [−1,8, +3,5] |
| `ASIA_HARD` | 4,0 / 3,9 / 3,4 | 26,8 / 29,2 / 20,4 | 18,4 / 19,7 / 11,7 | 48,1 / 50,2 / 52,5 | +0,7 [−2,5, +3,9] | +0,7 [−2,4, +3,6] |
| `YESTERDAY` | 3,2 / 3,4 / 2,7 | 29,5 / 32,6 / 23,5 | 20,6 / 24,0 / 12,4 | 48,1 / 48,6 / 49,8 | −1,2 [−4,8, +2,7] | −1,3 [−4,6, +2,2] |
| `YESTERDAY_EXPANDING` | 2,6 / 2,6 / 2,0 | 33,9 / 37,9 / 23,8 | 23,5 / 27,6 / 13,8 | 48,9 / 48,9 / 56,9 | +1,0 [−3,3, +5,2] | +0,7 [−3,0, +4,4] |
| `RANGE_4H` | 6,6 / 6,9 / 6,3 | 27,0 / 27,5 / 19,2 | 17,6 / 18,0 / 11,7 | 48,6 / 46,9 / 50,6 | −2,0 [−4,4, +0,2] | −2,0 [−4,1, −0,1] |
| `RANGE_4H_EXPANDING` | 5,9 / 5,8 / 4,8 | 29,1 / 30,5 / 22,9 | 19,2 / 21,3 / 13,9 | 48,0 / 47,6 / 51,3 | −1,4 [−4,2, +1,3] | −1,6 [−4,0, +0,8] |
| `RANGE_12H` | 5,4 / 5,5 / 4,5 | 28,2 / 30,1 / 21,1 | 19,3 / 20,2 / 13,8 | 48,2 / 50,8 / 52,0 | +0,9 [−1,8, +3,7] | +0,8 [−1,5, +3,3] |
| `RANGE_12H_EXPANDING` | 4,8 / 4,6 / 3,6 | 30,1 / 32,9 / 23,2 | 20,7 / 23,2 / 14,4 | 47,2 / 50,1 / 50,5 | +0,1 [−3,1, +3,2] | −0,2 [−3,0, +2,7] |
| `VALUE` | 3,1 / 3,3 / 2,4 | 26,7 / 27,2 / 18,6 | 17,4 / 18,0 / 11,2 | 45,7 / 50,6 / 52,7 | +1,0 [−2,7, +4,8] | +0,9 [−2,6, +4,4] |
| `LVN` | 1,0 / 1,0 / 0,6 | 28,6 / 35,5 / 20,4 | 19,2 / 29,0 / 10,2 | 43,2 / 47,1 / 63,3 | +0,7 [−6,6, +7,5] | +0,2 [−6,7, +6,8] |
| `EVENT_5` | 0,6 / 0,7 / 0,7 | 38,3 / 49,1 / 42,4 | 29,5 / 34,3 / 28,8 | 48,8 / 48,1 / 52,5 | −0,3 [−8,1, +6,8] | −2,6 [−8,0, +2,5] |
| `EVENT_10` | 0,6 / 0,6 / 0,6 | 37,4 / 44,0 / 37,3 | 28,4 / 33,0 / 19,6 | 46,1 / 46,0 / 60,8 | +1,0 [−7,3, +8,5] | −1,5 [−7,3, +4,0] |
| `BURST` | 6,5 / 5,9 / 5,6 | 27,2 / 30,0 / 21,8 | 17,3 / 20,3 / 13,3 | 46,2 / 49,0 / 51,5 | −0,4 [−2,9, +2,1] | −0,5 [−2,9, +1,8] |
| `VALUE_FUTURES` | 0,0 / 3,5 / 2,5 | – / 28,7 / 21,4 | – / 16,4 / 12,8 | – / 41,0 / 48,5 | −4,7 [−10,7, +1,5] | −6,1 [−11,3, −0,5] |
| `LVN_FUTURES` * | 0,0 / 0,8 / 0,6 | – / 37,0 / 28,6 | – / 25,9 / 14,3 | – / 59,3 / 49,0 | +3,1 [−7,6, +13,5] | +0,8 [−9,5, +10,9] |

### Finner utløserne ekte ekspansjon?

**De finner litt mer bevegelse, men den går nesten like ofte feil vei.** 7 % av signalene fra `ANY` med `TREND` blir over 2,0 H1-ATR på 60 minutter, og 93 % blir det ikke.

| Utløser med `TREND`, 60 min, 2022–juni 2026 | Over 2,0 H1-ATR, % | Riktig vei / feil vei | Ganger det vanlige på samme tid | Når en mynt velger (midterste, 5–95 %) |
|---|---:|---:|---:|---:|
| `ANY` | 7,4 | 4,0 / 3,4 | 1,18 | 1,23 (1,08–1,40) |
| `TWO_OR_MORE` | 11,6 | 6,4 / 5,2 | 1,65 | 1,50 (1,31–1,65) |
| `ASIA` | 7,7 | 4,4 / 3,4 | 1,33 | 1,39 (1,15–1,58) |
| `ASIA_HARD` | 8,4 | 4,4 / 4,0 | 1,48 | 1,49 (1,30–1,72) |
| `YESTERDAY` | 11,8 | 6,6 / 5,2 | 1,78 | 1,35 (1,21–1,64) |
| `YESTERDAY_EXPANDING` | 13,7 | 7,7 / 6,0 | 1,74 | 1,54 (1,24–1,76) |
| `RANGE_4H` | 7,7 | 4,6 / 3,2 | 1,34 | 1,22 (1,17–1,41) |
| `RANGE_4H_EXPANDING` | 9,0 | 5,1 / 4,0 | 1,33 | 1,31 (1,14–1,39) |
| `RANGE_12H` | 9,5 | 5,1 / 4,4 | 1,56 | 1,38 (1,20–1,51) |
| `RANGE_12H_EXPANDING` | 11,5 | 5,9 / 5,6 | 1,65 | 1,39 (1,22–1,51) |
| `VALUE` | 9,9 | 5,4 / 4,5 | 1,54 | 1,29 (0,95–1,62) |
| `LVN` | 10,8 | 6,9 / 3,9 | 1,25 | 1,42 (1,08–1,74) |
| `EVENT_5` | 24,6 | 10,2 / 14,4 | 1,15 | 1,03 (0,91–1,29) |
| `EVENT_10` | 23,8 | 8,6 / 15,2 | 1,15 | 1,02 (0,74–1,24) |
| `BURST` | 8,8 | 4,8 / 4,0 | 1,33 | 1,29 (1,20–1,49) |

- Mye av økningen kommer også når en mynt velger retningen: brede stolper følges av brede stolper. For de fleste utløserne er det hele forklaringen. `YESTERDAY`, `RANGE_12H` og `RANGE_12H_EXPANDING` ligger litt over det en mynt gir, så de
  varsler noe mer bevegelse. Men av de bevegelsene går bare 51–56 % riktig vei, og de er få.
- **Derfor hjelper ikke de 70–83 % fra steg 1.** De gjaldt bare to utvalgte steder, og de gjelder fortsatt der. I rolig Asia gikk 75 / 72 / 81 % av de store med trenden på 120 minutter, uten utløser. Men bare 1,9 / 1,4 / 2,9 % av startene ble
  store, og på alle startene var 49,8 / 47,7 / 47,8 % riktig. Med en utløser i tillegg var 46 / 43 / 46 % av signalene riktig. Hvilke som blir store, vet vi først etterpå.

### Filter 1, 2 og 3

**Filter 1: rolig natt og siden av EMA-ene, 120 minutter** (de tre vinduene, slippene 5–60 minutter etter)

| Utløser | Signaler i uken | Blir over 1,5 H1-ATR, % | Over 2,0, % | **Riktig på alle, %** | Poeng 2022–26 | Løft 2022–26 |
|---|---:|---:|---:|---:|---:|---:|
| `ANY` | 3,3 / 3,0 / 2,5 | 29,0 / 29,4 / 24,0 | 19,3 / 19,4 / 17,0 | 46,3 / 51,0 / 56,0 | +2,2 [−1,8, +6,4] | +1,6 [−2,0, +5,3] |
| `TWO_OR_MORE` | 1,6 / 1,4 / 1,1 | 34,0 / 38,9 / 22,5 | 22,9 / 28,3 / 14,6 | 46,4 / 49,1 / 55,1 | +0,6 [−5,0, +6,3] | +0,0 [−5,3, +5,6] |
| `ASIA` | 1,9 / 1,8 / 1,4 | 27,6 / 30,5 / 22,0 | 19,5 / 21,6 / 12,8 | 47,3 / 46,5 / 56,9 | −0,9 [−5,9, +4,3] | −1,2 [−5,9, +3,7] |
| `ASIA_HARD` | 1,5 / 1,4 / 1,1 | 29,2 / 32,2 / 21,2 | 20,5 / 23,2 / 14,1 | 46,3 / 48,8 / 51,8 | −0,6 [−6,8, +5,3] | −1,0 [−6,8, +4,7] |
| `YESTERDAY` | 1,2 / 1,3 / 0,9 | 33,1 / 35,0 / 30,7 | 22,3 / 27,4 / 18,7 | 46,8 / 46,7 / 52,0 | −2,1 [−7,9, +3,3] | −2,5 [−8,0, +2,7] |
| `YESTERDAY_EXPANDING` | 1,0 / 1,0 / 0,7 | 37,5 / 41,0 / 31,5 | 25,0 / 30,8 / 20,4 | 47,9 / 46,8 / 61,1 | +0,2 [−6,6, +7,0] | −0,2 [−6,9, +6,1] |
| `RANGE_4H` | 2,4 / 2,3 / 2,1 | 31,8 / 33,2 / 23,5 | 20,9 / 21,6 / 14,5 | 47,4 / 47,3 / 57,2 | +0,1 [−4,1, +4,3] | −0,4 [−4,2, +3,6] |
| `RANGE_4H_EXPANDING` | 2,2 / 1,9 / 1,6 | 33,1 / 36,5 / 25,4 | 22,6 / 26,4 / 16,2 | 47,4 / 51,7 / 54,6 | +2,3 [−2,6, +7,5] | +1,7 [−2,9, +6,8] |
| `RANGE_12H` | 2,1 / 2,0 / 1,7 | 32,5 / 34,8 / 22,2 | 22,4 / 23,5 / 15,6 | 47,5 / 50,3 / 54,1 | +1,2 [−3,5, +6,0] | +0,6 [−4,2, +5,4] |
| `RANGE_12H_EXPANDING` | 1,9 / 1,7 / 1,3 | 34,0 / 36,6 / 26,2 | 23,8 / 27,1 / 18,4 | 46,9 / 52,3 / 49,5 | +1,3 [−4,5, +7,1] | +0,7 [−4,6, +6,3] |
| `VALUE` | 1,3 / 1,3 / 0,9 | 28,7 / 30,0 / 21,9 | 18,5 / 20,5 / 15,1 | 44,8 / 50,0 / 60,3 | +2,6 [−3,5, +8,7] | +2,0 [−3,6, +7,8] |
| `LVN` * | 0,3 / 0,3 / 0,2 | 29,5 / 44,4 / 33,3 | 18,0 / 37,8 / 25,0 | 44,8 / 46,7 / 66,7 | +0,4 [−13,2, +13,7] | +0,0 [−13,3, +12,3] |
| `EVENT_5` * | 0,3 / 0,3 / 0,4 | 38,6 / 49,0 / 51,7 | 28,8 / 32,7 / 37,9 | 47,1 / 38,8 / 65,5 | −1,2 [−12,7, +9,0] | −2,9 [−10,7, +4,4] |
| `EVENT_10` * | 0,2 / 0,3 / 0,3 | 41,5 / 46,7 / 42,3 | 31,7 / 33,3 / 26,9 | 43,0 / 31,1 / 69,2 | −4,9 [−16,8, +6,2] | −5,9 [−14,9, +2,8] |
| `BURST` | 2,2 / 1,9 / 1,7 | 31,6 / 34,7 / 24,6 | 20,5 / 24,1 / 14,9 | 45,1 / 50,3 / 53,7 | +1,1 [−3,5, +5,5] | +0,4 [−4,0, +4,8] |
| `VALUE_FUTURES` | 0,0 / 1,5 / 1,0 | – / 25,5 / 25,3 | – / 17,6 / 13,9 | – / 47,1 / 50,6 | −1,3 [−10,2, +8,0] | −3,5 [−12,0, +5,4] |
| `LVN_FUTURES` * | 0,0 / 0,3 / 0,2 | – / 40,0 / 23,1 | – / 20,0 / 15,4 | – / 60,0 / 61,5 | +10,7 [−8,0, +29,6] | +7,8 [−10,4, +26,1] |

Ikke et funn. `ANY` har +2,2 poeng [−1,8, +6,4] og score 0,34, og var klart dårligere enn flaks i 2011–2021 (−3,7 poeng). Med rundt tre signaler i uken kan prøven ikke utelukke en fordel på noen få poeng.

**Filter 1 slik steg 1 fant det** (`QUIET_NOW`, i Asia mens det er stille), med `ANY`: 1,9 / 2,0 / 1,4 signaler i uken. På 120 minutter er 46 / 43 / 46 % riktig, og på 60 minutter 46 / 42 / 54 %. På 120 minutter blir 7,2 / 4,8 / 15,6 % over
1,5 H1-ATR og 3,4 / 1,3 / 9,2 % over 2,0. Gull går i snitt ingen vei etter disse bruddene, så heller ikke dette er et funn.

**Filter 2: to nivåer og RSI og EMA enige, 60 minutter** (signaler i alt, ikke i uken)

| Utløser | Signaler i alt | Blir over 1,5 H1-ATR, % | Over 2,0, % | **Riktig på alle, %** | Poeng 2022–26 | Løft 2022–26 |
|---|---:|---:|---:|---:|---:|---:|
| `ANY` * | 175 / 65 / 39 | 12,0 / 10,8 / 12,8 | 6,9 / 7,7 / 10,3 | 47,4 / 49,2 / 43,6 | −3,1 [−12,6, +6,2] | −3,9 [−12,7, +5,0] |
| `TWO_OR_MORE` * | 72 / 24 / 18 | 19,4 / 8,3 / 16,7 | 13,9 / 4,2 / 11,1 | 41,7 / 45,8 / 61,1 | +2,5 [−12,6, +17,7] | +0,8 [−13,7, +15,4] |
| `ASIA` * | 67 / 23 / 17 | 9,0 / 8,7 / 5,9 | 7,5 / 4,3 / 0,0 | 46,3 / 60,9 / 41,2 | +2,3 [−13,7, +18,7] | +1,0 [−13,9, +15,9] |
| `YESTERDAY` * | 85 / 34 / 21 | 11,8 / 11,8 / 14,3 | 5,9 / 5,9 / 9,5 | 44,7 / 47,1 / 52,4 | −0,7 [−14,2, +12,5] | −2,3 [−15,0, +9,6] |
| `RANGE_4H` * | 95 / 32 / 27 | 21,1 / 6,2 / 7,4 | 10,5 / 3,1 / 3,7 | 45,3 / 43,8 / 48,1 | −4,4 [−16,3, +7,8] | −4,8 [−16,5, +7,0] |
| `RANGE_12H` * | 113 / 37 / 29 | 17,7 / 8,1 / 3,4 | 10,6 / 5,4 / 0,0 | 46,9 / 48,6 / 41,4 | −4,8 [−17,0, +7,3] | −4,8 [−16,9, +6,7] |
| `BURST` * | 53 / 24 / 12 | 11,3 / 20,8 / 16,7 | 5,7 / 16,7 / 8,3 | 60,4 / 50,0 / 66,7 | +5,5 [−10,2, +20,6] | +6,9 [−8,8, +21,7] |

Ikke prøvd i praksis. Ingen av rutene har nok signaler, og med `ANY` er det under ett i uken. Poeng vises ikke når det er under 20 signaler etter 2022. Resten av utløserne står i tabellfilen.

**Filter 3: statsnoten og gulls siste fire timer enige, London, 60 minutter** (slippene 5–60 minutter etter)

| Utløser | Signaler i uken | Blir over 1,5 H1-ATR, % | Over 2,0, % | **Riktig på alle, %** | Poeng 2022–26 | Løft 2022–26 |
|---|---:|---:|---:|---:|---:|---:|
| `ANY` | 2,7 / 3,5 / 2,2 | 5,9 / 5,1 / 3,4 | 2,4 / 2,4 / 0,6 | 45,5 / 49,0 / 44,0 | −2,2 [−5,8, +1,4] | −2,4 [−5,8, +0,9] |
| `TWO_OR_MORE` | 0,9 / 1,2 / 0,8 | 10,1 / 6,2 / 6,7 | 5,4 / 2,6 / 3,3 | 43,9 / 45,3 / 48,3 | −4,0 [−9,9, +1,8] | −4,5 [−10,3, +1,2] |
| `ASIA` | 1,4 / 2,0 / 1,2 | 5,4 / 6,5 / 6,5 | 2,3 / 3,3 / 2,2 | 46,5 / 50,5 / 50,0 | +0,2 [−4,7, +4,7] | −0,1 [−4,8, +4,3] |
| `ASIA_HARD` | 1,2 / 1,6 / 1,0 | 6,4 / 6,4 / 6,3 | 3,2 / 3,6 / 2,5 | 45,4 / 47,4 / 46,8 | −2,9 [−8,6, +2,9] | −3,2 [−8,7, +2,4] |
| `YESTERDAY` * | 0,5 / 0,7 / 0,4 | 9,0 / 7,1 / 7,1 | 3,8 / 5,3 / 3,6 | 43,4 / 51,3 / 46,4 | +0,5 [−7,7, +9,1] | +0,0 [−7,8, +8,5] |
| `YESTERDAY_EXPANDING` * | 0,4 / 0,4 / 0,3 | 10,1 / 7,9 / 9,5 | 5,3 / 4,8 / 4,8 | 44,2 / 50,8 / 42,9 | −1,0 [−12,2, +10,3] | −1,5 [−12,5, +9,6] |
| `RANGE_4H` | 2,1 / 3,2 / 1,9 | 5,7 / 3,9 / 2,6 | 2,1 / 2,2 / 1,3 | 45,2 / 44,3 / 44,1 | −5,8 [−9,8, −2,0] | −5,9 [−9,4, −2,4] |
| `RANGE_4H_EXPANDING` | 1,6 / 2,1 / 1,3 | 7,0 / 4,2 / 3,9 | 2,7 / 2,1 / 2,0 | 46,6 / 50,6 / 45,1 | −0,8 [−5,8, +4,2] | −1,0 [−5,9, +3,8] |
| `RANGE_12H` | 1,3 / 2,1 / 1,0 | 7,8 / 5,9 / 6,2 | 3,2 / 2,8 / 3,8 | 44,6 / 48,1 / 45,0 | −2,6 [−7,4, +2,2] | −2,5 [−7,2, +2,2] |
| `RANGE_12H_EXPANDING` | 1,1 / 1,4 / 0,7 | 8,4 / 5,1 / 7,0 | 3,6 / 2,8 / 3,5 | 45,0 / 48,6 / 49,1 | −1,3 [−7,7, +5,1] | −1,6 [−7,9, +4,6] |
| `VALUE` * | 0,5 / 0,6 / 0,4 | 5,5 / 10,2 / 3,1 | 3,2 / 3,1 / 0,0 | 42,5 / 44,9 / 53,1 | −3,2 [−11,4, +5,4] | −3,2 [−11,4, +5,2] |
| `LVN` * | 0,2 / 0,2 / 0,1 | 11,8 / 8,6 / 9,1 | 3,2 / 0,0 / 0,0 | 39,8 / 40,0 / 63,6 | −3,8 [−17,9, +10,8] | −4,4 [−18,4, +10,2] |
| `EVENT_5` | 0,5 / 0,7 / 0,5 | 25,6 / 41,2 / 31,0 | 16,2 / 20,6 / 16,7 | 46,2 / 48,0 / 54,8 | +0,0 [−7,5, +7,7] | −1,9 [−8,4, +4,9] |
| `EVENT_10` | 0,4 / 0,6 / 0,5 | 23,4 / 39,8 / 23,8 | 14,3 / 23,7 / 16,7 | 47,5 / 45,2 / 50,0 | −3,2 [−12,0, +5,4] | −5,7 [−13,3, +2,3] |
| `BURST` | 1,6 / 2,1 / 1,6 | 5,4 / 4,6 / 5,6 | 1,9 / 2,4 / 2,4 | 48,7 / 50,8 / 50,4 | +0,6 [−3,9, +5,2] | +0,6 [−3,8, +5,0] |
| `VALUE_FUTURES` * | 0,0 / 0,5 / 0,3 | – / 5,3 / 7,4 | – / 5,3 / 0,0 | – / 57,9 / 55,6 | +6,6 [−7,6, +20,3] | +6,8 [−7,9, +20,7] |
| `LVN_FUTURES` * | 0,0 / 0,1 / 0,1 | – / 20,0 / 0,0 | – / 20,0 / 0,0 | – / 40,0 / 55,6 | – | – |

Nei. `ANY` er under flaks i alle tre epokene.

### De som så best ut

| De seks beste av 498, etter score | Riktig, % | Signaler i uken | Poeng 2022–26 | Score (taket er 2,31) |
|---|---:|---:|---:|---:|
| `ASIA` med `NOTE`, `LONDON`, 120 min | 48,5 / 54,3 / 58,0 | 1,7 / 2,4 / 1,4 | +5,0 [+1,1, +9,1] | 1,75 |
| `ASIA_HARD` med `TREND`, `NEW_YORK`, 120 min | 46,4 / 54,1 / 58,2 | 2,0 / 1,9 / 1,8 | +5,5 [+0,3, +10,3] | 1,46 |
| `ASIA_HARD` med `NONE`, `NEW_YORK`, 120 min | 45,8 / 52,8 / 55,2 | 2,7 / 2,7 / 2,5 | +3,6 [−0,5, +7,3] | 1,24 |
| `ASIA_HARD` med `NOTE`, `NEW_YORK`, 120 min | 44,3 / 53,3 / 60,4 | 1,5 / 2,1 / 1,4 | +5,1 [+0,2, +9,8] | 1,21 |
| `ASIA_HARD` med `NOTE_GOLD_4H`, `NEW_YORK`, 120 min | 46,0 / 53,5 / 58,4 | 1,3 / 1,8 / 1,1 | +4,7 [−0,3, +9,7] | 1,19 |
| `ASIA` med `NOTE`, `ALL_THREE`, 120 min | 47,0 / 52,1 / 58,2 | 3,6 / 5,0 / 3,1 | +3,4 [+0,5, +6,5] | 1,18 |

**Ingen av dem er et funn.** Alle er under taket, og alle var under flaks i 2011–2021.

- `ASIA` med `NOTE` i London er best av alle. I 3 av 18 markeder valgt av en mynt er den beste minst like god.
- De fire radene med `ASIA_HARD` i New York er stort sett de samme signalene, så de teller som ett treff. De traff 53–60 % i de to siste epokene, men bare 44–46 % i 2011–2021. Med rolig natt som filter er det 48–49 % også etter 2022.

### Én rute er klart dårligere enn flaks

`RANGE_4H` uten filter i London, 60 minutter: 45 / 46 / 43 % riktig (`CLEARLY_WORSE`). Scoren er 2,38 og taket 2,32, altså så vidt over. Snittbevegelsen er +0,01 / −0,01 / −0,08 H1-ATR, så den er nær null før 2025 og liten etterpå. Å snu signalet
var ikke en del av planen og er ikke prøvd.

### Kan noe i feltene skille ekte ekspansjon fra støy?

**Nei, ikke det vi har.** De små trærne så 76 felt, utløserne (uten ordreboken) og filtrene. De skulle gi brudd som fortsetter, et høyere tall enn brudd som snur. Det klarte de i 49 og 52 % av parene på 60 minutter (2022–2024 og 2025–juni 2026) og
i 51 og 54 % på 120, der en mynt gir 50. Den sikreste femdelen er 1,2 poeng dårligere enn alle bruddene på 60 minutter [−4,6, +2,0] og 1,1 poeng bedre på 120 [−2,7, +4,7] (97,5 %). Svaret er nei på begge (`SORTS`).

De 20 beste rutene fra årene før ga ikke noe etterpå: −2,2 poeng i 2022–2024, +1,6 i 2025–juni 2026 og +0,2 når også 2022–2024 var med i utvalget. Alt er innenfor flaks.

### Kontroll etter kjøringen

- **Regnet på nytt fra råprisene** med egen kode for utløsere, filtre og måling: alle 922 rutene ble like, og dommene ble de samme.
- **Målingen finner retning når den er der.** Flyttes vinduet tilbake så det tar med selve bruddet, er 77–79 % riktig for `ANY` med `TREND`.
- **Treffene under 50 % er ikke en målefeil.** Bare 2 av 5 134 signaler i 2011–2021 endte på nøyaktig samme pris, og de teller halvt.
- **To små avvik, uten betydning for svarene.** `ANY_FILTER` gir retning når to filtre er enige mot det tredje. Det skjer på 2 stolper, og ingen av dem har et brudd. Blant de 20 beste fra 2011–2021 er det 2 ruter fra ordreboken, som ikke har de årene.

### Hva det betyr

- **Steg 1 og steg 2 sier det samme.** Vi vet når sjansen for en stor bevegelse er størst. Pris, trend, nivåer, volum, statsnoten og nyhetstidene ga ingen retning vi kunne måle, heller ikke når bevegelsen ser ut til å starte.
- Trenden i de store bevegelsene er etterpåklokskap. Den forsvinner når alle signalene telles.
- Dette gjelder 60 og 120 minutter, disse utløserne og disse filtrene. Det sier ikke noe om dager og uker, eller om opplysninger vi ikke har.
- Grenser og utløsere bør ikke justeres videre på de samme årene. Med 498 forsøk finnes det alltid noen som ser gode ut.
