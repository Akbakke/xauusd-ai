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
