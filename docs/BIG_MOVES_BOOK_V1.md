# Store bevegelser sett fra ordreboken: point of control, verdiområde, kjøpere og selgere. BIG_MOVES_BOOK_V1

Bestilt 1. januar 2027, mens [BIG_MOVES_V1](BIG_MOVES_V1.md) ble laget: «i tillegg setter du inn en ny analyse som bygges på AKKURAT DET SAMME, bare på order booken. Point of
control, high og low her. Så sammenligner vi hvordan prisen stiger og synker basert på order booken.»

**Planen låses og legges på GitHub før noe retningstall er lest.** Resultatet føres inn nederst, og planen endres ikke etterpå. Ingen handler, stopp, mål, spread eller kostnad.
Ingen priser fra 1. juli 2026 eller senere leses.

## Hva «ordreboken» er her

Prosjektet har kjøpte data for gullfutures på COMEX (Databento MBP-1) fra 1. mai 2024 til 30. juni 2026. De viser **hver handel** med pris, størrelse og om kjøper eller selger tok
initiativet, og **beste kjøp og beste salg** med antall kontrakter. Ordrer lenger ned i boken, skjulte ordrer og hvem som handler, finnes ikke. Ingenting nytt er kjøpt. Dataene er alt
gjort om til minutter og kontrollert, og filene leses bare hvis sjekksummen stemmer.

| Ord | Betyr |
|---|---|
| **Volumprofil** | Hvor mange kontrakter som er handlet på hver pris |
| **Point of control (POC)** | Midten av raden med mest volum. En rad er en tidel av snittet av H1-ATR de siste 20 handelsdagene, så den er like bred i forhold til bevegelsene i alle perioder |
| **Verdiområdet** | Radene rundt POC som til sammen har 70 % av volumet. Toppen heter **VAH** og bunnen **VAL** |
| **Topp / bunn** | Høyeste og laveste pris i profilen |

Det lages fire profiler: **siste 4 timer**, **i dag så langt** (fra 18:00 i New York, kjent etter en time), **i går**, og **de fem hele handelsdagene før i dag**. Alle avstander er i H1-ATR.
Når futures går over til en ny og dyrere kontrakt, tas spranget ut med avstanden til spot slik den var kjent i den første stolpen.

Detaljer som avgjør tallene:

- Bredden på en rad settes når dagen begynner. Radene glir fritt, og verdiområdet vokser med en hel rad om gangen til den siden som har mest volum. Er to rader like store, vinner den nærmest snittprisen.
- **Fire timer** er 48 stolper. Vinduene teller stolper og går derfor over pausen og helgen. `ABSORBED`, `COMES_TO` og «pris og overvekt» ser på hvordan gull gikk, og tier til vinduet er helt etter pausen, for
  fire timer til omtrent 22:00 i New York.
- **Siste dag i hver gamle kontrakt** er tynn, fordi handelen alt har flyttet seg. Det er 11 dager og 2 % av startene. Der er kjøp, salg og venting over 15 minutter, 1 time og 4 timer tomme. Profilene er med, og det er også feltene som ser over et helt døgn.
- 849 av minuttene med handel mangler fordelingen på pris, de fleste sju søndagskvelder i mai og juni 2024, 17. september 2025 og 30. juni 2026. De teller i kjøp og salg, men ikke i profilene.
- «De siste 20 dagene» er bare 7–19 dager de første to og en halv ukene.

## Hva som er likt, og hva som må være annerledes

Likt: alle M5-stolper er en start, bevegelsen er 60 eller 120 minutter i gull spot, stor er over 2 og ekstrem over 3 H1-ATR, løftet regnes på de samme fire måtene, treffprosent og poeng
regnes likt, det motsatte av hvert tegn prøves, uken er én observasjon, og taket lages på samme måte. Det er den samme koden.

| | Prisstudien | Her | Hvorfor |
|---|---|---|---|
| Perioder | Fire epoker, 2011–2026 | **Mai–des. 2024, jan.–juni 2025, juli–des. 2025, jan.–juni 2026** (33, 26, 27 og 26 uker) | Ordreboken finnes ikke før mai 2024. 2011–2023 kan derfor ikke måles. Den første delen ligger i epoken 2022–2024, de tre andre i 2025–2026 |
| Krav til antall | 25 atskilte bevegelser i 20 uker i hver epoke | 25 i **15 uker** i hver del | Delene er på 26 uker, ikke 79 eller mer |
| Prisfeltene | | Måles på nytt på **nøyaktig de samme ukene** | Ellers ville en forskjell mellom pris og bok like gjerne være en forskjell mellom år |

Den første uken er den fra 13. mai 2024, for fem hele dager må være kjent først.

**Hva dette kan vise:** 112 uker er lite. Så mange poeng over flaks må et tegn ha i hver av de fire delene for å bli `STABLE` i 50 / 80 av 100 tilfeller, regnet på et marked valgt av en mynt:

| | Tegnet er alltid på | På i én av fem |
|---|---|---|
| 120 minutter, over 2 ATR | 7 / 9 | 16 / 19 |
| 60 minutter, over 2 ATR | 10 / 13 | 20 / 25 |
| 120 minutter, over 3 ATR | 13 / 16 | |

Ekstreme bevegelser på 60 minutter er det for få av til å prøve noe tegn. På 60 minutter over 2 ATR mangler 23 av 84 tegn nok bevegelser, og på 120 minutter 10, nesten alle ved nivåene fra i går og de fem dagene. Svakere ting enn dette kan finnes uten å bli funnet. Derfor vises også de sterkeste tegnene som ikke holdt, med intervall. Og selv et
stabilt tegn her er bare prøvd i to år med sterk oppgang i gull.

## Steg 2: Når kommer de?

De samme tidene som i prisstudien, med disse tilstandene:

| Gruppe | Tilstander |
|---|---|
| Hvor prisen står | Innenfor eller utenfor verdiområdet, ved POC, ved VAH eller VAL, og ved topp eller bunn (høyst 0,25 H1-ATR unna), for hver av de fire profilene. Ingen, eller minst to ulike priser av POC, VAH og VAL like ved |
| Formen | Laveste og høyeste femdel av bredden på verdiområdet, for hver profil. De fire POC-ene tett samlet eller langt fra hverandre |
| Aktivitet | Laveste og høyeste femdel av volum (15 minutter og 1 time), kontrakter per handel, spread i futures, og hvor mange kontrakter som står på beste kjøp og salg, alt mot de siste 20 dagene |
| Kjøpere og selgere | Lite eller mye overvekt siste time. Pris og overvekt går samme vei eller hver sin vei |
| Fra prisstudien | Smale Bollinger-bånd, EMA-klynge, lav og høy `atr_z`, og ukedagene |

**`LEVELS`** viser for hvert nivå i hver profil hvor ofte en stor bevegelse følger når prisen kommer dit nedenfra og ovenfra, og hvor mange av dem som gikk opp. «Kommer dit» er høyst 0,25 H1-ATR unna nå,
og mer enn det for en time siden. Nivåene i prisen (topp og bunn hver for seg for gårsdagen, 20 H4- og D1-stolper og H1- og H4-nivåer, og runde tall) står i samme tabell, målt likt. Hver del alene har ofte for få, så linjen `ALL` viser alle 112 ukene samlet. Tabellen er beskrivende: bare tegnene i steg 3 har et tak.

## Steg 3: Hvilken vei?

Hvert tegn er skrevet slik det vanligvis leses. +1 er opp og −1 er ned. Det motsatte prøves også.

| Tegn | Leses slik |
|---|---|
| `DELTA` | Kjøpt minus solgt siste 15 minutter, time og 4 timer. Flest kjøpere er opp |
| `FLOW` | Endringen i støtten på beste kjøp mot beste salg (OFI) |
| `WAITING`, `MICRO`, `REFILL` | Flest kontrakter som venter på kjøpssiden, prisen vektet med dem, og hvilken side som fylles på |
| `LARGE_TRADES` | De største enkelthandlene: kjøp mot salg |
| `ABSORBED` | Kjøperne tok initiativet, men prisen gikk ikke opp deretter: en stor selger tar imot, og det leses som **ned** |
| `SIDE_OF_POC`, `OUT_OF_VALUE`, `BEYOND` | Prisen er over eller under POC (minst 0,25 H1-ATR), utenfor verdiområdet, eller forbi topp og bunn (minst 0,1) |
| `BACK_IN_VALUE` | Var minst 0,1 utenfor verdiområdet siste halvtime, målt på høyeste og laveste handel, og er inne igjen: går mot den andre siden |
| `THROUGH_POC` | Har krysset POC siste halvtime, fra minst 0,1 på den ene siden til minst 0,1 på den andre: fortsetter |
| `COMES_TO_POC`, `COMES_TO_VALUE_EDGE`, `AT_TOP` | Har kommet til nivået den siste timen, eller står ved topp eller bunn: **går gjennom**. Det motsatte er at prisen **snur**, og mange leser dem slik. Svaret sier derfor «går gjennom» eller «snur». Til kanten av verdiområdet telles bare når prisen kommer innenfra |
| `POC_HIGH_IN` | POC ligger i øvre tredel av profilen |
| `ROOM` | Mindre volum over prisen enn under, innen 1 H1-ATR: letteste vei er opp. For gårsdagen er det nesten det samme som `BEYOND_YESTERDAY` |
| `LOSERS` | Selgere under prisen og kjøpere over den sitter med tap. Flest tapende selgere er opp. Det regnes av det samme nettotallet som `NET` og peker alltid motsatt av det for samme profil, så de to er **ett** funn |
| `NET` | Dagens, gårsdagens og ukens overvekt av kjøpere |
| `POC_…_MOVED`, `POC_…_FROM_…` | POC har flyttet seg minst 0,25 siste time, og dagens POC mot gårsdagens |
| `SAME_SIDE_OF_ALL_POCS` | Prisen er på samme side av alle fire |
| Fra prisstudien | `GOLD_15M`, `GOLD_1H`, `NOTE_15M`, `NOTE_1H`, for å prøve boken sammen med pris og statsnote |

De sterke utgavene (`_STRONG`), `ROOM`, `LOSERS` og `NET` slår bare til i den sterkeste femdelen. Grensen er den samme i alle deler og settes av feltene, aldri av det som kom etterpå. `DELTA`, `FLOW` og
`WAITING` finnes også uten grense. `FLOW` og `REFILL` er delt på alle endringer i beste kjøp og salg, og `LARGE_TRADES` er den største handelen på hver side i hvert minutt, lagt sammen.

**De fleste tegnene om hvor prisen står, følger trenden i gull selv:** en pris over verdiområdet for fire timer har oftest steget i fire timer. Derfor står prisfeltene målt på de samme ukene ved siden av. Et tegn
fra boken er bare nytt når det er bedre enn det prisen alene forteller.

- **Alle feltene** måles hver for seg, slik som i prisstudien: 50 fra profilene, 48 som fantes fra før og 10 om dybde, store handler og handel som ikke flytter prisen.
- **Kombinasjoner** lages på samme måte: ett tegn × tid × tilstand, og to tegn × enten tid eller én av fire tilstander.
- **Pris mot bok:** små trær får prisfeltene, bokfeltene og begge deler på de samme startene. Boken gir noe ekstra (`THE_BOOK_ADDS`) bare når «begge» har flere riktige enn prisen alene i **alle fire deler**, og
  intervallet på 97,5 % for forskjellen, start for start med bare tidligere deler som lærere, er over 0.
- **Opp mot ned:** `RISES_AND_FALLS` viser boken før store oppganger, før store fall og før stille timer: avstanden til POC, VAH, VAL, topp og bunn i alle fire profiler, kjøp og salg, dybde og volum. Forskjellen
  mellom opp og ned har et intervall der uken er én observasjon. Tabellen viser også hvem som tok initiativet mens bevegelsen gikk. Det er ikke et varsel. Den er beskrivende og har ikke noe tak.

Når et tegn er stabilt, og hva svaret betyr, står i [BIG_MOVES_V1](BIG_MOVES_V1.md). Kravene er de samme. Det er egne tak for pris og bok, regnet uten å lese retningen:

| | Forsøk, pris / bok | Tak, pris / bok |
|---|---|---|
| Felt | 456 / 648 | 1,50 / 1,57 |
| Tegn | 212 / 352 | 1,34 / 1,44 |
| Kombinasjoner | 8 594 / 21 512 | 2,00 / 2,09 |

## Kontroller før kjøringen

Gjort på antall, felt og på markeder valgt av en mynt. Ingen retning i de virkelige prisene er lest.

| Spørsmål | Svar |
|---|---|
| Ser noe fremover? | Nei. Dataene er kuttet 26 steder, også rundt kontraktsbytter, og 345 felt, tegn og tilstander er sammenlignet. 0 er ulike. Feil som ble lagt inn med vilje, ble funnet |
| Ligger handlene i riktig M5-stolpe? | Ja, på minuttet. Størrelsen på bevegelsen i gull og i futures i samme stolpe følger hverandre med 0,99. De 11 kontraktsbyttene er jevne |
| Gjør koden det planen sier? | Skrevet på nytt av en annen ut fra planen. 36 profilfelt og 24 768 tegnverdier på 774 stolper er like. Det som var uklart, er rettet eller skrevet inn over |
| Finner den noe når det ikke er noe der? | I 7 av 100 markeder valgt av en mynt for boken, og i 4 av 100 for prisen på de samme ukene. Det skal være rundt 5. Det ble målt før de tynne siste dagene ble rettet, og rettelsen flyttet takene med under 0,02 |
| Fanger testene feil? | Ja. 293 feil er lagt inn én om gangen. 127 av de første 227 slapp gjennom de første testene, og derfor er det kommet 27 til. Nå slipper én gjennom, og den endrer ingenting. Kontrollen fant også to ekte feil i koden for boken: den tynne siste dagen ble ikke funnet i 9 av 11 bytter, og sammenligningen med prisen ville stoppet. Begge er rettet |

## Slik kjøres den

```
bash scripts/gx1_capped_run.sh --class producer --mem 16G -- .venv/bin/python -m gx1.studies.big_moves_book_v1 --rehearse
bash scripts/gx1_capped_run.sh --class producer --mem 16G -- .venv/bin/python -m gx1.studies.big_moves_book_v1 --coins 12
bash scripts/gx1_capped_run.sh --class producer --mem 16G -- .venv/bin/python -m gx1.studies.big_moves_book_v1 --out NY_MAPPE
```

Med `--coins` velger en mynt om hver gullstolpe og handlene i den gikk opp eller ned. Målingen med `--out` kjøres én gang. Koden er `gx1/studies/big_moves_book_v1.py` og
`gx1/studies/big_moves_book_state_v1.py`, med tester i `tests/test_big_moves_book_v1.py` og `tests/test_big_moves_book_by_hand_v1.py`.
