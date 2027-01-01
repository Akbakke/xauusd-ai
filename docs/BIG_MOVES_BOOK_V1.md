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

## Resultatet, 1. januar 2027

Kjørt én gang fra `290bcbda4`. Mappen er `/home/andre2/GX1_RUNS/BIG_MOVES_BOOK_V1_20270101_001`. Fire tall med skråstrek er alltid mai–des. 2024 / jan.–juni 2025 / juli–des. 2025 / jan.–juni 2026. Alt ligger i to år med sterk oppgang i gull.

**Kort sagt:**

1. **Ikke ett tegn fra ordreboken er stabilt.** 0 av 648 felt, 0 av 352 tegn og 0 av 21 512 kombinasjoner er det. Små trær som får hele boken på én gang, finner en retning i de store bevegelsene, men ikke mer enn prisen alene gir.
   **Boken legger ikke til noe vi kan vise.**
2. **Point of control trekker ikke og vender ikke.** Store bevegelser starter omtrent like ofte der som ellers, og de går ikke oftere den ene veien.
3. **Gårsdagens topp brytes oftere enn den holder.** Kommer gull opp til den og det blir stort, går det videre opp i 63 % målt i futures og 68 % målt i spot. Ved gårsdagens bunn kommer det flere store bevegelser enn vanlig, men retningen er usikker.
4. **Kjøp og salg viser bevegelsen mens den skjer, ikke før.**

### Hvor mange store bevegelser er det?

|  | 60 min over 2 ATR | 120 min over 2 ATR | 120 min over 3 ATR |
|---|---|---|---|
| Andel av alle starter, % | 2,2 / 1,6 / 2,0 / 1,8 | 6,2 / 5,4 / 5,3 / 4,9 | 2,1 / 1,1 / 1,8 / 1,5 |
| Atskilte bevegelser | 199 / 129 / 127 / 116 | 264 / 212 / 180 / 161 | 87 / 53 / 66 / 61 |
| Gikk opp, % av de atskilte | 46 / 43 / 46 / 42 | 49 / 51 / 53 / 44 | 48 / 53 / 47 / 36 |
| Gikk opp, % av alle store starter | 41 / 46 / 41 / 37 | 45 / 51 / 49 / 40 | 37 / 52 / 50 / 32 |
| Midterste størrelse, dollar | 15 / 23 / 28 / 54 | 15 / 22 / 28 / 55 | 22 / 34 / 36 / 82 |

### Point of control, verdiområde, topp og bunn

120 minutter over 2 ATR, alle 112 ukene samlet, for delene har hver for seg for få. «Kommer dit» er høyst 0,25 H1-ATR unna nå, og mer for en time siden. **Til vanlig går 46 % av de store bevegelsene opp.** Tabellen er beskrivende og har ikke noe tak, så et par av så mange linjer vil skille seg ut ved ren flaks.

| Nivå | Nedenfra: bevegelser | Ganger det vanlige | **Gikk opp, %** | Ovenfra: bevegelser | Ganger det vanlige | **Gikk opp, %** |
|---|---|---|---|---|---|---|
| POC siste 4 timer | 224 | 0,9 [0,8, 1,1] | 42 [35, 50] | 234 | 1,1 [1,0, 1,2] | 45 [38, 53] |
| POC i dag | 206 | 1,1 [1,0, 1,2] | 46 [37, 54] | 208 | 1,2 [1,0, 1,4] | 45 [37, 53] |
| POC i går | 81 | 1,0 [0,8, 1,3] | 57 [44, 69] | 70 | 1,1 [0,8, 1,4] | 35 [22, 51] |
| POC fem dager | 45 | 1,0 [0,7, 1,5] | 47 [28, 67] | 36 | 0,8 [0,5, 1,1] | 37 [20, 58] |
| VAH i dag | 278 | 1,0 [0,9, 1,1] | 57 [50, 64] | 29 | 0,7 [0,4, 1,0] | 47 [24, 68] |
| VAL i dag | 50 | 1,2 [0,9, 1,6] | 27 [15, 42] | 255 | 1,1 [0,9, 1,2] | 44 [36, 52] |
| VAH i går | 83 | 1,1 [0,8, 1,3] | 64 [50, 77] | 53 | 1,3 [0,9, 1,7] | 50 [32, 68] |
| VAL i går | 44 | 0,7 [0,5, 1,0] | 41 [23, 58] | 91 | 1,2 [1,0, 1,5] | 41 [29, 54] |
| Topp siste 4 timer | 300 | 0,9 [0,8, 1,0] | 55 [48, 62] | – | – | – |
| Bunn siste 4 timer | – | – | – | 258 | 1,1 [1,0, 1,2] | 46 [38, 54] |
| Topp i dag | 197 | 0,8 [0,7, 0,9] | 54 [45, 63] | – | – | – |
| Bunn i dag | – | – | – | 164 | 1,0 [0,8, 1,1] | 47 [37, 57] |
| Topp i går | 78 | 1,2 [0,9, 1,5] | 63 [50, 75] | 34 | 1,1 [0,8, 1,5] | 35 [18, 56] |
| Bunn i går | – | – | – | 60 | 1,6 [1,2, 2,1] | 34 [19, 52] |

Det samme målt med nivåene i prisen:

| Nivå | Nedenfra: bevegelser | Ganger det vanlige | **Gikk opp, %** | Ovenfra: bevegelser | Ganger det vanlige | **Gikk opp, %** |
|---|---|---|---|---|---|---|
| `pdh`: gårsdagens topp | 76 | 1,2 [0,9, 1,5] | 68 [54, 81] | 37 | 1,1 [0,8, 1,5] | 39 [22, 60] |
| `pdl`: gårsdagens bunn | – | – | – | 56 | 1,6 [1,2, 2,1] | 32 [17, 49] |
| `donch_h4`, topp | 96 | 1,1 [0,8, 1,3] | 44 [32, 56] | – | – | – |
| `donch_h4`, bunn | – | – | – | 32 | 1,0 [0,6, 1,5] | 30 [13, 56] |
| H4-nivå over | 85 | 1,2 [1,0, 1,5] | 57 [44, 69] | – | – | – |
| H4-nivå under | – | – | – | 83 | 1,5 [1,2, 1,9] | 38 [24, 53] |
| Rund 50 | 108 | 0,8 [0,6, 1,0] | 51 [40, 62] | 115 | 1,2 [0,9, 1,4] | 32 [23, 43] |
| Rund 100 | 55 | 0,8 [0,5, 1,2] | 49 [34, 63] | 57 | 1,0 [0,7, 1,4] | 22 [11, 33] |

Prosentene teller store **starter**, der en lang bevegelse teller flere ganger. Kontrollen telte også hver atskilte bevegelse én gang. Da er gårsdagens topp nedenfra 66 %, men VAH i dag nedenfra bare 50 %, gårsdagens bunn ovenfra 42 % og rund 50 ovenfra 39 %. Av disse fire er det bare gårsdagens topp som fortsatt skiller seg klart ut.

### Hvordan så boken ut før prisen steg, og før den falt?

120 minutter over 2 ATR. De første fem linjene viser hvor ofte prisen sto **over** nivået.

|  | Før oppgang | Før fall | Før stille timer | Forskjell, poeng | I hver av de fire delene |
|---|---|---|---|---|---|
| Over POC i dag | 54 % | 45 % | 52 % | +8,8 [+3,2, +14,5] | +10 / 0 / +8 / +20 |
| Over POC i går | 57 % | 48 % | 53 % | +9,5 [+1,9, +16,9] | +12 / +16 / −3 / +9 |
| Over POC fem dager | 63 % | 53 % | 54 % | +10,3 [+2,4, +18,3] | +9 / +16 / +3 / +10 |
| Over VAL i går | 79 % | 66 % | 77 % | +12,3 [+5,6, +18,8] | +15 / +16 / +0 / +14 |
| Over VAH i går | 38 % | 30 % | 33 % | +8,0 [+1,0, +15,0] | +12 / +16 / −8 / +9 |
| Mest av dagens volum ligger under prisen | 56 % | 43 % | 56 % | +12,7 [+5,8, +19,8] | +12 / +10 / +6 / +25 |
| Overvekt av kjøpere siste time | 46 % | 49 % | 50 % | −3,1 [−9,1, +2,6] | −1 / −5 / −7 / +0 |
| Overvekt i ordrestrømmen siste time | 58 % | 51 % | 56 % | +6,5 [+1,4, +11,6] | +3 / +3 / −3 / +27 |
| Volumet siste time over det vanlige | 43 % | 54 % | 33 % | −11,1 [−18,1, −4,0] | −14 / −6 / −15 / −8 |
| Kjøpere møtt av selgere som ikke ga seg (`absorbed_1h`) | 45 % | 56 % | 47 % | −10,6 [−16,4, −4,6] | −7 / −9 / −10 / −20 |

**Mens det skjer** ser det helt annerledes ut:

|  | Under oppgang | Under fall | Under stille timer | Forskjell, poeng | I hver av de fire delene |
|---|---|---|---|---|---|
| Overvekt av kjøpere | 64 % | 27 % | 48 % | +36,8 [+28,1, +45,3] | +21 / +52 / +42 / +41 |
| Overvekt i ordrestrømmen | 93 % | 16 % | 56 % | +76,4 [+70,9, +81,5] | +87 / +53 / +82 / +78 |

`Forskjell` er hvor godt verdien skiller oppgang fra fall (AUC minus 50), ikke bare forskjellen mellom de to andelene. Det som skiller før start, er hvor prisen står mot nivåene fra i går og i dag. Det er trenden fra prisstudien en gang til.
Volumet er oftere over det vanlige før et fall enn før en oppgang. Om kjøpere eller selgere har hatt overvekt siste time, skiller ikke.

### Tegnene fra boken, og prisen på de samme ukene

| Tegn | Riktig i de store, % | Poeng over flaks, samlet | Atskilte bevegelser | Stabil | **På alle starter, %** |
|---|---|---|---|---|---|
| `LOSERS_4H`, 120 min: de som er på feil side siste 4 timer, må ut | 59,5 / 63,3 / 61,4 / 61,6 | +11,9 [+5,3, +17,9] | 97 / 79 / 67 / 74 | Nei | 50,1 / 48,5 / 51,0 / 49,4 |
| `LOSERS_YESTERDAY`, 120 min | 58,3 / 71,7 / 58,2 / 62,6 | +12,8 [+4,1, +20,0] | 48 / 36 / 41 / 47 | Nei | 50,2 / 53,1 / 51,3 / 50,4 |
| `ROOM_FIVE_DAYS`, 60 min: lite volum på den siden | 62,9 / 52,3 / 60,8 / 54,1 | +9,7 [+0,5, +17,9] | 58 / 37 / 42 / 35 | Nei | 52,1 / 51,1 / 54,0 / 50,3 |
| `SIDE_OF_POC_DAY`, 120 min: over eller under POC i dag | 56,5 / 49,4 / 55,9 / 65,0 | +6,4 [+2,5, +9,8] | 238 / 183 / 149 / 133 | Nei | 49,0 / 50,2 / 50,4 / 48,7 |
| `SIDE_OF_POC_YESTERDAY`, 120 min | 55,5 / 59,3 / 48,3 / 58,0 | +5,0 [+1,3, +8,6] | 253 / 208 / 171 / 160 | Nei | 50,1 / 50,6 / 51,0 / 49,9 |
| `OUT_OF_VALUE_DAY`, 120 min: ute av verdiområdet, fortsetter | 57,2 / 51,5 / 55,9 / 66,6 | +7,0 [+0,6, +12,7] | 154 / 105 / 99 / 74 | Nei | 48,9 / 51,2 / 51,6 / 48,6 |
| `BACK_IN_VALUE_YESTERDAY`, 60 min: tilbake i verdiområdet, snur | 40,0 / 30,8 / 47,8 / 45,9 | −7,3 [−16,9, +2,3] | 32 / 22 / 36 / 23 | Nei | 50,7 / 49,4 / 48,6 / 53,7 |
| `COMES_TO_POC_DAY`, 120 min: prisen snur ved POC | 46,8 / 54,1 / 45,1 / 56,3 | +0,1 [−5,2, +5,1] | 102 / 97 / 82 / 68 | Nei | 50,5 / 50,3 / 45,0 / 45,8 |
| `DELTA_1H`, 120 min: kjøpere i overvekt | 49,9 / 47,6 / 46,4 / 50,2 | −1,6 [−4,4, +1,1] | 259 / 204 / 178 / 155 | Nei | 49,1 / 50,0 / 49,0 / 49,7 |
| `FLOW_1H`, 120 min: ordrestrømmen | 51,4 / 51,6 / 48,5 / 62,3 | +3,2 [+0,7, +5,4] | 259 / 204 / 178 / 155 | Nei | 49,9 / 51,2 / 49,9 / 50,9 |
| `WAITING_1H`, 120 min: flest som venter på å kjøpe | 54,2 / 50,5 / 52,8 / 52,9 | +2,8 [−0,1, +5,8] | 259 / 204 / 178 / 155 | Nei | 50,5 / 49,4 / 49,2 / 50,4 |
| `ABSORBED_1H_STRONG`, 120 min | 53,7 / 48,1 / 65,4 / 62,6 | +6,5 [+0,4, +12,0] | 134 / 98 / 82 / 79 | Nei | 50,9 / 49,4 / 50,8 / 47,8 |

Ingen av dem er stabile. `LOSERS_4H` kommer nærmest. Den sier i praksis at gull oftest går **mot** overvekten siste fire timer når det blir stort: etter fire timer med flest selgere går det oftere opp.

| På de samme 112 ukene | Boken | Prisen |
|---|---|---|
| Stabile felt | 0 | 0 |
| Stabile tegn | 0 | 0 |
| Stabile kombinasjoner | 0 | 3 |
| Beste score / tak, kombinasjoner | 2,02 / 2,09 | 2,56 / 2,00 |
| De 20 beste fra tre deler, prøvd på den fjerde, poeng (flaks) | +2,3 ([−4,8, +5,8]) | +8,1 ([−5,3, +5,9]) |
| Små trær, 60 min, lært bare på tidligere: poeng over flaks | +9,8 [+4,8, +14,7] | +7,0 [+1,2, +12,5] |
| Små trær, 120 min, lært bare på tidligere: poeng over flaks | +5,5 [+1,1, +9,7] | +6,6 [+2,6, +10,6] |

**Boken lagt til prisen** ga +2,9 poeng på 60 minutter [−0,7, +6,1] og −0,6 poeng på 120 minutter [−3,7, +2,7]. Null er med i begge, så boken legger ikke til noe vi kan vise. De stabile fra prisen er `GOLD_4H WITH GOLD_DAY & LEVELS_2_OR_MORE` (120 min: 71 / 72 / 69 / 75 %), `GOLD_DAY & V12_276_LOW` (120 min: 66 / 75 / 67 / 65 %), `GOLD_4H AGAINST CHANNEL_H1 & LEVELS_2_OR_MORE` (120 min: 72 / 68 / 76 / 79 %).

**Hva dette ikke viser:** 112 uker er lite. Et svakere tegn enn det som står i tabellen øverst i planen, kan finnes uten at vi ser det.

### Kontrollert etterpå

- **Regnet på nytt:** En uavhengig agent bygde ATR, de fire profilene, kjøp og salg, tellingen og takene med egen kode fra rådata. Alle tallene som er prøvd, ble like, de fleste på andre desimal. Med egne tak er det fortsatt 0 stabile fra
  boken og de samme 3 fra prisen.
- **Det var nær:** Flaks alene slår det beste tegnet i 2,8 % av kjøringene og den beste kombinasjonen i 3,5 %. Grensen er 1,7 %. På alle starter er den beste kombinasjonen riktig i 49 / 51 / 53 / 49 %.
- **Avvik fra planen:** Planen sier at `COMES_TO` skal tie til timen den ser på, er helt etter pausen. Koden gjorde ikke det. Det gjelder 1–7 % av startene der disse tegnene taler. Kontrollen regnet det også slik planen sier. Ingenting blir
  stabilt da heller, og de fire tegnene som er sammenlignet, flytter seg høyst 1,8 prosentpoeng. Koden står slik den ble kjørt. Nivåtabellene sammenligner på samme måte over pausen, og der flytter tallene seg høyst to prosentpoeng.
- **Ett avvik til:** Planen sier at boken må gi «mer riktig» enn prisen alene. Koden sammenligner poeng over flaks. Svaret er nei på begge måter.
- **Ikke kontrollert:** trærne er ikke trent på nytt, og bare noen av linjene i nivåtabellen er regnet på nytt.
