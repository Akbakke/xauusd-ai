# GX1 – gjeldende overlevering

Kun `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
[STATUS.md](STATUS.md) eier status og låste regler. Navn i `kodeskrift` nedenfor er nøkler i den arkiverte NEXT_RUN_POLICY.json.
E=/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001.

## Status 2. januar 2027

**Trinn 2: det er ikke vist at det vi ser idet gull bryter ut i en urolig time, skiller rene utbrudd fra whipsaw.** Kjørt én gang, uten handel, stopp, mål, spread eller kostnad. Planen ble låst i `351c32fdd` før noe utfall fra 2015 og senere var lest. Alt står i
[docs/HOUR_BREAK_V1.md](docs/HOUR_BREAK_V1.md), og tabellene i [docs/HOUR_BREAK_V1_TABLES.md](docs/HOUR_BREAK_V1_TABLES.md). Kjøringen er `gx1/studies/hour_break_v1.py`, og utbrudd, svar og felter er i `gx1/studies/hour_break_state_v1.py`.

- **Spørsmålet:** I timene der `PLAIN` ga høyest sjanse (topp 15 %, grensen fra året før) venter vi til en M5-stolpe slutter 0,4 ganger målestokken fra timens åpning. Går gull så 1,2 videre før 0,5 tilbake, innen 60 minutter?
- **Alltid følge:** 21,8 / 23,5 / 22,0 % (2011–2021 / 2022–2024 / 2025–juni 2026), 15–17 utbrudd i uken. Flaks gir 21,7 / 22,8 / 21,2 %.
- **Hovedmodellen** velger 5–6 i uken og treffer 25,9 / 27,7 / 29,0 %. Flaks for de samme er 25,2 / 26,8 / 26,3 %. Nr. 1 (løft) ble ja, nr. 2–7 ble nei. I myntmarkedet ble nr. 1 også ja, så **et løft over «alltid følge» er ikke et tegn på noe**. Vis alltid flaks ved siden av.
- **Ordreboken** (1 671 utbrudd fra mai 2024) hjalp ikke, verken som trær, MiniRocket på 15 minutter eller enkle filtre. Alle tolv filtre fikk nei.
- **Gjort:** Et eget program, skrevet fra planen av en som ikke har sett koden, fant de samme utbruddene, utfallene og svarene fra råfilene. Tre felter og måten åtteukersblokkene legges på, ble gjort like underveis og er ikke bekreftet uavhengig. De fleste modellene er ikke lært på nytt i kontrollen.
- Skal ikke gjøres: kjøre planen på nytt, eller endre grenser, vinduer, felter og filtre på de samme årene.

**Prøven på gullpriser fra 2027 er låst og venter.** Planen er [docs/PHASE_1D_2027_V1.md](docs/PHASE_1D_2027_V1.md). Ingen pris fra 2027 er hentet eller lest.

- **Modellene** ligger i `/home/andre2/GX1_RUNS/PHASE_1D_2027_V1_MODELS`, med en kopi i `C:\Users\Andre\GX1_2027_MODELLER`. Sjekksummen til `LOCK.json` står i `gx1/data/checked.py`. Mappen, kopien og begge mappene `PHASE_1D_2027_V1_DEV_20270102_004` slettes aldri før prøven er gjort.
- **Koden er låst sammen med modellene.** Kjøringen (`gx1/studies/phase_1d_2027_v1.py`) nekter å svare hvis noen del av `gx1` som den bruker, er endret. Du kan endre koden fritt: I 2028 hentes den låste commiten fram i en egen arbeidskopi, som planen sier.
- **Hvelvet** er `gx1/data/vault.py`. Det åpner ikke før 9. september 2028. Å hente prisene krever et eget ja fra brukeren.
- **Desember 2027:** Datoene for slipp i 2028 føres inn. Det trengs ingen priser til det.

**Fase 1D med rolig målestokk er bestått, men det sier mest at uro varer.** Kjørt én gang, uten retning, handel, stopp, mål, spread eller kostnad. Planen ble låst i `bcecc724e` før noen ny modell var lært på årene fra 2015. Alt står i
[docs/PHASE_1D_V2.md](docs/PHASE_1D_V2.md), og tabellene i [docs/PHASE_1D_V2_TABLES.md](docs/PHASE_1D_V2_TABLES.md). Kjøringen er `gx1/studies/phase_1d_v2.py`, modellene er i `gx1/models/steady_expansion.py`, og nettet i `gx1/audit/expansion_tcn_v1.py` (kjøres med `gx1.audit.long_history_networks_v1 --kind steady`).

- **Målet:** Som i PHASE_1D_V1, men målt mot snittet av H1-ATR de siste 20 dagene. 8,7 / 8,3 / 8,9 % av timene er rene (2011–2021 / 2022–2024 / 2025–juni 2026).
- **Svaret:** Nr. 1, 2 og 3 ble ja. AUC er 0,796 / 0,830 / 0,802 mot 0,727 / 0,771 / 0,671 for klokke og kalender. I topp 10 % ble 31,0 / 33,7 / 32,0 % rene, mot 26,2 / 30,8 / 23,1 %, og gull svingte 0,25 / 0,15 / 0,52 ganger målestokken mer. I prosent av prisen er det også mer, men så vidt i 2022–2024.
- **Ikke et bevis:** Årene er de samme som i PHASE_1D_V1, og et ja var ventet. Modellen sier ikke hvilken vei gull går, og ingen modell er godkjent for handel. Nr. 5, 7 og 10 ble også ja, og nr. 8 er ikke vist.
- **Ikke vist:** at topp 10 % er renere enn et myntkast (nr. 4), og at egne sjanser for slipp hjelper (nr. 6). Modellen er ikke et filter mot whipsaw.
- **En enkel formel med fem tall (`RULE`) er nesten like god i timene med høyest sjanse.** Hovedmodellen (`MODEL`: trærne og nettet sammen, med egne sjanser for slipp) er sikkert bedre på AUC og Brier (nr. 9: ja). I topp 10 % er det +1,2 poeng i 2022–2024 og ikke vist i 2025–juni 2026.
- **Videre blir `PLAIN`:** trærne og nettet uten egne sjanser for slipp, med `RULE` ved siden av. Det er valgt etter at svarene var kjent. «Bestått» gjelder `MODEL`, og det er ikke vist at `PLAIN` er bedre. Kjent svakhet: Ved Fed-vedtaket lover `PLAIN` omtrent halvparten av det som har kommet.
- **Gjort:** 105 035 tall er regnet på nytt fra råfilene uten avvik. Tre kontrollører prøvde å velte svaret: lekkasje, hvor løftet kommer fra, og hvorfor slippdelen ikke hjalp. Nr. 1, 2 og 3 står. Forspranget i 2025–juni 2026 hviler mye på få uker. Med en strengere regnemåte, der 13 uker tas ut om gangen, er nr. 3 ikke lenger sikkert der (bare sju slike blokker). Nettet er ikke lært på nytt i kontrollen.
- **Teknisk:** Det første nettet ble nektet start én gang fordi vakten ikke fikk svar fra telemetribroen. Ingenting var lært. Steget ble startet på nytt uten endringer.
- Skal ikke gjøres: kjøre planen på nytt, eller endre mål, felter, flytting og innstillinger på de samme årene. Bare priser fra 1. januar 2027 kan vise om det holder, og de finnes knapt ennå. Brukeren bestemmer om `PLAIN` og `RULE` skal låses i en ny plan for dem.

**Fase 1D: en modell varsler store og rene timer litt bedre enn klokken og kalenderen.** Kjørt én gang, uten retning, handel, stopp, mål, spread eller kostnad. Planen ble låst i `007a80119` før noen modell var lært på årene fra 2015. Alt står i
[docs/PHASE_1D_V1.md](docs/PHASE_1D_V1.md), og tabellene i [docs/PHASE_1D_V1_TABLES.md](docs/PHASE_1D_V1_TABLES.md). Kjøringen er `gx1/studies/phase_1d_v1.py`, og svarene regnes i `gx1/studies/expansion_score_v1.py`. Målet er i `gx1/labels/clean_expansion.py`, feltene i
`gx1/features/unrest_v1.py`, modellene i `gx1/models/clean_expansion.py` og `gx1/models/regime_hmm.py`, og nettet i `gx1/audit/expansion_tcn_v1.py`.

- **Målet:** Gull går minst 1,5 H1-ATR én vei og under 0,5 den andre veien de neste 60 minuttene. Det skjer i 8,7 / 8,3 / 7,8 % av timene (2011–2021 / 2022–2024 / 2025–juni 2026).
- **Svaret:** Nr. 1 ble ja, og bare det avgjør om Fase 1D er bestått. AUC er 0,773 / 0,803 / 0,757 mot 0,751 / 0,783 / 0,711 for klokke og kalender, og Brier er 2,0 / 1,5 / 2,8 % bedre. I topp 10 % ble 29,4 / 32,8 / 26,1 % rene, mot 27,7 / 31,6 / 24,2 %. Prosentene kan tas på ordet for alle timer samlet, men ved slipp var de for lave, mest ved Fed og jobbtall. Det siste er regnet etterpå, og slippene får ingen dom.
- **Ikke vist:** at timene i topp 10 % er renere enn et myntkast med like store stolper, og at gull går lenger i dem enn i timene klokken velger (målt mot snittet av H1-ATR de siste 20 dagene). Modellen er ikke et filter mot whipsaw: Høy sjanse betyr oftere stor, men også oftere begge veier.
- **Delene:** Uro i gull og VIX gir nesten hele løftet. HMM og andre markeder blir ikke med videre. Nettet blir med, men gir lite. Snittet av trærne uten HMM og andre markeder (`VOL`) og nettet er ikke målt.
- **Gjort:** 98 499 tall er regnet på nytt fra råfilene uten avvik. Fire kontrollører prøvde å velte svaret: lekkasje, hvor løftet kommer fra, hvor jevnt det er, og om teksten holder. Nr. 1 står.
- **Teknisk:** Etter omstarten 1. januar måtte videresendingen til telemetribroen (172.30.224.1:38128 til 127.0.0.1:38127) legges inn på nytt, som 27. desember. Steget for det tredje nettet stoppet én gang fordi broen ikke svarte i tide, og ble kjørt på nytt uten endringer. Den stoppede mappen er
  `PHASE_1D_V1_20270101_001_STOPPED_004545`.
- Skal ikke gjøres: kjøre planen på nytt, eller endre mål, felter og innstillinger på de samme årene. Nye priser betyr priser fra 1. januar 2027, og de krever brukerens vedtak.

## Status 1. januar 2027

**Fase 1C: vi vet når gull beveger seg mest, men ingenting viser sikkert hvilken vei.** Kjørt én gang, uten handel, stopp, mål, spread eller kostnad. Planen ble låst i `758cf25b4` før noe svar var lest. Alt står i
[docs/PHASE_1C_V1.md](docs/PHASE_1C_V1.md), og tabellene i [docs/PHASE_1C_V1_TABLES.md](docs/PHASE_1C_V1_TABLES.md). Koden er `clock_check_v1.py`, `range_anatomy_v1.py`, `break_race_v1.py`, `multi_day_v1.py` og `phase_1c_v1.py` i `gx1/studies/`.

- **Klokkene stemmer:** Slippene treffer på minuttet sommer og vinter, og gull og statsnoten går mest likt i samme femminutter. En feil i noten på ett eller to minutter ville ikke blitt sett.
- **Slipp, median utslag på 60 minutter i H1-ATR** (1,0 er omtrent en vanlig time; 2011–2021 / 2022–2024 / 2025–juni 2026): KPI 2,0 / 5,5 / 2,0, jobbtall 4,6 / 4,7 / 2,7, Fed 4,5 / 4,5 / 2,7. Samme klokkeslett uten slipp: 1,5 / 1,6 / 1,3 kl. 08:30 og
  0,7 / 0,6 / 0,6 kl. 14:00. For PPI og detaljsalg er det ikke vist større utslag på 60 minutter etter 2024. Fed er to hendelser: vedtaket 14:00 og pressekonferansen 14:30.
- **Åpninger uten slipp:** Aksjeåpningen 09:30 er størst på 60 minutter, 1,7 / 1,9 / 1,7. Kontroll-timene er 0,7 / 0,7 / 0,8.
- **Formen er ikke vist å være noe annet enn et myntkast:** hvor ofte prisen går begge veier, hvor mye som holder seg, og hvor ofte den kommer tilbake. Ingen av 30 spørsmål er sikre i begge de nye epokene. Med 12–18 slipp ville bare store forskjeller blitt sett.
- **Brudd:** I New York er både rene løp og falske brudd vanligere enn i rolige timer. I London er det ikke sikkert i siste epoke. Ingen av 32 spørsmål om nivået er sikre i begge de nye epokene. Nærmest er brudd av de siste 12 timene i London, der rene løp er
  vanligere enn det samme løpet den andre veien, men snittet ender på null.
- **1, 3 og 5 dager:** 0 av 99 ruter er stabile. Den beste har score 1,74, og taket er 2,26. Prøven er grov: et ekte tegn måtte hatt rundt 6–8,5 poeng for å bli funnet halvparten av gangene.
- **Gjort:** Hovedtallene er regnet på nytt fra råfilene av tre andre, med egen kode. Årstider og enkeltår i klokkesjekken er ikke regnet på nytt.
- Skal ikke gjøres: kjøre planen på nytt, eller endre nivåer, grenser, vinduer og tegn på de samme årene. Modelltrening er ikke startet.

**Steg 2: en utløser som er enig med trenden, sier ikke hvilken vei gull går.** Kjørt én gang, uten handel, stopp, mål, spread eller kostnad. Planen ble låst i `42a9d261d` før noe retningstall var lest. Alt står i
[docs/EXPANSION_V1.md](docs/EXPANSION_V1.md), og alle 922 kombinasjonene i [docs/EXPANSION_V1_TABLES.md](docs/EXPANSION_V1_TABLES.md). Koden er `gx1/studies/expansion_state_v1.py` og `gx1/studies/expansion_v1.py`.

- **Svaret:** `ANY` med `TREND` er riktig i 47,1 / 47,4 / 49,6 % på 60 minutter og 47,3 / 48,6 / 52,2 % på 120 (2011–2021 / 2022–2024 / 2025–juni 2026). Trenden alene på de samme halvtimene er litt bedre. Alle fire hovedspørsmålene er nei, 0 av 498 ruter
  er `STABLE`, og 1 er klart dårligere enn flaks.
- **Hvorfor 70–83 % fra steg 1 ikke hjelper:** Det gjaldt to utvalgte steder og bare de bevegelsene som ble store. Der blir bare 1–3 % av startene store.
- **Filtrene:** Filter 1 og 3 er ikke bedre enn flaks. Filter 2 har under ett signal i uken og kan ikke prøves.
- **Ingenting skiller ekte ekspansjon fra støy:** Små trær på 76 felt treffer som en mynt. Brudd av gårsdagen og av de siste 12 timene gir litt flere store bevegelser, men nesten like ofte feil vei.
- **Grensen for prøven:** En fordel på noen få poeng hos en enkelt utløser kan ikke utelukkes. 424 ruter hadde for få signaler.
- **Gjort:** Tre uavhengige kontroller etter kjøringen. Alle 922 rutene er regnet på nytt fra råprisene med egen kode, og svarene ble de samme. Trærne er ikke trent på nytt.
- Skal ikke gjøres: kjøre planen på nytt, eller endre utløsere, filtre og grenser på de samme årene.

**Sidestudie, valuta: USDJPY faller etter Tokyo-fiksen på gotobi-dager.** Planen ble låst i `ae3f71de9` og kjørt én gang, uten handel, stopp, mål eller spread. Alt står i [docs/FX_FIXES_V1.md](docs/FX_FIXES_V1.md), koden i `gx1/studies/fx_fixes_v1.py`.

- **Funnet:** 09:55–10:30 i Tokyo faller den i 62,6 % av 321 dager fra 2022 [57,1, 67,7], i snitt 4,5 pips. Vanlige dager: 51,8 %. I 2015–2021: 63,2 %. 2025–juni 2026 alene: 58,1 % av 107 dager, for få til å være sikkert alene. Det meste kommer 09:55–10:00, og det var der hvert år fra 2015 (sett på etterpå). I første halvår 2026 var det hentet inn igjen til 10:30 (54 %, −1,1 pips, 36 dager).
- **Prøvd på eldre år, og den holdt:** Regelen ble låst i `e0e843bfb` før prisene ble hentet, og kjørt én gang uendret på januar 2005–september 2015 ([docs/GOTOBI_OLD_V1.md](docs/GOTOBI_OLD_V1.md)). 63,8 % av 770 gotobi-dager [60,4, 67,2], vanlige dager 55,8 %, forskjell +8,0 poeng [+3,8, +12,3].
  Snittet er 2,6 pips mot en spread på 1,8. I 2010–2015 var fallet bare 1,2 pips, omtrent som spreaden. 43 % av gotobi-dagene er fredager. Med like ukedager er forskjellen +7,0 poeng [+2,5, +11,6]. De fem første minuttene besto etter kravene, men ga i disse årene bare tilbake oppgangen fra 09:50, og skal ikke brukes alene. Prisene ligger i `OANDA_USDJPY_M5_2005_2015`.
- **Ikke funn:** Stigningen før fiksen er lik på vanlige dager etter 2022. EURUSD snur etter 16:00 i London, men bare 0,7 pips. GBPUSD ved månedsslutt er et spor på 48 dager som ikke fantes før 2022.
- **Gjort:** Regnet på nytt fra råprisene av en annen, ut fra planteksten alene.
- Nyhetskalenderen har ingen slipp i de to vinduene, så filteret tok ikke bort noen dag. ISM, forbrukertillit og japanske tall mangler i den.
- Skal ikke gjøres: endre datoer, klokkeslett eller grensen på 0,3 på de samme årene. En regel må låses, med kostnad og forsinkelse, før den prøves på nye priser.

**Store bevegelser i gull: når de kommer, og hva som avslører retningen. Tre studier er kjørt én gang hver.** Brukeren vil bare ha statistikk: ingen handler, stopp, mål, spread eller kostnad. Alle planene ble låst i
`290bcbda4` før noe retningstall var lest. Alt står i [docs/BIG_MOVES_V1.md](docs/BIG_MOVES_V1.md) (pris), [docs/BIG_MOVES_BOOK_V1.md](docs/BIG_MOVES_BOOK_V1.md) (ordrebok) og
[docs/BIG_MOVES_DRIVERS_V1.md](docs/BIG_MOVES_DRIVERS_V1.md) (andre markeder, klokkeslett og nyheter). Koden er `gx1/studies/big_moves_*_v1.py`.

- **Når:** 07–11 i New York, rundt slipp og når gull alt er i bevegelse. Ikke ut av kompresjon, og ikke oftere der EMA-er eller nivåer møtes.
- **Hvilken vei:** Store bevegelser fortsetter den veien gull alt går. 26 tegn og 195 kombinasjoner er stabile i alle fire epoker. Best er en rolig Asia-økt med trenden, og trenden med minst to nivåer like ved.
- **Forbeholdet som avgjør:** På alle starter er de samme tegnene riktige i 46–50 %. Ingen av de 103 kombinasjonene som er målt slik, er bedre enn flaks i alle fire epoker. De kan ikke brukes uten å vite når det blir stort.
- **Ordreboken:** 0 stabile. POC trekker ikke og vender ikke. Kjøp og salg viser bevegelsen mens den skjer, ikke før.
- **Utenfra:** Ingen marked går først. Samstemte markeder gir flere store bevegelser, men ikke renere. Første svar på nyheter er 50/50.
- **Gjort:** Fire uavhengige kontroller etter kjøringen. Alle tallene som er regnet på nytt fra rådata, stemte. Fire små avvik mellom plan og kode er ført i dokumentene, og ingen av dem endrer et svar. Trærne er ikke trent på nytt.
- **Mangler:** Yen og sølv har ikke M5-stolper for 2011–2015, og aksjer og olje har det ikke i det hele tatt. Ingenting er hentet.
- Skal ikke gjøres: kjøre planene på nytt, eller endre grenser og tegn på de samme årene.
- Neste steg er ikke bestemt. Ingen trening pågår.

## Status 31. desember 2026

**Statsnoten som ledesignal for gull, og en regel-skanner: begge er kjørt én gang. Ingenting er vist å tjene etter spread.** Brukeren avsluttet letingen etter retning i gullprisen
alene. Begge planene ble låst i `d12b49e9c` før noe utfall var lest. Alt står i [docs/US10Y_LEAD_V1.md](docs/US10Y_LEAD_V1.md) og [docs/RULE_MINER_V1.md](docs/RULE_MINER_V1.md),
koden i `gx1/studies/us10y_lead_v1.py` og `gx1/studies/rule_miner_v1.py`, med 46 og 20 tester.

- **Rykk i noten:** 0 av 24 forsøk er `APPROVED`. Best før spread er 15-minutters rykk i London og New York, ut etter to timer: +0,059 H1-ATR [+0,018, +0,100]. Etter spread er det −0,031
  [−0,073, +0,011]. Rett etter slipp er ingenting vist.
- **Skanneren:** 1 av 22 110 forsøk er `APPROVED`, 0 er `SURE`. Regelen er `+GOLD_WENT_OTHER_WAY & +SWEPT_PDL`, ut etter en time: 526 handler, +0,110 H1-ATR etter spread. Intervallet
  [+0,013, +0,208] tar ikke hensyn til at regelen er plukket ut blant mange, og viser ikke at den tjener.
- **Regelen er et svakt spor.** Den er den beste av 10 500. Uten den beste handelen, eller med rundt 3 cent mer i kostnad per unse, er den ikke godkjent. Vårt beste anslag er at den
  egentlig taper litt.
  `net_move.py` slipper den gjennom, men den er valgt på de samme årene, så det teller ikke.
- **Det generelle funnet:** For regler som peker med noten, er retningen verdt +0,026 H1-ATR før spread, en firedel av det spreaden koster. Det var mest før 2016.
- Gjort: fire uavhengige agenter før låsingen og fire etterpå. Rykk-studien er bygget på nytt fra planteksten, med samme svar. Skanneren ble først bygget fra teksten alene. Da kom samme regel først,
  men uten å bli godkjent. Med valgene i koden ble alle forsøkene like.
- **Testene (1. januar 2027):** Hele pakken i én prosess sto stille i fire timer. CatBoost startet 18 ekstra tråder etter hver trening, selv om det var bedt om å bruke én, og når de 64
  trådene kjørevakten tillater er brukt opp, krasjer det eller blir stående. Det er rettet i `gx1/gbdt/models.py`, og modellene er like bit for bit.
  `gx1/scripts/run_tests_v1.py` kjører hver fil i egen prosess, bare så lenge det er plass til trådene, og stopper det som henger. Kommandoen står i [AGENTS.md](AGENTS.md).
- Skal ikke gjøres: flere betingelser, andre grenser eller andre utganger på de samme årene. Regelen kan følges uendret fra 2027, men med rundt 35 handler i året gir det ikke noe svar på mange år.
- Neste steg er ikke bestemt. Ingen trening pågår.

**Tidligere samme dag. Fortsetter de største døgnbevegelsene? Regelen er prøvd én gang og holdt ikke.** Brukeren svarte «Ja, prøv den». Planen og kravet ble låst i `89e3ba3b4` før kjøringen.
Alt står i [docs/LARGE_DAYS_V1.md](docs/LARGE_DAYS_V1.md), koden i `gx1/studies/large_days_v1.py` med 28 tester.

- **Ti andre markeder, 2010–juni 2026:** +1,05 poeng bedre enn flaks [+0,03, +2,09]. Består så vidt, men under grensen på +2, så ingenting bygges på det.
- **Gull, juli 2006–2015:** +3,42 [−0,12, +6,85]. Over 0, men ikke sikkert.
- **Bare det første varselet i hver klynge** (varsler samme vei rett etter hverandre) gir +0,2 på gammelt gull og 0,0 i de ti markedene. Det får den som handler straks varselet dukker
  opp. Den som ser etter til ett fast klokkeslett hver dag, får i snitt omtrent det samme som alle varslene. Begge deler ble regnet ut etter at svaret var kjent.
- Punkt 5 i kravet kan leses på to måter. Med snitt per varsel, som i koden, består de ti markedene. Med sum stryker de, og da skal regelen legges bort i stedet for å følges på nye
  priser. Regelen holder ikke noen av veiene.
- Gjort: tre uavhengige kontroller. Begge prøvene er regnet på nytt fra råprisene med egen kode, med samme svar. Hele testpakken er grønn.
- Skal ikke gjøres: andre grenser, døgnlengder eller avstander på de samme prisene, heller ikke varianten målt i H1-ATR.
- Etter planen skal regelen følges uendret på nye priser, uten at noe bygges på den. Måten må låses før første varsel leses. Ellers er neste steg ikke bestemt. Ingen trening pågår.

**Tidligere samme dag. Ny bestilling: retning først, uten kostnad og handel.** Brukeren vil vite hvilken vei gull går minst 100 pips, med modeller som tunes hver for seg og så
samkjøres. Planen og kravet ble låst i `47c73198e` før kjøringen. Alt står i [docs/HUNDRED_PIPS_V1.md](docs/HUNDRED_PIPS_V1.md).

- **Hovedprøven består så vidt:** 53,4 % riktige fra 2022 til juni 2026, +3,4 poeng mot flaks [+0,2, +6,4]. Ingen av de fem sideprøvene består, og 2016–2021
  gir +1,2 [−2,4, +4,7].
- **Varslene følger trenden:** 96 % går samme vei som gull gikk det siste døgnet, og den regelen gir +3,5 på stolpene modellen valgte. På alle stolper gir den bare
  +0,7 [−0,7, +2,2]. 2025 og 2026 gir nesten alt. Salgene er ikke vist å virke.
- **Imot først:** De riktige varslene gikk vanligvis 48 pips imot, og 123 i 2026.
- Nytt i koden: `gx1/labels/hundred_pips.py`, `gx1/judge/right_way.py` og `gx1/models/hundred_pips.py`, med 48 tester.
- Gjort: fire uavhengige kontroller. Regnestykket er laget på nytt med egen kode. Det er også varslene fra den samkjørte modellen for 2022–juni 2026, men med prosjektets egne felt.
  Sideprøvene og varslene for 2016–2021 er ikke bygget på nytt. Ingen bruk av framtiden er funnet.
- Skal ikke gjøres: justere felt, innstillinger eller nivå på de samme årene, eller kjøre planen på nytt.
- Oppskriften er låst. Hvordan den skal følges på priser fra 2027, må låses før første varsel leses. Ellers er neste steg ikke bestemt. Ingen trening pågår.

**Tidligere samme dag. De fire fagfelt-modellene er trent og målt én gang. Ingen besto.** Planen og kravet ble låst i `306373402` før treningen. Alt står i
[docs/FOUR_EXPERTS_V1.md](docs/FOUR_EXPERTS_V1.md).

- Fire timers horisont, de 10 % sikreste, i H1-ATR etter spread og uten gulloppgangen: Snittet av de fire ga −0,050 [−0,102, +0,000] for 2016–juni 2026 og
  −0,032 [−0,102, +0,034] fra 2022.
- Den femte modellen, som lærer hvem den skal høre på, ble ikke bedre. Oppdelingen er ikke vist å hjelpe mot én modell med de samme 59 feltene.
- Gjort: tre uavhengige kontroller. Alle 450 treningene ble gjentatt med egen kode og ga de samme varslene.
- Skal ikke gjøres: justere felt, filter, vekter eller nivå på de samme årene, eller kjøre planen på nytt.

## Status 30. desember 2026

**Ny dommer og C1–C8.** Brukerens ordre 30.12. Alt står i [docs/NET_MOVE_JUDGE_V1.md](docs/NET_MOVE_JUDGE_V1.md).

- En modell dømmes bare på snittbevegelsen i H1-ATR etter spread og uten gulloppgangen, for hele 2016–juni 2026 og for 2022–juni 2026 alene.
  Treffandelen er bare til orientering.
- Ingen av de lagrede modellene består. Versjon 3 på fire timer er nærmest.
- Fire oppsett er målt på nytt med de rettede dataene. ALL_61 og MOVE bruker de 61 feltene, `close_model` velger 18 av dem og statsnoten, og
  `three_gates` har egne feltlister. Ingen av de ti prøvene består.
  På fire timer ligger MOVE og `close_model` litt over 0, men ikke sikkert.
- `gx1/data/` leser gullbåndet fra 2006 uten døde helgestolper, statsnoten, euro og nyhetskalenderen, alltid med SHA-256.
- De fire feltmodulene er bygget, og 59 felt er koblet på: [docs/FEATURE_MODULES_V1.md](docs/FEATURE_MODULES_V1.md).
- Ny mappestruktur: `gx1/data`, `features`, `labels`, `models`, `judge` og `studies`. Ingenting i `gx1/` kan importere en studie.
- Klokkefeltene følger New York-tid. Lagrede varsler fra før i dag har radnumre fra det gamle båndet; `gx1.gbdt.data.same_bars` oversetter.

**Oppryddingen.** Brukerens ordre 30.12. Se [STATUS.md](STATUS.md) og [kjøreloggen](docs/RUN_LOG.md).

- De 1 319 gamle filene i `GX1_RUNS` på den kontrollerte listen er slettet med prosjektets eget verktøy, i tolv runder med plan,
  prøvekjøring, godkjenning og sletting. De udokumenterte kjøringene ble logget med en linje hver først.
- Koden er merket med taggen `archive/full-codebase-before-cleanup-20261230`. Døde studier, trenere og testene deres er tatt ut av
  arbeidsmappen: 902 kodefiler, 866 testfiler og 12 startskript. Bestillingen sa 984. Resten ble stående fordi kode vi beholder trenger dem,
  eller fordi de er felt, ordreflyt, retning eller nett som skal beholdes. Feltberegningene, mønsterindikatorene, ordreflyten, retningsmodellene og nettene som virker alene, er beholdt.
  Den store Transformeren (`entry_v10_ctx_hybrid_transformer.py`) og nettene som bygger på den, ligger bare i taggen.
- `NEXT_RUN_POLICY.json` er erstattet av `STATUS.md`. Stiene den beskyttet, står i [docs/PROTECTED_PATHS.md](docs/PROTECTED_PATHS.md).
- Commit-sjekken kjører nå testene for feltene, ordreflyten og slettingsverktøyet. De tre den kjørte før, hørte til det arkiverte nettet.
- `configs/research/NATIVE_GC_CONTEXT_FIELDS_20261018_049.json` er hentet tilbake fra git. Ordreflytfeltene trenger den.

## Status 26. desember 2026 UTC

**Stående fullmakt.** Integrator kvalifiserer og starter lokal trening på
TRAIN og målinger på gjenbrukt DEV automatisk, uten nytt samtykke.
Se [GX1-reglene](GX1_RULES.md) og `paired_path_goal.automatic_offline`.
Lukket treningsport mellom jobbene bevarer fullmakten. Hver kjøring
skal ha en egen kvalifisert plan. TEST forblir forseglet.

**Døgnrutine fra 24.12.** Start treningsverten gx1-3090 på nytt ved
første trygge jobbgrense etter 24 timer siden fysisk Windows-oppstart.
Bruk reglene om full tomgang, felles reservasjon og ikke-tvungen
omstart. Verifiser Windows og WSL, kilde og bevis før neste jobb.
Ingen tvang eller gjentatt forsøk på brukt reservasjon. Push ferdig
kode, overlevering og aggregater til work/gx1-current, kontroller mot
GitHub. Ingen rådata, vekter eller hemmeligheter.

### Sammendrag til neste agent

**Selektiv retningsmodell bygget 26.12.** Bruker ba om retning, ikke
handel. Se [resultat og grenser](docs/NATIVE_M5_SELECTIVE_DIRECTION_V1.md)
og `selective_direction_v1`. OPP, NED eller USIKKER på T1-fasiten. De
2 % sikreste kallene traff 66,9 % i 2016–2026H1, de 10 % sikreste
60,2 % og alle stolper 52,8 %. Svakeste år er 2023. Fem års historikk
eller mer var nødvendig, og T1 er trent fra 2021. Gjenbrukt DEV, ingen
urørt bekreftelse. VWHOLE er parkert til fordel for dette.

**Grunnmuren først 26.12.** Brukeren stanset trening av store nett til
indikatorene var kontrollert. Se [grunnmuren](docs/NATIVE_M5_DIRECTION_FOUNDATION_V1.md)
og `direction_foundation_v1`. Verdiene er riktige, og de 61 feltene i den
selektive modellen beholdes. Nye nett skal lese `lean_direction_inputs_v1`,
med 200 kolonner og 299 kopier ute og manglende nivå skilt fra avstand 0.
T1s Transformer ble aldri trent på retningsfasiten.

**Nett på retning 26.12.** Transformer, TS2Vec og et felles nett er trent
direkte på fasiten fra 2010. Ingen slo trærne, som gir 60,2 % på de 10 %
sikreste. Se [resultatet](docs/NATIVE_M5_SHARED_DIRECTION_V1.md) og
`shared_direction_v1`. Nettene pugger, og større nett ble dårligere. Ikke
prioriter flere nett på samme priser.

**Andre markeder, tid og oppsett 26.12.** Se [resultatet](docs/NATIVE_M5_SETUPS_V1.md)
og `setups_v1`. Dollar, renter, sølv og aksjer per time hjalp ikke. Retning
finnes over én og fire timer, men er mindre verdt enn spreaden. De 2 % beste
firetimersoppsettene ga +0,033 R etter spread, ikke bevist. Brukeren ønsker få
oppsett som kan vare lenge.

**Alle felt, chart-oppsett og vendinger 26.12.** Se [resultatet](docs/NATIVE_M5_ALL_FIELDS_AND_TURNS_V1.md)
og `all_fields_and_turns_v1`. Brukeren vil ha retningen først, så en robot som
handler på den. 1 177 felt slo ikke de 61 på én time, fire timer eller døgn.
Ingen av 15 klassiske oppsett tjente etter spread. Modellen treffer midt i en
bevegelse, men ikke ved vendinger. Å bli med på bevegelsen med følgende stopp
ga +0,015 R på én time, bedre enn tilfeldig, men ikke bevist.

**Nivåtester og speilet trening 26.12.** Se [resultatet](docs/NATIVE_M5_LEVEL_TESTS_V1.md)
og `level_tests_v1`. Kjente nivåer ryker 1–3 poeng oftere enn falske. Felt om
nivået hjalp ikke. Speilet trening ga +1,0 poeng på alle firetimersvarsler, men
ikke målbart blant de sikreste. Neste hypotese er nyhetstider, etter brukerens ja.

**Retningsmodell versjon 2, 26.12.** Se [resultatet](docs/NATIVE_M5_SELECTIVE_DIRECTION_V2.md) og
`selective_direction_v2`. Speilet trening og fire timer i tillegg til én. Kravet
er bestått, løftet er rundt ett poeng. Første varsel i en serie treffer 59 % på
én time og 65 % på fire.
Etter spread er den ikke bevist lønnsom. Salg taper fortsatt litt.

**Når boten bør gå inn, 26.12.** Se [resultatet](docs/NATIVE_M5_ENTRY_TIMING_V1.md) og
`entry_timing_v1`. På fire timer: første varsel. På én time treffer ekstra
sikre varsler 71 %. Ingen inngang er bevist lønnsom med spreaden i prisene.

**OANDAs kostnader, 26.12.** Brukeren valgte OANDA. Se [resultatet](docs/NATIVE_M5_ENTRY_COST_V1.md)
og `entry_cost_v1`. Ingen regel besto. Nærmest er én time med bekreftelse og lav
spread: +0,088 R etter spread og antatt finansiering, usikkerheten går under null.

**Bot på elleve markeder, 26.12.** Første oppsett som besto låste krav, også på
2013–2015. Se [resultatet](docs/PANEL_BOT_V1.md) og `panel_bot_v1`. Fryst i
`GX1_RUNS/PANEL_BOT_V1_20261226`. **Strøk 27.12.** på den ene tillatte prøven, 1. juli til
9. oktober 2026: −4,2 %, dom «ødelagt», ikke bedre enn flyttede posisjoner. Prøven er brukt.
Ikke godkjent for handel. Ikke juster på perioden. Ingen ordre, paper eller kontotilgang.
**Andre prøve strøk også 27.12.**, 10. oktober til jul: −2,3 %, og den strengere utgaven −1,4 %.
Prognosene traff 49 %. Boten er lagt bort og skal ikke justeres mer.

**Transformer på ti år, 27.12.** Brukerens ordre. Kravet er låst i
[planen](docs/NATIVE_M5_TEN_YEAR_TRANSFORMER_V1.md) og `ten_year_transformer_v1`. Tre utgaver, to
startpunkter hver, gjennom kjørevakten med `long_history_networks_v1 --kind ten_years`. PC-en er
startet på nytt 27.12. kl. 06.50. Telemetribroen svarte ikke etterpå, fordi Windows startet før
nettverket til WSL var klart. Samme videresending (172.30.224.1:38128 til 127.0.0.1:38127) ble
lagt inn på nytt med `netsh interface portproxy`, som i kontrollerens egen oppstart.
Brukeren valgte så ekte chartbarer. Vinduer på 32, 64, 128 og 256 barer sammenlignes på 2024–2025
med `--kind windows` og `window_comparison_v1`. 64 barer ble valgt, men 128, 256, rullende barer og
trærne er like gode innenfor usikkerheten. **Testen på april–juni 2026 er brukt og strøk:** evne 0,4997
over fire timer (trærne 0,535). De sikreste traff 90 %, men det er bare 15 hendelser. Ikke test igjen.

**Dyp TS2Vec, 27.12.** Brukerens ordre: dypere læring av TS2Vec, GC og andre modeller. Først TS2Vec
etter [planen](docs/NATIVE_M5_DEEP_TS2VEC_V1.md) og `deep_ts2vec_v1`: `--kind encoder`, så `--kind deep`,
bedømt med `deep_ts2vec_report_v1` på 2024–2025. **Stanset samme dag** etter ett startpunkt uten gevinst.

**Retning med LightGBM og CatBoost, 27.12.** Brukerens ordre: bort fra dype nett, over til trær med
ATR-skalert fasit, renset walk-forward og SHAP. Først bare markedsretning, handler etterpå. Se
[v1](docs/NATIVE_M5_GBDT_V1.md) og [v2](docs/NATIVE_M5_GBDT_V2.md) er kjørt. **Viktig:** treff på 61–62 % for den
selektive modellen gjelder bare varsler der en side nås, rundt 28 %. Over alle varsler er treffet 49–50 % etter hvor
prisen endte. Oppgi alltid begge tall. I [v3](docs/NATIVE_M5_GBDT_V3.md) teller hvert øyeblikk: **MOVE på én time besto alle
tre kravene** på brukte år, 55,7 % av alle varsler på 10 %-nivået, svakere etter 2021. I
[v4](docs/NATIVE_M5_GBDT_V4.md) besto også 2 timer (54,8 %). 30 minutter og 4 timer besto ikke. Det sterkeste mønsteret,
timen før dagspausen, har falt fra rundt 70 % til 54 % i 2025. I [v5](docs/NATIVE_M5_GBDT_V5.md) ble det svakere å la
nyere år telle mer, og i [v6](docs/NATIVE_M5_GBDT_V6.md) hjalp ikke fem andre markeder. **MOVE på én time er kandidaten**
og skal ikke justeres mer på brukte år. To timer er skjørt. **Testen på nye priser, 1. juli–
24. desember 2026, strøk:** 45,5 % riktig, 5,5 poeng under flaks, se [v7](docs/NATIVE_M5_GBDT_V7.md). Modellen er lagt
bort. Prisene er brukt og testen gjentas ikke. Bare markedsretning til den er god nok. `trades.py` er lagt til side.
CatBoost 1.2.10 ligger i `/home/andre2/pylibs/catboost`, utenfor `.venv`. `gx1/gbdt/models.py` finner den selv.

**Regelbaserte oppsett 28.12.** Se [skanneren](docs/NATIVE_M5_SETUP_SCANNER_V1.md) og `setup_scanner_v1`. 23 regler med New
York- og London-tid, uten maskinlæring. **Ingen besto**, og ingen tjente etter spread i alle tre epoker. Vending etter over
2,2 ATR på en time er beste spor, plukket ut i ettertid. Nye regler legges i `gx1/setups/rules.py`. `session_detector` og
klokken i de 61 feltene går fortsatt på fast UTC.

**Oppsett over dager og makroslipp 28.12.** Se [rapporten](docs/NATIVE_M5_SWING_AND_MACRO_V1.md) og `swing_and_macro_v1`. **Ingen av 24
forsøk på 1–20 dager besto.** Beste spor er brudd på 50 dagers topp eller bunn med trenden, stopp 1 og mål 2,5 D1-ATR: +0,28 R etter kostnader
i gull på 128 handler, men bare +0,03 R på ti andre markeder. Å følge store bevegelser på makroslipp tapte, og vending virket like godt med
som uten nyheter. **Tiårsrenten leder gull**
(`gx1/setups/leads.py`): den eneste regelen som besto retningskravene, 2,2 poeng over flaks på 11 015 hendelser, men −0,09 R etter spread. Den er
et mulig felt i en retningsmodell, ikke en handel. Den er nå bygget inn i MOVE på én time,
se [v8](docs/NATIVE_M5_GBDT_V8.md) og `gx1/setups/rate_model.py`. **Det hjalp ikke:** 54,9 % riktig med rente og 55,0 % uten i 2018–juni 2026.
**Renteregelen gjentok seg på 2012–2015**, 2,9 poeng over flaks,
se [v9](docs/NATIVE_M5_GBDT_V9.md). Det er det første funnet som holder på år det ikke ble laget på. Sikre varsler var 2,2 poeng bedre når renten var enig,
men det er ikke sikkert (−1,2 til +5,7). Prisene er brukt, og testen gjentas ikke.
Ren retning fra neste åpning til slutt er kjørt i [v10](docs/NATIVE_M5_GBDT_V10.md): **30 minutter, 1 time og 4 timer finner retning på brukte år, 15 minutter ikke,
og ingen betaler spreaden.** Modellen treffer best når prisen flytter seg lite. Kjøringen gjentas ikke.
Tre modeller med hver sin oppgave og en fast regel er kjørt i [v11](docs/NATIVE_M5_GBDT_V11.md): **vokteren stopper 90 % av de store tapene, men varslene blir ikke
sikkert mer verdt. Alle tre enige finner retning på brukte år, men betaler ikke spreaden,** og er svakere enn v10 bak samme lys. Kjøringen gjentas ikke. Dollar, sølv og divergens strøk. M5-prisene ligger i `OANDA_OUTSIDE_M5_2015_2026H1`.

**Full revisjon og rydding 29.12.** Brukerens ordre: les hele prosjektet, rydd, og finn ut hvorfor forspranget mangler. Slettet med brukerens
ja: 488 pakkede kjøringskopier (40 GB, `DELETE_COMPLETE` i `gx1_evidence_retention_cleanup_reports`), `passord.md` i 11 grener, 30 engangsstudier i
`gx1/audit` og to inngangsfiler som alltid stoppet (`market_state_ta_*_campaign_inputs_v1`). Hjelperne deres ligger nå i
`run_market_state_ta_apr_jun_paired_fit_v1` og `run_market_state_ta_m5_decision_fit_v1`. Alt slettet ligger i git før denne commiten. **Brukeren
beholder** transformer, TS2Vec, ordreflyt, retning og indikatorer til et mulig nytt oppsett. Rutene i `scripts/gx1_capped_run.sh` til slettede filer
står igjen og stopper med feil. 72 GB gamle kjøringer er også slettet med brukerens ja: 552 hele mapper og store filer i 147 andre
(vedtak `DELETE_OLD_RUNS_20261229_R01`–`R09`). Småfilene ligger i `reddet_fra_kjoringene.tar.xz` i brukerens rapportmappe. 894 mapper til (148 GB) er ikke
avgjort: `NEXT_RUN_POLICY.json` og gamle oppsett nevner dem. **To feil er rettet samme dag:** `native_m5_direction_price_path_diagnosis_v1` er hentet
tilbake, og `JOINT_TARGETS.npz` i `M5_JOINT_STATE_PATH_DATA_20261208_001` er laget på nytt med samme sha256. Kode finner filer gjennom sammensatte stier
og kildelister i kvitteringer, så søk etter hele navn er ikke nok før sletting. **Kjent feil siden 11.12.:** ordreflytkoden mangler registeret
`configs/research/NATIVE_GC_CONTEXT_FIELDS_20261018_049.json` (fjernet i `0a1b778ec`). Med det tilbake blir 151 av 165 røde tester grønne.
**Målt på brukte år til juni 2026** (LightGBM, 10 % sikreste, snittbevegelse uten gulloppgangen): alle 1 177 felt, endring over tid med prissteg i
rekkefølge, og ferdige samspill mellom tidsrammene ga ingen sikker gevinst på 1 eller 4 timer. Å lære selve bevegelsen i stedet for opp eller ned ga
0,132 mot 0,069 ATR på 4 timer (forskjell 0,063, −0,003 til +0,127), +0,032 etter spread, ikke bevist. Døm på snittbevegelse etter spread, ikke bare
på andel riktige.

**Ett samkjørt nettverk strøk 30.12.** Brukerens ordre 29.12. Fem tidsrammer med 64 steg hver, hele bildet på hvert steg, rekkefølgen bygget inn, størrelsen på
bevegelsen som fasit. Krav låst i `9d3916b78`, prøvd én gang på 2016–juni 2026, se [resultatet](docs/NATIVE_M5_JOINED_NETWORK_V1.md). Siden 2022 flyttet de 10 % sikreste seg
0,010 ATR på 1 time og −0,038 på 4 timer, mot 0,034 og 0,194 for trærne. **Varslene ble like gode med stolpene baklengs**, og nettet tilførte ikke trærne noe. Lagt bort.
Ikke prøv nye innstillinger på de samme årene. Koden beholdes.

**Uttømt per 27.12., ikke gjenta på de samme årene.** Trær, transformer, TS2Vec, nivåer,
chart-oppsett, andre markeder og GC-ordreflyt er målt. Posisjonering, renter, VIX og gullfond på 5
og 20 dager (`ENTRY_DIRECTION_SWING_D1_20261011_015`) ga lavere Sharpe enn å eie gull i alle fire
oppsett, −0,24 til −0,33, usikkert. Intet oppsett er godt nok til handel. Et nytt forsøk
trenger en ny type data eller priser etter jul 2026, med krav låst først.

**Ordrebok 26.12.** Se [resultatet](docs/NATIVE_M5_ORDER_BOOK_V1.md) og
`order_book_v1`. Ordreflyten i GC forklarer minuttet den skjer i, men ikke det
neste. Ingen av seks tester slo dagens modell på retning i spot.

**Prognoseloggen er stanset 26.12.** etter brukerens ordre, se GX1_RULES.
Timeren `gx1-selective-direction-log.timer` er slått av og startes ikke uten
nytt vedtak. Ingen prognose ble logget. Bevar loggmappen. Ikke bruk prisene der.
Ikke kjør `systemd-analyze --user verify`. Den ødela tilkoblingen til
systemd --user 26.12., og `user@1000.service` måtte startes på nytt.

**Ny kildekvalifisering kreves for VWHOLE 26.12.** Kvalifiseringen
med 537 bundne filer gjaldt `03cbcb118`. Etter ordre fra bruker er
74 frakoblede engangsmoduler og 19 tester fjernet i `d9b08103b`.
Ingen av dem var bundet av VWHOLE, men verktøyet krever eksakt HEAD.
Kvalifiser derfor kilden på nytt på gjeldende rene HEAD, og bind ny
vertsprofil før `inspect-pre`. De gamle kvitteringene er bevart som
historikk og gir ingen adgang. Ingen plan, omstart, reservasjon eller
claim finnes.
Første vertskontroll ble sperret av en Claude Remote-økt og tre
planlagte Windows-oppgaver, `Metadata Refresh`,
`Microsoft-Windows-DiskDiagnosticDataCollector` og `VerifyWinRE`. Se
`prereboot_blocked_receipt`. Bevar økten, og kontroller begge deler
på nytt når verten er ledig, før eventuell `dispatch`. Ingen omstart
hvis reservasjon eller intensjon finnes. Verifiser fysisk boot, WSL
og kilde etterpå. Gå videre med ordinær admisjon. For `03cbcb118`
bestod 60 fokuserte tester og 10 ekstra indikatorprøver.

**Før byttet.** HYREPORT og FXSCORE stemmer for fryst T1.
Ved H1 ATR i basispunkter under 80 % av medianen for 120 tidligere
H1 var ΔU-loggtap mot grunnrate +0,000395 på 10 598 utfall,
øvrig normalgruppe −0,000639 på 63 718 og over 125 % −0,000770 på
8 480. I 2024 var alle tre negative. OPP-valg ved høy relativ
volatilitet i 2024 var 22,94 % mot 50,84 % faktiske. Beskrivende
forskjeller mellom markeder gir ingen årsakstest. Se
`volatility_v1.reference_audit`.

**Kontroll av grunnlaget.** FXAUDIT 003 bekrefter ATR14 i bp
fra råpris på alle fem tidsrammer og 2 999 D1 ved første vurdering
i regnskapet mot krav 471. Parametergrensen i FEATURE_INPUTS var
01.01.2013 kl. 22 UTC. På ni tidligere kontrollrader påvirket alle
seks volatilitetsutgangene U, 54 av 54 bytter. Det måler kontakt.
Tolv av tretten TF-felt er sporet til formel og konsum uten egen ny
råprisverifisering på hele aksen. Se `volatility_v1.reference_audit`.
Signalene bruker observerte stolper på hver klokke over tidsbrudd.
atr_z er z-skår på to 50-vinduer og er ulik Wilder ATR14 i bp.
range_z20 og _v1_range_z bruker henholdsvis 20 og 48 intervaller.
Squeeze bruker et fryst fremoverfilter, og tid siden slipp starter
med venstresensur ved oppvarming. Historisk bytte av råfelt kan
gi kombinasjoner med dagens øvrige ATR- og båndfelt som sjelden
oppstår naturlig. Hold det atskilt fra en modell trent uten gruppen.

**Volatilitet og første retning, registrert 26.12.** Se
[låst protokoll](docs/NATIVE_M5_VOLATILITY_V1.md) og
`direction_program.volatility_v1`. Fire avgrensede engangsplaner
VWHOLE, VPARTS, VPATH og VSCORE i den rekkefølgen. Kontroller
faktisk status i policy og terminal før videre arbeid. Kun fryst
TRAIN-inferens og separat poengberegning. Ingen vektoppdateringer,
DEV, TEST, relansering eller oppskalering. T1 uendret.

**Fem nye spor avsluttet 25.12.2026.** [Resultater](docs/NATIVE_M5_HYBRID_FAIR_RESULTS_V1.md),
[tabeller](docs/NATIVE_M5_HYBRID_FAIR_TABLES_V1.md),
[kontrollbevis](docs/NATIVE_M5_HYBRID_FAIR_CHECKS_V1.md) og
[låst plan](docs/NATIVE_M5_HYBRID_FAIR_V1.md). FXSCORE 001 COMPLETE,
terminal `61bd10feed4e`. Se `direction_program.hybrid_fair_v1` og
`evidence.post_hit_fxscore`. Alle 16 par AVVIST for oppskalering.
Behold Transformeren, T0/T1 og utrente kontroller. Ingen flere forsøk
innen denne hypotesen. Ingen aktiv eller forberedt plan. Ingen DEV,
TEST, handel eller relansering. En ny hypotese krever egen kvalifisering.

- 22 fullførte, 3 avbrutte og forbrukte engangsplaner. Én ytterligere
  kildekvalifikasjon stoppet før plan. 50 arkiver og 61 gjenleste filer.
  128 fokuserte tester besto. Kilderevisjoner `0f2b74419`, `4f1e2b836`
  og `6bcd68eec`. Ingen endringer i fryst Transformer.
- Alle 26 modeller og referanser har 212 508 prognoser, 203 187 hele
  timer og 82 796 entydige første sider. U-loggtap T1 0,692839,
  original TS2Vec 0,693317 og identisk utrent 0,693235. Aktivitet ga
  90,35 % av forbedringen i seksutfallsloggtap mot utrent.
- Full kontakt ved siste synlige M5 i de to utsnittene. 15 486 direkte
  par av 424 746 besøk. Lengre historie, flere klokker, rekonstruksjon
  og brede banker ga ingen stabil retningsgevinst. T med TS2Vec
  ga +60 treff mot T1, men −62 i 2024 og −102 mot å fortsette på
  18 833 oppfølgingsutfall.
- 40 felt per tidsramme og ekstra RSI og D1-kontekst stemte mot råpris.
  T1 ble reprodusert fra skjulte verdier på hele prognoseaksen. Eldre
  volatilitet ga lavere U-tap i diagnostikken på 9 548 entydige av
  24 576 bytter. Ukorrigert funn. Ingen indikator fjernet. T med flate
  priser beholdes som diagnostisk aktivitetsreferanse.

**Fire spor avsluttet 25.12 kl. 15.06 UTC.** [Vurdering](docs/NATIVE_M5_HYBRID_MATCHED_RESULTS_V1.md),
[måletabeller](docs/NATIVE_M5_HYBRID_MATCHED_TABLES_V1.md) og
[låst plan](docs/NATIVE_M5_HYBRID_MATCHED_V1.md). Kilde `8e2593825`.
12 forbrukte engangsplaner, 24 verifiserte arkiver, 33 gjenleste filer.
Siste MXSCORE 001 avsluttet med COMPLETE. Alle ti par AVVIST.
Behold uendret Transformer, T0/T1 og S0 som kontroll. Ingen aktiv
eller forberedt plan, relansering, oppskalering, DEV eller TEST.
Se `direction_program.hybrid_matched_v1` og `evidence.post_hit_mxscore`.

- TS2Vec ga direkte gradient på alle siste tolv M5 ved 424 746
  prefiksbesøk per gjennomløp. To gjennomløp ga U-loggtap 0,692864
  mot 0,692839 for T1 og 0,692736 for S0. 19 flere vendinger enn T1
  ved samme tap av fortsettelser, men 131 bak å fortsette.
- MultiRocket med PCA senket U-loggtap mot gammel bank med 0,001466.
  Korrigert øvre grense −0,000253. 364 færre vendinger. Begge
  PCA-bankene tapte på U mot T1.
- Tolv regimegrupper endret 444 av 54 868 entydige første sider
  mot konstant i 2023–24. ΔU −0,0000032, i 2024 +0,0000153.
- Fritt konstantledd i T1 ga 202 færre riktige opp og 204 flere ned.
  Diagnostisk T1 + S0 ga 0,692338 i U, men svekket aktivitet og seks
  utfall. Ingen kandidat eller uavhengig bekreftelse.

**Hybrid v1.** [Låst plan](docs/NATIVE_M5_HYBRID_V1.md).
HYBRID_DATA 001 og HYBRID_T 001 fullført og arkivert. 212 508
utstedelser, 203 187 hele timer og 82 796 entydige førstetreff.
Tre fryste årsmodeller leverte tidligere 128-feltsprefikser og
identiske kontrollprognoser. Null vektoppdateringer. TEST forseglet.

**Avvist på gjenbrukt TRAIN.** Se HYREPORT 001. Alle tre årsmodellene
og blandingene fullført. 82 796 entydige utfall. Regime minus T1 i
loggtap +0,0003032, Brier +0,0001504. Regime minus konstant i 2023–24
−0,0000104 i loggtap med intervall over begge sider av null.
Ikke viderefør kandidaten. TEST, DEV og oppskalering stengt.

**Separat halvårskontroll.** RFIT 001 stanset ved ulik kontrollhash.
002 stanset på arkivnavn med ledende siffer. 003 brukte gyldige navn
og gjenskapte kontrollen. Spesialisten traff 4 851 mot 4 922 av
9 644, og ble avvist. Alle planer forbrukt. Ingen relansering.

**Ferdig og verifisert.** [Konklusjon og kildebevis](docs/NATIVE_M5_HYBRID_RESULTS_V1.md),
[tabeller](docs/NATIVE_M5_HYBRID_TABLES_V1.md) og
[innganger og maskeregnskap](docs/NATIVE_M5_HYBRID_INPUTS_V1.md).
HYBRID_CHECK 001 gjenleste 28 filer, avstemte tolv varianter i hvert
år og gjenskapte begge primærintervallene. Verifisert avvisning.
Se `direction_program.hybrid_v1` og `post_hit_hyreport`.
Ingen aktiv eller forberedt plan. Behold T0 og T1. Ingen relansering,
ny DEV, terskeljakt eller oppskalering av denne hypotesen. En ny,
selvstendig hypotese krever egen kvalifisering.

**HIT_LAG 001 avslått og lukket.** Kilde `34f539153`.
Se `post_hit_hit_lag`, `hit_lag_gate` og `hit_lag_evidence`.
Ingen aktiv eller klargjort jobb. Engangsplanen er brukt.
Ingen vending av fortegn, tidsgrense, gruppevalg eller oppskalering.

Testet om raskere førstetreff varsler fortsettelse. Ved samme
M5-slutt tok vi gjennomsnittlig antall femminuttersstolper fra
alle starter som traff 0,75 av sin H1-ATR14 for første gang nå.
Én stemme per entydig slutt. Varigheten var kjent før den nye
timen. Uavhengig gjennomgang fra hver start bekreftet alle koblinger
og tider. Uendret støtte og fryst skår fra IRECHECK på senere TRAIN.

| Observert | Neste entydig | Fortsettelse / skifte | Tid før fortsettelse / skifte | AUC tid | AUC fryst | Paret forskjell med 95 % intervall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OPP 2022–24 | 4 761 | 2 434 / 2 327 | 28,17 / 28,24 min | 0,5001 | 0,5161 | −0,0160 [−0,0448, +0,0085] |
| NED 2022–24 | 4 883 | 2 521 / 2 362 | 27,81 / 27,52 min | 0,4938 | 0,5054 | −0,0116 [−0,0434, +0,0197] |
| OPP 2024 | 1 650 | 855 / 795 | 29,74 / 29,03 min | 0,4830 | 0,5116 | −0,0286 [−0,0879, +0,0235] |
| NED 2024 | 1 700 | 883 / 817 | 27,62 / 28,21 min | 0,5155 | 0,5213 | −0,0059 [−0,0809, +0,0658] |

16 248 entydige oppfølginger, 9 644 entydige nye utfall. Rangert
OPP først innen hver tidligere retning. Konstant grunnrate gir
AUC 0,5. Alle åtte nedre grenser sviktet etter Bonferroni ved
5 % samlet. Også kravet om forbedring i samme tidligere år sviktet.
Ingen hovedmål manglet støtte. 10 000 parede fireukersblokkutvalg
innen år. Tabellen viser ujusterte, tosidige intervaller.
Bedre punktanslag enn fryst etter OPP i 8 av 18 måneder, etter NED
i 6. Samlet bedre i 6 av 22 og 10 av 21 dekkede grupper av 50.
Kun beskrivende. Ingen sannsynlighets- eller handelskonklusjon.

21 fokuserte tester. Oppstart 115, 23 innganger, 27,8 s måling,
returkode 0. SOURCE 558 og FINAL 5 gjenlest på samme disk.
Alle 18 måneder og 200 gruppetabeller avstemt, ingen nye vekter,
DEV-inndata eller TEST. Siste mulige TRAIN-utstedelse 30.12.2024
kl. 23.55 UTC, moden time 31.12 kl. 00.55 og døgn kl. 23.55 UTC.

**DEV_FIRST 001 fullført og lukket.** Kilde `975f9c172`.
Se `post_hit_dev_first`, `dev_first_gate` og `dev_first_evidence`.
Ingen aktiv eller klargjort jobb. Engangsplanen er brukt.
Referansemåling på gjenbrukt DEV. Ingen kandidat eller utvelgelse.

Ved hver av de samme 105 315 M5-sluttene i TEN_SCORE starter en
ny time fra sluttkursen, inkludert de første fem minuttene. Målte
første treff ved 0,75 av sist lukkede H1-ATR14 i begge retninger.
Tidligere +5 til +60 ble kun avstemt og brukt til faste grupper.
Av 41 825 entydige utfall var 14 213 av 28 520 OPP i 2025 (49,84 %)
og 6 000 av 13 305 i H1 2026 (45,10 %). Hele perioden hadde 4 650
ufullstendige timer, 58 784 uten treff og 56 samtidige førstetreff.
Disse er uten retningsfasit. OPP før NED og NED før OPP ble telt
hver for seg, henholdsvis 487 og 468 i 2025, 170 og 241 i H1.

Før senere utfall ble beregnet, frøs vi siste times loggavkastning
og alle observerte første treff ved nåværende M5-slutt. Én stemme
per tidsstempel når alle førstetreff var entydige og enige.
På hele aksen ble 10 945 og 5 015 slike tidspunkter observert.
6 073 og 2 656 fikk entydig ny retning. 91 og 80 av disse manglet
gyldig foregående time. Separate kontroller gikk begge veier fra
start til treff og tilbake. Senere gap påvirker kun neste fasit.

| Gjenbrukt DEV | Samme rader | Fortsett | Siste time | Forskjell i prosentpoeng og 95 % intervall | Skifter fanget av time | Fortsettelser fanget av time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025 | 5 982 | 3 061 | 3 028 | +0,55 [−0,41, +1,72] | 384 / 2 921 | 2 644 / 3 061 |
| H1 2026 | 2 576 | 1 334 | 1 313 | +0,82 [−0,61, +1,87] | 173 / 1 242 | 1 140 / 1 334 |
| derav Q2 | 1 291 | 668 | 649 | +1,47 [−0,39, +2,93] | 78 / 623 | 571 / 668 |
| derav juni | 441 | 238 | 233 | +1,13 | 26 / 203 | 207 / 238 |

Ingen klar samlet vinner per hovedvindu. Fortsettelse vant i 10
av 18 måneder. I H1 ga den 41 flere riktige OPP og 20 færre
riktige NED. Siste time fanget 13,93 % av skiftene og 85,46 %
av fortsettelsene. Fortsettelse alene kan ikke varsle et skifte.
I Q2 ga siste time AUC 0,539 etter OPP og 0,477 etter NED.
Underperiodene inngår i H1 og teller ikke som uavhengige forsøk.

På alle entydige med kjent siste time ga timens retning 13 834
av 27 728 og 6 429 av 12 688 riktige. AUC 0,503 [0,489, 0,515]
og 0,514 [0,502, 0,525]. 10 000 parede fireukersblokkutvalg
i hvert hovedvindu. Kun beskrivelse, ingen gruppetester, fitting,
modellkjøring, TEST, uavhengig bekreftelse eller økonomisk bevis.

29 fokuserte tester. Vert 115, 20 innganger, 25,6 s måling og kode 0.
SOURCE 508 og FINAL 5 gjenlest på samme disk. Avstemming av 18
måneder, 200 gruppetabeller og 48 faser. Rådelene slutter med
åpning 30.06.2026 kl. 23.55 UTC. Slutt på TEST-grensen ble utelatt.
Siste utstedelse og entydige retning fra 29.06.2026 kl. 23.55,
time moden 30.06 kl. 00.55, 24 timer modne kl. 23.55 UTC.
178, 178 og 177 hele dager gamle ved målingen.

**SCORE_CHANGE 001 avslått.** Kilde `2bf19d567`. Se `score_change_gate`,
`score_change_evidence` og `post_hit_score_change`. Avslutt dette
sporet. Ingen ny terskel, omvendt fortegn, undergruppe eller relansering.

Telt hver entydig treffslutt én gang og beregnet gjennomsnittlig
endring i fryste logodds for OPP fra hver tidligere prognose som
da traff for første gang. Endringen var kjent før den neste timen.
Begge tidsretninger i kontrollen fant samme sett av starter.
Samme 16 248 prognoser og 9 644 entydige neste treff som IRECHECK.
Skårendringen er en rangering. Den har ingen sannsynlighetstolkning.

| Senere TRAIN | Endring riktig | Nivå riktig | Fortsettelse riktig | Valgt OPP | Faktisk OPP |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2022 | 1 604 / 3 199 | 1 623 | 1 661 | 56,08 % | 49,80 % |
| 2023 | 1 528 / 3 095 | 1 567 | 1 556 | 49,11 % | 49,47 % |
| 2024 | 1 728 / 3 350 | 1 732 | 1 738 | 50,57 % | 49,91 % |
| Samlet | 4 860 / 9 644 | 4 922 | 4 955 | 51,93 % | 49,73 % |

Etter OPP var AUC 0,5138 mot 0,5161, etter NED 0,4934 mot 0,5054.
I 2024 var forskjellen etter OPP +0,0304 [−0,0095, +0,0608], etter
NED −0,0501 [−0,0864, −0,0124]. Parede intervaller ved 10 000
trekk av fireukersblokker innen år. 1 677 riktige skifter og
3 183 riktige fortsettelser. I 2024 ga skårendring 76 færre riktige
OPP og 72 flere riktige NED mot nivået. Samlet tap mot nivået
0,64 prosentpoeng, forskjell [−2,01, +0,85]. Mot siste time fikk vi
4 837 mot 4 904 av 9 611. Kun bedre enn nivået i 6 av 18 måneder.
Svakest mot nivået i 2024 var MTF DDUUU (−4,41 prosentpoeng på
340), samlet DDDUU (−5,30 på 717) blant dekkede grupper.

20 stopp, alle hovedmål målbare. 600 sammenligninger, samme første
10 000 trekninger avstemt for 243, 231 målbare ved én million
trekk. Ingen sikre trefftap etter Holm på denne familien. De 369
andre er uavklart. 22 fokuserte tester. Oppstart 115 bekreftet,
23 innganger, ingen vektoppdateringer. 33,9 s måling, returkode 0.
SOURCE 549 og FINAL 5 gjenlest på samme disk. Siste mulige
utstedelse 30.12.2024 kl. 23.55 UTC, time moden 31.12 kl. 00.55,
24 timer modne kl. 23.55. 724, 724 og 723 hele dager gamle.
Ingen DEV, TEST eller økonomisk konklusjon i denne målingen.

**CLOSE_HOLM 002 fullført og lukket.** Kilde `77aafebd9`,
`post_hit_close_holm` og `close_holm_evidence`. Ingen aktiv eller
klargjort jobb. Alle engangsplanene i denne runden er brukt.
HIT_CLOSE er fortsatt avslått. Ikke velg noen av undergruppene.

Langsiktig mål er robust retning ved hver M5-slutt, ny prognose for
neste time, begge sider og begge bein. Krev forbedring mot låste
referanser i senere perioder, inkludert nyeste dekkede marked, med
usikkerhet og uten vesentlig svikt i dekkede regimer. Lås én kandidat
før én uavhengig bekreftelse utenfor TEST. Ingen påvist økonomisk edge.

**Presisjon i undergruppene.** Den låste korreksjonen omfatter 50
grupper × fire tidsvinduer × tre referanser. Alle 243 opprinnelige
målbare p-verdier ble gjenskapt eksakt i første del på 10 000 trekk.
Én million trekk totalt, fortsatt med fireukersblokker innen hvert
år. 357 celler manglet opprinnelig grunnlag. 12 til fikk minst ett
tomt utvalg ved utvidelsen. Alle 369 er beholdt med p lik 1, så 231
kunne sammenlignes. Samme 18 måneder, støtte, treff og feil som før.

| Senere TRAIN | Forverringer etter Holm | Stabile ved øvre Wilson-grense |
| --- | ---: | ---: |
| 2022 | 8 | 7 |
| 2023 | 5 | 4 |
| 2024 | 5 | 5 |
| Samlet vindu | 16 | 15 |
| Hele familien | 34 | 31 |

I 2024 tapte regelen mot alle tre referanser i hele vinduet og
mot fortsettelse og fryst skår i gruppen for sidelengs marked.
I hele 2024 var justert p mot fortsettelse 0,00865, mot fryst
0,00175 og mot timesfortegn 0,00407. Også samlet tapte den mot
alle tre, justert p 0,00060 per kontroll. 34 utslag kan overlappe
og er ikke 34 uavhengige forsøk. Tre er følsomme for simuleringsfeil.
Wilson-grensene gjelder simuleringsfeil per celle. De er ikke en
ny test av markedsdata. De opprinnelige intervallene står fast.

Kontroll av oppløsning før ny presisjonsmåling. Krev at antall
planlagte tester delt på antall trekk pluss én er høyst 0,05
for denne korreksjonen. Bruk `paired_holm.require_resolution`.
Uavhengig utregning fra antall overskridelser, begge Wilson-grenser
og sortert Holm stemte for alle celler. Ni fokuserte tester. Full
vertskontroll på oppstart 115. 23 innganger, ingen modelloppdatering.
Returkode 0 etter 32,7 s. SOURCE 542 og FINAL 5 verifisert lokalt.

**CLOSE_HOLM 001 avbrutt og lukket.** Kilde `c5c886da1`. Én
CLAIM og returkode 1 etter 23,5 s. SOURCE 538 og FINAL 4 kontrollert.
Ingen RESULT eller relansering. Lokal ukeindeks manglet i første
månedsavstemming. Terminalen manglet feltet for uendret kilde ved
avbrudd. Begge policykopier gjenspeiler fraværet. Egen 002-plan
etter at måneds- og grupperapporten fikk samme ukeindeks.
Regresjonstesten avviser feil også i siste av de 18 månedene.

**HIT_CLOSE 001 avslått.** Kilde `c358e2173`. Se `post_hit_hit_close`,
`hit_close_gate` og `hit_close_evidence`. Ingen aktiv eller klargjort
jobb. Ingen endring i IREAD-modellen eller utvalget.

Samme 16 248 oppfølgingstidspunkter og samme 9 644 entydige nye
førstetreff som IRECHECK. Prognose om fortsettelse når flertallet
av de opprinnelige nivåene fortsatt var passert eller lik sluttkurs
ved treffet. Ellers skifte. Lik fordeling teller som bom.
Én observasjon per tidspunkt. Ingen tilpasning.

| Senere TRAIN | Treff med sluttkurs | Enkel fortsettelse | Fryst | Uavgjort |
| --- | ---: | ---: | ---: | ---: |
| 2022 | 1 501 av 3 199 | 1 661 | 1 623 | 190 |
| 2023 | 1 435 av 3 095 | 1 556 | 1 567 | 201 |
| 2024 | 1 570 av 3 350 | 1 738 | 1 732 | 195 |
| Samlet | 4 506 av 9 644 | 4 955 | 4 922 | 586 |

Mot fortsettelse −4,66 prosentpoeng [−5,99, −3,23] samlet og
−5,01 [−7,62, −2,74] i 2024. På samme rader mot siste time
4 490 mot 4 904 av 9 611. Selv på radene med klart flertall
4 506 mot 4 655. 2 518 riktige skifter, 1 988 riktige fortsettelser.
Etter OPP var det 51,23 % fortsettelse når grensen holdt og
51,18 % ved retur innenfor. Etter NED henholdsvis 51,44 % og
51,67 %. I 2024 var forskjellene −3,27 og +3,47 prosentpoeng.
Fortegnene var motsatt i 2023. AUC samlet 0,5015 og 0,4977.
24 stopp. Ingen manglende hovedmål.

**Avvik ved flertallskorreksjon.** Ved 600 Holm-tester må laveste
p-verdi kunne bli høyst 0,05/600. Med ett tillegg i teller og nevner
og 10 000 trekk ble lavest mulige justerte verdi 0,059994.
31 av 243 målbare tester traff gulvet. De andre 357 av 600 manglet
dekning og beholdes i familien. Null utslag kunne derfor ikke
frikjenne noen gruppe. Hovedavslaget er uavhengig av denne feilen.

13 fokuserte tester. Windows-vedlikehold sperret to kontroller før
plan. Ny hel kontroll besto på oppstart 115. Én CLAIM, 23 innganger,
27,9 s måling. SOURCE 531 og FINAL 5 gjenlest på samme disk.
Alle tidligere skårer, klokker, 18 måneder og 50 grupper avstemt.
Samme gamle TRAIN-kilde og datogrenser som IRECHECK nedenfor.
Ingen DEV, TEST, handel eller økonomisk konklusjon.

**IRECHECK 001 avslått.** Kilde `a6cf5c916`. Ingen aktiv eller
klargjort jobb. Se `post_hit_irecheck`, `irecheck_gate` og
`irecheck_evidence`. Gjenbruk de nye tidspunktene til kontroll av
mulige årsaker. Ingen skalering eller relansering.

Den tidligere partellingen krevde at hele den opprinnelige timen
var observert. Det var gyldig for etterkontroll av to treff, men
ville brukt senere informasjon til å velge tidspunktet for en ny
prognose. Nå avgjør kun de 12 siste sammenhengende M5-intervallene
om en tidligere grense treffes for første gang ved denne slutten.
Egen sluttkurs og 0,75 av lukket H1-ATR14 ved hver opprinnelse.
Uavhengig søk framover og bakover ga samme tellere. På komplette
timer samsvarte første tid og side med opprinnelig fasit.

106 901 senere M5-tidspunkter. 41 929 førstetreff fra tidligere
startpunkter, inkludert 114 før senere hull i opprinnelig time.
16 329 forskjellige sluttidspunkt. 53 med samtidig treff og 28 med
motstridende sider er uavklarte. Flere treff samme vei telte én
gang. 16 248 entydige tidspunkter fikk egen prognose med ny time
og egen skala. Av de nye timene var 85 ufullstendige, 6 464 uten
treff og 55 med begge sider først. Retningsmålet gjelder resten.

| Senere TRAIN | Entydig neste | Fryst riktig | Fortsettelse riktig | OPP-valg | Faktisk OPP | Brier fryst / tidligere sidegrunnrate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022 | 3 199 | 1 623 | 1 661 | 40,86 % | 49,80 % | 0,250221 / 0,249638 |
| 2023 | 3 095 | 1 567 | 1 556 | 31,31 % | 49,47 % | 0,251380 / 0,250884 |
| 2024 | 3 350 | 1 732 | 1 738 | 54,99 % | 49,91 % | 0,249683 / 0,249787 |
| Samlet | 9 644 | 4 922 | 4 955 | 42,70 % | 49,73 % | 0,250406 / 0,250089 |

Fryst traff 1 844 av 4 689 skifter og 3 078 av 4 955 fortsettelser.
I 2024 ga 93 ekstra OPP-treff samtidig 99 færre NED-treff enn
fortsettelse. Trefforskjell samlet −0,34 prosentpoeng, 95 % intervall
[−1,51, +1,02]. Mot siste times fortegn 4 905 mot 4 904 på 9 611
felles tidspunkt. I 2024 1 727 mot 1 738 av 3 343. Ingen sikker gevinst.

AUC etter OPP og NED samlet 0,5161 og 0,5054, i 2024 0,5116 og
0,5213. Alle fire intervaller dekker 0,5. Kun 7 av 18 måneder med
lavere Brier enn tidligere grunnrate gitt observert side. Samlet
loggtap 0,693967 mot 0,693328. Ingen av de 17 stoppene skyldes tynn
hoveddekning. 162 av 400 gruppetester kunne beregnes, ingen sikker
forverring etter Holm. Resten er uavklart. Største trefftap mot
fortsettelse blant dekkede grupper i 2024 var 4,45 prosentpoeng ved
lav volatilitet (877). Samlet 3,14 i MTF DUUUU (541).

25 tester. NetWatchdog sperret en vertskontroll før reservasjon.
Etter naturlig avslutning besto full kontroll. Én felles reservasjon,
én ordinær omstart fra Windows 114, verifisert 115 med ny WSL,
kilde og arkiver. Én CLAIM, 23 innganger, null vektoppdateringer,
27,5 s måling, returkode 0. SOURCE 524 og FINAL 5 på samme disk.
Siste mulige M5-utstedelse i kilden 30.12.2024 kl. 23.55 UTC,
time moden 31.12 kl. 00.55, 24 timer modne kl. 23.55. Henholdsvis
724, 724 og 723 hele dager ved kontrollen. Ingen nyere bekreftelse,
DEV, TEST, handel eller økonomisk konklusjon.

**IREAD_SIGN 001 avslått.** Kilde `b227e0cfd`. Ingen aktiv eller
klargjort jobb. Begge engangsplaner er lukket. Se `post_hit_iread_sign`,
`iread_sign_gate` og `iread_sign_evidence`. Ikke velg én retning i ettertid.

Kontrollens 128 fryste sekvensverdier og lagrede IREAD-vekter ga
samme antall treff, sidevalg og likheter i alle 18 måneder. Årsfasit,
par og ulike oppfølgingstidspunkter stemte. Sannsynlighetsmål og AUC
stemte innen 1e−12. Ingen trening. 41 637 entydige førstetreff, 443
uten full historikk. Av 41 194 med foregående time hadde 31 null
endring. De teller som bom for fortegnet og egen gruppe ved rangering.

| TRAIN juli–desember | AUC etter oppgang | AUC etter nedgang | Fryst mot fortegn, ekstra treff |
| --- | ---: | ---: | ---: |
| 2022 | 0,4872 | 0,5272 | −279 |
| 2023 | 0,4973 | 0,4923 | −15 |
| 2024 | 0,4946 | 0,5357 | +66 |
| Samlet | 0,4954 | 0,5191 | −228 |

AUC for OPP først. Samlet 95 % intervall etter oppgang 0,4799–0,5102,
etter nedgang 0,5015–0,5325. I 2024 henholdsvis 0,4727–0,5175 og
0,5027–0,5596. Begge skulle være over 0,5 samtidig og begge punktmål
over 0,5 i minst ett tidligere år. 10 000 trekk av fireukersblokker
innen år. Alle hovedmål kunne estimeres. Ni krav sviktet.

Fryst 20 812 mot 21 040 treff. Forskjell −0,55 prosentpoeng
(95 % fra −1,82 til +0,48). I 2024 +0,47 (−1,73 til +2,07).
Ved skifte traff den fryste begge ganger i 1 040 av 12 178 par
mot 109 for fortegnet. Ved fortsettelse 5 662 av 13 172 mot 6 838.
Par kan dele oppfølgingstidspunkt. Skifte og fortsettelse avgjøres
av senere utfall og kan ikke brukes til å velge innganger.
Ingen uavhengig bekreftelse eller økonomisk konklusjon.
Fem fokuserte tester, full vertskontroll, 23 innganger, 27,5 s
måling, returkode 0. SOURCE 507 og FINAL 5 verifisert på samme disk.

**IREAD 001 avslått.** Kilde `a0bf8ef05`, 25.12.2026 UTC.
Engangsplanen er brukt. Ingen aktiv eller klargjort jobb.
Se `post_hit_iread`, `iread_gate` og `iread_evidence`.
Ingen videre tilpasning av denne varianten.

Ved hver M5-slutt vurderte vi første side som traff 0,75 av siste
lukkede H1-ATR14 innen neste time. Samme logistiske modell,
tidligere grunnrate, standardisering på tilpasningsradene og tolv
Newton-steg. Kontroll med 128 fryste sekvensverdier fra CLOCK_GRAD
002. Forsøk med 1 350 direkte indikatorverdier etter koding av
kategorier og fjerning av identiske aliaser. Ulik bredde og historikk
gjør at forskjellen ikke kan tilskrives én bestemt del av nettverket.

Hvert år hadde egen tilpasning. Alle læringsutfall var modne før juli
med 24 timers margin fra utstedelse. 105 055 tidligere tidspunkter,
552 utelatt ved skillet, 106 901 senere. 4 684 ufullstendige timer,
60 402 uten treff og 178 med begge først i samme stolpe ble holdt
utenfor det betingede retningsmålet. Ingen lik skår i de to armene.

| TRAIN | Entydige | Direkte treff | Fryst treff | Valgt OPP direkte | Faktisk OPP | Fanget OPP / NED direkte |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tilpasning 2022–24 | 40 945 | 71,45 % | 55,27 % | | | |
| Juli–des. 2022 | 14 067 | 48,22 % | 49,76 % | 35,01 % | 50,14 % | 33,28 / 63,24 % |
| Juli–des. 2023 | 13 286 | 49,89 % | 50,24 % | 28,43 % | 49,39 % | 28,06 / 71,21 % |
| Juli–des. 2024 | 14 284 | 49,33 % | 51,48 % | 27,46 % | 50,55 % | 27,05 / 72,12 % |
| Senere samlet | 41 637 | 49,14 % | 50,50 % | 30,32 % | 50,04 % | 29,47 / 68,83 % |

Direkte 20 459 riktige mot 21 028 fryst. AUC 0,494 mot 0,510.
I 2024 var AUC 0,496 mot 0,520. Fryst fanget 56,29 % OPP og 46,55 %
NED i 2024. På 41 194 med kjent foregående time fikk direkte 20 250,
fryst 20 812 og timens fortegn 21 040. I 2024 var tallene 6 983,
7 288 og 7 222 av 14 147. To riktige ved vending i 2024 ga 352, 125
og 44 av 4 054. Ved fortsettelse fikk de 1 985, 2 285 og 2 387 av
4 560. Parene overlapper og bygger på en ny vurdering ved M5-slutt.

Direkte ga høyere Brier enn både fryst og tidligere grunnrate i
alle 18 måneder. Samlet 0,277881 mot 0,250776 og 0,250046. Forskjell
direkte minus fryst +0,027105 med paret 95 % intervall
[+0,022895, +0,032043]. Loggtap 0,757431 mot 0,694710 og 0,693239.
10 000 trekk av fireukersblokker innen år. 91 forverringer etter
Holm-korreksjon i en familie på 400 sammenligninger. 212 kunne
estimeres. Ingen manglende hovedpaneler.

**Etterkontroll uten ny tilpasning.** La p være direkte OPP-prognose,
b tidligere grunnrate og y fasit. For b + a(p − b) er Brier-endringen
mot b lik a² E[(p − b)²] − 2a E[(p − b)(y − b)]. Siste forventning
var −0,001998, −0,000063 og −0,000400. Enhver fast positiv vekt på
direkte prognose gir dermed høyere Brier enn grunnraten i hvert av
de tre senere halvårene. En ren demping mot grunnraten løser ikke dette.
Ingen vekt ble valgt. Årstallene er avstemt mot månedsrapportene.

Alle 212 508 akser, maskene og årsfasitene stemte med kontrollene.
Alle 40 kombinasjoner av familie og tidsramme og de fire tekniske
D1-feltene hadde aktive vekter hvert år. 20, 22 og 21 direkte kolonner
var konstante på læringsradene med null vekt. Vektene varierte mye
mellom år. Ved gjenlesing endret JSON sorteringen av 5D og 20D i listen
over aktive felt. Låst rapporten til kolonneindeks og lagt til en
regresjonstest etter lukking. Alle vekter og skårer er uendret.

28 fokuserte tester før start. Aktiv Windows Update og deretter
WMI-tjenesten stengte hver sin vertskontroll til de avsluttet.
Første sensorforespørsel fikk tidsavbrudd før trenerstart og CLAIM.
Bruk `scripts/gx1_passage_telemetry_ready.py` før forhåndskontrollen.
Begge signerte svar tok 0,566 s. Alle grenser uendret. Én CLAIM,
72 oppdateringer av avlesningene, ingen endring i sekvensmodellen.
90,0 s. Returkode 0 for trener, vakt og arkivering. SOURCE 514,
FINAL 11 på samme disk. Alle 24 tabeller i kontrollpunktet lest igjen.

Utviklingsdata på TRAIN. Siste prognose 30.12.2024 kl. 23.55 UTC,
timevindu fram til 31.12 kl. 00.55, siste modne 24-timersutfall
kl. 23.55 UTC. Henholdsvis 724, 724 og 723 hele dager gamle ved
målingen. Ingen DEV, TEST, handel eller bekreftet økonomisk verdi.

**25.12 UTC. H1T75F23R 001 fullført og lukket.** Kilde `2cf851f89`.
TERMINAL og maskinvakt ga returkode 0 etter 10 513,2 s trening.
Starteren var avsluttet uten FINAL ved overtakelsen. Arkiveieren
fullførte FINAL separat mens policy og kilde fortsatt var fryst.
SOURCE 506 og FINAL 13 medlemmer ble lest tilbake på samme disk.
Se `post_hit_h1t75f23r` og `h1t75f23r_evidence`.

| TRAIN før | Steg per arm | Radbesøk per arm | OPP først | NED først | Maskert |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2022 | 276 | 70 590 | 13 094 | 14 089 | 43 407 |
| 2023 | 554 | 141 736 | 26 957 | 28 261 | 86 518 |

1 660 oppdateringer. Ingen avvik fra F22R og F23R i tap, støtte
eller oppdateringsmålinger på de 830 kontrollstegene. Alle tre
årskontrollpunktene ble lest på nytt. Vekter, AdamW og tilfeldig
tilstand i den opprinnelige kontrollen stemte eksakt. Minst 25
entydige treff per gruppe. Gradient fra nytt mål til delt tilstand
fra steg to, direkte kontakt med alle 16 grupper på steg tre.

**H1T75F24R 001 fullført og lukket.** Kilde `c781d6b50`. Ny start
fra INITIAL før 2024. 831 steg og 212 420 radbesøk per arm. 40 279 OPP
først, 41 867 NED først og 130 274 maskerte. Minst åtte entydige per
gruppe. Samme gradientkontroller bestått. Alle steg samsvarte med
F24R og alle tre årsgrenser ble kontrollert på nytt fra fil. Trener,
maskinvakt og arkivering ga returkode 0. SOURCE 505, FINAL 13.
10 444,9 s trening. Se `post_hit_h1t75f24r` og `h1t75f24r_evidence`.

**Første retning ved 0,75 H1-ATR. Avslått for oppskalering.**
H1_T75_FIRST_SCORE 001, kilde `88f37593a`. Begge treningene og den
fryste målingen er lukket. Se `post_hit_h1_t75_first_score` og
`h1_t75_first_score_evidence`. Ingen relansering eller videre tilpasning av denne kandidaten.

Seks sluttmodeller ga 212 508 prognosetidspunkter i senere TRAIN-år
brukt i utviklingen. Samme 82 796 entydige første treff i neste time
som ved lik start. 9 321 ufullstendige timer, 120 064 uten treff og
327 med begge først i samme M5 ligger utenfor denne retningsmålingen.
Ved 4 374 treff i begge retninger på ulike stolper teller første side.
Siste prognose 30.12.2024 kl. 23.55 UTC. Timevinduet endte 31.12
kl. 00.55, siste 24-timersutfall kl. 23.55 UTC. Henholdsvis 724, 724
og 723 hele dager gamle ved målingen 25.12.2026.

| TRAIN | Faktisk OPP | Valgt OPP | Fanget OPP | Fanget NED | Treff | Frakoblet | Lik start¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022 | 49,37 % | 14,33 % | 14,45 % | 85,79 % | 50,57 % | 50,57 % | 50,63 % |
| 2023 | 49,47 % | 63,54 % | 64,62 % | 37,51 % | 50,92 % | 50,91 % | 50,45 % |
| 2024 | 50,52 % | 38,31 % | 39,50 % | 62,90 % | 51,08 % | 51,00 % | 51,64 % |
| Samlet | 49,79 % | 38,43 % | 39,24 % | 62,38 % | 50,86 % | 50,83 % | 50,91 % |

¹ Differansen mellom to berøringsprognoser fra H1_T75_EQUAL_SCORE.
42 107 riktige mot 42 083 frakoblet og 42 152 ved lik start.
Forskjell mot lik start −0,054 prosentpoeng med paret 95 % intervall
[−0,549, +0,485]. I 2024 ga 810 flere riktige OPP og 966 færre
riktige NED et tap på 156. På 81 905 med kjent foregående time fikk
vi 41 657 mot 41 968 med dens fortegn, −0,380 prosentpoeng
[−1,702, +0,779]. I 2024 fikk vi 14 139 mot 14 330 av 27 677
(51,09 mot 51,78 %). 54 uendrede timekurser ga bom, 14 i 2024.
Ingen lik skår i de nye armene. 10 000 parede trekk av fireukersblokker.

Færre OPP-valg enn faktiske OPP i alle 12 måneder i 2022, én i
2023 og elleve i 2024. Årsspredning 49,21 prosentpoeng i valg mot
1,15 i fasit. AUC 0,487, 0,516 og 0,519. I 2024 var gjennomsnittlig
OPP-sannsynlighet 49,28 %, mens bare 38,31 % fikk OPP som førstevalg.
Gjennomsnittlig absolutt månedsavvik 12,43 mot 12,13 prosentpoeng
frakoblet. Samlet Brier 0,249928 mot 0,249951 og tidligere grunnrate
0,250106. Loggtap 0,693004 mot 0,693049 og 0,693359. Alle fire øvre
95 %-grenser for forskjellene var positive. Høyere Brier etter fall
og 312 færre riktige på det opprinnelige retningsmålet, 215 færre
i 2024. Ti forverringer etter Holm-korreksjon på 1 000 sammenligninger.

| Begge riktige | Antall par | Ny | Lik start | Siste time |
| --- | ---: | ---: | ---: | ---: |
| Vending | 24 078 | 2 598 | 798 | 186 |
| Fortsettelse | 26 481 | 10 615 | 12 751 | 13 728 |
| Vending 2024 | 7 919 | 320 | 204 | 65 |
| Fortsettelse 2024 | 9 033 | 4 289 | 4 534 | 4 834 |

Ny vurdering ved M5-slutt etter treff har egen neste time. 9 042
og 9 763 ulike nye tidspunkter ved vending og fortsettelse. Parene
overlapper og deles etter fasit. I 2024 kostet NED fulgt av NED
448 riktige mot lik start. OPP fulgt av OPP ga 203 flere.
Ingen handelsregel eller dokumentert økonomisk verdi.

TERMINAL og maskinvakt ga returkode 0. 1 676 modellkall på 1 034,8 s,
ingen oppdateringer. To utfyllinger av hver kort sluttgruppe ga samme
betingede skår. Første arkivkall manglet lesetilgang til NPZ. Bandt
kun de tre prognosefilene til kontrollsummene i RESULT og fullførte
FINAL under uendret policy og kilde. Ingen relansering. SOURCE 525 og
FINAL 13 medlemmer. Kontrollerte alle lagrede tabeller, tidsakser,
36 måneder, 50 grupper og beslutningen på nytt. Ingen DEV eller TEST.

Windows-oppstart 115 er bekreftet 25.12 kl. 06.49.07 UTC. Neste
ordinære omstart tidligst 26.12 kl. 06.49.09 UTC ved trygg jobbgrense
hvis dette fortsatt er siste fysiske oppstart.

**Tidligere kontroll av radfordelingen.** Behold de kronologiske referansene.
Den spredte radfordelingen besto sekvenskontroll, WARM og COLD.
Én epoke på hver av tre delinger ga 1 428 færre riktige på 203 026
senere TRAIN-par og høyere Brier i 34 av 36 måneder. Fordelingen er
forkastet for videre trening.

**Mål presisert 23. desember.** Ved hver ny lukket, kvalifisert M5
skal GX1 anslå oppgang og nedgang de neste 60 minuttene fra denne
sluttkursen. Prioriter første time fra nå. Kl. 10.00 vurderer vi
fram til 11.00, kl. 10.05 fram til 11.05 osv. En oppgang fra 100 til
105 og retur til 100 gir to bevegelser. Den første vurderingen ser
oppgangen fra 100. En ny vurdering ved 105 kan fange nedgangen.
Mål også vending fra løpende topp og bunn uten å forutsette at vi
kunne handlet der. Bevar første side, tid, motbevegelse, alle fem
tidsrammer og 288 horisonter. Ingen fast holdetid. Behold D1-trender
over flere dager. Flerdagersprognoser krever egen validering.

**Lik start ved 0,75 H1-ATR. Stopp for oppskalering.**
H1_T75_EQUAL_SCORE 001, kilde `bf6298bea`, SOURCE 507, FINAL 13.
52 tester. Seks fryste modeller, 1 670 modellkall på 1 030,0 s.
Ingen vektoppdatering. 212 508 M5-tidspunkter, 9 321 ufullstendige
timer. Av 203 187 komplette timer hadde 83 123 minst ett treff
(40,91 % mot 24,96 % ved 1,00). Begge grenser ble nådd i 4 701
timer. 327 hadde uavklart første side. I 120 064 timer ble ingen
grense nådd. Lokal FLAT måles separat.

Treffprosenten nedenfor gjelder kun 82 796 entydige første treff.
Vi rangerer med differansen mellom to sannsynligheter for berøring.
Den er ingen sannsynlighet for første retning. Senere TRAIN-år
brukt i utviklingen. Alle summer stemte mot de 36 månedene.

| År | Faktisk OPP | Valgt OPP | Andel OPP fanget | Andel NED fanget | Treff | Ny kontroll |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022 | 49,37 % | 0,00 % | 0,00 % | 100,00 % | 50,63 % | 50,77 % |
| 2023 | 49,47 % | 65,25 % | 65,87 % | 35,36 % | 50,45 % | 50,33 % |
| 2024 | 50,52 % | 31,96 % | 33,76 % | 69,89 % | 51,64 % | 51,66 % |
| Samlet | 49,79 % | 32,01 % | 32,84 % | 68,83 % | 50,91 % | 50,93 % |

42 152 riktige mot 42 017 i H1_T75_SCORE 002. På identiske rader
ble 1 094 feil rettet og 959 nye feil innført. Paret differanse
+0,163 prosentpoeng, 95 % intervall +0,038 til +0,273 med blokker
på fire uker innen år. OPP-avviket gikk fra −19,48 til −17,79
prosentpoeng. Ny frakoblet kontroll traff 42 166, sju flere i 2024
og 14 flere samlet. Ved ny vurdering da første treff var observert,
traff forsøket begge retninger på 829 av 24 308 forløp med motsatt
første treff, mot 1 756 i ny kontroll. Overlappende, valgt med fasit
og kun beskrivende. Ingen målt handelsverdi.

UNRESOLVED. Ingen OPP-valg på de 27 928 entydige tilfellene i
2022, hvorav 13 789 OPP. Lik start var utilstrekkelig. 99,47 %
av samlet forbedring i gjennomsnittlig Brier mot ny kontroll kom
fra aktivitetsleddet. Begge øvre 95 %-grenser for retningsbidrag
var positive. Kalibrering, månedlig skjevhet og opprinnelige mål
sviktet også. Seks forverringer etter Holm. Se
`post_hit_h1_t75_equal_score`. Ingen flere epoker for forsøket.

**Retning sammenlignet med siste time.** H1_T75_SEMIVAR 001, kilde
`f58f91562`, SOURCE 481, FINAL 5. Seks tester, 22 kontrollerte
innganger, 27,9 s. Ingen nye modellkall eller vektoppdateringer.
Vi delte forskjellen mellom kvadratsummene av positive og negative
loggavkastninger på samlet kvadratsum. Vi krevde tolv sammenhengende
lukkede M5-intervaller fram til vurderingen. 9 332 av
212 508 tidspunkter manglet slik historikk, hvorav 891 entydige
førstetreff. Ingen rad hadde null variasjon i en komplett historikk.

Samme 0,75 H1-ATR og samme entydige førstetreff i hver kolonne.
Timens retning følger fortegnet på siste times nettoavkastning.
54 like sluttkurser teller som bom. Alle 36 månedssummer stemte.

| Senere TRAIN | Antall | Modell | Timens retning | Semivarians | Faktisk OPP | Modell valgte OPP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022 | 27 616 | 50,66 % | 51,14 % | 50,80 % | 49,34 % | 0,00 % |
| 2023 | 26 612 | 50,31 % | 50,79 % | 50,95 % | 49,41 % | 65,10 % |
| 2024 | 27 677 | 51,70 % | 51,78 % | 51,45 % | 50,54 % | 31,78 % |
| Samlet | 81 905 | 50,90 % | 51,24 % | 51,07 % | 49,77 % | 31,89 % |

I 2024 fanget modellen 33,65 % av OPP og 70,13 % av NED, mot
52,50 % og 51,04 % for timens retning. Sistnevnte ga 22 flere
riktige i 2024 og 282 flere samlet. Forskjellens usikkerhet er
uavklart. Overlappende vinduer i gjenbrukte utviklingsår.

**FAIL.** Etter kontroll for timens nettoavkastning, samlet
kvadratsum, siste lukkede D1 DI-differanse og fryst modellskår
skiftet bidraget fra semivarians fortegn mellom år. Partiell
korrelasjon med første retning var +0,0061 [−0,0113, +0,0219]
og med OPP-treff minus NED-treff på 193 864 komplette timer
−0,0020 [−0,0138, +0,0086]. Også i 2024 omfattet begge
95 %-intervallene null. 10 000 felles trekk av fireukersblokker innen
år. Behold funnet i `post_hit_h1_t75_semivar`. Ingen innføring
eller tilpasning av dette målet.

**To M5-vurderinger.** H1_T75_TURNS 001, kilde `a7ae9caad`,
SOURCE 488, FINAL 5. Sju tester og 27,5 s uten modellkall. Ved
første treff brukte vi den fryste prognosen ved M5-slutt derfra
med sin egen neste time. Begge tidspunkter krever hel historikk.
Rå par stemte med H1_T75_EQUAL_SCORE. Av 81 905 entydige første
treff manglet 31 346 en entydig neste retning. 24 078 par med
vending fordelte seg på 9 042 ulike nye tidspunkter. Resterende
26 481 fortsatte samme vei. Parene overlapper og er valgt med
fasit. Ingen påstand om uavhengige handler.

| TRAIN | Begge ved vending, GX1 / siste time | Begge ved fortsettelse, GX1 / siste time | Forskjell førstetreff i prosentpoeng [95 %] |
| --- | ---: | ---: | ---: |
| 2022 | 0 / 41 av 8 283 | 4 492 / 4 387 av 8 842 | −0,48 [−2,38, +1,69] |
| 2023 | 594 / 80 av 7 876 | 3 725 / 4 507 av 8 606 | −0,48 [−2,86, +1,66] |
| 2024 | 204 / 65 av 7 919 | 4 534 / 4 834 av 9 033 | −0,08 [−2,29, +1,40] |
| Samlet | 798 / 186 av 24 078 | 12 751 / 13 728 av 26 481 | −0,34 [−1,65, +0,76] |

FAIL. 10 000 felles trekk av fireukersblokker innen år, tilordnet
første vurdering. For begge riktige ved vending i 2024 var
forskjellen +1,76 [+1,10, +2,54] prosentpoeng. Ved fortsettelse
−3,32 [−6,98, −0,63]. Begge retninger ble fanget i 131 av 3 720
OPP→NED og 73 av 4 199 NED→OPP. Ingen OPP fanget i 2022. Alle
36 måneder og 50 grupper ble avstemt. Svakeste gruppe med støtte
for begge førstevalg i 2024 var `mtf_UUDDU`, 718 mot 764 av 1 497.
Beskrivende. Se `post_hit_h1_t75_turns`.

**Retning som eget mål.** I 4 374 av de 82 796 entydige timene
traff begge grenser i ulike stolper. De to marginale målene gir
[1, 1] ved begge rekkefølger. Behold disse prognosene separat.
Direkte første retning ved 1,00 ga tidligere 83 færre riktige
enn kontrollen. En annen avstand må måles med samme kontroll.

**Fasit for første retning ved 0,75.** H1_T75_FIRST 001, kilde
`82703d55b`. SOURCE 523, FINAL 6. Seks tester og 27,6 s.
Gjenbrukt H1_PREFIX med ny avstand. Rekkefølgen fra rå topper
og bunner, H1_T75-fasiten, den opprinnelige dekningen, tidsaksene,
halene og innlest resultat stemte. Samtidig første treff, ingen
treff og ufullstendige timer bidrar kun med null i dette tapet.
Ingen modellkall eller vektoppdateringer.

| Før år | Besøk | OPP først | NED først | Maskert | Grupper | Uten treff / kun én side |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022 | 70 590 | 13 094 | 14 089 | 43 407 | 276 | 0 / 0 |
| 2023 | 141 736 | 26 957 | 28 261 | 86 518 | 554 | 0 / 0 |
| 2024 | 212 420 | 40 279 | 41 867 | 130 274 | 831 | 0 / 1 |

4 449 ordnede dobbelttreff beholdt riktig første side i største
TRAIN-deling. 82 146 entydige mot 50 015 ved 1,00. Før 2022
ble 265 rader utelatt for modning. Tidligere grunnrate beregnet
på nytt per deling. Alle 424 746 besøk med nevner 256 stemte mot
analytisk tap, største gradientavvik 4,34 × 10⁻¹⁹. TARGET_ONLY.
Se `post_hit_h1_t75_first`. Disse treningsradene er forskjellige
fra de senere måleradene ovenfor.

**Fryst modellkontroll.** H1_T75_FIRST_INITIAL 001, kilde
`e0d09fd17`. SOURCE 496, FINAL 10. 19 tester, 1 664 modellkall
på 876,5 s. Alle 424 746 besøk og 1 661 grupper avstemt mot
H1_INITIAL og de tre gamle kronologiske kontrollene. Opprinnelige
utganger, skjulte verdier, tap, vekter og tilfeldig tilstand var
uendret. Alle fem tidsrammer og åtte familier hadde kontakt.

Tolv gradientprøver, største avvik 4,30 × 10⁻⁸. Minst åtte
entydige treff i hver gruppe. I delingen før 2024 var siste gruppe
i 2023 på 28 rader, 20 maskerte og 8 NED. Ingen tomme grupper.
Den nye vekten starter på null, slik at gradient til delt tilstand
først kan oppstå etter én oppdatering. INITIAL_ONLY. Se
`post_hit_h1_t75_first_initial`.

**Kontrollert oppdatering og gjenopptak bestått.** H1T75FW 001 og
H1T75FC 001, kilde `ecdc7869d`. WARM 504/13, COLD 507/10 verifiserte
medlemmer i SOURCE/FINAL. WARM 275,0 s, 24 oppdateringer fra tre
startpunkter med to armer. På steg tre fikk alle 16 grupper direkte
gradient i alle tre forsøk. COLD 171,7 s. Ny prosess gjenskapte
alle 12 oppdateringer etter steg to nøyaktig, også AdamW og
tilfeldighetstilstand. Ingen vekter herfra brukes videre.

**Avvik ved gradientmåling.** H1_T75_EQUAL_PATHS 001, kilde
`83c38304a`, SOURCE 481, FINAL 10. 16 tester, 36 modellkall på
68,5 s. Alle fem logitavvikene ble gjenskapt ved å bytte PyTorchs
beregningsmåte for oppmerksomhet. Ved samme regnemåte og størrelse
32 var resultatene identiske med og uten gradientsporing. Størrelse
alene ga maksimalt avvik 2,38 × 10⁻⁷. Ingen retningsskifter i disse
prøvene. Behold ordinær beregning ved 256 og mål gradientkontroller
mot tilsvarende regnemåte. Den tidligere grensen er uendret.

Ved ordinær beregning ble ett encoderresultat om gangen byttet med
et resultat fra minst sju dager tidligere. Alle 864 bytter endret
den aktuelle interne verdien. Hver av de 48 veiene i hver av de
seks modellene endret begge logiter og differansen på minst én av
tre prøver per mål. Urørte kopier og kontrollrader stemte eksakt.
`SENSITIVITY_ONLY`. Ingen konklusjon om retningsevne eller nytte.

**Fryst diagnose av NED.** H1_T75_EQUAL_PROBE 001, kilde
`059d93cfa`. SOURCE 475, FINAL 10, 20 tester og 69,4 s.
Begge armer, alle 212 508 tidspunkter, uten fasit. For modellen
med delt representasjon var OPP minus NED negativ i samtlige
70 881 vurderinger i 2022. Grunnrateforskjell 0, lært konstant
−0,001285. Projeksjonen fra felles tilstand alene var fra
−0,117405 til −0,003576. Selv uten konstanten pekte alle NED.
Kontrollens projeksjon var positiv på 1 961 vurderinger.
Korrelasjonen mellom de to rå logitene var 0,99989 i 2022,
0,99500 i 2023 og 0,99376 i 2024 for delt representasjon.

De 18 gjentatte vurderingene ved størrelse 256 stemte eksakt
med lagrede verdier og ved andre naboer. Alle tre gradientmål
hadde kontakt i hver av 48 encoderutganger per modell,
1 795 aktive numeriske kanaler og observerte koder på prøvene.
Uendrede retningsvalg, men fem gradientberegninger med størrelse
32 avvek mer enn 0,00001 i logit. Maksimalt avvik 0,00002146.
UNRESOLVED. Se `post_hit_h1_t75_equal_probe`.

**H1T75EQ24R 001.** Kilde `c6eed6f43`. SOURCE 496, FINAL 13.
Én epoke før 2024. Alle 831 steg og 212 420 besøk per arm,
1 662 oppdateringer på 10 475,6 s. Kronologisk kontroll stemte
ved hvert steg og alle tre årsgrenser. Begge treffutganger ble
oppdatert.

**H1T75EQ23R 001.** Kilde `27b9b5ce8`. SOURCE 497, FINAL 13.
Én epoke før 2022 og 2023. Alle 830 steg og 212 326 besøk per arm,
1 660 oppdateringer totalt på 10 574,0 s. Alle tre årsgrenser og
kontrolltilstander bekreftet. Begge treffutganger ble oppdatert.

**Krav brukt i prøven.** `h1_t75_equal_fit_gate` beholdt alle
krav ved 0,75. Prøven krevde også lavere absolutt skjevhet og høyere
vanlig og balansert treffprosent enn H1_T75_SCORE 002 med delt
representasjon, samlet og i 2024. Vanlig treffprosent skulle
slå ny frakoblet kontroll. Gamle prognoser ble bevart.
Ingen terskelsøk, uttak av grupper eller flere epoker ved svikt.

**WARM og COLD.** Kilde `5c08d9f0c`. H1T75EQW 001 fullførte alle
24 oppdateringer på 271,7 s. SOURCE 495, FINAL 13. Begge sider
ble oppdatert, alle 16 grupper per deling hadde kontakt ved steg
tre, minste norm 1,49 × 10⁻⁹. H1T75EQC 001 fra steg to gjenskapte
alle 12 oppdateringer og sluttverdier nøyaktig på 168,1 s.
SOURCE 498, FINAL 10. Kun mekanisk kontroll.

**Lik start.** H1_T75_EQUAL_INITIAL 001, kilde `5757f2cd7`,
SOURCE 491, FINAL 10, 878,4 s. 122 tester. Én endring ved 0,75
H1-ATR. De to faste logitene gir samme sannsynlighet ved start.
Før 2022 var den 21,3515 %, før 2023 21,5310 % og før 2024
21,4638 %. Som ventet steg feilen mot de faktiske treningsratene
litt før læring. Alle 424 746 besøk, 1 661 grupper, mål, masker,
opprinnelige sammenligninger, fem tidsrammer og åtte familier
stemte. Største gradientavvik ved tolv endepunkter var 1,7511 × 10⁻⁸.
Ingen oppdateringer. Se `post_hit_h1_t75_equal_initial`.

**Klokkekontroll.** Før WARM avvek LastBootUpTime fra opprinnelig
måling. Kernel-General 12, post 25433, oppstart 114 kl. 06.17.20,5
UTC. Kernel-General 1, post 25650 og 25653, endret Windows-klokken
kl. 10.46 UTC med −1,0008642 og +0,0022059 s. Etter avkorting til
mikrosekunder er 06.17.19,501341 eksakt lik den verifiserte
INITIAL-observasjonen. Samme hendelses-ID og tid, fysisk ID og
WSL-ID. EQ bruker bare denne kontrollerte overgangen og krever
eksakt fersk identitet. Døgnregelen og øvrige vakter er uendret.
22 tester besto før WARM. Ingen ny fysisk omstart.

**Fast beregningsstørrelse.** H1_T75_REPLAY 003, kilde `113d227a4`,
SOURCE 486, FINAL 10, 60 modellkall på 80,1 s. Uavgjort i kontrollen
for 2024 ble gjenskapt med opprinnelig beregning av én rad. Med
256 rader var alle 24 kontrollpar identiske ved endret naboinnhold.
Alle seks grensetilfeller stemte eksakt. Ingen av de 568 prognosene
i korte sluttgrupper skiftet fortegn. Maksimalt logitavvik der var
4,77 × 10⁻⁷. Bruk fast størrelse for senere beregning av de to
treffsannsynlighetene. Fyll ledige plasser med første inndatarad
etter uttrekk og fjern utfyllingen før måling. Uavgjort telles
fortsatt som bom. Ingen endring av tidligere målinger eller av
gradientdiagnosen. Se `post_hit_h1_t75_replay_003`.

### Ny vurdering av én M5-rad

H1_T75_REPLAY 002, kilde `a3207f706`, SOURCE 481, FINAL 10.
Fem tester og 54 modellkall på 72,7 s. Samme ti inngangsfiler
og seks modeller. Ingen gradienter, utfallsdata eller endring i
vektene. Første, midterste og siste utstedelse per modell samt
minste absolutte forskjell per modell valgt uten fasit.

- Da alle andre rader ble byttet ut med eldre observasjoner ved
  samme størrelse og plass, var begge logitene identiske i alle
  24 sammenligningene.
- Ved én og tre rader stemte alle 18 faste valg med lagrede valg.
  Største logitavvik var 2,3842 × 10⁻⁷, innenfor 0,00001.
- I ett av de seks grensetilfellene ble retningen uavgjort da
  raden ble gitt alene, i kontrollen for 2024. Maksimalt avvik
  i sannsynlighet der var 1,5204 × 10⁻⁸. Ingen skift mellom OPP
  og NED. Dette er utvalgte prøver, ingen målt feilrate for
  alle M5-rader. UNRESOLVED. Se `post_hit_h1_t75_replay_002`.

H1_T75_REPLAY 001, kilde `a0827a985`, SOURCE 476, FINAL 10,
sju tester, 77,1 s. På CUDA var begge logitene identiske på alle
3 640 kontroller ved opprinnelig gruppestørrelse. Med tre rader
og gradienter stemte alle 18 retningsvalg og inngangsveiene.
Fem av seks modeller avvek mer enn 0,00001 i logit, maksimalt
0,00002551. UNRESOLVED. Se `post_hit_h1_t75_replay`.
### Fast og varierende bidrag ved 0,75

H1_T75_PROBE 002, kilde `2385c79a6`, SOURCE 470, FINAL 5.
13 tester. Seks modellkall og 18 gradientmålinger på CPU på
60,1 s. Alle 212 508 utstedelser per arm, uten utfallsdata.
Differansen mellom OPP- og NED-logit gir retningsvalget.
For forsøksmodellen i 2022 var grunnratebidraget −0,075224,
lært konstant −0,000345 og høyeste bidrag fra felles tilstand
+0,072413. Maksimal differanse ble −0,003156. I 2023 og 2024
varierte valget. Se `post_hit_h1_t75_probe`.

Alle 18 retningsvalg på ni tidspunkter stemte, men fem av seks
modeller avvek mer enn 0,00001 i minst én logit. Maksimalt avvik
0,00002527. Alle 1 795 aktive numeriske kanaler og observerte
koder hadde gradient til begge anslag og differansen i prøvene.
CPU-kontrollen er UNRESOLVED. Ingen konklusjon om nytte.


Før kontroll av inndata ble H1_T75_PROBE 001 stoppet ved binding
av prognosefilene. Referansen til den opprinnelige H1_SCORE-mappen
ble rettet til den verifiserte H1_T75_SCORE 002. Ingen plan eller
claim for 001. Kun vertskontroll og kildekvalifikasjon forelå.

**Arbeidsform.** Bruk parallelle agenter med avgrenset ansvar for
implementering, tester og uavhengig kontroll. Integrator eier policy,
én maskinjobb om gangen og samlet verifisering. Samle uavhengige
kontroller på samme datagrunnlag i én plan. Gjenbruk godkjente
resultater og regn ut felles mål én gang. Behold egne prosesser der
en ny oppstart skal bevises. Ved stabil drift venter vi på at
prosessen avsluttes. Maskinvaktene følger jobben. Vekk agenten
ved fullføring eller feil, uten løpende modellrunder.

**Eldre +5 til +60-mål.** I gjenbrukt DEV for andre kvartal 2026
var 47,65 % av utfallene OPP. Steg 1 109 valgte OPP i 55,76 % av
tilfellene, PCONTRAST i 55,38 % og tiårsmodellen i 73,90 %.
Siste DEV-prognose var 29.06.2026 kl. 23.55 UTC, fullt modnet 30.06
kl. 23.55 UTC. Omtrent 178 og 177 dager før denne overleveringen.
Siste TRAIN-prognose var 30.12.2024 kl. 23.55 UTC og siste modning
31.12 kl. 23.55 UTC, omtrent 724 og 723 dager tidligere.
Ingen urørt nyere periode utenfor TEST er kvalifisert. Ved kald start
trengs minst 471 lukkede D1-stolper. Se `paired_path_goal.evidence.fresh_d1_history`.

**Bruk riktig forsøk.** Den nye [fordelingen](gx1/audit/native_m5_post_hit_interleave_v1.py)
er `post_hit_interleave` fra 22.12 med status `MECHANICS_ONLY`.
Den reduserte variasjonen i +60-gradientene ved fryste vekter. Ved +5 og
+10 økte variasjonen i konstantleddet. Det eldre `passage_interleave`
fra 20.12 gjaldt 8 192 rader og en annen fordeling. Det er forkastet.

### Nytt mål for første retning i selve sekvensen

[Treningssløyfen](gx1/audit/native_m5_post_hit_training_v1.py)
summerer tre tap. [Prisbanen](gx1/audit/native_m5_post_hit_v1.py)
bruker sluttkurs ved +5 for ordnede treff og senere sluttpriser.
[Første fem minutter](gx1/audit/native_m5_passage_ordered_check_v1.py)
inngår ikke i ordnede treff fra dette ankeret. RREAD endret bare
avlesningen. Den ga ingen gradient til sekvensmodellen for den nye timen.

**Én endring.** Samme nye binære utgang i begge armer. Ved hver
utstedelse anslå OPP gitt entydig første treff de neste tolv M5
fra gjeldende sluttkurs ved én kjent M5-ATR14. Felles fryst grunnrate
fra den tidligere treningsdelen og nullstilte restvekter uten nye
tilfeldige trekk. I kontrollen brytes gradienten fra den nye utgangen
til den delte representasjonen. I forsøket får den gå gjennom.
Hold de opprinnelige tre tapene, alle 288 horisonter, hovedklokke,
åtte familier, alle fem tidsrammer, D1, rekkefølge og budsjett faste.
Klipp de nye parameterne separat i begge armer. Felles klipping
ville påvirket den gamle kontrollen selv med avbrutt gradient.
Identisk INITIAL og separat WARM og COLD er bekreftet.

**Måling.** Felles rader med komplett time som i RREAD. Registrer
delvis kjente treff separat. Ingen tvungen retning for uobserverte,
samtidige eller uteblitte treff. Kravene til skjevhet, kalibrering,
begge sider og bevaring av øvrige utfall ble låst før trening. Uavhengig bekreftelse mangler.

### Første treff og aktivitet ved 0,75 på senere TRAIN-år

H1_T75_SCORE 002, kilde `a2b77cd0c`, SOURCE 504, FINAL 13.
1 664 modellkall på 1 030,9 s, samme seks sluttmodeller og alle
krav og innganger fra 001. Prognosene ble produsert før fasit.
På 203 187 komplette timer av 212 508 utstedelser var det 83 123
med minst ett treff mot 50 716 før. Begge sider ble nådd i 4 701
vinduer, derav 327 med ukjent første side. Av 120 064 uten treff
hadde 30 244 lokalt rolig marked. Vi holdt 9 321 ufullstendige utenfor.
Siste prognose 30.12.2024 kl. 23.55 UTC, én time moden 31.12
kl. 00.55 og alle opprinnelige mål modne kl. 23.55, omtrent 723
og 722 dager før målingen. Årene er gjenbrukt i utviklingen.

| År | Første treff | OPP først | Valgt OPP | Fanget OPP / NED | Riktig | Kontroll | AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2022 | 27 928 | 49,37 % | 0,00 % | 0,00 / 100,00 % | 50,63 % | 50,66 % | 0,4982 |
| 2023 | 26 928 | 49,47 % | 62,66 % | 63,10 / 37,78 % | 50,30 % | 50,33 % | 0,5115 |
| 2024 | 27 940 | 50,52 % | 29,46 % | 30,95 / 72,07 % | 51,30 % | 51,51 % | 0,5255 |
| Samlet | 82 796 | 49,79 % | 30,32 % | 30,99 / 70,35 % | 50,75 % | 50,84 % | 0,5114 |

Bare entydig første treff. Fortegn på forskjellen i sannsynlighet.
Årlig andel OPP-valg svingte 62,66 prosentpoeng mot 1,15 i fasit.
Balansert treff 50,67 % mot 50,75 %. Svakeste dekkede gruppe i 2024
var mtf_DUUUU med 48,20 % balansert på 1 791. I 2023 mtf_UUDDU
med 43,22 % på 742. Gruppene er beskrivende. Ingen dekket gruppe
i 2022 grunnet null valg av OPP. I 2024 traff begge vurderinger
ved 193 av 7 971 observerte vendinger mot 135 i kontrollen. Samlet
807 av 24 308 mot 1 518. Disse parene krever kjent fremtidig
vending, uten bevis for handel.

Gjennomsnittlig Brier for begge bevegelser gikk fra 0,156643 til
0,153726. Lavere i 31 av 36 måneder, flere riktige førstevalg i 15.
99,46 % av reduksjonen skyldtes feil i den felles aktivitetsdelen.
Retningsbidraget hadde øvre ensidig 95 %-grense +0,0000215 mot
symmetriske anslag og +0,0000011 mot kontroll. Begge måtte være
under null. Bedre Brier ved ny time i begge retninger etter stort
kvartersutslag. Begge marginalenes kalibreringsfeil ble større.
På opprinnelig måling fra +5 til +60 fikk forsøket 153 flere
riktige av 203 026 samlet, 139 færre i 2024. Ingen Holm-utslag.
18 mislykkede krav og manglende støtte i 2022 gir UNRESOLVED.
Ingen redning ved filter, terskel eller flere epoker.
Se `post_hit_h1_t75_score`. TEST er forseglet.

### Maskinvakt under den fryste målingen

H1_T75_SCORE 001, kilde `d2db71788`, SOURCE 501. Stopp kl. 12.57.12
UTC ved to sekunders tidsavbrudd mot Windows etter 104 avlesninger.
Ingen prognosefiler, RESULT eller TERMINAL fra prosessen. Ukjent
antall fullførte modellkall. GUARD_STOP og 12 arkivmedlemmer
verifisert. De to nye signerte avlesningene tok 566 ms hver. Se
`post_hit_h1_t75_score_guard_stop`. Ny rute for 002 og sperren
mot gjenbruk besto 41 fokuserte tester.

### Én epoke med to treffmål ved 0,75

Begge armer startet fra H1_T75_INITIAL før hvert senere år.
Kontrollens opprinnelige tap, besøk, oppdateringer og støtte
stemte ved alle 1 661 steg. Vekter, AdamW og tilfeldighet stemte
ved seks årsgrenser. Begge nye utganger ble oppdatert i hvert
steg. Bare forsøket førte de nye gradientene videre til sekvensen
fra steg to. Ved steg tre målte vi samlet kontakt til 16 grupper
per deling. Nytte for hver side er uavklart.

| Før år | Kilde | Besøk per arm | Steg per arm | Sekunder | SOURCE | FINAL |
|---|---|---:|---:|---:|---:|---:|
| 2022 og 2023 | `4faaeed5f` | 212 326 | 830 | 10 978,7 | 488 | 13 |
| 2024 | `e793ff161` | 212 420 | 831 | 10 591,9 | 487 | 13 |

33 fokuserte tester før trening. Begge arkivpar er lest tilbake.
Vedlikehold i Windows utsatte andre vertskontroll før første jobb.
Se `post_hit_h1t7523r` og `post_hit_h1t7524r`.

[Målingen](gx1/audit/native_m5_post_hit_h1_t75_score_v1.py)
beholder prognosene for hver side separat. Differansen rangerer
første retning. Likhet teller som feil ved entydig utfall.
[Kontrollene](gx1/audit/native_m5_post_hit_h1_t75_metrics_v1.py)
dekker blant annet retningsbidrag mot lik sannsynlighet for begge
sider og seks parede forskjeller med hele uker i blokker.
29 fokuserte tester og alle tre tidsakser kontrollert før måling.

### Omstart og matchede oppdateringer ved 0,75

Fysisk oppstart 114 den 24.12 kl. 06.17.20 UTC etter oppstart 113.
To fulle målinger før ordinær omstart, felles reservasjon og én
utsendelse. Ny Windows- og WSL-oppstart, GPU, kildekontroll og
artefakter bekreftet. Ventet på Windows-vedlikehold før endelig
godkjenning. Døgnkrav fra GX1_RULES gjelder fortsatt.

H1T75W 001 og H1T75C 001, 56 tester. WARM gjennomførte 24
oppdateringer på tre modellpar. Begge sider oppdaterte vektene,
og de opprinnelige kontrollene stemte. Alle 16 grupper ble målt
ved steg 3, minste norm 1,50 × 10⁻⁹. Dette er samlet kontakt fra
det nye tapet. COLD reproduserte alle 12 oppdateringer i steg 3–4
nøyaktig fra lagrede par og samme fysiske oppstart. Kilde `c7e4f67db`. WARM 271,4 s, SOURCE
483 og FINAL 13. COLD 171,0 s, SOURCE 488 og FINAL 10. Se
`post_hit_h1t75w` og `post_hit_h1t75c`.

### Fryst oppstart ved 0,75

[H1_T75_INITIAL 001](gx1/audit/native_m5_post_hit_h1_t75_initial_v1.py)
besto. Samme skjulte tilstander, gamle prognoser, vekter, tilfeldige
trekk og alle åtte familier på fem tidsrammer. Den nye fasiten
og nye grunnrater ble kontrollert i 1 661 partier, minst 16 gyldige
timer i hvert. Alle tolv gradientprøver stemte innen 1,89 × 10⁻⁸
mot grense 10⁻⁶. Ingen vektoppdateringer. 92 tester, 874,8 sekunder,
kilde `1ccc3f7d4`, SOURCE 479, FINAL 10. Se `post_hit_h1_t75_initial`.

### Større dekning med 0,75 H1-ATR

På 202 977 komplette timer fra 2021–2023 brukt i største TRAIN-del,
uendret M5-sluttkurs, H1-klokke og bane de neste tolv M5. Tallene
er overlappende vinduer, ikke uavhengige hendelser.

| Avstand | Kun OPP | Kun NED | Begge | Ingen | Samme første M5 | Entydig første |
|---|---:|---:|---:|---:|---:|---:|
| 1,00 | 23 447 | 24 865 | 1 899 | 152 766 | 196 | 50 015 |
| 0,75 | 38 198 | 39 499 | 4 718 | 120 562 | 269 | 82 146 |

I begge tilfeller 31 023 lokalt rolige og 9 443 utelatte ufullstendige.
Alle gamle treff finnes ved ny grense senest samme stolpe. Nytt
første treff kan ha annen side. 48 tester og én lesing av kilden
for 424 746 besøk og 1 661 partier. Kilde `2bd1c6e22`, SOURCE 506,
FINAL 6, 28,2 s. Se `post_hit_h1_t75`.

### Justerte grenser for den neste timen

Brukeren ba 24.12 om mindre selektive grenser og ny trening. Vi
valgte 0,75 før opptelling. Ved hver kvalifiserte M5-sluttkurs
måler vi OPP og NED hver for seg. Behold også entydig første
treff og nye vurderinger av motsatt bevegelse. Ønsket er egne
sannsynligheter for OPP, NED, lokalt rolig marked og vending
underveis. Dagens to utganger alene gir bare de to første.

2024, 67 847 komplette timer. Ved 1,00 H1-ATR var det 17 067 med
minst ett treff, 40 803 med merkbart spenn uten treff og 9 977
med samlet spenn under 0,50 H1-ATR. De siste to gruppene utgjorde
til sammen 50 780. Lokal ro måles fortsatt med full H1-ATR.
Skillet er viktig også ved en retur til startkursen.

H1TOUCH23R 001 ble stoppet 05.46.16 UTC etter tidsavbrudd på 2 s
mot telemetribroen. To verifiserte målinger i etterkant tok 566 ms
hver. Ingen svekkelse av vakt. Kilde `1459b47d6`, SOURCE 487.
`GUARD_STOP.json` med status FAILED_CONSUMED og 14 arkivmedlemmer.
To årsfiler ble kontrollert mot tilstandshash for steg 276 og 277
i hver sin deling. Siste loggførte steg i den andre var 350.
Eksakt sluttsteg er ukjent. Ingen RESULT eller prosessens egen
TERMINAL. Se `post_hit_h1touch23r_guard_stop`.

### Treningskontroll for begge bevegelsene

H1TOUCHW 001 og H1TOUCHC 001, kilde `0f119e9af`, 280 tester.
Tre opprinnelige starter, to modeller per start. Begge utganger
fikk aktive gradienter og AdamW-momenter. De gamle kontrollene
stemte for alle steg og kontrollpunkter. Fra steg 2 påvirket det
nye tapet den felles representasjonen bare i forsøket. Ved steg 3
hadde summen av de nye tapene kontakt med 16 av 16 grupper for
hvert år. Minste målte norm var 6,87 × 10⁻¹⁰. Det sier ingenting
om hvor mye én indikator bidrar til riktig retning.

| Kontroll | Radbesøk per arm | Oppdateringer totalt | Sekunder | SOURCE | FINAL |
|---|---:|---:|---:|---:|---:|
| WARM 1–4 | 2 721 | 24 | 269,5 | 485 | 13 |
| COLD 3–4 | 1 185 | 12 | 166,3 | 488 | 10 |

Før oppstart ble Windows-vedlikehold og en aktiv WMI-tjeneste
registrert. Vi ventet og tok nye målinger. Ingen relansering.
Se `post_hit_h1touchw` og `post_hit_h1touchc`.

Mål begge treff på de 203 187 komplette timene fra H1_SCORE.
Sammenlign med kontroll, tidligere grunnrate og samme anslåtte
aktivitet med identisk OPP- og NED-sannsynlighet. Krev også at
retningsbidraget slår kontrollens. Paret usikkerhet i fireukers
blokker, begge sider, skjevhet og pålitelighet. Differansen
mellom sannsynlighetene kan rangere retning ved første treff.
Den er ingen sannsynlighet for hvilken side som treffes først.
Bevar opprinnelig FLAT og rekkefølge. Vurder ny time etter
målbare utslag i begge retninger. Alle krav og stopp ligger i
`h1_touch_fit_gate`. Tidligere kjøringer med samme budsjett tok
10 445 og 10 586 sekunder.

### Fryst modell med OPP- og NED-sannsynligheter

H1_TOUCH_INITIAL 001, 13 tester. Samme 424 746 radbesøk på de
tre overlappende delingene, 1 661 kronologiske partier og tre
kontaktprøver. Minst 16 komplette timer per parti. Vi kontrollerte
støtte, begge grunnrater, kvadratfeil, maskering og tolv prøver
av begge gradienter. Største avvik 9,04 × 10⁻⁹ mot grense 10⁻⁶.
Stemte mot de fryste referansene på alle fem tidsrammer med
åtte familier og D1. Ved null startvekter har ekstratapet ennå
ingen gradient til felles representasjon. Kontakt sier ikke hvilken
nytte indikatorene gir på senere rader. Se `post_hit_h1_touch_initial`.
Kilde `ac09599bc`, SOURCE 478, FINAL 10, 869,7 s.

### Lære begge bevegelsene på alle komplette timer

[To marginale sannsynligheter](gx1/models/native_m5_fresh_first_v1.py)
erstatter bare den ekstra betingede førsteutgangen i dette forsøket.
OPP og NED teller hver for seg fra hver kvalifiserte M5-sluttkurs
til +60 ved siste lukkede H1-ATR14. Begge treff gir (1,1), også
ved samtidig første treff, og ingen gir (0,0). Ufullstendig gir
(−1,−1) og null bidrag. Første side og rekkefølge beholdes i
prisbanefasiten. De to anslagene alene angir verken rekkefølge
eller sannsynligheten for begge, ingen eller lokal FLAT.

| Moden TRAIN før | Alle rader | Komplette | Bare OPP | Bare NED | Begge | Ingen |
|---|---:|---:|---:|---:|---:|---:|
| 2022 | 70 590 | 67 384 | 7 493 | 8 425 | 577 | 50 889 |
| 2023 | 141 736 | 135 377 | 15 561 | 16 661 | 1 121 | 102 034 |
| 2024 | 212 420 | 202 977 | 23 447 | 24 865 | 1 899 | 152 766 |

H1_TOUCH 001, 20 tester. Kontrollerte alle 424 746 radbesøk og
1 661 partier mot H1_PREFIX. Årshasher, dekningsmasker, H1-klokke,
rå høy og lav, begge treff og avkortingen på 265 rader før 2022
stemte. Summerte kvadratfeil delt på 2 × 256. Summen av aktivitets-
og retningsdelen stemte for alle tre delinger. Største gradientavvik
1,09 × 10⁻¹⁹ eller mindre. Kun fasit og tapsfunksjon. Kilde
`52a4f3517`, SOURCE 499, FINAL 6, 26,0 s. Se `post_hit_h1_touch`.

### Tilfører retningen noe utover å varsle store utslag?

[H1_NEUTRAL 001](gx1/audit/native_m5_post_hit_h1_neutral_v1.py)
brukte H1READ 003 med uendrede koeffisienter fra tidligere TRAIN.
Alle tidligere summer, måneds- og markedsrapporter stemte innen
10⁻¹² på de samme senere vinduene. Radprognoser ble gjenskapt.
Sammenlign mot gjennomsnittet av hver prognose og en kopi med
OPP og NED byttet om. Sannsynlighet for ro, nøyaktig ett treff,
begge og samtidig første treff er uendret. Nøytral første er
alltid 50/50 og teller som uavgjort.

| Juli–desember | AUC OPP nøytral → modell | AUC NED nøytral → modell | Endring i gjennomsnittlig Brier for de to treffene | 95 % intervall |
|---|---:|---:|---:|---:|
| 2022 | 0,730 → 0,731 | 0,746 → 0,743 | +0,000124 | [−0,000196, +0,000461] |
| 2023 | 0,763 → 0,761 | 0,762 → 0,761 | +0,000170 | [−0,000028, +0,000405] |
| 2024 | 0,733 → 0,727 | 0,734 → 0,736 | +0,000008 | [−0,000272, +0,000348] |

Høyere Brier betyr større feil. Retningsdelen er halve differansen
mellom anslagene, kvadrert, minus halve differansen ganget med
observert fortegn for kun OPP eller kun NED. Alle årsintervaller
inneholdt null, også for forskjellen i retningsbidrag mot M5-spenn.
19 av 36 måned–side-par fikk lavere Brier. I 55 av 132 tilstrekkelig
dekkede marked–side-par falt rangeringen og begge tap steg.
På første side økte begge tap i alle år. For ny time etter stort
kvartersutslag i 2024 var Brier-endringen −0,000352 for NED etter
OPP og +0,002177 for OPP etter NED. Begge intervaller omfattet null.

Ved ny utstedelse på første treffstolpe og motsatt første treff i
den nye timen traff sekvensen begge i 269 av 1 950, 148 av 2 212
og 31 av 1 857 forløp. M5-spenn traff begge i 29, 16 og 290.
Utvalget krever kjent framtidig vending. Overlappende beskrivelser,
ingen handel. 29 tester, 10 920 syntetiske vinduer, 23 låste
innganger og 10 000 parede fireukerstrekk per år. 116 stoppgrunner.
29,9 s, kilde `11ccc6516`, SOURCE 509, FINAL 5. Siste klokker som
H1_SCORE. Se `post_hit_h1_neutral`.

### Påvirker indikatorene den trente retningsprognosen?

H1_PROBE 001 brukte første, midtre og siste prognosetid i hvert
senere TRAIN-år. Ni ulike tidspunkt. Begge armer gjenga alle
retningsvalg. Største absolutte avvik i logodds var 0,00000553
mot grensen 0,00001. Uendrede vekter og tilfeldig tilstand.
Bare inndata, fryste modelltilstander og lagrede prognoser.
Ingen fasitmatriser ble pakket ut. 21 tester, seks modellkall
på CPU og seks gradientmålinger på 55,7 s. Kilde `ea6d6eb4f`.
Se `post_hit_h1_probe` og [feltkontrollen](gx1/audit/native_m5_post_hit_restore_v1.py).

Alle 1 795 aktive numeriske kanaler i hver modell hadde minst én
gradient ulik null til det trente anslaget for OPP først. 255 per
tidsramme M5, M15, H1, H4 og D1, 260 i lokal sekvens, 185 i siste
øyeblikksbilde og 75 i kontekst. Flere er gjentatte felt eller masker.
Alle observerte koder i sju kategorioppslag hadde nettogradient.
I kontrollarmen ble gradienten gjennom hodet åpnet kun for målingen.

| År | Varierende numeriske kanaler | Observerte koder | Største avvik i logodds |
|---|---:|---:|---:|
| 2022 | 1 690 | 26 | 0,00000142 |
| 2023 | 1 682 | 25 | 0,00000154 |
| 2024 | 1 677 | 27 | 0,00000553 |

Variasjon er målt i de tre inndatavinduene per år. På D1 sto
`close_range_observed` og `session_change_flag` stille i alle tre
stikkprøvene. TEN_AUDIT på samme arkiv for 2015–2024 fant ett
maskert spenn og null øktbytter på D1. [Kilde](gx1/features/htf_features.py)
definerer fast dagsslutt kl. 22 UTC. Øktindikatoren blir alltid
null på D1. En lokal gradient viser følsomhet. Den sier lite om
hvor ofte et felt varierer eller om feltet gir bedre prognoser.

### Større bevegelser ga kraftig NED-skjevhet

H1_SCORE fullførte 1 664 modellkall i 1 025 s. De seks sluttmodellene
ga prognoser før fasit på 212 508 senere TRAIN-tidspunkter.
50 480 entydige første treff. De øvrige var 152 471 uten treff,
236 med samtidig treff i samme stolpe og 9 321 ufullstendige.
Alle tre H1- og M5-fasiter stemte. 26 tester og uavhengig opptelling
på 4 096 syntetiske vinduer. Se `post_hit_h1_score` og `h1_first_gate`.

| År | OPP først | OPP-valg | Fanget OPP | Fanget NED | Balansert treff | Rette mot kontroll |
|---|---:|---:|---:|---:|---:|---:|
| 2022 | 49,21 % | 1,72 % | 1,92 % | 98,47 % | 50,19 % | +4 |
| 2023 | 49,05 % | 49,32 % | 50,96 % | 52,26 % | 51,61 % | −60 |
| 2024 | 49,71 % | 11,80 % | 13,11 % | 89,49 % | 51,30 % | −27 |
| Samlet | 49,32 % | 20,90 % | 21,89 % | 80,06 % | 50,97 % | −83 |

Gjennomsnittlig anslag på OPP først var 48,61 %. Med fast
beslutningsgrense over 50 % valgte modellen OPP i 10 551 tilfeller.
Brier 0,249780 mot kontroll 0,249782 og tidligere grunnrate
0,250207. Ukegrupperte intervaller støttet bedre Brier og logaritmisk
tap mot grunnraten. Forskjellen mot kontroll var usikker.
22 stoppkriterier slo ut. Opprinnelig +5 til +60 fikk 177 færre
riktige. 12 forverringer etter Holm-korreksjon.

I de 50 480 entydige tilfellene anslo forsøket i snitt 48,66 %
for OPP når OPP kom først og 48,56 % når NED kom først.
Tilsvarende i 2024 var 48,34 % og 48,11 %. Kontrollregnet for
begge armer med utfallsvektede månedstall mot års- og samlet snitt.
AUC var 0,499 / 0,528 / 0,543 per år og 0,518 samlet.
Av 67 847 komplette vinduer i 2024 traff 8 762 oppgrensen og
8 913 nedgrensen, inkludert 608 med begge. 50 780 nådde ingen.
Fravær av treff ved én H1-ATR14 er et eget mål. Eksisterende
FLAT har fortsatt sin opprinnelige definisjon.

Ved nytt varsel fra M5-stolpen der første treff skjedde, traff
forsøket begge retninger i 830 av 11 769 forløp mot kontrollens 753.
I 2024 var tallene 53 av 3 661 mot 104. Overlappende vinduer med
entydig motsatt første treff i egen ny time. Kun beskrivende.
Ingen pivotvalg, uavhengig bekreftelse eller handelsresultat.
Siste prognose 30.12.2024 kl. 23.55 UTC, timeutfall 31.12 kl. 00.55
og siste 24-timersutfall kl. 23.55 UTC.

### Lærte begge armer fra identiske utgangspunkt ved én H1-ATR14?

H1FRESH23R og H1FRESH24R fullførte én epoke per par fra
H1_INITIAL uten oppstart fra WARM. Kilde 09f11ebb9, 153 tester.
F22R, F23R og F24R stemte med kontrollen ved alle 1 661 steg
og seks årsslutter med opprinnelige vekter, AdamW og RNG.
Alle 16 kontrollerte grupper per deling mottok gradient fra det
nye målet ved steg 3. 424 746 radbesøk per variant med overlapp,
3 322 oppdateringer samlet. Kjøretid 10 444,6 og 10 586,1 sekunder.
Se `post_hit_h1fresh23r` og `post_hit_h1fresh24r`.

**Hva ser modellen?** Tre oppstartseksempler per deling ga
kontakt fra 255 numeriske felt per tidsramme til det felles M5-laget.
Svingtilstand og økt har egne kategorioppslag. Dette måler en
intern representasjon. D1-feltet `session_change_flag` var
konstant null i TEN_AUDIT på samme inngangsarkiv. Kontakt beviser
ingen variasjon, retningsevne eller ekstra nytte av hvert felt.
H1_PROBE målte senere den trente utgangen direkte.

**Retning og bevegelse.** I senere TRAIN 2024 var 8 439 av
16 977 entydige treff OPP først. 8 762 av 67 847 komplette
timer traff oppgrensen på noe tidspunkt. 49,71 % og 12,91 %
besvarer ulike spørsmål. En ny vurdering kan fange returen,
men treff på begge bevegelsene i samme forløp må måles særskilt.
Se `post_hit_fresh_scale`. Ingen slutning om handelsverdi.

### Gjenskapes de første oppdateringene ved større avstand?

H1FRESHW gjennomførte fire oppdateringer for hvert av seks
modelløp. Alle fulgte opprinnelig kontroll i steg 1. Fra steg 2
fikk bare forsøket gradient fra første retning inn i felles lag.
Alle 16 kontrollerte parametergrupper hadde kontakt i hver deling.
Den minste gruppen inneholdt to entydige NED og 26 maskerte rader.
De opprinnelige kontrollene stemte på alle tolv steg.

H1FRESHC lastet tilstanden etter steg 2 i egen prosess og gjenskapte
alle tolv oppdateringene i steg 3 og 4 eksakt. Samme vekter, AdamW,
tilstand for tilfeldige tall og målte tap. 18 tester. WARM tok 268 s,
COLD 163 s. Se `post_hit_h1freshw` og `post_hit_h1freshc`.
Bruk kun som kontroll av treningsmekanikken.

### Fungerer H1-fasiten gjennom hele sekvensmodellen?

H1_INITIAL brukte samme 424 746 radbesøk og 1 661 sekvenskall som
FRESH_INITIAL samt tre separate kontroller av indikatorfamilier.
Samme inndata utenom ny fasit. Alle opprinnelige utganger, skjulte
tilstander, tap, gradienter, vekter, tidsakser og tilstand for
tilfeldige tall stemte. Åtte familier var i bruk på M5, M15, H1,
H4 og D1. Minst to entydige treff i hver batch. Største avvik ved
12 parvise gradientkontroller var 3,83 × 10⁻⁸, grense 10⁻⁶.
15 målrettede tester, 868 s for sekvenskontrollen.
Se `post_hit_h1_initial` i policy. Den nye utgangen ga bare
treningsdelingens grunnrate ved oppstart. Bedre prognoser og
mindre OPP-skjevhet er fortsatt ubekreftet.

### Hvor mange første treff gjenstår ved én H1-ATR14?

H1_PREFIX byttet avstand fra M5-ATR14 til sist lukkede H1-ATR14.
Hver M5 har fortsatt en egen ny time fra sluttkursen. Kontrollen
sammenholdt timeklokke, priser, ATR og første treff med separat
beregning og sjekket 2022 og 2023 mot FRESH_SCALE.
Siste vurdering i største deling var 29.12.2023 kl. 22.00 UTC.
Kontrollene beholdt 24 timers modning for hele modellen.

| Før | Rader | OPP først | NED først | Uten retningsmål |
|---|---:|---:|---:|---:|
| 2022 | 70 590 | 7 714 | 8 731 | 54 145 |
| 2023 | 141 736 | 16 002 | 17 266 | 108 468 |
| 2024 | 212 420 | 24 216 | 25 799 | 162 405 |

Delingene overlapper. I den største nådde 152 766 ingen av grensene,
196 traff begge i samme stolpe og 9 443 manglet en komplett time.
Bare 31 023 oppfylte det separate kravet til rolig time med spenn
under en halv H1-ATR14. Rader uten retningsmål er derfor ikke
automatisk FLAT. En første retning er betinget av et entydig treff.
1 661 batcher med 424 746 radbesøk, største gradientavvik under
8,68 × 10⁻¹⁹. 13 tester og 864 syntetiske timevinduer kontrollert.
Se `post_hit_h1_prefix` i policy.

### Teller samme første treff flere ganger i overlappende timer?

[H1CAL 004](gx1/audit/native_m5_post_hit_hour_calibration_v1.py)
sammenholdt første treff i prisbanen med målklokken i tidligere
TRAIN. M5-tidspunkt og side definerer en treffgruppe. Samme
tidspunkt i motsatt retning gir en egen gruppe. 3 862 av 9 154
grupper hadde én rad. 119 hadde tolv. En gruppe er ingen garanti
for et uavhengig utfall. Alle rader ble beholdt. Kun vekten
i tapet for første retning ble endret. Beholdt opprinnelig samlet
vekt, grunnrate, standardisering og styrke på regulariseringen.
Ingen av de tre tidligere justeringene ble brukt.

| År | Tidligere rader / grupper | Senere AUC før → etter | Endring riktige OPP / NED | Endring totalt |
|---|---:|---:|---:|---:|
| 2022 | 8 337 / 2 997 | 0,514 → 0,482 | −34 / −163 | −197 |
| 2023 | 8 445 / 3 118 | 0,505 → 0,484 | +117 / −279 | −162 |
| 2024 | 8 343 / 3 039 | 0,538 → 0,531 | −267 / +155 | −112 |

**Uvektet måling hvert femte minutt.** 13 105 → 12 634 riktige
av 25 210 entydige førstetreff. Samme senere TRAIN som H1READ 003.
I 2024 var faktisk OPP først 49,49 %. Valgt OPP falt fra 48,59 til
43,70 %. Treff på OPP falt fra 52,24 til 45,99 %, mens treff på NED
steg fra 54,99 til 58,54 %. Spennet i OPP-valg mellom årene gikk
fra 17,91 til 8,34 prosentpoeng mot 0,98 observert. Mindre absolutt
avvik i 13 av 18 måneder. Lavere Brier i bare fem. Svakeste måned
var september 2023 med beskrivende AUC 0,410. Av 58 dekkede
markedsgrupper hadde 32 svakere rangering og høyere tap på begge
mål. Svakest var mtf_DDDDU i 2023 med AUC 0,406.

Begge tap for motsatt treff etter et stort utslag siste kvarter
falt i alle seks sammenligninger. Begge øvre 95 % grenser var
under null bare for NED i 2022 og OPP i 2023. 10 000 parede
fireukerstrekk. 127 stoppunkter etter h1cal_004_gate. Separat
22 opprinnelige krav sviktet mot tilsvarende vektet M5-kontroll.
Ingen nye sekvensvekter, urørt bekreftelse eller økonomimåling.

28 fokuserte tester og tre syntetiske år. Kontrollert mot
enhetsvekter, separat utregnet gradient, antall treff per gruppe,
første tap, seks uendrede regulariseringsstyrker og begge sett
stoppkrav. 39,2 s. Kilde a3dbfd967, terminal 2879c529da4f,
resultat 3c5684437d06, SOURCE 527, FINAL 11. Se post_hit_h1cal_004.

### Hjalp direkte DI på alle fem tidsrammer for første retning?

[H1CAL 003](gx1/audit/native_m5_post_hit_hour_calibration_v1.py)
gjenskapte begge H1READ 003-armene uten justeringene fra 001 og
002. Siste lukkede signerte DI-spredning fra M5, M15, H1, H4 og
D1 fikk hver sin vekt i loggodds for OPP først. Samme [DIREAD](gx1/audit/native_m5_post_hit_side_prior_v1.py)
i begge armer. M5-spenn beholdt i begge og de 128 fryste
sekvensverdiene i forsøket. Sannsynligheten for bevegelse,
samtidig treff og retur gitt første side ble holdt fast.

25 125 entydige førstetreff i tidligere TRAIN før juli for
standardisering og tilpasning. De 25 210 senere førstetreffene er
del av 102 217 komplette timer. Øvrige timer inngår i vurderingen
av OPP og NED i timen. Samme datoer og alder som H1READ 003.

| Juli–desember | AUC før → etter | Faktisk OPP | Valgt OPP før → etter | Endring riktige OPP / NED | Netto riktige |
|---|---:|---:|---:|---:|---:|
| 2022 | 0,514 → 0,518 | 50,39 % | 33,82 → 37,16 % | +151 / −128 | +23 |
| 2023 | 0,505 → 0,510 | 49,41 % | 30,68 → 30,79 % | +20 / +11 | +31 |
| 2024 | 0,538 → 0,538 | 49,49 % | 48,59 → 49,55 % | +37 / −46 | −9 |

**Resultat.** 13 105 → 13 150 riktige. OPP-avviket ble mindre
i 12 av 18 måneder. Ingen årsreduksjon fikk positiv nedre grense.
Spennet mellom årlige OPP-valg økte fra 17,91 til 18,76 prosentpoeng
mot 0,98 i observerte utfall. I 2024 steg treffandelen på OPP fra
52,24 til 53,10 % og falt på NED fra 54,99 til 53,93 %. AUC 0,53787
med 95 % intervall [0,49724, 0,56936]. Svakeste måned var oktober
2024 med beskrivende AUC 0,430. Brier for første retning var høyere
enn med grunnraten hvert år, i 2024 var den 0,25063 mot 0,24999.
Begge tap for vendinger steg i fem av seks sammenligninger.

Av 58 tilstrekkelig dekkede grupper for første retning fikk 19
lavere rangering og begge tap økte. Svakest var mtf_DUUUD i 2022
med AUC 0,414. Økter overlapper. 97 stoppunkter under h1cal_003_gate
og separat 23 etter de opprinnelige kravene mot justert M5-kontroll.
Ingen uavhengig bekreftelse eller dokumentert økonomisk fordel.

**Kontroll.** 25 fokuserte tester. Verifisert kobling til lukket
kontekst i tre fryste årsarkiver. Avstemt seks tilpasninger med
12 steg hver, 18 måneder, 135 grupper og begge sett stoppkrav.
Ingen sekvensoppdateringer. 37,8 s. Kilde 5194ad886, terminal
da683ab5378a, resultat bd895b8c27c7, SOURCE 522, FINAL 11.
Se post_hit_h1cal_003 i policy.

### Hjalp separate anslag etter store og små bevegelser?

[H1CAL 002](gx1/audit/native_m5_post_hit_hour_calibration_v1.py)
brukte samme 23 innganger og gjenskapte H1READ 003 før tilpasning.
Skillet var en absolutt kursendring siste 15 minutter på minst
én H1-ATR14 målt ved kvartets start. Begge armer brukte samme
deling. 99 193 tidligere timer i TRAIN inngikk, 2 105 med stort
utslag. 1 156 manglet historikk, 93 hadde samtidig første treff.
I de samme 102 217 senere timene var 2 150 etter store utslag
og 1 173 uten historikk beholdt opprinnelig prognose.

| Ny time etter stort utslag | Faktisk | Opprinnelig → justert | Endring i Brier | Øvre 95 % grense |
|---|---:|---:|---:|---:|
| 2022 NED etter oppgang | 129 av 357 | 30,98 → 38,19 % | −0,00254 | +0,00170 |
| 2022 OPP etter nedgang | 111 av 310 | 33,78 → 40,33 % | +0,00040 | +0,00729 |
| 2023 NED etter oppgang | 173 av 416 | 36,71 → 40,53 % | −0,00174 | +0,00186 |
| 2023 OPP etter nedgang | 182 av 402 | 30,99 → 34,91 % | −0,00994 | −0,00626 |
| 2024 NED etter oppgang | 117 av 288 | 34,02 → 39,40 % | −0,00352 | +0,00724 |
| 2024 OPP etter nedgang | 131 av 377 | 28,99 → 33,99 % | −0,00340 | +0,00150 |

Alle seks kalibreringsfeil for vendinger falt. Bare OPP etter
nedgang i 2023 besto begge krav til lavere tap med 10 000 parede
fireukersuttrekk. For alle timer samlet falt kalibreringsfeil i
29 av 36 måned–retning-par, Brier i 30 og loggtap i 34. I 13
dekkede grupper falt rangering og begge tap økte. Svakest rangering
i dekkede grupper for OPP var 0,525 i mtf_UUDUU i 2023. Totalt
27 stoppkrav utløst. Separat 35 opprinnelige krav mot justert kontroll.

**Første retning.** Den betingede sannsynligheten var uendret.
AUC i tidligere tilpasning var 0,610 / 0,602 / 0,619 i 2022–2024.
I senere halvår ble den 0,514 / 0,505 / 0,538. Begge tap var
høyere enn for M5-kontrollen hvert år. Laveste beskrivende måneds-AUC
var 0,429 i oktober 2024. Andelen OPP-valg varierte 17,91 prosentpoeng,
observert andel 0,98. Samme datoer og alder som H1READ 003.

21 fokuserte tester og syntetisk kontroll av tre år. Avstemt
12 konstanter, 18 måneder, 135 grupper og begge sett stoppkrav.
37,3 s. Kilde 0b91d0cde, terminal dcda84cefacb, resultat
38528354c4b2, SOURCE 517, FINAL 11. Se post_hit_h1cal_002.
Ingen nye sekvensvekter, uavhengig bekreftelse eller økonomimåling.

### Hjalp en felles justering av sannsynligheten for bevegelse?

[H1CAL 001](gx1/audit/native_m5_post_hit_hour_calibration_v1.py)
gjenskapte prognosene fra H1READ 003 med fryste vekter. Én konstant
per arm og år satte gjennomsnittlig anslag for minst ett treff lik
tidligere observert andel, gitt at første treff ikke var samtidig.
100 349 av 100 442 komplette TRAIN-vinduer inngikk etter at 93
samtidige treff ble utelatt. Samme delinger og tidspunkt som under.

I 102 217 senere timer gikk kalibreringsfeilen i ti grupper ned i
31 av 36 sammenligninger mot ujustert sekvens, Brier i 25 og
loggtap i 32. Alle seks halvårstall for kalibrering ble bedre,
men øvre 95 % grense for endringen lå over null for OPP hvert år.
Betinget sannsynlighet for første side var uendret.

| Ny time etter stort utslag siste kvarter | Faktiske treff | Ujustert | Justert |
|---|---:|---:|---:|
| 2022 NED etter oppgang | 129 av 357 | 30,98 % | 29,00 % |
| 2022 OPP etter nedgang | 111 av 310 | 33,78 % | 31,93 % |
| 2023 NED etter oppgang | 173 av 416 | 36,71 % | 34,98 % |
| 2023 OPP etter nedgang | 182 av 402 | 30,99 % | 29,26 % |
| 2024 NED etter oppgang | 117 av 288 | 34,02 % | 32,01 % |
| 2024 OPP etter nedgang | 131 av 377 | 28,99 % | 27,14 % |

I 2024 traff NED i 40,63 % etter oppgang. Tabellen viser anslått
sannsynlighet for treff fra den nye startkursen uavhengig av
rekkefølgen i timen. Alle seks fikk høyere Brier og loggtap.
21 stopp etter h1cal_gate. Separat sviktet 23 opprinnelige krav
mot tilsvarende justert M5-kontroll. Ingen manglende intervaller
for hovedkravene. Ingen uavhengig bekreftelse eller handelsresultat.

20 fokuserte tester, 18 måneder og 135 markedsgrupper kontrollert.
Seks konstanter kontrollert mot tre lagrede kontrollsummer. Ingen
nye sekvensberegninger eller vektoppdateringer i sekvensmodellen.
37,0 s. Kilde 5561aae69, terminal 8054a6ecbe7b, resultat
39bfa6bd9ea6, SOURCE 512, FINAL 11. Se post_hit_h1cal i policy.

### Hvor godt varsler modellen større bevegelser den neste timen?

[H1READ 003](gx1/audit/native_m5_post_hit_rolling_readout_v1.py).
Hvert femte minutt flyttes startkurs og timevindu. Bruk sist
lukkede H1-ATR14. Ett treff hver vei teller for begge. Samtidige
første treff har ukjent rekkefølge. Seks sannsynligheter per rad.
Sammenlign sist lukkede M5-spenn delt på M5-ATR med samme mål
og 128 fryste sekvensverdier. Hver arm bruker fire betingede
modeller per år og samme tidligere grunnrate for samtidige treff.

100 442 komplette timer i tidligere TRAIN-halvår med et døgns
modning før juli. 528 komplette timer utelatt ved delingene.
102 217 komplette, overlappende timer i juli–desember til måling.
Siste prognose 30.12.2024 kl. 23.55 UTC. Siste timeutfall
31.12.2024 kl. 00.55 UTC. Begge omtrent 722 dager gamle.
Ingen nye data fra DEV eller TEST.

| Senere TRAIN | Timer | AUC OPP, kontroll → forsøk | AUC NED, kontroll → forsøk | Første OPP, AUC med 95 % intervall | Valgt / faktisk OPP først |
|---|---:|---:|---:|---:|---:|
| 2022 | 34 139 | 0,591 → 0,731 | 0,595 → 0,743 | 0,514 [0,487, 0,537] | 33,82 / 50,39 % |
| 2023 | 33 926 | 0,627 → 0,761 | 0,599 → 0,761 | 0,505 [0,471, 0,532] | 30,68 / 49,41 % |
| 2024 | 34 152 | 0,623 → 0,727 | 0,605 → 0,736 | 0,538 [0,498, 0,569] | 48,59 / 49,49 % |

AUC måler rangering. Første side er betinget på entydig første
treff. Blant 8 634 slike vinduer i 2024 var OPP først i 4 273.
Forsøket valgte OPP 4 195 ganger. Treff OPP 52,24 % og NED 54,99 %.
Balansert treff 53,61 %. Andelen OPP-valg varierte 17,91 prosentpoeng
mellom årene mot 0,98 for fasiten. Skjevheten er fortsatt ustabil.
Første side hadde høyere Brier og loggtap enn kontrollen hvert år.

Begge treff hadde bedre rangering og lavere Brier og loggtap i
36 av 36 måned–side-kombinasjoner. Kalibreringsfeil i ti grupper
steg i 35. I 2024 var anslått OPP i snitt 14,81 % mot 12,92 %
observert og NED 14,79 % mot 13,27 %. Sannsynlighetene gir ingen
bekreftet handelsfordel. Samlet tap for de seks utfallene falt
hvert år. Av 270 vurderinger av markedsgruppe og side hadde 132 nok
støtte. Laveste støttede AUC var 0,5225 for OPP i mtf_UUDUU i 2023.

Etter en stor oppgang siste kvarter i 2024 traff 117 av 288
nednivået innen ny time. AUC 0,521 → 0,666. Etter en stor nedgang
traff 131 av 377 oppnivået. AUC 0,540 → 0,607. Kun førstnevnte
besto begge krav til rangering av vendinger. 10 000 parede
fireukerstrekk. Alle 15 primære paneler hadde støtte. Ingen
uavhengig bekreftelse eller måling av økonomisk resultat.

**Teknisk avstemming.** [Løser](gx1/audit/native_m5_post_hit_residual_v1.py).
Første steg for OPP etter NED i forsøket i 2022 økte tapet fra
0,132572 til 0,134541. Et halvt steg ga 0,112268. Dette var
eneste avkorting i 24 × 12 steg. Alle sluttgradienter under
2,61 × 10⁻¹⁷. Beholdt tellingene fra 002. Kontrollerte alle
månedssummer, begge siders tap og treff, alle 135 markedsgrupper
og 23 stoppgrunner. 15 fokuserte tester, tre syntetiske år og
identiske vekter og tap ved uendrede fulle steg. Kilde `9ccd8e941`,
terminal `7dfb7a980490`, resultat `6896420b235f`, SOURCE 506,
FINAL 11. 37,3 s. Ingen endring av sekvensvektene.

### Stopp før H1-resultat

[H1READ 001](gx1/audit/native_m5_post_hit_rolling_readout_v1.py)
avstemte tre H1-mål mot FRESH_SCALE før kall til tilpasningen.
Stopp ved kravet om alle seks klasser i fit. Årsstatus kunne ikke
avdekke mangelen i tidligere halvår. Loggen inneholder verken
klassetelling, år eller antall eventuelt fullførte tilpasninger.
Ingen prognoser å vurdere. 11 tester, tre syntetiske år og alle
22 referansefiler kontrollert. Kilde `1b87d1a4f`, terminal
`f411a699ea15`, SOURCE 498 og FINAL 9. 21,4 s. Forbrukt med
exit 1 og uten tillatelse til ny start. Ingen DEV eller TEST.

H1READ 002. Avstemte tilstandene fra rå prisbaner mot fryste
H1-mål i alle tidligere halvår før første tilpasning.

| TRAIN fit | Ingen | Bare OPP | Bare NED | OPP så NED | NED så OPP | Samtidig |
|---|---:|---:|---:|---:|---:|---:|
| 2022 | 25 000 | 3 892 | 4 196 | 122 | 127 | 0 |
| 2023 | 24 941 | 3 962 | 4 192 | 145 | 146 | 47 |
| 2024 | 25 283 | 4 008 | 4 041 | 158 | 136 | 46 |

Dette forklarte stopp i 001. Kun sannsynligheten for samtidig
treff bruker (k + 1) / (N + 2) i begge armer etter SREAD.
Ingen observasjoner, referansefrekvenser eller krav ble endret.
Løseren stoppet på kontrollen for endelige verdier og avtakende
tap. Loggen identifiserte ikke steg eller årsak innenfor kontrollen.
13 tester og tre syntetiske år. Kilde `abc3c4840`, terminal
`79b804611b8b`, SOURCE 502, FINAL 9. 21,8 s. Ingen koeffisientfil,
senere prognoser, DEV eller TEST. Ingen ny start for 002.

### Hvor ofte er en rullerende time rolig?

[FRESH_SCALE 001](gx1/audit/native_m5_post_hit_fresh_scale_metrics_v1.py)
byttet bare målestokken for fasiten. Gjenskapte alle 36 M5-måneder.
Kontrollerte siste lukkede H1 mot lagret tidsakse og begge ATR14
i basispunkter på alle 212 508 utstedelser. Siste kjente H1 kan
være 73 t 55 min gammel etter en pause. En tidligere 15-minutters
bevegelse måles med ATR fra starten av kvarteret.

| TRAIN | Hele timer | Spenn under 0,5 H1-ATR | AUC OPP | AUC NED | AUC OPP først |
|---|---:|---:|---:|---:|---:|
| 2022 | 67 740 | 9 222 | 0,5962 | 0,3939 | 0,4917 |
| 2023 | 67 600 | 11 045 | 0,4683 | 0,5366 | 0,5071 |
| 2024 | 67 847 | 9 977 | 0,3981 | 0,5907 | 0,4935 |
| Samlet | 203 187 | 30 244 | 0,4868 | 0,5077 | 0,4974 |

Hvert vindu dekker nøyaktig 60 minutter fra en M5-sluttkurs.
9 321 ufullstendige er utenfor. 25 995 traff OPP og 26 650 NED
ved én H1-ATR. Av disse traff 1 929 begge fra startkursen,
236 på samme bar med ukjent rekkefølge. 152 471 traff ingen av
nivåene. Kun 30 244 var lokalt rolige. 8 863 av 130 096 med liten
nettoendring hadde begge bevegelser fra løpende topp og bunn.
Etter en stor oppgang siste kvarter traff 821 av 2 102 nednivået
den neste timen. Etter nedgang traff 843 av 2 168 oppnivået.

Den gamle +5 til +60-skåren og dens negative gir kun rangering.
Begge treff teller positivt i hver sin måling. Første side krever
entydig treff på den aktuelle skalaen. På 49 903 vinduer med
entydig første på begge skalaer byttet 8 645 første side.
Vektet AUC innen måned. Nedre ensidige 95 % grenser samlet var
0,4659, 0,4876 og 0,4837 fra 10 000 parede fireukerstrekk.
Alle årlige dekningskrav besto. Rangeringen feilet.
Dette dokumenterer ingen kalibrerte sannsynligheter for H1-treff.

**Avstemming.** Uavhengig kontroll av 24 AUC-er fra månedstall,
alle dekningskrav, retninger og stopp. Fem fokuserte tester og
direkte opptelling på 36 syntetiske måneder. 19 inngangsfiler.
Kilde `85e025bd1`, terminal `7b28b869a5e3`, resultat `7d50f553f851`,
SOURCE 479, FINAL 5. 26,4 sekunder. Ingen modellkall, DEV eller TEST.

### Hva endrer rangeringen av samme M5-prognose?

[Kontroll av startkurs og første treff](gx1/audit/native_m5_post_hit_fresh_bridge_metrics_v1.py).
A er sluttretning fra +5 til +60. B er sluttretning fra nå til +60.
C er første treff fra nå ved én M5-ATR. Samme kronologiske skår på
alle tre utfall. Alle 36 måneder avstemt. Av 195 197 utstedelser
med kjent A og C hadde 168 lik start- og sluttkurs for B.

| Senere TRAIN | Felles | AUC A | AUC B | AUC C | 2B−A−C, 95 % intervall |
|---|---:|---:|---:|---:|---:|
| 2022 | 65 281 | 0,5140 | 0,5171 | 0,5100 | +0,0102 [+0,0012, +0,0210] |
| 2023 | 64 443 | 0,5196 | 0,5224 | 0,5086 | +0,0166 [+0,0035, +0,0296] |
| 2024 | 65 305 | 0,5130 | 0,5139 | 0,5083 | +0,0065 [−0,0061, +0,0187] |
| Samlet | 195 029 | 0,5155 | 0,5178 | 0,5090 | +0,0111 [+0,0038, +0,0186] |

A og B hadde ulik retning 19 012 ganger (9,75 %). B og C var ulike
55 875 ganger (28,65 %). Samlet A−B var −0,00227 og B−C +0,00880.
Forskjellen mellom tapene var positiv i alle år. Intervallet
krysset null i 2024. Stopp uten å tilskrive hovedårsaken.

Av 212 508 vinduer var 9 321 ufullstendige. 40 456 komplette
timer endte mindre enn 0,5 M5-ATR fra start. Av disse hadde
39 187 dokumenterte bevegelser begge veier på minst én M5-ATR
fra løpende bunn eller topp. 11 220 traff begge nivåer fra
startkursen. 192 endte nøyaktig ved start. 187 av disse hadde
begge lokale bevegelser og 59 traff begge nivåer fra start.
Uklart hvilken vei som kom først i mange vinduer. Bare én time
hadde samlet spenn inklusive start under en halv M5-ATR.

Åtte tester og separat partelling over 36 syntetiske måneder.
10 000 parede fireukerstrekk. Kilde 219581a8e, terminal 3490c3dfef10,
resultat cdc575bcd829, SOURCE 473 og FINAL 5. 7,8 sekunder.
Én lesing med verifikasjon av 19 kilder. Ingen nye modellkall.

### Kan den gamle prognosen skille første bevegelse fra nå?

Gjenbrukte 203 026 kjente ulike +5 til +60-par og 195 357 entydige
førstetreff. 195 197 utstedelser hadde begge fasiter. Prognosene
er utstedt ved samme M5-slutt. [AUC innen måned](gx1/audit/native_m5_post_hit_fresh_alignment_metrics_v1.py)
vektes med antall OPP–NED-par. Både opprinnelig retning og første
side bruker den samme frosne kronologiske prognosen i tabellen.
Siste kolonne bruker forsøket fra FRESH_SCORE på den ferske fasiten.

| Senere TRAIN | Felles | +5 til +60 | Første side fra nå | Nedre 95 % for første side | Ny modell på første side |
|---|---:|---:|---:|---:|---:|
| 2022 | 65 341 | 0,5139 | 0,5101 | 0,5027 | 0,5107 |
| 2023 | 64 510 | 0,5194 | 0,5087 | 0,4988 | 0,5095 |
| 2024 | 65 346 | 0,5130 | 0,5083 | 0,4994 | 0,5013 |
| Samlet | 195 197 | 0,5154 | 0,5090 | 0,5041 | 0,5072 |

Stopp ved kravet til 2024. Nedre ensidige 95 % grense skulle være
over 0,5 samlet, i 2024 og i minst ett tidligere år. Ved opprinnelig
sluttretning var nedre grense over 0,5 i alle årene. Første side
ga 0,0064 lavere samlet AUC. Ved sammenligning med det nye forsøket
lå forskjellen i første side på +0,0018. Femte og 95. persentil
var −0,0026 og +0,0075. Ingen påvist sikker vinner. Gruppering
innen måned gir ingen sanntidskalibrering eller handelsregel.

Alle 36 opprinnelige måneder og tre fasithasher ble gjenskapt.
Separat telling av OPP–NED-par med halv uttelling for lik skår.
10 000 felles fireukerstrekk innen år. Fem tester og en syntetisk
treårssammenligning mot direkte telling av par. Kilde e89575c27,
terminal d8ce9c820aae, resultat 0661db206b81, SOURCE 466 og FINAL 5.
8,2 s. Ingen nye modellkall eller prognosefiler.

### Måling av første retning på tre senere TRAIN-år

Prognoser før fasit, samme M5-rader i begge armer. Ett gjennomløp
med 1 664 batcher på de seks sluttmodellene. Faste kriterier i
paired_path_goal.direction_program.decade.fresh_first_gate.
Bare den nye gradienten til sekvensen skiller forsøket fra kontrollen.

| År | Entydige treff | Faktisk OPP | Valgt OPP | Treff OPP | Treff NED | Balansert | AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2022 | 65 387 | 49,31 % | 97,68 % | 97,49 % | 2,13 % | 49,81 % | 0,5041 |
| 2023 | 64 574 | 49,52 % | 68,19 % | 68,78 % | 32,39 % | 50,58 % | 0,5073 |
| 2024 | 65 396 | 50,79 % | 48,94 % | 48,91 % | 51,03 % | 49,97 % | 0,5010 |
| Samlet | 195 357 | 49,88 % | 71,62 % | 71,51 % | 28,27 % | 49,89 % | 0,5019 |

**Første side og begge bevegelser.** Av 212 508 utstedelser var
9 321 timer ufullstendige. 6 543 komplette timer traff ingen av
nivåene. 1 287 traff begge først i samme M5. Hold dem utenfor
førsteretning. Fra ny sluttkurs traff 28 888 OPP så NED og
29 706 NED så OPP. Etter en kjent oppgang på minst én ATR på
15 minutter traff 23 231 av 35 006 komplette timer NED.
NED kom først i 17 291. Ny måling etter nedgang ga OPP i
23 062 av 34 434. OPP kom først i 16 878. Overlappende vinduer,
ingen påstand om forutsigbarhet eller utførbar inngang.

**Stopp.** 170 flere riktige førstetreff enn kontrollen. Brier
0,250116 mot kontrollens 0,250128 og 0,250020 for grunnraten.
Ingen av de fire ensidige grensene fra 10 000 parede fireukerstrekk
var under null. På det opprinnelige +5 til +60-målet gikk antall
riktige ned med 287 av 203 026. 14 av 1 000 sammenligninger
viste forverret tap ved første treff etter Holm-korreksjon.
Flere av gruppene overlapper. Ingen endring av FLAT eller modellvalg.

**Kilde og avstemming.** 18 tester samlet og en syntetisk treårskontroll.
Kilde d81d7abfe. Terminal 561e7cde0eb5, resultat d6d2f9b61d9d,
SOURCE 474 og FINAL 13. 1 006,5 s. De tre fasitsummene, gamle
kontrollene, 36 måneder og års- og totalsummer er avstemt.
[Måling](gx1/audit/native_m5_post_hit_fresh_metrics_v1.py) med
50 grupper i hver årsrapport og samlet. Ingen modelloppdatering,
DEV, TEST eller uavhengig bekreftelse.

### Hvor oppstår skjevheten?

Gjennomsnittlig anslått OPP først var 50,51 %. Standardavviket
var 1,14 prosentpoeng. Små avvik rundt 50 % gir store utslag i
retningsvalget. Absolutt månedsavvik i OPP-valg falt i bare sju av
36 måneder. Snitt 24,36 mot 23,13 prosentpoeng i kontrollen.

Etterkontroll fra eksisterende resultater i
paired_path_goal.evidence.post_hit_fresh_score. Brier minus
tidligere grunnrate var +95,54 milliondeler. Månedlig nivåfeil
bidro med +92,27 og variasjon innen måneden minus to ganger
samvariasjonen med fasit med +3,27. Sistnevnte var +114,57 i
2024. Ingen framtidsbasert korreksjon er brukt. Vektet etter antall
OPP–NED-par innen samme måned var AUC 0,5072 for første side og
0,5151 for opprinnelig +5 til +60. Ulike utfall og populasjoner.

Summert tap før hver av 1 661 oppdateringer per variant, ganget
med 256 og delt på antall entydige utfall. Begge armer tapte mot
egen grunnrate i alle seks TRAIN-årsdeler. I forsøket var loggtap
før 2022, 2023 og 2024 henholdsvis 0,693694, 0,693399 og 0,693375.
Grunnratene ga 0,693067, 0,693065 og 0,693078. Denne målingen
følger modellene under læring. Den sier ikke hva en ferdig modell
oppnår på treningsradene. Ingen årsaksforklaring fra siste batch.

### Én matchet epoke for første retning

Kilde 93fdb27da. 31 tester samlet én gang. To jobber under hver
sin tidsgrense. Samme start, rekkefølge, maskering og budsjett.
Én forskjell i gradienten fra det nye målet til sekvensen.
Kontrollen stemte ved alle 1 661 steg og seks årsslutter,
inkludert opprinnelige vekter, AdamW og RNG. Alle 16 grupper per
deling mottok gradient fra nytt mål ved steg 3 i forsøket.

| TRAIN før | Batcher per variant | Radbesøk per variant | Terminal | Resultat | Sekunder |
|---|---:|---:|---|---|---:|
| 2022 og 2023 | 830 | 212 326 | 2bac866663d0 | 94cf0b4d43c8 | 10 511,4 |
| 2024 | 831 | 212 420 | 5735df7f9fc5 | 1cd2c60609a7 | 10 420,7 |

Begge arkivpar er verifisert. 424 746 radbesøk per variant,
med overlapp. 3 322 oppdateringer til sammen. Ingen modellvalg,
DEV, TEST eller dokumentert handelsverdi.

### WARM og COLD for første retning

24 tester i én kjøring, kilde fd304896b. Gjenbruk alle tre
kronologiske startene. Egen tilstand for AdamW og identiske
tilfeldige trekk i hvert par. Seks modellvarianter i samme jobb.

- WARM brukte 2 721 radbesøk per variant, 24 tekniske oppdateringer.
  Begge varianter var like etter steg 1. Kun forsøket fikk ny
  gradient i sekvensen fra steg 2. Alle 16 grupper med lokale
  og flertidsspesialister per modell hadde kontakt ved steg 3.
  Kontrollens opprinnelige vekter, AdamW og RNG matchet F22W,
  F23W og F24W ved steg 2 og 4. Windows-aktivitet før oppstart
  gikk over av seg selv. Bare vertskontrollen ble tatt på nytt.
  Terminal cc8827e7852c, resultat de6734601f5d, 263,7 s.
- COLD gjenskapte de siste 1 185 radbesøkene per variant og
  12 oppdateringer. Tre identiske par med optimizer og RNG.
  Ingen ny treningsinformasjon. Terminal 2d23a0227a29, resultat
  d6faf9e53cb0, 158,3 s. Begge arkivpar er verifisert.

### Startkontroll i sekvensmodellen

Fryste startmodeller fra F22R, F23R og F24R. 1 661 GPU-batcher,
424 746 radbesøk på seks årsdeler. Tre ekstra CPU-kall for kontakt.
Begge utgangene på samme representasjon med 128 verdier. Alle
fem tidsrammer og åtte familier, inkludert D1. Samme støtte, tap,
gradienter og SHA for skjulte verdier som ved opprinnelig INITIAL.
Alle rad- og tidsakser og de tre nye førstesidene avstemt mot
FRESH_PREFIX. Maks feil i 12 nye gradientprober var 7,93 × 10⁻⁸
avrundet opp. Krav 10⁻⁶. Ved nullstilte utgangsvekter er første
bidrag til den delte gradienten null. WARM bekreftet bidrag
fra den andre oppdateringen. Ingen måling av forbedret retning.

19 samlede tester. Kilde fdb36be98, terminal 262b8b3194b6,
resultat fd5d50c389b0, SOURCE 454, FINAL 10. 866,5 sekunder.
Bruk fresh_sha256 per arm fra resultatet ved montering på
readout.fresh. Behold den originale kontrollen uendret.

### Fasit for første side fra hver ny M5-sluttkurs

| TRAIN før | Rader | NED først | OPP først | Uten retningsmål | OPP av entydige |
|---|---:|---:|---:|---:|---:|
| 2022 | 70 590 | 32 453 | 31 641 | 6 496 | 49,37 % |
| 2023 | 141 736 | 65 696 | 64 032 | 12 008 | 49,36 % |
| 2024 | 212 420 | 98 291 | 96 011 | 18 118 | 49,41 % |

Delingene overlapper. 212 420 unike rader, 424 746 radbesøk.
Én lesing av prisene. 2021 avstemt mot prisbanen. 2022 og 2023
matchet fryste ROLLING_HOUR-mål. Før 2022 ble 265 rader med
senere 24-timersmodning utelatt. Av alle unike rader hadde 9 443
ufullstendig time, 7 066 ingen treff og 1 609 samtidig førstetreff
i én M5. De utelates bare fra det nye betingede tapet.

22 tester samlet. 1 661 batcher med alle årshaler. Største feil
mot utregnet logitgradient 4,34 × 10⁻¹⁹. Kilde 7f0359dd5,
terminal 5d52074770d0, resultat ecbe87a1ad5b, SOURCE 452, FINAL 6.
315,6 sekunder. Ingen sekvenskjøring, tilpasning eller skalering.

### Kommer returen først etter et kjent kvarter?

[FRESH_RETURN 001](gx1/audit/native_m5_post_hit_fresh_return_v1.py)
undersøkte 35 061 overlappende timevinduer med bevegelse siste
15 minutter på minst én da kjent ATR. 34 056 entydige førstetreff.
Forskjell i OPP først etter nedgang minus etter oppgang, i
prosentpoeng. Siste kolonne trekker fra modellens anslåtte forskjell.

| Senere TRAIN | Faktisk forskjell | Anslått | Rest med 95 % intervall |
|---|---:|---:|---:|
| 2022 | +1,44 | +0,83 | +0,61 [−1,13, +1,87] |
| 2023 | +4,05 | −0,40 | +4,45 [+2,34, +6,65] |
| 2024 | −0,06 | −0,17 | +0,11 [−2,03, +1,88] |

I 2024 etter oppgang kom NED først 2 910 ganger, etter et OPP-treff
941 ganger og i samme stolpe som OPP 62 ganger. Etter nedgang kom
OPP først 2 722 ganger, etter NED 1 061 ganger og samtidig 40 ganger
på 5 575 vinduer. Rekkefølge ukjent i samme stolpe. Ingen påvist
generell vendingsregel. 2022 og 2024 feilet begge krav. Ingen
tilpasning eller valg ut fra markedsgrupper.

12 tester, separat beregning på 9 560 syntetiske rader og 79 trekk.
Avstemt 18 måneder og 135 grupper. 10 000 parede fireukerstrekk.
Kilde `a26797653`, terminal `676c66e14f93`, resultat `d4a200083f6c`,
SOURCE 465, FINAL 5. 11,8 sekunder. Ingen nye vekter, DEV eller TEST.

### Førstevalget er følsomt for små endringer i grunnraten

[ROLLING_OFFSET 001](gx1/audit/native_m5_post_hit_rolling_offset_v1.py)
fjernet kun grunnratens loggodds fra RREAD ved måling av første
retning. Standardisering, koeffisienter og øvrige betingede
sannsynligheter var uendret. Rekkefølgen mellom prognoser for OPP
først var uendret. Hvert år valgte vi siden med høyest sannsynlighet
på timer med entydig første treff. Tall i prosent.

| Senere TRAIN | Grunnrate fra fit | Faktisk OPP | Valgt OPP før → etter | Balansert treff før → etter |
|---|---:|---:|---:|---:|
| 2022 | 49,79 | 48,96 | 44,33 → 49,49 | 50,31 → 50,32 |
| 2023 | 49,59 | 49,42 | 30,69 → 42,32 | 49,60 → 49,73 |
| 2024 | 50,63 | 50,96 | 66,93 → 50,38 | 50,25 → 50,99 |

Endret 1 699, 3 766 og 5 451 valg. Absolutt skjevhet falt i 16
av 18 måneder. Årlig reduksjon i prosentpoeng med 95 % intervaller
fra 10 000 parede fireukerstrekk var 4,09 [−4,83, 5,37], 11,63
[11,05, 12,25] og 15,39 [11,28, 16,51]. Første sides Brier og
loggtap økte litt alle år. I 2024 økte Brier fra 0,24985 til 0,24994.
Kalibreringsfeilen økte i 2022 og 2024. Ingen år besto kravene
til bevart kvalitet. I 2024 steg treff NED fra 33,33 til 50,63 %,
mens treff OPP falt fra 67,17 til 51,35 %. Ingen ny terskel eller modell.

Ti tester. Sjekket uavhengig 10 320 syntetiske rader med 47 uttrekk,
alle 18 måneder og 135 grupper. Avstemt tidligere grunnrater og
alle 98 290 entydige utfall. Kilde `3f92c9a03`, terminal `9988ffe2c89c`,
resultat `7a0aceab520c`, SOURCE 463, FINAL 5. 17,4 sekunder.
Ingen oppdatering, DEV eller TEST.

### Prognoser for svingninger begge veier er sterkere enn for første retning

[ROLLING_SWAP 001](gx1/audit/native_m5_post_hit_rolling_swap_v1.py)
gjenskapte RREAD og byttet kun sannsynligheten for første OPP med
den fra referansen. Alle 102 217 senere komplette timer, 15 primære
målinger, seks tilleggsanalyser, 18 måneder og 135 grupper avstemt.
AUC på opprinnelig RREAD med 95 % intervaller fra 10 000 parede
fireukerstrekk. «Kun én» er betinget på framtidig utfall og kan
bare brukes til etterkontroll.

| År | Begge nivåer mot resten | OPP ved kun én side | Skjevhet OPP først før → etter |
|---|---:|---:|---:|
| 2022 | 0,649 [0,639, 0,659] | 0,502 [0,487, 0,517] | −4,62 → −48,86 pp |
| 2023 | 0,686 [0,676, 0,696] | 0,507 [0,484, 0,529] | −18,72 → −49,42 pp |
| 2024 | 0,677 [0,666, 0,687] | 0,516 [0,486, 0,543] | +15,97 → +47,41 pp |

Etter byttet besto rangering og sannsynlighetstap mot enkel
referanse for OPP, NED og begge i alle år. Rangering og Brier
bedre i alle 36 måneder × sider. Returer besto fem av seks
inkludert begge i 2024. NED etter OPP i 2022 feilet.
Kravene for retningsrettelse ble brutt hvert år. I 2024 var
balansert treff 50,05 % etter byttet med 32 408 OPP-valg av
32 947. Ingen variant kvalifisert. Ikke øk epoketallet.

**Kontroll.** Første lesing etter kjøring stoppet på sorteringen
av stoppgrunner i JSON. Kontrollerte først innhold og antall og
gjenskapte original rekkefølge. Bundet rapportrekkefølgen i
RREAD og gjenskapt nøyaktig alle 26, 25 og 100 stoppgrunner
fra lagrede resultater. Ingen relansering. Sju fokuserte tester,
uavhengig beregning på 8 311 syntetiske rader og 47 uttrekk.
Kilde `88a752d74`, terminal `3fa27bf08699`, resultat `791578d68b7e`,
SOURCE 459, FINAL 5. 17,4 sekunder. Ingen trening, DEV eller TEST.

### Sannsynlighet for ny time ved hver M5-sluttkurs

[RREAD 001](gx1/audit/native_m5_post_hit_rolling_readout_v1.py)
brukte 100 442 komplette timer til tilpasning i første halvår av hvert
TRAIN-år. Alle treningsutfall var modne før juli med 24-timersmargin
fra utstedelse. De 102 217 komplette timene i andre halvår ble brukt
til sammenligning. 4 684 ufullstendige timer ble holdt utenfor.
Siste prognose 30.12.2024 kl. 23.55 UTC. Siste timeutfall
31.12.2024 kl. 00.55 UTC, omtrent 722 dager før overleveringen.

Samme M5-spenn delt på ATR14 med og uten 128 fryste kronologiske
sekvensverdier. Fire betingede logistiske modeller per arm og år.
Andel samtidige treff fra tidligere TRAIN. Regn ut alle seks utfall
før måling. Ett treff hver vei teller på begge sider. Ved ny vurdering
brukes ny kurs og ATR. Ingen antatt handel på observerte ekstrempunkter.

**AUC i senere TRAIN** viser rangering. OPP og NED gjelder hvert nivå
innen 60 minutter. Første gjelder timer med entydig første treff.
Tallene viser kontroll og deretter forsøk.

| År | OPP | NED | OPP først | Valgt OPP først | Faktisk OPP først |
|---|---:|---:|---:|---:|---:|
| 2022 | 0,546 → 0,598 | 0,532 → 0,569 | 0,508 → 0,505 | 44,33 % | 48,96 % |
| 2023 | 0,564 → 0,620 | 0,543 → 0,590 | 0,492 → 0,496 | 30,69 % | 49,42 % |
| 2024 | 0,546 → 0,595 | 0,544 → 0,600 | 0,500 → 0,510 | 66,93 % | 50,96 % |

Rangering for treff steg i 36 av 36 kombinasjoner av måned og side.
Brier og loggtap falt i 35 av 36. Unntaket var NED i november 2024.
Begge felles tap falt alle tre år. Kalibreringsfeilen for OPP steg
alle år og for NED i 2023. For første side inneholdt alle årlige
95 %-intervaller for AUC 0,5. I 2024 var det 22 050 OPP-valg mot
16 789 faktiske av 32 947 entydige. Treff OPP 67,17 %, NED 33,33 %,
balansert 50,25 %. Første side i 2024 hadde gjennomsnittlig anslått
OPP-sannsynlighet 50,56 %. Å velge høyeste verdi forsterket skjevheten.

**Retur etter 15 minutter.** Etter oppgang på minst én opprinnelig
M5-ATR i 2024 ble det 3 913 nedtreff innen den nye timen av 5 992.
AUC steg fra 0,535 til 0,586. Motsatt var det 3 823 av 5 575 med
AUC 0,535 til 0,578. Rangering steg begge veier hvert år. For NED
etter OPP i 2022 krysset intervallene for begge tapsforskjeller null.
Dette viser begrenset historisk rangering. Første retning, uavhengig
bekreftelse og netto etter kostnader er uavklart.

**Avstemming.** 10 000 parede fireukerstrekk. Gjenskapte alle 26
stoppgrunner, inkludert åtte tidsrammegrupper med svakere rangering
og begge tap verre. Kontrollert 18 måneder, 135 grupper, alle
treffantall, fordeling av sannsynlighet og førstevalg mot fasit.
14 tester og separat beregning på 3 × 9 200 syntetiske rader.
24 tilpasninger à 12 oppdateringer. Ingen endring av sekvensvekter.
Kilde `852757787`, terminal `0b3eb422b7ed`, resultat `bb1f83ea134e`,
SOURCE 466 og FINAL 11. 20,5 sekunder. Ingen DEV eller TEST.

### Begge veier på en rundtur

[ROLLING_HOUR 001](gx1/audit/native_m5_post_hit_rolling_hour_v1.py)
avstemte [fasiten](gx1/contracts/native_m5_rolling_hour_v1.py) fra hvert
M5-tidspunkt med den eksisterende prisbaneberegningen. Klokke, mangler,
rekkefølge, tid og motbevegelse ble sjekket for begge sider og alle tolv
stolper. 212 508 rader fra 2022–24. På de senere halvårene samsvarte
alle 102 217 komplette timer med MOVE_ABSTAIN.

For hvert steg fra +5 til +60 sammenlignet vi to komplette timer i
samme halvår. Først minst én M5-ATR14 fra første sluttkurs til den
nye sluttkursen. Deretter retur minst én fersk M5-ATR14 fra den nye
sluttkursen målt med høy eller lav. «Oversett» betyr at returen innen
første time aldri traff motsatt nivå målt fra opprinnelig sluttkurs.
Siste kolonne inkluderer returer etter at første time var over.

| Senere TRAIN 2024 | Første bevegelse | Antall | Retur innen første time | Oversett | Retur innen ny time |
|---|---|---:|---:|---:|---:|
| +10 | OPP | 4 512 | 2 801 | 1 646 | 2 932 |
| +10 | NED | 4 282 | 2 832 | 1 563 | 2 957 |
| +15 | OPP | 5 992 | 3 621 | 2 286 | 3 913 |
| +15 | NED | 5 575 | 3 554 | 2 130 | 3 823 |
| +30 | OPP | 8 671 | 4 440 | 2 994 | 5 549 |
| +30 | NED | 7 688 | 4 267 | 2 875 | 5 211 |

Ved +15 i 2022, 2023 og 2024 samlet ble det 21 784 returer innen
første time. 13 421 ble oversett fra første sluttkurs. 23 492 med
retur innen den nye timen. Overlappende observasjoner kan ikke telles
som separate handler. Ingen modellprognoser i denne kontrollen.

Målt fra løpende høy og lav var det i 2024 minst én bevegelse
hver vei i 32 605 av 34 152 komplette timer. Bare 9 746 av disse
hadde adskilte tidsintervaller for første treff hver vei. Denne
fasiten blir for vanlig til å tolke som et signal alene. Prioriter
derfor prognoser fra faktisk kjente M5-sluttkurser. Bevar intervaller
ved usikker rekkefølge og avstå fra antagelser om mulige innganger.

Kilde `2cd4e4e64`, terminal `1516766253d2`, resultat `5e2747d1b552`.
Åtte tester og 2 463 ekstra syntetiske vinduer. SOURCE 440 og FINAL 5.
363,5 sekunder. Ingen modell, oppdatering, DEV eller TEST.

### Ny time ved hver M5-stolpe gir en annen fasit

[MOVE_ABSTAIN 001](gx1/audit/native_m5_post_hit_move_readout_v1.py)
kontrollerte 106 901 tidspunkter fra juli til desember i tre TRAIN-år.
Alle kilderader i hvert vindu var fortløpende. 106 509 nabopar lå fem
minutter fra hverandre. 389 hadde lengre avstand. Ingen utfylling.
102 217 komplette timer med alle tolv framtidige M5-stolper. 4 684
ufullstendige ble holdt utenfor sammenligningen. Vinduene overlapper.

**Én M5-ATR14 kjent ved utstedelse.** Mål fra gjeldende sluttkurs
med høy og lav i neste tolv stolper. Sammenlign med sluttkurs ved +5
og de neste elleve stolpene til +60. Endring er forskjell mellom fire
mulige utfall. Første stolpe er antall med minst ett treff innen +5.

| TRAIN | Komplette | Bare OPP | Bare NED | Begge | Ingen | Første stolpe | Endret utfall |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2022 | 34 139 | 11 154 | 11 701 | 10 350 | 934 | 8 732 | 10 042 |
| 2023 | 33 926 | 11 147 | 11 493 | 9 927 | 1 359 | 8 789 | 10 049 |
| 2024 | 34 152 | 12 073 | 10 957 | 10 110 | 1 012 | 8 602 | 10 013 |

I 2024 ga det 64,95 % med treff opp og 61,69 % med treff ned.
9 917 vinduer traff begge i kjent rekkefølge. 193 traff begge først
i samme stolpe. Først opp 16 789 og først ned 16 158. 12 715 vinduer
nådde minst én grense selv om netto fra +5 til +60 var under én ATR.
Bare 2,96 % traff ingen. Ved tidligere 0,5 ATR traff 21 243 begge og
kun seks ingen. Grensene er målepunkter. Ingen handelsgrense er valgt.
Frekvensene beskriver faktiske utfall, ikke prognosekvalitet.
Forskjellen inkluderer både nytt startnivå og første fem minutter.

**Fast avståelse på det gamle sluttmålet.** Frosne MREAD-sannsynligheter
over 50 % for minst én ATR i absolutt sluttendring fra +5 til +60.
Avståelse er separat fra markeds-FLAT og ukjent. Andelen beholdt blant
store var høyere enn blant mindre i alle tre år og på begge sider.
Alle ni nedre grenser positive ved 10 000 parede fireukerstrekk. Minst
100 eksempler av hver størrelse over åtte uker hver. Ingen år besto
retningskravene på ulike eller store par. Treff på NED falt i 2022 og
2023. I 2023 økte også absolutt skjevhet, Brier og loggtap. I 2024
falt treff på OPP fra 92,03 % til 90,67 % på ulike priser.

I 2024 var 34 152 sluttpar kjent. Av 20 495 store ble 17 071 beholdt.
3 424 store og 3 620 mindre falt bort. Andel store gikk fra 60,01 %
til 62,97 %. Blant 27 082 beholdte ulike par var fortsatt 24 390
OPP-valg mot 14 379 oppganger. Balansert treff 50,65 %. På komplette
timer fra nå ville 9 140 av 10 110 med treff begge veier vært beholdt.
Ingen endring av grense, modell, merkelapper eller treningsadgang.

**Avstemming.** Gjenskapte alle MREAD-tabeller for halvår, måneder,
grupper og feil, samt tidligere retning, første treff og vending.
22 tester. Uavhengig beregning av andeler og blokkvekter på 4 101
syntetiske rader, separat stolpevis klokke- og rekkefølgekontroll på
2 011. Kilde `9e409f73b`, terminal `b131e565a14d`, resultat `8356ce4085b8`,
SOURCE 450 og FINAL 5. Ingen vektoppdateringer, DEV eller TEST.

### Direkte læring av størrelse ga bedre rangering på begge sider

[MREAD 002](gx1/audit/native_m5_post_hit_move_readout_v1.py) er fullført
og forbrukt. Minst én M5-ATR i absolutt sluttendring fra +5 til +60.
Siste lukkede M5-spenn delt på kjent Wilder ATR14, uten og med 128 verdier
fra sekvensmodellen som var fryst før hvert år. To logistiske modeller
per år med tolv Newton-steg hver. Samme treningsrader, grunnrate og
standardisering. Alle døgnutfall modne før juli. 100 453 kjente par
til læring. 552 tidspunkter i modningsmarginen.

| TRAIN juli–desember | Store / kjente | AUC spenn → med sekvens | Δ AUC [95 %] | Brier før → etter |
|---|---:|---:|---:|---:|
| 2022 | 20 982 / 34 152 | 0,53967 → 0,59515 | +0,05547 [0,04642, 0,06835] | 0,23634 → 0,23120 |
| 2023 | 20 073 / 33 926 | 0,54967 → 0,61924 | +0,06957 [0,06353, 0,07684] | 0,24079 → 0,23215 |
| 2024 | 20 495 / 34 152 | 0,54406 → 0,60803 | +0,06397 [0,05659, 0,07180] | 0,23905 → 0,23202 |

Alle ni halvårsgrupper besto. AUC over 0,5 og kontrollen både over
halvåret og innen måned. Positive nedre grenser på begge halvårsforskjeller.
Brier og loggtap lavere i alle tre halvår med øvre grenser under null.
10 000 parede fireukersblokktrekk, minst 100 av hver størrelse over
åtte uker hver. Mot tidligere månedsfasit stemte alle rader, størrelser
og kontrollens AUC. 102 230 kjente, hvorav 107 like priser, 4 671 ukjente.
Vektet Brier 0,238724 → 0,231789 og loggtap 0,670361 → 0,655754.

I andre halvår 2024 steg AUC for størrelse ved oppgang fra 0,54563
til 0,60757 og ved nedgang fra 0,54221 til 0,60891. Ved 18 059 ordnede
vendinger steg den fra 0,54697 til 0,62234. Begge sider slo kontrollen
i alle 18 måneder. To beskrivende avvik blant grupper med dekning.
Utenfor hovedøktene i 2022 falt AUC 0,00123 på 979 par og ved DUDDU
på de fem tidsrammene i 2024 falt den 0,05569 på 309 par.

**Retning.** Uendrede prognoser. På store bevegelser i andre halvår
2024 var 54,02 % OPP mot 90,54 % OPP-valg. Treff OPP 91,25 %, NED
10,29 %, balansert 50,77 %. 11 072 riktige mot alltid OPP med 11 071.
Ingen endring i første treff, vendinger, FLAT eller sekvensvekter.
Gjenbrukt TRAIN, ingen DEV eller TEST. Ingen bekreftet nettofordel.

**Teknisk.** 001 stoppet ved ugyldig årstall først i feltnavn ved
lagring. Ingen modellfil eller senere resultat. Terminal `79031e6b0304`,
SOURCE 454, FINAL 9. 002 brukte prefikset `move_`, samme 22 filer,
oppdeling og kriterier. 316 tester, separat kontroll på 8 720 syntetiske
rader og sju tester etter rettelsen med gjenlesing av 15 felter.
Største restgradient under 7 × 10⁻¹⁸. Kilde `e3870055f`, terminal
`7838b08b3d88`, resultat `165d2567fecd`, SOURCE 458, FINAL 11.

### Styrken på retningsprognosen er et svakt mål på størrelse

[MOVE_RANK 001](gx1/audit/native_m5_post_hit_move_prior_v1.py)
er avsluttet og forbrukt. Absolutt forskjell i OPP- og NED-logit
ved +60 mot siste lukkede M5-spenn delt på Wilder ATR14 ved utstedelse.
AUC er andelen riktig rangerte par med én stor og én mindre endring.
Lik skår gir et halvt treff. Stor er minst én M5-ATR i absolutt endring
fra +5 til +60. 122 590 store av 203 211 kjente inkludert 185 like.
9 297 ukjente utelatt. Faktisk retning brukes bare til etterkontroll.

| TRAIN | Kjent | AUC modell | AUC spenn | Differanse [95 %] | Måneder under spenn |
|---|---:|---:|---:|---:|---:|
| 2022 | 67 764 | 0,47504 | 0,53759 | −0,06255 [−0,07589, −0,04949] | 12/12 |
| 2023 | 67 600 | 0,53349 | 0,54935 | −0,01586 [−0,02315, −0,00710] | 10/12 |
| 2024 | 67 847 | 0,54064 | 0,54748 | −0,00684 [−0,01887, +0,00337] | 7/12 |

I 2024 var AUC for OPP 0,54327 mot 0,54604, for NED 0,53769 mot
0,54903. På 35 693 ordnede vendinger 0,54076 mot 0,54749. Med bare
par fra samme måned 0,53983 mot 0,54747. Størst avstand blant økter
i New York (−0,04941), blant støttede tidsrammekombinasjoner i UDUDU
(−0,09770 på 260 par). Beskrivende grupper. Årsintervallet for 2024
rommer null. Den enkle referansen viser heller ingen dokumentert
økonomisk fordel.

Alle ni primære sammenligninger hadde dekning og feilet. Krav per år
samlet og på begge sider var AUC over 0,5 og over referansen årlig og
innen måned. Begge årlige forskjeller krevde positiv nedre grense ved
10 000 parede fireukersblokktrekk. Minst 100 av hver størrelse over
åtte uker hver. 206 tester, uavhengige par og blokkvekter på 1 460
syntetiske rader. To AUC-beregninger, identiske tabeller for retning,
første treff, vendinger og størrelse, avstemte måneder og grupper.
Kilde `d5102b444`, terminal `93b7e0164f73`, resultat `82b58200e4d8`,
SOURCE 440, FINAL 5. Ingen vektoppdatering, DEV eller TEST.

### Små sluttendringer skjuler ofte store bevegelser i begge retninger

[MOVE_SIZE 002](gx1/audit/native_m5_post_hit_move_prior_v1.py) er
fullført og forbrukt. Uendrede kronologiske prognoser trent før hvert
prøveår. Sammenligning av sluttkursene ved +5 og +60 minutter ga 203 026
kjente ulike prispar, 185 like og 9 297 ukjente. Wilder ATR14 fra M5 var kjent ved
utstedelse. Framtidig bevegelse brukes kun til etterkontroll.

**Store bevegelser.** Minst én M5-ATR i absolutt sluttendring. Treff
på OPP og NED måles hver for seg. Skjevhet er andel OPP-valg minus
faktiske oppganger i prosentpoeng.

| TRAIN | Antall | Faktisk OPP | Valgt OPP | Treff OPP / NED | Balansert treff | Skjevhet [95 %] |
|---|---:|---:|---:|---:|---:|---:|
| 2022 | 41 354 | 49,14 % | 36,59 % | 37,05 / 63,86 % | 50,45 % | −12,55 [−20,99, −2,38] |
| 2023 | 40 578 | 49,78 % | 69,49 % | 70,40 / 31,40 % | 50,90 % | +19,71 [14,25, 27,13] |
| 2024 | 40 658 | 52,88 % | 91,16 % | 91,68 / 9,44 % | 50,56 % | +38,28 [36,10, 39,81] |

Bare positiv OPP-skjevhet blant store bevegelser i 2024 var primær.
Krevde positiv nedre 2,5-persentil i 10 000 parede fireukersuttrekk
og minst 100 valg og utfall per side over åtte uker. OPP-skjevhet i
alle tolv måneder. Månedlig standardavvik i OPP-valg 1,30 poeng mot
2,44 for fasiten. Svakest i nedtrend med 49,21 % balansert treff på
5 058 par, svakeste måned april med 49,30 %. 19 712 av 21 500 oppganger
og 1 808 av 19 158 nedganger riktig. 20 flere treff enn alltid OPP.
AUC 0,51293. Øvrige observasjoner er beskrivende.

**FLAT og vendinger i 2024.** 14 201 ulike par endte under 0,5 ATR i
absolutt endring. 9 279 av disse passerte begge grenser på ±0,5 ATR
fra +5 i kjent rekkefølge. Ytterligere 823 hadde første treff på begge
sider i samme bar. En liten nettoendring kan altså skjule en vending.
Av 5 424 kjente ulike par etter en første M5-bar med høy–lav under
0,5 ATR hadde 2 784 minst én ATR i påfølgende nettoendring. Ved et
første spenn fra 0,5 til under 1 ATR var det 19 912 av 34 794. En rolig
første bar er ikke bevis for en rolig time. Ingen ny FLAT-grense valgt.

**Beste tenkelige filtrering.** Behold alle store endringer og la alle
gjenværende valg stå fast. Blant mindre endringer var 12 287 falske
OPP. Selv om bare disse fjernes ved hjelp av fasiten, gjenstår 14 659
flere OPP-valg enn faktiske oppganger på 55 501 par (+26,41 poeng).
Kontrollert for alle mulige antall fjernede falske OPP. Grensen sier
ingenting om effekten av ny trening.

**Kontroll.** 001 stoppet på fire forventede regimer. Eieren har også
en gruppe for uavklart retning, tom i alle tre år. Ingen resultatfil.
Terminal `9498c05033d9`. 002 krevde alle fem navn og samme total, med
identiske 19 filer og samme målekrav. 201 tester først, ni etter
rettelsen. Separat kontroll på 2 161 syntetiske rader. Avstemte alle
36 måneder, 15 regimegrupper og opprinnelige prognoser. 6,18 sekunder.
Terminal `5b677bc5f703`, resultat `d1334e13700b`, SOURCE 443, FINAL 5.
Se `paired_path_goal.evidence.post_hit_move_size`. Ingen nye modellkall,
vektoppdateringer, DEV, TEST eller uavhengig bekreftelse.

### Fjerning av felles skift etter AdamW ga dårligere rangering

[CLOCK_PROJECT 001](gx1/audit/native_m5_post_hit_clock_moments_v1.py)
er forbrukt og forkastet. Samme fryste modell, momenter og ordinære
gradient som CLOCK_GRAD 002. Etter AdamW fjernet vi fra endringen i
OPP- minus NED-vektene ved +60 bare komponenten langs snittet av
skjulte verdier på ukens planlagte rader. Konstantleddet beholdt
sitt ordinære steg. Hvert av 78 ukepar startet på nytt.

| Senere TRAIN | Riktige før → etter | Treff OPP / NED i antall, endring | OPP-avvik i poeng | AUC |
|---|---:|---:|---:|---:|
| 2022 | 16 774 → 16 734 | −160 / +120 | −15,58 → −16,42 | 0,50015 → 0,49947 |
| 2023 | 17 028 → 17 039 | −258 / +269 | +19,13 → +17,55 | 0,51945 → 0,51878 |
| 2024 | 17 371 → 17 362 | −34 / +25 | +40,50 → +40,33 | 0,50821 → 0,50760 |
| Samlet | 51 173 → 51 135 | −452 / +414 | +14,65 → +13,79 | 0,51276 → 0,51231 |

Samme krav som CLOCK_CENTER. Brier, loggtap og loggtap ved ordnede
vendinger steg hvert år. I 2024 falt treff på OPP fra 92,83 til 92,63 %
og treff på NED steg fra 8,47 til 8,63 %. Månedlig standardavvik i
OPP-valg gikk fra 1,48 til 1,49 poeng mot 2,22 for faktiske utfall.
AUC-endring −0,000613 [−0,001088, −0,000145], Brier +17,02 [7,61, 30,89]
milliondeler. 10 000 parede trekk av fire ukepar innen år. Svakest
med dekning i 2024 var MTF DUUUU med 49,08 % balansert treff på
1 949 par. 19 av 50 grupper hadde dekning.

Avstemte 34 stopp, 200 grupper og 36 måneder. 214 tester og seks
sammenligninger med PyTorch AdamW og uavhengig projeksjon. Største
avvik i vektbidrag fra null ved ukesnittet var under 1,56 × 10⁻¹⁸.
To vertskontroller stanset før plan, først med ekstra loggprosess og
så med sppsvc. Fersk full kontroll besto uten omstart. Ni fryste filer,
11,85 sekunder. Terminal `3a9a499dde33`, resultat `0069cef85143`,
SOURCE 415, FINAL 5. Se `paired_path_goal.evidence.post_hit_clock_project`.
Siste utstedelse 27.12.2024 kl. 22 UTC, modnet 28.12 kl. 22 UTC,
omtrent 725 og 724 dager tidligere. Ingen modellkall, vektendringer,
DEV eller TEST.

### Ingen stabil bedring i retningsskillet innen måned

[ANNUAL_SIGNAL 001](gx1/audit/native_m5_post_hit_annual_head_v1.py)
er fullført og forbrukt. Samme to modellpar og 135 313 avgjørbare
TRAIN-rader som ANNUAL_STEP. Forskjell i gjennomsnittlig +60-logit
mellom faktiske OPP og NED. Et felles nivåskift faller bort. Kun
OPP–NED-par innen samme måned. 95 144 454 par i 2023 og 95 641 091 i
2024 med gjenbruk av rader. Antall par beregnet på nytt i hvert av
10 000 parede fireukersuttrekk innen år.

| Senere TRAIN | Før → etter siste treningsår | Endring med 95 % intervall | Bedre måneder |
|---|---:|---:|---:|
| 2023 | 0,002104 → 0,004775 | +0,002671 [−0,000030, +0,005383] | 7 av 12 |
| 2024 | 0,003142 → 0,002438 | −0,000704 [−0,002659, +0,000953] | 5 av 12 |

**Begge rekkefølger.** I 2023 bidro utgangslaget og de skjulte verdiene
med +0,001284 og +0,001387 eller +0,000980 og +0,001691. I 2024 var
bidragene +0,000409 og −0,001113 eller +0,000107 og −0,000811.
Svakest i 2024 var nedtrend, fra 0,007606 til 0,003283, endring
−0,004323 [−0,010008, +0,002536]. I 2023 ga samme regime størst
økning (+0,005418). Intervallene tillater ingen sikker konklusjon om
forverring i 2024. Se ANNUAL_STEP for treff, rangering og banetap.

For hver av to påstander krevde vi positiv nedre 2,5-persentil
i begge år og begge rekkefølger og positivt bidrag i fire regimer
i hvert år. Ensidig Bonferroni for de to delene. Minst 100 utfall per
side per måned totalt, og over åtte uker i hvert år og regime. Dekning
bestått. Ni brudd for utgangslaget og ti for skjulte verdier. Ingen
grunn til å velge eller fryse én del av modellen på dette grunnlaget.

211 tester. Uavhengig sjekk med gjennomsnittlige skjulte verdier på
3 679 syntetiske rader. Avstemte alle 70 estimater fra månedstall,
kontrollerte begge rekkefølger og alle stopp. 13 fryste filer, 14,65
sekunder, ingen modellkall, oppdateringer, DEV eller TEST. Terminal
`b4072da713fc`, resultat `e3e17f315de9`, SOURCE 471, FINAL 5.
Se `paired_path_goal.evidence.post_hit_annual_signal`.

### Utgangslaget forklarer mest av dreiningen mot OPP

[ANNUAL_STEP 001](gx1/audit/native_m5_post_hit_annual_head_v1.py) er
fullført og forbrukt. Sammenlignet de to siste årskontrollpunktene i
hver kronologiske deling. F23R steg 277 → 554 og F24R steg 554 → 831.
Samme startår 2021, samme normalisering og grunnrate innen deling.
Begge bruker statistikk fra hele treningsdelen før prøveåret. Ingen
påstand om generalisering inne i treningsdelen. Alle fem tidsrammer
beholdt. 555 nye grupper fra nest siste kontrollpunkt. Prognoser lagret
før fasit ble åpnet. Gjenbrukte sluttmodellens verdier og kontroller.

Av 141 627 tidspunkter var 1 200 utenfor planen. De 140 427 planlagte
omfatter 4 980 ukjente og 134 like priser. Retning gjelder 135 313
kjente ulike priser fra +5 til +60. Tabellen viser prosent før og etter
siste treningsår. Treff på OPP og NED måles hver for seg.

| Senere TRAIN | Par | Faktisk OPP | Valgt OPP | Treff OPP | Treff NED | Balansert treff | Riktige |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2023 | 67 525 | 49,65 | 30,21 → 67,62 | 30,93 → 68,20 | 70,50 → 32,94 | 50,72 → 50,57 | 34 341 → 34 064 |
| 2024 | 67 788 | 52,24 | 57,20 → 91,99 | 58,24 → 92,40 | 43,94 → 8,46 | 51,09 → 50,43 | 34 849 → 35 460 |

**Forhåndsbundet kontroll.** Endring i OPP minus NED ved +60 på alle
planlagte tidspunkter. Regnet først med endrede skjulte verdier og
deretter med endrede vekter og konstantledd, samt i motsatt rekkefølge.
Ingen prognoser med blandede modelltilstander. I 2023 var bidragene
fra utgangslaget og de skjulte verdiene +0,05908 og +0,01212 eller
+0,05769 og +0,01351. I 2024 var de +0,08777 og −0,03155 eller
+0,07619 og −0,01997. Skjulte verdier motvirket altså skiftet i 2024.

Minste margin fra utgangslaget utover absolutt gjennomsnittlig bidrag
fra skjulte verdier måtte overstige 0,00002 i begge rekkefølger hver
måned. Laveste månedsmargin var +0,03729 og +0,03739. Samme krav til nedre
2,5-persentil i hvert år og hvert av fire regimer per år. 10 000 parede
trekk av fire sammenhengende UTC-uker innen år. Minst 100 utfall per
side over åtte uker. 95 % intervaller for årsmarginen var [0,04127,
0,04622] og [0,05060, 0,06356]. Laveste nedre grense var +0,03531 og
+0,01798, begge i nedtrend. Alle ti krav besto. Kun denne oppdelingen
av nivåendringen var primær. Resten er beskrivende.

**Treff.** I 2024 ga 12 097 flere riktige OPP og 11 486 færre riktige
NED til sammen 611 flere riktige. Det var 48 flere enn ved å velge
OPP hver gang. Ved lik vekt på begge retninger falt treff med 0,66 poeng
[−1,27, −0,09]. Bare én måned ble bedre på dette målet. Tilsvarende
endring i 2023 var −0,15 poeng og −277 riktige. Modellen valgte oftere
OPP i alle 24 måneder. Månedlig standardavvik for OPP-valg steg fra
8,92 til 10,32 poeng i 2023 og falt fra 9,61 til 1,15 i 2024. Fasiten
varierte med 2,06 og 2,00 poeng. Med minst 100 valg og utfall på hver
side over åtte uker i begge modeller var 37 av 50 grupper dekket i
2023 og 28 i 2024. Svakest etter siste år var MTF DDDDU i 2023
(47,62 % på 4 450 par) og UDDUU i 2024 (49,09 % på 1 337 par).
Nedtrend i 2024 ga 49,48 % på 8 647 par.

**Rangering og sannsynligheter.** AUC steg fra 0,50931 til 0,51141
og fra 0,50941 til 0,51104. Begge endringsintervaller omfatter null.
Innen samme måned, vektet med antall OPP–NED-par, gikk AUC fra 0,51552
til 0,51948 i 2023 og fra 0,51501 til 0,51250 i 2024. Brier steg fra
0,249931 til 0,250234 i 2023 og falt fra 0,249804 til 0,249434 i 2024.
Etterkontroll av 2024 ga −369,96 milliondeler i Brier. Kvadrert feil i
månedssnittet bidro −370,48 og resten +0,52, vektet etter antall rader.

**Første treff og vendinger.** Loggtap for første treff gikk fra
0,882647 til 0,880575 i 2023 og fra 0,884508 til 0,885894 i 2024.
Brier for OPP så NED og NED så OPP økte med 0,000122 og 0,000036
i 2023. Endringene i 2024 var −0,000095 og +0,000252. Riktig
sluttretning etter ordnede dobbeltreff gikk fra 17 806 til 17 543
av 34 945 og fra 18 243 til 18 600 av 35 655.

227 tester og separat syntetisk kontroll. Avstemte to modellpar,
100 grupper, 24 måneder, begge beregningsrekkefølger, retningsbytter
og alle ti intervallkrav. Største avvik ved gjenskaping under 1,16 × 10⁻⁷.
362,38 sekunder. Terminal `99fb56a00636`, resultat `41ff5a4998bc`,
SOURCE 470 og FINAL 12. Se `paired_path_goal.evidence.post_hit_annual_step`.
Ingen vektoppdatering, valg av modell, DEV, TEST eller urørt bekreftelse.
Dette gir ingen konklusjon om FLAT, separate prognoser på hver tidsramme
eller netto handelsnytte.

### Endringen siste time dempet skjevheten og svekket rangeringen

[HOUR_CHANGE 001](gx1/audit/native_m5_post_hit_annual_head_v1.py) er
fullført og forbrukt. Juli–desember i hvert prøveår. Ved planlagt
utstedelse brukte vi forskjellen i +60-skår mellom nå og nøyaktig
60 minutter før. Et konstant bidrag faller bort. Begge skårene kom fra
samme fryste modell. To uavhengige klokkeoppslag fant de samme
101 332 parene. Ved 4 657 manglende tidligere tidspunkter beholdt
vi den opprinnelige skåren. Kontroll mot endringen i de 128 skjulte
verdiene med samme vekter ga største avvik under 1,62 × 10⁻⁷.

Av 106 901 tidspunkter var 912 utenfor planen, 3 759 utfall ukjente
og 107 hadde lik pris. Tabellen gjelder kjente ulike priser fra +5
til +60. Skjevhet er OPP-valg minus faktiske OPP i prosentpoeng.
Kronologisk referanse → endring siste time.

| TRAIN andre halvår | Par | OPP-skjevhet | Balansert treff i % | AUC | Riktige |
|---|---:|---:|---:|---:|---:|
| 2022 | 34 123 | −9,69 → +2,08 | 50,04 → 49,99 | 0,50129 → 0,50195 | 17 175 → 17 050 |
| 2023 | 33 884 | +18,80 → +0,83 | 50,81 → 50,46 | 0,51186 → 0,50567 | 17 166 → 17 097 |
| 2024 | 34 116 | +38,52 → −3,20 | 50,53 → 51,06 | 0,51755 → 0,51107 | 18 091 → 17 416 |
| Samlet | 102 123 | +15,87 → −0,10 | 51,20 → 50,49 | 0,51822 → 0,50658 | 52 432 → 51 563 |

**2024.** Faktisk OPP 53,01 %. OPP-valg 91,53 → 49,81 %. Treff OPP
92,03 → 50,81 %, treff NED 9,03 → 51,32 %. Vi mistet 7 455 riktige
OPP og fikk 6 780 flere riktige NED. Brier økte med 0,000904
[0,000217, 0,001678] og loggtap med 0,001810 [0,000433, 0,003359].
Endret gjennomsnittsfeil bidro +0,000775 til Brier, svakere samvariasjon
+0,000162 og endret spredning −0,000032. AUC-endring −0,00648
[−0,02002, +0,00293]. Svakest med dekning var MTF DDUUU med 46,76 %
balansert treff på 3 255 par. Svakeste måned var juli med 49,53 %.

**Samlet.** Andelen faktiske OPP varierte med et månedlig standardavvik
på 2,86 poeng. For valgene gikk det fra 23,69 til 0,93. Gjennomsnittlig
absolutt månedsskjevhet falt fra 23,92 til 3,06 poeng. AUC steg i fire
måneder og antall riktige i sju. Treff OPP gikk fra 67,49 til 50,82 %
og treff NED fra 34,91 til 50,16 %. Riktige sluttretninger på 53 650
ordnede dobbeltreff gikk fra 27 284 til 26 986. Samlet AUC-endring
−0,01163 [−0,02122, −0,00074]. Brier og loggtap økte med 0,000209
og 0,000418. Begge intervallene omfatter null. Svakeste dekkede
gruppe var MTF UDUUD med 44,13 % balansert treff på 633 par.

**Forhåndsbundne krav.** Samme krav som DIFIT og i tillegg positiv
nedre grense for AUC-endring i 2024 og samlet. 10 000 parede trekk
av fireukersblokker innen år, ujusterte 95 % intervaller. 100 valg
og utfall per side over åtte uker. 64 stoppgrunner, derav 47 grupper
med svakere balansert treff og begge tap verre. 71 grupper uavklart.
Ingen utvelgelse eller endring av terskel.

**Etterkontroll.** På OPP–NED-par innen samme måned, vektet med
antall slike par, falt AUC fra 0,51599 til 0,50631. Fallet gjaldt
alle tre år. Denne oppdelingen er beskrivende. Avstemte alle 18 måneder
og 200 grupper mot referansene fra DIFIT, inkludert PCONTRAST, første
treff og ordnet motsatt treff. Gjenskapte årsresultater for antall og
tap fra månedene og kontrollerte alle stoppgrunner og dekningsmangler.

204 tester og egen sekvensiell kontroll av 19 910 syntetiske rader.
18,32 sekunder. Terminal `a619a116ea2b`, resultat `21a84d4648bf`,
SOURCE 463 og FINAL 5. Se `paired_path_goal.evidence.post_hit_hour_change`.
Ingen nye modellkall, oppdateringer, DEV, TEST eller urørt bekreftelse.

### Spredte treningsrader ga svakere prognoser på senere TRAIN

[Målingen](gx1/audit/native_m5_post_hit_spread_score_v1.py) er avsluttet.
De seks fryste modellene produserte prognoser før fasiten ble åpnet.
1 664 grupper, 996,4 sekunder, ingen vektoppdateringer. Alle opprinnelige
+60-prognoser, første og ordnede motsatte treff ble gjenskapt eksakt.
Av 212 508 tidspunkter var 9 297 ukjente og 185 hadde lik pris. Retning
gjelder 203 026 kjente ulike sluttkurser ved +5 og +60. Lik kurs gir
ikke bevis for FLAT som handelsvalg. Ingen DEV eller TEST i forsøket.

Hver rad viser kronologisk → spredt. Skjevhet er andel OPP-valg minus
andel faktiske oppganger i prosentpoeng. Treff er balansert treff i prosent.

| Senere TRAIN | Par | OPP-skjevhet | Treff | Riktige | Brier |
|---|---:|---:|---:|---:|---:|
| 2022 | 67 713 | −13,63 → +20,44 | 50,37 → 49,97 | 34 274 → 33 610 | 0,250047 → 0,253812 |
| 2023 | 67 525 | +17,97 → −10,86 | 50,57 → 50,83 | 34 064 → 34 373 | 0,250234 → 0,255052 |
| 2024 | 67 788 | +39,75 → +0,06 | 50,43 → 50,63 | 35 460 → 34 387 | 0,249434 → 0,261039 |
| Samlet | 203 026 | +14,70 → +3,22 | 51,02 → 50,40 | 103 798 → 102 370 | 0,249905 → 0,256637 |

**Retning og stabilitet.** Av 102 220 oppganger traff modellene henholdsvis
67 532 og 55 166. Av 100 806 nedganger traff de 36 266 og 47 204.
Samlet AUC gikk fra 0,51474 til 0,50729. Loggtap økte fra 0,69296 til
0,70699. Gjennomsnittlig absolutt månedsskjevhet falt fra 24,64 til
19,97 prosentpoeng. 22 av 36 måneder fikk mindre absolutt skjevhet,
16 fikk flere riktige, 34 fikk verre Brier. I 2024 var 52,24 % OPP.
Modellene valgte OPP i 91,99 og 52,30 %. Nytt månedlig avvik varierte
fra −37,86 til +25,93 prosentpoeng. Månedlig standardavvik i OPP-andel
var 2,00 for fasiten og 19,28 for den nye modellen. I nedtrend i 2024
var ny OPP-skjevhet fortsatt +21,14 poeng, balansert treff 48,68 % og
AUC 0,4902. I opptrend var skjevheten −30,88 poeng. Svakeste dekkede
gruppe i 2024 var MTF UUDUU med 47,09 % balansert treff på 1 442 par.
Samlet var DUDUU svakest med 46,91 % på 924 par. Ingen gruppeutvelgelse.

**Andre låste mål.** Samlet balansert treff ved +5 steg fra 50,21 til
50,36 %, ved +10 fra 50,050 til 50,055 %. Første treff fikk litt lavere
loggtap, 0,884202 → 0,883826. Brier for OPP så NED økte fra 0,192301
til 0,192772 og for NED så OPP fra 0,194014 til 0,194419.

**Dobbeltsjekk.** Separat rekonstruksjon fra alle 36 måneder bekreftet
treff per side, skjevhet og tap. 10 000 parede trekk i fireukersblokker
innen år ga 95 % intervall [−1,44, +0,03] prosentpoeng for endret
balansert treff og [+0,00529, +0,00842] for endret Brier. Av 1 000
sammenligninger i 50 grupper over år og samlet ga én million trekk og
Holm-korreksjon 82 forverringer, hvorav 79 stabile mot simuleringsfeil.
260 forble uavklart. Egen beregning fra overskridelsestall ga samme 82.
Svakere Brier gjelder alle tre år. Standardavviket i oppgitt P(OPP)
økte fra 1,90 til 8,85 prosentpoeng. Økt varians bidro +0,007476 til
Brier, endret gjennomsnitt −0,000036 og bedre samvariasjon −0,000707.
Dette forklarer regnestykket. Årsaken i modellen er fortsatt uavklart.

I de gjenbrukte rapportene betyr `history` ny fordeling og `recent`
kronologisk kontroll for denne målingen. Se
`paired_path_goal.evidence.post_hit_spread_score`. Terminal
`9c93cd1d070a`, resultat `b3408c464e81`, SOURCE 432 og FINAL 13.
Ingen uavhengig bekreftelse eller lønnsomhet påvist.

### Både siste lag og signalet langs vektenes retning fikk større utslag

[Forhåndsbundet kontroll](gx1/audit/native_m5_post_hit_spread_variance_v1.py)
er fullført og forbrukt. Samme 203 026 par. Variansen i +60-forskjellen
mellom OPP- og NED-logitene økte innen alle 36 måneder. For hver måned
er variansen produktet av kvadrert lengde på vektforskjellen og variansen
i signalet langs dens enhetsretning, med avrundingen i lagrede prognoser.
Vi delte samspillet likt. Separat rekonstruksjon med begge rekkefølger
for faktorbyttet bekreftet alle bidragene.

| Senere TRAIN | Variansfaktor | Vektlengdens andel av økningen | Signalets andel |
|---|---:|---:|---:|
| 2022 | 9,95 | 44,1 % | 55,9 % |
| 2023 | 17,37 | 49,7 % | 50,3 % |
| 2024 | 50,84 | 37,8 % | 62,2 % |
| Samlet | 26,33 | 42,0 % | 58,0 % |

10 000 parede trekk med fireukersblokker innen hvert år. Samlet 95 %
intervall for vektenes bidrag minus signalets var [−0,01721, −0,01256].
I 2023 var det [−0,00272, +0,00202]. Forhåndskravet om samme klart
dominerende faktor i alle år ble dermed ikke oppfylt. Behold avslaget.
188 tester, 12 fryste filer, ingen modellkall, gradienter eller oppdateringer.
Terminal `b565472d57a3`, resultat `6c09660859d2`, SOURCE 435 og FINAL 5.
Se `paired_path_goal.evidence.post_hit_spread_variance`.

### Endringen i de skjulte signalene ga størst utslag

[Kontroll av retningen](gx1/audit/native_m5_post_hit_spread_axis_v1.py)
er avsluttet og forbrukt. Behold forkastelsen av den spredte fordelingen.
På de opprinnelige 128 signalene fra CLOCK_GRAD 002 skiftet vi først
enhetsretning i beregningen av varians. Så holdt vi den nye retningen
fast og målte resten. Siste ledd inkluderer samspill med ny retning og
avrunding. Dette er én bestemt rekkefølge og ingen isolert årsak i en
enkelt indikator, tidsramme eller nevron. Ingen prognose ble erstattet.

| Andel av økningen i varians | Vektlengde | Vektretning på gamle signaler | Endret signal i ny retning |
|---|---:|---:|---:|
| 2022 | 44,05 % | +4,48 % | 51,47 % |
| 2023 | 49,65 % | −7,69 % | 58,03 % |
| 2024 | 37,81 % | −2,61 % | 64,80 % |
| Samlet | 42,00 % | −3,73 % | 61,73 % |

Siste bidrag oversteg virkningen av endret vektretning i hver måned
og var størst av tre i 33 av 36 måneder. Alle tre års 95 % intervaller
for differansen lå over null. Samlet differanse var 0,06320
[0,05663, 0,06691] i varians. Alle tidligere trekk og de opprinnelige
logitene ble kontrollert, største logitavvik 1,16 × 10⁻⁷. Uavhengig
rekonstruksjon fra 36 månedsvarianser og seks vektnormer ga samme tall.
190 tester. Ingen modellkall eller trening. Terminal `6618dad3f529`,
resultat `a60632f2232c`, SOURCE 444 og FINAL 5.
Se `paired_path_goal.evidence.post_hit_spread_axis`.

### Fjerning av fellesnivået kostet 855 riktige prognoser

[COMMON_MODE](gx1/audit/native_m5_post_hit_common_mode_v1.py) er fullført
og forbrukt. Tre kronologiske modeller, 203 026 kjente ulike par, alle
utstedelser i senere TRAIN i 2022–2024. Fra hver +60-logitforskjell
trakk vi gjennomsnittet av radens 128 signaler ganger summen av OPP-
minus NED-vektene. Ingen historisk kalibrering eller terskelendring.
Uendret likhetsmasse, +5, +10, første treff og begge ordnede vendinger.
I denne rapporten er `recent` original og `history` beregnet uten fellesnivå.

| År | OPP-skjevhet i prosentpoeng før → etter | Riktige før → etter | Balansert treff i prosent | AUC før → etter |
|---|---:|---:|---:|---:|
| 2022 | −13,63 → +16,93 | 34 274 → 34 047 | 50,37 → 50,55 | 0,50376 → 0,50335 |
| 2023 | +17,97 → +12,42 | 34 064 → 34 204 | 50,57 → 50,74 | 0,51141 → 0,51134 |
| 2024 | +39,75 → +11,42 | 35 460 → 34 692 | 50,43 → 50,57 | 0,51104 → 0,50990 |
| Samlet | +14,70 → +13,59 | 103 798 → 102 943 | 51,02 → 50,61 | 0,51474 → 0,50808 |

**Beslutning.** Forkast endringen. 1 556 færre rette OPP, 701 flere
rette NED. Absolutt skjevhet bedret seg i 29 måneder, snitt fra 24,64
til 14,54 poeng. AUC falt i alle tre år. Samlet AUC-endring −0,00666
[−0,01230, −0,00234] fra 10 000 parede fireukersutvalg. Endring i
Brier +0,000140 [−0,000002, +0,000316] og loggtap +0,000279
[−0,000004, +0,000632]. Begge tapsintervaller omfatter null.
Seks Holm-utslag på 1 000 kontroller, alle i 2022 blant sterkeste 5,
10 og 20 % etter PCONTRAST. 245 uavklart. I 2024 var svakeste dekkede
gruppe UUDUU med 47,52 % på 1 442 par. Samlet var DDDUD svakest med
48,96 % på 3 259. Ingen gruppevalgte forslag.

**Hvorfor kan hvert år bli bedre i balansert treff og summen verre?**
Andelen OPP og NED varierer mellom årene. Samlet beregning vekter
år etter antall faktiske OPP og NED hver for seg. Ved samme årsvekt
på begge sider, proporsjonalt med antall par, økte treffet 0,163
prosentpoeng. Ulike årsvekter for hver side bidro −0,576 poeng.
Netto −0,413. Bare 33,31 % av alle OPP/NED-par i samlet AUC var
fra samme år og samme modell. For de parene var AUC 0,50873 → 0,50819,
mot 0,51774 → 0,50803 mellom år. Innen samme måned 0,51515 → 0,51453.
Et senere tidspunkt kan inneholde informasjon om en tidligere bevegelse.
Disse oppdelingene etter målingen er beskrivende.

**Grense for binære valg.** Gitt samme kjente par, ingen like skårer og
ingen svekkelse i treff på noen side, må antallet riktige øke minst
like mye som absolutt endring i antall OPP-valg. I 2024 traff kontrollen
32 721 OPP og 2 739 NED. Å gå fra 62 358 OPP-valg til akkurat 35 412
faktiske oppganger ville krevd minst 62 406 av 67 788 riktige (92,06 %).
Dette illustrerer kravet. Tidligere forsøk krevde redusert avvik,
aldri null avvik. Ingen endring av kravene i ettertid. FLAT og
usikkerhet må behandles separat fra prislikhet og råvalgene her.

188 tester. Kontrollert på nytt fra månedstall og fra én million
trekk per støttet Holm-sammenligning. Terminal `5064d7c46e06`, resultat
`a99b91da5191`, SOURCE 449 og FINAL 5.
Se `paired_path_goal.evidence.post_hit_common_mode`.

### Rangering mot tidligere skårer var positiv samlet og usikker i to år

[POST_HIT_PAST_RANK](gx1/audit/native_m5_post_hit_past_rank_v1.py)
er fullført og forbrukt. Kun fryste kronologiske +60-prognoser.
En prognose fikk +1 mot lavere, −1 mot høyere og null mot like skårer.
Referanser var alle tidligere planlagte prognoser i samme UTC-måned,
minst én time gamle. Ukjente og like tidligere utfall var med.
Hvert tidspunkt fikk vekten én. 431 av 203 026 kjente ulike par manglet
tidligere sammenligningsgrunnlag. Rangskille er snittrang ved OPP
minus snittrang ved NED, målt på en rangskala fra −1 til +1.

| Senere TRAIN | Par med historikk | Rangskille | 95 % intervall | Positive måneder for begge mål |
|---|---:|---:|---:|---:|
| 2022 | 67 569 | 0,02012 | [−0,00255, 0,04721] | 8 av 12 |
| 2023 | 67 382 | 0,03320 | [0,00449, 0,05628] | 9 av 12 |
| 2024 | 67 644 | 0,02037 | [−0,00049, 0,03662] | 8 av 12 |
| Samlet | 202 595 | 0,02401 | [0,00927, 0,03655] | 25 av 36 |

Det andre målet var snittet av rang ganger (OPP-indikator minus
TRAIN-grunnrate). Samlet 0,00596 [0,00224, 0,00907]. 10 000 trekk
med fireukersblokker innen hvert år. Positive punktmål i alle tolv
femminuttsfaser. Begge intervaller dekket null i 2022 og 2024.
**Ikke bestått.** Samlet svakeste dekkede gruppe var DDDUD, −0,03142
på 3 247. I 2024 var UUDUU svakest, −0,04499 på 1 442. Ingen utvelgelse.
Rangskillet er verken treffprosent eller økonomisk gevinst.

Egen avstemming av alle 36 måneder og alle 12 faser per vindu.
181 tester. Terminal `c8e4b3d5f872`, resultat `c4accbb7b92f`,
SOURCE 423 og FINAL 5. Ingen modellkall, DEV eller TEST i denne målingen.
Se `paired_path_goal.evidence.post_hit_past_rank`.

### Ingen stabil rangering på gjenbrukt DEV

[DEV_RANK](gx1/audit/native_m5_post_hit_dev_rank_v1.py) er fullført og
forbrukt. Samme rangmål på de to arkiverte prognosefilene fra uendret
kronologisk modell ved steg 1 109. Ingen ny prognose eller tilpasning.
100 439 av 100 655 kjente ulike utfall hadde historikk. Q2 og juni er
delmengder av H1. Juni har under åtte uker og vises bare beskrivende.

| Gjenbrukt DEV | Med historikk | Rangskille | 95 % intervall | Begge mål positive |
|---|---:|---:|---:|---:|
| 2025 | 67 379 | 0,00616 | [−0,01579, 0,02974] | 6 av 12 måneder |
| H1 2026 | 33 060 | 0,00162 | [−0,02631, 0,02207] | 3 av 6 måneder |
| Q2 2026 | 16 514 | 0,01323 | [−0,01840, 0,02924] | 2 av 3 måneder |
| Juni 2026 | 5 481 | 0,00676 | Uavklart | 1 måned |

**Ikke bestått.** Begge intervaller omfattet null i alle tre
hovedperiodene. I 2025 og H1 2026 samlet sviktet minst ett punktmål
i fire av tolv faser, ved minutt 05, 10, 15 og 35 UTC. Svakeste dekkede
MTF-gruppe var UDUUU i 2025 (−0,07686 på 1 478), DUDDD i H1 (−0,10629
på 683) og UDDDD i Q2 (−0,12473 på 1 457). Gruppene er beskrivende.

Opprinnelige +5 til +60-prognoser på alle kjente ulike utfall, også
uten ranghistorikk. Treff er andel riktig innen faktisk retning.

| Periode | Antall | Faktisk OPP | Valgt OPP | Treff OPP | Treff NED | Balansert |
|---|---:|---:|---:|---:|---:|---:|
| 2025 | 67 523 | 52,95 % | 55,60 % | 55,53 % | 44,32 % | 49,93 % |
| H1 2026 | 33 132 | 50,06 % | 45,67 % | 45,06 % | 53,72 % | 49,39 % |
| Q2 2026 | 16 550 | 47,65 % | 55,76 % | 55,92 % | 44,38 % | 50,15 % |
| Juni 2026 | 5 493 | 45,99 % | 60,80 % | 60,85 % | 39,23 % | 50,04 % |

Månedlig standardavvik i OPP-valg mot faktiske oppganger var 12,47
mot 1,97 prosentpoeng i 2025 og 11,20 mot 3,42 i H1 2026. Lik vekt
per måned. Siste utstedelse i 2025 var 30.12 kl. 23.55 UTC, siste
modning 31.12 kl. 23.55, 357 og 356 døgn tidligere. Se datoene for
2026 øverst. Ingen ny vurdering av første treff, vendinger eller FLAT.

Avstemt mot originalens 18 måneder og 50 grupper per periode.
Gjenskapt begge punktmål fra månedssummer og tolv separate faser.
183 tester. Terminal `eccf63bb63d0`, resultat `32cf3a6db848`,
SOURCE 420 og FINAL 5. Ingen modellkall, oppdateringer eller TEST.
Se `paired_path_goal.evidence.post_hit_dev_rank`.

### Forrige retning skilte prognosene tydeligere enn neste retning

[PAST_MOVE](gx1/audit/native_m5_post_hit_past_move_v1.py) er avsluttet
og forbrukt. Ved utstedelse t er bevegelsen fra t−55 til t kjent.
Vi hentet denne fra utfallet til prognosen utstedt nøyaktig ved t−60
i samme år. Neste utfall er fra t+5 til t+60. Blant 203 026 kjente
ulike utfall manglet 9 290 en slik tidligere rad. 167 hadde lik pris og
4 ukjent utfall tidligere. 193 565 med begge retninger kjent.

Tabellen viser forskjeller i prosentpoeng. Første kolonne med mål er
faktisk OPP-andel etter oppgang minus etter nedgang. P måler tilsvarende
forskjell i modellens gjennomsnittlige P(OPP). F er gjennomsnittlig
P(OPP) før faktisk oppgang minus før faktisk nedgang.

| Senere TRAIN | Antall | Faktisk forskjell | P | F | F etter OPP | F etter NED |
|---|---:|---:|---:|---:|---:|---:|
| 2022 | 64 553 | −1,4053 | −0,8091 | +0,0071 | −0,0233 | +0,0139 |
| 2023 | 64 379 | −2,1394 | −1,2121 | +0,0756 | +0,0384 | +0,0610 |
| 2024 | 64 633 | −1,9117 | −0,9686 | +0,0549 | +0,0428 | +0,0295 |
| Samlet | 193 565 | −1,7476 | −0,9481 | +0,0905 | +0,0621 | +0,0861 |

**To adskilte resultater.** P−F og P+F hadde begge øvre 97,5-persentil
under null i alle år og samlet. Prognosene skilte tydeligere etter
forrige enn etter neste retning. Det er ikke grunnlag for å fjerne
signalet. I 2024 fulgte ny oppgang i 51,30 % etter OPP og 53,21 %
etter NED. Modellens snitt var 51,55 % og 52,52 %. Ingen regel om
alltid å velge motsatt retning.

**Stabilt skille innen tidligere retning strøk.** Begge intervaller
dekket null i hvert av de tre årene. Samlet F etter OPP var +0,0621
[+0,0067, +0,1182] og etter NED +0,0861 [+0,0364, +0,1490].
Begge positive i 17 av 36 måneder og i alle tolv samlede faser.
10 000 felles trekk av fireukersblokker innen år. Egen avstemming av
alle måneder og faser. Beskrivende oppdeling av samlet F etterpå ga
+0,04472 mellom år, +0,01859 mellom tidligere retninger innen år og
+0,02724 innen samme år og tidligere retning. År og modell følger
hverandre. Ingen årsaksslutning.

I 2024 var OPP-skjevheten fortsatt +39,39 poeng på disse radene.
Treff på OPP 92,03 %, NED 8,86 %, balansert 50,44 %, AUC 0,51039.
Svakeste av 14 tilstrekkelig dekkede grupper i 2024 etter laveste
betingede F var DUUUU, −0,0868 etter OPP på en gruppe med 4 192
rader. Samlet var DUDDU svakest, −0,3417 etter OPP på en gruppe
med 1 673 rader. Beskrivende, ingen utvelgelse. Første treff og begge
vendinger avstemt mot de opprinnelige tabellene. Ingen modellendring.

185 tester. Terminal `97c64c0bac2e`, resultat `8bbe1eb58ca5`,
SOURCE 431 og FINAL 5. Ingen modellkall, oppdatering, DEV-data
eller TEST. Se `paired_path_goal.evidence.post_hit_past_move`.

### Sekvensmodellen slo den enkle referansen på sannsynlighet i 2024

[MOVE_PRIOR](gx1/audit/native_m5_post_hit_move_prior_v1.py) er fullført
og forbrukt. Én referanse med to OPP-andeler beregnet på modne rader
fra 2021 til hvert årsskifte. Ved lik eller manglende tidligere pris
brukes opprinnelig grunnrate. Eksakte M5-sluttkurser ved t−55 og t ga
777 flere kjente bevegelser enn kravet om egen rad ved t−60 i PAST_MOVE.
194 342 kjente ulike tidligere bevegelser. 168 like og 8 516 manglende
brukte grunnraten. Alle 203 026 framtidige par er med. Ingen endring i
modellens prognoser, første treff eller ordnet motsatt treff.

| Senere TRAIN | Referanse etter OPP / NED | Brier grunnrate | Brier referanse | Brier modell | Riktige referanse / modell |
|---|---:|---:|---:|---:|---:|
| 2022 | 49,29 / 51,44 % | 0,250030 | 0,250041 | 0,250047 | 34 265 / 34 274 |
| 2023 | 48,89 / 50,70 % | 0,249988 | 0,249888 | 0,250234 | 34 388 / 34 064 |
| 2024 | 48,76 / 50,66 % | 0,250158 | 0,250069 | 0,249434 | 34 385 / 35 460 |
| Samlet | Per deling | 0,250059 | 0,249999 | 0,249905 | 103 038 / 103 798 |

**Begge krav til stabilitet strøk.** Referansen tapte mot grunnraten i
2022. Øvre ensidige 95 %-grenser for begge tap var over null i 2024 og
samlet. Modellen tapte mot referansen i 2022 og 2023. Begge tap lavere i
16 av 36 måneder. Samlet endring i milliondeler var −94,88 for Brier
[−386,19, +186,70] og −189,40 for loggtap [−772,62, +374,48].
I 2024 var endringene −634,74 [−1 291,67, −114,53] og −1 269,95
[−2 586,34, −228,17]. 10 000 felles trekk av fireukersblokker innen år.
Ingen Holm-utslag for svekkelse av referansen mot modellen. Kun 28 av
50 grupper hadde støtte i 2024. Svakest var UUDDU for referansen på
4 034 par og UUUDU for modellen på 3 025 par, målt ved høyere Brier.

**Retning i 2024.** Referansen traff 46,64 % av oppganger og 55,20 %
av nedganger. Modellen traff 92,40 % og 8,46 %. Balansert treff
50,92 mot 50,43 %, AUC 0,50971 mot 0,51104. OPP-skjevhet −6,48 mot
+39,75 poeng. Snitt P(OPP) 49,67 mot 52,07 %, faktisk 52,24 %.
Beskrivende Brier-oppdeling etterpå ga −657,50 milliondeler fra
kvadrert snittfeil, +138,18 fra spredning og −115,42 fra samvariasjon
med utfall. Betydningen av snittet må skilles fra evnen til å skille
enkeltutfall. Ingen etterjustering av nivå, terskel eller vekt.

Avstemt mot alle 36 måneder og separat regnet fra fire utfallsgrupper
per år. 199 tester. Terminal `f95982c996bf`, resultat `55e4b87a949c`,
SOURCE 434 og FINAL 5. Kun TRAIN. Se `paired_path_goal.evidence.post_hit_move_prior`.

### OPP-skjevheten besto blant aktive på alle fem skalaer

[ACTIVE_STATE](gx1/audit/native_m5_post_hit_active_state_v1.py)
er fullført og forbrukt. Samme 203 026 par. Ved +60 stemte
tilstandsfasiten med observert tilstand ved det senere tidspunktet.
Avkodet bare TRAIN-delen fram til 2025 av den verifiserte døgnfasiten.
Hver rad nedenfor gjelder ett tidspunkt én time fram målt på fem ulike
skalaer. Prognosen gjelder opprinnelig prisendring fra +5 til +60.

| 2024 | Aktive med kjent retning | FLAT | Ukjent | Faktisk OPP | Valgt OPP | Avvik i poeng [95 %] | Treff NED |
|---|---:|---:|---:|---:|---:|---:|---:|
| M5 | 63 040 | 4 748 | 0 | 51,48 % | 91,71 % | +40,23 [38,86, 41,04] | 8,32 % |
| M15 | 60 348 | 7 382 | 58 | 51,74 % | 91,17 % | +39,43 [37,87, 40,44] | 8,94 % |
| H1 | 58 072 | 9 065 | 651 | 53,29 % | 90,67 % | +37,38 [35,00, 38,83] | 9,70 % |
| H4 | 56 568 | 4 238 | 6 982 | 55,64 % | 90,43 % | +34,79 [31,96, 37,13] | 8,33 % |
| D1 | 38 776 | 272 | 28 740 | 53,23 % | 87,66 % | +34,43 [28,98, 38,18] | 6,47 % |

Ukjent omfatter uavklart aktivitet og aktiv med ukjent retning.
For D1 var disse 2 267 og 26 473. 10 000 trekk av fireukersblokker
innen år. Alle nedre grenser over null i 2024. I 2022 var avviket
negativt på alle skalaer, i 2023 positivt. Framtidig aktivitet er
ukjent ved utstedelse. Dette er en diagnose uten valg av handler.

**Ulike oppgaver.** I 2024 samsvarte selve sluttkursfortegnet med
aktiv bekreftet retning på 65,79 % for M5, 80,01 % for H1 og 54,76 %
for D1. På 36 454 D1-rader med begge retninger kjent traff videreføring
av allerede kjent retning 94,23 % mot 46,92 % for modellens råvalg.
Dette gjelder én time på D1-skala. Svakeste dekkede D1-gruppe i 2024
var UUDDU med 38,87 % balansert treff på 2 069 rader.

Av 62 570 sammenlignbare H1-forløp hadde 34 938 en bekreftet dynamisk
vending, 32 803 nådde begge barrierer i kjent rekkefølge og 18 972
oppfylte begge beskrivelser. Blant aktive med kjent og sammenhengende
retning hadde 8 352 vendt og kommet tilbake til den opprinnelige
retningen. Behold begge utfallstyper og egne ukjentmasker.

Avstemt fra alle 36 måneder, årsdata og 50 grupper per skala.
189 tester. Terminal `1c778af07d11`, resultat `883a892f2189`,
SOURCE 436 og FINAL 5. Se `paired_path_goal.evidence.post_hit_active_state`.

### SREAD ga bedre prognoser for aktivitet enn for retning på M5

[SREAD 003](gx1/audit/native_m5_post_hit_state_readout_v1.py) er fullført
og forbrukt. Ingen nye sekvensvekter. Samme 128 fryste verdier fra de
tre kronologiske modellene ved steg 276, 554 og 831. Referansen bruker
observert aktivitet og bekreftet retning ved utstedelse. Forsøket legger
til en lineær korreksjon. Se den låste metoden nedenfor.

105 055 tidspunkter før skillet, 552 fjernet for full modning og
106 901 i juli–desember 2022, 2023 og 2024. Egen tilpasning i hvert år.
Tallene under gjelder aktive, kjente retninger ved +60 på M5.
Referanse → forsøk. Balansert treff er snittet av treffratene for de
to retningene. Disse tallene gjelder et annet mål og tidsutvalg enn
sluttkursene fra +5 til +60 i forsøket med spredte rader.

| TRAIN | Antall | Faktisk OPP | OPP-valg | Balansert treff | Endring i riktige |
|---|---:|---:|---:|---:|---:|
| 2022 | 31 643 | 49,08 % | 96,52 → 66,73 % | 49,98 → 50,15 % | +227 |
| 2023 | 30 888 | 49,84 % | 7,77 → 26,33 % | 50,08 → 50,24 % | +33 |
| 2024 | 31 893 | 51,82 % | 99,55 → 82,48 % | 50,04 → 50,12 % | −172 |
| Samlet | 94 424 | 50,25 % | 68,51 → 58,84 % | 50,30 → 50,44 % | +88 |

På M5 i 2024 var OPP-avviket positivt alle seks måneder, fra +21,88
til +38,75 prosentpoeng. 13 651 av 16 527 OPP og 2 711 av 15 366 NED
ble riktige. AUC gikk fra 0,50347 til 0,50725. Brier for retning økte
fra 0,249726 til 0,249758. Det parede 95 %-intervallet for endringen
var [−0,000091, +0,000168]. Samlet AUC falt fra 0,50835 til 0,50671.
Den svakeste M5-måneden i 2024 var november med 49,12 % balansert
treff. NED-treff i desember var 11,01 %. Første vending ble observert
i 33 837 av 34 658 målbare M5-forløp i 2024. En vending sier ikke
hvilken retning som er gjeldende ved slutten av timen.

**Alle fem skalaer, juli–desember 2024.** De to første kolonnene er
endring i Brier i milliondeler mot samme tilstandsreferanse. Lavere er
bedre. De siste kolonnene sammenligner antall riktige med å videreføre
kjent retning. Den sammenligningen krever kjent retning også ved start.

| Skala | Samlet tilstand | Retning blant aktive | Matchet antall | Endring OPP | Endring NED |
|---|---:|---:|---:|---:|---:|
| M5 | −3 028 | +33 | 31 652 | +5 017 | −4 750 |
| M15 | −13 278 | −20 | 30 158 | +4 476 | −3 812 |
| H1 | −16 318 | +252 | 28 751 | +168 | −140 |
| H4 | −9 216 | −4 519 | 27 985 | +1 | −2 |
| D1 | −19 463 | −9 748 | 19 267 | 0 | 0 |

For samlet NED/rolig/OPP falt Brier og loggtap i 15 av 15 års- og
skalapar. For aktivitet var antallet 14 av 15, for første vending
15 av 15 og for retning blant aktive 8 av 15. Ved tilpasning falt
begge tap for alle 15 retningsmål. Senere økte begge på M5 i alle tre
år. Bare H4 og D1 hadde begge retningsintervallene helt under null
i 2024 og samlet. D1 hadde tidligere usette celler. På kjent startretning
fikk D1 18 245 riktige i begge armer i 2024. Like antall riktige beviser
ikke identiske enkeltvalg. H4 ga 20 877 mot 20 878 ved videreføring.
Ingen test av lønnsomhet, ordre eller uavhengig bekreftelse.

Svakeste gruppe med dekning i begge armer i 2024 var H1 DUUDU
med 41,90 % balansert treff på 340 rader. Samlet var H1 UDUDD svakest
med 45,81 % på 298. På M5 i 2024 hadde bare totalen dekning i begge
armer, siden referansen nesten alltid valgte OPP. Ujusterte intervaller
og mange tidligere forsøk gir ingen selvstendig bekreftelse.

**Dobbeltsjekk.** Alle 18 månedsopptellinger stemte med år og total på
hver skala. Avstemt tap med antallsvekter, AUC fra rangpar, begge
treffrater, 50 grupper per skala og matchet videreføring. 11 av 45
gradienter var over grensen etter fire steg. Etter tolv var største
absolutte gradient 3,17 × 10⁻¹⁷. 540 Newton-steg, 29,82 sekunder.
Terminal `d787cba19035`, resultat `65d6a399d629`, SOURCE 470, FINAL 11.
Ingen DEV eller TEST. Begge tekniske avbrudd er bevart nedenfor.

### OREAD ga flere OPP-valg og svakere treff på NED

[OREAD](gx1/audit/native_m5_post_hit_state_readout_v1.py) er forkastet.
I kontrollen ble retningslaget tilpasset på nytt på samme rader med
kjent start som forsøket. Dermed har kontrollen andre tall enn SREAD.
Aktivitet og første vending ble gjenskapt uendret, også alle tap.

| M5, juli–desember | Aktiv kjent | Faktisk OPP | OPP-valg kontroll → forsøk | Balansert treff | Endring i riktige |
|---|---:|---:|---:|---:|---:|
| 2022 | 31 643 | 49,08 % | 66,63 → 82,81 % | 50,15 → 50,19 % | −81 |
| 2023 | 30 888 | 49,84 % | 26,34 → 30,92 % | 50,32 → 50,80 % | +144 |
| 2024 | 31 893 | 51,82 % | 82,29 → 84,16 % | 50,11 → 50,29 % | +80 |
| Samlet | 94 424 | 50,25 % | 58,74 → 66,29 % | 50,47 → 50,58 % | +143 |

I 2024 på M5 fikk vi 338 flere riktige OPP og 258 færre riktige NED.
NED-treff falt fra 17,82 til 16,14 %. OPP-avviket var +30,41 til +33,52
prosentpoeng i alle seks måneder. Brier-endring i milliondeler −45
[−201, +142]. Av 31 652 med kjent start hadde 30 913 en første vending.
15 678 endte i motsatt retning, 15 235 vendte tilbake.
5 607 riktige og 5 266 feilaktige skiftevalg ga 341 flere riktige enn
videreført retning, mot 261 for kontrollen.

På samme 2024-vindu ga M15 32 færre riktige, H1 41 flere, H4 7 flere
og D1 like mange som kontrollen. Ingen av de fem hadde hele intervallet
for retnings-Brier under null. D1 ble svakere med +1 721 [660, 2 906]
milliondeler. Begge retningsfeil falt i 9 av 15 års- og skalapar.
Svakeste dekkede gruppe i 2024 var H1 DUUDU, 38,96 % balansert treff
på 340 rader, samlet samme gruppe 45,19 % på 580. 111 overlappende
gruppeutslag blant 216 avvisningsgrunner. Åtte dekningsavvik på D1.

Alle 30 tilpasninger, 360 steg, 18 måneder, 50 grupper per skala og
skifter mot videreføring ble avstemt. 340 tester. Rettet sorteringen
av avvisningsgrunner etter kjøring og verifiserte samme 216 grunner
og samme avgjørelse i begge leserekkefølger. Åtte berørte tester besto.
Opprinnelig kvittering er uendret. 28,86 sekunder. Terminal
`070625ea7dc0`, resultat `db8529c085ae`, SOURCE 475, FINAL 11.
Se `paired_path_goal.evidence.post_hit_oread`. Ingen DEV eller TEST.

### Felles feil kan ikke rettes ved bare å bytte mellom to prognoser

**Regnekontroll før radmåling.** Bare eksisterende tabeller fra DIFIT,
TEN_SCORE og TEN_BLOCKS. Nødvendig treffsikkerhet ved nøyaktig lik
andel OPP-valg og OPP-utfall med begge opprinnelige treffrater bevart.
Ingen klassekvote. Nedre grenser gjelder de angitte binære prisparene.

| Vindu | Par | Minst riktige | Andel | Minst felles feil OPP / NED |
|---|---:|---:|---:|---:|
| TRAIN H2 2022 | 34 123 | 20 481 | 60,02 % | 3 378 / 5 016 |
| TRAIN H2 2023 | 33 884 | 23 536 | 69,46 % | 3 760 / 2 354 |
| TRAIN H2 2024 | 34 116 | 31 234 | 91,55 % | 4 005 / 51 |
| Gjenbrukt DEV 2025 | 67 523 | 35 723 | 52,90 % | 7 840 / 5 966 |
| Gjenbrukt DEV H1 2026 | 33 132 | 17 818 | 53,78 % | 3 510 / 3 580 |
| Gjenbrukt DEV Q2 2026 | 16 550 | 9 598 | 57,99 % | 2 225 / 1 276 |
| Juni 2026, beskrivende | 5 493 | 3 515 | 63,99 % | 922 / 347 |

Feil OPP betyr OPP på faktisk NED. I hver klasse må minst summen av
feilene minus klassestørrelsen være felles, med null som nedre grense.
Avstemt separat på total, måneder, markedsregimer og DI-fortegn.
Tabellen viser nedre grense fra de gjensidig utelukkende DI-gruppene.
I andre halvår 2024 gjenstår minst 4 005 − 1 441 = 2 564 for mange
OPP-valg hvis vi bare endrer ved uenighet og bevarer begge treffrater.
Svakere grenser ellers lar spørsmålet stå åpent. Q2 inngår i H1, juni
i Q2. Se `post_hit_difit.agreement_bounds`.

**AGREEMENT (`native_m5_post_hit_agreement_v1`, slettet 29.12.2026) er avsluttet.**
PCONTRAST er en variant av den kronologiske modellen. Tabellen viser
faktiske felles feil, valg som PCONTRAST reddet eller ødela, og minste
gjenværende avvik hvis bare uenigheter kan endres. Begge opprinnelige
treffrater skal bevares. Pluss betyr for mange OPP, minus for mange NED.

| Vindu | Felles feil OPP / NED | Reddet | Tapt | Minste avvik | AUC ved felles OPP / NED |
|---|---:|---:|---:|---:|---:|
| TRAIN H2 2022 | 6 438 / 7 673 | 2 837 | 2 693 | −852 | 0,49284 / 0,48919 |
| TRAIN H2 2023 | 6 607 / 5 174 | 4 937 | 4 820 | +1 433 | 0,50592 / 0,51765 |
| TRAIN H2 2024 | 5 344 / 1 441 | 9 240 | 10 111 | +3 903 | 0,49610 / 0,49256 |
| Gjenbrukt DEV 2025 | 14 875 / 13 631 | 5 083 | 4 951 | 0 | 0,50761 / 0,50397 |
| Gjenbrukt DEV H1 2026 | 7 049 / 6 888 | 2 833 | 2 606 | 0 | 0,51459 / 0,48377 |
| Gjenbrukt DEV Q2 2026 | 4 266 / 2 992 | 1 037 | 984 | +790 | 0,52600 / 0,49758 |
| Juni 2026, beskrivende | 1 525 / 926 | 341 | 279 | +536 | 0,50693 / 0,52206 |

I Q2 valgte modellen OPP 9 229 ganger mot 7 886 oppganger. Av 1 343
overskytende valg kan høyst 553 rettes uten å miste riktige OPP-valg
netto. Selv med fasit gjenstår 790, eller 4,77 prosentpoeng. Dette
er en regnegrense. Null i tabellen garanterer ingen brukbar regel.

**Rangering.** Kronologisk P(OPP) skulle skille oppgang fra nedgang
innen hver felles retning i seks vinduer. Krav om minst 100 av hvert
utfall over åtte UTC-uker og nedre 2,5-persentil over 0,5 for AUC.
10 000 parede trekk i fireukersblokker. Bare felles OPP i Q2 besto
med [0,51042, 0,54681]. I H1 ga felles NED [0,47064, 0,49555].
Juni og undergruppene er beskrivende. Forkast stabil rangering.

Avstemt mot begge originaler i 350 grupper, også første og motsatt
treff. 206 tester, fem fryste inndata, 7,52 sekunder, ingen modellkall,
tilpasning eller TEST. Ingen urørt bekreftelse. Terminal `663c991f4c06`,
resultat `0a03ed9b0ff4`, SOURCE 446, FINAL 5. Se
`paired_path_goal.evidence.post_hit_agreement`.

### DIFIT forbedret rangeringen under tilpasning og tapte i 2024

[DIFIT](gx1/audit/native_m5_post_hit_di_close_v1.py) er avsluttet og forkastet.
Tre separate tilpasninger på 33 326, 33 400 og 33 649 tidligere kjente
ulike par. 552 tidspunkter fjernet ved modningsgrensen. De 36
Newton-stegene endret kun de fem nye vektene per år. Alle tre sett
ble lest tilbake før senere måling på gjenbrukt TRAIN.

| Andre halvår | Par | AUC ved tilpasning | AUC senere | OPP-avvik i prosentpoeng | Endring i riktige |
|---|---:|---:|---:|---:|---:|
| 2022 | 34 123 | 0,50729 → 0,51579 | 0,50129 → 0,50686 | −9,69 → −11,21 | +74 |
| 2023 | 33 884 | 0,51086 → 0,51898 | 0,51186 → 0,51399 | +18,80 → +23,06 | −89 |
| 2024 | 34 116 | 0,50647 → 0,50877 | 0,51755 → 0,51641 | +38,52 → +36,37 | −116 |
| Samlet | 102 123 | | 0,51822 → 0,51988 | +15,87 → +16,06 | −131 |

**2024.** 53,01 % OPP. OPP-valg 91,53 → 89,37 %. 426 færre riktige
OPP og 310 flere riktige NED. Treffratene ble 89,68 og 10,97 %.
Brier-endring i milliondeler +31 [−55, +155]. Endring i AUC −0,00114
[−0,00573, +0,00371]. Svakeste dekkede gruppe var nedtrend med
49,00 % balansert treff og +42,96 poeng OPP-avvik på 4 376 par.
Svakeste måned var desember med 49,13 % balansert treff.

**Samlet.** Antall riktige gikk fra 52 432 til 52 301, 29 flere OPP
og 160 færre NED. Brier-endring −66 [−177, +53] milliondeler. Lavere
absolutt avvik i 12 av 18 måneder og flere riktige i seks. Månedlig
standardavvik i OPP-andel var 22,82 poeng mot 2,86 for utfallene.
Av 53 650 med ordnet dobbeltreff sank riktige fra 27 284 til 27 205.
Selve prognosene for første treff og ordnet vending var uendret.

**Hva krever nøyaktig null skjevhet på samme rader?** Ved to strenge
valg uten uavgjort er antallet feil på OPP og NED da likt. Beviset
gjelder bare disse binære prisparene. I 2024 traff kontrollen 16 643
av 18 084 OPP og 1 448 av 16 032 NED. Å bevare begge treffrater ved
helt riktig OPP-andel tillater høyst 1 441 feil av hver type. Minst
31 234 riktige av 34 116 kreves, altså 91,55 %. Hver korrekt OPP
rangerer over hver korrekt NED. AUC må derfor minst være produktet
av de to nødvendige treffratene, 0,83760. Faktisk AUC var 0,51755
i kontrollen. Med den AUC-en er minst 5 576 ekstra OPP-valg uunngåelig
ved bevarte treff, selv om vi ser bort fra andre begrensninger.
Kontrollert ved å telle alle mulige tabeller med likt antall feil.
Dette er en nødvendig betingelse for full korreksjon på disse radene.
Ingen ny terskel eller treningskvote. Delvis bedring er fortsatt mulig.

**Etterkontroll.** 355 tester besto, inkludert ny kontroll etter
retting av forventet antall lag per fil i testen. 11,86 sekunder.
Gjenskapte kontrollen og PCONTRAST, 18 måneder, 50 grupper per vindu,
begge retninger, vektede tap, 53 avvisningsgrunner og 78 grupper uten
full dekning. Terminal `8f7c5a83dd26`, resultat `3049e18ff1a4`,
SOURCE 448 og FINAL 11. Se `paired_path_goal.evidence.post_hit_difit`.
Ingen DEV eller TEST i treningsforsøket.

**Låst metode.** [DIFIT](gx1/audit/native_m5_post_hit_di_close_v1.py)
trener kun fem vekter på de siste lukkede DI-spennene fra M5 til D1.
Fast utgangspunkt er den kronologiske modellens loggodds for OPP mot
NED fra +5 til +60. Standardiser på utstedte tilpasningsrader. Bruk
kjente ulike prispar med hele døgnet modnet før juli, separat i hvert
av årene 2022–2024. Samme regel for regularisering som DIREAD,
12 Newton-steg fra null, ingen ny konstant og uendret grense 0,5.
Last alle tre lag tilbake før måling. Følg DI_CLOSE med samme utvalg,
tidsvinduer, usikkerhet, dekning og stoppkrav. Stopp også ved færre
riktige prisretninger blant ordnede dobbeltreff i noe vindu. Behold
PCONTRAST separat. Ingen endring av andre utganger eller sekvensvekter.

### DI_CLOSE ga svakere prisprognoser enn den kronologiske modellen

[DI_CLOSE](gx1/audit/native_m5_post_hit_di_close_v1.py) er avsluttet og forbrukt.
106 901 tidspunkter, 912 uten planlagt prognose, 3 759 med ukjent pris
og 107 like par. 102 123 kjente ulike sluttkurspar uten utvalg basert
på framtidig aktivitet. Gjenbrukt TRAIN, andre halvår i hvert år.

| År | Par | Faktisk OPP | Valgt OPP med DI | AUC kontroll → DI | Riktige kontroll → DI | Kronologisk | PCONTRAST |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2022 | 34 123 | 48,69 % | 65,05 % | 0,49987 → 0,50635 | 16 945 → 17 128 | 17 175 | 17 319 |
| 2023 | 33 884 | 49,59 % | 29,11 % | 0,49179 → 0,49766 | 16 901 → 17 065 | 17 166 | 17 283 |
| 2024 | 34 116 | 53,01 % | 81,35 % | 0,49528 → 0,49802 | 17 641 → 17 673 | 18 091 | 17 220 |
| Samlet | 102 123 | 50,43 % | 58,57 % | 0,50275 → 0,50704 | 51 487 → 51 866 | 52 432 | 51 822 |

I 2024 ga DIREAD 262 flere riktige NED og 230 færre riktige OPP enn
OREAD-kontrollen. OPP-treff 81,27 %, NED-treff 18,56 %, balansert
49,92 %. Brier-endring mot kontrollen var −29 [−59, +6] milliondeler.
Mot opprinnelig kronologisk prognose var den +794 [476, 1 159].
Kronologisk AUC 0,51755. DI ga 411 færre riktige enn alltid OPP.
Svakeste dekkede gruppe var UUDDD med 47,64 % på 1 354 par.
I nedtrend var OPP-avviket +36,63 prosentpoeng på 4 376 par.

I samme vindu var snittet av P(OPP) med DI 50,95 %. 47,00 % lå mindre
enn ett prosentpoeng fra 50 %. Forskjellen mellom andelen OPP-valg og
snitt P(OPP) var +30,40 prosentpoeng. For alle 18 måneder var månedlig
standardavvik i andel OPP-valg 22,60 mot 2,86 poeng for utfallene.
Samlet forbedring i AUC mot OREAD var 0,00429 [0,00091, 0,00646].
35 flere riktige OPP og 344 flere riktige NED. Samlet AUC for
kronologisk modell var 0,51822.

Samme prognoser for første og ordnet motsatt treff. Gjenskapte
referanser og banetap fra månedsresultatene. Etterprøvd opptelling,
vektede tap, skjevhet, 26 avvisningsgrunner og 58 grupper uten full
dekning. 201 tester og 11 gjentatt etter rettelsen for tomme grupper.
11,81 sekunder. Terminal `bfb110e3cb97`, resultat `9451fbb0be44`,
SOURCE 480 og FINAL 5. Ingen trening, DEV eller TEST.
Se `paired_path_goal.evidence.post_hit_di_close`.

**Låst metode.** [DI_CLOSE](gx1/audit/native_m5_post_hit_di_close_v1.py)
bruker de fryste vektene på TRAIN uten oppdateringer. Mål om bedre M5-rangering i DIREAD mot OREAD
også gjelder faktiske sluttkursendringer fra +5 til +60. Bruk alle
utstedte kjente ulike par i juli–desember 2022, 2023 og 2024. Ingen
filtrering på framtidig aktivitet. Tell lik pris og ukjent separat.
Behold kronologisk modell og PCONTRAST som referanser. Den primære
sammenligningen er DIREAD mot kontrollarmen i OREAD med uendret grense
0,5. Krev høyere AUC over 0,5, balansert treff over 50 %, lavere Brier,
loggtap og absolutt skjevhet hvert år og samlet. Ingen av treffratene
eller månedlig absolutt skjevhet i snitt kan bli verre. I 2024 og samlet
må begge øvre 97,5-persentiler for tapsendring være negative i 10 000
parede trekk av fireukersblokker innen år. Bruk de samme 50 gruppene
og stopp ved lavere balansert treff sammen med begge tap verre i en
dekket gruppe. Manglende dekning er uavklart. Ingen valg eller skalering.

### DIREAD ga bedre rangering og fortsatt store skjevheter

[DIREAD](gx1/audit/native_m5_post_hit_side_prior_v1.py) er avsluttet og
forbrukt. Kravene til stabil retning er ikke oppfylt. De fem direkte
DI-verdiene ga høyere AUC for aktiv retning ved +60 og lavere Brier
og loggtap for både retning og samlet tilstand i alle 15 kombinasjoner
av år og skala. Det gjelder punktestimatene. Årene er gjenbrukt TRAIN.

| M5 andre halvår | Antall | Faktisk OPP | OPP-valg før → etter | Balansert treff | Endring i riktige |
|---|---:|---:|---:|---:|---:|
| 2022 | 31 643 | 49,08 % | 66,63 → 65,77 % | 50,15 → 50,35 % | +68 |
| 2023 | 30 888 | 49,84 % | 26,34 → 27,68 % | 50,32 → 50,83 % | +156 |
| 2024 | 31 893 | 51,82 % | 82,29 → 80,81 % | 50,11 → 50,31 % | +46 |
| Samlet | 94 424 | 50,25 % | 58,74 → 58,39 % | 50,47 → 50,75 % | +270 |

**M5.** 47 695 → 47 965 riktige, 301 flere NED og 31 færre OPP.
AUC 0,50659 → 0,50983. Paret forskjell i Brier i milliondeler var
−65 [−105, −9] samlet og −10 [−30, +14] i 2024. 15 av 18 måneder
fikk flere riktige, 13 fikk mindre absolutt avvik. Månedssnittet for
absolutt avvik falt fra 23,92 til 22,59 prosentpoeng. Svakest var
november 2024 med 49,42 % balansert treff. Månedstallene er
beskrivende. Én måned oppfyller ikke kravet om åtte uker.

**Retningen på avviket fulgte tilpasningsåret.** I 2022, 2023 og 2024
var snittet av modellens OPP-sannsynligheter i tilpasningen 50,52,
49,72 og 51,11 %. Med fast grense 0,5 ga det 65,36, 32,89 og 83,60 %
OPP-valg. I de påfølgende seks månedene i hvert år gikk avviket samme
vei i hver måned og i alle fire observerte markedsregimer. Dette alene
viser ingen årsak. I 2024 ga modellen 260 flere riktige NED og 214
færre riktige OPP. Den traff 19,51 % av nedgangene. 16 402 riktige
er 125 færre enn alltid OPP på dette utvalget. I nedtrend var
OPP-avviket +38,11 prosentpoeng på 4 083 rader.

**Andre skalaer og mål.** I 2024 ga M15, H1, H4 og D1 henholdsvis
−81, −22, −1 og 0 riktige mot kontrollen. H4 og D1 slo ikke
videreføring av kjent retning. Svakeste dekkede gruppe var H1 DUUDU
med 41,90 % balansert treff på 340 rader. Av 113 avvisningsgrunner
gjaldt 65 overlappende grupper. Åtte dekningsavvik på D1, blant annet
24 rader i 2022 uten tidligere dekning for retningscellen. Aktivitet og
første vending er uendret. En kjent aktiv retning ved +60 er et annet
mål enn prisendring. Framtidig aktivitet er ukjent ved utstedelse.

**Etterkontroll.** 346 tester. 15 lag, 180 steg, 23,03 sekunder.
Verifiserte kontrollprognoser, alle måneds- og årssummer, vekting av
tap, rangpar og skifter. Markedsregimer, volatilitet og fortegn på
fem skalaer summerer til totalene. Overlappende handelssesjoner og
toppgrupper er avstemt hver for seg på tvers av år. Terminal
`e760fc5bc42e`, resultat `02752dd6c15e`, SOURCE 487 og FINAL 11.
Se `paired_path_goal.evidence.post_hit_diread`. Ingen DEV eller TEST.

### Låst kontroll av DI ved utstedelse

[DIREAD](gx1/audit/native_m5_post_hit_side_prior_v1.py) beholder OREADs
uendrede kontrollarm. Den eneste endringen er å legge til fem vekter
for `di_spread_signed` fra siste lukkede stolpe på M5, M15, H1, H4 og
D1. Beregn snitt og standardavvik på de utstedte tilpasningsradene
i hvert år. Tren ett lag per målskala og år på aktive, kjente utfall
med kjent start og 24 timer fullført før juli. Bruk kontrollens skår
som fast utgangspunkt, 12 Newton-steg fra null, enhetsvekter, samme
regel for regularisering, intet nytt konstantledd og fast grense 0,5.
Behold alle sekvensvekter, aktivitet, første vending og ukjent start.

Les alle 15 lag tilbake før måling i andre halvår 2022, 2023 og 2024.
Krev nøyaktig kontroll, streng reduksjon i absolutt M5-skjevhet hvert
år og samlet samt alle kravene fra OREAD nedenfor. Behold stopp ved
manglende dekning. Ingen utvelgelse, DEV, TEST eller opptrapping.

### Mindre OPP-avvik i 18 av 18 måneder kostet riktige prognoser

[SIDE_PRIOR](gx1/audit/native_m5_post_hit_side_prior_v1.py) er avsluttet og forkastet.
Begge opprinnelige OREAD-varianter ble gjenskapt. Begge fikk lavere
absolutt OPP-avvik på M5 hver av de 18 månedene da fellesnivået ble
fjernet. Den justerte kontrollen mistet 409 riktige av 94 424, den
justerte forsøksarmen mistet 389. Samlet AUC falt fra 0,50659 til
0,50260 og fra 0,50833 til 0,50440. Balansert treff falt fra 50,47
til 50,10 % og fra 50,58 til 50,25 %.

M5 fra juli til desember 2024, 31 893 aktive med kjent retning.
51,82 % var OPP. Brier-avvik i milliondeler med parvise 95 %-intervaller.

| Samme fryste arm før → etter | OPP-valg | Riktige OPP | Riktige NED | Netto riktige | Endring i Brier |
|---|---:|---:|---:|---:|---:|
| Kontroll | 82,29 → 43,91 % | −6 288 | +5 953 | −335 | +324 [145, 578] |
| Med startfortegn | 84,16 → 45,19 % | −6 439 | +5 992 | −447 | +326 [173, 555] |

NED-treff i forsøksarmen steg fra 16,14 til 55,13 %. OPP-treff falt fra
84,44 til 45,48 %. AUC gikk fra 0,50769 til 0,50751. Fra juli til
desember 2024 ga justeringen −580/−664 riktige på M15, −44/−137 på H1,
0/−7 på H4 og 0/0 på D1. Svakeste dekkede grupper var H1 DUUDU i
kontrollen med 41,39 % på 340 tidspunkt og H1 DUUDD i forsøksarmen med
42,90 % på 350. I 2022 manglet 24 D1-rader tidligere dekning for
begge startretninger. Prognosene ble bevart.

Alle tidligere grunnrater ble avstemt fra opptellingene. Kontrollert
månedssummer, rangpar, tapsvekter og de 50 gruppene på hver skala.
197 tester, 21,81 sekunder. Terminal `63f609cec915`, resultat
`aac62ed78eb8`, SOURCE 468 og FINAL 5. Ingen nye vekter, DEV eller
TEST. Se `paired_path_goal.evidence.post_hit_side_prior`.

### Forhåndsbundet kontroll av nivået i retningsprognosen

[SIDE_PRIOR](gx1/audit/native_m5_post_hit_side_prior_v1.py) undersøker et målt avvik.
Ved kjent aktivitet i M5-tilpasningen i 2024 var første anslag for
OPP 50,47 % etter NED og 51,82 % etter OPP. I 2023 lå begge under
50 %. Prognosen kan følge dette felles nivået uansett startretning.

Hold begge OREAD-armene fryst. For hver kjent aktivitetskategori trekkes
gjennomsnittet av de to startretningenes logodds fra prognosen for OPP.
Behold forskjellen mellom startretningene og hele korreksjonen. Uendret
prognose ved ukjent start eller hvis ett av de to grunnlagene manglet i
tilpasningen. Samme terskel 0,5. Gjenskap hver arm først. Krev alle
OREAD-kontroller og lavere absolutt M5-skjevhet hvert år og samlet.
Begge armer rapporteres. Ingen utvelgelse, trening eller oppskalering.

### Låst kontroll av startretning og skifte ved +60

[OREAD](gx1/audit/native_m5_post_hit_state_readout_v1.py) bruker SREAD
003 som kilde. Alle tre år og fem skalaer har aktive tilpasningsrader
uten kjent startretning. Behold SREAD-prognosen uendret for disse i
begge armer. Tren to utgangslag på nøyaktig samme tidligere, modne rader
med kjent start. Bruk SREADs cellefordeling, regularisering, 12 steg
og grense 0,5. Eneste endring er at forsøket multipliserer de 128
sekvensverdiene med +1 ved kjent OPP og −1 ved kjent NED ved utstedelse.
Hold aktivitet, første vending, sekvensvekter og øvrige mål fryst.

Frys alle 30 tilpasninger før juli–desember skåres. Krev lavere Brier
og loggtap for aktiv retning og samlet tilstand samt bedre AUC for
retning på hver skala hvert år og samlet. I 2024 og samlet skal begge
øvre grenser være negative med samme parede fireukersblokker som SREAD.
Behold kravene til begge treffrater, total og månedlig skjevhet, treff
mot videreført retning og dekning. Stopp også ved svakere balansert
treff og begge tap verre i samme dekkede gruppe. Skill første vending
fra retning ved +60. Tell riktige og feilaktige skifter separat.
Ingen utvelgelse, DEV, TEST eller oppskalering.

### Låst metode og avbrutte SREAD-planer

En egen kategori for ukjent i hvert felt, ett pseudotilfelle per utfall
per celle, ingen ekstra konstant. Samme regularisering som HREAD.
Bare utstedbare prognoser, også ved lik pris. Full modning før 1. juli.
Alle koeffisienter skulle lagres og leses tilbake før senere vurdering.

Krev lavere Brier og logaritmisk tap for aktivitet, OPP blant aktive med
kjent retning, første vending og samlet NED/rolig/OPP i hvert år og samlet.
I 2024 og samlet skal 97,5-persentilen for hvert tapsavvik være negativ ved
10 000 parede trekk av fireukersblokker innen år. Krev høyere AUC for
retning og intet tap i treff for noen side, absolutt OPP-avvik totalt
eller i månedssnitt, eller treff mot videreført kjent retning på samme
rader. Minst 100 av hvert utfall over åtte uker og samme dekning for begge
retningsvalg. Manglende støtte eller tidligere usett celle kan ikke gi
bestått. Alle 50 grupper vises uten utvalg. Rolig aktivitet er ikke
en beslutning om å stå utenfor markedet. Ingen oppskalering følger her.

**SREAD 001 er forbrukt.** Første forsøk stanset etter 4,06 sekunder i
`RESIDUAL_CONVERGENCE` før lagring og vurdering. Ingen skårer fra
senere måneder. Terminal `f2feb09ae73e`, SOURCE 466, FINAL 9, 326 tester.
Den forrige planens terminal hevder ikke uendret kilde ved avbrudd.
SREAD 002 endret bare løserens faste budsjett fra fire
til tolv Newton-steg for hvert utgangslag. Samme krav om avtakende tap
og maksimal absolutt gradient under 10⁻⁹. Målte gradient også ved
steg fire. Den gamle planen er stengt. 333 fokuserte tester besto.

**SREAD 002 er forbrukt.** Alle 45 tilpasninger nådde lagring etter
tolv steg. Lagringskontrollen avviste navn innledet med årstall.
Ingen koeffisientfil eller senere skårer. Terminal `9b51df748506`,
SOURCE 470, FINAL 9. SREAD 003 beholdt forsøket uendret og brukte
`beta_` foran år, skala og mål. Hele lagringen, tilbakelesingen og
skåringen er testet med syntetiske verdier. 334 beståtte tester og
én rettet test som deretter besto. Ingen endring i datagrunnlaget.

### Sekvenskontroll bestått

`post_hit_spread_initial` er fullført og forbrukt. Alle 424 746 radbesøk i
1 661 grupper ble kontrollert mot de opprinnelige fryste startene. Disse
periodene overlapper. Alle åtte familier, fem tidsrammer, klokke, mål,
masker, normalisering og grunnrater er kontrollert. Ingen vektoppdateringer.
Uavhengig rekonstruksjon av rekkefølgen ga samme indekser og samme samlede
støtte for alle tre tap. Største forskjell i tapssum var 1,75 × 10⁻¹⁰.
Bare 2 124 radbesøk skiftet gruppestørrelse. Største forskjell i skjult
verdi var 2,15 × 10⁻⁶. Ved opprinnelig gruppestørrelse stemte alle seks
kontrollsummer eksakt. 886,5 sekunder, terminal `d1f7f8208597`, resultat
`c403c1e742e0`, SOURCE 412 og FINAL 10. Ingen DEV eller TEST.

| Prøveår | Tidligere TRAIN | Rader | Grupper | Kronologisk kontroll |
|---|---|---:|---:|---|
| 2022 | 2021 | 70 590 | 276 | `post_hit_f22r` |
| 2023 | 2021–2022 | 141 736 | 554 | `post_hit_f23r` |
| 2024 | 2021–2023 | 212 420 | 831 | `post_hit_f24r` |

### Kontrollert trening gjennomført

Alle ni engangsplanene S22, S23 og S24 med W, C og R er fullført og
arkivert. I alle tre periodene reproduserte separat COLD begge stegene
fra steg to i WARM, inkludert årets siste gruppe på 190, 199 og 28
rader, vekter, AdamW og RNG. Hver R startet fra opprinnelig INITIAL.
Samme frø, budsjett og hyperparametere som kontrollen. Bare fordelingen
av ferdige sekvenser er endret. Dropout følger posisjon i gruppen.

| Fryst modell | Steg | Sekunder | Terminal, SHA-256-prefiks |
|---|---:|---:|---|
| S22R | 276 | 1 780,1 | `ba70c84476b6` |
| S23R | 554 | 3 572,5 | `5b094e8493b5` |
| S24R | 831 | 5 329,7 | `bf76fdf94075` |

Alle åtte familier har målte vektendringer i både lokal og
tverrgående behandling. Dette beviser ingen prognosefordel.
Se `paired_path_goal.evidence.post_hit_s22w` til `post_hit_s24r`.
Ingen DEV eller TEST brukt. Ingen kjøring kan gjenbrukes som startplan.

Kravene ble låst før første oppdatering i `evaluation(spread=True)` i
[gjenopptak og trening](gx1/audit/native_m5_post_hit_prefix_training_v1.py).
På de samme senere
TRAIN-parene kreves mindre absolutt OPP-skjevhet og bedre balansert treff
samlet og i 2024. Ingen svekkelse i treff på noen side, antall riktige,
rangering, Brier, loggtap eller kontrollmålene for kort retning, første
treff og vendinger. Skill gruppestøtte og usikkerhet fra punktmål.
Samlet sammenligning forkastet varianten.

Ved overtakelse kjør `bash scripts/gx1_handover.sh --check` og les
`next_action`. Ikke relanser noen brukt plan. Gjør ny vertskontroll
for hver jobb. Maks én planlagt omstart per rullerende døgn. Bare de
tre kjente køoppgavene kan godtas med verifisert null aktivitet.
Én tung jobb via `scripts/gx1_capped_run.sh`. Kun gjenbrukt DEV ved
egen admisjon. TEST forblir forseglet. Ingen handel eller utrulling.

### Langsiktig mål for markedsretning

Operatørbestilling 22.12.2026. Kontroller fordelingen og etterprøv resultatet.
Sekvenskontroll, WARM, COLD og én kontrollert epoke er gjennomført. Rett OPP-skjevheten uten å miste senere treff på
noen side. Målet er stabil retning med alle genuine indikatorer og mange
epoker på alle kvalifiserte TRAIN-år. Øk omfanget bare med støtte i målingene.
Ingen handelsadgang.

Presisering 23.12.2026. Beregn ved hver lukket og kvalifisert M5
sannsynligheten for at kursen når opp og ned i løpet av de neste tolv
M5-stolpene fra den nettopp observerte sluttkursen. Horisonten er
60 klokkeminutter. Hver oppdatering bruker bare da kjent informasjon.
Registrer hva som skjer først, hvor lang tid det tar, om begge sider
treffes, størrelsen og motbevegelsen. Samtidig treff gir ingen antatt
rekkefølge. Behold uavklarte forløp, lokal FLAT og avståelse hver for
seg. Vurder sannsynligheter og kalibrering for hver side. Ingen
tilbakedatering av mulig inngang eller antakelse om utførelse til
sluttkurs. Klokken angir ingen maksimal holdetid.

Behold alle 288 horisonter. Skill utstedelse fra senere utførbar pris.
Sammenlign også med +5 til +60, steg 1 109 og PCONTRAST som egne
referanser. Arbeidsstatus står i `paired_path_goal` i NEXT_RUN_POLICY.json.
Målet gir ingen startadgang.

1. **Kartlegg signalstyrke.** Mål de sterkeste 1, 5, 10 og 20 prosentene
   på begge sider. Undersøk også trend, sidelengs marked, volatilitet,
   Asia, Europa, USA og samspill mellom M5, M15, H1, H4 og D1.
2. **Reduser OPP-skjevhet.** Skill nivådrift, rangering og terskel.
   Kontroller både samlet og månedlig avvik, treff på OPP og NED,
   balansert treff, AUC, Brier og loggtap på identiske rader.
3. **Forbedre læringen i nettverket.** Prøv én begrunnet endring i
   læringsmålet for retning etter første treff. Kontroller hele kjeden
   fra tidsstempel til gradient. Bevar alle åtte spesialistfamiliene,
   D1-kontekst, første treff og ordnet motsatt treff.
4. **Øk treningen trinnvis.** Vurder 1, 3, 5 og eventuelt 10–30 epoker.
   Lås forbedringskrav og stoppkriterier for overtilpasning før hvert
   trinn. Samme start, rader og budsjett for sammenlignbare varianter.
   Hvert forsøk krever egen kvalifisert plan.
5. **Prøv å bekrefte resultatet uavhengig.** Avklar tidlig om en nyere,
   urørt periode utenfor forseglet TEST kan kvalifiseres. Frys kandidat
   og referanser før bekreftelse. Økonomisk fordel krever i tillegg
   positiv netto mot alle avtalte referanser under alle kostnadsfall.

### Spredte treningsrader dempet +60-gradientene i alle ti år ved oppstart

[INTERLEAVE](gx1/audit/native_m5_post_hit_interleave_v1.py) er fullført
og forbrukt. Kun mekanikken er kvalifisert for videre undersøkelse.
Én fast inndeling per år i 256 sammenhengende tidsavsnitt. Én
forhåndsbundet omstokking innen hvert avsnitt, deretter én rad fra
hvert avsnitt per full batch. Alle rader én gang, samme årsgrenser og
reststørrelser. Ingen utvelgelse etter utfall.

**Tiårsmodell ved oppstart.** Alle 708 466 TRAIN-rader og 2 772 batcher
fra 2015–2024. Sentrert kvadratsum for gradienten i forskjellen mellom
OPP og NED i konstantleddet, delt på eksakt forventning under tilfeldig
fordeling av kjente etiketter ved gitt støtte. Uendret samlet tap og
gradient på alle 288 horisonter innen toleranse.

| Minutter | Faktor før → etter | Par med overlapp før → etter | Endring i sentrert kvadratsum |
|---|---:|---:|---:|
| 5 | 0,820 → 1,025 | 0 → 0 | +25,03 % |
| 10 | 0,830 → 1,017 | 0 → 0 | +22,55 % |
| 60 | 6,631 → 0,919 | 6 483 315 → 473 | −86,14 % |
| 240 | 26,563 → 0,933 | 25 133 379 → 8 454 | −96,49 % |
| 1 440 | 123,183 → 0,545 | 65 410 715 → 225 949 | −99,56 % |

**Retningsvektene ved +60.** Fryste modeller fra 2021 med trening
utelukkende før hvert prøveår. 212 508 utstedelser i 832 batcher med
samme skjulte verdier og sannsynligheter. Kvadratsummen for de 128
vektene falt 88,80 % i 2022, 86,38 % i 2023 og 85,23 % i 2024.
Etter filtrering med første moment fra null per år var reduksjonen
90,21 %, 91,51 % og 90,47 %. Største avvik mellom analytisk og automatisk
derivasjon var under 4,34 × 10⁻¹⁸. Ingen målt effekt på faktiske AdamW-steg,
skjevhet eller treff. Økt variasjon ved +5 og +10 krever særskilt
kontroll av første treff, retning og vendinger.

193 tester. Kilde `e9ab83744`, terminal `d3d1bc1e7fef`, resultat
`79bf9db0458d`, arkiv 438 og 5. Ingen vektoppdatering, DEV eller TEST.
Se `paired_path_goal.evidence.post_hit_interleave`.

### Modellen fanget 63 av 2 006 nedganger under H1-nedtrend i andre halvår 2024

[HIDDEN_GROUPS](gx1/audit/native_m5_post_hit_hidden_groups_v1.py) er
fullført og forbrukt. HREAD forblir forkastet. Alle 18 senere måneder,
år, samlet resultat og parvise intervaller gjenskapt fra fryste filer.
Kun TRAIN juli–desember i hvert av årene 2022–2024. Samme kortmodell
fra 2021 som i HREAD, fryst før hvert prøveår. Samme første treff og
begge ordnede vendinger i de to beregningene. Ingen ny tilpasning.

**H1-nedtrend ved utstedelse i 2024.** Høy H1 ADX og negativt DI-fortegn.
4 548 planlagte, 4 376 avgjørbare. Deretter var sluttkurs ved +60 høyere
enn ved +5 på 2 370 av disse, altså 54,16 %. Før korreksjon var snittet
av OPP-sannsynlighetene 52,20 %, men 4 209 av 4 376 skårer ga OPP-valg
ved terskel 50 %, altså 96,18 %. Treff på NED 3,14 %, balansert treff
49,38 %, AUC 0,53027. Etter korreksjon var tallene 6,23 %, 49,47 %
og 0,49677. Dette beskriver prognoser gitt kjent trend. Det er ingen
handelsregel.

**Alle fem tidsrammer ned.** Samlet ga 9 923 avgjørbare par 4 932 OPP
og 9 103 OPP-valg før korreksjon. NED-treff 9,34 %. Isolert 2024 mangler
støtte med bare 11 NED-valg over seks uker. Ingen slutning der.

| Senere TRAIN | Med støtte av 49 | Med Brier-intervall | Høyere Brier | Størst økning, M5 til D1 |
|---|---:|---:|---:|---|
| 2022 | 29 | 25 | 20 | DUDDD |
| 2023 | 31 | 30 | 14 | DUUUD |
| 2024 | 19 | 18 | 11 | UUDDU |
| Samlet | 44 | 44 | 29 | UUDUD |

U og D er positivt og negativt DI-fortegn på M5, M15, H1, H4 og D1.
Svakest balansert treff før korreksjon i samlet sammenligning var
46,45 % for DUUDD, 1 305 utfall. Samme 49 grupper i tillegg til hele
utvalget. Regimer, volatilitet, økter, tidsrammer og 1/5/10/20 % etter
hver årsmodells tidligere PCONTRAST-grenser. Minst 100 observasjoner
over åtte uker for begge utfall og begge valg per modell. Udefinerte
trekk skjuler intervaller også når støttekravet er oppfylt. Gruppene
overlapper. Rangering av svakeste punktverdier er beskrivende.

186 tester, derav én etter retting av manglende historisk grunnverdi i
syntetisk test. Kilde `0c8950aef`, terminal `13a918ca460f`, resultat
`cc097cd3b12f`, arkiv 424 og 5. Ingen DEV eller TEST.
Se `paired_path_goal.evidence.post_hit_hidden_groups`.

### Mindre OPP-skjevhet med fryste skjulte verdier kostet 429 riktige

[HREAD](gx1/audit/native_m5_post_hit_hidden_v1.py) er fullført og forbrukt.
Forkast lineær korreksjon av +60 mot +5. Ingen justering av terskel eller
regularisering. Hvert nett var fryst før sitt prøveår ved henholdsvis
276, 554 og 831 oppdateringer. Lærte én korreksjon med 128 koeffisienter
uten konstant, fire Newton-oppdateringer og samme regularisering som
PRESID. Kun januar–juni med siste døgnutfall strengt før juli. 105 055
rader før grensen, 100 375 med kjent ulik sluttretning. 552 rader utelatt
i modningsmarginen. Lagring og gjeninnlesing før vurdering.

| TRAIN juli–desember | Utfall | AUC ved læring | AUC senere | Riktige senere | OPP-valg før → etter |
|---|---:|---:|---:|---:|---:|
| 2022 | 34 123 | 0,5073 → 0,5295 | 0,5013 → 0,4952 | 17 175 → 16 959 | 13 307 → 14 417 |
| 2023 | 33 884 | 0,5109 → 0,5394 | 0,5119 → 0,5012 | 17 166 → 17 033 | 23 174 → 14 389 |
| 2024 | 34 116 | 0,5065 → 0,5317 | 0,5175 → 0,5113 | 18 091 → 18 011 | 31 227 → 28 013 |
| Samlet | 102 123 | – | 0,5182 → 0,5115 | 52 432 → 52 003 | 67 708 → 56 819 |

**Senere måneder.** 106 901 utstedelser, 105 989 planlagte.
Absolutt OPP-avvik falt i alle tre år. Samlet var faktisk OPP 50,43 %
og OPP-valg 66,30 → 55,64 %. Treff OPP 67,49 → 56,50 %, treff NED
34,91 → 45,24 %, balansert 51,20 → 50,87 %. Både Brier og loggtap
økte i hvert år. Bare 5 av 18 måneder fikk begge tap lavere. Størst
Brier-økning i oktober 2023. Første treff og begge vendingsprognoser
uendret. Sluttretning riktig på 27 284 → 27 201 av 53 650 med ordnet
dobbeltreff. Ingen endring i selve sekvensmodellen.

**Andre halvår 2024.** Faktisk OPP 53,01 %, OPP-valg 91,53 → 82,11 %,
treff NED 9,03 → 18,81 %, balansert 50,53 → 50,87 %. Opprinnelig
modell bare sju riktige foran alltid OPP. Korreksjonen kom 73 bak.
Brier økte med 0,000328 [0,000082, 0,000584] og loggtap med 0,000656
[0,000164, 0,001169]. AUC-endring −0,00629 [−0,02152, +0,00935].
Samlet omfatter alle tre intervallene null. 10 000 parvise
fireukersblokktrekk innen år, ujusterte 95 % intervaller.
Siste utstedelse 30.12.2024 kl. 23.55 UTC, modent 31.12 kl. 23.55.
Gjenbrukt TRAIN. Ingen ny DEV, TEST eller uavhengig bekreftelse.

297 tester. WmiApSrv stanset første aktiveringsforsøk før claim.
Ny full kontroll etter naturlig stopp bestod på oppstart 113.
Kilde `8524a7bae`, terminal `416bddff7f7f`, resultat `b420137908b8`,
arkiv 430 og 11. Se `paired_path_goal.evidence.post_hit_hread`.

### Ingen sikker fordel av én uke gamle data mot tre uker gamle

[CLOCK_LAG](gx1/audit/native_m5_post_hit_clock_lag_v1.py) er fullført og
forbrukt. Forkast ekstra vekt på den siste uken på dette grunnlaget.
Samme 75 senere uker, samme modell, AdamW-tilstand og antall kilderader
i hver sammenligning. Kun felles UTC-tidspunkter nøyaktig 14 dager fra
hverandre med lik utstedelsesstatus. Ingen utvelgelse på senere utfall.
99 241 kildeobservasjoner per side med gjenbruk mellom sammenligninger.
Av 100 591 prøverader var 99 715 planlagte, 96 050 avgjørbare og
50 418 avgjørbare med ordnet dobbeltreff. Fryst TRAIN 2022–2024.

| År | Utfall | Uendret, riktige | Tre uker | Én uke | Én minus tre |
|---|---:|---:|---:|---:|---:|
| 2022 | 32 129 | 16 182 | 16 194 | 16 204 | +10 |
| 2023 | 31 874 | 16 351 | 16 302 | 16 354 | +52 |
| 2024 | 32 047 | 16 653 | 16 670 | 16 663 | −7 |
| Samlet | 96 050 | 49 186 | 49 166 | 49 221 | +55 |

**Én mot tre uker.** Brier −15,994 [−41,268, +0,034] og loggtap
−32,063 [−82,718, +0,012] milliondeler. AUC +0,000358
[−0,000126, +0,001127]. Alle tre ujusterte 95 % intervaller omfatter
null både per år og samlet. 10 000 parvise trekk av fire sammenhengende
toukersperioder innen år. De øvre grensene for tapene er svært nær null.
20 av 36 måneder med begge tap lavere. Økt absolutt OPP-avvik i hvert år.
I 2024 var faktisk OPP 51,72 % og OPP-valg 92,08 % mot 92,22 %.
Treff på NED falt fra 8,51 til 8,34 %. Behold uendret modell.

Siste prøveutstedelse 27.12.2024 kl. 22 UTC og full modning 28.12 kl. 22,
ca. 725 og 724 dager siden. 207 tester, 150 analytiske gradienter,
ingen modellkall, vektoppdatering, DEV eller TEST. Kilde `f2d9b8b20`,
terminal `2b8c31b3065d`, resultat `ef7f8b940184`, arkiv 413 og 5.
Se `paired_path_goal.evidence.post_hit_clock_lag`.

### Siste treningsår dominerte nivået i utgangslaget

[ANNUAL_HEAD 001](gx1/audit/native_m5_post_hit_annual_head_v1.py) er
fullført og forbrukt. Tre separate kronologiske delinger med start i
2021, hver med egen normalisering og grunnrate før prøveåret. For
hver deling holdt vi de 128 siste skjulte verdiene per rad fast. Vi
multipliserte dem med årlige endringer i OPP- minus NED-vektene ved
+60 og la til årlige endringer i konstantleddet. Ingen nye prognoser.

| Senere TRAIN | Planlagt | Grunnverdi | Fra 2021 | Fra 2022 | Fra 2023 | Opprinnelig snitt |
|---|---:|---:|---:|---:|---:|---:|
| 2022 | 70 281 | +0,006524 | −0,025075 | | | −0,018550 |
| 2023 | 70 084 | −0,012703 | +0,002394 | +0,059078 | | +0,048769 |
| 2024 | 70 343 | −0,013138 | −0,027378 | +0,033791 | +0,087771 | +0,081046 |

**Låst nivåkontroll.** For begge flerårige modeller var siste års
gjennomsnittlige bidrag større enn summen av absolutt grunnverdi og
absoluttverdiene til tidligere årsbidrag. Dette gjaldt alle 24
måneder. Minste margin var 0,017321 i 2023 og 0,009792 i 2024.
10 000 parede trekk av fire sammenhengende UTC-uker innen år ga 95 %
intervall for årsmarginen [0,036350, 0,045826] og [0,011415, 0,015052].
Nedre grense var positiv også i alle åtte kombinasjoner av år og regime.
Svakest var nedtrend i 2023 (+0,000960) og opptrend i 2024 (+0,001912).
Minst 100 utfall per side over åtte uker per intervall. 2022 hadde ett
treningsår og bidraget gikk mot NED.

**Skille mellom utfall.** Ved kjente ulike priser målte vi forskjellen i
gjennomsnittlig logitbidrag på faktiske OPP og NED. I 2023 sto siste
treningsår for +0,000845 av +0,003150 (26,8 %). I 2024 var det
+0,000568 av +0,002348 (24,2 %). Begge år hadde positivt bidrag i sju
av tolv måneder. I 2024 var det negativt i opptrend og sideveis.
Dette er beskrivende. Det sier ikke hvor ofte retningen ble riktig.

**Grense.** I 2024 kom +0,086482 av siste bidrag fra vektene og
+0,001290 fra konstantleddet. Endring i de skjulte signalene er ikke
isolert. Det er ikke bevist at å fjerne eller svekke siste år hjelper.
Årsfiler fra én deling brukes aldri som modell i en annen deling.

210 tester. Alle 212 508 skårer ble gjenskapt innen 1,16 × 10⁻⁷,
største avvik i oppdelingen 2,23 × 10⁻¹⁶ eller mindre. Uavhengig
avstemming av antall, snitt og varians fra 36 måneder og 150 grupper,
inkludert de opprinnelige referansene for første og motsatt treff.
210 708 planlagte utstedelser, 203 026 avgjørbare. Siste utstedelse
30.12.2024 kl. 23.55 UTC, fullt modent 31.12 kl. 23.55 UTC, omtrent
722 og 721 dager tidligere. 15 fryste filer, 17,35 sekunder, ingen
modellkall, trening, DEV eller TEST. Kilde `12c2465df`, terminal
`74e7a7e1283f`, resultat `3ba89f3b6ed4`, SOURCE 422 og FINAL 5.
Se `paired_path_goal.evidence.post_hit_annual_head`.

**Grense for én vektfaktor.** Bruker bare publiserte gjennomsnitt,
standardavvik, antall og Brier på samme rader. La g være original logit,
z siste års bidrag og t andelen som fjernes. For kjente ulike utfall y
er den deriverte av loggtap ved t = 0 lik z·(y − p), der p er opprinnelig
P(OPP). Andrederivert er ikke-negativ for alle t. En positiv nedre grense
for stigningen gir derfor en grense for alle positive nedvektinger.

La a være andelen av alle planlagte utstedelser som endte på angitt side,
d gjennomsnittlig sannsynlighet for feil på den siden, u sidens andel
blant kjente ulike og W vektet varians i p innen de to utfallsklassene.
W fås fra Brier minus vektet kvadrat av de to d-verdiene. Med snitt m
og standardavvik s for z på alle planlagte rader gir Cauchy–Schwarz
nedre grense m·d − s·√((d² + W/u)/a − d²). Bruk feilsannsynlighet
på angitt side og null på de andre radene i ulikheten.

På faktiske oppganger var nedre grense ved nedvekting +0,01292 i 2023
og +0,02804 i 2024. På nedganger var den ved oppvekting +0,01382 og
+0,02909. En annen oppdeling via skillet i z bekreftet fortegnene.
Ingen annen enkeltfaktor bevarer begge loggtapene. Dette gjelder fryste
skårer, ikke ny trening. For samlet tap ga de opprinnelige tabellene
negativ derivert ved nedvekting i 2023 og uavklart fortegn i 2024.
Se `post_hit_annual_head.loss_bounds`.

### En felles nedvekting av siste år kan knapt rette OPP-skjevheten

[ANNUAL_LIMIT 001](gx1/audit/native_m5_post_hit_annual_head_v1.py) er
fullført og forbrukt. Samme tre kronologiske TRAIN-delinger. For hver
rad er ny skår g − t·z med samme t fra 0 til 1 på hele delingen.
Krev strenge fortegn og minst like mange riktige på hver side. Ingen
faktor er valgt. Vi ga først uttelling for alle riktige valg som kan
vinnes tilbake på den overrepresenterte siden. Neste tapte riktige
valg setter da grensen for hvor mange feil som kan rettes.

| TRAIN | Riktige OPP / NED | Falske OPP / NED | Ekstra valg | Høyst fjernet | Minst igjen |
|---|---:|---:|---:|---:|---:|
| 2022 | 11 947 / 22 327 | 12 104 / 21 335 | 9 231 NED | 0 | 9 231 |
| 2023 | 22 864 / 11 200 | 22 799 / 10 662 | 12 137 OPP | 164 | 11 973 |
| 2024 | 32 721 / 2 739 | 29 637 / 2 691 | 26 946 OPP | 2 | 26 944 |

I 2024 trakk z mot OPP på alle 67 788 avgjørbare par. Ingen av de
2 691 tapte OPP-treffene kan da vinnes tilbake. Bare to falske OPP
kan skifte side før det første riktige OPP-valget går tapt. Minst
39,747 prosentpoeng i avvik gjenstår. I 2023 ga vi uttelling for
135 mulige gjenvunne treff. Selv da gjenstår minst 17,731 poeng.
Grensene er optimistiske. 2022 med ett treningsår er beskrivende.

**Loggtap.** Målt derivert ved null nedvekting var +0,028843 og
+0,041800 på faktiske oppganger i 2023 og 2024. Ved oppvekting på
nedganger var den +0,030865 og +0,045737. Alle ligger innenfor de
tidligere grensene. For samlet loggtap ved nedvekting var stigningen
−0,001220 [−0,002186, −0,000568] og −0,000008 [−0,000909, +0,001129].
95 % intervaller fra 10 000 parede trekk av fireukersblokker innen år.
Samlet tap kan altså falle lokalt i 2023 mens tapet på OPP øker.

**Hva full korreksjon krever.** Se «Grense for binære valg» over.
Med høyst 2 691 feil av hver type får vi dessuten en nedre grense for
AUC på 0,84721 mot målt 0,51104 i hele 2024. Ved en felles terskel må
hver riktig OPP rangere over hver riktig NED. Alle mulige trefftabeller
ble kontrollert. Ingen slik grense er satt for delvis forbedring eller FLAT.

**Etterkontroll.** Avstemte begge treffrater, feil, antall og fortegn
mot originalrapportene og loggtapets stigning mot de uavhengige
grensene. 203 026 par, hvorav 106 421 med ordnet dobbeltreff.
200 tester besto. I tillegg holdt grensen ved uttømmende kontroll av
strenge valg i 2 356 syntetiske tilfeller med 21 049 evalueringer.
Ingen nye modellkall, vektoppdateringer, DEV eller TEST. Virkningen
av ny trening er uavklart. 16,26 sekunder. Terminal `276dd3ff7f46`,
resultat `cb1443cdf237`, SOURCE 427 og FINAL 5.
Se `paired_path_goal.evidence.post_hit_annual_limit`.

### Fjerning av ukens felles retningsfeil ga svakere treff i alle tre år

[CLOCK_CENTER 001](gx1/audit/native_m5_post_hit_clock_moments_v1.py)
er forbrukt og forkastet. Ved +60 trakk vi fra ukens gjennomsnitt av
P(OPP gitt ulik pris) minus faktisk OPP på 99 905 modne, kjente ulike
par i første uke. Likhetsledd, ukjente utfall, nevner, terskel og
treffbaner uendret. Samme fryste tilstand og lagrede AdamW-momenter som
i CLOCK_GRAD 002 og CLOCK_MOMENTS. Hvert ukepar startet på nytt.
Sammenligningen gjelder beregnet utslag i siste lag på den neste uken.

| Senere TRAIN | Par | Ordinær → sentrert, riktige | Endret treff OPP / NED | OPP-avvik i prosentpoeng | AUC |
|---|---:|---:|---:|---:|---:|
| 2022 | 33 437 | 16 774 → 16 742 | +101 / −133 | −15,58 → −14,88 | 0,50015 → 0,49953 |
| 2023 | 33 181 | 17 028 → 16 970 | +32 / −90 | +19,13 → +19,50 | 0,51945 → 0,51858 |
| 2024 | 33 355 | 17 371 → 17 358 | −19 / +6 | +40,50 → +40,43 | 0,50821 → 0,50779 |
| Samlet | 99 973 | 51 173 → 51 070 | +114 / −217 | +14,65 → +14,99 | 0,51276 → 0,51216 |

**Usikkerhet.** 10 000 parede trekk av fire sammenhengende ukepar
innen år. Samlet balansert treff falt 0,107 prosentpoeng med 95 %
intervall [−0,218, −0,027]. Endret AUC −0,000607 [−0,001078, −0,000242].
Brier og loggtap økte med henholdsvis 24,81 [12,43, 44,07] og 49,74
[24,89, 88,40] milliondeler. Begge tap økte hvert år. I 2024 var
intervallet for endret AUC [−0,000812, +0,000031]. Loggtap for retning
ved ordnet dobbeltreff økte hvert år, 52 480 par samlet.

**Stabilitet.** 27 av 36 måneder fikk dårligere Brier, 17 mindre
absolutt skjevhet og 12 flere riktige. I 2024 valgte varianten OPP i
92,12 % mot faktisk 51,70 %. Andelen OPP-valg varierte månedlig fra
89,00 til 93,97 %, faktiske oppganger fra 47,39 til 54,98 %. Treff på
OPP falt fra 92,83 til 92,72 %, på NED steg det fra 8,47 til 8,51 %.
Svakeste måned i 2024 var desember med 48,38 % balansert treff.

**Beskrivende grupper.** Minst 100 valg og utfall per retning over
åtte prøveuker for begge varianter ga dekning i 33, 34 og 19 av 50
grupper, 46 samlet. Svakest i 2024 var DUUUU med 49,29 % balansert
treff på 1 949 par. Samlet var DUDUU svakest med 42,11 % på 409 par.
68 av 200 grupper er uavklart. Ingen utvelgelse.

**Etterkontroll.** Alle 36 stoppgrunner, år, måneder, gruppesummer
og begge sider er kontrollert mot originalene. Nullgradient med
lagrede momenter ga 51 122 riktige. Ordinær gradient ga 51 flere,
sentrert 52 færre. Største avvik mellom to gradientberegninger var
under 9,81 × 10⁻¹⁹. Første vertskontroll stoppet før plan med en ekstra
loggprosess. Ny full kontroll besto med tre inaktive køoppgaver.

207 tester. Ni fryste filer, 78 ukepar, 156 analytiske gradienter,
11,99 sekunder. Ingen modellkall, vektoppdatering, DEV eller TEST.
Utstedt senest 27.12.2024 kl. 22 UTC, modnet 28.12 kl. 22 UTC,
omtrent 725 og 724 dager siden. Ingen urørt bekreftelse eller
dokumentert økonomisk fordel. Kilde `afb45027c`, terminal `62a1a4ddbe9e`,
resultat `3797e73fcb1e`, SOURCE 414 og FINAL 5.
Se `paired_path_goal.evidence.post_hit_clock_center`.

### Siste ukes gradient ga 51 flere riktige enn bare lagret AdamW-tilstand

[CLOCK_MOMENTS](gx1/audit/native_m5_post_hit_clock_moments_v1.py) er
fullført og forbrukt. 99 973 avgjørbare prognoser i 78 senere uker.
Gjenskapte fryst modell og beregnet ordinært utslag fra CLOCK_GRAD 002
for hvert år og alle 36 måneder. Ingen ny kjøring gjennom modellen.
Mellomleddet er et beregnet AdamW-steg med eksplisitt nullgradient.
Det beholder begge innkommende momenter og stegteller. Bidraget fra
ny gradient omfatter også det den endrer i den adaptive skaleringen.

| TRAIN | Fryst, riktige | Lagret tilstand alene | Med ny gradient | Bidrag lagret | Bidrag ny |
|---|---:|---:|---:|---:|---:|
| 2022 | 16 749 | 16 765 | 16 774 | +16 | +9 |
| 2023 | 17 020 | 16 991 | 17 028 | −29 | +37 |
| 2024 | 17 361 | 17 366 | 17 371 | +5 | +5 |
| Samlet | 51 130 | 51 122 | 51 173 | −8 | +51 |

**Ny gradient mot nullgradient.** Begge tap lavere i 26 av 36 måneder.
Samlet Brier −22,71 [−40,81, −10,30] og loggtap −45,52 [−81,83, −20,68]
milliondeler. AUC +0,000553 [0,000188, 0,000995]. Ved sammenligning
med helt uendret modell omfattet alle tre intervaller null. Dette er en
etterkontroll der vi allerede hadde sett endringen mot uendret modell.

**Sju brudd på kravene.** Loggtap på OPP økte i 2022, 2023 og samlet.
I 2024 økte tapet på NED selv om begge samlede tap falt i 11 måneder.
Absolutt OPP-avvik økte i 2022 og 2024. I 2024 omfattet intervallet for
AUC-endring null. 10 000 trekk av fire toukersperioder innen hvert år.
Ingen godkjenning av ny læringsmetode eller oppskalering.

202 tester. 78 analytiske gradienter, ingen oppdatering, DEV eller TEST.
Samme siste prøve og modning som CLOCK_GRAD 002. Kilde `3dc407ee0`,
terminal `11c47e15e432`, resultat `0d3ce8aadb10`, arkiv 408 og 5.
Se `paired_path_goal.evidence.post_hit_clock_moments`.

### Sammenligning ved samme klokkeslett ga ingen stabil forbedring i utgangslaget

[CLOCK_GRAD](gx1/audit/native_m5_post_hit_clock_grad_v1.py) 002 er
fullført og forbrukt. Forkast tilleggstapet. Egen plan med samme
innganger, protokoll og krav som 001. Radantall lagret som vanlig heltall
og rapporten kontrollert med samme JSON-koder. Ingen bruk av utdata fra 001.

Modellene ved 276, 554 og 831 steg er trent bare før hvert prøveår.
Opprinnelig skår, første treff og begge vendinger ble gjenskapt eksakt
på 212 508 rader. 26 atskilte perioder på to uker per år. Minst 26 timer
mellom siste fulle modning i første uke og første prognose i neste.
104 648 rader i første del, 48 194 par med motsatt retning og samlet
parvekt høyst én per rad. I andre del var 99 973 av 104 698 avgjørbare,
derav 52 480 med ordnet dobbeltreff.

Bare utgangslaget ved +60. Beregnet lokalt AdamW-utslag fra ordinært
treklassetap og fra samme tap med ett tillegg for skille innen samme
uke, New York-klokkeslett og M5-DI-fortegn. Samme fryste innkommende
momenter. Ingen oppdatering av modellen. Ingen delte gradienter eller
endring i første treff og ordnede vendinger.

| TRAIN | Utfall | Riktige før | Ordinær | Med tillegg | Endring i loggtap mot ordinær, milliondeler |
|---|---:|---:|---:|---:|---:|
| 2022 | 33 437 | 16 749 | 16 774 | 16 771 | +2,113 |
| 2023 | 33 181 | 17 020 | 17 028 | 17 023 | +1,307 |
| 2024 | 33 355 | 17 361 | 17 371 | 17 371 | −0,044 |
| Samlet | 99 973 | 51 130 | 51 173 | 51 165 | +1,126 |

Samlet endring i Brier +0,562 [−1,096, +1,926] og loggtap +1,126
[−2,197, +3,859] milliondeler. AUC fra 0,512765 til 0,512754. Loggtap
for NED økte i alle tre år. 39 av 78 senere uker fikk lavere loggtap.
10 000 parvise trekk av fire påfølgende toukersperioder innen år.
Ujusterte 95 % intervaller. Siste prøveutstedelse 27.12.2024 kl. 22 UTC
og siste fulle modning dagen etter, omtrent 725 og 724 dager gamle.
Ingen pilot, DEV, TEST eller oppskalering.

220 tester. 832 modellkall og 156 gradienter. Største avvik mot
håndberegning under 1,74 × 10⁻¹⁸. Kilde `0b33b87c5`, terminal
`ea3afab10abd`, resultat `46eff639ad3b`, arkiv 423 og 13.
Se `paired_path_goal.evidence.post_hit_clock_grad`.

### Første kontroll av gradienter ved samme klokkeslett stanset under lagring

[CLOCK_GRAD](gx1/audit/native_m5_post_hit_clock_grad_v1.py) 001 er
avbrutt og forbrukt. Loggen bekrefter 832 fryste beregninger. Rapporten
stanset i JSON-koderen. Radantallet i hver kildeuke var et NumPy-heltall.
Gjenskapt på syntetisk kalender med den faktiske koderen. Ingen godkjent
resultatfil. De tre foreløpige filene mangler fullføringsmanifest og
brukes ikke. De står urørt. Ingen modelloppdatering, DEV eller TEST.

219 tester før start. Kilde `813f0affc`, terminal `d868889d3bec`,
arkiv 419 og 9. Terminalen har ingen kildeattest. Alle 376 kildehasher
kontrollert separat etter stopp. Se `paired_path_goal.evidence.post_hit_clock_grad_abort`.

### Mindre OPP-skjevhet kostet 1 092 riktige prognoser

[PRIOR_CLOCK](gx1/audit/native_m5_post_hit_prior_clock_v1.py) er avsluttet
og forbrukt. Forkast fratrekket. Den fryste modellen og første og ordnet
motsatt treff beholdes. Kun tidligere TRAIN i hvert prøveår, start 2021.
Én prognose per tidspunkt. Trekk fra snittet av tidligere planlagte
skårer i samme UTC-uke, femminutt i New York og M5-DI-fortegn. Ingen
betingelse om kjent, likt eller motsatt utfall. Behold råskåren uten
tidligere motpart. Bare de tre eksisterende årsfilene er brukt.

| TRAIN | Utfall | Med historikk | OPP-valg før → etter | Faktisk OPP | Endring i riktige | Måneder med begge tap lavere |
|---|---:|---:|---:|---:|---:|---:|
| 2022 | 67 713 | 41 164 | 35,52 → 42,40 % | 49,15 % | −190 | 5 |
| 2023 | 67 525 | 41 155 | 67,62 → 55,00 % | 49,65 % | −177 | 6 |
| 2024 | 67 788 | 41 116 | 91,99 → 66,08 % | 52,24 % | −725 | 2 |
| Samlet | 203 026 | 123 435 | 65,05 → 54,50 % | 50,35 % | −1 092 | 13 |

127 351 av 210 708 planlagte hadde en tidligere motpart. Begge tap økte
i hvert år, både på alle avgjørbare og på dem med motpart. Samlet
balansert treff fra 51,02 til 50,56 %. Treff på OPP fra 66,07 til 55,05 %
og på NED fra 35,98 til 46,06 %. AUC fra 0,51474 til 0,50734. Parvis
endring −0,00740 [−0,01227, −0,00298]. Brier økte med 0,000169
[0,000005, 0,000330] og loggtap med 0,000338 [0,000010, 0,000661].
Ujusterte 95 % intervaller fra 10 000 trekk av fireukersblokker innen år.

**2024.** Treff på OPP fra 92,40 til 66,58 %, NED fra 8,46 til 34,46 %.
Snitt absolutt månedsavvik fra 39,81 til 13,86 prosentpoeng. Balansert
treff økte usikkert fra 50,43 til 50,52 %. Brier økte 0,000465
[0,000133, 0,000832]. Av 50 paneler hadde 28 støtte. Største økning i
Brier var 0,001309 på 1 997 rader med M5/M15/H1 opp og H4/D1 ned.
Gruppeforskjellene er beskrivende.

190 tester, alle måneder og paneler avstemt. Kilde `eef70699e`,
terminal `8853c1162290`, resultat `b47dcd146bb2`, arkiv 398 og 5.
Ingen nye modellkall, trening, DEV, TEST eller oppskalering.
Siste utstedelse i denne kontrollen var 30.12.2024 kl. 23.55 UTC,
siste fulle modning 31.12 kl. 23.55, ca. 722 og 721 dager siden.
Siste gjenbrukte DEV er fra juni 2026. Ingen uavhengig bekreftelse.
Se `paired_path_goal.evidence.post_hit_prior_clock`.

### Modellen rangerte 51,58 % av parene med motsatte utfall riktig

[MATCHED_CLOCK](gx1/audit/native_m5_post_hit_matched_clock_v1.py)
er avsluttet og forbrukt. Start 2021 besto det avgrensede kravet til
betinget rangering i TRAIN. Samme UTC-uke, femminutt i New York og
fortegn på M5-DI ved utstedelse. Minst én time imellom og ulike lokale
datoer. Ingen fasit eller skår ved pardannelse. Av 205 935 planlagte par
hadde 5 766 ukjente utfall, 357 lik kurs, 100 447 samme retning og
99 365 motsatte retninger. Sistnevnte omfattet 136 842 unike utstedelser.
Vi kan først vite om et par fikk motsatte utfall i ettertid.

| TRAIN | Par med motsatt utfall | Riktig rang, start 2021 | 95 % intervall | Start 2015 | PCONTRAST |
|---|---:|---:|---:|---:|---:|
| 2022 | 32 800 | 51,01 % | 49,78–52,24 % | 50,74 % | 50,17 % |
| 2023 | 33 105 | 52,16 % | 51,03–53,11 % | 51,00 % | 51,14 % |
| 2024 | 33 460 | 51,57 % | 50,48–52,59 % | 51,85 % | 51,11 % |
| Samlet | 99 365 | 51,58 % | 50,89–52,20 % | 51,20 % | 50,81 % |

10 000 felles trekk av fireukersblokker innen år. For kort modell
ble samlet endring i parets Brier −0,000375 og loggtap −0,000751
mot lik skår. I 2024 var endringene −0,000276 og −0,000552.
Forhåndsvalgte ensidige 95 % øvre grenser var under null for begge,
tosidige intervaller omfatter null i 2024. Svakeste måned i 2024
var februar med 48,32 % på 2 672 par etter datoen for siste rad.
Ti måneder over 50 %. Ingen påstand om treff på enkeltprognoser,
økonomi, uavhengig bekreftelse eller sikker forskjell mellom modellene.

Tre fryste pararkiver og tre arkiver med modellbidrag. Alle 36 måneder
og begge oppdelinger av skårene avstemt. 194 tester. Ingen ny trening,
modellkall, DEV eller TEST. Kilde `46365ff3a`, terminal `7b5795ec7e9a`,
resultat `cc92bf951611`, arkiv 396 og 5.
Se `paired_path_goal.evidence.post_hit_matched_clock`.

### Det direkte globale bidraget forklarer lite av overvekten av OPP-valg i kort modell

[FOLD_PARTS](gx1/audit/native_m5_post_hit_fold_parts_v1.py) er avsluttet
og forbrukt. Forkast å trekke fra det direkte globale leddet. Behold alle
tidsrammer og kontekst. Seks fryste nettverk fra før hvert måleår
2022–2024 gjenskapte retningsskår, grunnrate, første og ordnet motsatt
treff eksakt på alle 212 508 radene før analyse. 203 026 ulike utfall.
Siste utstedelse 30.12.2024 kl. 23.55 UTC og modning 31.12 kl. 23.55.
Omtrent 722 og 721 dager gamle. Kun TRAIN.

| Måling i 2024 | OPP-valg | OPP-treff | NED-treff | Balansert | AUC | Brier | Loggtap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Start 2021 | 91,99 % | 92,40 % | 8,46 % | 50,43 % | 0,51104 | 0,249434 | 0,692015 |
| Start 2021 med fratrekk | 91,89 % | 92,14 % | 8,39 % | 50,27 % | 0,50814 | 0,249624 | 0,692396 |
| Start 2015 | 56,59 % | 57,29 % | 44,18 % | 50,74 % | 0,51073 | 0,249839 | 0,692824 |
| Start 2015 med fratrekk | 73,21 % | 72,97 % | 26,54 % | 49,75 % | 0,50276 | 0,249824 | 0,692796 |

**Start 2021 i 2024.** Faktisk 52,24 % OPP, snitt P(OPP) 52,07 %.
Avviket i valg på +39,75 prosentpoeng består av −2,57 fra grunnraten,
+2,39 fra endringen i sannsynlighet og +39,92 fra 50 %-terskelen.
35 460 riktige mot 35 412 ved alltid OPP. Fratrekket flyttet 1 240
fra OPP og 1 171 til OPP. Det kostet 115 riktige. Absolutt månedsavvik
i snitt fra 39,81 til 39,72 prosentpoeng. Samtlige fire ujusterte
95 % intervaller for endring omfatter null. For start 2015 økte
absolutt OPP-avvik med 16,62 [15,09, 18,49] prosentpoeng og AUC falt
0,00797 [0,00283, 0,01398]. 10 000 parvise trekk av fireukersblokker.

**Bidrag i loggodds for kort modell i 2024.** Grunnrate −0,01314,
lært konstant +0,00124, de tre første inngangene samlet +0,04762,
direkte globalt +0,04674 og siste ledd +0,00026. Det globale leddet sto
for 69 % av snittforskjellen i skår mellom faktiske OPP og NED.
Separat oppdeling med null som referanse ga +0,00014, lokalt +0,05780,
globalt +0,08958 og samspill −0,05291. Inngangene deler informasjon.
Oppdelingene skal ikke legges sammen og beviser ingen årsak.

214 tester, 1 664 modellkall, største rekonstruksjonsfeil under
1,36 × 10⁻⁷. Alle 36 måneder avstemt. Kilde `0472a10fb`, terminal
`c08dfef2a5cf`, resultat `538b481442c2`, arkiv 411 og 13.
Ingen vektendringer, DEV, TEST eller oppskalering.
Se `paired_path_goal.evidence.post_hit_fold_parts`.

### Utvidet kontroll avdekket fire tydelige svekkelser med lang historikk

[PAIRED_HOLM](gx1/audit/native_m5_post_hit_paired_holm_v1.py) er avsluttet
og forbrukt. Egen presisjonskontroll av samme 1 000 sammenligninger
etter at vi fant begrensningen ved 10 000 trekk. Alle 785 opprinnelige
målbare p-verdier gjenskapt eksakt. Én million parvise trekk innen år.
De 215 uavklarte forble uavklarte. Ytterligere 20 tester fikk minst ett
tomt trekk i fire M5–D1-grupper. Alle 235 teller med p = 1 i korreksjonen.
Uavhengig kontroll av sortering og Holm-justering for de 765 målbare.
Ingen nye prognoser, vekter, treningsvalg, DEV eller TEST.

| År og gruppe | Tapsmål | Økning fra kort til lang | Holm-p | Følsomhet for trekningene |
|---|---|---:|---:|---:|
| 2024 New York | Brier NED deretter OPP | 0,0007145 | 0,0010 | 0,0000–0,0038 |
| 2022 sterkeste 10 % | Brier retning | 0,0017744 | 0,0040 | 0,0010–0,0088 |
| 2022 sterkeste 10 % | Loggtap retning | 0,0035661 | 0,0040 | 0,0010–0,0088 |
| 2022 utenfor de tre øktene | Brier OPP deretter NED | 0,0020154 | 0,0130 | 0,0068–0,0209 |
| Samlet utenfor de tre øktene | Brier OPP deretter NED | 0,0009311 | 0,0478 | 0,0352–0,0622 |

Fem utslag ved 0,05. De fire første holder seg under grensen ved
Holm-justering av marginale Wilson-grenser for simuleringsstøy. Siste
rad er følsom for trekningene. Dette sier bare noe om trekningenes
presisjon. New York har 25 723 vurderbare forløp for vendinger i 2024.
Ingen endring av primærintervaller eller stoppbeslutning. Ingen påstand
om uavhengig bekreftelse eller økonomisk fordel.

191 tester bestått, inkludert to nye kontroller etter rettelse av
syntetiske vendingssannsynligheter. Kilde `394cc2f3b`, terminal
`046595282b82`, resultat `196055a2d4cd`, arkiv 392 og 5.
Se `paired_path_goal.evidence.post_hit_paired_holm`.

### Tidligere start reduserte skjevheten og tapte samlet på markedsretning

[PAIRED_POOL](gx1/audit/native_m5_post_hit_paired_pool_v1.py) er avsluttet
og forbrukt. Samme tre fryste TRAIN-prøveår 2022–2024. 212 508 rader,
210 708 planlagte, 7 497 ukjente innenfor planen og 185 like. På 203 026
ulike par gikk 102 220 OPP og 100 806 NED. Hvert år bruker kun tidligere
trening og egne styrkegrenser. Alle 36 måneder og 150 årspaneler gjenskapt
uten nye modellkall. 10 000 parvise trekk av fireukersblokker innen år.

| Start | Balansert treff | Treff OPP / NED | AUC | Brier | Loggtap | OPP-avvik i prosentpoeng |
|---|---:|---:|---:|---:|---:|---:|
| 2015 | 50,88 % | 53,76 / 48,00 % | 0,51027 | 0,250040 | 0,693229 | +2,54 |
| 2021 | 51,02 % | 66,07 / 35,98 % | 0,51474 | 0,249905 | 0,692957 | +14,70 |
| PCONTRAST | 50,91 % | 43,48 / 58,34 % | 0,51270 | 0,249966 | 0,693079 | −7,77 |

Gjennomsnittlig absolutt månedsavvik 11,28 / 24,64 / 10,13 prosentpoeng.
Lang modell varierte fra −20,63 til +29,79. Begge retningstap falt i
17 av 36 måneder mot kort, 18 mot eget grunnnivå og 15 mot PCONTRAST.
Balansert treff for lang modell 50,43–51,36 % og AUC 0,50485–0,51640
i ujusterte 95 % intervaller. Samlet Brier økte 0,000136 og loggtap
0,000272 mot kort. Ensidige øvre 95 % grenser +0,000343 og +0,000688,
begge skulle vært under null. Lang modell tapte også mot eget grunnnivå
på begge punktmål. Første treff bedre med −0,002384. Begge vendingstap
litt lavere samlet, usikre fortegn og brudd for NED fulgt av OPP i 2024.
Ingen oppskalering.

**Sterke signaler.** Faktisk dekning ved 1 / 5 / 10 / 20 % var 0,99 /
4,91 / 9,52 / 18,98 %. Balansert treff ved 1 % var 52,56 % samlet
[48,75 %, 56,64 %]. Andelen OPP-valg på ulike par skiftet fra 86,94 til
3,21 og 1,14 %. Radvektet middel av de tre årsverdiene for balansert
treff var 49,70 %. Ulike nevnere forklarer at disse målene avviker.
For få OPP-valg i 2023 og 2024. Ingen robust påvist fordel i denne halen.

**Begrensning i Holm-kontrollen.** Fem tapsmål i 50 paneler for hvert år
og samlet gir 1 000 tester. 215 uavklart. Sju traff laveste mulige
p-verdi. Med én tillagt i teller og nevner kan minste justerte p bare
bli 1 000 / 10 001 ≈ 0,10. Ingen forverring kan dermed få utslag ved 0,05.
Opprinnelig vurdering bevart. Egen presisjonskontroll forhåndslåst
i `direction_program.decade.paired_holm_diagnostic`. Ingen ny primærtest.
186 tester, kilde `75681b0e7`, terminal `1ece119df385`, resultat
`4575dde10423`, arkiv 386 og 5. Se `paired_path_goal.evidence.post_hit_paired_pool`.

### Lengre historikk reduserte OPP-skjevhet i 2024 og strøk på retningstap og NED deretter OPP

[PAIRED24](gx1/audit/native_m5_post_hit_paired24_v1.py) er avsluttet
og forbrukt. 556 modellkall før åpning av utfall, ingen oppdatering.
Av 70 943 TRAIN-rader var 600 utenfor planlagt klokke. Av de 70 343
planlagte var 2 496 ukjente og 59 like fra +5 til +60. På 67 788
ulike par gikk 35 412 OPP og 32 376 NED, faktisk OPP 52,24 %.

| Trening før 2024 | Balansert treff | Treff OPP / NED | AUC | Brier | Loggtap | OPP-avvik i prosentpoeng |
|---|---:|---:|---:|---:|---:|---:|
| 2015–2023, steg 2 494 | 50,74 % | 57,29 / 44,18 % | 0,51073 | 0,249839 | 0,692824 | +4,35 |
| 2021–2023, steg 831 | 50,43 % | 92,40 / 8,46 % | 0,51104 | 0,249434 | 0,692015 | +39,75 |
| PCONTRAST fra 2021–2023 | 50,76 % | 36,52 / 65,00 % | 0,51081 | 0,250050 | 0,693248 | −16,44 |

Gjennomsnittlig OPP-sannsynlighet 50,33 / 52,07 / 49,70 %. OPP-valg
56,59 / 91,99 / 35,80 %. Snitt absolutt månedsavvik 6,74 / 39,81 / 16,37
prosentpoeng. Lang modell fra −7,44 i april til +18,46 i februar.
Når alle fem tidsrammer pekte ned, valgte kort modell OPP 2 839 av
2 859 ganger. Lang modell valgte OPP 2 118 ganger, faktisk 1 575.

**Låste krav.** Lang modell slo kort på begge retningstap i fire måneder,
eget grunnnivå i ni og PCONTRAST i åtte. For året økte Brier med 0,000404
[−0,000055, +0,000972] og loggtap med 0,000809 [−0,000111, +0,001944]
mot kort modell. Ujusterte 95 % intervaller fra 10 000 parvise trekk av
fireukersblokker. Første treff bedre med −0,001693. OPP fulgt av NED
−0,000074. NED fulgt av OPP +0,000188 [+0,000092, +0,000313]. Dermed
strøk både primærkravet og bevaring. 27 av 49 undergrupper med støtte,
størst Brier-økning i UDUUU (+0,001540). Ingen oppskalering.

| PCONTRAST-grense | Faktisk dekning | Ulike par | OPP / NED valgt av lang modell | Balansert treff |
|---|---:|---:|---:|---:|
| 1 % | 0,50 % | 352 | 4 / 348 | 49,51 % uten støtte |
| 5 % | 3,91 % | 2 731 | 193 / 2 538 | 50,78 % |
| 10 % | 7,65 % | 5 316 | 864 / 4 452 | 50,83 % |
| 20 % | 15,33 % | 10 384 | 2 885 / 7 499 | 50,58 % |

229 tester. Kilde `c473c3b21`, terminal `6b9f730bfdf0`, resultat
`aa73933aeaaa`, arkiv 392 og 11. Ingen DEV, TEST, uavhengig bekreftelse
eller økonomisk konklusjon. Se `paired_path_goal.evidence.post_hit_paired24`.

### Lang modell før 2024 er fryst ved steg 2 494

[H24R](gx1/audit/native_m5_post_hit_ten_training_v1.py) er avsluttet og
forbrukt. Én gjennomgang 2015–2023, 637 523 modne rader fra urørt INITIAL.
Ni årsavslutninger, alle 2 494 grupper kontrollert mot INITIAL. De siste
831 gruppene stemmer med F24R i år, gruppe, størrelse og støtte for alle
tre tap. Siste gruppe 28 rader. Sluttilstand `f3d531c094c9`.
Kjøretid 15 937 s. Median norm før klipping 1,9420. Klipping på 2 486
steg. Løpende tap per rad 1,743481 / 2,889667 / 0,595795. De er målt
på skiftende vekter og ulik historikk. Ingen 2024, DEV eller TEST.

Kilde `d4488de0e`, uendrede 363 kildefiler og 339 tester, terminal
`2a6da7be1227`, resultat `c4ed83817e6c`, arkiv 395 og 19.
Se `paired_path_goal.evidence.post_hit_h24r`.

### Gjenopptak kontrollert for begge startene før 2024

[H24C](gx1/audit/native_m5_post_hit_ten_training_v1.py) er avsluttet
og forbrukt. I ny prosess stemte begge lokale steg etter lagring med
H24W på alle 284 rader. Identisk sluttilstand `1d78fa32948e`.
Kilde `fffc8fd59`, samme 363 kildefiler og 339 tester, terminal
`da3d90174f7e`, resultat `a1e1ae0158c0`, arkiv 394 og 10. Ingen
prøveårsprognoser, DEV eller TEST. Se `paired_path_goal.evidence.post_hit_h24c`.

### Kontrollpunkt for 2015-starten før 2024

[H24W](gx1/audit/native_m5_post_hit_prefix_training_v1.py) er avsluttet
og forbrukt. Fire lokale steg fra lang INITIAL på de samme siste 796
2023-radene som F24W. Lagret etter to. Identisk plan for de 831 siste
gruppene i begge historikker. Sluttilstand `1d78fa32948e`.
339 tester, 363 kildefiler. Kilde `9b0789bc0`, terminal `6b12cebece08`,
resultat `f69b8dd89938`, arkiv 392 og 11. Ny vertskontroll etter
WmiApSrv bestod. Ingen 2024, DEV eller TEST.
Se `paired_path_goal.evidence.post_hit_h24w`.

### PCONTRAST snur OPP-avviket til NED i alle 36 treningsmåneder

[F24PC](gx1/audit/native_m5_post_hit_f22_contrast_v1.py) er avsluttet
og forbrukt. Samme 202 931 ulike par i 2021–2023 og frosne prognoser ved
steg 831. Fire Newton-steg med to koeffisienter, ingen nettverksendring.
Faktisk OPP 49,67 %. PCONTRAST ga 49,70 % i snitt og 76 131 OPP-valg
(37,52 %). Månedsavvik fra −20,20 til −1,57 prosentpoeng.

| TRAIN | Balansert treff | Treff OPP / NED | AUC | Brier | Loggtap | OPP-avvik i prosentpoeng |
|---|---:|---:|---:|---:|---:|---:|
| Nettverk | 50,14 % | 92,96 / 7,32 % | 0,50857 | 0,250698 | 0,694546 | +43,15 |
| Faste koeffisienter lik én | 50,45 % | 46,55 / 54,35 % | 0,51040 | 0,249958 | 0,693063 | −3,57 |
| PCONTRAST | 50,67 % | 38,19 / 63,15 % | 0,51028 | 0,249904 | 0,692956 | −12,16 |

Absolutt månedsavvik i snitt 43,12 / 4,54 / 12,21 prosentpoeng.
Styrkegrensene låst på 210 632 planlagte utstedelser før 2024. Blant
de sterkeste 1 % var bare 17 av 2 107 valg OPP. 1 080 riktige på 2 106
ulike par, mot 1 087 ved alltid NED. Ingen utvelgelse ut fra treff.
Fryst tilstand `55b15a92c62f`. Ingen bruk av 2024, DEV eller TEST.

317 tester, kilde `e7cf63422`, terminal `394b2673c439`, resultat
`d87a366ec177`, arkiv 386 og 11. Ventet på avsluttet oppdateringsprosess.
Samme oppstart 113, to nye godkjente vertskontroller. Se
`paired_path_goal.evidence.post_hit_f24pc`.

### Kort modell velger OPP på 92,82 % av egne avklarte treningsrader

[F24_SCORE](gx1/audit/native_m5_post_hit_f24_score_v1.py) er avsluttet og
forbrukt. Fryst steg 831. 831 modellkall og ingen oppdatering. 212 420
rader fra 2021–2023, 210 632 planlagte, 9 316 uten sammenlignbart utfall
inkludert de 1 788 utenfor planen og 173 uendrede i egen kategori.
Av 202 931 ulike par gikk 100 799 OPP og 102 132 NED. Modellen valgte
OPP 188 357 ganger. Ingen likhet ved terskelen. Ingen 2024, DEV eller TEST.

| TRAIN | Balansert treff | Treff OPP / NED | AUC | Brier | Loggtap | OPP-avvik i prosentpoeng |
|---|---:|---:|---:|---:|---:|---:|
| 2021 | 50,17 % | 92,83 / 7,51 % | 0,50262 | 0,250580 | 0,694311 | +42,45 |
| 2022 | 50,10 % | 93,06 / 7,13 % | 0,50770 | 0,250941 | 0,695033 | +43,81 |
| 2023 | 50,16 % | 92,99 / 7,33 % | 0,51557 | 0,250572 | 0,694294 | +43,18 |
| Samlet | 50,14 % | 92,96 / 7,32 % | 0,50857 | 0,250698 | 0,694546 | +43,15 |

Faktisk OPP 49,67 %, prognosesnitt 52,30 %. Nivåbidrag +2,63
prosentpoeng, valg ved 50 % la til +40,52. OPP-avvik i 36 av 36
måneder fra +36,13 i mai 2021 til +48,53 i juli 2022. Brier slo
TRAIN-grunnnivået i ti måneder, AUC over 0,5 i 25. Grunnnivået
ga samlet Brier 0,249989 og loggtap 0,693126. Skjevheten finnes
på egne treningsrader. Oppdelingen fastslår ingen årsak.

Første og motsatt treff fikk henholdsvis 4,16 og 0,73 % lavere tap enn
INITIAL. Sluttkurstap økte 1,16 %. Samlet over radene steg det på alle
288 horisonter. Gjennomsnittlig økning 0,000766 per rad første time og
0,007151 senere. Fryst treningsresultat gir ingen konklusjon om 2024.

231 tester, kilde `87af2813e`, terminal `1dd76cb714ec`, resultat
`4f4cc0b8c2cd`, arkiv 379 og 11. Se `paired_path_goal.evidence.post_hit_f24_score`.

### Én gjennomgang av 2021–2023 før sammenligningen i 2024

[F24R](gx1/audit/native_m5_post_hit_prefix_training_v1.py) er avsluttet
og forbrukt. Fra urørt INITIAL i tidsrekkefølge, 212 420 modne rader,
831 steg, tre kontrollerte årsavslutninger. Støtten i alle tre tap stemte
med INITIAL i alle grupper, også siste gruppe på 28. Sluttilstand
`9c9cc5c639d7`. Median norm før klipping 2,4152. Klipping på 817 steg.
Løpende tap per rad 1,722978 / 2,860958 / 0,597901 gjelder skiftende
vekter. Siste vektsett må måles separat. Ingen bruk av 2024, DEV eller
TEST og ingen oppskalering.

Kilde `f0569aff3`, 362 uendrede kildefiler, 319 tester, terminal
`bb528908c354`, resultat `2af3bf91e285`, arkiv 392 og 13. NetWatchdog
var borte fra køen ved ny full kontroll. Begge kontroller av oppstart
113 bestod uten aktive instanser i vedlikeholdskøen. Kjøretid 5 386 s.
Se `paired_path_goal.evidence.post_hit_f24r`.

### Eksakt gjenopptak av de to siste gruppene før 2024

[F24C](gx1/audit/native_m5_post_hit_ten_training_v1.py) er avsluttet og
forbrukt. Ny prosess fra lokalt steg 2. Identisk forløp ved steg 3 og 4
på 256 og 28 rader, samme startpunkt og samme sluttilstand
`cb6a996d9dd5` som F24W. Dette verifiserer gjenopptak. Ingen bruk av
2024, DEV eller TEST. Kilde `0ada13493`, uendrede 362 kildefiler og
319 tester, terminal `195e4d924a16`, resultat `62fbacb10127`, arkiv
391 og 10. Se `paired_path_goal.evidence.post_hit_f24c`.

### Lagringskontroll før 2024 fullført på de siste 796 radene

[F24W](gx1/audit/native_m5_post_hit_prefix_training_v1.py) er avsluttet
og forbrukt. Fire lokale AdamW-steg på 256, 256, 256 og 28 rader fra
slutten av 2023. Lagret etter to. Støtten i alle fire gruppene stemmer
med INITIAL. Sluttilstand `cb6a996d9dd5`. Ingen bruk av 2024, DEV eller
TEST. Ingen oppskalering eller gjenbruk av disse vektene i hovedløpet.

319 tester bestått, 362 kildefiler kontrollert. Første vertskontroll før
aktivering stoppet på WmiApSrv. Ny kontroll etter avsluttet prosess
bestod på samme oppstart 113 med null aktive instanser i de tre
køoppgavene. Kilde `e8f171119`, terminal `e967a445d440`, resultat
`ae610fa843e3`, arkiv 388 og 11. Se `paired_path_goal.evidence.post_hit_f24w`.

### Felles startkontroll før 2024 er bestått for begge periodene

[F24_INITIAL](gx1/audit/native_m5_post_hit_f24_initial_v1.py) er avsluttet
og forbrukt. Siste utfall modent 30.12.2023 kl. 22.00 UTC. Første utstedelse
i prøveåret 01.01.2024 kl. 23.05 UTC. De to startene har samme trenbare
vekter og RNG, egne tidligere grunnrater og normalisering. Ingen utelatte
årssluttrader ved denne grensen.

| TRAIN | Rader | Grupper | Første treff | Motsatt treff | Sluttkurs |
|---|---:|---:|---:|---:|---:|
| 2021–2023 | 212 420 | 831 | 1,794422 | 2,879788 | 0,594909 |
| 2015–2023 | 637 523 | 2 494 | 1,811375 | 2,907167 | 0,593131 |

Starttap per utstedelse på ulike populasjoner. Alle tre tap kontrollert
separat fra antall hendelser. Største avvik i summer under 10⁻⁹.
72 positive gradientnormer i utgangslaget på første og siste gruppe
per år. Identisk støtte i alle 831 felles grupper. Årsrester 199, 225 og
28 rader. Den siste har 44, 273 og 378 gyldige bidrag til de tre tapene.
Ingen vektendring, prøveårsprognose, DEV eller TEST.

203 tester bestått etter rettelse av årsnøkkel i syntetisk kontroll.
Kilde `38faf7902`, terminal `8aca47be8fc1`, resultat `aad6a869fa23`,
arkiv 379 og 10. Se `paired_path_goal.evidence.post_hit_f24_initial`.

### Mindre OPP-skjevhet i 2023 skjuler store avvik mellom markedsforhold

[PAIRED23](gx1/audit/native_m5_post_hit_paired23_v1.py) er avsluttet og
forbrukt. 554 modellkall, ingen oppdatering. Prognoser før åpning av
2023-fasit. Ingen manglende rader mellom tidligere vindu og prøveåret.
Av 70 684 TRAIN-rader var 600 utenfor planlagt klokke. Blant 70 084
planlagte var 2 484 ukjente og 75 like ved +5 og +60. Feltet `missing`
omfatter også de 600 utenfor planen, totalt 3 084. Like rader for alle
tre med 33 526 opp og 33 999 ned, faktisk OPP 49,65 %.

| Trening før 2023 | Balansert treff | Treff OPP / NED | AUC | Brier | Loggtap | OPP-avvik i prosentpoeng |
|---|---:|---:|---:|---:|---:|---:|
| 2015–2022, steg 2 217 | 51,31 % | 49,54 / 53,09 % | 0,51450 | 0,249882 | 0,692912 | −1,43 |
| 2021–2022, steg 554 | 50,57 % | 68,20 / 32,94 % | 0,51141 | 0,250234 | 0,693616 | +17,97 |
| PCONTRAST fra 2021–2022 | 51,27 % | 42,53 / 60,01 % | 0,51776 | 0,249757 | 0,692661 | −8,40 |

Begge retningstap falt i ni måneder mot kort modell, seks mot eget
grunnnivå og fire mot PCONTRAST. For lang modell ga 10 000 parvise
trekk av fireukersblokker 95 % intervall 50,47–52,07 % for balansert
treff. Forskjell i Brier mot kort modell −0,000352 [−0,000720, −0,000088].
Mot eget grunnnivå og PCONTRAST omfatter intervallene null. Gjennomsnittlig
absolutt månedsavvik 11,27 mot 17,84 og 9,10 prosentpoeng. Avviket for
lang modell var −19,48 i januar og +19,74 i september. Historikklengde
endrer også grunnrater, normalisering og antall steg.

**Bevaring.** Tap for første treff falt 0,001898. Brier for NED fulgt av
OPP falt 0,000193. OPP fulgt av NED brøt punktkravet med +0,000042
[−0,000037, +0,000157]. Usikker endring. 40 av 49 undergrupper hadde
støtte for sammenligning av nettverkene. Størst Brier-økning i DDDUD
med +0,001421. Ujusterte intervaller. Samlet prøve og Holm-korreksjon
gjenstår. Retningstapene sviktet i 2022. Ingen oppskalering.

| Fryst PCONTRAST-grense | Dekning | Ulike par | OPP / NED valgt av lang modell | Balansert treff |
|---|---:|---:|---:|---:|
| 1 % | 1,25 % | 841 | 27 / 814 | 52,43 % |
| 5 % | 5,31 % | 3 554 | 437 / 3 117 | 52,01 % |
| 10 % | 9,72 % | 6 467 | 1 137 / 5 330 | 52,49 % |
| 20 % | 19,11 % | 12 774 | 2 982 / 9 792 | 52,63 % |

For få OPP-valg i første gruppe. Ingen av de tre andre har et
Brier-intervall helt under null mot kort modell. Høy volatilitet ga
−25,57 og New York −22,23 prosentpoeng i OPP-avvik for lang modell.

**Motgående valg i flere tidsrammer.** Etterkontroll av lagrede
gruppetall fra PAIRED22, PAIRED23 og TEN_BLOCKS. Alle 33 kombinasjoner
av DI-fortegn inkludert nullgruppen summerer til opprinnelige tellinger.
D og U betyr negativt og positivt DI-spenn på siste lukkede M5, M15,
H1, H4 og D1. I 2023 valgte lang modell OPP i 85,54 % ved DDDDD og
11,40 % ved UUUUU. Faktisk OPP var 50,18 % og 50,37 %. Samme mønster i
2022 og gjenbrukt DEV 2025 med respektive modeller.

I gjenbrukt DEV andre kvartal 2026 valgte tiårsmodellen ved steg 2 772
OPP 12 230 ganger mot 7 886 faktiske av 16 550. DDDDD alene ga 4 355
mot 2 216 av 4 436, med snittprognose 52,56 %. Det utgjør 2 139 av
4 344 ekstra OPP-valg. Bare 81 NED-valg, ingen UUUUU-par. For DDDDD
valgte steg 1 109 OPP 3 662 ganger og PCONTRAST 3 626. Beskrivende
avstemming uten nye DEV-prognoser, årsak eller valg av filter.
Siste DEV-utstedelse 29.06.2026 kl. 23.55 UTC. Siste modne døgnutfall
30.06 kl. 23.55 UTC, om lag 174 døgn gammelt 22.12.2026.

207 tester. Den delte leseren godkjente også den fryste 2022-rapporten.
Kilde `128bb1072`, terminal `be3d368d85ab`, resultat `c9a61c3347fa`,
arkiv 392 og 11. Ingen TEST, urørt bekreftelse eller økonomisk måling.
Se `paired_path_goal.evidence.post_hit_paired23`.

### Én gjennomgang av 2015–2022 er fullført og fryst

[H23S](gx1/audit/native_m5_post_hit_ten_training_v1.py) er avsluttet
og forbrukt. Full modell, AdamW og RNG fra steg 555 ble verifisert
ved innlesing. Banen har 141 980 beholdte og 424 859 nye rader, én
gang hver. Siste gruppe ved steg 2 217 hadde 225 rader. Åtte fryste
årspunkter, slutt `8976ccaa0009`. De første to ligger i stoppbeviset.
Ingen komplette stegmålinger for 2015 og 2016 etter avbruddet.

Alle 1 662 steg etter gjenopptak hadde samme støtte som INITIAL og
kontakt med alle åtte lokale familier og åtte MTF-familier. Klipp ved
1 på 1 658 steg. Median norm før klipp 1,866. De siste 554 gruppene
stemte med F23R i både tidsrekkefølge, størrelse og støtte. Løpende
tap per rad i 2021 og 2022 med kort og lang historikk var henholdsvis
1,73331 og 1,70787 for første treff, 2,86011 og 2,85061 for motsatt
treff og 0,59739 og 0,59857 for sluttkurs. Svak økning i siste tap.
Begge modeller var under oppdatering. Ingen konklusjon om 2023.

305 tester og en separat simulering av alle 1 662 steg uten GPU.
Kilde `1312a3b86`, terminal `9525be5ebcdb`, resultat `708577105640`,
arkiv 399 og 16. Ingen DEV eller TEST. Se
`paired_path_goal.evidence.post_hit_h23s`.

### Vakten stanset 2015-starten før 2023 etter to verifiserte år

[H23R](gx1/audit/native_m5_post_hit_ten_training_v1.py) er stanset og
forbrukt. Windows svarte ikke innen to sekunder. Vakten stanset med
kode 75 etter 2 396 målinger. Maks kjerne 60 °C, minne 68 °C og effekt
169,03 W. To nye signerte målinger etterpå tok 566 ms hver. Årsaken til
tidsavbruddet er ukjent. Ingen omstart eller endring av vaktene.

Ingen RESULT eller TERMINAL fra treneren. Ekstern `GUARD_STOP.json`
`488c5279e2e5`, arkiv `6f95631ab380` med 14 medlemmer. Kilde `a852c9f7f`.
Siste loggførte steg 600, ukjent sluttsteg. Bare hele 2015 og 2016
beholdes. Begge kontrollpunktene stemmer med logg, treningsplan,
modell, AdamW og RNG. Sist steg 555, 141 980 rader, `1e13a10ce666`.
Ingen vurdering av 2023, DEV eller TEST. Statusleseren gjenkjenner
nå den eksakte stoppkvitteringen. 134 tester bestått.
Se `paired_path_goal.evidence.post_hit_h23r`.

### Gjenopptak av 2015-starten før 2023 er verifisert

[H23C](gx1/audit/native_m5_post_hit_prefix_training_v1.py) er avsluttet
og forbrukt. Ny prosess fra lokalt steg to. De siste 36 radene i
2019 og de første 256 i 2020 ga identiske målinger og sluttilstand
ved steg fire. Henvisningen til F23C i tidligere fritekst er rettet
til H23C. Kjøringen var bundet til H23W. Ingen prognoser på 2023,
DEV eller TEST. 294 tester gjenbrukt med identiske kilder. Terminal
`1493cf968855`, slutt `e2224d9866dd`, arkiv 390 og 10.
Se `paired_path_goal.evidence.post_hit_h23c`.

### Starten fra 2015 er kontrollert over den korteste årsresten

[H23W](gx1/audit/native_m5_post_hit_prefix_training_v1.py) er avsluttet
og forbrukt. Fra `2023_history` fire lokale steg, 804 TRAIN-rader
i 2019 og 2020. Kontrollpunkt etter to grupper på 256. Resterende
36 og 256 rader har identisk støtte med INITIAL. Ingen prognoser på
2023, DEV eller TEST. 294 tester. Kilde `08d6e3a02`, terminal
`667209326356`, slutt `e2224d9866dd`, arkiv 388 og 11.
Se `paired_path_goal.evidence.post_hit_h23w`.

### PCONTRAST demper samlet skjevhet, men sterkeste gruppe skifter side

[F23PC](gx1/audit/native_m5_post_hit_f22_contrast_v1.py) er avsluttet
og forbrukt. Fire faste Newton-steg på 135 406 ulike kjente utfall fra
2021 og 2022. Nettverket, første treff, vendinger og sannsynlighet
for lik kurs uendret. Grensene ble fryst på alle 140 548 planlagte
prognoser. Alle resultater her er på treningsgrunnlaget.

| Mål | Steg 554 | Begge helninger lik én | PCONTRAST |
|---|---:|---:|---:|
| OPP-avvik, prosentpoeng | +17,91 | −4,21 | −7,75 |
| Snitt absolutt månedsavvik, prosentpoeng | 18,41 | 5,64 | 8,01 |
| Balansert treff | 50,45 % | 50,80 % | 50,81 % |
| AUC | 0,50948 | 0,51147 | 0,51146 |
| Brier | 0,250280 | 0,249951 | 0,249883 |
| Loggtap | 0,693709 | 0,693049 | 0,692913 |

PCONTRAST valgte OPP 56 782 ganger mot 67 273 faktiske. Treff ved
OPP 42,75 % og ved NED 58,87 %. Endring i absolutt skjevhet fra
råmodellen ble gunstig, men korreksjonen passerte null.

| Målgruppe | OPP-valg | NED-valg | Kjente ulike par | Balansert treff |
|---|---:|---:|---:|---:|
| 1 % | 23 | 1 383 | 1 330 | 49,64 % |
| 5 % | 538 | 6 490 | 6 701 | 50,94 % |
| 10 % | 1 700 | 12 355 | 13 349 | 51,46 % |
| 20 % | 5 351 | 22 759 | 26 663 | 51,89 % |

Før 2022 ga første gruppe 692 OPP og 9 NED på 701 planlagte.
Før 2023 er bare 23 av 1 406 OPP. Blant de 1 330 ulike parene
ga PCONTRAST 724 riktige, mens 731 gikk ned. Mangler støtte for
OPP-valg. Dette er to ulike tilpasninger og populasjoner.
Ingen konklusjon om generalisering eller endring av terskler.

273 tester. Kilde `e231d2397`, terminal `ab0f0098d764`, resultat
`7dad3c21c355`, modell `3d79c8647a73`, arkiv 382 og 11.
Ingen prognoser på 2023, DEV eller TEST. Se
`paired_path_goal.evidence.post_hit_f23pc`.

### Steg 554 overvurderer OPP i 22 av 24 treningsmåneder

[F23_SCORE](gx1/audit/native_m5_post_hit_fold_score_v1.py) er avsluttet
og forbrukt. Fryst sluttvekt fra F23R, kontrollert etter 554 modellkall.
Sammenhengende sjudagersvindu gjennom nyttår. Av 141 736 TRAIN-rader
var 140 548 planlagte. 5 044 av disse manglet fasit, 98 var like og
135 406 hadde ulik sluttkurs ved +5 og +60. Samme rader og tidsstempel
for sammenligning mot egen grunnrate.

| TRAIN | Balansert treff | AUC | Brier | Loggtap | OPP-avvik i prosentpoeng |
|---|---:|---:|---:|---:|---:|
| 2021 | 50,76 % | 0,51169 | 0,250054 | 0,693256 | +16,61 |
| 2022 | 50,16 % | 0,50780 | 0,250506 | 0,694162 | +19,21 |
| Samlet | 50,45 % | 0,50948 | 0,250280 | 0,693709 | +17,91 |
| Grunnrate | 50,00 % | 0,50000 | 0,249990 | 0,693127 | |

Modellen valgte OPP 91 522 ganger. 67 273 utfall var OPP.
Snittprognosen var 51,25 % mot faktisk 49,68 %, et avvik på +1,57
prosentpoeng. Terskelen ga ytterligere +16,34. Treff ved OPP 68,05 %,
ved NED 32,86 %. Snitt absolutt månedsavvik 18,41 prosentpoeng.
AUC over 0,5 i 19 måneder, lavere Brier enn grunnraten i 10.

Mot samme INITIAL falt tap for første treff 3,88 % og vending 0,64 %.
Sluttkurstapet økte 0,76 %. Gjennomsnittlig økning per utstedelse var
0,000288 over første 12 tidspunkter og 0,004682 over de øvrige 276.
Ved +60 var økningen 0,000552 i tapet som inkluderer lik kurs.

195 tester. Kilde `06c241503`, terminal `416476343520`, resultat
`9cd478dc2952`, arkiv 375 og 11. Ingen koeffisienttilpasning, måling
på 2023, DEV eller TEST. Se `paired_path_goal.evidence.post_hit_f23_score`.

### Referansemodellen for 2023 er ferdig trent på 2021 og 2022

[F23R](gx1/audit/native_m5_post_hit_prefix_training_v1.py) er avsluttet
og forbrukt. Ubrukte vekter og tom AdamW fra `2023_recent`.
Alle 141 736 modne TRAIN-rader én gang, med 554 steg og samme støtte
som ved INITIAL. Begge årsavslutninger lagret og kontrollert.
Åtte lokale familier med gradientkontakt fra steg 3 og åtte på tvers
av tidsrammer fra steg 2. Klipping ved norm 1 i 542 av 554 steg.
Median før klipp 2,453.

| Tap per utstedelse | INITIAL | Under trening | Endring |
|---|---:|---:|---:|
| Første treff | 1,796659 | 1,733314 | −3,53 % |
| Ordnet motsatt treff | 2,876006 | 2,860114 | −0,55 % |
| Sluttkurs, alle 288 tidspunkter | 0,594536 | 0,597387 | +0,48 % |

Løpende tap før hver oppdatering sier ikke om den fryste modellen
gir bedre retningsprognoser. Ingen data fra 2023 brukt til læring.
Ingen DEV eller TEST. Samme 357 kildefiler og 274 tester som F23W.
Terminal `e5d2f9397c4c`, resultat `254af0fc0bd0`, slutt `0b820e2744d7`,
3 598 sekunder, arkiv 387 og 12. Se `paired_path_goal.evidence.post_hit_f23r`.

### Gjenopptak over årsskiftet 2021–2022 er verifisert

[F23C](gx1/audit/native_m5_post_hit_ten_training_v1.py) er avsluttet
og forbrukt. Ny prosess fra lokalt steg to. Begge stegene på 455 rader
ga identiske tapsmålinger, støtte og gradientkontroller. Samme
sluttilstand for vekter, AdamW og tilfeldighet som i F23W.
WmiApSrv stanset først admisjon. Fersk kontroll bestod etter at
prosessen var borte. Ingen omstart. Terminal `329b7ed5158a`,
slutt `c74f57bbe5b8`, arkiv 386 og 10. Uendret kildegrunnlag.
Se `paired_path_goal.evidence.post_hit_f23c`.

### Årsresten på 199 rader er med i kontrollen før 2023

[F23W](gx1/audit/native_m5_post_hit_prefix_training_v1.py) er avsluttet
og forbrukt. Kontroll fra `2023_recent` i fire lokale steg, 967 rader.
Etter to grupper på 256 ble vekter, AdamW og tilfeldig tilstand lagret
og lest tilbake. Siste 199 i 2021 og første 256 i 2022 ga en fryst
referanse for gjenopptak. Samme støtte som ved INITIAL. Ingen
utvelgelse, prognoser på 2023, DEV eller TEST. 274 tester.
Kilde `f13dec90d`, terminal `93149afece8e`, slutt `c74f57bbe5b8`,
arkiv 383 og 11. Se `paired_path_goal.evidence.post_hit_f23w`.

### Begge startene før 2023 er kontrollert uten vektoppdateringer

[F23_INITIAL](gx1/audit/native_m5_post_hit_fold_initial_v1.py) er
avsluttet og forbrukt. Siste utfall modent 31.12.2022 kl. 22.00 UTC
i begge løp. Alle 70 855 rader i 2021 og alle 70 881 i 2022 kvalifiserte.
De 265 radene som ble utelatt før 2022 skal nå være med. Samme trenbare
vekter og tilfeldig start, egne grunnrater og egen normalisering.

| TRAIN | Rader | Grupper | Første treff | Motsatt treff | Sluttkurs |
|---|---:|---:|---:|---:|---:|
| 2021–2022 | 141 736 | 554 | 1,796659 | 2,876006 | 0,594536 |
| 2015–2022 | 566 839 | 2 217 | 1,814032 | 2,909608 | 0,592825 |

Tap per utstedelse ved start på hver sin populasjon. Identisk støtte
i alle felles grupper. Årsrester 199 og 225. Største avvik i årstap
mot separat beregning var 1,75 × 10⁻¹⁰. Alle 60 gradientnormer i
utgangslaget på første og siste gruppe per år var positive. Vekter
og tilfeldig tilstand uendret. Ingen prognoser for 2023, DEV eller TEST.

176 tester etter rettelse av syntetiske årstall. Kilde `327b6b1a9`,
terminal `c0fc78bc51cb`, resultat `a94719ae82f9`, arkiv 373 og 10.
Se `paired_path_goal.evidence.post_hit_f23_initial`.

### Sju år ga bedre første treff, men svakere sannsynligheter for retning i 2022

[PAIRED22](gx1/audit/native_m5_post_hit_paired22_v1.py) er avsluttet
og forbrukt. Begge sluttmodellene og PCONTRAST ble gjenopprettet
med grensene fra før 2022. De 265 utelatte radene ved årsskiftet ga
kun tidligere prognoser til sjudagersvinduet. Alle prognosene ble
beregnet før fasit for 2022 ble åpnet. Av 70 881 rader var 70 281
planlagt. Ved +5 og +60 var 2 517 utfall ukjente og 51 like blant de
planlagte. De samme 33 282 OPP og 34 431 NED inngikk for alle tre.

| TRAIN fram til 2022 | Balansert treff | AUC | Brier | Loggtap | OPP-avvik i prosentpoeng |
|---|---:|---:|---:|---:|---:|
| 2015–2021, steg 1 939 | 50,41 % | 0,50668 | 0,2504005 | 0,6939511 | +4,68 |
| 2021, steg 276 | 50,37 % | 0,50376 | 0,2500472 | 0,6932418 | −13,63 |
| PCONTRAST fra 2021 | 51,14 % | 0,51182 | 0,2500889 | 0,6933268 | +1,53 |

**Retning.** Start i 2015 tapte på Brier og loggtap mot både kontroll
og eget grunnnivå. Bedre enn kontroll i bare fire av tolv måneder på
begge. Med 10 000 parvise trekk av fireukersblokker ble differansen
i Brier +0,000353 med 95 % intervall [−0,000074, +0,000799].
Balansert treff lå i intervallet 49,67–51,36 %. Begge punktkravene til tap ble brutt.
Intervallene gir ikke sikkert belegg for en forverring.

**Skjevhet.** Faktisk OPP var 49,15 %, snittprognose 50,67 % og
andel OPP-valg 53,83 % ved start i 2015. Grunnnivå, endring i
snittprognose og terskel bidro med henholdsvis +1,19, +0,32 og
+3,16 prosentpoeng før avrunding av summen. Månedsavvik fra −20,63 i
februar til +29,79 i juli. Absolutt månedsavvik i snitt 15,83 mot
16,25 prosentpoeng. Treff OPP 54,24 %, NED 46,57 %.

**Første treff og vending.** Forskjell i tap for første treff
−0,003560, Brier OPP til NED −0,000135 og NED til OPP −0,000065.
De to første hadde ujusterte intervaller under null. Det siste
intervallet krysset null.

**Styrke.** PCONTRAST-grensene for 1, 5, 10 og 20 % dekket 1,23,
5,51, 11,19 og 22,50 % av planlagte prognoser. Balansert treff
med 2015-start var 47,06, 49,70, 50,40 og 50,35 %. I første gruppe
valgte modellen OPP 732 ganger og NED 110 ganger. Av 49 undergrupper
hadde 40 grunnlag for Brier-intervall. Størst økning ved DDUDD på
M5/M15/H1/H4/D1, +0,002281 med intervall [−0,001859, +0,007391].

Første av tre historiske TRAIN-kontroller. Gjenbrukt historikk.
Startår, antall oppdateringer, grunnrater og normalisering varierer
sammen. Ujusterte intervaller. Samlet analyse og Holm-korreksjon
gjenstår. Tiårsmodellens avslag på DEV står fast. 174 tester.
Kilde `00df6b93d`, terminal `4715febb6d3c`, resultat `e6763d0c3e1c`,
arkiv 382 og 11. 556 modellkall, uendrede vekter. Ingen DEV eller TEST.
Se `paired_path_goal.evidence.post_hit_paired22`.

### Begge startene er trent og fryst før 2022

[H22R](gx1/audit/native_m5_post_hit_ten_training_v1.py) er avsluttet
og forbrukt. Start fra `2022_history` med ubrukte vekter og tom AdamW.
Én gjennomgang av alle 495 693 modne TRAIN-rader fra 2015 til 2021.
Alle 1 939 grupper i rekkefølge, samme støtte som startmålingen og
sju årsavslutninger lagret, lest tilbake og kontrollert. Bare siste
modell skal brukes i sammenligningen. Det ble ikke gjort prognoser
på etterfølgende år, DEV eller TEST.

| Tap per utstedelse | INITIAL | Under trening | Endring |
|---|---:|---:|---:|
| Første treff | 1,821428 | 1,758449 | −3,46 % |
| Ordnet motsatt treff | 2,913054 | 2,897522 | −0,53 % |
| Sluttkurs over 288 tidspunkter | 0,592658 | 0,595266 | +0,44 % |

Tall underveis er målt før hver oppdatering. De sier ikke hvordan
sluttmodellen virker i neste år. Klipping ved norm 1 i 1 935 av 1 939
steg. Median før klipping 1,988. Alle åtte lokale familier hadde
kontakt fra steg 3, alle åtte på tvers av tidsrammer fra steg 2.

Samme 352 kildefiler og 250 tester som H22W. Først blokkert av
WmiApSrv og senere MoUsoCoreWorker. Ny hel kontroll etter at disse
forsvant bestod på oppstart 113 med tre inaktive køoppgaver.
Ingen omstart. Terminal `d13e6e8bc4ec`, resultat `75cd7ad824ce`,
slutt `337f72f9d70d`, 12 351 sekunder, arkiv 383 og 17.
Se `paired_path_goal.evidence.post_hit_h22r`.

### Gjenoppretting over nyttår ga identiske oppdateringer

[H22C](gx1/audit/native_m5_post_hit_prefix_training_v1.py) er avsluttet
og forbrukt. Ny prosess gjenskapte begge oppdateringene fra lokalt steg 2.
De siste 36 radene i 2019 og de første 256 i 2020 ga identiske
oppdateringer og sluttkontrollsum `4625ba189736` for modell, AdamW og
tilfeldig tilstand. Terminal `905dd8e91893`, resultat `8f4e70642c81`,
arkiv 382 og 10. Samme 352 kildefiler som ved H22W. Begge kontrollene på
oppstart 113 bekreftet tre inaktive køoppgaver. Ingen senere prognoser.

### Prøveoppdateringer over den korteste årsresten

[H22W](gx1/audit/native_m5_post_hit_prefix_training_v1.py) er avsluttet
og forbrukt. Start fra `2022_history`, kun teknisk kontroll på posisjon
1 383–1 386. Brukte 256, 256, 36 og 256 rader fra overgangen 2019–2020.
Lagring etter lokalt steg 2. I den korte gruppen var støtten 63, 417 og
630, identisk med INITIAL. Alle åtte familier lokalt og på tvers av
tidsrammer hadde kontakt på steg 3 og 4. Ingen senere prognoser.
Kontrollvektene er utelukket fra hovedtreningen.

250 tester. Kilde `c177eba52`, terminal `375518a599d6`, resultat
`de0c6bd5a5dc`, slutt `4625ba189736`. Arkiv 379 og 11. Begge
vertskontroller bestod på oppstart 113 med tre inaktive køoppgaver.
Se `paired_path_goal.evidence.post_hit_h22w`.

### Starten i 2015 er kontrollert fram til 2022

[H22_INITIAL](gx1/audit/native_m5_post_hit_h22_initial_v1.py) er avsluttet
og forbrukt. Fryst `2022_history` med egne grunnrater og normalisering.
Samme trenbare startvekter og tilfeldige tilstand som `2022_recent`.
495 693 modne TRAIN-rader fra 2015 til 2021. 265 utstedelser utelatt
ved siste årsskifte. Siste gjenværende utfall modnet 31.12.2021 kl.
23.55 UTC. Alle 1 939 grupper stemte med tellingene, også årsrestene
195, 217, 168, 174, 36, 121 og 190.

| Tap | Ledd | Tap per utstedelse |
|---|---:|---:|
| Første treff | 729 459 | 1,821428 |
| Ordnet motsatt treff | 11 470 508 | 2,913054 |
| Sluttkurs | 121 837 874 | 0,592658 |

Alle 42 gradientnormer på de første og siste gruppene per år var positive.
Største absolutte avvik fra separat tapsberegning var 2,04 × 10⁻¹⁰.
Den separate beregningen bruker nå 2022 som grense for begge starter.
Tidligere kontroll av 2021 alene brukte tiårsgrensen i denne delberegningen.
De avkortede tellingene og alle tre forventede tap er verifisert identiske.
Ingen endring i læring, modell eller lagrede resultater.

156 tester. Kilde `9e676c5f6`, terminal `92c257eb4e73`, resultat
`7e26ff347a04`, uendret start `4e0c875df1b6`. Arkiv 368 og 10.
Ingen oppdatering eller senere prognoser. Se
`paired_path_goal.evidence.post_hit_h22_initial`.

### PCONTRAST demper skjevheten samlet, men de sterkeste signalene er nesten bare OPP

[F22PC](gx1/audit/native_m5_post_hit_f22_contrast_v1.py) er avsluttet
og forbrukt. Fire forhåndsbestemte Newton-steg for to koeffisienter,
basert kun på 67 440 kjente ulike utfall fra +5 til +60 i 2021.
Samme terskel 0,5. Ingen oppdatering av sekvensmodellen eller endring
av første treff, ordnet motsatt treff eller sannsynlighet for lik kurs.
Kontroll uten tilpassede koeffisienter bruker begge helninger lik én.
Alle tall i denne delen er på treningsgrunnlaget.

| Mål | Fryst steg 276 | Begge lik én | PCONTRAST |
|---|---:|---:|---:|
| OPP-valg minus 50,16 % faktisk OPP, prosentpoeng | −20,20 | +2,00 | −0,03 |
| Snitt absolutt månedsavvik, prosentpoeng | 20,33 | 5,19 | 4,87 |
| Treff ved OPP | 31,71 % | 53,61 % | 51,71 % |
| Treff ved NED | 71,79 % | 49,28 % | 51,45 % |
| Balansert treff | 51,75 % | 51,45 % | 51,58 % |
| AUC | 0,52144 | 0,51982 | 0,51982 |
| Brier | 0,249742 | 0,249728 | 0,249689 |
| Loggtap | 0,692632 | 0,692603 | 0,692524 |

Det meste av utjevningen kom allerede med helningene lik én.
PCONTRAST ga 34 786 riktige mot 34 855 med rå prognoser.
Største gjenværende månedsavvik var −11,46 prosentpoeng i mai.
Grensene under er låst på avstand fra 0,5 blant alle 70 014
planlagte prognoser. Antall treff sammenlignes på identiske kjente,
ulike utfall. Gruppene overlapper.

| Sterkeste | Avstand i prosentpoeng | OPP / NED-valg | Ulike | Treff | Alltid OPP | Balansert treff |
|---|---:|---:|---:|---:|---:|---:|
| 1 % | 4,62290 | 692 / 9 | 700 | 390 | 397 | 49,16 % |
| 5 % | 3,68283 | 3 099 / 402 | 3 469 | 1 844 | 1 799 | 51,71 % |
| 10 % | 3,08794 | 5 697 / 1 305 | 6 876 | 3 622 | 3 557 | 51,55 % |
| 20 % | 2,39179 | 9 882 / 4 121 | 13 602 | 7 256 | 6 930 | 52,92 % |

Kun ett av ni NED-valg var riktig i øverste prosent. Utilstrekkelig
støtte for NED. Ingen valg av gruppe eller oppskalering. Bruk
eksakte grenser fra resultatet, aldri avrundinger fra tabellen.
239 unike tester etter retting av nedre kalendergrense. Kilde
`cd2a5d85a`, terminal `b43bf8541f92`, resultat `dd5f64e21c9e`,
tilstand `90eaf745cb04`, arkiv 372 og 11. Begge vertskontroller
bestod på oppstart 113, tre køoppgaver uten aktive instanser.
Se `paired_path_goal.evidence.post_hit_f22pc`. Ingen måling i
2022, DEV eller TEST.

### Fryst sluttmodell har lavere tap og for få OPP-valg

[F22_SCORE](gx1/audit/native_m5_post_hit_f22_score_v1.py) er avsluttet
og forbrukt. Ny prosess gjenopprettet steg 276 på de samme 70 590 modne
TRAIN-radene fra 2021. Modell, AdamW og tilfeldige tilstander ga samme
kontrollsum `842689023812` før og etter 276 grupper uten oppdatering.

| Tap per utstedelse | INITIAL | Fryst slutt | Endring |
|---|---:|---:|---:|
| Første treff | 1,831486 | 1,756790 | −4,08 % |
| Ordnet motsatt treff | 2,866454 | 2,845804 | −0,72 % |
| Sluttkurs over 288 tidspunkter | 0,595346 | 0,593785 | −0,26 % |

Sluttkurstapet falt i snitt med 0,000363 for de første 12 tidspunktene
og 0,001613 for de øvrige 276. Dette er treningsresultater. For retning
fra +5 til +60 var 70 014 prognoser planlagt, 67 440 utfall kjent og
ulike. 47 like og 3 103 uten sammenlignbar fasit i hele radsettet.

- 34 855 riktige (51,68 %), balansert 51,75 %, AUC 0,52144.
  Treff ved faktisk OPP 31,71 %, ved NED 71,79 %.
- 50,16 % faktisk OPP, 49,40 % gjennomsnittlig sannsynlighet og
  29,96 % OPP-valg ved 0,5. Nivåavvik −0,77 prosentpoeng og forskjell
  fra snitt til valg −19,43 gir samlet −20,20. Ingen terskellikhet.
  For få OPP-valg i alle 12 måneder. Dette er en oppdeling av avviket.
  Den sier ikke hvilken terskel som vil virke senere.
- Brier 0,249742 mot 0,249997 for grunnraten. Loggtap 0,692632 mot
  0,693142. Bedre Brier i 8 måneder, AUC over 0,5 i 11 måneder.

163 tester. Kilde `711497bf5`, terminal `ef9885563a18`, resultat
`235a15f4edab`, arkiv 362 og 11. Ved arkivering avviste metadatavakten
lesing av binærfilen. Kun bundet F22_TRAIN.npz ble deretter åpnet
skrivebeskyttet for arkivering. Bekreftet medlemskontroll uten ny
modellkjøring. Se `paired_path_goal.evidence.post_hit_f22_score`.
Ingen måling i 2022, DEV eller TEST.

### Kontrollen før 2022 er trent én epoke

[F22R](gx1/audit/native_m5_post_hit_prefix_training_v1.py) er avsluttet
og forbrukt. Kun `2022_recent` med opprinnelige vekter og tom AdamW.
70 590 modne utstedelser fra 2021 én gang i rekkefølge. Alle tre
støttetall stemte i hver av de 276 gruppene, inklusive siste 190
rader. Alle åtte lokale familier hadde kontakt fra steg 3 og alle
åtte på tvers av tidsrammer fra steg 2. Median norm 2,475 før
klipping ved 1. Klipping i 266 grupper. Kontrollsum etter lagring
og gjenoppretting `842689023812`.

| Tap per utstedelse | INITIAL | Under trening | Relativ endring |
|---|---:|---:|---:|
| Første treff | 1,831486 | 1,772113 | −3,24 % |
| Ordnet motsatt treff | 2,866454 | 2,852953 | −0,47 % |
| Sluttkurs, alle 288 tidspunkter | 0,595346 | 0,598230 | +0,48 % |

Tap underveis gjelder vektene rett før hver oppdatering. Fryst
sluttmåling i F22_SCORE ovenfor viste lavere sluttkurstap enn INITIAL.
Ingen prognoser i 2022, DEV eller TEST. Kilde `50e684121`,
terminal `e2e2aa331b1b`, resultat `83441807c2fe`, arkiv 374 og 11,
1 802 sekunder. Begge vertskontroller på oppstart 113 med tre verifisert
inaktive køoppgaver. Se `paired_path_goal.evidence.post_hit_f22r`.

### Ny prosess gjenskapte begge siste oppdateringer

[F22C](gx1/audit/native_m5_post_hit_prefix_training_v1.py) er avsluttet
og forbrukt. Ny prosess gjenopprettet modell, AdamW og tilfeldige tilstander
fra steg 2. De siste 256 og 190 radene ga nøyaktig samme to oppdateringer
og sluttkontrollsum `b0c26757a8c6` som F22W. Terminal `304069a4bcf5`,
arkiv 373 og 10. To vertskontroller stoppet på WmiApSrv før oppstart.
Etter at tjenesten forsvant bestod ny full kontroll på oppstart 113.
Ingen endring av Windows, DEV eller TEST.

### Lagring etter to oppdateringer før den korte årsresten

[F22W](gx1/audit/native_m5_post_hit_prefix_training_v1.py) er avsluttet
og forbrukt. Mekanikk på de siste fire gruppene i det avkortede 2021-
grunnlaget. Fra startvektene ble 958 rader brukt med lokal AdamW-teller
1–4. Lagret etter steg 2. Alle 16 indikatorgruppene hadde kontakt ved
steg 3 og 4. Siste gruppe hadde 190 rader og samme støtte som INITIAL.
Kilde `5838875be`, terminal `5bcaf8960ada`, slutt `b0c26757a8c6`,
arkiv 370 og 11. 235 tester. Første vertskontroll stanset på
`sppsvc.exe` før plan. Begge deretter bestått på oppstart 113 med tre
verifisert inaktive køoppgaver. Ingen ny omstart, DEV eller TEST.

### Første årsstart er kontrollert på alle 70 590 rader

[PREFIX_INITIAL](gx1/audit/native_m5_post_hit_prefix_initial_v1.py)
er avsluttet og forbrukt. Starten `2022_recent` har egen normalisering
og grunnrater fra modne utfall i 2021. 276 GPU-grupper, siste 190 rader.
Uendrede vekter og tilfeldige tilstander. Alle tre tap har støtte i hver
gruppe. Alle seks målte gradientnormer i utgangslaget var positive ved
første og siste gruppe.

| Tap | Ledd | Sum per utstedelse |
|---|---:|---:|
| Første treff | 104 087 | 1,831486 |
| Ordnet motsatt treff | 1 599 257 | 2,866454 |
| Sluttkurs | 17 404 213 | 0,595346 |

Avvik mellom summer fra nettverket og tellingene var høyst 3 × 10⁻¹¹.
Fra +5 til +60 forekom 33 830 OPP, 33 610 NED og 47 like.
Ingen måling av prognosefordel. 139 tester. Kilde `6f74f25f8`,
terminal `c240c169f430`, resultat `5e002a358841`, arkiv 358 og 10.
Se `paired_path_goal.evidence.post_hit_prefix_initial`. Ingen
vektoppdateringer, senere årsprognoser, DEV eller TEST.

### Felles markedsgrenser før hvert av tre prøveår

[PREFIX](gx1/audit/native_m5_post_hit_prefix_v1.py) er avsluttet og
forbrukt. For hver sammenligning brukes felles terskler fra den tidligere
delen av TRAIN med start i 2021. Disse grensene er låst før neste år
tas inn. Begge startår må måles på nøyaktig samme utstedelser. Første
rad i tabellen bruker 70 590 rader, hvorav 70 014 har planlagt åpent
ved både +5 og +60 minutter. Ingen sortering etter framtidig utfall.

| Prøveår | Tidligere planlagte | H1 ADX, grenser | H1 ATR i bp, grenser | Planlagte i prøveår | Ulike kjente | Høy volatilitet |
|---|---:|---:|---:|---:|---:|---:|
| 2022 | 70 014 | 20,31 og 29,17 | 20,94 og 25,63 | 70 281 | 67 713 | 34 032 |
| 2023 | 140 548 | 20,73 og 29,48 | 21,77 og 27,03 | 70 084 | 67 525 | 12 361 |
| 2024 | 210 632 | 20,55 og 29,59 | 20,71 og 25,93 | 70 343 | 67 788 | 25 866 |

Eksakte grenser i `paired_path_goal.evidence.post_hit_prefix.locks`.
Ved separat etterkontroll med alle fire årene ble de gamle grensene
gjenskapt nøyaktig. De ga 25 349 i høy volatilitet i 2024. Bruk de
tidligere, delingsvise grensene ved tidsvalidering. Alle kjente OPP,
NED, like og ukjente er avstemt mot LABELS og de tre oppdelingene
av markedet. Økter kan overlappe. 96 oppslag ved månedsgrensene stemte
på alle fem tidsrammene. Ingen modellprognoser eller konklusjon om edge.

Alle seks rekkefølger stemte med STARTS og RESTORE. For det korte
2021-utvalget er siste gruppe på 190 rader kontrollert med samme
avkorting av tidsmasker og fasit. Støtte for første treff, ordnet
motsatt treff og sluttkurs er 265, 4 446 og 52 098 ledd. Flere ledd
kan høre til samme rad. 151 tester. Kilde `945b808a3`, terminal
`772de3c7468a`, resultat `668cf2774697`, arkiv 357 og 5.
Ingen modellkall, oppdatering, DEV eller TEST.

### AdamW og de faktiske vektendringene gjennom ti år

[TEN_MOMENTS](gx1/audit/native_m5_post_hit_ten_moments_v1.py) er avsluttet
og forbrukt. Start og ti årsavslutninger fra den ene TRAIN-epoken.
Kontrollsummene stemte for alle årene på begge sider av avbruddet.
De årlige endringene summerte til sluttverdien ved steg 2 772.

**Effekt på retning fra +5 til +60.** Med skjult bidrag satt til null
gir grunnraten 50,3516 % OPP blant ulike utfall. Med innlært konstantledd
blir det 50,3672 %. Endringen i logodds var +0,000625. For en vilkårlig
fast skjult representasjon kan dette leddet alene flytte sannsynligheten
med høyst 0,01563 prosentpoeng, siden den deriverte av sigmoid er høyst
1/4. Grensen gjelder sannsynlighet. Selv små endringer kan snu mange
valg ved 50 %. Den sier heller ingenting om bidraget fra de 128 vektene
ganger de faktiske skjulte verdiene.

**Tidshorisonter.** Hver faktor er gjennomsnittet for de 276 horisontene
etter første time delt på gjennomsnittet for de første 12. Lik vekt per
år og per koordinat. Første rad bygger på summen av OPP og NED sine
eksponentielt vektede middelkvadrater etter klipping, utledet fra to
påfølgende AdamW-tilstander. De øvrige radene gjelder kvadrert forskjell
mellom OPP og NED.

| Størrelse | Konstantledd | Vekter |
|---|---:|---:|
| Marginale gradienter | 18,07 | 11,56 |
| Første moment ved årsslutt | 10,79 | 8,43 |
| Beregnet adaptivt steg ved årsslutt | 0,65 | 0,73 |
| Målt nettoendring gjennom året | 6,17 | 1,08 |
| Målt endring fra start til hvert årsskifte | 9,73 | 0,88 |

Kvadrerte endringer måler størrelse og kan skjule motgående steg.
Ti siste steg er ikke et gjennomsnitt av alle 2 772. Kryssmomentet
mellom sidene er ukjent. Målingen begrunner ingen automatisk omvekting
av tidshorisontene og isolerer ingen årsak til OPP-skjevhet på DEV.

128 tester. Kilde `931a6ae99`, terminal `41bb38053a18`, resultat
`1747f3758795`, arkiv 354 og 5. Første vertskontroll stanset før plan
på aktivitet i Codex-tjenesten. Ny full kontroll bestod på oppstart 113
med tre verifisert inaktive køoppgaver. Ingen modellkall, oppdatering,
DEV eller TEST. Se `paired_path_goal.evidence.post_hit_ten_moments`.

### Overlapp forsterker gradientene for retningsnivået

[TEN_OVERLAP](gx1/audit/native_m5_post_hit_ten_overlap_v1.py) er avsluttet
og forbrukt. Beregnet ved den opprinnelige tiårsmodellens INITIAL med
708 466 TRAIN-rader i 2 772 oppdateringsgrupper, alle faktiske årsrester.
For hvert av 288 tidspunkter målte vi endringen i tap ved lik og motsatt
endring av OPP- og NED-konstanten. Autograd og håndberegning avvek
maksimalt 2,2 × 10⁻¹⁸. Alle ti års tap stemte med tidligere GPU-måling
innen 1,5 × 10⁻¹¹. Ingen endring av rekkefølge eller vekter.

Tabellen viser summen av kvadrerte gradienter per batch etter sentrering
innen året, delt på eksakt forventning ved tilfeldig fordeling av kjente
utfall på de samme plassene. Ingen tilfeldig omfordeling ble kjørt.

| Minutter | Faktor | Andel overlappende par i samme batch |
|---|---:|---:|
| 5 | 0,82 | 0 % |
| 10 | 0,83 | 0 % |
| 60 | 6,63 | 7,85 % |
| 240 | 26,56 | 32,52 % |
| 1 440 | 123,18 | 99,98 % |

Ved +60 var faktoren mellom 5,07 og 7,82 i hvert av de ti årene.
Grunnverdi 1 pluss 6,37 fra overlapp og minus 0,73 fra øvrige par,
avrundet separat. Uten sentrering var gjennomsnittlig kvadrert gradient
per tidshorisont 17,46 ganger større etter første time. Disse tallene
gjelder bare retning i utgangslagets konstant ved start. Ingen årsaksdom
om den ferdigtrente modellen. Kilde `4d28b835e`, terminal `31771338bc3a`,
arkiv 350 og 5. 129 tester. Se `paired_path_goal.evidence.post_hit_ten_overlap`.

### Terskelen forsterker nivåfeilen

[TEN_BLOCKS](gx1/audit/native_m5_post_hit_ten_blocks_v1.py) er avsluttet og
forbrukt. Hele utvalget og 49 grupper per vindu. Begge retninger, faktisk
dekning, alle fem tidsrammer, regimer, volatilitet og økter. Alle 18
månedsresultater gjenskapt fra de to fryste filene. Ingen refit.
Kilde `34a10f8ea`, terminal `e86c9ed833af`, arkiv 346 og 5, 126 tester.
Se `paired_path_goal.evidence.post_hit_ten_blocks`.

**Nivå og valg.** Ved steg 2 772 i Q2 var 47,65 % av ulike par OPP.
TRAIN-grunnnivået var 50,35 %, gjennomsnittlig prognose 51,14 % og
OPP-valgene 73,90 %. Avviket på +26,25 prosentpoeng består av +2,70 fra
grunnnivået, +0,78 fra modellens endring i sannsynlighet og +22,76 fra
overgangen til valg ved 50 %. I juni var bidragene +4,37, +1,05 og
+27,94. Dette er en oppdeling av avviket. Den viser ikke hva som skapte
det. Rangeringen hjalp i Q2, men feil i nivå og spredning ga høyere Brier.

**Usikkerhet.** Felles fireukersblokker innen hvert vindu, 10 000 trekk.
Ujusterte 95 % intervaller for Brier ved 2 772 minus 1 109. Negative
forskjeller er bedre. Støtte krever 100 utfall og 100 valg per side
over minst åtte uker. Udefinerte trekk gir uavklarte intervaller.

| DEV | Brier-differanse | 95 % intervall | 95 % intervall, balansert treff 2 772 |
|---|---:|---:|---:|
| 2025 | −0,000198 | [−0,000340, −0,000069] | 49,76–51,02 % |
| H1 2026 | −0,000068 | [−0,000456, +0,000189] | 49,56–50,95 % |
| Q2 2026 | +0,000311 | [+0,000039, +0,000480] | 49,60–51,77 % |

I Q2 var AUC 0,51791 med intervall [0,50919, 0,52670]. Tap for første
treff gikk ned i alle tre perioder med intervaller helt under null.
Ingen enkeltforverring bestod Holm-korreksjon over 750 sammenligninger.
Det opphever ingen stoppkrav. Juni dekker bare fem kalenderuker.
Regimene med størst støttet økning i Brier var M5–D1-mønstrene DUUDU
i 2025 og DUUUD i H1 og Q2 2026. Hele H1 lå i høy volatilitet etter
de fryste TRAIN-grensene. Ingen påstand om andre regimer i 2026.

**Sterke signaler.** Den fryste PCONTRAST-grensen for 10 % dekket
1 758 av 34 370 planlagte H1-utstedelser, 5,11 %. På alle 1 752 kjente
ulike par valgte samtlige tre OPP. 945 gikk opp og 807 ned. Manglende
NED-valg gjør fordelen uavklart. Ingen endring av grenser på DEV.

### Tiårsmodellen strøk på nyere markedsretning

[TEN_SCORE](gx1/audit/native_m5_post_hit_ten_score_v1.py) er avsluttet og
forbrukt. Låsen fra før treningen i `direction_program.decade.one_epoch_gate`
stopper oppskalering. Én epoke med start i 2015 ved steg 2 772 mot den
fryste 2021-starten ved 1 109. PCONTRAST er egen referanse. Samme 105 315
utstedelser på gjenbrukt DEV. Hverken tilpasning eller nye grenser.
Siste utstedelse 29.06.2026 kl. 23.55 UTC. Seneste modne døgnutfall
30.06 kl. 23.55 UTC, nær 174 døgn gammelt ved kontroll 21.12.

| DEV | Ulike par | Balansert treff 2 772 | AUC | OPP-avvik i prosentpoeng | Brier 2 772 / 1 109 / PCONTRAST |
|---|---:|---:|---:|---:|---:|
| 2025 | 67 523 | 50,38 % | 0,50891 | +11,41 | 0,249667 / 0,249865 / 0,249822 |
| H1 2026 | 33 132 | 50,00 % | 0,50533 | +14,58 | 0,250233 / 0,250301 / 0,249967 |
| Q2 2026 | 16 550 | 50,66 % | 0,51791 | +26,25 | 0,250501 / 0,250191 / 0,250010 |
| Juni 2026 | 5 493 | 51,72 % | 0,52073 | +33,35 | 0,251083 / 0,250616 / 0,250395 |

H1 balansert treff var 0,499965, under 0,5. Samlet og månedlig absolutt
OPP-avvik forverret i alle tre beslutningsvinduene. H1 og Q2 strøk også
på Brier og loggtap mot kravet om å slå både fireårsmodellen og eget
grunnnivå. Juni ga 4 358 OPP-valg mot 2 526 faktiske OPP og 22,24 %
treff på NED. Første treff med konkurrerende utfall ved +60 og Brier
for hver vendingsretning ble litt bedre i alle tre vinduene. Punktestimater.
Tidligere TRAIN-grenser ble gjenskapt før DEV-prognosene ble lest.
133 tester. 413 nye modellkall. Kilde `937b5eb8b`, terminal `44a7f2f8764c`,
arkiv 373 og 12. Se `paired_path_goal.evidence.post_hit_ten_score`.

### Fryste modeller på to datagrunnlag

[TEN_PROVIDER](gx1/audit/native_m5_post_hit_ten_provider_v1.py) er avsluttet
og forbrukt. Gjenoppretting på CPU bevarte sluttvekter, AdamW og lagret
RNG ved steg 2 772 og 1 109. Hver modell beholdt sin egen normalisering.
På de 283 363 felles TRAIN-radene i 2021–2024 stemte klokke og vindusgrenser
på alle fem tidsrammer. Samme 1 109 planlagte oppdateringer med ekte
årsrester og felles læringsinnstillinger. Ingen ny avspilling av trening.

Første, midtre og siste rad per år ga identiske ni inndata fra begge
kilder og, for hver modell, identisk skjult representasjon, alle tre
utganger og utstedte sannsynligheter. Tiårsmodellens sluttkursutgang
gjenskapte TEN_AUDIT. På den nyere kilden ble 70 657 tidsstempler i
2025 og 34 658 i 2026 kontrollert for inndatadekning og siste lukkede
stolpe. Ingen senere prognoser, utfallsfiler eller TEST i denne kontrollen.
191 tester, kilde `a55873f91`, terminal `e604f926db72`, 331 kildefiler
uendret, arkiv 356 og 5. Se `paired_path_goal.evidence.post_hit_ten_provider`.

### Tiårsperioden har ulike handelspauser

[TEN_CLOCK](gx1/audit/native_m5_post_hit_ten_clock_v1.py) er avsluttet og
forbrukt. Kontrollen av starttider gjenskaper årsfordelingen av ukjente
utfall for +5 og +60. Utenom ukestenging faller alle manglende endepunkter
i 23 691 av 25 117 utfall innenfor kl. 17–18 mandag til torsdag i New York.
37 har hull både innenfor og utenfor, 1 389 bare utenfor. I 2024 var
fordelingen 2 388, 0 og 108. Det finnes 436 faktiske M5-stolper i de
25 044 mulige intervallene i pausen over ti år. Behold ukekalenderen.
Ingen imputering eller nye filtre. Blant de 2 134 delvis dekkede siste
D1-stolpene har 279 også hull utenfor pausen. Årsakene er uavklart.
108 tester bestod. 329 kildefiler uendret, arkiv 338 og 7. Terminal
`1587056908d2`, kilde `894031959`. Se `paired_path_goal.evidence.post_hit_ten_clock`.

### Fryst sluttmodell og faktisk TRAIN-dekning

[TEN_AUDIT](gx1/audit/native_m5_post_hit_ten_audit_v1.py) er forbrukt.
En separat CPU-prosess gjenskapte hele sluttilstanden med CUDA-RNG bevart
som bytes. Prognosene på tre faste punkter per år bestod sjekker av
sannsynlighet, retning og utstedelsesklokke. Dette er ingen prestasjonsmåling.
Kilde `47327d076`, terminal `715a38219eb1`, arkiv 342 og 7, 130 tester.
Se `paired_path_goal.evidence.post_hit_ten_audit`.

31 052 av 708 466 utfall mangler. 5 935 overlapper ukestenging. På øvrige
mangler +5 alene 352 ganger, begge endepunkter 1 992 ganger og +60 alene
22 773 ganger. Alle 2 288 tilfeller med bare +60 ukjent i 2024 ligger i
New York-økten. Økter kan overlappe. Blant ulike sist brukte barer mangler
minst ett M5-intervall utenfor ukestenging i 290 av 236 262 M15, 434 av
59 200 H1, 2 295 av 15 437 H4 og 2 134 av 2 582 D1. En daglig pause er
ikke nødvendigvis en kildefeil. Ingen felt eller rader er fjernet.
Ved H=L er 260 av 708 466 kontekstverdier for andel av prisintervallet
lagret som null og korrekt maskert. Finitt er ikke nok til å telle feltet
som observert. D1-feltet `session_change_flag` er konstant null etter
definisjonen. Gradient i et felt beviser ikke variasjon i data.

### Én hel tiårsepoke er fullført og fryst

[TRESUME](gx1/audit/native_m5_post_hit_ten_training_v1.py) er avsluttet
og forbrukt. Fra det siste verifiserte 2023-punktet ved steg 2 494 ble
2024 spilt på nytt i en egen prosess. Den bevarte banen har 708 466 rader
én gang hver. 637 523 med verifisert tilstand og 70 943 i 278 nye steg.
Siste batch var 31. Ingen justering av vekter, frø eller optimizer ved
gjenopptak. Siste tilstand ved 2 772 er `4e92b6b6ce46`. Terminal
`3d6a92e6b429`, kilde `9036344bb`, arkiv 353 og 11. Se
`paired_path_goal.evidence.post_hit_tresume`. Ingen DEV eller TEST.

**Kontroll av læringen.** Alle 278 oppdateringene har samme 2024-rader
og støtte som fireårsmodellen. Gradientklipp ved 1 slo inn på 275 av 278
mot 276. Median norm før klipp gikk fra 2,060 til 1,723. Løpende tap per
utstedelse for første treff, vending og sluttkurs var henholdsvis
1,66309, 2,85677 og 0,58893 mot 1,66907, 2,85875 og 0,58984 på fire år.
Dette er TRAIN under oppdatering, ikke effekt på framtidige prognoser.
Komplette per-steg-målinger før 2024 mangler etter avbruddet.
186 tester bestod. Samme sekvensresultat i syntetisk sammenligning av
én arm og tidligere paret kode. Faktiske AdamW-grupper kontrolleres nå.
Separat vektkrymping med lr 1e−4 og decay 1e−4 rundes bort i FP32.
Bekreftet med nullgradient mot FP64. Ingen automatisk endring i oppskrift.

### Tiårsepoken ble avbrutt etter ni sikre kontrollpunkter

[TEPOCH](gx1/audit/native_m5_post_hit_ten_training_v1.py) er stanset og
forbrukt. En forespørsel til Windows om måledata oversteg to sekunder.
Vaktene avsluttet med kode 75. Det finnes ingen RESULT eller TERMINAL fra
treneren. Se `GUARD_STOP.json` med hash `7b0396291936` og verifisert arkiv
med 21 medlemmer. 10 801 målinger, maks GPU 61 °C, minne 68 °C og 172,2 W.
Siste loggførte steg var 2 750. Eksakt sluttsteg er ukjent. Alle ni lagrede
tilstander er verifisert mot opprinnelig logg, sist steg 2 494 etter 2023.
Det omfatter 637 523 rader. Ingen DEV, TEST eller vurdering av prognosene.

### Identisk AdamW og sluttmodell i ny prosess

[TCOLD](gx1/audit/native_m5_post_hit_ten_training_v1.py) er avsluttet og
forbrukt. Kontrollpunktet etter to TWARM-steg ble åpnet i en ny prosess.
195 rader fra 2015 og 256 fra 2016 ga identiske tap, gradientmålinger,
oppdateringer, modell, optimizer og RNG. Sluttilstanden har kontrollsum
`4820e93dec7f` i begge kjøringer. Kilde `2da9709b4`, terminal
`1743c85f1bda`, arkiv 351 og 10, 325 kildefiler uendret. Ingen DEV,
TEST, omstart eller dokumentert prognosefordel. Bare teknisk kvalifisering.

### Fire kontrollerte steg ved første årsskifte

[TWARM](gx1/audit/native_m5_post_hit_ten_training_v1.py) er avsluttet og
forbrukt. 963 TRAIN-rader, fire lokale AdamW-steg. Halene ble beholdt.
Kontrollpunktet etter steg to ble lest tilbake. Steg to oppdaterte åtte
MTF-familier, steg tre også åtte lokale familier. Begge nye tapsledd
ga direkte gradienter. Ingen ny læringsinnstilling, DEV eller TEST.
Kilde `ba5293d22`, terminal `5e2246bb9923`, arkiv 348 og 11. 182 tester
bestod først. Den siste bestod etter at testen ble rettet til å kreve
samme tidsgrenser for begge epoker. Ingen endring i maskinvaregrenser.
Vert 113 ble gjenbrukt etter at WmiApSrv avsluttet. Begge godkjente
kontroller viste bare tre kjente køoppgaver med null aktive instanser.

### Full INITIAL for alle ti år er godkjent

[TEN_INITIAL](gx1/audit/native_m5_post_hit_ten_initial_v1.py) er avsluttet
og forbrukt. Sekvensmodellen gikk gjennom alle 708 466 TRAIN-rader i 2015–2024
på GPU med fryste vekter. Alle 2 772 batcher hadde støtte for alle tapsledd.
Minste antall observerte ledd per batch var 44 for første treff, 273 for
motsatt treff og 378 for sluttkursretning. Flere observasjoner kan tilhøre
samme utstedelse. Gjennomsnittlige bidrag til tap per utstedelse var
1,805773, 2,904274 og 0,593010. Årssummene stemte med de uavhengige
telleverkene for alle ti år. Første og siste batch i alle år ga gradient
på hvert utgangshode. RNG og vekter var uendret. Ingen DEV eller TEST.

Kilde `50ae72609`, terminal `de961cd1bcc3`, arkiv 337 og 10. 120 tester
bestod først. En syntetisk sannsynlighet var ugyldig, og den avvises
fortsatt. Alle fem berørte tester bestod med korrigert eksempel.
1 456 sekunder på GPU, samme oppstart 113 uten omstart.
Se `paired_path_goal.evidence.post_hit_ten_initial`. Ingen trening eller
dokumentert retningsfordel fra INITIAL.

### Identisk gjenoppretting og bekreftet bruk av kategorier

[RESTORE](gx1/audit/native_m5_post_hit_restore_v1.py) er avsluttet og
forbrukt. Alle åtte starttilstandene ble åpnet i en ny CPU-prosess uten
ny tilpasning. Samme vekter, RNG, skjult representasjon, første prognose,
tre tap og gradientstøtte på de samme tre prøvene per start.
Ingen vektoppdatering, DEV-skåring eller tilgang til TEST.

260 lokale felt og 255 per tidsramme ga kontinuerlig gradient.
De øvrige var nøyaktig `smc_swing_state` og `mtf_smc_swing_state`.
På alle fem tidsrammer, i den lokale sekvensen og for sesjonsfeltet
ga hver observert kode gradient i den tilhørende oppslagstabellen.
Ikke alle mulige koder forekom i utvalget. Dette bekrefter bruk i den
interne representasjonen. Nytte ved prognoser gjenstår å måle.

Alle 708 466 rader inngår én gang i planen for en full epoke.
2 772 batcher med faktiske årsrester mot 1 109 fra 2021. Se
`paired_path_goal.direction_program.decade.first_pass`. Kilde `2dd794b81`,
terminal `514c2f4ce35e`, arkiv 334 og 7. 113 tester. 169 sekunder på CPU.
Samme oppstart 113. Ingen omstart.

### Åtte starttilstander med identiske trenbare vekter

[STARTS](gx1/audit/native_m5_post_hit_starts_v1.py) er avsluttet og
forbrukt. To startår 2015 og 2021, hver med fire eksklusive årsgrenser
2022–2025. Grunnrater og normalisering er beregnet separat på alle modne
utstedelser før hver grense. Det siste paret dekker 708 466 og 283 363
rader. TRAIN 2021–2024 gjenskaper den opprinnelige normaliseringen,
grunnratene og startvektene. Identiteten til den utvidede tidsaksen er ny.
Alle åtte starter har samme trenbare vekter `a767a6bfcd90` og RNG.
Tre TRAIN-rader per start ga gradienter for alle tre tapsledd i utgangene
og alle åtte familier i alle fem tidsrammene i den interne representasjonen.
260 av 261 lokale og 255 av 256 felt per tidsramme ga kontinuerlig gradient.
Hver gruppe har ett kategorisk swing-felt. Faktisk bruk må etterprøves.

Kilde `08d5be95a`, terminal `da56685d4672`, arkiv 333 og 15. 115 tester.
347 sekunder på CPU. 16 kjøringer uten endring av vekter. Ingen omstart.
Se `paired_path_goal.evidence.post_hit_starts`. Ingen DEV eller TEST.

### Fasit og tidsdeling for ti år

[LABELS](gx1/audit/native_m5_post_hit_labels_v1.py) er avsluttet og
forbrukt. De ti TRAIN-filene med første treff, ordnet motsatt treff og
sluttkursretning dekker de samme 708 466 tidspunktene som DECADE.
Samme fasit, maskering og tellinger på alle 283 363 tidligere utstedelser.
7 680 ekstra kontroller mot utstedelseskursen (delay=0). +5-ankeret i
treningen (delay=1) er kontrollert separat mot pris og rekkefølge. Fra +5 til +60
minutter er det 340 903 OPP, 336 142 NED, 369 like og 31 052 ukjente.
Dette er utfall i markedet. Modellprognoser gjenstår.

| Påfølgende år | Fra 2015 | Fra 2021 | Senere TRAIN til validering |
|---|---:|---:|---:|
| 2022 | 495 693 | 70 590 | 70 881 |
| 2023 | 566 839 | 141 736 | 70 684 |
| 2024 | 637 523 | 212 420 | 70 943 |
| Etter hele TRAIN | 708 466 | 283 363 | Ingen |

Hele neste døgn må ligge før hver sluttgrense. Ingen utvelgelse på utfall.
Den siste raden er fullt treningsgrunnlag. 256 per batch med egen rest
for hvert år gir 2 772 oppdateringer per epoke ved full dekning.
Kilde `d82c2a372`, terminal `539bf24c7e34`, arkiv 332 og 17. 118 tester.
897 sekunder på CPU uten omstart. Se `paired_path_goal.evidence.post_hit_labels`.
Ingen ny modell, DEV-skåring eller tilgang til TEST.

### Ti års modellinnganger er verifisert

[DECADE](gx1/audit/native_m5_post_hit_decade_v1.py) er avsluttet og
forbrukt. Vi bruker TRAIN 2015–2024, med 2009–2014 til historikk.
Av 708 731 M5-stolper har 708 466 utstedelser plass til hele det
neste døgnet før 2025. De siste 265 ble tatt ut. Alle utstedelsene
har gyldige vinduer av observerte barer. Dette dokumenterer ikke at
alle intervaller har pris. De seks nye årene gir 425 103 flere.
På 283 363 felles utstedelser i 2021–2024 er alle 27 delte dataserier
byte for byte identiske med aktivt grunnlag. Dette omfatter også de
lukkede vinduene for M5, M15, H1, H4 og D1. Åtte spesialistfamilier og
fire tekniske D1-felt er beholdt. Alle lagrede tabeller ble lest tilbake.

Kilde `93654113b`, terminal `7f0c6247a4c3`, kildearkiv 345 og sluttarkiv 9.
108 tester. CPU-jobben tok 1 254 sekunder på oppstart 113 med tre
verifisert inaktive oppgaver. Se `paired_path_goal.evidence.post_hit_decade`.
Ingen trening, DEV-skåring, ny omstart eller tilgang til TEST.
Kontrollen viser at inngangene er klare. Fasit og læring gjenstår.

### Overtilpasning og skiftende markeder

**Ingen robust retningsfordel er påvist.** De 48 parene i 2024 er brukt
til diagnostikk og lukkes for videre finjustering. Se den varige regelen
i [GX1_RULES.md](GX1_RULES.md) og
`paired_path_goal.direction_program.regime_robustness`. Ingen ny trening
eller måling på DEV. TEST er forseglet.

**Endret fordeling av markedsforhold.** Vi kontrollerte den fryste oppdelingen
fra [POST_HIT_REGIME](gx1/audit/native_m5_post_hit_regime_v1.py) mot
originalresultat og TRAIN-grenser. Alle prognoser inngår før filtrering
på kjent utfall. Balansert treff gjelder kjente ulike sluttkurspar i
nedtrend. Høy volatilitet gjelder alle planlagte utstedelser i perioden.

| Periode | Høy volatilitet | Nedtrend, kjente par | Steg 1 109 | PCONTRAST |
|---|---:|---:|---:|---:|
| TRAIN 2024 | 25 349 av 70 343 | 8 730 | 51,80 % | 52,81 % |
| Gjenbrukt DEV 2025 | 45 113 av 70 069 | 10 530 | 49,98 % | 49,87 % |
| Gjenbrukt DEV H1 2026 | 34 370 av 34 370 | 8 212 | 48,76 % | 49,12 % |

Gruppene ble definert på forhånd med H1 ADX, DI og ATR ved utstedelse.
H1 2026 mangler lav og middels volatilitet etter TRAIN-grensene.
Tallene er beskrivende. De gir ingen sikker konklusjon om årsaken.
Siste DEV-utstedelse var 29. juni 2026 kl. 23.55 UTC, siste modne utfall
30. juni kl. 23.55 UTC. Det er omtrent 174 og 173 dager før kontrollen.

**Opprinnelig kalenderkontroll av hele årsfiler.** Denne tabellen
viser avstand til første utstedelse året etter. I 2021-filen har 265
av 70 855 rader siste døgnutfall på eller etter 1. januar 2022 UTC.
De inngår i hele epoken. Ved validering mot 2022 bruker begge startene
den strengere januargrensen fra LABELS. For 2021 alene gir det 70 590
rader med en margin på 47 t 10 min. De to øvrige radtallene er uendret.

| Tidligere TRAIN | Rader | Neste TRAIN-år | Rader | Margin |
|---|---:|---:|---:|---:|
| 2021 | 70 855 | 2022 | 70 881 | 25 t 05 min |
| 2021–2022 | 141 736 | 2023 | 70 684 | 49 t 05 min |
| 2021–2023 | 212 420 | 2024 | 70 943 | 49 t 05 min |

Statistikken for alle 283 363 rader og grunnratene fra fire års fasit
er gyldige for den opprinnelige epoken. De omfatter også prøveåret
i alle tre delingene. Dette gjelder selv om vektene er tatt fra et
tidlig steg. Kontroll av tidspunkt er bestått. Nye delinger er ikke
klare til trening. Årene er gjenbrukt og gir ingen urørt bekreftelse.

### Fjerning av felles nivåforskyvning forkastes

[SHIFT](gx1/audit/native_m5_post_hit_shift_v1.py) er avsluttet og forbrukt.
4 av 15 krav feilet. Ved lik vekt på alle sluttkurser fjernet vi bare
gradientkomponenten som flytter snittet av +60-logodds i første del.
Utstedelseskalenderen bestemte hvilke rader som inngikk i snittet.
Alle 48 kontroller fra TRANSFER ble gjenskapt på samme tidsstempler.

Den absolutte bevegelsen i gjennomsnittet i senere rader falt 91,58 %
fra 0,08017 til 0,00675 per enhet gradientretning. Det er en lokal
følsomhet. Prognosene er uendret. Effekten på retningstap gikk fra
−0,001882 til −0,000413, fortsatt ugunstig. For NED gikk den fra
+0,002903 til −0,000428. Første treff gikk fra +0,031489 til +0,031402.
Bedring i 8 av 12 måneder mot kravet på 9. Positivt betyr lavere tap.

Kilde `a34c669bd`, terminal `32c311241afc`, arkiv 332 og 10. 118 tester.
96 kjøringer gjennom modellen, 96 kontroller av utgangslaget og 528
gradientberegninger. Ingen endring av modell eller AdamW. Én vertssjekk
stanset før kvalifisering på ukjent PowerShell. Ny full sjekk etter at
prosessen forsvant viste bare tre verifisert inaktive oppgaver på samme
fysiske oppstart 113. Ingen omstart.

### Første time ga ingen stabil overføring

[TRANSFER](gx1/audit/native_m5_post_hit_transfer_v1.py) er avsluttet og
forbrukt. Forkast ekstra vekt på første time. 4 av 15 krav feilet.
Kilde `e4963879b`, terminal `0eccb0dff97b`, arkiv 329 og 10. Vert 113,
tre verifisert inaktive køoppgaver. 111 tester. Samme steg 1 109.

**Metode.** Fire par per måned i TRAIN 2024. Ta 256 rader, hopp over
288 og mål på de neste 256. Minste avstand mellom siste utstedelse i
første del og første utstedelse i andre del var 1 505 minutter.
Alle utfall var modne før neste del. I de 12 288 senere radene var
6 379 OPP og 5 446 NED ved +60 mot +5. Av disse hadde 6 235 ordnet
dobbeltreff. Valg av rader brukte bare utstedelsestid og radnummer.

For hver første del tok vi gradienten for vekter og bias i siste felles
projeksjon. Tabellen viser lokal effekt på senere rader per enhet i
negativ gradientretning. Positive tall betyr lavere tap eller større
skille i logodds. Ingen modellvekter ble endret.

| Mål | Lik vekt | Halv vekt på første time |
|---|---:|---:|
| Retning | −0,001882 | −0,001628 |
| Retning uten eget +60-bidrag i første del | −0,001883 | −0,001644 |
| OPP | −0,004785 | −0,005800 |
| NED | +0,002903 | +0,004171 |
| Skille | −0,000731 | +0,000456 |
| Retning ved ordnet dobbeltreff | −0,000596 | −0,000416 |
| Første treff | +0,031489 | +0,034618 |
| Motsatt treff | +0,001305 | +0,001489 |
| Senere sluttkurser | −0,003445 | −0,001734 |

Retning ble bedre i 24 av 48 par og 9 måneder, men var fortsatt negativ
med og uten eget bidrag. OPP ble svakere. Gjennomsnittlig bedring var
0,000253 med beskrivende 95 % intervall [−0,000487 til +0,000970] fra
sirkulære tremånedersblokker. Etterkontroll av alle 20 736 kombinasjoner
ga samme intervall. I 46 av 48 par endret OPP og NED seg i motsatt
retning. Begge ble bedre i bare ett par. Det siste er utforskende.

96 kjøringer gjennom sekvensmodellen, 96 gjentakelser av utgangslaget
og 576 gradientberegninger. Identiske prognoser og kontrollsum for
modell og AdamW-tilstand. Håndregnet gradient avvek under 4,6 × 10⁻⁹.
Steg 1 109 har sett 2024. Ingen ny pilot, DEV, TEST eller økonomisk måling.

### Første time og retningsgradienten

[LEAD_GRAD 002](gx1/audit/native_m5_post_hit_lead_grad_v1.py) er
avsluttet og forbrukt. 22 av 22 lokale krav bestod. Samme protokoll og
14 innganger som i 001. Deterministisk cuBLAS ble kontrollert før
oppstart. Kilde `3cd13a682`, terminal `8b4d1fb3a0ff`, arkiv 323 og 10.
104 tester. Vert 113 med tre verifisert inaktive køoppgaver.

Vi gjenskapte utgangslaget ved steg 1 109 på alle 283 363 TRAIN-rader.
Lagrede prognoser ble gjenskapt eksakt. Største absolutte avvik mot
håndregnet gradient var under 1,2 × 10⁻¹⁰. Vi kontrollerte alle summer
og cosinusverdier på nytt fra skalarproduktene. Ingen oppdateringer.

Med lik vekt på 288 sluttkurser var gradientnormen for de siste 276
tidspunktene 31 ganger normen for de første 12 i 2024. Vi ga første
time og de neste 23 timene halvparten hver av nominell vekt. Første
og motsatt treff beholdt samme tap. På de 67 788 ulike sluttkursparene
i 2024 økte cosinus mot retningsgradienten for +60 fra 0,09874 til
0,13331. Uten bidraget fra +60 økte den fra 0,09794 til 0,12372.
Begge mål økte i alle 48 måneder fra 2021 til 2024, også for hver
retning, ordnede treff, timeutvalget og Q4 i årsanalysen for 2024.

På alle 70 943 rader i 2024 økte samsvaret med første og motsatt treff
litt. Samsvaret med senere sluttkurser falt fra 0,20916 til 0,12985.
Begge deler gjelder lokale gradienter i skjult representasjon.
Prognosegevinst, effekt av AdamW og økonomisk fordel er uavklart.

### Gradientkontroll 001 stanset før første årsresultat

LEAD_GRAD 001 er avsluttet og forbrukt. Første tilbakeføring på GPU
krevde innstilling av cuBLAS før PyTorch-start for deterministiske
beregninger. Ingen resultatfil eller modellendring. Bevar kravet til
determinisme og rett kun oppstarten i denne ruten. Kilde `ae07c2f04`,
terminal `05e5fd58cc0f`, arkiv 323 og 9. Ingen omstart, DEV eller TEST.

### Spredningen forklarer 71 % av økningen i OPP-valg

[DI_SCALE](gx1/audit/native_m5_post_hit_di_scale_v1.py) er avsluttet
og forbrukt. Forkast gjenopprettet spredning. 24 av 77 krav feilet.

På 67 788 ulike sluttkurspar fra TRAIN 2024 økte DI_BLEND antall
OPP-valg fra 62 045 til 65 929 mot WALK. Vi byttet grunnnivå, spredning
og standardisert avvik i logodds i alle seks rekkefølger. Hver historikk
brukte utstedte prognoser i [t−7 døgn, t) i samme år. Første uke beholdt
hver variant sin egen prognose. Restleddet omfatter også kald start.
Tallene under er gjennomsnittlige bidrag til forskjellen.

| Bytte fra WALK til DI_BLEND | OPP-valg | NED-treff | Riktige | Endring AUC |
|---|---:|---:|---:|---:|
| Grunnnivå | +13,5 | −5,2 | +3,2 | −0,000064 |
| Spredning | +2 747,0 | −1 343,2 | +60,7 | −0,000047 |
| Standardisert avvik | +1 123,5 | −497,7 | +128,2 | +0,004789 |

**Eneste kandidat.** Behold DI_BLEND og bytt bare spredningen tilbake
til WALK. Av 4 331 NED-valg traff 2 180, mot 1 022 av 1 859 i DI_BLEND
og 2 868 av 5 743 i WALK. Kandidaten traff 93,93 % av OPP og 6,73 %
av NED. Avviket i OPP-valg ble +41,37 prosentpoeng mot +39,29 for WALK.

| TRAIN | Riktige mot WALK | Balansert | AUC | Brier | Loggtap | Δ riktige med timesavstand |
|---|---:|---:|---:|---:|---:|---:|
| 2022 | +115 | 50,55 % | 0,50528 | 0,249983 | 0,693114 | +24 |
| 2023 | −11 | 50,67 % | 0,51059 | 0,250238 | 0,693624 | −13 |
| 2024 | +36 | 50,33 % | 0,51450 | 0,249329 | 0,691805 | −5 |

I 2024 fikk kandidaten 35 441 mot alltid OPP 35 412, WALK 35 405,
steg 1 109 med 35 303 og PCONTRAST 34 858. Ukeintervall for forskjell
mot WALK [−0,311 til +0,417] prosentpoeng. Q4 ga 60 flere enn WALK.
Lokal videreføring fikk 33 509 på 67 334 felles par mot 35 199.
Månedsavviket ble verre enn WALK i alle år. Ingen økonomisk måling.

**Kontrollspor.** Tre fryste filer, 203 026 par, 116 tester, 72
uavhengige kontroller ved månedsgrenser. Første etterkontroll antok
likt AUC-bidrag uten kaldstart. Ulike pargrunnlag gjør dette ugyldig.
Verifiserte AUC per støtte, like tellingsbidrag og vektede tapsbidrag
separat. Ingen gjentatt kjøring. Kilde `e07e4f6c4`, terminal
`191ed8f81cbc`, resultat `5a3c86f9ea09`. Arkiv 316 og 10.
Oppstart 113, tre bekreftet inaktive oppgaver. Ingen omstart,
vektendring, DEV eller TEST. Se `paired_path_goal.evidence.post_hit_di_scale`.

### Forkast kombinasjonen med M5-DI

[DI_BLEND](gx1/audit/native_m5_post_hit_di_blend_v1.py) er avsluttet og
forbrukt. 25 av 66 vilkår feilet. Brukte rang for motsatt M5-DI innen
samme fortegn på planlagte utstedelser i [t−7 døgn, t). Hentet tilsvarende
kvantil av tidligere WALK-logodds og tok gjennomsnittet med WALK ved t.
Ingen utfall i beregningen. Ved kald start beholdt vi WALK. Uendret
sannsynlighet for lik sluttkurs, første treff og ordnet vending.

| TRAIN | Ulike par | Riktige mot WALK | OPP-valg | Treff OPP / NED | Balansert | AUC | Brier | Loggtap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2022 | 67 713 | +86 | 38,09 % | 38,59 / 62,40 % | 50,50 % | 0,50416 | 0,249984 | 0,693115 |
| 2023 | 67 525 | −200 | 74,85 % | 75,27 / 25,56 % | 50,41 % | 0,50915 | 0,250232 | 0,693613 |
| 2024 | 67 788 | +192 | 97,26 % | 97,64 / 3,16 % | 50,40 % | 0,51446 | 0,249341 | 0,691828 |

**2024.** 35 597 riktige mot 35 412 for alltid OPP, 35 405 for WALK,
35 303 for steg 1 109 og 34 858 for PCONTRAST. Av 1 859 NED-valg var
1 022 riktige. Det tilsvarer 185 ekstra treff mot alltid OPP, +0,273
prosentpoeng med et beskrivende ukeintervall på [0,105 til 0,441].
Mot WALK var forskjellen +0,283 [−0,129 til 0,696]. Ved timesavstand
ble det sju flere treff på 5 650 par. På 67 334 felles par hadde vi
35 356 mot 33 509 for lokal videreføring. I Q4 ble det 48 flere treff
enn WALK, men lavere AUC og høyere Brier og loggtap.

**Skjevhet.** I alle tre år sank spredningen i P(OPP) og både absolutt
årsavvik og gjennomsnittlig absolutt månedsavvik i OPP-valg økte.
I 2024 var snitt P(OPP) 52,06 % for WALK og 52,04 % for kombinasjonen.
Standardavviket sank fra 1,35 til 1,10 prosentpoeng. Avviket i OPP-valg
økte fra +39,29 til +45,02 prosentpoeng. Vi vant 2 038 OPP-treff og
tapte 1 846 NED-treff. Årsregnskapet fordeler økningen på 173,95 treff
fra endret OPP-andel ved fast balansert treff og 18,05 fra endret
balansert treff. Regnestykket alene fastslår ingen årsak.

**Avgrensning.** Siste TRAIN-utstedelse 30.12.2024 kl. 23.55 UTC,
full modning 31.12.2024 kl. 23.55 UTC, 720 og 719 hele døgn før
kontrollen. Bare tre fryste WALK-filer. Uavhengig kontroll av 72
månedspunkter, 114 tester og arkiv med 314 og 10 verifiserte medlemmer.
Kilde `f20cc0fac`, terminal `103496fd830a`, resultat `06bd80b20aac`.
Se `paired_path_goal.evidence.post_hit_di_blend`. Oppstart 113 gjenbrukt
med tre bekreftet inaktive køoppgaver. Ingen ny omstart, trening, DEV,
TEST, utvelgelse eller økonomisk måling.

### Styrken i M5-DI tilfører rangering innen fortegn

[DI_MAGNITUDE](gx1/audit/native_m5_post_hit_di_magnitude_v1.py) er brukt
og stengt. 11 av 12 vilkår besto. Forkast som erstatning for WALK.
Mer negativ DI ga høyere rang for OPP. Retningsvalgene var helt like
som ved rent fortegn. Målte +5 til +60 på 203 026 ulike sluttkurspar.
Tabellen viser gjennomsnitt av AUC for hvert M5-fortegn med lik vekt.

| TRAIN | Motsatt DI | WALK | Steg 1 109 | PCONTRAST | Motsatt DI med timesavstand |
|---|---:|---:|---:|---:|---:|
| 2022 | 0,50565 | 0,49929 | 0,50668 | 0,51056 | 0,51212 |
| 2023 | 0,50919 | 0,50738 | 0,50913 | 0,51613 | 0,50266 |
| 2024 | 0,51184 | 0,50846 | 0,51551 | 0,51490 | 0,51687 |

I 2024 var gevinsten mot fortegn +0,01184 [0,00388 til 0,01980], mot
WALK +0,00338 [−0,00957 til 0,01633] ved parvis utelatelse av én uke.
AUC var over 0,5 i 11 måneder og 0,50658 i Q4. Ved ordnede vendinger var
AUC for rekkefølgen 0,50035. Ingen bekreftet fordel over nettverket.

| Grense låst per retning på 2022–23 | Dekning 2024 | Ulike par | Treff | Beskrivende ukeintervall | Riktige mot WALK |
|---|---:|---:|---:|---:|---:|
| 1 % | 1,19 % | 815 | 54,23 % | 46,94–61,52 % | 442 mot 379 |
| 5 % | 5,30 % | 3 654 | 51,51 % | 48,53–54,48 % | 1 882 mot 1 856 |
| 10 % | 10,38 % | 7 133 | 51,97 % | 49,81–54,13 % | 3 707 mot 3 785 |
| 20 % | 20,32 % | 13 905 | 52,00 % | 50,36–53,63 % | 7 230 mot 7 317 |

Alle 70 343 planlagte utstedelser inngår i dekningen. Undergruppene
overlapper. Ingen rang eller delgruppe valgt. Kilde `35aefa128`, terminal
`bfc4cdaf9f07`, resultat `7b489f78ce55`. 107 tester, arkiv 312 og 10,
oppstart 113 med tre verifisert inaktive oppgaver. Bare tre fryste filer.
Ingen modellkall, vektoppdatering, DEV, TEST eller økonomisk måling.

### Forkast ekstra tap for vendingsretning

[TSSCORE](gx1/audit/native_m5_post_hit_tsscore_v1.py) er avsluttet
og forbrukt. 7 av 19 vilkår feilet. Ingen oppskalering. Begge modeller
ble fryst ved 586 før 2024. Felles normalisering og priorer fra TRAIN
gjør dette til utviklingsdata. Sammenlikningen bruker samme tidspunkt
og egne masker for sluttkurs, første treff og vending.

| TRAIN 2024 | Kontroll | Kandidat |
|---|---:|---:|
| Treff på 67 788 ulike sluttkurser | 33 938 | 33 961 |
| Treff OPP / NED | 41,04 / 59,94 % | 41,72 / 59,26 % |
| Andel OPP-valg minus virkelig OPP | −11,67 pp | −10,99 pp |
| Gjennomsnittlig absolutt månedsavvik | 14,96 pp | 14,72 pp |
| Balansert treff | 50,488 % | 50,492 % |
| AUC sluttretning | 0,508722 | 0,508645 |
| Brier / loggtap sluttretning | 0,250230 / 0,693608 | 0,250214 / 0,693575 |
| AUC første side | 0,502415 | 0,502347 |
| Brier for vending | 0,249362 | 0,249370 |
| AUC / Brier retning på 36 126 vendinger | 0,503645 / 0,250214 | 0,503386 / 0,250240 |

**Forklaring.** Av 467 endrede sluttvalg gikk 465 til OPP og to til NED.
243 flere OPP-treff og 220 færre NED-treff. Av 23 netto treff kan 20,74
regnes tilbake til endringen i OPP-andel ved fast balansert treff, resten
til endret balansert treff. Beskrivende ukeintervall for treffendringen
[−0,021 til +0,089] prosentpoeng. Brier falt 16,69 milliondeler, der
18,51 skyldes mindre kvadrert avvik i snittet. Retningsskillet ble svakere.

**Overføring.** Kvadratfeilen på forskjellen i vendingssannsynligheter
falt 65,93 milliondeler på 7 875 kjente forløp blant 8 192 tilpasningsrader.
På 68 320 kjente forløp i 2024 økte den 30,22 [16,25 til 44,18] med
53 ukegrupper. Økning i 11 måneder og i Q4, der sluttretningens AUC
var 0,49228. Alltid OPP fikk 35 412 riktige i 2024, WALK 35 405, steg
1 109 fikk 35 303 og PCONTRAST 34 858. På 67 334 felles par fikk kandidaten
33 745 riktige mot 33 509 for lokal videreføring. Ingen økonomisk måling.

**Kontrollspor.** 127 tester, 620 fryste beregninger, 379,23 s,
arkiv 320 og 10. Oppstart 113, tre inaktive oppgaver. Ingen ny omstart,
vektendring, DEV eller TEST. Kilde `7d42240be`, terminal `ec73f486a350`,
resultat `a340a95454e2`. Se `paired_path_goal.evidence.post_hit_tsscore`.

### Par fra steg 554 er fryst ved steg 586

[TSPILOT](gx1/audit/native_m5_post_hit_signed_pilot_v1.py) fullførte
32 oppdateringer per variant på de samme 8 192 TRAIN-radene fra 2023.
Begge startet med samme sekvensmodell og AdamW. Bare kandidaten fikk
halve kvadratfeilen på forskjellen mellom de to vendingsretningene ved
+60. Kontrollen gjenskapte tap og gradientmål ved samtlige 32 steg.
Alle 16 gradientgruppene fikk signal. Største avvik fra analytisk
gradient var 1,39e−16. Engangsplan brukt og stengt, arkiv 328 og 11,
oppstart 113 gjenbrukt etter ny vertskontroll med tre bekreftet inaktive
oppgaver. Ingen ny omstart, DEV, TEST eller oppskalering.

### Modellen skiller vendinger bedre enn retningen på dem

[TURN_SIDE](gx1/audit/native_m5_post_hit_turn_side_v1.py) er avsluttet
og forbrukt. Fem av 33 krav feilet. Kontrollen fordelte modellens
sannsynlighet for en vending etter fryst sannsynlighet for hver første
side ganget med tidligere TRAIN-års vendingsrate gitt denne siden.
Ingen av de to massene måtte begrenses. Begge varianter beholdt første
treff og samme samlede sannsynlighet for vending.

| TRAIN | Kjent forløp | Ordnet vending | AUC vending | AUC retning kontroll → modell | Δ riktige sluttkurser fra retning |
|---|---:|---:|---:|---:|---:|
| 2022 | 68 107 | 36 179 | 0,54608 | 0,49918 → 0,50395 | +855 |
| 2023 | 67 917 | 35 293 | 0,55064 | 0,48972 → 0,50879 | −20 |
| 2024 | 68 320 | 36 126 | 0,54150 | 0,50615 → 0,50522 | +1 516 |

**Støtte.** 204 344 kjente forløp med både +5 og +60 planlagt.
Tidligere mål for vending innen en time inkluderer 500 flere kjente
forløp per år uten denne felles sluttkursklokken. De to målene har
ulike nevnere. Rekkefølge vurderes separat på 107 598 observerte
vendinger i etterkant. Sluttkurs måles på samtlige 203 026 avgjørbare
par uavhengig av forløp. Ingen utvelgelse på framtidig hendelse.

**2024.** Blant vendingene var 50,82 % OPP etter NED. Modellen
valgte dette i 41,67 % med 18 261 riktige, 50,68 % balansert treff
og AUC 0,50522 med beskrivende ukeintervall [0,49843, 0,51201].
AUC i Q4 var 0,49635. Brier falt 197,23 milliondeler mot kontroll,
hvorav 186,31 fra mindre feil i snittet. Brier 0,250056 var fortsatt
svakere enn en konstant sannsynlighet på 50 %. Med kjent forløp fikk
OPP etter NED +1, motsatt rekkefølge −1 og øvrige 0. Kvadratfeilen
for differansen i sannsynlighet falt 274,31 milliondeler [93,70, 454,92].
Ved minst en times avstand var forskjellen usikker på 5 732 kjente
forløp. Ved lik vendingsrisiko fikk modellen 34 292 riktige sluttkurser
mot 32 776 for kontrollen. Første alene fikk 33 059 og steg 831 fikk
35 405. Ingen ny fordel mot direkte prognose.

**Kontrollspor.** 106 tester. Kilde `12845f4c5`, terminal
`10acf6c7d366`, resultat `75aad3ca073b`, 307 og 10 verifiserte
arkivmedlemmer. Første vertskontroll stanset på CPU-aktivitet i
Codex-tjenesten. Ny helkontroll besto på samme oppstart 113, med tre
inaktive køoppgaver. 4,66 s på fryste TRAIN-filer, ingen oppdatering,
DEV eller TEST. Se `paired_path_goal.evidence.post_hit_turn_side`.

### Forutsagt vending ga flere treff i 2024 ved å flytte valgene mot OPP

[PATH_SIDE](gx1/audit/native_m5_post_hit_path_side_v1.py) er avsluttet
og forbrukt. Forkast den avledede sluttretningen. 36 av 72 krav feilet.
Den fikk 107, 201 og 1 113 færre riktige enn den direkte prognosen ved
steg 277, 554 og 831. Behold prognosene for første treff og vending.

For hvert måleår brukte vi utfallsrater fra avsluttede TRAIN-år, fra
2021. Begge varianter brukte samme historiske rader med kjent forløp
og kjent sluttkurs. Vi vektet ratene med sannsynligheter beregnet ved
utstedelse. Kontroll brukte bare første treff. Kandidaten skilte i
tillegg OPP etter NED og NED etter OPP. Samtidige treff fikk egen
kategori. Alle avgjørbare sluttkurser ble skåret, også ved ukjent
rekkefølge. Likhetsmassen og prognosene for første og motsatt treff
var uendret. Ingen vekter i nettverket ble endret.

| TRAIN | Første alene | Med rekkefølge | OPP-valg | Treff OPP / NED | Balansert | AUC | Brier | Loggtap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2022 | 33 282 | 34 137 | 65,16 % | 65,84 / 35,50 % | 50,67 % | 0,50479 | 0,250046 | 0,693239 |
| 2023 | 34 034 | 33 922 | 82,36 % | 82,83 / 18,10 % | 50,46 % | 0,51016 | 0,250065 | 0,693278 |
| 2024 | 33 059 | 34 292 | 63,75 % | 63,72 / 36,22 % | 49,97 % | 0,50278 | 0,249883 | 0,692913 |

**2024.** De to første tallkolonnene viser riktige. Resten gjelder
varianten med rekkefølge. Av 25 693 endringer var 25 671 til OPP,
22 til NED. Det ga 13 441 flere OPP-treff og 12 208 færre NED-treff.
Av økningen i samlet treff på 1,819 prosentpoeng kom 0,125 fra endret
balansert treff. Resten, 1,694 prosentpoeng, kom fra endret forskjell
i treff OPP mot NED ganget med faktisk OPP-andel minus 0,5. Denne
regnskapsmessige oppdelingen forklarer 93,15 % med retningsskjevheten.
AUC steg 0,00794 med beskrivende 95 % intervall [−0,00043, +0,01632]
ved paret utelatelse av én av 53 UTC-uker om gangen.

På samme 67 788 fikk alltid OPP 35 412 riktige, steg 831 fikk 35 405,
steg 1 109 fikk 35 303 og PCONTRAST fikk 34 858. De to siste har trent
på 2024. Ved ordnet dobbeltreff fikk kandidaten 18 118 riktige mot
17 391 for første alene og 18 580 for direkte prognose. Dette er en
etterkontroll. I Q4 var tallene for alle avgjørbare 8 535, 8 281 og
8 629 av 16 772. Felles TRAIN-normalisering og startprior består.

**Kontrollspor.** Tre WALK-filer og 2021 for tellinger, samme 203 026
avgjørbare og 36 måneder. 107 tester. Kilde `4cf721bf0`, terminal
`827f8540df91`, resultat `b6e2b1eb6fae`. 305 og 10 verifiserte
arkivmedlemmer. 11,02 s på oppstart 113 med tre inaktive køoppgaver.
Ingen ny epoke, DEV, TEST eller økonomisk måling. Se
`paired_path_goal.evidence.post_hit_path_side`.

### Forkast nivåjustering innen M5-fortegn

[RECENTER](gx1/audit/native_m5_post_hit_recenter_v1.py) er avsluttet
og forbrukt. Ti av 60 krav feilet. For hvert M5-DI-fortegn erstattet
vi gjennomsnittlig rålogit på [t−7 døgn, t) med fortegnets logit for
observert OPP-andel i tidligere TRAIN-år. Bare tidligere utstedelser
inngikk i snittet. Usikker retning og lik sluttkurs påvirket ingen
utvelgelse. To kalde starter per år fikk kun den historiske raten.

| TRAIN | OPP-valg | Riktige | Δ mot WALK | Treff OPP / NED | Balansert | AUC | Brier | Loggtap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2022 | 51,98 % | 34 355 | +111 | 52,76 / 48,78 % | 50,77 % | 0,51112 | 0,249983 | 0,693113 |
| 2023 | 44,48 % | 34 741 | +618 | 45,90 / 56,93 % | 51,41 % | 0,51865 | 0,249725 | 0,692597 |
| 2024 | 38,73 % | 34 032 | −1 373 | 39,41 / 62,01 % | 50,71 % | 0,51220 | 0,250091 | 0,693329 |

**2024.** Alle 35 789 endrede valg gikk fra OPP til NED ved uendret
terskel. Vi tapte 18 581 OPP-treff og vant 17 208 NED-treff. Snitt
P(OPP) falt fra 52,06 til 49,67 % mot faktisk 52,24 %. Avvik i
OPP-valg gikk fra +39,29 til −13,51 prosentpoeng. Gjennomsnittlig
absolutt månedsavvik falt fra 39,36 til 13,45 prosentpoeng. Bare to
måneder fikk flere treff. I Q4 ble det 25 færre. Første treff og
ordnet vending var uendret. Ved 35 655 ordnede dobbeltreff falt
riktige sluttretninger fra 18 580 til 17 827.

**Usikkerhet.** Ved paret utelatelse av én UTC-uke om gangen var
endring i treff −2,03 prosentpoeng [−3,48, −0,57] og i AUC +0,00241
[−0,00290, +0,00772]. Brier økte 653,22 milliondeler [96,62, 1 209,82].
I etterkontroll bidro kvadrert snittfeil med +654,24 og resten med
−1,02 milliondeler. Ingen korreksjon med fasit. 2023 besto alle krav.
I 2022 slo fortegnsratene korreksjonen på begge tap.

**Kontrollspor.** Kilde `0d4356596`, 124 tester, terminal
`0641721282a7`, resultat `b7b941614f16`. Kun tre WALK-filer.
Samme 203 026 avgjørbare, 36 måneder, 299 og 10 arkivmedlemmer
verifisert. Oppstart 113, tre inaktive oppgaver. 10,25 s. Ingen
nettverksberegning, vektendring, DEV eller TEST.
Se `paired_path_goal.evidence.post_hit_recenter`.

### Rangering innen samme uke ga ingen robust prognosefordel

[WALK](gx1/audit/native_m5_post_hit_walk_v1.py) er avsluttet og
forbrukt. Åtte av 33 krav feilet. År for år frøs vi nettverket før
første oppdatering på måleåret. Startprior og normalisering bruker
hele TRAIN. Steg 1 109 og PCONTRAST har også trent på måleårene.
Resultatene er utviklingstall. Se `paired_path_goal.evidence.post_hit_walk`.

| TRAIN | Steg | Avgjørbare | Faktisk OPP | OPP-valg | Δ riktige mot alltid OPP | AUC | AUC samme uke og M5-fortegn |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2022 | 277 | 67 713 | 49,15 % | 40,29 % | +962 | 0,50396 | 0,52041 |
| 2023 | 554 | 67 525 | 49,65 % | 70,16 % | +597 | 0,51127 | 0,52999 |
| 2024 | 831 | 67 788 | 52,24 % | 91,53 % | −7 | 0,50979 | 0,51470 |

**2024.** 35 405 riktige mot 35 412 for alltid OPP, 35 303 ved steg
1 109 og 34 858 for PCONTRAST. Av de 5 743 NED-valgene var 2 868
riktige og 2 875 feil. Gjennomsnittlig P(OPP) var 52,06 %. Terskelen
ga 91,88 % treff på OPP og 8,86 % på NED. Balansert treff var 50,37 %,
Brier 0,249438 og loggtap 0,692022. På 67 334 felles rader slo steg
831 lokal videreføring med 1 656 treff. I Q4 tapte det med 27 mot
alltid OPP på 16 772 rader. Ved ordnet dobbeltreff fikk det 18 580
riktige av 35 655. Ingen utvelgelse på disse utfallene.

Ved utelatelse av én av 53 UTC-uker om gangen var beskrivende 95 %
intervall for AUC [0,49870, 0,52087]. Innen samme uke og M5-fortegn
var det [0,50348, 0,52592]. Slike par isolerer kortsiktig rangering.
De beviser ingen gevinst ved en regel som kan brukes i sanntid. Ved høy
H1-volatilitet var AUC 0,49308. Historiske M5-rater slo nettverket på
begge tap i 2022 og 2023. Raten uten fortegn slo det også i 2023.
Ved positiv M5-DI var AUC under 0,5 i 2022.

**Kontrollspor.** 212 508 TRAIN-rader, 203 026 avgjørbare, 832
fryste beregninger på 585,82 s. Siste utstedelse 30.12.2024 kl. 23.55
UTC, full modning 31.12 kl. 23.55, henholdsvis 720 og 719 døgn siden.
Kilde `db1b10ee5`, 127 tester, terminal `25bd1a76436c`, resultat
`a68dfd57ee11`. Arkivene har 314 og 13 verifiserte medlemmer.
Oppstart 113, tre kjente køoppgaver med null instanser. Ingen ny
omstart. Avstemt år, måneder, historiske rater, retninger og referanser.
Ingen vektoppdatering, DEV, TEST, utvelgelse eller økonomisk måling.

### Forkast korreksjonen til PCONTRAST

[PRESID](gx1/audit/native_m5_post_hit_residual_v1.py) er avsluttet og
forbrukt. Seks av tolv krav feilet på TRAIN 2024. AUC, begge tap og
både samlet og månedlig absolutt OPP-avvik ble svakere enn PCONTRAST.
Alltid OPP fikk 395 flere riktige enn kandidaten.

Vi holdt steg 1 109 og PCONTRAST fryst. Fra null la vi til én lineær
korreksjon til PCONTRAST ved +60. Hver av de 128 skjulte verdiene
ble målt relativt til siste uke før utstedelsen. Samme månedsvekting,
fast terskel, ingen justering av konstantledd. Vi satte L2-styrken lik
gjennomsnittlig diagonal i startens Hesse-matrise og tok fire Newton-steg
på 202 931 avgjørbare av 212 420 rader fra TRAIN 2021–2023. Sjekkpunktet
ble lagret og lest tilbake før vi åpnet 2024-filen. Begge referansene
har lært på 2024. Dette er en utviklingskontroll.

| TRAIN 2024 | OPP-valg | Riktige / 67 788 | Treff OPP / NED | Balansert | AUC | Brier | Loggtap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Steg 1 109 | 47 961 | 35 303 | 71,85 / 30,45 % | 51,15 % | 0,51753 | 0,249413 | 0,691972 |
| PCONTRAST | 37 104 | 34 858 | 55,89 / 46,53 % | 51,21 % | 0,51729 | 0,249644 | 0,692435 |
| Korreksjon | 37 285 | 35 017 | 56,37 / 46,50 % | 51,44 % | 0,51711 | 0,249664 | 0,692475 |

**Overføring.** AUC mot PCONTRAST steg med 0,01045, 0,00877 og 0,00634
i de tre tilpasningsårene. I 2024 var forskjellen −0,00018 med
beskrivende 95 % intervall [−0,00814, +0,00778] ved utelatelse av én
av 53 UTC-uker om gangen. Endringen i treff var +159 eller +0,235
prosentpoeng [−0,508, +0,977]. Absolutt månedsavvik i OPP-valg steg
fra 3,31 til 3,75 prosentpoeng. Første og ordnet motsatt treff var
identiske. Ved ordnet dobbeltreff steg antall riktige sluttretninger
fra 18 272 til 18 396 av 35 655. I fjerde kvartal gikk AUC fra 0,52702
til 0,51449. Korreksjonen ga 116 færre treff på 16 772 rader og økte
Brier med 0,000360 [0,000068, 0,000651] over 14 UTC-uker.

**Kontrollspor.** Kilde `2a522496a`, 179 tester. Oppstart 113, tre
kjente inaktive oppgaver, ny helvertkontroll og egen engangsplan.
Terminal `65ce7f2b009f`, resultat `034bd95c1cfd`, sjekkpunkt
`505f70f44044`. 56,27 s, ingen oppdatering av sekvensmodellen.
Ved etterkontroll blokkerte metadatavakten lesing av den nye vektfilen.
Arkivering med lesetilgang til bare denne filen verifiserte kontrollsum
og alle 315 og 11 medlemmer. Ingen ny trening ved arkivering.
Se `paired_path_goal.evidence.post_hit_presid`.

**Rettelse av lokal referanse.** [DRSCORE](gx1/audit/native_m5_post_hit_drscore_v1.py)
telte tidligere alle fortegn utenom null. Kode 2 betyr at forrige
sammenhengende M5-bar manglet. 258 slike rader ble feilaktig tolket
som OPP, hvorav 131 faktisk endte OPP. Godta bare −1 og +1 i denne
sammenligningen. På felles TRAIN 2024 fikk lokal videreføring 33 509
riktige av 67 334. Begge korte piloter fikk 32 165, steg 831 fikk
35 165, steg 1 109 fikk 35 083, PCONTRAST fikk 34 636 og PRESID fikk
34 790. Avstemt mot SCORE, DI og de parede ukeberegningene. Alle tolv
månedene er kontrollert. 28 tester besto etter rettelsen.

Tidligere felter `local_n`, `local_right` og `local_common_right` i
DRSCORE, YEARS og SWAP skal bare brukes med korrigerte summer fra
`paired_path_goal.evidence.post_hit_local_sign_reconciliation`.
Lokale fellestall for det korte 2021-utvalget og W831 på tilstand 554
kan ikke utledes nøyaktig fra summene og utgår. De parede intervallene
i YEARS og SWAP og hele PRESID brukte gyldige fortegn fra før.
Ingen endring i modellprognoser, hovedutvalg eller avvisninger.

### Vektendringen løftet alle prognosene

[SWAP](gx1/audit/native_m5_post_hit_swap_v1.py) er avsluttet og
forbrukt. Forkast å hente tilbake vektene fra 554. Ved både 554 og 831
holdt vi nettverket, konstantleddet og terskelen fast. Vi byttet bare
vektene for forskjellen mellom OPP og NED ved +60. W831 ga høyere
betinget sannsynlighet for OPP enn W554 på samtlige 70 343 planlagte
utstedelser i hvert par. Samme 67 788 avgjørbare TRAIN-rader fra 2024.

| Fast nettverk | Vekter | OPP-valg | Snitt P(OPP) | Riktige | Treff OPP / NED | Balansert | AUC | Brier | Loggtap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 554 | W554 | 58,10 % | 50,60 % | 34 726 | 58,93 / 42,80 % | 50,87 % | 0,50950 | 0,249832 | 0,692811 |
| 554 | W831 | 91,03 % | 52,35 % | 35 127 | 91,01 / 8,95 % | 49,98 % | 0,51044 | 0,249541 | 0,692231 |
| 831 | W554 | 49,07 % | 49,89 % | 34 371 | 49,78 / 51,71 % | 50,75 % | 0,50908 | 0,249988 | 0,693123 |
| 831 | W831 | 91,53 % | 52,06 % | 35 405 | 91,88 / 8,86 % | 50,37 % | 0,50979 | 0,249438 | 0,692022 |

**Ved steg 831.** Fra W554 til W831 snudde 28 782 avgjørbare valg
til OPP, ingen til NED. 14 908 var OPP og 13 874 NED. Gevinsten på
1 034 riktige kom samtidig med dårligere balanse. Gjennomsnittlig
absolutt månedsavvik i OPP-valg økte fra 6,79 til 39,36 prosentpoeng.
Avviket økte i alle tolv måneder, også på den fryste tilstanden ved 554.
Første og ordnet motsatt treff var identiske innen hvert par. Blant
35 655 med ordnet dobbeltreff steg riktige sluttretninger ved 831 fra
17 994 til 18 580. Ti av tjue krav for tilbakeføring feilet.

**Nivå og rangering.** Endret kvadrert gjennomsnittsfeil forklarer
99,50 % av Brier-forbedringen ved 831. Uten nivåleddet er forskjellen
−0,0000028. Endring W831 minus W554 med beskrivende 95 % intervaller
fra 53 UTC-uker var −0,000550 [−0,001057, −0,000043] for Brier,
−0,001101 [−0,002117, −0,000085] for loggtap og +0,00070
[−0,00209, +0,00350] for AUC. AUC-endringene innen begge M5-fortegn
omfatter også null. Ved 554 skiftet 22 323 valg i samme retning og
91,73 % av Brier-forbedringen kom fra nivåleddet. Dette isolerer
vektbidraget på disse radene. Årsaken i treningsforløpet er fortsatt åpen.

**Kontroll og neste steg.** Kilde `47421171a`, 107 tester. Fersk
helvertkontroll på Windows-oppstart 113 med tre verifisert inaktive
oppgaver. 556 fryste fremoverpass på 402,18 s, null oppdateringer.
Terminal `f54e2389911d`, resultat `0f321a08c9e0`, 308 og 10
arkivmedlemmer verifisert. Identiske opprinnelige månedsresultater.
Se `paired_path_goal.evidence.post_hit_swap`. Den avsluttede kontrollen av PCONTRAST står ovenfor.

### Årsskillet viser nivådrift og svakt retningsskille

[YEARS](gx1/audit/native_m5_post_hit_years_v1.py) er avsluttet og forbrukt.
Ingen oppskalering. Vi målte samme +5 til +60 på 67 788 avgjørbare
TRAIN-rader fra 2024. 35 412 var OPP (52,24 %). Planen valgte steg 831
på forhånd som siste steg uten oppdateringer på 2024. Året inngår i
normalisering og grunnsannsynligheter. Steg 1 109 og PCONTRAST har
begge trent på 2024. Se egen sammenligning nedenfor.

| Steg | OPP-valg | Snitt P(OPP) | Riktige | Treff OPP / NED | Balansert | AUC | Brier | Loggtap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 277 | 29,50 % | 49,52 % | 33 510 | 29,84 / 70,86 % | 50,35 % | 0,50654 | 0,250242 | 0,693631 |
| 554 | 58,10 % | 50,60 % | 34 726 | 58,93 / 42,80 % | 50,87 % | 0,50950 | 0,249832 | 0,692811 |
| 831 | 91,53 % | 52,06 % | 35 405 | 91,88 / 8,86 % | 50,37 % | 0,50979 | 0,249438 | 0,692022 |
| 1 109 | 70,75 % | 51,13 % | 35 303 | 71,85 / 30,45 % | 51,15 % | 0,51753 | 0,249413 | 0,691972 |

**Ett av ti krav feilet.** Ved 831 fikk alltid OPP sju flere treff.
OPP-valg varierte fra 89,76 til 95,19 % per måned. AUC innen negativt
og positivt M5-fortegn var 0,50068 og 0,51624. Ved å utelate én av 53
UTC-uker om gangen fikk vi beskrivende 95 % intervaller for AUC
[0,49870, 0,52087], treff mot alltid OPP −0,010 [−0,504, +0,483]
og treff mot siste lokale fortegn +2,459 [+1,367, +3,551] prosentpoeng
på felles rader. Alle fire intervaller for Brier og loggtap mot
TRAIN-grunnrate og M5-rater omfatter null. Etter trening på 2024 steg
AUC med 0,00775. Brier for første og ordnet motsatt treff ble bedre,
men riktige sluttretninger ved ordnet dobbeltreff falt fra 18 580 til
18 456 av 35 655. Ingen uavhengig bekreftelse.

**Hvor flyttet loggodds seg?** Symmetrisk oppdeling av endret snitt
blant alle 70 343 planlagte utstedelser, uavhengig av senere fasit.

| Steg | Endring | Utgangsvekter | Skjult representasjon | Konstantledd |
|---|---:|---:|---:|---:|
| 277 → 554 | +0,043206 | +0,028535 | +0,014517 | +0,000154 |
| 554 → 831 | +0,057725 | +0,077781 | −0,021412 | +0,001355 |
| 831 → 1 109 | −0,038064 | −0,058986 | +0,021620 | −0,000697 |

Dette er en identitet. Endringen i snitt sier lite om rangeringen.
Den avsluttede kontrollen av utgangsvektene står ovenfor.

**Kontrollspor.** Kilde `1a78730f0`, 110 kvalifiserte tester. Før start
rettet vi forventet årsslutt fra 832 til 831 etter kontroll av faktisk
plan. Terminal `12be34c828fe`, resultat `ccc6facc44aa`. 834 nye fryste
fremoverpass på 555,37 s. Ingen oppdateringer. 305 og 10 arkivmedlemmer,
månedssummer og begge oppdelinger kontrollert separat.
Se `paired_path_goal.evidence.post_hit_years`.

### Forkast rangeringstillegget etter den parede piloten

[DRSCORE](gx1/audit/native_m5_post_hit_drscore_v1.py) er avsluttet
og forbrukt. De to fryste 32-stegsmodellene valgte NED ved alle 70 343
planlagte utstedelser i TRAIN 2024. Av 70 943 rader manglet 600 åpen
klokke for oppgaven. Blant planlagte var 2 496 ukjente og 59 like.
Av 67 788 avgjørbare var 35 412 OPP (52,24 %). Begge fikk 0 % treff
på OPP, 100 % på NED og 50 % balansert treff. Ingen endrede valg.
Sammenlign retning fra +5 til +60 minutter på identiske utstedelser.

| TRAIN 2024 | OPP-valg | Snitt P(OPP) | Treff | Balansert | AUC | Brier | Loggtap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Kontroll 32 | 0 | 48,35 % | 47,76 % | 50,00 % | 0,49838 | 0,251025 | 0,695198 |
| Med tillegg 32 | 0 | 48,15 % | 47,76 % | 50,00 % | 0,50062 | 0,251200 | 0,695548 |
| Steg 1 109 | 47 961 | 51,13 % | 52,08 % | 51,15 % | 0,51753 | 0,249413 | 0,691972 |
| PCONTRAST | 37 104 | 50,35 % | 51,42 % | 51,21 % | 0,51729 | 0,249644 | 0,692435 |

**Avtalte krav.** Tre av ni feilet. Brier og loggtap steg alle tolv
måneder. Forskjell mot kontroll og beskrivende 95 % intervaller ved å
utelate én av 53 UTC-uker om gangen var +0,0001745 [0,0000976, 0,0002514]
og +0,0003497 [0,0001955, 0,0005039]. Brier for ordnet motsatt treff
steg bare 1,54 × 10⁻⁸. Dette feiler den strenge grensen uten å etablere
en praktisk svekkelse. Første treff endret seg ubetydelig. Begge hadde
16 978 riktige av 35 655 kjente sluttretninger med ordnet dobbeltreff.
Samme utfall kunne ikke brukes til utvalg ved utstedelse.

**Forklaring.** Kvadrert avvik i gjennomsnittlig OPP-sannsynlighet
forklarer 90,93 % av økningen i Brier. Standardavviket i sannsynlighet
ble mer enn doblet fra 0,25 til 0,55 prosentpoeng. Selv etter fratrekk
av nivåleddet var økningen +0,0000158. Dette er en identitet i skåren,
ingen tilpasning på 2024. AUC innen M5-fortegn steg i snitt fra 0,49557
til 0,49776, endring +0,00219 [−0,00149, +0,00587]. Også på de 8 192
innlærte radene valgte begge bare NED. Der falt tilsvarende AUC fra
0,52351 til 0,50786. Vinduet dekker bare starten av 2021.

**Avgrensning.** 32-stegsmodellene fikk ingen parameteroppdateringer på
2024, men året inngår i normalisering og opprinnelige grunnsannsynligheter.
Begge lengre referanser har sett 2024 under trening. Alltid OPP ga 35 412
riktige, motsatt M5-DI 34 335 og siste lokale fortegn 33 509 av 67 334 etter rettelsen ovenfor.
Ingen uavhengig fordel eller økonomisk test. 21. desember var de ti
kjente native M5-kildemappene uendret. Manifestene for aktiv V3 og
det separate opptaket på 6 888 rader stemte med kvalifiseringen.
Sistnevnte mangler nødvendig D1-forhistorie. Se `fresh_d1_history`.
Ingen tilgang til TEST.

**Kontroll.** Kilde `c6e30d96a`, 123 tester, terminal `af4ec4692379`
og resultat `de808c459e88`. 620 fryste fremoverpass på 421,09 s,
ingen oppdateringer. 301 og 10 arkivmedlemmer kontrollert lokalt.
Se `paired_path_goal.evidence.post_hit_drscore`.

### Læringsmål for retning innen samme M5-fortegn

**Teknisk kontroll og kort trening bestått. Tillegget er forkastet.**
[POST_HIT_DI_RANK](gx1/audit/native_m5_post_hit_di_rank_v1.py) er avsluttet og
forbrukt. Se `paired_path_goal.evidence.post_hit_di_rank`. Fryst steg 1 109,
bare TRAIN, ingen ny trening eller måling på DEV. TEST forblir forseglet.

I TRAIN 2024 var AUC 50,59 % ved negativ M5-DI og 52,39 % ved positiv.
[Det nye tapsleddet](gx1/models/native_m5_post_hit_di_rank_v1.py) øver
sekvensmodellen på å rangere en faktisk OPP høyere enn en faktisk NED
fra +5 til +60 når M5-DI har samme fortegn. Bruk opprinnelig mikrogruppe
på 32 og minst én time mellom utstedelsene. Lås antall mulige motparter
før fasit. Lik kurs og manglende data øker aldri vekten til andre par.
Behold nominell nevner 256 × 288 og hele tapet for første treff,
ordnet motsatt treff og alle sluttkurser. Ingen endring i utstedelsen.
Dette skiller seg fra den eldre kontrollen av første treffminutt.

**Kontroll av kjeden.** 119 tester inkludert syntetisk tilbakeføring
til inndata for alle fem tidsrammer. Gjenskapte utgangslaget fra lagrede
representasjoner og sjekkpunkt på alle 283 363 TRAIN-rader i opprinnelig
rekkefølge. Maksimalt avvik i loggodds 1,16 × 10⁻⁷. Automatisk derivasjon
mot uavhengig formel for hver av 8 857 mikrogrupper ga største avvik
4,45 × 10⁻¹⁶ eller mindre. 513 789 par dekket 191 942 av 270 719 ulike
kurspar (70,90 %). 280 mikrogrupper hadde ingen motparter. Par deler
rader. Det nye leddet flytter ikke et felles konstantledd innen samme
M5-retning direkte. Delte nettverksvekter kan likevel endre nivået.

**Lokal kontroll.** Ta negativ gradient for +60-utgangslaget på
2021–2023 med og uten tillegget. Sammenlign begge enhetsretningene med
normalisert tapsgradient i TRAIN 2024. Negativt betyr lokalt lavere
tap og positivt høyere. Tallene er retningsderiverte etter normalisering.

| TRAIN 2024 | Opprinnelig | Med tillegg |
|---|---:|---:|
| Par ved negativ M5-DI | −0,3383 | −0,5686 |
| Par ved positiv M5-DI | 0,1112 | −0,0468 |
| Par samlet | −0,1309 | −0,3586 |
| Loggtap for sluttretning | 0,6188 | 0,5815 |
| Brier for sluttretning | 0,6182 | 0,5810 |
| Loggtap for sluttretning ved ordnet dobbeltreff | 0,7005 | 0,6658 |

Tillegget ga bedre lokal retning for parene. For sluttretning samlet
og ved kjente dobbeltreff pekte begge retningene fortsatt mot høyere
tap. Sjekkpunktet hadde allerede sett alle årene. Denne kontrollen
omfatter verken AdamW-oppdatering eller endring i hele nettverket.

**Gjennomført på TRAIN.** To fryste sekvensmodeller fra samme INITIAL.
DRPILOT 003 fullførte 32 oppdateringer per variant på de samme 8 192
radene. Kontrollen gjenskapte tap og registrerte oppdateringsmål
eksakt for alle 32 opprinnelige steg. Bare kandidaten fikk nytt tapsledd.
Den separate fryste sammenligningen over omfatter disse radene og hele
TRAIN 2024. Ingen oppskalering eller valg på DEV.

**Vertskontroll 21. desember.** Maks én planlagt omstart i rullerende
24 timer. Kontroller alle aktive jobber og oppdateringer. Bare de tre
kjente vedlikeholdsoppgavene i [GX1-reglene](GX1_RULES.md) kan stå i
kø når separat identitetskontroll bekrefter null aktive instanser,
også skjulte. Uendrede Windows- og Defender-innstillinger.
DRPILOT 001 bestilte oppstart 113. To observasjoner fant aktive
oppdateringsprosesser og den tredje fant køen. Ingen plan, CLAIM
eller trening i 001. 002 besto ny helvertkontroll på oppstart 113,
med alle tre oppgavene verifisert inaktive. Ingen ny omstart.

**Stoppet på steg 2.** DRPILOT 002 er avsluttet og forbrukt. Første
oppdatering hadde identisk opprinnelig tap. Direkte krav om alle
16 grupper før andre oppdatering stoppet kjøringen etter 67,15 s.
Ingen lagret tilstand eller konklusjon om modellen. Terminal
`8bf55368517c`, arkiver med 308 og 9 medlemmer. Se
`paired_path_goal.evidence.post_hit_drpilot_abort`.

Syntetisk kontroll med sekvensmodellen gjenskapte feilen. Første
oppdatering åpner utgangslaget. Den andre åpner projeksjonen fra
lokale spesialister. Mål på steg 2 null direkte signal til lokale
og positivt til alle åtte flertidsrammegrupper og projeksjonen.
Krev positivt signal fra tilleggstapet til alle 16 på steg 3.
003 bekreftet dette på sekvensmodellen. Norm for projeksjonen
3,00 × 10⁻⁸ på steg 2 og minste direkte norm 2,14 × 10⁻¹¹ på steg 3.
Egen helvertkontroll på samme oppstart 113. 182 tester. Kilde
`4b0c72ad1`, terminal `5b4775b62762`, resultat `bbe204fb87ac`.
466,98 s, 309 kildemedlemmer og 11 sluttmedlemmer lest tilbake lokalt.
Se `paired_path_goal.evidence.post_hit_drpilot`. Tilstand
`466a4a35261b` omfatter begge modeller, AdamW og tilfeldig tilstand.
Engangsplanen er forbrukt og treningsporten lukket.

**Paret pilot.** [DRPILOT](gx1/audit/native_m5_post_hit_rank_pilot_v1.py)
bruker de første 32 oppdateringene fra opprinnelig TRAIN-plan, 8 192
rader i 2021. To sekvensmodeller starter fra samme verifiserte INITIAL med
samme normalisering, hoder, AdamW, dropout og rader. Bare kandidaten
fikk tillegget for sluttretning innen M5-fortegn. Ingen DEV eller TEST.

**Fryst måling.** [DRSCORE](gx1/audit/native_m5_post_hit_drscore_v1.py)
sammenlignet den innlærte starten i 2021 og hele TRAIN 2024 hver
for seg. Behold alle tidspunkter og masker, vis både mulig og målbar
dekning. Behandle første kjente treff og ordnet motsatt treff separat.
Mål samme sluttretning på begge modeller, fryst steg 1 109 og
PCONTRAST. Kontrollene omfatter også lokal retning, videreført og
motsatt M5-DI, alltid OPP og historiske TRAIN-frekvenser. Beregn
gruppevis usikkerhet ved å utelate samme UTC-uke fra begge varianter.
Ingen parameteroppdatering, DEV eller TEST.
2024 inngår i opprinnelige normaliseringsverdier og grunnsannsynligheter.
Krev på 2024 lavere loggtap og Brier, høyere gjennomsnittlig AUC innen
M5-retning og ingen svekkelse i samlet AUC, balansert treff, absolutt
OPP-avvik eller Brier for første og ordnet motsatt treff. Krev minst
like mange riktige sluttretninger ved kjente dobbeltreff. Vis også
ukeintervaller og de separate referansene. Ingen automatisk oppskalering.

### Sannsynlighet og rangering innen hver M5-retning

**Den store forskjellen i OPP-valg betyr ikke tilsvarende overvurdering
av rekyler.** [POST_HIT_DI](gx1/audit/native_m5_post_hit_di_v1.py)
er fullført og forbrukt. Se `paired_path_goal.evidence.post_hit_di`.
Ingen modellendring, utvelgelse, TEST, handel eller oppskalering.

Ved negativ M5-DI i H1 2026 valgte PCONTRAST OPP i 75,86 % av tilfellene.
Gjennomsnittlig OPP-sannsynlighet var 50,84 % og observert OPP 51,36 %.
Ved positiv M5-DI var tallene 30,44 %, 49,75 % og 48,51 %. Mange svake
utslag rundt 50 % bytter side. Forskjellen i andel OPP-valg kom med
44,33 prosentpoeng fra direkte globalledd og 1,09 fra resten, mot 0,96 og
0,13 for gjennomsnittlig sannsynlighet. Regnet i snitt over begge
rekkefølger av leddene. Dette fordeler modellutslaget mekanisk.

Tabellen viser negativ minus positiv M5-DI i prosentpoeng. AUC vises
i prosent innen hvert fortegn, negativ først. Δ treff er PCONTRAST
minus motsatt M5-DI på identiske rader, med beskrivende ukeintervall.

| Vindu | Faktisk OPP | Snitt P(OPP) | OPP-valg | AUC − / + | Δ treff |
|---|---:|---:|---:|---:|---:|
| TRAIN 2024 | 1,44 | 1,42 | 41,09 | 50,59 / 52,39 | 0,77 [−0,25 til 1,79] |
| DEV 2025 | 1,76 | 1,31 | 46,15 | 50,58 / 49,57 | −0,44 [−1,25 til 0,37] |
| H1 2026 | 2,85 | 1,09 | 45,42 | 50,93 / 48,26 | −1,35 [−2,27 til −0,43] |
| Q2 2026 | 2,88 | 1,19 | 45,42 | 52,17 / 48,54 | −1,05 [−1,93 til −0,16] |
| Juni 2026 | 3,61 | 1,29 | 47,70 | 47,64 / 51,68 | −1,17 [−2,24 til −0,10] |

**Ustabil rangering.** Ved positiv M5-DI var AUC 52,39 % i TRAIN 2024
og 48,26 % i H1 2026 med ukeintervall 46,62–49,90 %. Ved negativ M5-DI
var AUC 50,93 % i H1 med intervall 48,64–53,21 %. Behold globalleddet.
Ingen dokumentert grunn til å snu retningen eller justere terskelen.

**Forhåndsbundet oppfølging på de samme dataene.** Låste de tidligere
observerte TRAIN-andelene 69 242/135 239 og 66 969/135 480 før målingen.
Motsatt M5-DI fikk 447 flere riktige enn PCONTRAST i H1. Med minst én
time mellom utstedelsene var forskjellen i treff −1,27 prosentpoeng
for PCONTRAST [−3,13 til +0,60] på 2 763 par. Brier og loggtap mot
TRAIN-andelene i H1 var henholdsvis 129 og 258 milliondeler dårligere.
Begge ukeintervallene omfattet null. Ukegrupper fjerner ikke all
avhengighet. Samme DEV er brukt tidligere og i denne målingen.

PCONTRAST fikk 16 510 riktige mot 16 275 for siste lokale fortegn på
de 32 979 sammenlignbare parene i H1. På 17 435 kjente dobbeltreff
fikk PCONTRAST 8 728 riktige mot 8 928 for motsatt M5-DI. Dobbeltreff
er bare etterkontroll. Disse tallene måler sluttretning.

### Markedsforhold og tendens til å forutsi rekyl

**Modellen velger ofte motsatt retning av M5-indikatoren.** Den faktiske
forskjellen i OPP-andel er mye mindre. Mønsteret finnes på alle fire
TRAIN-år og på gjenbrukt DEV. [POST_HIT_REGIME](gx1/audit/native_m5_post_hit_regime_v1.py)
er avsluttet og forbrukt. Se `paired_path_goal.evidence.post_hit_regime`
for lås, kilde og resultater. Ingen delgruppe er valgt. Ingen ny trening,
oppskalering, uavhengig bekreftelse eller økonomisk konklusjon.

Bruk fortegnet til `di_spread_signed` på siste lukkede M5-lys. DI måler
retningsbevegelse i historiske høy- og lavkurser. Utfallet er retningen
mellom +5 og +60 minutter. Sammenlign negativ DI med positiv DI på
identiske, kjente og ulike kurspar. Tabellen viser OPP-andel med
negativ DI minus OPP-andel med positiv DI i prosentpoeng.

| Periode | Faktisk OPP | OPP-valg steg 1 109 | OPP-valg PCONTRAST |
|---|---:|---:|---:|
| TRAIN 2024 | 1,44 | 26,81 | 41,09 |
| DEV 2025 | 1,76 | 36,30 | 46,15 |
| H1 2026 | 2,85 | 38,10 | 45,42 |
| Q2 2026 | 2,88 | 38,10 | 45,42 |
| Juni 2026 | 3,61 | 40,31 | 47,70 |

Ved negativ M5-DI i H1 2026 valgte PCONTRAST OPP på 13 687 av 18 043
par (75,86 %). 9 267 gikk opp (51,36 %). Ved positiv M5-DI valgte den
OPP på 4 593 av 15 089 (30,44 %). 7 320 gikk opp (48,51 %). 1 748 av
1 758 utstedelser over TRAIN-grensen for de sterkeste 10 % kom med
negativ M5-DI. Alle 1 758 pekte OPP. Dette er samvariasjon. Det er
fortsatt uavklart hva som skyldes globalleddet og øvrige modellbidrag.

**Beskrivende etterkontroll.** Tell OPP-utfall når M5-DI er negativ
og NED-utfall når den er positiv. Regnestykket bruker de observerte
gruppetallene. Ingen ny prognose, regelendring eller tilpasning.
Treff i prosent på samme rader. Kolonnen lengst til høyre var ikke
en forhåndsvalgt sammenligning og har ikke eget paret ukeintervall.

| Periode | Antall | Steg 1 109 | PCONTRAST | Alltid OPP | Motsatt M5-DI |
|---|---:|---:|---:|---:|---:|
| TRAIN 2024 | 67788 | 52,08 | 51,42 | 52,24 | 50,65 |
| DEV 2025 | 67523 | 50,26 | 50,45 | 52,95 | 50,89 |
| H1 2026 | 33132 | 49,38 | 50,07 | 50,06 | 51,42 |
| Q2 2026 | 16550 | 49,88 | 50,20 | 47,65 | 51,24 |
| Juni 2026 | 5493 | 49,17 | 50,30 | 45,99 | 51,47 |

**Dekning og usikkerhet.** Alle 388 678 modellrader ble koblet til siste
lukkede lys på fem tidsrammer i det samme tekniske inndataarkivet. 132
stikkprøver ved første og siste utstedelse i hver måned samsvarte også
med siste rad i modellens fem faktiske inndatavinduer. D1 er teknisk
kontekst uten eksterne makrodata i denne varianten. Arkivet er felles for
TRAIN og DEV. Låste grensene på 280 975 planlagte TRAIN-prognoser før
åpning av DEV-prognosefilene i denne kontrollen. Samtlige delgrupper ble
avstemt mot de fryste totalsummene for alle fire styrkegrenser og alle
utstedelser. Ukeintervallene er beskrivende og omfatter avhengige utfall.

- H1 ADX14 ved 20,358 og 29,436 skiller lav, middels og høy trendstyrke.
  Lav er en tilnærming til sidelengs marked. Ved høy ADX avgjør H1-DI
  retningen. I opptrend var balansert treff 50,12 % i 2025 og 51,96 % i
  H1 2026. I nedtrend var det 49,87 % og 49,12 %. H1 2026 ga ingen
  trendgruppe med ukeintervall for Brier mot TRAIN-grunnnivå helt under
  null. Delperioder overlapper og mange grupper er undersøkt.
- H1 ATR14 ved 20,964 og 26,108 basispunkter skiller tre volatilitetsnivåer.
  45 113 av 70 069 utstedelser i 2025 og alle 34 370 i H1 2026 var i
  høyeste gruppe. De to lavere nivåene har ingen støtte i siste halvår.
- Alle 32 samtidige DI-fortegn på M5/M15/H1/H4/D1 hadde støtte i 2025 og
  H1 2026. Q2 hadde bare 16, alle med negativ D1-DI. I juni var minste
  gruppe på fem kjente par. Når alle fem pekte ned i juni, valgte modellen
  OPP på 78,68 % av 1 853 par, mens faktisk OPP var 46,36 %. Balansert
  treff var 47,73 %. Bare fem ukegrupper.

Siste utstedelse 29. juni 2026 kl. 23.55 UTC og siste modne 24-timersutfall
30. juni kl. 23.55 UTC var henholdsvis 174 og 173 hele døgn gamle
21. desember 2026 kl. 06.42 UTC. Dagens marked er ukjent.

### OPP-skjevhet og beslutningsgrense

**Forkast grensen på 50,3145 %.** Behold fryst PCONTRAST med 50 %
og steg 1 109 som separate referanser. [POST_HIT_BIAS](gx1/audit/native_m5_post_hit_bias_v1.py)
er avsluttet og forbrukt. Bare Q2 besto. Ingen tilpasning på DEV, ny
trening, automatisk oppskalering eller TEST. Ingen økonomisk konklusjon.

Byttet kun grensen for å velge OPP til den opprinnelige OPP-andelen på
ulike TRAIN-kurspar. Samme prognoser, rangering, AUC, Brier, loggtap,
første og ordnet motsatt treff. På alle tre vinduer 2025, H1 2026 og Q2
krevde vi lavere absolutt OPP-avvik samlet og i snitt per måned, minst
like mange riktige, minst samme balanserte treff og minst like mange
riktige på forløp med kjente ordnede dobbeltreff.

OPP-avvik er OPP-valg minus faktisk OPP i prosentpoeng. Treff er prosent.
Siste kolonne er endret antall riktige sluttretninger blant etterpå kjente
dobbeltreff. Tilhørighet brukes aldri i utvalget ved utstedelse.

| Vindu | Antall | OPP-avvik | Treff | Balansert | Δ riktige | Δ ved dobbeltreff |
|---|---:|---:|---:|---:|---:|---:|
| TRAIN 2024 | 67788 | 2,50 → −5,56 | 51,42 → 50,89 | 51,21 → 51,04 | −364 | −182 |
| DEV 2025 | 67523 | 0,27 → −9,78 | 50,45 → 49,75 | 50,26 → 50,16 | −470 | −215 |
| H1 2026 | 33132 | 5,11 → −7,06 | 50,07 → 50,11 | 50,06 → 50,12 | +15 | −26 |
| Q2 2026 | 16550 | 7,73 → −2,90 | 50,20 → 51,24 | 50,45 → 50,99 | +172 | +89 |
| Juni 2026 | 5493 | 7,83 → −2,06 | 50,30 → 50,86 | 50,61 → 50,38 | +31 | +21 |

En endring på 0,315 prosentpoeng byttet side for 4 031 av 33 132 par i
H1 2026. 2 023 ble riktige og 2 008 ble feil. Avhengige utfall gjør små
forskjeller usikre. Ukeintervallet for endring i treff i prosentpoeng
var −0,69 til +0,78 i H1, −1,10 til −0,29 i 2025 og +0,33 til +1,75 i Q2.
Snitt absolutt månedsavvik steg fra 3,74 til 9,76 i 2025 og fra 5,81
til 7,09 i H1, men falt fra 7,73 til 2,90 i Q2. Gjenbrukt DEV, overlappende
vinduer. Se `paired_path_goal.evidence.post_hit_bias` for resultat og plan.

**Separat oppdeling av sterke utslag.** Hold den opprinnelige grensen
for de 10 % sterkeste signalene fast. Fjern ett ledd om gangen fra
loggodds før styrken beregnes. Dette endrer antall sterke signaler.
Selve terskeltesten ovenfor beholdt alle sannsynlighetene.

| H1 2026, alle planlagte utstedelser | Sterke OPP | Sterke NED |
|---|---:|---:|
| Uendret PCONTRAST | 1758 | 0 |
| Uten TRAIN-grunnnivå | 1044 | 6 |
| Uten direkte globalledd | 0 | 0 |
| Uten restledd | 1034 | 0 |

Uten det vektede direkte globalleddet passerte ingen signaler denne
grensen i noen av de seks årgangene. Grunnnivået bidrar, men forklarer
ikke ensidigheten alene. Effektene kan overlappe. Dette måler styrke,
og sier i seg selv ingenting om globalleddets bidrag til korrekte svar.

### Fryst kontroll av signalstyrke

**Ingen stabil fordel i begge retninger påvist.** I første halvår 2026
var alle prognosene som passerte hver av de tre strengeste grensene OPP.
Det kan ha verdi å velge tidspunkt. Treffprosenten her sier ingenting om
evnen til å velge NED. Ingen terskel eller handelsøkt er valgt på DEV.

[POST_HIT_STRENGTH](gx1/audit/native_m5_post_hit_strength_v1.py) er
avsluttet og forbrukt. Gjenskapte PCONTRAST med fryste vekter og kausal
historikk på tvers av år. Alle seks årsresultater og månedsmålingene
samsvarte med originalen. Feltet `fixed` i årsarkivene er den tidligere
ukesjusteringen. Ingen ny trening eller modellkjøring. Se
`paired_path_goal.evidence.post_hit_strength` for kvitteringer og lås.

Avstand fra 50 % i prosentpoeng, låst på 280 975 planlagte TRAIN-prognoser
før DEV ble åpnet. Gruppene overlapper. H1 2026 på gjenbrukt DEV, andeler
i prosent. Dekning og side gjelder alle utstedelser. Treff gjelder bare
kjent og ulik kurs fra +5 til +60, med identisk utvalg for referansene.

| Topp på TRAIN | Avstand | Dekning | OPP / NED | Vurdert | Treff | Alltid OPP | Balansert |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3,3197 | 0,57 | 196 / 0 | 196 | 43,37 | 43,37 | 50,00 |
| 5 | 2,7638 | 2,76 | 947 / 0 | 945 | 53,65 | 53,65 | 50,00 |
| 10 | 2,3963 | 5,11 | 1758 / 0 | 1752 | 53,94 | 53,94 | 50,00 |
| 20 | 1,9178 | 9,53 | 3248 / 27 | 3237 | 53,75 | 53,48 | 50,32 |

Ved 10 %-grensen manglet fem utfall og ett var likt. Fra januar til juni
var treffet 60,94, 62,56, 45,80, 57,06, 57,64 og 43,86 %. Q2 ga 52,84 %
på 1 022 kurspar. Kl. 08–17 lokalt ga Tokyo 47,31 % på 651, London 57,79 %
på 1 085 og New York 61,00 % på 300. Vinduene overlapper. Alle valgte OPP.
I 2025 ga samme grense sju flere riktige enn alltid OPP på 5 159 par,
men én færre ved minst 60 minutter mellom valgte utstedelser.

Ved 20 %-grensen i H1 2026 hadde bare 19 NED-prognoser kjente, ulike
sluttkurser. Ni ekstra riktige mot alltid OPP. Ukeintervallene for
Brier-forskjell mot TRAIN-grunnnivået omfattet null for alle fire
grensene i halvåret. I juni var Brier dårligere ved alle fire.
Ingen uavhengig bekreftelse eller måling av økonomisk gevinst.

### To vekter for sluttretning ved +60

**Bedre på gjenbrukt DEV. Ingen uavhengig retningsfordel påvist.**
[PCONTRAST](gx1/audit/native_m5_post_hit_contrast_v1.py) er fullført og
forbrukt. Alle tre forhåndsvalgte hovedvinduer besto. Behold kandidaten
separat fra det fryste nettverket ved steg 1 109. Ingen ny epoke,
skalering, utrulling, TEST eller handel. Portene er stengt.

**Årsak og inngrep.** Modellens grunnnivå for OPP flyttet seg med felles
markedskontekst. Mange prognoser lå nær 50 %, så små forskyvninger ga
store utslag i sidevalg. Kontrollen nedenfor viser hvordan det direkte
kontekstleddet både flyttet nivået og bidro til retningsskillet.
[Ny beregning](gx1/models/native_m5_close_level_v1.py) deler loggodds
i dette leddet og resten. Hvert trekk måles mot egne tidligere utstedte
råprognoser på [t−7 døgn, t). Ingen utfallsdata eller nåværende prognose
i referansevinduet. Behold historikk på tvers av år. Uten historikk brukes
TRAIN-prior alene. Samme terskel, øvrige ledetider og lik kurs er bevart.

Fire Newton-steg fra null lærte bare to vekter på 270 719 observerte ulike
kurspar fra 283 363 TRAIN-rader. Tapet vekter hver TRAIN-måned til samme
OPP-andel som samlet TRAIN. Modellen ga raske endringer i globalleddet
mer vekt enn endringer i resten. Vektet loggtap falt fra 0,6931274 til
0,6927289. Sjekkpunktet ble lagret og lest tilbake før åpning av de to
DEV-arkivene. Ingen endring i nettverket, første eller ordnet motsatt treff.
105 315 DEV-utstedelser. Siste utstedelse var 29. juni 2026 kl. 23.55 UTC,
siste modne 24-timersutfall 30. juni kl. 23.55 UTC. Omtrent 174 og 173
dager gamle per 20. desember. Desembermarkedet er ukjent.

| Gjenbrukt DEV | Ulik kurs | Snitt absolutt OPP-avvik per måned, pp | Treff % | Balansert % | AUC | Flere riktige |
|---|---:|---:|---:|---:|---:|---:|
| 2025 | 67523 | 11,06 → 3,74 | 50,26 → 50,45 | 49,93 → 50,26 | 0,50268 → 0,50517 | 132 |
| H1 2026 | 33132 | 12,79 → 5,81 | 49,38 → 50,07 | 49,39 → 50,06 | 0,49453 → 0,50567 | 227 |
| Q2 2026 | 16550 | 8,49 → 7,73 | 49,88 → 50,20 | 50,15 → 50,45 | 0,50837 → 0,51261 | 53 |
| Juni 2026 | 5493 | 14,82 → 7,83 | 49,17 → 50,30 | 50,04 → 50,61 | 0,50748 → 0,50387 | 62 |

**Begrensning.** Månedlig korrelasjon mellom OPP-valg og faktisk OPP
gikk fra −0,847 til +0,097 i H1 2026, bare seks måneder. I 2025 gikk den
fra −0,444 til −0,572 selv om avvikene ble mindre. Det samlede avviket i
H1 snudde fra −4,395 til +5,110 pp. Nivået er fortsatt for høyt i Q2.
I H1 ga kandidaten 16 589 riktige mot 16 587 for alltid OPP. I 2025 var
tallene 34 066 mot 35 752. Blant ulike kurspar der begge grenser ble
passert i kjent rekkefølge gikk antall riktige i H1 fra 8 590 til 8 728 av
17 435. Denne gruppen kan bare identifiseres i ettertid. Selve prognosen
for ordnet motsatt treff beholdt Brier 0,247722 og AUC 0,544996 i H1.

Δ viser kandidat minus referanse i milliondeler. Lavere er bedre.
Enhetsvekter gir samme ukesjustering med begge vekter satt til én.
Siste kolonne sammenligner med fryst steg 1 109 og viser følsomhet for
ukevalg, som forklart under POST_HIT_CONTEXT.

| DEV | Brier | Loggtap | Δ Brier mot prior | Δ loggtap mot prior | Δ Brier mot enhetsvekter | Δ Brier mot råmodell med ukesintervall |
|---|---:|---:|---:|---:|---:|---:|
| 2025 | 0,2498223 | 0,6927914 | −2,1 | −4,7 | −67,2 | −42,9 [−202,9 til 117,2] |
| H1 2026 | 0,2499674 | 0,6930819 | −38,5 | −77,1 | −107,9 | −333,3 [−515,1 til −151,5] |
| Q2 2026 | 0,2500103 | 0,6931679 | −147,4 | −294,8 | −105,1 | −180,3 [−365,0 til 4,3] |
| Juni 2026 | 0,2503946 | 0,6939374 | 132,1 | 265,4 | 6,9 | −221,7 [−719,8 til 276,4] |

| DEV | Faktisk OPP % | OPP-valg % | Treff OPP % | Treff NED % | Treff % | AUC | Δ Brier mot prior |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2025 | 52,95 | 55,60 → 53,21 | 53,46 | 47,06 | 50,45 | 0,50517 | −2,1 |
| H1 2026 | 50,06 | 45,67 → 55,17 | 55,24 | 44,89 | 50,07 | 0,50567 | −38,5 |
| Q2 2026 | 47,65 | 55,76 → 55,38 | 55,86 | 45,05 | 50,20 | 0,51261 | −147,4 |
| 2026-01 | 55,53 | 32,03 → 53,35 | 53,66 | 47,04 | 50,72 | 0,50760 | −93,0 |
| 2026-02 | 53,98 | 34,10 → 57,64 | 57,23 | 41,89 | 50,17 | 0,50292 | −104,3 |
| 2026-03 | 48,22 | 40,32 → 54,08 | 53,19 | 45,09 | 49,00 | 0,48411 | 382,0 |
| 2026-04 | 48,37 | 47,84 → 57,95 | 57,70 | 41,82 | 49,50 | 0,50867 | −122,7 |
| 2026-05 | 48,59 | 58,71 → 54,37 | 55,32 | 46,53 | 50,80 | 0,52353 | −450,8 |
| 2026-06 | 45,99 | 60,80 → 53,81 | 54,47 | 46,75 | 50,30 | 0,50387 | 132,1 |

Bare 5 av 12 måneder i 2025 og 4 av 6 i 2026 slo TRAIN-prior på begge
tap. I juni bedret samlet treff seg mot råmodellen mens AUC falt, og
begge tap var høyere enn prior. Ulike utstedelser overlapper og DEV
er gjenbrukt. Ikke velg nye parametere ut fra juni. Uavhengig bekreftelse
krever en egen kvalifisert, urørt periode utenfor forseglet TEST.

| TRAIN | Ulik kurs | Faktisk OPP % | OPP-valg % | Treff % | Balansert % | Ny AUC | Δ Brier mot råmodell |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2021 | 67693 | 50,21 | 75,53 → 56,09 | 50,73 → 50,68 | 50,62 → 50,66 | 0,51147 | −181,4 |
| 2022 | 67713 | 49,15 | 76,31 → 55,86 | 49,78 → 50,82 | 50,23 → 50,92 | 0,51333 | −548,3 |
| 2023 | 67525 | 49,65 | 79,22 → 57,25 | 50,19 → 51,46 | 50,40 → 51,51 | 0,52036 | −559,7 |
| 2024 | 67788 | 52,24 | 70,75 → 54,74 | 52,08 → 51,42 | 51,15 → 51,21 | 0,51729 | 231,5 |
| 2024Q4 | 16772 | 51,61 | 72,02 → 55,31 | 52,74 → 52,52 | 52,04 → 52,35 | 0,52702 | 134,4 |

På TRAIN 2024 ga kandidaten 445 færre riktige enn råmodellen. De gamle
årene avgjør ikke ny markedsnytte. Kilde `b27583391`, Windows-oppstart 112,
terminal `f645c3ef335d`, sjekkpunkt `844cfb70676e`. 120 fokuserte tester,
3 272 kontrollberegninger. SOURCE og FINAL har 292 og 11 verifiserte
medlemmer. Detaljer i `paired_path_goal.evidence.post_hit_pcontrast`.
Én bruk per plan. Ingen aktiv plan eller gjenstart.

Ved avslutning fikk en kopi av status feil nøkkel fra månedsløkken.
Kopien er rettet mot terminalen og den ekstra månedsnøkkelen fjernet.
Bruk planens registrerte navn som nøkkel ved lagring. Alle tre nye planer
har én identisk oppføring på hvert av de to policynivåene, null gjenstående
kall og ingen aktiv adgang. Ingen kjøring ble gjentatt.

### Direkte globalt bidrag i sluttretningen

[POST_HIT_CONTEXT](gx1/audit/native_m5_post_hit_context_v1.py) er fullført
og forkastet. Seks uendrede årsarkiver, ingen ny nettverkskjøring. Vi fjernet
kun globalleddets direkte bidrag til +60 med samme normalisering og GELU.
Det tok bort mye av spredningen. På TRAIN 2024 falt standardavviket i
loggodds fra 0,0663 til 0,0274 og sannsynlighetsskillet innen måneder fra
1 106 til 339 milliondeler. Samme ledd bærer både drift og lokal informasjon.

| Gjenbrukt DEV | OPP-valg % | Faktisk OPP % | Treff OPP / NED % | AUC før → etter | Endring Brier i milliondeler med ukesintervall |
|---|---:|---:|---:|---:|---:|
| 2025 | 74,63 | 52,95 | 74,37 / 25,07 | 0,50268 → 0,50058 | −79 [−285, 128] |
| H1 2026 | 59,36 | 50,06 | 58,93 / 40,21 | 0,49453 → 0,49404 | −161 [−453, 131] |
| Q2 2026 | 64,80 | 47,65 | 64,65 / 35,05 | 0,50837 → 0,50304 | −1 [−400, 398] |
| Juni 2026 | 66,85 | 45,99 | 67,74 / 33,91 | 0,50748 → 0,51469 | −410 [−929, 109] |

Intervallene bruker 1,96 ganger jackknife-standardfeil ved å utelate én
UTC-uke av gangen. De beskriver følsomhet for ukevalg. Alle inkluderer null.
AUC falt i alle tre hovedvinduene. Ingen endring i første treff, motsatt
treff eller lik kurs. 2 866 kontrollberegninger mot original og delperioder.
PCONTRAST ovenfor beholder konteksten og skiller ut nivådriften.

### OPP-skjevhet ved +60

[POST_HIT_LEVEL](gx1/audit/native_m5_post_hit_level_v1.py) er fullført.
Alle 388 678 utstedelser matchet steg 1 109. Rå sluttkurs ved +5 og +60
ble kontrollert uavhengig mot hver fortegnsetikett. Tapet bruker rekkefølgen
lik, høyere, lavere og deler på 288 horisonter og nominell batchstørrelse.
Testen av gradientene skiller første treff, motsatt treff og endret sluttkurs.
Fabrikk, normalisering og fryste vekter er gjenbrukt. Rekonstruksjon av
LayerNorm, projeksjon, GELU og vektforskjell ga største avvik 1,26 × 10⁻⁷
i loggodds. TRAIN-grunnleddet 0,012582 og bias 0,000150 er konstante.

Faktisk OPP falt fra 55,53 % i januar til 45,99 % i juni 2026.
Snittet av P(OPP gitt ulik kurs) steg fra 49,66 til 50,62 %.
16 482 av 33 132 prognoser i H1 lå under ett prosentpoeng fra 50 %.
Den faste terskelen forsterket nivådriften til 32,03 → 60,80 % OPP-valg.
Av økningen på 0,03844 i gjennomsnittlige loggodds kom 74,77 % direkte fra
global kontekst, 20,71 % fra basis, 11,42 % fra felles tidsrammer og −6,90 %
fra M5-leddet. Avrunding og det gatede konstantleddet forklarer resten.
Komponentene deler normalisering og aktivering. Dette isolerer bidrag til
utgangen, ikke en årsak i én indikator. På TRAIN var globalleddets andel av
månedlig samvariasjon med samlet loggodds 74,4 / 76,3 / 78,5 / 76,9 %.

[Fratrekk av siste ukes nivåavvik](gx1/models/native_m5_close_level_v1.py)
brukte bare tidligere råprognoser på [t−7 døgn, t), uten fasit.
Lik kurs, første treff og ordnet vending var bevart. Ingen vektendring.

| Gjenbrukt DEV | Månedlig absolutt OPP-avvik, pp | Treff % | Balansert % | AUC | Brier | Loggtap |
|---|---:|---:|---:|---:|---:|---:|
| 2025 | 11,06 → 3,94 | 50,26 → 50,35 | 49,93 → 50,10 | 0,50268 → 0,50324 | 0,249865 → 0,249890 | 0,692877 → 0,692926 |
| H1 2026 | 12,79 → 5,68 | 49,38 → 49,85 | 49,39 → 49,84 | 0,49453 → 0,50237 | 0,250301 → 0,250075 | 0,693749 → 0,693298 |
| Q2 2026 | 8,49 → 7,70 | 49,88 → 50,02 | 50,15 → 50,27 | 0,50837 → 0,50915 | 0,250191 → 0,250115 | 0,693529 → 0,693378 |
| Juni 2026 | 14,82 → 7,81 | 49,17 → 50,50 | 50,04 → 50,81 | 0,50748 → 0,50700 | 0,250616 → 0,250388 | 0,694382 → 0,693924 |

**Forkastet.** I H1 endret bidraget til sannsynlighetsskillet mellom
måneder seg fra −443 til −21 milliondeler. Innen måneder gikk bidraget
fra +258 til +266. I 2025 svekket fratrekket skillet innen månedene
fra +435 til +293 og begge tap økte. Bare Q2 slo TRAIN-prior på begge tap.
Ingen ny edge eller skalering. Alle seks årsarkiver og 2 348 kontroller
er bundet i `paired_path_goal.evidence.post_hit_level`. Se POST_HIT_CONTEXT
for den direkte kontrollen av globalleddet.

### Første hele epoke og fryst resultat

**Stopp etter én epoke. Retningsfordel er ikke påvist.** Alle 283 363
TRAIN-rader ble brukt én gang per variant. De fire modellene er fryst
ved steg 1 109. Evaluering 002 er fullført og forbrukt på alle seks
årsperioder. Treningsportene er stengt. Ingen videre skalering, TEST,
handel, utrulling eller kostnader. De nyere periodene er gjenbrukt DEV.
Siste utstedelse var 29. juni 2026 kl. 23.55 UTC, siste modne 24-timersutfall
30. juni kl. 23.55 UTC. På måledagen 20. desember var dette henholdsvis
omtrent 174 og 173 dager gammelt. Resultatet beskriver ikke desembermarkedet.

**Den nyttige forskjellen.** Sekvensmodellen ble bedre til å anslå om
en entydig første grensepassering ville bli fulgt av motsatt grense innen
+60. På 33 630 observerbare utfall i første halvår 2026 falt Brier fra
0,248586 til 0,247722. AUC steg fra 0,5048 til 0,5450. På de 17 435
radene der begge hendelsene faktisk inntraff og sluttretningen var kjent
og ulik, traff den sluttretningen 8 590 ganger (49,27 %). Undergruppen er
kjent først i ettertid og kan ikke brukes som inngangssignal.

På første side alene falt AUC fra 0,5086 i originalen til 0,4999 i
kandidaten i første halvår 2026. Samlet tap for første treff per utstedelse
falt samtidig fra 1,7362 til 1,7268. Bedre samlet sannsynlighet for
prisforløpet kan dermed skjule svakere retningsskille. Kompaktmodellen
ga heller ingen stabil løsning. Dens direkte AUC var 0,4989 i 2025 og
0,5027 første halvår 2026. Brier var svakere enn TRAIN-prior i begge.

**Forhåndsvalgt hovedmål.** Prognosen lages ved utstedelse på M5.
Fasit er fortegnet fra sluttkurs ved +5 til sluttkurs ved +60.
Treff, andel OPP-valg og AUC gjelder observerte ulike kurser. Alltid
OPP viser også faktisk OPP-andel. Balansert treff er gjennomsnitt av
treff på reelle OPP og NED. Δ viser tap minus fryst TRAIN-prior i
milliondeler. Negative tall er bedre. Vending i tabellene betyr et
ordnet motsatt grensetreff. Dynamiske pivotvendinger er et eget mål.
Begge grenser i
første treffbar er en egen kategori uten gjettet rekkefølge.

| Data | Periode | Ulik kurs | Treff % | Alltid OPP % | Valgt OPP % | Balansert % | AUC | Δ Brier | Δ loggtap | Δ Brier vending |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TRAIN | 2021 | 67693 | 50,73 | 50,21 | 75,53 | 50,62 | 0,51176 | 88 | 177 | −1809 |
| TRAIN | 2022 | 67713 | 49,78 | 49,15 | 76,31 | 50,23 | 0,50977 | 427 | 857 | −2048 |
| TRAIN | 2023 | 67525 | 50,19 | 49,65 | 79,22 | 50,40 | 0,51298 | 262 | 525 | −934 |
| TRAIN | 2024 | 67788 | 52,08 | 52,24 | 70,75 | 51,15 | 0,51753 | −456 | −913 | −1170 |
| TRAIN | Q4 2024 | 16772 | 52,74 | 51,61 | 72,02 | 52,04 | 0,52556 | −575 | −1151 | −782 |
| DEV | 2025 | 67523 | 50,26 | 52,95 | 55,60 | 49,93 | 0,50268 | 41 | 81 | −880 |
| DEV | H1 2026 | 33132 | 49,38 | 50,06 | 45,67 | 49,39 | 0,49453 | 295 | 590 | −864 |
| DEV | Q2 2026 | 16550 | 49,88 | 47,65 | 55,76 | 50,15 | 0,50837 | 33 | 67 | −1560 |
| DEV | Juni 2026 | 5493 | 49,17 | 45,99 | 60,80 | 50,04 | 0,50748 | 354 | 710 | −1902 |

I de tre forhåndsvalgte DEV-vinduene (2025, H1 2026 og Q2 2026)
tapte direkte sluttretning på både Brier og loggtap mot TRAIN-prior.
Brier for motsatt treff ble bedre i alle tre. Ingen av periodene
innfridde alle kravene til retningslæring. Mot
siste observerte M5-fortegn på felles rader i H1 2026 var resultatet
16 289 mot 16 275 riktige av 32 979. Juni ga 2 690 mot 2 724 av 5 467.
Femminuttsutstedelser overlapper. Små utslag er ikke uavhengige bevis.

**Første treff, vending og rå sluttkurs.** Gruppene nedenfor overlapper.
Årsaken til en endring kan ikke avgjøres ved å velge på realisert bane.
Begge betyr at én side kom først og den motsatte ble observert senere.

| DEV | Utstedt | Ukjent kurspar | Lik kurs | Kjent ulik | Treff etter entydig første % | Treff etter samme bar % | Treff etter begge % | Første side AUC kontroll → kandidat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2025 | 70657 | 3098 | 36 | 67523 | 50,22 | 50,68 | 50,07 | 0,4998 → 0,4995 |
| H1 2026 | 34658 | 1516 | 10 | 33132 | 49,33 | 50,00 | 49,27 | 0,5086 → 0,4999 |
| Q2 2026 | 17310 | 756 | 4 | 16550 | 49,89 | 49,63 | 50,16 | 0,5045 → 0,4969 |
| Juni 2026 | 5748 | 252 | 3 | 5493 | 49,29 | 47,26 | 49,83 | 0,5058 → 0,4834 |

Ved +60 i første halvår 2026 var 2 127 lokale M5-vinduer FLAT,
31 016 aktive og 1 515 ukjente. Ni av ti like sluttkurser var aktive.
I H1 2026 hadde åtte rader uavklart rekkefølge og kjent ulik
sluttkurs. Alle åtte endte NED. Balansert treff og AUC er da udefinert.
M5/M15/H1/H4/D1 har separate lokale tellinger i resultatet. Prognosene
er gitt ved utstedelsen. Modellen får ingen nye markedsdata ved treffet.

**Månedsvis stabilitet.** Sluttretning vant på Brier i 6 av 18 måneder,
vending i 15 av 18. 2023 på TRAIN ga 79,22 % OPP-valg mot 49,65 % faktisk.
I januar 2026 valgte modellen OPP for sjelden. I juni valgte den OPP
for ofte. Gjennomsnittlig anslått P(OPP gitt ulik) gikk bare fra
49,66 % til 50,62 %. Mange valg ligger nær grensen på 50 %.

| DEV | Ulik kurs | Faktisk OPP % | Valgt OPP % | Treff OPP % | Treff NED % | Treff % | Δ Brier | Δ Brier vending |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2025-01 | 5774 | 54,64 | 67,56 | 65,80 | 30,32 | 49,71 | −303 | −469 |
| 2025-02 | 5245 | 53,90 | 57,31 | 55,93 | 41,07 | 49,08 | 294 | −1091 |
| 2025-03 | 5566 | 55,44 | 60,33 | 64,32 | 44,64 | 55,55 | −1506 | 118 |
| 2025-04 | 5540 | 52,31 | 41,59 | 41,44 | 58,25 | 49,46 | 81 | −1171 |
| 2025-05 | 5750 | 53,01 | 48,94 | 47,24 | 49,15 | 48,14 | 1103 | −2095 |
| 2025-06 | 5536 | 50,13 | 58,36 | 57,77 | 41,04 | 49,42 | 337 | −1359 |
| 2025-07 | 6018 | 50,20 | 78,28 | 78,81 | 22,26 | 50,65 | 149 | −904 |
| 2025-08 | 5539 | 49,50 | 73,89 | 74,22 | 26,42 | 50,08 | 126 | −1791 |
| 2025-09 | 5774 | 55,61 | 52,29 | 52,69 | 48,22 | 50,71 | 2 | −468 |
| 2025-10 | 6046 | 54,27 | 35,15 | 34,07 | 63,58 | 47,57 | 865 | −366 |
| 2025-11 | 5237 | 53,27 | 46,13 | 48,82 | 56,93 | 52,61 | −678 | −485 |
| 2025-12 | 5498 | 53,07 | 46,62 | 47,22 | 54,07 | 50,44 | −108 | −490 |
| 2026-01 | 5511 | 55,53 | 32,03 | 32,61 | 68,71 | 48,67 | 531 | −1711 |
| 2026-02 | 5250 | 53,98 | 34,10 | 34,12 | 65,94 | 48,76 | 563 | 604 |
| 2026-03 | 5821 | 48,22 | 40,32 | 39,15 | 58,59 | 49,22 | 573 | 597 |
| 2026-04 | 5543 | 48,37 | 47,84 | 48,23 | 52,52 | 50,44 | −30 | −1099 |
| 2026-05 | 5514 | 48,59 | 58,71 | 58,98 | 41,55 | 50,02 | −224 | −1682 |
| 2026-06 | 5493 | 45,99 | 60,80 | 60,85 | 39,23 | 49,17 | 354 | −1902 |

**Etterkontroll av nivå mot retningsskille.** Dette er en forklaring
av de samme tallene i etterkant. Ingen ny terskel, tilpasning eller nytt
utvalg. Innen samme måned var AUC for sluttretning 0,5063 i 2025 og
0,5035 i H1 2026, vektet med antall OPP–NED-par. I H1 2026 bidro
skillet innen måned med +258 milliondeler og nivåforskjeller mellom
måneder med −443. Samlet forskjell i gjennomsnittlig P(OPP) mellom
faktiske OPP og NED var −185 milliondeler. Beregnet ved å dele total
kovarians i bidrag innen og mellom måneder, begge delt på variansen
til fasiten. Nivåbidraget er undersøkt i POST_HIT_LEVEL ovenfor.

<details>
<summary>Retning gjennom første time på gjenbrukt DEV</summary>

| Fra | Til | AUC 2025 | Δ Brier 2025 | AUC H1 2026 | Δ Brier H1 2026 |
|---|---|---:|---:|---:|---:|
| Utstedelse | +5 | 0,50568 | 127 | 0,50859 | −93 |
| +5 | +10 | 0,50120 | 112 | 0,50284 | 4 |
| +5 | +15 | 0,50039 | 85 | 0,50383 | −4 |
| +5 | +20 | 0,49794 | 172 | 0,50177 | 37 |
| +5 | +25 | 0,49893 | 87 | 0,49928 | 21 |
| +5 | +30 | 0,50023 | 36 | 0,50100 | −22 |
| +5 | +35 | 0,50067 | −78 | 0,49791 | 62 |
| +5 | +40 | 0,50104 | −107 | 0,49915 | 73 |
| +5 | +45 | 0,50207 | −23 | 0,49786 | 113 |
| +5 | +50 | 0,50088 | 147 | 0,49932 | 165 |
| +5 | +55 | 0,50190 | −208 | 0,49534 | 243 |
| +5 | +60 | 0,50268 | 41 | 0,49453 | 295 |

</details>

**Sporbarhet.** [Skåringskode](gx1/audit/native_m5_post_hit_score_v1.py)
og [regresjonstester](tests/test_native_m5_post_hit_score_v1.py).
Kilde `21fc52e0e2`, terminal `0a5cc87aef9c`, resultat
`ccb462088f58`, 1 773,5 s. Alle 3 044 sekvenskall er gjennomført.
Ingen vektoppdatering. Sluttilstanden `51c90cd4776c` med AdamW og
tilfeldige generatorer stemte før og etter. 90 tester før første
forsøk og 70 fokuserte etter rettelsen, med overlapp. 1 116 numeriske
etterkontroller. SOURCE og FINAL verifisert med 286 og 10 medlemmer
på samme disk. Se `paired_path_goal.evidence.post_hit_score_002`.
Første avbrudd og treningskontroller er beskrevet nedenfor.

### Tidligere kontroll av parvis rangering

**PAIR_RANK 001 er fullført og forbrukt.** Forkast det parvise
tilleggstapet. De tolv utvalgene fra 2023 ga 2 790 rader med motpart
av 2 818 sammenlignbare. Vi fant 93 032 OPP–NED-par med samme treffminutt
innen samme batch. Parene deler rader. Begge startmodeller, alle
kontrollresultater og kompaktmodellen stemte med referansen.

[Kontrollen](gx1/audit/native_m5_passage_pair_rank_v1.py) gjaldt
sekvensmodellens første foreslåtte endring fra samme INITIAL beregnet
på 2021–2023. Tallene er gjennomsnitt over tolv separate beregninger.
AUC sammenligner endringen i P(OPP) innen samme måned og treffminutt.
Skille og Brier er endringstakt i milliondeler ved INITIAL. Positiv
Brier betyr økende tap. Ingen ny modell ble trent.

| Senere TRAIN | Rader | AUC før → med tillegg | Skille før → med tillegg | Brier før → med tillegg |
|---|---:|---:|---:|---:|
| 2024 | 64 831 | 0,500601 → 0,500303 | 0,519 → 0,173 | +1,146 → +0,753 |
| Q4 | 15 992 | 0,501476 → 0,501053 | 1,360 → 1,094 | +0,419 → +0,118 |

Tillegget dempet nivåbevegelsen. Rangering og skille ble svakere.
Trefftid og samlet tap gikk mindre ned enn med originalen.
Ingen av 13 kontroller besto for året eller Q4, heller ikke når ett
utvalg ble utelatt. 160 tester og 2 902 numeriske etterkontroller
besto, største regneavvik 1,12 × 10⁻¹⁶ eller mindre. Ingen tilgang til
DEV-rader eller TEST. Kilde `6720126e4`, terminal `5cae69db0daf`,
resultat `b8983d5da2e2`, SOURCE og FINAL verifisert med 270 og 10
medlemmer på samme disk. Se `paired_path_goal.evidence.passage_pair_rank`.

### Kvalifisering og gjennomføring av første epoke

**Kandidat for læring etter første treff.** [Utgangslaget](gx1/models/native_m5_post_hit_v1.py)
beholder tapsleddet for første treff. Kandidaten lærer i tillegg tidspunkt
for neste treff på motsatt grense etter entydig første side, og fortegn
på sluttendring ved alle 288 femminuttspunkter. +5 sammenlignes med
utstedelsen. Alle senere punkter sammenlignes med +5. Nominelt tap deler
på 256 rader også for korte batcher. Sluttleddet deles også på 288, så
manglende svar øker aldri vekten til andre sluttkurser.

Et hull avslutter uavklart rekkefølge. To observerte priser kan likevel gi
kjent sluttretning. Samtidige grensepasseringer gir ingen gjettet rekkefølge.
Eksakt lik kurs skilles fra ukjent. Lokal FLAT og dynamisk pivotvending
er egne oppgaver. En motsatt grensepassering beskriver én type vending.
[Tilbakeføring av signal](tests/test_native_m5_post_hit_v1.py) er kontrollert
med syntetiske forløp gjennom begge modeller og alle fem tidsrammer.

**[POST_HIT_INITIAL 001](gx1/audit/native_m5_post_hit_run_v1.py) er fullført og forbrukt.**
Begge modeller gjenga første prognose gjennom 1 109 batcher og 283 363
TRAIN-rader hver. Alle fire kontroller av skjulte sekvenstilstander stemte.
48 separate gradientnormer på de to utgangslagene var positive og endelige
i første og siste batch hvert år, tre tapsledd per modell. Alle 12 årssummer
stemte med uavhengig regning innen 1,17 × 10⁻¹⁰. Ingen vektoppdatering.

Fra +5 til +60 var 136 211 sluttkurser høyere, 134 508 lavere og 232 like.
12 412 manglet én eller begge priser. På samme TRAIN-grunnlag ble OPP
etterfulgt av NED innen +60 på 71 315 rader og NED etterfulgt av OPP på
72 180 rader. Dette er grensepasseringer. Ved +1380 til +1440 gjensto
ingen observerte risikoceller for det andre treffet. Sluttpriser over et
hull kan gi retning. De kan ikke dokumentere rekkefølgen på veien.

Kilde `ff7fd302a`, terminal `fdc10b590da6`, resultat `ac9ca25ded56`.
112 fokuserte tester. Kjøretid 686,2 s. SOURCE og FINAL verifisert
med 281 og 10 medlemmer på samme disk. Se `paired_path_goal.evidence.post_hit_initial`.
Ingen DEV-skåring, TEST eller dokumentert økonomisk merverdi.

**[PWARM og PCOLD](gx1/audit/native_m5_post_hit_training_v1.py) er fullført og forbrukt.**
På Windows-oppstart 109 trente vi fire steg på 967 TRAIN-rader per
variant. Besøk 275–278 brukte lokal AdamW-teller 1–4. Etter to steg
lagret og leste vi tilbake alle fire modeller, AdamW og tilfeldig tilstand.
Etter ny fysisk oppstart 110 ga 199 rader fra 2021 og 256 fra 2022
identiske steg, tap og bitlik sluttilstand `7396deaea5af`.
Begge nye tap ga hvert sitt målbare signal til alle åtte lokale og åtte
flertidsrammefamilier og kompaktmodellen. Minste av 34 normer på de
første 32 radene i steg tre var 2,37 × 10⁻⁸. Ingen av vektene videreføres.

Aktivt Windows-vedlikehold stengte to vertskontroller før kald omstart.
Full ny kontroll besto etter at prosessene avsluttet. Kilde `3009bdf11`,
terminaler `bd8cbff8a483` og `be4a9707b555`. 66 fokuserte tester.
Kilde og resultater er verifisert på samme disk. Se `post_hit_pwarm` og
`post_hit_pcold` i `paired_path_goal.evidence`. Prediksjonsnytte gjenstår.

**[Den første hele epoken](gx1/audit/native_m5_post_hit_epoch_v1.py) er fullført og forbrukt.**
På Windows-oppstart 111 fikk original og kandidat de samme 283 363
TRAIN-radene én gang hver, med identisk start og tilfeldige masker.
Kompaktmodell og sekvensmodell fikk 1 109 steg hver i begge varianter.
Alle 4 436 oppdateringer og alle fire sluttbatchene er kontrollert.
Det minste antallet observerte celler i en batch var 44 for første treff,
273 for motsatt treff og 378 for sluttkurs. Alle fire årssjekkpunkter er
lest tilbake i trening og uavhengig etterpå. Kun steg 1 109 kan vurderes.
Sluttilstand `51c90cd4776c`. Ingen videre trening.

126 tester besto. Kilde `47174cf804`, terminal `1bdf1ebf2773`,
resultat `ce0e986378a0`. Kjøretid 14 206 s, derav 13 943 s på stegene.
SOURCE og FINAL har 284 og 14 verifiserte medlemmer på samme disk.
Se `paired_path_goal.evidence.post_hit_pepoch`. Begge treningsporter
er stengt. Fryst resultat står øverst i overleveringen.

**Vurdering fastsatt før trening.** Bruk sluttmodellen. Vis TRAIN per år og
nyere gjenbrukt DEV separat for 2025, første halvår 2026, andre kvartal
og juni samt måned for måned. Primærmålet er sekvensmodellens retning
fra +5 til +60 ved kjent ulik sluttkurs. Sammenlign Brier, loggtap,
AUC, balansert treff, treff på begge sider og OPP-skjevhet med TRAIN-prior
og relevante referanser. Se også første treff mot kontrollen, sannsynlighet
for begge vendinger mot INITIAL, lik og manglende kurs og sluttretning
etter tvetydig treff. Se `evaluation()` i treningskoden. Ingen automatisk
oppskalering eller tilgang til TEST.

**Fryst [evaluering](gx1/audit/native_m5_post_hit_score_v1.py).**
Kun siste sjekkpunkt. Én gjennomgang av 283 363 TRAIN og 105 315
gjenbrukte DEV-rader per variant. Ingen tilpasning. 3 044 sekvenskall,
én kontroll og én kandidat per batch. Modell, AdamW og tilfeldig tilstand
var bitlike før og etter. Sammenlign samme utfall med INITIAL.
Lokalt aktivitetsmål ved +60 beregnes separat fra sluttretning på alle
fem tidsrammer etter den eksisterende native måldefinisjonen. Et kjent
motsatt treff bevares ved senere hull. Uavklart rekkefølge sensureres.
Målingene kan ikke bekrefte netto etter handelskostnader.

**Evaluering 001 avbrutt før innlasting.** Første plan manglet
`first_later_issue_ns`. Terminal `51d04e84eeb6`, ingen modellprognoser.
Kilde og avbrudd er arkivert. Avbruddskvitteringen manglet felt for
uendret kilde. Status er rettet fra sann til ukjent for dette forsøket.
Plan 002 bandt samme steg 1 109, utfall og vurdering. Planbyggeren
gjenskapte TRAIN-referansen og kontrollerte skillet mot 2025 før admisjon.

**Hva modellen får tilbakemelding på.** Første treff innen +60 var
entydig for 260 513 utstedelser i hele TRAIN. Av disse var 234 628
avgjort ved +15. En uavhengig beregning fra utfallstallene gjenga
starttapet for begge modeller i alle fire år med avvik under 10⁻⁷ per
årssum. +10 og +15 til sammen sto for 88,74 % av starttapet. Dette
er andel av tapet før trening. Gradientstyrken kan fordele seg annerledes.

[Ny test](tests/test_native_m5_passage_close_agreement_v1.py) holder
første treff ved +15 fast og endrer bare sluttkursen ved +60. Både ved
første OPP og første NED ga motsatte sluttretninger identisk tap og
identiske gradienter for vekter og bias i utgangslaget. 45 tester besto.
På [sammenlignbare TRAIN-rader i 2024](#close_windows-001-fullført--første-side-og-sluttretning-i-2024)
var retningene ulike i 20 465 av 54 142 tilfeller. I 19 557 av disse
ble begge grensene truffet. Dette er observerte prisforløp.
På det bredere utvalget etter avstandskravet i 2024 hadde 58 774
en kjent sluttretning ulik null, derav 4 258 uten entydig første treff.

**Beslutning.** Motsatte sluttretninger gir ulike gradienter i kandidaten.
Endre én mekanisme om gangen. Frys mål og sammenligningsgrunnlag
før trening. Start fra sammenlignbar INITIAL når kvalifiseringen er
bestått. Steg 80 er en separat kontroll. Vurder én hel epoke før
videre trening. Ingen trening startet ved den fryste kvalifiseringen.

### Nylig markedsretning fra 2024 – ingen påvist edge

**Prioriter markedet modellen skal virke i nå.** Siste skårede
førstepasseringsutstedelse i det kontrollerte grunnlaget er 29. juni 2026
kl. 23.55 UTC. Siste modning er 30. juni kl. 23.55 UTC, 172 døgn før
gjennomgangen. Siste utstedelse er 173 døgn gammel. Ingen påstand om
markedet i desember. Behold TEST forseglet. Lokale TRAIN-forsøk og
nye målinger på gjenbrukt DEV kvalifiseres og kjøres automatisk.

**Status for det nyeste markedet.** Ved +60 falt kompaktmodellens
andel OPP-valg fra 70,80 % i 2025 til 41,15 % i første halvår 2026.
Andelen faktisk OPP falt fra 50,17 % til 49,68 %. Balansert treff i
siste vindu var 49,87 %. Hverken årsaken til endringen eller en
fordel etter kostnader er påvist. Se [månedlig rapportering](#månedstall-ved-steg-80).

**CLOSE_SIGN og CLOSE_ACTIVITY er fullført.** I Q4 hadde kompakt
AUC 0,49752 og sekvens 0,47999 for sluttretning innen samme måned
og siste M5-retning. Oppdeling etter siste M5-spenn holdt ikke i
desember. [Endringen fra oktober til desember](#markedsskiftet-fra-oktober-til-desember-2024)
viser hvorfor andelen første treff og andelen ved slutt må følges
separat. Begge avspillingene er forbrukt.
[Oppdateringen ved +10](#after_ten-001-fullført--forkast-tillegg-fra-første-treffbar)
ga høyere tap for den gjenstående bevegelsen. Ingen aktiv jobb.

**Samme steg 80, første side ved +60 minutter.** Terskel 0,5 M5-ATR fra
ankeret ved +5. Kun entydige treff med kjent, ikke-null siste M5-bevegelse.
OPP-valg gjelder dette utvalget. Balansert treff er gjennomsnittet av
treffandelene på faktiske OPP og faktiske NED. Et likt signal får ingen treff.

| Periode | Felles rader | Faktisk OPP | Kompakt valgte OPP | Balansert kompakt | Balansert sekvens |
|---|---:|---:|---:|---:|---:|
| 2024 TRAIN uten direkte vektoppdatering | 62 015 | 50,60 % | 65,72 % | 50,11 % | 50,00 % |
| 2025 gjenbrukt DEV | 64 622 | 50,17 % | 70,80 % | 50,05 % | 50,00 % |
| Januar–juni 2026 gjenbrukt DEV | 31 842 | 49,68 % | 41,15 % | 49,87 % | 50,00 % |

2024 deler normalisering og kan dele vinduer med trente rader. Sekvensen
valgte alltid OPP. Fra 2025 til første halvår 2026 falt andelen OPP-valg
for kompakt med 29,65 prosentpoeng. Faktisk OPP falt 0,49 prosentpoeng.
På alle sju rapporterte horisonter fra 10 til 60 minutter gikk balansert
treff for kompakt fra over til under 50 %. Horisontene overlapper.
Dette påviser ustabile valg, uten å fastslå årsaken eller lønnsomhet.

[Rapporteringen](gx1/audit/native_m5_first_passage_training_v1.py) viser
nå treff på begge sider, balansert treff og andel OPP-valg i hver periode.
Mangler én retning, er balansert treff ukjent. Vi gjenskapte 44 entydige
tabeller fra lagrede antall og kontrollerte dem mot en uavhengig beregning,
TRAIN-metrikken og syntetiske tester. Gamle felt beholdt verdiene.
150 fokuserte tester besto. Se `paired_path_goal.evidence.passage_recent_windows`.

### Retningsvalg i det nyeste tilgjengelige markedet

Samme steg 80 og samme +60-utvalg som i tabellen over. Forskjellen
viser observert andel OPP etter et OPP-valg minus etter et NED-valg
fra kompaktmodellen. Den sier hvor godt de to valgene skilte utfallene.
Sekvensen valgte bare OPP, så forskjellen kan ikke måles for den.

| Periode | OPP etter OPP | OPP etter NED | Forskjell i prosentpoeng |
|---|---:|---:|---:|
| 2024 TRAIN uten direkte oppdatering | 20 657 / 40 759 | 10 722 / 21 256 | +0,239 |
| 2025 gjenbrukt DEV | 22 971 / 45 755 | 9 449 / 18 867 | +0,122 |
| Januar–juni 2026 gjenbrukt DEV | 6 489 / 13 103 | 9 331 / 18 739 | −0,272 |

Fortegnet snudde på alle sju overlappende horisonter. I første halvår
2026 ved +60 ga kompakt 15 897 riktige, mot 15 650 for videreføring,
15 820 for alltid OPP og 16 022 for alltid NED. Sammenligningen gir
ingen hjemmel for å velge referanse i ettertid eller snu signalet.
Tallene omfatter entydige første treff. De måler ikke sluttkurs eller netto.

### Fallet i OPP-valg fra 2025 til første halvår 2026

Kompakt ved steg 80 ga 70,80 % OPP i 2025 og 41,15 % i første halvår
2026 på entydige treff ved +60 med kjent siste M5-retning. Andelen
faktisk OPP var 50,17 % og 49,68 %. Endringen i sammensetning etter
første trefftid og side kan forklare lite av fallet på 29,65 prosentpoeng.

Vi delte utfallene i 11 trefftidspunkter med to sider. Ved faste
OPP-valgrater i gruppene og kjent samlet valgrate i 2025 kunne første
halvår 2026 ligge mellom 69,68 og 71,59 %. Det gjenstår minst 28,53
prosentpoeng. Vi lot den ene nye OPP-observasjonen ved nøyaktig +60
få vilkårlig valg siden 2025 manglet slike treff. Modelltallene gjelder
hver horisont for seg. Bare kumulative utfall ble differensiert.
Beregningen bruker fasit i ettertid og sier ingenting om årsak eller
statistisk sikkerhet.

**Selv med alle utelatte rader** ville det gjenstå minst 18,82
prosentpoeng ved +60. Laveste mulige andel på hele 2025 er
45 755 / 70 657. Høyeste mulige i første halvår 2026 er
(13 103 + 2 816) / 34 658. Dette er yttergrenser som til og med
tillater tenkte valg der kalenderen stengte for prognoser.
Grensene er adskilt ved +15 til +60, men overlapper ved +10.
Gjenbrukte DEV-tellinger, ingen ny skåring eller uavhengig bekreftelse.

[Rapporteringen](gx1/audit/native_m5_first_passage_training_v1.py)
teller nå valg, likhet, gjennomsnitt og spredning i betinget P(OPP)
på alle rader med gyldig utstedelsesklokke før utfallsfilteret.
`issued_side` skiller ukjent framtid fra stengt kalender og inkluderer
rader med lik siste pris. Gamle rapporter mangler denne målingen.
109 tester besto, 693 tidligere felt ble gjenskapt og 168 nye
ble kontrollert på syntetiske data innen 1,2 × 10⁻¹⁶.
Se `paired_path_goal.evidence.passage_recent_vote_mix`.

### Små sannsynlighetsendringer ga store utslag i OPP-valg i 2024

Fryst steg 80 ved +60. Tabellen viser kompaktmodellen på 2024 TRAIN
uten direkte oppdatering. Første sannsynlighet gjelder alle gyldige
utstedelser. De øvrige feltene gjelder entydige treff med kjent,
ikke-null siste M5-retning. Siste kolonne er standardavvik i prosentpoeng.

| Måned | P(OPP) utstedt | P(OPP) i utvalget | Valgte OPP | Faktisk OPP | Spredning |
|---|---:|---:|---:|---:|---:|
| Oktober | 50,172 % | 50,174 % | 95,03 % | 51,03 % | 0,103 |
| November | 50,024 % | 50,023 % | 63,04 % | 49,76 % | 0,160 |
| Desember | 49,936 % | 49,937 % | 33,06 % | 50,35 % | 0,139 |

I utvalget falt gjennomsnittet 0,237 prosentpoeng og OPP-valgene
61,97 prosentpoeng. Gjennomsnittet falt omtrent like mye ved faktisk
OPP (0,240) og NED (0,234). Desember hadde 49,52 % balansert treff.
Sekvensen valgte OPP på alle 62 015 sammenlignbare rader i 2024.

Minst 60 195 av disse radene må ha hatt kompakt P(OPP) mellom 49 og
51 %. Dette er en nedre grense fra gjennomsnittlig kvadrert avstand
til 0,5. Hver prognose utenfor bidrar med minst 0,0001. Vi gjenskapte
andre moment fra Brier og klassevise gjennomsnitt og kontrollerte
variansen mot månedlige bidrag. 276 tallkontroller innen 1,2 × 10⁻¹⁶.
Dette illustrerer en mulig forklaring på ustabile valg. Sannsynlighetene
for 2025 og 2026 kan ikke utledes fra disse tallene. Ingen ny terskel.
Se `paired_path_goal.evidence.passage_recent_probability_spread`.

### Hvor endret kompaktmodellens anslag seg i fjerde kvartal 2024?

Vi fordelte endringen i utstedt P(OPP) ved +60 på alle fem tidsrammer.
De 16 766 gyldige utstedelsene omfatter også ukjente og tvetydige
utfall. Bidragene er prosentpoeng, med modellens beregnede trefftid
og aktivering holdt fast. Summen inkluderer prior, konstantledd og
avrunding. Alle 2 947 felt inngår nøyaktig én gang.

| Fra – til | M5 | M15 | H1 | H4 | D1 | Samlet |
|---|---:|---:|---:|---:|---:|---:|
| Okt. – nov. | +0,0026 | −0,0196 | +0,0175 | −0,0902 | −0,0586 | −0,1481 |
| Nov. – des. | −0,0007 | −0,0168 | −0,0544 | −0,0128 | −0,0029 | −0,0879 |
| Okt. – des. | +0,0019 | −0,0364 | −0,0369 | −0,1030 | −0,0614 | −0,2359 |

H4 og D1 sto for 69,7 % av nettoendringen. Fra oktober til november
sto de sammen for litt mer enn hele fallet fordi andre bidrag trakk
motsatt vei. Fra november til desember var andelen 17,8 %. H1 bidro
mest da. Lagrede månedstall skiller ikke siste D1-verdi fra D1-historikk.

Et kunstig bytte av M5-feltene med verdier 4 096 TRAIN-rader tilbake
ga omtrent samme fall (0,2375 prosentpoeng). I Q4 endret det 2 287
utstedte valg. På 15 294 sammenlignbare rader ga det 25 flere riktige,
men AUC innen måned falt fra 0,50030 til 0,49271 og Brier ble svakere.
Ingen bevis for å endre M5. Bidrag til sannsynlighetsnivået fastslår
verken årsak eller nytte. 83 tallkontroller innen 1,6 × 10⁻¹⁶.
Se `paired_path_goal.evidence.passage_recent_timeframes`.

**D1-bytte gir heller ingen stabil forbedring.** Den tidligere
kontrollen byttet bare de 548 D1-feltene mot verdier 4 096 TRAIN-rader
tidligere. Vi gjenskapte de opprinnelige bidragene for alle fem
tidsrammer og de 12 månedene. Fallet i utstedt P(OPP) fra oktober
til desember ble redusert med 5,51 %. Dette kunstige byttet kan
ikke brukes til å fastslå årsak.

| 2024 | AUC opprinnelig | AUC med D1-bytte | Balansert treff før | Etter |
|---|---:|---:|---:|---:|
| Året | 0,49616 | 0,49783 | 50,11 % | 50,13 % |
| Q4 | 0,50030 | 0,50111 | 49,99 % | 50,13 % |
| Oktober | 0,50260 | 0,50342 | 50,01 % | 50,20 % |
| November | 0,50672 | 0,50994 | 49,94 % | 50,10 % |
| Desember | 0,49038 | 0,48859 | 49,52 % | 49,66 % |

I desember gikk riktige OPP fra 787 til 808 og riktige NED fra
1 583 til 1 569. Brier ble litt bedre i alle vinduene. AUC falt i
den siste måneden. Behold opprinnelig D1. 122 tallkontroller innen
1,6 × 10⁻¹⁶. Se `paired_path_goal.evidence.passage_recent_d1`.

### Månedstall ved steg 80

Første entydige treff innen +60 med kjent siste M5-retning. Bortsett
fra siste kolonne gjelder modellverdiene kompaktmodellen. Treff OPP
og NED måles blant tilfellene med den faktiske retningen. P(OPP) er
gjennomsnittlig betinget sannsynlighet. Balansert treff gir lik vekt til
de to retningene. Alle månedene er gjenbrukt DEV.

| Måned | Rader | Faktisk OPP | Valgte OPP | P(OPP) | Treff OPP | Treff NED | Balansert | AUC | AUC sekvens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026-01 | 5 245 | 51,23 % | 90,64 % | 50,19 % | 90,58 % | 9,30 % | 49,94 % | 0,49038 | 0,50319 |
| 2026-02 | 5 035 | 49,83 % | 69,53 % | 50,05 % | 68,63 % | 29,57 % | 49,10 % | 0,48687 | 0,50271 |
| 2026-03 | 5 606 | 48,86 % | 30,84 % | 49,87 % | 30,27 % | 68,61 % | 49,44 % | 0,49326 | 0,51805 |
| 2026-04 | 5 330 | 50,45 % | 23,02 % | 49,87 % | 22,35 % | 76,30 % | 49,32 % | 0,48472 | 0,49337 |
| 2026-05 | 5 327 | 48,75 % | 18,64 % | 49,82 % | 17,91 % | 80,66 % | 49,28 % | 0,49918 | 0,49304 |
| 2026-06 | 5 299 | 49,05 % | 16,97 % | 49,82 % | 16,85 % | 82,93 % | 49,89 % | 0,49848 | 0,50008 |

Fra januar til juni falt P(OPP) med 0,377 prosentpoeng og OPP-valgene
med 73,67 prosentpoeng. Før utfallsfilteret falt OPP-valgene fra
5 222 av 5 756 til 965 av 5 742. Skiftet er allerede synlig ved
utstedelse. Små endringer rundt 50 % gir store utslag i valgt retning.

Sammenlignet innen samme måned og vektet etter antall OPP–NED-par
falt kompakt AUC fra 0,49837 i 2025 til 0,49226 i første halvår 2026.
Sekvensen fikk 0,50240 og 0,50201, men valgte bare OPP. I andre
kvartal fikk den 0,49548. Begge hadde høyere Brier og loggtap enn
TRAIN-referansen i halvåret. I juni alene hadde kompakt lavere Brier
(0,249980 mot 0,249999) og traff 2 677 av 5 299 mot 2 700 ved alltid
NED. Vi har ingen påvist retningsfordel eller utførbar netto.

[RECENT](gx1/audit/native_m5_passage_recent_v1.py) brukte 105 315
utstedelser og 413 batcher per modell. Alle 42 tabeller stemte med
opprinnelige felt. Ingen endrede valg ved eksakte odds. Vi kontrollerte
378 månedsgrupper og gjorde 2 604 numeriske etterkontroller med største
avvik under 2 × 10⁻¹⁶. 177 tester besto og alle ni filene ble brukt.
273,17 sekunder. Maks 61 °C GPU, 68 °C minne, 192,98 W og 1 614 MiB.
Kilde `ccadc3814`, terminal `95c1dbf2a80f`, resultat `3eeb9b8156d7`.
SOURCE og FINAL er verifisert på samme disk med 268 og 10 medlemmer.
Ingen trening, TEST, handel, utrulling eller uavhengig bekreftelse.

### Kontroll av månedsrapporten

[Rapporteringen](gx1/audit/native_m5_first_passage_training_v1.py)
gjenbruker samme prognoser ved 10, 15, 20, 25, 30, 45 og 60 minutter.
`by_issue_month` følger UTC-måneden ved utstedelse. Den skiller alle
gyldige prognoser fra entydige første treff med kjent siste M5-retning.
Rapporten viser OPP- og NED-treff, balansert treff, Brier, loggtap,
gjennomsnittlig sannsynlighet, nivåavvik, AUC og retningsskille.
Tomme måneder vises. Når én side mangler, står balansert treff og
AUC som ukjent. Siste horisont angir beregnet sluttid for prognosen
og bekrefter i seg selv ingen observert eller omsettelig pris.

35 fokuserte tester besto. I 126 syntetiske månedsvinduer stemte
3 276 verdier mot en separat beregning. Alle 861 tidligere rapportfelt
ble gjenskapt. Største tallavvik var under 4,5 × 10⁻¹⁶. Ingen ny
markedsmåling. Se `paired_path_goal.evidence.passage_recent_reporting`.

**Kildene til den fullførte målingen av steg 80.**
De 2 483 registrerte feltene i EXTEND-kontrollpunktet inneholder ingen
individuelle DEV-prognoser. Det gamle startpunktet er steg 32.
Gjenbruk ferdig steg 80 fra resultatet med opprinnelig tilstand og
verifiser identisk kontrollsum før og etter målingen. Ingen fortsettelse
av treningen. Se `paired_path_goal.evidence.passage_recent_readout_spec`.

Ni filreferanser kontrollert i metadata. 70 657 utstedelser i 2025 og
34 658 i januar–juni 2026 tilsvarer 413 batcher per modell. Alle 14
tidligere utvalg stemte. Vi gjenskapte 252 rapportverdier på syntetiske
data. Den senere målingen gjenskapte også de historiske valgene før retting
for avrundede like odds.

**Rettet før ny avspilling.** Et syntetisk første OPP-treff kunne
flyttes fra minutt 35 til 40 uten å endre årstallene eller de sju
rapporterte horisontene. [Kontrollen](gx1/audit/native_m5_first_passage_training_v1.py)
sammenligner nå ti felt på hvert av 287 tidspunkt fra minutt 10 til
1 440 før beregning av prognoser for perioden. Likhet i tellinger
beviser fortsatt ikke at hver rad er identisk.

Ved avspilling må `later` få de opprinnelige perioderapportene som
`original_dev`. Gamle valg fra summerte sannsynligheter gjenskapes
separat fra dagens behandling av like odds. Avvik i 2025 stopper
kontrollen før 2026. 59 fokuserte tester besto. På syntetiske data
gjenskapte vi 358 verdier fra opprinnelig beregningskode og avviste
179 enkeltendringer i én årsrapport. Ingen ny lesing av markedsrader
eller vekter. Se `paired_path_goal.evidence.passage_recent_replay_checks`.

**Gjenoppretting før datalesing.** En syntetisk modell med feil vekter
nådde det simulerte datakallet. Nå avvises den før kallet. Ved fryst
rapportering må `long_result` peke på det gamle resultatet. Behold
opprinnelig `trajectory` og send også `restored_opts` til `later`.
Kontroller vekter, AdamW og tilfeldighetstilstand ved start og slutt.
EXTEND trente fra steg 32 til 80 og skal ikke kjøres på nytt.

44 fokuserte tester besto. En syntetisk gjennomgang dekket 42 tabeller
og 378 kombinasjoner av måned, horisont og modell eller referanse.
RECENT bekreftet deretter fysisk gjenoppretting og månedstall
på de ni bundne filene.
Se `paired_path_goal.evidence.passage_recent_restore_checks`.

### 2024 kvartal for kvartal ved steg 80

De to første AUC-kolonnene
sammenligner innen samme måned på felles rader uten direkte oppdatering.
De to siste krever også avstand på mer enn 288 kildeposisjoner fra
oppdateringsradene og sammenligner innen samme UTC-dag og med samme
siste bevegelsesretning. Alle AUC er vektet etter antall sammenlignbare
par. K er kompakt, S er sekvens.

| 2024 | Rader | K måned | S måned | Rader etter avstandskrav | K dag | S dag |
|---|---:|---:|---:|---:|---:|---:|
| Q1 | 15 187 | 0,491241 | 0,502542 | 13 861 | 0,478935 | 0,504184 |
| Q2 | 15 680 | 0,503165 | 0,505015 | 14 094 | 0,487151 | 0,504627 |
| Q3 | 15 854 | 0,489944 | 0,500899 | 14 279 | 0,483183 | 0,493333 |
| Q4 | 15 294 | 0,500303 | 0,495189 | 13 960 | 0,492829 | 0,493126 |

I Q4 var Brier og loggtap for retning høyere enn med gjennomsnittlig
utstedt sannsynlighet fra forrige måned for begge modeller. Sekvensen
var svakere på begge tap og hadde AUC under 0,5 også når én av de tre
månedene ble holdt ute av målingen. For kompakt snudde resultatet uten
desember. Referansene var uendret ved hver utelatelse. Samme TRAIN
og normalisering. Dette er diagnostikk med gjenbrukte data.

**Rangering mot tidligere prognoser ved steg 80.** Samme Q3 og Q4
etter avstandskravet ovenfor. Vi delte AUC minus 0,5 i bidrag fra
senere og tidligere utfall i hvert par. Samme metode som PAST_RANK
med felles startandel. Ved minst én time mellom utstedelsene hadde
kompakt et positivt bidrag fra senere utfall i begge kvartaler.
For sekvens var begge bidrag negative i begge kvartaler.
Oppdelingen beskriver sammenheng, uten å påvise årsak.

| Periode | Modell | AUC minst én time | Senere bidrag | Tidligere bidrag | Positive siste retninger | Positive tidsplasseringer |
|---|---|---:|---:|---:|---:|---:|
| Q3 | Kompakt | 0,484018 | +0,001182 | −0,017163 | 1 av 2 | 5 av 12 |
| Q3 | Sekvens | 0,493575 | −0,000633 | −0,005792 | 0 av 2 | 7 av 12 |
| Q4 | Kompakt | 0,495963 | +0,004906 | −0,008943 | 1 av 2 | 7 av 12 |
| Q4 | Sekvens | 0,492908 | −0,001095 | −0,005997 | 1 av 2 | 5 av 12 |

De to siste kolonnene bruker hver prognoses rang mot egne prognoser
fra minst én time tidligere samme UTC-dag, med samme siste M5-retning.
Tidligere prognoser inngikk uavhengig av utfall. 13 504 entydige utfall
med historikk i Q3 og 13 193 i Q4. Krev både positiv sammenheng
med utfallet relativt til startandelen og høyere gjennomsnittlig rang
ved OPP enn NED. For kompakt i Q4 var forskjellen −0,0171 etter
siste oppgang og +0,0451 etter siste nedgang. Ingen stabil forbedring.
Begge modeller forkastes som grunnlag for denne justeringen. Vi brukte
bare lagrede TRAIN-tall, gjenskapte 94 grupper og kontrollerte 140
resultater med største avvik under 5 × 10⁻¹⁷. Se
`paired_path_goal.evidence.passage_recent_past_rank`.

**Målegrense for DEV.** Historiske `brier` og `mean_probability` i
EXTEND gjelder treff på en av barrierene, også ved tvetydig side.
Fra de gamle tellingene kan vi ikke gjenskape retningens Brier, loggtap
eller AUC i 2025–2026. [Rapporteringen](gx1/audit/native_m5_first_passage_training_v1.py)
beholder disse feltene og skiller nå eksplisitt `any_hit` fra
`conditional_side`. Det siste måler sannsynligheten for OPP blant entydige
treff på felles grunnlag, avviket fra faktisk OPP-andel, Brier, loggtap,
AUC og retningsskille. Faste odds beholder eksakte likheter i rangeringen.
Ingen ny tilgang til markedsrader, vekter, DEV eller TEST i denne kontrollen.

176 tester besto. På syntetiske data ble 252 tidligere felt gjenskapt
og 147 nye målinger kontrollert direkte. 40 periodeberegninger og 20
AUC-verdier ble verifisert med opprinnelige beregningsfunksjoner.
Se `paired_path_goal.evidence.passage_recent_direction`.

**Forkastet forslag om å trene bare på de 80 nyeste batchene.**
Første sammenligning viste 59 % og 60 % mindre avvik fra øvrige 2024-rader.
De lå hovedsakelig tidligere i tid. I kontrollen mot senere rader ble begge
avvik større. Prioriter fortsatt resultater i det nyeste markedet.

Vi brukte bare lagrede TRAIN-tellinger. Hver sammenligning brukte to
utvalg på 20 480 utstedelser. Referansen beholdt de 68 opprinnelige
batchene fra 2021–2023 og fordelte 12 over tilgjengelig 2024-historikk
med opprinnelig regel. Alternativet brukte de 80 siste hele batchene
før hvert skille. To utelatte batcher ga minst 2 565 minutter mellom
siste utstedelse i utvalget og første senere rad, mot 1 440 minutters
maksimal målhorisont. Fem separate blokker à 8 192 senere utstedelser
dekket 40 960 rader i 2024. Vinduene har felles historikk og overlapper
i treningsgrunnlaget. Tidligere utfall kan inngå ved senere skiller.

| Gjennomsnittlig absolutt avvik ved INITIAL × 1 000 | Referanse | Nyeste 80 | Lavest med nyeste |
|---|---:|---:|---:|
| OPP-nivå | 6,158 | 7,467 | 2 av 5 |
| Videreføring av siste M5-bevegelse | 5,849 | 7,730 | 1 av 5 |

Dette gjelder to deriverte per utstedelse ved +1 440. Startandelen OPP ble
beregnet fra modne utfall før hvert skille. Avvikene økte 21,26 % og
32,16 %. Begge økte også i siste blokk. Alle 164 mulige plasseringer
samlet ga samme konklusjon, med overlapp. Ved +60 må gjennomsnittsavviket
også være større for begge mål over de fem blokkene, selv ved ugunstigste
plassering av de sene treffene. For siste blokk alene er videreføring
ved +60 uavklart. Ingen ny prediksjon, måling av treffsikkerhet eller netto.

**Ikke gjenbruk steg 80 til å skåre bakover.** Normalisering og startprior
brukte alle 283 363 TRAIN-radene til og med 2024. Etter siste hele batch
er det bare 31 rader igjen, og 512 av de gamle kontrollradene ville
inngå i det foreslåtte utvalget. Et forsøk med tidligere tidsgrense
krever egne startverdier fra datidens informasjon.

De to beregningene stemte innen 6 × 10⁻¹⁷. Utskifting av alle senere
tellinger endret verken utvalgenes mål eller startandel. Ti fokuserte
tester besto. Se `passage_schedule_coverage.recent_forward_question`
og `recent_forward_review`. Samme ti manifeststier og ett separat M5-opptak.
Ingen ny uavhengig måned kvalifisert.

### CLOSE_WINDOWS 001 fullført – første side og sluttretning i 2024

[Fryst kontroll](gx1/audit/native_m5_passage_close_windows_v1.py)
ved steg 80. Begge mål starter ved M5-slutt ved +5. Første side er
første treff på 0,5 M5-ATR innen +60. Sluttretning er prisendringen
fra +5 til +60 med sammenhengende observasjon av ventede åpne barer.
Begge krever kjent siste M5-retning ulik null og tilgjengelig prognose.
Ingen fast holdetid. Bare TRAIN etter avstandskravet.

| Utstedelser | Begge mål kjent og ulike null | Uenige | Uenige med én truffet grense | Uenige når begge ble truffet i kjent rekkefølge |
|---|---:|---:|---:|---:|
| Q1 | 13 359 | 37,38 % | 4,12 % | 63,07 % |
| Q2 | 13 568 | 37,77 % | 3,43 % | 64,86 % |
| Q3 | 13 752 | 37,43 % | 4,02 % | 63,09 % |
| Q4 | 13 463 | 38,62 % | 3,97 % | 63,46 % |
| Året | 54 142 | 37,80 % | 3,88 % | 63,61 % |

I Q4 var 4 976 av 5 199 uenigheter på baner som traff begge grenser.
I desember alene var det 1 588 av 1 653. Av 15 206 tilgjengelige
utstedelser i Q4 var første utfall ukjent for 138. Begge grenser ble
nådd i samme første M5-bar på 1 105 og ingen grense på 3. For 310
var første side kjent, mens forløpet til neste passering var uavklart.
For sluttkursen manglet ankeret på 44, 447 hadde hull, 144 manglet
sluttbar og 14 hadde lik pris. Tall for første side og sluttkurs har
overlappende utvalg og må ikke summeres på tvers.

**Samme prognoser, forskjellig måling.** På Q4-parene fikk kompakt
6 740 riktige første sider mot 6 790 for alltid OPP. For sluttretning
ble det 6 875 mot 6 871. På alle 14 557 målbare sluttretninger var
resultatet 7 440 mot 7 466 og 7 178 for siste M5. Sekvens valgte OPP
på alle. Ingen flatpris eller ukjent rekkefølge ble en gjettet side.

**Rangering på sluttretning.** I Q4 hadde kompakt AUC 0,514690 samlet,
0,497272 på 17 659 904 par fra samme måned og 0,523408 på par på tvers
av måneder. Innen måned hadde kompakt AUC under 0,5 i hvert kvartal
ved vekting med antall par. Sekvens hadde 0,472505 samlet i Q4 og
0,479790 innen måned. I oktober, november og desember valgte kompakt
OPP i 94,05 %, 61,31 % og 33,77 % av tilfellene med kjent sluttretning.
De faktiske andelene var 54,39 %, 50,37 % og 48,73 %.

**Etterpåkjent forløp.** Ved gitt første side brukte vi 2021–2023
til å beregne andelen som endte på samme side. Å i tillegg kjenne til
om motsatt grense ble truffet reduserte Brier og loggtap for begge
første sider i alle tolv måneder. Minste reduksjon var 0,06967 og
0,18410, avrundet ned. Begge beskrivelser krever framtidsinformasjon.
Dette begrunner en egen måling av andre passering. Verken tidspunktet,
sluttretningen eller netto er dermed bevist forutsigbar.

**Kontroll.** De opprinnelige årsresultatene ble gjenskapt nøyaktig.
To eksisterende filer, steg 80-prognosene og felles før-TEST-prisarkiv.
Prishistorikken ble avgrenset til TRAIN før rekonstruksjon. Ingen
vektlasting, trening, DEV-skåring eller TEST. 168 fokuserte tester og
960 etterkontroller med største avvik under 1,12 × 10⁻¹⁶. Kilde
`65942c606`, terminal `5ca426b2b435`, resultat `9f82ce97595b`.
11,13 s og 11 målinger. To arkiver på samme disk med 257 og 10
verifiserte medlemmer. Se `paired_path_goal.evidence.passage_close_windows`.

### SIDE_ANCHOR 002 fullført – mindre nivåbevegelse, ustabil virkning på tap

[Den fryste kontrollen](gx1/audit/native_m5_passage_side_anchor_v1.py)
gjenskapte alle tolv kildene fra PAIR_SCALE og hele sekvensens representasjon
for 70 684 TRAIN-rader i 2023. Første forberedelse 001 stoppet før plan
og claim ved oppslag av funksjonsnavnet. 002 bekreftet
`specification.prior.function` mot TIMING_ADAMW og modellkontrakten.

Per kilde trakk vi fra én konstant i den lokale endringen i P(OPP gitt
entydig treff) ved +60. Konstanten var gjennomsnittet over 70 053
utstedelser i 2023 med kjent siste retning ulik null og minst én åpen
mulighet. Ingen filtrering på senere utfall i gjennomsnittet. Utgangsmodell
og normalisering fra 2021–2023. Bare lagrede TRAIN-resultater fra 2024
inngikk i sammenligningen. Skillet og matchet rang er uendret ved konstant
forskyvning. Trefftid er bevart til første orden.

| Periode | Matchet AUC | Skille | Absolutt nivå før → etter | Brier før → etter | Bestått av 13 |
|---|---:|---:|---:|---:|---:|
| 2024 | 0,500607 | +0,519 | 872,0 → 37,2 | +1,146 → −0,191 | 10 |
| Q1 | 0,499860 | −0,385 | 853,6 → 18,5 | +0,965 → +0,232 | 1 |
| Q2 | 0,500819 | +0,754 | 873,8 → 44,0 | +0,484 → −0,359 | 8 |
| Q3 | 0,500254 | +0,405 | 887,9 → 54,3 | +2,675 → −0,023 | 6 |
| Q4 | 0,501475 | +1,360 | 871,9 → 34,1 | +0,419 → −0,615 | 11 |

Tabellen viser gjennomsnitt fra tolv separate forslag til første steg
fra samme starttilstand. Kildene kan være statistisk avhengige. Skille,
absolutt nivåbevegelse og Brier er deriverte i milliondeler. AUC gjelder
rang av endringer innen kvartal og treffminutt. Ingen vekter ble endret.

**Forkastet.** Nivåbevegelsen ble mindre for alle tolv kilder i 2024
og Q4. De to periodene måtte bestå både samlet og uten hver kilde etter tur.
Uten batchen som endte i januar eller juni 2023 var vanlig AdamW bedre
på Brier og loggtap i begge perioder. Uten novemberbatchen ble begge
justerte tapsderiverte positive for året. Q1 hadde negativt skille.

158 fokuserte tester og 1 810 numeriske etterkontroller med største avvik
1,12 × 10⁻¹⁶ eller mindre. Kilde `0f8efb812`, terminal `c4847f171b85`,
resultat `d3c0ccc7e592`. Begge arkiver verifisert på samme disk, 247 og
10 medlemmer. 242,89 s og 156 målinger. Maks GPU 61 °C, minne 70 °C,
197,47 W og 4 534 MiB. Ingen DEV eller TEST. Se
`paired_path_goal.evidence.passage_side_anchor`.

### Andre passering i første time – bedre betinget tap, blandet kalibrering

[Den separate tidsreferansen](gx1/models/native_m5_ordered_passage_v1.py)
bruker andelen nye treff på motsatt side blant fortsatt utsatte forløp
per første side og tidspunkt. Tid regnes fra utstedelse. Bare +15 til
og med +60 endres. Alle ti tidspunkt på begge sider hadde både treff
og uteblitte treff i tidligere modne TRAIN-år. Ingen glatting. Logittene
fra +65 til +1 440 er identiske med opprinnelig invers tid.

**2024.** Dette er risiko for nytt treff i den aktuelle femminuttersbaren,
gitt at første side er kjent og at motsatt grense ennå ikke er truffet.

| Først | Tid | Observert | Invers tid | Tidligere andel |
|---|---:|---:|---:|---:|
| OPP | +15 | 15,46 % | 22,30 % | 15,67 % |
| NED | +15 | 15,91 % | 21,99 % | 15,82 % |
| OPP | +60 | 4,49 % | 4,06 % | 4,62 % |
| NED | +60 | 4,65 % | 4,00 % | 4,47 % |

Brier og loggtap falt for begge første sider i 2022, 2023 og 2024.
Det gjaldt både første time og alle tidspunktene samlet. I 2024 falt
Brier i første time med 0,000605 etter OPP og 0,000486 etter NED.
Loggtap falt med 0,001966 og 0,001774. Absolutt feil ble større på
fire av ti tidspunkt etter OPP og to av ti etter NED. Over alle
eksponeringer i første time gikk snittfeilen etter OPP fra +0,890
til +0,188 prosentpoeng. Etter NED økte absoluttfeilen fra 0,216
til 0,391 prosentpoeng og fortegnet gikk fra pluss til minus.

**Beslutning.** Behold som separat kandidat for betinget risiko.
Eksisterende modell, standardreferanse og trening er uendret. Ingen
påvist bedre retningsprognose eller netto. Bare tidligere aggregerte
TRAIN-tall og syntetiske innganger. 63 fokuserte tester. Alle 1 716
logitter stemte nøyaktig, største avvik i 72 kontrollverdier var
1,12 × 10⁻¹⁶ avrundet opp. Se
`paired_path_goal.evidence.passage_ordered_synthetic.first_hour_reference`.

### Forkastet for prognoser før første treff

**Den nye tidsreferansen strøk i Q4 2024 og for året.** Vi brukte
samme fordeling for første hendelse i begge beregninger. Vi summerte
over mulige tidspunkter og sider uten å kjenne første treff ved
utstedelse. Bare anslaget for motsatt treff endret seg. Ingen ny
innlesing av markedsrader eller modellvekter.

**Kontroll ved +60.** Samme 58 374 målbare sluttretninger som i
CLOSE_WINDOWS. Ingen utvelgelse etter rekkefølge eller antall treff.
Vi krevde kjent siste M5-retning, tilgjengelig prognose, sammenhengende
priser og ulik sluttpris fra +5 til +60. Seks muligheter var ingen
treff, bare OPP, bare NED, begge i første treffbar, OPP så NED eller
NED så OPP. Førstetreff brukte samme grunnfordeling per risikobar
fra alle +10 til +1 440 i 2021–2023. Omregning til sluttretning brukte
andelen OPP i hvert av de seks forløpene fra de samme årene. Alle
historiske utfall var modne før første utstedelse i 2024.

**Reduksjon i tap × 1 000 000.** Negative tall betyr forverring.
For seks utfall summeres Brier over alle klasser. For retning måles
den på OPP alene. Månedene gjelder UTC-utstedelse.

| 2024 | Rader | Forløp Brier | Forløp loggtap | Retning Brier | Retning loggtap |
|---|---:|---:|---:|---:|---:|
| Q1 | 14 345 | +19,96 | +53,44 | +45,00 | +90,00 |
| Q2 | 14 610 | +93,27 | +204,49 | +23,47 | +46,94 |
| Q3 | 14 862 | +51,35 | +120,24 | +75,07 | +150,15 |
| Q4 | 14 557 | −317,48 | −699,84 | +31,23 | +62,47 |
| Oktober | 5 244 | −299,98 | −655,21 | +89,64 | +179,28 |
| November | 4 634 | −319,64 | −723,36 | +13,87 | +27,74 |
| Desember | 4 679 | −334,95 | −726,58 | −17,02 | −34,04 |
| Året | 58 374 | −37,85 | −79,60 | +43,83 | +87,67 |

Begge tap ble bedre i seks måneder for forløp og elleve for sluttretning.
I Q4 økte undervurderingen av begge treff i gitt rekkefølge fra 0,52 til
1,76 prosentpoeng ved OPP først og fra 2,17 til 3,06 ved NED først.
Begge referansene ga samme anslag på alle rader innen hver variant.
OPP gikk fra 49,584 % til 49,678 %. Begge valgte alltid NED ved 50 %.
Historisk andel var 49,611 %. Ingen rangering mellom utstedelser.
Det ble observert 13 tilfeller uten treff mot omtrent 0,20 forventet
med begge tidsreferanser på disse radene. Det lave antallet og utvalget
begrenser tolkningen. Dette avviket gjelder den felles startfordelingen.

**Verifikasjon.** Alle 420 768 mulige M5-tidspunkter i 2021–2024 ble
kontrollert mot ukekalenderen. Åpent ved begge ender ga alle tolv barer
planlagt åpne. Kalenderen beviser ikke faktisk prisdekning. De to
årskildene og de tolv månedsgruppene ga identiske utfall i 2024.
Uavhengig summering og modellens uendrede beregningsfunksjoner med
syntetiske innganger ga maksimalt avvik under 4,45 × 10⁻¹⁶ i 170
tapsverdier. Se `passage_ordered_synthetic.first_hour_transfer`.
Behold opprinnelig referanse. Ingen ny modell eller påvist edge.

### Bare nyere historikk hjalp samlet, men sviktet i slutten av 2024

**Ingen endring av treningsgrunnlaget.** Vi isolerte virkningen av
å utelate 2021–2023 fra en enkel månedsprognose for andel OPP ved +60.
Begge brukte de samme modne 2024-tallene fra januar og fram til og med
måned t−2. Én hel måned ble holdt utenfor for å sikre at alle utfall
var modne. Den blandede referansen hadde i tillegg 166 418 tidligere
observasjoner. Ingen bruk av 2006–2008. Samme målbare, ikke-flate
sluttretning og samme krav til tilgjengelighet som ovenfor.

| 2024 | Rader | Faktisk OPP | Blandet | Kun 2024 | Reduksjon Brier × 10⁶ | Reduksjon loggtap × 10⁶ |
|---|---:|---:|---:|---:|---:|---:|
| Mars–desember | 48 491 | 52,041 % | 49,911 % | 51,702 % | +355,22 | +710,38 |
| Q4 | 14 557 | 51,288 % | 50,144 % | 52,156 % | −8,79 | −18,16 |
| Oktober | 5 244 | 54,386 % | 50,048 % | 51,907 % | +1 267,10 | +2 535,29 |
| November | 4 634 | 50,367 % | 50,146 % | 52,178 % | −323,30 | −647,29 |
| Desember | 4 679 | 48,728 % | 50,249 % | 52,414 % | −1 127,28 | −2 256,87 |

**Begge anslag steg i Q4 mens andelen OPP falt.** Begge valgte
alltid OPP i dette kvartalet. Treffandelene for faktisk OPP og NED
var 100 % og 0 %. Balansert treff var 50 %. AUC innen hver måned
var 0,5 og samlet i Q4 0,47431. Årssnitt eller et lavt nivåavvik
i snitt kan skjule feil når markedet skifter.

Vi beholder den blandede kontrollen. Resultatet gjelder én referanse
uten variasjon innad i måneden. Det avgjør ikke hvilken historikk som
er best for en trent modell. 120 verdier ble kontrollert med separat
opptelling og 48 sifres presisjon. Maksimalt avvik under 1,12 × 10⁻¹⁶.
Se `paired_path_goal.evidence.passage_recent_close_level`. Ingen ny
trening eller tilgang til markedsdata, DEV eller TEST.

### Siste kjente M5-retning ga ingen stabil forbedring

**Forkastet.** Med samme historikk fra 2024 gjennom måned t−2 delte
vi utelukkende andelen OPP etter siste kjente M5-retning ved utstedelse.
Vi sammenlignet med anslaget uten denne oppdelingen. Begge brukte
de samme 48 491 sluttretningene. Positiv reduksjon betyr lavere tap.

| 2024 | AUC innen måned | AUC samlet | Reduksjon Brier × 10⁶ | Reduksjon loggtap × 10⁶ |
|---|---:|---:|---:|---:|
| Mars–desember | 0,50357 | 0,48956 | +5,07 | +10,15 |
| Q4 | 0,50758 | 0,48636 | +18,16 | +36,34 |
| Desember | 0,49755 | 0,49755 | −25,71 | −51,65 |

AUC innen måned vekter hvert sammenlignbart par likt. Seks av ti
måneder fikk lavere Brier og loggtap og AUC over 0,5. Begge referansene
valgte OPP på alle rader. Treff på OPP var 100 % og på NED 0 %.
I desember var anslått OPP 52,13 % etter siste oppgang og 52,70 %
etter siste nedgang. Observerte andeler var 48,97 % og 48,48 %.
Rangeringen var altså snudd. Det gir ingen hjemmel for å snu signalet.

Bare aggregerte CLOSE_WINDOWS-tall ble brukt. To opptellinger ga
samme entydige tabeller for alle tolv måneder, fire kvartaler og året.
120 verifiserte verdier med største avvik under 2,23 × 10⁻¹⁶. Se
`paired_path_goal.evidence.passage_recent_close_last`. Gjenbrukt TRAIN
med overlappende forløp. Ingen modellendring eller påvist edge.

### CLOSE_SIGN 001 fullført – verken kompakt eller sekvens besto

[Avspillingen](gx1/audit/native_m5_passage_close_sign_v1.py) gjenskapte
CLOSE_WINDOWS med de samme radene, fasitene og skårene. Vi sammenlignet
OPP/NED-par innen samme UTC-måned og samme siste kjente M5-retning.
Hvert par veier likt. Alle 58 374 målbare, ikke-flate sluttretninger
fra +5 til +60 er med, også når begge eller ingen grenser ble nådd.
Vi brukte uendrede skårer for første treff ved steg 80. Disse er ikke
kalibrerte sannsynligheter for sluttretning.

| 2024 | Rader | Kompakt AUC | Minst 60 min | Sekvens AUC | Minst 60 min |
|---|---:|---:|---:|---:|---:|
| Q1 | 14 345 | 0,46928 | 0,46940 | 0,50844 | 0,50848 |
| Q2 | 14 610 | 0,49149 | 0,49172 | 0,50473 | 0,50472 |
| Q3 | 14 862 | 0,46019 | 0,46023 | 0,50514 | 0,50517 |
| Q4 | 14 557 | 0,49752 | 0,49769 | 0,47999 | 0,48003 |
| Desember | 4 679 | 0,49746 | 0,49767 | 0,48302 | 0,48306 |
| Året | 58 374 | 0,47953 | 0,47967 | 0,49959 | 0,49961 |

I Q4 gikk 8 828 225 par til 8 800 564 ved minst én times avstand.
Vinduer i samme par overlapper da ikke. Par kan fortsatt dele rader.
Ingen uavhengig test. Etter siste oppgang og siste nedgang var AUC
henholdsvis 0,49689 og 0,49818 for kompakt og 0,48059 og 0,47936 for
sekvens i Q4. I desember var tilsvarende tall 0,50116 og 0,49376 for
kompakt og 0,47975 og 0,48629 for sekvens.

**Påvirkning fra hver måned.** Sekvens fikk AUC 0,49325 i oktober,
0,46005 i november og 0,48302 i desember. November bidro med 60,69 %
av underskuddet i antall riktig rangerte par mot AUC 0,5 i Q4. Uten
november var AUC 0,48870. For kompakt ga utelatelse av oktober 0,50475.
Verken en fast fordel eller grunnlag for å snu signalet ble påvist.

**Faktiske valg.** Kompakt valgte OPP 9 353 ganger i Q4 og traff
4 851 av 7 466 OPP og 2 589 av 7 091 NED. Balansert treff var 50,74 %
i Q4 og 48,93 % i desember. Sekvens valgte alltid OPP.

**Kontroll.** 163 tester. 276 etterkontroller med største avvik under
5,56 × 10⁻¹⁷. Kilde `cbe2c24df`, terminal `0b7a76b2b247`, resultat
`7774688632b9`. 11,51 sekunder og 12 telemetrimålinger. SOURCE og
FINAL med 259 og 10 medlemmer lest tilbake på samme disk. To tidligere
vertsobservasjoner stanset før plan. Windows-tjenesten avsluttet selv,
og tre kølagte oppgaver hadde ingen aktive instanser ved kvalifisering.
Én fullført og forbrukt avspilling. Ingen modellkall, vektlasting,
trening, DEV-skåring eller TEST. Se `paired_path_goal.evidence.passage_close_sign`.

### Svak rangering også når første treff og sluttretning var enige

**Vendinger alene forklarer ikke underskuddet.** På 13 463 rader i Q4
med to entydige retninger kom 66,45 % av sekvensens underskudd mot
AUC 0,5 ved slutt fra de 8 264 radene med lik første side og sluttretning.
I desember var andelen 96,40 %. Dette er en oppdeling av rangsummen.
Den fastslår ingen årsak til feilene.

| Modell og periode | AUC første | AUC slutt | Bidrag lik | Bidrag ulik |
|---|---:|---:|---:|---:|
| Sekvens Q4 | 0,49413 | 0,48211 | −0,01189 | −0,00600 |
| Sekvens november | 0,49995 | 0,46062 | −0,01972 | −0,01966 |
| Sekvens desember | 0,48927 | 0,48842 | −0,01116 | −0,00042 |
| Kompakt Q4 | 0,49667 | 0,49877 | −0,00228 | +0,00105 |
| Kompakt november | 0,50381 | 0,51213 | +0,00797 | +0,00416 |
| Kompakt desember | 0,48487 | 0,49812 | −0,00851 | +0,00663 |

Samme rader og samme skår for begge mål i hver UTC-måned. Her er
ingen ytterligere oppdeling etter siste M5-retning. De to bidragene
summerer til AUC for slutt minus 0,5 før avrunding. Vi sentrerte
midtrangene innen hver måned. Når første side og sluttretning er like,
har bidragene samme fortegn. Når de er ulike, skifter fortegnet.
Halvsum og halvdifferanse av de to sentrerte rangsummene isolerer
derfor bidragene før deling på antall sluttpar.

På 5 199 uenigheter i Q4 traff kompakt første side 2 532 ganger og
sluttretning 2 667 ganger. På de øvrige radene traff den begge
4 208 ganger. Sekvens valgte alltid OPP og traff begge 4 231 ganger.
Ingen senere kjent enighet eller vending skal brukes som inngangsfilter.

Vi kontrollerte 65 536 små tilfeller direkte, inkludert like skårer.
136 verdier ble gjenskapt fra heltall med maksimalt avvik under
5,56 × 10⁻¹⁷. Se `paired_path_goal.evidence.passage_close_rank_split`.
Bare arkiverte TRAIN-tall. Ingen ny tilpasning eller påvist edge.

### CLOSE_ACTIVITY 001 fullført – ingen stabil gevinst av siste M5-spenn

**Behold referansen uten oppdeling etter prisaktivitet.** Vi delte
etter om høyeste minus laveste pris i den siste lukkede M5-baren var
under 0,5 ATR14 eller minst like stor. Beregningen i PATH_CONTEXT ble
gjenskapt nøyaktig med de verdiene som var kjent ved utstedelse.
Begge varianter brukte siste M5-retning og 2024-historikk fra januar
gjennom måned t−2. De hadde minst 67 observasjoner av hvert utfall i
hver endret historisk gruppe. Ingen glatting eller søk etter grense.

[Kontrollen](gx1/audit/native_m5_passage_close_activity_v1.py) brukte
to ulike utvalg. Sluttretning krever en målbar, ikke-flat prisendring
fra +5 til +60. Første side krever entydig første treff innen +60.
AUC er målt innen samme måned og siste M5-retning, vektet etter antall
par. Negative reduksjoner betyr større tap med oppdelingen.

| Mål og periode i 2024 | Rader | Under 0,5 ATR | AUC | Reduksjon Brier × 10⁶ | Reduksjon loggtap × 10⁶ |
|---|---:|---:|---:|---:|---:|
| Slutt mars–desember | 48 491 | 3 273 | 0,49937 | −42,34 | −85,04 |
| Slutt Q4 | 14 557 | 844 | 0,50395 | +19,42 | +38,86 |
| Slutt desember | 4 679 | 210 | 0,49722 | −11,83 | −23,75 |
| Første mars–desember | 46 633 | 3 701 | 0,49820 | −88,67 | −177,78 |
| Første Q4 | 13 960 | 971 | 0,49958 | −5,48 | −10,97 |
| Første desember | 4 513 | 236 | 0,49893 | −9,88 | −19,76 |

For sluttretning besto kun oktober og november de tre samlede kravene.
Med oppdelingen ble 351 av 48 491 valg endret fra OPP til NED, alle
i mars og april. Vi vant 164 NED og tapte 187 OPP. Balansert treff var
49,98 %. I Q4 valgte begge alltid OPP. For første side ga opprinnelig
referanse nøyaktig 50 % på 2 193 rader i mars. De står som uavgjort.

**Verifikasjon.** Identiske kontrollsummer for de 235 046 sammenlignbare
TRAIN-radene i den opprinnelige beregningen av prisuro og gjenskapt
rangering i hver av de 24 månedsgruppene fordelt på siste retning.
164 tester, 1 365 etterkontroller og største avvik under 2,61 × 10⁻¹⁶.
Kilde `3c6038a18`, terminal `6e2cc46c6f04`, resultat `5ddd719cb3be`.
10,89 sekunder og 11 telemetrimålinger. 266 og 10 arkivmedlemmer lest
tilbake på samme disk. Forbrukt engangsplan. Ingen vektlasting, trening,
DEV-skåring, TEST eller økonomisk bevis. Se `passage_close_activity`.

### Markedsskiftet fra oktober til desember 2024

**Det var utfallet innen gruppene som endret seg mest.** Blant de
målbare sluttretningene falt andelen OPP fra 54,39 % til 48,73 %.
Andelen med siste M5-spenn under en halv ATR falt fra 7,06 % til
4,49 %. Hadde bare andelene i de fire gruppene for siste retning og
spenn endret seg, hadde andelen OPP steget med 0,11 prosentpoeng
med oktoberratene eller 0,10 med desemberratene. Endringene innen
gruppene bidro med henholdsvis −5,77 og −5,76 prosentpoeng.

| Sluttretning | Moden 2024-andel OPP | Faktisk OPP | Endret fordeling | Endret andel innen gruppene |
|---|---:|---:|---:|---:|
| Oktober | 51,907 % | 54,386 % | −0,004 pp | +2,483 pp |
| November | 52,178 % | 50,367 % | +0,002 pp | −1,813 pp |
| Desember | 52,414 % | 48,728 % | +0,013 pp | −3,699 pp |

Tabellen bruker historikk gjennom måned t−2 og endrer først
gruppeandelene. Til sammenligning endret andelen første treff OPP
seg fra 51,09 % til 50,41 % i sitt eget utvalg.

**Direkte sammenligning på identiske rader for begge mål.** Vi
brukte kun forløp med kjent første side og kjent sluttretning.
Netto skifter er antall NED først og OPP ved slutt minus motsatt
overgang, delt på alle sammenlignbare rader i måneden. Siste
to kolonner viser bidrag i prosentpoeng fra én eller to grenser.

| 2024 | Rader | Først OPP | Slutt OPP | Én grense | Begge grenser |
|---|---:|---:|---:|---:|---:|
| Oktober | 4 835 | 51,13 % | 54,17 % | −0,062 | +3,102 |
| November | 4 267 | 49,92 % | 50,04 % | −0,258 | +0,375 |
| Desember | 4 361 | 50,17 % | 48,54 % | −0,206 | −1,422 |

Fallet på 5,624 prosentpoeng fordeler seg på 0,955 fra andelen
først OPP, 0,144 fra netto skifter med én grense og 4,524 fra
netto skifter med begge. Sistnevnte utgjør 80,45 % av endringen.

**Hvor i forløpet oppsto forskjellen?** Etter første OPP økte
andelen med senere treff på motsatt side fra 55,30 til 59,51 %.
Etter første NED sank den fra 62,04 til 56,37 %. Vi byttet ut
oktobertall med desembertall i alle seks rekkefølger. Gjennomsnittlig
bidrag til fallet var 0,219 prosentpoeng fra andelen først OPP,
2,933 fra andelen med motsatt treff gitt første side og 2,471 fra
sluttretningen gitt forløp. Dette er en alternativ oppdeling av
samme fall. Disse tallene skal ikke legges til tabellen.

Dette beskriver hvor ofte ulike utfall inntraff i ettertid.
Rangeringen av enkeltutstedelser i CLOSE_SIGN er et eget spørsmål.
Ingen framtidig tilstand er kjent ved utstedelse. Ingen påvist
årsak, prediksjonsevne eller netto. Kilder er CLOSE_ACTIVITY og
CLOSE_WINDOWS. Vi kontrollerte 182 andeler og bidrag med 45 sifres
presisjon, alle måneder med heltallsbrøker og begge rekkefølger.
Se `paired_path_goal.evidence.passage_recent_mix`.

### AFTER_TEN 001 fullført – forkast tillegg fra første treffbar

[Kontrollen](gx1/audit/native_m5_passage_after_ten_v1.py) brukte 61 003
sammenlignbare TRAIN-rader fra 2024. Fra +10 kjenner vi endringen siden
+5. Vi sammenlignet den retningen alene med samme retning og første bars
terskeltreff ved 0,5 ATR. Ingen, øvre, nedre og begge treff var egne
grupper. Begge anslo OPP-andelen fra januar gjennom måned t−2 og målte
framtidig retning fra +15 til +60. AUC er vektet etter antall par innen
samme oppdateringsmåned og kjent retning. Positiv gevinst betyr lavere tap.

| 2024 | Rader | AUC | Brier-gevinst × 10⁶ | Logggevinst × 10⁶ | Balansert treff |
|---|---:|---:|---:|---:|---:|
| Mars–desember | 48 367 | 0,50216 | −57,0 | −114,3 | 49,78 % |
| Q4 | 14 530 | 0,50247 | −44,1 | −88,4 | 50,00 % |
| Desember | 4 670 | 0,51189 | −35,4 | −71,4 | 50,00 % |

På de samme 48 329 radene i mars–desember var AUC 0,53972 for hele
+5 til +60 med en allerede kjent bevegelse og 0,50214 for +15 til +60.
Begge tap ble bedre på den første og svakere på den siste. I Q4 valgte
begge regler OPP hver gang. I desember var 2 296 av 4 670 faktisk OPP.
Bare september oppfylte alle krav i begge retninger for framtidig bevegelse.
Ingen endring i vekter, terskel eller indikatorer.

Av 50 667 oppdateringer i mars–desember manglet 295 en kjent pris
og 140 hadde lik pris. 356 falt utenfor kildens ukekalender. Av 49 876
utstedelser manglet 1 474 en komplett prisbane og 35 endte likt.
177 like sannsynligheter i mai ga ingen retningsuttelling. Alle 16
radene som krysset et månedsskifte fikk riktig måned ved +10. Tidligere tellinger ved
+10 og +60 stemte. 183 fokuserte tester og 1 100 alternative beregninger
med største avvik under 2,1 × 10⁻¹⁶. SOURCE og FINAL ble lest tilbake
på samme disk. Se `paired_path_goal.evidence.passage_after_ten`.
Avspillingen er forbrukt. Ingen aktiv jobb.


### PAIR_SCALE 001 fullført – behold opprinnelig AdamW

[Felles nevner](gx1/audit/native_m5_passage_pair_scale_v1.py) for
tilsvarende OPP- og NED-koordinater svekket både rang og skille i
siste kvartal av 2024 i begge modeller. Dette holdt ved alle tolv
utelatelser av én kildemåned. Endringen forkastes.

Siste hele batch som endte i hver UTC-måned i 2023 gav tolv separate
forslag fra samme starttilstand ved utgangen av 2023. Totalt 3 072
kilderader. Desember gjenskapte de opprinnelige resultatene fra
TIMING_ADAMW nøyaktig. De samme 70 943 radene i 2024 og 64 831
entydige treff ved +60. Ingen oppdateringer. Tabellen viser
gjennomsnitt over kildene. Skille og Brier-derivert er i milliondeler.

| Modell | AUC før | AUC felles | Skille før | Skille felles | Brier før | Brier felles |
|---|---:|---:|---:|---:|---:|---:|
| Sekvens 2024 | 0,500607 | 0,500344 | +0,519 | +0,098 | +1,146 | +0,367 |
| Sekvens Q4 | 0,501475 | 0,500905 | +1,360 | +0,444 | +0,419 | +0,125 |
| Kompakt 2024 | 0,500779 | 0,500676 | +0,001 | −0,019 | +0,198 | +0,164 |
| Kompakt Q4 | 0,499976 | 0,499275 | −0,431 | −0,776 | +0,584 | +0,644 |

I sekvensen hadde 1 281 av 3 096 par ulike gradienter med samme
fortegn. Gjennomsnittlig absolutt forskjell i disse foreslåtte
oppdateringene steg fra 5,74 × 10⁻⁹ til 7,77 × 10⁻⁵. Utslag i
motsatt retning utlignet hverandre. Gjennomsnittlig absolutt
nivåbevegelse i 2024 økte fra 872 til 1 058 milliondeler.

**Etterkontroll av ordinær AdamW.** På kildene var faktisk andel
OPP blant entydige treff gjennom hele målet mellom 40,77 og 54,51 %.
Kildens bidrag fra retningsskjevheten ved start og gjennomsnittlig
endring i P(OPP) på 2024-radene hadde samme fortegn i 10 av 12 for
sekvens og 9 av 12 for kompakt. Korrelasjon 0,927 og 0,820.
Tolv kilder kan ikke påvise stabilitet. En felles endring av nivået
bevarer rangeringen og skillet. Ved fjerning av nivåbidraget i ettertid
var gjenstående Brier-derivert for sekvens −0,260 i 2024 og −0,680
i Q4. I Q1 var den +0,192. En slik etterberegning bruker senere utfall.

141 tester og 2 640 etterkontroller. Kilde `7a6cfa350`, terminal
`064472081f82`, resultat `af65bb5a6c09`. SOURCE og FINAL verifisert
på samme disk med 243 og 10 medlemmer. 330,70 s, 212 målinger,
maks GPU 61 °C, minne 68 °C, 190,32 W og 4 534 MiB. Se
`paired_path_goal.evidence.passage_pair_scale`. Ingen DEV eller TEST.

### TIMING_ADAMW 001 fullført – forkast tidsvarianten for retningslæring

**Sekvensens årsresultat skjulte svakere skille i siste kvartal.**
[Kontrollen](gx1/audit/native_m5_passage_timing_adamw_v1.py) beregnet
første AdamW-retning på siste hele batch i 2023. Begge startmodeller
brukte de samme 256 radene, samme dropout og fryst grunnlag før 2024.
352 åpne risikoceller ga tap. Ingen av de fire gradientene ble klippet.
Ingen faktisk oppdatering. Alle 70 943 senere TRAIN-utstedelser i 2024
ble gjennomgått. 64 831 inngikk i sammenligningen av retning ved +60.

Skille er forskjellen i beregnet endring av P(OPP gitt entydig treff)
på faktiske OPP og NED. Skille og Brier-derivert i milliondeler.
AUC rangerer endringen innen samme UTC-kvartal og treffminutt.
Tallet gjelder lokale deriverte ved start. Ingen av disse tallene
måler treffsikkerheten til en nytrent modell.

| Modell og periode | Skille før | Delt tid | AUC før | Delt tid | Brier før | Delt tid |
|---|---:|---:|---:|---:|---:|---:|
| Sekvens 2024 | +0,711 | +1,169 | 0,500656 | 0,500813 | −10,180 | −14,572 |
| Sekvens Q4 | −0,375 | −0,755 | 0,502885 | 0,503711 | −7,406 | −10,448 |
| Kompakt 2024 | −1,245 | −1,725 | 0,499812 | 0,499095 | −1,958 | −2,018 |
| Kompakt Q4 | +1,479 | +0,712 | 0,504776 | 0,502367 | −1,826 | −1,548 |

Begge modeller måtte bedre skille, rang, sidetap og Brier uten å
forverre nivåfeilen både i året og Q4. Bare årsresultatet for sekvens
besto. I Q4 økte sekvensens OPP-sannsynlighet mer ved faktiske NED
enn ved faktiske OPP. Bedre AUC innen treffminutt var utilstrekkelig.

**Etterkontroll.** Startnivå 49,798 % OPP mot 50,568 % observert.
Vi delte endringen i Brier i bidrag fra nivå og skille. Nivå forklarte
94,79 % av sekvensens årsforbedring. Begge modeller fikk bedre skille
bare i Q2. Vi tok ut hvert kvartal etter tur. Uten Q2 gikk sekvensens
skille fra −0,116 til −0,847. Overlappende forløp er ikke uavhengige.

167 fokuserte tester besto. Analytisk gradient normaliserer nå over
utfall ved hvert tidspunkt. Største avvik i kontroll av deriverte på
første og siste evalueringsbatch var 4,45 × 10⁻¹⁶ eller mindre.
Kilde `a364eadaf`, terminal `59c2a239b8e8`, resultat `134c5b8ed0a5`.
SOURCE og FINAL med 241 og 10 medlemmer verifisert på samme disk.
203,42 s, 132 målinger, maks GPU 60 °C, minne 68 °C, 195,85 W og
4 572 MiB. Tilstand, masker og tilfeldighet kontrollert. Se
`paired_path_goal.evidence.passage_timing_adamw`. Ingen DEV eller TEST.

### Egen tidsvariant – lavere tidstap, uendret startretning

[FirstStepTimingReadout](gx1/models/native_m5_first_passage_risk_v1.py)
bruker separate anslag for første og senere treffrisiko fra tidligere
TRAIN-år. Endrer bare logiten for fortsatt ingen treff. Både OPP, NED
og tvetydig treff beholder nøyaktig de samme logitene som før.
Standardmodellen, tidligere vekter og AdamW er uendret.

**Påvirker tidspunktet retningsgradienten?** Vi forskjøv OPP og NED med
samme beløp i motsatt retning i begge konstantledd. Vi målte avstanden
mellom gradienten fra samlet tap og den fra retning alene ved INITIAL.
Enheten er tap per utstedelse. Brukte syntetiske interne verdier og de
samme akkumulerte TRAIN-tellingene som i tidskontrollen nedenfor.

| År | Avvik før | Avvik med deling | Reduksjon samlet | Reduksjon per risikocelle |
|---|---:|---:|---:|---:|
| 2024 | 0,00012938 | 0,00005953 | 53,99 % | 0,15 % |
| 2022 | 0,00024383 | 0,00013557 | 44,40 % | 0,30 % |
| 2023 | 0,00010613 | 0,00000660 | 93,79 % | 0,28 % |

I 2024 var avviket 1,16 % av størrelsen på den rene retningsgradienten
før og 0,54 % etter. Siste kolonne er en etterkontroll med kvadratisk
middel før motsatte bidrag utlignes. Den lille endringen per åpen
risikocelle gir svak støtte for bedre retningslæring. Ingen konklusjon
om vektgradienter, AdamW etter oppdatering eller retningsskille.

**Rettet avvik.** Den nye integrasjonstesten avdekket at to
[tapskontroller](gx1/audit/native_m5_first_passage_initial_v1.py)
forutsatte én startfordeling. De bruker nå tellinger ved hvert tidspunkt
for tidsvarianten. Opprinnelig beregning ga identisk resultat for
alle tre år. Avvikene mot automatisk derivasjon var under 3,61 × 10⁻⁹.
109 tester besto og én feilet før rettelsen. 33 berørte tester besto
etterpå, inkludert den som feilet. Se `timing_head_question` og
`timing_head_review` under `paired_path_goal.evidence.passage_prefix_forward`.
Ingen ny trening, bruk av lagrede vekter eller skåring på nye rader.

### PREFIX_FORWARD 001 fullført – alle 212 420 startskårer stemte

[GPU-kontrollen](gx1/audit/native_m5_passage_prefix_forward_v1.py)
gjenopprettet de to modellene fra PREFIX_INITIAL. Den sammenlignet hele
sekvensens start med den lagrede kompaktkontrollen før 2024.
Ingen avvik i rekkefølge, masker, logitter, loggtap eller kumulative skårer
i de 831 batchene. Siste delbatch hadde 199, 225 og 28 rader.
Uavhengig beregning fra tellingene gjenskapte alle tre årskontrollsummene.
Største avvik i summerte tap var 7,3 × 10⁻¹¹. Ingen vektoppdateringer.
Likheten skyldes samme startfordeling og nullstilte utgangsvekter.

Kilde `0ca29a21d`, 135 tester. Terminal `04b69b6366fb`, resultat
`517fa10f6bb4`. SOURCE og FINAL kontrollert med 236 og 10 medlemmer på
samme disk. 453,97 s, 290 målinger. Maks GPU 62 °C, minne 72 °C,
196,59 W og 1 534 MiB. Første vertsinspeksjon ble forstyrret av
utskriftsfiltre. Uten disse var bare tre verifisert inaktive oppgaver
i kø. Første sensorkall fikk tidsavbrudd før CLAIM. Bruk
`scripts/gx1_passage_telemetry_ready.py` før GPU-forhåndskontrollen.
Alle vakter uendret. Se `paired_path_goal.evidence.passage_prefix_forward`.

### Ulik treffrisiko ved første og senere tidspunkt

**Lavere tidstap i 2024.** Vi bandt sammenligningen før vi regnet på
de lagrede TRAIN-tellingene. Ved hvert skille brukte vi alle modne
utstedelser fra 2021 til og med foregående utstedelsesår. Også sensurerte
forløp teller på observerte åpne steg. Første mulige treff er +10
minutter fra utstedelse, målt fra referansen ved +5. Senere betyr resten
av M5-tidspunktene på klokkeaksen. Samme forhold mellom OPP, NED og
tvetydig treff gitt at et treff skjer. Kun sannsynligheten for treff
per åpent risikosteg endres.

| Gjenbrukt TRAIN | Minutter fra siste modning | Felles loggtap per rad | Delt loggtap per rad | Reduksjon i tidsgradient |
|---|---:|---:|---:|---:|
| 2024 hovedår | 2 945 | 1,754722 | 1,748590 | 55,05 % |
| 2022 | 1 505 | 1,762912 | 1,755857 | 50,86 % |
| 2023 | 2 945 | 1,789971 | 1,780292 | 80,09 % |

Siste utstedelse i 2021 modnet 1. januar 2022 kl. 22 UTC. Vi krevde
modning før første utstedelse i neste utvalg. For 2024 var fryst
treffrisiko 68,20 % med felles anslag, mot 71,68 % og 60,62 % med
deling. Faktisk andel var 72,78 % og 63,41 %. Dette er hendelsesrater.
Ingen måling av bedre retningsskille.

Tidsgradienten er lengden av de to deriverte av gjennomsnittlig tap
etter felles forskyvning av trefflogitene med vektene 1/j og 1−1/j.
Begge krav holdt i alle år. Kontrollerte med separat beregning av
binært og samlet tap, numeriske deriverte og utskifting av alle
senere tellinger. Ingen modell eller nye rader åpnet. Se
`timing_question` og `timing_review` i samme bevis.

### PREFIX_INITIAL og PREFIX_RESTORE 001 fullført – start før 2024

[CPU-kontrollen](gx1/audit/native_m5_passage_prefix_initial_v1.py)
brukte kun 2021–2023. Begge lagrede starttilstander ble gjenopprettet i
en egen prosess. Alle sammenlignede verdier, gradienter og masker stemte.
Kompakt dekket 212 420 rader i 831 batcher. Gjennomsnittlig negativ
loggsannsynlighet per utstedelse var 1,831951, 1,761403 og 1,789913
per år i rekkefølge. Uavhengig kontroll gjenskapte alle kompaktskårene
og fant høyst 7,3 × 10⁻¹¹ i avvik i summerte tap.

Sekvensmodellen ga samme utgang og tap som kompakt på første, midtre
og siste rad hvert år. De interne representasjonene reagerte på alle
åtte familier i hver av fem tidsrammer i alle tre år og på fire D1-felt.
Dette viser følsomhet i disse gruppene, ingen påvist prognoseverdi.

**Prøvenes begrensning.** Kun 516 av 1 032 parametere i utgangslaget
fikk gradient på de tre radene per år. Kompakt hadde 1 032 aktive per
helt år. Vi gjenskapte de tre sekvenstapene fra fryste starttellere.
Bare to observerte treff per år, uten forutgående åpne risikosteg,
passet hvert tap. Antakelsen om kun første steg gjenskapte de tre
kontrollsummene for gradienten til alle åtte konstantleddene nøyaktig.
Dette verifiserer ingen læring for senere treff.

130 fokuserte tester besto. Kilde `fabe05127`, CPU 97,27 og 94,98 s.
Terminaler `9d8f258e7747` og `448882d68dda`, resultater `961b85725cad`
og `423c6d40d845`. SOURCE og FINAL verifisert på samme disk, 183 + 7 og
187 + 5 medlemmer. Se `paired_path_goal.evidence.passage_prefix_initial`
og `passage_prefix_restore`. Begge planer er brukt opp. Ingen oppdatering
eller bruk av 2024, DEV eller TEST i kjøringene.

### PREFIX 001 fullført – felles startgrunnlag før 2024

**Bruk det nye grunnlaget ved en egen kronologisk TRAIN-kontroll.**
[Kontrollen](gx1/audit/native_m5_passage_prefix_v1.py) frøs
normaliseringen for begge modeller og tellingene til startfordelingen.
Ingen nye prognoser, vektoppdateringer eller DEV-skårer. 2024 er gjenbrukt
TRAIN og kan ikke gi uavhengig bekreftelse.

**Hvor mye utjevner normalisering med selve kontrollåret?** Vi beregnet
gjennomsnittet for 70 943 utstedelser i 2024 fra de to lagrede
TRAIN-gjennomsnittene og radantallene. For hver kompaktkolonne målte vi
avstanden til hver periodes sentrum med periodens egen skala. Tabellen
viser antall med avstand på minst én enhet. De 11 avstandsfeltene som
krever egen maske når høy og lav er like, er utelatt fra tabellen.
Begge modellene beholder alle sine felt.

| Kolonner | Sammenlignbare | Normalisering 2021–2023 | Normalisering 2021–2024 |
|---|---:|---:|---:|
| Alle | 2 936 | 191 | 98 |
| D1 | 546 | 171 | 95 |
| Øvrige tidsrammer | 2 390 | 20 | 3 |

Når hvert av 28 kjente par med samme øyeblikksverdi telles én gang,
står D1 fortsatt for 168 av 188 forskyvninger med tidligere skala.
Ingen av de fire egne native D1-kontekstfeltene krysset grensen.
Største enkeltavvik gjaldt et H1-felt for avstand mellom tidligere
prisnivåer målt i ATR, 11,21 mot 0,97. Vi målte endret fordeling av
inndata. Virkning på OPP-valg, rangering og netto står åpen.

**Tidsgrense.** 212 420 TRAIN-rader fra 2021–2023. Siste utstedelse
29. desember 2023 kl. 22 UTC, siste mulige modning 30. desember kl. 22.
Første utstedelse i 2024 kom 49 timer og 5 minutter senere.
Andel OPP blant entydige første treff gjennom +1 440 minutter var
49,798 % før 2024, 50,585 % i 2024 og 49,995 % samlet. Dette bruker
alle entydige treff. Tabellen ved +60 over krever også kjent siste retning.

**Kontrollbevis.** Én fysisk før-TEST-cache med felles klokke.
Bare tidligere lukkede vinduer til de tre første årene inngikk i
beregningen. Alle 2 947 kolonner i tre årsmatriser stemte byte for byte.
Den native normaliseringen brukte foreningen av vinduene på M5, M15,
H1, H4 og D1, med henholdsvis 212 435, 70 888, 17 810, 4 728 og
1 025 unike stolper. Alle åtte familier er bevart. Vi kontrollerte
starttellingene både per horisont og ved å trekke 2024 fra samlet TRAIN.

107 fokuserte tester besto. Én CPU-kjøring på 39,75 sekunder,
kilde `bd0e16f21`, terminal `0b7501879a8c`, resultat `5df31c7d7579`.
SOURCE og FINAL er verifisert på samme disk, 164 og 6 medlemmer.
En separat prosess leste tilbake de seks tabellene i
`PREFIX_NORMALIZATION.npz` og bekreftet identitet og normaliseringskontrakt.
Ingen vekter ble åpnet. Se `paired_path_goal.evidence.passage_prefix`.

### Kostnader og retningsskifter i den eldre prisbanemodellen

**Ingen tilsvarende økonomimåling for steg 80.** Vi avstemte fire
lagrede resultater fra den eldre modellens første epoke på gjenbrukt DEV.
Hvert signal stemte over 288 horisonter fra 5 til 1 440 minutter.
A måler asymmetri. Enighet krever samme retning som sluttsignalet
på den enkelte horisonten. Ingen ny skåring eller utvelgelse.

| Periode | Signal | Åpninger | Midtkurs | Spreadkostnad | Etter spread | Finansiering | Netto |
|---|---|---:|---:|---:|---:|---:|---:|
| 2025 | A | 2 356 | −0,788 | 1,974 | −2,762 | 0,065 | −6,827 |
| 2025 | Sluttretning | 1 795 | 1,386 | 2,060 | −0,675 | 0,237 | −4,911 |
| 2025 | Enighet | 4 476 | −0,123 | 1,957 | −2,080 | 0,057 | −6,137 |
| Jan–jun 2026 | A | 1 547 | −0,598 | 1,597 | −2,195 | 0,033 | −6,228 |
| Jan–jun 2026 | Sluttretning | 992 | −1,502 | 1,881 | −3,383 | 0,219 | −7,602 |
| Jan–jun 2026 | Enighet | 2 910 | −0,092 | 1,623 | −1,715 | 0,039 | −5,754 |

Tallene er basispunkter per åpning i `fee4_funding1x`. Midtkurs bruker
samme antall enheter som i simuleringen. Faktisk kjøps- og salgsside i
kursgrunnlaget gir resultatet etter spread. Netto trekker så fra 4
basispunkter i antatt gebyr per åpning og antatt finansiering. Hele
gebyret reserveres én gang. Ved manglende kurs nøyaktig fem minutter
etter signalet forblir posisjonen uendret. Alle seks perioderegnskap
inkluderer én åpen posisjon ved siste markering, 31. desember 2025
kl. 21.55 eller 30. juni 2026 kl. 23.50 UTC.

Selv uten gebyr og finansiering tapte alle seks med de samme handlene.
Ved 974 direkte vendinger for sluttsignalet første halvår 2026 var
det i snitt 1,40 basispunkter dårligere å lukke enn å beholde posisjonen.
Å åpne motsatt vei kostet ytterligere 7,57 netto. Samlet ulempe var
8,96 per vending, beregnet med uavrundede delbeløp frem til neste
endring eller siste markering.
Sammenligningen bruker de samme tidspunktene.

**Alle 24 kostnadsfall tapte mot alle fire referanser.** FLAT, første
utførbare HOLD, LONG og lokal videreføring ble kontrollert separat.
Alle 48 bidrag fra lang og kort side var negative netto.
[Delrapporten](gx1/audit/native_m5_first_passage_frozen_sides_v1.py)
viser nå `passes_with_local_hold` for hvert tilfelle. Det gamle
`gate.passes` dekker bare de tre faste referansene. I en syntetisk
kontroll passerte disse ved et lokalt tap på 500 basispunkter.
[Hovedkontrollen](gx1/audit/native_m5_historical_path_event_gates_v1.py)
avviste det allerede. Samlet avgjørelse er uendret for alle seks.
Perioder uten gjennomførte endringer rapporterer null vendinger og
kan ikke godkjennes som bevis for vendinger. 47 fokuserte tester besto.
Se `paired_path_goal.evidence.passage_cost_reconciliation`.

### Ukestenging før utstedelse – rettet feil i beregning av fasit

**Ingen ny trening eller påvist edge.** Se
`paired_path_goal.evidence.passage_weekly_history` i policy.
I et syntetisk eksempel var alle fremtidige priser like. Én ekstra
M5-start i ukestengingen før utstedelsen endret ATR fra 1,00 til 1,73.
Første treff snudde fra OPP etter 10 minutter til NED etter 15 minutter.
Kontroll av bare fremtidige tidspunkter fanget ikke feilen.

[Den felles kontrollen](gx1/contracts/market_state_native_m5_targets_v1.py)
sjekker nå M5-klokken mot ATR-grunnlaget og stolpenes starttid til og med
siste etterspurte utstedelse. Første treff, horisont, fremtidig tilstand,
utstedelsesbane og dynamiske overganger avviser eksemplet. Ingen filtrering,
utfylling av hull eller endring av kalenderen. Kontrollen krever fortsatt
riktig kildebinding. Den dekker ukestengingen, ikke daglige pauser.

**Steg 80.** Kildekvitteringene binder de fire TRAIN-arkivene 2021–2024
til manifest `ca0012e5` med ukefilter v2. MFIT gjenga kontrollen eksakt.
Alle 18 årsreferanser i rågrunnlaget stemte med manifestet. Den separate
øktkontrollen bekreftet tidsaksen fra 2021 innenfor sitt eget omfang.
Ingen påvist feil i faktisk fasit ved steg 80. Denne kontrollen leste
metadata og brukte syntetiske rader. Den åpnet ingen priser eller vekter.
207 tester besto i ni filer. Den nye valideringen tok 9,8 ms i median
mot 129,2 ms for full ukemaske på 1 161 528 syntetiske M5-tidspunkter.

**2006–2008.** Tretten direkte kildeidentifikatorer ga treff i fem av
3 183 endringer i policy og forskningsplaner. Disse gjaldt innhenting,
forvaltning og klokkeprøven. Tre eldre referansestudier brukte kilden
fra 2009. Avledede datasett og andre navn er uavklart.
[Den opprinnelige beslutningen](gx1/contracts/oanda_history_ingest_approval_v1.py)
etterspurte blant annet 2008 for å dekke fall i gull. Behandle året som
målrettet stresstest ved en eventuell senere kvalifisering.

[OANDAs melding fra juli 2012](https://www.oanda.jp/info/39) gjelder
helgehandel i valuta. [Dagens tabell](https://www.oanda.com/ca-en/trading/hours-of-operation/)
bekrefter heller ikke praksis for XAU_USD i 2006–2008.
[Fullført stolpe](https://developer.oanda.com/rest-live-v20/instrument-df/)
og [omsettelig pris](https://developer.oanda.com/rest-live-v20/pricing-df/)
er ulike opplysninger. Ingen godkjent historisk øktkalender.

### Avsluttet kontroll av kilden før 2009

**PREHISTORY 001 er fullført og forbrukt.** Kun med et hypotetisk
ukefilter ville det vært plass til en tidligere modell. Ingen periode er valgt eller bekreftet urørt.
Ingen ny trening eller påvist edge. Se `paired_path_goal.evidence.passage_prehistory`
i policy. Terminal `a020afa4007b`, resultat `2fa7af5bd67e`, FINAL `251330617fa5`.

[Kontrollen](gx1/audit/native_m5_passage_prehistory_v1.py) sjekket
filhashene for 2006–2008 og dekodet kun M5-kolonnen `time` én gang per år.
Antall og klokkegrenser stemte med manifestet for alle 97 hele forespørselsintervaller.
Den siste forespørselen over årsskiftet ble ikke sammenlignet som en hel bolk.
Ingen priser, fasit, modellkall, TEST, ny innsamling eller kalenderendring.

**Kilde.** De to eldste manifestene `70d7b4f3` og `7b73bc34` har identiske
opplysninger og hasher for alle 524 kildebolker og samme hash for kanoniske
rader. Disse er én historikk. Begge bruker stengningskontrakt v1.
Av 198 994 M5-starter ligger 223 i den nåværende ukestengingen i New York
(69 i 2006, 49 i 2007, 105 i 2008). Tidsstemplene alene avgjør ikke om
prisene kunne handles. Ingen rad er endret eller fjernet i kilden.

**Hypotetisk ukefilter.** Da gjenstår 198 771 starter og 725 lukkede
D1-stolper. Tidligste mulige utstedelse med 471 D1 er 9. januar 2008
kl. 22 UTC. Uavhengig gruppering på kl. 22 ga samme D1-akse som V4.
Krev at 24 timer utløper strengt før neste grense. Tallene er øvre
grenser før indikatorer, datagap, utvalg og fasit er kontrollert.

| Måned i 2008 | Tidligere M5-tidspunkter | Innen måneden |
|---|---:|---:|
| April | 15 924 | 5 929 |
| Mai | 22 141 | 6 124 |
| Juni | 28 550 | 5 637 |
| Juli | 34 187 | 6 105 |

Et nytt fit må starte tidsriktig fra null. 80 steg à 256 krever
20 480 ulike TRAIN-rader. Mai er første måned med plass på klokken.
En separat etterberegning med ytterligere 8 192 egne kontrollrader gir
28 672 rader. Juni mangler 122. Juli er første mulighet med dette antallet.
Ingen påstand om fire separate treningsår, 8 192 rader i én måned eller
tilstrekkelig statistisk styrke. Ingen eksisterende modell kan skåres bakover.

**Tidligere bruk.** Den aktive ukefiltrerte kilden fra 1. juni 2009
rekker høyst 414 lukkede D1 før 2011. Swing-resultatet `50b135b88b07`
og tilpasningsloggen `f2f98c135907` viser utfall til 30. desember 2010
i første fit og skåring i hvert år 2011–2025 på både 5 og 20 dager.
2011–2016 alene omfatter 1 697 intervaller per horisont. Swing brukte
de samme 416 underliggende kildebolkene som den aktive kilden, med
1 410 flere M5-rader før ukefilter.
Den påfølgende kontrollen av månedsdekningen gjenskapte alle 30
årshashene for 4 003 sammenhengende dagsposisjoner per horisont.
Intervallene telles i året de slutter. Kildebolkene beviser minst én
vurdering hver måned januar 2011–november 2025. For steg 80 er det minst
1 753 kjente tidsutfall ved +60 per måned januar 2025–juni 2026. Dermed
er alle 186 månedene berørt. Se `passage_calendar_exclusions` i policy.

Uten omfiltrering av v1 gir 31 kjente klokkeavvik ved bolkgrenser i
2006–2010 høyst 150 sammenhengende D1 før neste avvik. Selv en tenkt
fortsettelse fra etter siste kjente konflikt før starten på v2 gir høyst
440 D1 før 2011. Minstekravet er 471. To beregninger stemte for alle
34 tidsrom. Ingen kilder er skjøtt sammen.

### Kontroll av tidsgrenser for en urørt OANDA-måned

**Ingen kvalifisert måned eller ny måling av edge.** Kun syntetiske tester
og kontroll av eksisterende metadata. Ingen ny trening, åpning av vekter,
lesing av markedsrader eller endring av TEST. Se
`short_untouched_oanda_offline_study.temporal_scope` i policy.

Skill de to modellene. Førstepasseringsmodellen ved steg 80 har
treningsgrense 1. januar 2025 UTC. I den separate OANDA-studien er
2019–2020 en innledende periode. Kandidaten ved steg 5 171 brukte også
2025 i normalisering og vektoppdateringer. Seks frosne kvitteringer og
normaliseringen på 354 550 rader bekrefter grensen 1. januar 2026 UTC.
Referansene er fryst ved 1. januar 2025 UTC. Første halvår 2026 er
gjenbrukt DEV. Begge grenser er eksklusive.

Den tidligere skåreren åpnet en syntetisk fasit for februar 2025 og
januar 2026. Den godtok også to H1-mål med fem minutters varighet.
Ingen reell skåring er registrert for denne studien.
[Prognosekoden](gx1/audit/native_m5_untouched_oanda_forecast_v1.py)
og [skåreren](gx1/audit/native_m5_untouched_oanda_side_score_v1.py)
avviser nå overlapp før henholdsvis modellkall og arkiv- eller fasitoppslag.
Alle kjente stolper må ha riktig UTC-start og varighet for sin tidsramme.
Manglende observasjoner forblir ukjente.

22 fokuserte tester besto. Egne motprøver avviste alle 18 månedene i
2025 og første halvår 2026, og ett nanosekunds feil i start eller
varighet på hver av fem tidsrammer. Dato alene gir aldri adgang.
Kilde, første observerte mål, fysisk TEST-skille og måned må fortsatt
kvalifiseres før bruk.

### En ny kilde må dekke minst 471 lukkede D1-barer

**Ingen ny skåringsperiode er klar.** Kildekontrollen fant de samme ti
native M5-manifeststiene som 17. desember. Ingen dokumentert historisk
pauseplan er kvalifisert. Ukekalenderen står. Ingen nye rådata,
modellkall, trening, DEV- eller TEST-lesing. Se
`paired_path_goal.evidence.fresh_d1_history` i policy.

**Hvorfor 471?** I den faktiske inngangen ved steg 80 er D1-kolonne
12 (fra null) `ema200_slope_atr`. Første EMA trenger 200 observasjoner.
Helningen bruker også EMA fra 20 barer tidligere. Dermed kan rad 220
være første gyldige rad. 252 sammenhengende, gyldige rader krever
minst 219 + 252 = 471 lukkede dagsbarer på en ny akse uten forhistorie.
Andre felt og datagap kan kreve mer. Cachen `a01de76521d9` har null
oppvarmingsrader i det beholdte utsnittet etter tidligere beregning.

**Hva vi har.** Det separate opptaket 1. oktober–5. november inneholder
6 888 M5-rader. Kvittering `9539bd03872b` oppgir 25 rader i ATR-flaten.
ATR tar med første deldøgn. V4 utelater det og kan her ha høyst 24
lukkede D1-barer. [To syntetiske tester](tests/test_htf_v4_per_bar_contract.py)
gjenskapte forskjellen og prøvde vinduet med alle 256 D1-feltene.
252 og 470 dagsbarer ble avvist. Ved 471 godtok vinduseieren rad
220–471. Ni fokuserte tester besto.

**Øvre grense ved 20. desember 2026 kl. 00 UTC.** Anta alle M5-starter
utenfor ukestengingen, resampling kl. 22 UTC og ingen andre mangler.
En uavhengig telling med lokal New York-tid ga samme D1-akse.

| Hypotetisk start UTC | Høyst lukkede D1 | Tidligste M5-beslutning med 471 D1 i dette regnestykket |
|---|---:|---|
| 1. juli 2026 kl. 00 | 122 | 20. april 2028 kl. 22 UTC |
| 1. september 2026 kl. 00 | 78 | 21. juni 2028 kl. 22 UTC |
| 1. oktober 2026 kl. 13.25 | 56 | 23. juli 2028 kl. 22.05 UTC |

Dette er regneeksempler for nye sammenhengende kilder. Ingen av datoene
gir adgang til TEST eller bekrefter faktisk dekning. De 56 forutsetter
fortsettelse etter 5. november. Før score må kilden i tillegg være
fysisk atskilt fra TEST og kvalifisert etter
[fem-TF-protokollen](docs/NATIVE_FIVE_TF_PROSPECTIVE_DEV.md).

### Behold opprinnelig AdamW. Ingen ny trening eller påvist edge

**Beslutning.** Avslutt forsøket med felles skalering av utgangslagets
steg. Et mindre steg gir bedre retningsskille lokalt, samtidig som både
tapene og OPP-overskuddet øker. Et større steg svekker skillet. Vi brukte
bare ADAMW 001 og READOUT 001 fra fryst steg 80. Ingen nye modellkall
eller rådata. Den lille treningstesten MFIT er allerede gjennomført
og forkastet. Ingen aktiv eller klargjort plan. TEST er forseglet.

**Kontroll.** Hvert av 32 forslag i sekvensmodellen er vurdert på
de øvrige 31 batchene. Vi grupperer etter året som leverte forslaget.
Raden for 2023 viser dermed virkningen av forslag fra 2023 på blandede
år. I SWING-tabellen under er selve utfallene fra 2023.

| Forslag fra | Skille +60 | Retningstap | Samlet tap | OPP minus NED +60 |
|---|---:|---:|---:|---:|
| 2021 | −10,313 | −42,704 | −219,642 | −1 245,938 |
| 2022 | −3,884 | −69,889 | −188,034 | −1 923,322 |
| 2023 | −14,300 | −51,067 | −230,668 | −1 470,636 |
| 2024 | −5,066 | −29,736 | −168,474 | −734,031 |
| Alle | −8,391 | −48,349 | −201,704 | −1 343,482 |

Bidrag fra utgangslaget i milliondeler. Gang med (faktor − 1) for
endringen fra vanlig AdamW. Delte lag, klipping og momenter lå fast.
Høyere skille er ønsket, de tre andre målene skulle ikke øke.
Ingen faktor oppfyller dette. Spørsmålet ble bundet i `cbe53864f`.
424 kontroller av bidrag og summer ga maks avvik 1,22 × 10⁻¹⁷ eller mindre.

**Ekstra regnekontroll.** Selv med hver sin faktor for delte lag og
utgangslag gir samme lineære anslag samlet
Δskille ≈ 0,014840 × Δsamlet tap + 0,111642 × Δretningstap.
Løs to likninger, én per laggruppe, med lagrede bidrag som eksakte
brøker. Begge koeffisienter var positive i alle fem rader også ved
ny beregning fra READOUT og differansen til hele steget. Bedre skille
krever da minst ett høyere tap. Dette gjelder bare de to lokale
retningene ved steg 80. En faktisk treningsbane kan endre begge.
Se `paired_path_goal.evidence.passage_step_scale`.

### SWING 002 er fullført. Behold dagens koding

**Beslutning.** [Kontrollen](gx1/audit/native_m5_passage_swing_v1.py)
gir ingen grunn til å endre modellen eller starte ny trening. Vi holdt
kontrollpunkt, rader, koding av alle andre felt og hele dataflyten fast.
I minnet erstattet vi ekspansjon og sammentrekning med middelverdien
av de to oppslagene i sekvens og av de to råkolonnene i kompakt.
Dette isolerer kodene 1 og 2 i dette feltet. Andre felt kan inneholde
samme informasjon. Det var ingen vektoppdatering eller endring på disk
av modell eller data. Ingen DEV, TEST eller handel.

**Konsum.** 8 192 TRAIN-rader fra SIDE_PRIMARY ved steg 80. For hver av de
23 kombinasjonene av modell, tidspunkt eller historikk og inngang ble
fem koder fulgt. De 107 kombinasjonene som forekom på panelet, ga alle
utslag i gradienten for entydige treff. For hver slik kode og inngang
var antall rader med kontakt lik antall rader med entydig treff og den
koden. Kode 4 (likhet eller oppvarming) manglet i både siste verdi og
historikk på H4 og D1 i begge modeller. Kun syntetisk dekning for disse
åtte kombinasjonene. M5 ved utstedelse er identisk med lokalt felt og
inngår bare én gang i kompakt. Ikke summer radantall på tvers av historikk.

**Virkning.** Endringen påvirket logitter på alle 8 192 rader i hver modell.
For å vise jevn nytte av skillet måtte originalen gi både lavere tap
per entydig treff og bedre retnings-Brier ved +60 i hvert år. Dette
skjedde i 2022 og 2023 for sekvens og i 2021, 2022 og 2024 for kompakt.

| Sekvens | Original | Slått sammen | Original 2023 | Slått sammen 2023 |
|---|---:|---:|---:|---:|
| AUC retning +60 | 0,489223 | 0,485312 | 0,518942 | 0,515805 |
| Brier retning +60 | 0,25033180 | 0,25033007 | 0,25035454 | 0,25035737 |
| Tap per entydig treff | 0,69374669 | 0,69374816 | 0,69388076 | 0,69388947 |
| Samlet tap per utstedelse | 1,707645 | 1,707286 | 1,733168 | 1,731739 |
| Gjennomsnittlig P(OPP) +60 | 51,885 % | 51,875 % | 51,868 % | 51,854 % |
| Gjennomsnittlig P(treff) +60 | 99,945 % | 99,946 % | 99,995 % | 99,995 % |
| Brier treff +60 | 0,00050990 | 0,00050895 | 0,00099105 | 0,00099105 |

Begge sekvensvariantene valgte OPP i alle 8 182 gyldige tilfeller,
inkludert 2 048 i 2023. Retning ved +60 bruker 7 507 felles utfall
(3 768 OPP), derav 1 866 i 2023 (932 OPP). Tap for entydig side
bruker 7 553 treff (1 879 i 2023). Treff uansett side ved +60 forekom
i 8 104 av 8 107 kjente tilfeller (2 015 av 2 017 i 2023). Dette er
første passering av 0,5 ATR etter ankeret ved +5, ingen treffrate
for markedsretning. Gjenbrukt TRAIN gir ingen uavhengig bekreftelse.

**Kontroll.** Begge logittstrømmer og hele den historiske skåren var
identiske med SIDE_PRIMARY. Korrigerte sekvenstall var identiske med
RANK 80_80. Vi brukte bare korrigert metode i tabellen. Årssummer,
antall, gradientkontakt og kontrollen fra MFIT ble sammenholdt i 1 962
tallkontroller med største avvik 6,67 × 10⁻¹⁶ eller mindre. Samlet AUC
ble kontrollert direkte mot referansen. 112 fokuserte tester besto.

Kilde `3957dbf2e`, plan `f3118f2d8c3e`, terminal `c82b6a8dac60`,
resultat `733a95d88498`, SOURCE `96ca3b2f2ac7`, FINAL `fa4f547935bd`.
196 og 10 medlemmer lest tilbake på samme disk. Radrekkefølge
`a4bbd3dea07b`, kontrollpunkt `0102b61a6f5d` før og etter. 310,58 s,
198 målinger, maks 55 °C GPU, 62 °C minne, 152,79 W og 3 430 MiB.
Se `paired_path_goal.evidence.passage_swing`.

### SWING 001 er avbrutt og forbrukt

Etter 32 blokker avviste `SWING_STATE` kontrollen. Ingen resultatfil.
SIDE_PRIMARY og RANK 80_80 har identiske sekvenslogiter på samme panel,
men forskjellige tall i fem felt ved +10 minutter etter rettelsen av
like rangeringer i `7a728151e`. Kravet om identisk skår på tvers av disse
to metodene kan dermed ikke oppfylles ved korrekt reproduksjon. Ingen
slutning om modellnytte fra avbruddet. Kilde `ae14d5a0b`, plan
`a89781b5c59e`, terminal `497cf7ffd5e0`, SOURCE `3f7b8e3a0d6a`,
FINAL `6a36e137eb67`. 189 og 9 filer kontrollert på samme disk.
Ingen relansering.

### Behold opprinnelig batchutvalg som kontroll

**Forkastet.** Vi undersøkte om spredning over tolv tidsgrupper per år
reduserte variasjonen i to retningsmål ved INITIAL. Begge måtte få
lavere samlet varians uten økning i noe år. Vi brukte utelukkende
aggregerte TRAIN-tall fra SCHEDULE_COVERAGE `731a0d4faf4e`. Ingen batch
ble trukket. Ingen nye modellkall, vekter, rådata, DEV eller TEST.
Se `passage_schedule_coverage.strata_review` i policy.

De første 32 batchene lå fast. For de neste 48 beholdt vi samme hele
batcher som mulige valg, 12 per år à 256 rader. De ufullstendige
sluttbatchene var utelatt. Del N mulige batcher i grupper ved
`floor(k × N / 12)` fra alle N sirkulære startpunkt med lik vekt.
Innen hvert startpunkt regnet vi på ett uavhengig, uniformt valg per
gruppe. Hver batch har fortsatt sannsynlighet 12/N. Referansen er alle
sirkulære forskyvninger av de opprinnelige tolv posisjonene per år.

| Varians delt på referansens varians | Videreføring | OPP-nivå |
|---|---:|---:|
| 2021 | 1,064264 | 1,244044 |
| 2022 | 1,148581 | 1,039671 |
| 2023 | 1,190386 | 0,824853 |
| 2024 | 1,082259 | 0,662448 |
| Samlet | 1,118580 | 0,905194 |

Lavere enn 1 er bedre. Dette gjelder variasjon ved valg av treningsdata.
Ingen ny prognosegevinst er beregnet. Spørsmålet var bundet i policy
`49d82f85191a`. Betinget varians per startpunkt og parkontroll med felles
inkluderingssannsynligheter stemte med avvik under 1,15 × 10⁻¹⁶.
90 kontroller besto. Ingen ny trening er kvalifisert.

### PATH_HISTORY 001 er fullført. Ingen stabil retning mot eldre skårer

**Beslutning.** Avslutt oppdelingen av skårene ved steg 80. Ingen av
modellene ga stabilt skille i de fire årene. Bruk opprinnelig AdamW som
kontroll. Verken ny trening, endret valg av retning eller økonomisk
edge er kvalifisert. Se `paired_path_goal.evidence.passage_path_history`.

**Bare eldre skårer.** [Kontrollen](gx1/audit/native_m5_passage_path_history_v1.py)
sammenlignet hver ny skår med alle eldre skårer i samme UTC-måned,
femminutt i New York og siste M5-retning. Ingen utfall bestemte hvilke
eldre skårer som kom med. Av 235 046 TRAIN-utstedelser hadde 209 199
mellom én og 17 eldre skårer. 25 847 var først i sin gruppe. Alle
1 024 385 par hadde minst 24 timers avstand. Modellen hadde allerede
brukt batcher fra alle fire år. Dette er ingen uavhengig fremovertest.

Høyere, lik og lavere skår gir +1, 0 og −1 mot hver eldre skår.
Bruk gjennomsnittet per ny utstedelse. Tabellen viser forskjellen i
gjennomsnittlig rang mellom utfallsgruppene ved +60. Positivt er ønsket.
Enheten er rangpoeng. Tallene er verken AUC eller treffprosent.
Retningen på skårene og beregningen av prisuro følger PATH_CONTEXT.

| Sammenligning | Første gruppe | Andre gruppe | Sekvens | Kompakt | Lav prisuro |
|---|---:|---:|---:|---:|---:|
| Bare NED mot øvrige kjente | 40 926 | 164 314 | −0,008429 | −0,006171 | +0,019468 |
| Bare OPP mot øvrige kjente | 41 118 | 163 977 | +0,000127 | −0,009551 | +0,010636 |
| Bare NED mot bare OPP | 40 926 | 41 118 | −0,006634 | −0,012548 | +0,006783 |
| Én grense mot begge | 82 044 | 120 911 | −0,004247 | +0,003085 | +0,020413 |

**Bare NED mot bare OPP.** I 2023 fikk sekvens −0,015461 og kompakt
+0,001214. Samlet omfattet 2,5–97,5-persentilene fra 10 000 parede
trekk av 16 kvartaler null for alle tre skårene. Vi gjenskapte også de
84 756 parene med ulik ensidig retning fra PATH_CONTEXT. I en beskrivende
oppdeling rundt 0,5 var kompaktmodellens AUC 0,485759. Bidrag knyttet til
det tidligere utfallet var −0,010931 og til det senere −0,003310. Det
siste intervallet var −0,009104 til +0,002388. Ingen støtte for å snu valg.

**Prisuro.** For én grense mot begge fikk lav prisuro positivt skille
i alle fire år på kjente utfall, med kvartalsintervall +0,011479 til
+0,029398. 6 132 manglet entydig fasit og 112 traff ingen grense.
Separate verstefall for gruppenes gjennomsnitt ga en konservativ nedre
grense på −0,020278. Yttergrensen er ikke et observert resultat.
Ingen skår besto samtlige krav.

**Kontroll.** Kilde `b6085bf77`, plan `0778a2734d62`, resultat
`cd1350957144`, terminal `7c565b6b20f4`, SOURCE `bc778e12192c`,
FINAL `395e536c13d7`. 189 og 10 medlemmer lest tilbake på samme disk.
105 tester og 1 093 uavhengige kontroller. Identiske rader, rang og
antall tidligere skårer. Største avvik i summer 1,26 × 10⁻¹² eller
mindre. 11,19 s. Ingen modellkall, trening, ny DEV, TEST eller aktiv jobb.

### PATH_CONTEXT 001 er fullført. NED-rangeringen holdt ikke ved samme klokkeslett

**Ingen påvist retningsfordel.** Sekvens valgte fortsatt OPP på alle
235 046 sammenlignbare TRAIN-rader. Verken sekvens eller kompakt besto
[kontrollen](gx1/audit/native_m5_passage_path_context_v1.py) av de fryste
skårene ved steg 80. Vi har forkastet dette grunnlaget for mer trening.
Se `paired_path_goal.evidence.passage_path_context` i NEXT_RUN_POLICY.

**Hva endret seg?** På samme +60-utfall gjenskapte vi alle månedstallene
for par og rangering per motutfall fra SOLO_RANK. Samme UTC-måned og
siste M5-fortegn ga 0,513900 i AUC for bare NED på sekvens. Ved krav
om en mulig motpart på samme femminutt i New York sto 193 066 av 230 538
kjente utfall igjen, med 45 848 av 45 890 positive. På disse radene var
AUC 0,508186 uten krav om likt klokkeslett i hvert par. Kravet i selve
parene ga 0,500836. For bare OPP beholdt vi 195 193 av 230 334 med
46 214 av 46 256 positive. Ukjent fasit behandles som i SOLO_RANK.

**Samme par innen måned, fortegn og klokkeslett.** Referansen rangerer
lav prisuro høyt. Den bruker `−(høy − lav) / ATR14` fra siste M5-bar
som var lukket ved utstedelse. Hver
modell bruker sin opprinnelige OPP-skår for bare OPP og NED-orientering
for øvrige rader i tabellen. Ingen like skårer i disse parene. Siste
rad samler begge ensidige utfall mot baner som nådde begge grenser.

| Sammenligning | Par | Sekvens | Kompakt | Lav prisuro |
|---|---:|---:|---:|---:|
| Bare NED mot øvrige kjente | 311 627 | 0,500836 | 0,488950 | 0,509439 |
| Bare OPP mot øvrige kjente | 314 143 | 0,503373 | 0,492919 | 0,507231 |
| Bare NED mot bare OPP | 84 756 | 0,503103 | 0,485759 | 0,500212 |
| Én grense mot begge | 452 677 | 0,499323 | 0,497662 | 0,512067 |

**Stabilitet.** Årsvis 2021–2024 fikk sekvens for bare NED 0,506432,
0,499736, 0,496166 og 0,502086. I 2023 fikk lav prisuro 0,513286.
Ved 10 000 parede trekk av 16 kalenderkvartaler ble 2,5–97,5-persentilene
0,495733–0,505608 for sekvens og −0,015717 til −0,002683 for differansen
mot lav prisuro. For bare NED mot bare OPP var intervallet 0,494209–0,511998
for sekvens og 0,473616–0,496746 for kompakt. En senere skår kan gjenspeile
et tidligere utfall. Ingen prognoser er snudd eller valgt i ettertid.

**Prisuro.** Mot treff på begge sider i samme bar fikk lav prisuro
0,545069 på 48 392 par. Mot treff i ulike barer fikk den 0,508117
på 404 285 par. Samlet lå den over 0,5 i 16 av 16 kvartaler for én
grense mot begge. Det skiller prisforløp uten å angi stabil retning.
Parene er avhengige, og hele analysen gjelder gjenbrukt TRAIN.

**Kontroll.** Kilde `e15e33213`, plan `9f2515420b9f`, resultat
`e8be19f82645`, terminal `fd917f21fff6`, SOURCE `00007775efe4`,
FINAL `4416a9e53919`. 187 og 10 medlemmer lest tilbake på samme disk.
98 tester og 956 uavhengige kontroller. Åtte nullbredder krevde samme
fortegn på flyttallsnull for identiske byte. Største tallavvik 0.
13,17 s. Ingen modellkall, trening, DEV-skåring, TEST eller aktiv jobb.

### SOLO_RANK 001 er fullført. Bare NED for sekvens besto rangkontrollen på TRAIN

**Fortsatt ingen påvist retningsfordel.** [Kontrollen](gx1/audit/native_m5_passage_solo_rank_v1.py)
gjelder de opprinnelige skårene ved steg 80 på 235 046 sammenlignbare
utstedelser fra 2021–2024. Sekvens valgte OPP i alle tilfeller. Svakere
OPP-skår rangerte likevel baner med bare NED høyere enn de øvrige banene.
Ingen prognose ble endret. Se `paired_path_goal.evidence.passage_solo_rank`.

**Samme måned og siste M5-retning.** Fra +5 til +60 ved 0,5 M5-ATR.
Kjent treff på motsatt side utelukker at bare den undersøkte grensen ble nådd, også
når senere priser mangler. 46 256 av 230 334 kjente utfall ga bare OPP.
45 890 av 230 538 ga bare NED. Henholdsvis 4 712 og 4 508 var ukjente.
Begge rekkefølger, treff i samme bar og ingen treff inngår i sammenligningen.
Lik skår teller et halvt par. Både alltid OPP og siste M5 gir AUC 0,5
innen samme fortegn. Dagskolonnen krever også samme UTC-dag.
Siste kolonne teller femminuttersposisjoner i timen med måneds-AUC over 0,5.

| Modell | Mål | Måned | Dag | Posisjoner av 12 |
|---|---|---:|---:|---:|
| Sekvens | Bare NED | 0,513900 | 0,508918 | 12 |
| Sekvens | Bare OPP | 0,493742 | 0,488725 | 2 |
| Kompakt | Bare NED | 0,477970 | 0,445950 | 0 |
| Kompakt | Bare OPP | 0,504445 | 0,477024 | 8 |

**Stabilitet.** Sekvens for bare NED slo 0,5 i 35 av 47 måneder og
14 av 16 kvartaler. Årsvis innen måned var AUC 0,523849, 0,511678,
0,510076 og 0,511643. Ved 10 000 parede trekk av kvartaler ble
2,5–97,5-persentilene 0,507438–0,519909 for måned og 0,502851–0,514710
for dag. Dette er overlappende, gjenbrukte TRAIN-data.

**Hva skiller skåren?** Av 90 914 541 par var det 2 527 359 flere
riktig enn feil rangerte. 2 133 380 (84,41 %) kom fra sammenligninger
med begge grenser nådd. Derav 992 405 ved treff i samme bar. Mot bare
OPP var AUC 0,505947. Hvis alle ukjente får den minst gunstige fasiten
for rangeringen innen måned og fortegn, gjenstår kun 2 171 par i pluss.
Dette gjelder mulige utfall, ingen statistisk sikkerhetsmargin.

**Kontroll.** Kilde `cec93e3a8`, plan `6c159c4ca013`, resultat
`e9b8372acb65`, terminal `957f09cedf3b`, SOURCE `bc6ec364d7d4`,
FINAL `58b0afef0921`. 184 og 10 medlemmer lest tilbake på samme disk.
99 tester, 1 663 uavhengige kontroller uten avvik. 13,46 s. Ingen
modellkall, trening, ny DEV-skåring, TEST eller aktiv kjøring.

### ORDERED_CHECK 001 er fullført. Kompakt slo alltid OPP i 2023 og tapte i 2024

**Ingen stabil retningsfordel eller påvist netto.** Steg 80 ga OPP på
alle 235 046 sammenlignbare utstedelser for sekvensmodellen. Kompakt
valgte OPP på 100 559 og NED på 134 487. Alle valg er de opprinnelige
fra SIGN_OFFSETS `cc6ca46532a9`. Ingen modellkall, vektoppdateringer,
DEV-skåring, TEST eller handel. Ingen klargjort eller aktiv jobb.
Se `paired_path_goal.evidence.passage_ordered_check` i NEXT_RUN_POLICY.

**Hele utvalget ved +60.** [Kontrollen](gx1/audit/native_m5_passage_ordered_check_v1.py)
bruker de samme 237 056 TRAIN-radene fra 2021–2024 og samme +5-anker.
Et sammenlignbart valg krever tilgjengelig prognose og kjent, ulik siste
M5-slutt. Vi teller hvor ofte kun grensen i valgt retning ble nådd innen
+60 ved uendret 0,5 M5-ATR. 46 256 fikk bare OPP og 45 890 bare NED.
Begge grenser ble nådd i samme første bar på 16 329 rader, OPP før NED
på 59 202 og NED før OPP på 60 243. 127 hadde ingen treff.
2 221 manglet første utfall og 4 778 hadde ukjent andre utfall.

**Kompakt mot alltid OPP.** Tabellen viser antall ekstra tilfeller der
utelukkende valgt grense ble nådd. Bare ulike valg kan endre differansen.
Ved ukjent andre treff kan bare den kjente første siden ende alene.
Vi summerte minst og mest gunstige bidrag per år. Dette er yttergrenser
for manglende fasit. De sier ingenting om statistisk usikkerhet.

| År | Valg | Uavklart | Nedre | Kjent bidrag | Øvre |
|---|---:|---:|---:|---:|---:|
| 2021 | 52626 | 1551 | −944 | −160 | +690 |
| 2022 | 60717 | 1859 | −335 | +518 | +1243 |
| 2023 | 60700 | 1852 | +22 | +306 | +667 |
| 2024 | 61003 | 1737 | −702 | −372 | −92 |
| Samlet | 235046 | 6999 | −1959 | +292 | +2508 |

I 2023 ga NED-valgene 4 727 tilfeller med bare NED mot 4 421 med
bare OPP. Selv om 146 ukjente første treff og 138 ukjente etter OPP
alle gikk imot, gjensto 22. I 2024 ga NED-valgene 3 982 mot 4 354.
Selv om 136 ukjente og 144 ukjente etter NED alle gikk i favør, manglet
92. Mot siste M5 var samlet nedre og øvre grense −2 128 og +5 024.
270 små kontrolltilfeller og direkte opptelling av NED-valgene bekreftet
regnestykket. Årsforskjellen kan ikke forklares av ukjent fasit alene.

**Etterkontroll av de 92 146 entydig ensidige banene.** Utvalget er
kjent først i ettertid. Bruk det aldri til å velge prognoser. Kolonnene
viser antall tilfeller, treff og rangering innen år. Samlet AUC i siste
rad inkluderer par fra ulike år. Balansert treff for sekvens var 50 %.

| År | Kun én side | Alltid OPP | Kompakt | Balansert kompakt % | AUC kompakt | AUC sekvens |
|---|---:|---:|---:|---:|---:|---:|
| 2021 | 20703 | 10440 | 10280 | 49,968 | 0,493809 | 0,504668 |
| 2022 | 23475 | 11490 | 12008 | 50,733 | 0,503059 | 0,502065 |
| 2023 | 24266 | 12040 | 12346 | 50,972 | 0,504618 | 0,503037 |
| 2024 | 23702 | 12286 | 11914 | 49,721 | 0,490321 | 0,496045 |
| Samlet | 92146 | 46256 | 46548 | 50,540 | 0,501660 | 0,500988 |

Vektet etter antall OPP/NED-par innen hvert år fikk kompakt AUC
0,498272 og sekvens 0,501272. Ingen av modellene viste stabilt skille.

**Tap og verifikasjon.** Alle 5 383 427 eksponeringer og 178 027 treff
på motsatt side ble gjenskapt fra OHLC. 2021 ga bare tidligere grunnlag.
721 grupper i 2022–2024 ga riktig gradienttegn og nøyaktig null utenfor
observert risiko på tidsreferansens logitter. Ingen gradient på modellvekter.
Uavhengig opptelling og rangering ga null avvik. Maksimalt avvik i
skår mot separat beregning på samme logitter var 1,67 × 10⁻¹⁶.
Dette bekrefter tapsberegningen. Ingen ny prediksjonsevne er påvist.

Kilde `2b5975ac8`, plan `cbda8eddb92d`, resultat `57d103fecf5e`,
terminal `e7a8037e78a8`, SOURCE `3c0b6f4a25d6`, FINAL `dfc35ae29c67`.
182 og 10 medlemmer lest tilbake på samme disk. 114 målrettede tester
bestått, 390 uavhengige kontroller, 20,81 s kjøring. Ingen omstart
eller relansering. Den lille MFIT-testen er forbrukt.

### Tidsreferanse for andre passering er kontrollert på aggregerte TRAIN-tall

**Ingen påvist retningsfordel.** Vi beholder én enkel referanse som en
senere modell må slå. Den beregner sannsynlighet for et nytt treff i den
aktuelle baren gitt kjent første side og at motsatt grense ennå ikke er nådd.
Den sier ingenting om hvor godt vi kan forutsi den første siden. Ingen
trening, nye markedsprognoser eller tilgang til DEV eller TEST.

[Referansen](gx1/models/native_m5_ordered_passage_v1.py) bruker bare tidligere
år med ferdig modnet fasit. Fra +15 er sannsynligheten omvendt proporsjonal
med antall femminutter siden +5. Normalisering per første side bevarer
forventet antall treff på tidligere års eksponeringer. Kontroll er én fast
sannsynlighet per første side fra de samme årene. Lavere er bedre for
begge tap. Hver kolonne bruker alle observerte barer under risiko.
Barene overlapper, og TRAIN er gjenbrukt.

| År | Barer | Logtap fast | Logtap tid | Brier fast | Brier tid |
|---|---:|---:|---:|---:|---:|
| 2022 | 1378382 | 0,147046 | 0,128511 | 0,032470 | 0,031056 |
| 2023 | 1393237 | 0,144518 | 0,127218 | 0,031772 | 0,030493 |
| 2024 | 1416806 | 0,144230 | 0,125605 | 0,031682 | 0,030292 |

**Kalibrering.** Begge tap falt for hver første side i alle tre årene.
I 2023 anslo tidsreferansen 22,28 % ved +15 mot observerte 15,62 %,
4,05 % ved +60 mot 4,51 % og 0,95 % ved +240 mot 0,90 %. Årssnittet
var 3,34 % mot 3,29 %. Tidsreferansen overvurderte +15 og undervurderte
+60 alle tre år. Et bedre samlet tap gir ingen garanti for riktig nivå.

**Dekning.** Begge utfall var observert for begge rekkefølger ved 182,
203 og 217 av 286 tidspunkter i de respektive tidligere årene samlet.
Siste 13 tidspunkt per side mangler eksponering i hele kontrollen.
Alle slike anslag er ekstrapolering. Ingen utglatting av manglende fasit.

**Bevis.** Se `passage_ordered_synthetic` i policy. Bare den verifiserte
OPPOSITE-kvitteringen og tilhørende metadata ble brukt. Ingen nye prisfiler
åpnet. Uavhengig tapsberegning ga maksimalt avvik 6,94 × 10⁻¹⁷.
54 tester bestått. Etter konvertering til utgangslagets format var største
skåravvik 6,42 × 10⁻¹⁰. Ingen av de seks sammenligningene endret fortegn.
Radvis kontroll er fullført i ORDERED_CHECK 001 ovenfor.

### Andre passering er kontrollert syntetisk. Ingen aktiv trening

[Den isolerte varianten](gx1/models/native_m5_ordered_passage_v1.py)
beregner sannsynlighet for NED etter OPP og OPP etter NED fra samme
+5-anker. Prognosen summerer over mulige første treff uten å se fasiten.
Tid siden utstedelse deles mellom to utgangspunkter som i den opprinnelige
modellen. Ulike første trefftider samles for samme side ved hvert tidspunkt.
Det er en forenkling som må etterprøves. Første mulige nye hendelse er
ved +15. Ukjent rekkefølge i én bar gir ingen senere retningsgradient.
Et prishull avslutter observasjonen. Planlagt stenging gir ingen ny risiko.

**Avgrensning.** Det separate tapet har ingen gradient til eksisterende
vekter eller felles representasjon. Dette løser ikke OPP-skjevheten.
Varianten krever en eksplisitt referanse. Se tidskontrollen ovenfor.
Ingen kobling til trener, modellvekter, ny DEV-skåring eller TEST.
Se `paired_path_goal.evidence.passage_ordered_synthetic`.

**Verifikasjon.** [Regresjonstestene](tests/test_native_m5_ordered_passage_v1.py)
dekker blant annet at en stenging før et hull teller med i kjent tidsrom
og at svært små sannsynligheter bevares. Begge feilene ble rettet i den
nye koden. 45 tester bestått. Uavhengig kontroll av 7 776 korte forløp
ga 4 600 eksponeringer og 2 300 hendelser. Maksimalt absolutt avvik i
tap var 2,23 × 10⁻¹⁶ og i gradient 8,68 × 10⁻¹⁹ avrundet opp.
En separat beregning med seks tilstander gjenskapte 110 592
sannsynligheter på 64 syntetiske forløp. Avvik for den opprinnelige
førstetreffprognosen var høyst 6,67 × 10⁻¹⁶.

### OPPOSITE 001 er fullført. Begge grenser ble nådd i 56,39 % av parene ved +60

**Ingen ny trening eller påvist edge.** [Kontrollen](gx1/audit/native_m5_passage_opposite_v1.py)
følger samme TRAIN-rader og begge grenser på 0,5 M5-ATR fra +5.
Etter et entydig første treff teller vi første senere M5-bar som når
motsatt grense. Samme bar gir ukjent rekkefølge. En manglende forventet
bar avbryter observasjonen av et uavklart treff. En allerede observert
hendelse beholdes. Ingen modellkall, endrede vekter, DEV-skåring eller TEST.
Se `paired_path_goal.evidence.passage_opposite` i NEXT_RUN_POLICY.

**Samme par som ved +60 i LEAD_COVERAGE.** Blant 129 884 tilfeller der
første treff og sluttretning stemte overens, nådde 42 686 også motsatt
grense. Av 78 728 avvik hadde 74 946 et slikt treff. Prosentene i de
to siste gruppene er betinget på henholdsvis samsvar og avvik. Begge
gruppene er kjent først i ettertid.

| År | Par | Begge | % | Begge ved samsvar | % | Begge ved avvik | % |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2021 | 46394 | 25927 | 55,884 | 9374 | 32,427 | 16553 | 94,664 |
| 2022 | 54057 | 30888 | 57,140 | 11196 | 33,495 | 19692 | 95,449 |
| 2023 | 54019 | 30074 | 55,673 | 10930 | 32,268 | 19144 | 95,026 |
| 2024 | 54142 | 30743 | 56,782 | 11186 | 33,216 | 19557 | 95,563 |
| Samlet | 208612 | 117632 | 56,388 | 42686 | 32,865 | 74946 | 95,196 |

**Alle 237 056 rader ved +60.** 59 644 nådde først OPP så NED og
60 635 motsatt vei. 92 822 hadde kun én kjent side uten brudd, 16 440
begge i første treffbar, 4 807 mistet observasjonen etter første treff,
2 575 hadde ukjent første utfall og 133 ingen treff i kjent forløp.

**Tilgjengelig for læring.** Ved +60 var 96 019 åpne observasjoner
fortsatt relevante for det andre treffet, mot 126 for det første.
I 2023 var det 25 261 og 35. Over alle tidspunkt var det 5 383 427 og
341 214 slike observasjoner. De overlapper. Etter +150 var det ytterligere
24 030 treff på motsatt side. Siste observerte andre treff kom ved +1250.
Den syntetiske kontrollen er utført. Predikerbarhet, kalibrering,
OPP-skjevhet og netto er fortsatt uavklart.

**Kontroll.** Kilde `03710070f`, plan `5da8da994acc`, resultat
`e9d0b86da229`, terminal `d3181daff814`, SOURCE `1c9ed1c6ed88`,
FINAL `1498e08da3d2`. 178 og 10 medlemmer lest tilbake på samme disk.
85 tester. 9,44 s kjøretid. Uavhengig beregning av tidligste passering
for høy og lav hver for seg ga null avvik i 21 828 nye og 109 080
tidligere tellefelt, inkludert kontrollen ved +10 og +60.

### LEAD_COVERAGE 001 er fullført. Første treff sier stadig mindre om senere sluttretning

**Ingen retningsfordel påvist.** [Målingen](gx1/audit/native_m5_passage_lead_coverage_v1.py)
skiller fasitene over de 288 femminuttspunktene på samme TRAIN-grunnlag.
De lagrede prognosene fra steg 80 (`cc6ca46532a9`) er bare brukt ved
+60 for å bekrefte CLOSE_AGREEMENT. Ingen trening eller modellkall.
Se `paired_path_goal.evidence.passage_lead_coverage` i NEXT_RUN_POLICY.

**Tid i minutter fra utstedelse.** 237 056 rader etter avstandskrav til
treningsbatchene. Anker er observert M5-slutt ved +5 på 236 176 rader.
166 var planlagt stengt og 714 manglet. De tre første tallkolonnene
gjelder alle beholdte rader. Begge priser krever anker og eksakt slutt.
Hel bane krever også alle forventede åpne barer. Under risiko teller åpne
observasjoner som fortsatt bidrar til første treff, inkludert treffbaren.
Par krever dessuten at kalenderen tillater prognose, siste M5-endring er
kjent og ulik null, første side entydig og sluttendringen ulik null.
Samsvar gjelder to observerte utfall. Det måler ikke modelltreff.

| Min | Begge priser | Hel bane | Under risiko | Par | Enige | Samsvar % |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 235301 | 235301 | 235301 | 153966 | 140943 | 91,542 |
| 30 | 231849 | 231806 | 4228 | 211639 | 146197 | 69,078 |
| 60 | 226693 | 226585 | 126 | 208612 | 129884 | 62,261 |
| 240 | 219039 | 195381 | 0 | 178597 | 99284 | 55,591 |
| 720 | 202219 | 112489 | 0 | 102125 | 53271 | 52,163 |
| 1440 | 188412 | 0 | 0 | 0 | 0 | — |

**Samme rader ved +10 og +60.** Blant 150 195 par på begge tidspunkt
falt samsvar fra 137 395 (91,478 %) til 92 342 (61,481 %). 51 054 gikk fra
samsvar til avvik, 6 001 motsatt vei. I 2023 falt samsvar fra 35 579 til
24 062 av 38 932. Treff ved begge tidspunkt er kjent først i ettertid.
Ved +150 gjensto bare én observasjon under risiko. Ingen senere bidrag
til førstetreffstapet på disse radene. Ved +60 stemte også de 78 728
avvikene og alle opprinnelige mål med CLOSE_AGREEMENT.

**Døgndekning.** Siste sammenhengende slutt var ved +1375 i hvert år.
Av 188 412 rader med begge døgnprisene mistet 181 823 (96,503 %) den
første forventede baren kl. 17 i New York. I 2023 var det 47 203 av
48 746. Dette er overlappende rader. Ingen endring av ukekalenderen
uten versjonert historisk bevis. Etter et hull kan et tidligere treff
være kjent selv om resten av banen er ukjent.

**Kontroll.** Kilde `4775f6fae`, plan `e489ff467910`, resultat
`6015a73c7e80`, terminal `199bdfb85d56`, SOURCE `4cfbe6dd3fa0`, FINAL
`20da2121c641`. 175 og 10 medlemmer lest tilbake på samme disk.
78 tester, 7,22 s kjøretid. Uavhengig beregning fra OHLC med lokal
helgeklokke, skalar ATR14 og de faktiske 80 batchene ga null avvik på
5 760 klokketall og 103 320 utfallstall. Siste TRAIN-kurs 31.12.2024
kl. 22 UTC. De neste 23 M5-sluttene før årsskiftet forblir ukjent.
Ingen ny DEV-skåring eller TEST.

### CLOSE_AGREEMENT 001 er fullført. Første treff og sluttretning skilte lag i 37,74 %

**Ingen stabil retningsfordel påvist.** Ved fryst steg 80 ga sekvensen
OPP på hver eneste målte rad. Kompakt fikk 20 færre riktige sluttretninger
enn alltid OPP. Ingen økonomisk edge, ny trening eller aktiv plan. MFIT
og alle fryste kontroller er forbrukt. Se
`paired_path_goal.evidence.passage_close_agreement` i NEXT_RUN_POLICY.

[Kontrollen](gx1/audit/native_m5_passage_close_agreement_v1.py) brukte
prognosene fra SIGN_OFFSETS `cc6ca46532a9` og PURGED_SIDE-radene.
Begge mål starter ved eksakt M5-slutt fem minutter etter utstedelse.
Første side bruker første treff ved 0,5 M5-ATR innen +60. Sluttretning
bruker fortegnet på prisendringen fra +5 til +60. Lik kurs er en egen
observasjon. FLAT er ikke bestemt. Målingene bruker gjenbrukt TRAIN.

**Kontroll av målet og tapet.** Alle fire årsarkivene har 288 horisonter
og sju prisfelt. Første felt i `target_bps` bruker sluttkurs ved utstedelse
som referanse. [Produsenten](gx1/contracts/native_m5_horizon_path_targets_v1.py)
kan registrere en observert sluttkurs selv om en bar på veien mangler.
[Treningskoden](gx1/audit/native_m5_first_passage_training_v1.py)
fjerner `target_bps` og bruker `risk_end_lead` og `outcome` i
[prefix_nll](gx1/models/native_m5_first_passage_risk_v1.py).
Begge modeller lærer dermed første hendelse etter +5. De lærer ikke
sluttretning direkte. Dette stemmer med gjeldende oppskrift. Ved videre
kontroll må sluttendringen beregnes fra samme eksakte +5-pris som første
treff. Hold sluttobservasjon, sammenhengende forløp og kjent første
side atskilt. Fem kildeidentiteter og fire årshoder er kontrollert.

**Samme rader.** 129 884 av 208 612 samsvarte. Første OPP endte NED
38 927 ganger og første NED endte OPP 39 801 ganger. Kompakt slo alltid
OPP med 950 riktige på første side og 106 på sluttretning. Dette utvalget
krever at første treff ble entydig. Det vet vi først i ettertid.

**Sluttretning uten krav om treff.** 16 180 flere utfall, hvorav 16 108
med begge sider i samme bar og 72 uten treff. Her fikk kompakt 7 991
riktige mot 8 117 ved alltid OPP. Det endret konklusjonen for samlet
treff. Tabellen viser samsvar på parene og treff på alle sammenlignbare
sluttretninger. Differansene er antall flere riktige med kompakt.

| År | Par | Samsvar % | Sluttretninger | Sekvens og OPP % | Kompakt % | Mot OPP | Mot siste M5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2021 | 46394 | 62,310 | 50264 | 50,583 | 49,312 | −639 | +84 |
| 2022 | 54057 | 61,835 | 58084 | 49,012 | 50,931 | +1115 | +880 |
| 2023 | 54019 | 62,706 | 58070 | 49,370 | 50,606 | +718 | +649 |
| 2024 | 54142 | 62,201 | 58374 | 51,956 | 49,877 | −1214 | +76 |
| Samlet | 208612 | 62,261 | 224792 | 50,220 | 50,211 | −20 | +1689 |

Kompakt slo siste M5 i alle fire år. Mot alltid OPP var to år svakere.
Samlet balansert treff var 50,245 % for kompakt og 50,000 % for sekvens.
AUC var 0,499488 og 0,497806. Førstesideprognosenes odds er ikke
kalibrerte sannsynligheter for sluttretning. Ingen beslutninger endret.

**Dekning og kontroll.** Av 237 056 beholdte utstedelser manglet 332
prognose. 880 manglet siste nabobevegelse og 798 hadde lik M5-slutt
blant de øvrige. Av 216 369 entydige første utfall mistet vi 177 med
lik sluttkurs, 5 373 med brudd i åpne barer og 2 207 uten eksakt
sluttbar etter øvrige krav. Ingen fremfylling. Ny beregning fra
M5-prisene med skalar Wilder ATR14 og lokal helgeklokke ga null avvik
for alle 262 883 radene utenfor vektoppdateringene. Sluttretninger
`6fd4a4b5183b`, par `a3bf403c45fd`, alle sammenlignbare sluttutfall
`c6f227b3c1b2`.

Kilde `654cc5cea`, plan `7ba2c478490b`, resultat `3d5fe228c4d5`,
terminal `b17033801a82`, SOURCE `fffd3b67aeb0`, FINAL `082da9469b3e`.
172 og 10 medlemmer verifisert på samme disk. 86 tester og 288 uavhengige
tallkontroller. 6,67 s. Opprinnelig prisfil før TEST avgrenset til
TRAIN før måling. Ingen modellkall, DEV-skåring eller TEST.

### HIDDEN_CENTER 001 er fullført. Sentrering demper nivået og svekker rangeringen

**Beslutning.** Forkast fast sentrering som treningskandidat. Behold
originalen. Ingen aktiv eller klargjort kjøring. MFIT er forbrukt og
forkastet. Ingen påvist retningsfordel eller netto etter kostnader.
Se `paired_path_goal.evidence.passage_hidden_center` i NEXT_RUN_POLICY.

[Kontrollen](gx1/audit/native_m5_passage_hidden_center_v1.py) gjenskapte
alle 32 opprinnelige førstegradienter fra INITIAL `7d1795cb7afd` på
8 192 TRAIN-rader fra 2021, rekkefølge `c80d4c407672`. Identisk start og
dropout for hvert alternativ. Kontrollpanelet `a4bbd3dea07b` består av
8 192 andre TRAIN-rader. Ingen felles rad-ID. Vinduene kan overlappe.
Referansen ble gjenskapt eksakt i begge modeller. Vi trakk bare den faste
gjennomsnittsvektoren `dc1d14a3509b` fra de 128 inndataene til sekvensens
utgangslag. Den ble beregnet på kilderadene før kontrollpanelet ble lest
inn i beregningen. Samme logitter og tap ved start. Ingen oppdatering.

**Lokale utslag ved +60.** Tabellen viser gjennomsnitt over 32 separate
beregninger med samme starttilstand og gjenbrukt kontrollpanel. AUC rangerer
førsteordens endring i betinget P(OPP) for par innen samme år og treffminutt.
Skille er gjennomsnittlig endring på faktiske OPP minus endring på NED.
Skille og endring i Brier er i milliondeler. Lavere Brier er bedre.
7 507 entydige utfall med kjent siste M5-retning, derav 1 866 i 2023.

| År | AUC før | AUC sentrert | Skille før | Skille sentrert | Brier før | Brier sentrert |
|---|---:|---:|---:|---:|---:|---:|
| 2021 | 0,499401 | 0,500031 | +0,172 | +0,223 | −0,931 | −0,102 |
| 2022 | 0,502575 | 0,500327 | +0,093 | +0,462 | +2,750 | −0,446 |
| 2023 | 0,502940 | 0,502006 | +0,270 | +1,022 | −0,073 | −0,524 |
| 2024 | 0,501937 | 0,500415 | +0,530 | +0,596 | −2,855 | +0,054 |
| Samlet | 0,501769 | 0,500698 | +0,044 | +0,561 | −0,281 | −0,253 |

Gjennomsnittlig absolutt nivåutslag falt fra 1 223,72 til 60,99
milliondeler, ned 95,02 %. Alle 32 utslag ble mindre samlet. I 2023
falt 30 av 32. Effekten på OPP-skjevheten etter trening er ukjent.
I 2023 bedret skillebidraget til Brier seg fra −0,135 til −0,511.
I 2024 hjalp bevegelsen i snittnivået originalen med −2,591 mot +0,352
ved sentrering. Denne endringen mer enn oppveide bedre skille.

**Kontroll av rang.** Samme rangfall samlet og i 2023 og 2024 ved
utelatelse av hver enkelt kildebatch med fast senter. Skillet økte
ved alle utelatelser samlet og i 2023. Over alle par falt AUC med
0,000934. Av dette kom 0,000148 fra par på samme år og treffminutt,
0,000201 fra samme år med ulik trefftid og 0,000584 fra ulike år.
Avrundet separat. AUC måler rekkefølge, mens skillet også avhenger
av størrelsen på utslagene. Ingen skår fra en trent kandidat.

Kilde `3d42551fb`, plan `b74943ced609`, resultat `3531d84944b9`,
terminal `5b477952db53`, SOURCE `e83d5be8763c`, FINAL `a2ac5645cec7`.
167 og 10 medlemmer verifisert på samme disk. Første maskinkontroll
stoppet ved aktiv sppsvc før plan. Ny kontroll besto etter at tjenesten
avsluttet. 82 tester, 1 862 etterkontroller og 1 369 parkontroller.
Største gradientavvik mot analytisk beregning var 9,04 × 10⁻⁹ eller
mindre. 512 parvise fremoverpass og 256 gradientberegninger per modell.
256 ekstra beregninger av utgangslag og gradient på lagrede aktiveringer
i minnet. Uendret modell og RNG. 379,23 s, 241 målinger, maks 55 °C
GPU, 60 °C minne, 159,46 W og 3 628 MiB. Ingen trening, DEV eller TEST.

### PAST_RANK 001 er fullført. Ingen stabil retning mot eldre prognoser

[Kontrollen](gx1/audit/native_m5_passage_past_rank_v1.py) gjenbrukte
TRAIN-arkivet `cc6ca46532a9` og radene fra PURGED_SIDE. Ved steg 80
valgte sekvensen OPP på alle 204 367 målte rader. Faktisk OPP først
ved +60 var 101 981 av 204 367, altså 49,90 %. Målene gjelder første
treff på 0,5 M5-ATR fra anker ved +5. Ingen påvist retningsfordel eller
netto etter kostnader. MFIT og de fryste planene er forbrukt.

**En tidsfeil ved tolkning av AUC.** En senere prognose kan gjenspeile
en allerede skjedd bevegelse. En syntetisk modell som bare viste utfallet
av forrige uavhengige myntkast, fikk AUC 0 og ingen informasjon om neste
kast. Å snu modellen gir da ingen fordel.

Vi delte dags-AUC minus 0,5 i ledd knyttet til det senere og det tidligere
utfallet. Begge ledd er sentrert rundt samme TRAIN-prior og summerer til
avviket. Blant 6 466 717 par med ulikt utfall og samme siste M5-fortegn
ble AUC 0,481565 for kompakt. Bidrag fra senere utfall var +0,000298 og
fra tidligere −0,018732. For sekvens var AUC 0,499050 med +0,000264
og −0,001214. Også ved minst 60 minutter mellom prognosene omfattet
kvartalsintervallet for det senere leddet null i begge modeller.
Oppdelingen er beskrivende. Ingen prognose er snudd.

**Hva visste vi ved utstedelse?** Sammenlign med alle eldre gyldige
prognoser på beholdte rader minst én time tilbake samme UTC-dato med
samme siste M5-fortegn. Alle tidligere utfall holdes utenfor beregningen.
En høyere prognose gir +1, lik gir 0 og lavere −1. Ta gjennomsnittet
per ny prognose. Av 237 056 utstedelser manglet 2 010 prognose eller
kjent fortegn. Av 216 369 entydige utfall manglet 12 002 eldre referanse.

Tabellen viser forskjell i gjennomsnittlig rang på faktiske OPP og
NED, med lik vekt per prognose. Tallene er ikke treffsannsynlighet.

| År | Utfall | Sekvens | Kompakt |
|---|---:|---:|---:|
| 2021 | 45545 | −0,008644 | +0,011191 |
| 2022 | 52887 | +0,005200 | −0,012390 |
| 2023 | 52856 | +0,003021 | −0,000274 |
| 2024 | 53079 | −0,000845 | +0,005998 |
| Samlet | 204367 | −0,000044 | +0,000987 |

Sekvensens kvartalsintervall var −0,004401 til +0,004311. Hovedmålet,
gjennomsnittet av rang × (OPP-indikator − TRAIN-prior),
var +0,000002 med intervall −0,001077 til +0,001092. Utslaget byttet
fortegn med siste M5-retning og var positivt i 6 av 12 tidsposisjoner.
Begge modeller falt på det forhåndsbestemte kravet. Gjenbrukt TRAIN med
overlappende utfall og felles historikk. Ingen ny trening, DEV eller TEST.

**Rekkefølge i de siste 48 batchene.** Én fast veksling mellom 2021,
2022, 2023 og 2024 med opprinnelig rekkefølge innad i hvert år.
Første 32 og alle 80 batchers innhold sto fast. Kun regning på lagrede
INITIAL-tall ved +1 440 og loggede gradientnormer. Med tidsvekter fra
β₁ = 0,9 og opprinnelig klippefaktor per batch for sekvens ble andelene
ved steg 80 for 2023 og 2024 henholdsvis 22,25 % og 70,16 % i originalen
mot 30,30 % og 26,48 % ved veksling. Her deler vi på summen av klippede
tidsvekter. SCHEDULE_COVERAGE delte på summen av tidsvekter før klipp.
Begge tallsett er gjenskapt.

Mot jevnt tilførte bidrag fra de samme 48 batchene ble avvikene over de
tolv rundene mindre i kvadratisk gjennomsnitt. Sluttavviket for OPP-nivå
økte fra 0,005928 til 0,010110. Det økte også med kompakt klipping og uten
klipping. Veksling forkastes. De tolv valgte batchene fra hvert år samlet
ga fortsatt +0,011719 for videreføring mot −0,004016 på hele TRAIN.
Denne regningen kan ikke vise hvilke gradienter en ny trening ville gitt.

Kilde `6478d621a`, plan `68d1739afd8a`, resultat `756015eae07f`,
terminal `1ff0156990e3`, SOURCE `9db1db1b5035`, FINAL `298fcb1860fe`.
69 tester og 128 kontroller med egen beregning av tidsrekkefølge,
par og kvartaler. 447 kontroller av rekkefølge og vekter. Begge
arkiver verifisert på samme disk. 5,22 s uten modellkall.

### PURGED_SIDE 001 er fullført. Det svake utslaget kommer fra par på ulike dager

[Kontrollen](gx1/audit/native_m5_passage_purged_side_v1.py) gjenbrukte
bare TRAIN-arkivet `cc6ca46532a9` fra SIGN_OFFSETS ved steg 80.
Alle de 20 480 brukte radene ble kontrollert mot de 80 batchene.
Vi fjernet de 288 nærmeste utstedelsene på begge sider, også over
årsskifter. Det utelukket 25 827 av 262 883 ubrukte rader og 23 567
av 239 936 entydige +60-utfall. Minste bekreftede avstand til en brukt
utstedelse var 25 timer, over det lengste målvinduet på 24 timer.
Historikk og normalisering er fortsatt delt. Dette er gjenbrukt TRAIN.

AUC sammenligner OPP mot NED med samme siste M5-fortegn. Parene er
vektet likt. Datoen gjelder utstedelse i UTC. Siste kolonne viser hvor
mange av tolv M5-tidspunkt i timen som ga måneds-AUC over 0,5 for
sekvensmodellen. Ingen tidspunkt ble valgt.

| År | Utfall | Sekvens måned | Sekvens dag | Kompakt dag | Tidspunkt |
|---|---:|---:|---:|---:|---:|
| 2021 | 48190 | 0,503090 | 0,499531 | 0,481533 | 6/12 |
| 2022 | 56019 | 0,500560 | 0,497602 | 0,473315 | 6/12 |
| 2023 | 55966 | 0,502401 | 0,500337 | 0,485900 | 7/12 |
| 2024 | 56194 | 0,500755 | 0,498805 | 0,485522 | 5/12 |
| Samlet | 216369 | 0,501638 | 0,499050 | 0,481565 | 7/12 |

Ved omtrekking av kvartaler går 95 %-intervallet fra 0,499465 til
0,503959 innen måned og fra 0,496861 til 0,501371 innen dag.
De 6 466 717 parene samme dato bidro med −0,000049 til månedsavviket
fra 0,5. De 119 233 347 parene på ulike datoer bidro med +0,001687.
90 rader manglet motpart samme dag. Sekvensmodellen valgte fortsatt
OPP på alle målte rader. AUC er rangering. En senere prognose kan
gjenspeile et tidligere utfall. Ingen omvending, stabil retning
eller økonomisk edge er kvalifisert.

Kilde `7bc72ab0e`, plan `704db8bf445c`, resultat `5da1b3d5cdb3`,
terminal `d4efa01d9bb7`, SOURCE `7f7689f3ff05`, FINAL `1fa7b8dca52d`.
71 tester, 696 uavhengige kontroller med største avvik 1,12 × 10⁻¹⁶
eller mindre. Begge arkiver lest tilbake. Kjøretid 4,76 s uten
modellkall. Planen er forbrukt. Ingen trening, DEV eller TEST.

### SIGN_OFFSETS 001 er fullført. Signal i gjennomsnitt, ustabilt på tvers av tidspunkt

Ingen aktiv eller klargjort plan. Treningstesten MFIT er forbrukt.
Trening, DEV og TEST er stengt. Ingen påvist edge. Se
`current_work.direction_low_adverse_work.paired_path_goal.evidence.passage_sign_offsets`.

[Kontrollen](gx1/audit/native_m5_passage_sign_offsets_v1.py) gjenskapte
MONTHLY_SIDE og COMPACT_BLOCKS for samme 0,5 M5-ATR ved +60 på
239 936 entydige treff utenfor treningsbatchene. Logittene på
8 192 kontrollrader, alle månedsresultater og vektene ved steg 80 stemte.

**AUC innen UTC-måned.** Sammenlign oppgang og nedgang mellom to
tilstøtende M5-sluttkurser. For samme fortegn sammenstilles kun par
med identisk siste retning. Bruk faktisk antall par som vekt.

| TRAIN | Sekvens etter oppgang | Sekvens etter nedgang | Sekvens samme fortegn | Kompakt samme fortegn | Tidspunkter over 0,5 for sekvens |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2021 | 0,497923 | 0,507318 | 0,502593 | 0,499583 | 5/12 |
| 2022 | 0,503389 | 0,500860 | 0,502116 | 0,494920 | 7/12 |
| 2023 | 0,505008 | 0,500472 | 0,502752 | 0,501238 | 8/12 |
| 2024 | 0,502408 | 0,499591 | 0,501047 | 0,496233 | 7/12 |
| Samlet | 0,502336 | 0,501876 | 0,502108 | 0,497927 | 8/12 |

Samme fortegn ga 154 469 118 av 308 922 730 par og bidro med
+0,001054 til sekvensens månedlige AUC over 0,5. Ulike fortegn ga
+0,000986. Samme fortegn ga AUC over 0,5 i 28 av 47 måneder.
Ved utelatelse av ett kvartal om gangen ble laveste AUC 0,501310.
Ved 10 000 parede trekk av 16 kvartaler ble spennet 0,500078–0,504274
for samme fortegn. Begge separate fortegn hadde spenn som omfattet 0,5.

Hvert av tolv tidspunkter har minst 60 minutter mellom utstedelsene.
Observasjoner fra ulike tidspunkt kan overlappe. Det samme gjelder
historikk, og treningsbatcher kan fortsatt ha overlappende utfall.
Ingen av modellene klarte kravet om stabil rangering. Ingen fortegn
eller tidspunkt er valgt bort. Sekvensen valgte fortsatt bare OPP.

**Gjenbruk.** Lokal, uforanderlig `UNVISITED_TRAIN_60.npz`, SHA
`cc6ca46532a9`, inneholder 262 883 utstedelser med UTC-tid, kildeindeks,
siste fortegn, utfallskode og begge logaritmiske odds. Bevar ukjent
og lik slutt. Bare original TRAIN-kontroll ved +60. Krev egen admisjon
for ny analyse. Ingen radfiler i Git.

Kilde `258d1b0da`, plan `22fbeb827246`, terminal `af0ac816c8ee`, resultat
`a21f93627135`, SOURCE `5ad7b96bb55c`, FINAL `51dfbee0ac55`. 163 og
11 medlemmer verifisert på samme disk. 69 tester, 713 uavhengige
tallkontroller med rangsummer og egne kvartalsvekter, maks avvik under
2 × 10⁻¹⁶. 1 365 fremoverpass per modell. Ingen oppdateringer.
706,91 s, 448 vaktsmålinger, maks 63 °C GPU, 72 °C minne, 198,85 W og
6 184 MiB.

### MONTHLY_SIDE 001 er fullført. Svakt retningsskille innen måned, ustabil gevinst

Ingen aktiv eller klargjort plan. Treningstesten MFIT er brukt og forkastet.
Ingen ny trening. DEV og TEST er stengt. Ingen påvist edge. Se
`current_work.direction_low_adverse_work.paired_path_goal.evidence.passage_monthly_side`.

[Kontrollen](gx1/audit/native_m5_passage_monthly_side_v1.py) gjenskapte
årsresultatene på begge modeller og logittene for de 8 192 kontrollradene
ved fryst steg 80. Samme 0,5 M5-ATR ved +60. AUC sammenligner entydige
treff parvis innen samme UTC-måned etter utstedelsestid. Kjent, ulik
tilstøtende M5-slutt. 239 936 rader utenfor vektoppdateringene. Brier
viser gevinsten mot hver modells eget gjennomsnitt fra foregående måned
i milliondeler. Positivt er bedre. 237 655 rader fra mars 2021 til
desember 2024. Februar 2021 var første måned med gyldige prognoser.
Månedsgjennomsnittet omfatter alle gyldige prognoser utenfor batchene
før filtrering på utfall og siste bevegelse.

| TRAIN | AUC sekvens | AUC kompakt | Brier sekvens | Brier kompakt |
| --- | ---: | ---: | ---: | ---: |
| 2021 | 0,502452 | 0,499505 | +12,123 | −0,351 |
| 2022 | 0,502093 | 0,494902 | +3,964 | −9,652 |
| 2023 | 0,502725 | 0,501133 | −0,004 | +10,109 |
| 2024 | 0,500955 | 0,496161 | −7,435 | −1,456 |
| Samlet | 0,502040 | 0,497859 | +1,738 | −0,349 |

**Rangering.** Sekvensen rangerte bedre enn 0,5 i 27 av 47 måneder.
Med lik vekt per måned ble AUC 0,501730. Ved å utelate ett kvartal
om gangen ble laveste parvektede AUC 0,501267. Med 10 000 parede
trekk av 16 hele kvartaler lå 2,5–97,5-persentilene på
0,500036–0,504160. Forskjell mot kompakt +0,000796 til +0,007524.
Nedre grense ligger svært nær 0,5. Dette er beskrivende tall på
gjenbrukt TRAIN med overlappende vinduer. Sekvensen valgte fortsatt
OPP på alle 239 936 rader.

**Tap.** Sekvensen slo forrige måned i 25 av 46 måneder på både
Brier og logaritmisk tap. Brier-spennet var −4,731 til +7,292
milliondeler. Logaritmisk gevinst +3,468 med spenn −9,485 til
+14,589. Ingen av modellene besto det samlede kravet om positiv
nedre grense og bedring hvert år for AUC og begge tapsmål.

**Etterkontroll av nivå.** Vi beregnet Brier for sekvensens opprinnelige
prognose minus gjennomsnittet fra foregående måned pluss TRAIN-prior.
Alle vurderte sannsynligheter ville fortsatt vært mellom null og én.
Kun lagrede månedssummer. Ingen justering av prognoser eller modell.

| TRAIN | Rader | Gevinst mot prior | Gevinst mot uendret sekvens |
| --- | ---: | ---: | ---: |
| 2021 | 51 840 | +8,793 | +466,036 |
| 2022 | 62 034 | +1,380 | +427,090 |
| 2023 | 61 766 | −0,544 | +464,182 |
| 2024 | 62 015 | −6,069 | +127,974 |
| Samlet | 237 655 | +0,553 | +367,172 |

Gevinsten i milliondeler mot prior spente fra −4,481 til +5,311
over kvartalstrekkene. Bare 22 av 46 måneder slo prior. Forkast
nivåjusteringen. Ingen ny trening eller endret beslutningsregel.

Kilde `fea12a596`, plan `ca795c51c1ae`, terminal `cf9953a61110`, resultat
`a204c7d1baec`, SOURCE `7119e281ab5f`, FINAL `03e215780c3d`. 160 og 10
medlemmer verifisert på samme disk. 69 tester, 469 tallkontroller og
234 for nivå. 1 365 fremoverpass per modell, ingen gradientberegning
eller oppdatering. 704,79 s, 447 vaktsmålinger, maks 63 °C GPU, 72 °C
minne, 198,64 W og 6 184 MiB.

### SCHEDULE_COVERAGE 001 er fullført. De 48 siste batchene snudde startsignalet

Ingen aktiv eller klargjort plan. MFIT er forbrukt og forkastet.
Ingen ny trening, DEV eller TEST. Ingen påvist edge. Se
`current_work.direction_low_adverse_work.paired_path_goal.evidence.passage_schedule_coverage`.

**Ved steg 80.** På entydige treff med kjent og ulik tilstøtende M5-slutt
valgte sekvensmodellen OPP hver gang. Ved +60 var dette 239 936 av
239 936 utenfor vektoppdateringene. Tabellen bruker de opprinnelige
prognosene ved +1 440 for samme terskel på 0,5 M5-ATR. Brier viser
modellens tap minus startmodellens i milliondeler. Lavere er bedre.

| TRAIN | Antall | OPP observert | OPP sekvens | AUC sekvens | Brier sekvens | AUC kompakt | Brier kompakt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Brukt | 18 763 | 50,25 % | 51,92 % | 0,512159 | +241,96 | 0,522515 | −105,10 |
| Øvrig | 239 997 | 49,97 % | 51,89 % | 0,500610 | +369,44 | 0,502816 | −3,95 |
| 2023 brukt | 2 836 | 52,08 % | 51,84 % | 0,494633 | −406,89 | 0,526302 | −141,33 |
| 2023 øvrig | 61 783 | 49,68 % | 51,86 % | 0,501777 | +464,48 | 0,504647 | −7,51 |

I 2023 traff sekvensen nivået i batchene, selv om rangeringen var svak.
På øvrig TRAIN samlet utgjorde feilen i gjennomsnittet +368,462
milliondeler mot prior, prognosevariansen +2,571 og retningsskillet
−1,597. Selv beste felles additive forskyvning uten avkorting med kjent
fasit ga +0,891 mot prior. Ved +60 var tilsvarende +0,749 og AUC
0,500658 mot kompakt 0,502847. Ingen korreksjon brukt. Kompakt tapte
mot prior i 2022. Dette er gjenbrukt TRAIN med overlappende vinduer.

**Ved INITIAL.** [Kontrollen](gx1/audit/native_m5_passage_schedule_coverage_v1.py)
gjenskapte 80 batcher i rekkefølge, støtten i hver, radidentitet og alle
ti tidligere summer. De to tallene er negative deriverte av tapet per
utstedelse ved +1 440. Videreføring øker logaritmen av betinget OPP-odds
etter oppgang og senker den etter nedgang. Nivå øker den likt ved alle
entydige treff. Hold treffmasse, tid og tvetydighet fast.

| Utvalg | Utstedelser | Videreføring | OPP-nivå |
| --- | ---: | ---: | ---: |
| Første 32 | 8 192 | −0,011047 | +0,001082 |
| Neste 48 | 12 288 | +0,011719 | +0,003747 |
| Alle 80 | 20 480 | +0,002613 | +0,002681 |
| Øvrig TRAIN | 262 883 | −0,004532 | −0,000209 |
| Hele TRAIN | 283 363 | −0,004016 | ≈0 |

**Hvor spesielt var utvalget?** De første 32 batchene i 2021 sto fast.
Vi forskjøv de tolv posisjonene samlet innen hvert års tillatte hele
batcher. De fire ufullstendige sluttbatchene forble utenfor. Med lik
vekt på alle 5 148 583 488 kombinasjoner var gjennomsnittlig videreføring
for 80 batcher −0,006700. Bare 19 591 984 (0,381 %) var positive og
831 921 (0,0162 %) var minst like høye som observert. Nivået var
positivt i 54,22 %. Begge var positive i 0,258 %. Plasseringene
overlapper. Dette er beskrivende andeler uten statistisk signifikanstest.

| Tolv batcher | Videreføring | Snitt alle plasseringer | Minst like høy | OPP-nivå |
| --- | ---: | ---: | ---: | ---: |
| 2021 | −0,002442 | −0,003850 | 107 av 244 | −0,006467 |
| 2022 | +0,014486 | −0,003177 | 6 av 276 | +0,002485 |
| 2023 | +0,008139 | −0,003184 | 16 av 276 | +0,020390 |
| 2024 | +0,026694 | −0,004998 | 1 av 277 | −0,001421 |

Tar vi ut ett år om gangen fra de 80, snur OPP-nivå bare uten 2023.
Videreføring snur bare uten 2024. Ingen enkeltbatch snur fortegnene.
Kun i en etterberegning vektet vi de samme INITIAL-tallene med
sekvensens loggede klippefaktorer og tidsvektene fra β₁ = 0,9.
Videreføring ble −0,000168 med klipping alene og +0,013784 med begge.
OPP-nivå ble +0,006902 med begge. Loggen har normer. Faktiske
retningsgradienter underveis og årsaken til OPP-skjevheten er uavklart.

**Beslutning.** Behold originalen som kontroll. Ikke velg en gunstig
forskyvning. Kontrollert analytisk med samme antall rader uten
tilbakelegging per år, uten å trekke noen utvalg. Enkeltradtrekk
senket variansen i OPP-nivå med 48,5 %, men økte den for videreføring
med 17,3 % samlet og 35,6 % i 2023. Kravet om bedring i begge falt.
Ingen endring av sampler, vekter eller inndata.

Kilde `cbdcce5cd`, plan `0f6624f9df04`, terminal `83aa825c2ddc`, resultat
`731a0d4faf4e`, SOURCE `8021251006d1`, FINAL `e418126f9c21`. 156 og 10
medlemmer verifisert på samme disk. 76 tester. Uavhengig kontroll av
fordelingen med 408 sjekker. Nivå og videreføring 307, prognoser 511,
trekkemetode 58. Åtte TRAIN-filer. Ingen ny modellinnlasting, fremoverpass,
gradient eller oppdatering. 63,83 s, 45 vaktsmålinger, maks 36 °C GPU,
44 °C minne, 25,37 W og 79 MiB.

### CLOSED_SIGNS 001 er fullført. Utvalget til vektoppdateringene avviker fra resten av TRAIN

Ingen aktiv eller klargjort plan. MFIT er forbrukt og forkastet. Trening,
DEV og TEST er stengt. Ingen påvist edge. Se
`current_work.direction_low_adverse_work.paired_path_goal.evidence.passage_closed_signs`.

**Signalforskjell på de opprinnelige radene.** Tallene er forskjell
i andel OPP først ved +60 etter stigende mot fallende M5-slutt,
i prosentpoeng. Bruk den opprinnelige referansen med nøyaktig fem
minutter mellom barene. Bare entydige treff med kjent, ulik slutt.
Samme 0,5 M5-ATR, anker ved +5 og uendret utvalg fra de 80 stegene.

| År | Brukt til vektoppdatering | Forskjell | Øvrig TRAIN | Forskjell |
| --- | ---: | ---: | ---: | ---: |
| 2021 | 10 324 | −1,917 | 54 121 | −0,865 |
| 2022 | 2 784 | +3,162 | 62 034 | −0,868 |
| 2023 | 2 836 | +1,687 | 61 766 | −0,821 |
| 2024 | 2 816 | +5,839 | 62 015 | −1,431 |
| Samlet | 18 760 | +0,550 | 239 936 | −0,996 |

Samlet var OPP-andelene 50,517 mot 49,968 % på de brukte og 49,470 mot
50,466 % på de øvrige. Med lik vekt per år ble forskjellene +2,193 og
−0,996 prosentpoeng. Årsfordelingen alene forklarer ikke avviket.
Første 32 batcher i 2021 og ytterligere 12 per år gir 20 480 rader.
Det er få atskilte perioder. Vinduene kan overlappe mellom gruppene.

**Tap ved INITIAL.** På hele forløpet til +1 440 ble den betingede
logaritmen av OPP-odds forskjøvet matematisk i retning siste M5-slutt.
Total sannsynlighet for entydig treff, tid og tvetydighet ble holdt fast.
Negativ derivert per utstedelse var +0,002613 på de brukte radene
og −0,004532 på resten. Positiv verdi favoriserer videreføring.
Grunnlaget var 18 763 og 239 997 treff med kjent fortegn. Øvrige
utstedelser har null bidrag. Sentrering bevarte fortegnene. I 2023
var verdiene +0,008139 og −0,003705. En konservativ yttergrense
som også lar utelatte fortegn bidra fritt, omslutter null på det
brukte utvalget. På resten forble den negativ i hvert år.

Sjekket mot [prefix_nll](gx1/models/native_m5_first_passage_risk_v1.py)
med to numeriske steg og 2 598 syntetiske tilfeller med automatisk
derivasjon, alle mulige treffminutter inkludert. Alle 40 summer fra
virkelige utfall stemte. Maks numerisk avvik under 5 × 10⁻¹². Egen
gjenopptakskvittering for kompakt `e742a0997b2f` stemte med INITIAL.
Denne etterberegningen fastslår verken AdamW-oppdateringene eller
årsaken til den ensidige OPP-prognosen i sekvensmodellen.

**Kilde og dekning.** [Kontrollen](gx1/audit/native_m5_passage_closed_signs_v1.py)
gjenskapte første åpning og siste slutt fra observerte M5-barer
og sjekket siste lukkede tidspunkt på alle fem tidsrammer. Ingen
avvik i sluttfortegn for `ret_1` og lokal prisendring eller tilsvarende
kompaktfelt på 283 363 TRAIN-rader. Sammenligning går over årsskifter.
Også planlagte opphold kan gi gapmerke. Alle D1-observasjoner hadde
dette merket. Eldste sist kjente D1-slutt var 5 755 minutter gammel.

Av 241 636 entydige utfall utenfor vektoppdateringene ble 803 utelatt
ved lik M5-slutt og 897 ved manglende nabobar. Med forrige observerte
bar kom 896 retningsvalg tilbake, ett var likt. Treff for videreføring
gikk fra 118 773 av 239 936 til 119 185 av 240 832. Begge referansene
er bevart. Opphold fjerner ingen kjent prisopplysning i den nye målingen.

**Samme rader på alle fem tidsrammer.** Ved 3 008 utfall var minst én
av ti endringer lik null, ingen var ukjent. Resten ga 238 628 felles
rader. Hver åpning og slutt sammenlignes med samme prisfelt i forrige
observerte bar. Tabellen viser OPP-forskjellen etter stigende mot
fallende pris og tilsvarende forskjell i kompaktmodellens P(OPP)
ved steg 80. Innen måned, vektet med antall positive ganger negative
delt på antall rader, i prosentpoeng.

| Tidsramme | Åpning, utfall | Åpning, modell | Slutt, utfall | Slutt, modell |
| --- | ---: | ---: | ---: | ---: |
| M5 | −1,028 | +0,011 | −1,030 | +0,007 |
| M15 | −0,160 | +0,027 | −0,615 | +0,034 |
| H1 | +0,077 | +0,022 | −0,522 | +0,040 |
| H4 | +0,448 | +0,066 | +0,348 | +0,092 |
| D1 | +0,041 | +0,014 | −0,030 | +0,079 |

Ingen av de ti viste stabil positiv videreføring. M5-slutt var negativ
i 14 av 16 kvartaler og alle år. 0,25–99,75-persentiler fra 10 000
trekk av de 16 kvartalene var −1,591 til −0,531 prosentpoeng. Spennet
er beskrivende. Kompakt traff 120 054 ganger, AUC innen måned 0,497847.
Av de 8,796 milliondelene i ekstra Brier-tap innen måned hang 0,372
sammen med forskjellen mellom de to gruppene for M5-slutt (4,23 %).
Bidragene fra hvert prisfelt overlapper. Ingen signalfjerning,
signalvending, terskelendring eller ny trening.

Kilde `0c30010c2`, plan `ad32df947795`, terminal `4708b710a84e`, resultat
`c1040844160d`, SOURCE `faddeecf5a49`, FINAL `edc8326b952e`. 159 og 10
medlemmer kontrollert på samme disk. 79 tester. Tallkontroller for
fortegn, Brier, utvalg og starttap var henholdsvis 4 243, 4 606, 298
og 1 278. Første vertssjekk stanset ved sppsvc. Tjenesten stoppet
selv og ny full sjekk besto. 1 029 fremoverpass med kompakt, ingen
gradienter eller oppdateringer på modellen. 106,14 s, 70 vaktsmålinger,
maks 48 °C GPU, 50 °C minne, 134,09 W og 558 MiB.

### COMPACT_TIMING 001 er fullført. Mesteparten av tapet kommer ved første mulighet

Ingen aktiv eller klargjort plan. Treningstesten MFIT er brukt og forkastet.
Trening, DEV og TEST er stengt. Ingen påvist edge. Se
`current_work.direction_low_adverse_work.paired_path_goal.evidence.passage_compact_timing`.

[Kontrollen](gx1/audit/native_m5_passage_compact_timing_v1.py) gjenskapte
opprinnelig kompaktmodell ved steg 80, uendrede inndata og +60-prognose.
Samme 262 883 TRAIN-rader utenfor vektoppdateringene, 262 521 gyldige
prognoser og 239 936 entydige treff med kjent siste M5-retning.
Alle 47 måneder stemte. Trefftid er bare kjent i ettertid. Første
mulige treff er +10 minutter, fem minutter etter ankeret ved +5.

**Hva koster variasjonen innen måned?** Referansen er gjennomsnittlig
P(OPP) på alle vurderte rader i samme måned, felles for begge gruppene.
Bidrag er referansens Brier minus modellens, i milliondeler, fordelt
på alle vurderte rader i perioden. AUC bruker par innen måned og gruppe.

| Faktisk første treff ved 0,5 M5-ATR | Rader | Riktige | AUC | Bidrag |
| --- | ---: | ---: | ---: | ---: |
| +10 | 171 030 | 85 776 | 0,496847 | −7,774 |
| +15 til +60 | 68 906 | 34 946 | 0,499808 | −0,899 |
| +10 i 2023 | 44 005 | 22 075 | 0,499292 | −4,394 |
| +15 til +60 i 2023 | 17 761 | 9 016 | 0,507210 | +3,333 |

Første treffgruppe utgjorde 71,28 % av radene og 89,63 % av tapet
på 8,673 milliondeler. Dens bidrag var negativt i 2022–2024 og positivt
i 2021. Ved å utelate ett kvartal om gangen lå AUC for tidlige treff
på 0,496099–0,497488. Senere treff lå på 0,497994–0,500988. Ved
10 000 parede trekk av 16 kalenderkvartaler var 2,5–97,5-persentilene
for bidragene −13,069 til −2,187 og −5,946 til +4,444. Første kvartal
inneholder februar og mars. Beskrivende TRAIN-tall med delte vekter,
normalisering og overlappende vinduer. Ingen regel for å velge bort treff.

**Hjelper en direkte +10-prognose ved første mulighet?** Sammenlign
M5_DISTANCE ved +10 med +60 i første gruppe. Samme rader og kjent
siste M5-retning. Positive endringer betyr bedre ved +10. Tap og skille
er i milliondeler. Skille er forskjell i gjennomsnittlig P(OPP gitt
entydig treff) mellom faktiske OPP og NED på hele utvalget i hver rad.

| Periode | Flere riktige | Lavere Brier | Lavere logaritmisk tap | Økt skille |
| --- | ---: | ---: | ---: | ---: |
| Samlet | +30 | +1,651 | +3,302 | +6,436 |
| 2021 | +34 | +9,873 | +19,747 | +23,392 |
| 2022 | −4 | +4,119 | +8,238 | +12,345 |
| 2023 | +54 | −1,546 | −3,093 | −0,739 |
| 2024 | −54 | −4,614 | −9,228 | −7,984 |

Første kontroll antok null like odds. Ved +10 var det tre, én hver
i 2021, 2022 og 2024. De teller i tap og nevner uten riktig valg.
Ved +60 var det ingen. Samlet bedring ved +10 holdt ikke i 2023
og 2024. Ingen endring i horisont, inndata eller modell.

Kilde `fcf618443`, plan `80448e814dde`, terminal `8ad28b2983da`, resultat
`c4be7facb583`, SOURCE `8284a8129ebd`, FINAL `3337811a58b5`. 154 og 10
medlemmer kontrollert på samme disk. 83 tester, 1 070 tallkontroller
og 65 kontroller av horisontene. 1 029 fremoverpass med kompakt. Ingen
gradienter eller oppdateringer. 103,13 s og 69 vaktsmålinger. Maks 47 °C
GPU, 50 °C minne, 134,04 W og 558 MiB.

### COMPACT_D1 001 er fullført. Behold opprinnelige inndata

Ingen aktiv eller klargjort plan. Ingen påvist edge. Trening, DEV og
TEST er stengt. Se `current_work.direction_low_adverse_work.paired_path_goal.evidence.passage_compact_d1`.

[Kontrollen](gx1/audit/native_m5_passage_compact_d1_v1.py) byttet kun
de 548 D1-kolonnene med verdier fra 4 096 TRAIN-rader tidligere.
Samme kompaktmodell ved fryst steg 80, +60 og 0,5 M5-ATR. Alle
32 D1-bytter fra DIAGNOSIS, originaltallene for hver måned og bidragene
til nivåvariasjon fra alle 2 947 kolonner stemte med tidligere målinger.

Av 262 521 gyldige prognoser endret 19 667 retning. Gjennomsnittlig
absolutt endring i P(OPP) var 0,03794 prosentpoeng. Korrelasjonen
mellom månedenes gjennomsnittlige P(OPP) før og etter var 0,990475.
Standardavviket mellom månedenes OPP-andeler gikk fra 27,76 til 27,51
prosentpoeng. Det kunstige byttet bevarer mye av den langsomme variasjonen.

| Ved entydig treff og kjent siste M5-retning | Original | D1-bytte |
| --- | ---: | ---: |
| Riktige av 239 936 | 120 722 | 120 587 |
| Brier | 0,24999590 | 0,24999430 |
| AUC innen måned | 0,497859 | 0,498601 |
| Riktige av 61 766 i 2023 | 31 091 | 31 021 |
| Brier i 2023 | 0,24999220 | 0,24999598 |
| AUC innen måned i 2023 | 0,501133 | 0,500397 |

Blant de vurderte radene byttet 17 969 retning, hvorav 6 486 i 2023.
Spennet for endret AUC innen måned var −0,000157 til +0,001797.
Brier-bedringen spente fra −0,871 til +4,019 milliondeler. Begge er
2,5–97,5-persentiler fra 10 000 parede trekk av 16 kalenderkvartaler.

**Hva gir lavere Brier enn fast 0,5?** Ved å bruke den opprinnelige
modellens gjennomsnittlige prognose på vurderte rader i hver måned
ble gevinsten 12,774 milliondeler. Variasjonen innen måned kostet
8,673 milliondeler, så netto gevinst ble 4,101. Variasjonen kostet
i alle fire år, også i 2023 (1,061). Dette er en etterberegning.
Gjennomsnittet krever informasjon fra resten av måneden.

**Kontroll med forrige måned.** Fra mars 2021 til desember 2024 var
det 237 655 vurderte rader. Bruk alle gyldige prognoser fra foregående
UTC-måned før utfallsfiltrering. Februar 2021 gir første referanse.
Ved lavere tap for modellen er fortegnet positivt. Tall i milliondeler.

| Referanse | Brier-gevinst | Gevinst i logaritmisk tap | Måneder med bedring |
| --- | ---: | ---: | ---: |
| Forrige måned | −0,349 | −0,698 | 21 av 46 |
| Fast 0,5 | +3,000 | +6,000 | 28 av 46 |
| TRAIN-prior | +2,976 | +5,951 | 29 av 46 |

Bare 2023 slo foregående måned på årsbasis (+10,109 og +20,218).
Alle seks kvartalsspenn omfattet null. Første kvartal inneholdt
bare mars. Ingen referanse ble slått stabilt. Felles TRAIN-vekter,
overlappende vinduer og normalisering utelukker uavhengig bekreftelse.

Kilde `1325119aa`, plan `20f2218026c2`, terminal `fff4396cb2ba`, resultat
`6e0ab4e922b2`, SOURCE `a8db7e180005`, FINAL `c0624c4ffc19`. 152 og 10
medlemmer kontrollert på samme disk. 97 tester, 1 601 tallkontroller og
595 kontroller mot referansene. 2 058 fremoverpass med kompakt. Ingen
gradienter eller oppdateringer. 137,69 s og 90 vaktsmålinger.
Maks 49 °C GPU, 50 °C minne, 135,22 W og 600 MiB.

### COMPACT_M5 001 er fullført. M5-bytte forklarer ikke svingningene

Ingen aktiv eller klargjort plan. Trening, DEV og TEST er stengt.
Se `current_work.direction_low_adverse_work.paired_path_goal.evidence.passage_compact_m5`.

[Kontrollen](gx1/audit/native_m5_passage_compact_m5_v1.py) byttet bare
795 M5-kolonner mot verdiene 4 096 TRAIN-rader tidligere. Samme
kompaktmodell ved steg 80, originalt mål 0,5 M5-ATR ved +60. Alle 32
tidligere bytter fra DIAGNOSIS og utgangstallene fra COMPACT_BLOCKS er
gjenskapt. Det kunstige byttet er kun en følsomhetsmåling.

Av 262 883 rader uten vektoppdatering ga 262 521 en gyldig prognose.
Før utfall ble brukt varierte månedens gjennomsnittlige P(OPP) fra
49,58 til 50,18 %. Ved grensen 50 % ga det 1,68 til 94,77 % OPP-valg.
M5-bytte endret 39 428 valg. Standardavviket mellom månedenes OPP-andeler
økte fra 27,76 til 29,85 prosentpoeng. For gjennomsnittlig P(OPP) var
endringen fra 0,1329 til 0,1339 prosentpoeng.

På 239 936 entydige utfall med kjent siste retning gikk antall treff
fra 120 722 til 120 349. Brier gikk fra 0,24999590 til 0,24999493.
AUC innen måned gikk fra 0,497859 til 0,497497. Endringen spente
fra −0,002480 til +0,001734 ved 10 000 trekk av 16 hele kvartaler.
I 2023 økte tilsvarende AUC fra 0,501133 til 0,503253. 11 346 valg
endret seg, med 31 091 riktige både før og etter.

**Hvor varierer nivået?** Tabellen fordeler variasjonen i månedlig
gjennomsnittlig P(OPP) ved hjelp av hvert bidrags kovarians med summen.
Faktiske beregnede sannsynligheter for trefftid og SiLU-aktiveringer
holdes fast i oppdelingen. Det er en regnskapsmessig sammenheng.
60,81 % av variasjonen er mellom år. Resten er mellom måneder innen år.

| Tidsramme | Samlet | Mellom år | Innen år |
| --- | ---: | ---: | ---: |
| M5 | 3,00 % | 1,11 % | 5,94 % |
| M15 | 8,42 % | 4,83 % | 13,99 % |
| H1 | 12,77 % | 9,18 % | 18,34 % |
| H4 | 18,02 % | 8,65 % | 32,58 % |
| D1 | 57,80 % | 76,21 % | 29,23 % |

Konstantledd og avrunding er med i kontrollsummene. Største rest ved
tilbakeberegning av sannsynlighet var 3,05 × 10⁻⁸ eller mindre. D1-historikk
bidro med 42,63 % av samlet variasjon og siste D1-verdier med 15,17 %.
Ved å utelate ett kvartal om gangen lå samlet D1-andel på 54,95–59,47 %.
Det gir ingen uavhengig bekreftelse av retningsverdi.

Kilde `c5356604b`, plan `2a7ee079ec19`, terminal `c3449840b5b0`, resultat
`35902bed3d4f`, SOURCE `6f2acd8b4958`, FINAL `dc9b354e1351`. 149 og 10
medlemmer kontrollert på samme disk. 99 tester, 1 087 tallkontroller,
2 058 fremoverpass med kompakt. Ingen gradienter eller oppdateringer.
136,93 s, 90 vaktsmålinger. Maks 48 °C GPU, 50 °C minne, 135,26 W og 600 MiB.

### COMPACT_BLOCKS 002 er fullført. Retningsskillet holder ikke innen måned

Ingen aktiv eller klargjort plan. Ingen påvist edge. Trening, DEV og TEST
er stengt. Den lille treningstesten MFIT er forbrukt. Se
`current_work.direction_low_adverse_work.paired_path_goal.evidence.passage_compact_blocks`.

[Kontrollen](gx1/audit/native_m5_passage_compact_blocks_v1.py) gjenskapte
kompaktmodellens resultater ved fryst steg 80 per år og samlet. Samme
+60-prognose, begge avstander og 225 177 felles rader uten vektoppdatering.
Måneder følger prognosetiden i UTC. 47 måneder hadde TRAIN-rader etter
utelatelse av optimeringsbatcher. Januar 2021 var tom før utfallsfiltrering.
Første kvartal har dermed bare februar og mars. Se 001 nedenfor.

| Kompakt ved +60 | 0,5 M5-ATR | 1 M5-ATR |
| --- | ---: | ---: |
| AUC samlet | 0,502718 | 0,503956 |
| AUC innen måned, vektet med antall par | 0,497656 | 0,496117 |
| 2,5–97,5-persentiler for AUC innen måned | 0,494888–0,500300 | 0,492029–0,500169 |
| Innen måned med lik siste M5-retning | 0,497736 | 0,496110 |
| Innen måned i 2023 | 0,500414 | 0,497439 |
| Innen måned ved alle entydige treff med kjent siste retning | 0,497859 | 0,496083 |
| Måneder med flere treff enn både alltid OPP og alltid NED | 10 av 47 | 16 av 47 |

**Hva forklarer antall treff?** Modellen valgte OPP på mellom 1,73 og
94,94 % av radene per måned. Det er andel valg ved grensen 0,5.
Andelen faktiske OPP-utfall var 47,75–52,14 % ved 0,5 ATR og 46,75–53,14 %
ved 1 ATR. Ved 1 ATR var treffprosenten 50,48 %. Den lå 0,470 prosentpoeng
over forventet samsvar fra de samlede andelene OPP-valg og OPP-utfall.
Av dette var 0,418 prosentpoeng knyttet til samvariasjon mellom måneder.
Innen måned sto 0,051 prosentpoeng igjen, med spenn fra −0,267 til
+0,341 ved ny vekting av kvartalene. Ved 0,5 ATR var utslaget innen
måned −0,046 prosentpoeng. Avrundede tall.

**Stabilitet.** 10 000 trekninger med tilbakelegging av 16 hele
kalenderkvartaler ga samme konklusjon på felles og separate utvalg.
Ved begge avstander var treff mot siste M5-retning bedre, mens spennet
mot alltid NED og for Brier-forbedring mot 0,5 omfattet null.
AUC innen måned ved 1 ATR lå under 0,5 i alle fire år. Etterkontroll med
ett kvartal utelatt om gangen ga høyest 0,498437 og 0,496994 ved de to
avstandene. Med én utstedelse per time slo modellen begge faste retninger
på 5 og 7 av 12 mulige starttidspunkter. Alle tolv ble tatt med.
Kvartalene kan være avhengige. Spennene er beskrivende. Overlappende
historikk, felles normalisering og kjente utfall gir ingen uavhengig
bekreftelse. Ingen reversering av signal, målendring eller ny trening.

Kilde `d6648aaa5`, plan `881c8b0be233`, terminal `bf12d248fbf9`, resultat
`e3fb746852f4`, SOURCE `d6cc6075ee01`, FINAL `d9ab4e511a49`. 153 og 10
medlemmer kontrollert på samme disk. 103 tester, 1 340 tallkontroller,
1 109 fremoverpass med kompakt. Ingen sekvensprognoser, gradienter eller
oppdateringer. 111,75 s, 74 vaktsmålinger. Maks 50 °C GPU, 52 °C minne,
137,94 W og 558 MiB.

### COMPACT_BLOCKS 001 er avbrutt og forbrukt

Den første [kalenderkontrollen](gx1/audit/native_m5_passage_compact_blocks_v1.py)
stoppet ved `BLOCK_PERIOD`. 1 109 fremoverpass, ingen resultatfil.
Alle de første 33 batchene i 2021 inngår i optimeringen. Fra første
TRAIN-tidspunkt 3. januar kl. 23.05 UTC til 1. februar finnes høyst
8 075 M5-tidspunkter. De første 8 448 radene er utelatt i kontrollen.
Januar kan dermed ikke ha rader her. Planen krevde feilaktig 48 måneder
med data. Kilde `346a343da`, plan `cd55014837e9`, terminal `3507a11a97b2`,
SOURCE `be554277cbe3`, FINAL `9fed792a10ed`. Ingen relansering.

### M5_DISTANCE 001 er fullført. Behold opprinnelig mål

Ingen aktiv eller klargjort plan. Den lille treningstesten MFIT er brukt
og forkastet. Trening, DEV og TEST er stengt. Ingen påvist edge.
Se `current_work.direction_low_adverse_work.paired_path_goal.evidence.passage_m5_distance`.

[Kontrollen](gx1/audit/native_m5_passage_distance_v1.py) frøs begge
modeller ved steg 80. [Målingene](gx1/audit/native_m5_passage_distance_metrics_v1.py)
bruker samme prognose for 0,5 M5-ATR mot to utfall fra samme anker ved +5.
Hele TRAIN har 283 363 rader, hvorav 20 480 brukt i vektoppdateringer.
De øvrige 262 883 deler normalisering, priorer og overlappende tidsvinduer.

**Hovedresultat ved +60 minutter på de øvrige radene.** 226 708 hadde
entydige treff ved begge avstander. Siste M5-retning var uendret i 737
tilfeller og manglet i 794. Da gjensto 225 177 felles rader. Med kjent
siste retning hadde bare 0,5 et entydig treff på 14 759 rader og bare 1
på 16 602. 6 345 falt utenfor begge utvalgene.

| Modell og utvalg av par | AUC 0,5 ATR | AUC 1 ATR |
| --- | ---: | ---: |
| Sekvens, alle | 0,500590 | 0,499687 |
| Kompakt, alle | 0,502718 | 0,503956 |
| Siste M5, alle | 0,494953 | 0,497944 |
| Kompakt, samme år | 0,501813 | 0,501953 |
| Kompakt, samme år og begge trefftider | 0,501166 | 0,500819 |
| Sekvens, 2023 | 0,502723 | 0,499399 |
| Kompakt, 2023 | 0,504512 | 0,503846 |

Sekvensen valgte OPP på alle felles rader. Balansert treffsikkerhet
50 % ved begge avstander. Kompakt traff 113 251 mot 113 659 ganger,
balansert 50,28 % mot 50,47 %. Brier endret seg fra 0,24999542 til
0,24999400 for kompakt og fra 0,25039533 til 0,25037414 for sekvensen.
I 2023 ga 1 ATR kompakt 28 936 treff på 57 412 rader, 141 færre enn
alltid NED. I 2024 var det 296 færre enn alltid OPP.

**Stabilitet.** Par på tvers av år står for 97,17 % av økningen i
samlet AUC for kompakt. Det er en oppdeling av parbidragene. De felles
trefftidene brukes kun til etterkontroll. Uten 2022 går AUC innen år fra
0,502190 til 0,501663. Kompakt valgte OPP på 12,45 % av radene i 2021
og 65,47 % i 2024. Etter fratrekk for forventet samsvar gitt andelene
av OPP-valg og OPP-utfall i hvert år var merverdien i treff 0,196 og
0,346 prosentpoeng. Dette er beskrivende tall på TRAIN.

**Hva endret seg i fasiten?** 76 420 traff samtidig, 104 959 traff
senere i samme retning. 43 798 byttet side, 21 831 fra OPP til NED og
21 967 motsatt. Hele økningen på 408 treff for kompakt ligger her.
På disse radene ved 1 ATR traff siste M5-retning 22 236 ganger mot
22 103 for kompakt. Alle måtte gå minst 0,5 ATR motsatt før treff.
På alle felles rader økte gjennomsnittlig tid til treff med 8,85
minutter. Grensene for gjennomsnittlig motbevegelse før treff steg fra
0,085–0,191 til 0,294–0,330 M5-ATR. Ingen fremtidig hendelse brukes til valg.

**Reproduksjon.** Prisbarene bekreftet utfall, tid, manglende observasjoner
og grenser for motbevegelse. DIAGNOSIS og RANK stemte med opprinnelige
beregninger. Samme panel på 8 192 rader ga ingen endrede fortegn i to
beregningsoppsett med ulik batchstørrelse og gradientmodus. Maksimalt
AUC-avvik var 0,00000429. Opprinnelig panel ved +60 ga 7 507 rader og
sekvens-AUC 0,489223 ved 0,5. Krav om treff ved begge avstander ga
7 056 rader og sekvens-AUC 0,491788 mot 0,475431. Panelet er en delmengde.

Kilde `239142fbb`, plan `a41c6b7fe541`, terminal `64d98a2a1d33`, resultat
`0c24022512c0`, SOURCE `b62c860aab7f`, FINAL `5e6b2af0cb8c`. 148 og 10
medlemmer kontrollert på samme disk. 127 tester, 5 390 tallkontroller,
1 365 fremoverpass per modell og null gradienter eller oppdateringer.
750,52 s, 472 vaktsmålinger, maks 63 °C GPU, 72 °C minne, 198,39 W og 6 184 MiB.

### INTERLEAVE 001 er fullført. Ny batchfordeling forkastes

Ingen aktiv eller klargjort plan. Den lille treningen MFIT er forbrukt og
forkastet. Trening, DEV og TEST er stengt. Ingen påvist retningsfordel eller
økonomisk edge. Behold originalen som referanse. Se
`current_work.direction_low_adverse_work.paired_path_goal.evidence.passage_interleave`.

**Hva ligger bak svak retningsverdi?** På de 7 507 felles TRAIN-radene
ved +60 valgte sekvensmodellen ved steg 80 alltid OPP. AUC 0,489223
mot 0,497234 for siste M5-retning. Den traff 50,19 %, akkurat som alltid
OPP. I 2023 var AUC 0,518942 og i 2024 bare 0,466716. Retningsskillet
er ustabilt. På de to gjenbrukte DEV-periodene var alle felles valg også OPP.

Etterkontroll av RANK viser Brier 0,250332 ved steg 80 mot opprinnelig
prior 0,25000019. Trekker vi fra kvadrert feil i gjennomsnittet, gjenstår
0,25004568. Det er det beste en konstant forskyvning av alle
sannsynligheter uten avkorting kunne gitt med fasiten kjent i ettertid.
Ved steg 32 gjenstår 0,25000601. En enkel nivåjustering er utilstrekkelig
samlet. Ingen slik justering er brukt i modellen.

**Endret medlemskap i batchene.** [Kontrollen](gx1/audit/native_m5_passage_interleave_v1.py)
flyttet åtte rader fra hver opprinnelige batch til hver ny batch uten
fasit. Hver av de 8 192 radene beholdt plassen i dropout-masken. Alle
skjulte verdier stemte bit for bit etter tilbakeføring i begge modeller.
Samme 11 887 aktive celler og tap 1,7886478304. Første opprinnelige
gradient og tilhørende skårer ble gjenskapt eksakt. Ingen vektoppdatering.

Den typiske størrelsen målt som gjennomsnittlig absolutt OPP-utslag i
sekvensen falt fra 1 223,72 til 964,60 milliondeler (21,17 %). Etter
omfordeling fulgte utslaget flertallet i 28 av 29 batcher med flertall.
Tre hadde like mange OPP og NED. Før omfordeling var tallet 30 av 32.
Åtte av ti forhåndsbestemte krav sviktet.

| Sekvens +60 | AUC før | AUC ny | Skille før | Skille ny | Brier før | Brier ny |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021 | 0,499401 | 0,500774 | +0,172 | +1,019 | −0,931 | +0,221 |
| 2022 | 0,502575 | 0,497273 | +0,093 | −1,284 | +2,750 | −2,006 |
| 2023 | 0,502940 | 0,500570 | +0,270 | +0,113 | −0,073 | −0,127 |
| 2024 | 0,501937 | 0,499782 | +0,530 | +0,006 | −2,855 | +3,128 |
| Alle | 0,501769 | 0,499552 | +0,044 | −0,087 | −0,281 | +0,309 |

AUC i tabellen rangerer lokale utslag innen samme år og trefftid.
Skille og Brier er deriverte i milliondeler, lik vekt per batch. Det
samme fryste kontrollpanelet har 8 192 andre TRAIN-rader. Målingene
viser ingen trent prognosegevinst. I kompaktmodellen økte de absolutte
nivåutslagene og samlet rang falt.

Kilde `c2841826c`, plan `04e92a0df3aa`, terminal `f1e9e840fa55`, resultat
`05a664d62cc2`, SOURCE `865a6610481e`, FINAL `0d2aca67b5eb`. 140 og 10
medlemmer verifisert på samme disk. 86 tester og 5 279 tallkontroller.
520 parvise fremoverpass og 264 gradientberegninger per modell. 388,33 s,
244 vaktsmålinger, maks 57 °C GPU, 64 °C minne, 157,85 W og 3 662 MiB.

**Mål og dekning.** SCALE er etterregnet fra alle intervaller per år
på de samme 283 363 TRAIN-tidspunktene med felles anker ved +5.
Antall entydige treff ved +10 var 185 571 mot 69 890.

| M5-ATR ved +60 | Entydige | Begge i samme bar | Ufullstendig | Observert uten treff |
| --- | ---: | ---: | ---: | ---: |
| 0,5 | 260 513 | 19 622 | 3 074 | 154 |
| 1 | 262 492 | 2 204 | 6 217 | 12 450 |

1 051 manglende ankere inngår i ufullstendige forløp i begge rader.
DIAGNOSIS skåret alternativ M15 og H1. Sammenligningen av 0,5 mot 1
M5-ATR på felles kjente utfall er fullført i M5_DISTANCE 001.

### CONDITIONAL_BATCHES 001 er fullført. Nytt utgangslag forkastes før trening

Ingen aktiv eller klargjort plan. Trening, DEV og TEST er stengt. Ingen
påvist edge. Behold det opprinnelige felles utgangslaget som referanse.
Se `current_work.direction_low_adverse_work.paired_path_goal.evidence.passage_conditional_batches`.

[Kontrollen](gx1/audit/native_m5_passage_conditional_batches_v1.py)
beregnet 32 alternative førstegradienter fra de samme 8 192 kronologiske
TRAIN-radene i 2021. Hver batch à 256 startet med identiske delte vekter,
samme dropout og null momenttilstand. Første gradient og alle tilhørende
utslag ble gjenskapt eksakt. Ingen optimeringssteg. Kontrollpanelet på
8 192 andre rader var uendret. Ingen felles rad-ID. Vinduer kan overlappe.

**OPP-utslag avhenger av batch.** 3 803 OPP og 3 786 NED i kildene.
OPP-andelen var 55,19 % i første batch og 50,11 % samlet, med variasjon fra
41,10 til 60,92 %. Begge sekvensvariantene flyttet gjennomsnittet i
flertallets retning i 30 av 32 tilfeller. Korrelasjon 0,946 for originalen
og 0,933 for ny variant. Dette forklarer ikke alene OPP-skjevheten ved steg 80.

**Lokale utslag ved +60.** Tabellen gir gjennomsnitt over de 32 batchene
med lik vekt. AUC rangerer deriverte av P(OPP gitt entydig treff) innen
samme år og trefftid. Ved selve starttilstanden er prognosen konstant
med AUC 0,5. Skille og Brier-utslag er i milliondeler.

| Sekvens | AUC før | AUC ny | Skille før | Skille ny | Brier før | Brier ny |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021 | 0,499401 | 0,499130 | +0,172 | +0,010 | −0,931 | +0,432 |
| 2022 | 0,502575 | 0,500155 | +0,093 | −1,048 | +2,750 | −0,849 |
| 2023 | 0,502940 | 0,502179 | +0,270 | −0,080 | −0,073 | +0,002 |
| 2024 | 0,501937 | 0,501778 | +0,530 | +0,429 | −2,855 | +1,696 |
| Alle | 0,501769 | 0,500848 | +0,044 | −0,344 | −0,281 | +0,323 |

Ny variant dempet gjennomsnittlig absolutt nivåutslag fra 1 223,72 til
821,86 milliondeler (32,84 %). Den bedret samlet rang i 15 av 32 batcher,
skille i 12 og Brier i 14. Samlet gjennomsnitt gikk feil vei på alle tre
mål også når én vilkårlig batch ble utelatt. I 2023 holdt dette for
rang og skille, i 2024 var fortegnet for disse følsomt for enkeltbatcher.
Kompaktmodellens tilsvarende AUC falt fra 0,499855 til 0,498408.
Gjenbrukte rader og par er avhengige. Ingen ny treningsserie.

Kilde `66fe1d8bd`, plan `f95f82237135`, terminal `b18787502cdc`, resultat
`f47eaef391cc`, SOURCE `fa1985693147`, FINAL `500fc8565ab5`. 138 og 10
medlemmer lest tilbake på samme disk. 78 tester, 6 998 tallkontroller.
Windows-oppdatering stoppet første vertskontroll før plan. Ny kontroll
besto da prosessene var ferdige. 768 parvise fremoverpass og 512
gradientberegninger per modell. 597,93 s og 374 vaktsmålinger. Maks
58 °C GPU, 66 °C minne, 158,21 W og 3 680 MiB.

### CONDITIONAL_INITIAL 001 er fullført på ekte TRAIN

Ingen aktiv eller klargjort plan. Trening, DEV og TEST er stengt.
MFIT er forbrukt og forkastet. Ingen påvist retningsfordel eller økonomisk
edge. Den nye varianten er ikke tatt i bruk.
Se `current_work.direction_low_adverse_work.paired_path_goal.evidence.passage_conditional_initial`.

[Startkontrollen](gx1/audit/native_m5_passage_conditional_initial_v1.py)
gjenskapte første gradient på de samme 256 TRAIN-radene med lik dropout.
Begge modeller startet fra samme delte vekter som før. Representasjon og
tilfeldig tilstand stemte bit for bit. Tap på 387 aktive celler var
1,8463774653 per rad for begge varianter. Opprinnelig sekvensnorm
0,771729 ble gjenskapt, den nye var 0,619286. Ingen klipping slo inn.
Ny starttilstand `a0a696b5dc47` ble lagret og lest tilbake. Ingen trente
kontrollpunkter ble åpnet og ingen modell ble oppdatert.

På de samme 8 192 kontrollradene var 0 rad-ID-er felles med første batch.
11 736 observerte celler ga 3 787 OPP, 3 766 NED, 554 tvetydige treff og
3 629 videreførte intervaller uten treff. De to siste gruppene ga eksakt
null direkte gradient til ny retningskoordinat. Maks avvik fra uavhengig
beregnet utgangsgradient var 2,61 × 10⁻⁸. Starthodene ga samme fordeling,
tap 1,771931, AUC 0,5 og konstant P(OPP gitt entydig treff) på 49,9952 %.

**Lokalt utslag av den første AdamW-retningen ved +60.** Alle utslag i
milliondeler. Skillet er endringen i gjennomsnittlig betinget P(OPP) på
faktiske OPP minus tilsvarende på NED. Lavere Brier er bedre. Tallene
er deriverte ved start. Ingen endelig steglengde ble prøvd.

| Sekvens | Rader | OPP før | OPP ny | Skille før | Skille ny | Brier før | Brier ny |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021 | 1 871 | +1 762,35 | +1 040,13 | +8,35 | +4,07 | −26,01 | −14,92 |
| 2022 | 1 879 | +1 602,34 | +931,95 | +25,58 | +13,15 | +51,04 | +30,55 |
| 2023 | 1 866 | +1 638,36 | +962,84 | −2,96 | −2,13 | +3,08 | +2,01 |
| 2024 | 1 891 | +1 719,14 | +1 004,99 | −3,48 | −6,37 | −73,89 | −41,03 |
| Alle | 7 507 | +1 680,59 | +984,99 | +9,80 | +4,02 | −11,55 | −5,91 |

Nytt utgangslag ga 41,4 % mindre OPP-utslag og 59,0 % mindre samlet
skille. I 2024 skyldtes gunstig Brier-utslag bare at gjennomsnittet
flyttet seg mot årets OPP-andel. Ny variant ga −44,21 fra nivået og
+3,18 fra skillet. Skillet bidro negativt til kvaliteten både i 2023 og
2024. I kompaktmodellen gikk samlet skille fra +1,78 til −0,82.
Panelet er gjenbrukt TRAIN med overlappende vinduer.

Kilde `f1b5d021a`, plan `32d6c7a79eb3`, terminal `5b1142b2a006`, resultat
`8b010fda18d1`, SOURCE `46de4acc2a1b`, FINAL `73a5ba199114`. 135 og 11
medlemmer verifisert på samme disk. 118 tester og 176 tallkontroller.
272 parvise fremoverpass og 528 gradientberegninger per modell. 200,24 s,
130 vaktsmålinger, maks 50 °C GPU, 54 °C minne, 150,38 W og 6 324 MiB.
Første sensorkall fikk tidsavbrudd før CLAIM. Kjør
`scripts/gx1_passage_telemetry_ready.py` før CUDA-preflight. Begge signerte
målinger tok 0,569 s og forhåndskontrollen besto med uendret grense.

### Betinget retning er testet gjennom begge modeller på syntetiske innganger

Se `current_work.direction_low_adverse_work.paired_path_goal.evidence.passage_conditional_paths`.

**Kontroll av innganger og utgangslag.** [Integrasjonstesten](tests/test_native_m5_passage_conditional_paths_v1.py)
bruker den virkelige tekniske sekvensmodellen og kompaktmodellen på CPU.
Den tidligere testhjelperen brukte hele kontekstprofilen. Testen velger
nå eksplisitt de 75 tekniske kontekstfeltene og sjekker at verdiene stemmer
med signalene i samme tidssteg. Endringen gjelder bare syntetiske tester.

Startfordelingen og de kumulative sannsynlighetene stemte innen
2 × 10⁻¹⁵. Sekvensens delte representasjon var bitidentisk mellom
variantene i samme beregningsmodus. Med og uten gradienter kan CPU gi
litt forskjellig avrunding. Kontrollene sammenligner begge modi separat.
Ukjent side ga null direkte retningsgradient. Feil utgangslagsformat ble
avvist ved gjenoppretting. Original modell og tilfeldig tilstand var uendret.

**Hva kan nå retningsmålet?** Null startvekter i utgangen gir først null
gradient til delte lag. Med faste syntetiske utgangsvekter reagerte alle
åtte MTF-enkodere. Ingen lokal enkoder reagerte før den nullstilte
projeksjonen `specialist_out.weight` ble satt til 0,01 ganger identiteten
i testkopien. Da ga én kontrollert parameter per enkoder utslag i alle åtte
lokale og alle åtte MTF-enkodere. På én syntetisk sekvens ga 255 numeriske
felt per tidsramme, alle fem kategoritabellene og de fire egne D1-feltene
utslag. Tre fokuserte tester besto. Ingen vekter ble trent. Ingen påvist
prognosegevinst for den nye varianten.

### RANK 001 er fullført. Ingen par endret rang ved +60

Se `current_work.direction_low_adverse_work.paired_path_goal.evidence.passage_rank`.
Samme 8 192 TRAIN-rader og samme fire kombinasjoner som i CROSS. Alle
fire logittsjekksummer, fasitgrunnlag, fortegnstall, tap og kontrollpunkter
med AdamW og RNG stemte med originalene. Ingen gradienter eller oppdateringer.

**+60 minutter.** 7 507 sammenlignbare utfall. For hver kombinasjon
ble alle 14 088 552 OPP/NED-par telt direkte før og etter rettelsen.
Ingen par skiftet plass eller gikk til eller fra lik rang. Det samme
gjaldt de 1 945 876 parene med likt år og treffminutt. Parene deler
rader. Fem prognoser per kombinasjon hadde lik retningsverdi i alle
åpne intervaller. Skårene endret seg med høyst 2,23 × 10⁻¹⁶.

| Delte lag / utgangslag | 32 / 32 | 80 / 32 | 32 / 80 | 80 / 80 |
| --- | ---: | ---: | ---: | ---: |
| AUC +60 samme år og treffminutt | 0,50417 | 0,49814 | 0,49934 | 0,49429 |
| Samme mål i 2023 | 0,50944 | 0,50692 | 0,51292 | 0,51420 |
| Samme mål i 2024 | 0,51094 | 0,50028 | 0,50411 | 0,47532 |
| AUC +10 samlet før | 0,50186346 | 0,49785719 | 0,49631312 | 0,49121966 |
| AUC +10 samlet korrigert | 0,50186395 | 0,49785746 | 0,49631332 | 0,49121938 |

**+10 minutter.** På 7 229 277 par ga direkte logitforskjell henholdsvis
+3,5, +2, +1,5 og −2 i netto antall riktig rangerte par med halv vekt for
lik rang. Ved +15, +30, +60, +240 og +1 440 var hele siderapporten lik.
CROSS-konklusjonen står. 8 182 OPP av 8 182 gyldige ved steg 80. Ingen
retningsfordel eller økonomisk edge påvist.

Kilde `29634a651`, plan `540edb1fcff5`, terminal `58fa4acf66d4`, resultat
`b994e3d64e60`, SOURCE `2cb1863a1310`, FINAL `3790964fbc4e`.
135 og 10 medlemmer kontrollert på samme disk. 123 tester og 997
etterkontroller. 512 fremoverpass og 1 024 beregninger av utgangslaget.
249,78 s og 160 vaktsmålinger, maks 51 °C GPU, 56 °C minne, 158,61 W
og 3 396 MiB. Ingen DEV, TEST, ny trening eller handel.

Den syntetiske kontrollen av begge modellene er gjennomført som beskrevet øverst.

### Rettet falsk rangering ved like retningsodds

Se `current_work.direction_low_adverse_work.paired_path_goal.evidence.passage_side_rank`.
Ingen ny trening, DEV, TEST eller handel.

**Feil og rettelse.** Når forholdet mellom OPP og NED er likt i alle
åpne intervaller, skal forholdet også være likt etter summering. På 11
syntetiske rader med én til elleve åpne perioder ga avrunding av de to
summene AUC 0,61667 eller 0,38333 ved +60, avhengig av fasiten.
[Skåringen](gx1/audit/native_m5_passage_side_metrics_v1.py) og
[grupperingen](gx1/audit/native_m5_passage_hit_time_v1.py) bruker nå
den eksakte logitforskjellen i slike tilfeller. Ved skiftende forhold
brukes fortsatt de kumulative sannsynlighetene. Ingen toleranse for å
slå sammen ulike skårer. Den nye betingede varianten leverer egen
retningsverdi før felles tidsledd legges til. Like endepunkter bevares.

Alle seks horisonter ga AUC 0,5 ved lik retning. Reelle forskjeller i
syntetiske logitter ned til 10⁻¹⁷ ga fortsatt ulik rang. 99 tester besto.
De 15 tidligere syntetiske gradientkontrollene og fem AdamW-beregningene
ble gjenskapt på oppdatert kilde. Den gamle kilden finnes i `4f5e3acd6`.

**Etterkontroll av +10 på reelle TRAIN-aggregater.** Samme logitter ved
steg 80 i MFIT og HIT_TIME, verifisert med sjekksummer. Ved første mulighet
er logitforskjellen eksakt retningsmål. På 5 378 felles treff i hvert løp
var årlig AUC i originalen uendret i alle fire år. For den forkastede
varianten endret rangeringen seg med et halvt par per år.

| År | Antall | Original | MFIT før | MFIT korrigert |
| --- | ---: | ---: | ---: | ---: |
| 2021 | 1 272 | 0,48094488 | 0,46295545 | 0,46295422 |
| 2022 | 1 375 | 0,49963397 | 0,50419244 | 0,50419139 |
| 2023 | 1 344 | 0,51053855 | 0,51118296 | 0,51118406 |
| 2024 | 1 387 | 0,48395571 | 0,48812577 | 0,48812681 |

Ingen endret konklusjon for MFIT. CROSS brukte allerede direkte
logitforskjell for de årlige +10-tallene. Originalkvitteringer beholdt.
RANK 001 ovenfor kontrollerte deretter +60 på radnivå.

### Separat utgangslag for første treff er kontrollert syntetisk

Se `current_work.direction_low_adverse_work.paired_path_goal.evidence.passage_conditional_synthetic`.
Den lille treningen MFIT er brukt opp. Ingen ny trening, DEV, TEST eller handel.

**Påvist kobling.** I den opprinnelige modellen med fire frie logitter
får både en observert periode uten treff og et treff begge veier i samme
M5-bar en direkte gradientforskjell mellom OPP og NED lik P(OPP) − P(NED)
i risikocellen. Det trekker ved ren gradientnedstigning forskjellen mot
null. Dette er en følge av parameteriseringen og forklarer ikke alene
hvorfor sekvensen velger OPP.

[Ny variant](gx1/models/native_m5_first_passage_conditional_v1.py) beregner
sannsynlighet for treff, tvetydig treff gitt treff og OPP gitt entydig treff.
Fire felles utfall, samme +5-anker og 1/j-blanding. Direkte tap fra
loggsannsynlighetene. 15 syntetiske sammenligninger med én aktiv verdi
av 128. Ved første logitforskjell ±0,08534 ble den opprinnelige
gradientforskjellen ±0,027229. Med den nye varianten ble direkte gradient
til sidevektene nøyaktig null ved ukjent side. Tidsgradienten besto ved
observert risiko. Maks avvik i sannsynlighet 5,11 × 10⁻¹² og i tap
1,63 × 10⁻¹¹. Ingen reelle vekter eller rader ble åpnet.

**AdamW ved start.** Beregnet endring i logitforskjell ved +10 med
null startmomenter og samme skjulte enhetsvektor på alle 256 rader.
Resten av radene hadde ingen treff gjennom +10. Ingen klipping slo inn.

| OPP / NED | Opprinnelig | Ny variant |
| --- | ---: | ---: |
| 84 / 80 | +0,000400 | +0,000200 |
| 105 / 100 | nær null | +0,000200 |
| 80 / 84 | −0,000400 | −0,000200 |
| 100 / 105 | nær null | −0,000200 |
| 128 / 128 | nær null | +0,000200 |

De to første radene har lik andel OPP blant treff. Ved 105 / 100 får
begge opprinnelige logitter negativ gradient. AdamW flytter dem omtrent
like mye. Ved 128 / 128 gir den svake NED-prioren i ny variant en liten
overkorreksjon mot OPP. Null direkte gradient fjerner heller ikke eldre
momentum eller virkninger via delte lag. Ingen påvist gevinst i rangering.

43 tester besto med [de nye kontrollene](tests/test_native_m5_first_passage_conditional_v1.py).
Den aktive treneren er uendret.

Rangeringen er korrigert og kontrollert i RANK 001.

### CROSS 001 er fullført. Utgangslaget fra steg 80 gir ensidig OPP

Ingen aktiv eller klargjort plan. Trening stengt. Se
`current_work.direction_low_adverse_work.paired_path_goal.evidence.passage_cross`.
På de samme 8 192 TRAIN-radene ble de fryste representasjonene fra
steg 32 og 80 vurdert med begge originale utgangslag. Begge naturlige
kombinasjoner gjenskapte logitter og skårer eksakt. Kombinasjonene
på tvers ble bare regnet ut i minnet. De er ingen treningskandidater.

| Delte lag / utgangslag | 32 / 32 | 80 / 32 | 32 / 80 | 80 / 80 |
| --- | ---: | ---: | ---: | ---: |
| OPP blant 8 182 gyldige ved +60 | 6 216 | 7 224 | 8 182 | 8 182 |
| Gjennomsnittlig P(OPP) i prosent | 50,09 | 50,18 | 50,93 | 51,88 |
| AUC +60 alle sammenlignbare | 0,49392 | 0,48586 | 0,49318 | 0,48922 |
| AUC +60 samme år og treffminutt | 0,50417 | 0,49814 | 0,49934 | 0,49429 |
| Samme mål i 2023 | 0,50944 | 0,50692 | 0,51292 | 0,51420 |
| Samme mål i 2024 | 0,51094 | 0,50028 | 0,50411 | 0,47532 |
| AUC +60 ved treff +10 i 2024 | 0,51318 | 0,50193 | 0,50648 | 0,47866 |
| Retningsdel per entydig treff | 0,693252 | 0,693273 | 0,693171 | 0,693747 |
| Samlet tap per utstedelse | 1,756504 | 1,742178 | 1,742476 | 1,707645 |

**OPP-skjevhet.** Utgangslaget fra steg 80 ga bare OPP ved alle seks
horisonter også med delte lag fra 32. Uten lært konstantledd var første
logitgap positivt på samtlige 8 192 rader i begge kombinasjonene med
utgangslag fra 80. Endring i gjennomsnittlig første gap var +0,086417.
Fra 32/32 ga bare nye delte lag +0,004659 og bare nytt utgangslag
+0,047235. Samspill ga +0,034523. Endret konstantledd utgjorde bare
+0,000341 av hele endringen.

**Rangering og tap.** På like år og treffminutter svekket både nye
delte lag og nytt utgangslag AUC i begge rekkefølger. I 2024 ga delte
lag alene −0,010661 og utgangslag alene −0,006829. Samspillet sto for
ytterligere −0,018129. I 2023 var samspillet +0,003796. Ved vurdering
på tvers av alle treffminutter avhenger fortegnet for utgangslaget av
hvilke delte lag som brukes. Ingen entydig årsaksfordeling følger av
byttet. På alle kontrollradene endret tapet per utstedelse seg med
−0,042160 fra tid, −0,007156 fra tvetydighet og **+0,000457 fra retning**.

Kilde `e00d5f564`, plan `83cfc4bc857d`, terminal `65a499385ec7`, resultat
`c3fc9372c3cd`, SOURCE `93cc47c8d88b`, FINAL `3e62904170d4`.
130 og 10 medlemmer kontrollert på samme disk. 130 tester og 3 280
tallkontroller, maks avvik under 1,14 × 10⁻¹³. 512 fremoverpass og
1 024 kontroller med utgangslaget. Null gradienter eller oppdateringer.
247,30 s og 158 vaktsmålinger, maks 51 °C GPU, 56 °C minne, 152,97 W
og 3 396 MiB. Uendret AdamW og RNG. Ingen DEV, TEST eller økonomisk bevis.

### HIT_TIME 001 er fullført. Tid til første treff forklarer ikke hele fallet

Ingen aktiv eller klargjort plan. Trening stengt. Se
`current_work.direction_low_adverse_work.paired_path_goal.evidence.passage_hit_time`.
Samme 8 192 TRAIN-rader og 7 507 sammenlignbare entydige utfall som
MFIT. Primærmålet bruker en fast +60-prognose. Hvert OPP-utfall
sammenlignes med NED-utfall fra samme år og samme treffminutt.
Tidspunktet ble bare brukt etter at prognosene var laget. Samme
skårer som i GRADIENT og MFIT. Ingen nye vekter eller terskler.

| AUC ved +60 | Alle par | Samme år | Samme år og treffminutt | Samme batch og treffminutt |
| --- | ---: | ---: | ---: | ---: |
| Sekvens 32 | 0,49392 | 0,49739 | 0,50417 | 0,51035 |
| Sekvens 80 | 0,48922 | 0,49316 | 0,49429 | 0,49376 |
| Kompakt 80 | 0,49974 | 0,49640 | 0,49704 | 0,48167 |
| Siste fortegn | 0,49723 | 0,49712 | 0,49551 | 0,49430 |
| Forkastet MFIT 80 | 0,49164 | 0,49380 | 0,50128 | 0,49729 |

1 945 876 par innen samme år og treffminutt. De deler rader og kan
ikke telles som uavhengige forsøk. 11 rader uten motpart inngår i tap,
uten par i AUC. Sekvensens Brier ved 80 var 0,250332 mot 0,250000
for fast TRAIN-prior. Betinget skille gikk fra +20,18 til −68,98
milliondeler, målt som forskjell i P(OPP gitt entydig treff) på
OPP og NED, vektet med antall par.

| År | Rader | Par | Sekvens 32 | Sekvens 80 | Siste fortegn | Bidrag til endret AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021 | 1 871 | 446 274 | 0,48518 | 0,48537 | 0,49365 | +0,00004 |
| 2022 | 1 879 | 505 976 | 0,50904 | 0,50241 | 0,49536 | −0,00172 |
| 2023 | 1 866 | 481 563 | 0,50944 | 0,51420 | 0,48641 | +0,00118 |
| 2024 | 1 891 | 512 063 | 0,51094 | 0,47532 | 0,50584 | −0,00937 |

**Hvor rangeringen svekkes.** 5 378 av 7 507 traff allerede ved +10
minutter, første mulighet etter +5-ankeret. Disse ga 92,93 % av parene.
På 1 387 slike rader i 2024 falt +60-rangeringen fra 0,51318 til
0,47866. Denne ene gruppen bidro med −0,00851 av netto −0,00987
(86,15 %). Direkte +10-prognose på de samme radene falt fra 0,51205 til
0,48396. Bedre gjennomsnittlig kalibrering kan skjule svak rangering.
Uten 2024 ble +60-AUC på like treffminutter 0,50174 mot 0,50106.
Dette er en etterkontroll, ingen år fjernes.

I 2023 endret de tidligste parene seg fra 0,51200 til 0,51246. Par
med likt, senere treffminutt gikk fra 0,47077 til 0,54037. Bare 29 983
slike par, mot 451 580 ved første mulighet. Retrospektiv bruk av
utgangens faktiske treffminutt ga 0,49432 samlet ved like tider ved
steg 80. Uten gruppering ga den 0,50217. Faktisk trefftid er ukjent når
prognosen lages. Ingen selvstendig prognose eller økonomisk edge påvist.

Kilde `6fed8d2df`, plan `01d1d2514ccc`, terminal `45a6e0522bb2`, resultat
`3902403a75dc`, SOURCE `550bd11aa83f`, FINAL `6c13b7eb5950`. 128 og 10
medlemmer verifisert på samme disk. 124 tester. 4 132 tallkontroller
av blant annet gruppetall og rangering, maks avvik under 1,14 × 10⁻¹³.
768 parvise fremoverpass, null gradienter og oppdateringer. Tre
kontrollpunkter med AdamW og RNG uendret. 333,26 s, 214 vaktsmålinger.
Maks 52 °C GPU-kjerne, 58 °C minne, 159,53 W og 6 254 MiB.

CROSS 001 ovenfor målte endringene i delte lag og utgangslag.

### MFIT 001 er fullført. Endringen av AdamW er forkastet

Ingen aktiv eller klargjort plan. Trening stengt. MWARM, MCOLD og MFIT
er brukt opp. Vanlig AdamW beholdes som referanse. Ingen påvist
retningsfordel, uavhengig bekreftelse eller økonomisk edge.
Se `current_work.direction_low_adverse_work.paired_path_goal.evidence.passage_mfit`.

**Forsøk.** Bruker godkjente en liten treningstest. Både originalen og
kandidaten fortsatte fra nøyaktig samme tilstand ved steg 32
(`2bf3805be80e`). 48 nye oppdateringer per modell på 12 288 TRAIN-rader,
12 batcher per år i 2021–2024. Ved hvert steg 33–80 ble innkommende
`exp_avg[:4,:]` i sekvensens `readout.weight` satt til null rett før
AdamW-oppdateringen. 512 verdier. Samme gradientberegning, klipperegel,
andremomentregel, stegteller, momentkorreksjon og øvrig modell. Etter
første oppdatering kan alle lærte størrelser i sekvensarmen endres.
Begge løp klippet sekvensgradienten i 46 av 48 steg.

**Resultat på identiske kontrollrader.** 8 192 rader i TRAIN med
rekkefølge `a4bbd3dea07b`, hvorav 2 048 fra 2023. Ingen av disse
radene ble brukt til vektoppdateringer. Vinduene kan overlappe, og
panelet er gjenbrukt i utviklingen. Samme 7 507 entydige utfall med
kjent siste fortegn ved +60 min, hvorav 1 866 i 2023. Skillet er
gjennomsnittlig P(OPP først) minus P(NED først) på faktiske OPP,
fratrukket samme størrelse på faktiske NED. Tabellen viser skillet i
milliondeler. AUC rangerer P(OPP gitt entydig treff).

| Mål | Original | Endret | Original 2023 | Endret 2023 |
| --- | ---: | ---: | ---: | ---: |
| Retningsskille +60 | −194,63 | −215,93 | +72,11 | +143,01 |
| AUC +60 | 0,48922 | 0,49164 | 0,51894 | 0,50815 |
| Gjennomsnittlig P(OPP) +60 | 51,88 % | 50,60 % | 51,87 % | 50,55 % |
| Faktisk OPP +60 | 50,19 % | 50,19 % | 49,95 % | 49,95 % |
| Brier retning +60 | 0,250332 | 0,250077 | 0,250355 | 0,250006 |
| Retningstap per entydig treff | 0,693747 | 0,693399 | 0,693881 | 0,693254 |
| Samlet tap per utstedelse | 1,707645 | 1,723360 | 1,733168 | 1,748780 |
| Brier treff +10 | 0,185597 | 0,189522 | 0,181733 | 0,186748 |
| Brier treff +60 | 0,00050990 | 0,00047559 | 0,00099106 | 0,00099102 |

Begge ga **8 182 OPP og 0 NED** ved alle seks rapporterte horisonter
+10, +15, +30, +60, +240 og +1 440 min. Samme treffprosent som alltid
OPP og 50 % balansert treffsikkerhet ved +60. Årsvis AUC ved +60 for
kandidaten var 0,49193, 0,49240, 0,50815 og 0,48301. Vektet med antall
OPP/NED-par innen samme år ble AUC 0,49316 mot 0,49380 for original
og kandidat. Det er fortsatt svakt også innen år. Kompakt ga 0,49974
samlet. Siste bevegelse ga 0,49723. Fast TRAIN-prior ga Brier 0,250000.

**Hvorfor lavere retningsfeil ikke var nok.** Sammenlign Brier med en
konstant satt til modellens eget gjennomsnitt innen hver gruppe.
Differansen er Var(p) − 2 Cov(p, y) for betinget OPP-sannsynlighet p
og faktisk OPP y. Positivt betyr at variasjonen fra rad til rad koster.
Dette er en etterberegning uten terskelvalg. Samlet steg ekstrakostnaden
fra 49,42 til 64,77 milliondeler. 2023 var eneste år med gevinst fra
variasjonen, fra −14,37 til −29,51. Samlet OPP-avvik falt fra +1,69
til +0,41 prosentpoeng. I 2023 falt det fra +1,92 til +0,60.
Kandidatens første logitgap var fortsatt positivt på alle 8 192 rader
selv uten lært konstantledd.

Samlet tap steg i alle fire år. Per utstedelse bidro tid med +0,012422,
tvetydighet +0,003615 og retning −0,000321. Ved +10 min i 2023 var
varslet treff 74,63 % mot 72,69 %, observert 72,44 %. Bedre gjennomsnitt
kom med dårligere Brier. Ved +60 var det 99,995 % mot 99,993 % og
99,901 % observert. Treff omfatter også begge sider i samme bar.
Ukjente utfall er utelatt. På de 20 480 besøkte radene
(`43783a1d06c6`) steg tapet fra 1,732297 til 1,745513. Ingen ny
DEV- eller TEST-skåring. Første treff ved 0,5 M5-ATR fra +5 min er en
annen oppgave enn sluttretning eller netto avkastning.

**Kontroll.** MWARM lagret steg 34. MCOLD reproduserte 35–36 fra
steget etter fysisk omstart. Sluttilstand `ff0f28e5d0c2` inkluderte
modellene, AdamW og CPU/GPU-RNG. MFIT startet fra originalt steg 32,
gjenskapte alle fire steg og den samme tilstanden, og nådde
`52682c3d8e40` ved steg 80. Kompakt var identisk steg for steg og i
sluttilstand med RNG. Alle åtte lokale og åtte MTF-familier ga utslag.
Originalens logitter `01149adb4cdd` og skårer ble gjenskapt eksakt.
Kandidatens logitter `92c15e08f175`. 126 etterberegninger av blant annet
årssummer og tapsdeler ga maks absolutt avvik 6,67 × 10⁻¹⁶.

Kilde `068563b46`, 116 fokuserte tester. Alle tre kjøringer brukte egne
kvalifiserte fysiske oppstarter. Ingen vedlikeholdsprosess ble stoppet
eller unntatt fra vaktene. Arkivene er verifisert på samme disk.
MFIT tok 632,76 s. 404 målinger. Maks 62 °C GPU, 70 °C minne, 196,79 W
og 4 630 MiB. Ingen avviste payloadforsøk.

| Jobb | Boot | Plan | Terminal | Resultat | SOURCE | FINAL |
| --- | ---: | --- | --- | --- | --- | --- |
| MWARM | 106 | `2ba283516f6b` | `fd1cb0643fd3` | `4db6654a4f4f` | `4241aee1766c` | `68cbc73b64fa` |
| MCOLD | 107 | `c91d3f581c99` | `c20665438784` | `0500b29aef3e` | `8be1b69f0742` | `33b35a1bc11d` |
| MFIT | 108 | `7f2a39418d83` | `63d9dc981bce` | `437053a14e4e` | `361064432574` | `4305b508b88c` |

HIT_TIME 001 ovenfor kontrollerte deretter rangering ved like treffminutter.

### EARLY 001 er fullført og forbrukt

Se `current_work.direction_low_adverse_work.paired_path_goal.evidence.passage_early`.
Fryst steg 80, 8 192 TRAIN-rader, ingen trening, DEV eller TEST. Bare
innkommende førstemoment i `sequence.readout.weight[:4]` (512 verdier)
ble utelatt i kopien. Felles klipping, dagens gradient, andremoment,
stegtellere, sene rader, konstantledd og delte bidrag var identiske.
Kontrollpunkt `0102b61a6f5d` med AdamW og RNG samt radrekkefølge
`a4bbd3dea07b` og logitter uendret. Maks avvik mot ADAMW 001
1,09 × 10⁻¹⁷ og mot tidlig etterberegning 2,23 × 10⁻¹¹.

**Resultat.** Lokale endringer i milliondeler, vanlig AdamW og maskert
fra samme punkt. Hvert forslag måles uten egen batch. 32 forslag med
overlappende vinduer. Positivt skille og lavere tap er ønskelig.
Treff betyr første passering i en av retningene, inkludert samme bar.
Brier måler feil i treffsannsynlighet. Ukjente utfall er utelatt.

| Mål | Vanlig | Maskert | Vanlig på 2023 | Maskert på 2023 |
| --- | ---: | ---: | ---: | ---: |
| Skille +60 | −4,885 | +3,523 | −8,292 | −25,456 |
| Retningstap | −67,97 | −42,17 | −91,14 | −37,50 |
| Samlet tap | +182,15 | +300,14 | +3 122,30 | +2 996,70 |
| P(OPP først) − P(NED først) +60 | −1 559,85 | −812,09 | −1 643,48 | −781,47 |
| P(OPP gitt entydig treff) +60 | −807,30 | −414,65 | −856,43 | −398,13 |
| Treffsannsynlighet +10 | +10 009,4 | +8 608,6 | +9 421,4 | +8 146,8 |
| Brier +10 | +281,14 | +245,29 | +910,81 | +795,76 |
| Treffsannsynlighet +60 | +32,78 | +27,98 | +8,83 | +8,04 |
| Brier +60 | −10,19 | −8,37 | +0,064 | +0,055 |

Samlet positivt skille i 15 mot 24 av 32 forslag, men på de 2 048 radene
fra 2023 i 11 mot 5. Maskering var svakere på 2023 i 30 av 32 par,
inkludert 24 av 24 forslag fra øvrige år. Forslag FRA 2023 mot de andre
31 batchene ga −11,484 og −2,184. Det er en annen sammenligning.
Gjennomsnittlig fryst OPP-sannsynlighet var 51,88 % mot 50,19 % OPP
på 7 507 felles rader. I 2023 var den 51,87 % mot 49,95 % på 1 866.
Treff +10 på 2023 var varslet 74,63 % mot 72,44 % observert. +60 var
99,995 % mot 99,90 %. Ingen ny prognose, læring eller edge følger av
disse lokale beregningene. Maskeringen er ikke tatt i vanlig bruk.

Kilde `d8f7adc2a`, plan `80e97d1fe644`, terminal `ee42596a73ec`, resultat
`822dbab25b33`, SOURCE `94bf48efc359`, FINAL `d4047d72c728`. 123 og 10
medlemmer kontrollert på samme disk. 101 tester. 256 fremoverpass og
3 072 gradientberegninger. 1 317,44 s og 824 vaktsmålinger. Maks 59 °C
GPU, 68 °C minne, 157,95 W og 6 712 MiB. 99 serier etterkontrollert.

**Langsiktig mål.** Etterprøv treningsinnstillingene og påvis eventuell
retningsfordel og netto etter kostnader. Den lille kontrollen som ble
åpnet etter EARLY er fullført og forkastet. Se MFIT 001 ovenfor.

### READOUT 001 er fullført og forbrukt

Ingen aktiv eller klargjort plan. Trening stengt. Se
`current_work.direction_low_adverse_work.paired_path_goal.evidence.passage_readout`.
Uendret steg 80, 8 192 TRAIN-rader i samme rekkefølge, 32 batcher à 256.
Ingen DEV, TEST, utvalg, endret prognose eller oppdatering. Utgangslaget
ble beregnet på nytt. Delte bidrag og klippefaktor fra ADAMW 001 ble holdt
fast. Alle opprinnelige projeksjoner på egen batch og de øvrige 31 ble
gjenskapt med maks avvik 1,78 × 10⁻¹⁴. Skårer og logitter var identiske.

**Hva svekker skillet ved +60 min?** Målet er gjennomsnittlig P(først OPP)
minus P(først NED) på 3 768 OPP-utfall, fratrukket samme mål på 3 739
NED-utfall. Hvert lokalt forslag måles på de øvrige 31 batchene.
Tabellen viser bidrag til endring i dette skillet, i enheter av 10⁻⁶.
Positivt betyr bedre skille. Felles nevner fra AdamW etter fullt
gradientbidrag. Avrundingsrest i summen under 2 × 10⁻¹¹ i opprinnelig skala.

| Utgangslag | Sekvens, snitt | Positivt | Kompakt, snitt | Positivt |
| --- | ---: | ---: | ---: | ---: |
| Tid | +0,114 | 21/32 | +0,292 | 26/32 |
| Tvetydighet | −0,210 | 2/32 | −0,094 | 2/32 |
| Retning | −2,530 | 20/32 | −0,020 | 17/32 |
| Lagret førstemoment | −5,765 | 2/32 | +2,843 | 32/32 |
| Samlet utgangslag | −8,391 | 13/32 | +3,022 | 22/32 |

Lagret førstemoment står for 68,7 % av netto svekkelse i sekvensens
utgangslag. De 20 positive retningsbidragene var i snitt +4,30, de 12
negative −13,91. Det forklarer forskjellen mellom antall og gjennomsnitt.
Produktregelen deler −8,391 i −8,271 fra endret balanse mellom OPP og
NED gitt entydig treff og −0,120 fra endret sannsynlighet for entydig
treff. Målet er følgelig mest påvirket av retningsbalansen her.

**Vektenes plassering.** Utgangslaget blander to sett vekter med 1/j og
1 − 1/j, der j teller M5-intervaller fra ankeret ved +5 min. Momentum i
det første settet ga −8,408 i snitt og var negativt i 32/32. Det andre
ga +2,646 og var positivt i 32/32. Konstantleddene ga −0,003.
Den samme oppdelingen for kompakt ga +2,345, +0,488 og +0,010.
Dette knytter effekten til den tidlige delen av sekvensens utgangslag.
Hvilke historiske tap som bygget opp momentet kan ikke leses ut av dette.

**Én utelatelse av gangen.** Med ny beregning av andremomentet, samme
inngående andremoment og stegteller var hele sekvensmodellens bidrag
−4,885 som før. Uten tid ble det −5,005, uten tvetydighet −4,667,
uten retning −2,415 og uten utgangslagets lagrede førstemoment +0,880
(22/32 positive). Sistnevnte ga høyere lokalt retningstap, samlet tap
og OPP minus NED enn dagens forslag i alle 32 sammenligninger.
Ingen generell nullstilling av momentum anbefales.

**Separat etterberegning.** `early_comparison()` i
`gx1/audit/native_m5_passage_readout_v1.py` trekker kun fra den tidlige
vektgruppens projiserte momentbidrag. Avstemt med utelatelse av hele
momentet pluss sene vekter og konstantledd. Ingen nye modellkall.
Sekvens gikk fra 15/32 til 24/32 positive og +3,523 i snitt. Gruppert
etter året som leverte forslaget, 2021–2024, ble snittene +2,417,
+6,852, −2,184 og +7,009. Hver måling bruker fortsatt de øvrige 31
batchene på tvers av år med overlappende vinduer. Kompakt gikk fra
+4,621 til +2,276. Utforskende lineær beregning med opprinnelig
avrundingsrest. Andre tap og ny rangering for dette grepet er ubevist.

Kilde `60a2616dd`, plan `8026a33c75c2`, terminal `3ae0d61f9690`, resultat
`3485647e21d0`, SOURCE `d7b39202fd58`, FINAL `e981d1a1e992`. 121 og 10
medlemmer lest tilbake på samme disk. Radrekkefølge `a4bbd3dea07b` og
kontrollpunkt `0102b61a6f5d` uendret inkludert AdamW og Torch RNG.
256 fremoverpass og 2 816 gradientberegninger per modell. 198,66 s,
130 vaktsmålinger, maks 51 °C GPU, 56 °C minne, 147,26 W og 3 420 MiB.
91 tester før måling. Etterpå besto 13 fokuserte tester ved tillegg av
etterberegningen og 14 av overleveringen. Feil feltnavn ved lukking ble
rettet mot terminalen i begge policykopier. Egen test avviser dette avviket.

### ADAMW 001 er fullført og forbrukt

Ingen aktiv eller klargjort plan. Trening stengt. Ingen DEV- eller TEST-lesing
i kontrollen. Treneren, vektene og klippereglene er uendret. Se
`current_work.direction_low_adverse_work.paired_path_goal.evidence.passage_adamw`.

**Konklusjon.** AdamW peker i snitt mot et mindre OPP-overskudd ved steg 80.
Skillet mellom faktiske OPP- og NED-utfall blir i snitt litt svakere i
den lokale beregningen for sekvens. Observasjonen forklarer ikke hvordan
skjevheten oppsto fra steg 32 til 80. Sekvens valgte fortsatt OPP på
8 182 av 8 182 gyldige rader ved +60 minutter. Begge modellers logitter
og skårer var identiske med SIDE_PRIMARY 001.

32 separate regnestykker fra samme fryste AdamW-tilstand i eval-modus.
Hver gang brukes én batch på 256 rader for forslaget og de øvrige 31
for målingen nedenfor. Radene er de samme 8 192 fra TRAIN 2021–2024.
Vinduene overlapper og forslagene er ikke uavhengige forsøk. Tabellen
teller fortegn i lokale førsteordensberegninger. Ingen vektendring ble
utført. Ingen ny treffprosent, AUC eller generalisering følger av dette.

| Modell og beregnet variant | Lavere retningstap | Mindre OPP minus NED | Bedre skille | Lavere samlet tap |
| --- | ---: | ---: | ---: | ---: |
| Sekvens, dagens tap | 29/32 | 28/32 | 15/32 | 8/32 |
| Sekvens, bare retning i delte lag | 29/32 | 28/32 | 16/32 | 1/32 |
| Samme med separat klipping | 28/32 | 28/32 | 16/32 | 1/32 |
| Kompakt, dagens tap | 23/32 | 29/32 | 24/32 | 32/32 |

Retningstap måles per entydig treff (7 553 totalt), samlet tap per
utstedelse. OPP minus NED er forskjellen i kumulativ sannsynlighet for
første treff ved +60 min. Et fall betyr forskyvning mot NED. Skillet er
gjennomsnittlig forskjell på de 3 768 faktiske OPP-radene minus den på de
3 739 NED-radene. Dette målet inneholder også tidseffekter. Et positivt
utslag i skillet beviser ikke bedre rangering.

Med dagens sekvensmodell gikk antall forslag med lavere retningstap fra
21 med rå klippet gradient til 28 med momentum og 29 etter AdamW-skalering.
For mindre OPP-overskudd var tallene 22, 28 og 28. For bedre skille ga
momentum før skalering 6 og ferdig forslag 15. Samlet tap gikk ned i 30
før skalering og 8 etter. For retningstap og OPP minus NED var snittendringene
−0,00006797 og −0,00155985. Med samme oppdaterte nevner utgjorde det
lagrede førstemomentet ca. 81 % og 68 % av disse nettoendringene.
Bidragene er beregnet med FP32-avrunding i endelig forslag.

Delte lag ga bedre skille i 30 av 32, i snitt +3,51 × 10⁻⁶. Utgangslaget
ga svakere skille i 19 av 32, i snitt −8,39 × 10⁻⁶. Summen −4,88 × 10⁻⁶
beholdt negativt fortegn når ett forslag om gangen ble utelatt. Bare
13 av 32 pekte samtidig mot lavere retningstap, mindre OPP-overskudd
og bedre skille. Gjennomsnittlig skille endret seg med −5,33 × 10⁻⁶
og −5,55 × 10⁻⁶ i de to alternativene. Ingen av dem tas i bruk.

**Sporbarhet.** Kilde `f2822a3de`, plan `8afcc5876424`, terminal
`a23dc11ebb98`, resultat `8260b06c826a`, SOURCE `ad30ad67309d`, FINAL
`3a2c7db2415a`. 120 og 10 medlemmer lest tilbake på samme disk.
Radrekkefølge `a4bbd3dea07b`, kontrollpunkt `0102b61a6f5d` før og etter,
inkludert AdamW og Torch RNG. Stegteller 79 i delte lag og 80 i
utgangslaget, i tråd med første steg. 256 fremoverpass og 1 280
gradientberegninger per modell. 679,48 s, 428 målinger, maks 62 °C
GPU, 66 °C minne, 183,32 W og 5 422 MiB. 86 fokuserte tester besto.
144 serier ble kontrollert på nytt fra batchresultatene med kontroll
av fortegn, summer og oppdeling i delte lag og utgangslag.

### Prosjektstatus for markedsretning

**To ulike mål.** Sekvensmodellen gir fortsatt ensidige prognoser
selv om samlet tap faller. Den måler hvilken side som treffes
først ved 0,5 M5-ATR fra ankeret ved +5 min. Se EXTEND 002 og den fryste
diagnosen nedenfor. De 20 480 besøkte radene er 7,23 % av TRAIN. På
gjenbrukt DEV 2025 og januar–juni 2026 ga kompakt 94 og 105 flere riktige
enn alltid OPP ved +10 min, men −31 og +77 ved +60 min. Sekvens ga
samme svar som alltid OPP på hele det sammenlignbare utvalget.

En eldre, separat studie målte retningstilstanden ved hver tidsrammes horisont
mot en referanse betinget på gjeldende tilstand. Fire påfølgende år
2022–2025, 23 372 utstedelser. AUC ble beregnet innen år og vektet
etter antall sammenlignbare par. AUC er et rangeringsmål.

| Tidsramme | Kjent side | Kalibrert AUC | Referanse | År med høyere AUC |
| --- | ---: | ---: | ---: | ---: |
| M5 | 21 565 | 0,7110 | 0,7042 | 3/4 |
| M15 | 20 501 | 0,6195 | 0,6119 | 4/4 |
| H1 | 19 481 | 0,5435 | 0,5390 | 4/4 |
| H4 | 18 202 | 0,5062 | 0,5113 | 0/4 |
| D1 | 8 578 | 0,5131 | 0,4998 | 2/4 |

M15 slo referansen på Brier i 3 av 4 år og 10 av 16 kvartaler.
For D1 var Brier dårligere enn for både referansen og fast sannsynlighet.
Kilde `latest_historical_all_tf_calibration`, resultat `20da22957121`.
Ingen uavhengig bekreftelse. Dette er en annen oppgave enn første treff
eller fortegnet på prisavkastningen fra nå.

**Praktisk avstand.** I den historiske simuleringen `M15_confident`
ga 7 264 åpnede handler i snitt +0,29 basispunkter ved midtkurs.
Spread kostet 1,62, slik at det gjensto −1,33 før øvrige kostnader.
Med `fee4_funding1x` ble snittet −5,39 basispunkter per åpnet handel.
Alle fire år var negative og ingen av 16 kvartaler var positive.
Historiske bid/ask, hypotetisk utførelse og finansiering. 990 tilfeller
manglet eksakt kurs for utførelse. Tallene er summer fra fire separate
år delt på antall åpnede handler. Kilde `latest_historical_m5_m15_economics`,
resultat `3118b119179b`. Dagens Transformer har ingen tilsvarende
økonomisk kvalifisering. Kontroll av de årlige skårene gjenskapte AUC,
Brier, logaritmisk tap, spread og netto fra lagrede aggregater uten refit.

### SIDE_PRIMARY 001 er fullført og forbrukt

Forrige kontroll brukte kun fryst TRAIN 2021–2024, begge modeller ved steg 80. Null oppdateringer.
Se `current_work.direction_low_adverse_work.paired_path_goal.evidence.side_primary`.
Følg den varige regelen fra 19.12 i GX1_RULES om kritisk etterprøving.

**Målt på 8 192 rader.** Radrekkefølge `a4bbd3dea07b`, kontrollpunkt
`0102b61a6f5d`. Alle 256 mikrobatcher per modell ga numerisk identiske
gradienter mot en uavhengig beregning. Delte lag fikk bare betinget
retning for 7 553 entydige treff. Utgangslaget fikk hele det observerte
fireveis tapet på 11 736 celler. Begge brukte nevner 256. De 581 radene
med observasjoner uten entydig side ga bare gradient til utgangslaget
ved separat kontroll. Dette omfatter 554 tvetydige treff. De 58 radene
uten observasjoner ga ingen gradient. Ingen rader ble lagt til skåringen.
Største avvik i norm mot de 32 lagrede batchene var 1,07 × 10⁻¹⁵ eller mindre.

512 fremoverpass og 1 422 gradientberegninger per modell, inkludert
referanser og delkontroller. Logittene var bitidentiske ved gjentakelse.
Alle lagrede skårer fra steg 80 ble gjenskapt. Modell, AdamW og Torch RNG
på CPU og GPU var uendret. Ved 60 min ga sekvens fortsatt 8 182 OPP og
0 NED. AUC var 0,489223 på 7 507 sammenlignbare rader. Ingen ny læring.

Alle åtte lokale familier og åtte MTF-familier ga utslag. På M5, M15, H1,
H4 og D1 hadde alle 255 numeriske felt målbar følsomhet i den uavhengige
retningsberegningen. Det siste feltet, `mtf_smc_swing_state` på indeks 86,
velger en rad i en egen tabell per tidsramme. Alle fem tabellene har andre
sjekksummer ved steg 80 enn ved start. Dette beviser ikke prognosenytte.

Kilde `00fe2fda8`, plan `b09e688804b6`, terminal `f72780c0c34f`, resultat
`bf1a8fcd7a19`, SOURCE `1b19ab1a47ed`, FINAL `c1b629339110`. Lest tilbake
116 og 10 medlemmer på samme disk. 504,58 s, 316 vaktsmålinger, maks
57 °C GPU, 62 °C minne, 162 W og 3 748 MiB. Før start ble tre kjente
Windows-oppgaver i kø identifisert og verifisert uten aktive instanser.

**Separat etterkontroll av klipping.** `clip_comparison()` i
`gx1/audit/native_m5_passage_side_primary_v1.py` bruker lagrede normer.
Med samme felles grense 1,0 ville utgangslaget alene utløst klipping i
29 av 32 sekvensbatcher og 1 av 32 kompakte. Median gjenværende størrelse
på sekvensens delte retningsgradient var 60,4 %. I den opprinnelige
treningen var 46 av 48 sekvenssteg 33–80 over grensen før klipping.

`side_primary_clip` lar den delte gradienten stå og begrenser utgangslaget
til gjenværende L2-radius. Den stopper hvis delt norm alene bruker hele
rammen. Begge modeller beholdt delt norm i 32 av 32 beregnede tilfeller
innen samme totalgrense. Dette er en rekonstruksjon fra summerte
gradientkomponenter og separat syntetisk vektortest. ADAMW 001 ovenfor målte deretter
klippingen direkte på kopier av gradientene. Ingen endring i treneren.
Normberegningen ligger i policy under `clip_reconstruction`.

### Overtakelse på gx1-3090

Bruk WSL som `andre2`. Start i repoet ovenfor med `git branch --show-current`
og `git log -5 --oneline`. Les `AGENTS.md` og hele `GX1_RULES.md`. Kjør
`bash scripts/gx1_handover.sh --check` og kontroller både returkode,
`source_identity_gate`, `current_processes` og `active_passage`. Kode 0
betyr at avlesningen lyktes. Sjekk alltid faktisk tilstand før du skriver.
`--verbose` inkluderer dette dokumentet.

DIAGNOSIS 001, GRADIENT 001, SIDE_PRIMARY 001, ADAMW 001, READOUT 001,
EARLY 001, MWARM 001, MCOLD 001, MFIT 001, HIT_TIME 001, CROSS 001,
RANK 001, CONDITIONAL_INITIAL 001, CONDITIONAL_BATCHES 001, INTERLEAVE 001,
M5_DISTANCE 001, COMPACT_BLOCKS 001, COMPACT_BLOCKS 002, COMPACT_M5 001,
COMPACT_D1 001, COMPACT_TIMING 001, CLOSED_SIGNS 001,
SCHEDULE_COVERAGE 001, MONTHLY_SIDE 001, SIGN_OFFSETS 001, PURGED_SIDE 001,
PAST_RANK 001, HIDDEN_CENTER 001, CLOSE_AGREEMENT 001, LEAD_COVERAGE 001,
OPPOSITE 001, ORDERED_CHECK 001, SOLO_RANK 001, PATH_CONTEXT 001,
PATH_HISTORY 001, SWING 001 og SWING 002 er forbrukt.
Mac-oppfølging og planlagt ChatGPT-oppgave ble stående i ro ved
forrige overlevering. Ingen automatisk gjenopptakelse eller relansering.

**Arbeidsgrense.** Vedtaket 20.12 erstatter den tidligere avgrensningen
til én liten trening. Bare en ny kvalifisert engangsplan åpner neste
kjøring. Se gjeldende status øverst og `paired_path_goal.automatic_offline`.

**Fildekning ved `84f87130e`.** `E/GX1_SOURCE_REVIEW_84f87130ee9f.json`,
SHA-256 `bf7d27679d00e1a5b18ab2a5c90c2a20a767e1c5b98c05357d5ee17764b67900`.
Inventaret dekker 2 088 versjonerte filer, derav 1 717 Python- og 311 JSON-filer.
Uendrede statiske funn er gjenbrukt. Fire eldre filer med flere definisjoner
av samme navn er registrert i inventaret. Kontroller endringer siden da med
`git diff --name-only 84f87130ee9f HEAD`. Aktiv dataflyt, mål, maskering,
oppdatering, gjenopptak, prognose, rapport og vakter er faglig gjennomgått.
Faglig kontroll utenfor disse løpene og enkelte eldre testvarsler gjenstår.
Bruk `source_triage` for tidligere klassifisering. Maskinell dekning alene
beviser verken dynamisk bruk eller feilfrihet.

**GRADIENT 001.** Undersøkelsen brukte samme 8 192 tidligere
utvalgte TRAIN-rader ved fryste steg 32 og 80, uten noen oppdateringer.
Prognoser ble sammenlignet ved begge steg. Bare steg 80 ble brukt til
gradienter. Kilde `6e210f7b1`, plan `e29ad9a89887`, terminal `3acffc6f6642`,
resultat `0495185cba25`, SOURCE `57a8b8629ded`, FINAL `0e26095750ff`.
Fullført og forbrukt. 115 og 10 medlemmer kontrollert ved ny lesing på
samme fysiske disk. 512 fremoverpass og 768 gradientberegninger per modell.
Begge kontrollpunkter, AdamW og RNG uendret. 576,44 s, 365 målinger,
maks 58 °C GPU-kjerne, 66 °C minne, 158,84 W og 7 134 MiB. Ingen aktiv jobb.

| Sekvens | Steg 32 | Steg 80 |
| --- | ---: | ---: |
| Gyldige OPP / NED 10 min | 3 247 / 4 935 | 8 182 / 0 |
| Gyldige OPP / NED 60 min | 6 216 / 1 966 | 8 182 / 0 |
| Gjennomsnittlig første logitgap | −0,001076 | +0,085342 |
| Samlet tap per utstedelse | 1,756504 | 1,707645 |
| Retningstap per entydig treff | 0,693252 | 0,693747 |
| AUC 60 min, 7 507 felles rader | 0,493915 | 0,489223 |

**Målt konflikt ved steg 80.** 3 629 åpne celler uten treff, 3 787 OPP,
3 766 NED og 554 tvetydige. Gradientsummer delt på 256 for hver av
32 batcher med mikrobatcher på 32. På gjennomsnittsgradienten i delte
sekvenslag var normen 0,051310 for tid, 0,012416 for tvetydighet og
0,004728 for retning. Cosinus mellom tid og retning var −0,2241, negativ
i 19 av 32 batcher. Mellom totaltap og retning var den −0,1807, negativ
i 14 av 32. For utgangslaget var sistnevnte +0,6421, negativ i 0 av 32.
Kompakt ga +0,0254 i delte lag og +0,1434 i utgangslaget. Forskjellen
avgrenser problemet. Én måling før klipping gir ikke AdamWs faktiske
oppdatering eller sikker årsak til utviklingen mellom kontrollpunktene.

Den påfølgende uavhengige kontrollen står øverst i dette dokumentet.
Ingen aktiv trener bruker kandidaten. Færre ensidige prognoser alene
dokumenterer ingen forbedring av retningskvaliteten.

**Fryst diagnose 001 fullført og forbrukt.** Kilde `decf5ae64`, plan
`61e91e11430a`, terminal `2d40ea93a5ff`, resultat `a5948bb39168`,
SOURCE `47fcfa3a5761` og FINAL `c5d76799a1bb`. 115 og 10 medlemmer lest
tilbake på samme fysiske disk. Begge modeller gjenskapte besøksrekkefølge og
tap etter steg 80. Identisk kontrollpunkt inkludert AdamW og RNG. 1 557
fremoverpass per modell, 932,53 s, 589 målinger. Maks GPU 63 °C, minne
74 °C, 197,62 W, 1 614 MiB. Ingen oppdateringer, DEV-skåring eller TEST.

**Retning er ikke godkjent.** På alle 283 363 TRAIN-rader var det første
logitgapet OPP minus NED positivt også uten lært konstantledd. På de 262 883
ubenyttede radene var startgapet −0,000192, lært konstantledd +0,000720 og
gjennomsnittlig samlet gap +0,085455. Det skjulte bidraget fra modellen
dominerte. Laveste første gap var +0,044629. Det sene bidraget kan ha
begge fortegn. Alle 262 521 rader med gyldig prognose ga kumulativt OPP
ved hver av 10, 15, 30, 60, 240 og 1 440 min. Ved 60 min var 239 936
fasiter sammenlignbare. Sekvens traff 49,966 %, lik alltid OPP, mot
49,502 % for siste bevegelse og 50,314 % for kompakt. Sekvensens årlige
AUC var 0,4990–0,5020 på samme utvalg. Ingen begrunnelse for et terskelskift.

Tap per utstedelse på de samme 262 883 TRAIN-radene. Alle summer før avrunding.
Betegnelsen ubesøkt gjelder bare vektoppdateringer. Vinduer kan overlappe.

| Modell | Tid | Begge sider i samme bar | Retning | Sum |
| --- | ---: | ---: | ---: | ---: |
| Start | 0,895148 | 0,251296 | 0,637302 | 1,783745 |
| Kompakt | 0,875113 | 0,250304 | 0,637299 | 1,762716 |
| Sekvens | 0,845885 | 0,242946 | 0,637999 | 1,726830 |

Sekvensens gevinst fordelte seg på tid 86,56 %, tvetydighet 14,67 % og
retning −1,23 %. Blant 241 703 entydige treff økte tap per retning fra
0,693147 til 0,693906. Tilsvarende for de besøkte radene var 0,693148
til 0,693617 på 18 880 treff. Ingen av armene er kvalifisert for skalering.

**Alternative ATR-enheter.** Ubesøkte rader, 60 min fra utstedelse og
+5 som anker. Årlige AUC-intervaller for sekvens. Treff inkluderer samme
bar, retning krever kjent side og kjent siste bevegelse. 251 234 komplette
prisbaner per skala. Fryst M5-rangering, ingen ny kalibrering. Klokke og antall
åpne steg kan også forklare deler av treffrangeringen.

| ATR | Treff | Felles retning | AUC treff | AUC retning | ρ maksutslag |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 M15 | 172 358 | 171 008 | 0,745–0,783 | 0,493–0,505 | 0,463–0,530 |
| 1 H1 | 57 066 | 56 646 | 0,693–0,732 | 0,498–0,520 | 0,371–0,464 |

På hele TRAIN ga 0,5 M5, 1 M5, 1 M15 og 1 H1 henholdsvis 19 622,
2 215, 652 og 802 treff på begge sider i samme bar. Ufullstendige forløp
uten kjent utfall økte fra 3 091 via 7 601 og 26 281 til 47 247.
Forskjellen fra kontrollen kombinerer multiplikator og tidsramme.

**Følsomhet på 8 192 rader fordelt på 32 batcher.** Alle 14 bytter
påvirket begge modeller på alle radene. Endring i logaritmisk tap per
million utstedelser, positivt når opprinnelig input ga lavere tap.
De to siste kolonnene er kun retningsdelen. Ingen uavhengig eller kausal
merverdi er påvist. D1-kontekst alene bytter fire felt, mens dagsserien
delvis bærer samme informasjon. Bruk D1-raden for det samlede byttet.

| Bytte | Kompakt | Sekvens | K retning | S retning |
| --- | ---: | ---: | ---: | ---: |
| Struktur | 604 | 593 | 4,9 | −4,0 |
| Likviditet | 2 950 | 1 007 | 18,0 | −16,5 |
| Trend og EMA | 225 | −163 | 14,3 | 9,9 |
| Volatilitet og kompresjon | 5 829 | 20 165 | −21,3 | −114,3 |
| Momentum | 3 703 | 17 397 | −24,8 | −90,6 |
| Sesjon og regime | 1 007 | 6 013 | 5,1 | −46,4 |
| Geometri | 841 | 194 | −21,4 | −11,2 |
| Lysestaker | 813 | 59 | −4,2 | −10,0 |
| M5 | 8 856 | 57 949 | −29,1 | −107,8 |
| M15 | 4 657 | 1 471 | −11,7 | −19,8 |
| H1 | 1 124 | 324 | −19,0 | −7,5 |
| H4 | 1 106 | −402 | 12,4 | −11,6 |
| D1 | 360 | −294 | 16,6 | −9,6 |
| D1-kontekst alene | 16 | −352 | −1,6 | −5,8 |

**Kildekontroll.** På `decf5ae64` ble 1 716 Python-filer og 311 JSON-filer
også kontrollert for navnebruk, lukkede variabler og referanser til andre
filer. `E/GX1_DEEP_SOURCE_AUDIT_decf5ae64e04.json`, SHA-256
`aef78c648c881bee0087358f7d98086661f02475c46617d878534e7bb1e9f35a`.
19 mulige udefinerte navn skyldtes utsatte typer, faste løkkeforløp og
synkrone hooks. To parservarsler om tildeling til match ble avkreftet ved
Python-kompilering. 223 B023 og 180 F811 er statiske kandidater som må
klassifiseres, ikke konstaterte feil. 38 JSON-filer med mulige referanser
utenfor dagens tre, inkludert historiske bindinger og kommandostrenger.
De to eldre DIRECTION_PATH-rapportene i policy finnes med riktig hash
i Git ved `b6f62788655408525c403bfc20bf30161e05226d`. Ingen omskriving.

Videre klassifisering i `E/GX1_SOURCE_TRIAGE_6e210f7b1cf2.json`,
SHA-256 `a476c67ecad59e84b056329c7f88246e3152c60cc8417189cb45d9e785dd6d72`.
44 forskjellige filreferanser ble funnet i historikken. 14 øvrige strenger
var kommandoer eller ikke entydige repo-stier. Ved F811 gjaldt 168 varsler
testparametre, 10 andre testbindinger og to med initialisering før with-blokk.
150 B023-varsler hadde direkte kall før neste iterasjon. Resten ble sortert
som indirekte bruk eller manuell kontroll. Faglig sjekk av de indirekte
tilfellene under gx1 fant synkrone kall og hooks uten påvist lekkasje til
neste iterasjon. Noen tilfeller i eldre tester gjenstår. Ingen generell
garanti for alle unntaksveier eller alle historiske tester.

Etter sluttarkivet ble kontroll av to ulike vaktlogger, forhåndskvittering
og terminalstatus skjerpet for begge førstepassasjerutene. Begge eldre
Windows-inngangene for kampanjekontroll binder nå den ressursbegrensede
kontrollruten. Det er kun kildeendringer. Ingen installasjon eller aktivert
Windows-oppgave. 74 fokuserte tester bestod. Alle ni PowerShell-filer bestod
syntakskontroll med Windows PowerShell. Dokumentindeksen og testene for tidsgrenser og
profilsignatur ble rettet. Ingen endring av modellfunksjon eller datagrunnlag.

**EXTEND 002 fullført og forbrukt.** Kilde `0b96ddb2e`, oppstart 105,
terminal `baab01edbaf2`, resultat `f7eb4fee1377`, SOURCE `7153d6c80c45`,
FINAL `81c63d47d793`. Sluttarkivet er kontrollert ved ny lesing.
Ingen aktiv jobb, trening er stengt. Fase 6 er utsatt.

Begge modeller fortsatte fra steg 32 med AdamW og samme tilfeldighetstilstand.
12 nye batcher à 256 rader fordelt over hvert av årene 2021–2024 ga
12 288 nye rader og 17 839 risikoceller. Alle åtte lokale og åtte MTF-familier
endret vekter på hvert nytt steg. Totalt 80 steg per modell på 20 480 ulike
rader, ingen hel epoke. Kontrollpunkt `0102b61a6f5d` etter steg 80 ble lest
tilbake før DEV-fasit og var uendret etter evaluering. Ingen refit eller utvalg.

**Logaritmisk tap per utstedelse.** Lavere er bedre. Referansen bruker den
faste fordelingen fra TRAIN. DEV er tidligere brukt til utvikling.

| Periode | Rader | Referanse | Kompakt | Sekvens |
| --- | ---: | ---: | ---: | ---: |
| TRAIN, besøkte rader | 20 480 | 1,792963 | 1,762409 | 1,732297 |
| DEV 2025 | 70 657 | 1,753175 | 1,739373 | 1,716070 |
| DEV jan.–jun. 2026 | 34 658 | 1,758097 | 1,744577 | 1,734759 |

**Retning.** Sekvens valgte OPP i alle 14 sammenligninger på samtlige
rader med kjent første side og tilgjengelig, ikke-null siste M5-endring.
Kompakt slo begge referanser ved 10–30 minutter i begge perioder, men
fordelen var liten og forsvant mot alltid OPP ved 45 og 60 minutter i 2025.
Overlappende horisonter er ikke uavhengige forsøk. Ingen dokumentert
økonomisk fordel. Samme-bar-treff teller for tid, men har ukjent retning.

**Tid og størrelse.** Treff ved 0,5 M5-ATR fra anker ved +5 min.
Tid er målt som Brier-skår for treff innen fristen, med ukjente utfall
utelatt. Lavere er bedre. ρ er Spearmans korrelasjon mellom varslet
treffsannsynlighet og største absolutte prisutslag i ATR etter ankeret
på sammenhengende forløp. Den måler rangering, ikke feil i en prisprognose.
K og S står for kompakt og sekvens. Tider regnes fra utstedelse.

| DEV | Min | Felles | OPP / S % | Siste % | K % | Brier referanse | Brier K | Brier S | ρ K | ρ S |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025 | 10 | 46560 | 50,075 | 49,362 | 50,277 | 0,1998997 | 0,1954239 | 0,1905289 | 0,239 | 0,267 |
| 2025 | 15 | 58814 | 50,117 | 49,259 | 50,247 | 0,0801852 | 0,0790621 | 0,0787786 | 0,240 | 0,274 |
| 2025 | 20 | 62377 | 50,132 | 49,233 | 50,243 | 0,0332343 | 0,0330131 | 0,0329830 | 0,234 | 0,274 |
| 2025 | 25 | 63687 | 50,142 | 49,257 | 50,172 | 0,0145834 | 0,0145371 | 0,0145201 | 0,232 | 0,276 |
| 2025 | 30 | 64168 | 50,142 | 49,288 | 50,151 | 0,0074803 | 0,0074678 | 0,0074567 | 0,230 | 0,278 |
| 2025 | 45 | 64569 | 50,174 | 49,284 | 50,132 | 0,0014286 | 0,0014283 | 0,0014568 | 0,230 | 0,279 |
| 2025 | 60 | 64622 | 50,169 | 49,287 | 50,121 | 0,0004856 | 0,0004855 | 0,0005163 | 0,231 | 0,278 |
| 2026 | 10 | 22622 | 49,580 | 48,957 | 50,044 | 0,2040087 | 0,2003138 | 0,1980398 | 0,209 | 0,243 |
| 2026 | 15 | 28918 | 49,609 | 49,059 | 49,976 | 0,0820453 | 0,0812534 | 0,0822069 | 0,208 | 0,243 |
| 2026 | 20 | 30744 | 49,600 | 49,122 | 49,997 | 0,0332325 | 0,0330820 | 0,0334090 | 0,197 | 0,240 |
| 2026 | 25 | 31379 | 49,661 | 49,157 | 49,922 | 0,0149495 | 0,0149152 | 0,0149498 | 0,188 | 0,238 |
| 2026 | 30 | 31635 | 49,660 | 49,196 | 49,894 | 0,0072746 | 0,0072680 | 0,0072651 | 0,182 | 0,237 |
| 2026 | 45 | 31825 | 49,678 | 49,150 | 49,914 | 0,0011881 | 0,0011942 | 0,0012089 | 0,171 | 0,233 |
| 2026 | 60 | 31842 | 49,683 | 49,149 | 49,925 | 0,0004594 | 0,0004656 | 0,0004817 | 0,167 | 0,232 |

**Drift.** 657,04 s, 418 vaktsmålinger, maksimalt 62 °C GPU-kjerne,
72 °C grafikkminne, 196,4 W og 4 614 MiB. EXTEND 001 stoppet før plan
og CLAIM etter oppstart 104 ved feil oppslag av opprinnelige vekter.
Rettet i 002 med egen regresjonstest. 22 fokuserte tester bestod.

Første ressursmåling i Windows tok 6,116–6,163 s på fem oppstarter.
`scripts/gx1_passage_telemetry_ready.py` leste minnetelleren separat
på 6,442 s. Første ressursmåling i broen falt til 0,171 s. De signerte
kontrollene tok 1,019 og 0,566 s uten endret 2 s-grense. Verifisert på
én fysisk oppstart med dette tiltaket. Behold separat sjekk før preflight.

**Begrenset trening fullført og lukket.** Kilde `35fd6b3c0`.
Den forrige engangsplanen er forbrukt. Fase 6 er utsatt.
Alle tre sluttarkiver er lest tilbake. En ny kjøring krever ny admisjon.

| Kjøring 19.12 | Oppstart | Steg per modell | Terminal | Resultat | FINAL |
| --- | ---: | --- | --- | --- | --- |
| WARM 004 | 101 | 1–4 | `722aca23e3b5` | `d09b7acd735e` | `56e4f5b1f237` |
| COLD 001 | 102 | 3–4 | `6396f418374c` | `7a20fda59147` | `b1097204a5dc` |
| FIT 001 | 103 | 1–32 | `341f515b5e4e` | `102db00b45b2` | `e052134239a4` |

Steg 1 endret utgangslaget. Steg 2 endret delte lag, specialist_out og
alle åtte MTF-familier. Fra steg 3 endret også alle åtte lokale familier
seg. Etter fysisk omstart ga kontrollpunktet fra steg 2 nøyaktig samme
steg 3–4, sluttilstand `892b7fe6e5a5` og prognoser som uavbrutt kjøring.

FIT startet fra opprinnelig INITIAL for begge modellene. De første fire
stegene var identiske med WARM. Kontrollpunktet etter 32 steg ble lest
tilbake og matchet sluttilstanden `2bf3805be80e`. Gjenopptakelse med nye
oppdateringer er bare prøvd fra steg 2. 8 192 kronologiske rader fra 2021,
256 per oppdatering, mikrobatcher på 32 og 0,5 M5-ATR som kontroll.
Normalisering og startfordeling bruker hele TRAIN 2021–2024.

| Modell | Logaritmisk tap før | Etter | Reduksjon |
| --- | ---: | ---: | ---: |
| Kompakt | 1,788648 | 1,780120 | 0,48 % |
| Sekvens | 1,788648 | 1,773225 | 0,86 % |

Skårene er på de samme radene som ble brukt til oppdateringene.
Ingen hel epoke, senere evaluering, modellvalg eller økonomisk konklusjon.
FIT tok 354,12 sekunder. 231 målinger, maksimalt 56 °C GPU-kjerne,
62 °C grafikkminne, 169,43 W og 3 708 MiB. Første sensorkall etter
hver omstart fikk tidsavbrudd før CLAIM. Ny uendret kontroll bestod.
Se den senere målingen etter EXTEND 002 ovenfor.

**Avvik under kvalifisering.** WARM 001 og 002 stanset uten CLAIM
ved vertskontroll av en Windows-oppgave i kø og en gjenbrukt prosess-ID.
WARM 003 ble forbrukt med stopp `051813847983` fordi kontrollen krevde
lokal endring ett steg for tidlig bak to nullstilte lag. WARM 004
rettet kontrollen. Samme modell og læringsregel, ingen avbrutte vekter.

**Full fremoverberegning mot kompakt INITIAL.** Kilde `cf90056f3`,
`M5_FIRST_PASSAGE_SEQUENCE_FORWARD_20261219_001`, terminal `c3d045ba4389`,
resultat `be258a765175`, SOURCE `ea36bb125157`, FINAL `703473b189a9`.
Avsluttet og forbrukt på 586,64 sekunder. Begge arkiver lest tilbake.
Alle 283 363 TRAIN-rader og 1 109 batcher på tvers av fire år ga samme
startlogitter, logaritmiske tap, risikostøtte og kumulative skårer som
den kompakte modellen. Alle restbatcher inkludert. Uendret modell og
tilfeldighetstilstand. Null oppdateringer, ingen DEV eller TEST.
Likheten følger av nullstilt utgangslag med samme startfordeling og
sier ingenting om modellens læring. Den tidligere prøven på 12 rader
gjelder fortsatt for gradienter og følsomhet.

| År | Rader | Batcher | Siste batch | Logaritmisk tap per rad |
| --- | ---: | ---: | ---: | ---: |
| 2021 | 70 855 | 277 | 199 | 1,832346 |
| 2022 | 70 881 | 277 | 225 | 1,761131 |
| 2023 | 70 684 | 277 | 28 | 1,790007 |
| 2024 | 70 943 | 278 | 31 | 1,754221 |

Første sensorforespørsel fikk tidsavbrudd før CLAIM. Ny uendret kontroll
bestod. Under kjøringen registrerte vakten 377 målinger, høyeste GPU-kjerne
62 °C, grafikkminne 74 °C og effekt 197,23 W. Arkivering via GPU-modulen
ble stoppet av kommandokontrollen. Samme sluttkontroll og arkivering ble
utført under CPU-audit og er nå skilt fra GPU-kommandoen. Ingen relansering.

**Vertskontroll etter utlogging.** Windows-økt 1 ble logget ut med
operatørens samtykke. Etter forbigående aktivitet fra Windows Update og
WSL bestod hele kontrollen kl. 13.53.59 UTC på oppstart 98. Null sperrer,
ingen aktiv installasjon eller annen GX1-jobb. Tjenesten Codex 26.1215.5372.0
ble verifisert i sesjon 0. Ingen varig endring i Windows eller vaktene.
Kontrollen er et øyeblikksbilde og gir ingen treningsadmisjon.

Bruk `native_m5_first_passage_codex_identity_261215_v1.require_requalification`
med `current_work.direction_low_adverse_work.first_passage_host_check.identity_receipt`.
Kvittering `642121551637`, kontroll `14070f64802d`, måling `0402af12dfbe`.
Innhent en fersk helvertkontroll ved fysisk admisjon.

**Første side og økonomi for eldre fryst modell.**
`M5_FIRST_PASSAGE_FROZEN_SIDES_20261219_001` fullført og forbrukt på
118,15 sekunder. Kilde `c95c25b11`, terminal `2129d3ff8684`, resultat
`455c98da20df`, FINAL `636428d3f6bf`. Ingen oppdateringer.
Separat diagnose med én H1-ATR på gjenbrukt DEV. A er fortegnet til
forskjellen mellom prognosene for utslag opp og ned. Ved +60 minutter
var både første side og siste M5-retning kjent og entydig på rundt en
femtedel av radene. Første side blir kjent i ettertid og kan ikke brukes
som inngangsfilter.

| DEV | Felles ved +60 min | A | Alltid opp | Siste retning | Alltid ned |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2025 | 15 035 av 70 657 | 7 875 | 7 210 | 7 625 | 7 825 |
| Januar–juni 2026 | 6 881 av 34 658 | 3 858 | 2 992 | 3 523 | 3 889 |

A slo begge faste referanser på 39 og 287 av 287 horisonter. Med
alltid ned som ekstra kontroll i etterkant slo A alle tre på 39 og 1.
Horisontene overlapper. De opprinnelige referansene står fast.

Vi erstattet én av åtte familier eller én av fem tidsrammer om gangen
med lagrede treningsgjennomsnitt. Med volatilitet intakt fikk A 35 og 23
flere treff ved +60 minutter, 190 og 153 ved +4 timer, 154 og 870 ved
+12 timer og 123 og 775 ved +24 timer. Fortegnet for EMA skiftet mellom
periodene på alle seks måletidspunktene. Ingen enkeltindikator er dermed
kvalifisert for fjerning eller påvist lønnsom.

De opprinnelige posisjonene er avstemt mot den gamle simuleringen med
bid/ask, finansiering og åpne posisjoner. Tre signaler, fire kostnadsfall
og to perioder ga 24 negative nettoutfall og 48 negative retningsbidrag.
Tabellen viser summerte basispunkter for `fee4_funding1x`. Ingen simulering
av en ny H1-strategi eller av en trent Transformer.

| DEV | A | Sluttretning | Enighet |
| --- | ---: | ---: | ---: |
| 2025 | −16 084,8 | −8 816,0 | −27 467,9 |
| Januar–juni 2026 | −9 635,0 | −7 541,0 | −16 743,6 |

**Transformer, kontroll av start og separat gjenoppretting.** Kilde
`64ef9f385`. Begge planene er avsluttet og forbrukt. SOURCE og FINAL er
verifisert lokalt på samme disk. Ingen aktiv plan eller vektoppdatering.

| Kontroll | Sekunder | Terminal | Resultat | FINAL |
| --- | ---: | --- | --- | --- |
| SEQUENCE | 96,57 | `3bfaf3f3a658` | `34316e71e514` | `fe65f4b57a6f` |
| SEQUENCE_RESTORE | 78,43 | `38200bb3f7b8` | `c690c86335fc` | `6ac4e2cefea4` |

På 283 363 TRAIN-rader ble rekkefølge, maskene for risiko, kumulativ
observasjon, side og felles referanser avstemt mot 0,5 M5-ATR. Egne
normaliseringsdata for sekvensmodellen er bundet til disse radene
(`ff96eb6387b6`). De to prosessene ga identiske prognoser, modelltilstand,
RNG og gradienter for start, midt og slutt i hvert av fire år, 12 rader i alt.
På hvert års tre prøver ga alle åtte familier utslag i den interne
M5-representasjonen på alle fem TF. 255 av 256 felt per TF hadde
differensierbar kontakt. Binære masker og kategorier krever separat
tolkning. Ingen måling av lært nytte. Hele TRAIN ble senere kontrollert uten gradienter.
Ingen av kontrollene kvalifiserer et trent checkpoint.

**Skalakontroll på TRAIN.** `M5_FIRST_PASSAGE_SCALE_20261219_001` er fullført
og forbrukt på 83,59 sekunder. Kilde `a141bc811`, terminal `bd83051c8116`,
resultat `489074aac619`, FINAL `73d42e445935`. Ingen vektoppdateringer.
Den opprinnelige fasiten ble gjenskapt radvis for alle 283 363 utstedelser
i 2021–2024, inkludert grensene for motbevegelse. Ny, separat måling brukte
én Wilder ATR14 fra siste tilgjengelige bar på hver tidsramme, med samme
M5-anker ved +5 og uendret ukekalender. Kontrollen lagret sjekksummer for
ordnede radmasker og fordelte nye treff på seks tidsintervaller.

| Skala | Entydige treff | Etter 60 min | Etter 12 timer | Ukjent ved 24 timer | Steg med risiko av 287 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0,5 M5 | 260 583 | 70 | 0 | 3 091 | 29 |
| 1 M5 | 272 866 | 10 374 | 0 | 7 601 | 82 |
| 1 M15 | 251 208 | 65 800 | 1 | 26 281 | 162 |
| 1 H1 | 224 890 | 163 461 | 1 241 | 47 247 | 257 |
| 1 H4 | 173 869 | 162 331 | 17 406 | 90 183 | 274 |
| 1 D1 | 33 705 | 33 299 | 11 425 | 204 290 | 274 |

Et senere kjent treff kan gi informasjon om tid. Økt sensurering begrenser
tolkningen. Ingen av skalaene hadde et direkte risikosteg ved +24 timer.
H1 er aktuell for timer, H4 for lengre forløp. Behold kort kontroll og
egne fem-TF-tilstands- og vendingsmål. Denne målingen rangerer ingen modell.

**Kontroll av eldre fryst modell.** Begge DEV-periodenes gruppetester
i PATH_FORECAST_AUDIT er avstemt mot lagret resultat. Volatilitet hadde
størst positiv effekt på MFE-feil i begge perioder. EMA/trend og chart ga
negativ differanse i begge. Ingen felt fjernes. For A, sluttretning og
enighet var alle 24 nettoresultater negative mot FLAT. Disse gjelder den
tidligere modellen. Ingen ny egenkapitalkurve, læring eller handelsadgang.

**Faste referanser for kompakt og sekvens.** `matched_passage_evidence` i
`native_m5_first_passage_initial_v1` krever autentiserte opplysninger fra
begge modeller. Lik feil referanse i begge rapporter passerte tidligere.
`matched_train_basis` kontrollerer nå også den kompakte startkvitteringen
(SHARED RESULT `f40b906a8604`), kalender, seed, evalueringsgrunnlag
(`a93dd58c3382`) og faste referanser (`beaf4d809e0a`) mot de fire avsluttede
planene. Årsakser, fasit og risikostøtte i TRAIN er uendret. Ingen nye
modellkjøringer, rådata eller vekter ble brukt i denne kontrollen.

| Periode | Utstedelser | Åpne risikoceller | Steg med støtte av 287 | Siste steg med støtte | Steg med alle fire utfall |
| --- | ---: | ---: | ---: | ---: | ---: |
| TRAIN 2021–2024 | 283 363 | 408 248 | 29 | +150 min | 9 |
| Gjenbrukt DEV 2025 | 70 657 | 99 723 | 19 | +100 min | 7 |
| Gjenbrukt DEV januar–juni 2026 | 34 658 | 49 311 | 17 | +90 min | 7 |

Den faste TRAIN-fordelingen ga logaritmisk tap per utstedelse på 1,753175
og 1,758097 i de to DEV-periodene. Disse skårene kommer fra opprinnelig
RESTORE med identiske startlogitter. Et tidligere treff forblir kjent ved
senere horisonter uten å gi ny risikostøtte. For retning sammenlignes
alltid OPP og siste endring mellom to tilstøtende M5-sluttkurser bare når
første side er kjent og endringen er kjent og ulik null.

Fordelingen av OPP minus NED er undersøkt i den avsluttede diagnosen
ovenfor. Den skal ikke kjøres om igjen.

## Startmodell 18. desember 2026 UTC

**Startmodell og gjenoppretting verifisert. Ingen trening.** Alle fire
engangsplanene er forbrukt. Ingen aktiv eller klargjort plan. Siste plan
`M5_FIRST_PASSAGE_SHARED_RESTORE_20261218_001`, kilde `d6e34257b4c9`,
TERMINAL `73784b1c73f9`, RESULT `e742a0997b2f`, FINAL `9674afbee993`,
106,72 s. SOURCE og FINAL er verifisert på samme disk. Se `paired_path_goal`
og `latest_first_passage_shared_restore` under `current_work.direction_low_adverse_work`.
Ingen relansering, trening, modellutvelgelse eller tilgang til TEST.

[Mål, kontroll av ti prioriteringer og tall](docs/PATH_SESSION_EVENTS.md) ·
[Forrige kontroll av 288 horisonter og 24 kostnadsfall](docs/PATH_SESSION_EVENT_COUNTS.md) ·
[Betinget analyse](docs/PATH_CONDITIONAL_AUDIT.md) ·
[Prisbaner, indikatorer og feltkart](docs/PATH_FORECAST_AUDIT.md).

## Første treff fra eksakt M5-sluttkurs ved +5 minutter

- 283 363 TRAIN-rader i 2021–2024. Alle 2 947 kompakte felt var bitidentiske
  ved rekonstruksjon. Faktiske sekvenser fra alle fem TF ble hentet på samme
  rader. Dette bekrefter felles inndata. Sekvensmodellen er ikke trent her.
- Terskelen er fortsatt 0,5 ATR fra den nye referanseprisen. ATR er kjent
  ved utstedelse. Referanseprisen brukes bare i fasiten. Behold alle rader,
  dobbeltreff, sensurering, motbevegelsens grenser og ukekalenderen.
- 29 av 287 tidssteg har åpne observasjoner under risiko. Ni har alle fire
  utfall. Bruk `native_m5_first_passage_shared_time_v1` for videre kvalifisering.
  Alle 1 032 parametere i utgangslaget fikk gradient hvert år. Null gradient
  i det felles skjulte laget ved start er forventet. Alle 1 109 batcher,
  modelltilstand og RNG ble gjenskapt i en separat prosess. De 258 siste
  stegene er ekstrapolering. Ingen oppdateringer eller påvist læring.
- Tidligere A slo både alltid opp og siste retning på 0 av 287 horisonter
  i 2025 og 268 av 287 i januar–juni 2026. Samlet treff var 49,83 % og
  50,01 % på overlappende prognoseceller. Ingen stabil merverdi er påvist.

## Tidligere kontroll med opprinnelig referansepris

105 315 gjenbrukte DEV-utstedelser i 2025 og januar–juni 2026. Ingen uavhengig
bekreftelse. Alle sju prisstørrelser og de ukjente cellene ble reprodusert på
alle 288 horisonter. Frosne signaler og sammenligninger mot lokal videreføring
stemte med forrige kjøring.

- **Markedstid.** I 404 arkiverte svar var 1 146 av 1 146 daglige pauser tomme
  før lokal behandling. Dagens ukekalender gir null rader med både full bane og
  slutt ved 24 timer. Daglig NY-pause kl. 17–18 ville gitt 54 218 og 26 697.
  Dette er følsomhet. Ikke endre aktiv maske ut fra hull eller dagens åpningstider.
- **Størrelse og retning.** 96,14 % og 90,74 % av tidligere forbedring i
  normalisert MFE-feil skyldtes bredde. På alle observerbare baner slo
  bredden ATR på 251 og 0 av 288 horisonter. Asymmetri er ikke første side.
  I etterutvalget med første treff senere enn +5 slo A aldri LONG
  på de 287 mulige horisontene i noen av periodene. Behold treff i samme bar,
  manglende utfall og motbevegelsens to grenser separat.
- **Vending.** På nøyaktig de samme vendingsradene ga lukking mer enn
  videreføring i 4 av 24 kombinasjoner. Å åpne motsatt vei tapte mot lukking i
  24 av 24 og mot videreføring i 24 av 24. De tidligere 20 av 24 gjaldt andre
  rader med faktisk overgang til FLAT. Ingen selvstendig Exit-regel er påvist.
- **Modellvalg.** SCI005 og kompakt har ulike treningsår, mål, rader, batcher
  og oppdateringer. Bruk `native_m5_event_probability_v1.matched_evidence`
  med autentiserte kvitteringer. Full GC-profil bytter D1-kilde og legger til 57
  eksterne felt. Ny teknisk projeksjon bevarer D1 og utelater disse feltene.
  Kun feltkartet er kontrollert. Ingen GC-data ble konsumert.

## Treningsbudsjett

**Dagens modell for første treff.** Steg 80 brukte 20 480 av 283 363
TRAIN-rader til oppdateringer i hver modell, 7,23 % av én epoke.
Normalisering, prior og evaluering har sett flere rader. De 32 første
stegene tok 8 192 fra 2021. De neste 48 tok 3 072 fra hvert år.

| År | TRAIN | Brukt til steg 80 | Siste batch | Steg i én epoke |
|---|---:|---:|---:|---:|
| 2021 | 70 855 | 11 264 | 199 | 277 |
| 2022 | 70 881 | 3 072 | 225 | 277 |
| 2023 | 70 684 | 3 072 | 28 | 277 |
| 2024 | 70 943 | 3 072 | 31 | 278 |

[Treneren](gx1/audit/native_m5_first_passage_training_v1.py) støtter nå
deklarerte sluttbatcher uten utfylling. Ordinært tap beholder nevneren
256. Eldre delutvalg krever fortsatt fulle batcher. En gjennomgang av
rekkefølgen mot kontrollert TRAIN-akse og batchantall viste nøyaktig ett
besøk per rad per epoke, også ved oppdeling. 30 planlagte gjennomløp
tilsvarer 33 270 steg og 8 500 890 radbesøk per modell. Ingen nye
markedsrader ble trent. 71 tester besto. Syntetisk gjenopptakelse før
en kort batch ga identisk kontrollsum etter neste fulle batch.

Hele den første kontrollerte epoken tok 3 t 57 min inkludert innlesing
og sjekkpunkter. Tidsrammen var 21 600 s internt og 21 630 s ytre kun
for PEPOCH 001, med uendrede maskinvaregrenser. Kjøretiden er målt med
fire modeller. Den omfatter ingen senere skåring.

**Datadekning.** Tidligste faktiske M5-rad i manifestet som ba om
2005-historikk er 19. mars 2006. Aktiv ukefiltrert kilde starter
1. juni 2009. Den bundne inngangsfilen tillater utstedelser fra 2021.
2019–2020 har 141 725 kontrollerte rader for andre pris- og tilstandsmål.
For å bruke dem må samme innganger, første treff, tidspunkt, støtte
og ny normalisering kvalifiseres. Ingen sammensying av gamle kalendere.
Eldre år kan testes som tillegg. Vurder nytten i de siste periodene.
2025 og januar–juni 2026 forblir gjenbrukt DEV. TEST starter 1. juli 2026.

**Hva retningsmålet dekker.** Av de 31 842 sammenlignbare første
treffene ved +60 i første halvår 2026 var 28 918 allerede avgjort
ved +15. I 2025 var det 58 814 av 64 622. Rapporter også retning ved
slutt, reversering og hendelser uten entydig treff. Første grense
som krysses kan ikke alene dokumentere hva en time ga.

Den gamle prisbanemodellen hadde
kontrollpunkter ved 1, 2, 4, 8, 16 og 30 epoker. Den stoppet etter første
epoke med 1 109 oppdateringer. SCI005 gjorde 3 694. Delt INITIAL besøkte
1 109 batcher med **null** oppdateringer. Disse tre resultatene kan ikke brukes
som en lik treningssammenligning. `matched_evidence` krever nå samsvar mellom
faktiske epoker, delvinduer, batchbesøk, hopp og oppdateringer, samt egne
treningskvitteringer. Ingen tidligere engangsplan åpnes på nytt.

## Gjenværende arbeid og grenser

1. Prioriter fersk, uavhengig historikk etter tilpasningsgrensen.
   For en kronologisk TRAIN-kontroll er PREFIX 001 fryst før 2024.
   Begge startmodeller er kontrollert på alle 212 420 rader.
   Tidsvarianten er forkastet. Skill oppvarming, normalisering og rader brukt
   til oppdatering. Kvalifiser endret rapportering og målkode før bruk.
   Ingen ny søking etter modellvalg i 2006–2008. Ved endret kalender
   kreves versjonert øktbevis for
   OANDA practice XAU_USD/M5/MBA og `require_daily_evidence`. Behold
   ukekalender, gjenåpningsbar og UNKNOWN. Ingen automatisk innsamling.
2. Behold opprinnelig AdamW og alle fem svingkoder. Ingen ny kandidat
   er kvalifisert for trening. Krev målt begrunnelse for en annen læringsmekanisme og
   egen admisjon før trening. Ikke velg nye innstillinger på dette panelet.
   Gjenbruk kvalifiserte TRAIN-arkiver og den delte starttilstanden bare med
   identisk funksjon. Hold retning, bredde, tid, første side og preMAE atskilt.
   Ingen valg av terskel eller horisont på gjenbrukt DEV. Alle familier og TF.
3. Krev sammenlignbare treningsarmer og kausal GC-støtte i alle 26 måneder
   uten endret makrogrunnlag. GC og ekstern makro er utsatt. Bevar fire egne
   D1-felt og H=L-maskeringen for nye kompakte funksjoner. Eldre vekter
   mangler denne normaliseringsrettelsen og skal ikke ommerkes.
4. Før uavhengig bekreftelse kreves en separat, urørt kilde med 252 brukbare
   D1-barer etter oppvarming (minst 471 lukkede D1-barer ved start uten
   forhistorie) i [fem-TF-protokollen](docs/NATIVE_FIVE_TF_PROSPECTIVE_DEV.md).
   Ingen slik periode er kvalifisert. M5/M15 og M15 første vending beholdes
   som utviklingskandidater. H4 første vending og sluttretning er ulike mål.
   Ingen ny radreplay av provider-HLC uten de manglende originale planene.
5. Før skalering må netto slå FLAT, første utførbare HOLD, LONG og lokal
   videreføring i begge perioder og alle kostnadsfall. Ingen økonomisk edge
   dokumentert. TEST fra 1. juli 2026 er forseglet. Ingen M1 til retning,
   Entry, Exit, live, paper, broker, ordre, spending eller promotion.

## Oppryddingsgrense og drift

Lokal Git-pakking frigjorde 851 908 KiB på ext4 ved å fjerne 7 073 verifiserte
løse duplikater. Alle objekter og referanser ble bevart. En eldre reflog-peker
`02dcf788` fra omstarten 18. november mangler lokalt og på GitHub. Den
gjenopprettede commiten `a2ee53d6` og grenens historikk er intakte. Ingen
reflog- eller historikkomskriving. Tidligere overlevering finnes i Git ved
`3879183638f0`. Eksakte kjøringsbindinger og brukte planer forblir i policy.

DATA/RUNS ryddes kun via retention-eieren etter regel 9. Bevar alle tidligere
autoritative bindinger, YEAR-arkiver, kontrollpunkter, SOURCE/FINAL, indirekte
referanser og originalkvitteringer. Ikke slett flerlenkede filer.
Bevar felles Git-lagring, SOURCE_DESIGN f4addbf1, tidligere Mac-SOURCE,
seks aktive SOURCE-par, sourcegap FINAL/produsent, controller 45da og aktive
tmp-kilder bc07/e64. Tidligere oppryddingskvittering ligger i
`/home/andre2/GX1_RUNS/GX1_CLEANUP_20261213_002/CLEANUP_SUMMARY.json`.

Én tung jobb gjennom capped runner. Kilde og policy fryses under kjøring.
Ingen aktiv resume-adgang. Les [GX1_RULES.md](GX1_RULES.md) og bruk
`bash scripts/gx1_handover.sh --check`. Metode i [NATIVE_LEARNING.md](docs/NATIVE_LEARNING.md).
