# Ett samkjørt nettverk på fem tidsrammer, v1

29. desember 2026. Brukerens ordre: «Sett opp det samkjørte nettverket.» Bare gullets egne M5-priser. Ingen handler.

**Status:** KRAVENE ER LÅST 30. desember 2026, før noen ekte fasit var lært. Resultatet står nederst når prøven er kjørt.

## Hva som er nytt

Ingen av de tidligere nettverkene fikk dette:

- **Samkjørt i tid.** Hvert steg er et helt bilde av markedet i ett øyeblikk: RSI, tre EMA-er, plass blant de 20 siste stolpene, svingpunkter, volatilitet og
  uvanlig volum på M5, M15, H1, H4 og D1 samtidig. RSI på H1 og EMA på H4 står altså ved siden av hverandre i hvert steg.
- **Rekkefølge.** Nettet leser 64 slike steg på hver av de fem tidsrammene, 320 i alt. Hvert steg sier hvor lenge siden det var, på én skala for alle, og hvert
  sted bakover i tid har sin egen vekt for hver tidsramme. Rekkefølgen er altså bygget inn, og må ikke oppdages.
- **Nivåer, klokke og volum på hvert steg.** Gårsdagens, forrige ukes og dagens høy og lav. Klokka går i New York-tid. Volum måles mot samme fem minutter de siste 20 dagene.
- **Størrelsen teller.** Fasiten er `close[t+H] − open[t+1]` i H1-ATR. En stor bevegelse teller mer enn en liten, opp til tre ATR på én time og seks på fire
  timer. Nettet lærer 15 og 30 minutter, 1 og 4 timer samtidig.
- **Uten de 61 feltene.** Tidligere nett lente seg på dem og leste nesten ikke stolpene.

Markedet læres også speilvendt. Helgestolpene er tatt ut, og en helligdag med under 100 M5-stolper regnes ikke som «gårsdagen».

## Gjennomføring

1. **KNOWN:** ekte bilder med et svar jeg har laget selv. Læremåte og antall gjennomganger velges her og bare her, så ingen ekte fasit brukes opp.
2. **WALK:** nytt nett for hvert år fra 2016 til juni 2026, lært på alt før. De tre siste månedene før året setter bare grensen for de 10 % sikreste. Tre startpunkter, snittet brukes.

Kode: `gx1/features/joined_bars_v1.py`, `gx1/audit/joined_network_v1.py` og `gx1/audit/joined_network_report_v1.py`.

## Valgt læremåte

Fem mønstre ble plantet i ekte bilder med ekte støy: samspillet mellom RSI på H1 og EMA på H4, rekkefølgen av RSI på H1 for 17–56 stolper siden, uvanlig volum, brudd på
gårsdagens nivå, og klokka. Tallet er samsvaret mellom varselet og det plantede svaret, der 1 er perfekt. Snitt av to sett svar.

| | 3 år lært, 0,1 | 3 år, 0,05 | 9 år lært, 0,1 | 9 år, 0,05 | Bare rekkefølgen, 9 år |
|---|---|---|---|---|---|
| Transformer (`SMALL_NOISE`, 9 ganger) | 0,32 | 0,26 | 0,44 | 0,28 | 0,16 og 0,09 |
| Ett lite tidsfilter (`FILTER_SMALL`, 3) | 0,37 | 0,31 | 0,46 | 0,35 | 0,40 og 0,30 |
| **Åtte små tidsfiltre (`MANY`, 3), valgt** | 0,37 | 0,32 | 0,48 | 0,37 | 0,44 og 0,27 |
| Åtte tidsfiltre med sider (`MANY_SIDES`, 3) | 0,37 | 0,30 | 0,52 | 0,36 | 0,35 og 0,20 |
| Trær på 61 felt | 0,40 | 0,23 | 0,58 | 0,39 | 0,25 og 0,20 |

- 0,1 og 0,05 er styrken på signalet. Det siste ligner mest på gull.
- **Transformeren er forkastet.** Den fant samspillet, men nesten ikke rekkefølgen. Uten støy trengte den mange gjennomganger, der tidsfilteret trengte to.
- **Valget** er gjort på plantede svar alene. 18 læremåter ble prøvd, ni av dem i alle åtte prøvene. Etter snittet skulle `MANY_SIDES` vært valgt (0,388 mot 0,385), men det er
  uavgjort. `MANY` finner mer av rekkefølgen (0,23 mot 0,18) og er best ved det svakeste signalet, og rekkefølgen er det brukeren spør om. Derfor `MANY`.
- **Nettet er ikke tydelig bedre enn trærne på plantede svar.** Det leser rekkefølgen bedre, men skarpe grenser som klokke og brudd dårligere. Slår det trærne på ekte
  priser, er det trolig fordi gull har mønstre i rekkefølgen.

## Krav

Gjelder de 10 % sikreste varslene på 1 og 4 timer. Bevegelsen måles varslets vei i H1-ATR, uten gulloppgangen i samme kvartal. Hele handelsuker trekkes, og
intervallene er 97,5 % fordi det er to horisonter.

- **DIRECTION:** bevegelsen er over null i 2016–2021, 2022–2024 og 2025–juni 2026, og sikkert over null både for alle år og siden 2022.
- **BETTER:** den er sikkert større enn for begge treutgavene over alle år, og ikke mindre enn noen av dem siden 2022.
- **PAYS:** det som er igjen etter spread, er over null i alle tre perioder, og sikkert over null siden 2022. Rente over natten og glidning er ikke med.

**Bestått** er alle tre på samme horisont. **Spor** er DIRECTION og BETTER. Alt annet er **strøket**: Det er ikke vist at nettet er bedre. Den beste av de to horisontene teller.
Er begge strøket, legges nettet bort uten nye innstillinger. Et spor skrives ned, men åpner ingenting.

To spørsmål til får ja eller nei ved siden av dommen, uten å avgjøre den:

- **READS_ORDER**, det brukeren kalte hele poenget: Blir varslene sikkert dårligere når de eldre stolpene legges i motsatt rekkefølge, mens nåbildet står stille? Målt
  som samsvar over hver fjerde stolpe i alle år, ikke bare de sikreste varslene.
- **ADDS:** Snittet av varselet fra nettet og fra TREES får sin egen grense for de 10 % sikreste. Flytter prisen seg sikkert lenger da enn med TREES alene, og ikke kortere siden 2022?

Trærne nettet måles mot:

- **TREES:** LightGBM på dagens 61 felt, speilvendt, høyst 150 000 rader.
- **TREES_PLAIN:** de sterkeste trærne på 4 timer fra 29. desember, uten speiling, 60 000 rader. Brukes på begge horisonter.
- **TREES_NOW:** trær på nettets nyeste bilde. Viser om rekkefølgen gir noe utover nåbildet. Avgjør ingenting.

## Hva prøven kan og ikke kan vise

- **Den ser bare tydelige forskjeller.** Forskjellen mot trærne må være større enn omtrent 0,02 ATR på 1 time og 0,06–0,11 på 4 timer over alle år (anslag fra
  prøvekjøring uten ekte varsler). Er nettet litt bedre enn det, vil det likevel stryke. Strøket betyr derfor «ikke vist», ikke «ubrukelig».
- **Årene er brukt mange ganger.** Bestått åpner én prøve på nye priser fra 2027, ikke handel. Priser fra 1. juli 2026 leses ikke.
- **EMA 200 på D1 røper fortsatt litt om hvilken tid det er** (0,79 mellom 2011–2013 og 2023–2026, der 0,5 er ingenting). Speilingen tar det meste av virkningen.

## Kontroll før låsing

Fire uavhengige kontrollører lette etter feil. Ingen fant fremtidskikking: Alle 56 bildekolonnene og 25 stolpetallene ble regnet om fra råprisene på 17 236 stolper og stemte.
I 1 600 par med verdiløse gjettere fikk ingen bestått. Dette ble rettet før låsing:

- Den første prøven av rekkefølge kunne delvis leses av nåbildet. Den nye må leses av stolpene 17–56 timer tilbake.
- Målingen med stolpene baklengs flyttet også nåbildet. Nå står det stille.
- Nettet lærte for fort. Nå stiger farten gjennom hele første gjennomgang.
- Trærne som skulle slås, var ikke de sterkeste vi har. Nå må nettet slå begge utgavene.
- Gulloppgangen trekkes fra i dollar, ukene begynner søndag kl. 17 i New York, og kodeavtrykket dekker også dommen.
