# Tjener rykk i statsnoten noe på gull? US10Y_LEAD_V1

Bestilt 31. desember 2026. **Planen og kravet låses og legges på GitHub før noe utfall er lest.** Resultatet føres inn nederst, og planen endres ikke
etterpå. Planen for [regel-skanneren](RULE_MINER_V1.md) låses samtidig, så svaret her ikke kan forme den.

## Bestillingen

Brukeren avsluttet 31. desember letingen etter retning i gullprisen alene. Nå prøves den amerikanske tiårsnoten (`USB10Y_USD`) som ledesignal for gull. Den er
det eneste funnet i prosjektet som har gjentatt seg på år det ikke ble laget på ([v9](NATIVE_M5_GBDT_V9.md)). Der var spørsmålet bare retning. Her er det
penger: Rekker det etter spreaden og uten gulloppgangen, i alle fire epoker?

**Det vi vet fra før:** Regelen fra v9 ga 2–3 poeng bedre retning enn flaks, men tapte 0,07–0,09 R etter spread med like grenser begge veier. Nytt her er store rykk,
5 minutter i tillegg til 15, en utgang med stram stopp og løpende gevinst, og delingen på økt og nyhet.

**Brukeren bestemte** noten, rykk på M5 og M15, 1–2 timers horisont, utgangen med stram stopp, delingen på London/New York og `events.csv`, de fire epokene og at alt måles
etter spread og gulloppgang. **Agenten valgte** resten: grensen på 4 ganger, at renteregelen fra v9 er med, 30 minutter etter et slipp, to timer mellom handlene, stoppene på
0,5 og 1,0, 40 handler i 20 uker, og svarene `SURE` og `DIRECTION`.

## Signalene

Alt er kjent når M5-stolpen i gull lukker. Klokkeslett gjelder når stolpen lukker.

| Signal | Når | Vei |
|---|---|---|
| `JERK_M5` | Noten har gått minst 4 ganger sin vanlige bevegelse på 5 minutter | Stiger noten, kjøpes gull. Faller den, selges gull |
| `JERK_M15` | Det samme på 15 minutter | Samme |
| `LEAD_M15` | Den bekreftede regelen, uendret. Noten har gått over 1,5 ganger snittet av de siste 14 bevegelsene. Sammenhengen med gull er minst 0,1. Gull har gjort under halvparten av sin del, og minst 0,25 H1-ATR gjenstår | Den veien sammenhengen sier |
| `LEAD_M5` | Samme regel på én stolpe | Samme |

- **Vanlig bevegelse** for `JERK` er snittstørrelsen de 20 handelsdagene (5 520 stolper) før rykket begynte. Grensen på 4 er satt etter antall hendelser, uten å se utfall.
- For `JERK` må klokken være hel: Et hopp over en pause eller en helg er ikke et rykk. `LEAD` er uendret og kan gå over en pause.
- En notepris eldre enn 20 minutter brukes ikke.

## Delingen

- **`EVENT`:** et slipp fra `events.csv` (jobbtall, KPI, PPI, detaljsalg, BNP eller Fed) kom for høyst 30 minutter siden. En stolpe som lukker akkurat når tallet kommer, har
  ikke sett det og hører til `SESSION`. Kalenderen leses gjennom `gx1/data/`, som retter kjente feil i datoene. Fed-møtene er med først fra 2013.
- **`SESSION`:** fra London åpner 08:00 lokal tid til og med 15:00 i New York, uten hendelsene over.
- London, New York og Asia hver for seg vises ved siden av og avgjør ingenting.

Høyst én handel per to timer i hvert signal og hver gruppe.

## Utgangene

Inn på neste stolpes åpning, på ekte bud og salg. Åpner den over 15 minutter senere, trekkes ordren.

- **`1H`** og **`2H`:** ut etter én eller to timer.
- **`BREAKOUT`:** stopp 0,5 H1-ATR fra prisen som ble betalt. Deretter følger stoppen 1,0 H1-ATR bak beste pris i stolper som er lukket. Ingen mål. Åpner en stolpe
  forbi stoppen, fylles den på åpningen. Det gjelder også den første stolpen, når spreaden er større enn stoppen.
- Alt lukkes senest 17:00 i New York. Signaler før 18:00 og de to siste timene før 17:00 teller ikke. Ingen handel betaler altså for en natt.
- **Glidning er ikke med.** Ordre og stopper fylles til noterte priser. Rett etter et slipp er det for snilt.

## Det som måles

**`LEFT`** er resultatet i H1-ATR på ekte bud og salg, minus snittet det samme handelsoppsettet gir på midtpris fra alle stolper det året der en handel kan åpnes, samme vei.
Da er både spreaden og gulloppgangen trukket fra. For `1H` og `2H` er dette regnestykket i `net_move.py`.

Årssnittet inneholder også dagene før handelen. Derfor får regler mot trenden rundt 0,005 H1-ATR gratis. `LEFT` regnes derfor også med **ett snitt for alle år**, og
`SURE` må holde på begge måter.

| Epoke | Merknad |
|---|---|
| 2011–2015 | Begynner 1. desember 2011. Noten finnes per fem minutter først fra 1. november 2011, og snittene trenger en måned. I 2011 og 2012 er budet og salget på noten like, så de prisene er trolig laget i ettertid. Årene vises hver for seg |
| 2016–2021 | |
| 2022–2024 | |
| 2025–juni 2026 | Siste stolpe er 30. juni 2026. Ingen senere priser leses |

En uke hører til epoken onsdagen ligger i.

## Kravet

4 signaler × 2 grupper × 3 utganger = **24 forsøk**. Hvert får en **min-epoke-score**, den laveste av fire tall, ett per epoke:

> tallet = snittet av `LEFT` per handel ÷ usikkerheten i snittet, der hver uke er én observasjon

Scoren er over 0 bare når alle fire epokene tjente. Vi deler på usikkerheten fordi et snitt av få handler ellers ser best ut ved flaks. Uker med mange handler veier mest.

| Svar | Krever |
|---|---|
| **`APPROVED`** | Minst 40 handler i 20 uker i hver epoke, score over 0, og score over **taket** |
| **`SURE`** | `APPROVED`, og også over taket når spreaden er gratis, med begge måtene å trekke fra gulloppgangen på. Da er det vist at regelen tjener mer enn flaks, og ikke bare taper mindre |
| `DIRECTION` | Nok handler, og scoren før spread er over 0 og over det samme taket. Gull går den veien, enten det lønner seg eller ikke |

**Taket** er det beste av alle forsøkene med nok handler på stokkede data, i 95 av 100 kjøringer. Det stokkes på to måter, og det høyeste taket gjelder:

- `FLIP`: gull snus opp ned i tilfeldige uker, 10 000 ganger. Alt annet er som før.
- `MOVE`: handlene flyttes til andre uker i samme epoke, samme ukedag og klokkeslett, 1 000 ganger.

## Hva svaret betyr

Bestemt på forhånd:

- **Ingen `APPROVED`:** Rykk i noten er ikke et eget handelssignal på M5 med OANDAs spread. Grensene, lengdene, stoppen og gruppene justeres ikke på de samme årene.
- **`APPROVED` uten `SURE`:** Et spor. Med 24 forsøk kan fire epoker over null komme av flaks når regelen egentlig går i null. Regelen låses uendret og kan
  følges på nye priser, men ingenting bygges på den.
- **`SURE`:** Et sterkt spor. Regelen låses uendret og følges på priser fra 2027. `1H` og `2H` prøves også mot `gx1/judge/net_move.py`. Dommeren kan ikke dømme `BREAKOUT`.
- `SURE` gjelder alle epokene samlet. En epoke der regelen er død, slipper gjennom i omtrent én av fire tilfeller. Derfor leses intervallet for hver epoke også.
- Uansett svar er årene brukt mange ganger før. **Ingenting her er godkjent for handel.**

## Hvor mye prøven kan se

Målt på stokkede uker, der retningen er ren flaks og spreaden ekte. Taket ble −0,14 med spread og 0,92 uten. Med spreaden inne er taket under 0. For `APPROVED` er
det derfor i praksis kravet om alle fire epoker som teller.

| Fordel før spread, H1-ATR per handel | Slipper gjennom `APPROVED` | Slipper gjennom `SURE` |
|---|---:|---:|
| 0,00 | 0,2 % | 0 % |
| 0,05 | 0,6 % | 0 % |
| 0,10 | 5,6 % | 0,3 % |
| 0,15 | 56,0 % | 31,2 % |
| 0,20 | 73,5 % | 58,0 % |
| 0,30 | 87,1 % | 73,7 % |

- Spreaden koster rundt 0,10 H1-ATR før 2022 og 0,05–0,07 etter. Rett etter slipp er den 0,12–0,15 før 2022.
- Renteregelen ga før 0,02–0,03 H1-ATR utover flaks. **En så liten fordel vil stryke, og skal det.**
- 21 av 24 forsøk har nok handler. De tre utgangene av `LEAD_M5` rett etter slipp har for få (25 handler i siste epoke) og kan ikke bestå. De vises likevel.

## Vist ved siden av

Uten å avgjøre noe: hvert år, kjøp og salg hver for seg, London, New York og Asia, resultatet med halv spread og i dollar, og inngang én stolpe senere.

## Slik kjøres den

```
bash scripts/gx1_capped_run.sh --class audit --mem 4G -- .venv/bin/python -m gx1.studies.us10y_lead_v1 --rehearse
bash scripts/gx1_capped_run.sh --class audit --mem 4G -- .venv/bin/python -m gx1.studies.us10y_lead_v1 --out NY_MAPPE
```

`--rehearse` viser antall, tak og kraft, og aldri et ekte utfall. Målingen med `--out` kjøres én gang. Koden er `gx1/studies/us10y_lead_v1.py`, med 46 tester i
`tests/test_us10y_lead_v1.py`.

## Kontroller før kjøringen

Fire uavhengige agenter gikk gjennom planen og koden før låsingen, uten å regne ut noe ekte utfall:

- **Framtid:** Prisene ble kuttet hundrevis av steder. Ingen signaler, betingelser eller handler endret seg av det som kom etterpå.
- **Bygget på nytt fra teksten:** Alle signaler, betingelser, utganger, scorer og begge stokkingene ble like. Teksten var uklar flere steder og er rettet.
- **Taket:** På oppdiktede data uten noe å finne ble minst ett forsøk her `APPROVED` i 2,3 % av kjøringene og `SURE` i 0 av 470. For skanneren var det 5,1 % og 0 av 470.
- **Plantede feil:** Testene fant først 73 av 171. De ble utvidet, og så ble 196 feil plantet, også i de rettede delene. 191 ble funnet. De fem siste endrer ikke noe svar.

Rettet etter gjennomgangen: Handler kunne åpnes fra 17:00 i de eldste årene, med fire ganger vanlig spread. Regler mot trenden fikk litt gratis fra årssnittet. Taket uten
spread brukte bare `FLIP`. Tallene ovenfor er målt på nytt etter rettelsene.

## Resultat

Kjørt én gang, 31. desember 2026 kl. 19.10, etter at begge planene var låst i commit `d12b49e9c`. Mappen er `US10Y_LEAD_V1_20261231_001`.

**Ingen av de 24 forsøkene er `APPROVED`.** Rykk i statsnoten er ikke et eget handelssignal på M5 med OANDAs spread. Ingen forsøk tjener i alle fire epokene, og alle taper når
årene regnes samlet. Tre forsøk er `DIRECTION`: Gull går i snitt den ventede veien, men fordelen er mindre enn spreaden.

Tallene er H1-ATR per handel uten gulloppgangen. Epokene er etter spread.

| Signal | Gruppe | Utgang | Handler | 2011–15 | 2016–21 | 2022–24 | 2025–26 | Alle, etter spread | Alle, før spread | Svar |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `JERK_M5` | `SESSION` | `1H` | 7 627 | −0,062 | −0,085 | −0,098 | −0,047 | −0,077 | +0,015 | – |
| `JERK_M5` | `SESSION` | `2H` | 7 627 | −0,079 | −0,076 | −0,045 | −0,001 | −0,063 | +0,030 | – |
| `JERK_M5` | `SESSION` | `BREAKOUT` | 7 627 | −0,085 | −0,111 | −0,070 | −0,029 | −0,087 | +0,029 | – |
| `JERK_M5` | `EVENT` | `1H` | 776 | +0,079 | −0,177 | −0,006 | −0,113 | −0,062 | +0,053 | – |
| `JERK_M5` | `EVENT` | `2H` | 776 | +0,113 | −0,262 | −0,180 | −0,047 | −0,121 | −0,007 | – |
| `JERK_M5` | `EVENT` | `BREAKOUT` | 776 | −0,111 | −0,233 | −0,132 | +0,044 | −0,148 | −0,002 | – |
| `JERK_M15` | `SESSION` | `1H` | 5 561 | −0,071 | −0,072 | −0,039 | −0,006 | −0,058 | +0,032 | – |
| `JERK_M15` | `SESSION` | `2H` | 5 561 | −0,024 | −0,070 | +0,011 | +0,014 | −0,031 | +0,059 | `DIRECTION` |
| `JERK_M15` | `SESSION` | `BREAKOUT` | 5 561 | −0,071 | −0,092 | −0,060 | −0,006 | −0,070 | +0,037 | `DIRECTION` |
| `JERK_M15` | `EVENT` | `1H` | 702 | +0,023 | −0,125 | −0,011 | −0,287 | −0,075 | +0,038 | – |
| `JERK_M15` | `EVENT` | `2H` | 702 | +0,173 | −0,209 | −0,216 | −0,098 | −0,098 | +0,014 | – |
| `JERK_M15` | `EVENT` | `BREAKOUT` | 702 | −0,038 | −0,185 | −0,133 | −0,029 | −0,117 | +0,007 | – |
| `LEAD_M5` | `SESSION` | `1H` | 7 684 | −0,122 | −0,112 | −0,067 | −0,036 | −0,099 | +0,001 | – |
| `LEAD_M5` | `SESSION` | `2H` | 7 684 | −0,126 | −0,069 | −0,074 | +0,024 | −0,081 | +0,021 | – |
| `LEAD_M5` | `SESSION` | `BREAKOUT` | 7 684 | −0,098 | −0,118 | −0,045 | −0,002 | −0,087 | +0,033 | `DIRECTION` |
| `LEAD_M5` | `EVENT` | `1H` | 302 | −0,228 | −0,311 | −0,104 | −0,291 | −0,237 | −0,119 | for få |
| `LEAD_M5` | `EVENT` | `2H` | 302 | −0,311 | −0,256 | −0,335 | +0,055 | −0,265 | −0,150 | for få |
| `LEAD_M5` | `EVENT` | `BREAKOUT` | 302 | −0,080 | −0,191 | +0,023 | −0,085 | −0,099 | +0,000 | for få |
| `LEAD_M15` | `SESSION` | `1H` | 10 093 | −0,078 | −0,097 | −0,079 | −0,023 | −0,082 | +0,016 | – |
| `LEAD_M15` | `SESSION` | `2H` | 10 093 | −0,100 | −0,111 | −0,127 | +0,003 | −0,103 | −0,004 | – |
| `LEAD_M15` | `SESSION` | `BREAKOUT` | 10 093 | −0,099 | −0,111 | −0,062 | −0,052 | −0,092 | +0,022 | – |
| `LEAD_M15` | `EVENT` | `1H` | 444 | −0,299 | −0,101 | +0,107 | −0,451 | −0,137 | −0,028 | – |
| `LEAD_M15` | `EVENT` | `2H` | 444 | −0,265 | −0,163 | +0,055 | −0,558 | −0,174 | −0,067 | – |
| `LEAD_M15` | `EVENT` | `BREAKOUT` | 444 | −0,240 | −0,189 | −0,011 | −0,276 | −0,167 | −0,047 | – |

### Svarene

1. **Gull følger 15-minutters rykk i noten, men for lite.** De neste to timene ga `JERK_M15` i `SESSION` +0,059 [+0,018, +0,100] før spread. Spreaden kostet 0,090, så det ble
   −0,031 [−0,073, +0,011] igjen. Fordelen dekker altså to tredeler av kostnaden. Med halv spread hadde det blitt +0,014,
   men usikkerheten går fra omtrent −0,03 til +0,06. Det er altså ikke vist at det tjener med lavere spread heller.
2. **Det gjelder snittet over alle årene, ikke hver epoke for seg.** Alle fire epokene ligger over 0 før spread, men hvert av de fire intervallene har 0 inni seg.
3. **Lavere spread de siste årene er ikke vist å være nok.** Fra 2022 kostet spreaden 0,061, og resultatet ble +0,012 [−0,062, +0,087]. Det er ikke til å skille fra null.
4. **Fordelen er kortvarig.** Åpnes handelen fem minutter senere, forsvinner 40–45 % av fordelen før spread i alle de tre forsøkene.
5. **Stram stopp og løpende gevinst hjalp ikke.** Utgangen `BREAKOUT` ga mellom −0,167 og −0,070 etter spread. Noe av det den tjener før spread, får også den som handler motsatt vei.
   For `JERK_M15` er bare 0,022 av 0,037 retning.
6. **Rett etter slipp er ingenting vist.** Der er det 302–776 handler per signal, og tallene spriker mellom epokene. `LEAD_M5` hadde for få handler til å kunne bestå.
7. **Den bekreftede renteregelen ga nesten ingenting her.** `LEAD_M15` i `SESSION` ga før spread +0,016 på én time og −0,004 på to. Begge er innenfor det
   flaks kan gi, og lavere enn de 0,02–0,03 vi ventet. v9 målte noe annet: hvilken av to like grenser gull når først. Vi har ikke undersøkt om det forklarer forskjellen.
8. **De tre `DIRECTION` er ikke tre funn.** De to med `JERK_M15` er de samme 5 561 handlene med hver sin utgang.

### Kontrollert

- **Regnet på nytt:** En uavhengig agent bygde studien fra planteksten uten å åpne koden. To handler ble først ulike, fordi ventetiden telles i stolper. Med det rettet ble alle
  33 189 handlene, scorene og svarene like. Takene ble −0,13 til −0,16 med spread
  og 0,92 til 0,93 uten. Ti tilfeldige handler er fulgt stolpe for stolpe i råprisene.
- **Teksten var upresis tre steder:** «To timer» mellom handlene er 24 stolper. En stolpe som lukker akkurat 18:00, er ikke med. `1H` og `2H` følger klokken, mens `net_move.py`
  teller stolper. Ingen av delene endrer et svar.
- **Ikke kontrollert:** ekte fyllinger og glidning, og om prisene på noten i 2011 og 2012 er laget i ettertid.

Etter planen justeres ikke grensene, lengdene, stoppen eller gruppene på de samme årene.
