# GX1 XAUUSD · Hva lærte vi om de siste M5-stolpene?

**25. desember 2026. Alle 16 forhåndsbundne par er AVVIST for videre oppskalering.**
Behold dagens Transformer og T1 som kontroll. Prisene ga mer informasjon
om sannsynligheten for stor nok bevegelse. Ingen av de 16 nye variantene
senket det samlede loggtapet for første retning mot T1 på samme 82 796
entydige utfall. To forbedringer mot svakere kontroller er reelle funn
innen forsøket. De besto ikke alle videre krav.

[Låst plan og modellnavn](NATIVE_M5_HYBRID_FAIR_V1.md) ·
[Alle tall, par, måneder, regimer og feil](NATIVE_M5_HYBRID_FAIR_TABLES_V1.md) ·
[Råpris, indikatorer, gradienter, kostnad og arkiver](NATIVE_M5_HYBRID_FAIR_CHECKS_V1.md) ·
[Vindusregnskap](NATIVE_M5_HYBRID_INPUTS_V1.md)

## Første retning

U er sannsynligheten for øvre grense først, gitt at første side er entydig.
Lavere loggtap og Brier er bedre. Fortegn på siste time er en egen hard
referanse uten sannsynlighet. T0 leverer opprinnelige oppgaver for sluttkurs.
T1 er den uendrede, årlig fryste Transformer-representasjonen på 128 felt
med fem nye betingede hoder. Det finnes ingen direkte T0-fordeling på disse
seks utfallene.

| Modell | U 2022 | U 2023 | U 2024 | U samlet | U Brier | Aktivitets-Brier |
|---|---:|---:|---:|---:|---:|---:|
| T1 | 0,693177 | 0,693068 | 0,692280 | 0,692839 | 0,249846 | 0,191651 |
| TS2Vec original, siste punkt | 0,693033 | 0,693678 | 0,693254 | 0,693317 | 0,250084 | 0,204649 |
| Samme encoder før trening | 0,693466 | 0,693149 | 0,693088 | 0,693235 | 0,250043 | 0,214002 |
| Kompakt TS2Vec | 0,693069 | 0,693815 | 0,693017 | 0,693294 | 0,250073 | 0,205729 |
| TS2Vec med 192 stolper | 0,693479 | 0,693898 | 0,693126 | 0,693496 | 0,250173 | 0,198207 |
| TS2Vec med fem tidsrammer | 0,695562 | 0,692995 | 0,693033 | 0,693874 | 0,250358 | 0,210352 |
| TS2Vec med prisrekonstruksjon | 0,693152 | 0,693636 | 0,693345 | 0,693375 | 0,250113 | 0,203370 |
| T og flate priskanaler | 0,695881 | 0,694562 | 0,695670 | 0,695381 | 0,251053 | 0,186334 |
| T og TS2Vec | 0,693555 | 0,694220 | 0,692594 | 0,693447 | 0,250148 | 0,189218 |
| T og utrent encoder | 0,693628 | 0,693400 | 0,692363 | 0,693127 | 0,249988 | 0,190339 |
| T og begge brede prisbanker | 0,735216 | 0,710193 | 0,706197 | 0,717285 | 0,261036 | 0,188808 |

T1 traff 42 271 av 82 796, med 30,10 % opp fanget og 71,84 % ned.
Den valgte opp 29,12 % av gangene, mot faktisk 49,79 %. T1 er derfor
heller ingen sterk retningsfasit. På de 81 905 med gyldig foregående
time fikk T1 41 783 rette, original TS2Vec 41 567 og T med TS2Vec
41 841. Siste times fortegn traff 41 968.

## De fem forsøkene

1. **Original arkitektur og siste tidspunkt.** 637 824 parametere, 320 ut,
   ti skjulte residualblokker med 64 felt og en sluttblokk. Arkitekturen og
   kontrasttapet følger [originalimplementasjonen](https://github.com/zhihanyue/ts2vec).
   Ett deterministisk gjennomløp per årsprefiks med B32 er GX1s budsjett.
   Original minus utrent ga ΔU +0,0000816, paret 95 % [−0,0002610, +0,0004867].
   Mot T1 var ΔU +0,0004780 [−0,0001329, +0,0011797], korrigert øvre
   +0,0014294. Ingen sikker gevinst. Siste punkt slo maksimum over hele
   samme fryste nett med −0,0034899 og korrigert øvre −0,0013012 samlet.
   I 2024 snudde forskjellen til +0,0004195.
2. **Mer historie og flere tidsrammer.** 192 M5 økte samlet U-tap
   med 0,0001790 mot 96. M15, H1, H4 og D1 ved hvert av de 96 punktene
   økte det med 0,0005566. MTF slo originalen i 2023 og 2024, men
   tapte klart i 2022. Lengre historikk endrer også hvor ofte
   tilfeldige utsnitt når t. Det er ingen ren måling av verdien av
   eldre stolper isolert.
3. **Ukomprimerte prisbanker.** De samme filtrene, tersklene og skalaene
   som i v1 ga 2 016 MultiRocket-felt og 512 HYDRA-felt. U-tap 0,709184,
   0,699322 og 0,715246 for begge. Forskjell mot tilhørende komprimerte
   kontroller var +0,014503, +0,005169 og +0,019380. Kombinasjonen
   tapte mot hver bank alene. Vi isolerte fjerning av komprimering.
   Større filterbibliotek og ny regulariseringsstyrke er uprøvd.
4. **Samme informasjon.** De seks kombinasjonene brukte nøyaktig
   samme T-verdier og 96 × 10 historiske priskanaler. T med TS2Vec slo
   T med flate priskanaler i alle år, ΔU −0,0019341 og korrigert
   øvre −0,0007484. Mot T1 alene var ΔU +0,0006079 med ordinært
   95 % intervall [+0,0002619, +0,0009819]. Med T gitt slo den utrente
   encoderen den trente med 0,0003197 i U. Forskjellig antall korrelerte
   felt kan endre effekten av samme regularisering.
5. **Maskert prisrekonstruksjon.** Å skjule hele siste M5 for
   rekonstruksjon ga gradient til representasjonen i alle 424 746
   prefiksbesøk og null gjennom den skjulte prisen. U ble +0,0000575
   dårligere enn i originalen [−0,0000583, +0,0001836]. Bedringen i
   seksutfallsloggtap på 0,0034339 kom nesten helt fra A, 0,0034336.

## Hva lærte original TS2Vec?

Overlappet omfattet siste M5 i 15 486 av 424 746 treningsbesøk
(3,65 %). Ved 192 stolper var det 7 473 (1,76 %). Venstre og høyre
utsnitt i originalen hadde henholdsvis 7 735 og 25 282 synlige
forekomster ved t, alle med målbar inngangsgradient. U endret seg på
alle 192 isolerte kontrollrader ved bytte av de sju priskanalene ved t.
I 2024 var gjennomsnittlig absolutt endring 0,83 prosentpoeng.
Dette bekrefter kontakt også med siste stolpe. Direkte kontrast av
endepunktet ved hvert besøk ble prøvd i
[den forrige studien](NATIVE_M5_HYBRID_MATCHED_RESULTS_V1.md).

For original mot utrent falt seksutfallsloggtap fra 0,991394 til 0,968757.
**90,35 %** av forskjellen skyldtes A, sannsynligheten for å nå minst én
grense. J og sannsynlighetene for senere motsatt treff bidro også.
U trakk i feil retning med +0,0000332 per komplett time. Å lære mer
om hvilke timer som har store utslag er ikke tilstrekkelig til å
skille hvilken side som kommer først.

Den enklere kombinasjonen T med flate priskanaler ga lavest aktivitets-Brier
og seksutfallsloggtap blant de nye modellene i alle tre år. Samlet var
seksutfallsloggtapet 0,921394 mot 0,934761 for T1. A alene bidro med
−0,013840 per time, U med +0,001036. Da U ble erstattet med tidligere
grunnrate, falt tapet videre til 0,920571. Behold dette som et
diagnostisk funn om aktivitet. Ingen ny beslutningsregel eller
sammensatt kandidat er valgt på grunnlag av de observerte tallene.

## Vending, rekkefølge og felles feil

På 18 833 nye timer med kjent tidligere side og entydig neste side traff
fortsettelse 9 776. T1 fanget 4 148 vendinger og mistet 4 298
fortsettelser, netto −150. Original TS2Vec fikk 3 943 og 4 193,
netto −250. T med TS2Vec ga 4 085 og 4 187, netto −102. T med utrent
encoder ga −91 samlet og +17 i 2024. Ingen ny variant slo fortsettelse
samlet. Dette er den nye årsaksen. Den tidligere
[RFIT-kontrollen](NATIVE_M5_HYBRID_RESULTS_V1.md) på 9 644
oppfølginger er uendret.

Ved 4 374 timer med begge grenser og kjent rekkefølge traff T1 2 361,
original TS2Vec 2 248 og T med TS2Vec 2 351. Samme M5 ga 327 ytterligere
doble treff uten rekkefølge. Samlet hadde T1 lavere ordensloggtap enn alle nye
modeller. Originalen rettet 13 125 feil fra T1, innførte 13 393 og
delte 27 400 feil. T med TS2Vec rettet 7 745 og innførte 7 685.
De 60 ekstra riktige besto av 1 910 flere opp og 1 850 færre ned.
I 2024 ble det 62 færre riktige totalt mot T1.

[Regimevektingen fra v1](NATIVE_M5_HYBRID_RESULTS_V1.md) mot lærte
konstanter hadde ΔU −0,0000104 [−0,0000415, +0,0000139] på 54 868
entydige av 135 447 komplette i 2023–24. Verdien av dynamisk vekting
er fortsatt uavklart. Ingen ny vektmodell ble tilpasset her.

## Hvor trygg er grunnmuren?

Kontrollregnskapet dekket alle 212 508 prognoser og 203 187 hele
timer. Ingen prognoser manglet i de 26 målte modellene og referansene.
A, J, U, Ropp og Rned hadde henholdsvis 203 187, 83 123, 82 796,
41 227 og 41 569 fasiter. Bare J i 2022 brukte reserve i de nye
modellene. 1 800 timer hadde ukestenging, og 7 521 manglet observasjon i
forventet åpningstid. Den konkrete årsaken til disse hullene er ukjent.

Uavhengig rekonstruksjon av 40 felt på hver av fem tidsrammer,
rå RSI, egne D1-felt og kontroll av klokker, tilgjengelighet og masker
fant ingen avvik. Ved første utstedelse var 2 999 D1-stolper lukket.
T1 ble gjenskapt eksakt fra lagrede tilstander på alle 212 508 rader.
Full rå modellvei ble kontrollert på tre rader per år og på det
større utvalget for inngangsbytter. U-avvik på den separate
derivatveien var høyst 0,000003175 og ga ingen sidebytter i prøvene.
Alle åtte familier nådde prognosen. Vi har ingen fullstendig uavhengig
bevisføring for hvert av de 1 617 feltstedene eller hver markedsperiode.

Alle 14 inngangsbyttene endret U. På 9 548 entydige av 24 576 prøver
senket eldre volatilitets- og kompresjonsfelt U-loggtapet med 0,000461,
ukorrigert 95 % [−0,000813, −0,000055] for bytte minus original.
Fortegnet var likt i hvert år. Eldre sesjonsinformasjon og eldre D1
økte samlet tap. Både trend/EMA, momentum/flyt og chartgeometri hadde
intervaller som omfattet null. Bytter er ikke selvstendige studier av
RSI, EMA eller en bestemt formel. Ingen indikator er fjernet. Dersom en
ny, separat hypotese senere prioriteres, er et naturlig spørsmål om
volatilitetsfeltene kan hjelpe A og samtidig forstyrre U. Den må
forhåndsbindes før måling.

## Grense for konklusjonen

Fireukersblokker innen år, 10 000 parede primærtrekk, 16 sammenligninger
og 400 000 trekk ved Holm-kontroll. Alle 16 faller på konkrete krav.
Enkeltforskjeller med intervaller som omfatter null er uavklarte.
Vi har gjenbrukt TRAIN 2022–24 med overlappende timer. Ett startfrø
og én epoke gir ikke grunnlag for en generell rangering av arkitekturer.

Svakeste nye årsmodell på U i 2024 var T med begge brede banker,
0,706197. I siste måned, desember 2024, var T med bred HYDRA svakest
med 0,699576 på 2 160 entydige utfall. Siste prognose var 30. desember
kl. 23.55 UTC med timesfasit 31. desember kl. 00.55.
Alle 203 187 hele timer ligger innen modningsgrensen før 2025.
Ingen modell kvalifiserte for DEV 2025 eller første halvår 2026.
Dermed kan ingen rangering oppgis der. TEST forble forseglet.

**Stopp ved fase E.** 128 fokuserte tester besto. Kjøringene produserte
lokale fryste prognoser og modellartefakter. Tre avbrudd er dokumentert
i [kontrollrapporten](NATIVE_M5_HYBRID_FAIR_CHECKS_V1.md).
Ingen nye prognosehoder for tid, prisbane eller de 288 øvrige horisontene
ble trent. Ingen økonomisk fordel, uavhengig bekreftelse eller grunnlag
for handel er påvist.
