# Siste M5, komprimering, regime og skjevhet i GX1

**25.12.2026. Behold den fryste Transformeren og kontrollene T0 og T1.**
Alle ti [forhåndsregistrerte par](NATIVE_M5_HYBRID_MATCHED_V1.md) er AVVIST
for videre oppskalering. Den tydeligste forbedringen var å bytte
komprimering i MultiRocket. Gevinsten er målt mot den gamle banken.
Ingen ny enkeltgren slo T1 samlet på betinget loggtap for første retning.
Ingen ny kandidat går til DEV. Se [måletabellene](NATIVE_M5_HYBRID_MATCHED_TABLES_V1.md).

## Hva som ble målt

Alle variantene ble utstedt på de samme 212 508 M5-sluttene fra 2022
til 2024. Vi brukte 203 187 komplette timer for A og seks utfall,
83 123 for J, 82 796 for U, 41 227 for Ropp og 41 569 for Rned.
9 321 ufullstendige timer hadde prognose. De manglet full timefasit.
Ingen manglende prognoser eller nær null i nevnerne. Samtidig treff
inngikk i begge berøringsmål. J i 2022 brukte tidligere glattet
grunnrate. Alle komplette vinduer er modne før 2025. Siste utstedelse
var 30.12.2024 kl. 23.55 UTC, moden timefasit 31.12 kl. 00.55.

Dette er overlappende vinduer i gjenbrukt TRAIN. Årsmodellene brukte
kun tidligere modne prefikser. [Datagrunnlag, tidsrammer, D1 og
indikatorer](NATIVE_M5_HYBRID_INPUTS_V1.md) og [tidligere resultater,
inkludert den separate halvårskontrollen](NATIVE_M5_HYBRID_RESULTS_V1.md)
er uendret. Nåværende 18 833 oppfølginger har en annen årsakse enn
de 9 644 i IRECHECK. Den gamle hybriden med regime ga U-loggtap
0,693142 mot 0,692839 for T1. Differansen +0,000303 hadde intervall
[−0,000280, +0,000939].

Vi gjenbrukte originale, låste prognoser. Åtte nye varianter ble
målt isolert. Ingen sammensatt vinner ble trent etter å ha sett tallene.
Forskjeller er forsøk minus kontroll. Lavere loggtap og Brier er bedre.
95 %-intervaller bruker de samme 10 000 parede fireukersuttrekkene innen
år. Hver av ti sammenligninger må også ha øvre ensidig 99,5-persentil
under null. Støtten for hovedtestene var tilstrekkelig. Det var ingen
påvist skade etter Holm-korreksjon i gruppene, men flere grupper hadde
for liten støtte. Krav til årsresultat, begge sider, vendinger og hele
fordelingen gjelder uansett. AVVIST er en beslutning om denne kandidaten.
Små statistiske forskjeller med intervaller over null er fortsatt usikre.

## 1. TS2Vec lærer nå direkte fra slutten av vinduet

**Behold kontrollen av gradient og påvirkning. Avvis videre trening av
de prøvde variantene.** Originalen la alltid minst én stolpe etter
overlappet. Ved to gjennomløp fikk t derfor null direkte gradient på
det kodede tidspunktet, men inngangen fikk indirekte gradient i utsnitt B
i 392 672 av 424 241 synlige tilfeller. Vi kan ikke si at originalen
ignorerte siste stolpe.

Den nye plasseringen ga direkte gradient på hver av de siste tolv
representasjonene i begge utsnitt ved alle 424 746 besøk med ett
gjennomløp. De samme prefiksene gir 849 492 besøk med to gjennomløp.
Hver synlige siste inngang fikk gradient i begge forsøk. Ved utbytting
av sju priskanaler på siste M5 endret U seg i 192 av 192 tester. I snitt
var endringen 0,520 prosentpoeng etter ett gjennomløp og 0,506 etter to.
Ved den separate endringen av oppsummeringen over 1, 12 og 96 stolper
ble påvirkningen 1,184 prosentpoeng. Større følsomhet ga ingen sikker
gevinst i retning.

Ved samme budsjett på to gjennomløp ga ny plassering 0,692864 mot
0,694274 med den gamle. Forskjellen −0,001410 hadde intervall
[−0,002573, −0,000321]. Den korrigerte øvre grensen var **+0,000018**.
Aktivitet forklarte 92,65 % av forbedringen i seksutfallsloggtapet,
U forklarte 2,26 %. Mot T1 var forskjellen i U **+0,000025**
[−0,000731, +0,000807], Brier +0,000012. I 2024 var U-loggtapet
0,692677 mot 0,692280 for T1. Ett ekstra gjennomløp med samme nye
plassering reduserte selvveiledet tap i alle tre prefikser. U-loggtapet
ble litt dårligere i 2024 enn med ett gjennomløp.

S0 er det samme tilfeldig initialiserte nettet med fryste vekter og
trent avlesning. S0 ga U-loggtap 0,692736 mot 0,694048 for opprinnelig
S og 0,692864 for den beste nye TS2Vec-varianten samlet. S0 mot T1
hadde i v1 differanse −0,000103 [−0,001107, +0,000865]. Aktivitets-Brier
var 0,219037 for S0, 0,201077 for to gjennomløp ved t og 0,191651 for T1.

## 2. MultiRocket og HYDRA taper informasjon ved komprimering

**Behold PCA64 som kontroll ved en eventuell ny studie av MultiRocket.
Avvis begge banker som oppgradering av T1.** Gjenlesing av opprinnelig
projeksjon ga største absoluttavvik 0 for begge banker på alle tre
trenings- og prognoseperioder. Ved 64 verdier beholdt MultiRocket
47,12–47,54 % av variansen i de skalerte TRAIN-feltene mot 2,96–3,00 %
før. HYDRA beholdt 52,88–54,47 % mot 12,70–12,73 %. Dette er andeler av
variasjonen i inngangsdataene.

MultiRocket forbedret U fra 0,694681 til 0,693215, differanse
−0,001466 [−0,002726, −0,000620]. Øvre korrigert grense −0,000253
var den eneste som passerte mot egen kontroll. U-Brier ble bedre med
0,000729. Dermed inneholder forbedringen et retningsbidrag. A forklarte
95,36 % av samlet loggtapsgevinst og U 2,82 %. Mot T1 var U-loggtapet
0,000376 høyere. De 567 ekstra riktige mot gammel MultiRocket besto av
655 flere ned og 88 færre opp. De 133 ekstra riktige oppfølgingene
besto av 497 flere beholdte fortsettelser og **364 færre vendinger**.

HYDRA forbedret U med 0,000852 mot sin kontroll, med øvre korrigert
grense +0,000623. U-loggtapet 0,693302 var 0,000463 høyere enn T1.
Opprinnelig R med begge banker var svakere i retning enn hver bank
for seg. Vi kombinerte ikke to nye projeksjoner i samme forsøk.

## 3. Observerbar variasjon i vekter ga ingen stabil merverdi

**Avvis de tolv regimegruppene.** Alle tre modellene ble brukt.
For 141 627 vurderinger i 2023–24 fikk T1, S og R i snitt henholdsvis
34,10 %, 33,25 % og 32,65 %. Ved betinging på entydig treff var
gjennomsnittlige bidrag 32,68 %, 33,83 % og 33,48 %. Ingen gren fikk
over 95 % av bidraget. Selv konstante vekter gir varierende bidrag til U
fordi grenene har ulike sannsynligheter for entydig treff.

Porten endret første side mot konstante vekter på 444 av 54 868
entydige treff. Den fikk 28 050 riktige mot 28 044, men tapte fem
oppfølginger mot konstant og endte 63 bak fortsettelse på 12 563.
U-loggtapet var 0,693090 mot 0,693093 for konstant og 0,693114
for lik vekting. Mot konstant var forskjellen −0,0000032
[−0,0000542, +0,0000416]. I 2024 var den +0,0000153.
Den opprinnelige kontinuerlige porten ga 0,693083 og T1 ga 0,692667
på aktive år. 2022 gir ingen uttelling for lært vekting.

## 4. Skjevheten mot nedgang skyldes i stor grad 0,5-grensen

**Avvis fritt konstantledd som løsning. Behold måling per side.**
Faktisk oppandel var 49,79 %. Historisk grunnrate var 48,67 % og T1
ga i snitt 48,85 % sannsynlighet for opp. Den harde avgjørelsen ga
derimot 29,12 % opp. Av 82 796 lå 43 948 over egen historisk grunnrate
og 24 114 over 0,5. Dette er en regnskapsmessig oppdeling av forskjellen.
Ingen ny terskel er valgt. En skjev andel harde valg betyr ikke at
sannsynlighetene har samme skjevhet.

Fritt U-konstantledd gjenskapte gjennomsnittet i hver tilpasning.
Senere falt andelen opp til 28,63 %. To ekstra riktige kom fra
204 flere ned og 202 færre opp. U-loggtapet ble 0,692843 mot 0,692839,
også svakere Brier. I 2024 var det 0,692255 mot 0,692280 med én ekstra
riktig. Kontrollens øvrige fire betingede prognoser ble gjenskapt eksakt.
Dette er varianten nærmest T1 samlet blant de nye hovedforsøkene.

## Rekkefølge, vendinger og avgrensning

På 4 374 observerte rekkefølger var T1 riktig 2 361 ganger, TS2Vec med
to gjennomløp ved t 2 232 ganger og ny MultiRocket 2 272 ganger.
327 samtidige treff har ingen kjent første side.
T1 fanget 4 148 vendinger og mistet 4 298 fortsettelser. Endepunktet
med ett gjennomløp fanget 4 244 og mistet 4 345. Med to gjennomløp
var tallene 4 167 og 4 298. Det er 19 flere vendinger ved like mange
tapte fortsettelser mot T1, men fremdeles 131 færre riktige enn
fortsettelse. Ved ny oppsummering ble netto −82. Da falt antallet
fangede vendinger til 3 739. Disse forskjellene er beskrivende.

Av de selvstendige variantene i sammenligningen var opprinnelig R
svakest i 2024 med U-loggtap 0,695755. Av de nye var det mxlong med
0,694281. Desember 2024 hadde 2 160 entydige treff. Opprinnelig S
var svakest med 0,697035, og mxlong var svakest av de nye med 0,693805.
Ingen ny DEV-vurdering er kvalifisert. Rangering i 2025 eller første
halvår 2026 er ukjent for disse variantene.

Den faste diagnostiske blandingen 50/50 av T1 og S0 ga 0,692338 i U
og 0,249597 i U-Brier. Seksutfallsloggtapet steg fra 0,934761 til
0,953143 og aktivitets-Brier fra 0,191651 til 0,197841. Forskjellen i U
i 2024 var bare −0,000012. Dette var en tilleggsanalyse uten egen
bekreftende intervalltest. Behold S0 som billig kontroll på gevinsten
av å kombinere prognoser. Det er uavklart om den kan gi stabil merverdi.

## Leveranse og begrensninger

80 fokuserte tester besto. Endepunktene ble også kontrollert med
syntetiske data. En negativ kontroll måtte sentrere sannsynligheten
for å skille klassefordeling fra sammenheng. Alle 12 lokale planer
ble brukt én gang, og kilde og sluttarkiv ble kontrollert for hver.
33 filer ble skrevet og gjenlest. Kontrollen omfattet 516 kildefiler,
6 644 medlemmer i kildearkivene og 153 i sluttarkivene, med gjentatte
medlemmer mellom arkiver. MXSCORE gjenberegnet masker og tap og
kontrollerte blokkintervallene. En separat gjennomgang av kvitteringene
bekreftet samsvar med v1 i måneds- og årsresultatene og 19 vurderinger
mot egen kontroll eller T1.

Kjøringene tok til sammen 7 996 sekunder i terminalkvitteringene,
eksklusive kvalifisering og venting. Den doble endepunktskjøringen
tok 3 470 sekunder mot 1 431 for kontrollen med to gjennomløp.
En ekstra ventekontroll av PowerShell ga 20 minutter unødig venting
før den ble fjernet. Prosjektets vakter og alle grenser ble beholdt.
Ingen ubrukt plan, automatisk videreføring eller gjenstart.
TEST er forseglet. Økonomisk verdi, utførelse og generalisering til en
urørt periode er ubevist.
