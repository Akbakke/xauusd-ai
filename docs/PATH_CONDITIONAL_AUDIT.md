# GX1 XAUUSD · Har prognosen retningsverdi utover tid og volatilitet?

**Beslutning 18. desember 2026. Stans skalering av de undersøkte signalene.**
Den fryste modellen ga litt lavere kvadratfeil for den fortegnede asymmetrien A enn INITIAL i begge perioder.
Fortegnet sviktet kontrollen i 2025. Etter forsinket inngang, spread og kostnader var
gjennomsnittet for asymmetrisignalet negativt på alle 287 målbare horisonter i begge perioder.
Sekvensmodellen valgte samme side som alltid LONG på hele fellesutvalget.

Resultatene gjelder 70 657 utstedelser i 2025 og 34 658 i januar–juni 2026.
Kompaktmodellens statistikk og vekter kommer fra 2021–2024. 2025 er brukt til validering,
første halvår 2026 er gjenbrukt utviklingsdata. Ingen av periodene gir uavhengig bekreftelse.
TEST fra 1. juli 2026 forble forseglet. Ingen trening, endring i modell, ordre eller handel.

[Forrige revisjon med feltregister, arkitektur og opprinnelig feilfordeling](PATH_FORECAST_AUDIT.md)
· [Tall per horisont](PATH_CONDITIONAL_LEADS.md)
· [Fem kontroller i kode](../gx1/audit/native_m5_historical_path_conditional_v1.py)
· [Oppfølging av tidspunkt](../gx1/audit/native_m5_historical_path_late_extreme_v1.py)

## 1. Retning ved sammenlignbar markedstid og volatilitet

U er høyeste observerte pris minus prisen ved utstedelse. D er utstedelsespris minus laveste
pris. Begge uttrykkes i basispunkter (bp) og kan være negative. W = U + D er bredden,
A = U − D er asymmetrien. En positiv A betyr større utslag oppover enn nedover.
Prisen ved slutten av horisonten kan likevel være lavere enn ved utstedelse.

Før fremtidige masker ble brukt, dannet vi disjunkte par fra ulike uker med samme
ukedag og femminuttersfelt i UTC, samme tidsforskyvning i New York og samme
observerte retning i siste M5-intervall, inkludert lik og ukjent. Innen hver gruppe valgte
vi de nærmeste ledige parene etter største relative loggavstand i ATR på M5 og H1.
Største tillatte forhold mellom høy og lav ATR var henholdsvis 1,10 og 1,25.
Den strengere delmengden krevde 1,05 og 1,10. Dette reduserer forskjeller i volatilitet.
Andre regimeforskjeller kan bestå. Begge rader måtte også ha lik planlagt åpningstid og
kjent utfall for det aktuelle målet. Ingen modell ble tilpasset parene.

For hvert par ble de to prognosene byttet. Gevinst i kvadratfeil er feilen etter bytte
minus opprinnelig feil, i gjennomsnitt per medlem. Den er lik produktet av forskjellen
mellom prognosene og forskjellen mellom fasitene. Positiv verdi betyr at riktig kobling
hjalp. For treff er gevinsten opprinnelig treffandel minus treffandel ved bytte.
Alle 288 horisonter teller likt etter gjennomsnitt innen hver horisont. Ved utelating
av en uke fjernes alle par som berører uken, uten å lage nye par. Spennene er
følsomhetsmål. Overlapp og felles markedsbevegelser gjør ordinære uavhengige
standardfeil misvisende.

| Måling på felles støtte | 2025 | Jan.–juni 2026 |
|---|---:|---:|
| Par før maskering | 19 122 | 6 579 |
| Andel av alle utstedelser i par | 54,13 % | 37,97 % |
| Par × horisont med kjent bane | 3 066 081 | 1 062 420 |
| Andel av kjente baneceller i par | 52,50 % | 37,27 % |
| Par × horisont med kjent sluttkurs | 4 699 127 | 1 603 618 |
| A-MSE ved konstant null, bp² | 6 361,24 | 14 579,05 |
| A-MSE for INITIAL, bp² | 6 360,20 | 14 571,29 |
| A-MSE for epoke 1, bp² | 6 350,06 | 14 510,74 |
| Reduksjon fra INITIAL | 0,159 % | 0,416 % |
| A-MSE-gevinst ved riktig kobling, bp² | +34,21 | +125,33 |
| Horisonter med positiv koblingsgevinst | 201/288 | 288/288 |
| Spenn uten én uke, bp² | +10,62 til +59,96 | +70,71 til +177,49 |
| Treff på A-fortegn, epoke 1 | 49,92 % | 49,91 % |
| Treff på A-fortegn, INITIAL | 49,69 % | 52,01 % |
| Treff på A-fortegn, alltid OPP | 52,86 % | 49,24 % |
| Treffgevinst ved riktig kobling, prosentpoeng | −0,25 | +2,68 |
| Spenn uten én uke, prosentpoeng | −0,84 til +0,26 | +0,73 til +3,45 |
| Treffgevinst i streng delmengde, prosentpoeng | +0,63 | +4,19 |
| A-fortegn mot faktisk sluttretning | 46,60 % | 48,91 % |
| Alltid OPP mot faktisk sluttretning | 57,22 % | 47,19 % |
| Sluttpris-MSE for epoke 1 / INITIAL, bp² | 5 458,50 / 5 406,42 | 12 818,12 / 12 730,31 |

INITIAL er en fryst referanse betinget på siste observerte M5-retning og beregnet på
treningsperioden. Kravet før oppskalering var gevinst i både A-MSE og fortegn mot bytte,
også med hver av 53 og 27 uker utelatt etter tur, positiv streng fortegnsgevinst og
lavere A-MSE enn både null og INITIAL i begge perioder. **2025 falt på fortegnet.**
At den strengere delmengden ga positivt utslag endrer ikke hovedtesten.
En god rangering innen et par er forenlig med svak treffandel dersom prognosene
ligger på feil side av null.

Som kausal breddereferanse brukte vi M5-ATR i bp multiplisert med kvadratroten
av antall planlagte åpne M5-intervaller. Referansen fikk W-MSE 2 930,15 og 7 273,50 bp².
Modellen fikk 2 503,42 og 8 630,12 bp². Det er 14,56 % bedre i 2025 og 18,65 %
svakere i 2026. INITIAL fikk 3 556,62 og 10 446,88 bp². Bredden har verdi mot
den enkleste historiske referansen, men fordelen mot kalender og ATR skifter fortegn.

## 2. Tre klokker gir ulike utfall

Alle endringer nedenfor har samme referansepris ved utstedelsen. D1 måler høy, lav og
siste pris for selve fremtidige D1-baren. Dette er et annet spørsmål enn D1-slutt mot
forrige D1-slutt. Ingen faktisk fremtidig dekning er brukt som input.

| Utfall | 2025 | Jan.–juni 2026 |
|---|---:|---:|
| Kjent bane ved 24 timer | 13 473 | 6 371 |
| Kjent sluttkurs ved 24 timer | 55 987 | 27 482 |
| Begge kjent samtidig ved 24 timer | 0 | 0 |
| 288 nye observerte M5 innen periodens slutt | 70 634 | 34 646 |
| Minste og median tid til 288 M5 | 25 t / 25 t | 25 t / 25 t |
| 288 observerte M5 uten hull etter ukekalenderen | 12 286 | 6 017 |
| Første helt fremtidige observerte D1 modnet | 70 646 | 34 635 |
| Første D1 også komplett etter ukekalenderen | 12 635 | 5 520 |
| Med søk videre til første komplette D1 | 70 094 | 34 083 |
| Median tid til den komplette D1-baren foreligger | 106 t 50 min | 115 t 50 min |
| Unike slike D1, alle med 276 M5 | 46 | 20 |
| D1 med 288 M5 | 0 | 0 |
| Ulikt A-fortegn, 24 t mot 288 observerte | 20,57 % | 24,39 % |
| Ulik sluttretning, 24 t mot 288 observerte | 5,90 % | 6,72 % |
| Ulik sluttretning, 288 observerte mot komplett D1 | 31,61 % | 31,87 % |

Den gjeldende kalenderen tar ut ukestengingen fra fredag kl. 17 til søndag kl. 18
i New York. Medianen for 288 observerte var 12 manglende intervaller i denne kalenderen.
Det alene avgjør ikke om fraværet skyldes åpningstider eller datatap. Uobserverte
ekstremer i slike hull er ukjente. De 46 og 20 komplette D1-barene sluttet bare på
mandager (15 og 7) eller fredager (31 og 13). På fredag var siste observerte M5-slutt
60 minutter før D1 var tilgjengelig. Søk videre hoppet over opptil 13 observerte dager.
Det gir kraftig utvalgsskjevhet og er kun en etterfølgende måling. Antall utstedelser
overdriver her hvor mange forskjellige D1-utfall som finnes.

## 3. Rekkefølge, tid og motbevegelse

En sikker topp først krever at øvre grense for motbevegelse før opp-ekstremen er
mindre enn D. Tilsvarende må den øvre grensen på nedsiden være mindre enn U for
sikker bunn først. Begge bevis ble kontrollert mot første kanoniske ekstrembar.
Ingen rekkefølge innen en M5-bar ble gjettet.

| Bane × horisont | 2025 | Jan.–juni 2026 |
|---|---:|---:|
| Kjente baner | 11 681 353 | 5 701 728 |
| Topp først / bunn først | 5 355 550 / 6 193 787 | 2 793 608 / 2 842 110 |
| Ukjent rekkefølge, inkludert samme bar | 132 016 | 66 010 |
| Herav samme bar | 131 780 | 65 982 |
| Hull med minst én observert bar / ingen bar | 8 649 979 / 17 884 | 4 270 995 / 8 781 |
| AUC for rekkefølge, epoke 1 / INITIAL | 0,5033 / 0,4988 | 0,4693 / 0,4995 |
| Brier for avledet ordensskår / INITIAL, lavere er bedre | 0,2626 / 0,2505 | 0,2627 / 0,2499 |
| MSE for øvre motbevegelse før topp, epoke 1 / INITIAL, bp² | 530,56 / 590,56 | 2 684,90 / 3 023,80 |
| Tilsvarende før bunn, bp² | 538,95 / 577,80 | 1 019,01 / 1 201,28 |

Vi rangerte med differansen mellom de to predikerte marginene i ordensbeviset.
For Brier brukte vi andelen av de positive marginene som tilhørte topp først, med
0,5 når begge manglet. Begge predikerte marginer var positive i henholdsvis
99,58 % og 99,92 % i snitt på sikkert klassifiserte baner. Forventningsverdier kan
opptre slik selv om en realisert bane bare kan ha én sikker rekkefølge.
Disse skårene er indirekte mål. Modellen har ingen egen kalibrert ordenssannsynlighet.

Det første positive utslaget kom i første bar i 97,57 % / 97,73 % av observerte
opp-/nedtreff i 2025 og 98,46 % / 98,46 % i 2026. Før sensur manglet observerte
opp-/nedtreff for 478/538 og 207/204 utstedelser. Prognosen slo aldri regelen
«første bar» på observert trefftid. Den øvre motbevegelsen ble likevel anslått bedre
i kvadratfeil på begge sider. Den ble undervurdert i 38,43 % / 37,26 % og
49,77 % / 49,35 % av tilfellene i snitt. En prognose for gjennomsnittlig øvre
motbevegelse er ingen tapsgrense.

### Etterkontroll av sene ekstremer

For hver av 287 horisonter fra ti minutter sammenlignet vi prognosen ved slutten
med prognosen ved halv tid avrundet ned til M5. En streng økning i den faktiske
ekstremen betyr at første forekomst var i siste halvdel. Begge halvdeler krevde
observerte barer og kjent bane. Første forekomst ved gjentatt identisk ekstrem beholdes.
De lagrede verdiene ga samme antall hendelser og AUC som kanoniske klokker for hver side og horisont.

| Rangering | 2025 | Jan.–juni 2026 |
|---|---:|---:|
| Ujustert AUC for sen topp / INITIAL | 0,5868 / 0,5025 | 0,5746 / 0,4994 |
| Ujustert AUC for sen bunn / INITIAL | 0,5477 / 0,5014 | 0,5004 / 0,4973 |
| Sammenlignbare par med ulikt topputfall, summert over horisonter | 1 311 401 | 427 010 |
| Riktig rangert sen topp / vekst i W | 48,37 % / 49,78 % | 51,39 % / 51,19 % |
| Sen topp uten én uke | 47,11–48,96 % | 49,07–54,32 % |
| Sen topp med strengere ATR-krav | 45,10 % | 49,06 % |
| Riktig rangert sen bunn / vekst i W | 51,50 % / 51,32 % | 50,09 % / 50,00 % |

Oppfølgingen ble bestemt etter funnet i den ujusterte AUC-en. Vi beholdt opprinnelige
par med lik planlagt tid ved begge målepunkter. Når bare ett medlem fikk en sen
ekstrem, skulle det ha størst prognostisert økning. Likt ga et halvt treff.
Den betingede rangeringen og vanlig AUC bruker ulike sammenligninger.
Kravet var over 50 % og bedre enn veksten i W i begge perioder, også etter utelating
av hver uke, samt over 50 % i streng delmengde. Toppene sviktet dette kravet.
Bunnene viste heller ingen stabil merverdi mot W. Grunnlaget for egen timingverdi
er dermed svakt selv om den ujusterte rangeringen av topper så lovende ut.

## 4. Sekvensmodell og kompaktmodell på samme fasit

Januar–mai og juni kommer fra samme SCI005-checkpoint (`da155b42`).
I juni er dette eksplisitt den fryste sammenligningsarmen. Utstedelsestid og
opprinnelig kilderad stemte nøyaktig. Kravet om full 24-timersmodning strengt før
månedsskiftet utelot 575 rader fra kompaktmodellens halvårsgrunnlag og 276 fra
det opprinnelige juniarkivet. De to frafallene tilhører forskjellige inngangsmengder.
28 335 + 5 748 ga 34 083 felles utstedelser og 8 391 027 kjente terminalceller.
Sluttretning bruker NED, LIKT og OPP med identisk observasjonsmaske. Juni hadde
samme fortegn og masker som den opprinnelige prisfasiten. Januar–mai gjenskapte
også den eldre kontrollen på fem horisonter med 131 851 kjente celler.

| Fryst prognose | Loggtap ↓ | Brier ↓ | Treff | Valgte OPP | Pris-MSE i juni, bp² ↓ |
|---|---:|---:|---:|---:|---:|
| INITIAL / persistens | 0,69556 | 0,50170 | 48,95 % | 97,39 % | 15 270,06 |
| Kompakt, rå epoke 1 | 0,70978 | 0,51537 | 44,85 % | 69,85 % | 15 367,84 |
| Sekvens SCI005 | 0,70562 | 0,51172 | 48,91 % | 100,00 % | 15 455,62 |

Sekvensmodellen har 0,00416 lavere loggtap enn rå epoke 1. Ved ukeutelating
varierte forskjellen kompakt minus sekvens fra −0,00292 til +0,00614.
INITIAL vant på begge sannsynlighetstap og på pris i juni. Den tidligere
kronologiske kalibreringen satte kompaktmodellens restbidrag til null for retning
og sluttpris. INITIAL representerer også denne referansen her.

Det fantes 9 815 904 prognoseceller før sluttkursmasken. SCI005s valg mellom OPP
og NED var identisk med alltid OPP i alle. Det utelukker at selve fortegnet
sorterte mellom de to sidene. Sannsynlighetene kan fremdeles variere.
Januar–mai mangler en sammenlignbar lagret prisprognose i bp. En lik
288-ledds MFE- og motbevegelsesprognose fra sekvensmodellen mangler også.
SCI005 hadde tilgang til trening gjennom 2025 og kompaktmodellen gjennom 2024.
Ulike data, beregningsbudsjetter og læringsmål gjør at vi ikke kan tilskrive
forskjellen til arkitekturen alene.

## 5. Hva gjenstår fra første mulige inngangspris?

Prognosene ble bundet før prislesing. Prosjektets M5-regel krever eksakt åpning
fem minutter etter utstedelsen. LONG kjøper på ask og måles på bid ved målbarens
slutt. SHORT selger på bid og måles på ask. Spread er dermed inkludert én gang.
Et mål fem minutter etter utstedelsen har ingen tid igjen. Ved ti minutter
gjenstår fem minutter. Manglende pris fører aldri til utfylling med neste kjente pris.
Dette er historiske kvoteringer med en fast beregningsforsinkelse. Faktisk fylling,
markedsdybde og slippage er uverifisert.

| Dekning | 2025 | Jan.–juni 2026 |
|---|---:|---:|
| Tillatte M5-prisrader | 70 922 | 34 934 |
| Utstedelser uten nøyaktig inngang | 523 | 254 |
| Kjente kombinasjoner av inngang og sluttkurs | 17 250 533 | 8 460 007 |
| Manglende sluttkurs etter kjent inngang, celler | 2 877 925 | 1 413 941 |
| Gjennomsnittlig inngangsspread, bp | 1,93 | 1,78 |

Sentralscenarioet bruker 4 bp per rundtur pluss årlig finansiering på
569 bp for LONG og 0 for SHORT, forholdsmessig over gjenværende sekunder.
Det er en hypotetisk belastning. Ingen historisk swap ble estimert.
Siste M5-bar som stenger på TEST-grensen ble utelatt før prisene ble lest inn.

### Gjennomsnitt per målemulighet

Alle 287 gjenværende horisonter veier likt. FLAT gir null, også ved uenighet.
«Enighet» krever likt fortegn i A og forskjellen mellom sannsynlighetene
for OPP og NED ved samme horisont. Tabellen viser bp per mulighet. Overlappende
målinger kan ikke summeres til en portefølje.

| Signal | 2025 midt | Etter spread | Netto | 2026 midt | Etter spread | Netto |
|---|---:|---:|---:|---:|---:|---:|
| A-fortegn | −2,96 | −4,90 | −9,13 | −2,71 | −4,49 | −8,65 |
| Rå sluttretning | +7,01 | +5,08 | +0,54 | −13,83 | −15,61 | −20,17 |
| Enighet | +2,03 | +0,95 | −1,50 | −8,27 | −9,12 | −11,05 |
| Alltid LONG | +9,37 | +7,44 | +2,66 | −2,76 | −4,54 | −9,32 |
| Alltid SHORT | −9,37 | −11,31 | −15,31 | +2,76 | +0,98 | −3,02 |
| FLAT | 0 | 0 | 0 | 0 | 0 | 0 |

A tapte allerede målt på midtpris i begge perioder. Rå sluttretning ga positivt
gjennomsnitt i 2025, men slo LONG på 0 av 287 horisonter det året.
Enighet avsto på 44,41 % og 55,46 % av mulighetene. Absolutt midtprisbevegelse
på avståtte muligheter var i snitt 49,46 og 74,97 bp. Dette sier ingenting om
hvilken side som var forutsigbar. Selv ved 2 bp rundtur ville enighet ha gitt
omtrent −0,39 og −10,16 bp per mulighet med samme finansiering.

På de 34 083 felles utstedelsene i 2026 manglet 250 eksakt inngang.
8 303 258 kombinasjoner kunne måles. Netto ble −22,01 bp for rå kompakt,
−10,92 for INITIAL og −10,94 for både sekvens og LONG. Forskjellene fra
hele halvårsgrunnlaget skyldes hvilke utstedelser som inngår.

### Sammenhengende posisjonsregnskap

Separat fra horisontmålingen fikk hvert av de 288 fryste fortegnene én stemme
per utstedelse, også femminuttersprognosen. Denne regelen var bundet før kjøringen.
Fortegnet på summen avgjør ønsket posisjon. Null stemmeoverskudd gir FLAT.
Enighet beregnes per horisont før summering. Ved manglende åpning beholdes
eksisterende posisjon. Prosjektets P0-regnskap skifter bare på endret signal
uten fast stopptap eller tidsutgang. Periodene vurderes hver for seg. Åpne
posisjoner verdsettes på siste tilgjengelige M5-åpning med full utgangsreserve.
Beløpene er additive bp ved fast nominell størrelse. Regnskapet simulerer
ikke tvangslikvidering eller kapitalbegrensning og kan vise tap over 10 000 bp.

| Periode og regel | Åpninger | HOLD | Vendinger | Slutt | Etter spread, bp | Netto, bp |
|---|---:|---:|---:|---|---:|---:|
| 2025 A | 2 356 | 67 730 | 2 307 | SHORT | −6 508 | −16 085 |
| 2025 sluttretning | 1 795 | 68 298 | 1 753 | SHORT | −1 211 | −8 816 |
| 2025 enighet | 4 476 | 60 005 | 1 197 | SHORT | −9 310 | −27 468 |
| 2025 LONG | 1 | 70 133 | 0 | LONG | +6 440 | +5 869 |
| 2025 SHORT | 1 | 70 133 | 0 | SHORT | −6 452 | −6 456 |
| 2026 A | 1 547 | 32 835 | 1 526 | SHORT | −3 396 | −9 635 |
| 2026 sluttretning | 992 | 33 395 | 974 | LONG | −3 356 | −7 541 |
| 2026 enighet | 2 910 | 27 718 | 699 | LONG | −4 990 | −16 744 |
| 2026 LONG | 1 | 34 403 | 0 | LONG | −755 | −1 040 |
| 2026 SHORT | 1 | 34 403 | 0 | SHORT | +750 | +746 |

FLAT hadde ingen åpninger eller resultat. Enighet ga likevel eksponering
i 92,15 % og 89,95 % av tiden. Mange avståtte enkeltprognoser gir dermed
ingen garanti for lav eksponering. I 2025 ga den rå sluttregelen +2 487 bp
før spread, −1 211 etter spread, deretter 7 180 bp i rundturkostnader
og 425 bp i finansiering. Både hyppige skift og selve retningen må forbedres.
En uavhengig kontroll avstemte alle 4 879 regel- og horisontkombinasjoner og
68 scenarioresultater. A, sluttretning og enighet tapte også i regnskapet ved
2 bp, 8 bp og 4 bp med finansiering på begge sider.

## Beslutning og grenser

1. **Stopp disse beslutningsreglene.** Det er ikke grunnlag for en større treningsserie,
   valg av en vinnende horisont eller overgang til handel. Behold alltid LONG, FLAT,
   persistens og volatilitet med forventet åpningstid som referanser.
2. **Avklar kalenderen før nye mål bygges.** Kvalifiser en kilde for åpningstider som
   faktisk var kjent ved hvert prognosetidspunkt. Mål forventet åpningstid separat
   fra observerte hull og ukjent dekning. Ikke gjør fremtidig fullstendighet til input.
3. **Spesifiser et eget læringsmål bare dersom kalender og gjennomførbarhet holder.**
   Skill sannsynligheten for sikker rekkefølge, tid med sensur og motbevegelse fra
   nivåene på U og D. En endret modell trenger ny INITIAL og mekanikkontroll.
   En senere arkitektursammenligning må også binde identisk treningsperiode og budsjett.
4. **Behold kostnadsprøven.** En kandidat må gi positiv inkrementell verdi fra første
   tilgjengelige pris mot å stå utenfor, beholde posisjonen og holde LONG.
   Uavhengig bekreftelse er fortsatt nødvendig. Ingen endring i TEST-tilgang følger.

## Sporbarhet

| Engangsplan | Utfall | Tid | RESULT / TERMINAL / FINAL, SHA-prefiks |
|---|---|---:|---|
| M5_HISTORICAL_PATH_CONDITIONAL_20261218_001 | Avbrutt og lukket | 113,07 s | Ingen / 34f60ed7 / dbee8122 |
| M5_HISTORICAL_PATH_CONDITIONAL_20261218_002 | Fullført | 170,81 s | d3599493 / 7c0747a2 / f762e59f |
| M5_HISTORICAL_PATH_LATE_EXTREME_20261218_001 | Fullført | 28,49 s | d273d524 / 1b101c96 / 2751e3f6 |

Den første planen stoppet da oppsummeringen av tidspunkt blandet skalarer og
nestede sidetabeller. Vi skilte dem, testet serialisering og bandt en ny plan
til samme hypotese, datakilder, terskler og stoppregel. Begge års første resultater
måtte samsvare eksakt med den arkiverte loggen. Den avbrutte planen ble aldri
startet igjen. Alle tre er forbrukt. Kilde- og sluttarkivene ble lest tilbake og
hashkontrollert lokalt. De er på samme disk.

Tolv fokuserte syntetiske tester for hovedkontrollen, tre for oppfølgingen og
ni tidligere dekomponeringstester besto. De fryste prognosene gjenskapte alle
publiserte feil og loggtap for begge perioder. Ingen optimizeroppdateringer eller
endringer i modellvekter. Kun native M5 og eksisterende lukkede tidsrammer. Ingen
M1, TEST, GC-aktivering, brokerkontakt eller endring i de åtte familiene og D1-konteksten.
