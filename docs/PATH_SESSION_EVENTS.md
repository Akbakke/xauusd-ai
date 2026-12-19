# GX1 XAUUSD · Markedspauser, hendelsesmål og krav til oppskalering

## Ti prioriteringer for neste GX1-modell

**Langsiktig mål**

På hvert ferdig M5-tidspunkt skal GX1 skille forventet størrelse, retning, første side, tid og motbevegelse på alle 288 horisonter. Behold alle åtte fagfamilier og lukket M15/H1/H4/D1 med egen D1-kontekst. Krev verdi på senere, uavhengige observasjoner og positiv merverdi etter kostnader mot FLAT, HOLD, LONG og å fortsette eksisterende posisjon før oppskalering. Bevar muligheten til å avstå. Det finnes ingen fast holdetid eller tapsgrense i dette målet.

## Første treff fra neste sluttkurs

**Hva endret seg?** Den gamle analysen valgte ut rader der det første utslaget kom senere enn fem minutter. Den avgjørelsen krevde fasit fra fremtiden. Nå beholder vi alle utstedelser og måler utslaget fra den eksakte M5-sluttkursen fem minutter senere. Den kursen brukes bare i fasiten. Prognosen utstedes på opprinnelig tidspunkt. Dette er en prisreferanse, uten noen antakelse om fyll til den kursen.

Vi beholder den opprinnelige, lukkede M5-ATR14 og terskelen på 0,5 ATR. Første mulige treff er ved +10 minutter. Begge terskler i samme M5 får egen klasse. Avstanden til motsatt ytterpunkt før treffet har en nedre og en øvre grense. Hvis en pris mangler i en planlagt åpen bar, stopper observasjonen der. Tidligere kjente treff står ved lag. Et manglende anker gir ingen eksponering. En deklarert stengt bar gir ingen ekstra risiko. Ved +5 er bare referansen etablert.

### Hva de faktiske radene viser

| Periode | Utstedelser | Opp først | Ned først | Samme M5 | Ingen ved 24 t | Ukjent ved 24 t | Herav uten anker |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TRAIN 2021–2024 | 283 363 | 130 279 | 130 304 | 19 622 | 67 | 3 091 | 1 051 |
| DEV 2025 | 70 657 | 32 574 | 32 364 | 4 998 | 17 | 704 | 267 |
| DEV jan–jun 2026 | 34 658 | 15 877 | 16 099 | 2 299 | 11 | 372 | 127 |

På alle TRAIN-radene ga den fysiske kilden identiske bitmønstre for de 2 947 kompakte inndataene. De samme radene ga lukkede sekvenser for M5, M15, H1, H4 og D1 på henholdsvis 16, 64, 96, 96 og 252 barer, samt 96 signalsteg. Alle åtte familier og fire egne D1-felt er bevart. Ved normalisering av elleve felt ble 67 og 8 uobserverte verdier utelatt fra de to berørte feltene. Vi kontrollerte den opprinnelige fasiten uten forskyvning mot separat beregning ved starten, midten og slutten av hvert år, 768 rader per år. Disse kontrollene ble gjort før trening. [Gjeldende overlevering](../CURRENT_HANDOVER.md) skiller den senere parvise treningen fra kontrollen av starttilstanden.

### Hvorfor dele parametere over tid?

Et kjent første treff blir stående i den kumulative fasiten på senere horisonter. Det gir bare ett observert treff. I TRAIN hadde **29 av 287** mulige tidssteg noen gjenværende observasjoner under risiko. Bare 16 hadde treff i begge retninger, og ni hadde alle fire utfall. For eksempel gjenstod 143 åpne observasjoner under risiko ved +60 minutter og én ved +150. Alle 258 senere tidssteg manglet direkte observasjoner.

| Minutter fra utstedelse | Fortsatt uten treff | Nytt treff opp | Nytt treff ned | Nytt dobbeltreff |
| --- | ---: | ---: | ---: | ---: |
| 10 | 78 873 | 92 830 | 92 741 | 16 822 |
| 15 | 27 119 | 24 562 | 24 495 | 2 229 |
| 30 | 2 545 | 1 214 | 1 299 | 44 |
| 60 | 89 | 24 | 30 | 0 |
| 150 | 0 | 0 | 1 | 0 |

Startfordelingen bygger på 408 248 observerte, åpne risikosteg i TRAIN. I rekkefølgen over var antallene 128 043, 130 279, 130 304 og 19 622. Hvert steg gir en kategorisk logaritmisk feil fram til og med første treff, eventuelt siste observerte steg. Summen deles på 256, også for korte sluttbatcher. Kumulativ logaritmisk feil og Brier-skår rapporteres separat for de kjente utfallene ved hver horisont.

Den første utgaven hadde 287 separate sett med koeffisienter. Uten observasjoner kan 258 av settene aldri få et direkte læringssignal. I `native_m5_first_passage_shared_time_v1` kombineres to sett for hvert utfall. Når j teller femminutterssteg fra referansen, har det første settet vekt 1/j og det andre 1 − 1/j. Denne enkle tidsformen er en designantakelse. Den bevarer de 287 prognosene og reduserer antall parametere i utgangslaget fra 148 092 til 1 032. Modellen lagrer støtte per steg. Sene estimater er ekstrapolering.

Alle 1 032 koeffisienter fikk en gradient ulik null i minst én batch hvert år. Starten gir samme sannsynligheter, tellinger og skårer som den opprinnelige fordelingen. De nye utgangsvektene starter på null, så gradienten videre inn i det felles skjulte laget er null på dette steget. Vi har ikke vist at modellen har lært å bruke indikatorene. En ny prosess gjenskapte modelltilstand, tilfeldig generator, prognoser og gradienter på alle 1 109 batcher. Ingen vekter ble oppdatert.

### Kontroll av det gamle retningssignalet

Her bruker vi fortegnet til den tidligere modellens asymmetri A. Referansene er siste kjente, ikke-null endring mellom tilstøtende M5-sluttkurser og alltid opp. Alle tre skåres på samme rader med kjent første side og tilgjengelig siste retning. Hver celle er ett prognosetidspunkt på én horisont. De samme hendelsene inngår mange ganger. Horisontene er derfor avhengige.

| Gjenbrukt DEV | Sammenlignbare celler | A | Siste retning | Alltid opp | A slo begge |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2025 | 18 522 172 | 49,832 % | 49,286 % | 50,164 % | 0 av 287 |
| Jan–jun 2026 | 9 125 946 | 50,008 % | 49,153 % | 49,680 % | 268 av 287 |

Ved 24 timer alene var A svakere enn alltid opp i begge perioder. På de felles radene traff A 32 250 av 64 635 i 2025 og 15 739 av 31 847 i neste periode. Resultatene gir ingen stabil fordel og ingen måling av nettoprofitt. Den nye, utrente startfordelingen ble skåret separat før tidsdelingen. I denne startkontrollen ble ingen DEV-rader lest på nytt for den delte modellen. Senere fryst evaluering etter trening har egen plan og egne kvitteringer.

### Hvor mange epoker er gjennomført?

De seks kontrollpunktene 1, 2, 4, 8, 16 og 30 gjaldt den tidligere kompakte prisbanemodellen. Alle fire feilene måtte synke på 2025-data før neste kontrollpunkt. Sluttprisfeilen steg fra 1,714594 til 1,719642 og retningsfeilen fra 0,689544 til 0,690448. Derfor stoppet den etter én epoke. 30 var øvre grense i den forbrukte planen. Ingen epoke er godkjent for den nye funksjonen.

| Kjøring | Rader | Batchstørrelse | Besøkte batcher per gjennomgang | Treningsepoker | Vektoppdateringer |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tidligere kompakt prisbane | 283 363 | 256 | 1 109 | 1 | 1 109 |
| Tidligere sekvensmodell SCI005 | 354 550 | 96 | 3 694 | 1 | 3 694 |
| Delt startmodell for første treff | 283 363 | 256 | 1 109 | 0 | 0 |

**Kontroll før en sammenligning.** Like budsjettfelt kunne tidligere gi godkjenning av motstridende syntetiske opplysninger. Nå regnes batchene separat for hvert delvindu. De fire TRAIN-årene gir 277 + 277 + 277 + 278 besøk. Én sammenslått opptelling ville gitt 1 107. Sammenligningen krever samme rekkefølge, samme delvinduer og samme utelatte batcher uten observerte utfall. Ved faste gjennomganger gir hver støttet batch én oppdatering. Faktisk antall epoker og oppdateringer må stemme med denne opptellingen. En beregnet gradient alene teller aldri som en oppdatering.

[Kontrollen for sammenlignbarhet](../gx1/contracts/native_m5_event_probability_v1.py) verifiserer konsistens i mottatte opplysninger. Kalleren må autentisere kildene. [Den historiske kontrollen](../gx1/audit/native_m5_historical_path_event_gates_v1.py) leser de bundne kvitteringene. Hver modell krever en egen treningskvittering som er forskjellig fra kontrollene av starttilstand og mekanikk. Dette gir ingen treningsadgang.

### Gjenbruk og neste bevis

Kontrollen av GC beskriver hvordan 1 215 par av verdier og observasjonsmasker samt fem delte masker kan legges til uten de 57 eksterne feltene og uten å bytte D1-kilde. Dette er kontroll av feltkartet. Ingen GC-data ble tatt inn. Kun åtte av de planlagte 26 månedene fra mai 2024 til juni 2026 faller i dagens TRAIN. Effekten av GC kan ikke isoleres fra disse forsøkene.

Ved en separat godkjent sammenligning må kompakt og sekvens bruke samme opprinnelige rader, referansetid, risikoforløp, statistikkgrunnlag, budsjett og oppdateringstall. Bind utvalgsregler og referanser før start. Rapportér skår på observerte forløp og per horisont, vis manglende støtte, mål utvikling mot den frosne startfordelingen og hold senere urørt bekreftelse separat. Ingen ny terskel eller tidshorisont skal velges ut fra tabellen.

[Modell og sannsynligheter](../gx1/models/native_m5_first_passage_risk_v1.py) · [Kontroll av startmodell og gjenoppretting](../gx1/audit/native_m5_first_passage_initial_v1.py) · [Prisfasit](../gx1/audit/native_m5_first_side_diagnostic_v1.py)

### Kontroller på 3090

Planene er engangsplaner og er forbrukt. Tabellen viser forkortede SHA-256-verdier. Full binding til kilde, plan, resultat og lokale arkiver ligger i NEXT_RUN_POLICY.json. Alle fire kjøringene brukte én numerisk tråd, 12 GiB minnegrense, 512 MiB vekslingsminne og null oppdateringer. TEST forble forseglet.

| Kontroll | Kilde i Git | TERMINAL | RESULT | FINAL | Sekunder |
| --- | --- | --- | --- | --- | ---: |
| Opprinnelig INITIAL | 6467d3188f2c | 1d9f78b8a020 | edbc41d64126 | d0369643d2c1 | 189,39 |
| Gjenoppretting og DEV | 6467d3188f2c | 3794d1be7f1d | a03f39e272e8 | ff43d7c6684b | 164,49 |
| Delt INITIAL | d6e34257b4c9 | 9fac966fc3a8 | f40b906a8604 | 5f856cfab8b9 | 106,24 |
| Delt gjenoppretting | d6e34257b4c9 | 73784b1c73f9 | e742a0997b2f | 9674afbee993 | 106,72 |

## Tidligere parvis kontroll med opprinnelig referansepris

Å åpne motsatt vei ga mindre enn å lukke i alle 24 kostnadssammenligningene. I etterutvalget der det første treffet kom senere enn fem minutter, var det like bra eller bedre å gjette OPP hver gang. Bredden slo ATR på 251 av 288 horisonter i 2025 og på null i januar–juni 2026. Ingen stabil fordel er påvist.

Samme 70 657 prognoser i 2025 og 34 658 i januar–juni 2026 som i forrige kontroll. Disse periodene er gjenbrukte utviklingsdata. Prognosene kommer fra den opprinnelige kompaktmodellen etter én epoke. Modellens tilstand, alle opprinnelige skårer som brukes ved gjenavspilling og alle signalhashene måtte stemme. Vi valgte ingen ny modell, horisont, terskel eller handelsregel.

### 1 og 2. Kalender og prisbanefasit

Alle sju prisstørrelser ble rekonstruert på 288 horisonter. Alle kjente float32-verdier og alle ukjente posisjoner stemte med arkivet under gjeldende ukekalender. I en separat følsomhetsberegning regner vi hele femminuttersintervaller mellom kl. 17 og 18 mandag–torsdag i New York som planlagt pause. Vi beholder observerte barer, gjenåpningen og kravet om eksakt sluttkurs. Ingen priser fylles inn. Et døgn følger veggklokken og blir ikke forlenget til 288 observerte barer.

| Periode | Min | Bane uke | Bane med pause | Slutt begge | Felles uke | Felles med pause |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025 | 5 | 70 390 | 70 390 | 70 390 | 70 390 | 70 390 |
| 2025 | 60 | 68 070 | 70 259 | 67 566 | 67 531 | 67 531 |
| 2025 | 240 | 60 542 | 70 024 | 65 499 | 58 239 | 65 333 |
| 2025 | 720 | 40 533 | 68 926 | 60 418 | 33 526 | 59 531 |
| 2025 | 1 440 | 13 473 | 67 691 | 55 987 | 0 | 54 218 |
| Jan–jun 2026 | 5 | 34 531 | 34 531 | 34 531 | 34 531 | 34 531 |
| Jan–jun 2026 | 60 | 33 398 | 34 476 | 33 143 | 33 134 | 33 134 |
| Jan–jun 2026 | 240 | 29 690 | 34 358 | 32 118 | 28 563 | 32 055 |
| Jan–jun 2026 | 720 | 19 802 | 33 782 | 29 624 | 16 467 | 29 271 |
| Jan–jun 2026 | 1 440 | 6 371 | 33 068 | 27 482 | 0 | 26 697 |

Ny kontroll krever en uavhengig fastlåst kildeversjon for XAU_USD, OANDA practice, prisgrunnlag MBA, tidsstempler, tidssone og gyldighetsperiode. Publikasjonen må være mottatt før første utstedelse og gyldig gjennom siste horisont. Ingen slik versjon er bundet. Tidsmasken er derfor uendret. Dagens åpningstider og etterfølgende observasjoner kvalifiserer ikke som historiske bevis.

### 3 og 7. Størrelse, asymmetri og sluttpris mot enkle referanser

W = U + D er bredde. A = U − D er forskjellen mellom største signerte opp- og nedside. Sammenligningene viser gjennomsnittlig kvadratfeil i bp² på hele den observerbare støtten for hvert mål. Hver horisont teller likt. Referansen for W er kjent M5-ATR i bp ganger kvadratroten av antall planlagte åpne M5-intervaller. Nullreferansene gjelder A og sluttendringen. Kolonnen til høyre teller horisonter der modellen slo ATR. Det tidligere utvalget med par på tid, volatilitet og retning har andre rader. Sluttreferansen i denne tabellen antar uendret pris, mens opprinnelig INITIAL brukte betingede middelverdier.

| Periode | W | ATR | A | A lik null | Slutt | Uendret | W vinner av 288 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025 | 3 318,41 | 3 546,12 | 7 651,57 | 7 788,53 | 6 478,14 | 6 503,00 | 251 |
| Jan–jun 2026 | 21 531,96 | 11 419,57 | 27 641,89 | 29 187,63 | 19 535,02 | 19 202,08 | 0 |

Modellens breddefeil var 6,42 % lavere enn ATR i 2025 og 88,55 % høyere i neste periode. I 2025 hadde modellen 2 209 negative bredder blant 11 681 353 kjente baner. Den tidligere tellingen på 7 008 gjaldt alle utstedte prognoser, også dem som manglet fasit. Vi har ikke klippet bort ugyldige prognoser.

### 4. Første side og tidspunkt

Første treff gjelder et utslag på minst 0,5 ATR fra utstedelsens sluttkurs. Modellen får ingen fremtidig fasit som input. En kjent første side beholdes hvis et senere hull oppstår. To treff i samme M5 gir ukjent intern rekkefølge. «Ingen» krever at hele risikoperioden er kjent. Hver rad viser kumulative antall frem til angitt klokketid.

| Periode | Min | Opp først | Ned først | Samme M5 | Ingen | Ukjent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025 | 5 | 23 725 | 23 716 | 4 080 | 18 869 | 267 |
| 2025 | 60 | 32 742 | 32 610 | 4 853 | 26 | 426 |
| 2025 | 240 | 32 745 | 32 617 | 4 853 | 13 | 429 |
| 2025 | 720 | 32 745 | 32 617 | 4 853 | 13 | 429 |
| 2025 | 1 440 | 32 745 | 32 617 | 4 853 | 13 | 429 |
| Jan–jun 2026 | 5 | 11 436 | 11 677 | 1 827 | 9 591 | 127 |
| Jan–jun 2026 | 60 | 15 989 | 16 207 | 2 220 | 10 | 232 |
| Jan–jun 2026 | 240 | 15 989 | 16 208 | 2 220 | 9 | 232 |
| Jan–jun 2026 | 720 | 15 989 | 16 208 | 2 220 | 9 | 232 |
| Jan–jun 2026 | 1 440 | 15 989 | 16 208 | 2 220 | 9 | 232 |

Treffsikkerheten nedenfor gjelder identifisert rekkefølge med kjent, ikke-null endring i siste to tilstøtende M5-sluttkurser. Alle metoder bruker identiske rader. «Etter 5 min» beskriver tilfeller der første treff kom senere enn første bar. Dette kan bare avgjøres i ettertid. «Alle» i horisontkolonnen summerer overlappende prognoseceller. Radene er avhengige. A er en eksisterende prognose for asymmetri, uten kalibrert sannsynlighet for første side.

| Periode | Horisont | Trefftid | Celler | Fortegn A | Siste retning | LONG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025 | Alle | Alle | 18 712 024 | 49,89 % | 49,96 % | 50,10 % |
| 2025 | 24 t | Alle | 65 067 | 50,00 % | 49,96 % | 50,10 % |
| 2025 | Alle | Etter 5 min | 5 117 848 | 49,34 % | 48,07 % | 50,32 % |
| 2025 | 24 t | Etter 5 min | 17 865 | 49,49 % | 48,07 % | 50,32 % |
| Jan–jun 2026 | Alle | Alle | 9 224 547 | 49,89 % | 49,43 % | 49,68 % |
| Jan–jun 2026 | 24 t | Alle | 32 077 | 49,57 % | 49,43 % | 49,68 % |
| Jan–jun 2026 | Alle | Etter 5 min | 2 600 259 | 49,48 % | 47,85 % | 50,14 % |
| Jan–jun 2026 | 24 t | Etter 5 min | 9 076 | 49,43 % | 47,85 % | 50,14 % |

Av alle entydige førstetreff innen 24 timer kom 72,58 % i 2025 og 71,79 % i første halvår 2026 allerede i første M5. For senere treff slo A referansen som alltid gjetter OPP på 0 av 287 horisonter i begge perioder. For alle trefftidspunkter samlet slo A både siste retning og OPP-referansen på 0 horisonter i 2025 og 214 i neste periode. Dette er ingen stabil forbedring.

### 5. Motbevegelse før treff på siden A peker mot

Hvis vi bare målte siden som traff først, ville motbevegelsen per definisjon være under terskelen. Derfor følger vi også **siden prognosen valgte**, selv når den traff som nummer to eller samtidig. Antall under, overlappende og minst 0,5 ATR samt gjennomsnittlige grenser gjelder de som traff. Ingen treff, sensurering og nullprognose vises separat. Grensene er mulige utfall innenfor en bar og er ikke konfidensintervaller.

| Periode | Min | Traff | Traff ikke | Ukjent | A = 0 | Under | Overlapper | Minst | Snitt i ATR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025 | 60 | 55 505 | 14 011 | 1 141 | 0 | 32 567 | 4 852 | 18 086 | 0,450–0,596 |
| 2025 | 240 | 61 722 | 6 338 | 2 597 | 0 | 32 597 | 4 853 | 24 272 | 0,728–0,859 |
| 2025 | 1 440 | 64 141 | 1 153 | 5 363 | 0 | 32 681 | 4 853 | 26 607 | 0,959–1,086 |
| Jan–jun 2026 | 60 | 27 718 | 6 383 | 557 | 0 | 16 184 | 2 218 | 9 316 | 0,448–0,586 |
| Jan–jun 2026 | 240 | 30 682 | 2 804 | 1 172 | 0 | 16 211 | 2 218 | 12 253 | 0,693–0,818 |
| Jan–jun 2026 | 1 440 | 31 435 | 585 | 2 638 | 0 | 15 965 | 2 218 | 13 252 | 0,918–1,040 |

### 6. Holde, lukke eller snu på de samme radene

På hver opprinnelige vending måles de tre valgene fra eksakt utførbar bid/ask etter fem minutter til neste faktiske endring eller sluttmerket. HOLD bruker opprinnelig inngangsgrunnlag. Ved lukking er posisjonen ute av markedet. Tidligere reservert lukking telles én gang. Ny side betaler egen spread, gebyr og finansiering. Kontrollen krever at de to delbidragene summerer til hele forskjellen mellom å snu og å holde. Alle 24 opprinnelige summer er gjenskapt. Faktiske overganger til FLAT er holdt utenfor disse vendingsradene.

Tabellen bruker 4 bp tur-retur og opprinnelig finansiering. A bruker flertallet av de 288 asymmetriprognosene. Terminal bruker sluttretning, og enighet krever samsvar på hver enkelt horisont før stemmene summeres. Summer i basispunkter er lokale differanser og kan ikke leses som kontoavkastning eller en selvstendig strategi. «Lukking vant» gjelder mot videreføring. «Ny side vant» gjelder mot å ha lukket.

| Periode | Signal | Vendinger | Lukke − holde | Snu − lukke | Snu − holde | Lukking vant | Ny side vant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025 | A | 2 307 | −1 485,7 | −15 817,4 | −17 303,1 | 40,23 % | 14,43 % |
| 2025 | Sluttretning | 1 753 | 2 581,7 | −8 568,9 | −5 987,1 | 51,28 % | 26,07 % |
| 2025 | Enighet | 1 197 | −551,1 | −7 982,1 | −8 533,2 | 44,86 % | 17,96 % |
| Jan–jun 2026 | A | 1 526 | −401,3 | −9 219,7 | −9 621,0 | 41,61 % | 20,31 % |
| Jan–jun 2026 | Sluttretning | 974 | −1 361,6 | −7 369,0 | −8 730,6 | 46,61 % | 30,29 % |
| Jan–jun 2026 | Enighet | 699 | −338,8 | −4 376,5 | −4 715,3 | 41,20 % | 23,61 % |

I de 24 kombinasjonene var samlet lukking bedre enn videreføring i **4/24**, ny side bedre enn lukking i **0/24**, og vending bedre enn videreføring i **0/24**. De fire kostnadsvariantene bruker de samme utgangsradene. De er ikke uavhengige forsøk.

På de seks kombinasjonene av signal og periode tapte den nye siden etter bid/ask allerede før øvrige gebyrer og finansiering. På A sto den nye siden for 91,4 % og 95,8 % av det samlede tapet ved vending relativt til videreføring i sentralt scenario. De tidligere 20 av 24 positive lukkesammenligningene gjelder de separate radene der signalet faktisk gikk til FLAT. De kan ikke brukes som estimat for lukking på vendingsradene.

### 8 og 9. Sammenlignbare modeller og GC

Kompakt og sekvens har fortsatt ulik treningsslutt, ulike rader, mål, batcher og oppdateringstall. Kontrollen krever felles tidsakse, kalender, inndata, støtte, referanser og budsjetter, samt egen INITIAL og mekanikk for hver funksjon. Begge tidsgrenser kontrolleres selv om motparten mangler metadata. Ingen arkitekturvinner er kåret.

Full GC legger 57 eksterne felt oppå den tekniske sammenligningen og endrer kilden for fire D1-felt. Kildekontrollen krever nå samme tekniske grunnlag og arkitektur i begge armer, med bare GC av/på. Den krever også riktig katalog, kontraktsrullering, basis og faktisk tidsriktig modellkonsum på felles rader i alle 26 månedene. Dette er krav til dokumentasjonen. Ingen slik parvis effekt er målt. GC er fortsatt utsatt.

### 10. Git og etterprøvbarhet

Lokal Git-pakking på 3090 reduserte den fysiske objektlagringen på ext4 fra 1 033 912 til 182 004 KiB. Alle 77 963 distinkte objekt-ID-er, alle referanser og de daværende 5 181 commitene i grenens historikk ble bevart. Kun verifiserte løse duplikater ble fjernet. Ingen endring i DATA/RUNS fra oppryddingen. En eldre lokal reflog-peker til 02dcf788 fra omstartsgjenopprettingen 18. november kan ikke løses. GitHub fant heller ingen commit på den adressen. Grenens gjenopprettede a2ee53d6 finnes. Full Git-kontroll uten reflog besto. Den gamle loggen er bevart.

Kilde `3879183638f0`, plan `224478b0ff5d`, SOURCE `af9dea5ab843`, TERMINAL `679ffa4db63e`, RESULT `7c0f861c65b7`, FINAL `e79f739567bc`. Kjøretid 164,25 s. Alle horisonter og kostnadsvarianter er bundet i RESULT på 3090. Kildefil og sluttarkiv ligger på samme fysiske disk.

[Parvis måling](../gx1/audit/native_m5_historical_path_paired_v1.py) · [Første treff](../gx1/audit/native_m5_first_side_diagnostic_v1.py) · [Kalender](../gx1/audit/native_m5_historical_path_session_v1.py) · [Sammenligningskrav](../gx1/contracts/native_m5_event_probability_v1.py)

---

## Tidligere måling av markedspause og separate hendelsesmål

**18. desember 2026. Den faste timen uten M5-barer er en sesjonspause i den undersøkte XAU_USD-strømmen.**
Den følger New York gjennom sommertid og vintertid. Den mangler allerede i de arkiverte svarene fra OANDA.
Ingen tidsstempler gikk tapt i GX1 fra mottatt svar til årsfil eller fra hovedklokken til modellens tillatte M5-tidsakse.
Andre hull har svakere bevis. Dagens kalender og treningsdata er uendret.

**Ingen oppskalering.** Tre fryste signalregler, to perioder og fire kostnadsscenarioer ga
24 sammenligninger. Samtlige tapte mot både FLAT, HOLD og LONG. Det finnes nå mål og
målekode for sannsynligheter. Ingen modell ble trent eller kalibrert.

[Resultater for alle horisonter og alle kostnadsscenarioer](PATH_SESSION_EVENT_COUNTS.md) ·
[Forrige analyse av de fryste prognosene](PATH_CONDITIONAL_AUDIT.md) ·
[Kalenderkontroll](../gx1/audit/native_m5_historical_path_session_v1.py) ·
[Hendelseskontrakt](../gx1/contracts/native_m5_event_probability_v1.py) ·
[Kontroll av læringsgrunnlag og netto](../gx1/audit/native_m5_historical_path_event_gates_v1.py)

## 1. Hvor forsvant de daglige barene?

### Spor fra leverandørsvar til modell

Vi verifiserte SHA-256 for 404 arkiverte, komprimerte svar fordelt på tre historiske uttak
fra samme OANDA practice-kilde. For hvert uttak kontrollerte vi sammenhengende
forespørselsintervaller, instrument XAU_USD, M5, MBA, fullføringsstatus, antall og sorterte
starttider. Kalenderanalysen tok bare ut klokke og fullføringsstatus. Den arkiverte
produsentkoden lagret svaret før eventuell filtrering. Ingen forespørsel ble sendt til
meglerens API. De offentlige åpningstidene nedenfor brukes som etterkontroll.

| Uttak | Kildesvar som dekker perioden | Barstarter fra 2021 til og med juni 2026 | Avvik mot egne årsfiler |
|---|---:|---:|---:|
| 29. august 2026 | 135 | 389 450 | 0 |
| 26. september 2026 | 135 | 389 485 | 0 |
| 27. september 2026, hovedkilden | 134 | 389 485 | 0 |

De to septemberuttakene har identisk tidsakse. Det eldste mangler 35 M5-starter
20. mai 2024 fra kl. 10.25 til og med kl. 13.15 i New York. Forskjellen var allerede
i de lagrede svarene. Alle 35 finnes i hovedkilden. Det er et påvist avvik mellom
uttak, uten fastslått årsak hos leverandøren. Ingen lokal reparasjon var nødvendig.

Ukefilteret fjernet null av de 389 485 startene. Den siste starter kl. 23.55 UTC
30. juni 2026 og stenger på TEST-grensen. Alle **389 484** tidligere barer stemte
nøyaktig med modellens M5-klokke og kilderader. Den siste baren teller bare i
starttidsregnskapet. Heller ikke tre samstemte uttak ville utelukket en felles
mangel før leverandøren dannet svarene. Kontrollen gjelder tidsaksen og beviser
ikke fullstendighet av hver prisbevegelse inne i en bar.

### Daglig pause og sommertid

Gjeldende kildekontrakt trekker fra fredag kl. 17 til søndag kl. 18 i New York.
[OANDAs publiserte metalltider](https://www.oanda.com/ca-en/trading/hours-of-operation/)
oppgir kl. 18.05–16.59 i New York for XAU/USD. Vi testet derfor de tolv hele M5-startene
kl. 17.00–17.55 mandag–torsdag, med kl. 18.00 som egen grense. Vi beholdt den delvis
åpne 16.55-baren. Kalenderåret i tabellen følger UTC.

| Periode | Forventet etter ukestenging | Observert | Fravær | Hele pausevinduer uten barer | Nøyaktig 12 manglende med bar på begge sider |
|---|---:|---:|---:|---:|---:|
| 2021 | 74 520 | 70 855 | 3 665 | 208/208 | 200 |
| 2022 | 74 256 | 70 881 | 3 375 | 208/208 | 199 |
| 2023 | 74 268 | 70 684 | 3 584 | 208/208 | 198 |
| 2024 | 74 832 | 71 208 | 3 624 | 210/210 | 198 |
| 2025 | 74 544 | 70 922 | 3 622 | 209/209 | 199 |
| Jan.–juni 2026 | 36 852 | 34 935 | 1 917 | 103/103 | 98 |
| **Totalt** | **409 272** | **389 485** | **19 787** | **1 146/1 146** | **1 092** |

Alle 13 752 femminuttersfelter i pausen var tomme. I UTC begynte 746 av
pausene kl. 21 og 400 kl. 22. I 54 vinduer var også minst én nabobar fraværende.
Det tilleggsfraværet må vurderes separat. Hele kl. 17-timen svarer for 69,50 %
av alt fravær under ukekalenderen i denne perioden.

**Kl. 18.00 er et viktig unntak.** 1 414 av 1 433 mulige barstarter søndag–torsdag
var faktisk til stede. En 18.00-bar dokumenterer observasjon et sted i intervallet.
Den dokumenterer ingen bestemt utførbar pris ved første sekund. Dagens publiserte
tider kan ikke legges ukritisk bakover på dette historiske uttaket.

### Helligdager og resterende hull

[OANDAs oversikt over avvikende åpningstider](https://www.oanda.com/ca-en/trading/holiday-trading-hours/)
ble brukt for 2025 og januar–juni 2026. Helligdagskategoriene er datoer med samsvar,
uten bevis for hvilken kalenderutgave en historisk prognose kunne ha hatt. Den
offentlige kilden er heller ingen garanti for nøyaktig samsvar med practice-strømmen.
Hvert fravær teller i én kategori. Fast daglig pause og 18.00-grensen har forrang.

| Årsak eller kategori | 2025 | Jan.–juni 2026 | Sum |
|---|---:|---:|---:|
| Fast time kl. 17–18 | 2 508 | 1 236 | 3 744 |
| Sammenfall med publiserte helligdagstider | 1 098 | 677 | 1 775 |
| Fravær ved kl. 18.00 | 4 | 1 | 5 |
| Øvrige intervaller | 12 | 3 | 15 |
| **Totalt** | **3 622** | **1 917** | **5 539** |

Fire av fem grensetider var knyttet til påske, jul eller nyttår. Den siste var
søndag 12. oktober 2025. De 15 øvrige intervallene fordeler seg på sju grupper i lokal tid.

| Dato | Manglende barstarter i New York | Antall |
|---|---|---:|
| 24. april 2025 | 18.05 | 1 |
| 28. november 2025 | 03.15, 03.20, 03.30, 03.55 og 04.35 | 5 |
| 7. desember 2025 | 18.05 til og med 18.30 | 6 |
| 27. mars 2026 | 12.50, 12.55 og 13.00 | 3 |

Det var en [dokumentert CME-forstyrrelse i gullmarkedet 28. november](https://www.kitco.com/news/article/2025-11-28/cme-outage-overnight-hasnt-stopped-gold-and-silvers-momentum).
Samtidighet alene forklarer ikke manglende XAU_USD-barer. Vi fant dessuten **21 faktiske
barstarter** i de nominelle helligdagspausene 27.–28. november 2025. De er bevart.
Ingen av resthullene er fylt eller klassifisert som sikkert datatap.

Helligdagskartleggingen dekker ikke hele 2021–2024. Overgangen til 1. januar
2025 omfatter også 11 felter i UTC-året 2024. Av de 4 215 øvrige feltene i
2021–2024 ligger 4 096 i sammenhengende grupper som slutter ved kl. 17 i
New York. Denne etterberegningen beskriver klokkemønsteret uten å anta årsak.

### Hvor mye påvirker kalenderen målene?

Her er samme 105 315 utstedelser og identiske sluttkursmasker under tre forskjellige
antakelser om forventet dekning. «Begge» krever både komplett bane og eksakt
sluttkurs ved 24 timer. D1 teller forskjellige ikke-tomme, komplette 22 UTC-vinduer
innenfor hver periode. Observerte barer beholdes ved konflikt.

| Antakelse | Kjente baner 2025 | Begge 2025 | D1 2025 | Kjente baner H1 2026 | Begge H1 2026 | D1 H1 2026 |
|---|---:|---:|---:|---:|---:|---:|
| Gjeldende ukekalender | 13 473 | 0 | 46 | 6 371 | 0 | 20 |
| Også fast kl. 17–18 | 67 691 | 54 218 | 246 | 33 068 | 26 697 | 122 |
| Også datospesifikke pauser | 69 527 | 55 579 | 254 | 34 081 | 27 435 | 126 |

Å ta høyde for den daglige pausen alene ville gitt 80 915 felles 24-timersmål.
Sluttkursene er fortsatt bare kjent for 55 987 og 27 482 utstedelser.
Dette er en følsomhetsberegning. **Ingen av de nye radene brukes i de neste målingene.**
GX1-reglene tillater bare den manifestbundne ukestengingen i dagens kontrakt.
En ny kalender trenger en egen, versjonert binding med gyldighet for instrument,
miljø, tidssone, åpning, delbar og kunnskapstidspunkt for hvert unntak. Uventet
fravær må fortsatt gi ukjent bane.

## 2. Tre separate sannsynlighetsmål

Alle 288 horisonter bruker det eksisterende referansepunktet, den ferdige M5-baren ved
utstedelse og den uendrede ukekalenderen. Nye etiketter er kontrollert mot kanoniske
ekstremtider, kilderader og de lagrede banemålene. Ingen fremtidig maske brukes som
prognoseinput. U og D er utslag opp og ned fra samme pris.

**Rekkefølge.** For kjent bane ved horisont h skal tre sannsynligheter summere
til én. Klassene er første topp før første bunn, motsatt og begge i samme M5.
I siste klasse er rekkefølgen inne i baren ukjent. Ved gjentatt prisekstrem brukes
første forekomst. Vi målte tidspunktet direkte. De tidligere konservative bevisene
fra motbevegelse lot ytterligere 236 og 28 celler være uavklart. Nå er disse
avklart gjennom forskjellige M5-tidspunkter.

| Utstedelse × horisont | 2025 | Jan.–juni 2026 |
|---|---:|---:|
| Kjente baner | 11 681 353 | 5 701 728 |
| Topp først | 5 355 685 | 2 793 629 |
| Bunn først | 6 193 888 | 2 842 117 |
| Samme bar | 131 780 | 65 982 |
| Begge halvdeler observerbare | 10 594 899 | 5 179 137 |
| Sen topp | 5 514 334 | 2 494 127 |
| Sen bunn | 4 587 767 | 2 405 128 |

**Tid.** Det er to ulike hendelser. Den ene er om første forekomst av sluttvinduets
topp eller bunn faller etter midtpunktet, avrundet ned til hel M5. Det krever kjent
bane og observasjon i begge halvdeler. Fasiten er først tilgjengelig ved h.
Den andre gjelder første utslag på minst 0,5 ganger lukket M5-Wilder-ATR14
ved utstedelsen, separat for U og D. Vi gjenbruker prosjektets første-treff-kontrakt.

For hver åpen femminuttersperiode er målet sannsynlighet for første treff i dette
intervallet, gitt at det ikke var treff tidligere. Treffintervallet er med.
Første ukjente prefiks avslutter målingen, og en kjent ukestenging gir ingen
eksponering. Overlevelse er produktet av én minus hver betinget treffsannsynlighet.
Kumulativ treffsannsynlighet er én minus overlevelse. Ingen sannsynlighetsmasse
tildeles stengte tidsfelt. Begge sider kan treffe i samme bar.

| Periode og side | Eksakt treff | Full horisont uten treff | Avbrutt etter kjent start | Ingen kjent start | Innen én time av eksakte treff |
|---|---:|---:|---:|---:|---:|
| 2025 U | 64 828 | 1 139 | 4 423 | 267 | 87,71 % |
| 2025 D | 63 608 | 1 086 | 5 696 | 267 | 87,40 % |
| H1 2026 U | 31 364 | 505 | 2 662 | 127 | 87,37 % |
| H1 2026 D | 31 744 | 548 | 2 239 | 127 | 87,39 % |

**Motbevegelse.** Den virkelige motbevegelsen M før første ekstrem ligger mellom
nedre grense L og øvre grense H. Derfor gjelder
`P(L ≥ x) ≤ P(M ≥ x) ≤ P(H ≥ x)`. Vi bruker samme 0,5 ATR som et eksplisitt
diagnostisk nivå også her. For motbevegelse er dette et nytt målevalg, uten
status som tapsgrense. Klassene er sikkert under, intervallet krysser nivået,
og sikkert på eller over. Vi teller separat ved første terskeltreff og ved første
ekstrem for hele horisonten.

| Andelsgrenser for minst 0,5 ATR i motbevegelse | Før første eksakte terskeltreff | Før horisontens ekstrem |
|---|---:|---:|
| 2025 U | 42,00–49,49 % | 69,78–75,65 % |
| 2025 D | 41,09–48,72 % | 67,87–74,97 % |
| H1 2026 U | 41,95–49,02 % | 68,20–74,93 % |
| H1 2026 D | 41,95–48,94 % | 67,15–73,78 % |

Spennene uttrykker det ukjente forløpet inne i baren. Første kolonne bruker
kjente treff per side. Siste kolonne teller alle kjente baneceller samlet,
slik at horisonter med flere observasjoner får større vekt. Utfallene overlapper.
Spennene er ikke statistiske konfidensintervaller.

Anvendbarhet og ukjent utfall holdes separat. Loggtap og Brier-skår beregnes
per mål på kjent støtte. For trefftid summeres loggtap langs det observerte
risikoforløpet. Syntetiske tester dekker klassegrenser, sannsynlighetssum, sensur,
lukket tid og uriktig tidsrekkefølge. De fysiske resultatene gjelder hvor ofte
utfall kan fastslås. De gir ingen målt prognosekalibrering eller læring av disse målene.

## 3. Samme treningsgrunnlag og budsjett

Kontrollen av treningshistorikk bruker de registrerte planene, SCI005s siste
checkpointkvittering, det tilhørende juni-beviset og kompaktmodellens valgte
epoke. Det er mulig å sammenligne de to eksisterende prognosene på felles rader,
som gjort i [forrige rapport](PATH_CONDITIONAL_AUDIT.md). Å tilskrive en forskjell
til arkitekturen krever i tillegg sammenlignbar trening.

| Verifisert egenskap | Kompakt | Sekvens SCI005 |
|---|---:|---:|
| Trening | 2021–2024 | 2021–2025 |
| Treningsrader | 283 363 | 354 550 |
| Rader per ordinær batch | 256 | 96 |
| Oppdateringer | 1 109 | 3 694 |
| Gjennomløp | 1 | 1 |
| Seed | 20260911 | 20260911 |
| Måldefinisjon | Pris, bane og retning | Sluttpris og retning |

Sekvensmodellen fikk 71 187 flere rader og 2 585 flere oppdateringer.
Kravet om identiske treningsvilkår avviser denne arkitektursammenligningen.
Den nye kontrollen krever også felles, etterprøvbare identiteter for faktisk
besøksrekkefølge, mål, tap, optimizer, stoppregel, søkebudsjett, beregningsbudsjett
og felles evalueringsgrunnlag. Manglende felles bevis teller ikke som likhet.
Den historiske dokumentasjonen er delvis i forskjellige formater. Dette gjelder
også der enkelte metadata finnes for begge modeller.

Kontrollen brukes i denne revisjonen og er registrert i arbeidsstatusen som krav
før en fremtidig arkitekturkonklusjon. Den er ingen generell endring av historiske
treningsprogrammer. Ingen ny sammenligning med like treningsbudsjetter ble kjørt.
Treningsadgangen er av.

## 4. Positiv merverdi mot FLAT, HOLD og LONG

Før tilgang til bid/ask ble de fryste beslutningene gjenskapt og kontrollert mot
registrerte hasher. Det opprinnelige P0-regnskapet ble reprodusert med eksakt
inngang på M5-åpning etter fem minutter, spread, forholdsmessig finansiering,
åpne sluttposisjoner og reservert utgangskostnad. Ingen tidsutgang eller fast
tapsgrense ble innført. Se [opprinnelig oppsett](PATH_CONDITIONAL_AUDIT.md).

- **FLAT** har null posisjon og null resultat.
- **LONG** tar første gjennomførbare lange posisjon og beholder den.
- **HOLD** følger hver regels første gjennomførbare posisjon og beholder den
  uansett senere signaler. Alle tre startet LONG i 2025 og SHORT i første halvår 2026.
- **Lokal videreføring** sammenligner hver endring av en åpen posisjon med å beholde
  den forrige posisjonen til neste faktiske endring eller siste verdsetting. Den gamle
  posisjonen beholder sin inngangspris og belastes ikke med ny rundtur. Dette er en
  etterfølgende avstemming av beslutninger. Neste endring inngår aldri i signalet.

Kravet før skalering er positiv netto merverdi mot alle tre referansene i begge
perioder og hvert scenario, samt positiv samlet verdi av endringer mot lokal
videreføring. Sentralscenarioet har 4 bp per rundtur og 569 bp årlig finansiering
på LONG. Følsomheten bruker 2 og 8 bp samt 4 bp med finansiering på begge sider.

| Periode og signal | Netto | Mot HOLD | Mot LONG | Vending mot lokal videreføring | Lukking mot lokal videreføring |
|---|---:|---:|---:|---:|---:|
| 2025 asymmetri | −16 085 | −21 954 | −21 954 | −17 303 | +77 |
| 2025 sluttretning | −8 816 | −14 685 | −14 685 | −5 987 | +111 |
| 2025 enighet | −27 468 | −33 337 | −33 337 | −8 533 | +231 |
| H1 2026 asymmetri | −9 635 | −10 381 | −8 595 | −9 621 | −25 |
| H1 2026 sluttretning | −7 541 | −8 287 | −6 501 | −8 731 | +31 |
| H1 2026 enighet | −16 744 | −17 490 | −15 704 | −4 715 | +573 |

Alle tall er additive basispunkter ved fast nominell størrelse. Det er ingen simulering
av kapitalbegrensning eller tvangslikvidering. Lokale forskjeller kan ikke legges
til hele periodens netto. Åpning fra FLAT behandles separat fra endring av en åpen posisjon.
Sammenligningene er historiske, med hypotetiske kostnader og gjenbrukte utviklingsperioder.

**0 av 24** summer var positive mot hver av FLAT, HOLD og LONG.
**0 av 24** samlede vendingseffekter var positive. Lukking til FLAT ga positivt
samlet bidrag i **20 av 24** kombinasjoner. Disse er seks regel–periode-kombinasjoner
under fire kostnadsantakelser. Dette er ingen treffandel for enkelthandler og ingen
selvstendig bekreftelse av en ny strategi.

## Beslutning og sporbarhet

Behold ukekontrakten til den nye kalenderen har kildebevis som var tilgjengelig
på riktig tidspunkt. Behold baren ved gjenåpning når den finnes. Ikke fyll hull.
Avvis arkitekturrangering på ulike treningsvilkår og stopp oppskalering av dagens
tre regler. Dersom fremtidig arbeid kvalifiseres, bør beslutningen om å avslutte
en posisjon vurderes uavhengig av beslutningen om å ta motsatt side.

| Kjøring | Tid | RESULT / TERMINAL / FINAL, SHA-prefiks |
|---|---:|---|
| M5_HISTORICAL_PATH_SESSION_20261218_002 | 6,56 s | b7965989 / 9b90a289 / 263c23ea |
| M5_HISTORICAL_PATH_EVENT_GATES_20261218_001 | 128,64 s | 988e482f / 8851cfc0 / 304a4b12 |

En tidlig kildekvalifisering for sesjonskontrollen stoppet før plan, claim og
dataåpning. Den nye kontrollen for komprimerte svar tok også med det godkjente
sluttarkivet. Den ble avgrenset til komprimert JSON og kildesvar. Regresjonstesten
skiller arkivlesing fra uvedkommende svar. Eksisterende GX1-vakter er uendret.

Seks fokuserte klokketester, tretten tester for hendelser og beslutningskrav og
prosjektets egne kontraktstester besto. Begge engangsplaner er lukket.
Kilde- og sluttarkiver er kontrollert med SHA og gjenlesing på samme disk.
Hendelseskontraktens SHA-256 er
`c15e04b34ea32658caba3ed82aa65a23414bccb325f41f5bedc3757afa6f7d5a`.
Ingen TEST, trening, M1, handel, broker-API, endring i vekter eller sletting av data.
