# GX1 XAUUSD · Markedspauser, hendelsesmål og krav til oppskalering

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
