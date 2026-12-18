# GX1 XAUUSD – hva den fryste prisbanemodellen har lært

**Revisjon 18. desember 2026.** Prisbanemodellen anslår størrelsen på prisintervallet bedre enn den avtalte referansen. Den gir foreløpig ingen stabil fordel i å velge side. I første halvår 2026 falt kvadratfeilen for asymmetri ved alle 288 horisonter, samtidig som modellen traff sjeldnere enn referansen på hvilken side som fikk størst utslag ved **alle 288**. Den separate økonomitesten tapte penger i hvert av 16 kvartaler.

[Resultater](#prisbredde-og-asymmetri) · [Koblinger](#hva-som-påvirker-prognosen) · [Økonomi](#økonomi) · [Prioritering](#forskningsbeslutning) · [Måletabeller](#måletabeller)

## Hva som er verifisert

Windows 11 Pro 10.0.26300 på ANDRE2, Windows-bruker `andre2\andre`, WSL2 Ubuntu 22.04.5 på Andre2 som `andre2`. i9-10900K med 10 kjerner og 20 logiske CPU-er, 19 tilgjengelige i WSL. 63,9 GiB fysisk RAM, 31 GiB i WSL og 4 GiB swap. RTX 3090 med 24 576 MiB, hvorav 23 915 MiB ledig ved mottak. GPU-belastning 0 %, 55 °C. C: hadde 299,3 GB ledig. Linux ext4 på /dev/sdd hadde 629 GiB ledig. Windows-disken er også montert som /mnt/c. Ingen endring av sikkerhetsinnstillinger.

Kun `/home/andre2/src/GX1_CURRENT` på `work/gx1-current`. Mottatt ren på `8da537041`, samme HEAD som GitHub. 2 042 oppføringer, 1 676 Python-filer og 24 moduler under gx1/features. Ingen aktiv jobb, fremmed prosjektlås eller åpen plan. CURRENT, DATA og RUNS lesbare og skrivbare. Ingen nettverkssperre i denne økten. Prosjektpolicy, kildeidentitet og eksisterende vakter gjaldt hele veien. Sju avgrensede revisjonsoppgaver i puljer, maksimalt tre medhjelpere samtidig. De to oppgitte bibliotekrapportene var ikke tilgjengelige gjennom en tilkoblet bibliotekleser.

**Fysisk måling.** To nye CPU-jobber med hver sin eksakte engangsadmisjon, kildearkiv, tørrkontroll, CLAIM, TERMINAL og FINAL. Begge kjørte alene under gx1_capped_run, 12 GiB, 512 MiB swap, CPU 0–7, én numerisk tråd og 64 prosesser/tråder som tak. Den første åpnet to fryste checkpointer, seks årsarkiver og historisk M5-tape. Den andre åpnet bare åtte databindinger. Begge hadde null avslåtte tilgangsforsøk. Ingen trening, TEST, M1, GC-aktivering, ekstern makro, meglerkontakt eller handel. Ingen påstand om urørt generalisering. Begge senere perioder er gjenbrukt utvikling.

**Kilde og tidligere målinger.** Tidligere hashbundne kvitteringer brukes for tidligere fit, native sekvenser, GC og den separate økonomitesten. Nye målinger av prisbane, masker og klokker er gjort på de fysiske filene. Små syntetiske tester dokumenterer funksjoner og stoppvilkår. En teknisk test gir ingen økonomisk kvalifikasjon.

## Funn etter prioritet

| Prioritet | Funn og konsekvens | Tiltak og evidens |
|---|---|---|
| Høy | Økonomitesten har fem minutters forsinkelse. M5-vinduet er brukt opp og bare ti minutter av M15 gjenstår. Spread alene overstiger brutto. | Bevar den negative testen. Før sammenlignbar handelsevaluering må prisutfallet forankres i første mulige inngang. |
| Høy | Ingen av de kjente 24-timersbanene i senere perioder inneholder 288 M5-observasjoner. Ved 24 timer er det null felles støtte mellom kjent sluttpris og kjent hel bane. | Rapporter markedstid og veggklokke hver for seg. Ikke gi ukjente mellomrom en konstruert pris eller tolke utvalget som et normalt døgn. |
| Høy | Lært sluttpris taper på 288/288 i begge perioder. Retningsgevinsten overføres dårlig. Bare 0,03192 % av FIT-endepunktene er eksakt like. | Nullkalibrering beholdt. LIK kan ikke brukes som full definisjon av sideveis marked. |
| Høy for bevaring | Seks YEAR-arkiver var bare indirekte referert gjennom resultatet. To hardlenkepar lå i RUNS. | Åtte studieområder eksplisitt beskyttet. Inventar og endelig slettetrinn avviser delte inoder. Ingen faktisk sletting i DATA eller RUNS. |
| Middels | 7 008 av 20 349 216 utstedte 2025-prognoser hadde negativ U+D, 0 i 2026. Uavhengige hoder tillater dette. | Rapportert på alle utstedelser, også de uten fasit. Ingen endring av fryst dekoder. Geometrisk gyldighet krever egen funksjon og fersk kontroll. |
| Middels | Delt sesjonsprofil i GC kunne sende en lagringsnull som kjent minuttall i seks felt ved manglende histogram. | Rettet med eksisterende maske for observert profil. Tidligere GC-bevis har gammel identitet. |
| Lav målt skåreffekt | Fem aktuelle og seks historiske verdi-/maskepar kunne inkludere lagringsnull. 10 032 forskjellige rader var berørt. | Rettet i kompakt prisbanenormalisering og prefikseier. Kontrollert med faktisk råstøtte og syntetisk checkpoint. Ny prognoseeffekt etter fit er ukjent. |
| Designrisiko | Ulike populasjoner per horisont, tapt eksplisitt rekkefølge, svært store standardiserte utslag og ulik vekt i siste batch. | Målte forhold. Ingen dokumentasjon for vilkårlig klipping, sletting av genuine felt, omvekting eller ekstra epoke. |

## Prisbredde og asymmetri

Utstedelsesprisen er sist tilgjengelige native M5-sluttpris. U er største fremtidige high minus referanse og D er referanse minus fremtidig laveste low. Begge beholder fortegn og måles i basispunkter av samme referanse. W = U + D er bredde. A = U − D måler asymmetri om referansen. A er verken terminalretning eller rekkefølge. Hvert par sammenlignes på samme rad, horisont og maske. Hver horisont får lik vekt etter normalisering over egne kjente rader.

Referansen er frosne FIT-gjennomsnitt og Laplace-sannsynligheter betinget på fortegnet til siste sammenhengende M5-sluttendring, med egen tilstand når forgjengeren mangler. Rå identitet og normalisert sum ble verifisert cellevis i dobbel presisjon. Publiserte float32-feil ble gjenskapt **eksakt** per koordinat og horisont, også NLL. Små forskjeller ved ny summering skyldes presisjon.

- eW² + eA² = 2(eU² + eD²). Rått sidegjennomsnitt er (eW² + eA²)/4.
- Med u = 1/RMS_U² og d = 1/RMS_D² fra FIT er normalisert sidegjennomsnitt [(u+d)(eW²+eA²)+2(u−d)eW·eA]/8.
- Gevinst i dette avsnittet er referansefeil minus modellfeil. Negativt kryssledd i gevinsttabellen reduserer totalen.

| MSE i bp² | 2025 referanse | 2025 modell | Gevinst | 2026 jan.–jun. referanse | 2026 jan.–jun. modell | Gevinst |
|---|---:|---:|---:|---:|---:|---:|
| U | 2 307,66 | 2 078,81 | 228,85 | 6 259,48 | 5 536,80 | 722,67 |
| D | 4 064,55 | 3 406,18 | 658,38 | 23 049,25 | 19 050,12 | 3 999,13 |
| W | 4 954,64 | 3 318,41 | 1 636,23 | 29 432,22 | 21 531,96 | 7 900,27 |
| A | 7 789,79 | 7 651,57 | 138,22 | 29 185,24 | 27 641,89 | 1 543,34 |

| Normalisert | 2025 referanse → modell | Gevinst | Andel | 2026 jan.–jun. referanse → modell | Gevinst | Andel |
|---|---:|---:|---:|---:|---:|---:|
| W | 0,325541 → 0,211755 | 0,113786 | 96,14 % | 1,920750 → 1,317626 | 0,603124 | 90,74 % |
| A | 0,507143 → 0,499954 | 0,007189 | 6,07 % | 1,853513 → 1,772440 | 0,081073 | 12,20 % |
| Kryssledd | −0,010349 → −0,007733 | −0,002616 | −2,21 % | −0,091744 → −0,072239 | −0,019505 | −2,93 % |
| Sum | 0,822335 → 0,703976 | 0,118359 | 100 % | 3,682520 → 3,017827 | 0,664692 | 100 % |

**Stabilitet.** Det ble utelatt én hel UTC-uke av gangen med ny nevner per horisont, 53 og 27 blokker. Gevinsten for W lå i [0,092010, 0,117841] og [0,400409, 0,626681]. For A var intervallene [0,003730, 0,009863] og [−0,002466, 0,093612]. Jackknife-standardfeil for A var 0,007673 og 0,085197, begge større enn punktestimatet. Dette er følsomhetsmål med overlapp ved ukegrensene. De utgjør ingen uavhengig signifikansprøve. Fjerning av én uke kunne snu A-gevinsten på 52 og 149 horisonter.

**Sidevalg.** W vant på 288/288 i begge perioder. A vant på kvadratfeil på 285 og 288. For korrekt fortegn på A vant modellen på 219 og 0. Med lik horisontvekt steg treff fra 49,55 til 50,43 % i 2025 og falt fra 51,81 til 50,37 % i 2026. Konstant positiv A traff 52,86 og 49,10 %. Gevinst i størrelsen på et skjevt utfall kan altså eksistere uten stabil gevinst på hvilken side som dominerer.

**Dekning.** Vinduer med alle nominelle M5-barer bidro med 0,093825 og 0,521533 av forbedringen, henholdsvis 79,27 og 78,46 %. Kortere observerte vinduer bidro med 0,024534 og 0,143159. Fredag alene sto for 36,32 og 40,03 % med omtrent 39 % av skårvekten. Dette er additive bidrag fra delpopulasjoner, ingen kausal isolering av kalenderen. Familieintervensjoner, tidsrammer, timer, sesjoner og regimer overlapper. De skal aldri summeres til en ny forklaring i tillegg til W, A og kryssleddet.

## Tidsrammer, første treff og rekkefølge

Kilden har 1 215 513 native M5-lukkinger før grensen for prisfasit. Hele støtteaksen har 389 579 lokale cacherader. Årsarkivene har 388 678 rader. M5, M15, H1, H4 og D1 bruker henholdsvis 16, 64, 96, 96 og 252 lukkede observasjoner. Det lokale signalvinduet er 96. D1 er forankret kl. 22 UTC. H4 starter kl. 02, 06, 10, 14, 18 og 22 UTC. Nye OHLC-beregninger fra underliggende M5 ga null avvik mot siste lukkede råbar på alle fem klokker.

| TF | Sum distinkte siste barer per årsfil | Under nominelt antall | Under forventet etter ukestenging | Utstedelser med sistnevnte |
|---|---:|---:|---:|---:|
| M5 | 388 678 | 0 | 0 | 0 |
| M15 | 129 584 | 46 | 46 | 106 |
| H1 | 32 415 | 66 | 66 | 727 |
| H4 | 8 482 | 1 455 | 1 184 | 55 741 |
| D1 | 1 420 | 1 420 | 1 165 | 319 128 |

Kun deklarert ukestenging trekkes fra. Pauser, helligdager og faktiske datatap er ikke fullt skilt. Råbarene har prisinformasjon selv om enkelte underbarer mangler. Tabellen dokumenterer eksponering i råklokken, ikke feil i 319 128 indikatorvektorer. D1 trenger minst 200 + 20 + 252 − 1 = 471 lukkede barer fra kald start under de aktuelle vinduene. Det fantes 3 000 dagsbarer før 2021.

| Mål | 2025 | Januar–juni 2026 |
|---|---:|---:|
| Utstedelser | 70 657 | 34 658 |
| Kjente baneceller / alle | 11 681 353 / 20 349 216 | 5 701 728 / 9 981 504 |
| Bare terminal / bare bane | 7 774 378 / 2 021 223 | 3 808 640 / 960 917 |
| 24 t kjent terminal / kjent bane | 55 987 / 13 473 | 27 482 / 6 371 |
| 24 t kjent bane med bare én bar | 49 | 24 |
| Gjennomsnittlig antall observerte M5 i kjent 24-timersbane | 137,98 | 137,17 |
| Median minutter til 288 observerte M5 | 1 500 | 1 500 |
| Median til slutt av første helt fremtidige D1 | 2 345 | 2 345 |
| Median til første D1 med alle forventede åpne bøtter | 6 410 | 6 950 |
| Første sikre topp før bunn / bunn før topp | 5 355 550 / 6 193 787 | 2 793 608 / 2 842 110 |
| UNKNOWN fra ulikhetene / samme bar i klokke | 132 016 / 131 780 | 66 010 / 65 982 |

288 observerte M5 hadde støtte på 70 634 og 34 646 rader. Ingen nådde dette innen 24 timer. Første helt fremtidige D1 med forventet dekning hadde støtte på 70 094 og 34 083 rader. Ingen helt fremtidig D1 med 288 faktiske barer ble funnet innen disse periodene.

Koordinatene er terminal, U, nedre og øvre preMAE for opp, D, nedre og øvre preMAE for ned. Kolonne 3 < 4 beviser topp først og 6 < 1 bunn først. 11 549 337 og 5 635 718 bevis stemte med kanoniske tidspunkt, null feil. De resterende holdes ukjent i denne testen. Ved likt tidspunkt antas ingen intrabarrekkefølge. Første positive U/D ble observert innen kjent bane på 70 179/70 119 og 34 451/34 454 utstedelser. Tid til positivt utslag sier lite om tid til kostnadsdekning. Modellen har ingen direkte trent sannsynlighet for oppstart, ekstremrekkefølge, varighet, handel eller avståelse.

[Targeteier](../gx1/contracts/native_m5_horizon_path_targets_v1.py#L78) · [Klokker og kontroll](../gx1/audit/native_m5_historical_path_decomposition_v1.py#L345) · [Ekstrembevis](../gx1/audit/native_m5_historical_path_decomposition_v1.py#L443)

## Hva som påvirker prognosen

Den tekniske eieren gir 261 lokale signaler, 75 kontekstkopier, én kategori og 256 felt per TF. Det gir 1 617 feltforekomster, ikke 1 617 uavhengige signaler. Profilen har fire egne D1-felt i sesjon/regime og ingen GC eller ekstern makro. Den kompakte projeksjonen inneholder 1 378 nåverdier og 1 569 tidligere gjennomsnitt, totalt 2 947. De tidligere gjennomsnittene utelater nåverdien og er invariant under ombytting innen vinduet. Kausale indikatorer kan fortsatt bære rekkefølgeinformasjon.

**Uavhengig tallkontroll.** FULL_NATIVE_NUMERIC001, terminal `344e508e` og resultat `1cb4804d`, omfatter 1 609 gjenbrukbare feltforekomster. Tallene kan følges gjennom COT-rettelsen og TA-projeksjonen til snapshot `a01de765`. Den tidligere kontrollen dekker alle beholdte 256-feltsmatriser med 389 579 / 129 916 / 32 575 / 8 590 / 1 669 rader. Den nye kontrollen beregnet logavkastning over 1, 5, 20 lukkede D1 og utvalgsstandardavvik av 20 dagsavkastninger direkte fra M5. Alle 389 579 × 4 float32-verdier var identiske og alle fire kopier stemte. Dermed er 1 617 feltforekomster tallmessig dekket ved kombinasjon av kontrollene. Ikke alle historiske formler er kjørt på nytt. Første kildevintage og alle mulige tilfeller av fravær er fortsatt ubevist. Se [formel-, enhets- og oppvarmingskontroll](FEATURE_AUDIT.md).

**Aliaser.** De 75 kopiene og 187 identiske M5-nåparene dupliseres ikke i nåbildet. Historikk kan bruke 95 og 15 tidligere rader. Seks M5-par på tvers av Structure og SMC gjelder BOS, CHOCH, forskyvning og swingtilstand. Alle 28 identifiserte høyere TF-par var like på alle 388 678 rader. To har ulike eiere, trend og momentum på H1/H4. De 71 kontrollerte sammenhengene over 221 kolonner omfatter 28 par, 13 kategorisummer, to D1-konstanter, seks RSI-relasjoner, elleve CHOCH-summer og elleve candle-relasjoner. Største absolutte rest var 5,25 × 10⁻⁶. Dette er redundans, ikke bevis for skadelig dobbeltvekting.

**Fysisk konsum.** Alle 2 947 kolonner gikk inn i begge fryste modeller. På 64 kronologisk fordelte radmidtpunkter per periode ble hver enkelt kolonne satt til sitt FIT-gjennomsnitt. 2 935 endret MFE-prognosen i begge prøver. Tolv var konstante på alle seks årsfiler og endret ingenting. Disse er nå og historikk for close_range_observed på H1/H4/D1, swing_state=4 på H4/D1 og D1 session_change_flag. Alle 128 skjulte enheter hadde positiv sum av kvadrerte aktiveringer i begge perioder. Maks absolutt standardisert utslag var 210,17 for bull_divergence_strength i 2025 og 549,51 for retracement_from_last_impulse i 2026. Store utslag krever kildeanalyse før endring av skala eller grense.

**Intervensjoner på alle senere rader.** Tabellen viser økningen i normalisert MFE-MSE når gruppen erstattes av FIT-gjennomsnittet. Positive tall støtter at modellen brukte gruppen gunstig gitt de andre feltene. Negative tall betyr at den modifiserte prognosen var bedre. Kryss-TF-felt er tilordnet primær kildeklokke. Erstatning kan skape kombinasjoner utenfor treningsfordelingen. Den måler avhengighet i denne modellen. Selvstendig prediktiv verdi krever tidsmessig matchet kontroll. Tallene er ikke summerbare.

| Familie eller gruppe | Kolonner | 2025 | Jan.–jun. 2026 |
|---|---:|---:|---:|
| Struktur og swing | 284 | +0,000692 | +0,053301 |
| SMC og likviditet | 859 | +0,001243 | +0,020392 |
| Trend og EMA | 459 | −0,001782 | −0,055953 |
| Volatilitet og kompresjon | 151 | +0,042952 | +0,478980 |
| Momentum og flyt | 334 | +0,005037 | +0,020673 |
| Sesjon og regime | 119 | +0,015081 | +0,034525 |
| Chartgeometri | 478 | −0,001281 | −0,038840 |
| Prisaksjon og candle | 263 | +0,000810 | +0,023393 |
| M5 | 795 | +0,028170 | +0,152578 |
| M15 | 530 | +0,007321 | +0,107539 |
| H1 | 536 | +0,011088 | +0,135634 |
| H4 | 538 | +0,027861 | +0,169427 |
| D1 samlet | 548 | −0,003793 | −0,046633 |
| Fire egne D1-verdier med historikk | 8 | +0,000287 | +0,000983 |
| Nåverdier | 1 378 | +0,039528 | +0,287334 |
| Historikk | 1 569 | +0,035117 | +0,261165 |

Volatilitetsfamilien hadde størst utslag. Etter felles erstatning av H1 og H4 var økningen 0,011215 og 0,025219 større enn summen av hver enkelt endring. Dette kan skyldes både korrelerte inputs, ikke-linearitet og kvadratisk tap. D1 samlet og de fire egne D1-feltene hadde motsatte fortegn. Alle fire D1-verdier var like foregående M5 på 387 258 av 388 672 nabopar innen år, og like sine lokale historiske gjennomsnitt på 254 304 rader. Bevar alle felt, familier og klokker.

[Projeksjon](../gx1/audit/native_m5_five_tf_genuine_features_v1.py#L31) · [Lukkede vinduer](../gx1/audit/native_m5_five_tf_genuine_features_v1.py#L216) · [Gruppetest](../gx1/audit/native_m5_historical_path_decomposition_v1.py#L528) · [Feltprøve](../gx1/audit/native_m5_historical_path_decomposition_v1.py#L579)

## Læring og generalisering

De frosne M5-arkivene inneholder kun verdier, klokke, kilderad, kjent nåtilstand og prisfasit. Modellen standardiserer før én delt lineær projeksjon til 128 SiLU-enheter og ett lineært hode med 288 × 10 utganger. Dette er en kompakt residualmodell. Den har ingen egne Transformer-encodere, attention eller familiegater. Fire oppgavegrupper består av terminalpris, to signerte MFE, fire ordnede preMAE-grenser og tre retningslogiter. Kvadrering og addisjon holder MAE-grensene ordnet. Samlet bredde og monoton MFE håndheves ikke.

FIT 2021–2024 hadde 283 363 rader, 69 978 197 kjente terminalceller og 46 873 676 kjente baneceller. NED/LIK/OPP var 33 771 826 / 22 335 / 36 184 036. NLL fikk 7/14 av tapsvekten og terminal, MFE og preMAE henholdsvis 1, 2 og 4 fjortendeler. En kjent 24-timersbanecelle fikk 5,184 ganger vekten av en femminutterscelle. Med B256 var årlige siste batcher 199, 225, 28 og 31, med rå faktor 1,286, 1,138, 9,143 og 8,258 før gradientklipp og AdamW. Dette bestemmer ikke den faktiske parameterendringen. Én epoke og 1 109 oppdateringer ble gjort tidligere.

På 32 matchede batcher, 8 192 FIT-rader, hadde alle fire hoder gradientkontakt. Delt startgradient var null med nullstilt hode. Ved epoke 1 var primær/aux-cosinus negativ i 10/32. Samlet gradient hadde positiv førsteordens forbedringsretning for begge primærmål i 32/32. Det var motsatt for MFE i fem og preMAE i fire batcher. Dette gir ingen begrunnelse for å fjerne hjelpetapet.

| Feil | 2025 referanse → epoke 1 | 2026 jan.–jun. referanse → epoke 1 |
|---|---:|---:|
| Terminal MSE | 1,714594 → 1,719642 | 5,160585 → 5,225305 |
| Ternær NLL | 0,689544 → 0,690448 | 0,695239 → 0,708981 |
| MFE MSE | 0,822335 → 0,703976 | 3,682520 → 3,017827 |
| PreMAE MSE | 0,945572 → 0,860939 | 3,474053 → 2,984338 |

De seks baneutgangene slo både betinget og ubetinget referanse på MSE ved 288/288 i begge perioder. Relativ forbedring for MFE var 14,39 og 18,05 %, for preMAE 8,95 og 14,10 %. Sluttpris tapte på alle 288 mot persistens. Ukalibrert NLL vant på 138 og sju, kun tre felles horisonter. Ternær treffprosent gikk fra 57,18 til 54,19 og 49,35 til 45,34 %. Den tidligere prefiksmodellen brukte 212 420 rader og 831 steg til og med 2023. På holdt 2024 ble begge globale primærfaktorer null. De seks banekoordinatene var uendret. Det er ikke utført horisontvalg på senere data.

U hadde 3 907 159 og 2 293 457 fall mellom nabohorisonter, D hadde 5 309 978 og 2 526 453, regnet over alle utstedelser. Allerede betingede FIT-snitt har 137 og 167 fall på tvers av fire tilstander. Maskene endrer populasjon med horisonten. En prognose om betinget middel på skiftende støtte kan falle selv om hvert observert maksimum er monotont. Derimot er W ≥ 0 nødvendig ved hver felles maske. Et fremtidig hode bør respektere dette uten å gjøre U eller D usignert.

**Native sekvensspor.** Egne, eldre kvitteringer viser kontakt i alle åtte familier × fem tidsrammer, og reversering endret representasjonene på 16 rader. På 28 335 rader i januar–mai 2026 bedret et ordnet 640-felts tillegg til en annen kompakt sideskår NLL med 0,000696–0,001718. Mot rekkefølgekontroll var forskjellene −0,000019 til +0,000124. Ingen av fem klokker passerte alle porter. Den separate AUX0-intervensjonen flyttet sesjonsgaten fra 98,39 til 20,05 % mens alle svar fortsatt var OPP. Se resultatene `fc0c68b0`, `4c91b099`, `14994f74`, `a7c8c3ab`. Ingen av disse sammenligner sekvensmodell og kompaktmodell direkte på denne 288-horisontoppgaven.

## GC og MBP-1

Historiske kilde-, assemblerings- og felleskvitteringer `bc46d6e7`, `36af44d0`, `55fd0cdb` samt 66 kildekontroller ble kontrollert for mai 2024–juni 2026. 15 kontrakter, 892 100 712 poster, 62 783 740 handler og 1 130 ugyldige mottakstider, ingen rapporterte slike handler. BBO, antall ved beste pris, eksplisitte handler og kildeklokker er fysisk grunnlag. Dypere ordrebok, skjult likviditet og individuell ordreidentitet kan ikke utledes sikkert.

- Imbalance, OFI, tidsvektet spread og likviditet beregnes fra observert bok. Delta og footprint krever utførte handler og kjent aggressor. Ukjent beholdes. Volumprofil, POC, VAH/VAL, VWAP og forankrede nivåer sammenfatter handler per pris. Absorpsjons- og ordreblokkfelt er proxyer.
- 227 808 klokketidspunkter, 152 999 støttet volum, 23 430 streng delta, 288 ukjent kontrakt og 152 988 samtidige basispar. Rullering utelukket 4 836 handler og 8 260 kontraktsenheter. Valgt prisstige hadde 6 124 943 prisnivårader med 46 398 215 kjøps-, 46 636 473 salgs- og 2 272 114 ukjente volumenheter.
- 1 220 verdier inkludert fem støttefelt, 2 435 historikkolonner fordelt 643/497/457/435/403 og 57 ekstra eksterne makrofelt i full profil. Ti sidevise maksimumsfelt hadde kjøp/salg-støtte 152 919/152 933, 51 002/51 001, 12 762/12 762, 3 334/3 334 og 547/547 av 791 på D1. Ett gyldig delintervall kan gi observert maksimum. Frekvensen av nøyaktig 1/288 er ikke fastslått.
- 82 av 84 undersøkte par hadde identisk arrayhash, dtype og form i GC_PACKET `c90d8842`. Dette inkluderer gc_book_close_usd og gc_m5_close_usd, 152 999 kjente. To par har ulik dtype. 15 krysser familiegrensen. 51 D1-felt manglet lokal støtte i tidligere FIT på 29 963 rader. 25/25 GC-projeksjoner hadde gradientkontakt i et INITIAL-panel på 16 rader. Ingen GC-kolonne når den aktive prisbanemodellen.
- Den gamle sesjonstelleren kunne gi lagret null som observert ved manglende histogram. Forskjell mot gyldig histogram i bok, M5, M15, H1, H4 og D1 var 74 808 / 74 808 / 24 936 / 6 245 / 1 794 / 625. Det er potensielt feil maskering, ikke en opptelling av beviselig positiv intern sum. 29 710 D1-celler i eldre FIT var utsatt. Syntetisk serie med gap og kontraktsskifte beholdt 5, 0, 10, 5 minutter med kjente masker sann, usann, sann, sann etter rettelsen. Katalogen fikk ny SHA `915f958c`. Ingen ny fysisk GC-produksjon eller sammenblanding med tidligere resultater.

[GC-formler og maksima](../gx1/features/gc_order_flow_v1.py#L719) · [Sesjon](../gx1/features/gc_order_flow_v1.py#L1057) · [Feltkatalog](../gx1/features/gc_native_m5_features_v1.py#L1604) · [Fysisk konsum](../gx1/contracts/market_state_native_m5_gc_feature_inputs_v1.py#L283)

## Økonomi

Dette er en **annen M5/M15-modell**. Hashbundet terminal `2356a4f7`, resultat `3118b119` og 12 årsmedlemmer for 2022–2025 ble kontrollert. Signalene er kjent ved lukket bar på hele UTC-timer. Medianstyrke ble bundet på foregående FIT-års fjerde kvartal. Utførelse bruker eksakt M5-åpning fem minutter senere. Ingen forsinket pris ved 990 signaler, herav 95 potensielle åpninger, 177 lukkinger og ni reverseringer. Ingen antatt fylling.

| Post | Resultat |
|---|---:|
| Signaler / ikke-flate | 23 372 / 8 709 |
| Innganger / reverseringer | 6 161 / 1 385 |
| Uendret retningssignal / fortsatt flat | 2 444 / 9 710 |
| LONG / SHORT | 2 889 / 3 272 |
| LONG / SHORT minutter | 305 160 / 378 960 |
| Eksponering | 684 120 min = 11 402 timer |
| Min / median / snitt / maks minutter | 60 / 60 / 111,04 / 4 500 |
| Brutto midtpris per inngang | +0,462475 bp |
| Spread | 1,617864 bp |
| Netto med bare spread | −1,155389 bp |
| Netto med sentrale kostnader | −5,208973 bp |
| Sum / negative kvartaler | −32 092,48 bp / 16 av 16 |
| Alltid LONG i samme test | +8 136,95 bp ved fire innganger |

Bare 8 605 signaler samsvarte med faktisk posisjon ved +5. Vinduet [+5,+15) dekket 86 050 eksponeringsminutter. Dermed lå 87,42 % utenfor, mot en tidligere nedre grense på 87,27 %. Bare inngangssignalet ga 90,99 % utenfor. Hvis også de første fem minuttene av en ny HOLD-bekreftelse telles med, blir det 85,64 %. Dette er måling av tidssamsvar. Eksponering etter horisonten er ingen egen tapsårsak uten sammenlignbar test.

Av 260 planlagte grensetimer var 48 ved årsskifter allerede fjernet og 206 av 212 øvrige faktisk til stede før kvartalsfilteret. Én posisjon krysset et utelatt helgedøgn uten planlagte signaler. Årsavslutningen markerte åpne posisjoner og tok exitreserve. Hovedarmen hadde ingen åpne ved årsslutt. Effekten av utelatte muligheter og verdien av FLAT er ukjent. Å alltid avstå gir null eksponering og slår tapsarmen på sum, men dokumenterer ingen selektivitet.

4 bp per rundtur og årlig 569/0 bp LONG/SHORT er hypotetiske tillegg. Spread bygger på historisk bid/ask. Reell slippage, fyllingskvalitet og historisk finansiering er ikke verifisert. Selv om de settes til null, er spread alene over brutto. Tallene er summerte basispunkter i forsøket, ingen realisert kontoavkastning.

[Klokke og beslutninger](../gx1/audit/native_m5_historical_m5_m15_economics_v1.py#L98) · [Kvartalsutvalg](../gx1/audit/native_m5_early_development_features_v1.py#L149) · [Posisjon og kostnad](../gx1/scripts/research_m5_intraday_recheck_v1.py#L969)

## Rettelser, tester og lagring

**Kompakt maske.** Ved H=L er verdi og maske null i lageret. Den gamle transformen inkluderte lagringsnull i gjennomsnitt og skalerte manglende nåverdier som tall. Fysisk berørt var 6 769 FIT-rader, 3 071 i 2025 og 192 i 2026. På tvers av alle år var 100 M5- og ni M15-nåverdier ukjente. Det var 9 268 lokale, 1 488 M5- og 1 323 M15-historikkceller med delvis støtte. Ingen berørte H1/H4/D1-celler. De 19 710 gyldige nullene er inkludert.

Den nye funksjonen `observed_close_range_v1` deler det opprinnelige historiske gjennomsnittet på observert andel. Den bruker bare støttede FIT-verdier til senter og skala og setter ukjent verdi til null etter transformen. Maske og alle felt beholdes. Den er sammenholdt med direkte summer og antall i kildevinduene på 388 678 rader. Største avvik var 7,38 × 10⁻⁸ før normalisering og 6,71 × 10⁻⁷ etter. Nytt og gammelt checkpoint kan ikke byttes. Den fryste kontrollen som kun endret støtte med gammel FIT-skala ga −0,000002642 og −0,000001427 i MFE-MSE. Dette forklarer svært lite. Ny funksjon har ingen trent eller kvalifisert prognoseskår.

**Tester.** Ni fokuserte tester for dekomponering, rekkefølge, støtte, D1, gradient og checkpoint, samt 38 fokuserte GC-/retentiontester, besto. Egen Git-vakt for native signal, retning og sizing besto. Ingen gjentatt fullsuite. Opprinnelig modell og målinger er bevart. Statistikk og format for en fremtidig passering endrer kildeidentiteten. Egen INITIAL, gradient- og WARM/COLD-kontroll må gjennomføres før eventuell fit.

[Masker og normalisering](../gx1/audit/native_m5_historical_path_learning_v1.py#L174) · [D1-orakel](../gx1/audit/native_m5_historical_path_decomposition_v1.py#L882) · [Regresjonstester](../tests/test_native_m5_historical_path_decomposition_v1.py) · [Inventarvern](../gx1/contracts/evidence_retention_v1.py#L167) · [Siste lenkekontroll](../gx1/scripts/cleanup_gx1_evidence_v1.py#L590)

**Diskmåling rett før og etter rydding.** Desimale byte. Logisk størrelse summerer ordinære filnavn. Allokering teller inoder én gang og inkluderer mapper. Symlenker følges ikke. De to måleøyeblikkene ligger etter publisering av nye lokale resultater og før denne rapporten. Kun repoets cacher ble slettet.

| Område | Filer før → etter | Symlenker | Logiske byte før → etter | Allokerte byte før → etter |
|---|---:|---:|---:|---:|
| CURRENT | 31 568 → 31 331 | 4 | 6 130 502 097 → 6 122 605 590 | 6 217 576 448 → 6 209 056 768 |
| DATA | 32 405 → 32 405 | 2 | 27 199 943 943 uendret | 27 283 070 976 uendret |
| RUNS | 69 147 → 69 147 | 122 | 243 298 927 932 uendret | 243 478 396 928 uendret |

237 regenererbare filer og 16 tomme cachemapper frigjorde **8 519 680 byte = 0,00851968 GB** på ext4. Frie blokker økte fra 729 603 346 432 til 729 611 866 112 byte. Samme differanse i inventaret. Ingen påstand om fysisk VHDX-krymping på C:. Nye kvitteringer og arkiver brukte også plass. Ingen netto besparelse for hele arbeidsøkten hevdes.

| Klasse | Vurdering |
|---|---|
| A – aktiv | CURRENT, miljø, bundne råkilder, teknisk snapshot, statistikk, YEAR, checkpointer og vakter beholdes. |
| B – revisjon | Kilde- og sluttarkiver, opprinnelige negative funn, historiske GC-kilder, logger, originalkvitteringer og brukte planer beholdes. |
| C – gjenskapbar og nyttig | Validerte mellomprodukter med kostbar gjenoppbygging og aktiv gjenbruk beholdes. |
| D – fjernet | 227 .pyc med sporet kilde, seks Numba-cachefiler og fire pytest-cachefiler, alle ignorert av Git, uten hardlenker eller aktive prosjektjobber. |
| E – uavklart | Andre eldre bygg, mulige backuper og uavklarte avhengigheter beholdes. Ingen ytterligere bevist frakoblet repokode ble slettet. |

RUNS hadde fire hardlenkenavn på to inoder med totalt 2 207 744 allokerte byte. Ett slettet navn per par frigjør ingen filblokker. To par kvitteringer med like SHA-er ble bekreftet som separate nødvendige planbindinger. Bare to tomme pakkefiler delte Git-blob. Det er ikke gjennomført full innholdshashing av alle 277 GB, full transitiv bevisføring for alle historiske bygg eller klassifisering per fil. Ingen DATA/RUNS-kandidat hadde verifisert slettingsgrunnlag. Brukeren har heller ikke lesetilgang til /proc/1/fd som retention-eierens prosesskontroll krever. Ingen sikkerhetsmekanisme ble endret eller omgått. Lokale arkiver er på samme disk.

## Forskningsbeslutning

1. **Behold bredde som egen referanse.** Sammenlign på felles målmodne rader mot en enkel kausal modell for klokke, gjenstående forventet markedstid og nylig volatilitet. Skår W, A, fortegn A, terminal og preMAE separat. Forhåndsbind alle horisonter, uke-/hendelsesblokker, årssnitt og stoppkriterium. Ikke velg en vinner på 2026.
2. **Avklar hva som skal være kjent ved prognosetid.** Hold 24 timer, 288 observerte M5 og neste fullstendige D1 adskilt. Bruk bare kjent markedskalender på inputsiden. Faktisk fremtidig dekning, ekstremtid og første treff er målmetadata. Forventet bredde må være ikke-negativ. Et rent lineært bytte til W/A med samme tap tilfører ingen informasjon.
3. **Undersøk retning og timing før ny skalering.** Sammenlign sannsynlighet for hver sikker ekstremrekkefølge og tid til første utslag med egen sensur for gap og tvetydighet. Vurder preMAE før første gunstige ekstrem og bevegelsens varighet. Et fortegn alene gir ikke tidspunkt, gevinstmulighet eller forventet netto. Hold alle åtte familier, fem klokker og egne D1-felt. En sekvensvariant må sammenlignes med kompaktmodellen på samme oppgave, referanse, rader, støtte, kostnad og budsjett. Det foreligger ikke grunnlag for en ny treningsserie.
4. **Krev et gjennomførbart referansepunkt.** Før en handlingsmodell vurderes, sammenlign utviklingen fra første mulige kjøps-/salgspris mot gjenværende tid i prognosen. Rapporter LONG, SHORT, vedlikehold av posisjon, reversering, FLAT, åpne posisjoner og avståtte muligheter med kostnader. Ingen fast tapsgrense eller holdetid. Hvis forventet brutto ikke dekker observert spread, stopp den økonomiske hypotesen.
5. **Reserver uavhengig bekreftelse.** Det finnes foreløpig ingen kvalifisert urørt sammenhengende senere kilde i denne evidensen. Den gjenbrukte utviklingsperioden kvalifiserer ikke en påstand om lønnsomhet. TEST forblir forseglet. Ingen fit, promotion eller handel følger av denne gjennomgangen.

## Sporbarhet

Autoritativ status ligger i [NEXT_RUN_POLICY.json](../NEXT_RUN_POLICY.json). De følgende studiene ligger under `/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001`. Hashene er korte identifikatorer. Full SHA-256 og stier finnes i hver policybinding.

| Studie | TERMINAL | RESULT | FINAL |
|---|---|---|---|
| M5_HISTORICAL_PATH_LEARNING_DATA_20261218_001 | dc3de65b | bb4fb3c6 | d81cebf1 |
| M5_HISTORICAL_PATH_LEARNING_FIT_20261218_001 | 0d045aa2 | d2c9d0f0 | fa30cf4d |
| M5_HISTORICAL_PATH_GRADIENT_20261218_001 | d850a630 | a2551ad5 | a5674717 |
| M5_HISTORICAL_PATH_CHRONO_CALIBRATION_20261218_002 | 32305d8a | 479a881a | 5498d272 |
| M5_HISTORICAL_PATH_DECOMPOSITION_20261218_001 | 2bf3a53b | 7ee7e76b | bf91647b |
| M5_HISTORICAL_PATH_INPUT_SUPPORT_20261218_001 | 087d8a44 | 3b8ff0f6 | 012859c8 |

## Måletabeller

Radene nedenfor er aggregerte diagnoser fra det fryste forsøket. Punktum er desimalskilletegn i de maskinlesbare tabellene. Full presisjon, egne nevnere, retning, blokkfølsomhet, tidsfordelinger og kontrollsummer er bevart i RESULT.

<details>
<summary>2025 · 288 horisonter</summary>

R = referanse, M = modell, Δ = R − M. Rå feil er i bp². nT og nP viser antall kjente terminal- og baneutfall. B er gjennomsnittlig antall observerte M5 i kjent bane. De fire siste tellingene viser sikre rekkefølger fra ulikhetene, ukjent og antall kjente baner med bare én bar. Treff er fortegn på A.

```text
min	nT	nP	B	R_U	M_U	R_D	M_D	R_W	M_W	R_A	M_A	R_norm	M_norm	ΔW_norm	ΔA_norm	Δkryss	Δsum	SE_uke	treff_R	treff_M	topp_først	bunn_først	ukjent	én_bar
5	70390	70390	1	25.32542	20.19884	32.14431	26.15315	51.44342	29.25572	63.49603	63.44827	1.013526	0.8172062	0.1963713	0.0004227253	-0.0004743026	0.1963197	0.0437852	0.4988777	0.5000568	0	0	70390	70390
10	70134	70177	1.999302	48.96373	39.0716	65.23442	53.30502	101.1259	57.55381	127.2704	127.1994	0.9946171	0.8041794	0.1908517	0.000310948	-0.0007250381	0.1904377	0.0439932	0.4976132	0.4976417	25669	27543	16965	49
15	69878	69965	2.997899	71.82189	57.49057	98.90131	80.94477	150.0091	85.55187	191.4373	191.3188	0.9830416	0.7967259	0.1869382	0.000343767	-0.0009663429	0.1863156	0.04386515	0.4977918	0.4983921	30456	32592	6917	49
20	69620	69753	3.995785	94.47664	75.87344	132.8314	109.0393	198.4776	113.8168	256.1385	256.0086	0.9765648	0.794002	0.1833991	0.0002813621	-0.001117642	0.1825628	0.04368004	0.4966955	0.4967672	31903	34299	3551	49
25	69364	69542	4.992954	116.6718	93.98531	166.8767	137.2856	246.5125	142.1035	320.5844	320.4384	0.9707966	0.7913833	0.1804192	0.0002523401	-0.001258223	0.1794133	0.04347673	0.495269	0.4951109	32448	35026	2068	49
30	69107	69331	5.989399	138.9413	112.2427	200.9278	165.5974	294.2048	170.2883	385.5334	385.3919	0.9667943	0.7899171	0.1780549	0.0002033563	-0.001381072	0.1768771	0.0433083	0.4945551	0.4937041	32655	35399	1277	49
35	68853	69120	6.985113	161.4104	130.7945	234.5466	193.4551	341.5789	198.3162	450.335	450.1831	0.9628316	0.7880717	0.1760571	0.0001866942	-0.001483911	0.1747599	0.04310498	0.4937355	0.4928675	32678	35578	864	49
40	68596	68910	7.98009	184.0101	149.6328	268.1202	221.3223	388.7703	226.5819	515.4904	515.3282	0.9596384	0.7870055	0.1740339	0.0001739938	-0.001574999	0.1726329	0.04286405	0.4928312	0.4919025	32673	35589	648	49
45	68338	68700	8.974323	206.6228	168.5068	301.9329	249.5641	435.9394	255.0875	581.1719	581.0542	0.9568465	0.7862909	0.1720693	0.0001119757	-0.001625741	0.1705556	0.0426216	0.4915575	0.4905677	32638	35538	524	49
50	68081	68490	9.967806	229.1615	187.4396	335.584	277.6263	482.6963	283.4086	646.7946	646.7233	0.9540528	0.7853947	0.1702825	6.090787e-05	-0.001685328	0.1686581	0.04245674	0.4909622	0.4897357	32569	35514	407	49
55	67823	68280	10.96053	251.6848	206.4406	369.2095	305.676	529.286	311.7622	712.5027	712.4711	0.9516983	0.7847466	0.1686663	2.454527e-05	-0.001739056	0.1669517	0.04232096	0.4912273	0.4903779	32475	35465	340	49
60	67566	68070	11.95249	274.052	225.3236	402.5746	333.376	575.6998	339.8202	777.5534	777.579	0.9498203	0.7841127	0.1674943	-1.823625e-05	-0.001768439	0.1657076	0.04230216	0.4905979	0.4895402	32330	35452	288	49
65	67510	67860	12.94368	296.0094	243.8976	436.1005	361.3186	621.7987	367.9699	842.421	842.4624	0.9477057	0.7833158	0.1662152	-2.709387e-05	-0.001798254	0.1643899	0.0422399	0.4908193	0.4895962	32196	35419	245	49
70	67449	67650	13.93409	317.8755	262.5172	469.6518	389.2842	667.5774	396.094	907.4772	907.5087	0.9454232	0.7824008	0.1648699	-1.913866e-05	-0.001828337	0.1630224	0.0421935	0.4901848	0.4894309	32118	35314	218	49
75	67391	67440	14.92371	339.5204	281.0269	503.3618	417.3684	712.9595	424.0077	972.805	972.783	0.9430703	0.7813695	0.1635485	1.245165e-05	-0.00186014	0.1617008	0.04215091	0.4891459	0.4882711	32024	35219	197	49
80	67332	67230	15.91254	361.2187	299.7116	537.0387	445.3843	758.0006	451.8191	1038.514	1038.373	0.9407728	0.7803726	0.1622187	7.492339e-05	-0.001893469	0.1604002	0.04211516	0.4887401	0.4879667	31919	35131	180	49
85	67273	67021	16.90057	383.1147	318.6621	570.7915	473.3786	802.8014	479.4047	1105.011	1104.677	0.9388853	0.7796338	0.1610112	0.0001663428	-0.001926051	0.1592515	0.04213864	0.4879814	0.4873398	31813	35040	168	49
90	67214	66812	17.88779	405.2484	337.8437	604.3073	501.1889	847.3156	506.788	1171.796	1171.277	0.936921	0.7787809	0.1598497	0.000243384	-0.001953034	0.1581401	0.04218613	0.4879513	0.4875322	31736	34919	157	49
95	67154	66603	18.87419	427.1687	356.9082	637.1781	528.4136	891.4291	534.1087	1237.265	1236.535	0.9343369	0.7773432	0.1586486	0.0003239469	-0.001978848	0.1569937	0.04220405	0.4884315	0.4885065	31625	34829	149	49
100	67096	66394	19.85978	448.9477	375.9763	669.7042	555.219	935.2092	561.3559	1302.095	1301.035	0.9314151	0.7755536	0.1574271	0.0004462611	-0.002011835	0.1558615	0.04223092	0.4881616	0.4890803	31487	34763	144	49
105	67038	66185	20.84453	470.5808	395.021	702.2655	582.1015	978.7296	588.6638	1366.963	1365.581	0.928576	0.773888	0.1561776	0.0005532077	-0.002042736	0.154688	0.04224559	0.4876331	0.4889628	31383	34664	138	49
110	66979	65976	21.82844	492.1317	414.0566	734.9641	609.2684	1021.845	615.9725	1432.347	1430.677	0.9260147	0.7725579	0.1548863	0.0006370034	-0.00206646	0.1534568	0.04223148	0.4877986	0.4895417	31266	34574	136	49
115	66922	65767	22.8115	513.472	432.9745	767.776	636.6584	1064.783	643.4895	1497.713	1495.776	0.9234926	0.7713208	0.1535524	0.000706003	-0.002086655	0.1521718	0.04219953	0.4871136	0.4893944	31147	34485	135	49
120	66863	65558	23.79371	534.7954	451.8458	800.5551	663.9346	1107.552	670.674	1563.149	1560.887	0.9210238	0.7699721	0.1523681	0.0007888334	-0.002105249	0.1510517	0.04216807	0.4865768	0.4890784	31037	34387	134	49
125	66804	65349	24.77505	555.8747	470.6603	832.7039	690.5438	1149.567	697.483	1627.59	1624.925	0.9182068	0.7682873	0.151153	0.000891166	-0.002124683	0.1499195	0.04208682	0.4862814	0.4890511	30920	34295	134	49
130	66746	65140	25.75553	576.7364	489.3782	864.8121	717.1417	1191.217	724.2216	1691.879	1688.818	0.915476	0.7666914	0.1499423	0.0009828676	-0.002140514	0.1487846	0.04200791	0.4863064	0.4893614	30809	34200	131	49
135	66688	64931	26.73512	597.2955	507.8855	896.4603	743.4592	1231.866	750.5043	1755.646	1752.185	0.9124776	0.7649073	0.1486544	0.001068656	-0.002152713	0.1475703	0.04188237	0.4857772	0.4898893	30699	34102	130	49
140	66630	64722	27.71382	617.9237	526.5327	928.3837	770.0668	1272.581	777.025	1820.034	1816.174	0.9100246	0.7636096	0.1474262	0.001148405	-0.002159572	0.146415	0.04176162	0.4854145	0.4902352	30577	34016	129	49
145	66571	64513	28.69163	638.4925	545.1833	959.8087	796.351	1312.71	803.3139	1883.893	1879.755	0.9074739	0.7622597	0.1461899	0.001187576	-0.002163212	0.1452142	0.04162948	0.485096	0.4903198	30423	33960	130	49
150	66514	64304	29.66853	659.0281	563.8138	990.648	822.1676	1352.395	829.4271	1946.958	1942.536	0.9048853	0.7608424	0.1449861	0.001225931	-0.002169183	0.1440428	0.04150125	0.4846977	0.4895496	30281	33896	127	49
155	66456	64095	30.64451	679.2394	582.2651	1021.452	847.9368	1391.828	855.5418	2009.554	2004.862	0.9021569	0.7593019	0.1437775	0.001257895	-0.002180396	0.142855	0.04136978	0.4846556	0.4890553	30155	33815	125	49
160	66398	63886	31.61957	699.4344	600.7479	1052.018	873.4391	1431.192	881.6523	2071.713	2066.722	0.8994072	0.757687	0.142619	0.0012953	-0.002194047	0.1417203	0.04125237	0.4841906	0.488636	30052	33711	123	49
165	66340	63677	32.5937	719.2555	618.9991	1082.752	899.1964	1469.92	907.579	2134.095	2128.812	0.8966553	0.7561246	0.1414104	0.001328584	-0.002208272	0.1405307	0.04111958	0.4843664	0.4885437	29946	33610	121	49
170	66282	63468	33.56688	739.0331	637.29	1113.926	925.3965	1508.435	933.475	2197.483	2191.898	0.89428	0.7549057	0.1402324	0.001362265	-0.002220355	0.1393743	0.04099165	0.4841968	0.4883878	29842	33507	119	49
175	66224	63259	34.53912	758.5779	655.4492	1145.197	951.7303	1546.578	959.2905	2260.972	2255.069	0.8919729	0.7537537	0.1390547	0.001397808	-0.002233315	0.1382192	0.04086038	0.4837889	0.4880254	29719	33421	119	49
180	66166	63050	35.51039	778.1739	673.6765	1177.099	978.6876	1584.701	985.0909	2325.844	2319.637	0.8900752	0.7529538	0.1379394	0.001427763	-0.002245671	0.1371215	0.04073452	0.4841554	0.4883743	29625	33306	119	49
185	66108	62841	36.48069	797.7103	691.9972	1209.557	1006.141	1622.64	1010.93	2391.895	2385.347	0.888701	0.7526323	0.1368716	0.001465172	-0.002268142	0.1360686	0.04062176	0.4841584	0.4885027	29510	33213	118	49
190	66050	62632	37.45001	817.4229	710.3603	1242.186	1033.773	1660.391	1036.38	2458.828	2451.887	0.8874806	0.7523624	0.1358955	0.001511554	-0.002288867	0.1351182	0.04051669	0.4841615	0.488632	29393	33122	117	49
195	65992	62423	38.41834	837.0597	728.6595	1274.884	1061.406	1698.009	1061.705	2525.879	2518.426	0.8862726	0.7520408	0.1349626	0.001580818	-0.002311651	0.1342318	0.04042421	0.4845169	0.4887622	29268	33038	117	49
200	65934	62214	39.38567	856.2678	746.5908	1307.576	1088.988	1735.153	1086.655	2592.534	2584.503	0.8849449	0.7515608	0.1340557	0.001660188	-0.002331825	0.1333841	0.04033178	0.4846176	0.4891664	29165	32932	117	49
205	65876	62005	40.35199	875.2017	764.3465	1339.993	1116.152	1772.178	1111.483	2658.212	2649.514	0.8834374	0.7508489	0.1331899	0.001753397	-0.002354789	0.1325885	0.04025913	0.4844287	0.489009	29061	32826	118	49
210	65817	61796	41.31729	894.2497	782.1139	1372.391	1143.262	1809.114	1135.958	2724.167	2714.794	0.8819932	0.7501147	0.1324107	0.001843682	-0.002375841	0.1318785	0.04020938	0.4841737	0.4889799	28959	32722	115	49
215	65764	61587	42.28155	912.8936	799.5709	1404.791	1170.26	1845.962	1160.473	2789.406	2779.189	0.8804509	0.749246	0.1316446	0.001962264	-0.002401902	0.1312049	0.04015721	0.4842743	0.489048	28863	32609	115	49
220	65711	61378	43.24478	931.7063	817.1991	1437.097	1197.403	1882.237	1184.782	2855.37	2844.421	0.8790069	0.7485307	0.1308436	0.002053987	-0.002421398	0.1304762	0.04008961	0.4836586	0.4891003	28766	32497	115	49
225	65658	61169	44.20695	950.464	834.7154	1468.793	1224.046	1917.7	1208.409	2920.814	2909.113	0.8773829	0.747622	0.1300547	0.002145353	-0.00243912	0.1297609	0.04000823	0.4838235	0.4894309	28670	32383	116	49
230	65605	60960	45.16806	969.1711	852.1798	1500.606	1250.695	1952.984	1231.7	2986.57	2974.05	0.8757801	0.7466752	0.1293187	0.002244842	-0.002458674	0.1291049	0.03993665	0.4835138	0.4893865	28574	32271	115	49
235	65552	60751	46.1281	987.8058	869.5897	1532.742	1277.727	1988.211	1254.974	3052.884	3039.659	0.8743029	0.7458558	0.1286038	0.002319618	-0.002476251	0.1284472	0.03987176	0.4836957	0.4896216	28470	32167	114	49
240	65499	60542	47.08705	1006.385	886.8232	1564.843	1304.675	2023.431	1277.995	3119.025	3105.001	0.8728332	0.7449598	0.1279583	0.002407326	-0.002492259	0.1278734	0.03981797	0.483912	0.490552	28370	32058	114	49
245	65446	60333	48.0449	1025.001	904.0578	1596.825	1331.591	2058.447	1300.903	3185.206	3170.394	0.8713656	0.7440625	0.12732	0.002489453	-0.002506276	0.1273031	0.03975212	0.4838977	0.4908093	28277	31943	113	49
250	65393	60124	49.00165	1043.554	921.1413	1628.691	1358.186	2093.366	1323.201	3251.125	3235.454	0.8698109	0.7429753	0.126782	0.002579727	-0.00252606	0.1268356	0.03971268	0.4838999	0.4908023	28187	31824	113	49
255	65340	59915	49.95727	1062.131	938.2322	1660.568	1384.809	2128.116	1345.316	3317.282	3300.767	0.8682816	0.7419029	0.1262625	0.002663776	-0.002547549	0.1263787	0.03967994	0.4841025	0.4916465	28090	31712	113	49
260	65287	59706	50.91177	1080.787	955.4373	1692.541	1411.266	2162.875	1367.176	3383.782	3366.229	0.8667907	0.7407945	0.1257939	0.002774884	-0.002572628	0.1259961	0.03967269	0.4837035	0.4920109	27995	31598	113	49
265	65234	59497	51.86512	1099.185	972.4456	1724.27	1437.382	2197.417	1388.863	3449.493	3430.792	0.8651764	0.7395444	0.1253342	0.002898835	-0.002601008	0.125632	0.03967389	0.4837723	0.4921761	27913	31471	113	49
270	65181	59288	52.81732	1117.822	989.5524	1755.644	1463.194	2231.911	1410.152	3515.02	3495.342	0.8636206	0.7383047	0.1249476	0.002992121	-0.002623909	0.1253158	0.03970156	0.4838753	0.4924437	27813	31362	113	49
275	65128	59079	53.76834	1136.578	1006.86	1787.184	1489.173	2266.279	1431.499	3581.246	3560.567	0.8621382	0.7371618	0.1245369	0.003085065	-0.002645496	0.1249765	0.03973621	0.483759	0.4926116	27728	31239	112	49
280	65075	58870	54.71819	1155.381	1024.186	1818.629	1514.913	2300.628	1452.508	3647.391	3625.691	0.8606579	0.7359665	0.1241833	0.003177454	-0.002669377	0.1246914	0.03978701	0.483557	0.4934941	27645	31113	112	49
285	65022	58661	55.66685	1174.28	1041.54	1849.859	1540.513	2335.013	1473.625	3713.266	3690.482	0.8591679	0.7347567	0.1238286	0.003275243	-0.002692581	0.1244112	0.03981888	0.4838479	0.4941955	27568	30981	112	49
290	64969	58452	56.6143	1192.974	1058.689	1880.973	1565.932	2369.376	1494.528	3778.518	3754.713	0.8575506	0.7334045	0.1235001	0.003360529	-0.00271447	0.1241461	0.03985045	0.48385	0.4944399	27503	30837	112	49
295	64916	58243	57.56053	1211.828	1075.982	1912.088	1591.257	2403.645	1515.067	3844.186	3819.411	0.8560015	0.7320868	0.1232151	0.003435441	-0.002735846	0.1239147	0.0398898	0.4841784	0.495596	27413	30718	112	49
300	64863	58034	58.50553	1230.614	1093.188	1943.086	1616.49	2437.849	1535.43	3909.552	3883.927	0.8544149	0.7307308	0.1229493	0.00349123	-0.00275635	0.1236842	0.03993148	0.4839232	0.496123	27344	30577	113	49
305	64810	57825	59.44929	1249.279	1110.319	1974.177	1641.638	2472.206	1555.77	3974.706	3948.144	0.8528459	0.7293557	0.1227121	0.003556724	-0.002778593	0.1234902	0.03998346	0.4834933	0.4965499	27270	30443	112	49
310	64757	57616	60.39178	1267.985	1127.524	2005.522	1667.162	2506.639	1576.588	4040.376	4012.783	0.8513631	0.728107	0.1224254	0.003632069	-0.002801315	0.1232561	0.04001719	0.4838587	0.4971362	27188	30317	111	49
315	64704	57407	61.33301	1286.767	1144.861	2036.761	1692.495	2540.951	1597.261	4106.104	4077.45	0.8499235	0.7268896	0.1221521	0.003708944	-0.002827182	0.1230339	0.04006051	0.4837563	0.4973784	27105	30191	111	49
320	64651	57198	62.27295	1305.497	1162.073	2067.774	1717.711	2575.284	1617.936	4171.257	4141.632	0.8484231	0.7256168	0.1218851	0.003771773	-0.002850571	0.1228063	0.04011014	0.4836708	0.4974649	27018	30069	111	49
325	64598	56989	63.21158	1324.343	1179.417	2098.575	1742.512	2609.49	1638.261	4236.347	4205.596	0.8469166	0.7242906	0.1216486	0.003851653	-0.002874249	0.122626	0.04018909	0.4834617	0.4977101	26915	29963	111	49
330	64545	56780	64.14891	1343.326	1196.824	2129.559	1767.377	2643.79	1658.407	4301.979	4269.996	0.845493	0.723002	0.1214473	0.003941892	-0.002898212	0.122491	0.0402797	0.483621	0.4980451	26810	29859	111	49
335	64492	56571	65.0849	1362.437	1214.331	2160.832	1792.518	2678.352	1678.66	4368.186	4335.039	0.8441526	0.7217896	0.1212614	0.004020707	-0.002919202	0.1223629	0.04038272	0.4833749	0.4987361	26700	29759	112	49
340	64439	56362	66.01955	1381.821	1232.132	2191.962	1817.553	2713.14	1699.058	4434.427	4400.312	0.8428482	0.7206295	0.1210854	0.004073454	-0.002940139	0.1222187	0.04047942	0.4833576	0.4986516	26592	29659	111	49
345	64386	56153	66.95284	1401.436	1250.061	2222.73	1842.187	2747.784	1719.043	4500.549	4465.453	0.8415207	0.7194143	0.1209414	0.00412601	-0.002960984	0.1221064	0.04058282	0.4831621	0.498887	26467	29575	111	49
350	64333	55944	67.88476	1420.93	1267.994	2253.528	1866.611	2782.535	1739.058	4566.381	4530.152	0.8401659	0.7181528	0.1208037	0.004194227	-0.002984825	0.1220131	0.04069284	0.4836086	0.4997319	26357	29476	111	49
355	64280	55735	68.81529	1440.075	1285.525	2284.419	1890.816	2817.456	1758.785	4631.533	4593.897	0.8387998	0.7167934	0.1207222	0.004291661	-0.003007465	0.1220064	0.04081949	0.4838073	0.4998475	26245	29379	111	49
360	64227	55526	69.74441	1459.081	1302.831	2315.614	1915.188	2852.776	1778.478	4696.616	4657.56	0.8374534	0.7154125	0.1206851	0.004387455	-0.003031573	0.1220409	0.04096907	0.4835933	0.5001981	26134	29281	111	49
365	64174	55317	70.67211	1477.75	1319.788	2346.786	1939.462	2888.166	1798.19	4760.905	4720.31	0.8360455	0.7139539	0.1206507	0.00449352	-0.003052674	0.1220916	0.04110071	0.4837573	0.5012022	26020	29186	111	49
370	64121	55108	71.59837	1496.293	1336.639	2377.812	1963.38	2923.409	1817.678	4824.802	4782.36	0.8345747	0.7124024	0.1206199	0.004629795	-0.003077325	0.1221724	0.04124794	0.4835051	0.5015787	25907	29090	111	49
375	64068	54899	72.52318	1515.15	1353.698	2408.906	1987.596	2958.557	1837.024	4889.556	4845.565	0.8332059	0.7109813	0.1205911	0.0047301	-0.003096472	0.1222247	0.0413884	0.4832511	0.5022314	25788	28999	112	49
380	64015	54690	73.44652	1533.964	1370.805	2440.25	2011.835	2993.778	1856.322	4954.649	4908.958	0.8319436	0.7096392	0.1205799	0.004843591	-0.003119129	0.1223044	0.0415314	0.4829585	0.5025782	25661	28917	112	49
385	63962	54481	74.36837	1552.772	1387.794	2471.654	2036.141	3029.17	1875.524	5019.683	4972.346	0.8307117	0.7083099	0.1205964	0.004948319	-0.00314294	0.1224017	0.04166454	0.4826086	0.5027074	25544	28826	111	49
390	63909	54272	75.28871	1571.776	1404.924	2503.214	2060.656	3064.717	1894.683	5085.262	5036.477	0.8295926	0.707093	0.1206328	0.005029909	-0.003163039	0.1224997	0.0417929	0.4821639	0.5027086	25425	28736	111	49
395	63856	54063	76.20754	1590.922	1422.128	2534.758	2085.366	3100.349	1914.102	5151.011	5100.884	0.8285843	0.7060082	0.1206588	0.005098656	-0.003181407	0.1225761	0.04190087	0.4820487	0.5029318	25312	28640	111	49
400	63803	53854	77.12482	1610.106	1439.352	2566.271	2109.97	3136.036	1933.322	5216.718	5165.321	0.8276116	0.7049421	0.1207106	0.00515852	-0.003199591	0.1226696	0.04200981	0.4819326	0.5033424	25187	28556	111	49
405	63750	53645	78.04054	1629.037	1456.168	2597.309	2134.49	3171.733	1952.803	5280.959	5228.514	0.8265634	0.7038399	0.1207442	0.005195131	-0.003215845	0.1227234	0.04209621	0.481536	0.5031224	25073	28461	111	49
410	63697	53436	78.95469	1647.731	1472.754	2628.114	2159.062	3207.313	1972.512	5344.378	5291.119	0.8254452	0.7027235	0.1207421	0.005207818	-0.003228123	0.1227218	0.04216567	0.481155	0.503013	24964	28361	111	49
415	63644	53227	79.86725	1665.642	1488.707	2659.362	2183.731	3242.697	1992.205	5407.311	5352.67	0.82432	0.7015606	0.1207286	0.005275241	-0.003244534	0.1227593	0.04222495	0.4811092	0.5032596	24858	28258	111	49
420	63591	53018	80.77819	1682.913	1504.088	2690.725	2208.129	3277.956	2011.598	5469.32	5412.836	0.8231913	0.7003289	0.1207441	0.005385619	-0.003267324	0.1228624	0.04229165	0.481346	0.5033951	24744	28164	110	49
425	63538	52809	81.6875	1699.627	1518.874	2722.288	2233.145	3313.177	2031.924	5530.653	5472.116	0.8221789	0.6992563	0.1206899	0.005514051	-0.003281343	0.1229226	0.04233424	0.4815088	0.503721	24640	28059	110	49
430	63485	52600	82.59515	1716.469	1533.73	2754.038	2258.525	3348.457	2052.221	5592.558	5532.289	0.8212506	0.6982882	0.1206453	0.005609472	-0.003292346	0.1229624	0.04238675	0.4815019	0.5040304	24521	27969	110	49
435	63432	52391	83.50114	1732.83	1548.096	2786.016	2284.092	3383.631	2072.447	5654.061	5591.93	0.8203066	0.6972949	0.1206016	0.005714749	-0.00330465	0.1230117	0.04244897	0.4812468	0.503827	24402	27879	110	49
440	63379	52182	84.40543	1749.2	1562.539	2817.537	2309.657	3418.188	2092.86	5715.285	5651.532	0.8193659	0.6963898	0.1204957	0.005796193	-0.003315781	0.1229761	0.04247517	0.4812771	0.5031428	24276	27796	110	49
445	63326	51973	85.30801	1765.919	1577.24	2847.824	2334.365	3452.474	2113.411	5775.011	5709.797	0.8183751	0.6954679	0.1203645	0.005861891	-0.003319182	0.1229072	0.04247203	0.4810382	0.5032998	24149	27714	110	49
450	63273	51764	86.20885	1782.153	1591.562	2878.669	2359.393	3486.584	2134.005	5835.06	5767.906	0.8174718	0.6946043	0.1202274	0.005969212	-0.003329131	0.1228675	0.04249751	0.4808941	0.5036898	24023	27631	110	49
455	63220	51555	87.10794	1799.161	1606.605	2909.313	2384.764	3520.588	2155.194	5896.361	5827.544	0.8168101	0.6940437	0.1200469	0.00605045	-0.003330901	0.1227665	0.04247972	0.4805741	0.5031132	23891	27554	110	49
460	63167	51346	88.00526	1816.35	1621.943	2939.408	2409.621	3554.494	2176.473	5957.022	5886.656	0.8161293	0.6934854	0.1198577	0.006120291	-0.003334115	0.1226439	0.04245499	0.4802906	0.503233	23761	27475	110	49
465	63114	51137	88.90078	1833.782	1637.46	2969.639	2434.831	3588.461	2197.944	6018.381	5946.638	0.8155632	0.6930585	0.1196672	0.006174115	-0.003336578	0.1225047	0.04243227	0.4799851	0.5031973	23636	27391	110	49
470	63061	50928	89.79447	1850.955	1652.706	2999.849	2459.907	3622.359	2219.329	6079.249	6005.898	0.8150213	0.6926214	0.1194894	0.006246934	-0.003336416	0.1223999	0.04241375	0.4801092	0.50377	23511	27307	110	49
475	63008	50719	90.68633	1868.197	1668.323	3030.612	2485.33	3656.469	2241.062	6141.148	6066.244	0.8146081	0.6923295	0.1193066	0.006313753	-0.003341722	0.1222786	0.04240022	0.4800962	0.5038349	23390	27219	110	49
480	62955	50510	91.57632	1885.217	1683.648	3061.399	2510.658	3690.797	2262.774	6202.436	6125.838	0.8141935	0.6919977	0.11915	0.006391064	-0.003345328	0.1221957	0.04239766	0.4800634	0.5041576	23270	27130	110	49
485	62902	50301	92.46442	1901.798	1698.965	3091.072	2534.748	3724.239	2284.474	6261.501	6182.951	0.8136165	0.691545	0.118935	0.006488777	-0.003352331	0.1220715	0.04237483	0.4800899	0.5042643	23152	27039	110	49
490	62849	50092	93.35061	1918.631	1714.415	3121.722	2559.713	3757.93	2305.974	6322.776	6242.282	0.813268	0.6912789	0.1187648	0.006584098	-0.003359802	0.1219891	0.04238819	0.4797972	0.5041524	23043	26939	110	49
495	62796	49883	94.23487	1935.463	1729.879	3151.956	2584.4	3791.481	2327.528	6383.357	6301.031	0.8128664	0.6909815	0.118583	0.006668552	-0.003366625	0.1218849	0.04239161	0.4796825	0.50426	22930	26843	110	49
500	62743	49674	95.11716	1952.207	1745.352	3181.864	2608.562	3825.017	2349.017	6443.124	6358.81	0.8124372	0.6906359	0.1184121	0.006764061	-0.003374841	0.1218014	0.04240166	0.4800097	0.5043484	22806	26758	110	49
505	62690	49465	95.99747	1968.942	1760.964	3211.288	2632.352	3857.957	2370.064	6502.505	6416.569	0.8119918	0.6903062	0.1182392	0.006829105	-0.003382715	0.1216856	0.04241303	0.4802183	0.5048822	22685	26670	110	49
510	62637	49256	96.87577	1985.961	1776.599	3241.01	2656.473	3891.074	2390.987	6562.868	6475.156	0.8117026	0.6900846	0.1181025	0.006905583	-0.003390066	0.121618	0.04245047	0.4802258	0.5050349	22557	26589	110	49
515	62584	49047	97.75203	2002.64	1792.343	3269.942	2679.89	3924.23	2413.008	6620.932	6531.458	0.8115543	0.6900447	0.1179316	0.006982362	-0.003404372	0.1215096	0.04244287	0.4803148	0.5051277	22433	26504	110	49
520	62531	48838	98.62623	2018.971	1807.598	3299.245	2703.664	3957.474	2435.365	6678.958	6587.159	0.8114048	0.6899755	0.1177432	0.007101122	-0.003414951	0.1214294	0.04243384	0.4801384	0.5052828	22307	26421	110	49
525	62478	48629	99.49834	2035.353	1822.674	3328.062	2727.494	3990.482	2458.13	6736.347	6642.205	0.8113086	0.6899822	0.1175249	0.007220301	-0.003418875	0.1213263	0.04238968	0.4800222	0.5050896	22178	26341	110	49
530	62425	48420	100.3683	2051.682	1837.91	3357.234	2751.581	4023.023	2480.933	6794.811	6698.047	0.811282	0.6900722	0.1172748	0.007358769	-0.003423754	0.1212098	0.04233619	0.4800289	0.504936	22049	26261	110	49
535	62372	48211	101.2362	2068.068	1853.325	3385.736	2774.962	4054.885	2503.036	6852.724	6753.539	0.8111514	0.6900747	0.1170288	0.007479806	-0.003431869	0.1210767	0.04228109	0.479932	0.5045322	21912	26189	110	49
540	62319	48002	102.1019	2084.539	1868.794	3414.119	2798.415	4086.505	2524.971	6910.811	6809.447	0.8110321	0.6901061	0.116783	0.007580808	-0.003437842	0.120926	0.04221481	0.4798758	0.5045415	21779	26113	110	49
545	62266	47793	102.9654	2100.943	1884.265	3442.8	2821.711	4118.232	2546.687	6969.255	6865.265	0.8109972	0.6901601	0.1165739	0.007713789	-0.003450555	0.1208371	0.04217937	0.4794844	0.5044253	21654	26029	110	49
550	62213	47584	103.8266	2116.888	1899.504	3471.627	2845.29	4150.18	2569.284	7026.85	6920.304	0.8109081	0.6902139	0.1163194	0.007839394	-0.003464571	0.1206942	0.04212462	0.4794889	0.5046864	21530	25944	110	49
555	62160	47375	104.6856	2133.054	1914.978	3500.653	2869.116	4181.904	2591.645	7085.51	6976.543	0.8108956	0.6903477	0.1160711	0.007953387	-0.003476583	0.1205479	0.04207195	0.479219	0.5047599	21410	25855	110	49
560	62108	47167	105.5424	2148.644	1929.989	3530.083	2893.186	4213.716	2614.319	7143.738	7032.031	0.8108622	0.6904507	0.1158109	0.008088579	-0.003487874	0.1204116	0.04202675	0.4787669	0.5050777	21297	25759	111	49
565	62056	46959	106.397	2164.179	1945.025	3559.512	2917.314	4245.282	2637.018	7202.1	7087.66	0.8108499	0.6905876	0.1155386	0.008221435	-0.003497741	0.1202623	0.04198866	0.4784386	0.5053983	21180	25668	111	49
570	62003	46751	107.2491	2180.097	1960.404	3588.726	2941.42	4276.741	2659.671	7260.905	7143.978	0.8108147	0.6907287	0.1152605	0.008334223	-0.003508647	0.1200861	0.04194259	0.4779791	0.5056576	21066	25574	111	49
575	61951	46543	108.099	2196.057	1975.841	3617.93	2965.527	4308.404	2682.452	7319.57	7200.284	0.8107673	0.6908612	0.1149897	0.008436118	-0.003519709	0.1199061	0.04189592	0.4778592	0.5056829	20959	25473	111	49
580	61898	46335	108.9464	2212.31	1991.318	3646.98	2989.817	4340.185	2705.473	7378.395	7256.796	0.810717	0.6909996	0.1147111	0.008532824	-0.003526585	0.1197173	0.04182409	0.477544	0.5060537	20850	25374	111	49
585	61845	46127	109.7913	2228.397	2006.688	3676.457	3014.287	4372.418	2728.934	7437.29	7313.015	0.8106983	0.691141	0.1144355	0.008653251	-0.003531512	0.1195573	0.04176245	0.4768574	0.5061027	20752	25264	111	49
590	61792	45919	110.6338	2244.045	2021.732	3706.132	3038.739	4404.77	2752.45	7495.585	7368.492	0.8106339	0.6912238	0.1141677	0.008781563	-0.003539171	0.1194101	0.04170206	0.4764041	0.5059997	20656	25152	111	49
595	61739	45711	111.4738	2259.748	2036.942	3736.208	3063.479	4437.348	2776.516	7554.564	7424.327	0.8106076	0.6913469	0.1138783	0.008929976	-0.003547673	0.1192606	0.04163815	0.4763405	0.5062239	20558	25042	111	49
600	61687	45503	112.3113	2275.258	2052.031	3766.395	3088.177	4470.094	2800.646	7613.211	7479.769	0.8105489	0.6914287	0.1135973	0.009080058	-0.003557155	0.1191202	0.0415816	0.4761444	0.5064721	20460	24932	111	49
605	61634	45295	113.1462	2290.775	2067.323	3797.023	3113.58	4502.551	2825.177	7673.046	7536.63	0.8105124	0.6915969	0.1132686	0.009211787	-0.003565003	0.1189154	0.0415057	0.4754609	0.5061707	20370	24815	110	49
610	61581	45087	113.9784	2306.512	2082.579	3827.451	3138.905	4535.354	2849.441	7732.571	7593.526	0.8105122	0.6917703	0.1129877	0.009318587	-0.00356428	0.118742	0.04144946	0.4753033	0.5064209	20276	24703	108	49
615	61529	44880	114.8082	2322.998	2098.562	3857.313	3164.292	4567.723	2873.672	7792.901	7652.035	0.810531	0.6920391	0.1126832	0.009370006	-0.003561343	0.1184919	0.04134576	0.4750223	0.5067736	20179	24596	105	49
620	61475	44673	115.6354	2339.002	2113.978	3886.939	3189.355	4600.04	2897.877	7851.843	7708.79	0.8104394	0.6921728	0.1123793	0.009444581	-0.003557314	0.1182666	0.04124569	0.4749401	0.5068834	20082	24488	103	49
625	61422	44466	116.4598	2355.095	2129.345	3916.782	3214.954	4632.713	2922.171	7911.042	7766.427	0.810378	0.6923551	0.1120961	0.009477002	-0.003550287	0.1180229	0.04113925	0.4746548	0.5069716	19982	24382	102	49
630	61370	44259	117.2814	2371.331	2144.845	3946.883	3240.663	4665.839	2946.633	7970.589	7824.382	0.8103552	0.6925555	0.1118341	0.009510741	-0.00354513	0.1177997	0.04103302	0.4738697	0.5073318	19883	24275	101	49
635	61316	44052	118.1003	2387.594	2160.368	3976.743	3266.124	4699.235	2971.522	8029.439	7881.462	0.8103004	0.6927189	0.1115639	0.009555358	-0.003537795	0.1175815	0.04091722	0.4733951	0.5074911	19782	24170	100	49
640	61265	43845	118.9164	2403.944	2176.006	4007.015	3291.929	4732.861	2996.717	8089.057	7939.154	0.8103152	0.6929428	0.1112932	0.009609281	-0.003530098	0.1173724	0.0407981	0.4730756	0.5075835	19681	24065	99	49
645	61212	43638	119.7295	2420.531	2191.98	4037.741	3317.991	4766.659	3022.031	8149.886	7997.913	0.8104278	0.6932488	0.1110309	0.009671828	-0.003523754	0.1171789	0.04069009	0.4725469	0.5074935	19575	23965	98	49
650	61159	43431	120.5398	2436.934	2207.765	4068.515	3343.953	4800.756	3047.53	8210.142	8055.906	0.8105247	0.693517	0.11078	0.009745612	-0.003517929	0.1170077	0.04057581	0.4716907	0.5072644	19473	23861	97	49
655	61106	43224	121.3471	2453.372	2223.537	4099.524	3370.354	4834.89	3073.287	8270.9	8114.497	0.8106408	0.6938214	0.1105167	0.009812213	-0.00350952	0.1168194	0.04045212	0.471451	0.5073108	19379	23749	96	49
660	61052	43017	122.1515	2470.209	2239.636	4130.578	3396.994	4868.999	3099.122	8332.575	8174.138	0.8107843	0.6941688	0.1102477	0.009869188	-0.003501391	0.1166155	0.04031281	0.4706279	0.507497	19283	23639	95	49
665	61000	42810	122.9528	2486.779	2255.539	4162.277	3423.912	4903.315	3124.981	8394.796	8233.921	0.8109801	0.6945294	0.1099952	0.009950588	-0.003495158	0.1164507	0.04018718	0.470264	0.5076384	19188	23527	95	49
670	60945	42603	123.751	2503.161	2271.266	4193.486	3450.225	4937.73	3150.689	8455.564	8292.293	0.8110632	0.694768	0.1097582	0.01002794	-0.003490898	0.1162953	0.04007829	0.470272	0.5079454	19095	23413	95	49
675	60894	42396	124.5461	2519.526	2286.871	4224.289	3476.359	4972.249	3176.422	8515.382	8350.038	0.8110769	0.6949516	0.1095277	0.01008434	-0.003486669	0.1161254	0.03997183	0.4699972	0.5081376	18998	23303	95	49
680	60842	42189	125.338	2535.85	2302.445	4255.918	3503.526	5007.022	3202.581	8576.514	8409.361	0.8112003	0.6952648	0.109293	0.0101243	-0.003481789	0.1159355	0.03987168	0.4694115	0.5081182	18902	23192	95	49
685	60788	41982	126.1267	2551.813	2317.676	4287.631	3530.769	5041.989	3229.118	8636.898	8467.772	0.8112465	0.6955062	0.109046	0.01017311	-0.003478827	0.1157403	0.03976251	0.469082	0.508718	18806	23081	95	49
690	60736	41775	126.9121	2567.68	2332.914	4319.413	3557.951	5077.421	3255.929	8696.764	8525.802	0.811274	0.6957272	0.1088125	0.01021297	-0.003478676	0.1155468	0.0396562	0.4684859	0.5091083	18707	22973	95	49
695	60683	41568	127.6942	2583.6	2348.155	4351.391	3585.383	5113.185	3283.112	8756.796	8583.964	0.8113122	0.6959618	0.1085802	0.01025427	-0.003484143	0.1153503	0.03954221	0.4684132	0.5091176	18609	22864	95	49
700	60629	41361	128.473	2599.839	2363.711	4383.402	3612.755	5149.443	3310.661	8817.038	8642.272	0.8113959	0.6962249	0.1083563	0.01029865	-0.003483974	0.115171	0.03943796	0.4684364	0.5089335	18512	22754	95	49
705	60576	41154	129.2483	2616.624	2379.731	4415.761	3640.832	5186.107	3338.96	8878.663	8702.166	0.8115604	0.6965984	0.1081116	0.0103302	-0.003479843	0.114962	0.03932607	0.4681683	0.5085775	18415	22644	95	49
710	60523	40947	130.0201	2632.945	2395.45	4448.475	3669.184	5222.983	3367.749	8939.857	8761.519	0.811646	0.6969106	0.1078469	0.01036698	-0.003478543	0.1147353	0.03920983	0.4677022	0.5087796	18322	22530	95	49
715	60471	40740	130.7885	2649.381	2411.271	4480.911	3697.477	5259.986	3396.56	9000.598	8820.937	0.8116546	0.6971743	0.1075847	0.01037273	-0.00347715	0.1144803	0.0390863	0.467673	0.5086892	18227	22418	95	49
720	60418	40533	131.5533	2666.184	2427.523	4513.778	3726.308	5297.002	3425.36	9062.92	8882.301	0.8117329	0.6975275	0.1073252	0.0103572	-0.003476972	0.1142054	0.03896786	0.4674709	0.50882	18128	22310	95	49
725	60364	40326	132.3144	2682.799	2443.533	4547.433	3755.682	5334.2	3454.185	9126.262	8944.245	0.8118683	0.6979028	0.1070787	0.01036704	-0.00348019	0.1139655	0.03885429	0.4675644	0.5088033	18034	22197	95	49
730	60311	40119	133.0718	2699.559	2459.465	4580.943	3785.194	5371.929	3483.518	9189.075	9005.802	0.8119647	0.6982451	0.1068315	0.01036816	-0.003480037	0.1137196	0.03872685	0.4672848	0.5084125	17933	22091	95	49
735	60257	39912	133.8255	2716.49	2475.54	4614.947	3815.165	5409.888	3513.033	9252.987	9068.377	0.8121173	0.6986361	0.1065892	0.01037369	-0.00348162	0.1134812	0.03859648	0.4671527	0.5083935	17833	21984	95	49
740	60205	39705	134.5754	2733.422	2491.689	4649.101	3845.128	5448.046	3542.552	9317	9131.084	0.8122524	0.699003	0.106357	0.0103771	-0.003484745	0.1132494	0.03847163	0.4667422	0.5081224	17728	21882	95	49
745	60151	39498	135.3215	2749.953	2507.475	4683.803	3875.763	5486.404	3572.527	9381.107	9193.947	0.8123829	0.6993816	0.1061123	0.01037682	-0.003487847	0.1130013	0.0383371	0.4667072	0.5083295	17624	21779	95	49
750	60098	39291	136.0636	2766.369	2522.942	4718.872	3906.832	5525.155	3602.547	9445.328	9257.001	0.8125378	0.6997645	0.1058902	0.01037232	-0.003489225	0.1127733	0.0382001	0.46629	0.5084625	17523	21673	95	49
755	60046	39084	136.8017	2783.297	2538.965	4754.542	3938.873	5564.1	3633.162	9511.578	9322.515	0.8127597	0.7002622	0.1056424	0.01034371	-0.0034886	0.1124975	0.03805471	0.4660219	0.5083922	17428	21561	95	49
760	59993	38877	137.5358	2800.494	2555.378	4790.562	3971.43	5603.457	3664.37	9578.657	9389.245	0.8130134	0.7008225	0.1053832	0.0102939	-0.00348622	0.1121909	0.03790526	0.4652622	0.5082182	17333	21449	95	49
765	59940	38670	138.2658	2817.615	2571.946	4826.482	4003.719	5643.003	3696.155	9645.193	9455.174	0.8132309	0.7013538	0.1051049	0.01025854	-0.003486265	0.1118771	0.03776795	0.4641583	0.5077838	17238	21337	95	49
770	59887	38463	138.9916	2834.245	2588.042	4863.436	4036.637	5682.791	3727.939	9712.571	9521.42	0.8134949	0.7018878	0.1048425	0.01025181	-0.003487238	0.111607	0.0376546	0.4639004	0.5073967	17146	21222	95	49
775	59833	38256	139.7131	2850.935	2604.114	4898.8	4068.318	5722.722	3760.026	9776.747	9584.837	0.8135712	0.7022619	0.1045719	0.01022491	-0.003487482	0.1113093	0.03751506	0.4639272	0.5075805	17055	21106	95	49
780	59781	38049	140.4303	2867.827	2620.303	4934.036	4099.767	5762.592	3791.761	9841.136	9648.379	0.8136851	0.7026445	0.104323	0.0102033	-0.003485642	0.1110406	0.03738692	0.463271	0.5073458	16962	20992	95	49
785	59727	37842	141.1432	2884.205	2636.105	4967.477	4129.092	5801.4	3822.915	9901.964	9707.479	0.8135994	0.7027975	0.104054	0.01022853	-0.003480651	0.1108019	0.03724558	0.4634533	0.5072406	16872	20875	95	49
790	59674	37635	141.8515	2901.116	2652.537	5000.98	4158.873	5840.403	3854.617	9963.789	9768.203	0.8135789	0.703062	0.1037697	0.01022058	-0.003473338	0.1105169	0.03708943	0.4629733	0.5074266	16785	20755	95	49
795	59621	37428	142.5554	2918.035	2668.921	5034.956	4189.188	5879.319	3886.615	10026.66	9829.603	0.8136126	0.7033744	0.1034685	0.0102321	-0.003462414	0.1102382	0.03692465	0.4620872	0.5073742	16697	20636	95	49
800	59568	37221	143.2546	2934.254	2684.596	5069.14	4219.535	5918.166	3918.268	10088.62	9889.994	0.8135689	0.7035907	0.1031829	0.01024806	-0.003452731	0.1099782	0.03677316	0.4619973	0.5078585	16610	20516	95	49
805	59516	37014	143.9492	2950.413	2700.387	5103.764	4250.052	5957.269	3950.549	10151.08	9950.329	0.8135838	0.7038507	0.1028831	0.01029262	-0.003442586	0.1097331	0.03662527	0.4619603	0.5083752	16519	20400	95	49
810	59462	36807	144.6389	2966.794	2716.361	5137.984	4280.289	5996.489	3982.969	10213.07	10010.33	0.8135742	0.7040919	0.1025845	0.01032906	-0.003431333	0.1094823	0.03646265	0.46176	0.5085174	16425	20287	95	49
815	59409	36600	145.3239	2983.276	2732.756	5171.088	4309.394	6035.395	4015.491	10273.33	10068.81	0.8134397	0.7042425	0.1022656	0.01035474	-0.003423206	0.1091972	0.0362893	0.4614481	0.5087158	16336	20169	95	49
820	59356	36393	146.0038	2999.902	2749.317	5203.771	4338.237	6074.269	4048.275	10333.08	10126.83	0.8132694	0.7043727	0.1019341	0.01037675	-0.003414107	0.1088968	0.03610754	0.4607754	0.508944	16250	20048	95	49
825	59303	36186	146.6788	3016.343	2765.764	5236.843	4367.573	6113.03	4081.117	10393.34	10185.56	0.8131161	0.7045332	0.1015974	0.01038939	-0.003403949	0.1085829	0.03592505	0.4605096	0.509009	16162	19929	95	49
830	59250	35979	147.3487	3033.03	2782.844	5270.804	4397.734	6152.019	4114.397	10455.65	10246.76	0.8130295	0.704798	0.1012497	0.01037977	-0.003397891	0.1082315	0.03575361	0.501348	0.5087968	16078	19806	95	49
835	59197	35772	148.0134	3048.887	2799.025	5303.56	4426.393	6190.663	4146.994	10514.23	10303.84	0.8127027	0.7047889	0.1009176	0.01038921	-0.00339306	0.1079138	0.03560586	0.501258	0.5085542	15995	19682	95	49
840	59144	35565	148.6728	3063.803	2814.401	5335.816	4454.282	6228.974	4179.386	10570.26	10357.98	0.8122514	0.7046374	0.1005843	0.01041787	-0.003388157	0.107614	0.03546395	0.5015886	0.5085056	15914	19556	95	49
845	59092	35358	149.3268	3078.243	2829.184	5367.096	4481.373	6266.483	4210.993	10624.19	10410.12	0.8117055	0.7043862	0.1002588	0.01044166	-0.00338112	0.1073193	0.03533136	0.5016969	0.5089372	15833	19430	95	49
850	59038	35151	149.9754	3092.461	2844.1	5398.887	4509.65	6304.039	4244.861	10678.66	10462.64	0.811205	0.7042723	0.09983083	0.01047274	-0.003370877	0.1069327	0.03515665	0.5019772	0.5081506	15749	19307	95	49
855	58985	34944	150.6184	3106.652	2858.909	5428.646	4536.163	6340.212	4277.578	10730.38	10512.57	0.8105064	0.7039737	0.09939452	0.01049626	-0.003358102	0.1065327	0.0349627	0.5021749	0.507927	15666	19183	95	49
860	58932	34737	151.2557	3120.869	2873.943	5459.024	4562.946	6376.144	4309.98	10783.64	10563.8	0.8098957	0.7037434	0.09896912	0.01053056	-0.003347387	0.1061523	0.03478494	0.5024326	0.5079022	15585	19057	95	49
865	58879	34530	151.8873	3134.879	2888.616	5489.882	4590.517	6412.168	4343.075	10837.35	10615.19	0.8093956	0.7036199	0.09852904	0.01057925	-0.003332598	0.1057757	0.03460913	0.5024327	0.508051	15503	18932	95	49
870	58826	34323	152.513	3148.74	2902.814	5520.684	4618.023	6447.448	4374.508	10891.4	10667.17	0.8089162	0.703473	0.09814035	0.01061607	-0.003313263	0.1054432	0.03445473	0.5023162	0.5085803	15421	18807	95	49
875	58773	34116	153.1327	3162.208	2916.21	5552.103	4645.719	6484.884	4406.958	10943.74	10716.9	0.8088257	0.7035862	0.09785527	0.0106825	-0.003298281	0.1052395	0.0343257	0.5026674	0.5088228	15339	18683	94	49
880	58720	33909	153.7463	3175.482	2929.358	5582.493	4672.33	6522.091	4438.91	10993.86	10764.47	0.80871	0.7036524	0.09759721	0.01074708	-0.003286737	0.1050576	0.03420344	0.5026099	0.5091274	15254	18562	93	49
885	58667	33702	154.3537	3189.007	2942.484	5612.258	4698.808	6559.276	4470.574	11043.25	10812.01	0.8086555	0.7037824	0.09736467	0.01077934	-0.00327088	0.1048731	0.03408133	0.5030265	0.5090796	15166	18444	92	49
890	58614	33495	154.9549	3202.393	2955.439	5641.741	4725.151	6595.849	4501.442	11092.42	10859.74	0.8086057	0.7039195	0.09714804	0.01079275	-0.003254617	0.1046862	0.03395884	0.5022242	0.5090611	15076	18328	91	49
895	58561	33288	155.5495	3215.484	2968.341	5671.43	4751.554	6632.294	4532.56	11141.53	10907.23	0.8085924	0.7040969	0.09692241	0.01081527	-0.003242191	0.1044955	0.03383678	0.5021029	0.5088921	14992	18206	90	49
900	58508	33081	156.1377	3227.737	2980.439	5702.467	4778.662	6669.324	4564.16	11191.09	10954.04	0.808634	0.7042709	0.09670482	0.01088908	-0.00323085	0.1043631	0.03373545	0.5019498	0.5088419	14904	18088	89	49
905	58455	32874	156.7191	3239.478	2992.052	5730.922	4803.504	6705.339	4594.781	11235.46	10996.33	0.8085015	0.7042841	0.09649701	0.01093323	-0.003212834	0.1042174	0.03363782	0.5018252	0.5091258	14814	17972	88	49
910	58402	32667	157.2938	3251.119	3003.367	5758.233	4828.018	6741.29	4625.225	11277.41	11037.54	0.8083226	0.7042915	0.09630238	0.01091652	-0.003187887	0.104031	0.0335323	0.5023418	0.5091989	14732	17848	87	49
915	58349	32460	157.8615	3262.722	3014.675	5785.251	4851.939	6776.86	4655.185	11319.09	11078.04	0.8081699	0.7042939	0.09612046	0.01092026	-0.003164691	0.103876	0.03344273	0.50191	0.5089957	14650	17724	86	49
920	58296	32253	158.4221	3274.33	3025.876	5812.58	4876.119	6812.449	4684.639	11361.37	11119.35	0.8081016	0.7043562	0.09596979	0.01091577	-0.003140219	0.1037453	0.03335649	0.5010387	0.5090689	14567	17601	85	49
925	58243	32046	158.9755	3285.959	3037.122	5839.979	4900.575	6848.147	4714.774	11403.73	11160.62	0.8080956	0.7044922	0.09580054	0.01091701	-0.003114108	0.1036034	0.03327043	0.5009986	0.5093303	14484	17477	85	49
930	58190	31839	159.5216	3297.991	3048.313	5866.311	4924.335	6883.982	4744.263	11444.62	11201.03	0.8080756	0.7045959	0.09567193	0.01089141	-0.003083688	0.1034797	0.03319534	0.5002984	0.5099092	14398	17356	85	49
935	58137	31632	160.0602	3310.423	3059.883	5890.876	4946.672	6919.392	4773.393	11483.21	11239.72	0.808057	0.704714	0.09555604	0.01084207	-0.003055148	0.103343	0.03311625	0.5001581	0.5100215	14311	17236	85	49
940	58084	31425	160.5912	3322.577	3071.112	5914.587	4968.246	6954.446	4802.328	11519.88	11276.39	0.8080356	0.7048186	0.09544544	0.01079879	-0.003027215	0.103217	0.03303714	0.5002705	0.5097852	14222	17118	85	49
945	58031	31218	161.1144	3335.32	3083.105	5937.215	4988.941	6988.984	4830.867	11556.09	11313.23	0.8080784	0.7050068	0.09534216	0.01072921	-0.00299976	0.1030716	0.03295871	0.5013774	0.509802	14131	17002	85	49
950	57978	31011	161.6296	3348.216	3095.083	5958.576	5008.447	7023.074	4858.61	11590.51	11348.45	0.8081524	0.7052043	0.09527291	0.0106548	-0.002979638	0.1029481	0.03287717	0.5008223	0.5095934	14038	16888	85	49
955	57925	30804	162.1367	3361.487	3107.37	5979.58	5027.849	7056.648	4885.568	11625.49	11384.87	0.8083143	0.7054936	0.09522591	0.01055366	-0.0029589	0.1028207	0.03280205	0.5011038	0.509317	13943	16776	85	49
960	57872	30597	162.6356	3374.229	3118.981	5999.261	5045.189	7090.298	4911.378	11656.68	11416.96	0.8083886	0.7056088	0.09524004	0.010478	-0.002938173	0.1027799	0.03276495	0.5010295	0.5097232	13847	16665	85	49
965	57819	30390	163.126	3386.457	3129.749	6016.565	5060.475	7122.127	4935.522	11683.92	11444.93	0.8084171	0.7056493	0.09527078	0.01041293	-0.00291592	0.1027678	0.03271969	0.5010859	0.5094439	13755	16550	85	49
970	57766	30183	163.6078	3398.275	3139.852	6032.348	5074.594	7152.479	4958.519	11708.77	11470.37	0.808457	0.705686	0.09530822	0.01035617	-0.002893355	0.102771	0.03267063	0.5015406	0.5094258	13664	16434	85	49
975	57713	29976	164.0808	3409.989	3149.813	6048.623	5089.155	7182.639	4981.074	11734.59	11496.86	0.8086532	0.7058561	0.09537156	0.01029818	-0.00287258	0.1027972	0.0326271	0.5014011	0.5094409	13575	16316	85	49
980	57660	29769	164.5448	3421.641	3159.706	6064.285	5103.327	7212.307	5003.272	11759.54	11522.79	0.8088855	0.706068	0.09543928	0.01022855	-0.002850281	0.1028176	0.03257889	0.5016964	0.5094561	13484	16200	85	49
985	57607	29562	164.9997	3433.061	3169.207	6076.623	5114.311	7239.158	5022.675	11780.21	11544.36	0.8089026	0.7060516	0.09551536	0.01016344	-0.002827791	0.102851	0.0325268	0.5015899	0.509201	13393	16084	85	49
990	57554	29355	165.4452	3443.691	3178.254	6087.821	5124.497	7265.156	5041.996	11797.87	11563.51	0.8088094	0.7059769	0.09556461	0.01007417	-0.002806311	0.1028325	0.0324675	0.50155	0.509351	13303	15967	85	49
995	57501	29148	165.8811	3454.139	3186.769	6098.238	5133.814	7290.665	5060.179	11814.09	11580.99	0.8087482	0.7058816	0.09565501	0.009996717	-0.002785161	0.1028666	0.03241466	0.5013037	0.5092288	13215	15848	85	49
1000	57448	28941	166.3073	3464.867	3195.545	6108.29	5143.021	7315.835	5078.396	11830.48	11598.74	0.8087515	0.7058609	0.09573677	0.009915981	-0.002762176	0.1028906	0.03234167	0.5010193	0.5088974	13123	15733	85	49
1005	57395	28734	166.7235	3474.84	3203.293	6116.291	5150.488	7339.858	5095.389	11842.4	11612.17	0.8085824	0.7056596	0.09582753	0.009829635	-0.002734369	0.1029228	0.03226738	0.5012181	0.5089789	13035	15614	85	49
1010	57342	28527	167.1296	3484.14	3210.356	6122.147	5156.195	7361.841	5110.532	11850.73	11622.57	0.8082465	0.7053147	0.09591885	0.009720969	-0.00270796	0.1029319	0.03217698	0.5013145	0.5084657	12949	15493	85	49
1015	57289	28320	167.5252	3493.415	3217.261	6127.663	5161.403	7383.938	5125.235	11858.22	11632.09	0.8079412	0.7049687	0.09604092	0.009614912	-0.002683334	0.1029725	0.03209723	0.5017655	0.5080508	12863	15372	85	49
1020	57236	28113	167.9101	3502.723	3224.206	6132.917	5166.372	7405.89	5139.671	11865.39	11641.49	0.8076749	0.7046575	0.09617447	0.009502084	-0.002659161	0.1030174	0.03202257	0.5017608	0.5080212	12778	15250	85	49
1025	57183	27906	168.2842	3511.405	3230.279	6137.426	5170.735	7427.438	5153.716	11870.22	11648.31	0.8073571	0.7042753	0.09631364	0.009400158	-0.002631991	0.1030818	0.03194336	0.5015051	0.5077044	12689	15132	85	49
1030	57130	27699	168.6472	3520.361	3236.566	6140.456	5173.505	7448.451	5167.093	11873.18	11653.05	0.8069827	0.7038177	0.09646253	0.009307952	-0.002605538	0.1031649	0.03186381	0.5015344	0.5076357	12601	15013	85	49
1035	57077	27492	168.9988	3528.834	3242.584	6143.175	5175.73	7469.638	5180.869	11874.38	11655.76	0.8065923	0.7033378	0.09660713	0.009227796	-0.00258041	0.1032545	0.0317918	0.5013822	0.5077477	12514	14893	85	49
1040	57024	27285	169.3388	3536.435	3247.47	6145.335	5177.531	7490.47	5193.823	11873.07	11656.18	0.806113	0.7027525	0.09677412	0.00913921	-0.002552814	0.1033605	0.03172833	0.5013744	0.5072751	12427	14773	85	49
1045	56971	27078	169.6668	3543.756	3252.118	6147.672	5179.332	7511.519	5207.036	11871.34	11655.86	0.8056675	0.7021852	0.09694363	0.009064463	-0.002525784	0.1034823	0.03167252	0.501071	0.5071276	12340	14653	85	49
1050	56918	26871	169.9827	3551.037	3257.164	6150.193	5181.071	7532.063	5220.527	11870.4	11655.94	0.8052537	0.7016675	0.09708311	0.009007018	-0.002503915	0.1035862	0.03162054	0.5016933	0.5067917	12252	14534	85	49
1055	56865	26664	170.2861	3558.543	3262.244	6153.604	5183.565	7552.644	5233.386	11871.65	11658.23	0.8049628	0.7012417	0.09725403	0.008949287	-0.00248222	0.1037211	0.03158206	0.5021377	0.5066007	12166	14413	85	49
1060	56812	26457	170.5768	3565.646	3266.945	6157.08	5186.181	7572.801	5245.871	11872.65	11660.38	0.8046703	0.7008181	0.09742586	0.00888748	-0.002461182	0.1038522	0.03154937	0.5022111	0.5064822	12079	14293	85	49
1065	56759	26250	170.8544	3571.66	3270.68	6160.914	5189.004	7592.557	5258.072	11872.59	11661.3	0.8043444	0.7003564	0.09759657	0.008833568	-0.002442192	0.1039879	0.03152213	0.5027048	0.5070476	11990	14175	85	49
1070	56706	26043	171.1186	3577.037	3273.723	6165.864	5192.708	7612.338	5270.327	11873.46	11662.53	0.8040619	0.699914	0.09776671	0.008805239	-0.002424032	0.1041479	0.03149971	0.503091	0.5065469	11900	14058	85	49
1075	56653	25836	171.3692	3582.232	3276.786	6171.231	5197.037	7631.986	5282.851	11874.94	11664.79	0.803812	0.6995371	0.09792148	0.008759746	-0.002406361	0.1042749	0.03147509	0.5031739	0.506309	11813	13938	85	49
1080	56600	25629	171.6058	3586.051	3278.196	6176.691	5201.286	7651.629	5295.319	11873.85	11663.64	0.8034721	0.6990309	0.09808136	0.008749971	-0.002390114	0.1044412	0.03145066	0.5029069	0.5064965	11726	13818	85	49
1085	56547	25422	171.8279	3589.43	3279.41	6182.003	5205.549	7670.659	5307.478	11872.21	11662.44	0.8031337	0.6985536	0.09823374	0.008719627	-0.0023733	0.1045801	0.03142719	0.5023602	0.5067265	11638	13699	85	49
1090	56494	25215	172.0354	3592.495	3279.84	6185.929	5208.712	7689.398	5318.811	11867.45	11658.29	0.8026835	0.6979439	0.09841116	0.008682805	-0.002354422	0.1047395	0.03140584	0.5028753	0.5069601	11549	13581	85	49
1095	56441	25008	172.2278	3595.801	3280.201	6190.596	5213.016	7707.492	5329.555	11865.3	11656.88	0.8023306	0.6974355	0.09858836	0.00864109	-0.002334346	0.1048951	0.03138317	0.5025592	0.5067978	11461	13462	85	49
1100	56388	24801	172.4047	3599.636	3281.471	6193.993	5216.274	7725.054	5340.484	11862.21	11655.01	0.8019472	0.696944	0.0987379	0.008579489	-0.00231417	0.1050032	0.03136224	0.5029233	0.5065522	11372	13344	85	49
1105	56335	24594	172.5658	3603.298	3282.51	6198.111	5220.608	7742.215	5351.711	11860.6	11654.53	0.8016319	0.6965407	0.09886112	0.008522435	-0.002292358	0.1050912	0.03133647	0.5029275	0.5064243	11281	13228	85	49
1110	56282	24387	172.7107	3606.643	3283.602	6200.465	5223.38	7758.62	5363.468	11855.6	11650.5	0.8012068	0.6960683	0.09893788	0.008472191	-0.002271508	0.1051386	0.03130189	0.5021938	0.5065814	11190	13112	85	49
1115	56229	24180	172.8388	3609.326	3283.633	6201.049	5225.137	7774.1	5374.664	11846.65	11642.88	0.8006091	0.6954457	0.09900212	0.008407763	-0.002246485	0.1051634	0.03124668	0.5019438	0.507072	11101	12994	85	49
1120	56176	23973	172.9499	3611.61	3283.378	6200.628	5225.857	7788.996	5384.823	11835.48	11633.65	0.799946	0.6947582	0.09909015	0.008318802	-0.002221148	0.1051878	0.03121133	0.5017311	0.5067785	11010	12878	85	49
1125	56123	23766	173.0434	3614.507	3283.865	6199.357	5225.617	7803.185	5394.699	11824.54	11624.26	0.7993041	0.6940902	0.09916483	0.008246019	-0.00219694	0.1052139	0.0311821	0.5008836	0.5069848	10920	12761	85	49
1130	56070	23559	173.1189	3616.915	3283.642	6197.48	5224.795	7817.067	5403.873	11811.72	11613	0.7986027	0.6933434	0.09926101	0.008173983	-0.002175753	0.1052592	0.03116167	0.5007428	0.5073645	10830	12644	85	49
1135	56017	23352	173.176	3619.271	3283.247	6196.076	5224.76	7830.473	5413.111	11800.22	11602.9	0.7979597	0.6926667	0.09933787	0.008108541	-0.002153365	0.105293	0.03113633	0.5005995	0.5077938	10741	12526	85	49
1140	55964	23145	173.214	3621.134	3282.779	6194.837	5224.358	7842.772	5421.387	11789.17	11592.89	0.7973211	0.6919834	0.09941187	0.008058622	-0.002132854	0.1053376	0.03113099	0.5009289	0.5081011	10650	12410	85	49
1145	55912	22939	173.235	3622.876	3282.407	6193.117	5223.497	7853.902	5428.922	11778.08	11582.89	0.7967139	0.6913419	0.09947817	0.00800745	-0.002113577	0.105372	0.03112917	0.5002834	0.5083482	10561	12293	85	49
1150	55860	22733	173.236	3624.677	3282.275	6190.419	5222.084	7863.746	5435.434	11766.45	11573.28	0.7960709	0.6907094	0.09953848	0.007917859	-0.002094781	0.1053616	0.03113374	0.49989	0.5084239	10472	12176	85	49
1155	55808	22527	173.2167	3625.833	3281.473	6187.271	5220.289	7873.101	5441.682	11753.11	11561.84	0.7953842	0.6900293	0.09959413	0.007834426	-0.002073712	0.1053548	0.03114722	0.5001998	0.5086341	10383	12059	85	49
1160	55756	22321	173.1763	3626.184	3279.752	6180.965	5216.295	7880.728	5447.392	11733.57	11544.7	0.7944427	0.6891518	0.09960837	0.007731398	-0.002048946	0.1052908	0.03116223	0.4998432	0.5084898	10294	11942	85	49
1165	55704	22115	173.1143	3625.598	3276.41	6177.206	5214.422	7887.174	5450.7	11718.43	11530.96	0.793679	0.6883522	0.09967842	0.007669502	-0.002021075	0.1053268	0.03117933	0.4997061	0.5085688	10202	11828	85	49
1170	55652	21909	173.0301	3623.845	3272.589	6174.424	5213.009	7892.748	5453.964	11703.79	11517.23	0.7929857	0.6876277	0.09972507	0.007628643	-0.001995695	0.105358	0.03119525	0.540052	0.5083756	10110	11714	85	49
1175	55600	21703	172.9231	3621.232	3267.092	6170.603	5210.866	7896.84	5455.728	11686.83	11500.19	0.7922314	0.6867845	0.09978337	0.007629199	-0.001965652	0.1054469	0.03120975	0.5401557	0.5083629	10018	11600	85	49
1180	55548	21497	172.7926	3617.661	3260.77	6166.739	5209.514	7899.513	5457.927	11669.29	11482.64	0.7914642	0.6859971	0.09977671	0.007627455	-0.001937127	0.105467	0.03120902	0.540494	0.5082104	9925	11487	85	49
1185	55496	21291	172.6379	3613.317	3253.657	6162.759	5207.484	7901.162	5459.081	11650.99	11463.2	0.7906659	0.6851275	0.09977603	0.007672484	-0.001910081	0.1055384	0.031228	0.5406979	0.5079141	9832	11374	85	49
1190	55445	21086	172.4614	3609.066	3246.82	6159.023	5206.346	7902.089	5460.598	11634.09	11445.73	0.7899566	0.6844064	0.09974052	0.007694767	-0.001885024	0.1055503	0.03123257	0.5409276	0.5085365	9739	11262	85	49
1195	55394	20881	172.2595	3602.623	3238.387	6155.594	5204.596	7902.147	5461.812	11614.29	11424.15	0.7891467	0.6835549	0.09968933	0.007767061	-0.001864575	0.1055918	0.03123903	0.5410182	0.5088837	9646	11150	85	49
1200	55343	20676	172.0313	3593.027	3226.721	6153.738	5203.594	7901.405	5462.089	11592.13	11398.54	0.788221	0.6825124	0.09964739	0.00790804	-0.001846876	0.1057086	0.03126735	0.5410621	0.5086574	9553	11038	85	49
1205	55291	20471	171.7762	3581.353	3213.479	6153.179	5203.35	7899.272	5460.472	11569.79	11373.19	0.7873733	0.6815288	0.09964647	0.008033078	-0.001835018	0.1058445	0.03133849	0.5411558	0.5093547	9462	10925	84	49
1210	55239	20266	171.4933	3570.33	3200.763	6151.784	5202.774	7896.753	5458.513	11547.48	11348.56	0.7865668	0.6806095	0.09965199	0.008129691	-0.001824383	0.1059573	0.03140002	0.5409553	0.5098194	9371	10811	84	49
1215	55187	20061	171.1817	3558.774	3187.541	6151.716	5203.24	7894.239	5456.631	11526.74	11324.93	0.7858877	0.679788	0.09966297	0.00825112	-0.001814391	0.1060997	0.03146893	0.541	0.5106425	9280	10697	84	49
1220	55135	19856	170.8406	3547.073	3174.54	6152.656	5205.093	7891.124	5455.326	11508.33	11303.94	0.7853369	0.6791473	0.09963368	0.008360476	-0.001804562	0.1061896	0.03153642	0.541247	0.5110294	9189	10583	84	49
1225	55083	19651	170.4689	3532.948	3158.985	6153.01	5206.513	7887.329	5454.05	11484.59	11276.95	0.7845393	0.6782598	0.0995758	0.008497243	-0.001793562	0.1062795	0.03160824	0.5411938	0.5119841	9099	10468	84	49
1230	55031	19446	170.0659	3516.683	3142.007	6152.547	5206.717	7881.715	5452.219	11456.74	11245.23	0.7835505	0.6772029	0.09947289	0.008660242	-0.001785567	0.1063476	0.03169863	0.5409339	0.5127018	9008	10354	84	49
1235	54985	19247	169.6545	3498.143	3123.579	6151.247	5205.669	7873.624	5449.425	11425.16	11209.07	0.7824673	0.6760679	0.09933147	0.00885412	-0.001786268	0.1063993	0.03182115	0.5407076	0.5131189	8920	10243	84	49
1240	54938	19048	169.211	3477.814	3103.313	6149.869	5204.799	7864.664	5446.534	11390.7	11169.69	0.7813424	0.6748904	0.09917191	0.009064142	-0.001784064	0.106452	0.03193091	0.5404242	0.5131247	8834	10130	84	49
1245	54891	18849	168.7345	3456.252	3081.969	6149.6	5205.503	7854.567	5443.147	11357.14	11131.8	0.7802985	0.6738312	0.09900041	0.00925133	-0.001784426	0.1064673	0.03203784	0.5401878	0.513449	8748	10017	84	49
1250	54843	18650	168.2239	3431.007	3056.787	6147.795	5204.06	7843.285	5438.16	11314.32	11083.53	0.7789007	0.6723435	0.09885373	0.009485543	-0.001782125	0.1065571	0.03217429	0.5400536	0.5134048	8663	9903	84	49
1255	54796	18451	167.678	3405.913	3031.68	6146.246	5203.215	7830.537	5430.806	11273.78	11038.98	0.7775868	0.6709532	0.09875135	0.0096622	-0.001779951	0.1066336	0.03231463	0.5399707	0.5137933	8579	9788	84	49
1260	54749	18252	167.0957	3381.532	3008.169	6143.438	5201.903	7816.963	5425.268	11232.98	10994.88	0.7763059	0.6697237	0.09854932	0.009810845	-0.001777977	0.1065822	0.03244483	0.5396669	0.5154504	8494	9674	84	49
1265	54702	18053	166.4758	3358.366	2985.041	6138.588	5198.413	7801.432	5414.109	11192.48	10952.8	0.7751275	0.6684891	0.09851284	0.009890289	-0.001764797	0.1066383	0.03261631	0.5397441	0.5166454	8410	9559	84	49
1270	54655	17854	165.817	3332.622	2959.628	6132.895	5194.534	7784.139	5403.19	11146.89	10905.13	0.7737561	0.6671096	0.09840658	0.009992159	-0.001752261	0.1066465	0.03270794	0.539599	0.5174191	8326	9444	84	49
1275	54608	17655	165.1181	3306.786	2934.177	6127.037	5191.355	7765.473	5392.222	11102.17	10858.84	0.7723766	0.6657938	0.09824825	0.01007349	-0.001738882	0.1065829	0.03278095	0.5396205	0.5174172	8241	9330	84	49
1280	54561	17456	164.3776	3279.636	2907.427	6120.364	5187.19	7745.927	5379.822	11054.07	10809.41	0.7709121	0.6643671	0.09812416	0.01014632	-0.001725542	0.1065449	0.03286521	0.5394707	0.5173006	8156	9216	84	49
1285	54514	17257	163.5942	3251.938	2880.408	6113.134	5182.814	7724.222	5366.663	11005.92	10759.78	0.7694121	0.6629488	0.09794948	0.01022649	-0.001712606	0.1064634	0.03295959	0.5392015	0.517703	8071	9102	84	49
1290	54467	17058	162.7663	3223.078	2851.877	6104.548	5177.195	7701.151	5351.488	10954.1	10706.66	0.7677684	0.6613567	0.09781117	0.01030044	-0.001699935	0.1064117	0.03307883	0.5389846	0.5171767	7985	8989	84	49
1295	54418	16859	161.8923	3193.352	2822.938	6095.702	5171.855	7676.072	5335.746	10902.04	10653.84	0.7660585	0.6597775	0.09761898	0.01035264	-0.001690631	0.106281	0.03318917	0.5387034	0.5171125	7899	8876	84	49
1300	54370	16660	160.9706	3161.328	2792.096	6085.746	5166.176	7649.549	5319.915	10844.6	10596.63	0.764176	0.6581055	0.09738484	0.01036582	-0.00168013	0.1060705	0.03327374	0.5382353	0.5153661	7814	8762	84	49
1305	54322	16461	159.9995	3128.853	2761.75	6073.136	5158.848	7621.778	5306.276	10782.2	10534.92	0.7621434	0.6564322	0.09701933	0.01036107	-0.001669231	0.1057112	0.03334856	0.5376952	0.514185	7729	8648	84	49
1310	54274	16262	158.9771	3095.162	2730.04	6059.167	5149.884	7591.848	5289.52	10716.81	10470.33	0.7599538	0.6545584	0.09669949	0.01035246	-0.001656588	0.1053954	0.03343729	0.5372033	0.5141434	7644	8534	84	49
1315	54225	16063	157.9015	3061.099	2698.422	6044.486	5140.272	7559.045	5271.253	10652.13	10406.13	0.757729	0.6526887	0.09633164	0.01035788	-0.001649196	0.1050403	0.03354231	0.5368238	0.5144743	7559	8420	84	49
1320	54178	15864	156.7708	3026.744	2666.428	6030.856	5133.243	7523.783	5252.727	10591.42	10346.62	0.7556604	0.6510782	0.09587895	0.01033494	-0.001631696	0.1045822	0.03357358	0.5363717	0.514057	7475	8305	84	49
1325	54131	15665	155.5828	2986.648	2628.144	6016.197	5122.812	7486.191	5228.576	10519.5	10273.34	0.7531162	0.6487365	0.09558129	0.0104219	-0.001623522	0.1043797	0.03369284	0.5357166	0.5149697	7391	8190	84	49
1330	54082	15465	154.3282	2944.772	2587.79	6000.163	5112.514	7445.616	5201.769	10444.25	10198.84	0.7503927	0.6462986	0.09527467	0.01042045	-0.001601116	0.104094	0.03379071	0.5350792	0.5150339	7306	8075	84	49
1335	54033	15265	153.0112	2901.666	2545.936	5982.722	5101.51	7402.869	5174.319	10365.91	10120.57	0.747618	0.6438179	0.09491956	0.01044948	-0.001568924	0.1038001	0.03386563	0.5344907	0.5164756	7221	7960	84	49
1340	53985	15065	151.6295	2856.724	2502.486	5966.334	5091.735	7357.308	5143.654	10288.81	10044.79	0.7448535	0.6413711	0.09459081	0.01042707	-0.001535471	0.1034824	0.03395423	0.5337537	0.5154331	7135	7846	84	49
1345	53936	14865	150.1804	2809.077	2456.542	5947.385	5080.903	7309.177	5111.286	10203.75	9963.605	0.7417656	0.6387259	0.09423726	0.01029643	-0.001493928	0.1030398	0.03393736	0.5330642	0.5147662	7049	7732	84	49
1350	53888	14666	148.6694	2756.832	2406.155	5926.816	5068.787	7257.605	5076.699	10109.69	9873.183	0.7382792	0.6357038	0.09384356	0.0101769	-0.00144509	0.1025754	0.03392509	0.5323878	0.5151371	6965	7617	84	49
1355	53841	14467	147.0859	2703.08	2353.924	5905.01	5054.92	7202.582	5036.231	10013.6	9781.457	0.7346697	0.6324709	0.09356575	0.01002629	-0.001393228	0.1021988	0.03392551	0.5318311	0.5130988	6881	7502	84	49
1360	53793	14268	145.427	2648.313	2302.408	5880.199	5039.528	7143.333	4997.587	9913.691	9686.285	0.7307042	0.629164	0.09303022	0.009859334	-0.00134934	0.1015402	0.03396859	0.5312588	0.5119849	6797	7387	84	49
1365	53745	14069	143.6893	2590.311	2248.981	5854.334	5023.126	7080.192	4956.75	9809.097	9587.464	0.7264196	0.6256547	0.09243198	0.009647548	-0.001314701	0.1007648	0.03403437	0.5307413	0.5125453	6715	7270	84	49
1370	53698	13870	141.8696	2528.362	2189.622	5828.289	5006.538	7011.849	4907.332	9701.452	9484.989	0.721795	0.621625	0.09199244	0.009461992	-0.001284422	0.10017	0.03403792	0.5299928	0.5116078	6633	7153	84	49
1375	53652	13671	139.9642	2460.246	2123.885	5802.008	4984.784	6938.312	4847.83	9586.195	9369.51	0.7166724	0.6166476	0.0917805	0.009513369	-0.001269088	0.1000248	0.03428251	0.5293687	0.510643	6551	7036	84	49
1380	53602	13473	137.9797	2406.489	2066.939	5775.208	4965.689	6900.563	4816.007	9462.831	9249.25	0.7128824	0.6127542	0.09194482	0.009420547	-0.001237187	0.1001282	0.03412364	0.5288354	0.5111705	6468	6921	84	49
1385	53801	13473	137.9797	2406.489	2066.939	5775.208	4965.689	6900.563	4816.007	9462.831	9249.25	0.7128824	0.6127542	0.09194482	0.009420547	-0.001237187	0.1001282	0.03412364	0.5288354	0.5111705	6468	6921	84	49
1390	54001	13473	137.9797	2406.489	2066.939	5775.208	4965.689	6900.563	4816.007	9462.831	9249.25	0.7128824	0.6127542	0.09194482	0.009420547	-0.001237187	0.1001282	0.03412364	0.5288354	0.5111705	6468	6921	84	49
1395	54201	13473	137.9797	2406.489	2066.939	5775.208	4965.689	6900.563	4816.007	9462.831	9249.25	0.7128824	0.6127542	0.09194482	0.009420547	-0.001237187	0.1001282	0.03412364	0.5288354	0.5111705	6468	6921	84	49
1400	54400	13473	137.9797	2406.489	2066.939	5775.208	4965.689	6900.563	4816.007	9462.831	9249.25	0.7128824	0.6127542	0.09194482	0.009420547	-0.001237187	0.1001282	0.03412364	0.5288354	0.5111705	6468	6921	84	49
1405	54600	13473	137.9797	2406.489	2066.939	5775.208	4965.689	6900.563	4816.007	9462.831	9249.25	0.7128824	0.6127542	0.09194482	0.009420547	-0.001237187	0.1001282	0.03412364	0.5288354	0.5111705	6468	6921	84	49
1410	54798	13473	137.9797	2406.489	2066.939	5775.208	4965.689	6900.563	4816.007	9462.831	9249.25	0.7128824	0.6127542	0.09194482	0.009420547	-0.001237187	0.1001282	0.03412364	0.5288354	0.5111705	6468	6921	84	49
1415	54996	13473	137.9797	2406.489	2066.939	5775.208	4965.689	6900.563	4816.007	9462.831	9249.25	0.7128824	0.6127542	0.09194482	0.009420547	-0.001237187	0.1001282	0.03412364	0.5288354	0.5111705	6468	6921	84	49
1420	55194	13473	137.9797	2406.489	2066.939	5775.208	4965.689	6900.563	4816.007	9462.831	9249.25	0.7128824	0.6127542	0.09194482	0.009420547	-0.001237187	0.1001282	0.03412364	0.5288354	0.5111705	6468	6921	84	49
1425	55392	13473	137.9797	2406.489	2066.939	5775.208	4965.689	6900.563	4816.007	9462.831	9249.25	0.7128824	0.6127542	0.09194482	0.009420547	-0.001237187	0.1001282	0.03412364	0.5288354	0.5111705	6468	6921	84	49
1430	55590	13473	137.9797	2406.489	2066.939	5775.208	4965.689	6900.563	4816.007	9462.831	9249.25	0.7128824	0.6127542	0.09194482	0.009420547	-0.001237187	0.1001282	0.03412364	0.5288354	0.5111705	6468	6921	84	49
1435	55788	13473	137.9797	2406.489	2066.939	5775.208	4965.689	6900.563	4816.007	9462.831	9249.25	0.7128824	0.6127542	0.09194482	0.009420547	-0.001237187	0.1001282	0.03412364	0.5288354	0.5111705	6468	6921	84	49
1440	55987	13473	137.9797	2406.489	2066.939	5775.208	4965.689	6900.563	4816.007	9462.831	9249.25	0.7128824	0.6127542	0.09194482	0.009420547	-0.001237187	0.1001282	0.03412364	0.5288354	0.5111705	6468	6921	84	49
```

</details>

<details>
<summary>2025 · dekning, sesjon, ATR-regime og utstedelsestid</summary>

Hver oppdeling summerer til totalen. single er et overlappende delutvalg. Klokke og ukedag gjelder UTC med mandag = 0. Sesjoner 0–3 tilsvarer Asia, Europa, overlapp og USA. ATR-regime følger fortegnet til det kausale atr_z-feltet. Vekt er andelen av samlet horisontvekt. Delsummene bidrar direkte til normalisert gevinst.

```text
gruppe	n	vekt	W	A	kryss	sum
atr_z_sign:-1	5426449	0.4759984	0.0517425	0.001327283	-0.001010424	0.05205936
atr_z_sign:1	6254904	0.5240016	0.06204393	0.005861291	-0.00160541	0.06629981
full	9660130	0.7185853	0.09089092	0.005385098	-0.002451063	0.09382496
hour:0	789648	0.07382175	0.008581476	-0.0004461113	-0.0001295258	0.008005839
hour:1	759696	0.06856898	0.007839444	0.0004013585	-0.0002020435	0.008038759
hour:2	729744	0.06389914	0.006102784	0.000775006	-0.00019777	0.00668002
hour:3	699792	0.05969984	0.005235627	0.0009208788	-0.0002011677	0.005955338
hour:4	669840	0.05588554	0.005284743	0.001177778	-0.0002315564	0.006230965
hour:5	639888	0.05239142	0.005771885	0.001434854	-0.0002757842	0.006930954
hour:6	609936	0.0491677	0.005594805	0.0006670954	-0.0001817919	0.006080108
hour:7	579984	0.0461754	0.005198578	0.0005927385	-0.0001615647	0.005629752
hour:8	550074	0.04338549	0.004640659	0.0003638998	-0.000130659	0.0048739
hour:9	520635	0.04079795	0.004465439	0.0007115665	-0.0001636327	0.005013373
hour:10	491796	0.0384002	0.004945134	0.0006867839	-0.000167618	0.0054643
hour:11	461844	0.03607115	0.005711788	0.0004923581	-0.0001457066	0.006058439
hour:12	431892	0.0338655	0.006458175	0.0005433033	-0.0001533114	0.006848167
hour:13	401940	0.03177123	0.006154586	0.0006806778	-0.0001687716	0.006666492
hour:14	371988	0.02977777	0.003687568	-4.0028e-05	-4.94624e-05	0.003598078
hour:15	342036	0.02787587	0.002233855	0.0001028647	-2.257185e-05	0.002314147
hour:16	312084	0.02605747	0.001827848	-0.00021128	2.511472e-05	0.001641683
hour:17	282198	0.02431876	0.001966527	-0.0006023097	9.377936e-05	0.001457996
hour:18	252438	0.02265635	0.002124616	-0.0003059533	5.774197e-05	0.001876405
hour:19	223198	0.02108379	0.002196551	-0.0003790243	6.664397e-05	0.001884171
hour:20	194436	0.01959324	0.001575196	-0.000330366	7.14588e-05	0.001316288
hour:21	63901	0.00661598	0.0006924152	-3.390537e-05	1.899519e-05	0.000677505
hour:22	505897	0.05067959	0.00694847	-0.0001322012	-0.0001566324	0.006659637
hour:23	796468	0.07743988	0.008548253	0.0001185906	-0.0002099982	0.008456845
session:0	6200909	0.5515538	0.05990749	0.004917249	-0.00178627	0.06303847
session:1	2604333	0.2048302	0.0249616	0.002847347	-0.0007691811	0.02703976
session:2	1547856	0.1232904	0.01853418	0.001286818	-0.0003941172	0.01942689
session:3	1328255	0.1203256	0.01038315	-0.001862839	0.000333734	0.008854049
short	2021223	0.2814147	0.0228955	0.001803477	-0.0001647713	0.02453421
single	84453	0.004997245	0.0007879813	-1.195086e-05	3.905315e-06	0.0007799358
weekday:0	1944180	0.1445557	0.0165862	-0.00124589	-0.0001881629	0.01515215
weekday:1	1972971	0.1470295	0.02206192	0.004231729	-0.001002597	0.02529105
weekday:2	1924875	0.1432453	0.01664084	-0.0008627357	-0.0002288421	0.01554926
weekday:3	1935394	0.1474395	0.01591108	0.0008040436	-0.000329148	0.01638597
weekday:4	3648244	0.3933059	0.03911589	0.004694046	-0.0008178486	0.04299209
weekday:6	255689	0.02442404	0.003470497	-0.0004326178	-4.923598e-05	0.002988643
```

</details>

<details>
<summary>2025 · samspill mellom tidsrammer</summary>

Ekstra skårendring ved felles inngrep utover summen av to enkeltinngrep. Positivt tall betyr større feil ved felles erstatning enn det summerte enkelttapet tilsier. Dette omfatter også tapsfunksjonens ikke-additivitet.

```text
par	MFE_norm	W_bp2	A_bp2
H1+D1	0.002366015	32.09264	4.820867
H1+H4	0.01121536	122.1531	30.83405
H4+D1	0.007484004	81.68204	23.60321
M15+D1	-0.0006609221	-8.937814	4.309762
M15+H1	0.001825512	12.63559	5.858714
M15+H4	0.004166123	36.65227	14.31238
M5+D1	0.001024726	21.33044	5.648858
M5+H1	0.00258529	14.43615	6.886181
M5+H4	0.004249262	15.90669	10.70046
M5+M15	0.004921071	52.48375	10.81445
```

</details>

<details>
<summary>Januar–juni 2026 · 288 horisonter</summary>

R = referanse, M = modell, Δ = R − M. Rå feil er i bp². nT og nP viser antall kjente terminal- og baneutfall. B er gjennomsnittlig antall observerte M5 i kjent bane. De fire siste tellingene viser sikre rekkefølger fra ulikhetene, ukjent og antall kjente baner med bare én bar. Treff er fortegn på A.

```text
min	nT	nP	B	R_U	M_U	R_D	M_D	R_W	M_W	R_A	M_A	R_norm	M_norm	ΔW_norm	ΔA_norm	Δkryss	Δsum	SE_uke	treff_R	treff_M	topp_først	bunn_først	ukjent	én_bar
5	34531	34531	1	104.4785	70.75911	141.5919	100.4843	274.0673	124.8766	218.0733	217.6102	4.33531	3.014858	1.320406	0.004099236	-0.004053096	1.320452	0.468526	0.5015493	0.5005068	0	0	34531	34531
10	34404	34428	1.999303	206.4192	141.6472	289.9846	205.7628	550.694	254.2762	442.1138	440.5437	4.318896	3.02059	1.298351	0.006877044	-0.006921929	1.298306	0.4652233	0.506303	0.5053154	12976	13188	8264	24
15	34277	34325	2.997902	306.0503	211.9289	439.3663	312.5222	823.3733	384.3851	667.4598	664.5171	4.288164	3.015203	1.27315	0.008534512	-0.008722615	1.272962	0.4578485	0.5084924	0.507327	15406	15551	3368	24
20	34151	34222	3.995792	403.7753	281.749	592.4978	423.7233	1095.282	518.2189	897.2645	892.7258	4.275765	3.025922	1.25008	0.009832174	-0.01006906	1.249843	0.4511114	0.510052	0.5088832	16193	16286	1743	24
25	34025	34119	4.992966	501.7728	352.5826	747.3261	536.5262	1370.279	656.588	1127.919	1121.629	4.272148	3.039246	1.23326	0.01086882	-0.01122718	1.232902	0.4473404	0.5127348	0.5107711	16554	16524	1041	24
30	33899	34016	5.989417	598.533	423.158	905.4437	652.4362	1645.784	797.2717	1362.169	1353.917	4.273006	3.054346	1.219223	0.01185794	-0.01242097	1.21866	0.4439004	0.5150223	0.5133173	16718	16600	698	24
35	33773	33913	6.985138	692.7748	492.3048	1064.773	770.8973	1920.043	941.6121	1595.052	1584.792	4.267044	3.065262	1.202405	0.01260883	-0.01323133	1.201782	0.4391259	0.516616	0.5149058	16738	16670	505	24
40	33647	33810	7.980124	782.6494	558.3803	1228.199	894.1659	2190.348	1086.192	1831.349	1818.901	4.258926	3.074689	1.184799	0.01335714	-0.01391853	1.184238	0.4336379	0.5146998	0.5131618	16810	16604	396	24
45	33521	33707	8.974367	869.5039	622.4253	1394.5	1020.62	2459.978	1232.896	2068.031	2053.195	4.248234	3.08109	1.167492	0.01411562	-0.01446358	1.167144	0.4282795	0.5140475	0.5126828	16777	16603	327	24
50	33395	33604	9.967861	954.4645	685.7354	1562.709	1149.265	2727.973	1381.031	2306.374	2288.969	4.238488	3.087736	1.150902	0.01487167	-0.01502193	1.150752	0.4229914	0.5151768	0.5137484	16730	16606	268	24
55	33269	33501	10.9606	1038.037	748.3489	1733.218	1280.074	2996.055	1530.669	2546.455	2526.177	4.231517	3.095088	1.136248	0.01572352	-0.01554228	1.13643	0.418695	0.5173278	0.5154771	16721	16557	223	24
60	33143	33398	11.95257	1120.005	810.0282	1902.662	1409.171	3263.547	1680.055	2781.787	2758.344	4.225081	3.099876	1.124413	0.01664663	-0.01585402	1.125205	0.4155067	0.5178753	0.5161387	16705	16494	199	24
65	33114	33295	12.94378	1200.966	871.2074	2071.036	1537.764	3531.222	1831.907	3012.783	2986.035	4.216208	3.10207	1.112766	0.01751517	-0.01614331	1.114137	0.4125121	0.5183061	0.5161736	16691	16428	176	24
70	33085	33192	13.9342	1280.823	931.8762	2239.621	1666.785	3798.24	1984.848	3242.648	3212.475	4.205785	3.102569	1.10126	0.01832382	-0.0163677	1.103216	0.4096837	0.51886	0.5162991	16640	16390	162	24
75	33056	33089	14.92384	1360.3	992.5689	2410.036	1797.916	4065.56	2139.56	3475.11	3441.409	4.197059	3.104387	1.090127	0.01907494	-0.01653089	1.092671	0.4069155	0.5192964	0.5165765	16582	16354	153	24
80	33027	32986	15.91269	1439.164	1053.251	2582.664	1931.66	4331.464	2294.982	3712.192	3674.839	4.189807	3.107714	1.078953	0.01978987	-0.01664966	1.082093	0.4040822	0.5203723	0.5176135	16544	16299	143	24
85	32998	32883	16.90074	1518.434	1115.165	2755.287	2065.519	4596.58	2451.914	3950.86	3909.453	4.183282	3.111632	1.067776	0.02061573	-0.01674169	1.07165	0.40123	0.5219718	0.5190828	16493	16252	138	24
90	32969	32780	17.88798	1594.693	1174.819	2926.409	2197.512	4859.38	2607.831	4182.824	4136.831	4.171744	3.110137	1.056917	0.02158998	-0.01689929	1.061608	0.3984912	0.5229408	0.5202257	16447	16197	136	24
95	32940	32677	18.87441	1667.432	1231.964	3097.781	2330.426	5120.62	2765.823	4409.806	4358.957	4.157954	3.106915	1.045519	0.02257657	-0.01705686	1.051038	0.3956673	0.5231508	0.5203048	16399	16146	132	24
100	32911	32574	19.86001	1737.601	1287.207	3268.67	2463.336	5381.476	2925.904	4631.066	4575.183	4.142015	3.101659	1.034025	0.02353224	-0.01720105	1.040356	0.3929617	0.5243753	0.521643	16333	16112	129	24
105	32882	32471	20.84478	1808.679	1344.039	3440.817	2598.213	5643.28	3089.796	4855.712	4794.709	4.128921	3.099422	1.022384	0.02442507	-0.01730962	1.029499	0.3904088	0.5242524	0.5215731	16283	16061	127	24
110	32853	32368	21.82872	1880.048	1401.639	3612.513	2733.463	5903.372	3254.547	5081.751	5015.656	4.116891	3.098227	1.010827	0.0252228	-0.0173855	1.018664	0.3878197	0.5242832	0.5215336	16241	16001	126	24
115	32824	32265	22.81181	1952.455	1461.078	3785.466	2870.637	6162.958	3421.84	5312.884	5241.589	4.107141	3.099532	0.9990791	0.0259855	-0.01745553	1.007609	0.3851117	0.5241283	0.520967	16194	15946	125	24
120	32795	32162	23.79404	2023.913	1520.027	3960.537	3009.331	6420.678	3587.452	5548.221	5471.263	4.098374	3.100949	0.9881313	0.02684016	-0.01754616	0.9974253	0.382609	0.5246253	0.521485	16144	15894	124	24
125	32766	32059	24.77541	2093.281	1578.042	4136.659	3150.208	6674.365	3753.688	5785.516	5702.812	4.08969	3.103098	0.976521	0.02765189	-0.01758126	0.9865916	0.3800053	0.5254999	0.5219439	16095	15840	124	24
130	32737	31956	25.75591	2161.252	1635.994	4308.74	3287.484	6920.091	3915.886	6019.893	5931.07	4.078533	3.103032	0.9645851	0.02851913	-0.01760325	0.975501	0.3771923	0.5253786	0.5219051	16060	15774	122	24
135	32708	31853	26.73554	2230.22	1695.105	4474.414	3421.034	7156.577	4073.807	6252.69	6158.47	4.065086	3.101511	0.9520227	0.02909704	-0.01754454	0.9635752	0.3738799	0.5256648	0.5218661	16025	15707	121	24
140	32679	31750	27.71427	2297.577	1753.385	4640.011	3555.759	7390.138	4232.782	6485.038	6385.507	4.052232	3.100746	0.9393028	0.02961001	-0.01742672	0.9514861	0.3703737	0.5265827	0.5229606	15988	15642	120	24
145	32650	31647	28.6921	2362.802	1810.474	4807.91	3691.613	7622.957	4391.305	6718.467	6612.87	4.040397	3.100043	0.9274414	0.03030488	-0.01739143	0.9403549	0.3672019	0.5275382	0.5242519	15934	15594	119	24
150	32621	31544	29.66903	2427.953	1868.03	4976.187	3827.813	7854.876	4550.306	6953.404	6841.381	4.029962	3.100177	0.9161499	0.03105699	-0.01742218	0.9297848	0.3641959	0.527739	0.5241567	15878	15548	118	24
155	32592	31441	30.64505	2492.154	1925.258	5142.3	3962.015	8085.366	4709.599	7183.541	7064.947	4.018077	3.098718	0.9050381	0.03179491	-0.0174735	0.9193595	0.361217	0.5275914	0.5239337	15827	15499	115	24
160	32563	31338	31.62014	2556.904	1983.314	5304.991	4093.081	8312.144	4866.307	7411.646	7286.482	4.005242	3.096009	0.8942796	0.03248322	-0.01752994	0.9092329	0.3583999	0.5278895	0.5242517	15782	15443	113	24
165	32534	31235	32.5943	2621.045	2041.539	5465.807	4222.684	8537.979	5024.607	7635.726	7503.839	3.991741	3.092671	0.8834975	0.03316525	-0.01759249	0.8990703	0.3554967	0.5279014	0.5243477	15726	15399	110	24
170	32505	31132	33.56752	2685.056	2100.216	5626.705	4352.419	8763.085	5183.756	7860.438	7721.514	3.979208	3.089967	0.8729962	0.03388337	-0.01763886	0.8892408	0.3527275	0.5278492	0.5240267	15683	15342	107	24
175	32476	31029	34.53979	2744.444	2154.835	5787.439	4481.95	8983.985	5339.901	8079.782	7933.669	3.965037	3.085313	0.8628262	0.03459564	-0.0176978	0.879724	0.3499407	0.5278933	0.5239615	15636	15288	105	24
180	32447	30926	35.51109	2803.877	2209.951	5948.521	4611.82	9203.819	5496.103	8300.977	8147.439	3.951754	3.08124	0.8529537	0.03532109	-0.01776126	0.8705136	0.3472983	0.527776	0.5235077	15600	15224	102	24
185	32418	30823	36.48143	2865.601	2267.767	6106.96	4739.039	9420.256	5649.754	8524.866	8363.858	3.940017	3.078209	0.8436588	0.03602605	-0.0178773	0.8618076	0.3447632	0.5288259	0.5243163	15545	15179	99	24
190	32389	30720	37.45078	2927.1	2324.735	6262.903	4863.78	9636.466	5802.027	8743.541	8575.005	3.927419	3.073654	0.8350547	0.03670351	-0.0179937	0.8537645	0.3423608	0.5296549	0.5254883	15494	15130	96	24
195	32360	30617	38.41915	2989.164	2381.862	6414.109	4984.636	9848.793	5950.918	8957.753	8782.076	3.913601	3.067671	0.8267557	0.03726166	-0.01808729	0.8459301	0.3398799	0.5309142	0.5267335	15459	15065	93	24
200	32331	30514	39.38651	3049.721	2437.705	6562.241	5103.302	10057.65	6098.663	9166.275	8983.351	3.898712	3.060641	0.818391	0.0378136	-0.01813304	0.8380716	0.3373783	0.5314937	0.5272006	15416	15009	89	24
205	32302	30411	40.35287	3109.106	2492.612	6710.264	5221.864	10264.76	6245.196	9373.975	9183.755	3.88393	3.053448	0.8103068	0.03834647	-0.01817175	0.8304815	0.334933	0.5323732	0.5282299	15384	14940	87	24
210	32273	30308	41.3182	3170.653	2549.363	6860.339	5341.738	10471.42	6389.426	9590.563	9392.778	3.871293	3.047677	0.8029344	0.03890458	-0.01822222	0.8236168	0.3326973	0.5324007	0.5282104	15341	14882	85	24
215	32247	30205	42.2825	3232.214	2606.472	7011.942	5462.269	10677.32	6532.459	9810.991	9605.023	3.859774	3.042528	0.7959992	0.03955521	-0.01830896	0.8172455	0.3306265	0.5324615	0.5282238	15292	14831	82	24
220	32221	30102	43.24576	3294.094	2663.572	7164.814	5584.335	10884.83	6677.094	10032.99	9818.719	3.849346	3.038146	0.7893768	0.04019778	-0.01837423	0.8112003	0.3286352	0.532556	0.5279383	15235	14788	79	24
225	32195	29999	44.20797	3356.079	2720.629	7318.869	5708.468	11092.31	6822.959	10257.58	10035.24	3.83976	3.034602	0.782823	0.04076935	-0.01843453	0.8051578	0.326613	0.5323177	0.5273842	15196	14727	76	24
230	32169	29896	45.16912	3418.33	2777.664	7471.02	5831.556	11298.92	6968.535	10479.78	10249.9	3.829728	3.030596	0.7763927	0.04121416	-0.01847517	0.7991317	0.3246029	0.5324793	0.5275622	15162	14659	75	24
235	32143	29793	46.12919	3480.734	2835.136	7622.59	5954.349	11505.17	7114.877	10701.48	10464.09	3.819892	3.026746	0.7700209	0.04163596	-0.01851127	0.7931456	0.3225698	0.5328433	0.5275065	15120	14598	75	24
240	32118	29690	47.08821	3541.248	2890.486	7773.771	6076.048	11711.89	7260.165	10918.15	10672.9	3.809553	3.021848	0.764164	0.04209786	-0.0185575	0.7877044	0.3207453	0.5337151	0.5281576	15081	14534	75	24
245	32093	29587	48.04617	3600.029	2944.156	7923.846	6197.025	11917.95	7405.746	11129.8	10876.62	3.79852	3.016206	0.7583641	0.04255191	-0.01860189	0.7823141	0.3188822	0.5334775	0.527867	15038	14474	75	24
250	32068	29484	49.00305	3657.37	2995.578	8074.137	6317.717	12125.27	7549.818	11337.75	11076.77	3.787062	3.009578	0.7531945	0.04296096	-0.01867148	0.777484	0.3172658	0.5325939	0.5269638	14996	14413	75	24
255	32042	29381	49.95885	3715.164	3047.073	8225.064	6438.588	12333.8	7693.466	11546.65	11277.86	3.776165	3.003103	0.7484677	0.04335607	-0.01876155	0.7730623	0.3158113	0.5328273	0.5265648	14947	14359	75	24
260	32016	29278	50.91355	3772.942	3098.38	8376.526	6559.141	12543.58	7836.518	11755.36	11478.52	3.765522	2.996462	0.7441502	0.04376544	-0.01885547	0.7690602	0.3145614	0.5325159	0.5258897	14907	14297	74	24
265	31990	29175	51.86715	3831.256	3150.278	8530.147	6681.682	12753.79	7980.143	11969.02	11683.78	3.755971	2.990754	0.7399631	0.04421534	-0.01896129	0.7652172	0.313402	0.5317909	0.5249357	14857	14245	73	24
270	31964	29072	52.81962	3888.561	3200.609	8683.351	6802.591	12965.69	8122.119	12178.14	11884.28	3.746459	2.984383	0.7364588	0.04468059	-0.01906332	0.7620761	0.3125476	0.5313704	0.5234934	14812	14188	72	24
275	31938	28969	53.77096	3945.918	3251.441	8838.805	6925.912	13177.83	8265.516	12391.62	12089.19	3.737674	2.978864	0.7328458	0.04511756	-0.01915308	0.7588102	0.3116864	0.531223	0.5231109	14759	14139	71	24
280	31912	28866	54.72116	4003.969	3302.722	8996.712	7050.283	13391.88	8407.972	12609.48	12298.04	3.729916	2.973828	0.7297534	0.04560174	-0.01926646	0.7560887	0.3110767	0.5311785	0.5225178	14705	14091	70	24
285	31886	28763	55.6702	4061.402	3353.24	9156.655	7178.406	13607.05	8554.051	12829.06	12509.24	3.72263	2.969626	0.726392	0.04597618	-0.01936401	0.7530041	0.3102663	0.5305079	0.521399	14664	14030	69	24
290	31860	28660	56.61807	4118.964	3404.023	9319.376	7308.751	13823.81	8701.313	13052.87	12724.24	3.716016	2.965951	0.7231294	0.04639291	-0.01945771	0.7500646	0.30955	0.5307746	0.5216329	14618	13974	68	24
295	31834	28557	57.56477	4174.601	3452.845	9482.812	7437.524	14043.19	8847.405	13271.64	12933.33	3.709115	2.961303	0.7204758	0.04691078	-0.01957455	0.747812	0.3091305	0.5313583	0.5222537	14574	13916	67	24
300	31808	28454	58.51026	4230.558	3502.177	9649.55	7568.127	14264.13	8993.5	13496.08	13147.11	3.703208	2.957284	0.7180932	0.04754567	-0.01971488	0.745924	0.3088416	0.5311028	0.5220356	14532	13856	66	24
305	31782	28351	59.45455	4285.509	3550.654	9817.005	7698.43	14486.77	9140.213	13718.25	13357.96	3.697296	2.953001	0.7159121	0.04824467	-0.01986162	0.7442951	0.308681	0.5306691	0.5219216	14490	13796	65	24
310	31756	28248	60.39762	4339.858	3598.448	9985.782	7831.405	14710.61	9290.38	13940.67	13569.33	3.691534	2.949173	0.7134815	0.04888073	-0.02000091	0.7423614	0.3083214	0.5307986	0.5216298	14445	13740	63	24
315	31730	28145	61.33946	4394.646	3647.254	10155.76	7965.144	14935.34	9442.236	14165.47	13782.56	3.68635	2.945916	0.7110326	0.04956433	-0.02016329	0.7404336	0.3079806	0.5312134	0.5218689	14402	13681	62	24
320	31704	28042	62.28004	4449.632	3695.627	10328.2	8101.817	15160.6	9593.748	14395.07	14001.14	3.681798	2.94321	0.7087454	0.05015366	-0.02031134	0.7385877	0.3076425	0.5312745	0.5220027	14357	13624	61	24
325	31678	27939	63.21937	4504.001	3742.941	10503.3	8240.098	15388.62	9745.297	14625.98	14220.78	3.677726	2.940584	0.7068381	0.05075238	-0.02044886	0.7371416	0.3074629	0.5315867	0.5229249	14306	13573	60	24
330	31652	27836	64.15742	4558.254	3789.87	10682.37	8381.37	15619.75	9897.774	14861.51	14444.71	3.674487	2.938484	0.7052271	0.05137011	-0.02059469	0.7360025	0.3073749	0.5316497	0.522884	14259	13518	59	24
335	31626	27733	65.09418	4612.847	3837.292	10864.84	8525.81	15852.57	10051.99	15102.81	14674.21	3.67197	2.937105	0.7036027	0.05198859	-0.02072639	0.7348649	0.3072695	0.5318213	0.5230231	14219	13456	58	24
340	31600	27630	66.02964	4665.326	3883.497	11047.91	8670.338	16085.02	10207.07	15341.44	14900.6	3.668937	2.935326	0.7018508	0.05263811	-0.02087799	0.7336109	0.3071961	0.5318856	0.5229823	14169	13404	57	24
345	31574	27527	66.96378	4718.583	3930.068	11233.28	8815.879	16319.53	10361.38	15584.2	15130.52	3.666509	2.933764	0.7004549	0.05333677	-0.02104618	0.7327454	0.3072677	0.5319141	0.5229048	14126	13345	56	24
350	31548	27424	67.89659	4770.797	3975.78	11416.14	8958.324	16555.09	10515.93	15818.8	15352.28	3.663166	2.931213	0.6991565	0.05400846	-0.02121198	0.731953	0.3074143	0.5319428	0.5226809	14067	13301	56	24
355	31522	27321	68.82804	4820.353	4018.981	11598.09	9097.601	16789.66	10666.71	16047.23	15566.46	3.659184	2.927525	0.6982127	0.05482287	-0.02137615	0.7316594	0.3077972	0.5320083	0.5230775	14010	13255	56	24
360	31496	27218	69.75814	4867.047	4059.694	11780.56	9235.06	17024.72	10815.78	16270.5	15773.73	3.654501	2.922772	0.6975032	0.05580625	-0.02157999	0.7317295	0.308373	0.5320376	0.5238445	13957	13205	56	24
365	31470	27115	70.68685	4908.904	4096.915	11965.45	9375.093	17257.86	10966.82	16490.85	15977.19	3.649296	2.917848	0.6963618	0.05685688	-0.02177071	0.731448	0.3087857	0.5328047	0.5244699	13902	13157	56	24
370	31444	27012	71.61417	4952.272	4134.565	12150.05	9515.756	17492.17	11117.73	16712.48	16182.91	3.644314	2.913124	0.6953627	0.05776893	-0.02194153	0.7311901	0.3091759	0.5332445	0.5251	13842	13114	56	24
375	31418	26909	72.54008	4993.046	4170.332	12335.65	9656.058	17727.97	11270.1	16929.41	16382.68	3.638986	2.907954	0.6943729	0.05878644	-0.0221265	0.7310328	0.3096348	0.5331302	0.5250288	13782	13071	56	24
380	31392	26806	73.46456	5030.708	4203.651	12521.35	9794.623	17960.22	11417.86	17143.89	16578.69	3.633252	2.902127	0.6935461	0.0599162	-0.02233813	0.7311242	0.3101417	0.5333134	0.5255913	13731	13019	56	24
385	31366	26703	74.3876	5074.318	4241.784	12704.25	9932.379	18192.74	11565.91	17364.4	16782.42	3.628324	2.897281	0.6927356	0.06083752	-0.02253032	0.7310428	0.3105567	0.5335356	0.5261956	13680	12967	56	24
390	31340	26600	75.30917	5113.637	4276.844	12887.71	10067.44	18426.18	11713.41	17576.51	16975.16	3.622759	2.891414	0.6921003	0.06200015	-0.02275558	0.7313449	0.3112233	0.5334962	0.5262406	13636	12908	56	24
395	31314	26497	76.22927	5153.142	4312.555	13071.67	10204.72	18658.74	11863.98	17790.89	17170.57	3.617687	2.886438	0.6911276	0.063096	-0.02297485	0.7312487	0.3116863	0.5331547	0.5257576	13584	12857	56	24
400	31288	26394	77.14787	5197.249	4351.296	13253.53	10341.29	18890.74	12011.27	18010.82	17373.9	3.61336	2.882129	0.6904594	0.06392482	-0.02315304	0.7312312	0.3122002	0.5331894	0.5261423	13529	12809	56	24
405	31262	26291	78.06497	5239.677	4387.593	13435.62	10478.8	19121.96	12156.61	18228.63	17576.18	3.608954	2.877698	0.6899699	0.06462971	-0.02334366	0.731256	0.3127257	0.5328439	0.5258834	13476	12759	56	24
410	31236	26188	78.98053	5281.374	4423	13612.13	10613.47	19345.74	12298.01	18441.27	17774.93	3.603466	2.872658	0.6891459	0.06515673	-0.02349447	0.7308082	0.3129826	0.5324576	0.5255842	13427	12705	56	24
415	31210	26085	79.89454	5321.873	4456.295	13783.04	10745.26	19565.3	12436.91	18644.52	17966.2	3.597056	2.866952	0.6882097	0.06548891	-0.02359521	0.7301034	0.3130785	0.5323749	0.5260878	13370	12659	56	24
420	31184	25982	80.80698	5364.531	4491.026	13953.44	10874.88	19781.65	12567.96	18854.29	18163.85	3.591461	2.861538	0.6878081	0.06583157	-0.02371726	0.7299224	0.3133651	0.5320991	0.5257101	13320	12606	56	24
425	31158	25879	81.71784	5406.627	4525.291	14122.81	11008.71	19996.53	12707.1	19062.34	18360.9	3.586477	2.85752	0.6866406	0.06607317	-0.0237571	0.7289567	0.3132903	0.5321303	0.5253294	13269	12554	56	24
430	31132	25776	82.62709	5449.447	4560.459	14289.96	11137.03	20210.9	12840.5	19267.91	18554.47	3.581377	2.852816	0.6859894	0.06640254	-0.02383091	0.7285611	0.3134819	0.5321229	0.5253724	13213	12507	56	24
435	31106	25673	83.53473	5489.989	4592.93	14456.21	11262.19	20424.37	12968.82	19468.04	18741.41	3.575855	2.847197	0.6857548	0.06683443	-0.02393105	0.7286582	0.3138449	0.5321155	0.5258053	13164	12453	56	24
440	31080	25570	84.44071	5528.547	4624.075	14622.94	11387.8	20637.41	13098.31	19665.56	18925.44	3.570374	2.841705	0.6854373	0.06729003	-0.02405829	0.7286691	0.3142435	0.5321079	0.5259679	13117	12397	56	24
445	31054	25467	85.34503	5566.783	4654.87	14783.2	11510.92	20842.13	13225.14	19857.83	19106.45	3.564212	2.836125	0.6846695	0.06753985	-0.02412242	0.7280869	0.3143249	0.5323752	0.5258177	13068	12344	55	24
450	31028	25364	86.24767	5602.561	4683.376	14947.55	11638.5	21045.81	13352.5	20054.41	19291.24	3.558645	2.831176	0.6838392	0.06783559	-0.02420603	0.7274688	0.3143872	0.5325264	0.5256269	13018	12292	54	24
455	31002	25261	87.14861	5637.376	4712.402	15112.02	11769.45	21249.52	13488.99	20249.28	19474.72	3.55356	2.827401	0.6823145	0.06809985	-0.02425584	0.7261585	0.3141331	0.5324413	0.5256324	12967	12241	53	24
460	30976	25158	88.04782	5672.31	4742.498	15277.66	11901.65	21449.97	13625.63	20449.97	19662.68	3.54889	2.824183	0.6805471	0.06847747	-0.02431841	0.7247061	0.3138204	0.532594	0.525161	12919	12187	52	24
465	30950	25055	88.94528	5705.643	4771.308	15443.75	12034.32	21650.98	13763.94	20647.81	19847.31	3.54422	2.820972	0.6787549	0.06889066	-0.02439801	0.7232476	0.3135543	0.5320694	0.524566	12872	12132	51	24
470	30924	24952	89.84097	5738.806	4798.836	15604.67	12163.25	21849.93	13899.53	20837.01	20024.64	3.539109	2.817251	0.6770974	0.06918552	-0.02442508	0.7218578	0.3133551	0.5316207	0.5237656	12825	12077	50	24
475	30898	24849	90.73488	5772.691	4828.327	15764.58	12290.19	22048.78	14036.33	21025.77	20200.7	3.534142	2.813693	0.6753804	0.06954607	-0.02447737	0.7204491	0.313154	0.5310073	0.5232001	12774	12026	49	24
480	30872	24746	91.62697	5807.097	4858.188	15926.78	12417.89	22248.08	14171.16	21219.68	20380.99	3.529868	2.810502	0.6739143	0.06997793	-0.02452653	0.7193657	0.3131443	0.5306312	0.5220238	12720	11978	48	24
485	30846	24643	92.51723	5842.461	4890.514	16088.04	12548.56	22446.07	14314.45	21414.93	20563.7	3.526075	2.808565	0.6717311	0.07031766	-0.02453881	0.71751	0.3128159	0.5302114	0.5214463	12668	11928	47	24
490	30820	24540	93.40562	5878.26	4921.511	16246.83	12672.96	22642.86	14445.02	21607.33	20743.93	3.522141	2.80554	0.6705537	0.07062277	-0.02457564	0.7166008	0.3129236	0.5301141	0.5208231	12616	11879	45	24
495	30794	24437	94.29214	5913.127	4952.125	16407.99	12799.52	22841.23	14578.9	21801	20924.39	3.518493	2.802846	0.6692638	0.07100656	-0.02462348	0.7156468	0.3130447	0.5297295	0.5190899	12560	11833	44	24
500	30768	24334	95.17675	5946.996	4983.209	16571.74	12927.3	23040.48	14715.3	21997	21105.72	3.515283	2.80058	0.6678873	0.07150349	-0.02468785	0.7147029	0.3132108	0.5292184	0.5181228	12502	11789	43	24
505	30742	24231	96.05943	5981.398	5015.988	16735.32	13053.93	23241.9	14854.97	22191.54	21284.86	3.512421	2.798648	0.6664887	0.07205129	-0.02476663	0.7137734	0.313464	0.5284553	0.5166522	12447	11742	42	24
510	30716	24128	96.94015	6016.975	5047.713	16894.67	13177.16	23441.25	14987.85	22382.04	21461.9	3.509396	2.796247	0.6655395	0.07244265	-0.02483307	0.7131491	0.313874	0.5282659	0.5162881	12391	11696	41	24
515	30690	24025	97.8189	6051.613	5083.038	17056.34	13311	23638.3	15142.61	22577.61	21645.47	3.507908	2.797079	0.6629797	0.07274196	-0.0248927	0.710829	0.3135703	0.5278668	0.5157128	12335	11650	40	24
520	30664	23922	98.69564	6085.093	5115.538	17220.89	13450.44	23834.41	15297.18	22777.56	21834.77	3.506704	2.79827	0.6604003	0.0729292	-0.02489522	0.7084343	0.3131691	0.5276733	0.5154669	12280	11603	39	24
525	30638	23819	99.57034	6120.225	5148.447	17385.52	13597.11	24027.34	15457	22984.16	22034.1	3.506291	2.800943	0.6573084	0.0728654	-0.02482597	0.7053479	0.3123933	0.5271422	0.5147991	12233	11547	39	24
530	30612	23716	100.443	6152.322	5179.323	17549.12	13744.16	24218.1	15619.64	23184.78	22227.32	3.505384	2.803404	0.6539066	0.0728145	-0.02474207	0.701979	0.3114842	0.5270282	0.5148423	12179	11498	39	24
535	30586	23613	101.3136	6185.822	5211.925	17712.64	13889.45	24409.41	15780.89	23387.51	22421.86	3.504597	2.805768	0.6506976	0.07282175	-0.02469095	0.6988284	0.3107078	0.5267861	0.5140812	12124	11450	39	24
540	30560	23510	102.182	6218.385	5244.438	17878.01	14035.65	24600.57	15943.25	23592.22	22616.93	3.503992	2.80825	0.6474578	0.07293973	-0.02465535	0.6957421	0.3099606	0.5269247	0.5143769	12070	11401	39	24
545	30534	23407	103.0483	6252.189	5276.959	18037.64	14177.48	24791.85	16103.63	23787.81	22805.25	3.50298	2.810237	0.6444735	0.07288451	-0.02461509	0.6927429	0.3092401	0.5259111	0.5126244	12017	11351	39	24
550	30508	23304	103.9125	6287.397	5312.238	18192.97	14317.75	24980.1	16268.69	23980.63	22991.28	3.501579	2.812383	0.6409692	0.07279493	-0.02456875	0.6891954	0.3082944	0.5253605	0.5122297	11962	11303	39	24
555	30482	23201	104.7744	6323.514	5348.988	18350.16	14459.61	25169.77	16436.09	24177.57	23181.12	3.500677	2.815006	0.6374611	0.07272985	-0.02451928	0.6856717	0.3073736	0.5248912	0.5119176	11909	11253	39	24
560	30456	23098	105.6341	6360.511	5386.717	18506.85	14602.59	25357.76	16604.61	24376.96	23374	3.499951	2.817959	0.633807	0.07262347	-0.0244382	0.6819923	0.3064411	0.5238982	0.5118192	11847	11212	39	24
565	30430	22995	106.4916	6397.176	5424.607	18662.91	14744.43	25544.35	16771.95	24575.82	23566.13	3.499249	2.820854	0.6302149	0.07253671	-0.0243569	0.6783947	0.3055625	0.5234181	0.5117199	11783	11173	39	24
570	30404	22892	107.3468	6433.343	5462.186	18817.3	14885.61	25730.43	16940.27	24770.86	23755.33	3.497985	2.823353	0.6265395	0.07238408	-0.02429175	0.6746318	0.3046509	0.523458	0.5114887	11722	11131	39	24
575	30378	22789	108.1996	6467.834	5499.06	18969.85	15023.17	25911.16	17103.33	24964.2	23941.12	3.496163	2.825159	0.6229018	0.07235376	-0.02425193	0.6710036	0.3037507	0.5227522	0.511431	11658	11092	39	24
580	30352	22686	109.0501	6501.01	5534.242	19122.96	15162.43	26092.35	17268.28	25155.59	24125.07	3.494121	2.826809	0.6192032	0.0723138	-0.02420555	0.6673115	0.302817	0.5221282	0.5118575	11594	11053	39	24
585	30326	22583	109.8982	6534.091	5569.47	19279.73	15305.64	26273.32	17433.95	25354.32	24316.27	3.492634	2.829	0.615484	0.0722794	-0.02412922	0.6636342	0.3018969	0.521587	0.5121109	11536	11008	39	24
590	30300	22480	110.744	6568.104	5605.597	19436.4	15449.98	26455.41	17601.92	25553.59	24509.24	3.491259	2.831408	0.6117356	0.07216024	-0.02404541	0.6598504	0.300951	0.5211299	0.5116548	11470	10971	39	24
595	30274	22377	111.5872	6601.139	5641.228	19598.41	15599.85	26638.58	17772.69	25760.51	24709.47	3.490364	2.83435	0.6079076	0.07206641	-0.02395995	0.656014	0.2999653	0.520892	0.5110605	11410	10928	39	24
600	30248	22274	112.428	6624.832	5668.54	19763.95	15751.14	26818.53	17940.2	25959.04	24899.16	3.488519	2.836171	0.6041246	0.07211949	-0.02389609	0.652348	0.2990509	0.5211457	0.5109994	11354	10881	39	24
605	30222	22171	113.2662	6646.384	5695.324	19927.9	15899.34	26997.92	18109.29	26150.65	25080.03	3.486049	2.837379	0.6002256	0.07229607	-0.0238511	0.6486706	0.2982253	0.5209959	0.5112534	11291	10841	39	24
610	30196	22068	114.102	6667.503	5721.047	20094.23	16048.35	27176.51	18273.62	26346.96	25265.18	3.484069	2.838687	0.5966604	0.07249939	-0.02377722	0.6453826	0.2975186	0.5210259	0.5113739	11224	10805	39	24
615	30170	21965	114.9351	6689.262	5747.815	20257.75	16194.76	27351.38	18435.04	26542.64	25450.11	3.481748	2.839711	0.5930886	0.07267221	-0.0237244	0.6420364	0.2967192	0.5212383	0.5114045	11161	10765	39	24
620	30144	21862	115.7656	6711.233	5774.151	20426.44	16346.54	27527.88	18597.49	26747.46	25643.89	3.480094	2.841296	0.589597	0.07285965	-0.02365828	0.6387984	0.2959823	0.5211326	0.5111152	11094	10729	39	24
625	30118	21759	116.5934	6731.295	5798.29	20596.72	16499.02	27705.31	18758.63	26950.73	25835.99	3.478349	2.842599	0.5862985	0.07305179	-0.02360032	0.6357499	0.2952849	0.5211637	0.5114665	11028	10692	39	24
630	30092	21656	117.4185	6754.079	5824.938	20767.52	16651.36	27883.07	18918.46	27160.12	26034.14	3.476997	2.844157	0.5831467	0.07324497	-0.02355133	0.6328403	0.2946685	0.5208718	0.5115903	10965	10652	39	24
635	30066	21553	118.2409	6778.803	5853.521	20940.33	16806.75	28062.28	19081.35	27375.98	26239.18	3.476181	2.846327	0.5799271	0.07340693	-0.02348051	0.6298535	0.2940072	0.5204844	0.5116689	10901	10613	39	24
640	30040	21450	119.0606	6805.298	5883.171	21111.48	16961.57	28243.63	19246.18	27589.93	26443.3	3.475466	2.848583	0.5767697	0.07350308	-0.02339004	0.6268827	0.2933436	0.5197203	0.5114685	10838	10573	39	24
645	30014	21347	119.8774	6830.467	5911.873	21279.32	17112.71	28421.06	19407.14	27798.52	26642.04	3.47425	2.85029	0.5736603	0.07360018	-0.02330054	0.62396	0.2926972	0.5191362	0.5107509	10778	10530	39	24
650	29988	21244	120.6913	6855.989	5940.664	21443.81	17261.79	28596.23	19566.98	28003.38	26837.93	3.472729	2.851761	0.5705248	0.07364092	-0.0231978	0.6209679	0.2919736	0.5188759	0.51045	10712	10493	39	24
655	29962	21141	121.5023	6880.436	5968.11	21612.47	17414.49	28769.88	19724.91	28215.92	27040.29	3.471544	2.853433	0.5674493	0.07375505	-0.02309284	0.6181115	0.291304	0.5178563	0.5098151	10645	10457	39	24
660	29936	21038	122.3104	6903.524	5994.213	21779.53	17564.86	28943.48	19882.1	28422.62	27236.04	3.469854	2.854504	0.5644441	0.07391345	-0.02300815	0.6153494	0.2906391	0.5173496	0.5089837	10582	10417	39	24
665	29910	20935	123.1155	6926.973	6020.843	21948.73	17715.92	29118.26	20038.74	28633.14	27434.78	3.468565	2.855775	0.5615957	0.074122	-0.02292781	0.6127899	0.290103	0.5170289	0.5079054	10518	10378	39	24
670	29884	20832	123.9176	6949.105	6045.793	22115.45	17861.8	29294.43	20192.28	28834.68	27622.9	3.466696	2.856096	0.559045	0.07442633	-0.02287154	0.6105998	0.2897799	0.516129	0.5072965	10451	10342	39	24
675	29858	20729	124.7166	6970.298	6069.527	22281.15	18005.34	29471.3	20344.41	29031.6	27805.32	3.464497	2.855894	0.5566503	0.07479104	-0.02283764	0.6086037	0.289518	0.5161851	0.5070192	10389	10301	39	24
680	29832	20626	125.5125	6988.017	6090.209	22447.46	18148.81	29648.12	20496.63	29222.84	27981.41	3.462035	2.855363	0.5542955	0.07519244	-0.02281563	0.6066723	0.2892985	0.5161932	0.5071269	10323	10264	39	24
685	29806	20523	126.3052	7009.174	6113.998	22613.59	18294.28	29826.76	20653.02	29418.77	28163.54	3.459827	2.855302	0.5518097	0.07550348	-0.02278823	0.6045249	0.2889686	0.5160064	0.5065536	10259	10225	39	24
690	29780	20420	127.0947	7034.416	6142.616	22781.57	18440.19	30006.72	20809.6	29625.26	28356.03	3.458296	2.855839	0.5494187	0.07582153	-0.02278349	0.6024567	0.2887242	0.5163565	0.5066601	10195	10186	39	24
695	29754	20317	127.8809	7064.632	6176.183	22950.94	18588.3	30189.28	20970.09	29841.86	28558.88	3.45739	2.857099	0.5469847	0.07612084	-0.0228146	0.600291	0.2884193	0.5160703	0.5064724	10128	10150	39	24
700	29728	20214	128.6638	7095.192	6209.96	23120.25	18736.59	30373.74	21132.41	30057.15	28760.68	3.45664	2.858468	0.5445758	0.07639879	-0.02280264	0.598172	0.2881305	0.5156822	0.5054912	10066	10109	39	24
705	29702	20111	129.4434	7125.523	6243.019	23289.52	18886.63	30560.12	21297.64	30269.96	28961.65	3.455779	2.85985	0.5421236	0.07657386	-0.02276873	0.5959287	0.2877898	0.5152901	0.5060415	9999	10073	39	24
710	29676	20008	130.2195	7154.509	6275.596	23460.57	19038.2	30747.76	21465.51	30482.4	29162.09	3.454689	2.8611	0.5395879	0.07675156	-0.02275038	0.5935891	0.2874038	0.515094	0.505048	9930	10039	39	24
715	29650	19905	130.9922	7180.963	6306.196	23635.92	19192.12	30936.79	21634.45	30696.98	29362.17	3.453496	2.862119	0.5370691	0.07706491	-0.02275721	0.5913768	0.2870815	0.5144938	0.5046973	9861	10005	39	24
720	29624	19802	131.7613	7208.241	6338.291	23811.61	19344.87	31127.84	21804.9	30911.86	29561.43	3.45234	2.863086	0.5346038	0.07743765	-0.02278739	0.589254	0.2868239	0.514241	0.5043935	9791	9972	39	24
725	29598	19699	132.5268	7236.08	6370.164	23988.54	19499.41	31319.95	21975.68	31129.29	29763.46	3.451349	2.864165	0.532215	0.07779229	-0.02282323	0.5871841	0.2865274	0.5136301	0.5042388	9723	9937	39	24
730	29572	19596	133.2887	7261.889	6399.032	24162.04	19652.73	31509.84	22145.63	31338.01	29957.89	3.449595	2.864603	0.5297538	0.0780764	-0.02283753	0.5849927	0.2861503	0.5128598	0.503368	9656	9901	39	24
735	29546	19493	134.0469	7290.308	6429.85	24338.53	19810.44	31702.09	22317.67	31555.59	30162.91	3.4484	2.865657	0.5273347	0.0782582	-0.02284998	0.5827429	0.2857445	0.5119274	0.5016673	9586	9868	39	24
740	29520	19390	134.8014	7318.643	6461.43	24518.1	19968.63	31896.7	22491.08	31776.78	30369.05	3.447397	2.866723	0.5249843	0.07857385	-0.02288446	0.5806737	0.2854393	0.5114492	0.5006704	9517	9834	39	24
745	29494	19287	135.552	7345.704	6491.768	24695.78	20125.84	32092.42	22666.61	31990.55	30568.6	3.445995	2.867472	0.522601	0.07883793	-0.02291675	0.5785222	0.2851279	0.5110696	0.499663	9450	9798	39	24
750	29468	19184	136.2988	7375.726	6524.156	24874.51	20283.75	32286.96	22838.31	32213.51	30777.5	3.445069	2.868527	0.5203968	0.07909046	-0.02294512	0.5765422	0.2848636	0.5103732	0.4989575	9384	9761	39	24
755	29442	19081	137.0416	7399.238	6551.014	25054.29	20443.03	32480.34	23013.26	32426.71	30974.83	3.443287	2.868884	0.5179472	0.07943269	-0.02297716	0.5744027	0.2845421	0.5095121	0.4982967	9319	9723	39	24
760	29416	18978	137.7804	7419.926	6576.339	25231.95	20596.79	32674.69	23188.11	32629.07	31158.14	3.440874	2.868395	0.5155657	0.07994005	-0.02302767	0.5724781	0.2843144	0.508905	0.4981031	9256	9683	39	24
765	29390	18875	138.5152	7441.679	6603.934	25410.9	20751.14	32870.59	23366.93	32834.56	31343.21	3.438683	2.868182	0.5130759	0.08051367	-0.02308905	0.5705005	0.2840947	0.5086093	0.4978543	9193	9643	39	24
770	29364	18772	139.2458	7469.36	6636.313	25593.22	20908.69	33069.06	23544.19	33056.1	31545.82	3.437562	2.868858	0.5108371	0.08099966	-0.02313319	0.5687035	0.2839948	0.5083102	0.4971234	9129	9604	39	24
775	29338	18669	139.9722	7493.492	6665.58	25775.06	21066.73	33267.57	23725.34	33269.53	31739.28	3.435843	2.86909	0.5084077	0.08153131	-0.02318625	0.5667528	0.283788	0.5074723	0.4961701	9065	9565	39	24
780	29312	18566	140.6943	7514.378	6691.336	25957.83	21223.35	33467.5	23904.07	33476.91	31925.3	3.434035	2.868914	0.5062255	0.0821321	-0.02323646	0.5651211	0.2837644	0.5077023	0.4965528	9001	9526	39	24
785	29286	18463	141.4121	7532.63	6714.189	26141.54	21382.43	33668.24	24085.03	33680.1	32108.2	3.432308	2.868866	0.5040072	0.08267075	-0.02323639	0.5634416	0.2837066	0.507339	0.4962899	8935	9489	39	24
790	29260	18360	142.1255	7549.601	6736.474	26324.34	21541.55	33865.99	24266.61	33881.88	32289.45	3.430377	2.868766	0.5016277	0.08321462	-0.02323051	0.5616118	0.2836146	0.5065904	0.4953704	8872	9449	39	24
795	29234	18257	142.8344	7569.491	6761.45	26507.25	21702.12	34063.12	24448.54	34090.37	32478.6	3.428883	2.869165	0.4992243	0.08368918	-0.02319536	0.5597181	0.2834928	0.5066002	0.4953716	8807	9411	39	24
800	29208	18154	143.5387	7590.456	6787.26	26696.53	21867.4	34261.74	24629.34	34312.22	32679.98	3.428053	2.870034	0.4969747	0.0842138	-0.02316947	0.558019	0.2834668	0.5060593	0.4955382	8743	9372	39	24
805	29182	18051	144.2383	7604.972	6807.55	26882.28	22030.48	34459.25	24815.85	34515.25	32860.2	3.426341	2.870199	0.4944103	0.08485277	-0.02312054	0.5561425	0.2833509	0.505623	0.4955404	8681	9331	39	24
810	29156	17948	144.9333	7614.241	6822.316	27067.85	22193.31	34654.59	25000.29	34709.6	33030.96	3.424035	2.869715	0.4918663	0.08552303	-0.02306885	0.5543205	0.2832197	0.5055159	0.4957098	8621	9288	39	24
815	29130	17845	145.6234	7619.95	6835.654	27249.59	22351.97	34847.04	25186.93	34892.03	33188.32	3.42087	2.86857	0.4890816	0.08625733	-0.02303887	0.5523001	0.2830449	0.5053516	0.4957131	8562	9244	39	24
820	29104	17742	146.3086	7623.948	6847.13	27430.89	22511.69	35036	25372.83	35073.68	33344.8	3.417473	2.867301	0.4861843	0.08698528	-0.02299793	0.5501717	0.2828106	0.5051291	0.4961109	8504	9199	39	24
825	29078	17639	146.9888	7623.849	6855.032	27611.28	22670.27	35220.66	25556.85	35249.6	33493.76	3.413606	2.865569	0.4831989	0.08779366	-0.02295479	0.5480378	0.2826253	0.5046204	0.4954362	8447	9153	39	24
830	29052	17536	147.664	7624.286	6865.841	27790.56	22823.64	35406.64	25742.46	35423.05	33636.51	3.409526	2.863496	0.4802142	0.08877352	-0.02295756	0.5460302	0.2825921	0.5015967	0.4950958	8391	9106	39	24
835	29026	17433	148.334	7633.409	6884.668	27968.83	22975.78	35593.58	25925.98	35610.9	33794.91	3.406128	2.862019	0.4773917	0.08967476	-0.02295724	0.5441092	0.2826495	0.5011759	0.4950955	8336	9058	39	24
840	29000	17330	148.9988	7641.137	6902.5	28149.05	23128.12	35778.73	26107.5	35801.64	33953.74	3.402915	2.860562	0.4746195	0.09068631	-0.02295259	0.5423532	0.2828327	0.5016734	0.4952683	8280	9011	39	24
845	28974	17227	149.6582	7657.019	6927.912	28326.86	23279.19	35962.19	26286.22	36005.56	34127.98	3.400534	2.859931	0.4719559	0.09158133	-0.02293453	0.5406027	0.2830633	0.5019446	0.4957915	8226	8962	39	24
850	28948	17124	150.3122	7672.34	6955.015	28505.3	23441.03	36147.08	26488.86	36208.21	34303.24	3.398272	2.860542	0.4682393	0.09235472	-0.02286403	0.53773	0.2826624	0.5017519	0.496029	8170	8915	39	24
855	28922	17021	150.9606	7686.778	6980.581	28684.52	23604.9	36332.71	26693.29	36409.89	34477.67	3.395965	2.861128	0.4645056	0.09311015	-0.02277884	0.534837	0.2822248	0.5015569	0.4957406	8114	8868	39	24
860	28896	16918	151.6034	7691.215	6997.634	28864.07	23763.96	36520.36	26897.94	36590.21	34625.26	3.392812	2.8605	0.4609133	0.09412096	-0.02272247	0.5323118	0.2819657	0.5017733	0.4952122	8060	8819	39	24
865	28870	16815	152.2405	7704.998	7022.692	29044.22	23928.38	36710.93	27108	36787.51	34794.15	3.391066	2.86148	0.4572862	0.09492277	-0.02262312	0.5295858	0.2815923	0.501576	0.4949747	8007	8769	39	24
870	28844	16712	152.8717	7712.713	7040.747	29222.27	24089.24	36896.46	27309.93	36973.5	34950.06	3.38875	2.861599	0.4538607	0.09579714	-0.02250628	0.5271515	0.281362	0.5008976	0.4946146	7955	8718	39	24
875	28818	16609	153.497	7726.006	7061.552	29401.42	24250.84	37090.31	27511.05	37164.54	35113.74	3.388608	2.863323	0.4511138	0.09657787	-0.02240584	0.5252858	0.2813542	0.500572	0.4934674	7903	8667	39	24
880	28792	16506	154.1161	7741.873	7084.726	29577.3	24406.88	37287.09	27712.48	37351.26	35270.73	3.388736	2.865031	0.4485713	0.09747331	-0.02233899	0.5237057	0.2814692	0.5004241	0.4929723	7851	8616	39	24
885	28766	16403	154.7291	7755.416	7105.202	29749.67	24558.13	37481.72	27909.26	37528.45	35417.4	3.388723	2.86637	0.4462194	0.09840625	-0.02227252	0.5223531	0.2816641	0.5004572	0.4919222	7797	8567	39	24
890	28740	16300	155.3358	7770.908	7127.642	29919.1	24705.9	37674.4	28103.26	37705.61	35563.82	3.388818	2.867731	0.4439524	0.09934589	-0.02221115	0.5210871	0.2818829	0.5003681	0.4919018	7744	8517	39	24
895	28714	16197	155.9361	7784.372	7148.753	30090.82	24857.94	37867.89	28302.74	37882.49	35710.65	3.389085	2.86947	0.4415211	0.1002506	-0.02215614	0.5196155	0.282031	0.5002778	0.4913873	7694	8464	39	24
900	28688	16094	156.5298	7797.011	7169.125	30261.65	25008.68	38062.29	28503.08	38055.03	35852.52	3.389311	2.871103	0.4391206	0.1011765	-0.02208839	0.5182088	0.2822248	0.5006213	0.4913632	7642	8413	39	24
905	28662	15991	157.1169	7806.959	7187.442	30429.05	25154.49	38245.58	28693.68	38226.44	35990.18	3.3895	2.872527	0.4367234	0.1022442	-0.02199423	0.5169734	0.2825356	0.5005941	0.4905259	7594	8358	39	24
910	28636	15888	157.6971	7813.429	7201.253	30594.42	25296.04	38430.71	28881.73	38384.99	36112.86	3.38948	2.873389	0.4345756	0.1034049	-0.02188997	0.5160906	0.2829689	0.5006294	0.4898036	7544	8305	39	24
915	28610	15785	158.2704	7811.32	7206.407	30758.21	25436.07	38606.71	29061.23	38532.35	36223.72	3.388738	2.873484	0.4324487	0.1045904	-0.02178513	0.515254	0.2834397	0.5007919	0.4893253	7495	8251	39	24
920	28584	15682	158.8367	7813.268	7214.895	30922.91	25575.58	38779.96	29233.3	38692.39	36347.65	3.388727	2.87407	0.4305791	0.1057537	-0.02167531	0.5146575	0.2839715	0.5014029	0.4884581	7448	8195	39	24
925	28558	15579	159.3957	7801.681	7210.565	31089.03	25717.17	38947.01	29406.37	38834.41	36449.1	3.387814	2.873829	0.4284291	0.1071143	-0.02155876	0.5139846	0.2845357	0.5024071	0.4886065	7398	8142	39	24
930	28532	15476	159.9474	7805.389	7219.534	31258.92	25863.79	39115.16	29572.34	39013.46	36594.31	3.388848	2.875422	0.4266825	0.1081659	-0.02142185	0.5134266	0.2852053	0.502197	0.4877875	7346	8091	39	24
935	28506	15373	160.4916	7808.154	7227.383	31423.73	26005.89	39283.96	29738.3	39179.8	36728.25	3.389786	2.876884	0.4250449	0.1091615	-0.02130421	0.5129022	0.285849	0.5022442	0.4880635	7296	8038	39	24
940	28480	15270	161.0281	7804.431	7228.819	31593.55	26149.64	39452.48	29902.57	39343.49	36854.34	3.390927	2.878209	0.423534	0.1103926	-0.02120872	0.512718	0.2866156	0.5022266	0.4869024	7246	7985	39	24
945	28454	15167	161.5568	7816.91	7247.685	31756.88	26289.78	39621.59	30068.94	39525.99	37005.98	3.393441	2.881198	0.422021	0.1113301	-0.0211081	0.512243	0.2873264	0.5026043	0.4864508	7197	7931	39	24
950	28428	15064	162.0775	7827.742	7264.025	31926.38	26433.14	39794.59	30232.44	39713.65	37161.9	3.396683	2.88454	0.4208961	0.11232	-0.02107353	0.5121426	0.2881698	0.5020579	0.4861922	7150	7875	39	24
955	28402	14961	162.5901	7838.491	7279.59	32079.81	26560.97	39965.33	30391.82	39871.27	37289.3	3.398902	2.886787	0.4199046	0.1132481	-0.02103737	0.5121153	0.2890446	0.5020386	0.4859301	7097	7825	39	24
960	28376	14858	163.0944	7849.927	7294.917	32231.82	26683.22	40135.42	30541.64	40028.07	37414.64	3.401412	2.888833	0.4193418	0.1142323	-0.02099532	0.5125788	0.2901958	0.5019518	0.4854624	7046	7773	39	24
965	28350	14755	163.5902	7859.762	7306.759	32391.12	26815.82	40305.89	30692.13	40195.87	37553.03	3.405198	2.892115	0.4188732	0.115149	-0.02093938	0.5130828	0.291311	0.502406	0.4855303	6999	7717	39	24
970	28324	14652	164.0774	7867.729	7315.17	32559.86	26959.43	40478.27	30843.88	40376.91	37705.31	3.410286	2.896584	0.4185293	0.1160573	-0.02088468	0.5137019	0.2923745	0.501911	0.4849167	6950	7663	39	24
975	28298	14549	164.5557	7878.805	7326.054	32724.46	27100.77	40651.44	30996.52	40555.09	37857.12	3.415797	2.901502	0.4182504	0.1168755	-0.0208306	0.5142953	0.2934073	0.5021651	0.4853255	6904	7606	39	24
980	28272	14446	165.025	7893.095	7341.151	32881.11	27235.73	40813.68	31141.33	40734.73	38012.42	3.421333	2.906602	0.4178848	0.1176149	-0.02076859	0.5147311	0.2943524	0.5025613	0.4847016	6856	7551	39	24
985	28246	14343	165.485	7913.037	7360.395	33037.63	27372.66	40979.6	31286.16	40921.74	38179.95	3.427671	2.912495	0.4177214	0.1181527	-0.02069789	0.5151763	0.2952819	0.502754	0.4846964	6808	7496	39	24
990	28220	14240	165.9357	7932.055	7381.02	33177.2	27494.7	41117.36	31410.88	41101.15	38340.55	3.432725	2.91745	0.4172418	0.118667	-0.0206344	0.5152744	0.2960334	0.502809	0.4844803	6759	7442	39	24
995	28194	14137	166.3767	7956.134	7403.236	33312.85	27613.76	41257.3	31527.04	41280.67	38506.95	3.438349	2.922674	0.4172852	0.1189518	-0.02056225	0.5156748	0.296847	0.5028648	0.4836245	6709	7389	39	24
1000	28168	14034	166.8078	7979.037	7424.948	33453.27	27739.68	41398.85	31651.05	41465.77	38678.21	3.444551	2.928659	0.4170945	0.1192755	-0.02047777	0.5158922	0.2975427	0.5024227	0.4828987	6658	7337	39	24
1005	28142	13931	167.2289	8003.114	7446.318	33591.26	27863.96	41545.04	31776.66	41643.7	38843.89	3.45096	2.934726	0.4170607	0.1195378	-0.02036436	0.5162342	0.2983435	0.5021894	0.4820903	6607	7285	39	24
1010	28116	13828	167.6397	8030.147	7470.585	33729.5	27985.22	41694.13	31898.57	41825.16	39013.04	3.457863	2.940987	0.417348	0.1198126	-0.02028413	0.5168765	0.2992204	0.5024588	0.4813422	6557	7232	39	24
1015	28090	13725	168.04	8056.746	7493.717	33865.49	28107.3	41845.17	32024.15	41999.29	39177.89	3.464747	2.947387	0.4175939	0.119967	-0.02020029	0.5173606	0.300073	0.5022951	0.4809472	6507	7179	39	24
1020	28064	13622	168.4295	8081.755	7515.237	34001.56	28229.32	41997.14	32149.27	42169.5	39339.85	3.471712	2.953819	0.4179266	0.1200858	-0.02011962	0.5178928	0.3010051	0.5020555	0.4809866	6456	7127	39	24
1025	28038	13519	168.808	8102.638	7531.837	34143.18	28357.07	42150.06	32275.05	42341.58	39502.76	3.479047	2.960519	0.4183002	0.1202508	-0.0200224	0.5185286	0.3019066	0.5019602	0.4801391	6401	7079	39	24
1030	28012	13416	169.1753	8126.167	7550.639	34287.69	28488.3	42306.66	32402.39	42521.05	39675.5	3.486986	2.96781	0.4187818	0.1203184	-0.01992363	0.5191766	0.3028109	0.5018634	0.4795766	6348	7029	39	24
1035	27986	13313	169.5311	8147.403	7567.457	34431.57	28619.73	42462.87	32531.74	42695.08	39842.63	3.494883	2.975117	0.419185	0.1203997	-0.01981877	0.519766	0.303783	0.501014	0.4781792	6293	6981	39	24
1040	27960	13210	169.875	8163.945	7579.17	34575.19	28749.98	42615.28	32655.32	42862.99	40002.98	3.502488	2.981998	0.4196841	0.1205127	-0.019707	0.5204899	0.3048676	0.5015897	0.4775927	6239	6932	39	24
1045	27934	13107	170.2069	8177.219	7587.611	34723.72	28884.06	42767.83	32779.73	43034.04	40163.61	3.510378	2.989049	0.4201734	0.1207515	-0.01959575	0.5213292	0.3059876	0.5017929	0.476997	6186	6882	39	24
1050	27908	13004	170.5265	8192.579	7599.995	34862.79	29010.26	42918.73	32909.03	43192	40311.49	3.517702	2.995826	0.4204016	0.1209797	-0.01950457	0.5218767	0.3070758	0.502307	0.4766226	6133	6832	39	24
1055	27882	12901	170.8333	8207.686	7611.79	35011.31	29142.84	43069.8	33033.95	43368.18	40475.31	3.525874	3.003156	0.420836	0.1213078	-0.01942543	0.5227184	0.3083667	0.5028292	0.4770173	6080	6782	39	24
1060	27856	12798	171.1273	8219.194	7620.6	35161.62	29276.18	43220.08	33158.85	43541.55	40634.72	3.533962	3.010362	0.4212521	0.1217057	-0.01935722	0.5236006	0.3098095	0.5031255	0.4763244	6027	6732	39	24
1065	27830	12695	171.408	8233.546	7632.475	35312.15	29409.73	43372.53	33285.15	43718.86	40799.25	3.542418	3.017939	0.4217178	0.1220583	-0.01929697	0.5244792	0.3112393	0.5026388	0.4759354	5974	6682	39	24
1070	27804	12592	171.675	8245.343	7641.41	35471.33	29552.47	43522.62	33410.22	43910.73	40977.53	3.55136	3.026008	0.42214	0.1224457	-0.01923378	0.5253519	0.3126434	0.5030178	0.4753018	5919	6634	39	24
1075	27778	12489	171.9282	8260.921	7654.747	35633.59	29698.7	43675.7	33541.08	44113.33	41165.81	3.560908	3.034766	0.422452	0.1228645	-0.01917437	0.5261421	0.3140364	0.5035631	0.4752182	5864	6586	39	24
1080	27752	12386	172.167	8273.293	7663.758	35806.12	29857.15	43830.2	33674.09	44328.62	41367.73	3.571029	3.044151	0.4227479	0.1232471	-0.01911747	0.5268775	0.3153209	0.5037139	0.4744066	5810	6537	39	24
1085	27726	12283	172.3913	8290.034	7678.119	35972.62	30009.43	43988.7	33811.82	44536.61	41563.28	3.581276	3.053699	0.423037	0.1235966	-0.01905694	0.5275767	0.3167099	0.5029716	0.4738256	5755	6489	39	24
1090	27700	12180	172.6005	8307.261	7691.034	36133.63	30157.13	44146.67	33945.91	44735.1	41750.42	3.591202	3.06282	0.4234685	0.1239041	-0.01899044	0.5283822	0.3180541	0.5037767	0.4740558	5700	6441	39	24
1095	27674	12077	172.7943	8328.723	7706.686	36283.51	30295.78	44300.58	34073.93	44923.89	41931.01	3.600636	3.07148	0.423993	0.1240835	-0.01892105	0.5291554	0.3193631	0.5040159	0.4736276	5647	6391	39	24
1100	27648	11974	172.9724	8352.84	7726.604	36433.48	30433.89	44454.79	34205.83	45117.85	42115.17	3.61041	3.080552	0.424379	0.124332	-0.01885342	0.5298576	0.3207172	0.5044263	0.4730249	5593	6342	39	24
1105	27622	11871	173.1342	8373.156	7742.536	36592.89	30585.36	44609.11	34343.21	45322.98	42312.59	3.620705	3.090423	0.4245542	0.124497	-0.01876889	0.5302824	0.3218236	0.5039171	0.4727487	5539	6293	39	24
1110	27596	11768	173.2794	8395.539	7762.725	36743.57	30727.65	44765.82	34488.33	45512.4	42492.41	3.630719	3.100128	0.4245381	0.1247482	-0.01869566	0.5305907	0.3229743	0.5038239	0.4717879	5486	6243	39	24
1115	27570	11665	173.4075	8420.008	7783.929	36888.11	30867.77	44920.34	34633.11	45695.89	42670.29	3.640521	3.109828	0.4244571	0.1248382	-0.01860246	0.5306928	0.3239499	0.5038148	0.4714102	5434	6192	39	24
1120	27544	11562	173.5182	8443.943	7804.62	37022.58	30996.01	45070.99	34769.79	45862.06	42831.47	3.649707	3.118733	0.4245733	0.1249084	-0.01850759	0.5309741	0.3251789	0.5034596	0.4712852	5382	6141	39	24
1125	27518	11459	173.6108	8461.168	7819.41	37147.17	31114.19	45207.08	34896.29	46009.59	42970.92	3.657677	3.126455	0.4245274	0.1251114	-0.01841739	0.5312214	0.3263626	0.5031853	0.469849	5329	6091	39	24
1130	27492	11356	173.6849	8473.606	7827.909	37277.5	31233.42	45344.68	35014.53	46157.53	43108.13	3.665714	3.133747	0.4249065	0.1254298	-0.0183693	0.531967	0.3277934	0.502994	0.4691793	5276	6041	39	24
1135	27467	11254	173.7448	8500.945	7850.551	37388.68	31340.74	45476.06	35130.46	46303.18	43252.13	3.673613	3.141393	0.425137	0.1253784	-0.0182953	0.5322201	0.3289521	0.5027546	0.4689888	5223	5992	39	24
1140	27442	11152	173.7854	8530.688	7877.154	37500.89	31445.06	45609.22	35247.77	46453.94	43396.66	3.681978	3.149289	0.4253979	0.1255191	-0.01822797	0.532689	0.330377	0.5028694	0.4687052	5169	5944	39	24
1145	27418	11051	173.8112	8556.269	7900.752	37617.29	31551.03	45741.47	35366.55	46605.65	43537.01	3.69066	3.157352	0.4256024	0.1258827	-0.01817692	0.5333081	0.3319067	0.5033934	0.4689168	5117	5895	39	24
1150	27393	10950	173.817	8587.208	7929.722	37726.7	31648.38	45877.6	35483.7	46750.21	43672.51	3.69937	3.1653	0.4260544	0.1261576	-0.01814164	0.5340703	0.3335907	0.5031963	0.4681279	5065	5846	39	24
1155	27368	10849	173.8021	8617.121	7957.926	37827.17	31736.4	46009.43	35597.82	46879.16	43790.83	3.707552	3.172667	0.4264733	0.1265021	-0.01809049	0.534885	0.3353172	0.502627	0.4676007	5013	5797	39	24
1160	27343	10748	173.766	8649.32	7988.413	37896.4	31800.51	46129.41	35708.9	46962.04	43868.94	3.713761	3.178595	0.4265626	0.1266158	-0.0180125	0.5351659	0.3370349	0.5029773	0.4667845	4961	5748	39	24
1165	27318	10647	173.7081	8686.515	8019.31	37945.76	31850.6	46230.91	35791.78	47033.64	43948.04	3.719165	3.183734	0.4270747	0.1262349	-0.01787874	0.5354308	0.3384101	0.5031464	0.4662346	4908	5700	39	24
1170	27293	10546	173.6277	8724.131	8051.177	37997.1	31902.36	46328.95	35874.54	47113.5	44032.54	3.725239	3.189493	0.4274948	0.1259846	-0.01773346	0.535746	0.339844	0.5090082	0.4652949	4855	5652	39	24
1175	27268	10445	173.5243	8752.566	8071.537	38055.24	31967.51	46423.54	35957.82	47192.07	44120.27	3.73154	3.195727	0.4277989	0.1255635	-0.01754913	0.5358133	0.3411095	0.5094303	0.4644327	4802	5604	39	24
1180	27243	10344	173.397	8786.548	8098.366	38112.46	32039.68	46512.92	36047.76	47285.1	44228.33	3.738478	3.203272	0.4276641	0.1249165	-0.01737477	0.5352058	0.3420111	0.5095708	0.4647138	4750	5555	39	24
1185	27218	10243	173.2453	8812.832	8117.554	38169.4	32108.75	46598.31	36133.01	47366.14	44319.59	3.74496	3.210113	0.4275805	0.124473	-0.01720622	0.5348473	0.3430985	0.5099092	0.4642195	4697	5507	39	24
1190	27193	10142	173.0684	8835.167	8132.246	38225.9	32181.6	46680.73	36220.34	47441.4	44407.36	3.751271	3.217046	0.4273311	0.1239472	-0.01705301	0.5342254	0.3440076	0.5106488	0.4651942	4644	5459	39	24
1195	27167	10041	172.8656	8855.488	8145.838	38289.05	32263.82	46761.99	36314.64	47527.08	44504.67	3.75824	3.224882	0.4267815	0.1234675	-0.01689155	0.5333574	0.3447392	0.5115028	0.4649935	4591	5411	39	24
1200	27141	9940	172.6359	8870.933	8152.453	38357.84	32351.69	46841.28	36400.69	47616.27	44607.59	3.765365	3.232682	0.426504	0.1229061	-0.01672673	0.5326833	0.3455804	0.512173	0.465996	4536	5365	39	24
1205	27114	9839	172.3787	8887.167	8160.536	38409.82	32419.78	46914.53	36477.83	47679.44	44682.79	3.771906	3.239632	0.4264312	0.1224392	-0.01659658	0.5322739	0.3467071	0.5124505	0.4662059	4480	5320	39	24
1210	27088	9738	172.093	8900.294	8165.697	38464.51	32489.78	46984.21	36551.77	47745.4	44759.19	3.77856	3.246632	0.4263786	0.1220481	-0.01649862	0.5319281	0.3478967	0.5128363	0.4655987	4425	5274	39	24
1215	27062	9637	171.778	8912.056	8169.787	38519.75	32558.74	47053.54	36624.61	47810.07	44832.44	3.78549	3.253759	0.4263928	0.1217419	-0.01640355	0.5317312	0.3492258	0.5131265	0.4663277	4370	5228	39	24
1220	27036	9536	171.4328	8923.747	8176.434	38575.28	32628.89	47124.36	36707.68	47873.68	44902.96	3.792739	3.261458	0.426083	0.1215142	-0.01631574	0.5312814	0.350538	0.5132131	0.4686451	4317	5180	39	24
1225	27010	9435	171.0563	8927.456	8173.123	38640.78	32707.41	47193.12	36787.43	47943.35	44973.63	3.800139	3.269008	0.4258268	0.1215285	-0.01622425	0.531131	0.3519011	0.5130896	0.4694224	4262	5134	39	24
1230	26984	9334	170.6475	8935.619	8177.727	38696.3	32775.5	47259.86	36872.15	48003.97	45034.32	3.807428	3.276667	0.4253128	0.1215891	-0.01614048	0.5307615	0.3534499	0.5131776	0.4711806	4209	5086	39	24
1235	26961	9236	170.2304	8945.237	8184.899	38738.23	32830.78	47314.13	36949.16	48052.81	45082.2	3.814457	3.284134	0.4247039	0.1217206	-0.01610136	0.5303231	0.3551704	0.513534	0.4721741	4157	5040	39	24
1240	26938	9138	169.7804	8954.374	8191.376	38782.5	32888.32	47366.6	37020.93	48107.16	45138.46	3.822285	3.292283	0.4242947	0.1217517	-0.01604427	0.5300021	0.3568163	0.5136791	0.4734077	4105	4994	39	24
1245	26915	9040	169.2963	8958.875	8193.28	38829.32	32951.19	47414.33	37092.86	48162.05	45196.09	3.830329	3.300826	0.4237461	0.1217673	-0.01601039	0.529503	0.358396	0.5141593	0.4747788	4051	4950	39	24
1250	26892	8942	168.7772	8955.808	8186.001	38881.07	33015.9	47456.6	37151.08	48217.17	45252.72	3.838672	3.309204	0.4235699	0.1218425	-0.01594441	0.529468	0.3602417	0.5147618	0.4755088	3997	4906	39	24
1255	26869	8844	168.2218	8943.988	8167.916	38931.32	33073.62	47487.8	37181.12	48262.81	45301.96	3.846395	3.316325	0.4241301	0.1218422	-0.01590202	0.5300703	0.3624599	0.5150384	0.4769335	3942	4863	39	24
1260	26846	8746	167.629	8939.851	8161.538	38956.14	33113.36	47514	37224.84	48277.97	45324.95	3.853158	3.323365	0.4239629	0.1216787	-0.01584822	0.5297933	0.3645828	0.5153213	0.4781614	3887	4820	39	24
1265	26823	8648	166.9973	8929.835	8144.459	38963.23	33122.74	47533.36	37224.89	48252.78	45309.51	3.859109	3.328014	0.425379	0.121454	-0.01573831	0.5310947	0.3673989	0.5158418	0.4775671	3833	4776	39	24
1270	26799	8549	166.3154	8921.672	8128.916	38966.48	33138.64	47552.17	37236.51	48224.14	45298.61	3.865394	3.33373	0.4263546	0.1209147	-0.01560541	0.531664	0.3698498	0.5164347	0.4802901	3779	4731	39	24
1275	26775	8450	165.5912	8906.833	8107.228	38967.76	33156.23	47564.51	37252.55	48184.67	45274.36	3.871007	3.339107	0.4268965	0.1204815	-0.01547783	0.5319002	0.3721099	0.5171598	0.4815385	3725	4686	39	24
1280	26751	8351	164.8235	8894.44	8087.676	38952.6	33159.75	47573.07	37263.73	48121.01	45231.12	3.876046	3.344002	0.4275361	0.1198456	-0.01533731	0.5320444	0.3744226	0.5177823	0.4828164	3671	4641	39	24
1285	26727	8252	164.0105	8881.953	8069.37	38927.64	33154.12	47566.95	37265.68	48052.23	45181.31	3.880605	3.348544	0.4279868	0.1192785	-0.01520451	0.5320608	0.3768596	0.5186621	0.4830344	3617	4596	39	24
1290	26703	8153	163.1507	8865.136	8045.357	38898.3	33148.32	47554.41	37262.14	47972.46	45125.21	3.884768	3.352869	0.4284439	0.1185246	-0.01506967	0.5318989	0.3792979	0.519318	0.4846069	3564	4550	39	24
1295	26679	8054	162.2424	8838.511	8013.197	38858.78	33131.64	47532.32	37256.78	47862.26	45032.89	3.887365	3.355711	0.4286104	0.118018	-0.01497416	0.5316542	0.3819631	0.5199901	0.4854731	3510	4505	39	24
1300	26655	7955	161.2836	8802.919	7972.908	38816.81	33119.89	47499.96	37251.4	47739.5	44934.2	3.88963	3.358803	0.4284169	0.1172687	-0.01485822	0.5308274	0.3842712	0.5206788	0.4866122	3456	4460	39	24
1305	26631	7856	160.2725	8764.567	7934.225	38762.06	33101.43	47446.6	37243.07	47606.66	44828.25	3.891214	3.362006	0.4275273	0.1164152	-0.01473517	0.5292073	0.3863694	0.5213849	0.4884165	3402	4415	39	24
1310	26607	7757	159.2072	8714.733	7882.417	38717.89	33088.57	47383.65	37217.41	47481.59	44724.57	3.893071	3.364888	0.4269897	0.115797	-0.01460351	0.5281832	0.3887384	0.5219801	0.4903958	3349	4369	39	24
1315	26583	7658	158.0854	8657.938	7827.97	38682.33	33076.26	47312.76	37192.97	47367.78	44615.49	3.895261	3.367804	0.4261122	0.1158901	-0.01454511	0.5274572	0.3915973	0.5225908	0.4922956	3296	4323	39	24
1320	26559	7559	156.905	8594.275	7764.162	38660.58	33092.3	47232.61	37173.42	47277.09	44539.51	3.898682	3.37282	0.4246767	0.1155748	-0.01438915	0.5258624	0.3935768	0.5230851	0.4959651	3245	4275	39	24
1325	26535	7460	155.6637	8526.595	7691.683	38642.11	33095.74	47142.6	37119.02	47194.8	44455.82	3.902579	3.376547	0.4243708	0.1159611	-0.01430067	0.5260313	0.3965767	0.5235925	0.5002681	3194	4227	39	24
1330	26512	7361	154.3589	8450.694	7615.532	38622.4	33104.88	47044.12	37061.54	47102.07	44379.29	3.906453	3.381106	0.4238647	0.1156103	-0.01412754	0.5253475	0.3977959	0.5242494	0.5015623	3143	4179	39	24
1335	26489	7262	152.9882	8369.09	7530.3	38598.69	33121.12	46937.25	37009.16	46998.3	44293.68	3.910696	3.386487	0.4228628	0.1151968	-0.01384996	0.5242097	0.3984308	0.5246489	0.5057835	3092	4131	39	24
1340	26466	7163	151.5487	8279.319	7437.425	38554.67	33112.15	46819.64	36936.98	46848.34	44162.18	3.913154	3.389656	0.4222923	0.1147814	-0.01357543	0.5234983	0.3993336	0.5251989	0.5102611	3040	4084	39	24
1345	26443	7064	150.0375	8189.969	7343.547	38483.39	33094.52	46692.06	36866.79	46654.66	44009.34	3.914298	3.39281	0.4212701	0.1134212	-0.01320387	0.5214875	0.3990823	0.525906	0.5125991	2989	4036	39	24
1350	26420	6965	148.4517	8073.257	7224.709	38456.55	33118.7	46544.72	36784.32	46514.88	43902.5	3.917779	3.39817	0.4199862	0.1124097	-0.01278686	0.5196091	0.3990234	0.5267767	0.5135678	2937	3989	39	24
1355	26397	6866	146.7879	7945.947	7093.22	38426.9	33137.29	46370.91	36663.51	46374.78	43797.52	3.920955	3.402715	0.4192672	0.1113134	-0.01234015	0.5182405	0.3993872	0.5273813	0.5152927	2886	3941	39	24
1360	26374	6767	145.0429	7814.825	6966.156	38398.84	33145.18	46182.15	36528.46	46245.18	43694.22	3.923837	3.40671	0.4185421	0.1105985	-0.01201342	0.5171271	0.4008019	0.5280035	0.516477	2834	3894	39	24
1365	26351	6668	143.2128	7678.19	6847.037	38379.32	33157.38	45982.5	36412.47	46132.52	43596.36	3.927311	3.41212	0.416577	0.1103972	-0.01178371	0.5151904	0.4025183	0.5287942	0.5152969	2782	3847	39	24
1370	26328	6569	141.294	7531.728	6703.2	38357.06	33168.04	45771.62	36245.87	46005.96	43496.61	3.929802	3.41532	0.4163886	0.1096885	-0.01159542	0.5144816	0.4036353	0.5294565	0.5183437	2730	3800	39	24
1375	26305	6470	139.2822	7380.492	6566.547	38304.18	33122.87	45549.34	36056.16	45820	43322.68	3.929866	3.414961	0.4167887	0.1096423	-0.01152629	0.5149046	0.4067622	0.5302937	0.5188563	2679	3752	39	24
1380	26282	6371	137.1733	7243.903	6424.43	38273.01	33159.46	45391.63	35983.85	45642.2	43183.92	3.933602	3.421523	0.4149548	0.1084287	-0.0113041	0.5120794	0.404806	0.5309998	0.5215822	2628	3704	39	24
1385	26382	6371	137.1733	7243.903	6424.43	38273.01	33159.46	45391.63	35983.85	45642.2	43183.92	3.933602	3.421523	0.4149548	0.1084287	-0.0113041	0.5120794	0.404806	0.5309998	0.5215822	2628	3704	39	24
1390	26482	6371	137.1733	7243.903	6424.43	38273.01	33159.46	45391.63	35983.85	45642.2	43183.92	3.933602	3.421523	0.4149548	0.1084287	-0.0113041	0.5120794	0.404806	0.5309998	0.5215822	2628	3704	39	24
1395	26582	6371	137.1733	7243.903	6424.43	38273.01	33159.46	45391.63	35983.85	45642.2	43183.92	3.933602	3.421523	0.4149548	0.1084287	-0.0113041	0.5120794	0.404806	0.5309998	0.5215822	2628	3704	39	24
1400	26682	6371	137.1733	7243.903	6424.43	38273.01	33159.46	45391.63	35983.85	45642.2	43183.92	3.933602	3.421523	0.4149548	0.1084287	-0.0113041	0.5120794	0.404806	0.5309998	0.5215822	2628	3704	39	24
1405	26782	6371	137.1733	7243.903	6424.43	38273.01	33159.46	45391.63	35983.85	45642.2	43183.92	3.933602	3.421523	0.4149548	0.1084287	-0.0113041	0.5120794	0.404806	0.5309998	0.5215822	2628	3704	39	24
1410	26882	6371	137.1733	7243.903	6424.43	38273.01	33159.46	45391.63	35983.85	45642.2	43183.92	3.933602	3.421523	0.4149548	0.1084287	-0.0113041	0.5120794	0.404806	0.5309998	0.5215822	2628	3704	39	24
1415	26982	6371	137.1733	7243.903	6424.43	38273.01	33159.46	45391.63	35983.85	45642.2	43183.92	3.933602	3.421523	0.4149548	0.1084287	-0.0113041	0.5120794	0.404806	0.5309998	0.5215822	2628	3704	39	24
1420	27082	6371	137.1733	7243.903	6424.43	38273.01	33159.46	45391.63	35983.85	45642.2	43183.92	3.933602	3.421523	0.4149548	0.1084287	-0.0113041	0.5120794	0.404806	0.5309998	0.5215822	2628	3704	39	24
1425	27182	6371	137.1733	7243.903	6424.43	38273.01	33159.46	45391.63	35983.85	45642.2	43183.92	3.933602	3.421523	0.4149548	0.1084287	-0.0113041	0.5120794	0.404806	0.5309998	0.5215822	2628	3704	39	24
1430	27282	6371	137.1733	7243.903	6424.43	38273.01	33159.46	45391.63	35983.85	45642.2	43183.92	3.933602	3.421523	0.4149548	0.1084287	-0.0113041	0.5120794	0.404806	0.5309998	0.5215822	2628	3704	39	24
1435	27382	6371	137.1733	7243.903	6424.43	38273.01	33159.46	45391.63	35983.85	45642.2	43183.92	3.933602	3.421523	0.4149548	0.1084287	-0.0113041	0.5120794	0.404806	0.5309998	0.5215822	2628	3704	39	24
1440	27482	6371	137.1733	7243.903	6424.43	38273.01	33159.46	45391.63	35983.85	45642.2	43183.92	3.933602	3.421523	0.4149548	0.1084287	-0.0113041	0.5120794	0.404806	0.5309998	0.5215822	2628	3704	39	24
```

</details>

<details>
<summary>Januar–juni 2026 · dekning, sesjon, ATR-regime og utstedelsestid</summary>

Hver oppdeling summerer til totalen. single er et overlappende delutvalg. Klokke og ukedag gjelder UTC med mandag = 0. Sesjoner 0–3 tilsvarer Asia, Europa, overlapp og USA. ATR-regime følger fortegnet til det kausale atr_z-feltet. Vekt er andelen av samlet horisontvekt. Delsummene bidrar direkte til normalisert gevinst.

```text
gruppe	n	vekt	W	A	kryss	sum
atr_z_sign:-1	2894353	0.5142462	0.2826907	0.04510637	-0.01026279	0.3175343
atr_z_sign:1	2807375	0.4857538	0.3204334	0.03596666	-0.009242181	0.3471579
full	4740811	0.7224152	0.4933933	0.04283601	-0.01469655	0.5215328
hour:0	387090	0.07437367	0.04718312	0.006340748	-0.001693065	0.0518308
hour:1	372258	0.0689492	0.04291107	0.006247008	-0.001569565	0.04758852
hour:2	357426	0.06414111	0.03531654	0.006882921	-0.00149462	0.04070484
hour:3	342594	0.05982926	0.03187674	0.004350912	-0.001113618	0.03511404
hour:4	327762	0.05592343	0.03024081	0.005087547	-0.001171526	0.03415683
hour:5	312930	0.05235407	0.03319665	0.005352542	-0.001277782	0.03727141
hour:6	298098	0.0490676	0.03542619	0.002348986	-0.0008308782	0.0369443
hour:7	283266	0.04602233	0.0322807	0.002252218	-0.0006911376	0.03384178
hour:8	268434	0.04318516	0.02726148	0.003930998	-0.0009007116	0.03029176
hour:9	253602	0.0405294	0.02746919	0.002357097	-0.0007269823	0.02909931
hour:10	238770	0.0380332	0.02650268	0.002996574	-0.0007065087	0.02879275
hour:11	223938	0.03567843	0.02572806	0.004892848	-0.0009670072	0.0296539
hour:12	209106	0.03344989	0.02747223	0.005712119	-0.00109134	0.03209301
hour:13	194274	0.03133471	0.02850042	0.004667161	-0.0009485812	0.032219
hour:14	179442	0.0293219	0.0265143	0.005551152	-0.001121586	0.03094387
hour:15	164610	0.027402	0.02175989	0.004290144	-0.0007853831	0.02526465
hour:16	149779	0.02556689	0.01454458	0.003424892	-0.0004925295	0.01747694
hour:17	137982	0.02446968	0.0116878	0.002837351	-0.0004758569	0.01404929
hour:18	124029	0.02294164	0.01137855	-0.001831464	5.913358e-05	0.00960622
hour:19	109638	0.02136293	0.005612134	8.808184e-05	-3.429937e-05	0.005665917
hour:20	95484	0.01986696	0.003204359	0.0002509214	-3.334235e-05	0.003421938
hour:21	37212	0.008010913	-0.0002761737	-0.0008322033	0.000111088	-0.000997289
hour:22	241736	0.04970951	0.009396591	0.001006048	-0.0002947063	0.01010793
hour:23	392268	0.07847614	0.04793626	0.002868427	-0.001254163	0.04955052
session:0	3032162	0.552824	0.313484	0.04048514	-0.01069992	0.3432692
session:1	1268010	0.2034485	0.1392421	0.01642974	-0.003992347	0.1516795
session:2	747432	0.1215085	0.1042468	0.02022058	-0.00394689	0.1205205
session:3	654124	0.122219	0.04615125	0.003937578	-0.0008658065	0.04922302
short	960917	0.2775848	0.1097308	0.03823702	-0.004808415	0.1431594
single	41419	0.005018064	0.004523396	-2.16706e-05	-4.417314e-06	0.004497308
weekday:0	964605	0.1466813	0.1463146	0.001843953	-0.003022385	0.1451361
weekday:1	948750	0.1448897	0.06277946	-0.008410755	-0.0004092067	0.0539595
weekday:2	948750	0.1448897	0.05038635	0.004762466	-0.001715565	0.05343325
weekday:3	952550	0.1482717	0.1064409	0.02110819	-0.004400346	0.1231488
weekday:4	1758469	0.3900255	0.2176106	0.05768181	-0.009185915	0.2661065
weekday:6	128604	0.02524209	0.01959232	0.004087359	-0.0007715508	0.02290813
```

</details>

<details>
<summary>Januar–juni 2026 · samspill mellom tidsrammer</summary>

Ekstra skårendring ved felles inngrep utover summen av to enkeltinngrep. Positivt tall betyr større feil ved felles erstatning enn det summerte enkelttapet tilsier. Dette omfatter også tapsfunksjonens ikke-additivitet.

```text
par	MFE_norm	W_bp2	A_bp2
H1+D1	0.008762022	170.3272	5.905861
H1+H4	0.02521922	313.8403	53.90121
H4+D1	0.008778489	170.1525	4.620881
M15+D1	-0.001856249	-10.55014	-3.004878
M15+H1	0.009377306	101.4983	23.50826
M15+H4	0.01696847	200.7376	52.20577
M5+D1	0.000945269	29.31396	-2.525845
M5+H1	0.005238286	-34.19831	29.44222
M5+H4	0.01368491	70.4547	58.09742
M5+M15	0.009525052	59.24729	28.74237
```

</details>

<details>
<summary>Kolonneregister · 2 947 fysiske inputs</summary>

Nullbasert indeks. Feltet viser nåverdi eller historikk og kildestrøm. TF er primær klokke. Endring er RMS av endret MFE i bp over begge sider og alle 288 horisonter ved enkeltvis erstatning med FIT-snittet på 64 fordelte rader per periode. n er antall prøverader med endret prognose. Kolonner med 0 i begge perioder var konstante i alle seks årsarkiver. Dette er funksjonell følsomhet. Tabellen kan ikke brukes som en rangering av selvstendig informasjonsverdi.

```text
id	felt	familie	TF	RMS_2025	n_2025	RMS_2026	n_2026
0	snapshot:signal:atr_z	vol_compression	M5	0.1938216	64	0.1426995	64
1	snapshot:signal:ret_1	momentum_flow	M5	0.04177493	64	0.08097673	64
2	snapshot:signal:ret_20	momentum_flow	M5	0.03059321	64	0.0424003	64
3	snapshot:signal:rvol_20	vol_compression	M5	0.2180478	64	0.4784568	64
4	snapshot:signal:ema20_slope_atr	trend_ema	M5	0.01838278	64	0.01634489	64
5	snapshot:signal:_v1_pk_sigma20	vol_compression	M5	0.1788802	64	0.3904345	64
6	snapshot:signal:_v1_ema3_ema6_spread_atr	trend_ema	M5	0.02942825	64	0.02435676	64
7	snapshot:signal:_v1_range_z	vol_compression	M5	0.2043093	64	0.149953	64
8	snapshot:signal:_v1_kama30_change_5_atr	trend_ema	M5	0.01934349	64	0.01768241	64
9	snapshot:signal:_v1_tema20_change_3_atr	trend_ema	M5	0.02176128	64	0.02124153	64
10	snapshot:signal:_v1_bb_squeeze_20_2	vol_compression	M5	0.1290949	64	0.1020565	64
11	snapshot:signal:_v1_bb10_bandwidth_change_3	vol_compression	M5	0.17332	64	0.2215885	64
12	snapshot:signal:_v1_kurt_r	vol_compression	M5	0.05945709	64	0.1531925	64
13	snapshot:signal:smc_swing_state=0	structure_swing	M5	0.03475365	64	0.03777594	64
14	snapshot:signal:smc_swing_state=1	structure_swing	M5	0.06105717	64	0.04408529	64
15	snapshot:signal:smc_swing_state=2	structure_swing	M5	0.04433801	64	0.05188627	64
16	snapshot:signal:smc_swing_state=3	structure_swing	M5	0.01609315	64	0.01605923	64
17	snapshot:signal:smc_swing_state=4	structure_swing	M5	0.05679325	64	0.006138465	64
18	snapshot:signal:smc_bos_up	structure_swing	M5	0.004679593	64	0.03393826	64
19	snapshot:signal:smc_bos_down	structure_swing	M5	0.02618753	64	0.03366188	64
20	snapshot:signal:smc_choch	structure_swing	M5	0.003980918	64	0.02188677	64
21	snapshot:signal:smc_sweep_up_state	smc_liquidity	M5	0.04468904	64	0.06774095	64
22	snapshot:signal:smc_sweep_down_state	smc_liquidity	M5	0.004941357	64	0.03368482	64
23	snapshot:signal:smc_sweep_event_age_bars	smc_liquidity	M5	0.02691603	64	0.04418426	64
24	snapshot:signal:smc_pivot_envelope_position	smc_liquidity	M5	0.02094409	64	0.01503931	64
25	snapshot:signal:smc_pivot_envelope_width_atr	smc_liquidity	M5	0.03420517	64	0.04121047	64
26	snapshot:signal:vol_z_20	momentum_flow	M5	0.271647	64	0.2657548	64
27	snapshot:signal:vol_ratio_5_20	momentum_flow	M5	0.2092386	64	0.1932284	64
28	snapshot:signal:vol_pct_96	momentum_flow	M5	0.2448228	64	0.2335938	64
29	snapshot:signal:chart.foundation_bos_up_event_age_bars	structure_swing	M5	0.03228144	64	0.04505153	64
30	snapshot:signal:chart.foundation_bos_down_event_age_bars	structure_swing	M5	0.01781183	64	0.01331525	64
31	snapshot:signal:chart.foundation_choch_event_age_bars	structure_swing	M5	0.01741791	64	0.01771625	64
32	snapshot:signal:ctx_cont.m15_ema5_20_spread_atr_canon_v2	trend_ema	M15	0.03483305	64	0.0367556	64
33	snapshot:signal:ctx_cont._v1h1_ema_diff	trend_ema	H1	0.02829385	64	0.03045156	64
34	snapshot:signal:ctx_cont._v1h4_ema_diff	trend_ema	H4	0.01575508	64	0.01434409	64
35	snapshot:signal:ctx_cont.d1_ema_slope_20_canon_v2	trend_ema	D1	0.03416972	64	0.02621672	64
36	snapshot:signal:candle.raw_body_signed_range	price_action_candle	M5	0.0253043	64	0.02700291	64
37	snapshot:signal:candle.raw_upper_wick_share	price_action_candle	M5	0.08428282	64	0.06801935	64
38	snapshot:signal:candle.raw_lower_wick_share	price_action_candle	M5	0.06948763	64	0.04811134	64
39	snapshot:signal:candle.raw_open_position_previous_range	price_action_candle	M5	0.0135276	64	0.01753619	64
40	snapshot:signal:candle.raw_close_change_local_geometry	price_action_candle	M5	0.04344212	64	0.05561106	64
41	snapshot:signal:candle.raw_high_change_local_geometry	price_action_candle	M5	0.03237727	64	0.04692569	64
42	snapshot:signal:candle.raw_low_change_local_geometry	price_action_candle	M5	0.03306823	64	0.03645933	64
43	snapshot:signal:candle.raw_body_change_local_geometry	price_action_candle	M5	0.0367953	64	0.04282837	64
44	snapshot:signal:candle.raw_open_above_previous_high_local_geometry	price_action_candle	M5	0.007309333	64	0.006093952	64
45	snapshot:signal:candle.raw_open_below_previous_low_local_geometry	price_action_candle	M5	0.01929231	64	0.004294125	64
46	snapshot:signal:candle.raw_body_overlap_previous_local_geometry	price_action_candle	M5	0.05598371	64	0.06475861	64
47	snapshot:signal:candle.raw_body_contains_previous_flag	price_action_candle	M5	0.01784873	64	0.01636804	64
48	snapshot:signal:candle.raw_body_contained_by_previous_flag	price_action_candle	M5	0.03612548	64	0.03916969	64
49	snapshot:signal:candle.raw_range_contains_previous_flag	price_action_candle	M5	0.02164293	64	0.01899638	64
50	snapshot:signal:candle.raw_range_contained_by_previous_flag	price_action_candle	M5	0.0775543	64	0.09364137	64
51	snapshot:signal:candle.raw_bull_body_covers_previous_bear_body_event	price_action_candle	M5	0.0165545	64	0.03989387	64
52	snapshot:signal:candle.raw_bear_body_covers_previous_bull_body_event	price_action_candle	M5	0.07553849	64	0.06809336	64
53	snapshot:signal:candle.raw_high_rejection_previous_high_event	price_action_candle	M5	0.02651789	64	0.02445678	64
54	snapshot:signal:candle.raw_low_rejection_previous_low_event	price_action_candle	M5	0.03237556	64	0.0281511	64
55	snapshot:signal:candle.raw_observed_body_direction_duration_bars	price_action_candle	M5	0.04913981	64	0.03970037	64
56	snapshot:signal:candle.raw_observed_range_relation_duration_bars	price_action_candle	M5	0.0377781	64	0.02249324	64
57	snapshot:signal:chart.local_ema50_200_bull_state	trend_ema	M5	0.04424061	64	0.04120696	64
58	snapshot:signal:chart.local_ema50_200_cross_up	trend_ema	M5	0.07511905	64	0.001553237	64
59	snapshot:signal:chart.local_ema50_200_cross_down	trend_ema	M5	0.001519038	64	0.001518507	64
60	snapshot:signal:chart.local_price_vs_ema50_atr	trend_ema	M5	0.04757594	64	0.03696709	64
61	snapshot:signal:chart.local_price_vs_ema200_atr	trend_ema	M5	0.03799823	64	0.04437605	64
62	snapshot:signal:chart.local_ema50_slope_atr	trend_ema	M5	0.0204252	64	0.02421907	64
63	snapshot:signal:chart.local_ema200_slope_atr	trend_ema	M5	0.03372086	64	0.04455843	64
64	snapshot:signal:chart.local_ema50_200_spread_delta_5_atr	trend_ema	M5	0.04373316	64	0.03790427	64
65	snapshot:signal:chart.local_kama_efficiency_30	trend_ema	M5	0.05292687	64	0.05338472	64
66	snapshot:signal:chart.local_ema50_200_state_age_bars	trend_ema	M5	0.01663067	64	0.01921077	64
67	snapshot:signal:chart.local_price_vs_ema50_state_age_bars	trend_ema	M5	0.0254957	64	0.03951747	64
68	snapshot:signal:chart.local_price_vs_ema200_state_age_bars	trend_ema	M5	0.03690516	64	0.04912065	64
69	snapshot:signal:chart.local_price_x_ema50_cross_up	trend_ema	M5	0.04400905	64	0.03873419	64
70	snapshot:signal:chart.local_price_x_ema50_cross_down	trend_ema	M5	0.06657374	64	0.0112669	64
71	snapshot:signal:chart.local_price_x_ema200_cross_up	trend_ema	M5	0.004154797	64	0.003074842	64
72	snapshot:signal:chart.local_price_x_ema200_cross_down	trend_ema	M5	0.04872932	64	0.03904898	64
73	snapshot:signal:level_above_dist_atr	smc_liquidity	M5	0.01792208	64	0.02056947	64
74	snapshot:signal:level_above2_dist_atr	smc_liquidity	M5	0.03853186	64	0.03813388	64
75	snapshot:signal:level_above2_present	smc_liquidity	M5	0.02471131	64	0.03889828	64
76	snapshot:signal:level_above_touch_count	smc_liquidity	M5	0.01634244	64	0.01518647	64
77	snapshot:signal:level_above_recurrence_dist_atr	smc_liquidity	M5	0.03798476	64	0.02083369	64
78	snapshot:signal:level_above_age_bars	smc_liquidity	M5	0.0332703	64	0.03241571	64
79	snapshot:signal:level_above_bars_since_touch	smc_liquidity	M5	0.006397129	64	0.08150663	64
80	snapshot:signal:level_above_mean_reaction_atr	smc_liquidity	M5	0.06705269	64	0.05305719	64
81	snapshot:signal:level_above_max_reaction_atr	smc_liquidity	M5	0.03416871	64	0.03444972	64
82	snapshot:signal:level_above_last_reaction_atr	smc_liquidity	M5	0.03358262	64	0.04458061	64
83	snapshot:signal:level_below_dist_atr	smc_liquidity	M5	0.02245749	64	0.02647201	64
84	snapshot:signal:level_below_present	smc_liquidity	M5	0.001978462	64	0.001746017	64
85	snapshot:signal:level_below2_dist_atr	smc_liquidity	M5	0.04170721	64	0.02529907	64
86	snapshot:signal:level_below2_present	smc_liquidity	M5	0.01084904	64	0.01929455	64
87	snapshot:signal:level_below_touch_count	smc_liquidity	M5	0.02064306	64	0.02721039	64
88	snapshot:signal:level_below_recurrence_dist_atr	smc_liquidity	M5	0.0396501	64	0.01732018	64
89	snapshot:signal:level_below_age_bars	smc_liquidity	M5	0.02990142	64	0.02290791	64
90	snapshot:signal:level_below_bars_since_touch	smc_liquidity	M5	0.01417382	64	0.004487025	64
91	snapshot:signal:level_below_mean_reaction_atr	smc_liquidity	M5	0.02535459	64	0.01991816	64
92	snapshot:signal:level_below_max_reaction_atr	smc_liquidity	M5	0.02908458	64	0.02141565	64
93	snapshot:signal:level_below_last_reaction_atr	smc_liquidity	M5	0.03515795	64	0.03213041	64
94	snapshot:signal:level_break_up_event	smc_liquidity	M5	0.04577681	64	0.08141475	64
95	snapshot:signal:level_break_down_event	smc_liquidity	M5	0.06176504	64	0.05804513	64
96	snapshot:signal:level_broken_touch_count	smc_liquidity	M5	0.03116447	64	0.0186663	64
97	snapshot:signal:level_bars_since_break_signed	smc_liquidity	M5	0.03284229	64	0.03338822	64
98	snapshot:signal:level_retest_hold_signed	smc_liquidity	M5	0.06529877	64	0.04926819	64
99	snapshot:signal:level_retest_fail_signed	smc_liquidity	M5	0.05558984	64	0.04424358	64
100	snapshot:signal:level_above_pending_retest_dist_atr	smc_liquidity	M5	0.03174629	64	0.04567637	64
101	snapshot:signal:level_above_pending_retest_age_bars	smc_liquidity	M5	0.03515568	64	0.03301277	64
102	snapshot:signal:level_below_pending_retest_dist_atr	smc_liquidity	M5	0.03586288	64	0.06365752	64
103	snapshot:signal:level_below_pending_retest_age_bars	smc_liquidity	M5	0.05038315	64	0.03332376	64
104	snapshot:signal:level_round_number_dist_50_atr	smc_liquidity	M5	0.009904584	64	0.004369818	64
105	snapshot:signal:level_round_number_dist_100_atr	smc_liquidity	M5	0.01463387	64	0.006079979	64
106	snapshot:signal:chart.geomline_above_active_count	chart_geometry	M5	0.03419427	64	0.02286464	64
107	snapshot:signal:chart.geomline_above_dist_atr	chart_geometry	M5	0.02688687	64	0.01479089	64
108	snapshot:signal:chart.geomline_above_slope_atr_per_bar	chart_geometry	M5	0.025821	64	0.02288911	64
109	snapshot:signal:chart.geomline_above_touch_count	chart_geometry	M5	0.02336431	64	0.02166071	64
110	snapshot:signal:chart.geomline_above_age_bars	chart_geometry	M5	0.02290608	64	0.03101318	64
111	snapshot:signal:chart.geomline_above_last_touch_age_bars	chart_geometry	M5	0.01839942	64	0.01405782	64
112	snapshot:signal:chart.geomline_above_max_dev_atr	chart_geometry	M5	0.04996305	64	0.04280079	64
113	snapshot:signal:chart.geomline_above_anchor_span_bars	chart_geometry	M5	0.03534827	64	0.03635596	64
114	snapshot:signal:chart.geomline_below_active_count	chart_geometry	M5	0.1247415	64	0.06838371	64
115	snapshot:signal:chart.geomline_below_dist_atr	chart_geometry	M5	0.01342563	64	0.007472092	64
116	snapshot:signal:chart.geomline_below_slope_atr_per_bar	chart_geometry	M5	0.04286751	64	0.02837043	64
117	snapshot:signal:chart.geomline_below_touch_count	chart_geometry	M5	0.04075657	64	0.02278769	64
118	snapshot:signal:chart.geomline_below_age_bars	chart_geometry	M5	0.02415369	64	0.01572381	64
119	snapshot:signal:chart.geomline_below_last_touch_age_bars	chart_geometry	M5	0.05560205	64	0.01993225	64
120	snapshot:signal:chart.geomline_below_max_dev_atr	chart_geometry	M5	0.0146774	64	0.01341861	64
121	snapshot:signal:chart.geomline_below_anchor_span_bars	chart_geometry	M5	0.0213167	64	0.01961993	64
122	snapshot:signal:chart.geomline_touch_above	chart_geometry	M5	0.04275219	64	0.04944297	64
123	snapshot:signal:chart.geomline_touch_below	chart_geometry	M5	0.05476768	64	0.05279892	64
124	snapshot:signal:chart.geomline_break_up	chart_geometry	M5	0.01648214	64	0.03619935	64
125	snapshot:signal:chart.geomline_break_down	chart_geometry	M5	0.06617411	64	0.03927838	64
126	snapshot:signal:chart.geomline_break_line_touch_count	chart_geometry	M5	0.04891701	64	0.05163621	64
127	snapshot:signal:chart.geomline_break_line_age_bars	chart_geometry	M5	0.03692275	64	0.03723959	64
128	snapshot:signal:chart.geomline_retest_hold_up	chart_geometry	M5	0.02407413	64	0.02451428	64
129	snapshot:signal:chart.geomline_retest_fail_up	chart_geometry	M5	0.05418036	64	0.06475464	64
130	snapshot:signal:chart.geomline_retest_hold_down	chart_geometry	M5	0.03008336	64	0.009023252	64
131	snapshot:signal:chart.geomline_retest_fail_down	chart_geometry	M5	0.002788523	64	0.002704542	64
132	snapshot:signal:chart.geomline_bars_since_break_signed	chart_geometry	M5	0.02181876	64	0.03251987	64
133	snapshot:signal:chart.geomchan_active	chart_geometry	M5	0.05324757	64	0.04601536	64
134	snapshot:signal:chart.geomchan_width_atr	chart_geometry	M5	0.02546971	64	0.02558282	64
135	snapshot:signal:chart.geomchan_pos_0_1	chart_geometry	M5	0.02258378	64	0.02934602	64
136	snapshot:signal:chart.geomchan_slope_atr_per_bar	chart_geometry	M5	0.03067694	64	0.02945275	64
137	snapshot:signal:chart.geomchan_converging	chart_geometry	M5	0.02122066	64	0.0163956	64
138	snapshot:signal:chart.geomchan_apex_proximity	chart_geometry	M5	0.01785386	64	0.01782299	64
139	snapshot:signal:swing_high_break_event	structure_swing	M5	0.005971519	64	0.02523584	64
140	snapshot:signal:swing_low_break_event	structure_swing	M5	0.01646351	64	0.01417016	64
141	snapshot:signal:swing_high_break_displacement_atr	structure_swing	M5	0.01340291	64	0.08190779	64
142	snapshot:signal:swing_low_break_displacement_atr	structure_swing	M5	0.06343015	64	0.04874775	64
143	snapshot:signal:bars_since_swing_high_break	structure_swing	M5	0.03809275	64	0.04031902	64
144	snapshot:signal:bars_since_swing_low_break	structure_swing	M5	0.01769483	64	0.02023685	64
145	snapshot:signal:swing_high_sequence_delta_atr	structure_swing	M5	0.04396424	64	0.03205828	64
146	snapshot:signal:swing_low_sequence_delta_atr	structure_swing	M5	0.04631456	64	0.04978103	64
147	snapshot:signal:consecutive_higher_lows_count	structure_swing	M5	0.02389017	64	0.022753	64
148	snapshot:signal:consecutive_lower_highs_count	structure_swing	M5	0.01403101	64	0.01221983	64
149	snapshot:signal:consecutive_higher_highs_count	structure_swing	M5	0.03500692	64	0.03659907	64
150	snapshot:signal:consecutive_lower_lows_count	structure_swing	M5	0.02593243	64	0.02390309	64
151	snapshot:signal:swing_high_level_intact	structure_swing	M5	0.01786619	64	0.02195132	64
152	snapshot:signal:swing_low_level_intact	structure_swing	M5	0.03510044	64	0.02439996	64
153	snapshot:signal:rsi_extreme_event_age_bars	momentum_flow	M5	0.1166452	64	0.06576264	64
154	snapshot:signal:rsi_extreme_last_event_side	momentum_flow	M5	0.03255725	64	0.02815775	64
155	snapshot:signal:bear_divergence_event	momentum_flow	M5	0.01271655	64	0.01409748	64
156	snapshot:signal:bull_divergence_event	momentum_flow	M5	0.003863736	64	0.04101529	64
157	snapshot:signal:bear_divergence_strength	momentum_flow	M5	0.007676936	64	0.02053396	64
158	snapshot:signal:bull_divergence_strength	momentum_flow	M5	0.0008870347	64	0.02203758	64
159	snapshot:signal:divergence_event_age_bars	momentum_flow	M5	0.04819273	64	0.0429528	64
160	snapshot:signal:divergence_last_event_side	momentum_flow	M5	0.05188493	64	0.04932134	64
161	snapshot:signal:hidden_bear_divergence_event	momentum_flow	M5	0.001990385	64	0.001791184	64
162	snapshot:signal:hidden_bull_divergence_event	momentum_flow	M5	0.01707537	64	0.002384063	64
163	snapshot:signal:hidden_bear_divergence_strength	momentum_flow	M5	0.00102221	64	0.001148515	64
164	snapshot:signal:hidden_bull_divergence_strength	momentum_flow	M5	0.02266481	64	0.001321178	64
165	snapshot:signal:macd_line_atr	momentum_flow	M5	0.03574689	64	0.03421694	64
166	snapshot:signal:macd_hist_atr	momentum_flow	M5	0.04127785	64	0.0251257	64
167	snapshot:signal:stoch_k_14	momentum_flow	M5	0.02110285	64	0.0193058	64
168	snapshot:signal:rsi14_centered	momentum_flow	M5	0.04652431	64	0.02801656	64
169	snapshot:signal:mom_5_atr	momentum_flow	M5	0.01995993	64	0.01337371	64
170	snapshot:signal:mom_20_atr	momentum_flow	M5	0.03077915	64	0.02425513	64
171	snapshot:signal:smc_bos_displacement_atr	structure_swing	M5	0.02402367	64	0.04767801	64
172	snapshot:signal:smc_sweep_up_depth_atr	smc_liquidity	M5	0.01432311	64	0.03726425	64
173	snapshot:signal:smc_sweep_down_depth_atr	smc_liquidity	M5	0.007604645	64	0.0778855	64
174	snapshot:signal:smc_sweep_up_event	smc_liquidity	M5	0.03894361	64	0.04248518	64
175	snapshot:signal:smc_sweep_down_event	smc_liquidity	M5	0.006249175	64	0.0369788	64
176	snapshot:signal:smc_choch_up	structure_swing	M5	0.005237039	64	0.08340253	64
177	snapshot:signal:smc_choch_down	structure_swing	M5	0.004691082	64	0.04976949	64
178	snapshot:signal:smc_sweep_last_event_side	smc_liquidity	M5	0.01896688	64	0.01734924	64
179	snapshot:signal:smc_sweep_up_avwap_age_bars	smc_liquidity	M5	0.06262555	64	0.04998236	64
180	snapshot:signal:smc_sweep_up_avwap_dist_atr	smc_liquidity	M5	0.02397533	64	0.02054327	64
181	snapshot:signal:smc_sweep_up_avwap_dispersion_atr	smc_liquidity	M5	0.02539408	64	0.0272417	64
182	snapshot:signal:smc_sweep_up_avwap_anchor_close_dist_atr	smc_liquidity	M5	0.01124975	64	0.01222042	64
183	snapshot:signal:smc_sweep_up_avwap_level_dist_atr	smc_liquidity	M5	0.01458639	64	0.01164274	64
184	snapshot:signal:smc_sweep_up_avwap_mean_activity_ratio	smc_liquidity	M5	0.0199867	64	0.0145306	64
185	snapshot:signal:smc_sweep_down_avwap_age_bars	smc_liquidity	M5	0.01478468	64	0.0192436	64
186	snapshot:signal:smc_sweep_down_avwap_dist_atr	smc_liquidity	M5	0.02288906	64	0.03192476	64
187	snapshot:signal:smc_sweep_down_avwap_dispersion_atr	smc_liquidity	M5	0.02042003	64	0.01905506	64
188	snapshot:signal:smc_sweep_down_avwap_anchor_close_dist_atr	smc_liquidity	M5	0.02506192	64	0.05085701	64
189	snapshot:signal:smc_sweep_down_avwap_level_dist_atr	smc_liquidity	M5	0.01711587	64	0.01922006	64
190	snapshot:signal:smc_sweep_down_avwap_mean_activity_ratio	smc_liquidity	M5	0.0260607	64	0.012681	64
191	snapshot:signal:volatility.bars_in_squeeze	vol_compression	M5	0.03493157	64	0.03839322	64
192	snapshot:signal:volatility.squeeze_release_age_bars	vol_compression	M5	0.03934192	64	0.1464497	64
193	snapshot:signal:volatility.bandwidth_rel	vol_compression	M5	0.2118072	64	0.3965217	64
194	snapshot:signal:ctx_cont.atr_bps	vol_compression	M5	0.1967708	64	0.4414167	64
195	snapshot:signal:ctx_cont.spread_bps	session_regime	M5	0.344089	64	0.04768378	64
196	snapshot:signal:ctx_cont.D1_dist_from_ema200_atr	trend_ema	D1	0.03373298	64	0.021273	64
197	snapshot:signal:ctx_cont.close_return_3_bps	momentum_flow	M5	0.02719994	64	0.07397052	64
198	snapshot:signal:ctx_cont.close_return_5_bps	momentum_flow	M5	0.02478938	64	0.04263806	64
199	snapshot:signal:ctx_cont.close_return_acceleration_1_bps	momentum_flow	M5	0.0234031	64	0.0449206	64
200	snapshot:signal:ctx_cont.close_distance_below_high_range_fraction	price_action_candle	M5	0.03962311	64	0.03905966	64
201	snapshot:signal:ctx_cont.close_range_observed	price_action_candle	M5	0.000617633	64	0.0007543689	64
202	snapshot:signal:ctx_cont.close_distance_from_ema5_bps	trend_ema	M5	0.07915803	64	0.1076664	64
203	snapshot:signal:ctx_cont.spread_bps_delta_1	session_regime	M5	0.3062523	64	0.07775308	64
204	snapshot:signal:ctx_cont.spread_extremes_sum_bps	session_regime	M5	0.1938585	64	0.05200133	64
205	snapshot:signal:ctx_cont.quote_range_asymmetry_bps	session_regime	M5	0.02416364	64	0.02303532	64
206	snapshot:signal:ctx_cont.dist_last_swing_high_atr	structure_swing	M5	0.02989431	64	0.02541993	64
207	snapshot:signal:ctx_cont.dist_last_swing_low_atr	structure_swing	M5	0.03166428	64	0.0243993	64
208	snapshot:signal:ctx_cont.bars_since_swing_high	structure_swing	M5	0.04096437	64	0.03224472	64
209	snapshot:signal:ctx_cont.bars_since_swing_low	structure_swing	M5	0.03953903	64	0.03623656	64
210	snapshot:signal:ctx_cont.retracement_from_last_impulse	structure_swing	M5	0.008811711	64	0.007823957	64
211	snapshot:signal:ctx_cont.swing_impulse_present	structure_swing	M5	0.006921749	64	0.05750593	64
212	snapshot:signal:ctx_cont.minutes_since_session_open	session_regime	M5	0.0629972	64	0.05698434	64
213	snapshot:signal:ctx_cont.session_change_flag	session_regime	M5	0.02275586	64	0.1067141	64
214	snapshot:signal:ctx_cont._v1h1_atr_bps	vol_compression	H1	0.2438635	64	0.5872942	64
215	snapshot:signal:ctx_cont._v1h1_rsi14_z	momentum_flow	H1	0.05955553	64	0.0593872	64
216	snapshot:signal:ctx_cont._v1h1_slope3	trend_ema	H1	0.07686213	64	0.07575547	64
217	snapshot:signal:ctx_cont._v1h1_slope5	trend_ema	H1	0.01457601	64	0.02014075	64
218	snapshot:signal:ctx_cont._v1h4_atr_bps	vol_compression	H4	0.2661018	64	0.7031331	64
219	snapshot:signal:ctx_cont._v1h4_rsi14_z	momentum_flow	H4	0.02776334	64	0.03080358	64
220	snapshot:signal:ctx_cont._v1h4_slope3	trend_ema	H4	0.02548021	64	0.0299407	64
221	snapshot:signal:ctx_cont._v1h4_slope5	trend_ema	H4	0.03880143	64	0.03086067	64
222	snapshot:signal:ctx_cont.d1_atr14_bps_canon_v2	vol_compression	D1	0.2072341	64	0.5806421	64
223	snapshot:signal:ctx_cont.d1_rsi14_canon_v2	momentum_flow	D1	0.04910851	64	0.04365935	64
224	snapshot:signal:ctx_cont.d1_range_z_20_canon_v2	vol_compression	D1	0.06177416	64	0.05281582	64
225	snapshot:signal:ctx_cont.d1_close_pct_in_20day_range_canon_v2	chart_geometry	D1	0.0266328	64	0.02325743	64
226	snapshot:signal:ctx_cont.d1_change_5_bps_canon_v2	momentum_flow	D1	0.02282645	64	0.0386728	64
227	snapshot:signal:ctx_cont.m15_rsi14_canon_v2	momentum_flow	M15	0.02557334	64	0.02924756	64
228	snapshot:signal:ctx_cont.m15_range_z_20_canon_v2	vol_compression	M15	0.1753429	64	0.1346025	64
229	snapshot:signal:ctx_cont.m5_rsi14_canon_v2	momentum_flow	M5	0.02951332	64	0.03235927	64
230	snapshot:signal:ctx_cont.h1_rsi14_canon_v2	momentum_flow	H1	0.02141576	64	0.02866929	64
231	snapshot:signal:ctx_cont.h4_rsi14_canon_v2	momentum_flow	H4	0.02140597	64	0.02784229	64
232	snapshot:signal:ctx_cont.h4_mid_ema50_dist_atr_canon_v2	trend_ema	H4	0.02560951	64	0.02363115	64
233	snapshot:signal:ctx_cont.hour_sin	session_regime	M5	0.370332	64	0.4044035	64
234	snapshot:signal:ctx_cont.hour_cos	session_regime	M5	0.2791476	64	0.213674	64
235	snapshot:signal:ctx_cont.dow_sin	session_regime	M5	0.1759024	64	0.1634716	64
236	snapshot:signal:ctx_cont.dist_to_R1_atr	smc_liquidity	M5	0.04431786	64	0.06379625	64
237	snapshot:signal:ctx_cont.dist_to_R2_atr	smc_liquidity	M5	0.0496233	64	0.0557426	64
238	snapshot:signal:ctx_cont.dist_to_S1_atr	smc_liquidity	M5	0.0363815	64	0.0611622	64
239	snapshot:signal:ctx_cont.dist_to_S2_atr	smc_liquidity	M5	0.046449	64	0.05507469	64
240	snapshot:signal:ctx_cont.dist_to_m5_hi_atr	smc_liquidity	M5	0.1028064	64	0.03578537	64
241	snapshot:signal:ctx_cont.dist_to_m5_lo_atr	smc_liquidity	M5	0.05266469	64	0.03259801	64
242	snapshot:signal:ctx_cont.dist_to_m15_hi_atr	smc_liquidity	M5	0.01620145	64	0.01376508	64
243	snapshot:signal:ctx_cont.dist_to_m15_lo_atr	smc_liquidity	M5	0.03098347	64	0.03325533	64
244	snapshot:signal:ctx_cont.dist_to_h1_hi_atr	smc_liquidity	M5	0.01982706	64	0.02028827	64
245	snapshot:signal:ctx_cont.dist_to_h1_lo_atr	smc_liquidity	M5	0.02117021	64	0.02649375	64
246	snapshot:signal:ctx_cont.dist_to_h4_hi_atr	smc_liquidity	M5	0.03760146	64	0.03088666	64
247	snapshot:signal:ctx_cont.dist_to_h4_lo_atr	smc_liquidity	M5	0.0490087	64	0.0609861	64
248	snapshot:signal:ctx_cont.dist_to_d1_hi_atr	smc_liquidity	M5	0.04623438	64	0.07053701	64
249	snapshot:signal:ctx_cont.dist_to_d1_lo_atr	smc_liquidity	M5	0.03687786	64	0.01901141	64
250	snapshot:signal:ctx_cont.m15_trend_state_age_bars_v2	trend_ema	M15	0.01704574	64	0.02215648	64
251	snapshot:signal:ctx_cont.h1_trend_state_age_bars_v2	trend_ema	H1	0.08874596	64	0.0793012	64
252	snapshot:signal:ctx_cont.h4_trend_state_age_bars_v2	trend_ema	H4	0.1070275	64	0.0514401	64
253	snapshot:signal:ctx_cont.d1_trend_state_age_bars_v2	trend_ema	D1	0.05080566	64	0.0862339	64
254	snapshot:signal:ctx_cont.m5_trend_state_age_bars_v2	trend_ema	M5	0.02756614	64	0.02237323	64
255	snapshot:signal:ctx_cont.m15_ema_stack_aligned_v2	trend_ema	M15	0.02058015	64	0.02877735	64
256	snapshot:signal:ctx_cont.h1_ema_stack_aligned_v2	trend_ema	H1	0.02878154	64	0.02492	64
257	snapshot:signal:ctx_cont.h4_ema_stack_aligned_v2	trend_ema	H4	0.02854964	64	0.02817231	64
258	snapshot:signal:ctx_cont.d1_ema_stack_aligned_v2	trend_ema	D1	0.03179372	64	0.02426591	64
259	snapshot:signal:ctx_cont.m5_ema_stack_aligned_v2	trend_ema	M5	0.04894406	64	0.04880282	64
260	snapshot:signal:ctx_cont.d1_dist_change_1bar_atr_v4	momentum_flow	D1	0.06460354	64	0.06831621	64
261	snapshot:signal:ctx_cont.XAU_USD_logret_1D	session_regime	D1	0.02722246	64	0.03628993	64
262	snapshot:signal:ctx_cont.XAU_USD_logret_5D	session_regime	D1	0.03780613	64	0.07039462	64
263	snapshot:signal:ctx_cont.XAU_USD_logret_20D	session_regime	D1	0.03857197	64	0.06029722	64
264	snapshot:signal:ctx_cont.XAU_USD_rv_20D	session_regime	D1	0.1278431	64	0.2711492	64
265	snapshot:ctx_cat:session_id=0	session_regime	M5	0.2460768	64	0.2231205	64
266	snapshot:ctx_cat:session_id=1	session_regime	M5	0.1840153	64	0.2402139	64
267	snapshot:ctx_cat:session_id=2	session_regime	M5	0.2856621	64	0.1869089	64
268	snapshot:ctx_cat:session_id=3	session_regime	M5	0.5127861	64	0.6604673	64
269	snapshot:M5:close_open_atr	price_action_candle	M5	0.02067152	64	0.01718077	64
270	snapshot:M5:ema20_dist_atr	trend_ema	M5	0.04995414	64	0.03974084	64
271	snapshot:M5:ema100_dist_atr	trend_ema	M5	0.01889009	64	0.02308559	64
272	snapshot:M5:ema100_slope_atr	trend_ema	M5	0.03414027	64	0.0382061	64
273	snapshot:M5:vwap_rolling5_dist_atr	session_regime	M5	0.01876447	64	0.01402785	64
274	snapshot:M5:vwap20_dist_atr	session_regime	M5	0.04414646	64	0.03028747	64
275	snapshot:M5:vwap96_dist_atr	session_regime	M5	0.01130148	64	0.01657326	64
276	snapshot:M5:vwap_rolling5_slope_atr	session_regime	M5	0.02769697	64	0.01650372	64
277	snapshot:M5:bb_position	momentum_flow	M5	0.02367075	64	0.02314243	64
278	snapshot:M5:bb_width_atr	vol_compression	M5	0.04898778	64	0.03476143	64
279	snapshot:M5:adx14	trend_ema	M5	0.08274876	64	0.09947365	64
280	snapshot:M5:di_spread_signed	trend_ema	M5	0.0256069	64	0.03299585	64
281	snapshot:M5:mtf_smc_structure_bias	smc_liquidity	M5	0.0195183	64	0.02004633	64
282	snapshot:M5:mtf_geometry_support_dist_atr	chart_geometry	M5	0.05301745	64	0.03362024	64
283	snapshot:M5:mtf_geometry_resistance_dist_atr	chart_geometry	M5	0.02387831	64	0.02198847	64
284	snapshot:M5:mtf_geometry_support_age_bars	chart_geometry	M5	0.05021788	64	0.04829909	64
285	snapshot:M5:mtf_geometry_resistance_age_bars	chart_geometry	M5	0.05606329	64	0.05532149	64
286	snapshot:M5:mtf_geometry_support_rail_slope_atr_per_bar	chart_geometry	M5	0.02387031	64	0.02279816	64
287	snapshot:M5:mtf_geometry_resistance_rail_slope_atr_per_bar	chart_geometry	M5	0.02744923	64	0.03033111	64
288	snapshot:M5:mtf_geometry_range_mid_dist_atr	chart_geometry	M5	0.0334698	64	0.03128171	64
289	snapshot:M5:ema20_50_bull_state	trend_ema	M5	0.0303175	64	0.03423166	64
290	snapshot:M5:ema20_50_cross_up	trend_ema	M5	0.002214659	64	0.03999109	64
291	snapshot:M5:ema20_50_cross_down	trend_ema	M5	0.002343481	64	0.03290089	64
292	snapshot:M5:ema20_50_state_age_bars	trend_ema	M5	0.03483119	64	0.03843429	64
293	snapshot:M5:price_x_ema20_cross_up	trend_ema	M5	0.01217426	64	0.02188269	64
294	snapshot:M5:price_x_ema20_cross_down	trend_ema	M5	0.03042144	64	0.0667629	64
295	snapshot:M5:price_vs_ema20_state_age_bars	trend_ema	M5	0.01287744	64	0.02071347	64
296	snapshot:M5:geomline_above_active_count	chart_geometry	M5	0.03439436	64	0.05318394	64
297	snapshot:M5:geomline_above_dist_atr	chart_geometry	M5	0.06356397	64	0.02565	64
298	snapshot:M5:geomline_above_slope_atr_per_bar	chart_geometry	M5	0.01189218	64	0.02741805	64
299	snapshot:M5:geomline_above_touch_count	chart_geometry	M5	0.02756146	64	0.02816752	64
300	snapshot:M5:geomline_above_age_bars	chart_geometry	M5	0.01662547	64	0.01187589	64
301	snapshot:M5:geomline_above_last_touch_age_bars	chart_geometry	M5	0.02623778	64	0.01623662	64
302	snapshot:M5:geomline_above_max_dev_atr	chart_geometry	M5	0.02096116	64	0.02516484	64
303	snapshot:M5:geomline_above_anchor_span_bars	chart_geometry	M5	0.0349871	64	0.03701835	64
304	snapshot:M5:geomline_below_active_count	chart_geometry	M5	0.03238998	64	0.01991366	64
305	snapshot:M5:geomline_below_dist_atr	chart_geometry	M5	0.0203756	64	0.02743536	64
306	snapshot:M5:geomline_below_slope_atr_per_bar	chart_geometry	M5	0.09255136	64	0.1139715	64
307	snapshot:M5:geomline_below_touch_count	chart_geometry	M5	0.06475737	64	0.0402946	64
308	snapshot:M5:geomline_below_age_bars	chart_geometry	M5	0.04319453	64	0.02778852	64
309	snapshot:M5:geomline_below_last_touch_age_bars	chart_geometry	M5	0.02961218	64	0.03496541	64
310	snapshot:M5:geomline_below_max_dev_atr	chart_geometry	M5	0.02593211	64	0.02523256	64
311	snapshot:M5:geomline_below_anchor_span_bars	chart_geometry	M5	0.09060969	64	0.07402998	64
312	snapshot:M5:geomline_touch_above	chart_geometry	M5	0.004963373	64	0.03989351	64
313	snapshot:M5:geomline_touch_below	chart_geometry	M5	0.03145387	64	0.01090264	64
314	snapshot:M5:geomline_break_up	chart_geometry	M5	0.02765795	64	0.002268784	64
315	snapshot:M5:geomline_break_down	chart_geometry	M5	0.001415026	64	0.001358193	64
316	snapshot:M5:geomline_break_line_touch_count	chart_geometry	M5	0.00465982	64	0.002479083	64
317	snapshot:M5:geomline_break_line_age_bars	chart_geometry	M5	0.02228387	64	0.002403891	64
318	snapshot:M5:geomline_retest_hold_up	chart_geometry	M5	0.001530622	64	0.001302285	64
319	snapshot:M5:geomline_retest_fail_up	chart_geometry	M5	0.000250327	64	0.0002228613	64
320	snapshot:M5:geomline_retest_hold_down	chart_geometry	M5	0.001095592	64	0.00107706	64
321	snapshot:M5:geomline_retest_fail_down	chart_geometry	M5	0.0003718375	64	0.0004171625	64
322	snapshot:M5:geomline_bars_since_break_signed	chart_geometry	M5	0.02575774	64	0.02537076	64
323	snapshot:M5:geomchan_active	chart_geometry	M5	0.03836002	64	0.02514621	64
324	snapshot:M5:geomchan_width_atr	chart_geometry	M5	0.02809333	64	0.03354351	64
325	snapshot:M5:geomchan_pos_0_1	chart_geometry	M5	0.01867353	64	0.03347456	64
326	snapshot:M5:geomchan_slope_atr_per_bar	chart_geometry	M5	0.05622342	64	0.05135149	64
327	snapshot:M5:geomchan_converging	chart_geometry	M5	0.00155875	64	0.001506332	64
328	snapshot:M5:geomchan_apex_proximity	chart_geometry	M5	0.0004581766	64	0.0004324202	64
329	snapshot:M5:rsi14_z48	momentum_flow	M5	0.02481637	64	0.0175191	64
330	snapshot:M5:macd_line_atr_change_3	trend_ema	M5	0.021591	64	0.01845373	64
331	snapshot:M5:macd_line_atr_change_5	trend_ema	M5	0.031858	64	0.02193092	64
332	snapshot:M5:mid_ema50_dist_atr	trend_ema	M5	0.01656073	64	0.01729207	64
333	snapshot:M5:range_z20	vol_compression	M5	0.2742904	64	0.2178343	64
334	snapshot:M5:ema5_20_spread_atr	trend_ema	M5	0.02203522	64	0.01909754	64
335	snapshot:M5:close_position_range20	chart_geometry	M5	0.01802447	64	0.02116448	64
336	snapshot:M5:mid_ema200_dist_atr	trend_ema	M5	0.01003159	64	0.01380462	64
337	snapshot:M5:mid_ema200_distance_change_1_atr	momentum_flow	M5	0.02246838	64	0.02271813	64
338	snapshot:M15:atr_bps_14	vol_compression	M15	0.1867199	64	0.4296348	64
339	snapshot:M15:rsi14_centered	momentum_flow	M15	0.02414684	64	0.02941851	64
340	snapshot:M15:mom_5_atr	momentum_flow	M15	0.01688951	64	0.0193534	64
341	snapshot:M15:mom_20_atr	momentum_flow	M15	0.02872091	64	0.03470544	64
342	snapshot:M15:close_open_atr	price_action_candle	M15	0.03233298	64	0.02452299	64
343	snapshot:M15:ema20_dist_atr	trend_ema	M15	0.04825614	64	0.03879784	64
344	snapshot:M15:ema50_dist_atr	trend_ema	M15	0.02794745	64	0.02670859	64
345	snapshot:M15:ema100_dist_atr	trend_ema	M15	0.01952457	64	0.02621891	64
346	snapshot:M15:ema200_dist_atr	trend_ema	M15	0.01807251	64	0.02100759	64
347	snapshot:M15:ema20_slope_atr	trend_ema	M15	0.02372007	64	0.02962304	64
348	snapshot:M15:ema50_slope_atr	trend_ema	M15	0.01825448	64	0.02239399	64
349	snapshot:M15:ema100_slope_atr	trend_ema	M15	0.01695618	64	0.02168946	64
350	snapshot:M15:ema200_slope_atr	trend_ema	M15	0.01432684	64	0.01581361	64
351	snapshot:M15:ema50_200_spread_delta_5_atr	trend_ema	M15	0.01898542	64	0.0205948	64
352	snapshot:M15:ema_stack_aligned_v2	trend_ema	M15	0.0143366	64	0.01613982	64
353	snapshot:M15:vwap_rolling5_dist_atr	session_regime	M15	0.02501299	64	0.01652029	64
354	snapshot:M15:vwap20_dist_atr	session_regime	M15	0.02679984	64	0.03468068	64
355	snapshot:M15:vwap96_dist_atr	session_regime	M15	0.02125536	64	0.02185972	64
356	snapshot:M15:vwap_rolling5_slope_atr	session_regime	M15	0.02574681	64	0.01502228	64
357	snapshot:M15:bb_position	momentum_flow	M15	0.03463939	64	0.03736822	64
358	snapshot:M15:bb_width_atr	vol_compression	M15	0.03049142	64	0.03192491	64
359	snapshot:M15:adx14	trend_ema	M15	0.05914053	64	0.05602078	64
360	snapshot:M15:di_spread_signed	trend_ema	M15	0.02784309	64	0.03490327	64
361	snapshot:M15:trend_state_age_bars	trend_ema	M15	0.01466512	64	0.02344905	64
362	snapshot:M15:vol_z_20	momentum_flow	M15	0.152792	64	0.1223287	64
363	snapshot:M15:vol_ratio_5_20	momentum_flow	M15	0.117103	64	0.08647124	64
364	snapshot:M15:vol_pct_96	momentum_flow	M15	0.0836396	64	0.07811144	64
365	snapshot:M15:volatility.bars_in_squeeze	vol_compression	M15	0.04210572	64	0.04090662	64
366	snapshot:M15:volatility.squeeze_release_age_bars	vol_compression	M15	0.04107897	64	0.07148598	64
367	snapshot:M15:volatility.bandwidth_rel	vol_compression	M15	0.1184533	64	0.1704438	64
368	snapshot:M15:mtf_candle_raw_body_signed_range	price_action_candle	M15	0.06330226	64	0.06515523	64
369	snapshot:M15:mtf_candle_raw_upper_wick_share	price_action_candle	M15	0.04801296	64	0.04052103	64
370	snapshot:M15:mtf_candle_raw_lower_wick_share	price_action_candle	M15	0.04846874	64	0.06642158	64
371	snapshot:M15:mtf_candle_raw_open_position_previous_range	price_action_candle	M15	0.01385979	64	0.01075218	64
372	snapshot:M15:mtf_candle_raw_close_change_local_geometry	price_action_candle	M15	0.02631344	64	0.02569055	64
373	snapshot:M15:mtf_candle_raw_high_change_local_geometry	price_action_candle	M15	0.05362998	64	0.05142807	64
374	snapshot:M15:mtf_candle_raw_low_change_local_geometry	price_action_candle	M15	0.04462219	64	0.04990326	64
375	snapshot:M15:mtf_candle_raw_body_change_local_geometry	price_action_candle	M15	0.03829248	64	0.02842685	64
376	snapshot:M15:mtf_candle_raw_open_above_previous_high_local_geometry	price_action_candle	M15	0.005233448	64	0.004925282	64
377	snapshot:M15:mtf_candle_raw_open_below_previous_low_local_geometry	price_action_candle	M15	0.0016453	64	0.001715102	64
378	snapshot:M15:mtf_candle_raw_body_overlap_previous_local_geometry	price_action_candle	M15	0.036324	64	0.0361631	64
379	snapshot:M15:mtf_candle_raw_body_contains_previous_flag	price_action_candle	M15	0.03503086	64	0.0292213	64
380	snapshot:M15:mtf_candle_raw_body_contained_by_previous_flag	price_action_candle	M15	0.03851768	64	0.02362223	64
381	snapshot:M15:mtf_candle_raw_range_contains_previous_flag	price_action_candle	M15	0.02366167	64	0.02582575	64
382	snapshot:M15:mtf_candle_raw_range_contained_by_previous_flag	price_action_candle	M15	0.05248314	64	0.03097587	64
383	snapshot:M15:mtf_candle_raw_bull_body_covers_previous_bear_body_event	price_action_candle	M15	0.02700566	64	0.03426398	64
384	snapshot:M15:mtf_candle_raw_bear_body_covers_previous_bull_body_event	price_action_candle	M15	0.03867019	64	0.02811628	64
385	snapshot:M15:mtf_candle_raw_high_rejection_previous_high_event	price_action_candle	M15	0.05011866	64	0.05728059	64
386	snapshot:M15:mtf_candle_raw_low_rejection_previous_low_event	price_action_candle	M15	0.01976302	64	0.02194394	64
387	snapshot:M15:mtf_candle_raw_observed_body_direction_duration_bars	price_action_candle	M15	0.02629033	64	0.02425261	64
388	snapshot:M15:mtf_candle_raw_observed_range_relation_duration_bars	price_action_candle	M15	0.01754576	64	0.03151078	64
389	snapshot:M15:swing_dist_last_swing_high_atr	structure_swing	M15	0.01989902	64	0.02103456	64
390	snapshot:M15:swing_dist_last_swing_low_atr	structure_swing	M15	0.01943731	64	0.02879887	64
391	snapshot:M15:swing_bars_since_swing_high	structure_swing	M15	0.03072524	64	0.03231342	64
392	snapshot:M15:swing_bars_since_swing_low	structure_swing	M15	0.05747035	64	0.05403443	64
393	snapshot:M15:swing_retracement_from_last_impulse	structure_swing	M15	0.004082162	64	0.05611143	64
394	snapshot:M15:swing_impulse_present	structure_swing	M15	0.01959403	64	0.01509432	64
395	snapshot:M15:swing_high_break_event	structure_swing	M15	0.01162589	64	0.009323654	64
396	snapshot:M15:swing_low_break_event	structure_swing	M15	0.02931749	64	0.02726087	64
397	snapshot:M15:swing_high_break_displacement_atr	structure_swing	M15	0.02717708	64	0.06374146	64
398	snapshot:M15:swing_low_break_displacement_atr	structure_swing	M15	0.01738052	64	0.02088237	64
399	snapshot:M15:bars_since_swing_high_break	structure_swing	M15	0.04149852	64	0.07233707	64
400	snapshot:M15:bars_since_swing_low_break	structure_swing	M15	0.04611047	64	0.03261922	64
401	snapshot:M15:swing_high_sequence_delta_atr	structure_swing	M15	0.02518676	64	0.02483851	64
402	snapshot:M15:swing_low_sequence_delta_atr	structure_swing	M15	0.03410586	64	0.03387568	64
403	snapshot:M15:consecutive_higher_lows_count	structure_swing	M15	0.04112574	64	0.06442352	64
404	snapshot:M15:consecutive_lower_highs_count	structure_swing	M15	0.03569774	64	0.04350885	64
405	snapshot:M15:consecutive_higher_highs_count	structure_swing	M15	0.05155232	64	0.04418468	64
406	snapshot:M15:consecutive_lower_lows_count	structure_swing	M15	0.03603659	64	0.05282581	64
407	snapshot:M15:swing_high_level_intact	structure_swing	M15	0.01790886	64	0.01722492	64
408	snapshot:M15:swing_low_level_intact	structure_swing	M15	0.01617478	64	0.01749639	64
409	snapshot:M15:mtf_smc_structure_bias	smc_liquidity	M15	0.0264956	64	0.02964397	64
410	snapshot:M15:mtf_smc_bos_up	smc_liquidity	M15	0.01232297	64	0.05193445	64
411	snapshot:M15:mtf_smc_bos_down	smc_liquidity	M15	0.03490551	64	0.03293185	64
412	snapshot:M15:mtf_smc_choch_up	smc_liquidity	M15	0.02085189	64	0.006231342	64
413	snapshot:M15:mtf_smc_choch_down	smc_liquidity	M15	0.06464502	64	0.005856232	64
414	snapshot:M15:mtf_smc_sweep_up_state	smc_liquidity	M15	0.02090233	64	0.04753429	64
415	snapshot:M15:mtf_smc_sweep_down_state	smc_liquidity	M15	0.0232484	64	0.03522974	64
416	snapshot:M15:mtf_smc_sweep_up_depth_atr	smc_liquidity	M15	0.0229878	64	0.03984783	64
417	snapshot:M15:mtf_smc_sweep_down_depth_atr	smc_liquidity	M15	0.02570767	64	0.01793503	64
418	snapshot:M15:mtf_smc_pivot_envelope_position	smc_liquidity	M15	0.02974796	64	0.02176092	64
419	snapshot:M15:mtf_smc_range_width_atr	smc_liquidity	M15	0.04016199	64	0.0724894	64
420	snapshot:M15:mtf_smc_bos_displacement_atr	smc_liquidity	M15	0.01078564	64	0.01263494	64
421	snapshot:M15:mtf_smc_sweep_up_event	smc_liquidity	M15	0.01885697	64	0.03681543	64
422	snapshot:M15:mtf_smc_sweep_down_event	smc_liquidity	M15	0.05072941	64	0.03210984	64
423	snapshot:M15:mtf_smc_sweep_event_age_bars	smc_liquidity	M15	0.01774743	64	0.01773192	64
424	snapshot:M15:mtf_smc_swing_state=0	smc_liquidity	M15	0.02548249	64	0.0191752	64
425	snapshot:M15:mtf_smc_swing_state=1	smc_liquidity	M15	0.04238273	64	0.03406782	64
426	snapshot:M15:mtf_smc_swing_state=2	smc_liquidity	M15	0.05027238	64	0.0450572	64
427	snapshot:M15:mtf_smc_swing_state=3	smc_liquidity	M15	0.04304419	64	0.05061216	64
428	snapshot:M15:mtf_smc_swing_state=4	smc_liquidity	M15	0.003464658	64	0.003270799	64
429	snapshot:M15:mtf_smc_sweep_last_event_side	smc_liquidity	M15	0.0309696	64	0.02767035	64
430	snapshot:M15:mtf_geometry_support_dist_atr	chart_geometry	M15	0.02837054	64	0.02926774	64
431	snapshot:M15:mtf_geometry_resistance_dist_atr	chart_geometry	M15	0.03869223	64	0.04285516	64
432	snapshot:M15:mtf_geometry_support_age_bars	chart_geometry	M15	0.03391617	64	0.04143069	64
433	snapshot:M15:mtf_geometry_resistance_age_bars	chart_geometry	M15	0.03026388	64	0.0286731	64
434	snapshot:M15:mtf_geometry_support_rail_slope_atr_per_bar	chart_geometry	M15	0.03294713	64	0.0427542	64
435	snapshot:M15:mtf_geometry_resistance_rail_slope_atr_per_bar	chart_geometry	M15	0.05165398	64	0.05909231	64
436	snapshot:M15:mtf_geometry_range_mid_dist_atr	chart_geometry	M15	0.03710468	64	0.05321824	64
437	snapshot:M15:ema20_50_bull_state	trend_ema	M15	0.03179649	64	0.03165819	64
438	snapshot:M15:ema20_50_cross_up	trend_ema	M15	0.06244283	64	0.00333762	64
439	snapshot:M15:ema20_50_cross_down	trend_ema	M15	0.00171097	64	0.001537875	64
440	snapshot:M15:ema20_50_state_age_bars	trend_ema	M15	0.0270474	64	0.03882384	64
441	snapshot:M15:ema50_200_bull_state	trend_ema	M15	0.05170287	64	0.04733843	64
442	snapshot:M15:ema50_200_cross_up	trend_ema	M15	0.001819049	64	0.001853512	64
443	snapshot:M15:ema50_200_cross_down	trend_ema	M15	0.001554772	64	0.00194351	64
444	snapshot:M15:ema50_200_state_age_bars	trend_ema	M15	0.06742076	64	0.05372734	64
445	snapshot:M15:price_x_ema20_cross_up	trend_ema	M15	0.01396744	64	0.01792996	64
446	snapshot:M15:price_x_ema20_cross_down	trend_ema	M15	0.02389795	64	0.02419677	64
447	snapshot:M15:price_x_ema50_cross_up	trend_ema	M15	0.01249038	64	0.03620722	64
448	snapshot:M15:price_x_ema50_cross_down	trend_ema	M15	0.03782864	64	0.02080704	64
449	snapshot:M15:price_x_ema200_cross_up	trend_ema	M15	0.03513246	64	0.06744077	64
450	snapshot:M15:price_x_ema200_cross_down	trend_ema	M15	0.07605111	64	0.03484765	64
451	snapshot:M15:price_vs_ema20_state_age_bars	trend_ema	M15	0.032882	64	0.03108555	64
452	snapshot:M15:price_vs_ema50_state_age_bars	trend_ema	M15	0.02584726	64	0.02932601	64
453	snapshot:M15:price_vs_ema200_state_age_bars	trend_ema	M15	0.08416436	64	0.07717739	64
454	snapshot:M15:rsi_extreme_event_age_bars	momentum_flow	M15	0.0594775	64	0.06406373	64
455	snapshot:M15:rsi_extreme_last_event_side	momentum_flow	M15	0.03465016	64	0.03606266	64
456	snapshot:M15:bear_divergence_event	momentum_flow	M15	0.07731619	64	0.03778309	64
457	snapshot:M15:bull_divergence_event	momentum_flow	M15	0.020105	64	0.02589206	64
458	snapshot:M15:bear_divergence_strength	momentum_flow	M15	0.05746904	64	0.01527189	64
459	snapshot:M15:bull_divergence_strength	momentum_flow	M15	0.002800598	64	0.08654326	64
460	snapshot:M15:divergence_event_age_bars	momentum_flow	M15	0.06642564	64	0.06323564	64
461	snapshot:M15:divergence_last_event_side	momentum_flow	M15	0.05076027	64	0.046606	64
462	snapshot:M15:hidden_bear_divergence_event	momentum_flow	M15	0.005729229	64	0.04408006	64
463	snapshot:M15:hidden_bull_divergence_event	momentum_flow	M15	0.07261775	64	0.02829609	64
464	snapshot:M15:hidden_bear_divergence_strength	momentum_flow	M15	0.002361571	64	0.007365657	64
465	snapshot:M15:hidden_bull_divergence_strength	momentum_flow	M15	0.0009612423	64	0.001454906	64
466	snapshot:M15:macd_line_atr	momentum_flow	M15	0.03868809	64	0.04971394	64
467	snapshot:M15:macd_hist_atr	momentum_flow	M15	0.02455389	64	0.02690816	64
468	snapshot:M15:stoch_k_14	momentum_flow	M15	0.02011856	64	0.0155706	64
469	snapshot:M15:mtf_level_above_dist_atr	smc_liquidity	M15	0.03575642	64	0.03662974	64
470	snapshot:M15:mtf_level_above2_dist_atr	smc_liquidity	M15	0.044682	64	0.02938897	64
471	snapshot:M15:mtf_level_above2_present	smc_liquidity	M15	0.02494056	64	0.03208293	64
472	snapshot:M15:mtf_level_above_touch_count	smc_liquidity	M15	0.03056467	64	0.03161055	64
473	snapshot:M15:mtf_level_above_recurrence_dist_atr	smc_liquidity	M15	0.05055457	64	0.02204397	64
474	snapshot:M15:mtf_level_above_age_bars	smc_liquidity	M15	0.02067604	64	0.0276699	64
475	snapshot:M15:mtf_level_above_bars_since_touch	smc_liquidity	M15	0.004870947	64	0.01534702	64
476	snapshot:M15:mtf_level_above_mean_reaction_atr	smc_liquidity	M15	0.02489347	64	0.02956715	64
477	snapshot:M15:mtf_level_above_max_reaction_atr	smc_liquidity	M15	0.020477	64	0.02599113	64
478	snapshot:M15:mtf_level_above_last_reaction_atr	smc_liquidity	M15	0.03906455	64	0.02791078	64
479	snapshot:M15:mtf_level_below_dist_atr	smc_liquidity	M15	0.03485506	64	0.02917174	64
480	snapshot:M15:mtf_level_below_present	smc_liquidity	M15	0.02492684	64	0.01365904	64
481	snapshot:M15:mtf_level_below2_dist_atr	smc_liquidity	M15	0.02753512	64	0.0185633	64
482	snapshot:M15:mtf_level_below2_present	smc_liquidity	M15	0.01523379	64	0.03405188	64
483	snapshot:M15:mtf_level_below_touch_count	smc_liquidity	M15	0.02976738	64	0.02477955	64
484	snapshot:M15:mtf_level_below_recurrence_dist_atr	smc_liquidity	M15	0.08157826	64	0.02270004	64
485	snapshot:M15:mtf_level_below_age_bars	smc_liquidity	M15	0.02692239	64	0.02620491	64
486	snapshot:M15:mtf_level_below_bars_since_touch	smc_liquidity	M15	0.01975504	64	0.01693796	64
487	snapshot:M15:mtf_level_below_mean_reaction_atr	smc_liquidity	M15	0.02057614	64	0.03578111	64
488	snapshot:M15:mtf_level_below_max_reaction_atr	smc_liquidity	M15	0.02500813	64	0.0433324	64
489	snapshot:M15:mtf_level_below_last_reaction_atr	smc_liquidity	M15	0.007681588	64	0.0102419	64
490	snapshot:M15:mtf_level_break_up_event	smc_liquidity	M15	0.02206295	64	0.01826677	64
491	snapshot:M15:mtf_level_break_down_event	smc_liquidity	M15	0.03102489	64	0.02012743	64
492	snapshot:M15:mtf_level_broken_touch_count	smc_liquidity	M15	0.04680989	64	0.02388758	64
493	snapshot:M15:mtf_level_bars_since_break_signed	smc_liquidity	M15	0.02101229	64	0.02001371	64
494	snapshot:M15:mtf_level_retest_hold_signed	smc_liquidity	M15	0.01792064	64	0.01504985	64
495	snapshot:M15:mtf_level_retest_fail_signed	smc_liquidity	M15	0.04210749	64	0.03888723	64
496	snapshot:M15:mtf_level_above_pending_retest_dist_atr	smc_liquidity	M15	0.03271271	64	0.03984134	64
497	snapshot:M15:mtf_level_above_pending_retest_age_bars	smc_liquidity	M15	0.03279	64	0.04498584	64
498	snapshot:M15:mtf_level_below_pending_retest_dist_atr	smc_liquidity	M15	0.05051369	64	0.03343613	64
499	snapshot:M15:mtf_level_below_pending_retest_age_bars	smc_liquidity	M15	0.06270222	64	0.04044595	64
500	snapshot:M15:mtf_level_round_number_dist_50_atr	smc_liquidity	M15	0.01185199	64	0.005542905	64
501	snapshot:M15:mtf_level_round_number_dist_100_atr	smc_liquidity	M15	0.01338463	64	0.006715381	64
502	snapshot:M15:geomline_above_active_count	chart_geometry	M15	0.02724567	64	0.03773953	64
503	snapshot:M15:geomline_above_dist_atr	chart_geometry	M15	0.01783991	64	0.01318975	64
504	snapshot:M15:geomline_above_slope_atr_per_bar	chart_geometry	M15	0.01209267	64	0.01356431	64
505	snapshot:M15:geomline_above_touch_count	chart_geometry	M15	0.07367661	64	0.06427744	64
506	snapshot:M15:geomline_above_age_bars	chart_geometry	M15	0.04563487	64	0.04460291	64
507	snapshot:M15:geomline_above_last_touch_age_bars	chart_geometry	M15	0.01315382	64	0.01810071	64
508	snapshot:M15:geomline_above_max_dev_atr	chart_geometry	M15	0.02995647	64	0.03134847	64
509	snapshot:M15:geomline_above_anchor_span_bars	chart_geometry	M15	0.03865521	64	0.04759238	64
510	snapshot:M15:geomline_below_active_count	chart_geometry	M15	0.02752393	64	0.02183002	64
511	snapshot:M15:geomline_below_dist_atr	chart_geometry	M15	0.02455796	64	0.06811264	64
512	snapshot:M15:geomline_below_slope_atr_per_bar	chart_geometry	M15	0.04586889	64	0.04207044	64
513	snapshot:M15:geomline_below_touch_count	chart_geometry	M15	0.05818656	64	0.02697522	64
514	snapshot:M15:geomline_below_age_bars	chart_geometry	M15	0.04284331	64	0.02177336	64
515	snapshot:M15:geomline_below_last_touch_age_bars	chart_geometry	M15	0.03808053	64	0.04423861	64
516	snapshot:M15:geomline_below_max_dev_atr	chart_geometry	M15	0.07571134	64	0.07922175	64
517	snapshot:M15:geomline_below_anchor_span_bars	chart_geometry	M15	0.04642575	64	0.04023006	64
518	snapshot:M15:geomline_touch_above	chart_geometry	M15	0.02968748	64	0.03244644	64
519	snapshot:M15:geomline_touch_below	chart_geometry	M15	0.04177855	64	0.03731107	64
520	snapshot:M15:geomline_break_up	chart_geometry	M15	0.03776048	64	0.03387898	64
521	snapshot:M15:geomline_break_down	chart_geometry	M15	0.04455028	64	0.02088975	64
522	snapshot:M15:geomline_break_line_touch_count	chart_geometry	M15	0.03257995	64	0.03236707	64
523	snapshot:M15:geomline_break_line_age_bars	chart_geometry	M15	0.03090694	64	0.02229375	64
524	snapshot:M15:geomline_retest_hold_up	chart_geometry	M15	0.01258663	64	0.01883125	64
525	snapshot:M15:geomline_retest_fail_up	chart_geometry	M15	0.00242137	64	0.002079057	64
526	snapshot:M15:geomline_retest_hold_down	chart_geometry	M15	0.01257682	64	0.03403124	64
527	snapshot:M15:geomline_retest_fail_down	chart_geometry	M15	0.002966591	64	0.002610413	64
528	snapshot:M15:geomline_bars_since_break_signed	chart_geometry	M15	0.01400747	64	0.02194909	64
529	snapshot:M15:geomchan_active	chart_geometry	M15	0.04955289	64	0.05194498	64
530	snapshot:M15:geomchan_width_atr	chart_geometry	M15	0.02290286	64	0.0169479	64
531	snapshot:M15:geomchan_pos_0_1	chart_geometry	M15	0.03131216	64	0.03084179	64
532	snapshot:M15:geomchan_slope_atr_per_bar	chart_geometry	M15	0.05360707	64	0.04777039	64
533	snapshot:M15:geomchan_converging	chart_geometry	M15	0.05516846	64	0.03502016	64
534	snapshot:M15:geomchan_apex_proximity	chart_geometry	M15	0.03218705	64	0.01099867	64
535	snapshot:M15:atr_z	vol_compression	M15	0.2122198	64	0.2218504	64
536	snapshot:M15:ret_1	momentum_flow	M15	0.02328137	64	0.03040247	64
537	snapshot:M15:ret_20	momentum_flow	M15	0.08169525	64	0.1255332	64
538	snapshot:M15:rvol_20	vol_compression	M15	0.1742533	64	0.3122033	64
539	snapshot:M15:_v1_pk_sigma20	vol_compression	M15	0.1480763	64	0.3260185	64
540	snapshot:M15:_v1_bb10_bandwidth_change_3	vol_compression	M15	0.1452671	64	0.2733635	64
541	snapshot:M15:_v1_ema3_ema6_spread_atr	trend_ema	M15	0.02153415	64	0.0193073	64
542	snapshot:M15:_v1_range_z	vol_compression	M15	0.1528577	64	0.1057767	64
543	snapshot:M15:_v1_kurt_r	vol_compression	M15	0.03316633	64	0.03800172	64
544	snapshot:M15:_v1_tema20_change_3_atr	trend_ema	M15	0.04593286	64	0.03126822	64
545	snapshot:M15:_v1_bb_squeeze_20_2	vol_compression	M15	0.03023385	64	0.02677667	64
546	snapshot:M15:_v1_kama30_change_5_atr	trend_ema	M15	0.01862427	64	0.02237983	64
547	snapshot:M15:chart.foundation_bos_up_event_age_bars	structure_swing	M15	0.04316023	64	0.05601077	64
548	snapshot:M15:chart.foundation_bos_down_event_age_bars	structure_swing	M15	0.09698602	64	0.06583834	64
549	snapshot:M15:chart.foundation_choch_event_age_bars	structure_swing	M15	0.09749997	64	0.06657565	64
550	snapshot:M15:smc_choch	structure_swing	M15	0.02709791	64	0.004537919	64
551	snapshot:M15:smc_sweep_up_avwap_age_bars	smc_liquidity	M15	0.0256718	64	0.02954896	64
552	snapshot:M15:smc_sweep_up_avwap_dist_atr	smc_liquidity	M15	0.02254337	64	0.02748168	64
553	snapshot:M15:smc_sweep_up_avwap_dispersion_atr	smc_liquidity	M15	0.02150776	64	0.02708864	64
554	snapshot:M15:smc_sweep_up_avwap_anchor_close_dist_atr	smc_liquidity	M15	0.03599765	64	0.05147378	64
555	snapshot:M15:smc_sweep_up_avwap_level_dist_atr	smc_liquidity	M15	0.01701062	64	0.02372115	64
556	snapshot:M15:smc_sweep_up_avwap_mean_activity_ratio	smc_liquidity	M15	0.01434617	64	0.01525724	64
557	snapshot:M15:smc_sweep_down_avwap_age_bars	smc_liquidity	M15	0.03787251	64	0.03382355	64
558	snapshot:M15:smc_sweep_down_avwap_dist_atr	smc_liquidity	M15	0.0255747	64	0.03684656	64
559	snapshot:M15:smc_sweep_down_avwap_dispersion_atr	smc_liquidity	M15	0.01663552	64	0.0139894	64
560	snapshot:M15:smc_sweep_down_avwap_anchor_close_dist_atr	smc_liquidity	M15	0.02871462	64	0.02697722	64
561	snapshot:M15:smc_sweep_down_avwap_level_dist_atr	smc_liquidity	M15	0.02928492	64	0.02883443	64
562	snapshot:M15:smc_sweep_down_avwap_mean_activity_ratio	smc_liquidity	M15	0.02647664	64	0.03958876	64
563	snapshot:M15:close_return_3_bps	momentum_flow	M15	0.04768961	64	0.06114721	64
564	snapshot:M15:close_return_5_bps	momentum_flow	M15	0.03882964	64	0.06482039	64
565	snapshot:M15:close_return_acceleration_1_bps	momentum_flow	M15	0.02096881	64	0.04163148	64
566	snapshot:M15:close_distance_below_high_range_fraction	price_action_candle	M15	0.06171611	64	0.06766703	64
567	snapshot:M15:close_range_observed	price_action_candle	M15	0.0001186822	64	0.0001178749	64
568	snapshot:M15:close_distance_from_ema5_bps	trend_ema	M15	0.05561991	64	0.06950988	64
569	snapshot:M15:spread_bps	session_regime	M15	0.130381	64	0.1689628	64
570	snapshot:M15:spread_bps_delta_1	session_regime	M15	0.1296853	64	0.2762806	64
571	snapshot:M15:spread_extremes_sum_bps	session_regime	M15	0.05237505	64	0.06061607	64
572	snapshot:M15:quote_range_asymmetry_bps	session_regime	M15	0.01152606	64	0.01454076	64
573	snapshot:M15:chart.local_kama_efficiency_30	trend_ema	M15	0.02723988	64	0.02607074	64
574	snapshot:M15:session_change_flag	session_regime	M15	0.487925	64	0.1035828	64
575	snapshot:M15:rsi14_z48	momentum_flow	M15	0.02537613	64	0.01714929	64
576	snapshot:M15:macd_line_atr_change_3	trend_ema	M15	0.03143058	64	0.02533194	64
577	snapshot:M15:macd_line_atr_change_5	trend_ema	M15	0.02662803	64	0.02007301	64
578	snapshot:M15:mid_ema50_dist_atr	trend_ema	M15	0.03825769	64	0.04368621	64
579	snapshot:M15:range_z20	vol_compression	M15	0.1276306	64	0.1013468	64
580	snapshot:M15:ema5_20_spread_atr	trend_ema	M15	0.03437419	64	0.03540009	64
581	snapshot:M15:close_position_range20	chart_geometry	M15	0.01551104	64	0.01557097	64
582	snapshot:M15:mid_ema200_dist_atr	trend_ema	M15	0.01409951	64	0.01816174	64
583	snapshot:M15:mid_ema200_distance_change_1_atr	momentum_flow	M15	0.03454001	64	0.02832502	64
584	snapshot:M15:dist_to_R1_atr	smc_liquidity	M15	0.02655309	64	0.03827848	64
585	snapshot:M15:dist_to_R2_atr	smc_liquidity	M15	0.0398631	64	0.04467902	64
586	snapshot:M15:dist_to_S1_atr	smc_liquidity	M15	0.02978852	64	0.03849151	64
587	snapshot:M15:dist_to_S2_atr	smc_liquidity	M15	0.04549722	64	0.06723491	64
588	snapshot:M15:dist_to_m5_hi_atr	smc_liquidity	M15	0.04058344	64	0.04959421	64
589	snapshot:M15:dist_to_m5_lo_atr	smc_liquidity	M15	0.03756542	64	0.03142907	64
590	snapshot:M15:dist_to_m15_hi_atr	smc_liquidity	M15	0.07036429	64	0.04815214	64
591	snapshot:M15:dist_to_m15_lo_atr	smc_liquidity	M15	0.05710351	64	0.05841344	64
592	snapshot:M15:dist_to_h1_hi_atr	smc_liquidity	M15	0.02843634	64	0.04486002	64
593	snapshot:M15:dist_to_h1_lo_atr	smc_liquidity	M15	0.01735375	64	0.02061262	64
594	snapshot:M15:dist_to_h4_hi_atr	smc_liquidity	M15	0.06144361	64	0.07345117	64
595	snapshot:M15:dist_to_h4_lo_atr	smc_liquidity	M15	0.04109161	64	0.04035132	64
596	snapshot:M15:dist_to_d1_hi_atr	smc_liquidity	M15	0.05067208	64	0.06662656	64
597	snapshot:M15:dist_to_d1_lo_atr	smc_liquidity	M15	0.02672034	64	0.02734991	64
598	snapshot:H1:atr_bps_14	vol_compression	H1	0.1725735	64	0.4236356	64
599	snapshot:H1:rsi14_centered	momentum_flow	H1	0.01133187	64	0.01843442	64
600	snapshot:H1:mom_5_atr	momentum_flow	H1	0.02200788	64	0.02200575	64
601	snapshot:H1:mom_20_atr	momentum_flow	H1	0.03028053	64	0.02764244	64
602	snapshot:H1:close_open_atr	price_action_candle	H1	0.02283981	64	0.01790715	64
603	snapshot:H1:ema20_dist_atr	trend_ema	H1	0.03507456	64	0.04639315	64
604	snapshot:H1:ema50_dist_atr	trend_ema	H1	0.01753379	64	0.02318682	64
605	snapshot:H1:ema100_dist_atr	trend_ema	H1	0.04028182	64	0.04773513	64
606	snapshot:H1:ema200_dist_atr	trend_ema	H1	0.02319161	64	0.02971215	64
607	snapshot:H1:ema20_slope_atr	trend_ema	H1	0.02371358	64	0.03704633	64
608	snapshot:H1:ema50_slope_atr	trend_ema	H1	0.02733224	64	0.02856214	64
609	snapshot:H1:ema100_slope_atr	trend_ema	H1	0.02325289	64	0.03353969	64
610	snapshot:H1:ema200_slope_atr	trend_ema	H1	0.02273688	64	0.02519323	64
611	snapshot:H1:ema50_200_spread_delta_5_atr	trend_ema	H1	0.02118742	64	0.02541713	64
612	snapshot:H1:ema_stack_aligned_v2	trend_ema	H1	0.02051409	64	0.02125741	64
613	snapshot:H1:vwap_rolling5_dist_atr	session_regime	H1	0.03395768	64	0.03836784	64
614	snapshot:H1:vwap20_dist_atr	session_regime	H1	0.02435103	64	0.03435524	64
615	snapshot:H1:vwap96_dist_atr	session_regime	H1	0.02830896	64	0.03048297	64
616	snapshot:H1:vwap_rolling5_slope_atr	session_regime	H1	0.02644237	64	0.02878798	64
617	snapshot:H1:bb_position	momentum_flow	H1	0.02118933	64	0.02203743	64
618	snapshot:H1:bb_width_atr	vol_compression	H1	0.02937085	64	0.02979938	64
619	snapshot:H1:adx14	trend_ema	H1	0.03700651	64	0.03730159	64
620	snapshot:H1:di_spread_signed	trend_ema	H1	0.02022666	64	0.02743595	64
621	snapshot:H1:trend_state_age_bars	trend_ema	H1	0.1176083	64	0.09882318	64
622	snapshot:H1:vol_z_20	momentum_flow	H1	0.1666013	64	0.122806	64
623	snapshot:H1:vol_ratio_5_20	momentum_flow	H1	0.1758751	64	0.1611227	64
624	snapshot:H1:vol_pct_96	momentum_flow	H1	0.1143987	64	0.1164872	64
625	snapshot:H1:volatility.bars_in_squeeze	vol_compression	H1	0.03220628	64	0.0289495	64
626	snapshot:H1:volatility.squeeze_release_age_bars	vol_compression	H1	0.02779274	64	0.05073404	64
627	snapshot:H1:volatility.bandwidth_rel	vol_compression	H1	0.07344192	64	0.163556	64
628	snapshot:H1:mtf_candle_raw_body_signed_range	price_action_candle	H1	0.03329361	64	0.03295939	64
629	snapshot:H1:mtf_candle_raw_upper_wick_share	price_action_candle	H1	0.04155591	64	0.03932602	64
630	snapshot:H1:mtf_candle_raw_lower_wick_share	price_action_candle	H1	0.02997521	64	0.03869558	64
631	snapshot:H1:mtf_candle_raw_open_position_previous_range	price_action_candle	H1	0.0263231	64	0.02300528	64
632	snapshot:H1:mtf_candle_raw_close_change_local_geometry	price_action_candle	H1	0.02289548	64	0.02253036	64
633	snapshot:H1:mtf_candle_raw_high_change_local_geometry	price_action_candle	H1	0.01618034	64	0.01473835	64
634	snapshot:H1:mtf_candle_raw_low_change_local_geometry	price_action_candle	H1	0.02664985	64	0.02409404	64
635	snapshot:H1:mtf_candle_raw_body_change_local_geometry	price_action_candle	H1	0.02052521	64	0.02282648	64
636	snapshot:H1:mtf_candle_raw_open_above_previous_high_local_geometry	price_action_candle	H1	0.001278891	64	0.00137371	64
637	snapshot:H1:mtf_candle_raw_open_below_previous_low_local_geometry	price_action_candle	H1	0.002159698	64	0.03063009	64
638	snapshot:H1:mtf_candle_raw_body_overlap_previous_local_geometry	price_action_candle	H1	0.04746317	64	0.03828394	64
639	snapshot:H1:mtf_candle_raw_body_contains_previous_flag	price_action_candle	H1	0.01703825	64	0.01673347	64
640	snapshot:H1:mtf_candle_raw_body_contained_by_previous_flag	price_action_candle	H1	0.0738156	64	0.04669438	64
641	snapshot:H1:mtf_candle_raw_range_contains_previous_flag	price_action_candle	H1	0.05073425	64	0.03807959	64
642	snapshot:H1:mtf_candle_raw_range_contained_by_previous_flag	price_action_candle	H1	0.0214896	64	0.01926861	64
643	snapshot:H1:mtf_candle_raw_bull_body_covers_previous_bear_body_event	price_action_candle	H1	0.02864058	64	0.04723497	64
644	snapshot:H1:mtf_candle_raw_bear_body_covers_previous_bull_body_event	price_action_candle	H1	0.03051675	64	0.02071613	64
645	snapshot:H1:mtf_candle_raw_high_rejection_previous_high_event	price_action_candle	H1	0.03085758	64	0.03116096	64
646	snapshot:H1:mtf_candle_raw_low_rejection_previous_low_event	price_action_candle	H1	0.03913343	64	0.03430615	64
647	snapshot:H1:mtf_candle_raw_observed_body_direction_duration_bars	price_action_candle	H1	0.02113853	64	0.04291339	64
648	snapshot:H1:mtf_candle_raw_observed_range_relation_duration_bars	price_action_candle	H1	0.02477199	64	0.04449529	64
649	snapshot:H1:swing_dist_last_swing_high_atr	structure_swing	H1	0.01291976	64	0.01487002	64
650	snapshot:H1:swing_dist_last_swing_low_atr	structure_swing	H1	0.02555254	64	0.03144885	64
651	snapshot:H1:swing_bars_since_swing_high	structure_swing	H1	0.05093066	64	0.0372243	64
652	snapshot:H1:swing_bars_since_swing_low	structure_swing	H1	0.03733938	64	0.03797246	64
653	snapshot:H1:swing_retracement_from_last_impulse	structure_swing	H1	0.01260921	64	0.02137602	64
654	snapshot:H1:swing_impulse_present	structure_swing	H1	0.007217085	64	0.03283883	64
655	snapshot:H1:swing_high_break_event	structure_swing	H1	0.07511158	64	0.02848567	64
656	snapshot:H1:swing_low_break_event	structure_swing	H1	0.03592791	64	0.02629977	64
657	snapshot:H1:swing_high_break_displacement_atr	structure_swing	H1	0.01491514	64	0.003151718	64
658	snapshot:H1:swing_low_break_displacement_atr	structure_swing	H1	0.04575346	64	0.06269685	64
659	snapshot:H1:bars_since_swing_high_break	structure_swing	H1	0.03172624	64	0.03831689	64
660	snapshot:H1:bars_since_swing_low_break	structure_swing	H1	0.05866697	64	0.04428725	64
661	snapshot:H1:swing_high_sequence_delta_atr	structure_swing	H1	0.04976793	64	0.04215405	64
662	snapshot:H1:swing_low_sequence_delta_atr	structure_swing	H1	0.02082971	64	0.02030733	64
663	snapshot:H1:consecutive_higher_lows_count	structure_swing	H1	0.03578313	64	0.03404697	64
664	snapshot:H1:consecutive_lower_highs_count	structure_swing	H1	0.01927954	64	0.02351633	64
665	snapshot:H1:consecutive_higher_highs_count	structure_swing	H1	0.02736457	64	0.03693236	64
666	snapshot:H1:consecutive_lower_lows_count	structure_swing	H1	0.04710674	64	0.05912204	64
667	snapshot:H1:swing_high_level_intact	structure_swing	H1	0.03677013	64	0.02919233	64
668	snapshot:H1:swing_low_level_intact	structure_swing	H1	0.02830288	64	0.05097348	64
669	snapshot:H1:mtf_smc_structure_bias	smc_liquidity	H1	0.02449847	64	0.02501142	64
670	snapshot:H1:mtf_smc_bos_up	smc_liquidity	H1	0.03295055	64	0.01951576	64
671	snapshot:H1:mtf_smc_bos_down	smc_liquidity	H1	0.007903712	64	0.0129305	64
672	snapshot:H1:mtf_smc_choch_up	smc_liquidity	H1	0.03345976	64	0.02535499	64
673	snapshot:H1:mtf_smc_choch_down	smc_liquidity	H1	0.003344639	64	0.01462986	64
674	snapshot:H1:mtf_smc_sweep_up_state	smc_liquidity	H1	0.02437305	64	0.02071755	64
675	snapshot:H1:mtf_smc_sweep_down_state	smc_liquidity	H1	0.05921999	64	0.03864748	64
676	snapshot:H1:mtf_smc_sweep_up_depth_atr	smc_liquidity	H1	0.0276876	64	0.004763431	64
677	snapshot:H1:mtf_smc_sweep_down_depth_atr	smc_liquidity	H1	0.06393328	64	0.008729817	64
678	snapshot:H1:mtf_smc_pivot_envelope_position	smc_liquidity	H1	0.0321745	64	0.03463886	64
679	snapshot:H1:mtf_smc_range_width_atr	smc_liquidity	H1	0.02514131	64	0.02810251	64
680	snapshot:H1:mtf_smc_bos_displacement_atr	smc_liquidity	H1	0.03136369	64	0.01533216	64
681	snapshot:H1:mtf_smc_sweep_up_event	smc_liquidity	H1	0.04697831	64	0.02933414	64
682	snapshot:H1:mtf_smc_sweep_down_event	smc_liquidity	H1	0.02967278	64	0.01478025	64
683	snapshot:H1:mtf_smc_sweep_event_age_bars	smc_liquidity	H1	0.01722692	64	0.02846732	64
684	snapshot:H1:mtf_smc_swing_state=0	smc_liquidity	H1	0.02723798	64	0.02440941	64
685	snapshot:H1:mtf_smc_swing_state=1	smc_liquidity	H1	0.02701771	64	0.02224531	64
686	snapshot:H1:mtf_smc_swing_state=2	smc_liquidity	H1	0.0469106	64	0.04601182	64
687	snapshot:H1:mtf_smc_swing_state=3	smc_liquidity	H1	0.0166189	64	0.02087988	64
688	snapshot:H1:mtf_smc_swing_state=4	smc_liquidity	H1	0.00192899	64	0.002189355	64
689	snapshot:H1:mtf_smc_sweep_last_event_side	smc_liquidity	H1	0.05034967	64	0.04609262	64
690	snapshot:H1:mtf_geometry_support_dist_atr	chart_geometry	H1	0.02066462	64	0.02735261	64
691	snapshot:H1:mtf_geometry_resistance_dist_atr	chart_geometry	H1	0.0171094	64	0.01720091	64
692	snapshot:H1:mtf_geometry_support_age_bars	chart_geometry	H1	0.02102743	64	0.02619725	64
693	snapshot:H1:mtf_geometry_resistance_age_bars	chart_geometry	H1	0.03647063	64	0.03255129	64
694	snapshot:H1:mtf_geometry_support_rail_slope_atr_per_bar	chart_geometry	H1	0.0268791	64	0.03092938	64
695	snapshot:H1:mtf_geometry_resistance_rail_slope_atr_per_bar	chart_geometry	H1	0.03132674	64	0.02553676	64
696	snapshot:H1:mtf_geometry_range_mid_dist_atr	chart_geometry	H1	0.01803945	64	0.02617461	64
697	snapshot:H1:ema20_50_bull_state	trend_ema	H1	0.03672728	64	0.03334737	64
698	snapshot:H1:ema20_50_cross_up	trend_ema	H1	0.003880947	64	0.004128307	64
699	snapshot:H1:ema20_50_cross_down	trend_ema	H1	0.1258814	64	0.004480672	64
700	snapshot:H1:ema20_50_state_age_bars	trend_ema	H1	0.1068212	64	0.08645322	64
701	snapshot:H1:ema50_200_bull_state	trend_ema	H1	0.02961654	64	0.03463435	64
702	snapshot:H1:ema50_200_cross_up	trend_ema	H1	0.002979485	64	0.002663653	64
703	snapshot:H1:ema50_200_cross_down	trend_ema	H1	0.001374416	64	0.001241064	64
704	snapshot:H1:ema50_200_state_age_bars	trend_ema	H1	0.2191417	64	0.08404848	64
705	snapshot:H1:price_x_ema20_cross_up	trend_ema	H1	0.027464	64	0.02778854	64
706	snapshot:H1:price_x_ema20_cross_down	trend_ema	H1	0.07056459	64	0.04112422	64
707	snapshot:H1:price_x_ema50_cross_up	trend_ema	H1	0.0567596	64	0.05801508	64
708	snapshot:H1:price_x_ema50_cross_down	trend_ema	H1	0.04995636	64	0.03028873	64
709	snapshot:H1:price_x_ema200_cross_up	trend_ema	H1	0.02182462	64	0.03030396	64
710	snapshot:H1:price_x_ema200_cross_down	trend_ema	H1	0.03923813	64	0.004053118	64
711	snapshot:H1:price_vs_ema20_state_age_bars	trend_ema	H1	0.02613403	64	0.04385979	64
712	snapshot:H1:price_vs_ema50_state_age_bars	trend_ema	H1	0.04936718	64	0.04974314	64
713	snapshot:H1:price_vs_ema200_state_age_bars	trend_ema	H1	0.07830489	64	0.03850907	64
714	snapshot:H1:rsi_extreme_event_age_bars	momentum_flow	H1	0.06325662	64	0.03738518	64
715	snapshot:H1:rsi_extreme_last_event_side	momentum_flow	H1	0.02432096	64	0.02302214	64
716	snapshot:H1:bear_divergence_event	momentum_flow	H1	0.005384653	64	0.005568443	64
717	snapshot:H1:bull_divergence_event	momentum_flow	H1	0.002759013	64	0.04542765	64
718	snapshot:H1:bear_divergence_strength	momentum_flow	H1	0.00261772	64	0.002553254	64
719	snapshot:H1:bull_divergence_strength	momentum_flow	H1	0.001103617	64	0.02639713	64
720	snapshot:H1:divergence_event_age_bars	momentum_flow	H1	0.05166482	64	0.05848154	64
721	snapshot:H1:divergence_last_event_side	momentum_flow	H1	0.04987705	64	0.04940654	64
722	snapshot:H1:hidden_bear_divergence_event	momentum_flow	H1	0.003813862	64	0.01885718	64
723	snapshot:H1:hidden_bull_divergence_event	momentum_flow	H1	0.002267413	64	0.03748204	64
724	snapshot:H1:hidden_bear_divergence_strength	momentum_flow	H1	0.001326591	64	0.00430011	64
725	snapshot:H1:hidden_bull_divergence_strength	momentum_flow	H1	0.001521075	64	0.002892906	64
726	snapshot:H1:macd_line_atr	momentum_flow	H1	0.0170258	64	0.01956608	64
727	snapshot:H1:macd_hist_atr	momentum_flow	H1	0.02073912	64	0.02069526	64
728	snapshot:H1:stoch_k_14	momentum_flow	H1	0.02426896	64	0.01998174	64
729	snapshot:H1:mtf_level_above_dist_atr	smc_liquidity	H1	0.02765275	64	0.03215001	64
730	snapshot:H1:mtf_level_above2_dist_atr	smc_liquidity	H1	0.02707097	64	0.06223052	64
731	snapshot:H1:mtf_level_above2_present	smc_liquidity	H1	0.07727915	64	0.04459786	64
732	snapshot:H1:mtf_level_above_touch_count	smc_liquidity	H1	0.02386678	64	0.04316711	64
733	snapshot:H1:mtf_level_above_recurrence_dist_atr	smc_liquidity	H1	0.09613513	64	0.07106435	64
734	snapshot:H1:mtf_level_above_age_bars	smc_liquidity	H1	0.02897159	64	0.07186125	64
735	snapshot:H1:mtf_level_above_bars_since_touch	smc_liquidity	H1	0.006219566	64	0.01067411	64
736	snapshot:H1:mtf_level_above_mean_reaction_atr	smc_liquidity	H1	0.05759787	64	0.06043736	64
737	snapshot:H1:mtf_level_above_max_reaction_atr	smc_liquidity	H1	0.07511474	64	0.1748378	64
738	snapshot:H1:mtf_level_above_last_reaction_atr	smc_liquidity	H1	0.03886749	64	0.04050659	64
739	snapshot:H1:mtf_level_below_dist_atr	smc_liquidity	H1	0.03802012	64	0.02984038	64
740	snapshot:H1:mtf_level_below_present	smc_liquidity	H1	0.00275936	64	0.06026391	64
741	snapshot:H1:mtf_level_below2_dist_atr	smc_liquidity	H1	0.02185545	64	0.02649598	64
742	snapshot:H1:mtf_level_below2_present	smc_liquidity	H1	0.01001812	64	0.02882736	64
743	snapshot:H1:mtf_level_below_touch_count	smc_liquidity	H1	0.0188646	64	0.0236875	64
744	snapshot:H1:mtf_level_below_recurrence_dist_atr	smc_liquidity	H1	0.2183821	64	0.1536218	64
745	snapshot:H1:mtf_level_below_age_bars	smc_liquidity	H1	0.02466393	64	0.03860556	64
746	snapshot:H1:mtf_level_below_bars_since_touch	smc_liquidity	H1	0.01799164	64	0.03322514	64
747	snapshot:H1:mtf_level_below_mean_reaction_atr	smc_liquidity	H1	0.01267641	64	0.01813628	64
748	snapshot:H1:mtf_level_below_max_reaction_atr	smc_liquidity	H1	0.01277994	64	0.06056758	64
749	snapshot:H1:mtf_level_below_last_reaction_atr	smc_liquidity	H1	0.01246153	64	0.01733796	64
750	snapshot:H1:mtf_level_break_up_event	smc_liquidity	H1	0.03756909	64	0.04452711	64
751	snapshot:H1:mtf_level_break_down_event	smc_liquidity	H1	0.05610396	64	0.04128401	64
752	snapshot:H1:mtf_level_broken_touch_count	smc_liquidity	H1	0.02857477	64	0.03313546	64
753	snapshot:H1:mtf_level_bars_since_break_signed	smc_liquidity	H1	0.05382567	64	0.04350596	64
754	snapshot:H1:mtf_level_retest_hold_signed	smc_liquidity	H1	0.01006856	64	0.01376569	64
755	snapshot:H1:mtf_level_retest_fail_signed	smc_liquidity	H1	0.04054645	64	0.05461167	64
756	snapshot:H1:mtf_level_above_pending_retest_dist_atr	smc_liquidity	H1	0.01742258	64	0.02510218	64
757	snapshot:H1:mtf_level_above_pending_retest_age_bars	smc_liquidity	H1	0.01274711	64	0.01267178	64
758	snapshot:H1:mtf_level_below_pending_retest_dist_atr	smc_liquidity	H1	0.03030807	64	0.02526832	64
759	snapshot:H1:mtf_level_below_pending_retest_age_bars	smc_liquidity	H1	0.01793394	64	0.01397948	64
760	snapshot:H1:mtf_level_round_number_dist_50_atr	smc_liquidity	H1	0.01704081	64	0.006341935	64
761	snapshot:H1:mtf_level_round_number_dist_100_atr	smc_liquidity	H1	0.0142521	64	0.007535168	64
762	snapshot:H1:geomline_above_active_count	chart_geometry	H1	0.0295458	64	0.02555893	64
763	snapshot:H1:geomline_above_dist_atr	chart_geometry	H1	0.0254426	64	0.03732571	64
764	snapshot:H1:geomline_above_slope_atr_per_bar	chart_geometry	H1	0.04605336	64	0.03247773	64
765	snapshot:H1:geomline_above_touch_count	chart_geometry	H1	0.04828825	64	0.03469258	64
766	snapshot:H1:geomline_above_age_bars	chart_geometry	H1	0.02628888	64	0.02405303	64
767	snapshot:H1:geomline_above_last_touch_age_bars	chart_geometry	H1	0.0321148	64	0.03747896	64
768	snapshot:H1:geomline_above_max_dev_atr	chart_geometry	H1	0.03483101	64	0.03586147	64
769	snapshot:H1:geomline_above_anchor_span_bars	chart_geometry	H1	0.05102607	64	0.04762669	64
770	snapshot:H1:geomline_below_active_count	chart_geometry	H1	0.01850144	64	0.01557523	64
771	snapshot:H1:geomline_below_dist_atr	chart_geometry	H1	0.03551901	64	0.03346365	64
772	snapshot:H1:geomline_below_slope_atr_per_bar	chart_geometry	H1	0.02418093	64	0.0256147	64
773	snapshot:H1:geomline_below_touch_count	chart_geometry	H1	0.02894327	64	0.01774836	64
774	snapshot:H1:geomline_below_age_bars	chart_geometry	H1	0.1133964	64	0.06039106	64
775	snapshot:H1:geomline_below_last_touch_age_bars	chart_geometry	H1	0.03124382	64	0.04393649	64
776	snapshot:H1:geomline_below_max_dev_atr	chart_geometry	H1	0.06463829	64	0.05918584	64
777	snapshot:H1:geomline_below_anchor_span_bars	chart_geometry	H1	0.01872064	64	0.01899863	64
778	snapshot:H1:geomline_touch_above	chart_geometry	H1	0.02730486	64	0.02991198	64
779	snapshot:H1:geomline_touch_below	chart_geometry	H1	0.03095625	64	0.03103423	64
780	snapshot:H1:geomline_break_up	chart_geometry	H1	0.0453685	64	0.05113217	64
781	snapshot:H1:geomline_break_down	chart_geometry	H1	0.0159886	64	0.007479362	64
782	snapshot:H1:geomline_break_line_touch_count	chart_geometry	H1	0.02639972	64	0.0274357	64
783	snapshot:H1:geomline_break_line_age_bars	chart_geometry	H1	0.01719799	64	0.02298397	64
784	snapshot:H1:geomline_retest_hold_up	chart_geometry	H1	0.07007046	64	0.0556774	64
785	snapshot:H1:geomline_retest_fail_up	chart_geometry	H1	0.003301018	64	0.00299825	64
786	snapshot:H1:geomline_retest_hold_down	chart_geometry	H1	0.05730553	64	0.06566674	64
787	snapshot:H1:geomline_retest_fail_down	chart_geometry	H1	0.02228088	64	0.05837358	64
788	snapshot:H1:geomline_bars_since_break_signed	chart_geometry	H1	0.04824923	64	0.04375848	64
789	snapshot:H1:geomchan_active	chart_geometry	H1	0.05331059	64	0.06319014	64
790	snapshot:H1:geomchan_width_atr	chart_geometry	H1	0.02104784	64	0.03583128	64
791	snapshot:H1:geomchan_pos_0_1	chart_geometry	H1	0.05110574	64	0.03815679	64
792	snapshot:H1:geomchan_slope_atr_per_bar	chart_geometry	H1	0.02756711	64	0.02519464	64
793	snapshot:H1:geomchan_converging	chart_geometry	H1	0.02904307	64	0.02627578	64
794	snapshot:H1:geomchan_apex_proximity	chart_geometry	H1	0.03029369	64	0.0276401	64
795	snapshot:H1:atr_z	vol_compression	H1	0.05865912	64	0.05804214	64
796	snapshot:H1:ret_1	momentum_flow	H1	0.03838616	64	0.08463194	64
797	snapshot:H1:ret_20	momentum_flow	H1	0.02057784	64	0.04200967	64
798	snapshot:H1:rvol_20	vol_compression	H1	0.2029022	64	0.4036924	64
799	snapshot:H1:_v1_pk_sigma20	vol_compression	H1	0.1729913	64	0.3883667	64
800	snapshot:H1:_v1_bb10_bandwidth_change_3	vol_compression	H1	0.0756546	64	0.09221113	64
801	snapshot:H1:_v1_ema3_ema6_spread_atr	trend_ema	H1	0.02073177	64	0.02685451	64
802	snapshot:H1:_v1_range_z	vol_compression	H1	0.0586097	64	0.07766093	64
803	snapshot:H1:_v1_kurt_r	vol_compression	H1	0.02618407	64	0.02297975	64
804	snapshot:H1:_v1_tema20_change_3_atr	trend_ema	H1	0.01472578	64	0.02153485	64
805	snapshot:H1:_v1_bb_squeeze_20_2	vol_compression	H1	0.01668157	64	0.02251317	64
806	snapshot:H1:_v1_kama30_change_5_atr	trend_ema	H1	0.01950607	64	0.0348456	64
807	snapshot:H1:chart.foundation_bos_up_event_age_bars	structure_swing	H1	0.04115471	64	0.04685367	64
808	snapshot:H1:chart.foundation_bos_down_event_age_bars	structure_swing	H1	0.07545218	64	0.0883693	64
809	snapshot:H1:chart.foundation_choch_event_age_bars	structure_swing	H1	0.1725504	64	0.2096059	64
810	snapshot:H1:smc_choch	structure_swing	H1	0.03055458	64	0.03051794	64
811	snapshot:H1:smc_sweep_up_avwap_age_bars	smc_liquidity	H1	0.03245244	64	0.04844934	64
812	snapshot:H1:smc_sweep_up_avwap_dist_atr	smc_liquidity	H1	0.02767422	64	0.03259901	64
813	snapshot:H1:smc_sweep_up_avwap_dispersion_atr	smc_liquidity	H1	0.06006627	64	0.06928199	64
814	snapshot:H1:smc_sweep_up_avwap_anchor_close_dist_atr	smc_liquidity	H1	0.03787962	64	0.03274576	64
815	snapshot:H1:smc_sweep_up_avwap_level_dist_atr	smc_liquidity	H1	0.02059184	64	0.01644617	64
816	snapshot:H1:smc_sweep_up_avwap_mean_activity_ratio	smc_liquidity	H1	0.09340543	64	0.1339929	64
817	snapshot:H1:smc_sweep_down_avwap_age_bars	smc_liquidity	H1	0.04044208	64	0.03198797	64
818	snapshot:H1:smc_sweep_down_avwap_dist_atr	smc_liquidity	H1	0.04436691	64	0.03930288	64
819	snapshot:H1:smc_sweep_down_avwap_dispersion_atr	smc_liquidity	H1	0.03207881	64	0.0262547	64
820	snapshot:H1:smc_sweep_down_avwap_anchor_close_dist_atr	smc_liquidity	H1	0.01926628	64	0.01736841	64
821	snapshot:H1:smc_sweep_down_avwap_level_dist_atr	smc_liquidity	H1	0.03214547	64	0.03493027	64
822	snapshot:H1:smc_sweep_down_avwap_mean_activity_ratio	smc_liquidity	H1	0.01806148	64	0.01365582	64
823	snapshot:H1:close_return_3_bps	momentum_flow	H1	0.037462	64	0.07216475	64
824	snapshot:H1:close_return_5_bps	momentum_flow	H1	0.05134892	64	0.08122495	64
825	snapshot:H1:close_return_acceleration_1_bps	momentum_flow	H1	0.04257121	64	0.05165219	64
826	snapshot:H1:close_distance_below_high_range_fraction	price_action_candle	H1	0.01837662	64	0.01582983	64
827	snapshot:H1:close_range_observed	price_action_candle	H1	0	0	0	0
828	snapshot:H1:close_distance_from_ema5_bps	trend_ema	H1	0.0251954	64	0.071148	64
829	snapshot:H1:spread_bps	session_regime	H1	0.1133226	64	0.03870679	64
830	snapshot:H1:spread_bps_delta_1	session_regime	H1	0.101461	64	0.04040602	64
831	snapshot:H1:spread_extremes_sum_bps	session_regime	H1	0.03530837	64	0.04393774	64
832	snapshot:H1:quote_range_asymmetry_bps	session_regime	H1	0.01542575	64	0.01918401	64
833	snapshot:H1:chart.local_kama_efficiency_30	trend_ema	H1	0.06994315	64	0.06072698	64
834	snapshot:H1:session_change_flag	session_regime	H1	0.2850898	64	0.2462796	64
835	snapshot:H1:rsi14_z48	momentum_flow	H1	0.06403816	64	0.05322462	64
836	snapshot:H1:macd_line_atr_change_3	trend_ema	H1	0.0237353	64	0.02083668	64
837	snapshot:H1:macd_line_atr_change_5	trend_ema	H1	0.01880051	64	0.01972494	64
838	snapshot:H1:mid_ema50_dist_atr	trend_ema	H1	0.01665842	64	0.02327997	64
839	snapshot:H1:range_z20	vol_compression	H1	0.07683031	64	0.06642987	64
840	snapshot:H1:ema5_20_spread_atr	trend_ema	H1	0.02249066	64	0.03059678	64
841	snapshot:H1:close_position_range20	chart_geometry	H1	0.02219762	64	0.0174693	64
842	snapshot:H1:mid_ema200_dist_atr	trend_ema	H1	0.01866176	64	0.02022385	64
843	snapshot:H1:mid_ema200_distance_change_1_atr	momentum_flow	H1	0.01869781	64	0.01135731	64
844	snapshot:H1:dist_to_R1_atr	smc_liquidity	H1	0.0194945	64	0.0346231	64
845	snapshot:H1:dist_to_R2_atr	smc_liquidity	H1	0.0384368	64	0.04217956	64
846	snapshot:H1:dist_to_S1_atr	smc_liquidity	H1	0.0324861	64	0.05004494	64
847	snapshot:H1:dist_to_S2_atr	smc_liquidity	H1	0.05715956	64	0.0692429	64
848	snapshot:H1:dist_to_m5_hi_atr	smc_liquidity	H1	0.01611273	64	0.01966998	64
849	snapshot:H1:dist_to_m5_lo_atr	smc_liquidity	H1	0.01394879	64	0.01078197	64
850	snapshot:H1:dist_to_m15_hi_atr	smc_liquidity	H1	0.0247919	64	0.02384983	64
851	snapshot:H1:dist_to_m15_lo_atr	smc_liquidity	H1	0.0493951	64	0.04114359	64
852	snapshot:H1:dist_to_h1_hi_atr	smc_liquidity	H1	0.04828632	64	0.05729097	64
853	snapshot:H1:dist_to_h1_lo_atr	smc_liquidity	H1	0.02793408	64	0.06738371	64
854	snapshot:H1:dist_to_h4_hi_atr	smc_liquidity	H1	0.04071687	64	0.07798327	64
855	snapshot:H1:dist_to_h4_lo_atr	smc_liquidity	H1	0.01815338	64	0.02302719	64
856	snapshot:H1:dist_to_d1_hi_atr	smc_liquidity	H1	0.06076279	64	0.09717964	64
857	snapshot:H1:dist_to_d1_lo_atr	smc_liquidity	H1	0.02013509	64	0.0162067	64
858	snapshot:H4:atr_bps_14	vol_compression	H4	0.2538252	64	0.6890627	64
859	snapshot:H4:rsi14_centered	momentum_flow	H4	0.01750029	64	0.02268465	64
860	snapshot:H4:mom_5_atr	momentum_flow	H4	0.02879118	64	0.03784475	64
861	snapshot:H4:mom_20_atr	momentum_flow	H4	0.03415713	64	0.0406706	64
862	snapshot:H4:close_open_atr	price_action_candle	H4	0.01875222	64	0.01997459	64
863	snapshot:H4:ema20_dist_atr	trend_ema	H4	0.03497735	64	0.04268157	64
864	snapshot:H4:ema50_dist_atr	trend_ema	H4	0.02118893	64	0.0332771	64
865	snapshot:H4:ema100_dist_atr	trend_ema	H4	0.02532986	64	0.02466345	64
866	snapshot:H4:ema200_dist_atr	trend_ema	H4	0.02909645	64	0.02098705	64
867	snapshot:H4:ema20_slope_atr	trend_ema	H4	0.03976505	64	0.04353007	64
868	snapshot:H4:ema50_slope_atr	trend_ema	H4	0.01701107	64	0.015265	64
869	snapshot:H4:ema100_slope_atr	trend_ema	H4	0.02366195	64	0.02932583	64
870	snapshot:H4:ema200_slope_atr	trend_ema	H4	0.03558327	64	0.02379518	64
871	snapshot:H4:ema50_200_spread_delta_5_atr	trend_ema	H4	0.02684598	64	0.02459829	64
872	snapshot:H4:ema_stack_aligned_v2	trend_ema	H4	0.0206923	64	0.01971049	64
873	snapshot:H4:vwap_rolling5_dist_atr	session_regime	H4	0.01219435	64	0.01453368	64
874	snapshot:H4:vwap20_dist_atr	session_regime	H4	0.03384397	64	0.03967156	64
875	snapshot:H4:vwap96_dist_atr	session_regime	H4	0.02595724	64	0.0297475	64
876	snapshot:H4:vwap_rolling5_slope_atr	session_regime	H4	0.01405819	64	0.01788397	64
877	snapshot:H4:bb_position	momentum_flow	H4	0.04131696	64	0.0370601	64
878	snapshot:H4:bb_width_atr	vol_compression	H4	0.04381268	64	0.0370247	64
879	snapshot:H4:adx14	trend_ema	H4	0.03851804	64	0.02895705	64
880	snapshot:H4:di_spread_signed	trend_ema	H4	0.02364981	64	0.02584598	64
881	snapshot:H4:trend_state_age_bars	trend_ema	H4	0.08877883	64	0.05215334	64
882	snapshot:H4:vol_z_20	momentum_flow	H4	0.2826736	64	0.2037654	64
883	snapshot:H4:vol_ratio_5_20	momentum_flow	H4	0.09982352	64	0.08631873	64
884	snapshot:H4:vol_pct_96	momentum_flow	H4	0.244026	64	0.1789476	64
885	snapshot:H4:volatility.bars_in_squeeze	vol_compression	H4	0.05621176	64	0.05972555	64
886	snapshot:H4:volatility.squeeze_release_age_bars	vol_compression	H4	0.05957299	64	0.06061986	64
887	snapshot:H4:volatility.bandwidth_rel	vol_compression	H4	0.02970946	64	0.09626653	64
888	snapshot:H4:mtf_candle_raw_body_signed_range	price_action_candle	H4	0.04529344	64	0.04747569	64
889	snapshot:H4:mtf_candle_raw_upper_wick_share	price_action_candle	H4	0.05183242	64	0.05817158	64
890	snapshot:H4:mtf_candle_raw_lower_wick_share	price_action_candle	H4	0.04030838	64	0.0342433	64
891	snapshot:H4:mtf_candle_raw_open_position_previous_range	price_action_candle	H4	0.03909303	64	0.02659905	64
892	snapshot:H4:mtf_candle_raw_close_change_local_geometry	price_action_candle	H4	0.03738661	64	0.04419757	64
893	snapshot:H4:mtf_candle_raw_high_change_local_geometry	price_action_candle	H4	0.0254932	64	0.02410232	64
894	snapshot:H4:mtf_candle_raw_low_change_local_geometry	price_action_candle	H4	0.06222462	64	0.05515863	64
895	snapshot:H4:mtf_candle_raw_body_change_local_geometry	price_action_candle	H4	0.02001554	64	0.02152461	64
896	snapshot:H4:mtf_candle_raw_open_above_previous_high_local_geometry	price_action_candle	H4	0.05924213	64	0.00146978	64
897	snapshot:H4:mtf_candle_raw_open_below_previous_low_local_geometry	price_action_candle	H4	0.0753081	64	0.1007207	64
898	snapshot:H4:mtf_candle_raw_body_overlap_previous_local_geometry	price_action_candle	H4	0.0434637	64	0.04371396	64
899	snapshot:H4:mtf_candle_raw_body_contains_previous_flag	price_action_candle	H4	0.01980296	64	0.02103937	64
900	snapshot:H4:mtf_candle_raw_body_contained_by_previous_flag	price_action_candle	H4	0.06220303	64	0.03920749	64
901	snapshot:H4:mtf_candle_raw_range_contains_previous_flag	price_action_candle	H4	0.06313085	64	0.04709534	64
902	snapshot:H4:mtf_candle_raw_range_contained_by_previous_flag	price_action_candle	H4	0.05924482	64	0.04147079	64
903	snapshot:H4:mtf_candle_raw_bull_body_covers_previous_bear_body_event	price_action_candle	H4	0.04171201	64	0.02271499	64
904	snapshot:H4:mtf_candle_raw_bear_body_covers_previous_bull_body_event	price_action_candle	H4	0.0130073	64	0.01494764	64
905	snapshot:H4:mtf_candle_raw_high_rejection_previous_high_event	price_action_candle	H4	0.069471	64	0.05530349	64
906	snapshot:H4:mtf_candle_raw_low_rejection_previous_low_event	price_action_candle	H4	0.0276055	64	0.02450449	64
907	snapshot:H4:mtf_candle_raw_observed_body_direction_duration_bars	price_action_candle	H4	0.03542662	64	0.0403365	64
908	snapshot:H4:mtf_candle_raw_observed_range_relation_duration_bars	price_action_candle	H4	0.04145913	64	0.0430893	64
909	snapshot:H4:swing_dist_last_swing_high_atr	structure_swing	H4	0.02896297	64	0.02393624	64
910	snapshot:H4:swing_dist_last_swing_low_atr	structure_swing	H4	0.05309791	64	0.05422114	64
911	snapshot:H4:swing_bars_since_swing_high	structure_swing	H4	0.06187157	64	0.05411591	64
912	snapshot:H4:swing_bars_since_swing_low	structure_swing	H4	0.07452427	64	0.0550165	64
913	snapshot:H4:swing_retracement_from_last_impulse	structure_swing	H4	0.05216017	64	0.04495683	64
914	snapshot:H4:swing_impulse_present	structure_swing	H4	0.09980487	64	0.03358741	64
915	snapshot:H4:swing_high_break_event	structure_swing	H4	0.04387834	64	0.03713003	64
916	snapshot:H4:swing_low_break_event	structure_swing	H4	0.01597734	64	0.02739897	64
917	snapshot:H4:swing_high_break_displacement_atr	structure_swing	H4	0.02862545	64	0.01112701	64
918	snapshot:H4:swing_low_break_displacement_atr	structure_swing	H4	0.01425637	64	0.009075692	64
919	snapshot:H4:bars_since_swing_high_break	structure_swing	H4	0.02700979	64	0.03673266	64
920	snapshot:H4:bars_since_swing_low_break	structure_swing	H4	0.02137541	64	0.04266501	64
921	snapshot:H4:swing_high_sequence_delta_atr	structure_swing	H4	0.03482065	64	0.03665166	64
922	snapshot:H4:swing_low_sequence_delta_atr	structure_swing	H4	0.06709692	64	0.07742401	64
923	snapshot:H4:consecutive_higher_lows_count	structure_swing	H4	0.04133303	64	0.03365978	64
924	snapshot:H4:consecutive_lower_highs_count	structure_swing	H4	0.0329093	64	0.04966793	64
925	snapshot:H4:consecutive_higher_highs_count	structure_swing	H4	0.03533791	64	0.02463782	64
926	snapshot:H4:consecutive_lower_lows_count	structure_swing	H4	0.02208042	64	0.03542989	64
927	snapshot:H4:swing_high_level_intact	structure_swing	H4	0.02060559	64	0.02191142	64
928	snapshot:H4:swing_low_level_intact	structure_swing	H4	0.03956266	64	0.05045545	64
929	snapshot:H4:mtf_smc_structure_bias	smc_liquidity	H4	0.02245265	64	0.0263959	64
930	snapshot:H4:mtf_smc_bos_up	smc_liquidity	H4	0.02290958	64	0.01401039	64
931	snapshot:H4:mtf_smc_bos_down	smc_liquidity	H4	0.01942757	64	0.02540459	64
932	snapshot:H4:mtf_smc_choch_up	smc_liquidity	H4	0.0309538	64	0.003908793	64
933	snapshot:H4:mtf_smc_choch_down	smc_liquidity	H4	0.01266687	64	0.003424545	64
934	snapshot:H4:mtf_smc_sweep_up_state	smc_liquidity	H4	0.02424073	64	0.02661469	64
935	snapshot:H4:mtf_smc_sweep_down_state	smc_liquidity	H4	0.02366112	64	0.03158465	64
936	snapshot:H4:mtf_smc_sweep_up_depth_atr	smc_liquidity	H4	0.02234921	64	0.01918433	64
937	snapshot:H4:mtf_smc_sweep_down_depth_atr	smc_liquidity	H4	0.007992598	64	0.01519469	64
938	snapshot:H4:mtf_smc_pivot_envelope_position	smc_liquidity	H4	0.02299957	64	0.01782442	64
939	snapshot:H4:mtf_smc_range_width_atr	smc_liquidity	H4	0.0291788	64	0.02469373	64
940	snapshot:H4:mtf_smc_bos_displacement_atr	smc_liquidity	H4	0.04537656	64	0.01298542	64
941	snapshot:H4:mtf_smc_sweep_up_event	smc_liquidity	H4	0.02606381	64	0.005900589	64
942	snapshot:H4:mtf_smc_sweep_down_event	smc_liquidity	H4	0.004305748	64	0.02880328	64
943	snapshot:H4:mtf_smc_sweep_event_age_bars	smc_liquidity	H4	0.05348467	64	0.04408777	64
944	snapshot:H4:mtf_smc_swing_state=0	smc_liquidity	H4	0.02484362	64	0.02502247	64
945	snapshot:H4:mtf_smc_swing_state=1	smc_liquidity	H4	0.04712616	64	0.03537121	64
946	snapshot:H4:mtf_smc_swing_state=2	smc_liquidity	H4	0.03225539	64	0.02763409	64
947	snapshot:H4:mtf_smc_swing_state=3	smc_liquidity	H4	0.01251953	64	0.01700761	64
948	snapshot:H4:mtf_smc_swing_state=4	smc_liquidity	H4	0	0	0	0
949	snapshot:H4:mtf_smc_sweep_last_event_side	smc_liquidity	H4	0.0517643	64	0.04885064	64
950	snapshot:H4:mtf_geometry_support_dist_atr	chart_geometry	H4	0.0187532	64	0.01712098	64
951	snapshot:H4:mtf_geometry_resistance_dist_atr	chart_geometry	H4	0.07791413	64	0.06409971	64
952	snapshot:H4:mtf_geometry_support_age_bars	chart_geometry	H4	0.07437671	64	0.08032425	64
953	snapshot:H4:mtf_geometry_resistance_age_bars	chart_geometry	H4	0.04187986	64	0.04607417	64
954	snapshot:H4:mtf_geometry_support_rail_slope_atr_per_bar	chart_geometry	H4	0.04478935	64	0.05181173	64
955	snapshot:H4:mtf_geometry_resistance_rail_slope_atr_per_bar	chart_geometry	H4	0.0501419	64	0.04741446	64
956	snapshot:H4:mtf_geometry_range_mid_dist_atr	chart_geometry	H4	0.0212911	64	0.03082162	64
957	snapshot:H4:ema20_50_bull_state	trend_ema	H4	0.02479963	64	0.02850526	64
958	snapshot:H4:ema20_50_cross_up	trend_ema	H4	0.003315823	64	0.003286508	64
959	snapshot:H4:ema20_50_cross_down	trend_ema	H4	0.00467058	64	0.0039149	64
960	snapshot:H4:ema20_50_state_age_bars	trend_ema	H4	0.06170022	64	0.02422463	64
961	snapshot:H4:ema50_200_bull_state	trend_ema	H4	0.02026389	64	0.01770256	64
962	snapshot:H4:ema50_200_cross_up	trend_ema	H4	0.04772804	64	0.001258223	64
963	snapshot:H4:ema50_200_cross_down	trend_ema	H4	0.003722021	64	0.003499637	64
964	snapshot:H4:ema50_200_state_age_bars	trend_ema	H4	0.1138976	64	0.2187652	64
965	snapshot:H4:price_x_ema20_cross_up	trend_ema	H4	0.03653806	64	0.03195895	64
966	snapshot:H4:price_x_ema20_cross_down	trend_ema	H4	0.01236219	64	0.01051383	64
967	snapshot:H4:price_x_ema50_cross_up	trend_ema	H4	0.03434104	64	0.005725579	64
968	snapshot:H4:price_x_ema50_cross_down	trend_ema	H4	0.006198816	64	0.01566463	64
969	snapshot:H4:price_x_ema200_cross_up	trend_ema	H4	0.07992959	64	0.01130683	64
970	snapshot:H4:price_x_ema200_cross_down	trend_ema	H4	0.1012021	64	0.01087018	64
971	snapshot:H4:price_vs_ema20_state_age_bars	trend_ema	H4	0.0919347	64	0.06994724	64
972	snapshot:H4:price_vs_ema50_state_age_bars	trend_ema	H4	0.06152226	64	0.0288689	64
973	snapshot:H4:price_vs_ema200_state_age_bars	trend_ema	H4	0.07248273	64	0.08588412	64
974	snapshot:H4:rsi_extreme_event_age_bars	momentum_flow	H4	0.0199874	64	0.02475482	64
975	snapshot:H4:rsi_extreme_last_event_side	momentum_flow	H4	0.04333418	64	0.04079809	64
976	snapshot:H4:bear_divergence_event	momentum_flow	H4	0.02588535	64	0.009773715	64
977	snapshot:H4:bull_divergence_event	momentum_flow	H4	0.005526474	64	0.03585993	64
978	snapshot:H4:bear_divergence_strength	momentum_flow	H4	0.006959071	64	0.01254023	64
979	snapshot:H4:bull_divergence_strength	momentum_flow	H4	0.002505894	64	0.003026025	64
980	snapshot:H4:divergence_event_age_bars	momentum_flow	H4	0.1573072	64	0.07558175	64
981	snapshot:H4:divergence_last_event_side	momentum_flow	H4	0.01449339	64	0.02171971	64
982	snapshot:H4:hidden_bear_divergence_event	momentum_flow	H4	0.00527997	64	0.005023424	64
983	snapshot:H4:hidden_bull_divergence_event	momentum_flow	H4	0.00352556	64	0.003850926	64
984	snapshot:H4:hidden_bear_divergence_strength	momentum_flow	H4	0.001730813	64	0.001554334	64
985	snapshot:H4:hidden_bull_divergence_strength	momentum_flow	H4	0.001915997	64	0.00203703	64
986	snapshot:H4:macd_line_atr	momentum_flow	H4	0.01885542	64	0.02506772	64
987	snapshot:H4:macd_hist_atr	momentum_flow	H4	0.02019045	64	0.02244874	64
988	snapshot:H4:stoch_k_14	momentum_flow	H4	0.01561461	64	0.0220733	64
989	snapshot:H4:mtf_level_above_dist_atr	smc_liquidity	H4	0.04958566	64	0.04677373	64
990	snapshot:H4:mtf_level_above2_dist_atr	smc_liquidity	H4	0.05680034	64	0.05093154	64
991	snapshot:H4:mtf_level_above2_present	smc_liquidity	H4	0.1083352	64	0.07120234	64
992	snapshot:H4:mtf_level_above_touch_count	smc_liquidity	H4	0.0512602	64	0.04767095	64
993	snapshot:H4:mtf_level_above_recurrence_dist_atr	smc_liquidity	H4	0.04711147	64	0.03025771	64
994	snapshot:H4:mtf_level_above_age_bars	smc_liquidity	H4	0.0302473	64	0.09414342	64
995	snapshot:H4:mtf_level_above_bars_since_touch	smc_liquidity	H4	0.03610522	64	0.01324891	64
996	snapshot:H4:mtf_level_above_mean_reaction_atr	smc_liquidity	H4	0.02310535	64	0.04854979	64
997	snapshot:H4:mtf_level_above_max_reaction_atr	smc_liquidity	H4	0.01478324	64	0.03602103	64
998	snapshot:H4:mtf_level_above_last_reaction_atr	smc_liquidity	H4	0.01705909	64	0.02163606	64
999	snapshot:H4:mtf_level_below_dist_atr	smc_liquidity	H4	0.04761009	64	0.05627465	64
1000	snapshot:H4:mtf_level_below_present	smc_liquidity	H4	0.003128459	64	0.0366468	64
1001	snapshot:H4:mtf_level_below2_dist_atr	smc_liquidity	H4	0.07588782	64	0.06920423	64
1002	snapshot:H4:mtf_level_below2_present	smc_liquidity	H4	0.003000387	64	0.02499683	64
1003	snapshot:H4:mtf_level_below_touch_count	smc_liquidity	H4	0.05376473	64	0.06663669	64
1004	snapshot:H4:mtf_level_below_recurrence_dist_atr	smc_liquidity	H4	0.3329106	64	0.1859701	64
1005	snapshot:H4:mtf_level_below_age_bars	smc_liquidity	H4	0.04176159	64	0.02777911	64
1006	snapshot:H4:mtf_level_below_bars_since_touch	smc_liquidity	H4	0.007367456	64	0.02957719	64
1007	snapshot:H4:mtf_level_below_mean_reaction_atr	smc_liquidity	H4	0.01804652	64	0.0290645	64
1008	snapshot:H4:mtf_level_below_max_reaction_atr	smc_liquidity	H4	0.02786713	64	0.0445086	64
1009	snapshot:H4:mtf_level_below_last_reaction_atr	smc_liquidity	H4	0.04694082	64	0.04559245	64
1010	snapshot:H4:mtf_level_break_up_event	smc_liquidity	H4	0.02257589	64	0.02482635	64
1011	snapshot:H4:mtf_level_break_down_event	smc_liquidity	H4	0.03434291	64	0.06309158	64
1012	snapshot:H4:mtf_level_broken_touch_count	smc_liquidity	H4	0.0292595	64	0.05919646	64
1013	snapshot:H4:mtf_level_bars_since_break_signed	smc_liquidity	H4	0.02080211	64	0.01928453	64
1014	snapshot:H4:mtf_level_retest_hold_signed	smc_liquidity	H4	0.05452739	64	0.06801346	64
1015	snapshot:H4:mtf_level_retest_fail_signed	smc_liquidity	H4	0.01645537	64	0.009995283	64
1016	snapshot:H4:mtf_level_above_pending_retest_dist_atr	smc_liquidity	H4	0.03314582	64	0.02460858	64
1017	snapshot:H4:mtf_level_above_pending_retest_age_bars	smc_liquidity	H4	0.04386676	64	0.03303042	64
1018	snapshot:H4:mtf_level_below_pending_retest_dist_atr	smc_liquidity	H4	0.03932697	64	0.03948233	64
1019	snapshot:H4:mtf_level_below_pending_retest_age_bars	smc_liquidity	H4	0.02309462	64	0.01817235	64
1020	snapshot:H4:mtf_level_round_number_dist_50_atr	smc_liquidity	H4	0.01202634	64	0.006309899	64
1021	snapshot:H4:mtf_level_round_number_dist_100_atr	smc_liquidity	H4	0.01557644	64	0.007453948	64
1022	snapshot:H4:geomline_above_active_count	chart_geometry	H4	0.01695235	64	0.01402832	64
1023	snapshot:H4:geomline_above_dist_atr	chart_geometry	H4	0.0333106	64	0.04960796	64
1024	snapshot:H4:geomline_above_slope_atr_per_bar	chart_geometry	H4	0.03152515	64	0.02797018	64
1025	snapshot:H4:geomline_above_touch_count	chart_geometry	H4	0.0376208	64	0.03560404	64
1026	snapshot:H4:geomline_above_age_bars	chart_geometry	H4	0.01788708	64	0.02189904	64
1027	snapshot:H4:geomline_above_last_touch_age_bars	chart_geometry	H4	0.04211932	64	0.1281318	64
1028	snapshot:H4:geomline_above_max_dev_atr	chart_geometry	H4	0.05632046	64	0.05902644	64
1029	snapshot:H4:geomline_above_anchor_span_bars	chart_geometry	H4	0.05308555	64	0.06021875	64
1030	snapshot:H4:geomline_below_active_count	chart_geometry	H4	0.0239026	64	0.01709307	64
1031	snapshot:H4:geomline_below_dist_atr	chart_geometry	H4	0.03010849	64	0.05352827	64
1032	snapshot:H4:geomline_below_slope_atr_per_bar	chart_geometry	H4	0.0486082	64	0.04617066	64
1033	snapshot:H4:geomline_below_touch_count	chart_geometry	H4	0.03673701	64	0.04469063	64
1034	snapshot:H4:geomline_below_age_bars	chart_geometry	H4	0.02599286	64	0.03991283	64
1035	snapshot:H4:geomline_below_last_touch_age_bars	chart_geometry	H4	0.02496985	64	0.06900842	64
1036	snapshot:H4:geomline_below_max_dev_atr	chart_geometry	H4	0.06598058	64	0.06885255	64
1037	snapshot:H4:geomline_below_anchor_span_bars	chart_geometry	H4	0.04089819	64	0.03545883	64
1038	snapshot:H4:geomline_touch_above	chart_geometry	H4	0.01833174	64	0.01451572	64
1039	snapshot:H4:geomline_touch_below	chart_geometry	H4	0.04719042	64	0.0456579	64
1040	snapshot:H4:geomline_break_up	chart_geometry	H4	0.02706848	64	0.04365561	64
1041	snapshot:H4:geomline_break_down	chart_geometry	H4	0.02223115	64	0.03440583	64
1042	snapshot:H4:geomline_break_line_touch_count	chart_geometry	H4	0.02744943	64	0.02664816	64
1043	snapshot:H4:geomline_break_line_age_bars	chart_geometry	H4	0.03062536	64	0.02895275	64
1044	snapshot:H4:geomline_retest_hold_up	chart_geometry	H4	0.02412282	64	0.03424436	64
1045	snapshot:H4:geomline_retest_fail_up	chart_geometry	H4	0.002810702	64	0.002688305	64
1046	snapshot:H4:geomline_retest_hold_down	chart_geometry	H4	0.04373923	64	0.06276948	64
1047	snapshot:H4:geomline_retest_fail_down	chart_geometry	H4	0.006983928	64	0.1911435	64
1048	snapshot:H4:geomline_bars_since_break_signed	chart_geometry	H4	0.06443323	64	0.06295569	64
1049	snapshot:H4:geomchan_active	chart_geometry	H4	0.03188208	64	0.04399728	64
1050	snapshot:H4:geomchan_width_atr	chart_geometry	H4	0.02666722	64	0.02356042	64
1051	snapshot:H4:geomchan_pos_0_1	chart_geometry	H4	0.02577661	64	0.02205801	64
1052	snapshot:H4:geomchan_slope_atr_per_bar	chart_geometry	H4	0.03471	64	0.03263936	64
1053	snapshot:H4:geomchan_converging	chart_geometry	H4	0.03571206	64	0.03026223	64
1054	snapshot:H4:geomchan_apex_proximity	chart_geometry	H4	0.06037966	64	0.04316096	64
1055	snapshot:H4:atr_z	vol_compression	H4	0.07442741	64	0.06376354	64
1056	snapshot:H4:ret_1	momentum_flow	H4	0.02117927	64	0.04994438	64
1057	snapshot:H4:ret_20	momentum_flow	H4	0.03748052	64	0.07710556	64
1058	snapshot:H4:rvol_20	vol_compression	H4	0.1089273	64	0.2584035	64
1059	snapshot:H4:_v1_pk_sigma20	vol_compression	H4	0.2119491	64	0.5964271	64
1060	snapshot:H4:_v1_bb10_bandwidth_change_3	vol_compression	H4	0.03689007	64	0.05518781	64
1061	snapshot:H4:_v1_ema3_ema6_spread_atr	trend_ema	H4	0.02213837	64	0.0281717	64
1062	snapshot:H4:_v1_range_z	vol_compression	H4	0.1051182	64	0.09886919	64
1063	snapshot:H4:_v1_kurt_r	vol_compression	H4	0.03578523	64	0.01904067	64
1064	snapshot:H4:_v1_tema20_change_3_atr	trend_ema	H4	0.02267435	64	0.02971436	64
1065	snapshot:H4:_v1_bb_squeeze_20_2	vol_compression	H4	0.03105797	64	0.04115225	64
1066	snapshot:H4:_v1_kama30_change_5_atr	trend_ema	H4	0.01743724	64	0.02183538	64
1067	snapshot:H4:chart.foundation_bos_up_event_age_bars	structure_swing	H4	0.0824713	64	0.1539163	64
1068	snapshot:H4:chart.foundation_bos_down_event_age_bars	structure_swing	H4	0.07742705	64	0.03862803	64
1069	snapshot:H4:chart.foundation_choch_event_age_bars	structure_swing	H4	0.1773475	64	0.1341072	64
1070	snapshot:H4:smc_choch	structure_swing	H4	0.01764306	64	0.004324816	64
1071	snapshot:H4:smc_sweep_up_avwap_age_bars	smc_liquidity	H4	0.05411368	64	0.05924033	64
1072	snapshot:H4:smc_sweep_up_avwap_dist_atr	smc_liquidity	H4	0.02518955	64	0.02217365	64
1073	snapshot:H4:smc_sweep_up_avwap_dispersion_atr	smc_liquidity	H4	0.03737157	64	0.03171595	64
1074	snapshot:H4:smc_sweep_up_avwap_anchor_close_dist_atr	smc_liquidity	H4	0.02425636	64	0.02229284	64
1075	snapshot:H4:smc_sweep_up_avwap_level_dist_atr	smc_liquidity	H4	0.03407077	64	0.02380861	64
1076	snapshot:H4:smc_sweep_up_avwap_mean_activity_ratio	smc_liquidity	H4	0.02953432	64	0.01988913	64
1077	snapshot:H4:smc_sweep_down_avwap_age_bars	smc_liquidity	H4	0.1130814	64	0.03642295	64
1078	snapshot:H4:smc_sweep_down_avwap_dist_atr	smc_liquidity	H4	0.04372529	64	0.02530262	64
1079	snapshot:H4:smc_sweep_down_avwap_dispersion_atr	smc_liquidity	H4	0.04078949	64	0.02803967	64
1080	snapshot:H4:smc_sweep_down_avwap_anchor_close_dist_atr	smc_liquidity	H4	0.04746267	64	0.03842702	64
1081	snapshot:H4:smc_sweep_down_avwap_level_dist_atr	smc_liquidity	H4	0.04347089	64	0.02809882	64
1082	snapshot:H4:smc_sweep_down_avwap_mean_activity_ratio	smc_liquidity	H4	0.03003694	64	0.02322203	64
1083	snapshot:H4:close_return_3_bps	momentum_flow	H4	0.02689233	64	0.05539081	64
1084	snapshot:H4:close_return_5_bps	momentum_flow	H4	0.02644111	64	0.06234092	64
1085	snapshot:H4:close_return_acceleration_1_bps	momentum_flow	H4	0.04853018	64	0.08262603	64
1086	snapshot:H4:close_distance_below_high_range_fraction	price_action_candle	H4	0.02158514	64	0.02363136	64
1087	snapshot:H4:close_range_observed	price_action_candle	H4	0	0	0	0
1088	snapshot:H4:close_distance_from_ema5_bps	trend_ema	H4	0.02956507	64	0.06978201	64
1089	snapshot:H4:spread_bps	session_regime	H4	0.07382105	64	0.06072577	64
1090	snapshot:H4:spread_bps_delta_1	session_regime	H4	0.04506046	64	0.07785664	64
1091	snapshot:H4:spread_extremes_sum_bps	session_regime	H4	0.01212193	64	0.01034268	64
1092	snapshot:H4:quote_range_asymmetry_bps	session_regime	H4	0.01331573	64	0.01956633	64
1093	snapshot:H4:chart.local_kama_efficiency_30	trend_ema	H4	0.07191945	64	0.06863166	64
1094	snapshot:H4:session_change_flag	session_regime	H4	0.2097316	64	0.1979234	64
1095	snapshot:H4:rsi14_z48	momentum_flow	H4	0.04576013	64	0.05867326	64
1096	snapshot:H4:macd_line_atr_change_3	trend_ema	H4	0.03080043	64	0.02584696	64
1097	snapshot:H4:macd_line_atr_change_5	trend_ema	H4	0.03269811	64	0.02467776	64
1098	snapshot:H4:mid_ema50_dist_atr	trend_ema	H4	0.04637555	64	0.04115422	64
1099	snapshot:H4:range_z20	vol_compression	H4	0.1071548	64	0.1187211	64
1100	snapshot:H4:ema5_20_spread_atr	trend_ema	H4	0.02474878	64	0.03018025	64
1101	snapshot:H4:close_position_range20	chart_geometry	H4	0.01781109	64	0.01665929	64
1102	snapshot:H4:mid_ema200_dist_atr	trend_ema	H4	0.02103049	64	0.02068928	64
1103	snapshot:H4:mid_ema200_distance_change_1_atr	momentum_flow	H4	0.01651746	64	0.01839068	64
1104	snapshot:H4:dist_to_R1_atr	smc_liquidity	H4	0.02201197	64	0.03632204	64
1105	snapshot:H4:dist_to_R2_atr	smc_liquidity	H4	0.01485103	64	0.01573048	64
1106	snapshot:H4:dist_to_S1_atr	smc_liquidity	H4	0.01300504	64	0.01940348	64
1107	snapshot:H4:dist_to_S2_atr	smc_liquidity	H4	0.01832193	64	0.02259968	64
1108	snapshot:H4:dist_to_m5_hi_atr	smc_liquidity	H4	0.02793679	64	0.06413414	64
1109	snapshot:H4:dist_to_m5_lo_atr	smc_liquidity	H4	0.03464796	64	0.03135562	64
1110	snapshot:H4:dist_to_m15_hi_atr	smc_liquidity	H4	0.008655575	64	0.03225284	64
1111	snapshot:H4:dist_to_m15_lo_atr	smc_liquidity	H4	0.04954688	64	0.05560789	64
1112	snapshot:H4:dist_to_h1_hi_atr	smc_liquidity	H4	0.02403128	64	0.03294112	64
1113	snapshot:H4:dist_to_h1_lo_atr	smc_liquidity	H4	0.04228196	64	0.05081004	64
1114	snapshot:H4:dist_to_h4_hi_atr	smc_liquidity	H4	0.05220923	64	0.07408801	64
1115	snapshot:H4:dist_to_h4_lo_atr	smc_liquidity	H4	0.02798934	64	0.03468397	64
1116	snapshot:H4:dist_to_d1_hi_atr	smc_liquidity	H4	0.03973165	64	0.05819911	64
1117	snapshot:H4:dist_to_d1_lo_atr	smc_liquidity	H4	0.03272833	64	0.02819055	64
1118	snapshot:D1:atr_bps_14	vol_compression	D1	0.08271739	64	0.2331934	64
1119	snapshot:D1:rsi14_centered	momentum_flow	D1	0.06295304	64	0.04885906	64
1120	snapshot:D1:mom_5_atr	momentum_flow	D1	0.02411883	64	0.02813123	64
1121	snapshot:D1:mom_20_atr	momentum_flow	D1	0.06947302	64	0.0576065	64
1122	snapshot:D1:close_open_atr	price_action_candle	D1	0.03048332	64	0.02829128	64
1123	snapshot:D1:ema20_dist_atr	trend_ema	D1	0.0207349	64	0.01974822	64
1124	snapshot:D1:ema50_dist_atr	trend_ema	D1	0.06261498	64	0.04923328	64
1125	snapshot:D1:ema100_dist_atr	trend_ema	D1	0.06069507	64	0.05006584	64
1126	snapshot:D1:ema200_dist_atr	trend_ema	D1	0.05789013	64	0.03760045	64
1127	snapshot:D1:ema20_slope_atr	trend_ema	D1	0.03134	64	0.03008477	64
1128	snapshot:D1:ema50_slope_atr	trend_ema	D1	0.04931459	64	0.0303871	64
1129	snapshot:D1:ema100_slope_atr	trend_ema	D1	0.03561857	64	0.02470168	64
1130	snapshot:D1:ema200_slope_atr	trend_ema	D1	0.05663499	64	0.03651109	64
1131	snapshot:D1:ema50_200_spread_delta_5_atr	trend_ema	D1	0.02639807	64	0.02824715	64
1132	snapshot:D1:ema_stack_aligned_v2	trend_ema	D1	0.02170702	64	0.01606526	64
1133	snapshot:D1:vwap_rolling5_dist_atr	session_regime	D1	0.03724523	64	0.03980933	64
1134	snapshot:D1:vwap20_dist_atr	session_regime	D1	0.01357551	64	0.01702817	64
1135	snapshot:D1:vwap96_dist_atr	session_regime	D1	0.02881717	64	0.02291249	64
1136	snapshot:D1:vwap_rolling5_slope_atr	session_regime	D1	0.03665749	64	0.05407796	64
1137	snapshot:D1:bb_position	momentum_flow	D1	0.04009699	64	0.04098657	64
1138	snapshot:D1:bb_width_atr	vol_compression	D1	0.04124721	64	0.02900018	64
1139	snapshot:D1:adx14	trend_ema	D1	0.08955516	64	0.04734578	64
1140	snapshot:D1:di_spread_signed	trend_ema	D1	0.04816465	64	0.04399941	64
1141	snapshot:D1:trend_state_age_bars	trend_ema	D1	0.02252032	64	0.03748245	64
1142	snapshot:D1:vol_z_20	momentum_flow	D1	0.1037106	64	0.08094801	64
1143	snapshot:D1:vol_ratio_5_20	momentum_flow	D1	0.04930173	64	0.05009755	64
1144	snapshot:D1:vol_pct_96	momentum_flow	D1	0.0204687	64	0.0220743	64
1145	snapshot:D1:volatility.bars_in_squeeze	vol_compression	D1	0.02619287	64	0.03112064	64
1146	snapshot:D1:volatility.squeeze_release_age_bars	vol_compression	D1	0.02334001	64	0.03383627	64
1147	snapshot:D1:volatility.bandwidth_rel	vol_compression	D1	0.1505644	64	0.2811483	64
1148	snapshot:D1:mtf_candle_raw_body_signed_range	price_action_candle	D1	0.01967953	64	0.01727391	64
1149	snapshot:D1:mtf_candle_raw_upper_wick_share	price_action_candle	D1	0.07876893	64	0.06553423	64
1150	snapshot:D1:mtf_candle_raw_lower_wick_share	price_action_candle	D1	0.02739716	64	0.02942488	64
1151	snapshot:D1:mtf_candle_raw_open_position_previous_range	price_action_candle	D1	0.08204547	64	0.1056954	64
1152	snapshot:D1:mtf_candle_raw_close_change_local_geometry	price_action_candle	D1	0.02369692	64	0.02226225	64
1153	snapshot:D1:mtf_candle_raw_high_change_local_geometry	price_action_candle	D1	0.02817737	64	0.02578511	64
1154	snapshot:D1:mtf_candle_raw_low_change_local_geometry	price_action_candle	D1	0.06527002	64	0.07694183	64
1155	snapshot:D1:mtf_candle_raw_body_change_local_geometry	price_action_candle	D1	0.0391075	64	0.03245993	64
1156	snapshot:D1:mtf_candle_raw_open_above_previous_high_local_geometry	price_action_candle	D1	0.02219474	64	0.08756735	64
1157	snapshot:D1:mtf_candle_raw_open_below_previous_low_local_geometry	price_action_candle	D1	0.001379178	64	0.2290288	64
1158	snapshot:D1:mtf_candle_raw_body_overlap_previous_local_geometry	price_action_candle	D1	0.04554342	64	0.06516189	64
1159	snapshot:D1:mtf_candle_raw_body_contains_previous_flag	price_action_candle	D1	0.03487574	64	0.04681463	64
1160	snapshot:D1:mtf_candle_raw_body_contained_by_previous_flag	price_action_candle	D1	0.02146445	64	0.0180102	64
1161	snapshot:D1:mtf_candle_raw_range_contains_previous_flag	price_action_candle	D1	0.03645485	64	0.0397021	64
1162	snapshot:D1:mtf_candle_raw_range_contained_by_previous_flag	price_action_candle	D1	0.05032823	64	0.05774646	64
1163	snapshot:D1:mtf_candle_raw_bull_body_covers_previous_bear_body_event	price_action_candle	D1	0.01638622	64	0.01450408	64
1164	snapshot:D1:mtf_candle_raw_bear_body_covers_previous_bull_body_event	price_action_candle	D1	0.02585807	64	0.02838672	64
1165	snapshot:D1:mtf_candle_raw_high_rejection_previous_high_event	price_action_candle	D1	0.02133745	64	0.0296502	64
1166	snapshot:D1:mtf_candle_raw_low_rejection_previous_low_event	price_action_candle	D1	0.02129949	64	0.01842479	64
1167	snapshot:D1:mtf_candle_raw_observed_body_direction_duration_bars	price_action_candle	D1	0.04156011	64	0.03827389	64
1168	snapshot:D1:mtf_candle_raw_observed_range_relation_duration_bars	price_action_candle	D1	0.05183884	64	0.05597113	64
1169	snapshot:D1:swing_dist_last_swing_high_atr	structure_swing	D1	0.02428261	64	0.02501365	64
1170	snapshot:D1:swing_dist_last_swing_low_atr	structure_swing	D1	0.03183078	64	0.02531024	64
1171	snapshot:D1:swing_bars_since_swing_high	structure_swing	D1	0.0438379	64	0.03118029	64
1172	snapshot:D1:swing_bars_since_swing_low	structure_swing	D1	0.07962424	64	0.0461843	64
1173	snapshot:D1:swing_retracement_from_last_impulse	structure_swing	D1	0.04047325	64	0.06429741	64
1174	snapshot:D1:swing_impulse_present	structure_swing	D1	0.01615195	64	0.03966862	64
1175	snapshot:D1:swing_high_break_event	structure_swing	D1	0.1212158	64	0.07354056	64
1176	snapshot:D1:swing_low_break_event	structure_swing	D1	0.02420926	64	0.03067197	64
1177	snapshot:D1:swing_high_break_displacement_atr	structure_swing	D1	0.09648758	64	0.03524887	64
1178	snapshot:D1:swing_low_break_displacement_atr	structure_swing	D1	0.01349182	64	0.03058183	64
1179	snapshot:D1:bars_since_swing_high_break	structure_swing	D1	0.02031107	64	0.02010848	64
1180	snapshot:D1:bars_since_swing_low_break	structure_swing	D1	0.125817	64	0.1381401	64
1181	snapshot:D1:swing_high_sequence_delta_atr	structure_swing	D1	0.02768966	64	0.02413482	64
1182	snapshot:D1:swing_low_sequence_delta_atr	structure_swing	D1	0.05210774	64	0.08978361	64
1183	snapshot:D1:consecutive_higher_lows_count	structure_swing	D1	0.1370052	64	0.1484357	64
1184	snapshot:D1:consecutive_lower_highs_count	structure_swing	D1	0.04885956	64	0.0494046	64
1185	snapshot:D1:consecutive_higher_highs_count	structure_swing	D1	0.1151909	64	0.09445065	64
1186	snapshot:D1:consecutive_lower_lows_count	structure_swing	D1	0.06094329	64	0.07603586	64
1187	snapshot:D1:swing_high_level_intact	structure_swing	D1	0.0263837	64	0.01885752	64
1188	snapshot:D1:swing_low_level_intact	structure_swing	D1	0.02105163	64	0.03729625	64
1189	snapshot:D1:mtf_smc_structure_bias	smc_liquidity	D1	0.09591417	64	0.09733707	64
1190	snapshot:D1:mtf_smc_bos_up	smc_liquidity	D1	0.1690041	64	0.01898959	64
1191	snapshot:D1:mtf_smc_bos_down	smc_liquidity	D1	0.01536799	64	0.0293462	64
1192	snapshot:D1:mtf_smc_choch_up	smc_liquidity	D1	0.01899686	64	0.004148588	64
1193	snapshot:D1:mtf_smc_choch_down	smc_liquidity	D1	0.03296243	64	0.02224524	64
1194	snapshot:D1:mtf_smc_sweep_up_state	smc_liquidity	D1	0.0736967	64	0.06393113	64
1195	snapshot:D1:mtf_smc_sweep_down_state	smc_liquidity	D1	0.003939605	64	0.02885913	64
1196	snapshot:D1:mtf_smc_sweep_up_depth_atr	smc_liquidity	D1	0.0184438	64	0.01416563	64
1197	snapshot:D1:mtf_smc_sweep_down_depth_atr	smc_liquidity	D1	0.003496707	64	0.02704204	64
1198	snapshot:D1:mtf_smc_pivot_envelope_position	smc_liquidity	D1	0.01915004	64	0.02606939	64
1199	snapshot:D1:mtf_smc_range_width_atr	smc_liquidity	D1	0.04392281	64	0.0257513	64
1200	snapshot:D1:mtf_smc_bos_displacement_atr	smc_liquidity	D1	0.04663394	64	0.009583037	64
1201	snapshot:D1:mtf_smc_sweep_up_event	smc_liquidity	D1	0.06372215	64	0.04296686	64
1202	snapshot:D1:mtf_smc_sweep_down_event	smc_liquidity	D1	0.005123308	64	0.02965292	64
1203	snapshot:D1:mtf_smc_sweep_event_age_bars	smc_liquidity	D1	0.01703963	64	0.01049897	64
1204	snapshot:D1:mtf_smc_swing_state=0	smc_liquidity	D1	0.1146562	64	0.1012975	64
1205	snapshot:D1:mtf_smc_swing_state=1	smc_liquidity	D1	0.01695804	64	0.01669381	64
1206	snapshot:D1:mtf_smc_swing_state=2	smc_liquidity	D1	0.07542581	64	0.08584952	64
1207	snapshot:D1:mtf_smc_swing_state=3	smc_liquidity	D1	0.0331554	64	0.05928351	64
1208	snapshot:D1:mtf_smc_swing_state=4	smc_liquidity	D1	0	0	0	0
1209	snapshot:D1:mtf_smc_sweep_last_event_side	smc_liquidity	D1	0.02653807	64	0.02241196	64
1210	snapshot:D1:mtf_geometry_support_dist_atr	chart_geometry	D1	0.03403219	64	0.02427324	64
1211	snapshot:D1:mtf_geometry_resistance_dist_atr	chart_geometry	D1	0.06601589	64	0.05295736	64
1212	snapshot:D1:mtf_geometry_support_age_bars	chart_geometry	D1	0.07207518	64	0.02402396	64
1213	snapshot:D1:mtf_geometry_resistance_age_bars	chart_geometry	D1	0.03758258	64	0.04140987	64
1214	snapshot:D1:mtf_geometry_support_rail_slope_atr_per_bar	chart_geometry	D1	0.05756492	64	0.1063098	64
1215	snapshot:D1:mtf_geometry_resistance_rail_slope_atr_per_bar	chart_geometry	D1	0.1131898	64	0.1002489	64
1216	snapshot:D1:mtf_geometry_range_mid_dist_atr	chart_geometry	D1	0.05771246	64	0.03546382	64
1217	snapshot:D1:ema20_50_bull_state	trend_ema	D1	0.02413274	64	0.02433337	64
1218	snapshot:D1:ema20_50_cross_up	trend_ema	D1	0.008664863	64	0.001504034	64
1219	snapshot:D1:ema20_50_cross_down	trend_ema	D1	0.003595227	64	0.00362424	64
1220	snapshot:D1:ema20_50_state_age_bars	trend_ema	D1	0.05264739	64	0.09339472	64
1221	snapshot:D1:ema50_200_bull_state	trend_ema	D1	0.01924664	64	0.01994465	64
1222	snapshot:D1:ema50_200_cross_up	trend_ema	D1	0.001542994	64	0.001455154	64
1223	snapshot:D1:ema50_200_cross_down	trend_ema	D1	0.001654091	64	0.001754225	64
1224	snapshot:D1:ema50_200_state_age_bars	trend_ema	D1	0.09837006	64	0.1387616	64
1225	snapshot:D1:price_x_ema20_cross_up	trend_ema	D1	0.03796003	64	0.04820247	64
1226	snapshot:D1:price_x_ema20_cross_down	trend_ema	D1	0.05616962	64	0.07605678	64
1227	snapshot:D1:price_x_ema50_cross_up	trend_ema	D1	0.01394299	64	0.03868963	64
1228	snapshot:D1:price_x_ema50_cross_down	trend_ema	D1	0.01616143	64	0.01338854	64
1229	snapshot:D1:price_x_ema200_cross_up	trend_ema	D1	0.006718017	64	0.005356256	64
1230	snapshot:D1:price_x_ema200_cross_down	trend_ema	D1	0.003514902	64	0.003289156	64
1231	snapshot:D1:price_vs_ema20_state_age_bars	trend_ema	D1	0.07081549	64	0.03949789	64
1232	snapshot:D1:price_vs_ema50_state_age_bars	trend_ema	D1	0.048481	64	0.06236343	64
1233	snapshot:D1:price_vs_ema200_state_age_bars	trend_ema	D1	0.2933246	64	0.4039851	64
1234	snapshot:D1:rsi_extreme_event_age_bars	momentum_flow	D1	0.06215245	64	0.03808136	64
1235	snapshot:D1:rsi_extreme_last_event_side	momentum_flow	D1	0.01195333	64	0.02241314	64
1236	snapshot:D1:bear_divergence_event	momentum_flow	D1	0.005551911	64	0.005705621	64
1237	snapshot:D1:bull_divergence_event	momentum_flow	D1	0.006154881	64	0.0487257	64
1238	snapshot:D1:bear_divergence_strength	momentum_flow	D1	0.002036723	64	0.001832279	64
1239	snapshot:D1:bull_divergence_strength	momentum_flow	D1	0.002726114	64	0.02159831	64
1240	snapshot:D1:divergence_event_age_bars	momentum_flow	D1	0.08727494	64	0.2484367	64
1241	snapshot:D1:divergence_last_event_side	momentum_flow	D1	0.0533198	64	0.05297245	64
1242	snapshot:D1:hidden_bear_divergence_event	momentum_flow	D1	0.004630542	64	0.004322031	64
1243	snapshot:D1:hidden_bull_divergence_event	momentum_flow	D1	0.003905062	64	0.01614662	64
1244	snapshot:D1:hidden_bear_divergence_strength	momentum_flow	D1	0.001471479	64	0.00170606	64
1245	snapshot:D1:hidden_bull_divergence_strength	momentum_flow	D1	0.004980553	64	0.01177871	64
1246	snapshot:D1:macd_line_atr	momentum_flow	D1	0.06859731	64	0.05042894	64
1247	snapshot:D1:macd_hist_atr	momentum_flow	D1	0.03606596	64	0.02914736	64
1248	snapshot:D1:stoch_k_14	momentum_flow	D1	0.01946837	64	0.01492559	64
1249	snapshot:D1:mtf_level_above_dist_atr	smc_liquidity	D1	0.01827477	64	0.01605711	64
1250	snapshot:D1:mtf_level_above2_dist_atr	smc_liquidity	D1	0.0368617	64	0.03627922	64
1251	snapshot:D1:mtf_level_above2_present	smc_liquidity	D1	0.1147112	64	0.09539218	64
1252	snapshot:D1:mtf_level_above_touch_count	smc_liquidity	D1	0.06686155	64	0.07127521	64
1253	snapshot:D1:mtf_level_above_recurrence_dist_atr	smc_liquidity	D1	0.09738033	64	0.1087932	64
1254	snapshot:D1:mtf_level_above_age_bars	smc_liquidity	D1	0.05988477	64	0.08808173	64
1255	snapshot:D1:mtf_level_above_bars_since_touch	smc_liquidity	D1	0.01995349	64	0.01279042	64
1256	snapshot:D1:mtf_level_above_mean_reaction_atr	smc_liquidity	D1	0.04440082	64	0.07249891	64
1257	snapshot:D1:mtf_level_above_max_reaction_atr	smc_liquidity	D1	0.02589845	64	0.05567655	64
1258	snapshot:D1:mtf_level_above_last_reaction_atr	smc_liquidity	D1	0.02782338	64	0.03644038	64
1259	snapshot:D1:mtf_level_below_dist_atr	smc_liquidity	D1	0.09940634	64	0.0450303	64
1260	snapshot:D1:mtf_level_below_present	smc_liquidity	D1	0.008053012	64	0.0293483	64
1261	snapshot:D1:mtf_level_below2_dist_atr	smc_liquidity	D1	0.07773857	64	0.03449344	64
1262	snapshot:D1:mtf_level_below2_present	smc_liquidity	D1	0.01557531	64	0.04074498	64
1263	snapshot:D1:mtf_level_below_touch_count	smc_liquidity	D1	0.01425051	64	0.0153294	64
1264	snapshot:D1:mtf_level_below_recurrence_dist_atr	smc_liquidity	D1	0.1674395	64	0.1135796	64
1265	snapshot:D1:mtf_level_below_age_bars	smc_liquidity	D1	0.01823641	64	0.01922242	64
1266	snapshot:D1:mtf_level_below_bars_since_touch	smc_liquidity	D1	0.01156081	64	0.01237185	64
1267	snapshot:D1:mtf_level_below_mean_reaction_atr	smc_liquidity	D1	0.0271859	64	0.08867869	64
1268	snapshot:D1:mtf_level_below_max_reaction_atr	smc_liquidity	D1	0.03271609	64	0.08341357	64
1269	snapshot:D1:mtf_level_below_last_reaction_atr	smc_liquidity	D1	0.0444923	64	0.1554221	64
1270	snapshot:D1:mtf_level_break_up_event	smc_liquidity	D1	0.09428315	64	0.04183799	64
1271	snapshot:D1:mtf_level_break_down_event	smc_liquidity	D1	0.01359714	64	0.03144428	64
1272	snapshot:D1:mtf_level_broken_touch_count	smc_liquidity	D1	0.03872667	64	0.07845245	64
1273	snapshot:D1:mtf_level_bars_since_break_signed	smc_liquidity	D1	0.05464062	64	0.06563184	64
1274	snapshot:D1:mtf_level_retest_hold_signed	smc_liquidity	D1	0.0347752	64	0.02987842	64
1275	snapshot:D1:mtf_level_retest_fail_signed	smc_liquidity	D1	0.0213311	64	0.04746677	64
1276	snapshot:D1:mtf_level_above_pending_retest_dist_atr	smc_liquidity	D1	0.02098764	64	0.01762461	64
1277	snapshot:D1:mtf_level_above_pending_retest_age_bars	smc_liquidity	D1	0.03633019	64	0.02970933	64
1278	snapshot:D1:mtf_level_below_pending_retest_dist_atr	smc_liquidity	D1	0.1111312	64	0.1050847	64
1279	snapshot:D1:mtf_level_below_pending_retest_age_bars	smc_liquidity	D1	0.06740973	64	0.09442117	64
1280	snapshot:D1:mtf_level_round_number_dist_50_atr	smc_liquidity	D1	0.0149332	64	0.007225735	64
1281	snapshot:D1:mtf_level_round_number_dist_100_atr	smc_liquidity	D1	0.01969156	64	0.008412883	64
1282	snapshot:D1:geomline_above_active_count	chart_geometry	D1	0.03671423	64	0.03426453	64
1283	snapshot:D1:geomline_above_dist_atr	chart_geometry	D1	0.1228342	64	0.03094208	64
1284	snapshot:D1:geomline_above_slope_atr_per_bar	chart_geometry	D1	0.0977871	64	0.05394416	64
1285	snapshot:D1:geomline_above_touch_count	chart_geometry	D1	0.01308148	64	0.01955694	64
1286	snapshot:D1:geomline_above_age_bars	chart_geometry	D1	0.01186039	64	0.02275598	64
1287	snapshot:D1:geomline_above_last_touch_age_bars	chart_geometry	D1	0.2090797	64	0.08171197	64
1288	snapshot:D1:geomline_above_max_dev_atr	chart_geometry	D1	0.03124358	64	0.03642772	64
1289	snapshot:D1:geomline_above_anchor_span_bars	chart_geometry	D1	0.03614038	64	0.04386089	64
1290	snapshot:D1:geomline_below_active_count	chart_geometry	D1	0.07568019	64	0.07604633	64
1291	snapshot:D1:geomline_below_dist_atr	chart_geometry	D1	0.06393237	64	0.1425033	64
1292	snapshot:D1:geomline_below_slope_atr_per_bar	chart_geometry	D1	0.07821495	64	0.06380593	64
1293	snapshot:D1:geomline_below_touch_count	chart_geometry	D1	0.01592945	64	0.01697994	64
1294	snapshot:D1:geomline_below_age_bars	chart_geometry	D1	0.01650093	64	0.01362579	64
1295	snapshot:D1:geomline_below_last_touch_age_bars	chart_geometry	D1	0.005305518	64	0.003903281	64
1296	snapshot:D1:geomline_below_max_dev_atr	chart_geometry	D1	0.05380982	64	0.03770933	64
1297	snapshot:D1:geomline_below_anchor_span_bars	chart_geometry	D1	0.02580787	64	0.02753499	64
1298	snapshot:D1:geomline_touch_above	chart_geometry	D1	0.01970563	64	0.01870159	64
1299	snapshot:D1:geomline_touch_below	chart_geometry	D1	0.03122655	64	0.03075612	64
1300	snapshot:D1:geomline_break_up	chart_geometry	D1	0.02194534	64	0.0202297	64
1301	snapshot:D1:geomline_break_down	chart_geometry	D1	0.02293102	64	0.02894239	64
1302	snapshot:D1:geomline_break_line_touch_count	chart_geometry	D1	0.02291164	64	0.02752902	64
1303	snapshot:D1:geomline_break_line_age_bars	chart_geometry	D1	0.02338893	64	0.02636833	64
1304	snapshot:D1:geomline_retest_hold_up	chart_geometry	D1	0.05467903	64	0.06442347	64
1305	snapshot:D1:geomline_retest_fail_up	chart_geometry	D1	0.02516091	64	0.002630219	64
1306	snapshot:D1:geomline_retest_hold_down	chart_geometry	D1	0.03819533	64	0.0511863	64
1307	snapshot:D1:geomline_retest_fail_down	chart_geometry	D1	0.02260783	64	0.003313467	64
1308	snapshot:D1:geomline_bars_since_break_signed	chart_geometry	D1	0.02854965	64	0.08283039	64
1309	snapshot:D1:geomchan_active	chart_geometry	D1	0.02142587	64	0.02567624	64
1310	snapshot:D1:geomchan_width_atr	chart_geometry	D1	0.01944613	64	0.01890237	64
1311	snapshot:D1:geomchan_pos_0_1	chart_geometry	D1	0.02763918	64	0.02125133	64
1312	snapshot:D1:geomchan_slope_atr_per_bar	chart_geometry	D1	0.05516309	64	0.0655088	64
1313	snapshot:D1:geomchan_converging	chart_geometry	D1	0.01964333	64	0.02055534	64
1314	snapshot:D1:geomchan_apex_proximity	chart_geometry	D1	0.008798381	64	0.008185984	64
1315	snapshot:D1:atr_z	vol_compression	D1	0.07299744	64	0.06418245	64
1316	snapshot:D1:ret_1	momentum_flow	D1	0.02782535	64	0.04730658	64
1317	snapshot:D1:ret_20	momentum_flow	D1	0.06243778	64	0.09763344	64
1318	snapshot:D1:rvol_20	vol_compression	D1	0.08851058	64	0.1773049	64
1319	snapshot:D1:_v1_pk_sigma20	vol_compression	D1	0.07037015	64	0.2093864	64
1320	snapshot:D1:_v1_bb10_bandwidth_change_3	vol_compression	D1	0.03671371	64	0.0609081	64
1321	snapshot:D1:_v1_ema3_ema6_spread_atr	trend_ema	D1	0.01839161	64	0.02597432	64
1322	snapshot:D1:_v1_range_z	vol_compression	D1	0.06786145	64	0.04930831	64
1323	snapshot:D1:_v1_kurt_r	vol_compression	D1	0.07351716	64	0.127618	64
1324	snapshot:D1:_v1_tema20_change_3_atr	trend_ema	D1	0.03415211	64	0.0376682	64
1325	snapshot:D1:_v1_bb_squeeze_20_2	vol_compression	D1	0.1453613	64	0.1160145	64
1326	snapshot:D1:_v1_kama30_change_5_atr	trend_ema	D1	0.06679459	64	0.05557898	64
1327	snapshot:D1:chart.foundation_bos_up_event_age_bars	structure_swing	D1	0.02943909	64	0.06020878	64
1328	snapshot:D1:chart.foundation_bos_down_event_age_bars	structure_swing	D1	0.09689732	64	0.1627134	64
1329	snapshot:D1:chart.foundation_choch_event_age_bars	structure_swing	D1	0.03234922	64	0.07101117	64
1330	snapshot:D1:smc_choch	structure_swing	D1	0.02997753	64	0.01731217	64
1331	snapshot:D1:smc_sweep_up_avwap_age_bars	smc_liquidity	D1	0.01369915	64	0.01179189	64
1332	snapshot:D1:smc_sweep_up_avwap_dist_atr	smc_liquidity	D1	0.05312544	64	0.02984407	64
1333	snapshot:D1:smc_sweep_up_avwap_dispersion_atr	smc_liquidity	D1	0.02434728	64	0.01180784	64
1334	snapshot:D1:smc_sweep_up_avwap_anchor_close_dist_atr	smc_liquidity	D1	0.040532	64	0.0229182	64
1335	snapshot:D1:smc_sweep_up_avwap_level_dist_atr	smc_liquidity	D1	0.07793636	64	0.05263262	64
1336	snapshot:D1:smc_sweep_up_avwap_mean_activity_ratio	smc_liquidity	D1	0.009103251	64	0.00443031	64
1337	snapshot:D1:smc_sweep_down_avwap_age_bars	smc_liquidity	D1	0.1308178	64	0.0559766	64
1338	snapshot:D1:smc_sweep_down_avwap_dist_atr	smc_liquidity	D1	0.09268965	64	0.04591608	64
1339	snapshot:D1:smc_sweep_down_avwap_dispersion_atr	smc_liquidity	D1	0.06883115	64	0.03465473	64
1340	snapshot:D1:smc_sweep_down_avwap_anchor_close_dist_atr	smc_liquidity	D1	0.03954922	64	0.03546209	64
1341	snapshot:D1:smc_sweep_down_avwap_level_dist_atr	smc_liquidity	D1	0.09394422	64	0.05875406	64
1342	snapshot:D1:smc_sweep_down_avwap_mean_activity_ratio	smc_liquidity	D1	0.01367906	64	0.01751133	64
1343	snapshot:D1:close_return_3_bps	momentum_flow	D1	0.02272844	64	0.04332797	64
1344	snapshot:D1:close_return_5_bps	momentum_flow	D1	0.03709489	64	0.05776023	64
1345	snapshot:D1:close_return_acceleration_1_bps	momentum_flow	D1	0.04692097	64	0.09227587	64
1346	snapshot:D1:close_distance_below_high_range_fraction	price_action_candle	D1	0.02264176	64	0.01960296	64
1347	snapshot:D1:close_range_observed	price_action_candle	D1	0	0	0	0
1348	snapshot:D1:close_distance_from_ema5_bps	trend_ema	D1	0.03795819	64	0.06727453	64
1349	snapshot:D1:spread_bps	session_regime	D1	0.05032209	64	0.04374393	64
1350	snapshot:D1:spread_bps_delta_1	session_regime	D1	0.01889748	64	0.02701344	64
1351	snapshot:D1:spread_extremes_sum_bps	session_regime	D1	0.0494109	64	0.0485973	64
1352	snapshot:D1:quote_range_asymmetry_bps	session_regime	D1	0.02585704	64	0.01605775	64
1353	snapshot:D1:chart.local_kama_efficiency_30	trend_ema	D1	0.1994996	64	0.125114	64
1354	snapshot:D1:session_change_flag	session_regime	D1	0	0	0	0
1355	snapshot:D1:rsi14_z48	momentum_flow	D1	0.04338537	64	0.03170573	64
1356	snapshot:D1:macd_line_atr_change_3	trend_ema	D1	0.03347889	64	0.04383753	64
1357	snapshot:D1:macd_line_atr_change_5	trend_ema	D1	0.07807028	64	0.08187205	64
1358	snapshot:D1:mid_ema50_dist_atr	trend_ema	D1	0.03861553	64	0.03082396	64
1359	snapshot:D1:range_z20	vol_compression	D1	0.0296172	64	0.01997016	64
1360	snapshot:D1:ema5_20_spread_atr	trend_ema	D1	0.04170916	64	0.02804437	64
1361	snapshot:D1:close_position_range20	chart_geometry	D1	0.02169523	64	0.01781096	64
1362	snapshot:D1:mid_ema200_dist_atr	trend_ema	D1	0.04160444	64	0.02934371	64
1363	snapshot:D1:mid_ema200_distance_change_1_atr	momentum_flow	D1	0.05786494	64	0.05922719	64
1364	snapshot:D1:dist_to_R1_atr	smc_liquidity	D1	0.02606139	64	0.03330402	64
1365	snapshot:D1:dist_to_R2_atr	smc_liquidity	D1	0.03575523	64	0.03444622	64
1366	snapshot:D1:dist_to_S1_atr	smc_liquidity	D1	0.03261232	64	0.02955066	64
1367	snapshot:D1:dist_to_S2_atr	smc_liquidity	D1	0.04066915	64	0.04128866	64
1368	snapshot:D1:dist_to_m5_hi_atr	smc_liquidity	D1	0.03580216	64	0.03749149	64
1369	snapshot:D1:dist_to_m5_lo_atr	smc_liquidity	D1	0.04425475	64	0.02654266	64
1370	snapshot:D1:dist_to_m15_hi_atr	smc_liquidity	D1	0.03991008	64	0.02915563	64
1371	snapshot:D1:dist_to_m15_lo_atr	smc_liquidity	D1	0.04551428	64	0.03933912	64
1372	snapshot:D1:dist_to_h1_hi_atr	smc_liquidity	D1	0.02678086	64	0.04462367	64
1373	snapshot:D1:dist_to_h1_lo_atr	smc_liquidity	D1	0.04085657	64	0.04126134	64
1374	snapshot:D1:dist_to_h4_hi_atr	smc_liquidity	D1	0.03590865	64	0.07997987	64
1375	snapshot:D1:dist_to_h4_lo_atr	smc_liquidity	D1	0.1123759	64	0.255483	64
1376	snapshot:D1:dist_to_d1_hi_atr	smc_liquidity	D1	0.06495747	64	0.07695878	64
1377	snapshot:D1:dist_to_d1_lo_atr	smc_liquidity	D1	0.04208115	64	0.03879208	64
1378	history:signal:atr_z	vol_compression	M5	0.1209403	64	0.1175172	64
1379	history:signal:ret_1	momentum_flow	M5	0.02419227	64	0.04538274	64
1380	history:signal:ret_20	momentum_flow	M5	0.01889544	64	0.0375823	64
1381	history:signal:rvol_20	vol_compression	M5	0.1398003	64	0.2970298	64
1382	history:signal:ema20_slope_atr	trend_ema	M5	0.01692582	64	0.02210259	64
1383	history:signal:_v1_pk_sigma20	vol_compression	M5	0.1428019	64	0.3334116	64
1384	history:signal:_v1_ema3_ema6_spread_atr	trend_ema	M5	0.02064303	64	0.02765235	64
1385	history:signal:_v1_range_z	vol_compression	M5	0.09795247	64	0.07847266	64
1386	history:signal:_v1_kama30_change_5_atr	trend_ema	M5	0.02565544	64	0.02666262	64
1387	history:signal:_v1_tema20_change_3_atr	trend_ema	M5	0.02404809	64	0.03133889	64
1388	history:signal:_v1_bb_squeeze_20_2	vol_compression	M5	0.1066242	64	0.1069801	64
1389	history:signal:_v1_bb10_bandwidth_change_3	vol_compression	M5	0.1015696	64	0.2037072	64
1390	history:signal:_v1_kurt_r	vol_compression	M5	0.03468816	64	0.04230404	64
1391	history:signal:smc_swing_state=0	structure_swing	M5	0.02818843	64	0.0297345	64
1392	history:signal:smc_swing_state=1	structure_swing	M5	0.0360139	64	0.03237229	64
1393	history:signal:smc_swing_state=2	structure_swing	M5	0.0260256	64	0.03328408	64
1394	history:signal:smc_swing_state=3	structure_swing	M5	0.02424589	64	0.03681028	64
1395	history:signal:smc_swing_state=4	structure_swing	M5	0.03042744	64	0.02057063	64
1396	history:signal:smc_bos_up	structure_swing	M5	0.03674982	64	0.03570065	64
1397	history:signal:smc_bos_down	structure_swing	M5	0.02311223	64	0.02167244	64
1398	history:signal:smc_choch	structure_swing	M5	0.03157593	64	0.02041429	64
1399	history:signal:smc_sweep_up_state	smc_liquidity	M5	0.08830625	64	0.08301073	64
1400	history:signal:smc_sweep_down_state	smc_liquidity	M5	0.03565275	64	0.02797053	64
1401	history:signal:smc_sweep_event_age_bars	smc_liquidity	M5	0.03540436	64	0.07035526	64
1402	history:signal:smc_pivot_envelope_position	smc_liquidity	M5	0.01876358	64	0.02047249	64
1403	history:signal:smc_pivot_envelope_width_atr	smc_liquidity	M5	0.02958524	64	0.02458722	64
1404	history:signal:vol_z_20	momentum_flow	M5	0.1112681	64	0.0805181	64
1405	history:signal:vol_ratio_5_20	momentum_flow	M5	0.0847594	64	0.06530478	64
1406	history:signal:vol_pct_96	momentum_flow	M5	0.1660063	64	0.1194728	64
1407	history:signal:chart.foundation_bos_up_event_age_bars	structure_swing	M5	0.01747742	64	0.04467698	64
1408	history:signal:chart.foundation_bos_down_event_age_bars	structure_swing	M5	0.02588538	64	0.02240768	64
1409	history:signal:chart.foundation_choch_event_age_bars	structure_swing	M5	0.02782236	64	0.01942484	64
1410	history:signal:ctx_cont.m15_ema5_20_spread_atr_canon_v2	trend_ema	M15	0.01433253	64	0.018283	64
1411	history:signal:ctx_cont._v1h1_ema_diff	trend_ema	H1	0.03639787	64	0.03422214	64
1412	history:signal:ctx_cont._v1h4_ema_diff	trend_ema	H4	0.02369553	64	0.02436283	64
1413	history:signal:ctx_cont.d1_ema_slope_20_canon_v2	trend_ema	D1	0.03436257	64	0.02930478	64
1414	history:signal:candle.raw_body_signed_range	price_action_candle	M5	0.05247662	64	0.05153391	64
1415	history:signal:candle.raw_upper_wick_share	price_action_candle	M5	0.0359418	64	0.03849145	64
1416	history:signal:candle.raw_lower_wick_share	price_action_candle	M5	0.0409755	64	0.04587844	64
1417	history:signal:candle.raw_open_position_previous_range	price_action_candle	M5	0.0205877	64	0.02837227	64
1418	history:signal:candle.raw_close_change_local_geometry	price_action_candle	M5	0.04685136	64	0.0487813	64
1419	history:signal:candle.raw_high_change_local_geometry	price_action_candle	M5	0.04741628	64	0.04896069	64
1420	history:signal:candle.raw_low_change_local_geometry	price_action_candle	M5	0.06476723	64	0.07029075	64
1421	history:signal:candle.raw_body_change_local_geometry	price_action_candle	M5	0.04656913	64	0.03433607	64
1422	history:signal:candle.raw_open_above_previous_high_local_geometry	price_action_candle	M5	0.08504088	64	0.07181614	64
1423	history:signal:candle.raw_open_below_previous_low_local_geometry	price_action_candle	M5	0.08758214	64	0.09433128	64
1424	history:signal:candle.raw_body_overlap_previous_local_geometry	price_action_candle	M5	0.023107	64	0.01912295	64
1425	history:signal:candle.raw_body_contains_previous_flag	price_action_candle	M5	0.03115641	64	0.03135551	64
1426	history:signal:candle.raw_body_contained_by_previous_flag	price_action_candle	M5	0.03360979	64	0.03281607	64
1427	history:signal:candle.raw_range_contains_previous_flag	price_action_candle	M5	0.05367144	64	0.05161682	64
1428	history:signal:candle.raw_range_contained_by_previous_flag	price_action_candle	M5	0.0459858	64	0.0438658	64
1429	history:signal:candle.raw_bull_body_covers_previous_bear_body_event	price_action_candle	M5	0.0708772	64	0.0467214	64
1430	history:signal:candle.raw_bear_body_covers_previous_bull_body_event	price_action_candle	M5	0.02341182	64	0.02225326	64
1431	history:signal:candle.raw_high_rejection_previous_high_event	price_action_candle	M5	0.06317076	64	0.08699127	64
1432	history:signal:candle.raw_low_rejection_previous_low_event	price_action_candle	M5	0.03537279	64	0.02986154	64
1433	history:signal:candle.raw_observed_body_direction_duration_bars	price_action_candle	M5	0.0335984	64	0.03133373	64
1434	history:signal:candle.raw_observed_range_relation_duration_bars	price_action_candle	M5	0.06395996	64	0.03916579	64
1435	history:signal:chart.local_ema50_200_bull_state	trend_ema	M5	0.03102073	64	0.03466417	64
1436	history:signal:chart.local_ema50_200_cross_up	trend_ema	M5	0.04275602	64	0.04749248	64
1437	history:signal:chart.local_ema50_200_cross_down	trend_ema	M5	0.04458364	64	0.06599655	64
1438	history:signal:chart.local_price_vs_ema50_atr	trend_ema	M5	0.03321394	64	0.04210396	64
1439	history:signal:chart.local_price_vs_ema200_atr	trend_ema	M5	0.05194578	64	0.05710549	64
1440	history:signal:chart.local_ema50_slope_atr	trend_ema	M5	0.02542669	64	0.03546694	64
1441	history:signal:chart.local_ema200_slope_atr	trend_ema	M5	0.02299317	64	0.02786052	64
1442	history:signal:chart.local_ema50_200_spread_delta_5_atr	trend_ema	M5	0.01977098	64	0.01822109	64
1443	history:signal:chart.local_kama_efficiency_30	trend_ema	M5	0.05313264	64	0.05280851	64
1444	history:signal:chart.local_ema50_200_state_age_bars	trend_ema	M5	0.01802489	64	0.02346551	64
1445	history:signal:chart.local_price_vs_ema50_state_age_bars	trend_ema	M5	0.03839987	64	0.03162342	64
1446	history:signal:chart.local_price_vs_ema200_state_age_bars	trend_ema	M5	0.02308303	64	0.03080383	64
1447	history:signal:chart.local_price_x_ema50_cross_up	trend_ema	M5	0.02200777	64	0.02485869	64
1448	history:signal:chart.local_price_x_ema50_cross_down	trend_ema	M5	0.02662982	64	0.0249836	64
1449	history:signal:chart.local_price_x_ema200_cross_up	trend_ema	M5	0.03282471	64	0.02896966	64
1450	history:signal:chart.local_price_x_ema200_cross_down	trend_ema	M5	0.06850161	64	0.08746106	64
1451	history:signal:level_above_dist_atr	smc_liquidity	M5	0.0451012	64	0.03853699	64
1452	history:signal:level_above2_dist_atr	smc_liquidity	M5	0.05467912	64	0.046087	64
1453	history:signal:level_above2_present	smc_liquidity	M5	0.0261678	64	0.01860431	64
1454	history:signal:level_above_touch_count	smc_liquidity	M5	0.06820994	64	0.06497274	64
1455	history:signal:level_above_recurrence_dist_atr	smc_liquidity	M5	0.05031127	64	0.03083867	64
1456	history:signal:level_above_age_bars	smc_liquidity	M5	0.03031018	64	0.06483923	64
1457	history:signal:level_above_bars_since_touch	smc_liquidity	M5	0.04476071	64	0.08881782	64
1458	history:signal:level_above_mean_reaction_atr	smc_liquidity	M5	0.02743507	64	0.04957269	64
1459	history:signal:level_above_max_reaction_atr	smc_liquidity	M5	0.05128491	64	0.08968949	64
1460	history:signal:level_above_last_reaction_atr	smc_liquidity	M5	0.05281008	64	0.03672063	64
1461	history:signal:level_below_dist_atr	smc_liquidity	M5	0.03207371	64	0.0242974	64
1462	history:signal:level_below_present	smc_liquidity	M5	0.01580068	64	0.08538246	64
1463	history:signal:level_below2_dist_atr	smc_liquidity	M5	0.03892329	64	0.04721958	64
1464	history:signal:level_below2_present	smc_liquidity	M5	0.01145211	64	0.06944344	64
1465	history:signal:level_below_touch_count	smc_liquidity	M5	0.07221077	64	0.1060221	64
1466	history:signal:level_below_recurrence_dist_atr	smc_liquidity	M5	0.05834691	64	0.02425791	64
1467	history:signal:level_below_age_bars	smc_liquidity	M5	0.046159	64	0.06721436	64
1468	history:signal:level_below_bars_since_touch	smc_liquidity	M5	0.01235426	64	0.007942817	64
1469	history:signal:level_below_mean_reaction_atr	smc_liquidity	M5	0.03070117	64	0.05239493	64
1470	history:signal:level_below_max_reaction_atr	smc_liquidity	M5	0.02585362	64	0.04190109	64
1471	history:signal:level_below_last_reaction_atr	smc_liquidity	M5	0.0418112	64	0.04093149	64
1472	history:signal:level_break_up_event	smc_liquidity	M5	0.0873393	64	0.0884426	64
1473	history:signal:level_break_down_event	smc_liquidity	M5	0.02276549	64	0.02279401	64
1474	history:signal:level_broken_touch_count	smc_liquidity	M5	0.1447516	64	0.12423	64
1475	history:signal:level_bars_since_break_signed	smc_liquidity	M5	0.05845708	64	0.05307744	64
1476	history:signal:level_retest_hold_signed	smc_liquidity	M5	0.03685355	64	0.03043088	64
1477	history:signal:level_retest_fail_signed	smc_liquidity	M5	0.0689709	64	0.06268048	64
1478	history:signal:level_above_pending_retest_dist_atr	smc_liquidity	M5	0.02892456	64	0.03697384	64
1479	history:signal:level_above_pending_retest_age_bars	smc_liquidity	M5	0.01619773	64	0.02776493	64
1480	history:signal:level_below_pending_retest_dist_atr	smc_liquidity	M5	0.02814067	64	0.02745751	64
1481	history:signal:level_below_pending_retest_age_bars	smc_liquidity	M5	0.05380984	64	0.04088742	64
1482	history:signal:level_round_number_dist_50_atr	smc_liquidity	M5	0.01183639	64	0.003646957	64
1483	history:signal:level_round_number_dist_100_atr	smc_liquidity	M5	0.01271046	64	0.004978354	64
1484	history:signal:chart.geomline_above_active_count	chart_geometry	M5	0.03246737	64	0.02274725	64
1485	history:signal:chart.geomline_above_dist_atr	chart_geometry	M5	0.0126465	64	0.007306183	64
1486	history:signal:chart.geomline_above_slope_atr_per_bar	chart_geometry	M5	0.02631333	64	0.02210962	64
1487	history:signal:chart.geomline_above_touch_count	chart_geometry	M5	0.05703704	64	0.05355012	64
1488	history:signal:chart.geomline_above_age_bars	chart_geometry	M5	0.02145434	64	0.02363202	64
1489	history:signal:chart.geomline_above_last_touch_age_bars	chart_geometry	M5	0.04866244	64	0.03941411	64
1490	history:signal:chart.geomline_above_max_dev_atr	chart_geometry	M5	0.02595041	64	0.02277309	64
1491	history:signal:chart.geomline_above_anchor_span_bars	chart_geometry	M5	0.03311945	64	0.03195856	64
1492	history:signal:chart.geomline_below_active_count	chart_geometry	M5	0.0414754	64	0.02707472	64
1493	history:signal:chart.geomline_below_dist_atr	chart_geometry	M5	0.01322789	64	0.01384767	64
1494	history:signal:chart.geomline_below_slope_atr_per_bar	chart_geometry	M5	0.05149752	64	0.0596396	64
1495	history:signal:chart.geomline_below_touch_count	chart_geometry	M5	0.04861031	64	0.04317262	64
1496	history:signal:chart.geomline_below_age_bars	chart_geometry	M5	0.04005551	64	0.03314295	64
1497	history:signal:chart.geomline_below_last_touch_age_bars	chart_geometry	M5	0.04672148	64	0.05130428	64
1498	history:signal:chart.geomline_below_max_dev_atr	chart_geometry	M5	0.01573832	64	0.01840491	64
1499	history:signal:chart.geomline_below_anchor_span_bars	chart_geometry	M5	0.04730998	64	0.06539303	64
1500	history:signal:chart.geomline_touch_above	chart_geometry	M5	0.04306334	64	0.03906813	64
1501	history:signal:chart.geomline_touch_below	chart_geometry	M5	0.0570027	64	0.04898336	64
1502	history:signal:chart.geomline_break_up	chart_geometry	M5	0.02673509	64	0.024906	64
1503	history:signal:chart.geomline_break_down	chart_geometry	M5	0.03562522	64	0.03205684	64
1504	history:signal:chart.geomline_break_line_touch_count	chart_geometry	M5	0.03781663	64	0.04316275	64
1505	history:signal:chart.geomline_break_line_age_bars	chart_geometry	M5	0.03196211	64	0.02392276	64
1506	history:signal:chart.geomline_retest_hold_up	chart_geometry	M5	0.04345982	64	0.05751522	64
1507	history:signal:chart.geomline_retest_fail_up	chart_geometry	M5	0.1073145	64	0.09758647	64
1508	history:signal:chart.geomline_retest_hold_down	chart_geometry	M5	0.03290531	64	0.02646927	64
1509	history:signal:chart.geomline_retest_fail_down	chart_geometry	M5	0.03721982	64	0.03515643	64
1510	history:signal:chart.geomline_bars_since_break_signed	chart_geometry	M5	0.031174	64	0.02736566	64
1511	history:signal:chart.geomchan_active	chart_geometry	M5	0.05247124	64	0.03082355	64
1512	history:signal:chart.geomchan_width_atr	chart_geometry	M5	0.03799486	64	0.02594351	64
1513	history:signal:chart.geomchan_pos_0_1	chart_geometry	M5	0.03709555	64	0.03146692	64
1514	history:signal:chart.geomchan_slope_atr_per_bar	chart_geometry	M5	0.0220667	64	0.02835196	64
1515	history:signal:chart.geomchan_converging	chart_geometry	M5	0.04374954	64	0.04673051	64
1516	history:signal:chart.geomchan_apex_proximity	chart_geometry	M5	0.05550259	64	0.06252718	64
1517	history:signal:swing_high_break_event	structure_swing	M5	0.02947772	64	0.03027271	64
1518	history:signal:swing_low_break_event	structure_swing	M5	0.01164042	64	0.01043053	64
1519	history:signal:swing_high_break_displacement_atr	structure_swing	M5	0.05866255	64	0.05175295	64
1520	history:signal:swing_low_break_displacement_atr	structure_swing	M5	0.03513406	64	0.03428503	64
1521	history:signal:bars_since_swing_high_break	structure_swing	M5	0.02199475	64	0.02478992	64
1522	history:signal:bars_since_swing_low_break	structure_swing	M5	0.02220746	64	0.01914598	64
1523	history:signal:swing_high_sequence_delta_atr	structure_swing	M5	0.01922737	64	0.02115507	64
1524	history:signal:swing_low_sequence_delta_atr	structure_swing	M5	0.02415783	64	0.03299288	64
1525	history:signal:consecutive_higher_lows_count	structure_swing	M5	0.0262163	64	0.02096412	64
1526	history:signal:consecutive_lower_highs_count	structure_swing	M5	0.01844734	64	0.01988374	64
1527	history:signal:consecutive_higher_highs_count	structure_swing	M5	0.08234361	64	0.04942562	64
1528	history:signal:consecutive_lower_lows_count	structure_swing	M5	0.03152507	64	0.02198537	64
1529	history:signal:swing_high_level_intact	structure_swing	M5	0.01563559	64	0.01862457	64
1530	history:signal:swing_low_level_intact	structure_swing	M5	0.01813623	64	0.02120642	64
1531	history:signal:rsi_extreme_event_age_bars	momentum_flow	M5	0.03787283	64	0.02482508	64
1532	history:signal:rsi_extreme_last_event_side	momentum_flow	M5	0.02351234	64	0.02843655	64
1533	history:signal:bear_divergence_event	momentum_flow	M5	0.02696474	64	0.03019836	64
1534	history:signal:bull_divergence_event	momentum_flow	M5	0.02662087	64	0.01928449	64
1535	history:signal:bear_divergence_strength	momentum_flow	M5	0.04273757	64	0.03058499	64
1536	history:signal:bull_divergence_strength	momentum_flow	M5	0.01057646	64	0.009198731	64
1537	history:signal:divergence_event_age_bars	momentum_flow	M5	0.05034403	64	0.05146334	64
1538	history:signal:divergence_last_event_side	momentum_flow	M5	0.03616193	64	0.03402106	64
1539	history:signal:hidden_bear_divergence_event	momentum_flow	M5	0.01822222	64	0.02147263	64
1540	history:signal:hidden_bull_divergence_event	momentum_flow	M5	0.03014976	64	0.02660806	64
1541	history:signal:hidden_bear_divergence_strength	momentum_flow	M5	0.03178598	64	0.03496054	64
1542	history:signal:hidden_bull_divergence_strength	momentum_flow	M5	0.03317661	64	0.01268401	64
1543	history:signal:macd_line_atr	momentum_flow	M5	0.02265342	64	0.0295603	64
1544	history:signal:macd_hist_atr	momentum_flow	M5	0.01811354	64	0.01315134	64
1545	history:signal:stoch_k_14	momentum_flow	M5	0.01482907	64	0.02033658	64
1546	history:signal:rsi14_centered	momentum_flow	M5	0.03001394	64	0.03673187	64
1547	history:signal:mom_5_atr	momentum_flow	M5	0.02671379	64	0.03425423	64
1548	history:signal:mom_20_atr	momentum_flow	M5	0.01914245	64	0.02491457	64
1549	history:signal:smc_bos_displacement_atr	structure_swing	M5	0.02797113	64	0.02507369	64
1550	history:signal:smc_sweep_up_depth_atr	smc_liquidity	M5	0.1118414	64	0.1055086	64
1551	history:signal:smc_sweep_down_depth_atr	smc_liquidity	M5	0.02313246	64	0.0293922	64
1552	history:signal:smc_sweep_up_event	smc_liquidity	M5	0.09858535	64	0.09328453	64
1553	history:signal:smc_sweep_down_event	smc_liquidity	M5	0.03609619	64	0.03022302	64
1554	history:signal:smc_choch_up	structure_swing	M5	0.03100523	64	0.02639635	64
1555	history:signal:smc_choch_down	structure_swing	M5	0.0412569	64	0.04523024	64
1556	history:signal:smc_sweep_last_event_side	smc_liquidity	M5	0.06437462	64	0.06739265	64
1557	history:signal:smc_sweep_up_avwap_age_bars	smc_liquidity	M5	0.07959934	64	0.07467551	64
1558	history:signal:smc_sweep_up_avwap_dist_atr	smc_liquidity	M5	0.03458289	64	0.03157459	64
1559	history:signal:smc_sweep_up_avwap_dispersion_atr	smc_liquidity	M5	0.106474	64	0.09189395	64
1560	history:signal:smc_sweep_up_avwap_anchor_close_dist_atr	smc_liquidity	M5	0.03786736	64	0.03639879	64
1561	history:signal:smc_sweep_up_avwap_level_dist_atr	smc_liquidity	M5	0.02021499	64	0.01817799	64
1562	history:signal:smc_sweep_up_avwap_mean_activity_ratio	smc_liquidity	M5	0.03271555	64	0.02520586	64
1563	history:signal:smc_sweep_down_avwap_age_bars	smc_liquidity	M5	0.02052925	64	0.02731031	64
1564	history:signal:smc_sweep_down_avwap_dist_atr	smc_liquidity	M5	0.02681622	64	0.02591212	64
1565	history:signal:smc_sweep_down_avwap_dispersion_atr	smc_liquidity	M5	0.02205831	64	0.02155306	64
1566	history:signal:smc_sweep_down_avwap_anchor_close_dist_atr	smc_liquidity	M5	0.009513472	64	0.01828507	64
1567	history:signal:smc_sweep_down_avwap_level_dist_atr	smc_liquidity	M5	0.01308147	64	0.02922807	64
1568	history:signal:smc_sweep_down_avwap_mean_activity_ratio	smc_liquidity	M5	0.02440326	64	0.01674465	64
1569	history:signal:volatility.bars_in_squeeze	vol_compression	M5	0.02258618	64	0.02612457	64
1570	history:signal:volatility.squeeze_release_age_bars	vol_compression	M5	0.0350445	64	0.1160254	64
1571	history:signal:volatility.bandwidth_rel	vol_compression	M5	0.1282719	64	0.2463761	64
1572	history:signal:ctx_cont.atr_bps	vol_compression	M5	0.1253931	64	0.3206023	64
1573	history:signal:ctx_cont.spread_bps	session_regime	M5	0.03890288	64	0.03916607	64
1574	history:signal:ctx_cont.D1_dist_from_ema200_atr	trend_ema	D1	0.0543999	64	0.03050323	64
1575	history:signal:ctx_cont.close_return_3_bps	momentum_flow	M5	0.02513949	64	0.04812789	64
1576	history:signal:ctx_cont.close_return_5_bps	momentum_flow	M5	0.0327707	64	0.05418583	64
1577	history:signal:ctx_cont.close_return_acceleration_1_bps	momentum_flow	M5	0.05506265	64	0.09029303	64
1578	history:signal:ctx_cont.close_distance_below_high_range_fraction	price_action_candle	M5	0.04433593	64	0.04173957	64
1579	history:signal:ctx_cont.close_range_observed	price_action_candle	M5	0.006090438	64	0.005675319	64
1580	history:signal:ctx_cont.close_distance_from_ema5_bps	trend_ema	M5	0.02477053	64	0.04375605	64
1581	history:signal:ctx_cont.spread_bps_delta_1	session_regime	M5	0.05350786	64	0.02315791	64
1582	history:signal:ctx_cont.spread_extremes_sum_bps	session_regime	M5	0.03770701	64	0.04002132	64
1583	history:signal:ctx_cont.quote_range_asymmetry_bps	session_regime	M5	0.0455001	64	0.05693288	64
1584	history:signal:ctx_cont.dist_last_swing_high_atr	structure_swing	M5	0.02491056	64	0.03243583	64
1585	history:signal:ctx_cont.dist_last_swing_low_atr	structure_swing	M5	0.03312163	64	0.02786102	64
1586	history:signal:ctx_cont.bars_since_swing_high	structure_swing	M5	0.02439161	64	0.02738972	64
1587	history:signal:ctx_cont.bars_since_swing_low	structure_swing	M5	0.031507	64	0.02568626	64
1588	history:signal:ctx_cont.retracement_from_last_impulse	structure_swing	M5	0.01503421	64	0.3283262	64
1589	history:signal:ctx_cont.swing_impulse_present	structure_swing	M5	0.02661656	64	0.03014879	64
1590	history:signal:ctx_cont.minutes_since_session_open	session_regime	M5	0.3621294	64	0.3642264	64
1591	history:signal:ctx_cont.session_change_flag	session_regime	M5	0.1449801	64	0.1412871	64
1592	history:signal:ctx_cont._v1h1_atr_bps	vol_compression	H1	0.2369813	64	0.6012508	64
1593	history:signal:ctx_cont._v1h1_rsi14_z	momentum_flow	H1	0.04285101	64	0.04297375	64
1594	history:signal:ctx_cont._v1h1_slope3	trend_ema	H1	0.03647489	64	0.03894757	64
1595	history:signal:ctx_cont._v1h1_slope5	trend_ema	H1	0.02475068	64	0.02324507	64
1596	history:signal:ctx_cont._v1h4_atr_bps	vol_compression	H4	0.3067982	64	0.8258845	64
1597	history:signal:ctx_cont._v1h4_rsi14_z	momentum_flow	H4	0.03234963	64	0.03940225	64
1598	history:signal:ctx_cont._v1h4_slope3	trend_ema	H4	0.02897952	64	0.02906609	64
1599	history:signal:ctx_cont._v1h4_slope5	trend_ema	H4	0.02527953	64	0.02265665	64
1600	history:signal:ctx_cont.d1_atr14_bps_canon_v2	vol_compression	D1	0.1910864	64	0.5413484	64
1601	history:signal:ctx_cont.d1_rsi14_canon_v2	momentum_flow	D1	0.02472071	64	0.02067033	64
1602	history:signal:ctx_cont.d1_range_z_20_canon_v2	vol_compression	D1	0.06131141	64	0.06226189	64
1603	history:signal:ctx_cont.d1_close_pct_in_20day_range_canon_v2	chart_geometry	D1	0.03354588	64	0.02561023	64
1604	history:signal:ctx_cont.d1_change_5_bps_canon_v2	momentum_flow	D1	0.04077541	64	0.06046221	64
1605	history:signal:ctx_cont.m15_rsi14_canon_v2	momentum_flow	M15	0.03161645	64	0.03737156	64
1606	history:signal:ctx_cont.m15_range_z_20_canon_v2	vol_compression	M15	0.09302643	64	0.07481081	64
1607	history:signal:ctx_cont.m5_rsi14_canon_v2	momentum_flow	M5	0.02702605	64	0.03963245	64
1608	history:signal:ctx_cont.h1_rsi14_canon_v2	momentum_flow	H1	0.02226203	64	0.02138199	64
1609	history:signal:ctx_cont.h4_rsi14_canon_v2	momentum_flow	H4	0.02673486	64	0.03432996	64
1610	history:signal:ctx_cont.h4_mid_ema50_dist_atr_canon_v2	trend_ema	H4	0.04362148	64	0.03597292	64
1611	history:signal:ctx_cont.hour_sin	session_regime	M5	0.3030534	64	0.278059	64
1612	history:signal:ctx_cont.hour_cos	session_regime	M5	0.3296624	64	0.3157274	64
1613	history:signal:ctx_cont.dow_sin	session_regime	M5	0.2352923	64	0.2251782	64
1614	history:signal:ctx_cont.dist_to_R1_atr	smc_liquidity	M5	0.04778996	64	0.04982677	64
1615	history:signal:ctx_cont.dist_to_R2_atr	smc_liquidity	M5	0.05162515	64	0.04779739	64
1616	history:signal:ctx_cont.dist_to_S1_atr	smc_liquidity	M5	0.02323868	64	0.03256224	64
1617	history:signal:ctx_cont.dist_to_S2_atr	smc_liquidity	M5	0.04659153	64	0.05822516	64
1618	history:signal:ctx_cont.dist_to_m5_hi_atr	smc_liquidity	M5	0.01572242	64	0.02286324	64
1619	history:signal:ctx_cont.dist_to_m5_lo_atr	smc_liquidity	M5	0.03354049	64	0.04294133	64
1620	history:signal:ctx_cont.dist_to_m15_hi_atr	smc_liquidity	M5	0.0189635	64	0.0310873	64
1621	history:signal:ctx_cont.dist_to_m15_lo_atr	smc_liquidity	M5	0.03536898	64	0.02974736	64
1622	history:signal:ctx_cont.dist_to_h1_hi_atr	smc_liquidity	M5	0.02807696	64	0.03355119	64
1623	history:signal:ctx_cont.dist_to_h1_lo_atr	smc_liquidity	M5	0.02169416	64	0.01371475	64
1624	history:signal:ctx_cont.dist_to_h4_hi_atr	smc_liquidity	M5	0.03522519	64	0.05276923	64
1625	history:signal:ctx_cont.dist_to_h4_lo_atr	smc_liquidity	M5	0.06641913	64	0.03474674	64
1626	history:signal:ctx_cont.dist_to_d1_hi_atr	smc_liquidity	M5	0.04083715	64	0.04532801	64
1627	history:signal:ctx_cont.dist_to_d1_lo_atr	smc_liquidity	M5	0.02538745	64	0.01550145	64
1628	history:signal:ctx_cont.m15_trend_state_age_bars_v2	trend_ema	M15	0.03655324	64	0.04379921	64
1629	history:signal:ctx_cont.h1_trend_state_age_bars_v2	trend_ema	H1	0.06169982	64	0.06122513	64
1630	history:signal:ctx_cont.h4_trend_state_age_bars_v2	trend_ema	H4	0.1545412	64	0.07708466	64
1631	history:signal:ctx_cont.d1_trend_state_age_bars_v2	trend_ema	D1	0.04646668	64	0.08045997	64
1632	history:signal:ctx_cont.m5_trend_state_age_bars_v2	trend_ema	M5	0.03439239	64	0.01634964	64
1633	history:signal:ctx_cont.m15_ema_stack_aligned_v2	trend_ema	M15	0.02316298	64	0.02087919	64
1634	history:signal:ctx_cont.h1_ema_stack_aligned_v2	trend_ema	H1	0.03282763	64	0.02819998	64
1635	history:signal:ctx_cont.h4_ema_stack_aligned_v2	trend_ema	H4	0.03202306	64	0.02979598	64
1636	history:signal:ctx_cont.d1_ema_stack_aligned_v2	trend_ema	D1	0.03182593	64	0.0234415	64
1637	history:signal:ctx_cont.m5_ema_stack_aligned_v2	trend_ema	M5	0.01392274	64	0.01474358	64
1638	history:signal:ctx_cont.d1_dist_change_1bar_atr_v4	momentum_flow	D1	0.05999103	64	0.082308	64
1639	history:signal:ctx_cont.XAU_USD_logret_1D	session_regime	D1	0.02693143	64	0.04514775	64
1640	history:signal:ctx_cont.XAU_USD_logret_5D	session_regime	D1	0.04101834	64	0.0699771	64
1641	history:signal:ctx_cont.XAU_USD_logret_20D	session_regime	D1	0.04069052	64	0.05406224	64
1642	history:signal:ctx_cont.XAU_USD_rv_20D	session_regime	D1	0.07406587	64	0.1656308	64
1643	history:ctx_cat:session_id=0	session_regime	M5	0.2903759	64	0.2952355	64
1644	history:ctx_cat:session_id=1	session_regime	M5	0.3000599	64	0.2254316	64
1645	history:ctx_cat:session_id=2	session_regime	M5	0.4663623	64	0.4828055	64
1646	history:ctx_cat:session_id=3	session_regime	M5	0.2261037	64	0.1686688	64
1647	history:M5:atr_bps_14	vol_compression	M5	0.1682603	64	0.3761393	64
1648	history:M5:rsi14_centered	momentum_flow	M5	0.02477002	64	0.02047301	64
1649	history:M5:mom_5_atr	momentum_flow	M5	0.02451002	64	0.01833672	64
1650	history:M5:mom_20_atr	momentum_flow	M5	0.03142199	64	0.03060163	64
1651	history:M5:close_open_atr	price_action_candle	M5	0.02969176	64	0.03070904	64
1652	history:M5:ema20_dist_atr	trend_ema	M5	0.01513126	64	0.0150567	64
1653	history:M5:ema50_dist_atr	trend_ema	M5	0.02564658	64	0.02858077	64
1654	history:M5:ema100_dist_atr	trend_ema	M5	0.02053398	64	0.0164441	64
1655	history:M5:ema200_dist_atr	trend_ema	M5	0.01330409	64	0.01616611	64
1656	history:M5:ema20_slope_atr	trend_ema	M5	0.0153935	64	0.01854298	64
1657	history:M5:ema50_slope_atr	trend_ema	M5	0.02273356	64	0.02764551	64
1658	history:M5:ema100_slope_atr	trend_ema	M5	0.01996837	64	0.02666728	64
1659	history:M5:ema200_slope_atr	trend_ema	M5	0.03584474	64	0.04746856	64
1660	history:M5:ema50_200_spread_delta_5_atr	trend_ema	M5	0.02157039	64	0.0199322	64
1661	history:M5:ema_stack_aligned_v2	trend_ema	M5	0.03425593	64	0.03893918	64
1662	history:M5:vwap_rolling5_dist_atr	session_regime	M5	0.01778986	64	0.01325264	64
1663	history:M5:vwap20_dist_atr	session_regime	M5	0.0259092	64	0.02398909	64
1664	history:M5:vwap96_dist_atr	session_regime	M5	0.04376096	64	0.05419187	64
1665	history:M5:vwap_rolling5_slope_atr	session_regime	M5	0.02376058	64	0.02211037	64
1666	history:M5:bb_position	momentum_flow	M5	0.02905735	64	0.03453365	64
1667	history:M5:bb_width_atr	vol_compression	M5	0.04843203	64	0.0506913	64
1668	history:M5:adx14	trend_ema	M5	0.06694157	64	0.08657306	64
1669	history:M5:di_spread_signed	trend_ema	M5	0.0236641	64	0.03107669	64
1670	history:M5:trend_state_age_bars	trend_ema	M5	0.02177142	64	0.0302755	64
1671	history:M5:vol_z_20	momentum_flow	M5	0.1543295	64	0.1486858	64
1672	history:M5:vol_ratio_5_20	momentum_flow	M5	0.06185171	64	0.06948909	64
1673	history:M5:vol_pct_96	momentum_flow	M5	0.186798	64	0.1747802	64
1674	history:M5:volatility.bars_in_squeeze	vol_compression	M5	0.0415806	64	0.03982969	64
1675	history:M5:volatility.squeeze_release_age_bars	vol_compression	M5	0.04790037	64	0.1255549	64
1676	history:M5:volatility.bandwidth_rel	vol_compression	M5	0.1113435	64	0.1900337	64
1677	history:M5:mtf_candle_raw_body_signed_range	price_action_candle	M5	0.03308967	64	0.03024869	64
1678	history:M5:mtf_candle_raw_upper_wick_share	price_action_candle	M5	0.04380765	64	0.05263694	64
1679	history:M5:mtf_candle_raw_lower_wick_share	price_action_candle	M5	0.02418309	64	0.01982153	64
1680	history:M5:mtf_candle_raw_open_position_previous_range	price_action_candle	M5	0.01947841	64	0.02770915	64
1681	history:M5:mtf_candle_raw_close_change_local_geometry	price_action_candle	M5	0.06861581	64	0.06009673	64
1682	history:M5:mtf_candle_raw_high_change_local_geometry	price_action_candle	M5	0.02312277	64	0.02108502	64
1683	history:M5:mtf_candle_raw_low_change_local_geometry	price_action_candle	M5	0.04264169	64	0.04355271	64
1684	history:M5:mtf_candle_raw_body_change_local_geometry	price_action_candle	M5	0.07197305	64	0.05850247	64
1685	history:M5:mtf_candle_raw_open_above_previous_high_local_geometry	price_action_candle	M5	0.05301575	64	0.06807322	64
1686	history:M5:mtf_candle_raw_open_below_previous_low_local_geometry	price_action_candle	M5	0.02892326	64	0.05020106	64
1687	history:M5:mtf_candle_raw_body_overlap_previous_local_geometry	price_action_candle	M5	0.03181822	64	0.02192776	64
1688	history:M5:mtf_candle_raw_body_contains_previous_flag	price_action_candle	M5	0.02083405	64	0.01792415	64
1689	history:M5:mtf_candle_raw_body_contained_by_previous_flag	price_action_candle	M5	0.04132221	64	0.04508613	64
1690	history:M5:mtf_candle_raw_range_contains_previous_flag	price_action_candle	M5	0.04223642	64	0.03757463	64
1691	history:M5:mtf_candle_raw_range_contained_by_previous_flag	price_action_candle	M5	0.06951118	64	0.06618271	64
1692	history:M5:mtf_candle_raw_bull_body_covers_previous_bear_body_event	price_action_candle	M5	0.07283483	64	0.06036941	64
1693	history:M5:mtf_candle_raw_bear_body_covers_previous_bull_body_event	price_action_candle	M5	0.04967787	64	0.04004811	64
1694	history:M5:mtf_candle_raw_high_rejection_previous_high_event	price_action_candle	M5	0.02245568	64	0.03306404	64
1695	history:M5:mtf_candle_raw_low_rejection_previous_low_event	price_action_candle	M5	0.02212833	64	0.01907697	64
1696	history:M5:mtf_candle_raw_observed_body_direction_duration_bars	price_action_candle	M5	0.05965236	64	0.02867588	64
1697	history:M5:mtf_candle_raw_observed_range_relation_duration_bars	price_action_candle	M5	0.09737645	64	0.05558069	64
1698	history:M5:swing_dist_last_swing_high_atr	structure_swing	M5	0.02356176	64	0.02104842	64
1699	history:M5:swing_dist_last_swing_low_atr	structure_swing	M5	0.03387961	64	0.0262972	64
1700	history:M5:swing_bars_since_swing_high	structure_swing	M5	0.05033863	64	0.04886755	64
1701	history:M5:swing_bars_since_swing_low	structure_swing	M5	0.02056206	64	0.02025307	64
1702	history:M5:swing_retracement_from_last_impulse	structure_swing	M5	0.003466004	64	1.746289	64
1703	history:M5:swing_impulse_present	structure_swing	M5	0.09424621	64	0.09286294	64
1704	history:M5:swing_high_break_event	structure_swing	M5	0.02712992	64	0.03316044	64
1705	history:M5:swing_low_break_event	structure_swing	M5	0.02376848	64	0.02369297	64
1706	history:M5:swing_high_break_displacement_atr	structure_swing	M5	0.09638032	64	0.1178873	64
1707	history:M5:swing_low_break_displacement_atr	structure_swing	M5	0.05852791	64	0.0564709	64
1708	history:M5:bars_since_swing_high_break	structure_swing	M5	0.02617062	64	0.02593139	64
1709	history:M5:bars_since_swing_low_break	structure_swing	M5	0.03094753	64	0.0221275	64
1710	history:M5:swing_high_sequence_delta_atr	structure_swing	M5	0.02115667	64	0.01622617	64
1711	history:M5:swing_low_sequence_delta_atr	structure_swing	M5	0.02468997	64	0.02381422	64
1712	history:M5:consecutive_higher_lows_count	structure_swing	M5	0.03481999	64	0.04837979	64
1713	history:M5:consecutive_lower_highs_count	structure_swing	M5	0.0253725	64	0.03713154	64
1714	history:M5:consecutive_higher_highs_count	structure_swing	M5	0.02450269	64	0.01582106	64
1715	history:M5:consecutive_lower_lows_count	structure_swing	M5	0.02990884	64	0.02982771	64
1716	history:M5:swing_high_level_intact	structure_swing	M5	0.05129399	64	0.05171161	64
1717	history:M5:swing_low_level_intact	structure_swing	M5	0.0396017	64	0.0319554	64
1718	history:M5:mtf_smc_structure_bias	smc_liquidity	M5	0.02443347	64	0.02747336	64
1719	history:M5:mtf_smc_bos_up	smc_liquidity	M5	0.02479291	64	0.02157179	64
1720	history:M5:mtf_smc_bos_down	smc_liquidity	M5	0.01670987	64	0.01927053	64
1721	history:M5:mtf_smc_choch_up	smc_liquidity	M5	0.02385719	64	0.01807319	64
1722	history:M5:mtf_smc_choch_down	smc_liquidity	M5	0.02531806	64	0.02160525	64
1723	history:M5:mtf_smc_sweep_up_state	smc_liquidity	M5	0.03083426	64	0.03716837	64
1724	history:M5:mtf_smc_sweep_down_state	smc_liquidity	M5	0.02617244	64	0.02939083	64
1725	history:M5:mtf_smc_sweep_up_depth_atr	smc_liquidity	M5	0.04347447	64	0.06166576	64
1726	history:M5:mtf_smc_sweep_down_depth_atr	smc_liquidity	M5	0.0408139	64	0.0667416	64
1727	history:M5:mtf_smc_pivot_envelope_position	smc_liquidity	M5	0.01226469	64	0.01926801	64
1728	history:M5:mtf_smc_range_width_atr	smc_liquidity	M5	0.0308931	64	0.02697907	64
1729	history:M5:mtf_smc_bos_displacement_atr	smc_liquidity	M5	0.01615376	64	0.02366144	64
1730	history:M5:mtf_smc_sweep_up_event	smc_liquidity	M5	0.03206284	64	0.02967986	64
1731	history:M5:mtf_smc_sweep_down_event	smc_liquidity	M5	0.04484591	64	0.03914754	64
1732	history:M5:mtf_smc_sweep_event_age_bars	smc_liquidity	M5	0.02258239	64	0.02817398	64
1733	history:M5:mtf_smc_swing_state=0	smc_liquidity	M5	0.02419491	64	0.03129473	64
1734	history:M5:mtf_smc_swing_state=1	smc_liquidity	M5	0.04557401	64	0.03119378	64
1735	history:M5:mtf_smc_swing_state=2	smc_liquidity	M5	0.04152283	64	0.03929644	64
1736	history:M5:mtf_smc_swing_state=3	smc_liquidity	M5	0.02187046	64	0.02775465	64
1737	history:M5:mtf_smc_swing_state=4	smc_liquidity	M5	0.05284422	64	0.007834827	64
1738	history:M5:mtf_smc_sweep_last_event_side	smc_liquidity	M5	0.04075022	64	0.04326325	64
1739	history:M5:mtf_geometry_support_dist_atr	chart_geometry	M5	0.02131268	64	0.02248638	64
1740	history:M5:mtf_geometry_resistance_dist_atr	chart_geometry	M5	0.03464467	64	0.0374682	64
1741	history:M5:mtf_geometry_support_age_bars	chart_geometry	M5	0.03512194	64	0.03481342	64
1742	history:M5:mtf_geometry_resistance_age_bars	chart_geometry	M5	0.02498786	64	0.03049715	64
1743	history:M5:mtf_geometry_support_rail_slope_atr_per_bar	chart_geometry	M5	0.03022201	64	0.03848824	64
1744	history:M5:mtf_geometry_resistance_rail_slope_atr_per_bar	chart_geometry	M5	0.01866213	64	0.02227981	64
1745	history:M5:mtf_geometry_range_mid_dist_atr	chart_geometry	M5	0.02238385	64	0.01710351	64
1746	history:M5:ema20_50_bull_state	trend_ema	M5	0.02763496	64	0.02712313	64
1747	history:M5:ema20_50_cross_up	trend_ema	M5	0.04743168	64	0.037672	64
1748	history:M5:ema20_50_cross_down	trend_ema	M5	0.07020961	64	0.04247207	64
1749	history:M5:ema20_50_state_age_bars	trend_ema	M5	0.02572853	64	0.0286796	64
1750	history:M5:ema50_200_bull_state	trend_ema	M5	0.01731815	64	0.01886381	64
1751	history:M5:ema50_200_cross_up	trend_ema	M5	0.02475966	64	0.01714618	64
1752	history:M5:ema50_200_cross_down	trend_ema	M5	0.01690321	64	0.00687076	64
1753	history:M5:ema50_200_state_age_bars	trend_ema	M5	0.02634265	64	0.03367857	64
1754	history:M5:price_x_ema20_cross_up	trend_ema	M5	0.02928881	64	0.03006558	64
1755	history:M5:price_x_ema20_cross_down	trend_ema	M5	0.03657742	64	0.04296163	64
1756	history:M5:price_x_ema50_cross_up	trend_ema	M5	0.04571782	64	0.04099402	64
1757	history:M5:price_x_ema50_cross_down	trend_ema	M5	0.03564512	64	0.03383797	64
1758	history:M5:price_x_ema200_cross_up	trend_ema	M5	0.02063323	64	0.02143094	64
1759	history:M5:price_x_ema200_cross_down	trend_ema	M5	0.01754885	64	0.01292971	64
1760	history:M5:price_vs_ema20_state_age_bars	trend_ema	M5	0.02305904	64	0.03344266	64
1761	history:M5:price_vs_ema50_state_age_bars	trend_ema	M5	0.02902242	64	0.03579916	64
1762	history:M5:price_vs_ema200_state_age_bars	trend_ema	M5	0.03402003	64	0.03695593	64
1763	history:M5:rsi_extreme_event_age_bars	momentum_flow	M5	0.1289982	64	0.0742917	64
1764	history:M5:rsi_extreme_last_event_side	momentum_flow	M5	0.02519104	64	0.02658979	64
1765	history:M5:bear_divergence_event	momentum_flow	M5	0.02865705	64	0.02801254	64
1766	history:M5:bull_divergence_event	momentum_flow	M5	0.04276597	64	0.04908085	64
1767	history:M5:bear_divergence_strength	momentum_flow	M5	0.004733979	64	0.007438366	64
1768	history:M5:bull_divergence_strength	momentum_flow	M5	0.04669398	64	0.0101204	64
1769	history:M5:divergence_event_age_bars	momentum_flow	M5	0.03594914	64	0.03018398	64
1770	history:M5:divergence_last_event_side	momentum_flow	M5	0.03600658	64	0.0318011	64
1771	history:M5:hidden_bear_divergence_event	momentum_flow	M5	0.01726603	64	0.02009392	64
1772	history:M5:hidden_bull_divergence_event	momentum_flow	M5	0.03420214	64	0.03255243	64
1773	history:M5:hidden_bear_divergence_strength	momentum_flow	M5	0.0133705	64	0.03434971	64
1774	history:M5:hidden_bull_divergence_strength	momentum_flow	M5	0.04955347	64	0.01268005	64
1775	history:M5:macd_line_atr	momentum_flow	M5	0.02670823	64	0.02642862	64
1776	history:M5:macd_hist_atr	momentum_flow	M5	0.02894882	64	0.02593295	64
1777	history:M5:stoch_k_14	momentum_flow	M5	0.03059665	64	0.02862675	64
1778	history:M5:mtf_level_above_dist_atr	smc_liquidity	M5	0.01472438	64	0.01920824	64
1779	history:M5:mtf_level_above2_dist_atr	smc_liquidity	M5	0.01962644	64	0.02025259	64
1780	history:M5:mtf_level_above2_present	smc_liquidity	M5	0.06686898	64	0.07481131	64
1781	history:M5:mtf_level_above_touch_count	smc_liquidity	M5	0.04967936	64	0.04072216	64
1782	history:M5:mtf_level_above_recurrence_dist_atr	smc_liquidity	M5	0.02364363	64	0.03132957	64
1783	history:M5:mtf_level_above_age_bars	smc_liquidity	M5	0.02917834	64	0.03390757	64
1784	history:M5:mtf_level_above_bars_since_touch	smc_liquidity	M5	0.05204546	64	0.1668867	64
1785	history:M5:mtf_level_above_mean_reaction_atr	smc_liquidity	M5	0.03424821	64	0.03955083	64
1786	history:M5:mtf_level_above_max_reaction_atr	smc_liquidity	M5	0.02468714	64	0.06031498	64
1787	history:M5:mtf_level_above_last_reaction_atr	smc_liquidity	M5	0.03871019	64	0.02807296	64
1788	history:M5:mtf_level_below_dist_atr	smc_liquidity	M5	0.04324704	64	0.0326069	64
1789	history:M5:mtf_level_below_present	smc_liquidity	M5	0.0387234	64	0.1213371	64
1790	history:M5:mtf_level_below2_dist_atr	smc_liquidity	M5	0.02113259	64	0.01706931	64
1791	history:M5:mtf_level_below2_present	smc_liquidity	M5	0.0137922	64	0.03168964	64
1792	history:M5:mtf_level_below_touch_count	smc_liquidity	M5	0.02313413	64	0.02216637	64
1793	history:M5:mtf_level_below_recurrence_dist_atr	smc_liquidity	M5	0.03833479	64	0.02191643	64
1794	history:M5:mtf_level_below_age_bars	smc_liquidity	M5	0.02441035	64	0.04321687	64
1795	history:M5:mtf_level_below_bars_since_touch	smc_liquidity	M5	0.005826715	64	0.00448449	64
1796	history:M5:mtf_level_below_mean_reaction_atr	smc_liquidity	M5	0.04659455	64	0.1004632	64
1797	history:M5:mtf_level_below_max_reaction_atr	smc_liquidity	M5	0.01346686	64	0.02758884	64
1798	history:M5:mtf_level_below_last_reaction_atr	smc_liquidity	M5	0.03061412	64	0.0656853	64
1799	history:M5:mtf_level_break_up_event	smc_liquidity	M5	0.05693948	64	0.04858916	64
1800	history:M5:mtf_level_break_down_event	smc_liquidity	M5	0.02649121	64	0.02264447	64
1801	history:M5:mtf_level_broken_touch_count	smc_liquidity	M5	0.04495534	64	0.03406067	64
1802	history:M5:mtf_level_bars_since_break_signed	smc_liquidity	M5	0.02519361	64	0.02234248	64
1803	history:M5:mtf_level_retest_hold_signed	smc_liquidity	M5	0.03191062	64	0.02612395	64
1804	history:M5:mtf_level_retest_fail_signed	smc_liquidity	M5	0.05078384	64	0.04206607	64
1805	history:M5:mtf_level_above_pending_retest_dist_atr	smc_liquidity	M5	0.01789926	64	0.02088077	64
1806	history:M5:mtf_level_above_pending_retest_age_bars	smc_liquidity	M5	0.01910381	64	0.02653723	64
1807	history:M5:mtf_level_below_pending_retest_dist_atr	smc_liquidity	M5	0.03145528	64	0.03800009	64
1808	history:M5:mtf_level_below_pending_retest_age_bars	smc_liquidity	M5	0.05051364	64	0.03388264	64
1809	history:M5:mtf_level_round_number_dist_50_atr	smc_liquidity	M5	0.01451585	64	0.005365226	64
1810	history:M5:mtf_level_round_number_dist_100_atr	smc_liquidity	M5	0.009678428	64	0.002993947	64
1811	history:M5:geomline_above_active_count	chart_geometry	M5	0.04328916	64	0.02443785	64
1812	history:M5:geomline_above_dist_atr	chart_geometry	M5	0.03578191	64	0.03499647	64
1813	history:M5:geomline_above_slope_atr_per_bar	chart_geometry	M5	0.01277226	64	0.01630473	64
1814	history:M5:geomline_above_touch_count	chart_geometry	M5	0.01883779	64	0.02465622	64
1815	history:M5:geomline_above_age_bars	chart_geometry	M5	0.02966736	64	0.0290206	64
1816	history:M5:geomline_above_last_touch_age_bars	chart_geometry	M5	0.03770092	64	0.04135225	64
1817	history:M5:geomline_above_max_dev_atr	chart_geometry	M5	0.01559171	64	0.02829331	64
1818	history:M5:geomline_above_anchor_span_bars	chart_geometry	M5	0.02734652	64	0.02726982	64
1819	history:M5:geomline_below_active_count	chart_geometry	M5	0.02592499	64	0.02716265	64
1820	history:M5:geomline_below_dist_atr	chart_geometry	M5	0.03954943	64	0.03934692	64
1821	history:M5:geomline_below_slope_atr_per_bar	chart_geometry	M5	0.02162666	64	0.03861479	64
1822	history:M5:geomline_below_touch_count	chart_geometry	M5	0.05427613	64	0.03401211	64
1823	history:M5:geomline_below_age_bars	chart_geometry	M5	0.07408913	64	0.03602954	64
1824	history:M5:geomline_below_last_touch_age_bars	chart_geometry	M5	0.02816018	64	0.02016384	64
1825	history:M5:geomline_below_max_dev_atr	chart_geometry	M5	0.02364155	64	0.02651626	64
1826	history:M5:geomline_below_anchor_span_bars	chart_geometry	M5	0.0289733	64	0.02700904	64
1827	history:M5:geomline_touch_above	chart_geometry	M5	0.0306439	64	0.03328503	64
1828	history:M5:geomline_touch_below	chart_geometry	M5	0.03136961	64	0.02099014	64
1829	history:M5:geomline_break_up	chart_geometry	M5	0.03259401	64	0.03618093	64
1830	history:M5:geomline_break_down	chart_geometry	M5	0.01955861	64	0.03375195	64
1831	history:M5:geomline_break_line_touch_count	chart_geometry	M5	0.03399347	64	0.0210027	64
1832	history:M5:geomline_break_line_age_bars	chart_geometry	M5	0.0430184	64	0.02037222	64
1833	history:M5:geomline_retest_hold_up	chart_geometry	M5	0.05093054	64	0.01979549	64
1834	history:M5:geomline_retest_fail_up	chart_geometry	M5	0.001285902	64	0.001448964	64
1835	history:M5:geomline_retest_hold_down	chart_geometry	M5	0.01176276	64	0.01731094	64
1836	history:M5:geomline_retest_fail_down	chart_geometry	M5	0.001828189	64	0.002106824	64
1837	history:M5:geomline_bars_since_break_signed	chart_geometry	M5	0.02025725	64	0.01698051	64
1838	history:M5:geomchan_active	chart_geometry	M5	0.02984067	64	0.01615859	64
1839	history:M5:geomchan_width_atr	chart_geometry	M5	0.01976059	64	0.02317171	64
1840	history:M5:geomchan_pos_0_1	chart_geometry	M5	0.04605485	64	0.02684881	64
1841	history:M5:geomchan_slope_atr_per_bar	chart_geometry	M5	0.03028049	64	0.04497599	64
1842	history:M5:geomchan_converging	chart_geometry	M5	0.001742136	64	0.002038874	64
1843	history:M5:geomchan_apex_proximity	chart_geometry	M5	0.0007333114	64	0.0005590037	64
1844	history:M5:atr_z	vol_compression	M5	0.1631619	64	0.1582142	64
1845	history:M5:ret_1	momentum_flow	M5	0.0419107	64	0.06114794	64
1846	history:M5:ret_20	momentum_flow	M5	0.06291527	64	0.08958042	64
1847	history:M5:rvol_20	vol_compression	M5	0.1586109	64	0.3253114	64
1848	history:M5:_v1_pk_sigma20	vol_compression	M5	0.1942134	64	0.4094474	64
1849	history:M5:_v1_bb10_bandwidth_change_3	vol_compression	M5	0.1266678	64	0.3476844	64
1850	history:M5:_v1_ema3_ema6_spread_atr	trend_ema	M5	0.01812047	64	0.01921878	64
1851	history:M5:_v1_range_z	vol_compression	M5	0.182356	64	0.134202	64
1852	history:M5:_v1_kurt_r	vol_compression	M5	0.04150121	64	0.1396436	64
1853	history:M5:_v1_tema20_change_3_atr	trend_ema	M5	0.03603209	64	0.02889816	64
1854	history:M5:_v1_bb_squeeze_20_2	vol_compression	M5	0.03714249	64	0.0435147	64
1855	history:M5:_v1_kama30_change_5_atr	trend_ema	M5	0.01463141	64	0.0173585	64
1856	history:M5:chart.foundation_bos_up_event_age_bars	structure_swing	M5	0.01363301	64	0.0307176	64
1857	history:M5:chart.foundation_bos_down_event_age_bars	structure_swing	M5	0.03029003	64	0.01727589	64
1858	history:M5:chart.foundation_choch_event_age_bars	structure_swing	M5	0.01725386	64	0.01353999	64
1859	history:M5:smc_choch	structure_swing	M5	0.05086269	64	0.04836301	64
1860	history:M5:smc_sweep_up_avwap_age_bars	smc_liquidity	M5	0.06939647	64	0.05919029	64
1861	history:M5:smc_sweep_up_avwap_dist_atr	smc_liquidity	M5	0.04950865	64	0.04142026	64
1862	history:M5:smc_sweep_up_avwap_dispersion_atr	smc_liquidity	M5	0.05287181	64	0.05072661	64
1863	history:M5:smc_sweep_up_avwap_anchor_close_dist_atr	smc_liquidity	M5	0.02358624	64	0.01932468	64
1864	history:M5:smc_sweep_up_avwap_level_dist_atr	smc_liquidity	M5	0.01948326	64	0.02414588	64
1865	history:M5:smc_sweep_up_avwap_mean_activity_ratio	smc_liquidity	M5	0.02073807	64	0.01913164	64
1866	history:M5:smc_sweep_down_avwap_age_bars	smc_liquidity	M5	0.0250538	64	0.02688856	64
1867	history:M5:smc_sweep_down_avwap_dist_atr	smc_liquidity	M5	0.0134262	64	0.014636	64
1868	history:M5:smc_sweep_down_avwap_dispersion_atr	smc_liquidity	M5	0.03438397	64	0.0261458	64
1869	history:M5:smc_sweep_down_avwap_anchor_close_dist_atr	smc_liquidity	M5	0.01972429	64	0.02648462	64
1870	history:M5:smc_sweep_down_avwap_level_dist_atr	smc_liquidity	M5	0.01228582	64	0.02094615	64
1871	history:M5:smc_sweep_down_avwap_mean_activity_ratio	smc_liquidity	M5	0.03456367	64	0.01751535	64
1872	history:M5:close_return_3_bps	momentum_flow	M5	0.02880761	64	0.04692884	64
1873	history:M5:close_return_5_bps	momentum_flow	M5	0.04334792	64	0.06692797	64
1874	history:M5:close_return_acceleration_1_bps	momentum_flow	M5	0.07047164	64	0.1503595	64
1875	history:M5:close_distance_below_high_range_fraction	price_action_candle	M5	0.03346607	64	0.03363794	64
1876	history:M5:close_range_observed	price_action_candle	M5	0.001973595	64	0.002080716	64
1877	history:M5:close_distance_from_ema5_bps	trend_ema	M5	0.0741726	64	0.1315658	64
1878	history:M5:spread_bps	session_regime	M5	0.09162372	64	0.0998135	64
1879	history:M5:spread_bps_delta_1	session_regime	M5	0.1102718	64	0.05496673	64
1880	history:M5:spread_extremes_sum_bps	session_regime	M5	0.04229979	64	0.05188618	64
1881	history:M5:quote_range_asymmetry_bps	session_regime	M5	0.01538776	64	0.02074546	64
1882	history:M5:chart.local_kama_efficiency_30	trend_ema	M5	0.04411701	64	0.04999478	64
1883	history:M5:session_change_flag	session_regime	M5	0.2379023	64	0.255744	64
1884	history:M5:rsi14_z48	momentum_flow	M5	0.02564414	64	0.02094433	64
1885	history:M5:macd_line_atr_change_3	trend_ema	M5	0.02023179	64	0.0180577	64
1886	history:M5:macd_line_atr_change_5	trend_ema	M5	0.03855667	64	0.03565275	64
1887	history:M5:mid_ema50_dist_atr	trend_ema	M5	0.01855838	64	0.02000353	64
1888	history:M5:range_z20	vol_compression	M5	0.1502575	64	0.1449425	64
1889	history:M5:ema5_20_spread_atr	trend_ema	M5	0.02762098	64	0.02658496	64
1890	history:M5:close_position_range20	chart_geometry	M5	0.02530189	64	0.03027738	64
1891	history:M5:mid_ema200_dist_atr	trend_ema	M5	0.01412398	64	0.0179619	64
1892	history:M5:mid_ema200_distance_change_1_atr	momentum_flow	M5	0.02722845	64	0.01822158	64
1893	history:M5:dist_to_R1_atr	smc_liquidity	M5	0.02692927	64	0.02852755	64
1894	history:M5:dist_to_R2_atr	smc_liquidity	M5	0.04869932	64	0.04891006	64
1895	history:M5:dist_to_S1_atr	smc_liquidity	M5	0.03046618	64	0.04873851	64
1896	history:M5:dist_to_S2_atr	smc_liquidity	M5	0.04321774	64	0.04934189	64
1897	history:M5:dist_to_m5_hi_atr	smc_liquidity	M5	0.0357463	64	0.06391728	64
1898	history:M5:dist_to_m5_lo_atr	smc_liquidity	M5	0.02385851	64	0.02722816	64
1899	history:M5:dist_to_m15_hi_atr	smc_liquidity	M5	0.02717764	64	0.05727468	64
1900	history:M5:dist_to_m15_lo_atr	smc_liquidity	M5	0.02862918	64	0.03672454	64
1901	history:M5:dist_to_h1_hi_atr	smc_liquidity	M5	0.03732572	64	0.07012135	64
1902	history:M5:dist_to_h1_lo_atr	smc_liquidity	M5	0.02572	64	0.03123172	64
1903	history:M5:dist_to_h4_hi_atr	smc_liquidity	M5	0.03127621	64	0.08675143	64
1904	history:M5:dist_to_h4_lo_atr	smc_liquidity	M5	0.03625508	64	0.03529416	64
1905	history:M5:dist_to_d1_hi_atr	smc_liquidity	M5	0.04355716	64	0.06514796	64
1906	history:M5:dist_to_d1_lo_atr	smc_liquidity	M5	0.02496442	64	0.01994498	64
1907	history:M15:atr_bps_14	vol_compression	M15	0.2663944	64	0.7118338	64
1908	history:M15:rsi14_centered	momentum_flow	M15	0.02462436	64	0.02460356	64
1909	history:M15:mom_5_atr	momentum_flow	M15	0.04877171	64	0.0692854	64
1910	history:M15:mom_20_atr	momentum_flow	M15	0.03197934	64	0.0419379	64
1911	history:M15:close_open_atr	price_action_candle	M15	0.01974987	64	0.02909388	64
1912	history:M15:ema20_dist_atr	trend_ema	M15	0.02315833	64	0.02433589	64
1913	history:M15:ema50_dist_atr	trend_ema	M15	0.03791896	64	0.04321245	64
1914	history:M15:ema100_dist_atr	trend_ema	M15	0.01752194	64	0.02145033	64
1915	history:M15:ema200_dist_atr	trend_ema	M15	0.01827933	64	0.01945998	64
1916	history:M15:ema20_slope_atr	trend_ema	M15	0.03620359	64	0.03680721	64
1917	history:M15:ema50_slope_atr	trend_ema	M15	0.01838309	64	0.01896063	64
1918	history:M15:ema100_slope_atr	trend_ema	M15	0.01833781	64	0.02085686	64
1919	history:M15:ema200_slope_atr	trend_ema	M15	0.02572663	64	0.02226519	64
1920	history:M15:ema50_200_spread_delta_5_atr	trend_ema	M15	0.02351756	64	0.02830624	64
1921	history:M15:ema_stack_aligned_v2	trend_ema	M15	0.03765077	64	0.03796937	64
1922	history:M15:vwap_rolling5_dist_atr	session_regime	M15	0.01974061	64	0.03091827	64
1923	history:M15:vwap20_dist_atr	session_regime	M15	0.02910411	64	0.03268953	64
1924	history:M15:vwap96_dist_atr	session_regime	M15	0.02035621	64	0.01998153	64
1925	history:M15:vwap_rolling5_slope_atr	session_regime	M15	0.02267551	64	0.02683134	64
1926	history:M15:bb_position	momentum_flow	M15	0.02528971	64	0.02987889	64
1927	history:M15:bb_width_atr	vol_compression	M15	0.02012997	64	0.02554308	64
1928	history:M15:adx14	trend_ema	M15	0.01832181	64	0.02208521	64
1929	history:M15:di_spread_signed	trend_ema	M15	0.01993651	64	0.02635764	64
1930	history:M15:trend_state_age_bars	trend_ema	M15	0.02308005	64	0.02301735	64
1931	history:M15:vol_z_20	momentum_flow	M15	0.205267	64	0.1476715	64
1932	history:M15:vol_ratio_5_20	momentum_flow	M15	0.1472382	64	0.1614793	64
1933	history:M15:vol_pct_96	momentum_flow	M15	0.1464827	64	0.1189093	64
1934	history:M15:volatility.bars_in_squeeze	vol_compression	M15	0.02243023	64	0.02661434	64
1935	history:M15:volatility.squeeze_release_age_bars	vol_compression	M15	0.0187758	64	0.06463062	64
1936	history:M15:volatility.bandwidth_rel	vol_compression	M15	0.1842812	64	0.4063171	64
1937	history:M15:mtf_candle_raw_body_signed_range	price_action_candle	M15	0.05558608	64	0.06156897	64
1938	history:M15:mtf_candle_raw_upper_wick_share	price_action_candle	M15	0.02433725	64	0.02508175	64
1939	history:M15:mtf_candle_raw_lower_wick_share	price_action_candle	M15	0.03010183	64	0.02771138	64
1940	history:M15:mtf_candle_raw_open_position_previous_range	price_action_candle	M15	0.02343543	64	0.02909791	64
1941	history:M15:mtf_candle_raw_close_change_local_geometry	price_action_candle	M15	0.03468784	64	0.03578029	64
1942	history:M15:mtf_candle_raw_high_change_local_geometry	price_action_candle	M15	0.08292945	64	0.09470577	64
1943	history:M15:mtf_candle_raw_low_change_local_geometry	price_action_candle	M15	0.0550407	64	0.06261148	64
1944	history:M15:mtf_candle_raw_body_change_local_geometry	price_action_candle	M15	0.08563105	64	0.07299606	64
1945	history:M15:mtf_candle_raw_open_above_previous_high_local_geometry	price_action_candle	M15	0.06896112	64	0.06976717	64
1946	history:M15:mtf_candle_raw_open_below_previous_low_local_geometry	price_action_candle	M15	0.04118519	64	0.03968027	64
1947	history:M15:mtf_candle_raw_body_overlap_previous_local_geometry	price_action_candle	M15	0.01398276	64	0.01858477	64
1948	history:M15:mtf_candle_raw_body_contains_previous_flag	price_action_candle	M15	0.04813174	64	0.04818365	64
1949	history:M15:mtf_candle_raw_body_contained_by_previous_flag	price_action_candle	M15	0.02899991	64	0.02915936	64
1950	history:M15:mtf_candle_raw_range_contains_previous_flag	price_action_candle	M15	0.02181306	64	0.02268357	64
1951	history:M15:mtf_candle_raw_range_contained_by_previous_flag	price_action_candle	M15	0.0285816	64	0.03620252	64
1952	history:M15:mtf_candle_raw_bull_body_covers_previous_bear_body_event	price_action_candle	M15	0.04274321	64	0.04186634	64
1953	history:M15:mtf_candle_raw_bear_body_covers_previous_bull_body_event	price_action_candle	M15	0.02713807	64	0.02863213	64
1954	history:M15:mtf_candle_raw_high_rejection_previous_high_event	price_action_candle	M15	0.06672261	64	0.07549691	64
1955	history:M15:mtf_candle_raw_low_rejection_previous_low_event	price_action_candle	M15	0.01689977	64	0.01843063	64
1956	history:M15:mtf_candle_raw_observed_body_direction_duration_bars	price_action_candle	M15	0.02879134	64	0.02810993	64
1957	history:M15:mtf_candle_raw_observed_range_relation_duration_bars	price_action_candle	M15	0.01727723	64	0.02048647	64
1958	history:M15:swing_dist_last_swing_high_atr	structure_swing	M15	0.02116739	64	0.02548881	64
1959	history:M15:swing_dist_last_swing_low_atr	structure_swing	M15	0.02803256	64	0.04458877	64
1960	history:M15:swing_bars_since_swing_high	structure_swing	M15	0.02932196	64	0.01964319	64
1961	history:M15:swing_bars_since_swing_low	structure_swing	M15	0.032492	64	0.02847174	64
1962	history:M15:swing_retracement_from_last_impulse	structure_swing	M15	0.01268301	64	0.02186104	64
1963	history:M15:swing_impulse_present	structure_swing	M15	0.04883004	64	0.05903276	64
1964	history:M15:swing_high_break_event	structure_swing	M15	0.0254779	64	0.02625345	64
1965	history:M15:swing_low_break_event	structure_swing	M15	0.02179101	64	0.02100334	64
1966	history:M15:swing_high_break_displacement_atr	structure_swing	M15	0.03648885	64	0.03346004	64
1967	history:M15:swing_low_break_displacement_atr	structure_swing	M15	0.02547085	64	0.02829764	64
1968	history:M15:bars_since_swing_high_break	structure_swing	M15	0.02972843	64	0.03196393	64
1969	history:M15:bars_since_swing_low_break	structure_swing	M15	0.04106911	64	0.0297209	64
1970	history:M15:swing_high_sequence_delta_atr	structure_swing	M15	0.05124252	64	0.06422411	64
1971	history:M15:swing_low_sequence_delta_atr	structure_swing	M15	0.04507822	64	0.05287619	64
1972	history:M15:consecutive_higher_lows_count	structure_swing	M15	0.03668475	64	0.03780114	64
1973	history:M15:consecutive_lower_highs_count	structure_swing	M15	0.02453534	64	0.01764224	64
1974	history:M15:consecutive_higher_highs_count	structure_swing	M15	0.03671298	64	0.03545748	64
1975	history:M15:consecutive_lower_lows_count	structure_swing	M15	0.05360164	64	0.04726711	64
1976	history:M15:swing_high_level_intact	structure_swing	M15	0.03156489	64	0.04474917	64
1977	history:M15:swing_low_level_intact	structure_swing	M15	0.02707734	64	0.0271835	64
1978	history:M15:mtf_smc_structure_bias	smc_liquidity	M15	0.03058532	64	0.03162276	64
1979	history:M15:mtf_smc_bos_up	smc_liquidity	M15	0.02677866	64	0.01601461	64
1980	history:M15:mtf_smc_bos_down	smc_liquidity	M15	0.03175356	64	0.02835612	64
1981	history:M15:mtf_smc_choch_up	smc_liquidity	M15	0.03039292	64	0.0324942	64
1982	history:M15:mtf_smc_choch_down	smc_liquidity	M15	0.01303345	64	0.01463494	64
1983	history:M15:mtf_smc_sweep_up_state	smc_liquidity	M15	0.03708218	64	0.01750655	64
1984	history:M15:mtf_smc_sweep_down_state	smc_liquidity	M15	0.02822707	64	0.02279796	64
1985	history:M15:mtf_smc_sweep_up_depth_atr	smc_liquidity	M15	0.05779371	64	0.02411301	64
1986	history:M15:mtf_smc_sweep_down_depth_atr	smc_liquidity	M15	0.02652458	64	0.0277704	64
1987	history:M15:mtf_smc_pivot_envelope_position	smc_liquidity	M15	0.01959365	64	0.0244054	64
1988	history:M15:mtf_smc_range_width_atr	smc_liquidity	M15	0.0294797	64	0.03536468	64
1989	history:M15:mtf_smc_bos_displacement_atr	smc_liquidity	M15	0.02479825	64	0.02411796	64
1990	history:M15:mtf_smc_sweep_up_event	smc_liquidity	M15	0.03458616	64	0.02092957	64
1991	history:M15:mtf_smc_sweep_down_event	smc_liquidity	M15	0.04322858	64	0.04394425	64
1992	history:M15:mtf_smc_sweep_event_age_bars	smc_liquidity	M15	0.03217083	64	0.02318017	64
1993	history:M15:mtf_smc_swing_state=0	smc_liquidity	M15	0.05671143	64	0.04566002	64
1994	history:M15:mtf_smc_swing_state=1	smc_liquidity	M15	0.02302095	64	0.02262098	64
1995	history:M15:mtf_smc_swing_state=2	smc_liquidity	M15	0.04575423	64	0.04273961	64
1996	history:M15:mtf_smc_swing_state=3	smc_liquidity	M15	0.02534695	64	0.02877166	64
1997	history:M15:mtf_smc_swing_state=4	smc_liquidity	M15	0.0174577	64	0.02000903	64
1998	history:M15:mtf_smc_sweep_last_event_side	smc_liquidity	M15	0.03859225	64	0.04595585	64
1999	history:M15:mtf_geometry_support_dist_atr	chart_geometry	M15	0.03727016	64	0.056345	64
2000	history:M15:mtf_geometry_resistance_dist_atr	chart_geometry	M15	0.01529948	64	0.03628733	64
2001	history:M15:mtf_geometry_support_age_bars	chart_geometry	M15	0.0248708	64	0.0210252	64
2002	history:M15:mtf_geometry_resistance_age_bars	chart_geometry	M15	0.02530807	64	0.05561973	64
2003	history:M15:mtf_geometry_support_rail_slope_atr_per_bar	chart_geometry	M15	0.04185925	64	0.0284023	64
2004	history:M15:mtf_geometry_resistance_rail_slope_atr_per_bar	chart_geometry	M15	0.06598956	64	0.04769419	64
2005	history:M15:mtf_geometry_range_mid_dist_atr	chart_geometry	M15	0.03146254	64	0.0382679	64
2006	history:M15:ema20_50_bull_state	trend_ema	M15	0.01819468	64	0.020238	64
2007	history:M15:ema20_50_cross_up	trend_ema	M15	0.02835619	64	0.02604222	64
2008	history:M15:ema20_50_cross_down	trend_ema	M15	0.03765863	64	0.03728764	64
2009	history:M15:ema20_50_state_age_bars	trend_ema	M15	0.01449971	64	0.01628117	64
2010	history:M15:ema50_200_bull_state	trend_ema	M15	0.02575687	64	0.02636237	64
2011	history:M15:ema50_200_cross_up	trend_ema	M15	0.0257653	64	0.01782661	64
2012	history:M15:ema50_200_cross_down	trend_ema	M15	0.02703449	64	0.0308654	64
2013	history:M15:ema50_200_state_age_bars	trend_ema	M15	0.06411118	64	0.05485019	64
2014	history:M15:price_x_ema20_cross_up	trend_ema	M15	0.03170679	64	0.02987428	64
2015	history:M15:price_x_ema20_cross_down	trend_ema	M15	0.03943901	64	0.04284414	64
2016	history:M15:price_x_ema50_cross_up	trend_ema	M15	0.03171607	64	0.02936968	64
2017	history:M15:price_x_ema50_cross_down	trend_ema	M15	0.03066535	64	0.03205426	64
2018	history:M15:price_x_ema200_cross_up	trend_ema	M15	0.02468945	64	0.0275055	64
2019	history:M15:price_x_ema200_cross_down	trend_ema	M15	0.01872885	64	0.02425017	64
2020	history:M15:price_vs_ema20_state_age_bars	trend_ema	M15	0.02977238	64	0.0255412	64
2021	history:M15:price_vs_ema50_state_age_bars	trend_ema	M15	0.06126384	64	0.05731736	64
2022	history:M15:price_vs_ema200_state_age_bars	trend_ema	M15	0.07830059	64	0.07327855	64
2023	history:M15:rsi_extreme_event_age_bars	momentum_flow	M15	0.04594481	64	0.04245746	64
2024	history:M15:rsi_extreme_last_event_side	momentum_flow	M15	0.01842728	64	0.01923141	64
2025	history:M15:bear_divergence_event	momentum_flow	M15	0.1035311	64	0.09704769	64
2026	history:M15:bull_divergence_event	momentum_flow	M15	0.02486168	64	0.0208768	64
2027	history:M15:bear_divergence_strength	momentum_flow	M15	0.1098118	64	0.1143998	64
2028	history:M15:bull_divergence_strength	momentum_flow	M15	0.02989819	64	0.01954503	64
2029	history:M15:divergence_event_age_bars	momentum_flow	M15	0.0308862	64	0.02617372	64
2030	history:M15:divergence_last_event_side	momentum_flow	M15	0.05153737	64	0.05453646	64
2031	history:M15:hidden_bear_divergence_event	momentum_flow	M15	0.02997872	64	0.02611491	64
2032	history:M15:hidden_bull_divergence_event	momentum_flow	M15	0.02385195	64	0.01911671	64
2033	history:M15:hidden_bear_divergence_strength	momentum_flow	M15	0.018451	64	0.01126542	64
2034	history:M15:hidden_bull_divergence_strength	momentum_flow	M15	0.03392551	64	0.02324709	64
2035	history:M15:macd_line_atr	momentum_flow	M15	0.0268535	64	0.03003225	64
2036	history:M15:macd_hist_atr	momentum_flow	M15	0.01929361	64	0.0214271	64
2037	history:M15:stoch_k_14	momentum_flow	M15	0.01918735	64	0.01669682	64
2038	history:M15:mtf_level_above_dist_atr	smc_liquidity	M15	0.03380766	64	0.03238964	64
2039	history:M15:mtf_level_above2_dist_atr	smc_liquidity	M15	0.02662886	64	0.02034823	64
2040	history:M15:mtf_level_above2_present	smc_liquidity	M15	0.03013725	64	0.03499309	64
2041	history:M15:mtf_level_above_touch_count	smc_liquidity	M15	0.02569732	64	0.03126351	64
2042	history:M15:mtf_level_above_recurrence_dist_atr	smc_liquidity	M15	0.07163449	64	0.07731927	64
2043	history:M15:mtf_level_above_age_bars	smc_liquidity	M15	0.04956845	64	0.04264592	64
2044	history:M15:mtf_level_above_bars_since_touch	smc_liquidity	M15	0.01763361	64	0.02304605	64
2045	history:M15:mtf_level_above_mean_reaction_atr	smc_liquidity	M15	0.02289427	64	0.02266865	64
2046	history:M15:mtf_level_above_max_reaction_atr	smc_liquidity	M15	0.02370881	64	0.02778367	64
2047	history:M15:mtf_level_above_last_reaction_atr	smc_liquidity	M15	0.0308043	64	0.02550911	64
2048	history:M15:mtf_level_below_dist_atr	smc_liquidity	M15	0.01146203	64	0.02513307	64
2049	history:M15:mtf_level_below_present	smc_liquidity	M15	0.004695575	64	0.02213947	64
2050	history:M15:mtf_level_below2_dist_atr	smc_liquidity	M15	0.04528051	64	0.0649026	64
2051	history:M15:mtf_level_below2_present	smc_liquidity	M15	0.02542188	64	0.09106142	64
2052	history:M15:mtf_level_below_touch_count	smc_liquidity	M15	0.02651222	64	0.03633582	64
2053	history:M15:mtf_level_below_recurrence_dist_atr	smc_liquidity	M15	0.06340442	64	0.08309183	64
2054	history:M15:mtf_level_below_age_bars	smc_liquidity	M15	0.0394624	64	0.03342531	64
2055	history:M15:mtf_level_below_bars_since_touch	smc_liquidity	M15	0.06356878	64	0.1925327	64
2056	history:M15:mtf_level_below_mean_reaction_atr	smc_liquidity	M15	0.02670742	64	0.03002304	64
2057	history:M15:mtf_level_below_max_reaction_atr	smc_liquidity	M15	0.02291962	64	0.02364247	64
2058	history:M15:mtf_level_below_last_reaction_atr	smc_liquidity	M15	0.01788484	64	0.02529456	64
2059	history:M15:mtf_level_break_up_event	smc_liquidity	M15	0.02398653	64	0.02283161	64
2060	history:M15:mtf_level_break_down_event	smc_liquidity	M15	0.01675391	64	0.0199198	64
2061	history:M15:mtf_level_broken_touch_count	smc_liquidity	M15	0.03883705	64	0.04597219	64
2062	history:M15:mtf_level_bars_since_break_signed	smc_liquidity	M15	0.01393367	64	0.02010796	64
2063	history:M15:mtf_level_retest_hold_signed	smc_liquidity	M15	0.02280101	64	0.01878442	64
2064	history:M15:mtf_level_retest_fail_signed	smc_liquidity	M15	0.02277766	64	0.02168271	64
2065	history:M15:mtf_level_above_pending_retest_dist_atr	smc_liquidity	M15	0.01773993	64	0.02147815	64
2066	history:M15:mtf_level_above_pending_retest_age_bars	smc_liquidity	M15	0.02056825	64	0.0147415	64
2067	history:M15:mtf_level_below_pending_retest_dist_atr	smc_liquidity	M15	0.05280459	64	0.04303502	64
2068	history:M15:mtf_level_below_pending_retest_age_bars	smc_liquidity	M15	0.05546504	64	0.0537056	64
2069	history:M15:mtf_level_round_number_dist_50_atr	smc_liquidity	M15	0.01300778	64	0.002555204	64
2070	history:M15:mtf_level_round_number_dist_100_atr	smc_liquidity	M15	0.01484586	64	0.00559301	64
2071	history:M15:geomline_above_active_count	chart_geometry	M15	0.04456534	64	0.05277279	64
2072	history:M15:geomline_above_dist_atr	chart_geometry	M15	0.01924375	64	0.03347032	64
2073	history:M15:geomline_above_slope_atr_per_bar	chart_geometry	M15	0.02201994	64	0.02073899	64
2074	history:M15:geomline_above_touch_count	chart_geometry	M15	0.06147115	64	0.05260176	64
2075	history:M15:geomline_above_age_bars	chart_geometry	M15	0.06735279	64	0.06133678	64
2076	history:M15:geomline_above_last_touch_age_bars	chart_geometry	M15	0.01889831	64	0.02698979	64
2077	history:M15:geomline_above_max_dev_atr	chart_geometry	M15	0.01519412	64	0.01827386	64
2078	history:M15:geomline_above_anchor_span_bars	chart_geometry	M15	0.03692499	64	0.05439729	64
2079	history:M15:geomline_below_active_count	chart_geometry	M15	0.02766438	64	0.01235604	64
2080	history:M15:geomline_below_dist_atr	chart_geometry	M15	0.03798445	64	0.04448518	64
2081	history:M15:geomline_below_slope_atr_per_bar	chart_geometry	M15	0.03183067	64	0.02563201	64
2082	history:M15:geomline_below_touch_count	chart_geometry	M15	0.08903596	64	0.06179707	64
2083	history:M15:geomline_below_age_bars	chart_geometry	M15	0.02496465	64	0.01764951	64
2084	history:M15:geomline_below_last_touch_age_bars	chart_geometry	M15	0.04101081	64	0.07165807	64
2085	history:M15:geomline_below_max_dev_atr	chart_geometry	M15	0.03509177	64	0.03167022	64
2086	history:M15:geomline_below_anchor_span_bars	chart_geometry	M15	0.02945899	64	0.03083441	64
2087	history:M15:geomline_touch_above	chart_geometry	M15	0.03161687	64	0.03240379	64
2088	history:M15:geomline_touch_below	chart_geometry	M15	0.07236639	64	0.07082277	64
2089	history:M15:geomline_break_up	chart_geometry	M15	0.02800034	64	0.02524542	64
2090	history:M15:geomline_break_down	chart_geometry	M15	0.04268455	64	0.0489469	64
2091	history:M15:geomline_break_line_touch_count	chart_geometry	M15	0.03690149	64	0.0260009	64
2092	history:M15:geomline_break_line_age_bars	chart_geometry	M15	0.05460005	64	0.04323069	64
2093	history:M15:geomline_retest_hold_up	chart_geometry	M15	0.02297843	64	0.01291498	64
2094	history:M15:geomline_retest_fail_up	chart_geometry	M15	0.053694	64	0.07548526	64
2095	history:M15:geomline_retest_hold_down	chart_geometry	M15	0.02895657	64	0.03143349	64
2096	history:M15:geomline_retest_fail_down	chart_geometry	M15	0.02828634	64	0.02645622	64
2097	history:M15:geomline_bars_since_break_signed	chart_geometry	M15	0.01565122	64	0.01813475	64
2098	history:M15:geomchan_active	chart_geometry	M15	0.03344027	64	0.04562241	64
2099	history:M15:geomchan_width_atr	chart_geometry	M15	0.0567511	64	0.05621235	64
2100	history:M15:geomchan_pos_0_1	chart_geometry	M15	0.07453697	64	0.07352645	64
2101	history:M15:geomchan_slope_atr_per_bar	chart_geometry	M15	0.03362496	64	0.03415981	64
2102	history:M15:geomchan_converging	chart_geometry	M15	0.02646473	64	0.02448963	64
2103	history:M15:geomchan_apex_proximity	chart_geometry	M15	0.05762608	64	0.04999628	64
2104	history:M15:atr_z	vol_compression	M15	0.1543722	64	0.1238316	64
2105	history:M15:ret_1	momentum_flow	M15	0.03531874	64	0.09731497	64
2106	history:M15:ret_20	momentum_flow	M15	0.01834813	64	0.04259845	64
2107	history:M15:rvol_20	vol_compression	M15	0.2298368	64	0.4900459	64
2108	history:M15:_v1_pk_sigma20	vol_compression	M15	0.1813154	64	0.4551728	64
2109	history:M15:_v1_bb10_bandwidth_change_3	vol_compression	M15	0.03758292	64	0.08623734	64
2110	history:M15:_v1_ema3_ema6_spread_atr	trend_ema	M15	0.02501496	64	0.03892236	64
2111	history:M15:_v1_range_z	vol_compression	M15	0.1731552	64	0.1619029	64
2112	history:M15:_v1_kurt_r	vol_compression	M15	0.02079521	64	0.01462504	64
2113	history:M15:_v1_tema20_change_3_atr	trend_ema	M15	0.01997259	64	0.02772229	64
2114	history:M15:_v1_bb_squeeze_20_2	vol_compression	M15	0.04399988	64	0.04316263	64
2115	history:M15:_v1_kama30_change_5_atr	trend_ema	M15	0.02959552	64	0.03216111	64
2116	history:M15:chart.foundation_bos_up_event_age_bars	structure_swing	M15	0.01693841	64	0.015243	64
2117	history:M15:chart.foundation_bos_down_event_age_bars	structure_swing	M15	0.06737317	64	0.042667	64
2118	history:M15:chart.foundation_choch_event_age_bars	structure_swing	M15	0.05928088	64	0.03132956	64
2119	history:M15:smc_choch	structure_swing	M15	0.02140518	64	0.02428383	64
2120	history:M15:smc_sweep_up_avwap_age_bars	smc_liquidity	M15	0.02537577	64	0.04240308	64
2121	history:M15:smc_sweep_up_avwap_dist_atr	smc_liquidity	M15	0.01416615	64	0.02038533	64
2122	history:M15:smc_sweep_up_avwap_dispersion_atr	smc_liquidity	M15	0.04097614	64	0.06095127	64
2123	history:M15:smc_sweep_up_avwap_anchor_close_dist_atr	smc_liquidity	M15	0.02613598	64	0.03895325	64
2124	history:M15:smc_sweep_up_avwap_level_dist_atr	smc_liquidity	M15	0.01334149	64	0.02050144	64
2125	history:M15:smc_sweep_up_avwap_mean_activity_ratio	smc_liquidity	M15	0.03419723	64	0.04604403	64
2126	history:M15:smc_sweep_down_avwap_age_bars	smc_liquidity	M15	0.02685353	64	0.02086951	64
2127	history:M15:smc_sweep_down_avwap_dist_atr	smc_liquidity	M15	0.01945349	64	0.01623977	64
2128	history:M15:smc_sweep_down_avwap_dispersion_atr	smc_liquidity	M15	0.05131047	64	0.04392318	64
2129	history:M15:smc_sweep_down_avwap_anchor_close_dist_atr	smc_liquidity	M15	0.03290182	64	0.03584642	64
2130	history:M15:smc_sweep_down_avwap_level_dist_atr	smc_liquidity	M15	0.02218829	64	0.02127415	64
2131	history:M15:smc_sweep_down_avwap_mean_activity_ratio	smc_liquidity	M15	0.01401883	64	0.01711908	64
2132	history:M15:close_return_3_bps	momentum_flow	M15	0.01612389	64	0.0386792	64
2133	history:M15:close_return_5_bps	momentum_flow	M15	0.02919836	64	0.07082787	64
2134	history:M15:close_return_acceleration_1_bps	momentum_flow	M15	0.0447118	64	0.07309076	64
2135	history:M15:close_distance_below_high_range_fraction	price_action_candle	M15	0.03604919	64	0.03431757	64
2136	history:M15:close_range_observed	price_action_candle	M15	0.002138827	64	0.002304961	64
2137	history:M15:close_distance_from_ema5_bps	trend_ema	M15	0.02688593	64	0.06192208	64
2138	history:M15:spread_bps	session_regime	M15	0.0431358	64	0.05161346	64
2139	history:M15:spread_bps_delta_1	session_regime	M15	0.1458108	64	0.1487948	64
2140	history:M15:spread_extremes_sum_bps	session_regime	M15	0.04303097	64	0.05459163	64
2141	history:M15:quote_range_asymmetry_bps	session_regime	M15	0.03386924	64	0.07409491	64
2142	history:M15:chart.local_kama_efficiency_30	trend_ema	M15	0.02538169	64	0.02406431	64
2143	history:M15:session_change_flag	session_regime	M15	0.1554521	64	0.1387635	64
2144	history:M15:rsi14_z48	momentum_flow	M15	0.02525047	64	0.01676369	64
2145	history:M15:macd_line_atr_change_3	trend_ema	M15	0.01749846	64	0.020538	64
2146	history:M15:macd_line_atr_change_5	trend_ema	M15	0.03312589	64	0.039017	64
2147	history:M15:mid_ema50_dist_atr	trend_ema	M15	0.03197758	64	0.02960202	64
2148	history:M15:range_z20	vol_compression	M15	0.1747339	64	0.1569214	64
2149	history:M15:ema5_20_spread_atr	trend_ema	M15	0.02037183	64	0.0328848	64
2150	history:M15:close_position_range20	chart_geometry	M15	0.03653199	64	0.04595134	64
2151	history:M15:mid_ema200_dist_atr	trend_ema	M15	0.02529894	64	0.02240356	64
2152	history:M15:mid_ema200_distance_change_1_atr	momentum_flow	M15	0.0253291	64	0.03667167	64
2153	history:M15:dist_to_R1_atr	smc_liquidity	M15	0.05304491	64	0.07144647	64
2154	history:M15:dist_to_R2_atr	smc_liquidity	M15	0.08867733	64	0.1088521	64
2155	history:M15:dist_to_S1_atr	smc_liquidity	M15	0.07537653	64	0.08218321	64
2156	history:M15:dist_to_S2_atr	smc_liquidity	M15	0.09346848	64	0.1054753	64
2157	history:M15:dist_to_m5_hi_atr	smc_liquidity	M15	0.04852984	64	0.06220808	64
2158	history:M15:dist_to_m5_lo_atr	smc_liquidity	M15	0.04418808	64	0.0539615	64
2159	history:M15:dist_to_m15_hi_atr	smc_liquidity	M15	0.01836272	64	0.02645966	64
2160	history:M15:dist_to_m15_lo_atr	smc_liquidity	M15	0.04260263	64	0.04002857	64
2161	history:M15:dist_to_h1_hi_atr	smc_liquidity	M15	0.03056127	64	0.04547883	64
2162	history:M15:dist_to_h1_lo_atr	smc_liquidity	M15	0.04438649	64	0.04167883	64
2163	history:M15:dist_to_h4_hi_atr	smc_liquidity	M15	0.01344534	64	0.01683371	64
2164	history:M15:dist_to_h4_lo_atr	smc_liquidity	M15	0.04067077	64	0.03580483	64
2165	history:M15:dist_to_d1_hi_atr	smc_liquidity	M15	0.03796317	64	0.05926057	64
2166	history:M15:dist_to_d1_lo_atr	smc_liquidity	M15	0.02759075	64	0.0201782	64
2167	history:H1:atr_bps_14	vol_compression	H1	0.3018871	64	0.8508966	64
2168	history:H1:rsi14_centered	momentum_flow	H1	0.02008962	64	0.02442104	64
2169	history:H1:mom_5_atr	momentum_flow	H1	0.02898582	64	0.02778965	64
2170	history:H1:mom_20_atr	momentum_flow	H1	0.0183584	64	0.01655461	64
2171	history:H1:close_open_atr	price_action_candle	H1	0.01802754	64	0.02419942	64
2172	history:H1:ema20_dist_atr	trend_ema	H1	0.03950606	64	0.0376322	64
2173	history:H1:ema50_dist_atr	trend_ema	H1	0.02743381	64	0.02669574	64
2174	history:H1:ema100_dist_atr	trend_ema	H1	0.08611148	64	0.0749329	64
2175	history:H1:ema200_dist_atr	trend_ema	H1	0.03532986	64	0.03737231	64
2176	history:H1:ema20_slope_atr	trend_ema	H1	0.01931292	64	0.0220156	64
2177	history:H1:ema50_slope_atr	trend_ema	H1	0.04421412	64	0.0362132	64
2178	history:H1:ema100_slope_atr	trend_ema	H1	0.04334534	64	0.04230495	64
2179	history:H1:ema200_slope_atr	trend_ema	H1	0.0431086	64	0.03999758	64
2180	history:H1:ema50_200_spread_delta_5_atr	trend_ema	H1	0.02253106	64	0.02493236	64
2181	history:H1:ema_stack_aligned_v2	trend_ema	H1	0.04260964	64	0.03771646	64
2182	history:H1:vwap_rolling5_dist_atr	session_regime	H1	0.02801737	64	0.03256925	64
2183	history:H1:vwap20_dist_atr	session_regime	H1	0.01753266	64	0.0178117	64
2184	history:H1:vwap96_dist_atr	session_regime	H1	0.02572442	64	0.0256584	64
2185	history:H1:vwap_rolling5_slope_atr	session_regime	H1	0.03773558	64	0.03622259	64
2186	history:H1:bb_position	momentum_flow	H1	0.03219012	64	0.03822526	64
2187	history:H1:bb_width_atr	vol_compression	H1	0.03668062	64	0.02648146	64
2188	history:H1:adx14	trend_ema	H1	0.04595288	64	0.03811636	64
2189	history:H1:di_spread_signed	trend_ema	H1	0.03041668	64	0.02076058	64
2190	history:H1:trend_state_age_bars	trend_ema	H1	0.03095242	64	0.02077012	64
2191	history:H1:vol_z_20	momentum_flow	H1	0.1051355	64	0.09404632	64
2192	history:H1:vol_ratio_5_20	momentum_flow	H1	0.1315804	64	0.1117528	64
2193	history:H1:vol_pct_96	momentum_flow	H1	0.07381977	64	0.09966584	64
2194	history:H1:volatility.bars_in_squeeze	vol_compression	H1	0.06918443	64	0.08055126	64
2195	history:H1:volatility.squeeze_release_age_bars	vol_compression	H1	0.06776284	64	0.1299304	64
2196	history:H1:volatility.bandwidth_rel	vol_compression	H1	0.2255684	64	0.600623	64
2197	history:H1:mtf_candle_raw_body_signed_range	price_action_candle	H1	0.03280916	64	0.02740294	64
2198	history:H1:mtf_candle_raw_upper_wick_share	price_action_candle	H1	0.03482872	64	0.03249554	64
2199	history:H1:mtf_candle_raw_lower_wick_share	price_action_candle	H1	0.02871935	64	0.03670538	64
2200	history:H1:mtf_candle_raw_open_position_previous_range	price_action_candle	H1	0.04306946	64	0.04892628	64
2201	history:H1:mtf_candle_raw_close_change_local_geometry	price_action_candle	H1	0.03058667	64	0.02884294	64
2202	history:H1:mtf_candle_raw_high_change_local_geometry	price_action_candle	H1	0.04443787	64	0.03624315	64
2203	history:H1:mtf_candle_raw_low_change_local_geometry	price_action_candle	H1	0.03365031	64	0.02935628	64
2204	history:H1:mtf_candle_raw_body_change_local_geometry	price_action_candle	H1	0.03345512	64	0.03012524	64
2205	history:H1:mtf_candle_raw_open_above_previous_high_local_geometry	price_action_candle	H1	0.05169866	64	0.1154355	64
2206	history:H1:mtf_candle_raw_open_below_previous_low_local_geometry	price_action_candle	H1	0.03416462	64	0.0773932	64
2207	history:H1:mtf_candle_raw_body_overlap_previous_local_geometry	price_action_candle	H1	0.02101888	64	0.02298104	64
2208	history:H1:mtf_candle_raw_body_contains_previous_flag	price_action_candle	H1	0.04099993	64	0.03349607	64
2209	history:H1:mtf_candle_raw_body_contained_by_previous_flag	price_action_candle	H1	0.06047181	64	0.07515551	64
2210	history:H1:mtf_candle_raw_range_contains_previous_flag	price_action_candle	H1	0.03487517	64	0.03171988	64
2211	history:H1:mtf_candle_raw_range_contained_by_previous_flag	price_action_candle	H1	0.06228396	64	0.05873861	64
2212	history:H1:mtf_candle_raw_bull_body_covers_previous_bear_body_event	price_action_candle	H1	0.05625727	64	0.0394156	64
2213	history:H1:mtf_candle_raw_bear_body_covers_previous_bull_body_event	price_action_candle	H1	0.03472644	64	0.02753775	64
2214	history:H1:mtf_candle_raw_high_rejection_previous_high_event	price_action_candle	H1	0.05586501	64	0.05226591	64
2215	history:H1:mtf_candle_raw_low_rejection_previous_low_event	price_action_candle	H1	0.02321355	64	0.02744567	64
2216	history:H1:mtf_candle_raw_observed_body_direction_duration_bars	price_action_candle	H1	0.02198253	64	0.02800608	64
2217	history:H1:mtf_candle_raw_observed_range_relation_duration_bars	price_action_candle	H1	0.0296131	64	0.06272686	64
2218	history:H1:swing_dist_last_swing_high_atr	structure_swing	H1	0.02714541	64	0.02411012	64
2219	history:H1:swing_dist_last_swing_low_atr	structure_swing	H1	0.02674102	64	0.02529261	64
2220	history:H1:swing_bars_since_swing_high	structure_swing	H1	0.02246336	64	0.01398532	64
2221	history:H1:swing_bars_since_swing_low	structure_swing	H1	0.08753088	64	0.05812259	64
2222	history:H1:swing_retracement_from_last_impulse	structure_swing	H1	0.02087126	64	0.009387628	64
2223	history:H1:swing_impulse_present	structure_swing	H1	0.074555	64	0.0864768	64
2224	history:H1:swing_high_break_event	structure_swing	H1	0.03605329	64	0.02866399	64
2225	history:H1:swing_low_break_event	structure_swing	H1	0.07499441	64	0.06389342	64
2226	history:H1:swing_high_break_displacement_atr	structure_swing	H1	0.04592708	64	0.0593309	64
2227	history:H1:swing_low_break_displacement_atr	structure_swing	H1	0.04937684	64	0.04824189	64
2228	history:H1:bars_since_swing_high_break	structure_swing	H1	0.02345736	64	0.03595561	64
2229	history:H1:bars_since_swing_low_break	structure_swing	H1	0.08525156	64	0.03537284	64
2230	history:H1:swing_high_sequence_delta_atr	structure_swing	H1	0.01636599	64	0.01930715	64
2231	history:H1:swing_low_sequence_delta_atr	structure_swing	H1	0.02885265	64	0.03376096	64
2232	history:H1:consecutive_higher_lows_count	structure_swing	H1	0.07045247	64	0.038896	64
2233	history:H1:consecutive_lower_highs_count	structure_swing	H1	0.02138797	64	0.02806014	64
2234	history:H1:consecutive_higher_highs_count	structure_swing	H1	0.04929537	64	0.05332685	64
2235	history:H1:consecutive_lower_lows_count	structure_swing	H1	0.05196346	64	0.05410888	64
2236	history:H1:swing_high_level_intact	structure_swing	H1	0.03292562	64	0.03148776	64
2237	history:H1:swing_low_level_intact	structure_swing	H1	0.02374516	64	0.02337196	64
2238	history:H1:mtf_smc_structure_bias	smc_liquidity	H1	0.04227498	64	0.04833417	64
2239	history:H1:mtf_smc_bos_up	smc_liquidity	H1	0.03173341	64	0.02956391	64
2240	history:H1:mtf_smc_bos_down	smc_liquidity	H1	0.06519201	64	0.05860864	64
2241	history:H1:mtf_smc_choch_up	smc_liquidity	H1	0.09538517	64	0.09023309	64
2242	history:H1:mtf_smc_choch_down	smc_liquidity	H1	0.08643076	64	0.09094054	64
2243	history:H1:mtf_smc_sweep_up_state	smc_liquidity	H1	0.02135911	64	0.02260418	64
2244	history:H1:mtf_smc_sweep_down_state	smc_liquidity	H1	0.03647886	64	0.03733942	64
2245	history:H1:mtf_smc_sweep_up_depth_atr	smc_liquidity	H1	0.07285933	64	0.08187759	64
2246	history:H1:mtf_smc_sweep_down_depth_atr	smc_liquidity	H1	0.01718397	64	0.01966683	64
2247	history:H1:mtf_smc_pivot_envelope_position	smc_liquidity	H1	0.02590191	64	0.02793445	64
2248	history:H1:mtf_smc_range_width_atr	smc_liquidity	H1	0.0424679	64	0.02896618	64
2249	history:H1:mtf_smc_bos_displacement_atr	smc_liquidity	H1	0.02909589	64	0.03761274	64
2250	history:H1:mtf_smc_sweep_up_event	smc_liquidity	H1	0.04145655	64	0.05404662	64
2251	history:H1:mtf_smc_sweep_down_event	smc_liquidity	H1	0.0303187	64	0.04323004	64
2252	history:H1:mtf_smc_sweep_event_age_bars	smc_liquidity	H1	0.0386166	64	0.07771192	64
2253	history:H1:mtf_smc_swing_state=0	smc_liquidity	H1	0.03339813	64	0.03430896	64
2254	history:H1:mtf_smc_swing_state=1	smc_liquidity	H1	0.05309881	64	0.05820524	64
2255	history:H1:mtf_smc_swing_state=2	smc_liquidity	H1	0.04245756	64	0.04298342	64
2256	history:H1:mtf_smc_swing_state=3	smc_liquidity	H1	0.03021967	64	0.02787909	64
2257	history:H1:mtf_smc_swing_state=4	smc_liquidity	H1	0.005386504	64	0.005653046	64
2258	history:H1:mtf_smc_sweep_last_event_side	smc_liquidity	H1	0.01749832	64	0.02114779	64
2259	history:H1:mtf_geometry_support_dist_atr	chart_geometry	H1	0.02405479	64	0.0248482	64
2260	history:H1:mtf_geometry_resistance_dist_atr	chart_geometry	H1	0.03026092	64	0.03451828	64
2261	history:H1:mtf_geometry_support_age_bars	chart_geometry	H1	0.09360773	64	0.06478944	64
2262	history:H1:mtf_geometry_resistance_age_bars	chart_geometry	H1	0.03526484	64	0.05831123	64
2263	history:H1:mtf_geometry_support_rail_slope_atr_per_bar	chart_geometry	H1	0.01608451	64	0.02254426	64
2264	history:H1:mtf_geometry_resistance_rail_slope_atr_per_bar	chart_geometry	H1	0.03905241	64	0.02620228	64
2265	history:H1:mtf_geometry_range_mid_dist_atr	chart_geometry	H1	0.01965873	64	0.01999336	64
2266	history:H1:ema20_50_bull_state	trend_ema	H1	0.04154079	64	0.04612258	64
2267	history:H1:ema20_50_cross_up	trend_ema	H1	0.0237056	64	0.02146343	64
2268	history:H1:ema20_50_cross_down	trend_ema	H1	0.02136306	64	0.02817923	64
2269	history:H1:ema20_50_state_age_bars	trend_ema	H1	0.01941143	64	0.02205828	64
2270	history:H1:ema50_200_bull_state	trend_ema	H1	0.06552914	64	0.06407694	64
2271	history:H1:ema50_200_cross_up	trend_ema	H1	0.03475089	64	0.02805146	64
2272	history:H1:ema50_200_cross_down	trend_ema	H1	0.03792731	64	0.03645088	64
2273	history:H1:ema50_200_state_age_bars	trend_ema	H1	0.1032599	64	0.0401884	64
2274	history:H1:price_x_ema20_cross_up	trend_ema	H1	0.03387118	64	0.03858206	64
2275	history:H1:price_x_ema20_cross_down	trend_ema	H1	0.02563767	64	0.03621908	64
2276	history:H1:price_x_ema50_cross_up	trend_ema	H1	0.04048208	64	0.04156817	64
2277	history:H1:price_x_ema50_cross_down	trend_ema	H1	0.04113339	64	0.05304896	64
2278	history:H1:price_x_ema200_cross_up	trend_ema	H1	0.04901634	64	0.03478239	64
2279	history:H1:price_x_ema200_cross_down	trend_ema	H1	0.04534379	64	0.04288753	64
2280	history:H1:price_vs_ema20_state_age_bars	trend_ema	H1	0.05222414	64	0.03644154	64
2281	history:H1:price_vs_ema50_state_age_bars	trend_ema	H1	0.0255274	64	0.02543715	64
2282	history:H1:price_vs_ema200_state_age_bars	trend_ema	H1	0.04575008	64	0.0161064	64
2283	history:H1:rsi_extreme_event_age_bars	momentum_flow	H1	0.06401211	64	0.04710398	64
2284	history:H1:rsi_extreme_last_event_side	momentum_flow	H1	0.03354787	64	0.03113031	64
2285	history:H1:bear_divergence_event	momentum_flow	H1	0.04123748	64	0.03139658	64
2286	history:H1:bull_divergence_event	momentum_flow	H1	0.07097599	64	0.06366143	64
2287	history:H1:bear_divergence_strength	momentum_flow	H1	0.06605379	64	0.0249544	64
2288	history:H1:bull_divergence_strength	momentum_flow	H1	0.0164455	64	0.01732032	64
2289	history:H1:divergence_event_age_bars	momentum_flow	H1	0.03058762	64	0.02890046	64
2290	history:H1:divergence_last_event_side	momentum_flow	H1	0.04117053	64	0.02939409	64
2291	history:H1:hidden_bear_divergence_event	momentum_flow	H1	0.06407093	64	0.0581743	64
2292	history:H1:hidden_bull_divergence_event	momentum_flow	H1	0.03970504	64	0.03067697	64
2293	history:H1:hidden_bear_divergence_strength	momentum_flow	H1	0.02463033	64	0.02257324	64
2294	history:H1:hidden_bull_divergence_strength	momentum_flow	H1	0.01767549	64	0.0135407	64
2295	history:H1:macd_line_atr	momentum_flow	H1	0.02663506	64	0.02799175	64
2296	history:H1:macd_hist_atr	momentum_flow	H1	0.07887872	64	0.07950885	64
2297	history:H1:stoch_k_14	momentum_flow	H1	0.04904172	64	0.05233898	64
2298	history:H1:mtf_level_above_dist_atr	smc_liquidity	H1	0.0582684	64	0.08685371	64
2299	history:H1:mtf_level_above2_dist_atr	smc_liquidity	H1	0.06490682	64	0.07548455	64
2300	history:H1:mtf_level_above2_present	smc_liquidity	H1	0.1124753	64	0.06314749	64
2301	history:H1:mtf_level_above_touch_count	smc_liquidity	H1	0.08500936	64	0.07046488	64
2302	history:H1:mtf_level_above_recurrence_dist_atr	smc_liquidity	H1	0.05171643	64	0.04648062	64
2303	history:H1:mtf_level_above_age_bars	smc_liquidity	H1	0.08112688	64	0.1568137	64
2304	history:H1:mtf_level_above_bars_since_touch	smc_liquidity	H1	0.04529004	64	0.02047837	64
2305	history:H1:mtf_level_above_mean_reaction_atr	smc_liquidity	H1	0.1007807	64	0.1558917	64
2306	history:H1:mtf_level_above_max_reaction_atr	smc_liquidity	H1	0.1018124	64	0.3159743	64
2307	history:H1:mtf_level_above_last_reaction_atr	smc_liquidity	H1	0.09997514	64	0.09959799	64
2308	history:H1:mtf_level_below_dist_atr	smc_liquidity	H1	0.02255227	64	0.02502353	64
2309	history:H1:mtf_level_below_present	smc_liquidity	H1	0.0163465	64	0.06145325	64
2310	history:H1:mtf_level_below2_dist_atr	smc_liquidity	H1	0.03277423	64	0.03668259	64
2311	history:H1:mtf_level_below2_present	smc_liquidity	H1	0.008573162	64	0.0240746	64
2312	history:H1:mtf_level_below_touch_count	smc_liquidity	H1	0.04243609	64	0.0433286	64
2313	history:H1:mtf_level_below_recurrence_dist_atr	smc_liquidity	H1	0.1630443	64	0.1851702	64
2314	history:H1:mtf_level_below_age_bars	smc_liquidity	H1	0.02791257	64	0.03393023	64
2315	history:H1:mtf_level_below_bars_since_touch	smc_liquidity	H1	0.03110343	64	0.04608855	64
2316	history:H1:mtf_level_below_mean_reaction_atr	smc_liquidity	H1	0.02864128	64	0.02681121	64
2317	history:H1:mtf_level_below_max_reaction_atr	smc_liquidity	H1	0.04072757	64	0.07957612	64
2318	history:H1:mtf_level_below_last_reaction_atr	smc_liquidity	H1	0.0157924	64	0.01221561	64
2319	history:H1:mtf_level_break_up_event	smc_liquidity	H1	0.05991244	64	0.08198408	64
2320	history:H1:mtf_level_break_down_event	smc_liquidity	H1	0.08401008	64	0.07381936	64
2321	history:H1:mtf_level_broken_touch_count	smc_liquidity	H1	0.08627941	64	0.09012089	64
2322	history:H1:mtf_level_bars_since_break_signed	smc_liquidity	H1	0.05516929	64	0.05229262	64
2323	history:H1:mtf_level_retest_hold_signed	smc_liquidity	H1	0.02241523	64	0.02407108	64
2324	history:H1:mtf_level_retest_fail_signed	smc_liquidity	H1	0.05189494	64	0.0623256	64
2325	history:H1:mtf_level_above_pending_retest_dist_atr	smc_liquidity	H1	0.02971854	64	0.03044181	64
2326	history:H1:mtf_level_above_pending_retest_age_bars	smc_liquidity	H1	0.05359377	64	0.04681096	64
2327	history:H1:mtf_level_below_pending_retest_dist_atr	smc_liquidity	H1	0.06577627	64	0.09750563	64
2328	history:H1:mtf_level_below_pending_retest_age_bars	smc_liquidity	H1	0.02051578	64	0.01852977	64
2329	history:H1:mtf_level_round_number_dist_50_atr	smc_liquidity	H1	0.006989374	64	0.001330271	64
2330	history:H1:mtf_level_round_number_dist_100_atr	smc_liquidity	H1	0.01275211	64	0.00440163	64
2331	history:H1:geomline_above_active_count	chart_geometry	H1	0.0295511	64	0.02255833	64
2332	history:H1:geomline_above_dist_atr	chart_geometry	H1	0.03715263	64	0.03146107	64
2333	history:H1:geomline_above_slope_atr_per_bar	chart_geometry	H1	0.02282784	64	0.01771027	64
2334	history:H1:geomline_above_touch_count	chart_geometry	H1	0.02341493	64	0.01744168	64
2335	history:H1:geomline_above_age_bars	chart_geometry	H1	0.02486883	64	0.01884026	64
2336	history:H1:geomline_above_last_touch_age_bars	chart_geometry	H1	0.08485763	64	0.05804616	64
2337	history:H1:geomline_above_max_dev_atr	chart_geometry	H1	0.03908537	64	0.03384963	64
2338	history:H1:geomline_above_anchor_span_bars	chart_geometry	H1	0.05452013	64	0.04416425	64
2339	history:H1:geomline_below_active_count	chart_geometry	H1	0.03281098	64	0.02143166	64
2340	history:H1:geomline_below_dist_atr	chart_geometry	H1	0.01537057	64	0.01746499	64
2341	history:H1:geomline_below_slope_atr_per_bar	chart_geometry	H1	0.03456739	64	0.03011131	64
2342	history:H1:geomline_below_touch_count	chart_geometry	H1	0.02649259	64	0.02247207	64
2343	history:H1:geomline_below_age_bars	chart_geometry	H1	0.05384861	64	0.03758608	64
2344	history:H1:geomline_below_last_touch_age_bars	chart_geometry	H1	0.04052078	64	0.04894539	64
2345	history:H1:geomline_below_max_dev_atr	chart_geometry	H1	0.0400749	64	0.03703891	64
2346	history:H1:geomline_below_anchor_span_bars	chart_geometry	H1	0.02419648	64	0.02505604	64
2347	history:H1:geomline_touch_above	chart_geometry	H1	0.03544901	64	0.02874051	64
2348	history:H1:geomline_touch_below	chart_geometry	H1	0.03688143	64	0.02993425	64
2349	history:H1:geomline_break_up	chart_geometry	H1	0.06036515	64	0.053029	64
2350	history:H1:geomline_break_down	chart_geometry	H1	0.04103281	64	0.0544947	64
2351	history:H1:geomline_break_line_touch_count	chart_geometry	H1	0.03575854	64	0.03127047	64
2352	history:H1:geomline_break_line_age_bars	chart_geometry	H1	0.03358001	64	0.02436747	64
2353	history:H1:geomline_retest_hold_up	chart_geometry	H1	0.03795697	64	0.02071242	64
2354	history:H1:geomline_retest_fail_up	chart_geometry	H1	0.01524348	64	0.01710855	64
2355	history:H1:geomline_retest_hold_down	chart_geometry	H1	0.04896502	64	0.03710366	64
2356	history:H1:geomline_retest_fail_down	chart_geometry	H1	0.08642393	64	0.06586635	64
2357	history:H1:geomline_bars_since_break_signed	chart_geometry	H1	0.06630952	64	0.05536441	64
2358	history:H1:geomchan_active	chart_geometry	H1	0.03130847	64	0.03703223	64
2359	history:H1:geomchan_width_atr	chart_geometry	H1	0.01442494	64	0.01825247	64
2360	history:H1:geomchan_pos_0_1	chart_geometry	H1	0.03398252	64	0.04717749	64
2361	history:H1:geomchan_slope_atr_per_bar	chart_geometry	H1	0.05535171	64	0.05168126	64
2362	history:H1:geomchan_converging	chart_geometry	H1	0.03484209	64	0.02042375	64
2363	history:H1:geomchan_apex_proximity	chart_geometry	H1	0.05768485	64	0.05056729	64
2364	history:H1:atr_z	vol_compression	H1	0.05763049	64	0.067263	64
2365	history:H1:ret_1	momentum_flow	H1	0.02389942	64	0.05799035	64
2366	history:H1:ret_20	momentum_flow	H1	0.02975592	64	0.04616294	64
2367	history:H1:rvol_20	vol_compression	H1	0.182748	64	0.5265523	64
2368	history:H1:_v1_pk_sigma20	vol_compression	H1	0.1715411	64	0.5025128	64
2369	history:H1:_v1_bb10_bandwidth_change_3	vol_compression	H1	0.07024408	64	0.1308178	64
2370	history:H1:_v1_ema3_ema6_spread_atr	trend_ema	H1	0.01943344	64	0.02226906	64
2371	history:H1:_v1_range_z	vol_compression	H1	0.06419761	64	0.06940206	64
2372	history:H1:_v1_kurt_r	vol_compression	H1	0.07069383	64	0.06850219	64
2373	history:H1:_v1_tema20_change_3_atr	trend_ema	H1	0.02941944	64	0.02865736	64
2374	history:H1:_v1_bb_squeeze_20_2	vol_compression	H1	0.02356039	64	0.04087862	64
2375	history:H1:_v1_kama30_change_5_atr	trend_ema	H1	0.02326824	64	0.03051305	64
2376	history:H1:chart.foundation_bos_up_event_age_bars	structure_swing	H1	0.02275619	64	0.03763808	64
2377	history:H1:chart.foundation_bos_down_event_age_bars	structure_swing	H1	0.1718837	64	0.1735303	64
2378	history:H1:chart.foundation_choch_event_age_bars	structure_swing	H1	0.170603	64	0.1649697	64
2379	history:H1:smc_choch	structure_swing	H1	0.08436023	64	0.08914288	64
2380	history:H1:smc_sweep_up_avwap_age_bars	smc_liquidity	H1	0.01643993	64	0.02814743	64
2381	history:H1:smc_sweep_up_avwap_dist_atr	smc_liquidity	H1	0.02062913	64	0.01702989	64
2382	history:H1:smc_sweep_up_avwap_dispersion_atr	smc_liquidity	H1	0.02707461	64	0.0291908	64
2383	history:H1:smc_sweep_up_avwap_anchor_close_dist_atr	smc_liquidity	H1	0.04060742	64	0.04138978	64
2384	history:H1:smc_sweep_up_avwap_level_dist_atr	smc_liquidity	H1	0.04783737	64	0.04297703	64
2385	history:H1:smc_sweep_up_avwap_mean_activity_ratio	smc_liquidity	H1	0.03592014	64	0.0698199	64
2386	history:H1:smc_sweep_down_avwap_age_bars	smc_liquidity	H1	0.05646739	64	0.03784031	64
2387	history:H1:smc_sweep_down_avwap_dist_atr	smc_liquidity	H1	0.02462611	64	0.015742	64
2388	history:H1:smc_sweep_down_avwap_dispersion_atr	smc_liquidity	H1	0.05580038	64	0.04839475	64
2389	history:H1:smc_sweep_down_avwap_anchor_close_dist_atr	smc_liquidity	H1	0.04401923	64	0.04957205	64
2390	history:H1:smc_sweep_down_avwap_level_dist_atr	smc_liquidity	H1	0.02343339	64	0.04007778	64
2391	history:H1:smc_sweep_down_avwap_mean_activity_ratio	smc_liquidity	H1	0.2405109	64	0.01611097	64
2392	history:H1:close_return_3_bps	momentum_flow	H1	0.06479293	64	0.1142161	64
2393	history:H1:close_return_5_bps	momentum_flow	H1	0.07495957	64	0.1014999	64
2394	history:H1:close_return_acceleration_1_bps	momentum_flow	H1	0.03877159	64	0.03887288	64
2395	history:H1:close_distance_below_high_range_fraction	price_action_candle	H1	0.07034537	64	0.06798129	64
2396	history:H1:close_range_observed	price_action_candle	H1	0	0	0	0
2397	history:H1:close_distance_from_ema5_bps	trend_ema	H1	0.04947838	64	0.08572538	64
2398	history:H1:spread_bps	session_regime	H1	0.03391694	64	0.03577413	64
2399	history:H1:spread_bps_delta_1	session_regime	H1	0.02917223	64	0.03106346	64
2400	history:H1:spread_extremes_sum_bps	session_regime	H1	0.02896393	64	0.03555251	64
2401	history:H1:quote_range_asymmetry_bps	session_regime	H1	0.03138928	64	0.04544861	64
2402	history:H1:chart.local_kama_efficiency_30	trend_ema	H1	0.03706964	64	0.03819982	64
2403	history:H1:session_change_flag	session_regime	H1	0.165067	64	0.1581701	64
2404	history:H1:rsi14_z48	momentum_flow	H1	0.04570403	64	0.04541761	64
2405	history:H1:macd_line_atr_change_3	trend_ema	H1	0.05209543	64	0.05904821	64
2406	history:H1:macd_line_atr_change_5	trend_ema	H1	0.03209585	64	0.02976735	64
2407	history:H1:mid_ema50_dist_atr	trend_ema	H1	0.01884035	64	0.02207273	64
2408	history:H1:range_z20	vol_compression	H1	0.1040854	64	0.108098	64
2409	history:H1:ema5_20_spread_atr	trend_ema	H1	0.01626876	64	0.01728458	64
2410	history:H1:close_position_range20	chart_geometry	H1	0.02043208	64	0.01885238	64
2411	history:H1:mid_ema200_dist_atr	trend_ema	H1	0.02429054	64	0.02770265	64
2412	history:H1:mid_ema200_distance_change_1_atr	momentum_flow	H1	0.02255686	64	0.0301771	64
2413	history:H1:dist_to_R1_atr	smc_liquidity	H1	0.0389351	64	0.05001644	64
2414	history:H1:dist_to_R2_atr	smc_liquidity	H1	0.03410823	64	0.02742923	64
2415	history:H1:dist_to_S1_atr	smc_liquidity	H1	0.0555713	64	0.04603034	64
2416	history:H1:dist_to_S2_atr	smc_liquidity	H1	0.02616281	64	0.01601487	64
2417	history:H1:dist_to_m5_hi_atr	smc_liquidity	H1	0.0231059	64	0.03040147	64
2418	history:H1:dist_to_m5_lo_atr	smc_liquidity	H1	0.06509773	64	0.04525018	64
2419	history:H1:dist_to_m15_hi_atr	smc_liquidity	H1	0.01798945	64	0.03186735	64
2420	history:H1:dist_to_m15_lo_atr	smc_liquidity	H1	0.05197365	64	0.03666597	64
2421	history:H1:dist_to_h1_hi_atr	smc_liquidity	H1	0.01642067	64	0.03301853	64
2422	history:H1:dist_to_h1_lo_atr	smc_liquidity	H1	0.03696441	64	0.03872771	64
2423	history:H1:dist_to_h4_hi_atr	smc_liquidity	H1	0.01734004	64	0.05007312	64
2424	history:H1:dist_to_h4_lo_atr	smc_liquidity	H1	0.07650376	64	0.05446619	64
2425	history:H1:dist_to_d1_hi_atr	smc_liquidity	H1	0.02711139	64	0.04351517	64
2426	history:H1:dist_to_d1_lo_atr	smc_liquidity	H1	0.08575583	64	0.05341556	64
2427	history:H4:atr_bps_14	vol_compression	H4	0.09005775	64	0.2245769	64
2428	history:H4:rsi14_centered	momentum_flow	H4	0.07020664	64	0.06330247	64
2429	history:H4:mom_5_atr	momentum_flow	H4	0.08020922	64	0.07609835	64
2430	history:H4:mom_20_atr	momentum_flow	H4	0.03325313	64	0.0262687	64
2431	history:H4:close_open_atr	price_action_candle	H4	0.04058217	64	0.03658867	64
2432	history:H4:ema20_dist_atr	trend_ema	H4	0.05412852	64	0.05690304	64
2433	history:H4:ema50_dist_atr	trend_ema	H4	0.03162081	64	0.0393918	64
2434	history:H4:ema100_dist_atr	trend_ema	H4	0.04160943	64	0.03490793	64
2435	history:H4:ema200_dist_atr	trend_ema	H4	0.05629976	64	0.03898572	64
2436	history:H4:ema20_slope_atr	trend_ema	H4	0.06201761	64	0.05752503	64
2437	history:H4:ema50_slope_atr	trend_ema	H4	0.08051324	64	0.06543335	64
2438	history:H4:ema100_slope_atr	trend_ema	H4	0.08807391	64	0.06864674	64
2439	history:H4:ema200_slope_atr	trend_ema	H4	0.03251665	64	0.02282602	64
2440	history:H4:ema50_200_spread_delta_5_atr	trend_ema	H4	0.02643382	64	0.02687803	64
2441	history:H4:ema_stack_aligned_v2	trend_ema	H4	0.03021576	64	0.03250944	64
2442	history:H4:vwap_rolling5_dist_atr	session_regime	H4	0.08984782	64	0.09782356	64
2443	history:H4:vwap20_dist_atr	session_regime	H4	0.03633148	64	0.03107222	64
2444	history:H4:vwap96_dist_atr	session_regime	H4	0.06094136	64	0.04896157	64
2445	history:H4:vwap_rolling5_slope_atr	session_regime	H4	0.05270151	64	0.04205084	64
2446	history:H4:bb_position	momentum_flow	H4	0.06595872	64	0.04898058	64
2447	history:H4:bb_width_atr	vol_compression	H4	0.07484076	64	0.06403122	64
2448	history:H4:adx14	trend_ema	H4	0.05905687	64	0.04391611	64
2449	history:H4:di_spread_signed	trend_ema	H4	0.02981708	64	0.04408894	64
2450	history:H4:trend_state_age_bars	trend_ema	H4	0.03033385	64	0.01351881	64
2451	history:H4:vol_z_20	momentum_flow	H4	0.09935228	64	0.1135735	64
2452	history:H4:vol_ratio_5_20	momentum_flow	H4	0.05911479	64	0.06763765	64
2453	history:H4:vol_pct_96	momentum_flow	H4	0.08348007	64	0.101535	64
2454	history:H4:volatility.bars_in_squeeze	vol_compression	H4	0.0560788	64	0.06644684	64
2455	history:H4:volatility.squeeze_release_age_bars	vol_compression	H4	0.0493304	64	0.0508931	64
2456	history:H4:volatility.bandwidth_rel	vol_compression	H4	0.1360294	64	0.3238687	64
2457	history:H4:mtf_candle_raw_body_signed_range	price_action_candle	H4	0.04804495	64	0.05457606	64
2458	history:H4:mtf_candle_raw_upper_wick_share	price_action_candle	H4	0.06516646	64	0.06279911	64
2459	history:H4:mtf_candle_raw_lower_wick_share	price_action_candle	H4	0.03458478	64	0.04006763	64
2460	history:H4:mtf_candle_raw_open_position_previous_range	price_action_candle	H4	0.1212279	64	0.211262	64
2461	history:H4:mtf_candle_raw_close_change_local_geometry	price_action_candle	H4	0.1283412	64	0.1149347	64
2462	history:H4:mtf_candle_raw_high_change_local_geometry	price_action_candle	H4	0.07980197	64	0.07723385	64
2463	history:H4:mtf_candle_raw_low_change_local_geometry	price_action_candle	H4	0.07883943	64	0.06155653	64
2464	history:H4:mtf_candle_raw_body_change_local_geometry	price_action_candle	H4	0.037754	64	0.07048883	64
2465	history:H4:mtf_candle_raw_open_above_previous_high_local_geometry	price_action_candle	H4	0.06815885	64	0.2267916	64
2466	history:H4:mtf_candle_raw_open_below_previous_low_local_geometry	price_action_candle	H4	0.03920621	64	0.07632228	64
2467	history:H4:mtf_candle_raw_body_overlap_previous_local_geometry	price_action_candle	H4	0.04171781	64	0.02390755	64
2468	history:H4:mtf_candle_raw_body_contains_previous_flag	price_action_candle	H4	0.04450933	64	0.04287151	64
2469	history:H4:mtf_candle_raw_body_contained_by_previous_flag	price_action_candle	H4	0.09039777	64	0.06822467	64
2470	history:H4:mtf_candle_raw_range_contains_previous_flag	price_action_candle	H4	0.03499372	64	0.03260622	64
2471	history:H4:mtf_candle_raw_range_contained_by_previous_flag	price_action_candle	H4	0.02709226	64	0.02298219	64
2472	history:H4:mtf_candle_raw_bull_body_covers_previous_bear_body_event	price_action_candle	H4	0.07512479	64	0.06448924	64
2473	history:H4:mtf_candle_raw_bear_body_covers_previous_bull_body_event	price_action_candle	H4	0.03094901	64	0.02070106	64
2474	history:H4:mtf_candle_raw_high_rejection_previous_high_event	price_action_candle	H4	0.04904187	64	0.03155004	64
2475	history:H4:mtf_candle_raw_low_rejection_previous_low_event	price_action_candle	H4	0.09325609	64	0.05355934	64
2476	history:H4:mtf_candle_raw_observed_body_direction_duration_bars	price_action_candle	H4	0.05378068	64	0.03329857	64
2477	history:H4:mtf_candle_raw_observed_range_relation_duration_bars	price_action_candle	H4	0.05472157	64	0.0857653	64
2478	history:H4:swing_dist_last_swing_high_atr	structure_swing	H4	0.06482859	64	0.03957355	64
2479	history:H4:swing_dist_last_swing_low_atr	structure_swing	H4	0.03032465	64	0.02492096	64
2480	history:H4:swing_bars_since_swing_high	structure_swing	H4	0.04094427	64	0.0211591	64
2481	history:H4:swing_bars_since_swing_low	structure_swing	H4	0.05458167	64	0.0274043	64
2482	history:H4:swing_retracement_from_last_impulse	structure_swing	H4	0.1094872	64	0.03589043	64
2483	history:H4:swing_impulse_present	structure_swing	H4	0.02406947	64	0.02602462	64
2484	history:H4:swing_high_break_event	structure_swing	H4	0.08025079	64	0.07255635	64
2485	history:H4:swing_low_break_event	structure_swing	H4	0.07090624	64	0.09966127	64
2486	history:H4:swing_high_break_displacement_atr	structure_swing	H4	0.05897625	64	0.06457909	64
2487	history:H4:swing_low_break_displacement_atr	structure_swing	H4	0.04153274	64	0.04490609	64
2488	history:H4:bars_since_swing_high_break	structure_swing	H4	0.03500265	64	0.04820213	64
2489	history:H4:bars_since_swing_low_break	structure_swing	H4	0.06195978	64	0.1536516	64
2490	history:H4:swing_high_sequence_delta_atr	structure_swing	H4	0.06961057	64	0.07635747	64
2491	history:H4:swing_low_sequence_delta_atr	structure_swing	H4	0.06981492	64	0.0405049	64
2492	history:H4:consecutive_higher_lows_count	structure_swing	H4	0.09850278	64	0.08336612	64
2493	history:H4:consecutive_lower_highs_count	structure_swing	H4	0.01454666	64	0.01728087	64
2494	history:H4:consecutive_higher_highs_count	structure_swing	H4	0.09385952	64	0.1129259	64
2495	history:H4:consecutive_lower_lows_count	structure_swing	H4	0.1259509	64	0.09005191	64
2496	history:H4:swing_high_level_intact	structure_swing	H4	0.07561949	64	0.05232151	64
2497	history:H4:swing_low_level_intact	structure_swing	H4	0.04010727	64	0.05222813	64
2498	history:H4:mtf_smc_structure_bias	smc_liquidity	H4	0.05392221	64	0.06415354	64
2499	history:H4:mtf_smc_bos_up	smc_liquidity	H4	0.07828195	64	0.08266909	64
2500	history:H4:mtf_smc_bos_down	smc_liquidity	H4	0.04846492	64	0.04114303	64
2501	history:H4:mtf_smc_choch_up	smc_liquidity	H4	0.05151385	64	0.04819118	64
2502	history:H4:mtf_smc_choch_down	smc_liquidity	H4	0.05787399	64	0.05694704	64
2503	history:H4:mtf_smc_sweep_up_state	smc_liquidity	H4	0.04478618	64	0.05353859	64
2504	history:H4:mtf_smc_sweep_down_state	smc_liquidity	H4	0.05156582	64	0.09180396	64
2505	history:H4:mtf_smc_sweep_up_depth_atr	smc_liquidity	H4	0.01056378	64	0.01591257	64
2506	history:H4:mtf_smc_sweep_down_depth_atr	smc_liquidity	H4	0.02496418	64	0.0257184	64
2507	history:H4:mtf_smc_pivot_envelope_position	smc_liquidity	H4	0.08462204	64	0.0892595	64
2508	history:H4:mtf_smc_range_width_atr	smc_liquidity	H4	0.03440908	64	0.03618742	64
2509	history:H4:mtf_smc_bos_displacement_atr	smc_liquidity	H4	0.02913499	64	0.02615165	64
2510	history:H4:mtf_smc_sweep_up_event	smc_liquidity	H4	0.03464477	64	0.0486108	64
2511	history:H4:mtf_smc_sweep_down_event	smc_liquidity	H4	0.03781072	64	0.0319136	64
2512	history:H4:mtf_smc_sweep_event_age_bars	smc_liquidity	H4	0.06464008	64	0.06673555	64
2513	history:H4:mtf_smc_swing_state=0	smc_liquidity	H4	0.0956815	64	0.1174452	64
2514	history:H4:mtf_smc_swing_state=1	smc_liquidity	H4	0.081309	64	0.06085346	64
2515	history:H4:mtf_smc_swing_state=2	smc_liquidity	H4	0.02449559	64	0.01881754	64
2516	history:H4:mtf_smc_swing_state=3	smc_liquidity	H4	0.02307028	64	0.02939445	64
2517	history:H4:mtf_smc_swing_state=4	smc_liquidity	H4	0	0	0	0
2518	history:H4:mtf_smc_sweep_last_event_side	smc_liquidity	H4	0.05263781	64	0.03165183	64
2519	history:H4:mtf_geometry_support_dist_atr	chart_geometry	H4	0.06571823	64	0.04933047	64
2520	history:H4:mtf_geometry_resistance_dist_atr	chart_geometry	H4	0.08992734	64	0.07267757	64
2521	history:H4:mtf_geometry_support_age_bars	chart_geometry	H4	0.04464815	64	0.02636897	64
2522	history:H4:mtf_geometry_resistance_age_bars	chart_geometry	H4	0.01925371	64	0.01605051	64
2523	history:H4:mtf_geometry_support_rail_slope_atr_per_bar	chart_geometry	H4	0.07382419	64	0.09869937	64
2524	history:H4:mtf_geometry_resistance_rail_slope_atr_per_bar	chart_geometry	H4	0.02293388	64	0.0227438	64
2525	history:H4:mtf_geometry_range_mid_dist_atr	chart_geometry	H4	0.1126839	64	0.09231329	64
2526	history:H4:ema20_50_bull_state	trend_ema	H4	0.06319788	64	0.05648379	64
2527	history:H4:ema20_50_cross_up	trend_ema	H4	0.04385976	64	0.03832459	64
2528	history:H4:ema20_50_cross_down	trend_ema	H4	0.02263416	64	0.02350107	64
2529	history:H4:ema20_50_state_age_bars	trend_ema	H4	0.06330778	64	0.02133085	64
2530	history:H4:ema50_200_bull_state	trend_ema	H4	0.02620119	64	0.03014099	64
2531	history:H4:ema50_200_cross_up	trend_ema	H4	0.02538804	64	0.01749074	64
2532	history:H4:ema50_200_cross_down	trend_ema	H4	0.02274364	64	0.02371085	64
2533	history:H4:ema50_200_state_age_bars	trend_ema	H4	0.05782293	64	0.09882286	64
2534	history:H4:price_x_ema20_cross_up	trend_ema	H4	0.02307517	64	0.02407099	64
2535	history:H4:price_x_ema20_cross_down	trend_ema	H4	0.06210986	64	0.0446239	64
2536	history:H4:price_x_ema50_cross_up	trend_ema	H4	0.08688672	64	0.06229094	64
2537	history:H4:price_x_ema50_cross_down	trend_ema	H4	0.03076025	64	0.0239555	64
2538	history:H4:price_x_ema200_cross_up	trend_ema	H4	0.03541677	64	0.03344635	64
2539	history:H4:price_x_ema200_cross_down	trend_ema	H4	0.04231612	64	0.03931306	64
2540	history:H4:price_vs_ema20_state_age_bars	trend_ema	H4	0.05116337	64	0.027929	64
2541	history:H4:price_vs_ema50_state_age_bars	trend_ema	H4	0.1834959	64	0.04951492	64
2542	history:H4:price_vs_ema200_state_age_bars	trend_ema	H4	0.03811474	64	0.05296607	64
2543	history:H4:rsi_extreme_event_age_bars	momentum_flow	H4	0.02656054	64	0.02696061	64
2544	history:H4:rsi_extreme_last_event_side	momentum_flow	H4	0.02738109	64	0.02063396	64
2545	history:H4:bear_divergence_event	momentum_flow	H4	0.06679011	64	0.04432709	64
2546	history:H4:bull_divergence_event	momentum_flow	H4	0.06547491	64	0.04158651	64
2547	history:H4:bear_divergence_strength	momentum_flow	H4	0.0911119	64	0.03036863	64
2548	history:H4:bull_divergence_strength	momentum_flow	H4	0.02081966	64	0.01674484	64
2549	history:H4:divergence_event_age_bars	momentum_flow	H4	0.1053719	64	0.04285908	64
2550	history:H4:divergence_last_event_side	momentum_flow	H4	0.06050983	64	0.04828792	64
2551	history:H4:hidden_bear_divergence_event	momentum_flow	H4	0.01905836	64	0.01840416	64
2552	history:H4:hidden_bull_divergence_event	momentum_flow	H4	0.08811604	64	0.07437917	64
2553	history:H4:hidden_bear_divergence_strength	momentum_flow	H4	0.02443512	64	0.02442773	64
2554	history:H4:hidden_bull_divergence_strength	momentum_flow	H4	0.0532004	64	0.02241068	64
2555	history:H4:macd_line_atr	momentum_flow	H4	0.05913055	64	0.04771409	64
2556	history:H4:macd_hist_atr	momentum_flow	H4	0.04875844	64	0.04582791	64
2557	history:H4:stoch_k_14	momentum_flow	H4	0.06908127	64	0.06609966	64
2558	history:H4:mtf_level_above_dist_atr	smc_liquidity	H4	0.06030439	64	0.06006098	64
2559	history:H4:mtf_level_above2_dist_atr	smc_liquidity	H4	0.09957377	64	0.07152176	64
2560	history:H4:mtf_level_above2_present	smc_liquidity	H4	0.2635618	64	0.1712362	64
2561	history:H4:mtf_level_above_touch_count	smc_liquidity	H4	0.1070961	64	0.06558967	64
2562	history:H4:mtf_level_above_recurrence_dist_atr	smc_liquidity	H4	0.06751304	64	0.04682331	64
2563	history:H4:mtf_level_above_age_bars	smc_liquidity	H4	0.04209446	64	0.03894141	64
2564	history:H4:mtf_level_above_bars_since_touch	smc_liquidity	H4	0.05849385	64	0.03138074	64
2565	history:H4:mtf_level_above_mean_reaction_atr	smc_liquidity	H4	0.08686536	64	0.07254122	64
2566	history:H4:mtf_level_above_max_reaction_atr	smc_liquidity	H4	0.05200206	64	0.04646272	64
2567	history:H4:mtf_level_above_last_reaction_atr	smc_liquidity	H4	0.08849882	64	0.06121308	64
2568	history:H4:mtf_level_below_dist_atr	smc_liquidity	H4	0.09280717	64	0.0739527	64
2569	history:H4:mtf_level_below_present	smc_liquidity	H4	0.009241228	64	0.008414539	64
2570	history:H4:mtf_level_below2_dist_atr	smc_liquidity	H4	0.1383384	64	0.109663	64
2571	history:H4:mtf_level_below2_present	smc_liquidity	H4	0.01612082	64	0.0219009	64
2572	history:H4:mtf_level_below_touch_count	smc_liquidity	H4	0.0793889	64	0.07928501	64
2573	history:H4:mtf_level_below_recurrence_dist_atr	smc_liquidity	H4	0.2020097	64	0.1114457	64
2574	history:H4:mtf_level_below_age_bars	smc_liquidity	H4	0.02770396	64	0.02882154	64
2575	history:H4:mtf_level_below_bars_since_touch	smc_liquidity	H4	0.00873298	64	0.02510387	64
2576	history:H4:mtf_level_below_mean_reaction_atr	smc_liquidity	H4	0.0463283	64	0.03848332	64
2577	history:H4:mtf_level_below_max_reaction_atr	smc_liquidity	H4	0.02234212	64	0.02909679	64
2578	history:H4:mtf_level_below_last_reaction_atr	smc_liquidity	H4	0.04508291	64	0.03608538	64
2579	history:H4:mtf_level_break_up_event	smc_liquidity	H4	0.04389255	64	0.02570492	64
2580	history:H4:mtf_level_break_down_event	smc_liquidity	H4	0.05627149	64	0.05433198	64
2581	history:H4:mtf_level_broken_touch_count	smc_liquidity	H4	0.02637585	64	0.02168116	64
2582	history:H4:mtf_level_bars_since_break_signed	smc_liquidity	H4	0.1506335	64	0.1030753	64
2583	history:H4:mtf_level_retest_hold_signed	smc_liquidity	H4	0.02955288	64	0.03830439	64
2584	history:H4:mtf_level_retest_fail_signed	smc_liquidity	H4	0.06635267	64	0.04748541	64
2585	history:H4:mtf_level_above_pending_retest_dist_atr	smc_liquidity	H4	0.07300537	64	0.05230298	64
2586	history:H4:mtf_level_above_pending_retest_age_bars	smc_liquidity	H4	0.05956908	64	0.03930425	64
2587	history:H4:mtf_level_below_pending_retest_dist_atr	smc_liquidity	H4	0.04169748	64	0.05588839	64
2588	history:H4:mtf_level_below_pending_retest_age_bars	smc_liquidity	H4	0.07038778	64	0.07244117	64
2589	history:H4:mtf_level_round_number_dist_50_atr	smc_liquidity	H4	0.01784593	64	0.004762891	64
2590	history:H4:mtf_level_round_number_dist_100_atr	smc_liquidity	H4	0.005307066	64	0.003461234	64
2591	history:H4:geomline_above_active_count	chart_geometry	H4	0.06404545	64	0.03879845	64
2592	history:H4:geomline_above_dist_atr	chart_geometry	H4	0.01832708	64	0.01926797	64
2593	history:H4:geomline_above_slope_atr_per_bar	chart_geometry	H4	0.0646708	64	0.04775278	64
2594	history:H4:geomline_above_touch_count	chart_geometry	H4	0.0126235	64	0.01373699	64
2595	history:H4:geomline_above_age_bars	chart_geometry	H4	0.02206136	64	0.01869367	64
2596	history:H4:geomline_above_last_touch_age_bars	chart_geometry	H4	0.01600726	64	0.02024114	64
2597	history:H4:geomline_above_max_dev_atr	chart_geometry	H4	0.02261305	64	0.02746232	64
2598	history:H4:geomline_above_anchor_span_bars	chart_geometry	H4	0.1022552	64	0.09316093	64
2599	history:H4:geomline_below_active_count	chart_geometry	H4	0.02599507	64	0.03078003	64
2600	history:H4:geomline_below_dist_atr	chart_geometry	H4	0.02327468	64	0.03131222	64
2601	history:H4:geomline_below_slope_atr_per_bar	chart_geometry	H4	0.03231412	64	0.02861077	64
2602	history:H4:geomline_below_touch_count	chart_geometry	H4	0.02455418	64	0.0338345	64
2603	history:H4:geomline_below_age_bars	chart_geometry	H4	0.01858953	64	0.0186539	64
2604	history:H4:geomline_below_last_touch_age_bars	chart_geometry	H4	0.02968867	64	0.02460369	64
2605	history:H4:geomline_below_max_dev_atr	chart_geometry	H4	0.03627306	64	0.01795043	64
2606	history:H4:geomline_below_anchor_span_bars	chart_geometry	H4	0.03886973	64	0.05040965	64
2607	history:H4:geomline_touch_above	chart_geometry	H4	0.02580344	64	0.04214091	64
2608	history:H4:geomline_touch_below	chart_geometry	H4	0.01721875	64	0.02061205	64
2609	history:H4:geomline_break_up	chart_geometry	H4	0.02542922	64	0.02377509	64
2610	history:H4:geomline_break_down	chart_geometry	H4	0.03176818	64	0.02663336	64
2611	history:H4:geomline_break_line_touch_count	chart_geometry	H4	0.01504728	64	0.0189345	64
2612	history:H4:geomline_break_line_age_bars	chart_geometry	H4	0.01707687	64	0.02344953	64
2613	history:H4:geomline_retest_hold_up	chart_geometry	H4	0.03063777	64	0.02439004	64
2614	history:H4:geomline_retest_fail_up	chart_geometry	H4	0.05295648	64	0.0491694	64
2615	history:H4:geomline_retest_hold_down	chart_geometry	H4	0.02666971	64	0.02891795	64
2616	history:H4:geomline_retest_fail_down	chart_geometry	H4	0.0168806	64	0.0100771	64
2617	history:H4:geomline_bars_since_break_signed	chart_geometry	H4	0.01787855	64	0.0260296	64
2618	history:H4:geomchan_active	chart_geometry	H4	0.01571059	64	0.03623373	64
2619	history:H4:geomchan_width_atr	chart_geometry	H4	0.05967423	64	0.09276872	64
2620	history:H4:geomchan_pos_0_1	chart_geometry	H4	0.07230358	64	0.1208937	64
2621	history:H4:geomchan_slope_atr_per_bar	chart_geometry	H4	0.04113886	64	0.03207096	64
2622	history:H4:geomchan_converging	chart_geometry	H4	0.01617751	64	0.01447744	64
2623	history:H4:geomchan_apex_proximity	chart_geometry	H4	0.06161256	64	0.0411632	64
2624	history:H4:atr_z	vol_compression	H4	0.1064776	64	0.1063025	64
2625	history:H4:ret_1	momentum_flow	H4	0.08564597	64	0.1179318	64
2626	history:H4:ret_20	momentum_flow	H4	0.02866116	64	0.0438338	64
2627	history:H4:rvol_20	vol_compression	H4	0.1306556	64	0.3071124	64
2628	history:H4:_v1_pk_sigma20	vol_compression	H4	0.07615124	64	0.2368594	64
2629	history:H4:_v1_bb10_bandwidth_change_3	vol_compression	H4	0.0440644	64	0.08944153	64
2630	history:H4:_v1_ema3_ema6_spread_atr	trend_ema	H4	0.04098879	64	0.04116186	64
2631	history:H4:_v1_range_z	vol_compression	H4	0.2574219	64	0.2959523	64
2632	history:H4:_v1_kurt_r	vol_compression	H4	0.02228519	64	0.01114404	64
2633	history:H4:_v1_tema20_change_3_atr	trend_ema	H4	0.0897361	64	0.08940305	64
2634	history:H4:_v1_bb_squeeze_20_2	vol_compression	H4	0.09518469	64	0.1278489	64
2635	history:H4:_v1_kama30_change_5_atr	trend_ema	H4	0.06902415	64	0.06555353	64
2636	history:H4:chart.foundation_bos_up_event_age_bars	structure_swing	H4	0.04187373	64	0.08616129	64
2637	history:H4:chart.foundation_bos_down_event_age_bars	structure_swing	H4	0.1736853	64	0.09575555	64
2638	history:H4:chart.foundation_choch_event_age_bars	structure_swing	H4	0.1587754	64	0.09595497	64
2639	history:H4:smc_choch	structure_swing	H4	0.07397841	64	0.06556018	64
2640	history:H4:smc_sweep_up_avwap_age_bars	smc_liquidity	H4	0.0397121	64	0.05451162	64
2641	history:H4:smc_sweep_up_avwap_dist_atr	smc_liquidity	H4	0.03353368	64	0.02263889	64
2642	history:H4:smc_sweep_up_avwap_dispersion_atr	smc_liquidity	H4	0.0454402	64	0.03300479	64
2643	history:H4:smc_sweep_up_avwap_anchor_close_dist_atr	smc_liquidity	H4	0.03939535	64	0.02148116	64
2644	history:H4:smc_sweep_up_avwap_level_dist_atr	smc_liquidity	H4	0.06430543	64	0.03775865	64
2645	history:H4:smc_sweep_up_avwap_mean_activity_ratio	smc_liquidity	H4	0.03248991	64	0.03521164	64
2646	history:H4:smc_sweep_down_avwap_age_bars	smc_liquidity	H4	0.2092923	64	0.05559904	64
2647	history:H4:smc_sweep_down_avwap_dist_atr	smc_liquidity	H4	0.07234373	64	0.04292096	64
2648	history:H4:smc_sweep_down_avwap_dispersion_atr	smc_liquidity	H4	0.1750552	64	0.08245302	64
2649	history:H4:smc_sweep_down_avwap_anchor_close_dist_atr	smc_liquidity	H4	0.07436099	64	0.0400511	64
2650	history:H4:smc_sweep_down_avwap_level_dist_atr	smc_liquidity	H4	0.05022247	64	0.03119584	64
2651	history:H4:smc_sweep_down_avwap_mean_activity_ratio	smc_liquidity	H4	0.09659446	64	0.06317695	64
2652	history:H4:close_return_3_bps	momentum_flow	H4	0.08386942	64	0.138968	64
2653	history:H4:close_return_5_bps	momentum_flow	H4	0.08789316	64	0.1318971	64
2654	history:H4:close_return_acceleration_1_bps	momentum_flow	H4	0.03308304	64	0.07734529	64
2655	history:H4:close_distance_below_high_range_fraction	price_action_candle	H4	0.07032251	64	0.08639449	64
2656	history:H4:close_range_observed	price_action_candle	H4	0	0	0	0
2657	history:H4:close_distance_from_ema5_bps	trend_ema	H4	0.06183557	64	0.10239	64
2658	history:H4:spread_bps	session_regime	H4	0.01868423	64	0.01480175	64
2659	history:H4:spread_bps_delta_1	session_regime	H4	0.04989946	64	0.03988818	64
2660	history:H4:spread_extremes_sum_bps	session_regime	H4	0.01322938	64	0.02171819	64
2661	history:H4:quote_range_asymmetry_bps	session_regime	H4	0.04478128	64	0.06670478	64
2662	history:H4:chart.local_kama_efficiency_30	trend_ema	H4	0.07088135	64	0.05403975	64
2663	history:H4:session_change_flag	session_regime	H4	0.1556459	64	0.1446478	64
2664	history:H4:rsi14_z48	momentum_flow	H4	0.04754334	64	0.05342958	64
2665	history:H4:macd_line_atr_change_3	trend_ema	H4	0.03317145	64	0.03254448	64
2666	history:H4:macd_line_atr_change_5	trend_ema	H4	0.028355	64	0.03248974	64
2667	history:H4:mid_ema50_dist_atr	trend_ema	H4	0.08482511	64	0.07819067	64
2668	history:H4:range_z20	vol_compression	H4	0.316275	64	0.2935523	64
2669	history:H4:ema5_20_spread_atr	trend_ema	H4	0.07180942	64	0.07419206	64
2670	history:H4:close_position_range20	chart_geometry	H4	0.03952792	64	0.04485534	64
2671	history:H4:mid_ema200_dist_atr	trend_ema	H4	0.08347935	64	0.06520132	64
2672	history:H4:mid_ema200_distance_change_1_atr	momentum_flow	H4	0.03406669	64	0.03442505	64
2673	history:H4:dist_to_R1_atr	smc_liquidity	H4	0.1082551	64	0.1141542	64
2674	history:H4:dist_to_R2_atr	smc_liquidity	H4	0.05376693	64	0.05675802	64
2675	history:H4:dist_to_S1_atr	smc_liquidity	H4	0.09458857	64	0.09530892	64
2676	history:H4:dist_to_S2_atr	smc_liquidity	H4	0.09379734	64	0.0825591	64
2677	history:H4:dist_to_m5_hi_atr	smc_liquidity	H4	0.0755324	64	0.0682964	64
2678	history:H4:dist_to_m5_lo_atr	smc_liquidity	H4	0.0298669	64	0.02881178	64
2679	history:H4:dist_to_m15_hi_atr	smc_liquidity	H4	0.0479394	64	0.03483662	64
2680	history:H4:dist_to_m15_lo_atr	smc_liquidity	H4	0.03332362	64	0.03929108	64
2681	history:H4:dist_to_h1_hi_atr	smc_liquidity	H4	0.04147183	64	0.03923495	64
2682	history:H4:dist_to_h1_lo_atr	smc_liquidity	H4	0.1064281	64	0.1210166	64
2683	history:H4:dist_to_h4_hi_atr	smc_liquidity	H4	0.05610636	64	0.05332025	64
2684	history:H4:dist_to_h4_lo_atr	smc_liquidity	H4	0.1722723	64	0.146062	64
2685	history:H4:dist_to_d1_hi_atr	smc_liquidity	H4	0.02704389	64	0.05009676	64
2686	history:H4:dist_to_d1_lo_atr	smc_liquidity	H4	0.1843035	64	0.1397299	64
2687	history:D1:atr_bps_14	vol_compression	D1	0.02585789	64	0.1071528	64
2688	history:D1:rsi14_centered	momentum_flow	D1	0.08855873	64	0.1007201	64
2689	history:D1:mom_5_atr	momentum_flow	D1	0.1410296	64	0.1648044	64
2690	history:D1:mom_20_atr	momentum_flow	D1	0.05544607	64	0.06864765	64
2691	history:D1:close_open_atr	price_action_candle	D1	0.08061527	64	0.08146292	64
2692	history:D1:ema20_dist_atr	trend_ema	D1	0.1079925	64	0.103424	64
2693	history:D1:ema50_dist_atr	trend_ema	D1	0.08070832	64	0.09443341	64
2694	history:D1:ema100_dist_atr	trend_ema	D1	0.1431309	64	0.1576393	64
2695	history:D1:ema200_dist_atr	trend_ema	D1	0.1128533	64	0.1162916	64
2696	history:D1:ema20_slope_atr	trend_ema	D1	0.09825334	64	0.09666247	64
2697	history:D1:ema50_slope_atr	trend_ema	D1	0.1391481	64	0.1512935	64
2698	history:D1:ema100_slope_atr	trend_ema	D1	0.1445496	64	0.1412896	64
2699	history:D1:ema200_slope_atr	trend_ema	D1	0.1666334	64	0.1876783	64
2700	history:D1:ema50_200_spread_delta_5_atr	trend_ema	D1	0.06827336	64	0.07634623	64
2701	history:D1:ema_stack_aligned_v2	trend_ema	D1	0.0916044	64	0.09766962	64
2702	history:D1:vwap_rolling5_dist_atr	session_regime	D1	0.08670664	64	0.1065426	64
2703	history:D1:vwap20_dist_atr	session_regime	D1	0.1180889	64	0.1224053	64
2704	history:D1:vwap96_dist_atr	session_regime	D1	0.1427522	64	0.1459254	64
2705	history:D1:vwap_rolling5_slope_atr	session_regime	D1	0.06053305	64	0.07119024	64
2706	history:D1:bb_position	momentum_flow	D1	0.1176214	64	0.1072705	64
2707	history:D1:bb_width_atr	vol_compression	D1	0.08275443	64	0.08229231	64
2708	history:D1:adx14	trend_ema	D1	0.04632534	64	0.05641957	64
2709	history:D1:di_spread_signed	trend_ema	D1	0.04460218	64	0.04779571	64
2710	history:D1:trend_state_age_bars	trend_ema	D1	0.1179584	64	0.1380358	64
2711	history:D1:vol_z_20	momentum_flow	D1	0.03630345	64	0.03059424	64
2712	history:D1:vol_ratio_5_20	momentum_flow	D1	0.03242994	64	0.03170154	64
2713	history:D1:vol_pct_96	momentum_flow	D1	0.04578858	64	0.04140499	64
2714	history:D1:volatility.bars_in_squeeze	vol_compression	D1	0.06447186	64	0.08795504	64
2715	history:D1:volatility.squeeze_release_age_bars	vol_compression	D1	0.06346816	64	0.02086048	64
2716	history:D1:volatility.bandwidth_rel	vol_compression	D1	0.07183643	64	0.1812532	64
2717	history:D1:mtf_candle_raw_body_signed_range	price_action_candle	D1	0.1870056	64	0.1535231	64
2718	history:D1:mtf_candle_raw_upper_wick_share	price_action_candle	D1	0.1186279	64	0.08522281	64
2719	history:D1:mtf_candle_raw_lower_wick_share	price_action_candle	D1	0.0294499	64	0.03219166	64
2720	history:D1:mtf_candle_raw_open_position_previous_range	price_action_candle	D1	0.1493108	64	0.1996954	64
2721	history:D1:mtf_candle_raw_close_change_local_geometry	price_action_candle	D1	0.1010711	64	0.1036117	64
2722	history:D1:mtf_candle_raw_high_change_local_geometry	price_action_candle	D1	0.1306259	64	0.1156137	64
2723	history:D1:mtf_candle_raw_low_change_local_geometry	price_action_candle	D1	0.07720003	64	0.09971829	64
2724	history:D1:mtf_candle_raw_body_change_local_geometry	price_action_candle	D1	0.0105521	64	0.02680349	64
2725	history:D1:mtf_candle_raw_open_above_previous_high_local_geometry	price_action_candle	D1	0.01773276	64	0.04955954	64
2726	history:D1:mtf_candle_raw_open_below_previous_low_local_geometry	price_action_candle	D1	0.07328863	64	0.1085687	64
2727	history:D1:mtf_candle_raw_body_overlap_previous_local_geometry	price_action_candle	D1	0.04349981	64	0.01853249	64
2728	history:D1:mtf_candle_raw_body_contains_previous_flag	price_action_candle	D1	0.06441165	64	0.04333794	64
2729	history:D1:mtf_candle_raw_body_contained_by_previous_flag	price_action_candle	D1	0.02545345	64	0.02311009	64
2730	history:D1:mtf_candle_raw_range_contains_previous_flag	price_action_candle	D1	0.04718671	64	0.04628534	64
2731	history:D1:mtf_candle_raw_range_contained_by_previous_flag	price_action_candle	D1	0.04646428	64	0.03882393	64
2732	history:D1:mtf_candle_raw_bull_body_covers_previous_bear_body_event	price_action_candle	D1	0.04563375	64	0.07675864	64
2733	history:D1:mtf_candle_raw_bear_body_covers_previous_bull_body_event	price_action_candle	D1	0.08528795	64	0.01494001	64
2734	history:D1:mtf_candle_raw_high_rejection_previous_high_event	price_action_candle	D1	0.01173886	64	0.0166519	64
2735	history:D1:mtf_candle_raw_low_rejection_previous_low_event	price_action_candle	D1	0.05362575	64	0.04716487	64
2736	history:D1:mtf_candle_raw_observed_body_direction_duration_bars	price_action_candle	D1	0.02601643	64	0.02219957	64
2737	history:D1:mtf_candle_raw_observed_range_relation_duration_bars	price_action_candle	D1	0.05069419	64	0.04066162	64
2738	history:D1:swing_dist_last_swing_high_atr	structure_swing	D1	0.1275277	64	0.1851909	64
2739	history:D1:swing_dist_last_swing_low_atr	structure_swing	D1	0.06722882	64	0.1113877	64
2740	history:D1:swing_bars_since_swing_high	structure_swing	D1	0.009587746	64	0.01061079	64
2741	history:D1:swing_bars_since_swing_low	structure_swing	D1	0.09808467	64	0.1339142	64
2742	history:D1:swing_retracement_from_last_impulse	structure_swing	D1	0.063115	64	0.09069854	64
2743	history:D1:swing_impulse_present	structure_swing	D1	0.07341459	64	0.06799927	64
2744	history:D1:swing_high_break_event	structure_swing	D1	0.06322133	64	0.05801802	64
2745	history:D1:swing_low_break_event	structure_swing	D1	0.09874622	64	0.1162763	64
2746	history:D1:swing_high_break_displacement_atr	structure_swing	D1	0.02838073	64	0.03940416	64
2747	history:D1:swing_low_break_displacement_atr	structure_swing	D1	0.04613779	64	0.07892658	64
2748	history:D1:bars_since_swing_high_break	structure_swing	D1	0.1698438	64	0.176074	64
2749	history:D1:bars_since_swing_low_break	structure_swing	D1	0.1347685	64	0.2555785	64
2750	history:D1:swing_high_sequence_delta_atr	structure_swing	D1	0.07791845	64	0.0704486	64
2751	history:D1:swing_low_sequence_delta_atr	structure_swing	D1	0.1129933	64	0.1175744	64
2752	history:D1:consecutive_higher_lows_count	structure_swing	D1	0.1345129	64	0.195766	64
2753	history:D1:consecutive_lower_highs_count	structure_swing	D1	0.05842576	64	0.05924038	64
2754	history:D1:consecutive_higher_highs_count	structure_swing	D1	0.06567456	64	0.08160043	64
2755	history:D1:consecutive_lower_lows_count	structure_swing	D1	0.1363481	64	0.1656919	64
2756	history:D1:swing_high_level_intact	structure_swing	D1	0.1069543	64	0.112434	64
2757	history:D1:swing_low_level_intact	structure_swing	D1	0.03763654	64	0.04732145	64
2758	history:D1:mtf_smc_structure_bias	smc_liquidity	D1	0.2109181	64	0.24977	64
2759	history:D1:mtf_smc_bos_up	smc_liquidity	D1	0.04584559	64	0.03012673	64
2760	history:D1:mtf_smc_bos_down	smc_liquidity	D1	0.06903932	64	0.1036257	64
2761	history:D1:mtf_smc_choch_up	smc_liquidity	D1	0.06857801	64	0.04573935	64
2762	history:D1:mtf_smc_choch_down	smc_liquidity	D1	0.02781825	64	0.01698883	64
2763	history:D1:mtf_smc_sweep_up_state	smc_liquidity	D1	0.1855263	64	0.2395118	64
2764	history:D1:mtf_smc_sweep_down_state	smc_liquidity	D1	0.07061745	64	0.05057642	64
2765	history:D1:mtf_smc_sweep_up_depth_atr	smc_liquidity	D1	0.04460338	64	0.04330646	64
2766	history:D1:mtf_smc_sweep_down_depth_atr	smc_liquidity	D1	0.1235649	64	0.09348496	64
2767	history:D1:mtf_smc_pivot_envelope_position	smc_liquidity	D1	0.05372298	64	0.06430729	64
2768	history:D1:mtf_smc_range_width_atr	smc_liquidity	D1	0.06812702	64	0.1149465	64
2769	history:D1:mtf_smc_bos_displacement_atr	smc_liquidity	D1	0.1150958	64	0.1267686	64
2770	history:D1:mtf_smc_sweep_up_event	smc_liquidity	D1	0.0494637	64	0.04163188	64
2771	history:D1:mtf_smc_sweep_down_event	smc_liquidity	D1	0.1260976	64	0.09979929	64
2772	history:D1:mtf_smc_sweep_event_age_bars	smc_liquidity	D1	0.02667371	64	0.04387932	64
2773	history:D1:mtf_smc_swing_state=0	smc_liquidity	D1	0.08626457	64	0.1070828	64
2774	history:D1:mtf_smc_swing_state=1	smc_liquidity	D1	0.0316652	64	0.07583014	64
2775	history:D1:mtf_smc_swing_state=2	smc_liquidity	D1	0.029919	64	0.02210707	64
2776	history:D1:mtf_smc_swing_state=3	smc_liquidity	D1	0.09400321	64	0.07490982	64
2777	history:D1:mtf_smc_swing_state=4	smc_liquidity	D1	0	0	0	0
2778	history:D1:mtf_smc_sweep_last_event_side	smc_liquidity	D1	0.3188364	64	0.1673102	64
2779	history:D1:mtf_geometry_support_dist_atr	chart_geometry	D1	0.1507767	64	0.1865287	64
2780	history:D1:mtf_geometry_resistance_dist_atr	chart_geometry	D1	0.05375182	64	0.06625366	64
2781	history:D1:mtf_geometry_support_age_bars	chart_geometry	D1	0.07494878	64	0.1080601	64
2782	history:D1:mtf_geometry_resistance_age_bars	chart_geometry	D1	0.02290363	64	0.007963297	64
2783	history:D1:mtf_geometry_support_rail_slope_atr_per_bar	chart_geometry	D1	0.04681267	64	0.04966484	64
2784	history:D1:mtf_geometry_resistance_rail_slope_atr_per_bar	chart_geometry	D1	0.1122278	64	0.09779978	64
2785	history:D1:mtf_geometry_range_mid_dist_atr	chart_geometry	D1	0.05978589	64	0.06677962	64
2786	history:D1:ema20_50_bull_state	trend_ema	D1	0.08890711	64	0.08963493	64
2787	history:D1:ema20_50_cross_up	trend_ema	D1	0.03401896	64	0.04826839	64
2788	history:D1:ema20_50_cross_down	trend_ema	D1	0.01750534	64	0.02220087	64
2789	history:D1:ema20_50_state_age_bars	trend_ema	D1	0.0989426	64	0.1041378	64
2790	history:D1:ema50_200_bull_state	trend_ema	D1	0.05718113	64	0.0519691	64
2791	history:D1:ema50_200_cross_up	trend_ema	D1	0.05615677	64	0.05694018	64
2792	history:D1:ema50_200_cross_down	trend_ema	D1	0.06963994	64	0.05914647	64
2793	history:D1:ema50_200_state_age_bars	trend_ema	D1	0.04166755	64	0.06595012	64
2794	history:D1:price_x_ema20_cross_up	trend_ema	D1	0.01857316	64	0.00916023	64
2795	history:D1:price_x_ema20_cross_down	trend_ema	D1	0.01328525	64	0.007274224	64
2796	history:D1:price_x_ema50_cross_up	trend_ema	D1	0.05039526	64	0.1478327	64
2797	history:D1:price_x_ema50_cross_down	trend_ema	D1	0.03050548	64	0.0796743	64
2798	history:D1:price_x_ema200_cross_up	trend_ema	D1	0.08861001	64	0.09080767	64
2799	history:D1:price_x_ema200_cross_down	trend_ema	D1	0.03491819	64	0.03096226	64
2800	history:D1:price_vs_ema20_state_age_bars	trend_ema	D1	0.02047213	64	0.007121028	64
2801	history:D1:price_vs_ema50_state_age_bars	trend_ema	D1	0.319827	64	0.5851793	64
2802	history:D1:price_vs_ema200_state_age_bars	trend_ema	D1	0.3405908	64	0.622822	64
2803	history:D1:rsi_extreme_event_age_bars	momentum_flow	D1	0.01375921	64	0.02846668	64
2804	history:D1:rsi_extreme_last_event_side	momentum_flow	D1	0.07341501	64	0.05580801	64
2805	history:D1:bear_divergence_event	momentum_flow	D1	0.03911451	64	0.06138691	64
2806	history:D1:bull_divergence_event	momentum_flow	D1	0.1267016	64	0.1356445	64
2807	history:D1:bear_divergence_strength	momentum_flow	D1	0.0397136	64	0.03123101	64
2808	history:D1:bull_divergence_strength	momentum_flow	D1	0.02917797	64	0.0317467	64
2809	history:D1:divergence_event_age_bars	momentum_flow	D1	0.05040707	64	0.28742	64
2810	history:D1:divergence_last_event_side	momentum_flow	D1	0.1692772	64	0.199385	64
2811	history:D1:hidden_bear_divergence_event	momentum_flow	D1	0.06799347	64	0.1117065	64
2812	history:D1:hidden_bull_divergence_event	momentum_flow	D1	0.02250159	64	0.03054344	64
2813	history:D1:hidden_bear_divergence_strength	momentum_flow	D1	0.02562789	64	0.02944794	64
2814	history:D1:hidden_bull_divergence_strength	momentum_flow	D1	0.07600931	64	0.08169133	64
2815	history:D1:macd_line_atr	momentum_flow	D1	0.06262356	64	0.07063352	64
2816	history:D1:macd_hist_atr	momentum_flow	D1	0.03885309	64	0.04097922	64
2817	history:D1:stoch_k_14	momentum_flow	D1	0.189897	64	0.2003089	64
2818	history:D1:mtf_level_above_dist_atr	smc_liquidity	D1	0.0510062	64	0.05207678	64
2819	history:D1:mtf_level_above2_dist_atr	smc_liquidity	D1	0.07400999	64	0.07613761	64
2820	history:D1:mtf_level_above2_present	smc_liquidity	D1	0.0628075	64	0.05944975	64
2821	history:D1:mtf_level_above_touch_count	smc_liquidity	D1	0.05192041	64	0.05135731	64
2822	history:D1:mtf_level_above_recurrence_dist_atr	smc_liquidity	D1	0.1234819	64	0.18799	64
2823	history:D1:mtf_level_above_age_bars	smc_liquidity	D1	0.05421953	64	0.05348221	64
2824	history:D1:mtf_level_above_bars_since_touch	smc_liquidity	D1	0.03429786	64	0.04377192	64
2825	history:D1:mtf_level_above_mean_reaction_atr	smc_liquidity	D1	0.01977755	64	0.02036857	64
2826	history:D1:mtf_level_above_max_reaction_atr	smc_liquidity	D1	0.04599445	64	0.04222411	64
2827	history:D1:mtf_level_above_last_reaction_atr	smc_liquidity	D1	0.01041037	64	0.01810411	64
2828	history:D1:mtf_level_below_dist_atr	smc_liquidity	D1	0.09317065	64	0.134392	64
2829	history:D1:mtf_level_below_present	smc_liquidity	D1	0.034014	64	0.03684568	64
2830	history:D1:mtf_level_below2_dist_atr	smc_liquidity	D1	0.08117614	64	0.09821523	64
2831	history:D1:mtf_level_below2_present	smc_liquidity	D1	0.1345372	64	0.1241829	64
2832	history:D1:mtf_level_below_touch_count	smc_liquidity	D1	0.05453014	64	0.05758487	64
2833	history:D1:mtf_level_below_recurrence_dist_atr	smc_liquidity	D1	0.2599085	64	0.3146583	64
2834	history:D1:mtf_level_below_age_bars	smc_liquidity	D1	0.08909878	64	0.09436056	64
2835	history:D1:mtf_level_below_bars_since_touch	smc_liquidity	D1	0.03231725	64	0.009858359	64
2836	history:D1:mtf_level_below_mean_reaction_atr	smc_liquidity	D1	0.02514951	64	0.057258	64
2837	history:D1:mtf_level_below_max_reaction_atr	smc_liquidity	D1	0.01337592	64	0.01383837	64
2838	history:D1:mtf_level_below_last_reaction_atr	smc_liquidity	D1	0.02864819	64	0.05122038	64
2839	history:D1:mtf_level_break_up_event	smc_liquidity	D1	0.01320324	64	0.03176554	64
2840	history:D1:mtf_level_break_down_event	smc_liquidity	D1	0.1937843	64	0.1804578	64
2841	history:D1:mtf_level_broken_touch_count	smc_liquidity	D1	0.05277845	64	0.04290055	64
2842	history:D1:mtf_level_bars_since_break_signed	smc_liquidity	D1	0.09235441	64	0.1017806	64
2843	history:D1:mtf_level_retest_hold_signed	smc_liquidity	D1	0.1098809	64	0.1156861	64
2844	history:D1:mtf_level_retest_fail_signed	smc_liquidity	D1	0.07441312	64	0.1656477	64
2845	history:D1:mtf_level_above_pending_retest_dist_atr	smc_liquidity	D1	0.05611977	64	0.04899585	64
2846	history:D1:mtf_level_above_pending_retest_age_bars	smc_liquidity	D1	0.07971785	64	0.06448642	64
2847	history:D1:mtf_level_below_pending_retest_dist_atr	smc_liquidity	D1	0.1338882	64	0.1746448	64
2848	history:D1:mtf_level_below_pending_retest_age_bars	smc_liquidity	D1	0.03801372	64	0.04578773	64
2849	history:D1:mtf_level_round_number_dist_50_atr	smc_liquidity	D1	0.01018133	64	0.01289787	64
2850	history:D1:mtf_level_round_number_dist_100_atr	smc_liquidity	D1	0.01616124	64	0.01238284	64
2851	history:D1:geomline_above_active_count	chart_geometry	D1	0.08484585	64	0.09646026	64
2852	history:D1:geomline_above_dist_atr	chart_geometry	D1	0.1276554	64	0.1048852	64
2853	history:D1:geomline_above_slope_atr_per_bar	chart_geometry	D1	0.1652334	64	0.1608533	64
2854	history:D1:geomline_above_touch_count	chart_geometry	D1	0.1862513	64	0.2776492	64
2855	history:D1:geomline_above_age_bars	chart_geometry	D1	0.04057704	64	0.0900327	64
2856	history:D1:geomline_above_last_touch_age_bars	chart_geometry	D1	0.1123761	64	0.110334	64
2857	history:D1:geomline_above_max_dev_atr	chart_geometry	D1	0.07722126	64	0.211334	64
2858	history:D1:geomline_above_anchor_span_bars	chart_geometry	D1	0.04441815	64	0.1664745	64
2859	history:D1:geomline_below_active_count	chart_geometry	D1	0.02012335	64	0.02596501	64
2860	history:D1:geomline_below_dist_atr	chart_geometry	D1	0.08908702	64	0.1867448	64
2861	history:D1:geomline_below_slope_atr_per_bar	chart_geometry	D1	0.06972607	64	0.07040147	64
2862	history:D1:geomline_below_touch_count	chart_geometry	D1	0.1068572	64	0.2052862	64
2863	history:D1:geomline_below_age_bars	chart_geometry	D1	0.03922481	64	0.07969954	64
2864	history:D1:geomline_below_last_touch_age_bars	chart_geometry	D1	0.0323249	64	0.01305423	64
2865	history:D1:geomline_below_max_dev_atr	chart_geometry	D1	0.07555893	64	0.09400077	64
2866	history:D1:geomline_below_anchor_span_bars	chart_geometry	D1	0.0627177	64	0.126154	64
2867	history:D1:geomline_touch_above	chart_geometry	D1	0.1184719	64	0.2343325	64
2868	history:D1:geomline_touch_below	chart_geometry	D1	0.1053983	64	0.1091873	64
2869	history:D1:geomline_break_up	chart_geometry	D1	0.03501891	64	0.02194508	64
2870	history:D1:geomline_break_down	chart_geometry	D1	0.03281928	64	0.03022788	64
2871	history:D1:geomline_break_line_touch_count	chart_geometry	D1	0.2503011	64	0.4032398	64
2872	history:D1:geomline_break_line_age_bars	chart_geometry	D1	0.05219346	64	0.06784998	64
2873	history:D1:geomline_retest_hold_up	chart_geometry	D1	0.02281575	64	0.02860465	64
2874	history:D1:geomline_retest_fail_up	chart_geometry	D1	0.112696	64	0.02037214	64
2875	history:D1:geomline_retest_hold_down	chart_geometry	D1	0.06231555	64	0.06981907	64
2876	history:D1:geomline_retest_fail_down	chart_geometry	D1	0.06849474	64	0.0470369	64
2877	history:D1:geomline_bars_since_break_signed	chart_geometry	D1	0.07291668	64	0.1981577	64
2878	history:D1:geomchan_active	chart_geometry	D1	0.08398795	64	0.06600997	64
2879	history:D1:geomchan_width_atr	chart_geometry	D1	0.02480533	64	0.03162489	64
2880	history:D1:geomchan_pos_0_1	chart_geometry	D1	0.0443086	64	0.04780236	64
2881	history:D1:geomchan_slope_atr_per_bar	chart_geometry	D1	0.1607003	64	0.1660279	64
2882	history:D1:geomchan_converging	chart_geometry	D1	0.02059545	64	0.01565722	64
2883	history:D1:geomchan_apex_proximity	chart_geometry	D1	0.007441852	64	0.008938316	64
2884	history:D1:atr_z	vol_compression	D1	0.03619663	64	0.07034796	64
2885	history:D1:ret_1	momentum_flow	D1	0.08323519	64	0.0929183	64
2886	history:D1:ret_20	momentum_flow	D1	0.1383882	64	0.1707631	64
2887	history:D1:rvol_20	vol_compression	D1	0.06296041	64	0.1749467	64
2888	history:D1:_v1_pk_sigma20	vol_compression	D1	0.06084575	64	0.2770563	64
2889	history:D1:_v1_bb10_bandwidth_change_3	vol_compression	D1	0.05040038	64	0.07799559	64
2890	history:D1:_v1_ema3_ema6_spread_atr	trend_ema	D1	0.06372416	64	0.06859566	64
2891	history:D1:_v1_range_z	vol_compression	D1	0.1109992	64	0.1267358	64
2892	history:D1:_v1_kurt_r	vol_compression	D1	0.01674695	64	0.009393515	64
2893	history:D1:_v1_tema20_change_3_atr	trend_ema	D1	0.04153957	64	0.05102501	64
2894	history:D1:_v1_bb_squeeze_20_2	vol_compression	D1	0.03738903	64	0.0701452	64
2895	history:D1:_v1_kama30_change_5_atr	trend_ema	D1	0.0484937	64	0.06389155	64
2896	history:D1:chart.foundation_bos_up_event_age_bars	structure_swing	D1	0.07025152	64	0.0606872	64
2897	history:D1:chart.foundation_bos_down_event_age_bars	structure_swing	D1	0.09634391	64	0.3819162	64
2898	history:D1:chart.foundation_choch_event_age_bars	structure_swing	D1	0.01241457	64	0.05686932	64
2899	history:D1:smc_choch	structure_swing	D1	0.02008239	64	0.0161138	64
2900	history:D1:smc_sweep_up_avwap_age_bars	smc_liquidity	D1	0.08256794	64	0.05868472	64
2901	history:D1:smc_sweep_up_avwap_dist_atr	smc_liquidity	D1	0.02973208	64	0.03659574	64
2902	history:D1:smc_sweep_up_avwap_dispersion_atr	smc_liquidity	D1	0.03975964	64	0.01538121	64
2903	history:D1:smc_sweep_up_avwap_anchor_close_dist_atr	smc_liquidity	D1	0.1121722	64	0.1410206	64
2904	history:D1:smc_sweep_up_avwap_level_dist_atr	smc_liquidity	D1	0.1004441	64	0.1079886	64
2905	history:D1:smc_sweep_up_avwap_mean_activity_ratio	smc_liquidity	D1	0.05536407	64	0.05813878	64
2906	history:D1:smc_sweep_down_avwap_age_bars	smc_liquidity	D1	0.4080735	64	0.4095059	64
2907	history:D1:smc_sweep_down_avwap_dist_atr	smc_liquidity	D1	0.3367752	64	0.336754	64
2908	history:D1:smc_sweep_down_avwap_dispersion_atr	smc_liquidity	D1	0.5288601	64	0.5089768	64
2909	history:D1:smc_sweep_down_avwap_anchor_close_dist_atr	smc_liquidity	D1	0.2732142	64	0.2544031	64
2910	history:D1:smc_sweep_down_avwap_level_dist_atr	smc_liquidity	D1	0.2544809	64	0.2549119	64
2911	history:D1:smc_sweep_down_avwap_mean_activity_ratio	smc_liquidity	D1	0.0499621	64	0.0599715	64
2912	history:D1:close_return_3_bps	momentum_flow	D1	0.1006823	64	0.1180378	64
2913	history:D1:close_return_5_bps	momentum_flow	D1	0.1049905	64	0.1509132	64
2914	history:D1:close_return_acceleration_1_bps	momentum_flow	D1	0.05967908	64	0.1132944	64
2915	history:D1:close_distance_below_high_range_fraction	price_action_candle	D1	0.1189452	64	0.1237293	64
2916	history:D1:close_range_observed	price_action_candle	D1	0	0	0	0
2917	history:D1:close_distance_from_ema5_bps	trend_ema	D1	0.08828811	64	0.1244235	64
2918	history:D1:spread_bps	session_regime	D1	0.01736823	64	0.01000869	64
2919	history:D1:spread_bps_delta_1	session_regime	D1	0.01343946	64	0.01371304	64
2920	history:D1:spread_extremes_sum_bps	session_regime	D1	0.02805596	64	0.01389548	64
2921	history:D1:quote_range_asymmetry_bps	session_regime	D1	0.05389792	64	0.02204163	64
2922	history:D1:chart.local_kama_efficiency_30	trend_ema	D1	0.1348996	64	0.2139856	64
2923	history:D1:session_change_flag	session_regime	D1	0	0	0	0
2924	history:D1:rsi14_z48	momentum_flow	D1	0.02089233	64	0.02744879	64
2925	history:D1:macd_line_atr_change_3	trend_ema	D1	0.02567017	64	0.05089738	64
2926	history:D1:macd_line_atr_change_5	trend_ema	D1	0.01221914	64	0.02137848	64
2927	history:D1:mid_ema50_dist_atr	trend_ema	D1	0.1342945	64	0.1363475	64
2928	history:D1:range_z20	vol_compression	D1	0.06091374	64	0.0841851	64
2929	history:D1:ema5_20_spread_atr	trend_ema	D1	0.09929398	64	0.108672	64
2930	history:D1:close_position_range20	chart_geometry	D1	0.07694444	64	0.0951607	64
2931	history:D1:mid_ema200_dist_atr	trend_ema	D1	0.1863724	64	0.2263167	64
2932	history:D1:mid_ema200_distance_change_1_atr	momentum_flow	D1	0.04684097	64	0.06656183	64
2933	history:D1:dist_to_R1_atr	smc_liquidity	D1	0.01542078	64	0.0206975	64
2934	history:D1:dist_to_R2_atr	smc_liquidity	D1	0.02765805	64	0.0334874	64
2935	history:D1:dist_to_S1_atr	smc_liquidity	D1	0.166213	64	0.2031787	64
2936	history:D1:dist_to_S2_atr	smc_liquidity	D1	0.2251043	64	0.2670535	64
2937	history:D1:dist_to_m5_hi_atr	smc_liquidity	D1	0.1002439	64	0.2157302	64
2938	history:D1:dist_to_m5_lo_atr	smc_liquidity	D1	0.05500707	64	0.04981544	64
2939	history:D1:dist_to_m15_hi_atr	smc_liquidity	D1	0.112983	64	0.1533148	64
2940	history:D1:dist_to_m15_lo_atr	smc_liquidity	D1	0.03892612	64	0.08106019	64
2941	history:D1:dist_to_h1_hi_atr	smc_liquidity	D1	0.05479971	64	0.1029865	64
2942	history:D1:dist_to_h1_lo_atr	smc_liquidity	D1	0.03708619	64	0.05233007	64
2943	history:D1:dist_to_h4_hi_atr	smc_liquidity	D1	0.1243881	64	0.04372849	64
2944	history:D1:dist_to_h4_lo_atr	smc_liquidity	D1	0.03158083	64	0.1430536	64
2945	history:D1:dist_to_d1_hi_atr	smc_liquidity	D1	0.05577924	64	0.04281432	64
2946	history:D1:dist_to_d1_lo_atr	smc_liquidity	D1	0.09768077	64	0.1338586	64
```

</details>
