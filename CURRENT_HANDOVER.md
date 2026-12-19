# GX1 – gjeldende overlevering

Kun `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
NEXT_RUN_POLICY.json eier status og admisjon. Root eier policy, launch og Git.
E=/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001.

## Status 19. desember 2026 UTC

**Én integrator.** Operatøren bestilte fase 1–4 og 7. Fase 6 venter på
stabilitet og avklarte feil og mangler. GC er fortsatt utsatt. 0,5 ATR er et
utgangspunkt. Ingen ny terskel er valgt på DEV. TEST forblir forseglet.

EXTEND 001 stoppet ved feil oppslag av INITIAL i den nestede
fortsettelsesplanen etter oppstart 104. Ingen PLAN, CLAIM eller trening.
EXTEND 002 bruker opprinnelig INITIAL fra forelderens metadata.
Windows-loggen viste 6,116–6,163 s i første host_resources på fem
oppstarter. Les minnetelleren separat før to signerte 2 s-kontroller.

**Godkjent utvidelse 19.12, én kjøring.** Fortsett fra steg 32.
Kjør 12 på forhånd fordelte hele batcher per TRAIN-år, totalt 48 nye
oppdateringer per modell. Ingen gjentakelse av tidligere rader. Behold
modell, AdamW, normalisering, prior og 0,5 M5-ATR. Etter steg 80 leses
tilstanden tilbake før DEV-fasit åpnes. Ingen ny trening etter dette.
Sammenlign logaritmisk tap med fast TRAIN-fordeling, retning med alltid
OPP og siste endring. Bruk treff innen 10, 15, 20, 25, 30, 45 og 60 min
til Brier-skår for tid og rangkorrelasjon med faktisk maksimalbevegelse
i ATR på sammenhengende prisforløp. Gjenbrukt DEV 2025 og januar–juni
2026 hver for seg. Ingen direkte prognose i dollar, modellvalg, TEST
eller fase 6. Delvis utvalg kan ikke bestå full epokesammenligning.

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
Oppstartsproblemet er fortsatt åpent.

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

**Neste steg.** Kvalifiser og utfør kun den godkjente utvidelsen
etter tomgangskontroll og fysisk omstart. Mål oppstartstid for signert
sensorforespørsel separat med `scripts/gx1_passage_telemetry_ready.py`.
Ingen endring i tidsgrenser under preflight eller trening.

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

Kun den avgrensede utvidelsen ovenfor er godkjent. Den gamle prisbanemodellen hadde
kontrollpunkter ved 1, 2, 4, 8, 16 og 30 epoker. Den stoppet etter første
epoke med 1 109 oppdateringer. SCI005 gjorde 3 694. Delt INITIAL besøkte
1 109 batcher med **null** oppdateringer. Disse tre resultatene kan ikke brukes
som en lik treningssammenligning. `matched_evidence` krever nå samsvar mellom
faktiske epoker, delvinduer, batchbesøk, hopp og oppdateringer, samt egne
treningskvitteringer. Ingen tidligere engangsplan åpnes på nytt.

## Gjenværende arbeid og grenser

1. Fremskaff versjonert dokumentasjon på OANDA practice XAU_USD/M5/MBA
   med kjent publisering, mottak og gyldighet for hele perioden. Bruk
   `require_daily_evidence`. Behold ukekalender, gjenåpningsbar og UNKNOWN
   frem til en ny kalender er særskilt kvalifisert. Ingen automatisk innsamling.
2. Neste modellspørsmål er om innlært første side og tid slår den faste
   startfordelingen og kausale referanser. Krever egen admisjon før trening.
   Gjenbruk kvalifiserte TRAIN-arkiver og den delte starttilstanden bare med
   identisk funksjon. Hold retning, bredde, tid, første side og preMAE atskilt.
   Ingen valg av terskel eller horisont på gjenbrukt DEV. Alle familier og TF.
3. Krev sammenlignbare treningsarmer og kausal GC-støtte i alle 26 måneder
   uten endret makrogrunnlag. GC og ekstern makro er utsatt. Bevar fire egne
   D1-felt og H=L-maskeringen for nye kompakte funksjoner. Eldre vekter
   mangler denne normaliseringsrettelsen og skal ikke ommerkes.
4. Før uavhengig bekreftelse kreves en separat, urørt kilde med 252 brukbare
   D1-barer etter oppvarming i [fem-TF-protokollen](docs/NATIVE_FIVE_TF_PROSPECTIVE_DEV.md).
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
