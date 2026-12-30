# Native læring — gjenværende metode

> **Fra 30. desember 2026:** Status står i [STATUS.md](../STATUS.md). Moduler og ruter som denne siden kaller aktive eller beholdte, blant dem
> `native_future_state_m5_side_mean_*` og `scripts/gx1_native_ta_campaign_*`, ligger bare i git-taggen
> `archive/full-codebase-before-cleanup-20261230`. NEXT_RUN_POLICY nedenfor er den arkiverte filen. Siden er metode og historikk, ikke en plan.

Nåstatus, utført arbeid og aktuell hindring står bare i CURRENT_HANDOVER.md
og NEXT_RUN_POLICY.json. Dette er metodekrav, ikke en launchordre eller
historikk over daglige forsøk. Bruk eksisterende eiere og genuine resultater;
ikke relanser ferdige inputs, kapasitetstester eller engangsplaner.

## Retning med liten motbevegelse, operatørbestilling03.12.2026

Start med lagrede hele-issue SCORE-prognoser og egne cutoff-korrekte
prisbanemål: signert MFE og konservativ preMFE-MAE nedre/øvre, separat i bps
og kausal ATR på alle fem TF. Ingen ny lav-MAE-terskel, fremtidig beste side,
horisontvinner eller nyttevekt. Sanne masker og total/known/unknown bevares.
Episoder supplerer issueaksen; retrospektiv episodeorigin er ingen Entry.
Direkte SIDE er betinget på første hendelse; hele-aksebruk er beskrivende
og gir ingen ubetinget sannsynlighet, handelsregel eller økonomisk edge.

Direkte kontroller har radvise SCORE-prognoser, men bare aggregerte FIT-kurver.
Radvise FIT-strata krever egen eksakt nullstegs-readout av fastlagt checkpoint.
Fullnative kandidat kan gjenbruke eksisterende provider/encoder, men nytt
issue-relativt hode trenger fersk samlet INITIAL, ekte gradient- og kald
neste-stegskvalifikasjon. Endres også encoder, isolerer testen ikke historikk
alene. Eksakte porter og nåstatus eies av policy og CURRENT_HANDOVER.

## Aktiv forberedelsesprofil 29.11.2026: tekniske indikatorer først

Brukerens vedtak 29.11 styrer den aktive profilen foran eldre profilbeskrivelser
nedenfor. Alle åtte genuine tekniske XAUUSD-familier og M5/M15/H1/H4/D1 beholdes,
inkludert teknisk D1-kontekst. GC og 57 eksterne makrofelt utsettes til en senere,
separat kvalifisert utvidelse. Kilder, kode og originale resultater bevares.

Fire egne XAUUSD-felt beholdes som teknisk D1-kontekst: logavkastning over 1, 5 og 20
dager og 20-dagers realisert volatilitet. De skal avledes på nytt fra den bundne
native M5-kilden via kausalt lukkede D1-barer. Den gamle kryssmarkeds-/makro-
providerens verdier kvalifiserer ikke denne nye kildeidentiteten.
Profilkontrakten omfatter 261 signalfelt, 75 kontinuerlige kontekstfelt, ett
kategorisk kontekstfelt og 256 sekvensfelt på hver av de fem tidsrammene.

Utsatt ekstern makro skal være frakoblet alle aktive verdier, aliaser og
observasjonsmetadata gjennom den bundne input-/normaliserings-/modellkjeden.
Den tidligere historiske makrotilgjengeligheten forblir uavklart; frakobling
av en kilde er ikke et nytt PASS for dens gamle data. Endret ONLINE-funksjon
krever egen materialisering, normaliseringsidentitet og fersk initialbaseline
for den tekniske profilen. Tidligere makroaktiverte INITIAL-/replay-resultater
bevares med sitt opprinnelige omfang.

Bestillingen omfatter klargjøring; stor trening overlates til neste agent.
Alle 354 550 TRAIN-rader og den faktiske delvise siste batch skal inngå i den
avgrensede fulltreningsplanen. TEST-forsegling, M1-forbud, alle kapasitets- og
maskinvarevakter samt eksakt engangsadmisjon består. Gjeldende faktisk beredskap
og neste handling eies fortsatt bare av CURRENT_HANDOVER og NEXT_RUN_POLICY.

## Prognosemål før Entry

Retningsarbeidet bruker native M5 og kausalt lukkede M15/H1/H4/D1-barer.
M1-forbudet omfatter inputs, fasit, masker, akser/radutvalg, priorer,
normalisering, tap, modellutvalg, evaluering og dataklargjøring/metadata.
M1 tilhører senere oppfølging av en åpnet handel. Entry er pauset.
M1-avledede modeller/checkpoints brukes ikke som retnings-warmstart.

Markedsmålet er OPP/NED/FLAT. Brukeren bekreftet20.11 at FLAT betyr
sideveis marked og inkluderer eksakt like priser, slik det var ment før.
Usikkerhet og manglende kilde er ikke FLAT. Gjenbruk eksisterende valgt
markedsdefinisjon; ingen ny terskel eller klassekvote følger av avklaringen.
Target/output/loss/prior/score skal følge samme markedsklasser. Rå barfakta
beholdes som selvstendig kjent prisinformasjon og må ikke snevres inn av
markedets aktivitets-/sidemasker.

En liten støymargin kan brukes som en egen nøytralsone for netto
prisendring. Den rå barfasiten bevares. Noise-marginens eksplisitte
ATR-forhold og målidentitet må bindes samlet til target, modell, prior,
tap og skår før fit. Ingen gjettet standardverdi eller klassekvote brukes.
Target-eierens noise_margin_contract og producer-only
gather_next_bar_noise_margin utvider eksisterende gather uten å endre
noen rå felt. Canonical WilderATR14 velges fra siste lukkede TF ved issue;
hver TF bruker sin egen skala. Beregn/persister dette én gang før batchbruk.
Absolutt endring strengt innenfor båndet er nøytral, lik grense beholder
fortegn; eksakt null med kjente endpoints er kjent nøytral. Ikke-null uten
kjent margin er ukjent, aldri en gjettet FLAT. Kjent åpning holdes separat.
Dette er netto-nøytralitet, ikke bevis for en rolig prisbane; lokal
range-/aktivitetssemantikk og genuine observasjonsmasker beholdes.
Den eksplisitte noise_margin_dataset_contract binder råkontrakt, margin,
klasseorden DOWN/NEUTRAL_NET/UP og separate known/eligible-felt per task.
Kun denne opt-in-identiteten bruker noise-fortegn i prior, loss og skår;
standardruten beskriver fortsatt rå prisfortegn. Immutable målarrays og
kontrakten er målmetadata, aldri forward-input. Foldgrensen sensurerer
rå- og noise-felt samlet. Modell/state binder target-/objective-/priorhash
og avviser gamle EQUAL-states før parameterkopiering. En ny initialbaseline
og teknisk kald optimizerreplay kvalifiserer funksjonen før en ny hovedfit.
Kortmekanikk kan gjenbruke eksakt006-provider og dens24175-TRAIN-normalisering;
seksårsprovider krever sin egen gyldige normaliseringsakse.

Gjeldende barfasit er to separate sammenligninger på hver tidsramme:

- åpning nå minus forrige observerte bars åpning
- slutt nå minus forrige observerte bars slutt

Hver verdi gir fortegnet −1, 0 eller +1. Null er kjent likhet. Blandede
fortegn er to kjente opplysninger. Samtlige observerte barer med kjent
forgjenger merkes. ATR, størrelse, high/low-rekkefølge og gaplengde
begrenser ikke disse prisfaktaene. Faktiske kildegap, observasjonstellinger
og første kildebar uten forgjenger rapporteres separat.
Den tidligere 3,5 %-dekningen gjaldt en avløst målsemantikk.

Barene bruker eksisterende native M5-resampler og kausal tilgjengelighet
ved barlabel pluss TF-varighet. Åpning er første observerte M5-åpning
i TF-bøtten, slutt er siste observerte M5-slutt. Tomme bøtter skaper ingen
bar. Ingen manglende pris eller uobservert intrabarrekkefølge konstrueres.

Den tidligere råbar-ruten gir et M5-prognosetidspunkt framtidsfasit fra den neste faktiske
TF-baren som lukker etter utstedelsen. Målene leses først når sluttiden
er strengt før skåringsgrensen. Framtidig dato, indeks, dekning og masker
er kun målmetadata. De inngår aldri i modellens forward.

På høyere TF kan åpningen allerede være observerbar gjennom lukkede
M5-barer ved prognosetidspunktet. Dette merkes med faktisk første
M5-medlems tilgjengelighet. Prognosekvalitet for den senere sluttretningen
måles separat fra en åpning som allerede var kjent.

Opt-in-ruten `gather_fully_future_bar` velger første observerte TF-bar med
nominell start ved/etter issue, aldri pågående bar. Den binder varighet og
kanonisk handelsdøgnsfase; tomme bøtter skaper ingen fasit. Modning før
foldgrensen kreves før pris-/fortegn-/dekningsprojeksjon. Rå sammenligninger
beholdes separat fra en streng medlemsklokke for komplett nominell bar.
Kildeflagget source_gap er ingen kompletthetsmaske: et gap før barstart kan
sameksistere med full intern dekning. ATR beregnes fra kohortens maksimalt
nødvendige lukkede TF-prefiks og slås opp issue-kausalt per celle.

Et kildeflagg for complete=true er ikke en kalender eller et bevis på alle
forventede medlemmer. For et eksplisitt valgt vindu er observert delrange
bare en nedre grense: stor delrange kan bevise AKTIV, mens liten delrange
ikke beviser FLAT uten komplett/avgrenset prisbane. Et manglende sluttmedlem
kan dessuten gjøre siste observerte close eldre enn nominell TF-slutt.
Slik delvis positiv fasit krever egen valgt kontrakt; den innføres ikke ved
å endre eksisterende masker i det stille. High/low uten rekkefølge kan ikke
alene bestemme dynamisk sluttside, selv om nettofortegnet er kjent.

Streng nominell dekning er en kontrollreferanse, ingen automatisk ferdig
markedsvindu-definisjon. En faktisk statefasit trenger kvalifisert native
observerbarhets-/pauseeier, entydig lokalt vindu og separat konservativt
sidebevis. Manglende kalender/kilde blir ukjent; ingen pris fylles. Numerisk
ATR er ikke alene bevis for komplett historisk path. Råfakta går ikke tapt.

`fully_future_state_contract` binder den valgte neste fullt framtidige barens
high–low, issue-kausal0,5ATR14, native ukestenging, delvis positiv aktivitet
og konservativt sidebevis. Komplett eksakt nullrange er FLAT uten epsilon,
også ved null/manglende ATR. Ikke-null range uten kjent ATR er ukjent.
Komplett forventet vindu krever alle M5-medlemmer utenfor manifestbundet
ukestenging; andre hull unntas ikke. Endpoint er siste forventede åpne M5-close
ved komplett vindu, ellers bare siste observerte close uten sidebevis.

Ved komplett aktivt vindu er C−L og H−C de to endpointbevegelsene. Nøyaktig
én ved/over samme positive skala sertifiserer sin side; begge/ingen er ukjent.
Ved nullskala kreves strengt positiv bevegelse. Dette påstår ingen observert
high/low-rekkefølge eller universell latent regimefasit. Råfakta beholdes.

En separat, eksplisitt `v2_provider_hlc`-kontrakt kan bruke hashbundet OANDA
practice-D1 ved fast22UTC som provider-relativ H/L/C-fasit. Den krever eksakt
samsvar mot lagret mål-H/L/C, modne framtidsvinduer, kausal ATR og bundet
TRAIN-/kildeidentitet. `provider_hlc_observed` og `state_hlc_observed` er bare
fasitmetadata; de føres aldri inn i modellen. Fravær av attest gir gammel
standardoppførsel; feil attest avvises.

Denne ruten omskriver ikke `nominal_complete`, `state_window_complete`,
hulltellere, siste observerte endpoint-tid eller kalenderen. Den gamle
`partial_range_active` beholdes som M5-klokkefaktum og kan derfor være sann
samtidig med et nytt HLC-sidebevis. FLAT/side bruker kvalifisert HLC, samme
0,5ATR/materialitetsgrenser og samme XOR-regel; begge/ingen side er ukjent.
Providerclose er siste rapporterte close i baren, ingen bevist pris på det
nominelle sluttsekundet. Alle andre TF-er og input-/normaliseringsfakta
beholdes. Dette beviser ikke alle quotes, historisk kalender eller inputenes
førstevintage. Ny mål-/prior-/loss-/score-identitet krever egen kandidat-
kvalifisering og fersk initialbaseline før en ny, separat innrømmet fit.

Lagrede v1-prediksjoner kan skåres mot v2-fasit som eksplisitt
generasjonskrysset TRAIN-diagnostikk. Det er ingen v2-initialbaseline,
v2-læring eller senere generalisering. En fersk v2-baseline trenger egen
context/packet/score-adapter:14fasitarrays slices/akkumuleres, mens den
autentiserte sertifikatreferansen føres separat og aldri inn i NN-forward.
Modell/input/normalisering/prior,seed og eksakte maskinvare-/scopegrenser
bindes før nye forwards. Gamle workers og v1-checkpoints gjenbrukes ikke
som v2-kjøringsautoritet; ingen automatisk fit eller epokeserie følger.
En faktisk v2-INITIAL skal omfatte hele den ufiltrerte TRAIN-klokken og
alle fem TF med uendrede genuine inputs. En analytisk priorreferanse eller
en liten forward-probe erstatter ikke denne fullstendige NN-startmålingen.
En ny INITIAL-state og RNG sikres separat; ingen gammel v1-state tilpasses
for å få identitetene til å passe. Ingen optimizer eller oppdatering følger.

Ved målte avbrudd kan en egen, eksplisitt INITIAL-scoringrute bevare arbeid
som autentiserte batchoutputs. Hver ferdige originale kildeklokkebatch må
først ha faktisk native NN-forward, samme ferske modelltilstand, uendret
RNG og ingen gradient. Begge CPU-F32-logitarrayene lagres med readback og
immutabel kvittering sist; kilde, klokke, input, norm, fasit, attest, prior,
modell/RNG og faktisk kjøreclaim følger outputen. Progress-tall eller
priorgenererte logits er ingen erstatning for slike faktiske outputs.

Hvert nytt segment har egen eksakt engangsplan og fersk outputsti under
samme fryste baselinetrajektorie. Det konstruerer ferske parametre med
samme seed og krever bitidentisk modell-/RNG-hash mot original INITIAL;
vekter eller optimizer lastes ikke. Bare et sammenhengende prefiks med
lukkede source/input/model/RNG/policy/bootbevis kan leses igjen. Manglende
bevis feiler lukket. Kilde holdes fryst over hele baselinetrajektorien;
hvert segment må fortsatt ha fersk preflight, backup og signert hostadmisjon.
Alle maskinvare- og vedlikeholdsvakter beholdes, og segmenter relanseres ikke.

Den endelige initialmålingen skal fortsatt dekke hele TRAIN-klokken med
faktiske NN-outputs og samme fulle kanoniske skår mot matchet prior. Unike
fullførte batcher/NN-rader skilles fra fysiske konstruksjoner, cachelastinger
og forwards som ble avbrutt. Fullbaseline-kvitteringen publiseres sist og
binder en fullført segmentsluttkvittering; et komplett cacheprefiks kan
valideres ferdig med null nye forwards, uten å kalle gamle outputs nye.
Dette gir ingen treningsadgang, selv om faktisk INITIAL og egen kald replay
senere blir teknisk godkjent. Læring, senere generalisering og edge må måles.


ACTIVE og UP|ACTIVE gir DOWN=a(1−s), FLAT=1−a, UP=as. Kjent aktivitets-BCE og
sertifisert side-BCE deles på kjente aktivitetsceller. Ukjent side gir null
direkte sidehodegradient med bevart aktivitetsgradient; helt ukjent celle er
ingen klasse og gir skip. Samme sannsynlighet/masker brukes i output/tap/skår.
Full treklasseskår krever kjent FLAT eller sertifisert side. TRAIN-only
Laplace1-binærpriorer følger samme masker; null støtte er UNFITTED. Skårer på
observert støtte beviser ikke ubetinget kalibrering ved selektiv observerbarhet.

`NativeFutureStateReadout` og `NativeFutureStateModel` bruker de samme
native TF-representasjonene og normaliserings-/inputbindingene, uten gamle
råbarhoder i opt-in-ruten. Hodevekter starter0 og bias i frossen TRAIN-prior.
Dette gir prioroutput uavhengig av hidden: initial paritet alene beviser ikke
featureverdi eller læring. Hele input-/norm-/target-/prior-/modellidentiteten
kontrolleres før checkpointparameterkopiering; ikke-persistente hjelpebuffere
regnes ikke som serialized state. Default råbarmodell bevares numerisk.

Gjenbruk kvalifisert featurecache/normalisering bare ved eksakt samme input-
TRAIN og vindusunion, aldri ved å filtrere statistikk etter nye framtidsmasker.
Endret funksjon krever fersk helkohort-baseline og kaldt optimizerreplay før
hovedfit; en begrenset forwardkontroll er ikke denne treningskvalifiseringen.
Ingen ny gradientruting/vekt eller fit innrømmes av mål-/outputkontrakten.

Den eksplisitte opt-in-referansen `backbone_gradient_policy='M5_primary'`
fører både M5-aktivitet og M5-side tilbake til den delte representasjonen.
Høyere TF-hidden løsnes bare før egne readouts; alle deres inputstrømmer og
hoder beholdes. DefaultNone er fullt koblet. Policyen bindes i fullmodellens
identitet, og cross-policy-restore avvises før parameterkopiering. Korrekt
ruting er ingen produksjonsvinner; sammenligningen må bruke samme input, initial,
prior, mål, masker og budsjett uten CONTROL-basert valg.

En rettet makropubliseringsklokke krever ny kilde-/makro-/provider-/aksebinding.
Ved en dokumentert COT-klokkerettelse kan eksisterende native TA-/TF-arrays
gjenbrukes byteeksakt. Rematerialiser hele61felts F64-makroflaten fra de samme
bundne kildene; F32-cache kan ikke rekonstruere det gamle F64-bindingstallet.
Krev57uendrede makrofelt og bare4endrede COT-kolonner/aliaser/masker, deretter
full immutable publisering/reload. Normalisering refittes av eksisterende
whole-TRAIN-eier; fire løse konstantpatcher beviser ikke support, extrema eller
statistikkbinding. Gamle input/checkpoint-bevis beholder sitt tidligere omfang.
Den korrigerte whole-TRAIN-normaliseringen krever eksakt uendret native issue-
og vindusunion, uendrede ikke-COT-statistikker og uavhengig råkolonneberegning
av berørte robuststatistikker, ikke bare like outputdimensjoner.

CUDA-mekanikk bruker ny eksakt plan og aktuell idle-/boot-/bibliotek-/GPU-
identitet uten CUDA-initialisering før CLAIM. Kvalifiser faktisk optimizer,
alle Python/NumPy/CPU/CUDA-RNG-stater, disk-readback og bitidentisk kald replay.
V3 provider-HLC på alle fem TF har en egen låst sammenligningsspec;
D1-v2-kontrollene svekkes ikke. Uendret binær skåringsmatematikk brukes både
med radvekting og lik vekting per observert målbar innen samme kjente task.
Issue-spesifikke ATR-skalaer kan gi ulike etiketter for samme målbar; skår
hver rad først og gjennomsnitt deretter innen målbaren. Gjennomsnitt av
logits eller én valgt etikett per målbar er ikke den samme skåren.
Alle fem TF og UTC-målårene2021–2025 beholdes. Side NLL/Brier må slå egen
frossen V3-prior under begge vektinger; priorlik INITIAL er ett identitetsvitne.
Rangering og faste tidsblokkers stabilitet rapporteres samlet med proper
scores. Tom/ensidig støtte er UNKNOWN, ikke reseleksjon eller klassekvote.
Kalibreringsavvik og faste sannsynlighetsbins er deskriptive; ingen kalibrator
eller terskel fittes. TRAIN-evidens kvalifiserer ikke senere generalisering.

Historisk kildeautoritet skal angi instrument, feed/miljø, effektive datoer,
klokkesone og om beviset gjelder quotes, candle-tilgjengelighet eller handel.
Normal publiseringsplan og dagens reviderte verdi beviser ikke historisk
førstevintage. En datert FX-/NY-hendelse gir ikke automatisk XAU/practice-
kalenderautoritet. Referanseobservasjoner innføres som modellhistorikk bare
etter eksplisitt ny kilde-/kalibrerings-/cache-/normaliseringskvalifisering og
fersk INITIAL/replay for den endrede funksjonen.

Full INITIAL er en separat null-update-plan på hele ufiltrerte input-TRAIN.
Equal-length-TF-optimalisering kvalifiseres i sin faktiske no_grad-evalrute;
slik outputparitet er ikke alene bevis for treningsgradientparitet. Bevar
umiddelbar/gruppert finite-check-paritet separat gjennom backward.

En mindre TRAIN-kohort har en kildeklokkeselektor låst før nytt målinnsyn.
Klokkeutvalget forsegles før kohortens måloppslag: alle observerte22UTC-døgn,
opptil16jevnt spredte issues per døgn, inkludert endepunktene.
Ingen targetfilter, klassekvote eller top-up. Whole-TRAIN-normalisering og
factoryprior beholdes. En ny kohortprior er kun sammenligningsgrunnlag ved
scoring; den mates ikke til modellen. HelTRAIN-hovedrapporten bruker bare
whole_TRAIN_factory-referansen fra354550issues; studieprior20727 kan finnes
i studieevidensen, men merkes aldri som matchet fullTRAIN-referanse. Null støtte bestemmes av fit_status/
count, selv om den kanoniske Laplace-representasjonen har0,5 som plassholder.
Uidentifiserte priorer gir ingen estimert sannsynlighet eller avhengig
fulltreklasse-/Brier-/rangeringkreditt.

Fullt koblet og M5_primary sammenlignes med samme ferske seed, kohort,
forhåndskvalifiserte batcher og to faste kronologiske pass. INITIAL og begge
pass scores uten ekstra forward ved logitfangst; kjente masker og unike
framtidsbarer rapporteres separat. Tre kildeklokkefaste sluttmodellpaneler
måler data-gradienter, ikke optimale taskvekter eller AdamW-nytte. Kald replay
har egen eksakt engangsadmisjon og dupliserer bare det deklarerte steget.
Batch-effektivitet velges kun fra fullførte rader/sekund innen vaktene;
prosessens reserverte minnehøyvann er ikke en kandidatspesifikk måling.
Et faktisk GPU-totalminnebrudd kan kreve frigjøring av ubrukt allocatorcache
ved returnerte fasegrenser. Dette skjer utenfor målt tid, aldri per treningssteg;
verifiser uendret liveallokering/modell/AdamW/full RNG og ikke-økende reservasjon.
Bevar globale peakmål og alle ressursgrenser. En stoppet plan er konsumert;
ny kilde og nye allocatorforhold krever separat eksakt måleplan.
Et fortsatt brudd etter kontrollert cachefrigjøring kvalifiserer ingen vinner
eller bestemt kandidatfeil. Neste eksakte plan kan avgrense kandidater; bevar
målbare fasegrenser i flush-et logg utenfor tidtaking og merk utelatte batcher
som ukvalifiserte. Å redusere batchkandidater fjerner ingen genuine features.

Checkpointets uforanderlige trajektorie binder også faktisk inputbygger,
normalisering, prior, mål, numerisk kilde, rekkefølge og epokebudsjett.
Ny eksekveringsplan kan ha ny boot/policy/output, men endrer ikke original
trajektorie eller cursor. Hver INITIAL/periodisk/final PT får varig JSON-
kvittering med original fil-SHA, posisjon og full stateproof før en senere
feil kan inntreffe. Restore validerer autentisert originalproof og faktisk
optimizer-slotinventar før parameterkopiering; andre AdamW-momenter skal
være endelige og ikke-negative. Primitive checkpointmetadata lagres med
vanlige Python-typer; weights_only=False eller ekstra pickle-allowlist er
ikke en gjenopprettingsløsning.

En egen fysisk recovery-prøve krever dokumentert ny Windows- og WSL-boot,
kompatibel GPU/bibliotek/funksjon, original checkpointkvittering og eksakt
sluttproof. Forgjengernes Main/resume hadde egne porter og én-epokesgrense;
private prøver åpnet ingen hovedfit eller automatisk epokeserie. Disse eldre
prøvene ga ingen adgang til CONTROL-basert early stop.

Nytt brukerbestilt opplegg 29.11: en separat ren teknisk kampanje med maks30
hele TRAIN-epoker og forhåndsdefinert utviklings-VAL-early-stop. Det er en ny
admisjon, ikke en relansering av eldre planer. VAL er Jan–Jun2026, TRAIN slutter
01.01.2026 og TEST fra juli forblir forseglet. M5 sertifisert-side middel-BCE,
patience3/min_delta0.0001, faktisk fabrikkbaseline som BEST epoke0. Epoke/fase,
VAL-historikk, BEST og stoppteller inngår i checkpointproof. LAST videreføres;
BEST lastes ikke under fit. Én capped epoke/rest per jobb; kilde- og fysisk
kvalifisering samt aktiv status står i CURRENT_HANDOVER/NEXT_RUN_POLICY.


Aktiv kanonisk plan-/admisjonsmodul er
`gx1.audit.native_future_state_m5_side_mean_campaign_v1`, med
`--v3-m5-technical-only-campaign-plan-json`,
`--v3-m5-technical-only-campaign-plan-sha256` og `--preflight` før admisjon.
`gx1.audit.native_future_state_m5_side_mean_campaign_engine_v1` eier epoke/cursor,
VAL/BEST/early stop og varig tilstand. `scripts/gx1_native_ta_campaign_ops.py`
eier preflight/admisjon/lukking/backup; `scripts/gx1_native_ta_campaign_controller.py`
kjører segmentene serialt fra registrert LAST med en ny engangsplan per segment.
Forgjengerrutene `native_future_state_m5_side_mean_full_run_v1`,
`native_future_state_m5_side_mean_full_train_v1` og
`native_future_state_m5_side_mean_full_resume_v1` beholdes; den aktive kampanjen
gjenbruker kvalifiserte primitiver.

Den ordinære VAL-rapporten inkluderer beskrivende målinger fra de samme
foroverpasseringene på alle fem TF: conditional-side UP/DOWN på sertifisert
side-maske og separat kjent ACTIVE/FLAT på aktivitetsmasken. Accuracy,
forvekslingsmatrise, klasse-/prediksjonsantall, faste klassereferanser, Brier
og middel-sannsynlighet rapporteres uten nye forwards. Terskelen er fast
logit>=0 (positiv ved eksakt0). Ukjent er ekskludert, aldri ommerket til FLAT.
Dette er ikke samlet treklasse-/handelsaccuracy; AUC inngår ikke. M5 middel-BCE
styrer fortsatt modellvalg/early stop. Eldre BCE-only-rapporter endres ikke.

29.11-kvalifiseringen publiserte varig checkpoint, fanget kontrollert SIGTERM
og skrev autentiske RESULT/TERMINAL før lukking og FINAL-backup. Først deretter
kom fysisk Windows-/WSL-omstart; en ny prosess gjenskapte neste hele MAIN-batch
med alle ti tilstandshasher og kampanjetilstanden identiske. Omstarten avbrøt
ikke en aktiv treningsprosess. Hardreset/strømbrudd uten gyldig terminalbevis
er fortsatt ikke kvalifisert og avvises av dagens metadata-/admisjonsport.
Aktivt bevis og flagg eies av CURRENT_HANDOVER/NEXT_RUN_POLICY. Fire tekniske
updates er et prefiksbevis, ikke alle avbruddspunkter eller en tids-/edgegaranti.

En teknisk optimizerprøve med whole-TRAIN-statistikk/prior er et avgrenset
prefiks av denne trajektorien, ikke en uavhengig liten FIT-sammenligning.
Målmasker velger ikke inputrader. Nullstilte hodevekter gir null initial
backbone-datagradient; mål reell forbindelse etter første hodeoppdatering,
og skill datagradient fra AdamW-decay og momentum. Familiegradientkontakt
beviser ikke nyttige enkeltindikatorer eller optimal felles taskvekt.
Rapporter unike målbarer og observasjonsstrata; gjentatte M5-prognoser mot
samme D1-bar er ikke uavhengig fasit. Positiv delrange er selektiv støtte,
ikke ubetinget aktivitetskalibrering.

Kald replay skal bindes til samme fryste policy og plan før payload/model
lastes. Checkpoint publiseres med no-replace og fil-/katalog-fsync, hashes
fra faktisk fil og lastes tilbake fra disk. Verifiser modell, optimizer,
RNG, scheduler, cursor, batchrekkefølge, stegrapporter og skår. Prosessreplay
er ikke i seg selv en OS-reboot- eller diskhavarigaranti. Et komponentbevis
for identiske bodyvekter gjør ikke en tidligere backend til en ny helkohort-
baseline uten dokumentert kompatibelt numerisk domene.

Alle genuine indikatorer, åtte spesialistfamilier og D1/makro beholdes.
ATR er en inputindikator. Den er ingen terskel for om open/close-fasiten
er kjent. Samme M5/høyere proveniens gjelder hele featurekjeden.

Squeeze-parametre for retning bruker egen fem-TF-kontrakt i
`volatility_squeeze_state_v1`. Fit, parameterfil, manifest og binding
skal angi native M5-manifest og samme egne fit-plan. Produsenten beviser
native barer til fit-tabellenes hash og cutoff. V29-registerfit bruker tilsvarende egen
native M5-plan. Fit-start, fit-slutt, opprinnelig M5-manifest og fysiske
rårammehasher bindes ved produksjon og reload. Statistikkfitting stopper
før utviklings-VAL juni2026; TEST åpnes ikke.

Den nye M5-featureprovideren bygger de kanoniske full-TA-feltene på nytt
fra formel-eierne. Samme-M5-aliaser gjenbrukes bare gjennom den eksakte
alias-eieren. Alle fem TF bruker sine egne lukkede barer, og lokal
trendlinje beholder sin egen96-barsgeometri. Makro bygges fra den
pinnede kildeeieren med bundne tilgjengelighetsklokker. Deklarert as-of-
kobling må skilles fra dokumentasjon av hvert historiske publiserings- og
revisjonstidspunkt; sistnevnte følger ikke automatisk av kildehash og lag. Fitting av statistikk
bruker hele unionen av faktiske TRAIN-vinduer, aldri samplet batchstatistikk.
Manglende observasjoner og warmup beholdes; ingen gammel M1-akse eller
normalisering brukes som snarvei.

Hele råforhistorikken går gjennom de stateful formel-eierne før utvalg.
Fysisk lagring kan deretter begrenses til de forhåndsdeklarerte prognoseradene,
95 tidligere lokale barer og unionen av faktisk konsumerte TF-/kontekstvinduer.
Opprinnelige globale M5-/TF-rad-IDer, kildeakser, verdier og hasher bevares.
Utvalget bruker kjente inputklokker og planlagt TRAIN-grense; framtidig fasit
eller målmasker velger aldri modellens inputvinduer.

Validering av lange matriser skjer i begrensede blokker. En full float32-flate
utvides ikke til float64 bare for finittkontroll. Prefixklassifisering og
feil på infinity eller senere observasjonshull skal være uendret over
blokkgrenser. Ferdige parameterfiler og fysiske inputartefakter gjenbrukes
bare under deres opprinnelige kilde-, parameter- og populasjonsidentitet.


Fasit og indikatorer kan ha forskjellige globale TF-radnumre: fasiten
beholder første observerte delbar, mens feature-eieren kan kreve at label
ikke ligger før råkildens første M5-start. Valider hver eiers komplette
akse mot egne rad-ID-er; koble deretter på eksakt start-/tilgjengelighetstid.
Et likt radnummer er ikke bevis for samme bar. Ingen hardkodet indeksforskyvning.

Feltdomener følger formel-eierne, aldri bare verdiene i et tidsutvalg.
Binære felt bevarer0/1; signed EMA-stack bevarer-1/0/+1 med eksplisitt
semantisk enhetsskala. Binære og signerte aliaser har samme domenebehandling
på tvers av signal/kontekst/TF. Statistikkdeling følger eksplisitt aliasbinding
og faktisk TRAIN-populasjon. En konstant TRAIN-periode gjør ikke et
signed felt binært og gir ingen generell tillatelse til å omgå nullskala.


Ved manglende empirisk spredning brukes bare en eksplisitt kildebevist enhet.
Native M5 geomchan_apex_proximity har kildefast[0,1]-område; ved én avvikende
TRAIN-observasjon beholdes median og full-rangeenhet1, med null sprednings-
estimat og faktisk støttebevis. Generiske TA-felt får ingen slik overstyring.
GC bruker sine deklarerte fysiske enheter og observasjonsmasker; helt ukjent
felt har null parameterestimat, forskjellig fra et kjent sjeldent felt uten
estimerbar spredning. Ingen M1-enhetsplan gjenbrukes.

GC reduseres direkte fra originale MBP-hendelser til300s-bøtter og egne
høyere TF. Ingen minuttmellomlag eller tidligere GC-kilderegister innrømmes.
Mengder, prisstiger, integral-summer, observerte varigheter og hendelses-
klokker bevares; normalisering beregner ikke gjennomsnitt av gjennomsnitt.
GC/XAU-basis bruker samme native M5-slutt, med hendelsesalder separat fra
intervallalder. Manglende GC-/D1-forhistorikk har verdi0 bak observed0,
aldri en oppdiktet markedsverdi eller grunn til å fjerne en kjent M5-rad.

Hver TF har separate treklassehoder for åpning og slutt i
NativeM5BarDirectionModel. Klasser er -1/0/+1 og blandede fortegn beholdes.
Tap og skår bruker samme modne, observerte celler. Allerede kjent åpning
får separat diagnostikk, uten prediksjonskreditt. Tap summeres og telles
per TF og oppgave før samlet divisjon. Framtidige koblinger mates aldri
til forward. Den aktive encoderruten konstruerer ingen gamle minuttqueryer.
Fysisk parameterfit, hele normaliseringspopulasjonen, faktisk modellkonsum
og en fersk initialtilstand må kvalifiseres før noen modellfit.

Nye mål krever egen kilde-/input-/målidentitet, fersk baseline og samme
semantikk i output, tap og skåring. Målene skal følge de fem TFs egne
barer. Gjentatte høyere-TF-mål ved flere M5-utstedelser er avhengige
observasjoner, og unike målbarer rapporteres. TEST er forseglet.

Metode for tidligere og senere faser nedenfor gir ingen adgang til M1
eller den avløste ATR-/intrabarfasiten i det aktive retningsarbeidet.

## M5-hovedklokke og nyttig samarbeid

Beslutningstakt, prognoseskala og senere holdetid er forskjellige begreper.
M5 er hovedklokke; høyere TF og alle åtte familier støtter forståelsen av
korte og lange forløp. Hver TF har en reell framtidsoppgave; M5-klokken
innebærer ikke at bare M5 skal lære eller at høyere TF alltid skal være enige.
Operatørvalget er neste helt framtidige TF-bar/tilstand: nominell barstart ved
eller etter utstedelsen. Pågående barprogresjon er input-/referansekontekst,
ikke bevis for å ha forutsett en helt ukjent bar. Eksakt observasjon, modenhet,
lokal aktivitet og kjent/ukjent side bindes i samme target/output/loss/score.
 Lukkede OHLC-baserte geometrier/relasjoner bevarer
kropp, veker, avvisning, brudd, retest, trend og mønsterkontekst. Ingen navngitt
candle-klasse trenger et eget supervisert hode bare fordi den er en inputform.
OHLC alene beviser ikke high/low-rekkefølge inne i samme bar.

M5-only direkte shared-gradient kan allerede lære å bruke H1/H4- og øvrige
inputencodere gjennom M5-feilen. Det som avkobles er hjelpetaps direkte
oppdatering av fellesparametrene. Fellesgradient fra flere oppgaver er en
kandidat, ingen garanti for nyttig samarbeid. Den må vurderes mot M5-primary-
referansen, etter kontroll av at hjelpeoppgavene måler ukjent framtid.
Et godt høyereTF-tall på en delvis observert målbar beviser ikke M5-støtte
eller framtidig bevegelse fra utstedelsestidspunktet.

Før ny gradientruting: bruk faste kildevalgte TRAIN-paneler fra gjeldende
modell/mål til en oppdateringsfri diagnose av primær-/hjelpegradientnormer og
retning på de samme fellesparametrene. Oppgi faktiske celle-/målbartellinger,
ukjente masker og hvilken tapsdenominator som brukes. Vekter/algoritme velges
ikke ved gjettede prosenter eller CONTROL-utvalg. Rå gradientretning er ikke
AdamWs faktiske oppdatering og beviser ikke læringsgevinst. Gjenbruk tidligere
målinger innen eksakt gyldig omfang; eldre råbarfasit avgjør ikke en ny oppgave.

Én begrunnet kandidat kan deretter kvalifiseres med bundet mål/output/loss/
prior/score, fersk initialbaseline når funksjonen endres og ekte gradient-/
resume-kontroll. Nyttig samarbeid vurderes på primær framtidig retningskvalitet
og de deklarerte øvrige skalaene, ikke store attentionvekter eller hvor ofte
TF-ene er enige. TEST og alle modell-/treningsporter består.

### M30 og kontrollerte videre steg

M30 vurderes som sjette strøm sammen med beholdt M15. Det er en ny identitet,
ikke bare et nytt navn i en TF-liste: clocks, faktisk nativeM5-resampling,
varmehistorikk, familieflater, vinduer, TRAIN-kalibrering/normalisering, modell-
geometri, hoder, mål, score og cache må stemme. Eksisterende stats gjenbrukes
bare der identisk fysisk TRAIN-populasjon bevises. Ingen M30-vinduslengde eller
kost/nytte gjettes; verdiene bindes fra målt datadekning og kapasitet.
Nye prediktive celler endrer Ntotal selv når hjelpehoder er detached.

Kvalifiser ny framtidssemantikk på den eksisterende fem-TF-referansen før en
rutingseffekt vurderes. Isoler deretter én kontrollert delt-gradientkandidat
med samme input/initial/mål/masker/stats/prior/schedule/budsjett. M30s ekstra
informasjonsverdi krever en egen sammenligning med fast framtidssemantikk;
endrede mål og ekstraTF må ikke blandes til en udokumentert årsaksforklaring.
Oppgaver kan være legitime og likevel ha ulike retninger. Gradientnorm eller
et enkelt checkpoints cosinus gir ingen automatisk taskvekt/optimal algoritme.

## Kort native barretnings-fit

Lås tidligere TRAIN og senere CONTROL på kildeklokker før utfall/skåring.
Ferdige inputarrays kan deles kronologisk, men statistikk fra hele pakken
kan ikke gjenbrukes hvis pakken også inneholder CONTROL. Ny normalisering
bruker bare unionen av faktisk konsumerte TRAIN-vinduer. Begge kohorter
bruker samme fysiske felt-/kildeakse og én ny, frossen modellbinding.

Ved en eksplisitt mindre kontroll skilles den opprinnelige TRAIN-poolen
for inputnormalisering fra de valgte FIT-radene som faktisk optimaliseres.
Frys poolidentitet og ordnede kilde-ranker før utfall/prognoser leses.
Alle valgte FIT- og senere CONTROL-rader skåres før/etter; opprinnelige
data og ukjente utfall beholdes. En matchet prior tilpasses valgte FIT,
ikke en større pools fasit.

En fast treklasse-referanse tilpasses de samme prediktive TRAIN-cellene:
Laplace1 gir (klasseantall + 1) / (celleantall + 3). Kjent åpning utelates
fra fit og har separat diagnostikk. En celle uten TRAIN-observasjoner
merkes eksplisitt ufittet. Verken referanse eller normalisering tilpasses
CONTROL. Tap, proper-score og prior bruker samme modne målmasker.

Den vedtatte TA-only-kandidaten bruker null sluttvekter og float32
logaritmer av den frosne Laplace1-TRAIN-prioren som head-bias. Alle genuine
TA-familier og M5/M15/H1/H4/D1 beholdes; GC er utsatt. Startlogits skal
være identiske med priorreferansen på hele valgte FIT og CONTROL.
Et hode uten prediktiv TRAIN-støtte beholder den eksplisitt ufittede,
uniforme pseudocount-referansen og får ingen læringskreditt.
Initialiseringsidentitet og priorhash bindes i modellkontrakt og state;
ulikt priorgrunnlag skal nektes ved strict load. Den historiske tilfeldige
initialiseringen beholdes uendret uten eksplisitt priorvalg.

Null sluttvekter gir forventet null signalgradient til backbone i første
steg. Neste steg skal bevise faktisk ikke-null backbonegradient; AdamW-
vektnedbrytning alene er ikke et slikt bevis. En ny teknisk plan kontrollerer
også kald neste-steg-paritet over passgrensen. Hovedrundens antall pass,
checkpoints og kjøretidsbudsjett fryses fra teknisk throughput før kjøring;
senere CONTROL velger verken passantall eller beste checkpoint.

En separat teknisk engangsplan skal bevise ekte optimizeroppdatering og
kald neste-steg-paritet i en ny prosess. Checkpoint binder modell, optimizer,
CPU-/CUDA-/NumPy-/Python-RNG, cursor, eventuell scheduler og inputidentitet.
Filhash valideres før dekoding. Den tekniske planens vekter brukes aldri i
hovedrunden; bare de kvalifiserte TRAIN-statistikkene og prioren kan gjenbrukes.

Hovedrunden starter med ferske vekter og skårer hele de valgte FIT- og
CONTROL-populasjonene før og etter et fast oppdateringsbudsjett. Korte
halebatcher og rader uten modne mål beholdes i dekningsrapporten. Unike
TF-mål telles på hele kohorten, ikke ved å summere batchvise unike tellinger.
Små tekniske kontrollpaneler kvalifiserer ikke en full prognosebaseline.

Den bestilte sammenligningen av batchrekkefølge gjenbruker den genuine
TA-only-normaliseringen, prioren, kohortene, modellen og firepassbudsjettet.
Bare rekkefølgen av de 96 hele B16-TRAIN-blokkene endres per pass.
En dedikert lokal PCG64-generator med det eksisterende recipe-seedet lager
fire permutasjoner før label-/CONTROL-vurdering. Planen binder blokkordre og
source-row-hasher; checkpoint binder hele schedule og neste opprinnelige
blokk. Causal vindusrekkefølge og den senere CONTROL-perioden er uendret.
Scoring skjer fortsatt i samme kanoniske radrekkefølge ved start og etter
hvert av de fire faste passene. Ingen valg av beste checkpoint eller seed.

En navngitt kildebro må bevise identiske numeriske eiere, modell/loss,
AdamW/clip, normalisering, RNG, score og reload mot den genuine mechanics-
kontrollen. Bare den eksakte nye orkestreringen og dens guard-/teststier
kan avvike. Eksisterende genuine cold-resume-bevis gjenbrukes sammen med
fokusert negativ kontroll av den nye schedule/cursor-bindingen.

OPP/NED/FLAT-kalibrering vurderes med proper scores og klassevise
sannsynligheter; endret argmaxfordeling alene beviser ingen retningsverdi.
FLAT er sideveis marked og inkluderer eksakt like priser. Eksakt pris-LIK
alene dekker ikke hele den valgte markedsdefinisjonen. Bevar råbarfakta og
gjenbruk den eksisterende lokale aktivitets-/netto-eieren med sanne masker;
koble markedsklassene samlet til target, output, prior, loss og score.
Avklaringen20.11 er gitt; ikke spør om samme semantikk igjen. Det vedvarende
vektingsmålet avsluttes ikke av én teknisk kontroll eller én liten fit.

En oppdateringsfri shared-gradient-diagnose kan gjenbruke et hashbundet
FINAL-checkpoint som analyseobjekt på CPU, aldri som skjult warmstart for
en ny hovedfit. Bare faste TRAIN-paneler inngår i forward/loss/gradient.
M5-close og øvrige prediktive tap bruker samme native Ntotal; pooled panel
vektes med faktisk celletall. Negativ kryssdot alene beviser ikke at samlet
rågradient motarbeider M5, og rå evalgradient er ikke faktisk AdamW-retning.
Ved nullnorm er cosinus udefinert. Modell/statistikk/RNG/.grad=None skal
bevares; ingen optimizer opprettes. Egen eksakt CPU-produceradmisjon,
kilde-/checkpointporter og intern tidsgrense kreves med alle treningsporter stengt.

En tidligere, avgrenset råbar-gradientkonflikt begrunnet én eksplisitt, valgfri
M5-close-primary referanse; dette er ingen generell dom over dagens oppgave: bare M5-close-headen mottar attached hidden,
øvrige ni hoder mottar detached hidden. Alle hoder lærer fortsatt egne
parametre; alle features, TF, mål, masker, tapsledd og native Ntotal beholdes.
Dette endrer gradientruting, ikke klassevekter eller forwardverdier ved like
parametre. Defaultmodellen beholdes. En ny modell-/stateidentitet, ekte
freshbaseline, aux→shared eksakt0, gradienter til støttede aux-hoder og M5-sharedgrad
etter første headoppdatering samt ny bit-identisk kald replay må kvalifiseres.
Hovedrunden bruker ferske vekter og samme frosne PCG64-ordning; dette er én
kontrollert kandidat, ingen søk over tapsvekter.

Bruk eksisterende eksakt bundne trainerklasse og maskinvarevakter.
M1-forbud, TEST-forsegling og Entry-pausen gjelder også optimizer/resume.
Ingen automatisk ekstra runde eller påstand om edge følger av et lavere tap.

## Før en modell kan startes

Aktuell ren/committet/pushet kilde, fysiske inputs, preprocessing og
TRAIN-/CONTROL-koordinater må være eksakt bundet i kanonisk recipe/campaign.
Dynamisk Entry-only binder faktisk hele TRAIN-populasjonen og kanonisk
ordre via eget vitne; dette er ingen målt Exit-samplerbenchmark.
Manifestets split-end er eksklusiv og kan være lik cutoff. Faktiske
fit-/pris-/pointerklokker må fortsatt være strengt før riktig cutoff. Et separat finite native-vindu og eksisterende
cgroup-/host-/GPU-vakter må faktisk godkjenne kjøringen.

Fysisk omstart krever at alle prosjektjobber, writers, låser og GPU-beregninger
på maskinen er ledige. Etterpå verifiseres ny Windows-boot, WSL, kilde og
artefakter. En terminal eller lav temperatur alene er ikke slik dokumentasjon.

Fersk nullstegs ONLINE/TARGET skal bruke samme nåværende funksjon og delte
moduler. Historiske checkpoints, constructor metadata eller identiske
vekthasher erstatter ikke genuine initial-/funksjonsparitetsmålinger.
Endret ONLINE-funksjon krever en ny faktisk initialbaseline.

Dynamisk Entry-only bruker dagens feltdimensjoner, feltrekkefølge, åtte
spesialistruter og cachebindinger i fersk constructormetadata. Seks eksplisitte
arkitekturskalarer kan videreføres fra hashbundet metadata; historiske vekter,
gammelt feltkart og gammel normalisering brukes ikke. Faktisk nullstegs
ONLINE=TARGET=EMA0 og funksjonsparitet må deretter måles på nye kilder.

Dynamiske nettotargets bruker bid/ask-priser pluss separat hashbundet
deklarert kurtasje, slippage og finansiering. Kostautoriteten skal dekke
samme TRAIN/control-periode og samme M1-Parquet og manifest som målgrunnlaget.
Aktuelle vilkår er prospektive antakelser; de beviser ikke historiske kostnader.
Ingen utdatert autoritet relabeles, og ingen manglende kostnad settes til null.
Regelen om stengt broker gjelder også nye leseoppslag uten særskilt tillatelse.

Frosne256TRAIN- og256CONTROL-entries måles separat. Percohort er profilen
16encoderforwards med batch16,256entries,10800s og progress hver16forwards.
Alle480horisonter deler samme encoderforward. Disse computegrensene lager
ingen Exit-stateviews eller handelsregel. Native-/yttergrensene12000/13800s
og eksisterende maskinvarevakter beholdes.

## Teknisk kvalifisering av dynamisk Entry

Før epoken må faktisk dynamisk komponentparitet og Entry-only optimizer/resume
bevises på samme kompaktprofil og frosne data. Legacy entry_action_q_bps-smoke
er ingen slik kontroll. Initialmåling bruker null optimizersteg og
training_enabled=false. En særskilt hashbundet teknisk kvalifisering må ha
training_enabled=true, full_epoch_training_allowed=false og eksakt avgrenset
policy/recipe/campaign før noen teknisk update tillates.

Paritet bruker første16 i de samme256TRAIN/256CONTROL-kohortene, evalmodus
med og uten gradientsporing, fire forwards og null updates. Alle480queryer,
komponenter, forecasts, kandidatretning og ties kontrolleres; toleranse er
forhåndsvalgt1e-4bps/rtol0. Modell, RNG, optimizer/EMA og originalpointer
bevares. Batchenes inputs, queries, targets og masker bindes separat.
Faktisk097 viste ulike fused hostdispatch-veier mellom no_grad og grad
med samme CUDA/eval/FP32/input/vekter; første komponent overskred låst
toleranse. Felles _model_forward_fp32 avgrenser nå MHAfastpathFalse til
dynamisk Entry/deterministiskFP32 rundt selve modellkallet og gjenoppretter
forrige verdi i finally. SDPAvalg, autograd og andre faser/presisjoner
beholdes. Faktisk CUDA-paritet skal fortsatt verifiseres på ny kilde. Toleransen beholdes; hostdispatch alene er ikke
kausalt bevis for rettelsens effekt.

Ved paritetsfeil publiseres PARITY_FAILURE.json atomisk før samme feil kastes
videre: rolle/kohort, fullførte forwards, faktiske sammenligningstall og
gjenopprettingsobservasjoner. De samme to forwardene per rolle observeres
med CPU-only Torch-profiler uten shapes, stacks eller minneprofil. Kun
ATen-attention-/transformer-operatørnavn og antall lagres. Dette viser
hostdispatch, ikke CUDA-kernel eller treningshastighet; overhead er umålt.
Ingen ekstra forwards, endret toleranse eller backendvalg følger av diagnosen.

Resume-kontrollen bruker første32rader i057s kanoniske TRAIN-ordre, batch16:
to sammenhengende steg mot ett steg, faktisk varig lagring/gjenlasting og
samme andre steg. Fire tekniske updates totalt; samme eksisterende loss,
AdamW, EMA, scheduler, clipping og gradvakter. ONLINE/anker/optimizer/EMA/
scheduler/RNG/orden/cursor skal være ekvivalente. Ingen CONTROL-updates,
vektsortering eller gjenbruk av kvalifiseringsvektene i hovedepoken. Dette
er én serialiseringskontroll, ingen ekstra økonomisk treningsarm eller HPO.
Kildens faktiske innrømmelse og målte terminalkvitteringer må fortsatt finnes;
metodebeskrivelsen starter ingen jobb og åpner ingen port.

Den verifiserte dynamiske M5-prefixfasen bruker bare Entry-supervisjon og
har ingen Exit-lifecycle-adapter. Coordinatoren setter derfor lifecycle-epoch
bare for øvrige faser. Manglende adapter i en slik øvrig fase skal fortsatt
feile lukket; adapterfravær alene gir aldri adgang til å hoppe over kontrollen.

## Omstart, mellomlagring og effektivitet

Operatøren ba 09.10 om hyppige trygge segmentgrenser og mellomlagring. Bruk
samme native campaign, checkpoint-eier og vedvarende inputs/cacher. Omstart
kommer etter varig checkpoint/terminal og dokumentert maskinvid ledighet.
Kontrolleren returnerer REBOOT_REQUIRES_MACHINE_WIDE_IDLE_REVIEW ved denne
grensen. Agenten kontrollerer Windows/WSL-prosesser, writers, prosjektlåser
og GPU før eksisterende prepare-reboot/confirm-reboot og fysisk SSH-omstart.
Neste Windows-oppstart fortsetter bare det allerede bundne finite vinduet.

Kildekontroll: deterministic_fp32 lagrer hver 64 optimizersteg, ved tidsgrense
og ved avgrenset slutt. Checkpointet bevarer ONLINE/TARGET, optimizer, EMA, scheduler, RNG,
epoch-order, neste batch og fremdrift. Eksisterende to-slot-eier bruker
temporær fil, fsync, atomisk rename, hash og atomisk aktiv peker. Diskcacher
gjenbrukes; RAM-/GPU-cache må lastes på nytt. Ved krasj kan arbeid etter siste
fullførte checkpoint gå tapt. Gjeldende resume-evidens og dens avgrensning står i CURRENT_HANDOVER.md.

Operatøren valgte 09.10 eksisterende 12000s (3t20) etter å ha opplevd heng
etter 12 timer. Behold denne driftsgrensen; ingen forkorting er nødvendig.
Tidspause vurderes etter hvert fullførte optimizersteg og skjer først etter
varig checkpoint. Windows-oppgavens grense er 4t slik at native 3t20,
ytre guard 3t50 og terminalbokføring får plass. Smoke skal måle step-/checkpoint-tid,
kald gjenlasting og samme neste batch/tilstand etter resume, og kontrollere
at siste batch, lagring og terminal får plass innen eksisterende ytre vakt.
Rapporter beregningstid og lagre-/laste-/oppstartstid separat.
Ingen kalenderjobb avbryter aktivt arbeid. Omstart beviser ikke løst BSOD-årsak.

## Gjeldende M5/MTF/MBP-læring

Prosjektmålet i GX1_RULES.md er M5 Entry med lukket M15/H1/H4/D1-kontekst,
alle genuine indikatorer og de eksisterende26månedene med MBP-1. Åtte
spesialister og niende D1/makro-kontekst beholdes. Alle ruter, masker,
formler, tidsrammer og faktisk konsum gjennomgås før ny modellkvalifisering.

Den native epoken som er bestilt17.–18.10 erstattes ikke av en kort CPU-
studie eller en gammel256-stegsmetode. Små mekanikkprøver kvalifiserer
mekanikk; de avgjør ikke om en fullt trent Transformer kan ha verdi.
En epoke må omfatte hver kvalifiserte TRAIN-rad nøyaktig én gang, med faktisk
partial siste batch, varige checkpoints og det eksisterende finite vinduet.
Ingen automatisk ekstra epoke, HPO eller seleksjon på evalueringsutfall.

Den fulle dynamiske M5-epoken bruker eksisterende `entry_m5_path_single_epoch_run`,
ikke en kort chronological_learning_run eller native_learning_calibration.
Bind fysisk population witness, strict audit av faktisk initialmåling og samme
profil/kildeclosure. TRAIN-taket er7391batcher/118249rader med batch16 og siste9,
drop_last=false, epochs=1 og endelig ONLINE-modell. Et endelig antall forhåndsbundne
12000s-vinduer kan gjenoppta samme cursor/epoke; ingen automatisk ekstraepoke.
Private mekanikkvekter fra uavbrutt2 mot1+reload+1 skal aldri brukes som start.
Etter durable TRAIN7391 kreves fast sluttmåling og læringsreview; ordinary
complete=false ved TRAIN-grensen gir ikke adgang til ny epoke. Bevar skillet
mellom fysisk radkonsum, sluttmåling, læring, generalisering og økonomisk verdi.
Eksisterende sluttmåling deler invokasjonens tid og har frist11940s, mens vanlig
train-wallpause er12000s. En delvis sluttmåling gjenopptas ikke automatisk av
current campaign. Dette er en kjent betinget begrensning; faktiske terminaler og
bevarte checkpoints styrer håndtering, uten uautorisert relaunch eller grenseendring.

Operatøren valgte18.10 eksplisitt M5-prisforløp og liten MAE før MFE som
hovedmål, med lengre horisonter som støtte. Entry-target, tap, handling og
evaluering må bindes til dette før launch. Et h20-terminalmål måler20observerte
sesjoners nettoavkastning og er ikke lenger hovedmålet. En targetendring krever én navngitt
kontrakteier med kausale executable BID/ASK-utfall og deklarerte kostnader,
ikke en gjettet horisont/vekt eller hindsight-valgt optimal exit. MFE/MAE,
terminalavkastning, timing og handelsfrekvens rapporteres separat.

Den dynamiske etterfølgeren bruker eksplisitt `m5_dynamic_observed`-emisjon
og `entry_only_dynamic_m5_path`. Ett minutt til mange timer er primært;
1..480min er første deklarerte beregningsdomene, hentet fra eksisterende
96×M5-skala, ingen målt optimal tid eller handelsgrense. Alle minuttqueryer
bruker samme encoder; en liten delt dekoder lærer retningsmarkout, signert
MFE og konservativ pre-MFE-MAE separat. Dager er maskert læringsstøtte.

158 velger ett kildeavgrenset conditioningforsøk for denne delte dekoderen:
`q=(h−240.5)/sqrt((480²−1)/12)`, analytisk fra det kjente querygridet.
Fersk initial queryvekt multipliseres med `σ/480`; bias økes med original
queryvekt ganger `240.5/480`. Alle andre initialbytes og RNG-trekk beholdes.
Dette matcher tidligere startfunksjon i eksakt aritmetikk.158s sterkere krav
om identiske gamle F32-horizonties ble avvist i163 og forblir avvist.164
målte alle512rader: komponentmaks5,96e-7bps, forecast identisk, alle actionvalg
identiske, åtte ulike SHORT-horizonsett på FLAT-rader. Ingen valgt action er
berørt. Det er ingen målt data-/forwardfeil som krever mer modellkode.
165 binder derfor et nytt eksplisitt forsøk med162 som selvstendig aktuell
initialbaseline.163s separat beståtte state/RNG-/canonicalfull480-bevis
gjenbrukes uten å kalle den kombinerte163-porten bestått. Sammenlign faktisk
læringsendring fra egeninitial og151s identiske data/budsjett; ikke påstå isolert
optimizergeometri eller eksakt identisk F32-startfunksjon. Parametertall,
funksjonsklasse, mål, masker, TRAIN-RMS, tap og score er uendret.166 må først
bestå faktisk paritet og privat optimizer/resume for den aktuelle funksjonen.
Uvektet gridortogonalitet er ikke ortogonalitet under reelle masker/RMS.
Bedre retning og treningsårsaken er fortsatt ubevist. Policy må binde hver
engangsadmission; ingen designtekst eller konsumert151-adgang gir launch.

Fysisk datasett binder original M1 BID/ASK-kilde én gang og har target-only
fill-/clock-/censorpointers. Ingen tett entry×480 framtidsbane lagres. Hver
komponent og horisont får egen maske. Eksakte endpointquotes kan gi
terminalmarkout selv om mellomliggende MAE/MFE sensureres av et ukjent hull.
Closed-bar-only-observasjoner og terminal-open-inkluderende baner har ulike
endepunktkontrakter; de er aldri stille substitutter. Lavere og konservativ
øvre pre-MFE-MAE beholdes fordi M1OHLC ikke viser intraminuttrekkefølgen.

Ingen largest-horizon-/legacy37-/dags-union får redusere primærpopulasjonen.
Tidligere `m5_primary_observed` med fast19M5-bars-fasit og legacyemisjon
beholder sine egne historiske kontrakter; de er ingen kjøreautoritet for ny
fase. Fire aktive M5-forecasts har egne observerte masker på1/5/12/24
M5-barer; bare uobserverte celler lagrer0 bak false-masker. Seks dagsstøttemål
har egne masker og uobserverte fysiske NaN-triader som blir0 først i modellbatch.
Endret populasjon krever ny faktisk TRAINklokke, fersk TRAINregistrytilpasning
og gjeldende immutable kontraktbindinger før inputadmission.

Prisbanens MFE minus pre-MFE-MAE alene kan gi positiv forventning på begge
sider uten forutsigbar retning. Den er ingen tilstrekkelig trade/FLAT-fasit.
Modellens nye beslutningsverdi må la både retning og kvalitet påvirke valg,
og må kvalifiseres på valgte/avståtte entries, dekning og stabilitet. En
komponentdifferanse av predikert netto endepunktsmarkout og predikert
pre-MFE-MAE upper bruker eksplisitt kvalitets-bps. Koeffisient1 er et valgt
lik-enhets kvalitetsmål, ingen empirisk optimalitet eller cash. Ulike
observasjonsmasker identifiserer ikke ubetinget samme forventningspopulasjon.
Den tidligere ratioen kunne ikke velge FLAT på grunn av høy MAE alene når
noen predikert retur var positiv; den egenskapen er algebraisk bevist.
Ingen kandidat gis native autoritet ved bare å flytte formelen inn i forward.
Fremtidens beste horisont er aldri fasit for en udokumentert scalar.


Første reelle smoke skal bevise samme fysiske batch gjennom profilens eksplisitte aktive familier,
GC-value/mask-par, alle MTF, normalisering og modell, samt fersk initialbaseline
og train/serve-paritet. Entry-only-fasen må bevise Exit-grad=None og uendrede
Exit-vekter. Bruk allerede beståtte uendrede kontroller; en ny funksjon krever
ferske funksjonsbevis. Nøyaktig nåstatus og eventuelt uavklart målvalg finnes
bare i CURRENT_HANDOVER.md/NEXT_RUN_POLICY.json.

## Valgt terminalgruppering etter169

169 viser på fast TRAIN256 at terminalens pooled TRAIN-RMS-feil faller fra
0,726107 til0,566106 samtidig som1–15min-feilen stiger fra0,728875 til1,602966.
Dette dokumenterer kompensasjon mellom horisonter i samlet tapsverdi; det
beviser ingen faktisk parametergradientdominans eller treningshistorisk årsak.

170/DESIGN velger derfor ett avgrenset forsøk: bare terminalens optimizerobjective
blir aritmetisk snitt av de observerte gruppemidlene for1–15 og16–480min.
Hvert middel bruker ekte terminalmasker og fryste111RMS. Analytisk FLAT har
null residual og inngår i gruppens sanne denominator. To observerte grupper
vektes likt; én observert gruppe gir sitt middel; ingen utelater terminaltasken
og dens+s. Gruppegrense og lik vekting er faste designvalg før ny kjøring,
ikke målte optimale parametere. Alle480horisonter og hele minutt-til-timer-
prisforløpet beholdes. Ingen gruppe er en Exit- eller holdetidsregel.

Eksisterende rawbps- og pooled TRAIN-RMS-metrikker skal beholde sin definisjon.
Gruppert optimizerobjective rapporteres separat, med sanne gruppe-N og antall
batcher med null, én eller to observerte grupper. Batchradvektet objective må
ikke kalles pooled SSE/N. Terminalens eksisterende lærte presisjon og ett+s
beholdes; MFE/MAE-endepunktpooling og forecast4M5+6dag er uendret.111artefaktens
baseenheter/kontrakt og inputnormalisering gjenbrukes uten refit.

Ny kilde, fersk publisering, aktuell initial-/funksjonsparitet og privat
Entry-only optimizer/resume må kvalifiseres før eventuell trening. Ett matchet
budsjettforsøk må sammenlignes mot egeninitial og167 på identiske deklarerte
rader/masker. Forbedret optimizerobjective alene kvalifiserer ingen retning;
1/5/15min-retning, amplitudekalibrering, MAE/MFE og LONG/SHORT/FLAT-kvalitet
sammen med dekning er fortsatt nødvendige mål. Faktisk status eies av policy.

## Sammenligning av læring og loss-enheter

Før/etter-readout bruker samme frosne kohorter, targets, masker og counts.
Rapporter rå MAE/MSE separat for hver komponent, side og query, sammen med
valgte/avståtte kandidater og dekning. Samlet forbedring over alle480horisonter
beviser ikke forbedring ved ett minutt. Prediksjons-MAE er absolutt prognosefeil;
den må ikke forveksles med targetets adverse excursion før første MFE.

Rå feilrapportering bruker maskert rawbps-MSE. Optimeringens nye loss-only
enhet er hver koordinats fryste TRAIN-RMS: sqrt(sum(target_float32² i float64)
/observed_count), uten sentrering. Alle fysiske TRAIN-rader inngår én gang;
inklusive/lukkede endepunkter og hver side/query har egne4810skalaer sammen
med forecast-koordinatene. Kvadrer residual/RMS før dagens maskerte pooling.

Inclusive/closed MFE deler fortsatt én task og denominator, tilsvarende for
preMAE. Terminalens FLAT0 bypasser divisjon og inngår fortsatt som kjent null
i denominator; skill dette fra LONG/SHORT alene. Fire M5-forecasts og seks
dagskoordinater deler forecast-tasken. De fire lærte ONLINE-logvariansene
bruker exp(−s)·dimensjonsløst_tasktap+s. Rawbps-diagnostikk og unitloss skal ha
separate felt; ingen rå bps²-metrikk skal stille endre enhet. Cellevektet pooled
diagnostikk er ikke nødvendigvis lik evaluatorens radvektede batchloss.

En genuin lærbar koordinat med count0, RMS0 eller ikke-finit skala stopper før
optimizer. Ingen epsilon, klipping eller unitfallback. Fit-lineage binder
stabile data/klokker/populasjon/targets/økonomi/M1-indeks, aldri en framtidig
fresh-PLAN. Samme artifact-/kontrakt-/lineageidentitet må følge recipe,
initialmåling, target-only batch, session, sluttmåling og resume. Modellens
inputgeometri og rawbps-heads endres ikke. Kildekvalifisering og faktisk
TRAIN-fit er ulike bevis; gjeldende adgang står bare i NEXT_RUN_POLICY.

Forecast-gruppebidrag beregnes fra gruppens SSE delt på hele forecast-count,
multiplisert med samme lærte presisjon. Gruppens egen MSE er en annen størrelse.
Det felles+s-leddet kan ikke entydig fordeles mellom horisontgruppene.
Store residualandeler beviser ikke parametergradientdominans eller årsak til
en konkret prognosefeil. En fallende lært presisjon kan redusere vektet tap
samtidig som rå prognosefeil øker; rapporter råfeil, unitloss og faktisk presisjon.

Et nytt loss-enhetsdesign krever en eksplisitt kontrakt før fit. Eventuelle
skalaer skal tilpasses bare eksakt wholeTRAIN-targetpopulasjon med egne
koordinat-/horisontmasker, counts og lineage. VAL-targetstd er diagnostikk,
aldri fitgrunnlag. Ingen skala velges etter CONTROL-prestasjon. Rawbps-targets,
prediksjoner og beslutningsenheter beholdes ved loss-only skalering; en ny
fit skal ikke trigge ny feature-/inputnormalisering. Håndtering av nullskala
og grouping må være deklarert; ingen gjettet epsilon eller relativ taskvekt.
Ny kode/fit er ikke kvalifisert før faktiske bindinger og nødvendige kontroller
foreligger. Ingen ny treningsadgang følger av et diagnose- eller designnotat.

## Bevarte datakrav og økonomi

Alle genuine featurefamilier, ordnede felt, M1/M5/MTF-klokker, targets og
normaliseringseiere består. Geometri, reference-policy og cutoff hentes fra
de faktiske bundne eierne, ikke gjettede defaults eller gamle dokumenttall.
Normalisering tilpasses én gang på hele fysisk TRAIN; ingen VAL/TEST-refit.
For canonical `entry_only_dynamic_m5_path` er fit-populasjonen eksplisitt
Entry-only:unionen av faktisk konsumerte96bars M5-vinduer, alle fysiske TRAIN-
contextbeslutninger før targetmasker og fem kausale MTF-laner. Ingen Exit-
populasjon eller lærer. Source-backed normalisering krever en ekte bundet
seq/snap-kilderekonstruksjon og eksakt wholeTRAIN-registryklokke. Den gamle
joint-populasjonen beholder Exit-kravet; modellfase og fit-populasjon må samsvare.
Den eksisterende produsenten
`gx1.scripts.materialize_unified_exit_pilot_base_normalization_v1` har en egen
`--entry-training-phase entry_only_dynamic_m5_path`-gren. Den krever
`--train-parquet`, `--train-manifest`, `--train-sequence-source-audit` med
`--train-sequence-source-audit-sha256`, og forutgående `--full-input-liveness`
med `--full-input-liveness-sha256`. `--m5-prebuilt` må være den faktisk bundne
M5-kilden i MTF-cachemanifestet; `--mtf-cache-dir` må stemme med splitmanifestet.
Bare den planbundne hele TRAIN-populasjonen er lovlig. Output publiseres én gang
med `--output` og `--publish` under eksisterende capped audit4G/512M og prosjektlås.
Pilot-/Exit-/subsetargumenter avvises. Fit og etterfølgende streng validering
har én felles planbundet tidsfrist; den fornyes ikke per trinn. Et inputfit-PASS
gir ingen nativeadmission. Canonical MTF-vinduslengder hentes fra
produksjonseieren. Source-backed Dataset bruker tre diskarrays for snap/ctx,
ingen dense96bars speilsekvens og blokkvis eksakt paritet med M5-kilden.
Transformert TRAIN-støtte skal bruke samme observasjonsmasker både ved fit
og etter deling av temporal-alias-statistikk. Manglende lagringsnuller skal
hardnulles etter transformasjonen; de er ingen ekstra markedsobservasjon.


Eksisterende full input-liveness skal bestå før markedsfit. Inputfit krever ikke
labels/design; den fysiske målkvitteringen må senere binde det faktiske fulle
native-designet med genuint epochwitness/budsjett før nativeadmission. En
midlertidig data-design gir ingen nativeadgang og skal ikke kjøres for dette.

Det faktiske dynamiske native-designet binder inputs.full_input_liveness og
inputs.sequence_source_audits for både TRAIN/VAL. Samme targetreceipt/designeier
beholdes. Dynamic prefix bruker den direkte Entry-only-normaliseringsartefakten
og sin base_contract_sha256; composite-/summary-/Exit-first-state-bevis hører til
legacygrenen. Entry-cohort bruker frosne fysiske parent-ID-er og klokker, ikke
Exit-statekoordinater. Begge grener må være eksakt fasebundet.
Dynamisk single-epoch bruker fast siste ONLINE etter hele den bundne TRAIN-
epoken. Egen checkpointpolicy avviser VAL-/økonomisk utvalg og metric-score;
ingen top-K eller tidligstopp bestemmer denne modellen. Varige state-slots,
lagringsfrekvens, optimizer/EMA/RNG og resume-eier beholdes. Initial/final-
kurvemåling har samme frosne parentrader og separate target-/maskehash, én
encoderforward perbatch, og ingen Exit-factory eller Exit-forward.



Original target-M1 og nyere komplett input-M1 er ulike kilde-/artefaktroller.
Gjenbrukt uendret-kilde-/algebrabevis er ikke en ny raw quote-måling.
Ukjente gap forblir ukjente/right-censored; ingen carry, imputering eller
nye forskningsperioder. Ingen fast tapsgrense eller maksimal holdetid.

Senere økonomi må inkludere alle valgte handler, åpne posisjoner, kostnader
og én-posisjonskapasitet mot forhåndsvalgt samme-risiko alltid-LONG.
Lokale prospective kostreceipts er ikke historisk kostfasit.

Regler: GX1_RULES.md. TEST, broker, live/paper, handel, spending og promotion
er stengt. GC og andre forskningsarmer åpnes ikke av denne metoden.


Den dynamiske dekoderen har to eksplisitte endpointtyper fra quote-eieren:
`closed_m1_prefix` og `terminal_open_inclusive`. Begge lærer signert MFE og
konservativ pre-MFE-MAE med samme encoder/heads, egne mål og egne masker.
Path-tapene bruker observerte celler fra begge typer i sin egen denominator.
Ingen closed-path-fasit erstatter inclusive-path-fasit. Den kjente endpointkoden
er queryinput; faktisk framtidig tilgjengelighet er aldri input. Dermed forblir
et observert siste1minuttsforløp læringsaktivt selv når neste open mangler.
Kvalitetsdifferansen bruker kun modellens eksplisitte inclusiveprognoser.
Maksimum velges over predikerte horisonter, aldri fremtidens beste fasit.

## Kompakt førsteprofil og effektiv validering

Første navngitte profil er `compact_mbp_smc_ema_atr_clock_macro_entry_v1`:
MBP + SMC/struktur + EMA/ATR + nødvendig klokke-/makrokontekst. Alle 2410
GC-verdi-/maskekanaler og 61 makrofelt beholdes. Hele biblioteket og standard-
fullmodellen beholdes. Profilreferansen `{name,contract_sha256}` følger
metadata, recipe, modell og state; ingen implicit profilerstatning.

Kompaktprofilen har 2622 signal-/2525 context-/139 MTF-felt, 7 lokale og 5
MTF-familier. Bare aktive encodere og projeksjoner konstrueres og kjøres;
fullprofilen beholder 8 lokale/40 familie×TF-ruter/253 MTF-felt. Full fysisk
055-inputvalidering og normalisering kommer før intern gather. Rapportering
bruker samme aktive profilbredder. MBP-felt må aldri droppes fra et familienavn;
74 genuine GC-kanaler ligger fortsatt i den aktive candle-ruten.
Kilde-/syntetiske rutetester beviser beregningsgeometri. Faktisk modellkonsum,
latency, minne og læringsfart må måles på den bundne ekte datakjeden.

Individuell påvirkning for de dynamiske hodene eies av
`gx1/contracts/entry_dynamic_compact_input_influence_v1.py`. Hele siste
sekvensrad og snapshot må endres sammen; contextaliaset følger samme verdi.
Signer summeres før absoluttverdi, slik at kansellerende delderivater ikke
blir falsk påvirkning. Historikk og egne observasjonsmasker rapporteres separat.
Manglende observasjon kan aldri erstattes av et kunstig observert felt.

Kildekvalifisering bruker analytiske CPU-fasiter. Faktisk modellpåvirkning
krever senere en egen bundet TRAIN-vitne-/caseplan, ONLINE-state, frosne
normaliseringsdata og maskinvareadgang. Tre kandidatmarginer og fem separate
komponenter undersøkes med 13 input-VJP; nullrespons er ikke alene død kode.
Fysiske ruter er ikke uavhengige markedstilstander. Gyldige endringscaser
pakkes lazily i B16, padding gir ikke bevis, og kildetaket er 218 forwards
først etter en eksakt plan. Følsomhet beviser ingen læring eller lønnsomhet.

Inputpakken gjenbrukes uten nye TRAIN-/cache-/rådatadekodinger. CPU-planen
registrerer alle 3446 eieretiketter og velger bare ekte vitner i fast rekkefølge
etter beslutningstid og parentrad. Den bruker egne kildeobservasjonsmasker;
padding, utfall, modellprediksjoner og gradienter inngår ikke i vitnevalget.
F32-visningen av frosne sentre/skalaer gjenspeiler modellbufferne og endrer
ikke originalnormaliseringen. Manglende, kildekonstant og ugyldig endringscase
rapporteres separat; ingen automatisk reparasjon eller prediksjonsstyrte skips.

Den eksisterende allowlistede tekniske validatoren får en egen inputmodus med
`--dynamic-compact-input-influence-plan` og
`--dynamic-compact-input-influence-plan-sha256`, samt `--device cuda` og absolutt
`--out-dir`. Modusen krever egen eksakt plan/policy og gjeldende capped CUDA-
producer-/maskinvarevakter. Den går før legacy VAL-/Exit-parseren og bruker
ikke legacyvalideringen, Dataset, targets, provider eller optimizer. Checkpoint
leses gjennom eksisterende read-only session/policy med ferske filkontroller;
ONLINE `model_state`, normalisering og innmatingspakke bindes hver for seg.
Dette er en ny auditinngang, ingen trenings- eller serving-adgang.

Gjentatt fysisk hashing av samme store fil innen én valideringsoperasjon
unngås gjennom kontrakteierens eksplisitte `file_verification_scope()`.
Dette gjelder eksisterende CLI/materializer og handover-/native-window-/
full_train-preflight, samt avgrenset dynamic-prefix-, initial-, technical-
og learning/epoch/continuation-metadata. Den sene prefix-sessionbindingen
har sitt eget korte scope før optimizerkonstruksjon. Den rene dynamiske
cohort-eieren har også ett endelig scope, lukket ved retur før modellarbeid;
hele øvrige kohort-AST og alle SHA/stat-/identitetsvakter beholdes.
Coordinatorens sammenhengende konstruksjon og kontroll av checkpointpolicy
har ett kort scope: begge semantiske kontroller kjøres, men samme stabile
filidentitet hashes én gang av den felles eieren innen operasjonen. Scopet
lukkes før normaliseringsbinding, separate artifact-hasher og Session/state.
Dette beviser ingen per-batch-gevinst eller eliminering av øvrige råhasher.
Liveness-fildigest delegerer til samme verifiserte eier. Metadata-scopene
lukkes før Dataset-/modellkonstruksjon og før initialstate restore; de går
aldri gjennom modell-, batch- eller checkpointarbeid.
Første faktiske digest bindes til canonicalpath, dev,
inode, mode, size, mtime_ns og ctime_ns, kontrollert før/etter lesing. Hvert
kall beholder filtype-, symlink-, identitets-, forventet-SHA- og semantiske
kontroller. Scope lukkes før budsjettpublisering og modell-/statearbeid;
ny operasjon eller endret fil krever ny fysisk hash. Ingen varig cache.

Checkpointpolicyens runtime-bevis er separat fra hash-memoet: én fersk strict
policy-/receipt-/pointervalidering per Session fanger alle fysisk verifiserte
immutable data- og kostfiler og revaliderer samlet identitet før forsegling.
Det binder hele sessionkontrakten, prefix, monitor og eksakt policy-JSON.
Gjenbruk krever alle identiteter uendret og gir en ny kopi av metadata uten ny
wholeTRAINstream/pointeraudit. Endring feiler lukket. Beviset serialiseres ikke,
overlever ikke ny Session/resume/read-only-admission og brukes aldri av
filhasheren. Checkpointfilenes egne SHA-/load-/save-vakter består.

Bruk den kanoniske hasheieren for den aktuelle rollen. Campaign-eierens
kanoniske JSON inkluderer avsluttende newline; fil-SHA og andre kontrakters
semantiske SHA er ulike roller og er ikke utskiftbare. Et kontrollert stopp
bevarer alle originalkvitteringer og konsumerer den claimede engangsplanen.
En feil i etterkontroll må rette etterkontrollen, aldri omskrive originalbevis.

Endret modellkildeclosure krever ny faktisk kildebundet CPU-fresh-publisering
før initialmåling, også når modellmatematikken er uendret. Gjenbruk uendret
normalisering/data, aldri gamle vekter. Endring utenfor closuren krever ingen
slik republisering når alle bundne bytes/stat og kontraktroller er verifisert.
Bind alltid en ny eksakt campaign og gjeldende maskinvare-/bootporter.
Dynamic-coordinatorens kontrollcutoff velges fra samme SHA-bundne DESIGN-
kalender som kohorteieren: `(train, train)` bruker `train_control_cutoff`,
`(control, val)` bruker `development_control_entry_end_exclusive`. Andre
rolle-/splitpar avvises. TRAIN-prefixets cutoff beholdes. Fysiske deklarerte
vinduer kan slutte tidligere enn kalendergrensen; de erstatter derfor ikke
kohortens targetcutoff. Per-horisont sensurering og øvrige bindinger beholdes.
Klargjøringstid, preflight-tid, encoderforward-tid og treningstid rapporteres
hver for seg. Aktuell status og kvitteringer står bare i NEXT_RUN_POLICY og
CURRENT_HANDOVER; historikken finnes i Git.

Ved målt ekstraskriving i en kildekaller som bare beholder M5-signal, vurderes
signal-only retention i eksisterende loader før større cachearkitektur. Hele
bounded kilde-/verdi-/domenevalideringen og uendret standardrute skal beholdes.
Per-prosess memmapbygging må skilles fra per-batch arbeid; logiske lesebytes
beviser ikke host-disktrafikk eller tidsfordeling. Bevar kvalifisert kilde gjennom
aktuell baseline/mekanikkbølge, og la målt treningsgjennomstrømning styre neste
minste I/O-rettelse. En uimplementert kandidat åpner ingen ny kjøring.

## Entry-tidsramme og etterfølgende prisfasit

Entry-beslutninger tas på M5. M1-data gir finere observasjon av prisforløpet
etter en slik beslutning; prognoser fra 1 til 480 minutter er framtidige
målehorisonter, ikke M1-entry, Exit-regler eller pålagt holdetid. M1-Exit
vurderes først i neste bølge etter Entry-edge. Rapportér derfor
`entry_timeframe=M5` atskilt fra `query_horizon_minutes` og `exit_evaluation=false`.
Den eksisterende diagnostiske kandidaten er
`q[h,side] = pred_terminal_net_markout_bps - pred_pre_mfe_mae_upper_bps`,
med maksimum over alle1–480min for LONG/SHORT og analytisk0 for FLAT.
MFE trenes aktivt, men er ikke direkte operand i denne kandidatscoren.
Komponentregresjonen har ingen direkte action-/rankingloss. Bedre komponentfeil
beviser derfor ikke bedre kandidatvalg. Et maksimum ved1minutt endrer ikke
M5-kadensen og begrunner ikke alene en ny horisontgrense eller handelsregel.
Vurder terminal og pre-MFE-MAE hver for seg, deretter forskjellen på felles
observerte celler. De separate maskene må ikke gjøres til framtidsinputs.
For feildekomponering brukes samme frosne FINAL-radgrupper og prognosevalgte
horisonter for initial/slutt: `eD=e_terminal-e_MAE` og
`SSE(eD)=SSE(e_terminal)+SSE(e_MAE)-2*sum(e_terminal*e_MAE)` på fellesmasken.
Native F32-subtraksjonsavrunding rapporteres separat fra F64-komponentmomentene;
ingen gjettet epsilon avgjør matematisk PASS. Eksisterende enkeltkomponent-MSE
med ulike masker kan ikke erstatte disse felles momentene.

Forecast-headen har fire skalarer for1/5/12/24 etterfølgende M5-barer, deretter
seks dagstøttekoordinater: LONG/SHORT ved1/5/20 observerte handelsdager.
Fire basehorisonter betyr fire koordinater, uten ekstra sidefaktor. Bar-offset
er ikke alltid veggklokketid over gap; dagstøtten er ingen Exit-regel.

Fullkurve-diagnostikk lagrer hver M5-entrys fem allerede beregnede
1–480minuttkurver med egne observasjonsmasker og `null` for uobserverte mål.
Base-/dagsprognoser har separat layout. Validatoren gjenkobler alle observerte
celler til eksakte maskhasher, tellinger og batch16/F64-feilaggregater.
Original rå target-storage-SHA beholdes separat; den rekonstrueres ikke fra
nullable rapportverdier. Kurvene skrives én gang per TRAIN-/CONTROL-rapport;
checkpoints beholder bare filreferanser med SHA. Ingen ekstra modellkall
eller Exit-beregninger følger av dette. Endret observer-/valideringssemantikk
krever riktig kildeclosure og kvalifisert faktisk fullkurvebaseline før trening.
Gjeldende baseline-, state- og terminalbevis eies av CURRENT_HANDOVER/policy.

Etter den avgrensede epoken sammenlignes lagrede initial-/finalrapporter på
identiske TRAIN-/CONTROL-kohorter. Kontroller rå target-storage-identitet,
nullable mål og separate masker før råbps-/TRAIN-RMS-feil og alle480horisonter
sammenlignes. LONG/SHORT/FLAT og valgte/avståtte kandidatutfall rapporteres med
egen observerbar dekning. Framtidsmaksima er kun merket hindsightdiagnostikk;
ingen terskler eller nye policyer velges fra sluttmålingen. Dette er gjenbrukt
utvikling, ikke ny generalisering eller realisert P&L.

Gjenbruk eksisterende canonical observasjonsvalidator under CPUaudit. Den kan
åpne de fire eksplisitt bundne parentpointer-kolonneprojeksjonene (initial/final
for TRAIN/CONTROL); ingen feature-/target-/sekvenskolonner, råMBP eller PT/modell
trengs for denne sammenligningen. Ingen nye forwards, refits eller Exit-arbeid.


## Historisk retningsundersøkelse med avløst datagrunnlag

Operatørpresisering 27.10: Endepunktsretning ved flere tidspunkter er fortsatt
et gyldig delmål: tidligere punkter kan fange en oppgang selv når sluttprisen
senere er tilbake ved entry. Opp/ned-prognosene beholdes som baseline.
Kildegjennomgangen i `docs/DIRECTION_TARGET_PATH_REVIEW_20261027.json` viser
at dagens BCE utelater nullutfall og bevegelsesstørrelse, og ikke trener FLAT
eller prisbanekvalitet. Dette er en begrensning mot hele strategimålet,
ikke en påvist årsak til svak endepunktsrangering.

Undersøk treningsdybde på uendret mål separat fra et eventuelt tillegg for
størrelse/usikkerhet/prisbanekvalitet. En ny målmodell er ingen forutsetning
for en avgrenset 1-mot-3-epokers sammenligning. 10/30 epoker er ikke målt og
skal ikke åpnes automatisk. For et måltillegg skal treningsmengden holdes
fast mot baseline; ikke bland mål-, horisont-, input- og optimizerendringer.
Eksisterende pre-MFE-MAE betyr første maksimum i vinduet. En senere motsatt
handel krever egen kausal beslutning; MFE er ikke realisert gevinst. Ingen
ny payloadlesing, modellkjøring, fit, Exit eller handel åpnes av denne analysen.

Ren prisretning prioriteres etter operatørpresisering24.10; trades, MFE/MAE og
Exit er utsatt. En separat forskningskomponent kan bruke uendret native
forward sitt `entry_q_joint_hidden` til et trelogitthode for245s1/5/15min.
Dette er første faste sammenligningsdomene, ikke hele minutt-til-timer-målet.

Operatørpresisering 27.10: undersøkelsen skal direkte forklare manglende
retningsedge og hva som driver modellens prediksjoner. 10 minutter er lagt
til de faste sammenligningspunktene 1/5/10/15/30/60. En foreslått minuttkurve
1–60 bruker samme entry D: R_h=10000*(mid(D+h)-mid(D))/mid(D).
Prognoseoppløsning er ikke beslutningsrytme; Entry forblir kausal M5.

Dagens native-baseline og målarkiv er fortsatt bundet til 1/5/15.
M1-queryeieren støtter 1–480, men dette gir ikke retningshodet nye utganger.
10 minutter kan i prinsippet avledes fra eksakte 5+5-prisforskjeller med
felles prisrad og avrundingskontroll. Hele 1–60 kan ikke rekonstrueres fra
lagrede 1/5/15-endepunkter på M5-nettet; ingen interpolasjon av fasit.
En eventuell utvidelse må ha eksakte D+h-mål, egne masker og bevart
1/5/15-paritet gjennom mål, hode, loss, lagring og evaluering.

Seksti horisonter er overlappende mål, ikke seksti uavhengige hendelser.
Dagens like cellevekting ville gi 45/60 av komplettmaskevekten til >15min.
Velg derfor tapsvekting før trening, rapporter alle seks ankerpunkter og
én forhåndsbestemt kurveskår. Marginale UP-sannsynligheter er ikke en felles
prisbanefordeling og skal ikke tvinges monotont over horisont.

Den uavhengige gjennomgangen står i DIRECTION_TARGET_PATH_REVIEW_20261027.json.
Neste avgrensning er om slutt-hidden støtter bedre senere rangering med
et kontrollert lineært readout. En fersk terminal-only-protokoll kan bruke
komplett terminal-prefix og bevart terminal_later_full; original F-plan
bevares. Horisont, bps-tillegg og eksponering testes hver for seg.
Denne presiseringen åpner ingen datalesing, modellkjøring, fit eller handel.

Full native M5-/TF-/GC-/familie-/makrokontekst beholdes. Ingen gammel fase,
path-head, targetkvittering eller bundle får ny målbetydning ved ommerking.

Retningsloss er stabil uvektet BCE over observerte, ikke-null og strengt modne
celler. Alle inputbeslutninger er før fitcutoff; terminaltid er eksaktD+h.
Rapporter lossens numerator og faktisk celletall, ikke gjennomsnitt av batch-
gjennomsnitt. Tom maske har `loss=None`: cursor kan konsumere batchen uten
optimizer-, EMA- eller schedulersteg. Null/missing/umodne foreldre beholdes
som separate nevnere. Mål/masker/klokker mates aldri til modellens forward.

Før genuine fit kreves prefix-gyldige native sju baseflater og femGC-flater,
inklusive unike konsumerte96M5-/TF-/GC-radunioner og gyldig featurekonstant-
lineage.210snapshotstatistikk og055/223helTRAIN er ingen erstatning. Fersk
samlet backbone+head-initial, faktisk gradientkonsum og identisk gjenopptakelse
av hele modell-/optimizer-/EMA-/scheduler-/RNG-/ordretilstanden må kvalifiseres.
Ubrukte path-/forecast-/taskvektparametre får ingen påstand om trening; deres
manglende gradient og uendrede vekter må kontrolleres. En forward-spytest er
bare komponentmekanikk, ikke genuine encoder-/feature-/TF-evidens.

Sammenligningsprotokoll låses før fit. Egen prefixprior pluss frosneR1/252/259
utgjør fire referanser:48pooled dag/uke-proper-scoreintervaller og åtte
foldkontraster perhorisont når alle inngår som primære. Prefixprognoser fra
kontroller er ikke tilgjengelige og skal ikke rekonstrueres. Ingen horisont,
kontroll, checkpoint eller klassevekt velges etter resultatet. Research-output
har ingen native serving-/ordreautoritet. Alle faktiske porter eies av policy.

Fysisk støttekontroll264 viser at første cut2024-10-01 har51uobserverte
GC D1-felt i tre flater, mens de fire senere cutoffs består. Ren native
retning kan derfor forberedes fra første støttede cut2025-01-01, originalfolds
1–4, med alle felt/masker/validatorer bevart. Dette er inputvalg før modellfit,
ikke resultatvalg; fold0 beholdes som blokkert. Normalisering må fortsatt
fittes og kvalifiseres separat percut. Alle senere prognoser og frosne
referanser må sammenlignes på samme firefold-cohort70,647foreldre, aldri mot
gamle femfold-aggregater. Modellbudsjett og full evalueringsprotokoll låses
separat før genuine fit. Fire støtte-PASS er ingen stats- eller modellfit-PASS.

266 korrigerer en kildebevist GC-domenemangel: 76 verdifelt fra samme boolske
produsentfamilie var kontinuerlig behandlet i base, og bare14retouchfelt var
binære i GC-historikken. En ekte D1-hendelse med117observasjoner/énpositiv
stoppet derfor korrekt i kontinuerlig skalaestimering. Nå deklareres de76
feltene binære via eksakte049sourcekolonner på alle aktuelle flater. Råverdier,
masker, feltrekkefølge, bredder og skalavakt endres ikke. Dette er ingen målt
forbedring i retning og ingen forklaring på tidligere resultater alene.

Endret domene gir nye normaliserings-, layout- og profilidentiteter. Den
strenge223-wrapperlasteren skal avvise gamle metadata som aktuell kontrakt.
Den separate raw-lasteren binder de gamle metadatafilenes SHA/segl og krever
at bare kildebeviste binærdeklarasjoner er lagt til. Alle15råarray verifiseres
med eksisterende primitive og gjeldende verdi-/maskedomener, uten å anvende
gamle stats eller kopiere data. Nye prefixkvalifikasjoner må forsegles under
aktuell semantikk, med identiske råverdi-/rad-/klokkehashes mot opprinnelige
inputs. Gamle055/223stats eller264rapporter får ingen ny betydning ved ommerking.
Fersk samlet ONLINE-initial/gradient/resume kreves fortsatt før modellfit.

267 har nå kvalifisert den aktuelle semantikken på genuine inputs: fem ferske
råpariteter bevarer alle264verdier/klokker/masker/support, med kun bundet
proveniens/binary_fields/segl endret. Fold0 har fortsatt153n0-blokkeringer;
fold1–4 har nye native prefixstatistikker,48surfacefits totalt. Alle76boolske
verdifelt er identitetsskalert på signal/ctx/GC; kontinuerligskalavakt beholdes.
Nye stats og gammel055/223identitet blandes ikke. Dette er input-/statbevis;
ingen ny native modell, retningsforbedring eller modellfitadmisjon er gitt.

268 legger til en avgrenset featureview-/konstruktøreier: rå96M5/currentctx og
fem nativeTF+GC-vinduer går via eksisterende rad-/klokkeeiere, derGCbruker eksakt
samme nativeIDer/sluttklokker. Fullåtte eierpartisjoner gis til uendret native,
som selv gjør compact7/chartparked-valget. Ny267normalisering/GCprofil bindes
separat fra gamle metadata og260s retningsmål. Ingen gammelDataset-supervisjon
eller223artifactjoin ommerkes. Modellen normaliserer råinputs internt én gang.
Source/spies beviser ikke ekte constructor/forward/gradient ellerbedre retning.

Inputkonsistens og lokal respons beviser ikke prediktiv merverdi. Lagrede
modellprognoser kan vise bias, kalibrering og feil, men kan ikke alene avsløre
all informasjon modellen kunne ha brukt. Lavere prognosespredning enn
utfallsspredning er forenlig med en forventningsprognose; det beviser verken
underfit, en kapasitetsfeil eller at prognosene bør forsterkes.

En avgrenset diagnostisk referanse kan bruke alle aktive kanoniske snapshotfelt
fra M5 og siste kausalt lukkede M15/H1/H4/D1. Felt, masker og tidsrammer kommer
fra eksisterende profileier og inputeier, med sekvens-siste/snap/kontekstaliaser
tatt med én gang. Native sekvenshistorikk og arkitektur beholdes. Referansens
siste rad erstatter ikke historiske sekvenslag; negativt resultat avviser ikke
temporal eller nonlinear informasjon.

Nominelle SMC-tilstander er kategorier, ikke ordnede størrelser. De seks
aktive lokale/MTF-tilstandene og session kodes med fulle deklarerte domener;
ingen kategori velges fra observerte evalueringsverdier. Meningsfulle signerte
enums og øvrige native flytfelt beholder eksisterende value/mask-semantikk.
De frosne snapshotreferansene beholder sine opprinnelige055-statidentiteter;
de lastes ikke om som aktuelle kontrakter etter266sin GC-domeneendring. Alle aktive genuine felt, inklusive makro, beholdes;
ingen featureutvalg, familiegradering, gjettet manglendeverdi eller ny
inputnormalisering inngår. Eksakt kolonnerekkefølge og dimensjon må kvalifiseres
fra de eksekverbare eierne før fysisk projeksjon.

WholeTRAIN-normalisering og TRAIN-fittede featurekonstanter er gyldige for
hele TRAIN til en senere CONTROL-periode. De gjør ikke evaluering inne i
TRAIN til streng kronologisk OOF. Slike fold krever prefix-gyldige
normaliseringer og featurekonstanter; en encoder trent på hele TRAIN er
heller ingen OOF-representasjon. Gjenbrukt CONTROL er utvikling.

En ny lineær referanse må låse mål, masker, populasjon, regularisering,
intercept, numerisk løsning og budsjett før fit. En fast alpha i sum av
kvadratfeil er ikke samme objektiv som samme alpha i gjennomsnittsfeil.
Bruk eksisterende minnebegrensede Gram-/xty-/matvec-eiere og kvalifiser
likhet med den eksisterende ridge-algebraen. Etter055 skal chunkhelperens
scale være1; sentrering og konstant bruker hver horisonts egne observerte
TRAIN-rader. Ingen ekstra standardisering innføres. Gamle forskningswrappere med
andre targets, HPO, utvalg eller imputering kan ikke relabeles som denne
kontrollen. Manglende numerisk konvergens eller timeout er teknisk feil.

Mål her er samme netto retningskontrast (LONG−SHORT)/2 ved de forhåndsbundne
1/5/15min, med hver horisonts egne terminalmasker og faktiske utfall før
split-cutoff. Framtidig tilgjengelighet blir aldri input eller felles
complete-case-utvalg. Alle fysiske beslutningsrader beholdes i regnskapet.
TRAIN-middel tilpasses bare egne observerte TRAIN-celler; CONTROL-middel
eller etterfølgende targetvarians er ingen kjørbar referanse eller støygulv.

Rapporter hele avtalte CONTROL-perioden for referansen, og skill dette fra
paring mot nativeprognoser som bare finnes på en fast delmengde. Oppgi alle
forhåndsbundne horisonter og kalenderperioder, counts, masker og paired dag-/
ukeusikkerhet. Ingen ny native fullVAL skjules i en referansesammenligning.
Et positivt resultat viser samlet informasjon i denne representasjonen,
inklusive klokker og masker; det tilskriver ikke merverdi til en bestemt
indikatorfamilie eller isolerer en optimizer-/taps-/arkitekturårsak.
Et svakt resultat avviser bare den låste referansen. Ingen av delene
kvalifiserer LONG/SHORT/FLAT, liten MAE før MFE eller handelsøkonomi alene.

Også en enkel CPU-regresjon og dens lærte konstantreferanse er fit og trenger
egen eksakt policyadmission. Kilde-/designforberedelse åpner ingen datajobb,
fit, nativeforward, ekstra epoke, Exit, TEST eller handlingsautoritet.

De avgrensede193adapterne er `entry_direction_snapshot_reference_v1` og
`entry_direction_snapshot_data_v1`.194bestod27fokuserte kontroller av syntetisk numerikk,
kategorier/masker/aliaser, canonicalF64→F32→F64target og MTF-klokkegeometri,
samt faktisk055metadata-layout. Den instansierer ingen native modell eller
leser opprinnelige markedsinputs. Import av eksisterende eierdefinisjoner og
små syntetiske Parquet/ridge-fixtures er eksplisitt avgrenset i kildekontrollen.
Fysisk cache-/klokke-/parent-/191paritet og3345kapasitet trenger egen bundet
kvalifikasjon. Fullfilhashing teller i I/O-budsjettet selv uten seq-dekoding.

## Senere Entry-verdi: målkonsistens før ny kontrakt

Den konsumerte EMA-beslutningskontrakten v2 trener robust Huber for netto,
MAE, kvalitet og sidepar, samt ensidig MAE-undervurdering, men velger side
som om `netto − MAE` var en forventet økonomisk verdi. På komplette senere
h480-baner var konstant Huber-sentrum +4,683 bps LONG−SHORT, mens
middelverdien var −5,303 bps. Dette er en reell mål-/verdi-mismatch.
En framtidig Entry-kontrakt må bruke samme observerte populasjon for
handlingsverdiens netto og MAE, et middelverdikonsistent tap for direkte
kostjustert kvalitet eller alle dens lineære komponenter, og nøyaktig
samme uttrykk i tap og handlingsvalg. Ensidig MAE-straff kan rapporteres
som egen risikodiagnostikk, ikke forskyve forventningsverdien. Ukjente
valgte baner og åpne posisjoner må føres separat; komplett bane alene er
ikke handels-PnL. Den minste etterfølgerkontrakten er et **direkte**
`Q[i,h,side] = net_bps[i,h,side] - pre_mfe_mae_upper_bps[i,h,side]`
bare der `path_observed[i,h]` er sann og begge sider er endelige. Prediker
`Q_hat` direkte i bps; bruk kvadratisk feil på nøyaktig disse cellene,
med eventuelle positive, FIT-faste skalafaktorer per horisont, slik at
konstant optimum er aritmetisk middelverdi av samme observerte Q.
Handlingsuttrykket er nøyaktig `argmax(Q_hat)` over side og beregningshorisont
når maksimum er positivt, ellers FLAT. Huber, ensidig MAE-ledd,
MAE-klamping og ulik terminal-/banemaske hører ikke til Q-tapet eller
handlingsformelen. Ufullstendige baner får verken imputert mål eller
tapsgradient; åpne posisjoner må fortsatt regnskapsføres separat.
Dette estimerer forventet konservativ kostet banekvalitet, ikke realisert
PnL eller bevist Edge. Beregningshorisonten er ingen holdetidsregel.
Dette er et kontraktkrav for senere Entry, ingen v3-implementasjon,
fit- eller handelsadmisjon i den aktive S/F-fasen.


## Issue-relativ native M5-prisbane som separat forskningsmål

Bestillingen02.12 gjelder tolv konkrete forskningspunkter. Den opt-in
`issue_path_contract()` i `market_state_native_m5_targets_v1` bevarer
bar-/fully-future-/state-kontraktene og deres eksisterende metoder. Prisbanen
forankres i native M5-close som er observert ved prognosens utstedelse. Den
må ikke ommerkes til en fylling eller erstatte lokal markedstilstand.

Beregningsdomenet er de fem eksisterende TF-varighetene M5/M15/H1/H4/D1.
Disse varighetene er ingen handels-, taps- eller maksimal holdetidsregel.
Terminal pris krever eksakt framtidig native close. Mellomliggende prisbane
og terminal har separate masker: en ekte endpoint kan være kjent over et
gap mens MAE/MFE er ukjent; planlagt ukestenging oppfinner ingen endpoint.
Bare den eksisterende manifestbundne weekly-closure-eieren kan unnta en
kildestart fra forventet klokke. Ufullstendige vinduer fylles aldri.

MFE er signert for hver side. Den kan være negativ når hele det observerte
framtidige vinduet er ugunstig. MAE er ikke-negativ med issue-ankeret som
kjent null. Første MFE-bar gir et preMFE-MAE-intervall: tidligere barer og
peak-barens open er nedre bevis, hele peak-barens ugunstige ekstremum er
konservativ øvre grense. Samme bars ekstremarekkefølge forblir ukjent.
Verdier rapporteres i pris, bps av issue-referansen og hver tilsvarende TFs
kausalt lukkede ATR14. Ukjent eller null ATR gir ingen gjettet ATR-enhet.

Hendelsesnivåene q25/q50/q75/q90 er en på forhånd valgt fordelingsbeskrivelse,
ikke en terskelsøking på senere score. Hver folds positive observerte
FIT-MFE/ATR-populasjon tilpasser sine egne nivåer per side og horisont.
Negative/null-MFE-rader beholdes i kontinuerlige mål og som negative
hendelseseksempler; total/positiv/null/negativ/ukjent støtte rapporteres.
Null/ugyldige nivåer håndteres eksplisitt uten epsilon. Gather fitter ingen
statistikk: raw-only krever eksplisitt `fit_levels=None`, mens hendelser
krever en forseglet level-/FIT-/kilde-/kontraktbinding.

Et observert positivt treff kan bevise forekomst på en ufullstendig bane.
Det beviser ikke første tid eller rekkefølge før et tidligere ukjent gap.
Negativt utfall krever hele det modne vinduet. Første treff registreres som
et M5-tidsintervall; motsatte treff i samme bar får ukjent innbyrdes orden.
Censorreasons skiller split, gap, tom kilde, manglende endpoint og ATR.
Framtidige tidsstempler, masker, priser og nivåutfall er aldri modellinputs.

Matchede kontrollmodeller bruker samme eksplisitte view og targetakse.
`native_m5_price_path_research_v1` i modelleieren beholder alle genuine felt
og fem TF på fire ekte tidsstigende landmarks per eksisterende vindu.
Fire kommer fra den gjenbrukte TCN-oppskriftens receptive field. Samtlige
kontrollmodeller får denne samme informasjonen; historikktapet mot full
native sekvens er eksplisitt. Signal/context-aliaser må være bitidentiske
før gjenbruk; sanne kategorier har eierbundne domener. Native egen-prefix
inputnormalisering kan bare gjenbrukes på eksakt samme FIT-populasjon.

Direkte regresjon bruker masked MSE i positive FIT-faste RMS-enheter;
normalisering av loss endrer ikke rå prognoseenheter eller betinget
middelverdi. Binære hendelser bruker proper BCE på egne sanne masker.
INITIAL og passgrenser måler samme frosne FIT-populasjon. Senere kronologisk
score rapporteres separat, uten modell-/terskelvalg eller HPO. En kort
kontroll kan kvalifisere mekanikk og avgrenset læring, aldri full kapasitet
eller generell mangel på signal. Syntetisk coldproof erstatter ikke neste
stegs bitbevis fra en egen ekte prosess.

Familie-/TF-konsum, ledetid, unike målbarer, C/O-feiloverlapp og stabilitet
måles via `native_ta_feature_evidence_v1`. Hook/gradient/perturbasjon viser
kontakt og følsomhet; prediktiv merverdi krever egen senere måling. Verken
antall gjentatte D1-issues eller høy ACT-prior er uavhengige kvalitetsbevis.

Mid-path er gross prisforskning. Genuin bid/ask finnes i den bundne native
råkilden og kan kvalifiseres separat for spreadjustert quote-markout.
Ukjente fyllinger, øvrige historiske kostnader og nettoøkonomi oppfinnes ikke.
Disse prognosene har ingen Entry-Q-, Exit-, ordre- eller servingautoritet.
GC, MBP-1 og ekstern makro trenger separat faktisk as-of/roll/basis/dekning;
metadata eller gammel kildekobling gir ingen automatisk aktiv integrasjon.
Alle statuser, gjennomførte jobber og bevis står i policy og handover.

### Sensurbevisst timing og separate kontrollspor (02.12)

Full RAW-måling viste D1-fullpath67930/354550, konsentrert Thu/Fri;
D1-terminalstøtten er en annen populasjon. Kjent-utfall-BCE er derfor bare
betinget referanse. FIT-nivåene er positive-komplette størrelsesreferanser,
ikke ubetingede markedsfordelinger. Ingen missingness-uavhengighet antas.

Timing bruker genuine observerte risikoprefixer fram til første uavklarte gap
eller streng split. Pertrajectory summeres first-hit NLL før middelverdien;
hele FIT-score vekter batchsummer med faktisk trajectory-antall. Separate
UP/DOWN-marginaler og ACT/SIDE competing-risk er en multitask composite,
ikke felles prisbanelikelihood. Samme-M5-sideorden er fortsatt ukjent.
Prognosen ser bare issue-tilgjengelige features og erklært forecastlead/
weeklycalendar; faktisk framtidig observasjonsmaske er kun lossmetadata.
Fullledger valideres/indekseres én gang; faktiske B96/haler brukes under fit.
CDF/hazards må også streames B96, ingen full16GB leadtensor i RAM.

Helepisodekontrollen bruker close-bekreftede directional-change-forløp på
alle fem egne FIT-q90/ATR-skalaer, uten valgt vinner. Ekstremer bruker kausal
ATR, første tie beholdes; gap/bootstrap/tail sensureres eksplisitt. HLC-bounds
og ownhit-assosiasjon er separate; ownhit-P er ikke episode-P eller trade.

Past-onlykontrollen rekonstruerer bare genuine egne normaliserte inputs;
ingen framtidige target-/maske-/tilgjengelighetsfelt tas imot. To encoderpass
pluss to ferske frosne-headpass sammenlignes med TCN-to-pass og har eksplisitt
ulik compute og ekstra sessionbottleneck. Ingen ren kausal pretrainingeffekt
kan tilskrives denne sammenligningen. Genuine INITIAL/cold/fit/resultater må
måles separat; syntaks og syntetiske tester er ingen slik gjennomføring.


### Første 0,5-ATR-treff med full native historikk (07.12)

Den nye opt-in-oppgaven bruker én kausalt lukket M5-Wilder ATR14 og samme
native M5-close ved utstedelsen. Grensen er 0,5 ganger denne ATR-en i begge
retninger, uendret gjennom alle 5-minutterssteg til 240 minutter. De fem
inputtidsrammene M5/M15/H1/H4/D1 beholder alle genuine felt og hele native
historikken. De gir ikke fem forskjellige prisgrenser. Dette er en egen
oppgave, forskjellig fra de eldre TF-spesifikke ATR-/kvantilkontrollene over.
240 minutter er første konfigurerbare beregningsprofil, ingen holdetidsregel.

Hver issue har to separate marginale første-treff-forløp; begge sider kan treffe.
Bare sammenhengende kjente prefixer gir hazardeksponering, med erklærte
ukestengte barer utelatt. Et positivt funn etter et uavklart gap beholdes som
forekomstbevis, uten å bli en kjent første trefftid. Close-retur opphever
ikke et high-/low-treff. L/U ved første treff er observerte konservative
OHLC-grenser for motbevegelsen fram dit, ikke en fordeling for den skjulte
intrabar-rekkefølgen. Tidspunkt og grenser er framtidige lossdata, aldri input.

Samme fulle native backbone gir hazardlogit og to marklatenter per ledetid
og side; dekodingen er L=a² og U=L+b². Loss summerer kjent OPEN-prefix-NLL
og, bare ved sanne identifiserte treff, halvparten av summen av de to
kvadrerte markfeilene. Markfeil bruker nye TRAIN-faste globale RMS-enheter
per side/grense. Predikert treffsjans må aldri nedvekte markfeilen. Fast
nevner er 2*N_TRAIN, også for issues uten eksponering; batchskala er
N_TRAIN/96 uten egen hale- eller maskerenormalisering. En helt tom batch
forbruker issuecursoren uten optimizer-, scheduler- eller EMA-oppdatering.

CDF og treffvektede markmomenter integreres med bare den erklærte klokken.
Sannsynligheter og momenter summeres før eventuell divisjon; null CDF gir
ukjent betinget markmean uten epsilon. Nytt kompakt targetledger og nye
TRAIN-statistikker må kvalifiseres før egen full-TRAIN nulloppdaterings-
INITIAL og senere læring. INITIAL leser hele TRAIN kronologisk i B96 og
scorer summert prefix-NLL pluss halvparten av normalisert mark-SSE, delt
på egen 2*N. Middelverdien av batchskalerte tap er ingen fullpopulasjonsscore.
F64-fabrikkreferanser skilles fra faktisk F32-dekoding; rå logits/marks og
begge issueakser bevares. INITIAL-kapselen er bare en referanse, uten
optimizer; senere læring krever fersk egen factory og separat autoritet. Senere
sluttscoring beholder B96 selv om den historiske oppskriften angir eval256.
Alle horisonter/sider sammenlignes med egen INITIAL: hazard-NLL og rå/
normalisert mark-SSE per første trefftid. INITIALs F32-markreferanse følger
den verifiserte factorydekodingen; diagnostikken bruker allerede lastede
labels og fitter ingen statistikk. Per-horisontsummer lukkes mot global2x2. Manglende støtte eller degenererte positive
F32/RMS-størrelser blokkerer modellklarering. Kilde-/syntetiske kontroller
beviser verken genuin læring, ubetinget kalibrering, generalisering eller
profitt. Gjeldende kildeautorisasjon er ikke en treningsautorisasjon.


### Frossen første-treff-kontroll på senere utviklingsdata

Etter eget full-TRAIN-fit skal senere data beholde ærlig DEV_JUNE2026-identitet.
TRAIN-grensen og alle modell-, inputtransform-, prior- og RMS-statistikker fryses.
En mekanisk delt prefix-/ledger-kjerne er kvalifisert med kildeinversjon og fem
originale TRAIN-paritetsprøver; gamle TRAIN-sertifikater og scorer ommerkes ikke.
Eget DEV-ledger beholder hele det registrerte utvalget og UNKNOWN, krever kausale
fullstendige fem-TF-inputvinduer og samme lukkede issue-M5-ATR14/close.
DEV bruker egen2N, summerte loss-komponenter og de samme kohortene for modellen,
F64-TRAIN-konstanter og autentisert egen INITIAL-F32-factory. Ingen batchmiddel,
nye statistikkfit eller utvalg etter forbedring. Bare eget SCI-FINAL3694 kan gi
modellvektene; hele checkpointidentiteten autentiseres før modell-only restore,
uten optimizer, backward eller refit. TEST forblir forseglet. Kildekontroller
kvalifiserer ikke faktiske DEV-data, senere prognoseforbedring eller tradingverdi.

Checkpointets runtime-kompatibilitet kontrolleres mot det komplette frosne
beviset i `plan.metadata.runtime`, som i eksisterende COLD-/frossen-
restore. Den aktive CUDA-/FP32-flaggpakken fra `future_cuda_seed_and_runtime`
er en annen type og bevares som utførelsesbevis; den er ingen erstatning for
metadataene. Reell skjemavalidering skal inngå i caller-/restore-regresjonen.
Et mislykket engangsforsøk bevares og forbrukes; rettet avlesning får ny identitet.


### Skille aktivitet fra sidekontrast i første-treff-prognoser

En nulloppdateringskontroll bruker lagrede genuine hazardlogits og kompakt
fasit, med separate TRAIN- og senere utviklingspopulasjoner. CDF integreres
fra utstedelse med bare den erklærte kausale ukeklokken; faktisk framtidig
eksponering, gap eller sensur kan aldri endre prognosen. INITIAL-F32-factory
og frosset TRAIN-F64-prior beholdes som ulike autentiserte referanser.

På samme dobbeltside-known-kohort per horisont settes A=(YU+YD)/2 og
D=(YU−YD)/2, tilsvarende for prognosene. Identiteten er
(pU−YU)^2+(pD−YD)^2=2[(Ahat−A)^2+(Dhat−D)^2]. Summer før divisjon med faktisk
felleskohort; null støtte er ukjent middelverdi, aldri gjettet null. Alle48H,
UP-only/DOWN-only/begge/ingen og UNKNOWN rapporteres med beskrivende dag-/
ukeblokker. Overlappende issues antas ikke uavhengige, og ingen terskel,
horisont eller modellvinner velges. Ingen treff er ikke markeds-FLAT.
Aktivitetsforbedring alene kvalifiserer ikke retning; heller ikke sidekontrast
alene beviser en kalibrert felles markedsprognose eller handelsøkonomi.


D-kontrasten er ikke hele markedsretningen: både ingen treff og to gyldige
sidebevegelser gir D=0. En separat første-side-kontroll bruker derfor bare
identifisert tidligere event når motsatt observerte prefix dekker tiden.
Samme M5-bars begge treff beholder ukjent rekkefølge. CDF_UP−CDF_DOWN kan
prøves som ukalibrert rangeringsscore mot først-UP/først-DOWN, med samme
referanser/cohorts og alle48H; den er ikke en identifisert felles først-side-
sannsynlighet. Først-only, senere-begge og UNKNOWN rapporteres separat.
Ingen slik kontroll alene kvalifiserer hele OPP/NED/FLAT eller handel.


### Direkte første-side-supervisjon (07.12, kildeklargjøring)

Den frosne første-side-kontrollen viser bare et lite samlet rangeringsløft og
svak juni-rekkefølge når begge sider senere treffer. Én valgt forbedring lærer
derfor første side direkte. Alle48horisonter5–240min beholdes. En ny task og
modellfunksjon predikerer P(førstUP | første side identifiserbar innenH, issueinput).
Denne betingede komponenten predikerer ikke aktivitet eller markedstilstand FLAT.
Ingen ubetinget fellesfordeling utledes fra gamle separate marginaler.

Fasit bruker bare eksakte event_lead/risk_end-prefixer fra eksisterende kompakt-
ledger. Tidlig UP er kjent først dersom DOWN-prefix dekker UP-tidspunktet og
ingen tidligere eller samtidig DOWN er påvist; motsatt for DOWN. Sammebar-treff,
uavklart gap og kjent ingen treff er separate tilstander. De to første er
ordre-UNKNOWN; ingen treff er heller ikke automatisk FLAT. Et identifisert første
treff forblir kjent selv om motsatt side senere sensureres.

Alle kjente første-side-utfall inngår, inkludert senere-begge. Ingen trening
filtreres på framtidig BOTH, MAE, gevinst eller modellkonfidens. Binærmasken og
UP-labels hasjes, allbar-issueaksen bevares, og perH UP/DOWN/known-tellinger og
B96-støtte må lukke. Begge klasser må finnes ved alle48H. TRAIN-prior er eksakt
UP/known uten smoothing/clipping; F64-prior og F32-factorylogits føres separat.

Tapet er ordinær stabil maskert BCE. Fast TRAIN-denominator er
M=sum(issue,H)known_first_side; minibatchtap=(NTRAIN/Bnom)*BCEsum/M, også på hale.
Det er ingen klasse-, horisont- eller utilityvekter. Nullstøtte gir ingen optimizer-,
scheduler- eller EMAoppdatering. Score summerer NLL og deler på erklært denominator;
batchtap gjennomsnittberegnes aldri som evalueringsscore.

Full native8familier og M5/M15/H1/H4/D1, inputnormalisering, kronologiskB96, seed
og AdamW gjenbrukes. Bare task/readout/tap endres. Ny geometri endrer RNG-forbruk,
så sammenligningen isolerer ikke tapet alene. Egen fersk fullTRAIN INITIAL og
WARM/COLD/full10 kreves før SCI; tekniske vekter initialiserer aldri SCI. Fysisk
PC restartes ved verifisert tomgang før hver optimizeroppdaterende kjøring.

Én forhåndsvalgt hypotese: direkte supervisjon forbedrer kandidatens betingede
proper score og første-side-rangering mot egenINITIAL på uendret senere juni.
Alle48H, også negative funn, og senere-begge beskrives. Ingen horisont/terskel
velges på juni. Juni er gjenbrukt utviklings-VAL; framgang der kvalifiserer ikke
TEST-generalisering, ubetinget kalibrering eller økonomi. Denne klargjøringen
åpner bare kilde og syntetiske kontroller, ingen ekte payload/NN/fit.


### Samlet native tilstand, sertifiserbar side og prisbanemiddel

Opt-in-funksjonen `native_m5_joint_state_path` bruker den eksisterende fulle native
kroppen én gang. Alle fem tidsrammers `entry_q_timeframe_hidden` inneholder allerede
global TF-/familiefusjon. Samme representasjoner brukes av alle nye hoder; ingen
fire-landmark-encoder, høyere-TF-detach, ny inputnormalisering eller gammel
vektinitialisering følger med. Parameterkontakt og denne kildebanen er fortsatt
ikke bevis for nyttig prediktivt samvirke.

Tre logits per TF beskriver aktivitet, sertifiserbar side gitt aktivitet og UP
gitt aktivitet og sertifiserbar side. De bruker bare de eksisterende faktaene:

- A: `activity_known`, label `activity`.
- C: `activity_known & activity & state_hlc_observed`, label `side_known`.
- U: `side_known`, label `side_up`.

Med sannsynlighetene a, c og u er den observerbare fordelingen i fast rekkefølge
`FLAT, ACTIVE_AMBIG, CERT_DOWN, CERT_UP` lik
`1-a, a*(1-c), a*c*(1-u), a*c*u`. AMBIG er kjent tvetydig prisgeometri, ikke FLAT,
manglende HLC eller en gjettet latent markedsretning. Partial ACTIVE uten observert
HLC har ukjent C; den får bare marginal aktivitetsscore. Disse kategoriene gir
ikke automatisk ubetinget markedsretningskalibrering eller en handelsregel.

Sju kontinuerlige middelverdier per TF følger eksisterende RAW-koordinater:
terminalretur, signert UP-MFE/L/U og signert DOWN-MFE/L/U. Terminal og bane har
separate masker, begge i hver TFs kausale issue-ATR. Beregningsdomenet er
5/15/60/240/1440 minutter, ikke en holdetidsregel. Native tilstandsvinduer kan starte
senere enn issue og ommerkes aldri til de issue-forankrede prisbanevinduene.

Path-readout bruker dimensjonsløse latenter med faste TRAIN-RMS-preskalaer før den
eksisterende F32-mean7-dekoderen. Terminal/MFE forblir signerte; bare preMAE får
`0 <= L <= U`. Det påtvinges ingen terminal/MFE-identitet. Faktiske F32-preskalaer,
latente biaser og faktisk dekodet F32-factory bindes separat fra F64-midler/RMS;
den algebraiske inverse factoryformelen er ikke en påstand om biteksakte F64-midler.
Ugyldig støtte, RMS eller factorygeometri blokkerer; ingen epsilon eller clipping.

Tapet summerer ACT-, C- og U-BCE med sine sanne masker samt de 35 maskerte,
RMS-normaliserte kvadrerte feilene. Alt summeres i F64 fra faktiske F32-prognoser.
Fast TRAIN-nevner er `M = sum(A_known) + sum(continuous_known)`: C/U deler samme
stateobservasjon og legges ikke til nevneren. Batchtap er `NTRAIN/96 * numerator/M`,
også på halen. Ingen batchrenormalisering, klasse-/horisont-/nyttevekter eller
lærte taskvekter brukes. Null direkte støtte gir differensierbar null; bare en helt
tom batch hopper over optimizer/scheduler/EMA. Dette er et komposittmål med synlig
støttevekt, ikke en bevist felles prisbanelov eller nyttebalanse.

TRAIN bruker autentisert provider-HLC v3 med uendrede TRAIN-vakter. Senere juni
bruker separat native-v1-observasjonskontrakt der providerstøtte ikke er autentisert;
TRAIN-sertifikatet eller providerflagg ommerkes aldri. Prisbaner på senere data
projiseres med samme fem TF-ATR-varigheter fra eksisterende native tape. De eldre
48 M5-horisontlabelene erstatter ikke disse målene. F64-TRAIN-konstanter og egen
faktisk F32-INITIAL er separate referanser; ny ONLINE-funksjon trenger egen INITIAL
og ekte gradient-/kald neste-stegskvalifikasjon før vitenskapelig fit.

Fast senere utviklingskontroll beholder alle fem TF, alle tre binære komponenter,
fire geometrikategorier og alle 35 kontinuerlige koordinater. Coarsened state-NLL,
firetilstands-Brier og hvert TFs sju-koordinatsnitt må forbedres mot begge faste
referanser; individuelle proper-scorer og alle 35 normaliserte MSE skal ikke
forverres. M5-komponentenes AUC skal være over 0,5 der begge klasser finnes.
Ingen beste TF, horisont, seed, rekkefølge, epoch, kalibrator eller checkpoint velges.
N>0 er nok for proper NLL/Brier med én klasse; AUC er da null. N=0 er null/ikke
kvalifisert. Partial ACTIVE uten HLC blir ikke en firetilstands-singleton. Juni er
gjenbrukt utvikling; nyttig featuresamvirke, senere generalisering og økonomi må
fortsatt kvalifiseres særskilt. Nåstatus og engangsadmisjon eies bare av policy.

### Kausal dynamisk tilstand og første bekreftede vending (08.12)

Brukerbestillingen08.12 åpner én avgrenset offline runde med egen eksakt
kvalifisering per jobb. Kandidaten `native_m5_dynamic_state_transition`
beholder alle genuine inputs, åtte familier, fem nativeTF og fire egne D1-felt.
Eksisterende joint50-bar-/geometrifakta og35prisbanemål omskrives ikke.

Ny fasit bygges én gang fra hele tillatte nativeM5-prefikset, uavhengig av
hvilke prognoseissues som senere spør. Fem tilstandsmaskiner følger samme
genuine M5-close på hver sin siste lukkede nativeTF-WilderATR14-skala.
Ved strengt nytt løpende close-ekstrem lagres ekstremets da kjente ATR;
eksakt pristie beholder første ekstremtid/ATR. Motbevegelse på minst
0,5×lagret ekstrem-ATR bekrefter motsatt retning fra aktuell close, aldri
tilbake til pivot. Første bootstrapbekreftelse er ikke en bevist vending.

Lokal aktivitet bruker sisteN observerte M5-barer, N=1/3/12/48/288 fra de
eksisterende TF-varighetene, med kjent forgjengerclose ved bevist kontinuitet
eller erklært ukestenging. Komplett range under0,5×aktuell kausalTF-ATR
betyr QUIET/FLAT; komplett eksakt nullrange er FLAT uten gjettet epsilon.
Positiv observert delrange kan bevise ACTIVE også over ukjente hull, men
liten delrange beviser aldri FLAT. Gap/ukjent pris eller nødvendig ukjent
ekstrem-ATR sensurerer/resetter retning; bare manifestbundet ukestenging
unntas. QUIET sletter ikke sist bekreftet retning eller ekstremet.

Framtidig dynamisk tilstand spørres ved issue+5/15/60/240/1440minutter,
separat fra joint50s neste helt framtidige TF-bar. Eksakt observert
M5-endpoint og streng endpoint<foldcutoff kreves for tilstandsfasit.
Første ekte motsatte bekreftelse etter issue og innen samme tidsdomene er
et eget mål: positivt kjent treff før senere gap beholdes; negativt svar
krever hele erklærte risikovinduet. Bootstrap, gap, manglende ATR og umodne
utfall blir UNKNOWN. Unike hendelser binder TF, confirmation-source-row,
retning og målkontrakt; flere vendinger kan ende i opprinnelig retning.

Én fullnativebody gir gamle50outputs pluss fire nye logits perTF: aktivitet,
UP gitt QUIET, UP gitt ACTIVE og første vending innen intervallet. De tre
tilstandslogitsene gir koherente quietDOWN/quietUP/activeDOWN/activeUP.
Markeds-FLAT er summen av quietklassene; bekreftet retning læres også der.
Delvis kjente A/D-fakta skåres med log-sum-exp over nøyaktig kompatible
klasser, uten gjettede labels. Første-vendings-BCE er en separat proper
marginal og ommerkes aldri til endpointskifte eller felles prisbanelov.

F64-telleren er gammel joint50-teller + dynamisk tilstands-NLL + første-
vendings-BCE. Fast TRAIN-M er gammelM + union(Aknown,Dknown) én gang +
firstturnknown. B96/tail22 bruker sammeNTRAIN/96 uten batchrenormalisering.
Nye binærpriorer følger eksisterende Laplace1-konvensjon; gamle35RMS og
inputnormalisering gjenbrukes bare med eksakt uendret populasjonsbevis.

09.12 målte den første ekte DATA-jobben tom D1-QUIET-retning på framtidige
TRAIN-endpoints: faktiske DOWN/UP=0/0. Dette endrer ingen fasit eller terskel.
Bare et slikt tomt quiet-stratum kan bruke eksisterende Laplace1-resultat
0,5/logit0 som eksplisitt UNFITTED_uniform_pseudocount_reference. Det er en
ufittet referanse og initialisering, aldri en estimert sannsynlighet.
Faktiske tellinger og prior_fit_status forsegles i statistikk og modell,
og bindes i immutable checkpointbuffer. Andre nye heads krever fortsatt
N>0. Tap og coarsened D-only-matematikk består uendret.
Skåring får støttestatus fra frossen TRAIN; ukjent/ufittet quietstøtte kan
aldri gi full firetilstands-, quietlærings- eller samlet aksept-PASS.
Observerte proper-skår kan likevel rapporteres med eksplisitt begrensning.

Den konsumerte feiljobben relanseres ikke. Begge ferdige fasitarkiver og
sertifikatet skal fysisk bevares før en separat metadatajobb får gjenbruke
dem. Den nye jobben kan dekode mål og fitte statistikk, men skal ikke bygge
FSM, projisere nye targets, lese råarkivet eller publisere fasitarkivene på
nytt. Originale feil, ukjente utfall og de faktiske baraksene bevares.

Evalueringen beholder alle femTF, faktiske current→future-overganger,
første-vendings-TP/FP/FN, uløste varsler og ledetid til closebekreftelse,
ikke en oppfunnet fysisk intrabar-pivot. Hendelsesuniverset i skåreren er
kjente event-ID-er nådd av den erklærte issue-/horisontkohorten; dette er
ikke automatisk alle råtapehendelser. Persistens er deterministisk med
ærlig uendelig NLL ved nullsannsynlighetsfeil, aldri clipping. Proper
NLL/Brier sammenlignes også med egen faktisk F32-INITIAL og fryste
TRAIN-F64-priorer på samme støtte. En uendelig referanse alene gir ingen
aksept. Ingen confidence-, MAE-, lead-, kalender- eller horisontvinner velges.

Implementasjon og syntetisk PASS er ikke ekte targetdekning, læring eller
handelsverdi. Ny funksjon krever egen DATA/INITIAL og ekte WARM/COLD/full10
før en eksakt bounded fit og frossen senere utviklingskontroll. Senere juni
er gjenbrukt DEV. TEST, Entry/Exit, broker/ordre og spending er stengt.
Aktuell status og alle kjøringsbindinger eies bare av policy/handover.

09.12 er neste dynamiske kampanjerute kildeforberedt, uten ekte70INITIAL
eller optimizerjobb. Uclaimet INITIAL001 ble stengt av faktisk signert
CBS/WU-reboot-pending før datalesing og er pensjonert; ingen engangsjobb
relanseres. Ny INITIAL002 må få fersk runtime og egen full-TRAIN0updatebaseline.

WARM gjør to mekaniske oppdateringer, bevarer cursor1 og neste-tail22-reference.
COLD gjenoppretter kun egen originale WARM-cursor1 og må reprodusere neste
oppdatering med full10/RNG/modes/outside. Egen F64-gradientdiagnostikk bruker
genuine TRAIN-rader og korrekt coarsened D-only-orakel, uten å endre SCI-order.
D1quiet-UNFITTED blir ikke gjort til støttet eller lært av mekanisk PASS.
Fysisk PC-restart ved komplett fersk wholehost-tomgang kreves før hver optimizerrolle.

Den ene SCI-ruten besøker alle354550TRAIN-issues kronologisk i3694B96batcher
medtail22 og uendret énpass/seed/AdamW/gradclip-recipe. SCI bygger fersk
factory; INITIAL-/WARM-vekter er aldri initializer. Den faktiske autentiserte
INITIAL_PREDICTIONS.npz med11arrays er fast F32-referanse. Full-TRAIN-readout
sammenligner gamle50/all35 og nye20 på samme masker med frozenTRAIN-F64.
Full70-teller = gammel50-teller + state-NLL + firstturn-BCE, delt på14925463;
gammel50rapport beholder sin egen nevner. score_calls teller primitive
joint_state_path_score_sums/dynamic_transition_score_sums-kall: nyINITIAL3,
SCI4, frossenDEV4; wrappers og ren summering telles ikke.

Frossen juni-DEV er én eksakt6024raders/63B96forwards kontroll medtail72.
FSM bruker hele kausale prejuliprefikset, ikke ny bootstrap ved juni-start.
Bare juni projiseres/skåres med streng julisensur. Actual INITIAL-F32
autentiseres på hele TRAIN og konstante verdier broadcastes til juni, uten
refit. Modell-only SCI-restore autentiserer full70kontrakt, trajectory og
full10-pakke før kopiering, uten optimizer/RNG-restore i evalueringen.
Gamle50-spørsmål og alle35koordinater beholder egen DEV-v1-identitet.
Ingen kalender-/horisont-/threshold-/seed-/kalibratorvinner velges.

Den private maintenance/rebootruten endrer ingen prosessklassifikasjon:
INITIAL/pre kan vurdere kjent CBS/WU-pending som selve omstartsgrunnen,
men aktive installere, arbeid, ukjente prosesser, låser og ikke-observerte
distros blokkerer fortsatt. Post og alle optimizer-pre krever pending=false.
Source-only scopes gir ingen dispatch- eller treningsmyndighet. Root må
koordinere vertens tilgjengelighet, verifisere fersk komplett tomgang og
innrømme hver konkret nonforce-engangshandling. INTENT bevares før native
shutdown; ingen force/retry eller automatisk jobbstart. Teknisk kode/PASS
er fortsatt ikke egen70baseline, læring, generalisering eller økonomisk edge.

### Tidsoppløst retningsbane gjennom et helt døgn (10.12)

Den aktive kontrakten er [DIRECTION_FULL_DAY_LEARNING_CONTRACT_20261210.json](DIRECTION_FULL_DAY_LEARNING_CONTRACT_20261210.json).
Kandidaten `native_m5_direction_full_day` beholder samme genuine inputs, native encoder, gamle50/all35-fakta og valgte kausale FSM/ATR-regler.
Tilstand, rå påfølgende M5-prisintervaller og førstevendingshazard dekker alle 288 punkter fra5 til1440minutter. Alle femTF har egne tilstands- og hazardmål; native D1-projeksjonen bruker indeks287.
Opp–ned–opp etter fire timer skal være representert som flere bevegelser. Førstevendingshazard er fortsatt bare første motsatte bekreftelse; senere retning og quiet-faser finnes i tilstandsgitteret og råintervallene.
Kjente nabosluttkurser gir kjent råretning uten ATR-port. Ubefestet tilstand, manglende kilde, umodne utfall og modellusikkerhet er forskjellige forhold; ingen av dem fylles som FLAT.

6386 outputs bruker samme uvektede proper komposittmål og B96-oppskrift. Nye priorstøtter og fast hel-TRAIN-nevner beregnes fra faktisk ny fasit; gammel151128535 skaleres eller gjenbrukes ikke.
Den historiske firetimerskandidaten ce310ac8/2321 og dens genuine DATA/INITIAL beholdes med opprinnelig identitet. Nye targets/statistikk/modell trenger egne DATA, faktisk hel-TRAIN-INITIAL, gradient/WARM, kald full10-replay og én eksakt bounded fit med frossen senere DEV.
Inputs, normalisering, native bars, kvalifisert fullstate og gamle50/35 kan gjenbrukes med uendret populasjonsbevis. Ingen gammel checkpoint ommerkes eller brukes som ny initializer.

Full geometri øker særlig hostbuffere og rapporter. DATA projiseres i høyst4096-raders biter til eksakt registrerte midlertidige filbuffere utenfor DATA/RUNS.
NPZ-publisering bruker diskstaging, begrenset C-bytehash og ZIP/NPY-kontroll før og etter eksisterende atomiske no-replace/fsync; ingen hel komprimert BytesIO eller stor readback-kopi.
Alle TF/lead/måned/bin/referanser beholdes i18 immutable plainJSON-pakker: femTF og råintervaller for hver av tre referanser. RESULT holder små aggregater og hashreferanser.
Én komplett TF-pakke om gangen skal materialiseres og frigjøres. SCI replay­er genuine INITIAL-pakker med samme strenge strukturelle kontroll og F64-toleranse, ikke bare et samlet tall.
NN og native projeksjon bruker96 rader; CPU-skåring høyst4096. CDF-prefikser utvides inkrementelt iF64. De uendrede4G/20G/VRAM- og maskinvarevaktene skal kvalifiseres med passende geometri før nye genuine kjøringer.

Primærsammendraget dekker faste M5-forespørsler30–1440minutter, med full rapport for alleTF/forespørsler. DIR, råintervaller og første vending sammenlignes separat på samme støtte mot INITIAL, frysteTRAIN-konstanter og kausal persistens.
Det kreves ikke at hvert minutt eller hver horisont vinner; ett M5-sammendrag er heller ikke fullmodell-, setup-, strategi- eller økonomisk godkjenning. Ingen senere terskel-/kalender-/horisont-/seed-/modellvinner velges.
Detaljert døgnsupervisjon er fortsatt ikke en bevist felles prisbanelov, kjent intrabarrekkefølge eller prognose gjennom flere døgn. Beregningsdomenet er ingen maksimal holdetid. TEST, Entry/Exit, broker og spending forblir stengt.

### Matchet ablasjon av hjelpetap (12.12)

Kontrollen spør om fjerning av hjelpetapsgradientene bedrer prisskår og
bevarer rangeringen. Referansen er den fullførte, forbrukte
`M5_PRICE_FACT_FULL_DAY_SCI_20261211_001`. Kandidaten har én endring,
`auxiliary_loss_weight=0.0`. Alle 7250 outputs, åtte genuine familier og
M5/M15/H1/H4/D1 beholdes i forward. Kun de 864 prisoutputene driver
datagradienten. Uvektede hjelpeverdier rapporteres. Ren aux-parametrisering
har ingen optimizergradient. Den fryste TRAIN-nevneren 743949693, pris-RMS,
priorer, kausal input/normalisering, AdamW, gradklipp1 og seed20260911
beholdes. Modellen bygges ferskt og skal matche autentisert F32-INITIAL.

Kvalifiser alle 3694 batchers prisstøtte på de bundne TRAIN-maskene. WARM/COLD
bruker egne claim og full10/next-step-replay på B96 og hale22. Kvalifiser
null hjelpegradient, F64-prisorakel, autentisk INITIAL-paritet og positiv
delt prisgradient etter prishead-oppdatering. SCI stopper ved ett kronologisk
pass over354550 TRAIN-rader. Bare cursor3694 FINAL skåres som kandidat.
Uventet forskjell i batchstøtte, factory, lineage eller vakter stopper.
Original SCI tok17639,145s. Egen kapasitet og tidsbinding kvalifiseres
før claim. Originale DATA/INITIAL/SCI-kvitteringer bevares.

TRAIN sammenlignes på alle 87482665 kjente issue/lead-par over alle 288
leads. Referanse-SCI valgte UP i86908611 par. Primær forbedring krever
lavere andel og NLL under begge frosne referanser (TRAIN-F64
0,6937248546397071, INITIAL-F32 0,6937248546397256). Rapporter ternær
Brier, RMS-normalisert MSE, klasseforvirring, eksakt null og UNKNOWN.
Beregn UP-logit-AUC innen hver måned på kjent DOWN/UP, vektet med
n_DOWN × n_UP per måned/lead. Behold alle måneder og lead.
Rapporter differanser per lead og felles parvektet differanse. Rangering
skal minst bevares. Lokal gate sammenlignes med originalens samme fem
B96 TRAIN-paneler (0,923,1846,2769,3692), alle åtte vekter, og med 97,10
prosent session/regime ved referanse-FINAL. Gateforskjellen er beskrivende
mekanismemåling. Rapporter QUIET, tilstand og vending på alle fem TF.

Separat frossen DEV sammenligner samme 6024 juni-rader og modne masker
med begge frosne FINAL, faktisk INITIAL og fryste TRAIN-priorer.
Kutt eksklusivt ved 2026-07-01 UTC med hele kausale prejuli-konteksten.
Krev lavere UP-andel enn original, lavere ternær NLL enn original og
begge priorreferanser på juni, og parvektet UP-logit-AUC over0,5 og minst
original. Rapporter per-lead støtte og manglende klasser, gates samt
hjelpemålenes utvikling mot original, inklusive forverringer. Juni er
gjenbrukt DEV. Ingen seed-, checkpoint-, kalender-, terskel- eller
horisontseleksjon. TEST forblir forseglet og inference har null oppdateringer.
Resultatet kan måle samlet effekt av fjernet hjelp og skade på QUIET/FSM.
Én seed og juni alene kvalifiserer ingen stabil senere prognose eller edge.
