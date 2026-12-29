# Prospektiv utviklingsbekreftelse for native GX1

Ingen urørt periode er kvalifisert. Ingen første utstedelse, ny
kildetilgang, parameterfrys for fremtidig skåring eller kjøring er
innrømmet. Planen skal bygges rundt en verifisert, selvstendig
utviklingskilde. TEST forblir forseglet for alle faser.

## Bevart evidens og kildegrense

Kontrollkvittering `M5_FIVE_TF_PROSPECTIVE_DEV_SOURCE_REVIEW_20261214_001.json`
binder metadata under `GX1_DIRECTION_LOW_ADVERSE_20261203_001` på
WSL. Bare metadata ble undersøkt. Kvitteringen binder de eksakte
kildereferansene, arkiverte resultatene og den observerte policyen.
Ingen ny datakilde, modell, prognose eller utfallsrad ble åpnet.

Den kvalifiserte direkte M5-kilden stopper 1. juli 2026 kl. 00.00
UTC. Siste M5-barstart er 30. juni kl. 23.55 UTC. Dette er
kildegrensen. Siste registrerte kandidat for rullende fem-TF-DEV var
31. mai kl. 23.55 UTC, med 28 335 modne av 28 910 utstedelser. Samlet
observasjonsgrense var 1. juni kl. 00.00 UTC. Eksakt siste modne
utstedelse er ikke publisert i aggregatet. Juni er gjenbrukt i den
separate priskontrollen. Ingen av disse periodene er urørt DEV.

Blant ti lokale XAU_USD/M5-manifester er den deklarerte V4-etterfølgeren
til den aktive, ukestengingsfiltrerte V3-kilden `398f76cd`. Den
binder 12 096 ekstra rader gjennom 31. august. Manifestet har
forespørselsintervaller og identitet for komplette barer, men ingen
attestert først-observert tid per bar. Selv om alle augustdøgn
kunne brukes, ville de gi høyst 31 observerte dagsposisjoner.
Native krever 252 påfølgende D1-kildeindekser med endelige,
lukkede featureverdier etter den faktiske indikatoroppvarmingen.
Et hull over den forseglede perioden kan ikke behandles som
en ordinær markedslukking.

Det lukkede featureeierskapet krever V3 og cutoff ved eller før
1. juli. Normaliseringskontrakten binder den opprinnelige
kildeaksen og manifestet eksakt. Den gamle OANDA-vedtaksruten
gir det deklarerte etterfølgermaterialet eget eierskap og kan
ikke åpne det som preflight-inngang. Forward-journalen fra
11. oktober har et særskilt vedtak for den navngitte 68-felts
swing-ruten. Gjeldende policy har ingen aktiv journalblokk
eller native prospektiv kildeadgang.

## Retrospektiv offlinebekreftelse

Skåring på historiske OANDA-barer kan kvalifiseres som en egen offlineprøve.
Frys tidsblokk, modell, normalisering, fasit, prior, persistens og
skåringskriterier før prognosekjøringen og før blokkens utfall åpnes.
Blokken må ligge etter fit og være holdt utenfor tidligere modellvalg,
kalibrering og skåring. Kildebeviset må binde de historiske barversjonene,
kausalt lukkede inputvinduer, eksakt målmodning og fysisk TEST-eksklusjon
for oppvarming, inputs og utfall. Bevar de fem tidsrammevinduene,
252 brukbare D1-kildeindekser og de opprinnelige maskene for QUIET og
UNKNOWN. En ny kildeakse trenger eget dokumentert kompatibilitetsbevis.

Skår de frosne verdiene med eksisterende
[SIDE-kjerne](../gx1/audit/native_m5_prospective_side_score_v1.py)
og [vendingskjerne](../gx1/audit/native_m5_prospective_turn_score_v1.py)
etter eksakt offlineadmisjon. Fest prognosebytene før fasiten leses.
Rapporter at prognosene er rekonstruert fra den låste historiske
barversjonen. Mottaksklokke og samtidig publisering verifiseres i den
prospektive ruten nedenfor. En retrospektiv skår gir bevis om den
frosne kandidatens sannsynligheter på dette historiske datagrunnlaget.

V3s lagrede barer og originale OANDA-svar finnes og er hashverifisert.
Januar–juni er brukt i prosjektet. Augustmaterialet tilhører den
forseglede V4-kilden. Et separat OANDA-opptak fra 1. oktober til
5. november ligger under
`/home/andre2/GX1_RUNS/XAU_INPUT_PHYSICAL_CLOCK_20261105_003/CAPTURE/M5`.
Manifest `994db12e` binder 6 888 M5-barer. Den forbrukte
kildekontrollen `9539bd03` målte 25 D1-rader i ATR-flaten.
Opptaket mangler en sammenhengende, kvalifisert D1-historikk på
samme akse og egen skåringsadgang.

En eldre testblokk fra 2017–2020 ble også kontrollert. Den
fullførte swing-studien `50b135b8` skåret XAU på +5 og +20
handelsdager i alle fire år og klassifiserte perioden som
gjenbrukt utviklingshistorikk. Den native barfaktakontrollen
`d2c300b6` behandlet de samme årene på alle fem tidsrammer
som fasitmaterialisering uten fit eller utvalg. En modell
frosset til en tidligere historisk cutoff kunne dermed
gi ny kronologisk utviklingsevidens med et annet mål.
Urørt bekreftelse av GX1 krever en avsatt periode uten
tidligere skåring. Ingen slik blokk er kvalifisert.

### Matchet persistens for AUX0s prisretning

AUX0s prisfakta har samme fem beregningshorisonter som SIDE-kjernen
og egen råprisfasit. Persistens for den dynamiske retningsstaten
bruker en annen fasit. Prisreferansen bruker fortegnet på
`C(t) - C(t-h)` ved hver bundne horisont, med eksakt lukket native
M5-pris ved begge endepunkter. Lik pris gir EXACT_ZERO. Manglende
`t-h` gir UNKNOWN. Et indre gap endrer ikke verdien av et observert
endepunkt. Referanseprognosen kan publiseres før skåringsfasiten
åpnes.

For hver horisont og bakovertilstand fryses sannsynligheten for
OPP blant kjente, ikke-null prisutfall på den originale TRAIN-aksen.
Bruk `(OPP + p) / (kjent_ikke_null + 1)`, der `p` er horisontens
frosne Laplace-utjevnede TRAIN-sideprior. UNKNOWN får akkurat `p`.
Registrer støtte og frys sannsynlighetene før senere skåring.
Tilstanden ved utstedelse styrer prognosen. Kjent framtidsutfall
styrer skåringsmasken for alle armer, inkludert utstedelser med
ukjent bakovertilstand.

[Den kausale prisreferansen](../gx1/audit/native_m5_price_fact_persistence_v1.py)
lar AUX0s nonzero-logit stå og erstatter bare de fem valgte
UP-logittene. Bruk samme støtte, FULL TRAIN-prior, matchet sideprior,
AUX0-hode, frossen leser og persistens for ternær log loss/Brier og
AUC på kjent, ikke-null side. Frys også uke- og horisontgrupper før
utfall åpnes. Dette er en skåringskomponent. TRAIN-estimering og skår
med historiske data krever separate, eksakte kilde- og planadmisjoner.

TRAIN-referansen er frosset i DATA `M5_PRICE_FACT_AUX0_TRAIN_PERSISTENCE_20261215_001`.
RESULT `d1ec13c3`, forsegling `18034af7` og FINAL `b867e697`
binder alle 354 550 verifiserte originale M5-rader i 2021–2025.
Kjøringen leste bare den innrømmede TRAIN-prisfasiten med eksakt
issue-/kildeindeks og lukkeprishash. Ingen modelloppdatering eller
DEV-/TEST-lesing. Fryst persistens er klar som referanse når en
separat, urørt utviklingskilde kvalifiserer.

Den parede kontrollen på gjenbrukt juni DEV er arkivert i
`M5_PRICE_FACT_AUX0_PERSISTENCE_JUNE_DEV_20261215_001`. FORECAST
`7b10086e` ble verifisert før fasitrollen åpnet. RESULT `14e552ff`
og FINAL `581d29e1` binder alle opprinnelige 6 024 rader. Persistens
ga samlet AUC 0,513023 mot leserens 0,513219. Persistens slo leseren
på samme NLL/Brier samlet og i fire av fem uker. Innen uke og
horisont var AUC 0,517248 mot 0,516776. Kontrollen var frossen og
hadde ingen refit. Den uavhengige kildegrensen over er uendret.

## Prospektiv kilde, oppvarming og første issue

Den eksisterende dataeieren må levere en hashbundet, uforanderlig
kildelinje for historikk, features og mål. Eierskapsbeviset skal
dekke kanonisk instrument, kilde og skjemaversjon, fysisk
medlemskap, lukkede tidsintervaller og filhash. Separat
TEST-vern skal bekrefte disjunkt medlemskap for alle innganger,
også oppvarming, kontekst og målvinduer. Bruk en eksisterende
opaque TEST-kvittering med databasens eier for medlemsbeviset.
En flyttet fil, et annet artefaktnavn eller en ny dato gir
ingen ny lesetillatelse. Det må være mulig å lese bare den
innrømmede, fysisk avgrensede nyttelasten uten å åpne TEST.

Payload for en utstedelse må være registrert som tilgjengelig
innen den frosne mottaksfristen for den valgte kontrakten.
Beviset skal binde faktisk første registrerte komplette
kildeversjon, lukket providerbar, UTC-kildeakse og mottakstid.
Etterregistrering og korrigerte verdier får sin faktiske
tilgjengelighet. Uteblitte og for sene inputrader føres
som manglende utstedelser. M1, GC/MBP og eksterne makrovariabler
forblir utenfor denne native tekniske profilen.

Avstem først de autentiserte metadataene. Bruk kildemanifestet
og et separat TEST-medlemsbevis som dekker de samme fysiske
delene for oppvarming, inputs og utfall. På samme kildeakse
må kilde- og klokkeeier binde eksakte barversjoner, lukketid
og øvre grense for faktisk førstetilgjengelighet, inkludert
klokkeusikkerheten. Featureeierens bevis må dekke
brukbare vinduer på alle fem tidsrammer og 252 sammenhengende
D1-kildeindekser etter oppvarming. Dette er forhåndskontroll
av kilden. Åpning av den avgrensede nyttelasten og måling av
fysisk paritet krever egen kildeadgang.

Kvalifiser de åtte genuine familiene, D1-priskontekst og
observerte vinduer for M5, M15, H1, H4 og D1. Bruk den
eksisterende lukkebarregelen og tekniske readiness-masker,
inkludert sammenhengende kildeindekser, finite vinduer og
kausalt tilgjengelige parametere. Kvalifiser ny akse mot
den eksakte frosne normaliseringen, featurefunksjonen og
inputformatet. Egen kompatibilitetskvittering må vise samme
felt, rekkefølge, enheter og frosne numeriske konstanter.
Ingen ny scaler, nytt indikatoroppsett eller relaksasjon
av gamle akse- og manifestvakter er innrømmet.

Første måned er den første hele UTC-kalendermåneden som
starter etter kildekvalifisering, verifisert oppvarming og
den immutable frysingen beskrevet nedenfor. Det må deretter
bindes fem sammenhengende hele måneder, dato for første
issue og eksklusiv modningsgrense per måned. Kalenderen
publiseres før den første utstedelsen. Tidligste dato står
åpen i kontrollkvitteringen.

### Forespørsel til OANDA om første komplette barversjon

Det aktive V3-manifestet `ca0012e5` binder OANDA v20 practice,
`XAU_USD`, native `M5` og `MBA`. OANDA dokumenterer barstart og
komplettstatus i candlestick-skjemaet. Først observert versjon
og mottakstid trenger et separat bevis fra kilden eller en
samtidig mottakslogg. En eksport av ferdige historiske barer
alene gir ikke dette beviset.
[Barformat](https://developer.oanda.com/rest-live-v20/instrument-df/)

**Til** `api@oanda.com` ([OANDA API support](https://developer.oanda.com/rest-live-v20/introduction/))

**Subject** Historical first-availability metadata for XAU_USD M5 candles

Hello OANDA API Support,

Do you retain an as-published archive or contemporaneous delivery logs
for the native XAU_USD M5 instrument-candles endpoint on the v20 practice
feed? The records of interest are unsmoothed midpoint, bid and ask OHLC
(MBA), the price-event count and the completion flag. We need to identify
the exact first complete version of each candle and when it became
available, including any later corrections as distinct versions.

Could you share the field definitions and available UTC date ranges for
those records? Please clarify whether the time is measured at server
publication or at a receiving system, how the UTC clock is verified,
and what uncertainty or latency bounds are documented. If you can offer
a metadata-only sample, please describe how an exact candle version is
identified, how known gaps are reported, and whether the archive can be
delivered as individually identifiable date partitions with checksums.

For this initial inquiry, documentation and coverage metadata are
sufficient. Please omit prices, account details and credentials.

Thank you.

Ved et positivt svar knytter GX1s datasetteier den konkrete
partisjonslisten til separat TEST-eksklusjon. Featureeieren
attesterer oppvarming og fysisk kompatibilitet på samme akse.

## Modellfrys og avgjørelse

Modellfrys binder eksakt modell-, kode-, koeffisient- og
normaliseringsidentitet per prognosemål, valgt med bare
allerede innrømmet utvikling. Arkivert Newton og genuine
features kan gjenskapes fra de originale 2025-foldene.
Native kan gjenskapes fra det samme grunnlaget, den fryste
2021-encoderen og den ordnede side-readouten. De fire gamle
representasjonsmatrisene kan bare brukes på sine opprinnelige
akser. Provider-D1-armen har egne frosne sidefits og
provider 002-aktivitet. De er referanser for denne
designkvalifiseringen. Ingen modell er valgt med urørte data.

Frys rullende M5/M15/H1/H4/D1-mål på henholdsvis +5, +15,
+60, +240 og +1 440 minutter som eksisterende kortkontroll.
Bruk samme målkontrakter, aktivitets-/sideordning, strenge
modningsregler og støtte for kandidat, fold-fryst prior
og fold-fryst persistens. Neste hele UTC22-provider-D1-bar
er et separat prognosemål med egen komplett HLC-fasit,
referanser og lik vekt per kjent providerbar. Begge
D1-prognosemål beholdes. Denne kontrollen dekker fem
query-punkter. Fullt 5–1 440-minuttersdomene er fortsatt
del av det langsiktige native målet.

Før en kandidat deltar i bekreftelsen, kreves dokumentert
konvergens og samme forhåndsbundne utviklingskriterier.
M5 og M15 har målte gevinster mot prior og persistens på
gjenbrukt DEV. H4 og D1 har ikke stabil retningsrangering.
De frosne arkivene leverer et sammenligningsgrunnlag for
alle fem, med ulike bevisnivåer.

For hver forhåndsvalgt tidsramme må kandidat slå både prior
og persistens på samlet log loss, Brier, AUC og AP for hver
av OPP og NED. Log loss og Brier må begge være bedre i
minst tre av de fem bundne månedene mot hver referanse.
Behold full støtte, kjent QUIET, ukjent aktivitet og ukjent
side i skåringskvitteringen. Kjent aktivitet og side skåres
på sine respektive støtter. Udefinert rangering ved manglende
klasse gir ingen bestått port. Bevar original vekting og
bind avtalte sensitiviteter før første utstedelse. Ingen
ettervalg av tidsramme, månedsvindu, terskel eller kandidat.

### Deterministisk retningsprognose ved utstedelse

Det arkiverte ordnede sidehodet har et eget utstedelsesteg.
Bindingsleseren (`native_m5_frozen_side_issue_bindings_v1`, slettet 29.12.2026)
verifiserer JSON-kvitteringene for Newton-tilstand, varm
featuremodell, ordnet 2025-sidehode og det signerte encoder-
vitnet. Den laster de frosne tallene for prognoseregning
og navngir de opprinnelige artefaktene. Det signerte B256-
vitnet beviser arkivert encoderparitet. Retningskurvens
fysiske ende-til-ende-paritet hører til en egen kontroll.

[Retningsprojeksjonen](../gx1/audit/native_m5_frozen_side_issue_predict_v1.py)
tar tre allerede autoriserte, kausalt avstemte innganger
per issue. Bruk nåtilstand fra den eksisterende FSM-eieren,
2 947 rå kolonner i den varme featuremodellens faste
rekkefølge og 640 ordnede encoderverdier. De 2 947
kolonnene kommer fra den genuine featureprojeksjonens
1 378 snapshot- og 1 569 historikk-kolonner, med frosne
aliasregler. Den ordnede 640-vektoren kan ikke brukes som
erstatning for den varme raden. Begge radaksene må stemme
med issue og kilderad fra tilstandseieren.

For hver tidsramme anvendes de to opprinnelige
standardiseringene. Standardisert input rundes til F32
før F64-produktet, som i arkivskåren. Newton-logiten for
den kausalt observerte fem-TF-koden får summen av varm
residual og ordnet residual. Utdata har fold-fryst prior
og persistens på samme issue-akse. M5, M15, H1 og H4 kan
ha felles QUIET/NED/OPP-utfall. For rullende D1 gir den
frosne kontrasten bare betinget side. Egen provider-D1-
fasit og aktivitetslov må kvalifiseres separat. Ukjent
nåtilstand behandles gjennom de arkiverte tilstandstabellene.
Kjenthet for framtidig aktivitet og side fastsettes ved skåring.

[Retningsskåreren](../gx1/audit/native_m5_prospective_side_score_v1.py)
tar allerede holdte prognoser og autentiserte utfall på
de fem query-punktene. Den avstemmer issue og kilderad,
krever felles +1 440-minuttersmodning strengt før den
eksklusive observasjonsgrensen og bruker de samme
aktivitets- og sidemaskene for alle tre armer. QUIET,
ukjent aktivitet og aktiv med ukjent side er synlige i
støtteregnskapet. Skåreren leser ingen filer og bygger
ingen nye prognoser.

[SIDE-kvitteringen](../gx1/audit/native_m5_prospective_side_issue_receipt_v1.py)
binder eksakte prognoseverdier, frossen fit og hashene for
den varme raden, encoder-raden og de fem kildeversjonene.
Kildens bevis omfatter alle avhengigheter i begge
featureveiene og den kausale nåtilstanden. Samme
klokkegrenser som for vending gjelder. Kvitteringen
krever attesterte kildeversjoner innen kalenderens
mottaksfrist og varig publisering før +5.

[SIDE-månedsskåringen](../gx1/audit/native_m5_prospective_side_month_score_v1.py)
avstemmer alle kvalifiserte slots mot kvitterte utstedelser
og mangler før mållasteren mottar hash for den modne fasiten.
En fullt attestert måned uten utstedelser har null støtte.
UNKNOWN-nåtilstand og de ukjente framtidige utfallene telles
separat. [Femmånedersskåringen](../gx1/audit/native_m5_prospective_side_five_month_score_v1.py)
verifiserer kalender og rapporthash fra hver måned, gjenskaper
skårene og bruker de nøyaktige holdte logitene og maskene
til samlet rangering på tvers av måneder. Rullende D1
beholder sin avgrensning til side.

Dette er verifikasjon av numerisk projeksjon, kvittering
og skåring før eventuell utstedelse. Fysisk input-, encoder-
og prognoseparitet gjenstår. Kildeeier må attestere faktisk
førstetilgjengelighet, TEST-disjunkt medlemskap og komplett
dekning. En egen tillatt plan må binde kilde, klokke, frossen
kandidat og kalender før første utstedelse.

## Kandidat for separat prospektiv vendingsbekreftelse

Bruk samme kilde-, oppvarmings- og utstedelseskrav som ovenfor.
For en fremtidig, særskilt kvalifisert engangsplan er M15 første
bekreftede vending den utviklingskvalifiserte kandidaten fra
`M5_FROZEN_TURN_QUIET_READOUT_20261214_001`. Bind RESULT
`89eb986e04f8fddaba36953233101f5b27f86251200730f3793c0ec4e5c02069`,
FROZEN_FITS `686e86edf47fb36228cd12ea27a7efa6d9fc5421ac39e16c2f25f066ce302b55`
og FINAL `aded854316eb6a7e3491aa6c956c1535b85929e922de8bda15a81ca4bdb98710`.
Dette identifiserer utviklingskandidaten. En utstedelsesplan
krever egen frys med de eksakte 2025-foldkoeffisientene,
normaliseringen, referansehazardene og 2021-encoderen.

Behold M5, M15, H1, H4 og D1 i inngangen og alle 288
horisonter i M15-vendingsskåren. Bruk den kanoniske
førstehendelsen og samme sensur, modenhets- og
UNKNOWN-masker for alle referanser. Prognosen skal
gjenskape den frosne M15-kurven, prioren fra samme modne
prefiks og nåtilstandsreferansen. Første utstedelser er
fortsatt ubundet.

De forhåndsbundne fem månedene må vise gevinst i samlet
log loss og Brier mot begge referanser. Ved +15 minutter
kreves også gevinst i log loss, Brier, AUC og AP for begge
klasser samlet og innen hver kjent startretning, OPP og NED.
Samme krav per måned må bestås i minst tre av fem måneder
mot hver referanse. Rapporter støtte for hver retning,
unike bekreftede hendelser, ledetid og falske varselvinduer
ved den eksisterende 0,50-terskelen. Denne terskelen har
ingen handlingsautoritet. QUIET og de øvrige hodene beholder
sine separate forskningsmål og rapporterte begrensninger.

### Kompatibilitetsbevis før første utstedelse

Frys den opprinnelige V3-normaliseringen, 2021-encoderen
`FINAL1416.pt` (`9c99b843`) og `F1_NORMALIZATION.json`
(`f0c73225`) med deres originale kilde- og aksebinding.
Den nye observerte aksen trenger en separat
kompatibilitetskvittering. Den skal bevise samme
features, trendlinje- og squeeze-konstanter, enheter,
lukketid og maskeorden med faktisk først tilgjengelig
radversjon. Den eksisterende materialiseringen binder
V3 og før-TEST-cutoff. Den eksisterende inputbindingen
krever gammel normaliseringsakse og originalt manifest.
En ny kilde kan først brukes etter eksplisitt kvalifisering
fra den eksisterende feature- og fasiteieren. Dagens
featureeier binder V3 og original akse. Dagens
fasitprojeksjon binder også tape-cutoff til før TEST.
En ny akse trenger derfor én eksplisitt, fysisk avgrenset
kildebinding hos hver eier. Bevar frosne featurekonstanter
og samme FSM, hendelses- og sensurregler. Kildebeviset må
dekke både inputrader og de senere observerte målvinduene.

Den signerte CUDA-kontrollen `403973eb` kvalifiserte
B256 fylt med kopier av den aktuelle raden, med prognose
lest fra første posisjon. Den separate kausale
inputinnhentingen og encoderen matchet bit for bit på
tre arkiverte V3-rader. Ved de to med kjent startretning
matchet alle 288 punktene for kandidat, prior og
nåtilstand. B1 hadde målbare numeriske avvik. Første
utstedelsesplan binder B256-formen og gjenskaper
før-TEST-vitnet med den kvalifiserte kjøreruten. En ny
akse krever kompatibilitetsbevis fra råfeature til kurve.
Når prognosen utstedes, må nåtilstand, bekreftet
startretning og deres kjente masker følge samme kausale
cutoff. Paritetsvitnet leste de fire nåtilstandsfeltene
fra arkivet som også inneholder den modne fasiten. Den
prospektive funksjonen `forecast_issue` henter disse
feltene direkte fra den kausale tilstandsmaskinen
på lukkede barer. Den krever eksakt encoderakse,
kilderad og ATR-klokke ved siste observerte lukking.
To syntetiske fortsettelser med motsatt vendingsutfall
ga bitlike kurver fra prefikset. Ukjent retning gir
ingen kurve. Kalleren må attestere encoderens
faktiske inputversjon for alle fem TF. Den eksisterende
databyggingen har fortsatt før-TEST-kildegrensen.
Kildebeviset og den fysiske paritetskjeden må være
kvalifisert før kalenderen får et første issue.

Råprefikskontrollen `29455067` gjenskapte de 256
signerte januarradene fra den originale V3-kilden. Alle
ni pakkede inputflater, lukkeklokker og eierindekser for
alle fem TF, 2 947 warm-kolonner og alle FSM-maskene
traff bit for bit. Den samme arkiverte normaliserings-
bindingen ble verifisert. Det materialiserte prefikset
slutter ved siste signerte M5-close. Den siste lagrede
radgruppen har 20 senere før-TEST-rader som ble forkastet
før bygging. Dette lar den gamle kilden brukes
som referanse for ny fysisk kompatibilitet. På den nye
aksen må faktisk førstetilgjengelighet, kildeversjon,
uhindret dekning og paritet gjennom frossen numerisk
prognose fortsatt bevises i den kvalifiserte ruten.

## Kjøringsrekkefølge og utdata

Eksisterende policy må binde en konkret engangsscope for
den identifiserte kilden. Etter kildens kvalifisering og
frys publiseres prognosene uforanderlig i utstedelsesrekkefølge.
Hver batch må attestere tilgjengelig inputversjon, original
issue-akse, prognoseutfall og at prognosen var frosset før
tilhørende mål modnet. Koble månedens prognosearkiv til
kildereferanser og terminal. Fasit kan først leses av en
separat, allerede bundet skåringsfase etter eksakt modning.
For M15-vending publiseres kandidat, prior og nåtilstand i
samme pakke. Ta F64-feltene `prefix_prior_logit`,
`own_state_logit` og `logit` fra utstedelsesfunksjonen
i den rekkefølgen. Behold alle 288 horisonter, eksakt
utstedelsesakse og kilderad. Ta med de fire M15-maskene
for kjent aktivitet, aktivitet, kjent startretning og
OPP, samt kanonisk `state_code` som int8. Skåreren
krever at nåtilstanden samsvarer med de kanoniske
feltene ved samme issue. Ukjent startretning har NaN
i alle tre kurver.

Den planlagte skåringsfasen bruker `score_month` i
[gx1/audit/native_m5_prospective_month_score_v1.py](../gx1/audit/native_m5_prospective_month_score_v1.py).
Kjøringsplanen må binde kalender, dekningsbevis og
autentisert utstedelseskvittering uavhengig av de
innsendte prognosebytene. Kvitteringen binder frossen
fit, kildebevis, klokkevitne, komplett pakke og
byteidentitet for hver publisert utstedelse. Månedsfilen
samler de samtidige publiseringskvitteringene per issue.

For hver TF skal kildens bekreftede førstetilgjengelighet
dekke den senest ankomne av de eksakte versjonene som
inngikk i inputen. Den felles v1-klokkekontrollen for
vending og side krever at M5 lukker ved nominelt issue og
at øvre grense for førstetilgjengelighet ligger mellom
lukking og issue. For M5 må denne grensen derfor være lik
nominell lukketid. Selv én nanosekund senere avvises med
`FIRST_SEEN_CUTOFF`. Raden føres som sen input etter v1.
Inputklar, beslutning og publisering har egne
attesterte UTC-intervaller. Publiseringsintervallets øvre
grense må ligge strengt før +5 minutter, første mulige
utfall i 288-punktskurven. Klokkevitnet må bindes til
byteidentiteten etter varig publisering.

V2 har et eget kalenderskjema med `max_input_delay_ns`.
Kalenderen binder fristen før første måned. Den er
et eksplisitt heltall større enn null og mindre enn fem
minutter. Verifiser M5-lukkingen ved nominelt issue og hver
øvrige inputlukking senest der. Hver avhengighet bruker den
første attesterte komplette versjonen før eller ved fristen.
Datakilden må kunne bevise dette for de konsumerte bytene.
Klokkeverifikasjonen sjekker deretter inputklar, beslutning
og varig publisering i den rekkefølgen, med samme strenge
+5-grense. V2-publikasjonen og kvitteringen binder den
forhåndsregistrerte kalenderhashen, de konsumerte
inputversjonene og de eksakte prognosebytene. Månedsinngangen
krever selvstendig autentiserte kilde-, klokke- og
kvitteringshasher før fasiten kan lastes.

Nominell M5-lukking, bar- og målakser, fasit ved `t+h`,
sannsynlighetsarmer og modningsgrense er felles. Faktisk
ledetid regnes fra publisering. Et utfall på første
endepunkt kan tilhøre en bar som allerede er påbegynt
ved faktisk publisering. Femmånedersavgjørelsen binder
alle månedsprodukter til samme kalenderhash. Forsinkelse
kan samvariere med markedsregime. Sammenlign armene på
de samme publiserte radene og kjente utfallene, behold
hele kalendernevneren og skill sen eller manglende
utstedelse fra publisert UNKNOWN og kjent QUIET.

V2 kan teknisk verifisere pakker med positiv mottakstid.
Fysisk kilde- og aksekvalifisering, valgt mottaksfrist og
eksakt admisjon trengs før en virkelig prognose kan
inngå i denne bekreftelsen.

Den frosne kalenderen angir fem sammenhengende UTC-måneder.
Forventede utstedelser kommer fra femminuttersrutenettet
med den kanoniske ukestengingen brukt på barstart. Et issue
er kvalifisert for hele kurven når issue +1 440 minutter
ligger strengt før månedsslutt. Umogne slots er synlige i
månedsregnskapet. Hver kvalifisert slot må forekomme én
gang, enten i prognosepakken eller i det uavhengig
attesterte regnskapet over manglende eller sene inputs
og utstedelser uten publiseringsbevis. En publisert
UNKNOWN-start er en egen tellbar utstedelse. En måned
uten utstedelser beholdes i regnskapet uten skår.

Først etter avstemt dekning, attestert observasjon fram
til den eksklusive månedsgrensen og verifisert
utstedelseskvittering får den avgrensede mållasteren
kalle den bundne målpakken. Mållasteren får hash for det
eksakte målbeviset og må autentisere målidentitet,
kildeobservasjon og TEST-disjunkt medlemskap. Tallkjernen
`score_issued` skårer de holdte F64-logitene med de
kanoniske maskene. Syntetisk kontroll gjenskapte den
eksisterende M15-rapporten etter dekningskontrollen.

Skår én gang per måned. Månedens skåring beholder de
verifiserte +15-radene med de tre eksakte logitene, kjent
startretning, fasit og hendelsesidentitet ved treff. Bevar
disse radene i det lokale, avgrensede bevisarkivet.

Femmånedersavgjørelsen bruker `decide` i
[gx1/audit/native_m5_prospective_five_month_score_v1.py](../gx1/audit/native_m5_prospective_five_month_score_v1.py).
Samleplanen må binde den samme forhåndsregistrerte
kalenderen og fem verifiserte månedsterminaler med sine
rapporthasher. Samlet log loss og Brier over 288 horisonter
bruker kjente par og tapssummer fra månedsrapportene.
Samlet AUC, begge AP-mål og sannsynlighetsskårene ved +15
bruker de kompakte radene på tvers av månedene. Den leser
ingen ny fasit for å gjøre dette. Samme rader gir samlet
deduplisert hendelsesfangst ved den eksisterende terskelen.

Krev strenge gevinster samlet og i minst tre av fem
måneder mot hver referanse etter regelen over. En attestert
måned uten skår teller i grunnlaget. Udefinert rangering
eller lik skår gir ingen gevinst. Krev ingen refit,
skaleringstilpasning eller terskelendring etter frys.
Behold eksisterende capped jobb, engangsclaim og
verifiserte SOURCE-/FINAL-arkiv.

Kostnadsjustert beslutningsverdi kan først undersøkes når
de prediktive kravene består og en egen eksakt policy
tillater offline-skåring. TEST, handel, broker, spending
og promotion forblir stengt.
