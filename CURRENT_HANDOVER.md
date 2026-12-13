# CURRENT HANDOVER — matchet AUX0-rekkefølgekontroll fullført

Kun `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
NEXT_RUN_POLICY.json er eneste arbeidsstatus. Root eier policy, launch og Git.
E=/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001.

## Status 13.12.2026

Brukeren godkjente én matchet AUX0-kontroll av batchrekkefølgen, raskere
skåring og rekvalifisering av den signerte Codex-tjenesten. Den eksakte
binæren 26.1209.2770.0 bestod de samme signatur-, tjeneste-, tomgangs- og
helvertkontrollene. Windows-boot 35 ble brukt etter signert 200 W-kontroll
og kvalifisert forhåndssjekk. PRE, INTENT og DISPATCH er bevart fra den
opprinnelige omstarten. En tidsavbrutt telemetrisk sjekk og en
kontroll der loggprosessen ble fanget av vertsvakten ble avklart før
admisjon. Verifisert CUDA-, GPU- og kildeidentitet ble brukt ved claim.

`M5_PRICE_FACT_AUX0_ORDER_20261213_001` er COMPLETE og forbrukt. Plan
cd168502, RESULT e8457198, TERMINAL 3b4be860. Lokalt SOURCE 360 verifiserte
medlemmer og FINAL 37 medlemmer, FINAL-kvittering d28db6d2. Alle 3 694
optimizersteg i den bundne, kalenderflettede batchrekkefølgen og alle
15 full10-checkpoints er verifisert. Samme INITIAL, B96, 22 rader i
halen, optimizer og AUX0-mål som kontrollen. 3 762 forwards, null TEST.
Fra claim til resultat gikk det 1 t 58 min 47 s og fra claim til FINAL
1 t 59 min 50 s. Historisk claim til resultat var 4 t 48 min 20 s.
Fem TRAIN-paneler og hele juni brukte 68 ekstra forwards og 36,4 s
på skåring, med gjenbruk av kontrollprognosene og den frosne prioren.

| Pris på 6 024 rader i gjenbrukt juni-DEV | Kronologisk AUX0 | Kalenderflettet AUX0 | Frossen TRAIN-prior |
|---|---:|---:|---:|
| Gjennomsnittlig P(UP) | 56,38 % | 53,58 % | 52,79 % |
| UP-valg på kjent støtte | 100 % | 100 % | 100 % |
| NLL | 0,731890 | 0,714257 | 0,708754 |
| Brier | 0,537773 | 0,520344 | 0,514868 |
| Parvektet UP-AUC | 0,488036 | 0,429518 | 0,500000 |

Fasit var 39,30 % UP på 1 471 494 kjente juniutfall. Alle tre bundne
juni-kriteriene feilet. På de fem TRAIN-panelene falt gjennomsnittlig
`W·h` fra +0,15700 til +0,05681 på 90 831 kjente utfall. Effekten hadde
samme fortegn i hvert panel. Kalenderflettingen dempet nivåskjevheten
i denne matchede kjøringen, mens rangeringen i juni ble svakere.
Resultatet kvalifiserer ingen videre uavhengig kontroll av denne
kandidaten. Retningsfasit og tap er neste forskningsbeslutning. TEST
forblir forseglet og treningsportene stengt.

- **Kjørestatus.** 3090 er ledig. Rekkefølgeplanen er lukket og forbrukt.
  Treningsportene er stengt, og juli 2026-TEST er forseglet.
- **Resultat.** AUX0 valgte UP i 100 % av de 1 471 494 kjente
  juniutfallene også da den lokale session/regime-vekten ble satt til
  autentisert INITIAL, 98,39 → 20,05 %. Faktisk UP var 39,30 %.
  Pris-NLL 0,731890 → 0,731623, mot 0,708754 for den frosne prioren.
  Innen-måned AUC 0,488036 → 0,488806.
- **Årsak.** Gateinngrepet fjernet 0,001478 av det gjennomsnittlige
  oppoverskiftet på 0,144785 logit i juni. Eksplisitt biasendring
  forklarer 0,001249. Etter gateinngrepet bidro finalhodets projeksjon
  av den lærte representasjonen fortsatt med 0,142057. Tilbakestilling
  av begge eksplisitte klasselogit-biasvektorene ga også 100 % UP.
- **Historiske checkpoint-observasjoner.** På de fem samme panelene var originalens
  session/regime-vekt 91,40 % i oktober 2023, før 2024–2025-batchene.
  P(UP) var da 43,63 %, så 55,39 % i juli 2025, 57,37 % i november
  og 56,99 % ved FINAL. FINALs lokale vekt steg til 97,10 % mens
  P(UP) falt fra november. Den nye matchen måler effekten av én
  alternativ rekkefølge. Ingen ny fit er innrømmet.
- **Opprydding.** 2 153 filer og 27 tomme mapper er verifisert
  fjernet på Mac, 3090 WSL og Windows C. De slettede filene utgjorde
  59 552 493 logiske byte. Se kvitteringen under opprydding.

## Sist fullførte kontroll

SESSION_GATE_20261213_003 er COMPLETE/consumed og lokalt fysisk SOURCE-/FINAL-verifisert.
Fem frosne TRAIN-paneler ved batch 0, 923, 1846, 2769 og 3692 og alle 6 024
radene i gjenbrukt juni-DEV. Clamp erstattet kun session/regime-massen radvis
før softmax og bevarte forholdet mellom de øvrige sju lokale
spesialistvektene i samme pool. Original og AUX0 FINAL ble paret på TRAIN.
Juni ble testet på AUX0 FINAL. CPU-replay av urørt AUX0 matchet de arkiverte
GPU-valgene 1 471 494/1 471 494. Maks absolutt UP-logitavvik var 4,18e−7.
224 forwards, 21 432 forwardrader, null optimizeroppdateringer, null TEST.
RESULT a7c8c3ab, TRAIN_EVIDENCE ee754512, TERMINAL dcd078f0, lokalt
SOURCE 352 medlemmer og FINAL 4 medlemmer (kvittering 7d629bbb).
RESULT publiseres etter kilde-, policy- og inputkontroll. TERMINAL gjentar
ikke et eget kildefelt. 002 ble stanset under INITIAL-deserialisering
før første forward etter at mulig CUDA-initialisering i den gjenbrukte
restore-funksjonen ble oppdaget. Arkivert, forbrukt og aldri relansert.
001 var et forberedende utkast uten admisjon.

På TRAIN-panelene ga AUX0 100 % UP før og etter clamp (98,67 → 24,19 %
gatevekt). Pris-NLL 0,598005 → 0,598390 og parvektet AUC innen panelene
0,547040 → 0,544280. Original valgte UP 99,37 → 99,58 % og hadde
parvektet AUC innen panelene på 0,594165 → 0,629058. Panelene har 85,82 % faktisk UP og 480 unike
issues. Resultatene beskriver disse faste radene, med sterkt overlappende
horisonter. Originalens forbedrede panelrangering har ingen senere
bekreftelse og retter ikke skjevheten.

Juni-logitdekomponeringen summerer til oppoverskiftet fra INITIAL.
Den lærte FINAL-vektmatrisen projisert på INITIAL-representasjonen gir
−0,015249. Endringen i representasjonen som står igjen etter clamp
gir +0,157306. Sammen gir de +0,142057. Gateeffekten er +0,001478
og den direkte biasendringen +0,001249. Gjenstående projeksjon har
median radstandardavvik 0,00636 per horisont. Lokal masse og et
effektivt nesten konstant oppoverskift er målt, mens fordelingen på
parallelle representasjonsruter og effekten av selve rekkefølgen er ubevist.

Faktisk UP-andel i TRAIN steg fra 50,26 % i 2021–2023 (52 476 650
kjente par) til 56,61 % i 2024–2025 (35 006 015). Desember 2025 samlet
var 54,07 % UP. Batch 3692 fra 31. desember var 31,34 % faktisk UP.
Originalen valgte UP på 96,94 % av det panelet allerede ved november-
checkpointet og ved FINAL. Gatevekten over alle fem paneler var
72,60 → 91,40 → 85,92 → 91,35 → 97,10 % ved 256, 2048, 3328, 3584
og FINAL, mot P(UP) 51,63 → 43,63 → 55,39 → 57,37 → 56,99 %.
Dette avgrenser tidspunktet for oppoverskiftet gjennom én kronologisk
passering på 3 694 steg. Det isolerer ikke rekkefølgen fra senere
oppdateringer på et endret markedsgrunnlag.

## Forrige matchede kontroll

Bruker12.12 bestilte den matchede kontrollen med
`auxiliary_loss_weight=0.0` og samme INITIAL, seed, data, arkitektur,
prisgradientfaktor og kronologiske B96-pass. Metode og beslutningsregel
står i [NATIVE_LEARNING.md](docs/NATIVE_LEARNING.md). SCI005 TRAIN er
fullført og arkivert. Den separate frosne sammenligningen av begge
FINAL på de samme 6 024 juni-DEV-radene er også fullført. Alle
treningsflagg er stengt.

Juni-DEV 001 er FAILED_CONSUMED_NO_RELAUNCH. Den stoppet før første
forward og før oppdatering ved gjenoppretting av en modellbuffer registrert
med `persistent=False`. Checkpointet inneholder derfor ikke
`backbone.entry_signal_projection_idx`. Null TEST-rader. SOURCE og
feilterminalens FINAL-arkiv er verifisert lokalt (395 og 15 medlemmer).
Bufferavstemmingen er rettet. Begge autentiserte FINAL besto full10
på CPU med null forwards før separat engangsadmisjon. Juni 002 er
COMPLETE_REVIEWED_FINAL_VERIFIED, RESULT 477d6baa og arkiv 62/62.
Begge modeller ble skåret på 6 024 rader, 126 forwards, null updates.

Juni-DEV ga 98,9930 → 100 % UP-valg mot 39,2986 % faktisk UP.
NLL 0,735591 → 0,731890 mot 0,708754 for begge referanser. AUC
0,501299 → 0,488036. Lokal session/regime-vekt 95,90 → 98,39 %.
Ingen kvalifisert prisforbedring. Full støtte og fem TF står i
[matchet AUX0-rapport](docs/PRICE_FACT_AUX0_CONTROL_20261213.md).

AUX0 WARM001 er COMPLETE og fysisk SOURCE/FINAL-verifisert. Fersk seedet
fabrikk matchet autentisert INITIAL. To updates, tre forwards, 214 rader.
Direkte aux-output- og aux-parametergradienter var frakoblet. Delt
prisgradient L2 var 0,003399616 etter hodeoppdatering. Første steg
viste prishead-gradient og eksakt null datagradient i backbone.

AUX0 COLD001 er claimet og feilet etter checkpoint-load. Ingen restore,
forward eller update. Vakten for optimizer-state krevde state for alle
readouts. AUX0s prishead-parametre bygges med state mens rene
hjelpeparametre er utelatt av AdamW. COLD001 TERMINAL er bevart.
COLD002 brukte WARM001s autentiserte produsent-trajectory og en
avgrenset restore-rettelse.

Restore-rettelsen er pushet på 6792d89e0. COLD002 er COMPLETE,
med WARM001 som autentisert produsent og COLD001 bevart som forbrukt feil.
Etter verifisert Windows-boot 30 bestod original vertsvakt da AppXSvc og
ClipSVC opphørte. COLD002 restaurerte én gang, gjorde én oppdatering på
22 rader og matchet WARM001 bitidentisk på full10 og tilstanden utenfor
treningen. SOURCE og FINAL er verifisert fysisk. COLD003 ble avsatt uten
admisjon eller ny omstart. Ingen forseglet TEST ble brukt.

SCI001 stanset før CLAIM ved Windows-interop i det frakoblede WSL-skallet.
Kjøreplanen er lukket med kode 1, 0 claims, 0 modelloppdateringer og 0 TEST.
Originale SOURCE-, omstarts- og prosesskvitteringer er bevart. SCI002
stanset før omstarts-INTENT da lisensieringstjenesten sppsvc dukket opp
ved fersk helvertkontroll. Ingen omstartskommando eller treningsplan ble
utstedt i SCI002. SCI003 fikk godkjent Windows-boot 32 og plan, og stanset
før admisjon ved uportabel Linux-sti i den fysiske Mac-verifiseringen.
Ingen modell, data eller optimizer ble åpnet. SCI004 hadde bestått
kildekvalifisering og fysisk boot 33. Mac-kopien ble stanset før
SOURCE-kvittering, og planen er lukket før admisjon. Brukeren har
godkjent verifisert arkivering på 3090s eksisterende disk. SCI005
er COMPLETE_REVIEWED_FINAL_VERIFIED og forbrukt. Én passering med
354 550 TRAIN-rader, 3 694 oppdateringer og 7 388 forwards inkludert
frossen skåring. RESULT ee1ca617, FINAL da155b42, lokalt arkiv 59/59
verifisert. TEST ble ikke brukt.

AUX0 valgte UP for alle 87 482 665 kjente rad–horisont-par, opp fra
99,3438 %. Pris-NLL 0,696956 og Brier 0,501706, mot henholdsvis
0,693725 og 0,498531 for frossen TRAIN-prior. Innen-måned AUC falt
fra 0,527066 til 0,520256. Session/regime-vekten økte fra 97,10 % til
98,67 % på de samme fem lokale panelene. TRAIN-kriteriene for en
kvalifisert prisforbedring feilet.

## Gjort

Bruker12.12: «Ja, fiks alt dette. Lag deg et mål». Den avgrensede sensor-
rettelsen og diagnosen er fullført. Det langsiktige GX1-forskningsmålet er
fortsatt uoppnådd. Detaljer: docs/SENSOR_FIX_REVIEW_20261212.md og femsiders
PDF på Mac GX1_BACKUP/GX1_SENSOR_20261212 (SHA9ee3b1a5).

Stale policy-/training_campaign-felt og aktivt7250-systemkart er avstemt med
faktisk fullført SCI. Full-256 future-perturb dekker nå alle fem TF:5/5PASS,
26,95s; original M5-fixture er bevart. Nativefeatureprovider er eksplisitt
bundet som original numerisk eier (45/45 uendret).219 diagnostikkcaser PASS.

SMC6-eierskap er avklart i docs/SMC_ALIAS_OWNERSHIP_REVIEW_20261212.md.
Dagens partisjons-/kontekstalias-kontrakt brytes ikke. MTF→structure er en
semantisk begrunnet, uanvendt designkandidat; edgeårsak/gevinst er ikke målt.
Original ruting beholdt. Anvendelse krever ny identitetskjede og egen INITIAL.

Original SCI_20261211_001 er COMPLETE/consumed, fysisk FINAL/Mac-verifisert:
PLANb4a8b500, kilde50c3f4241a7126b05b708f40392b26ca8088f6ea,
RESULT6b8bd952/TERMINAL5912a381.354550TRAIN/3694updates/7388forwards,
15full10checkpoints, TRAIN_FINAL16arrays. Ingen skipped updates; gradientmaks
0,33152<clip1; observert globalM nøyaktig743949693. FINAL59:a6862902/7d5c9dfa.
INITIAL1d5d3308/aksept23f59ce6, DATA001 og egne WARM/COLD er kvalifisert,
COMPLETE/consumed og bevares med original produsent-/forbrukeridentitet.

Full TRAIN-prisaccuracy52,8206% mot alltidUP52,7982%;99,3438%valgUP og
alleUP fra180..1440min. NLL0,697515 mot0,693725 og Brier0,502243 mot0,498531
feiler. Original replay/rank11bc6d1e/e8865a49 og867witnessceller stemmer;
UP-logit-AUC0,511945–0,521569 påalle288lead. Ingen bevist handelsedge.

Kalender/QUIET001 er COMPLETE/consumed og fysisk FINAL/Mac-verifisert:
REPORT99145ab2/receiptc1ff678d, FINALf0741f64/3ef53c0c.349aktuelle/343original-
eiere uendret,0NN/fit/TEST. InnenmånedUP-AUC0,513878–0,535694(parvektet),
alle288lead og beggeprisklasser i60måneder; positive måneder39–56/60.
QUIET-NLL/Brier bedres mot beggepriorer påalle5×288lead; hardrecall nær0,
13D1lead manglerQUIET, og kortpersistens vinner enkelte høyereTFlead.
Runtimefasen629,394s; cgrouppeak4GiB/max6695/OOM0: ingen komfortabelmargin.
Fulltreview363e2c62/txt ec90ed5b bevarer støtte og unntak.

Diagnose001 feilet etter1load, førrestore/NN/VJP. Effektive seed-flagg var
feilaktig sendt til runtime-metadata-validatoren. Feilen og FINAL15
0e8428a1/e4985702 er bevart;001 er forbrukt og sperret, aldri relansering.
Minste rettelse beholder autentisert metadata-proof og effektive flagg separat.
Schema, sikkerhetsvakter og ONLINE-modell/provider/loss er uendret.

Separat diagnose002 er COMPLETE/consumed og fysisk SOURCE/FINAL/Mac-verifisert.
PLANc5b61fbf/Qa3e47ab5, kilde1283ca47f39e9c81ae98d24846338a85ee2a98ad.
RESULT576ac591/TERMINALc7831877/GRADIENTf8f96415.3loads/restores,
15forwards/1440rader/45VJP,0updates/fit/TEST. Alle348kildeeiere, policy og
inputbookends bestod; full10/RNG/modus bevart. Runtime268,822s.
SOURCE3888440c253/689d02d9, FINAL2008892eab/e6a352e2. Innrømmede
policybytes80905045 separat bevart før lukking. Reviewbundle10:
b01dd350/46bf734b, med tre uavhengige reviewer og PDF.

## Målt læringsforløp og begrensning

Samme fem B96-paneler: P_UP51,6332→43,6283→56,9914%; FINAL99,3659%valgUP.
Panel923(tidligere sett ved2048) bedres, så svekkes NLL0,754611→0,623516→
0,752359; alle126støttedelead får dårligere NLL/Brier/MSE fra2048tilFINAL.
Mye rangering beholdes og andre paneler henter seg inn. Universell monoton
glemsel er ikke vist.480issues er0,13538%TRAIN, med85,8154%UP; samlet positiv
panelskår opphever ikke full TRAINs negative hovedpris. Ingen uavhengig OOF.

HjelpegradientL2>pris13/15 og cosine<0 i8/15. To tidlige paneler har råsum
motprisgradient, ingenFINAL. Eval-VJP er ikke historisk AdamW-oppdatering.
Eksplisitt biasendring alene er for liten for observert oppoverskift; W*h må
bidra, men kan være nær konstant. Ingen bevist nyttig mønstergjenkjenning.
Alle1320ruter har positive activations og3960komponent-VJP-er positivL2;
ingen hel død/frakoblet familie/TF målt. Lokal post-attention sessiontoken-
softmax72,60→91,40→97,10%; det er ikke hele modellens kalenderandel eller
featureimportance. Alle fem TF og parallelle grener har gradientkontakt.

## Ikke gjort, hindring og neste steg

Ingen ny fit er innrømmet. Primærprisedge, senere generalisering og
økonomi er ubevist. Den frosne kontrollen lokaliserer AUX0s oppoverskift til projeksjonen av
den lærte representasjonen som består etter lokal gateendring. Ingen
prediktiv modell-/taps-/gate-/terskelrettelse er entydig isolert.
En eventuell ny rekkefølgekontroll må endre bare rekkefølgen på intakte
batcher, med forhåndsbundet beslutningsregel og egen kvalifisert admisjon.
Én kronologisk passering beviser ikke konvergens eller kapasitetsgrense.
Fremtidig metodekontroll må isolere én konkret mekanisme med matchet,
forhåndsbundet scope; ny ONLINE-funksjon trenger egen INITIAL og enhver nyfit
sin egen eksakte kilde-/tekniske kvalifisering og admisjon. Ingen automatisk
forsøksserie, ny tapsvekt, kalibrator, checkpoint-/seed-/horisontvinner.

Alle genuine8familier/5TF er bevart.17869manglende strictTRAIN-slotter finnes
også i originalresponsene; full historisk kalender/asof/first-vintage UNKNOWN.
EXACT_ZERO, QUIET/FLAT og UNKNOWN skilles. M1 forbudt; GC/MBP/57eksterne
makro utsettes. Juni2026 er gjenbruktDEV; TEST fra2026-07-01 forseglet.
Ingen live/paper, broker/ordre, spending eller promotion. Ingen fast tapsgrense
eller maksimal holdetid; beregningshorisont er ingen handelsregel.
Første telemetry-timeoutårsak UNKNOWN; signert2squery/preflight bestod senere
uten konfigurasjonsendring eller svekkelse av vakt. Ingen driftstiltak behøves.

## Oppryddingsgrense og drift

13.12 verifiserte vi ytterligere 2 153 slettede filer på 59 552 493
logiske byte og 27 tomme mapper. WSL 2 094 filer (inkludert 2 080
regenererbare cacher og ti ubrukte COLD003-utkast), Windows C to
duplikater og Mac 57 filer. Retention-eieren bekreftet DELETE_COMPLETE
for utkastene etter full prosessinnsyn. Første forsøk stanset før staging.
Kvittering i `/home/andre2/GX1_RUNS/GX1_CLEANUP_20261213_002/CLEANUP_SUMMARY.json`.

Opprydding verifisert:251,164116610GB logiske filer på3090,68,497764751GB
påMac og9,927538353GB WindowsC. Ikke lik målt fysisk friøkning.
Retention004 DELETE_COMPLETE d9978f6c/originaleb63903e,30619filer/1006mapper,
174547651438logiskeB; målt friøkning145239592960B. Tre/karantene er borte.
Ti linkedworktrees fjernet. Alle238 kandidater og180 komponenter uten aktive
innkommende referanser er borte (indeks9669cd37). Gjenværende15kallested/
93testkomponenter har levende eiere eller trenger konkret vurdering; ingen
flere slettinger er bevist trygge. DATA/RUNS ryddes bare via retentioneieren.
Bevar GX1_ENGINE/.git (CURRENTs fellesGit), SOURCE_DESIGNf4addbf1,
originalMacSOURCE7,79MB, seks andre aktiveSOURCE-par, sourcegapFINAL/produsent,
controller45da, aktive tmpkilderbc07/e64 og alle originalkvitteringer.

Én tung CURRENT-jobb gjennom cappedrunner med alle maskinvarevakter.
Ingen kilde/policy/HEAD-endring under fryst kjøring. Stabil langjobb sjekkes
15–30min eller sjeldnere. Korte jobber avventes til faktisk terminal, ingen
fast15minpause. Oppstartstjenester må avslutte ordinært; ikke whitelist/stopp
vakter. Mål konkrete blokkere i fersk helvertinventar, ikke blind25minventing.
Hold SSH-forbindelsen til WSL åpen i forgrunnen under kjøring.
SOURCE og FINAL for nye kjøringer arkiveres og verifiseres lokalt på 3090. Stående pushautorisasjon
gjelder ferdig kode/docs/interne stier/aggregerte bevis; aldri rådata/vekter/secrets.
