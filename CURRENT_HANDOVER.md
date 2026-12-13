# CURRENT HANDOVER — AUX0 TRAIN og matchet juni-DEV fullført

Kun `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
NEXT_RUN_POLICY.json er eneste arbeidsstatus. Root eier policy, launch og Git.
E=/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001.

## Status 13.12.2026

- **Kjørestatus.** 3090 er ledig. Ingen plan er aktiv eller klargjort.
  Treningsportene er stengt, og juli 2026-TEST er forseglet.
- **Resultat.** Den matchede AUX0-kontrollen er ferdig og arkivert.
  Over 6 024 junirader valgte AUX0 UP i 100 % av kjente
  rad–horisont-par. Faktisk UP-andel var 39,30 %. Gjennomsnittlig P(UP) var 56,38 %, pris-NLL
  0,731890 mot 0,708754 for frossen prior og AUC 0,488036 mot
  originalens 0,501299. Det er ingen kvalifisert prisforbedring
  eller dokumentert handelsedge.
- **Neste kontroll.** Forhåndsbind en frossen test på de samme fem
  TRAIN-panelene (batch 0, 923, 1846, 2769 og 3692). Sammenlign
  frossen FINAL med og uten at den lokale session/regime-vekten
  settes til autentisert INITIAL-verdi. Renormaliser øvrige lokale
  vekter proporsjonalt. Mål skift og variasjon i UP-logit,
  pris-NLL og rangering på matchet støtte. Gatevekten i juni
  nådde 98,39 %. Årsaksbidraget er uavklart. Kontrollen trenger
  egen kvalifisering og eksakt engangsadmisjon.
- **Opprydding.** 2 153 filer og 27 tomme mapper er verifisert
  fjernet på Mac, 3090 WSL og Windows C. De slettede filene utgjorde
  59 552 493 logiske byte. Se kvitteringen under opprydding.

## Sist fullførte kontroll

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
økonomi er ubevist. Neste målte mekanisme er session/regime-gaten og
det nesten konstante oppoverskiftet i prislogitene. Bind eventuell
frossen kontroll på forhånd med de samme fem TRAIN-panelene.
Ingen prediktiv modell-/taps-/gate-/terskelrettelse er entydig isolert.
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
