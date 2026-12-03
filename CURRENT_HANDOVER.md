# CURRENT HANDOVER — GX1, 03.12.2026

NEXT_RUN_POLICY.json er eneste arbeidsstatus. Toppfeltene/current_work speiler
current_work.direction_low_adverse_work. Faktiske prosesser, eksakt TERMINAL og
hashbundne kvitteringer overstyrer prosa. Denne filen gir ingen launchautoritet.

## Overtakelse og aktivt mål

Kun /home/andre2/src/GX1_CURRENT, branch work/gx1-current. Mac/andre worktrees er
lagring. Start med git branch --show-current, git log -5, GX1_RULES.md og
bash scripts/gx1_handover.sh --check. Les aktuelle status/current_stage/next_action/
active_plan/native_paired_contrast_candidate/runtime_maintenance i aktiv eier.
Gamle kvitteringer åpnes bare for konkret avvik eller nødvendig ny port.

Brukerens mål: meningsfulle OPP/NED-bevegelser med liten konservativ preMFE-MAE,
fra minutter til timer/dager, som grunnlag for senere handler. Støy/lite retning
er ikke målmuligheter; ingen gjettede terskler/nyttevekter eller SCORE-utvalg.
Goal01a23a8f-9fcd-7702-a730-f73fb275203a er aktivt, ikke oppnådd.

Status: `DIRECTION_LOW_ADVERSE_REVERSE_BATCH_SOURCE_QUALIFIED_PLAN_NEXT`.
SCI003 er COMPLETE/konsumert/fysiskSOURCE+FINAL, uavhengig JSON-review PASS;
kandidaten er IKKE kvalifisert. CPU-diagnosen COMPLETE/konsumert; ingen aktivjobb/plan, alle6
treningsflagg false. Egen data/statistikk/modell/INITIAL/gradient/full10cold er
teknisk kvalifisert; denne faste H1-fit viste ikke bedreprognoser/lavMAE-edge.
33 utrackede configs/research/NATIVE_TA_OOF_* beholdes urørt. --check er kun
observasjon. Konsumerte OOF/12punkt/SIDE/readout/data/INITIAL/SCI-planer
relanseres aldri. CachedFIT-diagnosen er ferdig/fysiskFINAL/review PASS.
Neste er én helbatch-rekkefølgetest; ny variantkilde kvalifisert,
ingen ny fit/plan innrømmet.

## Målt vitenskapelig grunnlag

SCI002 fullnative H1q90 SIDE er COMPLETE/konsumert/fysisk SOURCE+FINAL:270
updates/to passer på12927kjente FIT-rader. Hele RAW9/native M5/MTF-historien,
åtte familier/fem TF/fire D1-felt var i modellkonsum. Tidlige lokale nullgradienter
var bootstrap; alle åtte har senere datagradienthistorikk. Dette isolerte ikke
historie fra arkitektur og gir ingen generell kapasitetsdom.

Samme13203kjente SCORE-SIDE: NLL0,690279 mot prior0,693472/TCN0,690685;
AUC0,532165 motTCN0,536059. Episodevekting påsamme9579issues reverserte
priorgevinsten til+0,002941NLL. Samme68290kjente H1-baner: nativeMFE13,470138bps/
MAEupper5,982630 motTCN13,610809/5,929029, alltidOPP13,359309/6,028833 og
alltidNED13,555012/5,927563. Native slo ikke fem kontroller på MAE-snitt/p90/p99.

ACTxSIDE-readout er konsumert:18ikke-tomme av20faste0,05bøtter, ingen bøtte
slo alle5kontroller+begge naive på begge MFE-/MAE-middel. Ingen terskel valgt.
4839treffgrupper/8645bøttemedlemskap og890episoder/3946medlemskap er avhengige.

Paired-mean-readout er konsumert: original lineær35MSE+40BCE fire-landmark-
prognose hadde70881DOWN/0UP/0uavklart/0manglende under streng prognosebasert
MFE-/MAEupper-vektorrekkefølge, lik egne FIT-midler. Påsamme68290kjente baner
var MFE/upperMAE-kontrast-MSE-gevinsten mot FIT-middel bare0,040023%/0,032074%,
AUC0,502113/0,509016. Felles halvsum var bedre predikert enn relativ retning.
Ingen årsak, tapsfortynning, kapasitetstak eller lav-MAE-edge ble bevist.
SammevalgtDOWN-prisbane er alltidNED; ingen tosidig trendfangst bevist.
Detaljer/eksakte refs i scientific_comparative_review, ACT_SIDE_comparative_review
og paired_mean_comparative_review. Ingen flere generiske outputløkker nå.

## Ny kandidat og ferdig kvalifisering

Hypotese: egen fullnative to-middel-funksjon kan lære mer nyttig opp/ned-asymmetri.
Den faste H1/2pass-testen kvalifiserte ikke varianten. To signerte H1-ATR-midler:
D_MFE=MFE_UP−MFE_DOWN (original15−18),
D_upperMAE=preMFE-MAEupper_UP−DOWN (17−20). Negativ MAE-kontrast er lovlig
forskjell mellom ikke-negative bounds, ikke negativ rå MAE/risikokvantil.
Ingen utility, klassekvote, klipping, epsilon eller støy-/MAE-terskel.

NATIVE_RELATIVE_PATH_FIT_DATA_20261203_001 er COMPLETE/konsumert/fysiskFINAL:
hele70579FIT-aksen,67901kjente/2678UNKNOWN, streng moden H1 før2022-01-01,
seks originalkoordinaters verdier/masker/tilgjengelighet eksakt kontrollert.
Egne F64-middel/RMS=sqrt(mean(D²)) ble fit én gang, ikke marginal-RMS-gjetting:
D_MFE−0,03283978064390064 /0,9111291711954399;
D_upperMAE0,008459943614538473 /0,37739169465347644.
UNKNOWN beholdes NaN/false/−1. Ingen inputnormaliseringsrefit/SCORE/NN.
Refs ligger i qualified_data_outputs/data_qualification_review/first_executable_qualification.

Modellkilde og kun INITIAL-worker er kvalifisert påf74a4d1fe:192 fokuserte
PASS (modell84/worker104/direkte checkpoint4), seks syntaksfiler/stale-added-paths/
diff-check PASS,230kildefiler, uavhengige avgrensede kildegjennomganger PASS.
Modelleier native_m5_conditional_direction_v1.py har egen navngitt kontrakt/
NativeRelativePathMeanModel/factory/F64 maskedMSE. Gammel SIDE+datakode bytebevart.
Ny readout på M5fusedhidden[:,0], nullvekter/bias i egne F32-kodede FIT-midler,
egen modellidentitet/statbuffers/strictrestore. Hele RAW9 normaliseres én gang
med gammel full70579normalisering; ikke refit på67901. Alle8familier/5TF/4D1 og
positiv trainable-rootliste beholdes; gamle hoder/Exit fryst. Loss er pertargets
F64 kjente MSE/egenpositiveRMS², likt aritmetisk middel; ukjente indekseres ut,
null støtte har udefinert meanloss. Ingen logits/fit_class_prior-aliaser.
Worker native_m5_full_direction_study_v1.py bruker eksplisitt
model_function=native_relative_path_mean med eksisterende CUDA-qualification-
livsløp/alle vakter. Gammel inspect/run har kun liten dispatch. Delt checkpoint-
publisering fikk konkret regel20-rettelse: strict serialisert stateSHA før
endelig fsync/atomisk no-replace, eksisterende RNG-vakt etterpå bevart.

## Egen INITIAL er målt og kvalifisert

NATIVE_FULL_DIRECTION_CUDA_INITIAL_20261203_003 er COMPLETE/konsumert:
280,476919s, setup15,860668s;1ferskmodell/736forwards/70579rader/B96/tail19.
67901kjente/2678UNKNOWN; null optimizer/backward/statfit/inputnormrefit/SCORE/TEST.
Alle ekte[B,2]outputs er bitidentiske egne F32-midler. Modell/RNG/613modi/frosne
parametre uendret; egenPT strict førpublisering/diskreadback/restore PASS.
PeakCUDAallocated378057728/reserved501219328bytes, peakRSS3005894656bytes.
Kilde/policy/input/boot/IO-vakter PASS. Fersk egen INITIAL er referanse, aldri
startvekter til science. Gamle kvalifiserings-/treningsvekter lastes ikke.

Normalisert F64 prognose-MSE0,9987009059544383/0,9994974835763036,
equalmean0,9990991947653709; råATR²-MSE0,8290779154105508/0,1423529205474614.
Dette er konstante før-læring-prognoser, ikke markeds-MAE/retning/edge.
Uavhengig Mac-dekode av egne70579x2outputs bekrefter middel/valid/aksebytehash;
frossen momentformel-residual0/−8,88e−16 uten nytt datafit/terskel. JSON-reviewPASS.
SOURCE263medlemmer; fysisk FINAL V00223medlemmer/38852999bytes. V002 bevarer fire
originale native preflight/actual STDIO+GUARD-logger med eksaktplan/PASS/exit0.
Original19medlemmers FINAL V001 beholdes; ingen modellkjøring ble gjentatt.
Første preflight stoppet førCLAIM ved telemetry-timeout, uendret signert helper
og én no-claim recheck PASS. Review i initial_qualification_review; eksakte
PLAN/CLAIM/RESULT/TERMINAL/prediksjon/factory/PT/backuprefs i initial_qualification.

## Egen gradient/warm/cold er målt og kvalifisert

Mekanikkkildenf3c1e210d er kvalifisert:268fokusertePASS(worker119/vakt149),
fire syntaksfiler/stale-added-paths/diffcheckPASS,230kildefiler; uendrede84modell-
og4checkpointkontroller gjenbrukt. Uavhengig kildegjennomgangPASS. Gammel SIDE/
INITIAL/datanumerikk og generiske checkpoint/restore-eiere bevart. Egne capgrenser
125/29rader gjelder kun eksakt native_relative_path_mean; gamle SIDE159/63 og
alle maskinvare/CLI/policy/shellvakter uendret. Historisk tre-filers bytebevis
reverserer kun2eksakte nye countblokker før uendret strictbyteequality.

WARM003 er COMPLETE på34,450100545s (setup16,238174270s):1freshmodell som matchet
egenINITIAL-factory bitidentisk, aldri INITIAL/oldSIDE-vekter lastet.2NN/2updates/
2backwards/125rader i ekte96+29batcher fra67901kjentakse/708batcher/order[0,707].
Encoderdata-gradientL2=0 ved nullhodebootstrap og0,02815080084997001 i neste steg;
fryste parametre/modi uendret. Én separat loss-only autograd.grad/2rader på ekte
kjent+UNKNOWN-mål/freeF32egnemidler ga2kjenteikke-nullgradienter(L2=1,8039306975)
og2UNKNOWNeksakt0; modell/RNG uendret, null ekstraNNforward. Dette er direkte
tapsgradientbevis, ikke modellprognose ved alle ukjente features eller merverdi.
2egne checkpoints med strictdiskreadback. SOURCE273medlemmer/FINAL23medlemmer/
112933865bytes fysisk verifisert. WARMreview ligger i mechanics_qualification.WARM_review.

COLD003 er COMPLETE på31,903675524s (setup15,976778017s):egen ny prosess lastet
bare egen WARM-CURSOR001 og gjorde1NN/1replayupdate/29rader.1CPload+modelrestore+
write+readback, ingen ny LOSSprobe/statfit/normaliseringsrefit/SCORE/TEST.
Restoredcursor1 matcher alle10opprinnelige bevis. Replayedcursor2 matcher WARM-
REFERENCEcursor2 på alle10:trajectory/position/model_state/optimizer_state/
scheduler_state/rng_state/training/optimizer_parameter_names/steps/scores, pluss
outside/fryste tilstander/modi. Ekte neste2middel-prognose og validmask-SHA inngår
i step/full10; meanSHA5dd08ca3ec58fe07e51e94d0fad13e83797e8508e502aba9133545ee88b5a910.
Nyprosess/stoppetforelder kontrollert. SOURCE276medlemmer/FINAL20medlemmer/
77600685bytes fysisk verifisert. Warmpeakreserved9816768512bytes/cold3198156800.
Kilde/policy/input/boot/IO-vakter PASS; alle4nativeSTDIO+GUARD-logger fra hverjobb
fysisk bevart med eksaktplan/preflightPASS/exit0/terminal. Originaler beholdes.

Uavhengig JSON-review gjenoppbygde7JSON-adresserbare full10komponenter fraWARM;
3tensorkomponenter ble ikke separatdekodet av reviewer. EkteCOLDstrictrestore/
diskreadback/nestesteg validerte hele10. UavhengigMac-FINALmetadatareadback og
alle10hashsammenlikning PASS. Acceptance
NATIVE_MEAN_INITIAL_WARM_COLD_ACCEPTANCE_001.json SHA
2e0d33d0ddfffe9eb4121788e16658355e1b2217ee8b97342341c726480d3341.
Eksakte PLAN/CLAIM/RESULT/TERMINAL/CP/backuprefs ligger i acceptance/jobs og
native_paired_contrast_candidate.mechanics_qualification. Begge engangsporter er
lukket1claim/1complete/0remaining. Dette kvalifiserer mekanikk, ikke læring,
generalisering eller edge. Ulike96-/29batchloss er ikke en læringskurve.

## Fast H1-vitenskapelig test er ferdig, kandidaten ikke kvalifisert

SCI003 på1fa86db91 er COMPLETE på2878,435050s, fersk egenfactory bitidentisk
INITIAL; ingen kvalifiseringsvekter lastet. Eksakte1416updates/3627forwards/
347841rader,6checkpoint/readbacks ved256/512/768/1024/1280/1416. FullFIT70579/
67901kjente før og etter708/1416; SCORE70881/68290kjente/2591UNKNOWN én gang.
Alle8familier/5TF/4D1/RAW9, én gammel fullFITnormalisering, ingen ny statfit.
Kilde/policy/input/boot/IO-vakter PASS. PeakCUDAreserved9869197312/RSS3620192256
bytes; GPU63C/minne72C/CPU48C. FerdigGPU idleP8/25,43W/200W/79MiB, ingen holder.
402fokuserte PASS(worker126/pure115/vakt161), uendretmodell84/checkpoint4 gjenbrukt.
Metadata-only230eiere/alle gamleSOURCE+FINAL/kildesyntaks/stalepaths/diffcheck PASS.
SourceQUAL/metadatarefs i scientific_source_qualification/scientific_source_metadata.
Første preflight telemetrytimeout førCLAIM; uendret signert2s-helper healthPASS og
én noCLAIMrecheckPASS. SOURCE402medlemmer, fysiskFINAL bevart med6checkpoint,
alle6originale native preflight/actualSTDIO+GUARD-logger oginnrømmetpolicy.
FINALarchive537084126bytes; refs i scientific_trial. Konsumert engangsplan.

FullFIT normalisert equalMSE: INITIAL0,999099194765, pass1 1,001594719878,
pass2 1,000676879448 (+0,157911% motINITIAL). Senere samme68290known/valid:
egen0,976797432454 mot egneTRAIN-midler0,975252083244 (+0,158456%) ogfrossen
primary0,974901913737 (+0,194432%). Egen signAUC D_MFE0,501543/D_MAE0,506675;
primary0,502113/0,509016. Prognosefeil er ikke faktisk markeds-MAE.

Forecast-only UP39341(37893kjent/1448UNKNOWN), DOWN24796(23903/893),
unresolved6744(6494/250), unavailable0; hele70881partisjon. Tosidige tellinger
beviser ikke nyttig retning. På UP-kohorten er valgtUP MFE/MAEupper
12,105191/5,469467bps motalltidDOWN12,172373/5,391593; også alle6kontroller
bedre påbegge gjennomsnitt. På DOWN-kohorten er valgtDOWN15,490425/6,657589 mot
alltidUP15,208023/6,767324, men TCN15,502165/6,645181 oglinear er bedre påbegge
means. MAEtails blandet. Avhengig episode-/firsthit-vekting skifter noen
sammenlikninger og bruker mindre kohorter; ingen robust fullakse/Entry-edge.
Ingen pooling/rekomponerte kvantiler/nytte-/MAE-/støyterskel/SCORE-utvalg.
Uavhengig JSON-review av hash/støtte/naivbaner/6kontroller/valgtepekere PASS;
reviewer dekodet ingen payload/modell. Presis H1/2pass-konklusjon, ingen generell
dom over nativekapasitet/andre tidsrammer. Økonomi/fills fortsatt UNKNOWN.
Detaljer NATIVE_MEAN_SCI003_COMPARATIVE_REVIEW_001.json, refs i eierpolicy.

## CachedFIT-mangelen er nå målt uten ny modellkjøring

NATIVE_RELATIVE_PATH_FIT_DIAGNOSTIC_20261203_001 er COMPLETE/konsumert på0,168510s:
3cachedNPZ,70579full/67901kjent/2678UNKNOWN,141158cachedforecast-rader/2pass.
NullNN/modell/optimizer/backward/ny statfit/featuregather/SCORE/TEST. Kilde/policy/
input/IO-vakter PASS, fysiskSOURCE+FINAL verifisert. 268fokusertePASS(worker129/
pure139),4syntaksfiler/stalepaths/diffcheck/metadata-only230eiere/2lukkede foreldre
PASS. ModellSHA b5b7319f... ogalle ONLINE/scientific/data-numeriske eiere uendret;
kun eksisterendeCPU inspect/run fikk litenkinddispatch. Eksakte refs i
next_bounded_diagnosis(source/metadata/plan/claim/result/terminal/FINAL/review).

Direkte F64identitet MSE−frossetmiddelfeil=bias²+Var(pred)−2Cov(pred,true).
Alle29aritmetikkontroller PASS, maxresidual1,332268e−15. F32INITIAL-kodingsbidrag
bare3,360480e−18/7,174858e−20, forklarer ikke feilen. Ingen korrigertprognose/
kalibrering laget; gamle MSE-rapporter gjenskapt på identiskkjentmaske.

Pass2 D_MFE: μpred+0,017142688 motfrossetμ−0,032839781; bias²0,002498247,
Var0,002552797,2Cov0,003763829 => ekstraMSE0,001287216 ATR². Positiv samvariasjon
oppveier variansen, men gjennomsnittsforskyvningen mer enn fjerner gevinsten.
Pass2 D_MAEupper: μpred−0,005306653 motμ+0,008459944; bias²0,000189519,
Var0,000171148,2Cov0,000132104 => ekstraMSE0,000228563. Variansen er også større
enn samvariasjonsgevinsten. Pearson0,040907/0,013382, pred-/targetstd5,548946%/
3,467385%; begge output er ikke bokstaveligkonstante. Ingen kollaps-/kapasitets-
eller recency-/optimizerårsak bevist. Uavhengig JSON-review PASS, nullpayload.

## Neste: én avgrenset test av rekkefølge, ingen ny fit innrømmet

Adoptert design: reverser bare de708eksisterende hele67901kjent-FIT-batchene,
707..0 i hvert av2pass; 29raders tail først, første96radersbatch sist. Medlemskap/
kausal radrekkefølge inne i hverbatch er uendret; ingen nyseed/permutasjonssøk.
Dette prøver ordresensitivitet til den målte gjennomsnittsforskyvningen, ikke
bevist recencyårsak. Samme ferskefactory som egenINITIAL, aldri gamlevekter;
alle genuine historikker/8familier/5TF/4D1/RAW9/normalisering/targetstatistikk/
AdamW/lr/clip/seed/passbudsjett bevares. Samme1416updates/3627forwards/347841rader,
6CP/allevakter; fullFIT score fortsatt i kanonisk radrekkefølge før/etterpass.
Plan/trajectory/checkpoints binder eksaktbatchmapping. Beggetargets FITfeil+
bias²/Var/2Cov sammenliknes med frozenmean/SCI003; lavereoffset alene er ikkeedge.
2022SCORE er allerede eksponertutvikling, ingen nygeneralisering/utvalg/terskel.
Minste variantendring bygges i eksisterende scientific-eier, gammelchronological
standard bevares. Ingen nyONLINefunksjon eller generiskmekanikkreplay. Nyeksakt
plan/physicalSOURCE/preflight før engangsadmisjon; source kvalifisert, fit ikke innrømmet nå.
Ny variant binder708batcher medfaktiske rad-/issuehash i trajektorien.
Den ferdigkvalifiserte cachedFIT-dekomponeringen gjenbrukes på allerede lagrede
CPU-readoutarrays førSCORE:1ren diagnose/null ekstraNN/NPZdekode/statfit.
GamleSCI003 ogdiagnoseSOURCE+FINAL autentiseres; den senere reviewJSON binds
som nySOURCE-input, aldri feilaktig som medlem av gammelFINAL.
Kilde8b6ee726/testba1b1b6e er kvalifisert:134workerPASS; uendretpure139/
vakt161/modell84/checkpoint4 gjenbrukt. Metadata-only230eiere/defaultplanidentitet/
18nye JSON-ref/2fysiske foreldre PASS, syntaks2filer/stalepaths/diffcheck PASS.
Source/metadatakvitteringer i next_native_mean_order_ablation; nyplan gjenstår.
Designstatus/krav i next_native_mean_order_ablation. Andre TF/lavMAE-edge/økonomi
forblir ubevist. Goal er fortsatt aktivt, ikke oppnådd.

## Drift: PC-omstart

Operatøren03.12: «Husk å restarte pc’en en gang i blant så den ikke stopper opp».
Planlagte omstarter mellom terminale jobber, etter verifiserte resultater,
checkpoints/Git/overlevering/separat backup og kontroll av andre prosjekter/
WSL-distroer/ulagret arbeid. Ingen fast frekvens; ingen tvangslukking/automatiske
relanseringer av konsumerte planer. Aktuell historikk i runtime_maintenance.

Vanlig omstart utenforce ble utført03.12 etter90,995timer og fersk idle-kontroll.
Windows nyboot2026-12-03T15:32:59.5000000Z, WSLcb61ee66-c8f4-4632-8317-17034bab5d36,
Windowsbootid7. SSH/overvåkning/200W-power startet automatisk; uendret gateway.
Første kalde telemetry-probe timeout, deretter uendret signert nonce/cert-helper
PASS. Fersk idle/runtime/GPU/biblioteker/230kildehash og byteidentisk policy på
tvers av reboot verifisert, ingen modelljobber relansert. Kvittering
PC_RESTART_VERIFICATION_20261203_001.json SHA
80527301a281ec392ec9bde0181f5e046acc6a931bfd8147316ec05f44395283.

## Bevarte grenser

TEST frajuli2026 forseglet; juni2026 gjenbrukt utviklings-VAL. F1FIT2021/SCORE2022
er eksponert utvikling. Ingen M1/GC/eksternmakro/Entry/Exit/broker/ordre/live/
paper/demo/spending/promotion. Quoteprisbaner er hypotetiske; fills/latens/
slippage/finansiering/likviditet/impact/nettoøkonomi er UNKNOWN. Intrabarorden
ukjent; konservativ MAEupper beholdes. Ingen fast tapsgrense/maksimalholdetid;
beregningshorisont er ikke handelsregel. Andreminutter/timer/dager er ikke bevist.
D1kalender/missingness uavklart:13680komplette forventede24h-prefixer/57151manglende/
50tomme; fredag12757prefixer/0eksakte24h-terminaler. Ingen dagskvalitet bevist.
Én tung CURRENT-jobb via capped-runner/alle vakter/kildefrys. DATA/RUNS ryddes
kun med retention-eieren; originale kvitteringer/checkpoints bevares.

WSL-evidens /home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001.
Mac-backup /Users/andrekildalbakke/GX1_BACKUP/GX1_DIRECTION_LOW_ADVERSE_20261203_001.
