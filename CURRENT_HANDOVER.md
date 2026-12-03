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

Status: `DIRECTION_LOW_ADVERSE_NATIVE_MEAN_MECHANICS_SOURCE_QUALIFIED_WARM_NEXT`.
Ingen jobb/plan er aktiv eller forberedt. Alle seks globale treningsflagg er
false. Data/statistikk, modellkilde og egen fullakse INITIAL er kvalifisert.
Egen gradient/warm/cold er nå kildekvalifisert, ikke kjørt/kvalitetsgodkjent; fit er
ikke innrømmet. 33 utrackede configs/research/NATIVE_TA_OOF_* beholdes urørt.
--check er observasjon, aldri runautoritet; generelle gamle kvalifiseringskrav
kan fortsatt være åpne. Konsumerte OOF/12punkt/SIDE/readout/data/INITIAL-planer
relanseres aldri.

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
Dette er uprøvd. To signerte, direkte issue-kausale H1-ATR-midler:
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

## Neste arbeid: egen gradient/warm/cold, ikke stor fit

Eksisterende eiere er utvidet minimalt; gammel SIDE/INITIAL/datanumerikk og
checkpoint/optimizer-eiere er bevart. Kun nyfunksjonens eksakte warm/cold-gren
er kildekvalifisert. Ingen faktisk ny mekanikkjobb er ennå innrømmet.
Koden binder egen67901-kjent sampler:708batcher/B96/faktisktail29, prøv første96 og
siste29 som2varmoppdateringer; kald prosess gjenopptar egenCURSOR001 og gjør
nøyaktig det samme neste29-steget. Fresh modell må matche egen INITIAL-factory;
ikke last INITIAL-vekter eller gamle SIDE/checkpointvekter.

Bevis pertargetstøtte/UNKNOWNdirektegradient0, endelig encodergradient etter
headbootstrap, eksakt positiv AdamW-parametermengde og fryste hoder/Exit.
Legg SHA av ekte to prognoser+validmask i stepkvitteringen før checkpoint;
generisk full10 må da sammenlikne prediksjoner, modi, RNG, optimizer, sampler,
bindinger/cursor/proveniens i fersk prosess, ikke bare aggregert loss.
Hver faktisk mekanikkjobb trenger ny eksakt plan, fersk runtime etter reboot,
source/test/physicalSOURCE/engangsport. Ingen warm/cold/scientificfit er innrømmet.
Mekanikkkilde:268fokusertePASS(worker119/vakt149), fire syntaksfiler/stale-added-
paths/diffcheckPASS,230kildefiler; uendret84modell+4checkpointkontroller gjenbrukt.
Uavhengige kildegjennomgangerPASS. Ekte metadata-only WARM-builderPASS:39inputs,
egen INITIAL-factory/foreldre uten gamle conditional-priorer/aktiv12927akse.
Nye capgrenser gjelder kun eksakt native_relative_path_mean:125/29rader,
2/1NNbackwards+updates. WARM har i tillegg1tap-only autograd.grad/2rader på ekte
kjent/UNKNOWN-mål og frie faste F32-utganger; kjentegradienter ikkevakuøse,
UNKNOWNdirektegradient eksakt0/modell+RNG uendret; ikke NN-prognoser ved ukjente
features. COLD gjenbruker autentisert witness-JSON. Begge ekte prognose+valid-
SHA legges i steg/full10. Gamle SIDE159/63 og maskinvare-/CLI-/policy-/shellvakter
uendret. Historisk tre-filers bytebevis reverserer kun2eksakte nye countblokker
før uendret strictbyteequality; uventede endringer avvises. Qualification
RELATIVE_PATH_MEAN_MECHANICS_SOURCE_QUALIFICATION_001.json SHA
b5d2db9a1fe7613b53dd61f4c72f45e4211c292c361ce58cc25c0c5f151bad6b.
Ingen ekte gradient/replay eller læring/generaliserings-/edge-resultater ennå.

Senere eventuell science sammenlikner egen kontrastfeil mot egne FIT-midler og
frosne originale primærkontraster, og MFE/MAE/tails påidentiske kausale kohorter
mot nativeSIDE/5kontroller/alltidOPP/NED. Ingen cross-task properscore-sammenlikning,
SCORE-terskelvalg, automatisk ekstraepoke/HPO, generaliserings- eller profittclaim.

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
