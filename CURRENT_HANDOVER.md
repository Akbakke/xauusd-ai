# CURRENT HANDOVER — GX1, 08.12.2026

## Aktivt mål og tilstand

`M5_FIRST_SIDE_CONDITIONAL_BATCH_ORDER_SAVED_STRATA_SOURCE_QUALIFIED`.
Målet er aktivt og ikke oppnådd: kausale M5-prognoser for LONG i oppgang, SHORT i
nedgang og avståelse ved FLAT, med liten preMFE-MAE. Alle åtte genuine tekniske
familier og M15/H1/H4/D1 skal støtte M5; varig MTF/26måneder-MBP-mål følger
GX1_RULES.md. D1-kontekst beholdes; M1 er stengt. GC/MBP/eksternmakro er utsatt
innen den aktuelle rene TA-profilen, ikke permanent fjernet fra prosjektmålet.

NEXT_RUN_POLICY er eneste statuseier under `current_work.direction_low_adverse_work`;
goal-thread `01a25206-3249-7293-8631-98f004d96d84`. DATA, INITIAL, WARM, COLD,
SCI, egen frozenJune003 og TRAIN-årsanalysen er COMPLETE/QUALIFIED/konsumert.
Ny batch-order SCI er fullført/konsumert én gang. Ingen aktiv eller klargjort jobb;
alle seks globale porter er false. SOURCE413/FINAL36 og uavhengig review består;
års-/kvartalskontroll og låst June004 gjenstår. Konsumerte engangsplaner,
inkludert gammelJune002, relanseres aldri. TEST er forseglet; juni er gjenbrukt
utviklings-VAL. Ingen live/paper/broker/ordre/spending/promotion.

Arbeid bare `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`; Mac er lagring.
Ved overtakelse: branch/log5, hele GX1_RULES.md og `bash scripts/gx1_handover.sh --check`.
Bevar33private untracked OOF-planer. BLOCK_DIRTY_WORKTREE og bred
OPEN_QUALIFICATION_REQUIREMENTS er observasjoner, aldri launchadmisjon.
E: `/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
Mac: `/Users/andrekildalbakke/GX1_BACKUP/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
DATA/RUNS ryddes bare av retention-eieren. Fysisk Windows-PC restartes ved
verifisert helmaskin-tomgang før HVER optimizerjobb, også WARM/COLD. Evaluering,
DATA og INITIAL uten updates er ikke trening. Én capped tung CURRENT-jobb.

## Målt mangel og gjennomført forbedring

Forrige første-treff SCI3694/frozenJune002 er konsumert. Juni6024issues hadde
properloss2,03143%bedre, men76,06%av gevinsten kom fra markleddet. Første-side-AUC
var0,49783–0,51338; senere-BOTH0,47154–0,49994 og44/47målbare H verre enn INITIAL.
Gammel CDF_UP−CDF_DOWN er rangscore, ikke P(førstUP).
[Forrige første-side-audit](docs/M5_FIRST_HIT_FIRST_SIDE_REVIEW_20261207.json).

Én forbedring er nå faktisk prøvd: `native_m5_first_side_conditional`,48betingede
første-UP-logits5–240min, ordinær maskert BCE på ALLE kjente førsteutfall inkludert
senere-BOTH. Fast TRAIN-M/NTRAIN/B96, ingen klasse-/horizon-/utilityvekter. Samme
8familier/5TF/norm/seed/kronologiskeB96/AdamW. Endret hode gir ulikt RNG-forbruk;
sammenligningen isolerer ikke tapet alene. Betinget side predikerer ikke aktivitet/FLAT.
Modellcontract44ad4cc2, targets2aef7846/model15cb95ee/TRAIN-workerf0f7df62/capped91425693.

DATA:354550TRAINissues2021-01-03T23:05Z tilfør2026-01-01, alle48H beholdt;
M15612859kjente celler, beggeklasser alleH,3694batcher/hale22 med996kjente celler.
Felles kode/labels/loss gjelder hele perioden; separat læringskvalifikasjon perår
inngår ikke i juni-evalueringen. Ukjent/nohit/uløst rekkefølge gjøres aldri om til FLAT.
[DATA](docs/M5_FIRST_SIDE_CONDITIONAL_DATA_REVIEW_20261208.json).
INITIAL:3694forwards/354550rader/0updates, BCE0,6931467753598762/AUC0,5 alle48H.
[INITIAL](docs/M5_FIRST_SIDE_CONDITIONAL_INITIAL_REVIEW_20261208.json).
WARM:2updates/3forwards214rader, alle36trainablerøtter endelige/ikke-null gradienter;
gradientkontakt er ikke nytte perfeature/familie/TF.
[WARM](docs/M5_FIRST_SIDE_CONDITIONAL_WARM_REVIEW_20261208.json).
COLD:ny fysiskomstart/ferskprosess, én restore/én tailupdate; full10 og outside
bitexact mot WARM. Begge checkpoints og originale kvitteringer er bevart.
[COLD](docs/M5_FIRST_SIDE_CONDITIONAL_COLD_REVIEW_20261208.json).
SCI:3694updates/7388forwards709100rader, énfullTRAIN-pass+readout,15egne checkpoints.
TRAIN-NLL0,6927594143232144:0,0558844%bedre enn INITIAL; AUC0,51388995–0,51833145.
Alle354550×48celler beholdt,1405541ukjente/nohit/ordreuløste celler. Liten TRAIN-gevinst
beviser ikke senereverdi. SCI5398,455s/exit0; fysiskSOURCE390/FINAL36 fullsync/SHA/readback.
Fysiskomstartboot11→12 var verifisert førSCI; allefireomstartsnavnerom er konsumert.
[SCI](docs/M5_FIRST_SIDE_CONDITIONAL_SCI_REVIEW_20261208.json).

## Nytt fullført: egen fryst juni-evaluering og lagret-output-audit

`M5_FIRST_HIT_DEV_JUNE_FROZEN_20261208_003`, egen first-side schema/model/scope;
aldri gammelJune002 med byttet checkpoint. Frystb2d915086/296eiere, plan1ab6b8b3/
Q18cf8868. Eksakt63forwards/6024rader/hale72,14payloadopens, énmodell-only restore
av påforhånd valgt egenFINAL003694; null optimizer/refit/EMA/HPO/TEST. Parent56,912s,
worker48,712s/exit0. Alle kilde/input/policy/plan/Q-bokender og full10-autentisering består.
Egne7outputs; fysiskSOURCE387/FINAL9 er F_FULLFSYNC/SHA/uavhengigreadback-verifisert
på separatMac. FINAL bevarer egenDEV_JUNE.npz, alle6JSON, plan og lukketpolicy.
Alle6globalporter forblefalse. Gate er lukket/konsumert1/1/0; ingen nykjøring.

Alle6024×48=289152prediksjoner beholdt;267100kjente førsteceller
(129918UP+137182DOWN),22052ikke-identifiserte celler bevart. FastTRAIN-prior og egen
INITIAL-F32-factoryreferanse gjenbrukes; ingen nyjunitilpasning.
Samlet juni-NLL0,6935361000894094 mot INITIAL0,6931720370858421:0,0525213%verre.
Brier0,2501941369555125 mot0,2500124282594886. Begge propermål verre48/48H.
AUC0,50709810–0,51203166, alle48>.5, men gammelCDF-rangscore bedre39/48H.

Én capped4G lagret-output-CPUaudit,6,874s/0NN,2NPZ/13arrays/6opens/0fits, scorer
samme48H/forhåndsvalgte strata/26UTCdager/5mandagsuker uten ekstraforwards.
Senere-BOTH167300celler: NLL0,6926103379 mot INITIAL0,6931265490; properbedre44/47H,
AUC>.5 ved43/47 og bedre gammelCDF46/47. Bare ett kjent treff88643celler: properverre
48/48. MotpartsutfallUNKNOWN11157celler: properverre45/47. Gruppene er fremtidssannhet,
ikke kausale handelsfiltre. Samlet microNLL bedre10/26dager og2/5uker. AlleH/strata/
kalenderlukkinger og aritmetikk består uavhengig JSONreview; ingen ny råreplay ireviewet.
2091udefinerte AUC-oppføringer i auditens tre referanser forblir null. Deleffekt er
målt, samlet prognoseforbedring er ikke kvalifisert; ingen CI/uavhengigeH-trials påstås.
[Samlede bevis og negative funn](docs/M5_FIRST_SIDE_CONDITIONAL_DEV_JUNE_REVIEW_20261208.json).

Guard35samples/exit0: GPU51C/minne52C/178,31W/892MiB, CPU40C/25,147W,
minstehostavailable56,49GB. Signert200W,20G/512M/8tråder og samtligevakter beholdt.
Ingen nyPC-omstart var nødvendig for0update-evaluering. Kildekvalifikasjonen40metoder
og uendrede tidligere tester gjenbrukes. Bare2evalfiler+2tester ble endret i kildesteget;
29gamlefunksjoner permodul erAST-like etter énstrengdispatch, øvrige292eiere urørt.
[Kildebevis](docs/M5_FIRST_SIDE_CONDITIONAL_DEV_JUNE_SOURCE_REVIEW_20261208.json).

Originale negativekvitteringer er bevart: metadata001 testloggformat (40dots, ikke
tekstlig pass-sammendrag), metadata002 signerttelemetritimeout, CPUaudit001 transitive
NumBa-import. Minste private parser5e978343 og importmiljø74e4802c retter de målte
blokkeringene. Original3c52/53c5bytes er bevart. CPUaudit bruker separat0700/tmp-cache,
NUMBA_DISABLE_JIT=1 og faktiskconfig-bokend; modell-/fit-/skrivingsvakter er beholdt.
Metadata003 og CPUaudit002 består. Ingen tester eller modellforwards ble relansert
for å rette disse adapterfeilene. Ingen endring i modell/targets/TRAIN/capped.

## Neste konkrete steg og ubeviste grenser

Kvalifiser én matchet rekkefølgekandidat i eksisterende batch_order-/recipe-eier.
Samme modell/tap/fasit/features/TF/norm/seed/3694updates, én forseglet permutasjon av hele batcher,
ingen søking. INITIALbatch_order er uendret; SCI har nå én scopedresolver somstyrer både
schedule og faktiskcanonicalvisit. Kontroller identitet og hvilke uendrede INITIAL/WARM/COLD-bevis som faktisk
kan gjenbrukes. Ingen ny fitplan er innrømmet. Kilde/recipe/mekanikk og ny fysisk
PC-omstart kreves før optimizer. Årsak er ubevist; OPP/NED/FLAT/liten preMFE-MAE består.


Ingen enkelt fullstendig årsak er bevist. Ny direkte supervisjon forbedret en målt
svakhet i senere-BOTH, men forverret andregrupper og samletproper. Nyttig feature-/TF-
samvirke, stabil seneregeneralisering, aktivitet/FLAT, liten preMFE-MAE og økonomi er
fortsatt ubevist. Første-treff, allbar-prisfortegn og vedvarende markedsretning er ulike
sannheter; en beregningshorisont er ingen holdetids-/stoppregel. Alle valgte handler og
åpneposisjoner må med i senere økonomi. TEST scores bare månedlig via forwardjournal
i GX1_RULES uten refit. [Allbar/kildebro](docs/M5_ALL_BAR_TRUTH_ALIGNMENT_REVIEW_20261207.json)
er metadata/AST-bro, ikke fersk råreplay eller bevist kausal FLAT-fasit.

## Nytt fullført: alle TRAIN-år og kvartaler

M5_FIRST_SIDE_CONDITIONAL_TRAIN_YEAR_AUDIT_20261208_001 er kvalifisert/konsumert1/1/0.
Fryst71de473f6, plan8b28408f/helpercefe98bc. Én capped4G/512M/1tråd CPUavlesning:
354550rader/48H, to lagredeNPZ/13arrays/6opens,3744ekte scorekall og3småsyntetiske
metrikktester. Ingen feature-/PT-payload, NN, backward, optimizer, statistikkfit,
nyprognose, juni- eller TEST-lesing. Parent39,845s/exit0; GNUtime maxRSS428064kB.
Alle kilde/policy/inputbokender og originalSCI-pooledscore består.

2021–2024 er NLL/Brier bedre enn INITIAL alle48H. RelativNLL-gevinst:
2021:0,1146574%;2022:0,0634406%;2023:0,0765772%;2024:0,0308970%.
2025 er NLL/Brier verre48/48H, relativNLL−0,0056683%.17/20kvartaler forbedres;
2025Q1/Q2/Q3 forverres, Q4 forbedres. Hypotesen om bare gevinst ved TRAIN-slutten
støttes ikke. Dette er sluttmodell på egne TRAIN-rader, ikke årsaksbevis for
forgetting, ferdigtrening, regimer eller generalisering. AUC2021:0,52995–0,53241;
2025:0,50176–0,50803. Gjentatte issueceller/horisonter er ikke uavhengige trials.

På kjente TRAIN-celler er observertUP50,04485%, gjennomsnittligpredikertUP50,69288%:
+0,64803prosentpoeng. Alle48H har positivt gjennomsnittlig p−y,0,00534–0,00681.
Dette gir positiv analytisk BCE-følsomhet for ideelt additivt logitoffset,
ikke parameterautograd eller fittet kalibrator. Rent offset endrer ikke rangering.
Binærheadargmax erUP62,0276%avkjenteceller; det er ikke LONG-handler/FLAT/selvsikkerhet.
Eksakte ties er0 og tvinges aldri tilside. Uavhengig JSONreview6126e5ad bekrefter
26blokker/alle48H/tellinger/score/probabilitets-/TIE-summer og faste referanser.

Fysisk metadataSOURCE35/FINAL14 er F_FULLFSYNC/SHA/uavhengigmemberreadback-verifisert
på separatMac. InputNPZ/PT er allerede bevart i originaleDATA/SCI-arkiver og kopieres
ikke. Minimal nybackupwiring bruker uendrede v021-kjerner14cec/440a/controller45da.
Mac/tmp-feilen ble funnet/rettet ved kildevurdering før pack/transfer; original9fd
bevart, rettetf4e83767 består begge faser. Ingen gammel run-id brukes som alias.
[Års-/kvartalsbevis](docs/M5_FIRST_SIDE_CONDITIONAL_TRAIN_YEAR_REVIEW_20261208.json).

Batch-orderSourceScope er publisert for3eksisterendekildeeiere+3eksisterendetester,
med én forseglet3694-permutasjon: batch0 først/tail3693 sist og privateRandom20260911
forinteriøret. INITIALbatch_order er ikke SCI-consumer; både faktiskvisit/schedule og
checkpointprefixmetadata må kobles til nykanoniskeier. Kun kilde/syntetiskCPU er
åpent; ingen payload/NN/fitplan elleromstart er innrømmet. Modell44ad/RECIPE beholdes.

## Batch-order: kilde og fokuserte tester kvalifisert

NySCI-identitet er M5_FIRST_SIDE_CONDITIONAL_SCI_20261208_001, modell44ad uendret.
Scope37f43f08 har én påforhånd forseglet privatRandom20260911-permutasjon03b51ebe,
vektorSHAd67a3871; første batch0 og hale3693/tail22 beholdes. Alle3694 besøkes én gang.
INITIAL/WARM/COLD-data, numerikk og originalefull10kvitteringer bevares. Historisk
mekanikk er ikke nyttSCI-prefiks; nySCI starter ferskfactory og må matche egenINITIAL.

Én capped4G/512M/1tråd fullkjøring av3berørte testfiler rapporterte287utfall:
286PASS/1historiskFAIL. XML hadde282distinkte testcase-noder:281PASS/1FAIL samt5ekstra
summariske subtestutfall. Den ene foreldede testen sammenlignetdagenscapped91425693
medgammelreverse-Scopeeb1c62a5. Kun testmetoden er rettet: Git3b1c bekrefter gammelhash,
Scope37 bekrefter dagens. Egen målrettet1test består; øvrige281noder gjenbrukes med
uendrede kildebytes. Totalt282distinkte noder er kvalifisert, ingen fersk287PASS påstås.
Originalfeil36014610 og nyPASS98b92068 bevares; finalreview8d4aa9a2. Ingen ekte
NPZ/PT-forsøk ellerCUDA-kontekst i testene. Modell/targets/capped/optimizer/restore/
norm og290andre source-eiere er byteuendret. Kun3produksjonskilder+3tester er endret.

Privatbootadapter60d53055 endrer bare setup-targetpredikat for eksakt nySCI/Scope37;
originale973 er bevart,13stdltilfeller oguavhengigreviewc0d18172 består. OS-/inspect-/
dispatch-/verifyfunksjoner er uendret. Faktisk egenSCI-omstart og fullførtkjøring
er kvalifisert nedenfor; Mac6a635 ogfysiskev021kjerner er beholdt.

Evaluering004 er forhåndsbundet i readiness4fdb57f2. Kjerne585 sin numeriske score/
forward/copy beholdes; ordens-/checkpointautentisering trenger separat avgrenset
metadataendring etterSCI-terminal. Ingen gammelt003-runrelanseres. Alle6024/48H/
267100kjenteceller ogsenereBOTH/dag/uke/fastereferanser beholdes; ingenutvalg.
[Samlet kilde-/gjenbruksbevis](docs/M5_FIRST_SIDE_CONDITIONAL_BATCH_ORDER_SOURCE_REVIEW_20261208.json).

## Ny batch-order SCI: gjort, grenser og neste steg

M5_FIRST_SIDE_CONDITIONAL_SCI_20261208_001 er COMPLETE_CONSUMED_QUALIFIED,1/1/0.
Plan7a6419f1/result ec408a6e/terminal8c6a4e7b/actualexit1aae25ba, sourceQfe42134d.
Egen fysiskboot13/rebootreceipt890d2847; 3694updates/7388forwards/709100rader,
15checkpoints/34outputs/40payloadopens. Alle3694visits og15forsegledeprefikser følger
03b/d67. Freshfactory matcher egenINITIAL; modell44ad, alle8familier/5TF, targets,
norm, optimizer ogmaskinvarevakter er beholdt. Parent5659,020s/worker5650,216s.
Kilde296/policy/inputbokender oguavhengig355metadataref-review3e0ede65 består.
Ingen aktiv/klargjort plan; alle6globaleporter er false. Ingen ekstra fit er autorisert.

SOURCE413 er fysiskverifisert a44ecf43/af41a8cd; FINAL36 f89d364e/8a967067.
Begge er F_FULLFSYNC/SHA/uavhengigmemberreadback påseparatMac. Alle15egnePT og
TRAIN_FINAL.npz6c6bd826 er bevart; originalSCI/data/checkpoints er urørt.
Privatadmit90b1 CLI feilet førpublisering på importrekkefølge. Root kjørte metadata-kontrollen førmodellimport ogderetter øvrige
strengekontroller: controlreceipt567eb69d,
admissioneac8170d, ingen guardpatch/modulsletting/kildeendring. Originalfeil er bevart.
Dette er Rootmetadataadmission; 90b1 CLI påstås ikke å ha bestått.

TRAIN AUC0,519883–0,520629 er bedre48/48 ennkronologisk, meanpaired+0,00218039.
PooledNLL0,692767750 er litt svakereennchron0,692759414; bare2/48Hproperbedre.
EgenINITIAL0,693146775 er fortsatt fastreferanse. Dette er TRAIN, ikke senereverdi.
Bias/2025/June, nyttigfeature-/TF-samvirke, FLAT/litenpreMFE-MAE ogøkonomi er ubevist.
[Samlet SCI-bevis](docs/M5_FIRST_SIDE_CONDITIONAL_BATCH_ORDER_SCI_REVIEW_20261208.json).

Neste steg er én års002 og én låstJune004, ingen seed/orden/epoch/kalibratorsøk.
Års-SourceScopea9816410 er kvalifisert: auditb6f6d1ed/backup17046114, bare3literaler;
originalcefe/f4 bevart. Source-reviewfa897ab5 oguavhengige0392bfb består, numerikk,
import-/payloadvakter ogCLI er urørt. Actualårs002 er ennå ikke kjørt.
June004 forberedes under aktuellSourceScope002/354ebcc6 med4eksisterendeevaluering/
testeiere ognyprivat002kernel. Gammel585 ogmodell/training/capped beholdes.
Én statuseier er batch_order_candidate.development_control.jobs.frozen; års002eies
avtrain_year_audit. Ingenagent har kjørt importer/tester/payload/NN. Root harfrosset/revidertkildene ogkjørtfokusertecappedCPUtester. KvalifisertHEAD
kreves førfaktiskeaudits.
NEXT_RUN_POLICY er eneste arbeidsstatus; gamle konsumerte jobber relanseres aldri.

June004Source er kvalifisert: contract5b414323/workercf9e4e3a/tests81ed21fd/f298f3ee,
kernel00267ecc675;292øvrigeeiere oghele585 er uendret. Source-reviewd8bbeffc og
faktiskcappedtest255e1451 består:50distinktetestnoder(40gamle+10nye),127rapporterte
XMLutfall/77summariskeekstra,0fail/error/skip. Ingen127unike elleruavhengigetrials
påstås. CUDAfalse/ingenektepayloadforsøk; Source/Pbokender består. XMLbytes bevares
iJSONcapture93f245f4. IngenekstraNN/fit, faktisk004 ogårs002gjenstår.

HEAD4ffae05c3 er kvalifisert/pushet; nyeårskontroll002 er PREPARED_NOT_ADMITTED
underb.train_year_audit. Samme10inputsmedbare4nyeSCI/prognosereferanser, samme5
numeriskeSource-eiere. Først0NPZ-preflight ogSOURCE, såett4G/512M/1tråds CPUaudit.
Alle6globalflaggfalse; ingenNN/fit/nyfasit/statistikkfit ellerJune-utvalg.

Års-/kvartalsaudit002 er faktisk ferdig40,705s/exit0: resultat7210b03a/receipt536465f2,
2NPZ/13arrays/6opens/3744metriccalls+3småsyntetiskekontroller.0NN/fit/optimizer/
modellimport/fremtidigJune/TEST. Kilde/P/inputs ogalleforventedecounts består.
Nodeerkonsumert1/1/0, all6globalflaggfalse. MetadataFINAL ogparvisJSONsammenligning
gjenstår førnyfrozenJune004; originalannual001 erurørt.

Parvisårsreview7a8851a1 bekrefteralle26kohorter/48H. BeggeTRAIN-hypoteserfeiler:
kjentUP-bias+0,006480317→+0,010367919(+59,99%).2025NLL0,693431806/Brier0,250142131
erverreennbådeINITIAL0,693146022/0,249999421 ogchron0,693185312/0,250019025.
Propermicrobedreennchron i2/5år og10/20kvartaler. PooledAUCgevinst skjuler
svakereAUCalle48H i2024og2025. Ingenforbedrings-/generaliseringsclaim. Ingen nyvariant velges; forhåndslåstfullsammenligning omfatterfortsattettJune004 utenrefit/utvalg.

Års002 er COMPLETE_CONSUMED_QUALIFIED: SOURCE43 a3bd32f3/7295e41c ogFINAL14
9c85ae85/0cf7137d er F_FULLFSYNC/SHA/uavhengigmemberreadback påMac. Integrert
årsreview99d4bec6 bevareralle26sammenligninger ogbeggefeiledeTRAIN-kriterier.
Stoppregelen37 kreverénfullsammenligninginkludertJune; ingenekstrafit/nyvariant.
PrivateJune004Scope er publisert for4eksisterendeLinuxops-eiere, Mac5e0cfae5 og
14cec/440a/45da beholdes. Dette er kunsourceforberedelse; ingen004plan/admission
ellerNN er innrømmet. Alle6globalflaggfalse.

PrivateJune004kilder er frosset/kvalifisert: metadata c78e4b17/pack90938037/
admit193e4dd0/launch3a1d3541. Original5e978/3985/9d08/3747 er bevart. Samlet
uavhengigSource7b955797 bekrefter31portableSourceRefs/15egneprefikser ogFINAL9,
samme7/13-feltsABI ogkorrektpackkontrollførworkerimport. Mac5e0,14cec/440a/45da,
67+585 ogrepo4/292 er uendret. KunstatiskSourcePASS; Q/PLAN/preflight/NN004 gjenstår.

June004Q9a06b5d1/planeb2a1aff er PREPARED_NOT_ADMITTED,all6false. Metadata002
består77JSON/303sourcehashes,0payload/modelbuild/importguard/projectwrite/CUDA,
signert200W/sammeboot13/libs/GPU. Metadata001 fikktelemetritimeout utenQ/PLANpub,
uendretretry002 består; original4805ad8c bevart. Ingenkilde-/vaktendring ellerNN.

June004preflight00161da210b stoppet førclaim/payload fordi Rootmanglet job.role.
Kunpolicyfeltet role=frozen er korrigert; kode/plan/alle6false ogvakter erurørt.
Originalførpubliseringsfeil er bevart; ny20G-preflight002 brukeruendretkommando.

June004 er innrømmeténfrozenkjøring: admission86e8cef5, planeb2a1aff/Q9a06b5d1.
Actualpreflight00275219628 består; SOURCE400 b2881813/a2adee91 er fysiskF_FULLFSYNC/
SHA/uavhengigmemberreadback påMac. All6globalflaggfalse/0updates/refit/selection/TEST.
FrosneSource/policy beholdes fremtilterminal; parent er stdlibogbrukeruendretcapped
20G/512M/8tråder/signed200W med1800s/1770sgrense. Årsnegativefunn beholdes.

June004 er faktiskferdig/exit0: parent65,031s;63forwards/6024rader/14payloadopens/
7outputs/0updates/refit. Kilde296/P/inputs ogRNG/modes/outside/allrawfinite består,
allepayloadvakter0denied. Nodeerkonsumert1/1/0, ingenaktiv/prepared, all6false.
FINAL9 ogsammenligning/fastekohorter gjenstår; ingenforbedringsclaim foretasnå.

June004 er COMPLETE_CONSUMED_QUALIFIED: FINAL9 9ff9a0ae/cf7ee4a0 er fysisk
F_FULLFSYNC/SHA/uavhengigmemberreadback; peer3203a936 bestårfull10/akser/counts/
63forwards/14opens/7outputs/0updates. NLL0,694194985/Brier0,250521810 erverre48/48H
ennchron0,693536100/0,250194137 ogINITIAL0,693172037/0,250012428. AUC0,509702–
0,512893 erbedreennchron48/48; dette oppveierikkeproperfeilen ellerbevisertrading.
TRAINogJunepooled-primærkriterier feiler. IngenmerNN/nyvariant. Kunénforhåndslåst
4strata/26dager/5uker CPUavlesningavlagret004 gjenstår, SourceScoped2privateeiere,
3literalendringer oguendret numerikk/vakter. Alle6globaleporterfalse.

SisteCPUstrataSource er kvalifisert: helper5cfd3c72/backupb2594d9e, bare3konstanter;
alle26funksjoner erbyte/ASTuendret. Original74/170 erbevart. Source-reviewda208256/
uavhengig5c0b6ac1 bestårABI5/INPUTS9/faste128grupper/nullAUC/caps. Actualaudit
erennåikkekjørt; old35c44holdesforhistoriskaksekontroll,003strata8021forJSONparing.
