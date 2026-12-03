# CURRENT HANDOVER — GX1, 03.12.2026

NEXT_RUN_POLICY.json er eneste arbeidsstatus. Toppfeltene og current_work speiler
current_work.direction_low_adverse_work. Prosess, eksakt TERMINAL og hashbundne
kvitteringer overstyrer prosa. Denne filen gir ingen launchautoritet.

## Overtakelse og mål

Arbeid bare i /home/andre2/src/GX1_CURRENT, work/gx1-current. Mac og andre
worktrees er lagring. Start med git branch --show-current, git log -5,
GX1_RULES.md og bash scripts/gx1_handover.sh --check. --check er observasjon.
Les aktuell status/current_stage/next_action/active_plan og next_H4_conservative_preference_candidate.
Åpne eldre kvitteringer bare for konkret avvik eller nødvendig ny port.

Målet er meningsfulle OPP/NED-bevegelser med liten konservativ preMFE-MAE fra
minutter til timer/dager, som grunnlag for senere handler. Lite retning/støy er
ikke målmuligheter. Ingen gjettede terskler eller utvalg på senere SCORE.
Goal01a23a8f-9fcd-7702-a730-f73fb275203a er aktivt, ikke oppnådd.

## Aktuell tilstand

Status: `DIRECTION_LOW_ADVERSE_H4_DATA_SOURCE_QUALIFIED_PLAN_NEXT`.
SCI003, SCI004 og cachedFIT-diagnosen er COMPLETE/konsumert/fysisk SOURCE+FINAL/
uavhengig review PASS. Begge H1-varianter er IKKE kvalifisert for lav-MAE-edge.
FIT-only CPU-audit COMPLETE/konsumert/fysisk SOURCE+FINAL/uavhengig review PASS.
Ingen aktiv/forberedt plan. Alle seks globale treningsflagg false.
Ingen ny fit, seed-, rekkefølge- eller epokesøk er innrømmet. Bevar de 33
utrackede configs/research/NATIVE_TA_OOF_* urørt. Konsumerte planer relanseres aldri.

## Beholdt grunnlag

H1-data: full FIT-akse70579, kjent67901/UNKNOWN2678, moden før2022-01-01.
Egne signerte ATR-kontraster D_MFE=UP−DOWN og D_MAEupper=UP−DOWN bruker originale
seks H1-koordinater. F64 middel/RMS ble fit én gang på riktig kjentmaske.
Hele70579-normaliseringen, RAW9, åtte genuine familier, fem TF og fire egne D1-felt
beholdes. Ingen statistikkrefit på utvalgte rader. Gamle hoder/Exit er fryst.
Modell native_m5_conditional_direction_v1.py SHA b5b7319f... er uendret.
Egen fullakse INITIAL, gradient og ekte warm/cold full10 er kvalifisert.
Nye fits starter fersk factory bitidentisk INITIAL, aldri kvalifiseringsvekter.
Detaljer i native_paired_contrast_candidate og de lukkede portenes originalkvitteringer.

Tidligere SIDE-, ACT×SIDE- og paired-mean-studier kvalifiserte heller ikke robust
lav-MAE-retning. De beviser ingen generell kapasitetsfeil. Eksakte resultater ligger
i scientific_comparative_review, ACT_SIDE_comparative_review og paired_mean_comparative_review.

## Siste test: SCI004, omvendt rekkefølge av hele batcher

Kilde466775635, variant reverse_whole_batches, COMPLETE på2897,108461s.
Samme modell/fresh factory/targets/normalisering/AdamW/lr/clip/seed/topass somSCI003.
Bare de708 hele kjente batchene kjøres707..0; tail29 først, originalførste96 sist.
Alle67901 rader brukes én gang per pass med uendret kausal rekkefølge i hver batch.
Trajectory/checkpoints binder708 faktiske issue/source-hasher; hvert step kontrolleres.
Genuine contact ved update2 matcher kanonisk batch706.

Eksakte1416updates/3627forwards/347841rader/6checkpoints+readbacks/7frosnepredpakker,
pluss én cachedFIT-dekomponering før SCORE uten ekstra NN/dekode/statfit.
Kilde/policy/input/boot/IO-vakter PASS. GPU63C/minne72C/CPU48C, peak reserved
9869197312bytes/RSS3641913344bytes. Etterpå idleP8/24,56W/200W/79MiB, ingen holder.
134worker-kontroller PASS; uendret pure139/vakt161/modell84/publisher4 gjenbrukt.
Syntaks, stale-added-paths, diffcheck, metadata-only230 eiere og defaultplanlikhet PASS.

Første signerte helseprobe og preflight fikk2s-timeout førCLAIM. Tjeneste/proxy/porter
ble kontrollert; uendret helper svarte, og én noCLAIM-preflightrecheck bestod.
Ingen kode-, grense-, tjeneste- eller PC-omstart ble endret i denne feilsøkingen.
SOURCE420medlemmer; FINAL537439178bytes med alle seks checkpoints, seks opprinnelige
native STDIO/GUARD-logger, recheck, helseprober og innrømmet policy. Originaler bevares.

## Målt kvalitet og grenser

FullFIT equal-normalisert prognose-MSE:
INITIAL0,999099194765; SCI003slutt1,000676879448;
SCI004pass1 0,998492500565/pass2 0,998427666310.
Men D_MFE alene er fortsatt verre enn frosset middel: ekstra MSE+0,000442137ATR².
D_MAEupper forbedres−0,000267139. Alle29 F64-kontroller PASS(maxresidual9,992e−16).
Middel-/FIT-endepunktet er rekkefølgesensitivt; dette isolerer ikke recency,
optimizer eller kapasitet. Dropouttildeling og tailplassering følger rekkefølgen.

Senere samme68290 kjente/2591UNKNOWN/full70881:
SCI0040,975101833879 mot frosset eget TRAIN-middel0,975252083244(−0,015406%),
primary0,974901913737(+0,020507%) ogSCI0030,976797432454(−0,173588%).
D_MFE råprognose-MSE0,780525255 er verre enn middel0,780443773/primary0,780131415.
D_MAEupper råprognose-MSE0,143847159 er bedre enn middel0,143903936/primary0,143857780.
SignAUC0,501403/0,509025. Prognosefeil er ikke faktisk markeds-MAE eller PnL.

Forecast-only UP150(147kjent/3UNKNOWN), DOWN40351(39027/1324), unresolved30380
(29116/1264), unavailable0. Uavklart betyr ikke bevist støy/FLAT/tålmodighet.
På samme DOWN-tidspunkter MFE/MAEupper14,198999/6,262060bps mot nativeSIDE
14,267520/6,182153 ogTCN14,350292/6,177319. ValgtDOWN har verre MAEsnitt/p90 enn
alle seks kontroller og alltidUP; p99 blandet. UP er lik nativeSIDE her, mens patch
har bedre begge middel. Bare147 kjente UP-rader; episodeutvalget er5issues/4episoder.
Episode-/firsthitvekting reverserer noen sammenlikninger på mindre avhengige kohorter.
Ingen robuste lav-MAE-valg, variantpromotion, terskelvalg eller handelsøkonomi er bevist.

Uavhengig JSON-review av hasher, støtte, batchordre, contact,29regnestykker og
samme kohorter/naivbaner/seks kontroller PASS. Reviewer dekodet ingen payload/modell.
H1/topass-konklusjon, ingen all-TF- eller generell native-kapasitetsdom.
Eksakte refs i order_ablation_trial/next_native_mean_order_ablation og
reverse_batch_scientific_comparative_review. REVERSE_BATCH_SCI004_COMPARATIVE_REVIEW_001.json
samler målt resultat, bevist konsistens og uundersøkte grenser.

## Fullført: ekte FIT-prisbanegeometri på fem TF

FIT_MTF_TARGET_AUDIT_20261203_001 COMPLETE på2,381805s; én originalNPZ/12views,
70579issues, femTF og nullmodell/NN/optimizer/statfit/SCORE/TEST. Alle30koordinater,
masker/tilgjengelighet/klokker/aksereferanser og SOURCE/policy/input-bookends PASS.
305fokusertePASS gjenbrukt; alle230kildeeiere uendret ved sluttreview.
Fysisk SOURCE5017665bytes/248medlemmer og FINAL3529633bytes/15medlemmer er
lagret separat påMac med uavhengig medlemsreadback. Originaler bevares.

Kjent/UNKNOWN: M570311/268, M1569871/708, H167901/2678,
H460215/10364, D113002/57577. D1kjent12107fredag/895torsdag, ingenman-ons;
kalender-/manglendeprisårsak fortsattUNKNOWN. Ingen generell dagsscore kan hevdes.
Alle70579 er modne/skalakjente. Ekteutfall er aldri kausale prognosefiltre.
H4trueUP15176/DOWN15959/tie24/avveiing29056, målt fra MFE og konservativMAEupper.
Mindre MAEupper beviser ikke mindre faktisk MAE hvis lower/upper-intervaller overlapper.
TFenes egne issuekausale ATR14 kan ikke rangere absolutt risiko mellom horisonter.
Eksakte bevis/fordelinger i FIT_MTF_target_audit_review og next_FIT_MTF_target_audit.

## Neste: én H4-kandidat med samlet MFE-/MAEupper-preferanse

Ingen flere H1-rekkefølge-/seed-/epokesøk. H4 er valgt før nySCORE fra timermålet
og ekte dekning, ikke fra senere score eller ATR-rangering. Designbindet ligger i
next_H4_conservative_preference_candidate.design; datakilde kvalifisert, kjøring ikke innrømmet.

Egen3klassefasit: UP krever strengt større MFE og strengt mindre MAEupper ennDOWN;
DOWN omvendt. Øvrige29080kjente er UNRESOLVED(avveiing/likhet), aldri STILLE/FLAT/HOLD.
10364UNKNOWN forblir separat maskert. Egen FIT-prior[15176,15959,29080]/60215.
Ingen gjettet størrelses-/MAEterskel, nyttevekt, klassekvote eller SCORE-utvalg.

Behold full native M5/MTF-kropp, alle åtte familier/femTF/fire egneD1felt og
hele70579-normaliseringen én gang. Ny3logitreadout og riktig maskert uvektet CE
trenger egen mål-/modellidentitet, fersk fullakse INITIAL, ekte gradient og warm/cold.
Gamle hoder/Exit forblir fryst; kvalifiseringsvekter brukes aldri til senere fit.
Gjenbruk eksisterende data-/modell-/evidens-/runner-eiere; ingen ny parallell løsning.

Frys unikargmax og separat tie/unavailable før SCORE. Rapporter begge retninger,
alle UNKNOWN/uavklarte og NLL/Brier/AUC mot egen FIT-prior. Mål sanne MFE og begge
MAEgrenser/tails på samme valgte kohorter, primært mot alltidLONG og også alltidDOWN.
CE-forbedring eller alltidUNRESOLVED kvalifiserer ingen retningstålmodighet.
Relativ preferanse beviser ikke absolutt liten MAE eller meningsfull størrelse;
begge og mindre avhengige hendelser må vurderes før målet kan være oppnådd.
H4 datakilde kvalifisert:360fokusertePASS(worker143/pure217), AST4filer,
metadata-only230eiere/ekteparentrefs/adopteddesign PASS. Bareinspect/run ogtre
nye dataleafs; gammelpureprefix ogmodellSHA b5b7319f... uendret. Femownoutputs
med int64−1UNKNOWN/boolmaske, egettask/cert/prior/fullaksebevis. Beggepriorporter
må være eksplisitt innrømmet. Énprojeksjon/ettpriorfit, nullNN/SCORE/TEST/statrefitinput.
Sourcequalification/metadatarefs i next_H4_conservative_preference_candidate.
Neste: kildecommit, eksaktplan/preflight/fysiskSOURCE og engangsCPUadmisjon.
Ingen ny modelljobb eller fit er innrømmet.

## Drift og faste grenser

PC ble normalt startet på nytt03.12 kl15:32:59,5Z etter90,995timer. SSH, overvåkning,
200W og uendret kilde/policy ble verifisert; ingen konsumert plan startet på nytt.
Brukerens stående ønske om periodisk omstart følges mellom terminale jobber etter
lagring/Git/separat backup og kontroll av andre prosjekter/ulagret arbeid. Ingen force.
Se runtime_maintenance; PC_RESTART_VERIFICATION_20261203_001.json bevares.

TEST frajuli2026 er forseglet; bare månedlig forward-journal etterGX1_RULES scorer.
Juni2026 er gjenbrukt utviklings-VAL, F1FIT2021/SCORE2022 eksponert utvikling.
Ingen M1/GC/eksternmakro/Entry/Exit/broker/ordre/live/paper/demo/spending/promotion.
Ingen fast tapsgrense eller maksimal holdetid; beregningshorisont er ingen handelsregel.
Intrabarrekkefølge er ukjent; konservativ MAEupper beholdes. Quoteprisbaner beviser
ikke fills, slippage, finansiering, impact eller nettoøkonomi. DATA/RUNS ryddes bare
med retention-eieren. Bevar alle originale kvitteringer/checkpoints.

WSL-evidens: /home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001.
Separat Mac-backup: /Users/andrekildalbakke/GX1_BACKUP/GX1_DIRECTION_LOW_ADVERSE_20261203_001.
