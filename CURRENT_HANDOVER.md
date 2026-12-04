# CURRENT HANDOVER — GX1, 04.12.2026

NEXT_RUN_POLICY.json er eneste arbeidsstatus. Gjeldende eier er
current_work.direction_low_adverse_work. Prosess, eksakt TERMINAL og hashbundne
kvitteringer overstyrer prosa. Denne filen gir ingen launchautoritet.

## Overtakelse og mål

Arbeid bare i /home/andre2/src/GX1_CURRENT, work/gx1-current. Mac/andre worktrees er
lagring. Start med git branch --show-current, git log -5 og handover --check;
GX1_RULES.md er bindende. Les aktuell status/current_stage/next_action/active_plan og
next_H4_conservative_preference_candidate, ikke gamle bevis uten konkret behov.

Målet er meningsfulle OPP/NED-bevegelser med liten konservativ preMFE-MAE fra
minutter til timer/dager, som grunnlag for senere handler. Lite retning/støy er
ikke målmuligheter. Ingen gjettede terskler eller utvalg på senere SCORE.
Goal01a23a8f-9fcd-7702-a730-f73fb275203a er aktivt, ikke oppnådd.

## Aktuell tilstand

Status: `DIRECTION_LOW_ADVERSE_H4_SAVED_READOUT_SOURCE_QUALIFIED`.
Own H4-data, fersk fullakse INITIAL004 og ekte WARM004/COLD004 er COMPLETE,
konsumert, fysisk SOURCE+FINAL og uavhengig review PASS. Modellens mekanikk er
kvalifisert. SCI005 gjennomførte2FITpass og lagret senereSCORE, men siste
referanseakse-kontroll stoppet rapporten:FAILED_CONSUMED. Alle seks globale
treningsporter false; ingen aktiv/forberedt plan og ingen relaunch. Prediktiv
prisbanekvalitet avventer full rapport. Bevar originalene/fysiskFINAL før kildefiks.
Bevar de33 utrackede configs/research/NATIVE_TA_OOF_*; brukte planer relanseres aldri.

## Målt grunnlag for én H4-kandidat

Begge native H1-middelvarianter SCI003/SCI004 er ikke kvalifisert for lav-MAE-edge.
SCI004 fitMSE0,998427666310 bedret samlet FIT, men D_MFE feiler eget middel;
senereMSE0,975101833879 er fortsatt verre enn primary0,974901913737.
SignAUC0,501403/0,509025. ValgtDOWN har verre MAEsnitt/p90 enn alle seks kontroller
på samme tidspunkter; bare147kjenteUP. Episode-/firsthitvekting endrer noe.
Ingen generell kapasitetsdom. Ingen flere H1-rekkefølge-/seed-/epokesøk.
Eksakte negative bevis i reverse_batch_scientific_comparative_review.

FIT-only femTF-audit kontrollerte30originale koordinater/klokker/masker/akser.
Kjent/UNKNOWN: M570311/268, M1569871/708, H167901/2678,
H460215/10364, D113002/57577. D1kjent12107fredag/895torsdag, ingenman-ons;
kalender-/manglendeprisårsak UNKNOWN. Ingen generell dagskvalitet/imputasjon.
TFenes egne issuekausale ATR14 kan ikke rangere absolutt risiko mellom horisonter.
Se FIT_MTF_target_audit_review; ingen nye payloadlesinger for gamle tellinger.

H4 ble valgt før nySCORE fra timermålet/ekte dekning, ikke senere modellscore.
UP0 krever strengt større MFE og strengt mindre preMFE-MAEupper ennDOWN;
DOWN1 begge motsatte ulikheter. Øvrige29080kjente er UNRESOLVED2(avveiing/likhet),
aldri STILLE/FLAT/HOLD. UNKNOWN10364 er separat class−1/maskfalse/available−1.
Mindre MAEupper beviser ikke mindre faktisk MAE hvis bound-intervaller overlapper.
Ingen gjettet størrelses-/MAEterskel, nyttevekt eller klassekvote.

H4-datajobben bevarte hele70579-aksen og fit én egen F64-prior på60215kjente:
[15176,15959,29080]/60215 = [0,25203022502698663,0,26503362949431203,0,48293614547870134].
Fem egne outputs i qualified_data_outputs: targetNPZ/TASK/cert/prior/fullaksebevis.
Ingen inputnormaliseringsrefit/features/NN/SCORE/TEST. Se data_review.

## Kvalifisert H4-modell, fersk INITIAL og ekte mekanikk

Kode/sourcequalification:47f9e51a1;230kildeeiere. Egen3logitfunksjon
native_h4_conservative_preference på full eksisterende native M5-fusedrepresentasjon.
RAW9 normaliseres én gang; åtte familier/femTF/fire egneD1felt/fullhistorier består.
D1 har252historikksteg, forskjellig fra fire egneD1felt. Gamle hoder/Exit fryst.
Eget uvektet F64-CE på kjente klasser; UNKNOWN indekseres ut før aritmetikk.

696kontroller kvalifisert(worker158/modell120/pure232/vakt186):695PASS først,
eneste feil var nytestens D1history==4; test rettet til kanonisk eier, énrecheckPASS.
Produksjonsmodell uendret av rettelsen. AST8/diffcheck/metadata og faste native
precommit-kontrakter PASS. Gamle model/pureprefix og numeriske standardruter består.
Vaktendring er bare H4mode/eksakte radbudsjetter/reversibel whitelist;
shell, kapasitets-, minne-, effekt-, temperatur- og telemetrigrenser uendret.

INITIAL004:736forwards/70579rader/0updates på278,758827s(setup15,881792).
F32-enkodet log(F64egenprior) bitexact på alle rader. State/RNG/modes/buffers og
strict checkpointreadback/gjeninnlasting uendret. NLL1,0508025445305251,
Brier0,6330106203000929 mot idealprior1,0508025445305247/0,6330106203000926.
OvR-AUC alle0,5; alle70579 forecastUNRESOLVED, ingen tie/unavailable. Bare baseline.
Uavhengig review reproduserte736batch-/validhash og Decimal80-håndregning.
Første preflight fikk signerttelemetri2s-timeout førCLAIM. Helseprobe/én identisk
recheck PASS; ingen tjeneste/kilde/grense/bootendring. Alle originale logger bevart.

WARM004:2updates/119kjente(batch0=96, batch627=23),33,141636s.
Først kunreadoutgradient som forventet ved nullhead; neste encoderL2=0,021005258765197238.
Ekte to-rads tapsprobe beviser nonvakuøs kjentgradient og eksakt null UNKNOWN-gradient.
CURSOR001 og REFERENCE_CURSOR002 publisert/strict-diskreadback; utenfor optimizer fryst.
COLD004:nyprosess/1update/23kjente,30,286875s. Ekte CURSOR001 lastet og full10 gjenopprettet;
CURSOR002 alle10komponenter og utenfortilstand bitexact mot referansen. Produsenter stoppet.
Ingen vitenskapelig pass; ulike småbatchers CE beviser ingen TRAIN-forbedring.

Uavhengig121punkt metadata/kilde/algebra-review PASS:557positive parameternavn,
egen task/prior/cert/normalisering/factory, batch-/prediction-/validhash, full10,
syv JSON-baserte proofkomponenter, source/policy/bootbookends og snapshotrefs.
Ingen uavhengig NPZ/PT/vektreload; frosset strict-validator og fysiske medlemsreadbacks
beviser serialisering/mekanikk. Lokale gradienter isolerer ikke hver families/TFs nytte.

Fysisk FINAL på separatMac: INITIAL38911733B/30medlemmer,
WARM112939662B/25 og COLD77602466B/22. SOURCE264/274/277medlemmer.
Alle originaler/checkpoints bevares. Samlet authority i mechanics_acceptance/
next_model_qualification.qualification_acceptance; idle/timingproof ligger der.
Kvalifiseringsvekter/optimizer/RNG brukes aldri som vitenskapelig initialisering.

## H4-forsøk: negativt retningsutvalg, full rapport avventes

Se next_H4_conservative_preference_candidate.next_scientific_trial.
Eksisterende vitenskapelig løkke og H1-readout støtter ikke H4 som omdøping.
Utvid eksisterende eiere minimalt: eget CE/FIT-readout og korrekt senere H4-SCORE-
sertifikat/klokke/masker. FIT-projektoren er FIT-only; ingen SCORE-prior/statrefit.
Gjenbruk ferdige features/70579normalisering og ferskfactory lik egen INITIAL.
Eksakt recipe/antall/kjøretid fra eier/målt timing før preflight/SOURCE/engangsadmisjon.
Fast H4-science-design er vedtatt i next_scientific_trial.scientific_design.
Kilde/SCORE-projektor/prisbanerapport er nå kvalifisert:638/638 fokuserte kontroller,
uendret modell120 og checkpointpublisher4 gjenbrukt;230kildeeiere, AST/shell/diff/stale
PASS. Kanonisk metadata-builder PASS uten numerisk payloaddecode/NN/fit. Se
next_scientific_trial.source_qualification/source_metadata. Uavhengig avgrenset
kilde-/JSON-review fant ingen konkret blokkering; faktiske prisbaneverdier er uprøvd.
Fast2pass/1256updates/3467forwards,5checkpointwrite/readback/0loads; estimat3920,85s
(~65min), uendret9000/8970s vakt. Kun sisteFIT åpner SCORE. Original primary er
linear_logistic råkoordinatreferanse(V002), ikke native; alltidLONG er PRIMARY.
Neste:commit/push, én fersk plan, preflight/fysiskSOURCE/eksakt engangsadmisjon.
EksaktSCI005 planSHA beaa9f6fb5f8d0c007ddfa0c988f6b7d66925f17faa51300692c7b73e08ccc5b
er konsumertFAILED ved H4_READOUT_CONTROL_SOURCE_AXIS etter lagretFIT/SCORE.
Beggepass/FINAL1256 og SCOREpredictions/score beholdes; kjøringen relanseres aldri.
Lukkede porter, bevar originalFINAL; mål JSONheaderavvik og kvalifiser minste
rapportrettelse med gjenbruk av lagrede prognoser og null nyNN/fit.
Ingen Entry/Exit/TEST/ordre eller ekstra fit er innrømmet.

Lagrede scoreJSON: FITfinalNLL1,050515812192 vsprior1,050802544531; senere
SCORE NLL1,052408442923 vsprior1,050736694419 og Brier0,633751792664
vs0,632937930220 er verre. AUCUP0,495193/DOWN0,512191. Alle70881prognoser
UNRESOLVED,0UP/0DOWN;60694kjent/10187UNKNOWN. Ingen valgt retningskohort
eller dokumentert lavMAE-edge; fravær av retningsvalg beviser ikke støyfiltrering.
OriginalFAILED FINAL447847526B er fysisk bevart/readback. Feilen er kunprimarys
ni ekstra NPZ-lagringsfelt i akseheader; shape/dtype/SHA stemmer, øvrige6kontroller
og senere kontekstheadere stemmer helt. Minste purefiks+realistisk regresjon er
fryst og kvalifisert:319PASS(pure263/readout56), AST/diff/stale og kanonisk
metadata-builderPASS. Uendretworker168/vakt208/modell120 gjenbrukes. Eksisterende
readouteier har egen smal FAILED-SCI005-gren; generiskCOMPLETE-vakt/livsløp er
uendret. Én fersk saved-output plan med11NPZ/52valgtearrays/1målprojeksjon og
0NN/0fit/0checkpointload skal gjennom preflight/SOURCE/admisjon. Se
saved_output_readout og saved_score_observation; numerisk arrayrapport er uprøvd.
Første preflight fikk kjent signerttelemetri2s-timeout førCLAIM; helseprobe0 og én
identisk recheckPASS. Ingen kode/tjeneste/grenseendring; originalene bevares.

Frys unikargmax og separate tie/unavailable før SCORE. NLL/Brier og klassevis
OvR-AUC bruker stabil logsoftmax, aldri råklasselogit; Brier summerer3 uten /3.
Begge forecastretningers støtte, alle UNKNOWN/uavklarte og sanne MFE/beggeMAEgrenser/
tails må vises på samme valgte kohorter mot primært alltidLONG og også alltidDOWN.
Gammel H1/q90-stratum-/episodewrapper er ikke H4-bevis. Egen ekte H4-gruppering
eller eksplisitt ukjent hendelsesvekting; issueantall er ikke uavhengige hendelser.
CE-fall/alleUNRESOLVED beviser ikke selektivitet. Relativ preferanse beviser ikke
absolutt liten MAE/meningsfull størrelse. Senere SCORE velger ingen terskel/variant.
H4 er én kandidat; hele minutter-til-dager-målet og øvrige genuine TF består.

## Drift og faste grenser

PC ble normalt restartet03.12 kl15:32:59,5Z etter90,995timer; boot7/WSLcb61ee66...
er verifisert videre. Periodisk omstart bare mellom terminale jobber etter lagring,
Git/separatbackup og kontroll av andre prosjekter/ulagret arbeid, aldri force.
Maskinvarevakter bestod alle tre jobber; høyeste peakcore60C/minne66C, faktisk200W.
Idle/timingproof:ingen GPUcompute-/CURRENTmodellprosesser; alle treningsflagg false.

TEST frajuli2026 er forseglet; bare månedlig forward-journal etterGX1_RULES scorer.
Juni2026 er gjenbrukt utviklings-VAL; F1FIT2021/SCORE2022 er eksponert utvikling.
Ingen M1/GC/eksternmakro/Entry/Exit/broker/ordre/live/paper/demo/spending/promotion.
Ingen fast tapsgrense eller maksimal holdetid; beregningshorisont er ingen handelsregel.
Ukjent intrabarrekkefølge/signertMFE beholdes. Quoteprisbaner beviser ikke fyllinger,
slippage/finansiering/impact/nettoøkonomi. DATA/RUNS ryddes bare med retention-eieren.

WSL-evidens: /home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001.
Separat Mac-backup: /Users/andrekildalbakke/GX1_BACKUP/GX1_DIRECTION_LOW_ADVERSE_20261203_001.
