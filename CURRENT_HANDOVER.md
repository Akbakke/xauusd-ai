# CURRENT HANDOVER — GX1, 01.12.2026

## Aktivt mål: accuracy og UP-/ACTIVE-skjevhet — ufullført

Root eier policy/launch. Ingen modell/fit er aktiv; alle seks globale flagg er
false. Original30-epokerskampanje og det faste to-pass-forsøket er terminale;
ingen relansering eller tredje pass. TEST er forseglet.

Fastsatt to-pass EPOCH002/cursor7388 sammenlignet med originalBEST2 på samme
34934 Jan–Jun2026utviklingsVAL gir streng FAIL. Side makroaccuracy53.4638→53.6695%,
balansert51.5178→51.8046%, AUC.530887→.569105 og Brier.251215→.246169.
Men M5accuracy54.0920→53.7418%, balansert53.9421→52.9014%, predictedUP
54.6639→75.5054%. ActivitymakroAUC.720167→.717892 og Brier.092047→.093740
regresserer. De fire feilkravene og original COMPARISON_SPEC er bevart uendret.
Alle354550 lagrede TRAIN-rader2021–2025 inngikk per pass; alle5TF/åtte familier
og genuine inputs beholdes. Uavbrutt fullpass2+VAL tok1t50m41s ved200W.

Ny frossen TRAIN-avlesning er faktisk COMPLETE:354550rader/1385B256-forwards,
1075.753s,1modell/1restore/1parvisarkiv,0optimizer/backward/VAL/TEST.
RESULT/TERMINAL exit0/errornull, alle6bookends true/firewall0/full10 uendret.
PeakGPU62C/minne70C/draw189.24W/VRAM2271MiB; alle vakter bestod. Fysisk FINAL
på separatMac er kontrollert/registrert SHA
ca32971d7e5c9147f3f1e37e312628393cf015636c6323332740755bc7bf31cf.
Score SHA f4a21871f1497d11103f2a0cb9a130bca9f444688e2dd5141368ae55c2d76914.

Nye TRAIN-hoder har bedre AUC/Brier enn originalt fast TRAIN-endepunkt på alle
10hoder. Restskjevhet meanUP−faktiskprevalens er M5+1.673/M15+1.114/H1+1.178/
H4+2.943/D1+3.563pp. Det støtter TRAIN-basert kalibrering, men endrer ikke VAL-
feilen. Ren offset bevarer AUC og kan ikke reparere aktivitetsrangeringen alene.
Neste vedtatte kandidat er ett35parameterlag:5sideoffsets og5×5ACT-logitvekter
+5ACTbias, perhodeegenmaske properBCE og fastACT-ridge.01 rundtidentitet.
Ingen fit er åpnet. Første001-admisjon ble avvist før ROOT/CLAIM/NPZ/fit
på grunn av en path-vs-SHA-feil i snapshotkontrollen. Plan/SOURCE/snapshot er
bevart og lukket; minste SHA-rettelse og2regresjonstester ligger i ny002. Kilden er kvalifisert med180eiere/95aktuelleCPUtester PASS i `GX1_NATIVE_TA_STRUCTURED_CALIBRATION_PREPARATION_20261201_002`.
Actualfullmetadatabygger, ferskpreflight og fysiskSOURCE gjenstår. Nyidentity-
INITIAL publiseres og fullTRAIN-paritet verifiseres før fit i samme avgrensede jobb; koeffisienter forsegles før én fullsammeJan–Jun-
avlesning. Ingen VAL-fit, kvoter, terskelsøk, HPO eller nye NN-pass. In-sample
TRAIN-baseprediksjoner kan gi overtilpasning; forbedring er foreløpig ubevist.

Aktuell kvittering og diagnose står i
`/home/andre2/GX1_RUNS/GX1_NATIVE_TA_FROZEN_TRAIN_READOUT_PREPARATION_20261201_001`
(FROZEN_TRAIN_DIAGNOSIS_001.json); alle eksakte refs står i NEXT_RUN_POLICY.
175kildeeiere/65aktuelleCPUtester kvalifiserte den gjennomførte read-onlyruten.
Første ikke-forbrukende preflight feilet signertquerytimeout; originaler beholdt,
frisk signertquery/NVML og uendretguard bestod før faktisk admission. Ingen
restart eller avslappede vakter. Underliggende sjeldne telemetritrigger UNKNOWN.

## Seneste status: kampanjen avsluttet med EARLY_STOP

Kampanje `NATIVE_V3_M5_TECHNICAL_ONLY_30EPOCH_20261129_002` er fullført og
TERMINAL: EARLY_STOP etter5epoker/18470logiskeoptimizeroppdateringer,
bad_epochs3. Maks30 var et tak; avtaltpatience3/min_delta.0001 avgjorde stopp.
Ingen videre trening eller relansering av denne terminale kampanjen.
Alle seks globale flagg erfalse,012CLOSED_CONSUMED_COMPLETE/rem0/relaunchfalse,
modellprosessen er borte. RESULT/TERMINAL erCOMPLETE/exit0/errornull,alle6bookends
true/firewall0. Ingen GPU-/host-/telemetristopp i denne siste kjøringen.
Epoke5 brukte6705.736s=1t51m46s inklusivefullTRAIN+VAL, før operator/FINAL-overhead.

011/EPOKE4→012/EPOKE5: M5utviklingsVALBCE.6880763886→.6884049752;
sideaccuracy53.8837%→53.8083%, motalltidUP51.6537% på22556sertifiserteetiketter.
Ep5balansertM5accuracy53.3539%, Brier.2476360560. Fire→fem eringenforbedring.
M5activityforutsierfortsatt100%ACTIVE vedfastterskel; accuracy92.0820%
matcherklassereferansen/balansert50%. Brier.06968361 viseratsannsynligheter
måvurderesseparatfraklasseved0.5. HøyereTFharfortsattsterkUP-/ACTIVE-skjevhet.
Dette er Jan–Jun2026utviklingsVAL, ikkehandelsaccuracy ellerbekreftetedge.

BEST erfortsattepoke2, BCE.6881483640838206. Ep4varrawlavere(.6880763886),
menforbedretikkevalgtBESTmedmin_delta.0001 ogoppdaterte derforikkeBEST.
Epoke3/4/5 gaingenkvalifisertforbedring→bad3→EARLY_STOP, sombestilt.
BESTs historiskeaccuracy ble ikke lagret i kampanjen. Ny, autentisk score-only
måling ovenfor gir nå BEST2s egne tall; ep5accuracy tilordnes aldri BEST2.
BESTlastesikke tilbakeunderfit; originalBEST-/LAST-vekterogallekvitteringerbeholdes.

TerminalLAST:012/EPOCH005_COMPLETE_CAMPAIGN.json SHA
`b689aaddd6059f85d5d203b7966ce12d41aafc46a0ebda4b215d23ebc63ccddd`.
ValgtBEST:005/EPOCH002_COMPLETE_CAMPAIGN.json SHA
`a04129badce0c64be4e9f4d90ebb6c5ee2b0b68d562092db1fe11546a206e78e`.
012FINALerfysiskverifisertpåseparatMac ogregistrert; eksaktefulle refs står i
NEXT_RUN_POLICY. IngenPCrestart, fabrikkinitialisering eller nykampanje her.

Rapportering bleutelatt da kampanjeVAL blelaget i017e53c94;det varenrapport-
mangel, ikkeenbrukerbestiltdeaktivering. Q5s3rapportblokker girpåsamme137VAL-
forwards alle5TFs conditional-sideUP/DOWN ogkjentactivityACTIVE/FLAT:
accuracy/confusion/klassefordeling/fastekonstantreferanser/Brier/middelsannsynlighet.
Egnemasker,fastlogit>=0/tiepositiv,ukjentaldriFLAT. Ikke samlet3klasseaccuracy.
97faktiskeCPUtesterbestod;Q5binder164eiere. Strippes3blokkeneerheleengine
byte-identiskmedoriginal4830089d; ONLINE/BCE/earlystop/full10/forwards/trening
bleikkeforandret. De to ekte VAL-passene4/5 bestodfull10 ogallekildebookends.

AktuelleQ5-kvalifiseringer heterSOURCE_QUALIFICATION_005/QUALIFICATION_ACCEPTANCE_005/
CAMPAIGN_CONTRACT_005.json i
`/home/andre2/GX1_RUNS/GX1_NATIVE_TA_30EPOCH_PREPARATION_20261129_002`.
Siste status/sammendrag:
`/home/andre2/GX1_RUNS/GX1_NATIVE_TA_ACCURACY_REPORTING_PREPARATION_20261130_001`:
CAMPAIGN_EARLY_STOP_STATUS.json og EPOCH005_VALIDATION_BEHAVIOR_SUMMARY.json.
Samme mappe under separatMac GX1_BACKUP harfysisksikre metadata, originalVAL,
oppdaterteoverleveringerogektesammendrag. Eldrebytes/projeksjoner/FINAL beholdes.

Neste arbeid erlesendeanalyse avlagrede sannsynligheter/klassebias ogopprinnelige
TRAIN-/VAL-referanser før eventuellny begrunnetogseparatkvalifisertfit.
Statusforespørsel eller gammel30-epokersadgang åpnerikketerminalkampanjen.
Startmedbranch/log og `bash scripts/gx1_handover.sh --check` til/tmp;
lesdennesisteoverleveringogaktuellepolicyfelt. Rooterintegrator;eksaktterminal/
prosessoverstyrerprosa. Ingenlive/paper/handel/promotion eråpnet.

## Andre bevarte grenser

Arbeidsstedet er bare `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
Start med branch/log og `bash scripts/gx1_handover.sh --check` til `/tmp`.
Prosess/CLAIM/TERMINAL/eksakte kvitteringer overstyrer prosa. Root eier policy,
launch og samlet kontroll; agenter har avgrenset kildeeierskap.

Profilen beholder alle åtte genuine XAU-familier, M5/M15/H1/H4/D1 og fire egne
native D1-pris-/volatilitetsfelt.57 eksterne makrofelt og GC er utsatt; M1 er
ikke retningsinput. Alle354550 lagrede TRAIN-rader2021–2025/B96/3694steg,
34934 Jan–Jun2026 utviklings-VAL/B256/137forwards. Dette er ikke komplett rå-
markedskalender. Forseglet TEST fra juli brukes ikke. Ingen Entry/Exit/live/
paper/broker/ordre/spending/promotion eller fast taps-/holdetidsregel.

Uavbrutt full epoke2+VAL tok6615.359s=1t50m15s ved200W; operator/SOURCE/FINAL-
overhead kommer utenom. Én måling er ingen fremtidig makstidsgaranti.
Telemetristopp007 ble bevart som feil og sikret i FINAL; eksakt bridge-task-
omstart gjenopprettet12/12 signerte svar. Gammel hengtrigger er fortsatt UKJENT.
Helperstderr blir nå bevart;2s signert forespørsel, nonce/signatur og alle vakter
består. GPU75C/minne80C/VRAM12GiB,CPU80C/125W,hostminne/commit8GiB,
20G/512M/8tråder/tasks128 og12000/11970s beholdes. Stabil NN ses omtrent hver
15.–30.minutt uten ekstra modellrunder eller arbeid for å fylle ventetid.

Fullinventar/oppryddingsrapporten er bevart i
`/home/andre2/GX1_RUNS/GX1_WHOLE_PROJECT_AUDIT_20261130_001` og fysisk på separat
Mac under tilsvarende GX1_BACKUP-mappe.365.09GB XAU ble inventert;1.33GB ble
faktisk slettet gjennom en ny forbrukt retention-plan. Ingen påstand om hundrevis
avGB slettet eller at hele resten er nødvendig. Større historisk referansebundet
lagring er beholdt. Aktive inputs, råkilder, originale bevis og checkpoints er
beskyttet; videre DATA/RUNS-opprydding krever retention-eieren og ny eksakt plan.
Historisk20punkts13PASS/3FAIL/4UNKNOWN og17870 klokkeavvik er ikke ommerket løst.
Teknisk konsistens, utviklings-VAL, senere generalisering og realisert økonomi
holdes atskilt.
