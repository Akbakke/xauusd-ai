# CURRENT HANDOVER — GX1, 30.11.2026

## Aktivt mål: accuracy og UP-/ACTIVE-skjevhet — ufullført

Det faste to-pass-forsøket er COMPLETE og forbrukt; målet er fortsatt aktivt
og IKKE oppnådd. Alle6globale treningsflagg er false, ingen modell er aktiv.
Aktiv stage: `native_ta_frozen_train_readout_preparation_20261201_001`.
Root eier policy/launch. Ingen tredje pass eller relansering av gamle planer.

Fast EPOCH002/cursor7388 er evaluert på samme34934 Jan–Jun2026utviklingsVAL-
issues/masker/støtte som opprinnelig BEST2. To fulle TRAIN-pass2021–2025 med
354550rader/pass, alle5TF/åttefamilier/frosneinputs, eneste treningsendring P||P
(privatPCG64-frø20261130, hele3694B96-batcher inkl22rader, intakt rad-/vindusorden).
Faktisk fysisk7406updates omfatter18gjentatte etter telemetristopp; logisk7388.

Fryst COMPARISON_SPEC E2 SHA5e8c0914c2cd7338f5e136d03e00be48787c77430f1ead9c7b0957aec1827e97
og FIXED_ENDPOINT_COMPARISON_002.json gir samlet FAIL, bekreftet uavhengig.
Side makroaccuracy53.4638→53.6695%, balansert51.5178→51.8046%,
AUC.530887→.569105, Brier.251215→.246169; maksimal absmeanbias8.23→4.96pp.
Men M5accuracy54.0920→53.7418%, balansert53.9421→52.9014%, og predictedUP
54.6639→75.5054%. M5-AUC/Brier bedres, men terskeltreff/skjevhet er ikke løst.
Activity makroAUC.720167→.717892 og Brier.092047→.093740 regresserer også.
Ingen påstand om generell UP-/ACTIVE-forbedring eller endret PASS-grense.

Sluttsegment003 COMPLETE/exit0/errornull/6bookends true/firewall0/TEST0,
3694updates+137VALforwards, all10 uendret på VAL.6641.196s=1t50m41s ved200W.
PeakGPU64C/minne72C/draw191.06W/VRAM10831MiB; ingen stopp i siste segment.
FINAL394medlemmer fysisk verifisert på separatMac og registrert, SHA
8df505672c73d7dd8882207ff299ae9c590c9d7535795ad6816eca1f89c3cd27.
Første segment001 fikk signertquerytimeout2s/0bytes, SIG15/all6bookends true;
LAST3072 ble kvalifisert og fysisk sikret før ny002 gjenopptok622updates.
Ingen restart, alle feil beholdt. Faktisk3090+622+3694updates; ingen hardreset-
gjenopptak påstått. Historiskquerytrigger er UNKNOWN; frisk tjeneste og
signatur/nonce/2s/7s/allevakter bestod før nye ROOT/CLAIM.

Neste konkrete mangel er frosne endelige TRAIN-logits for ny CP2: de online
TRAIN-tallene under skiftende vekter er ingen erstatning. Én ny score-onlyplan
skal måle alle354550TRAIN-rader/1385B256-forwards,1restore/1parvisarkiv,
0updates/backward/VAL-model-forwards/VAL-truthdekoding/TEST. Den delte genuine
featurecachen inneholder også VAL-rader; bare TRAIN-packets og TRAIN-fasit brukes.
Ingen kalibreringsfit er åpnet. Eldre BEST2s ekte TRAIN-logits er allerede lagret.
Eventuell senere kalibrering må velges fra TRAIN og måles på samme fulle
Jan–Jun-kohort; ingen snevrere kohort eller VAL-tilpasset terskel. Monoton
kalibrering endrer ikke AUC og kan alene ikke reparere aktivitets-AUC-fallet.
Gamle hoder kan ikke flyttes til nye hiddenstates og kalles gamle outputs.

E3 `/home/andre2/GX1_RUNS/GX1_NATIVE_TA_FROZEN_TRAIN_READOUT_PREPARATION_20261201_001`,
SOURCE_DESIGN SHA0b74a8ca9f261a80e4b5f2800b713ed75e215ded908fe60c61730a6c8aabd702.
Kun separat read-onlyautoritet og valgfri batch_order i eksisterende restore-
validator/eksakt vaktrute er nå kildekvalifisert; modell/step/loss/optimizer er
uendret.175eiere/65aktuelleCPUtester PASS (ny18 +vakt40 +legacyrestore7).
Første nye CPUjobb fant manglende training_objective-profilmerking; den ble
rettet før NN og opprinnelig1FAIL er bevart, supersedert uten dobbelttelling.
Aktuell seks-API ekte fullmetadatabygger bestod uten CUDA/Module/NPZ/PT/modell/
optimizer; ingen plan/ROOT/CLAIM/admisjon publisert. QSHA
b08d98f4735934d0c42f2dd7253cc406ed769791b7a1f81f27183e68e5967366,
METAPROOFSHA2b0a7288b501ab8defd3a2db584f0d693c9c00d8fdfb5f95dc13b7eb20e575d0.
Egenfriskpreflight, fysiskSOURCE og evaluering-onlyadmisjon gjenstår; alle seks
globale flagg og egenVAL-/trening-/optimizeradgang beholdesfalse.
E2s gyldige metadatafix bevarer target_contract. Forbrukt mislykket REF001 er
fysisk bevart; ekte002 REF2/INT1/COLD1 gav4updates og bitidentiske all10bevis.
Original30-epokerskampanje nedenfor forblir terminal. TEST er forseglet.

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
