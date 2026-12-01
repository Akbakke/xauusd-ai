# CURRENT HANDOVER — GX1, 01.12.2026

## Aktivt mål: accuracy og UP-/ACTIVE-skjevhet — 10 av11 krav, ufullført

Siste002-kalibreringsforsøk er faktisk COMPLETE og terminalt. Root eier
policy/launch. Ingen fit/modell aktiv; alle6globale flaggfalse og ingen gammel
plan kan relanseres. TEST er fortsatt forseglet. OriginalNN-kampanje og to-pass
NN-forsøk er terminale; ingen tredje pass eller nyGPU-epoke er kjørt.

På samme34934 Jan–Jun2026utviklingsVAL-issues/masker er M5accuracy54.0920→
54.5265%, balansert53.9421→54.2220%, AUC.554388→.561664, Brier.247510→.246883.
Alle5tidsrammers sideaccuracy/balansertaccuracy/AUC/Brier er bedre enn original
BEST2. Makroaccuracy53.4638→54.4861%, balansert51.5178→53.2415%,
AUC.530887→.569105, Brier.251215→.245420 (under TRAIN-prior.249445).
Maks abs(meanUP−faktiskandel)8.228→2.019pp. M5predUP er59.35% mot faktisk51.65%;
M15/H1/H4 har fremdeles tydelig UP-terskelskjevhet. Ikke kall skjevhet løst.

ACT-makroBrier.092047→.091385, maksprobabilitetsbias7.649→4.145pp og balansert
accuracy50.1917→51.8729%, men ACT-AUC.720167→.717909 feiler fortsatt. Dette er
ENESTE av11 frosne krav som feiler. M5/D1 er fortsatt100%ACTIVE ved fast0.5;
ACTaccuracy88.875% er lavere enn kontroll89.017%. Streng samletFAIL beholdes.
Resultatet er reell utviklingsforbedring, ikke uavhengig generalisering/edge.

35parametere ble tilpasset én gang på alle354550 lagrede TRAIN-rader2021–2025:
5sideoffsets +5×5ACT-logitvekter/5bias, fastACT-ridge.01, egnefasitmasker.
Koeffisientene ble forseglet før én fullVAL-avlesning. NycompositeINITIAL
verifiserte fullTRAIN-identitet førfit og VAL-identitet etterseal. Reload/full/
256-chunk-prediksjoner er bitidentiske. Ingen kvoter/terskelsøk/HPO/VAL-fit.
Faktisk11.198s CPU-jobb,0NN-forwards/optimizer/backward/PT-load/TEST, alle6
bookends true/firewall0/forbudteNNforsøk0/exit0/errornull.95aktuelleCPUtester
+obligatoriskEntry-commitkontroll PASS. SOURCE ogFINAL er fysisk verifisert på
separatMac/registrert; FINAL SHA
 d4510b906eccec9addb7b486510380cd48ac1456e4b77d88fecf164dbad693a8.
Host/GPU-vakter bestod: CPU40C/24.98W, GPU37C/minne44C/draw31.82W.200W-target
og alle eksisterende grenser er uendret. Ingen PC-/tjenesterestart her.

Arbeid/evidens:
`/home/andre2/GX1_RUNS/GX1_NATIVE_TA_STRUCTURED_CALIBRATION_PREPARATION_20261201_002`
og `NATIVE_TA_STRUCTURED_CALIBRATION_20261201_002` (modell, INITIAL/seal, scores,
FIXED_COMPARISON og PREDICTION_REPRODUCTION). Eksakte refs i NEXT_RUN_POLICY.
Første001-admisjon feilet før ROOT/CLAIM/NPZ/fit på path-vs-SHA-snapshotfeil;
originalplan/SOURCE/snapshot/feil er bevart og lukket. MinimalSHA-rettelse og
2regresjonstester ble kvalifisert i ny002 før faktiskfit. Ingen gammel relaunch.

Neste og faste kandidat er et0-fit sannsynlighetssnitt:002-SIDE beholdes
bitlikt; ACT er0.5×genuinoriginalBEST2-sannsynlighet +0.5×002-kalibrertnyACT.
Vektene er låst før avlesning; ingen nye offsets, VAL-fit eller vektsøk. Ny
ONLINE-profil krever to fryste backbones; fremtidig inferenskostnad er umålt.
Én helTRAIN-baseline før samme fulleVAL,0NN/fit/TEST, alle6globaleflaggfalse.
Kilde/matematikk/proveniens er peerreviewet;182eiere/109aktuelleCPUtester PASS i
`GX1_NATIVE_TA_FIXED_POOL_PREPARATION_20261201_001`. Ingennyavlesning er åpnet.
Dette bruker settutviklingsresultater til design og er ingen uavhengig bekreftelse.

Den forutgående2-passNN-kandidaten brukte hele354550rader2021–2025/pass ved200W;
uavbrutt pass2+VAL tok1t50m41s. Lagringen er ikke komplett råmarkedskalender.
Den genuine frosneTRAIN-avlesningen etterpå hadde1385forwards/1075.753s og
fysiskFINALca32971d...; alleoriginalinputs/vekter/kvitteringer beholdes.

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
