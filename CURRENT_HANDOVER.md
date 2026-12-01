# CURRENT HANDOVER — GX1, 01.12.2026

## Accuracy-/skjevhetsmålet: målt forbedring,11 av11 utviklingskrav PASS

Målet er gjennomført på de fryste utviklingspopulasjonene. Root eier policy/launch;
alle6globaleflaggfalse, ingen fit/modellaktiv og alle engangsplaner lukket/0/rem.
Ingen ny trening, tilpasning, TEST, live/paper eller promotion er åpnet. Dette er
utviklingsforbedring, ikke uavhengig generalisering, handelsaccuracy eller profitt.

På samme34934 Jan–Jun2026VAL-issues/masker som originalBEST2:

- SIDE: M5accuracy54.0920→54.5265%, balansert53.9421→54.2220%, AUC.554388→.561664.
- SIDE alle5TF: accuracy53.4638→54.4861%, balansert51.5178→53.2415%, AUC.530887→
  .569105, Brier.251215→.245420 (underfrystTRAINprior.249445).
- Alle5TFs SIDEaccuracy/balansert/AUC/Brier er bedre enn originalBEST2.
  Maksabs(meanUP−faktiskandel)8.228→2.019prosentpoeng.
- ACT makro: AUC.720167→.724749, Brier.092047→.090622,
  accuracy89.0170→89.0468%, balansert50.1917→50.6525%; maksprobias7.649→5.897pp.

Uavhengig29refs/JSON-kontroll bekrefter modell/seal/populasjoner/reproduksjon og
alle11 uendrede krav. Alle11forhåndslåste krav er PASS; originaleps/kriterier/kohorter er uendret.
109aktuelleCPUtester og obligatoriskeEntry-commitkontroller PASS. NySIDE-rangering
kom fra fastto-passNN, ikke kalibrering; sideoffsets bevarer AUC. Endelig profil
beholder002SIDE bitlikt og bruker fast0.5/0.5 sannsynlighetssnitt av original
BEST2ACT og002-kalibrertnyACT. Ingen vektsøk/nyfit/terskler/kvoter. Dettevalget er
DEV-informert; settutviklingsdata er ingen uavhengig bekreftelse.

Begrensninger: H4ACTAUC.731909→.724099 og Brier.092357→.093053 er svakere selv
om makrokravene består. M5/D1 er fortsatt100%ACTIVE ved0.5, H4SIDE93.80%UP.
Klasseterskelskjevheten er ikke løst. To genuine fryste backbones kreves;
fremtidig NN-inferenskostnad er umålt. Gamle hoder er ikke flyttet til nye states.
Alle åttegenuineXAU-familier/5TF/fireD1-felt/kausalitet beholdes i grunnmodellene.

Endelig avlesning `NATIVE_TA_FIXED_POOL_20261201_001` er COMPLETE/exit0/errornull,
6.504711s CPU,354550TRAIN-rader2021–2025 +34934VAL,4autentiskeparvisarkiver,
0NN-forwards/fit/optimizer/backward/PT-load/TEST. Alle6bookends true/firewall0/
forbudteforsøk0. NyfrystcompositeINITIAL ble forseglet førpayload, fullTRAIN-
baseline/reload/chunkbevis førVAL. SIDE/inputs er uendret og heleprofilens
reload/full/256chunk-prediksjoner er bitidentiske. Beregningsår er de lagrede
provider-radene; ikke komplett råmarkedskalender.

FysiskSOURCE ogFINAL er separatMac-verifisert og registrert; FINAL SHA
02fea5a9c2bb89372ac7d7f6b51e382c90d5706b61e4dc73061f4cee6623e04f.
Sisteguard: GPU37C/minne44C/29.05W, CPU39C/25W; 200W-target og alle vakter
uendret, ingen PC-/tjenesterestart. Resultatsammendrag/modell/kontroller:
`/home/andre2/GX1_RUNS/GX1_NATIVE_TA_FIXED_POOL_PREPARATION_20261201_001/RESULT_SUMMARY.json`
og `NATIVE_TA_FIXED_POOL_20261201_001`; eksakte refs i NEXT_RUN_POLICY.

Original30-epokerskampanje stoppet gyldig ved5epoker/EARLY_STOP; valgtBEST2 er
kontroll. Fastto-passNN gav forbedretSIDE men strengFAIL4krav;002TRAIN-kalibrering
på alle354550rader gav10/11, ACT-rangering gjenstod. Den faste poolen løste dette
makrokravet utenmerfit. Alleoriginalfeil/vekter/checkpoints/kvitteringer beholdes.
FørsteCPU001-admisjon feilet førROOT/CLAIM/NPZ/fit på snapshotpath-vs-SHA og er
lukket, SOURCE/snapshot bevart. MinimalSHA-fix+2regresjonstester ble kvalifisert
før faktisk002fit; ingen gammelplanrelaunch. Ingen5ACT-offsetprøve ble kjørt.

FullNN-pass2+VAL tok1t50m41s ved200W på hele354550TRAIN-rader2021–2025.
Operatør-/SOURCE-/FINAL-overhead kommer i tillegg; ingen generell2t-maksgaranti.
Målet er nå avsluttet. Senere uavhengig bekreftelse/inferenstiming eller nyfit er
separate oppgaver; ingen engangsplan kan relanseres fra dette ferdige målet.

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
