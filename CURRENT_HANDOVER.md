# CURRENT HANDOVER — GX1, 30.11.2026

## Aktivt nytt mål: bedre accuracy og mindre skjevhet

Brukeren bestilte30.11 et nytt mål for bedre prognosekvalitet og mindre
UP-/ACTIVE-skjevhet på M5/M15/H1/H4/D1. Målet er opprettet og aktivt.
Ingen ny fit er startet. Alle seks globale flagg erfalse; terminalkampanjen
nedenfor beholdes avsluttet. Aktiv policy-stage er
`native_ta_accuracy_bias_preparation_20261130_001`.

Første avgrensede arbeid er lesende diagnose av ekteTRAIN-priorer, objektiv,
gradienter og batchrekkefølge, samt kvalifisering av én ny score-onlyplan:
BEST2 på hele354550TRAIN-rader2021–2025, og samme34934utviklings-VAL-rader
for opprinneligBEST2/epoke4/epoke5.1796forwards, null optimizersteg/backwards,
null nye targets/normalisering/priorer, ingen TEST. Den må binde originale
checkpoints/full10/eksakt kilde og ha egen engangsadmisjon før kjøring.
AUC, balansertaccuracy, klassevisrecall, log-tap, Brier og kalibrering skal
skille rangering fra terskel og ekte klasseskift. Ingen klassekvoter eller
ukjent→FLAT. En eventuell ny fit krever først en falsifiserbar minste endring
og separat kvalifisering; den terminale kampanjen relanseres aldri.
Design/bevis samles i
`/home/andre2/GX1_RUNS/GX1_NATIVE_TA_ACCURACY_BIAS_PREPARATION_20261130_001`.
Root eier policy/launch; avgrensede agenter undersøker diagnose og score-onlyrute.


Måleruten er nå kildekvalifisert:169eiere,88unike fokuserte CPUtester PASS
(14metrics+28nyeste livssyklus+46uendrede vakter;26eldre overlapp teller ikke).
SOURCE_QUALIFICATION.json SHA8f958dfc032b497644ee5282fe0b8caf9af9828567e2567863d37d24ebaf354f;
FINAL_METADATA_PROOF.json SHAc1845b60d8e848e4e6866adf95ac3b133e6ebcd1e4a3b4d17ec30b4b78eb4f44.
Ekte fullmetadatabygger validerte alle tre opprinnelige checkpoints/produsenter/
fysiske FINAL med seks forbudte API-er fanget:nullCUDA/Module/NPZ/PT/modell/
optimizer-konstruksjon. Ingen plan/ROOT/CLAIM/admisjon ble skapt av beviset.
Bare nye score-onlyeiere og en eksakt egen vaktrute er lagt til. De to gamle
vaktfilene kan reverseres byteeksakt til Q5; numerisk modell/treningskode,
terminalkampanje og opprinnelige kvitteringer er uendret. Egen ny admisjon
kreves fortsatt. Aktuelt effekttarget200W må bekreftes både signert og medNVML;
250W-nødstopp og alle gamle varme-/minne-/tidsgrenser beholdes.

Diagnosen fant ekte positiveTRAIN-priorer og M5-prioriterttap, ingen påvist
frakoblet gren eller maskeringsfeil. D1s238858TRAIN-siderader deler875targets;
målingen er radvektet, ikke uavhengige markedsutfall eller likt vektede targets.
Kronologisk hale er merUP-tung; rekkefølgeeffekt er en testbar hypotese, ingen
bevist årsak. FullTRAIN og identisk utviklingsVAL scores før valg av én endring.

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
BESTs historiskeaccuracy bleikkelagret; ep5accuracy tilordnesaldriBEST2.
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
