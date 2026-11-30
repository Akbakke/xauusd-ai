# CURRENT HANDOVER — GX1, 30.11.2026

## Aktivt mål: bedre accuracy og mindre UP-/ACTIVE-skjevhet

Brukerens mål30.11 er aktivt. Ingen full ny fit er startet. Alle seks globale
flagg er false og ingen modellprosess er aktiv. Aktuell stage:
`native_ta_batch_order_preparation_20261130_002`. Root eier policy/launch.
Den gamle30-epokerskampanjen nedenfor er terminal og relanseres aldri.

Den ekte score-only001 er COMPLETE/CLOSED og fysisk FINAL på separat Mac:
BEST2 på354550TRAIN-rader2021–2025; opprinnelig BEST2/4/5 på samme34934
Jan–Jun2026 utviklingsVAL-rader.1796 forwards,3full10-restores,4parvise arkiver,
0updates/backward/TEST,6bookends true/firewall0;1393.647s,200W-limit,
GPU-topp62C/minne70C/draw189.63W uten stopp. BEST2 er nå faktisk målt:
M5accuracy54.0920%, balansert53.9421%, AUC.554388, Brier.247510 mot
TRAIN-prior.249755. Activity-AUC.742205 selv om.5-terskel sier100%ACTIVE.
Dette er egne binære oppgaver, ikke samlet markeds-/handelsaccuracy.
H4/D1 side er svake også på fastTRAIN: AUC.49825/.50752, Brier.26782/.25756
mot prior.24715/.24798 og meanpUP12.80/9.47prosentpoeng over faktisk prevalens.
OnlineTRAIN var skiftende vekter og kan ikke erstatte disse endpoint-tallene.
Diagnose: FIXED_CHECKPOINT_DIAGNOSIS.json i accuracy/bias-forberedelsen001.

Vedtatt enkeltkandidat: samme privatePCG64-permutasjon P med frø20261130
gjentatt P||P i to fabrikkpass. Alle3694 heleB96-batcher inkl ekte22-radersbatch,
radrekkefølge/vinduer,354550rader,modell,INITIAL,tap,AdamW og alle5TF beholdes.
Fast endpoint7388updates/EPOCH002 sammenlignes med opprinnelig BEST2,
uansett intern BEST. Ingen frø-/checkpoint-/terskelsøk eller tredje pass.
Eksakte krav er fryst før NN i E2/COMPARISON_SPEC.json SHA
5e8c0914c2cd7338f5e136d03e00be48787c77430f1ead9c7b0957aec1827e97:
bedre makroaccuracy/balansert/AUC/Brier og mindre bias, behold M5 og
aktivitetskvalitet. Kalibreringsgevinst alene fullfører ikke målet.

Genuin REF001 ble FAILED_CONSUMED før første TRAIN-forward fordi nyplanen
manglet metadata.target_contract:1baselineVAL-forward/16rader,0updates/backwards.
Alle6bookends true/hardware frisk. Original INITIAL/feil/172kilder er fysisk
FINAL-verifisert, bindinga6bc873e69f3354aebb34668dcae83ad6fa51754042fae3a17c4bba4bb55a142.
001 er forbrukt og relanseres aldri. Minste rettelse bevarer opprinnelig
base.metadata.target_contract; faktiske step-/observer-innganger har regresjon.
172eiere,88 berørte CPUtester PASS og32 uendrede motortester gjenbrukt.
Motor522b253e er uendret; ingen modell-/loss-/optimizerkode endret i rettelsen.
Ekte seks-API REF002-metadatabygger bestod med null CUDA/Module/NPZ/PT/modell/
optimizer-konstruksjon og ingen plan/ROOT/CLAIM/admisjon publisert.
E2 SOURCE_QUALIFICATION SHA
faa6112c84f1a903e69f955a4ccf538c74f548035e4b8dfaee176d25c3566e4f.

Genuine002 REF2/INT1/COLD1 er nå faktisk PASS: fire optimizerupdates,
tre nye modeller/to restores, kontrollert egenpidfd-SIGTERM ved C1. Alle ti
REF-C2/COLD-C2-delbevis er bit-identiske, inkl modell/optimizer/RNG/trace/
posisjon/scores. Faktisk fysisk batch1176→359 er bundet til source-/issueSHA.
Alle tre SOURCE/FINAL er fysisk verifisert på separat Mac og registrert.
QA SHAa2ad137b1066a32f847028f4de1c5ea4f7ce88f0b415ff63c1572e9ddb95da41.
Ingen hardreset påstås kvalifisert; tidligere crossboot-mekanikk gjenbrukes
kun innen uendret numerisk omfang. Kvalifiseringsvekter brukes aldri i MAIN.
Aktuell faktisk MAIN-planbygger er også prøvd med seks forbudte API-er fanget:
null CUDA/Module/NPZ/PT/modell/optimizer, riktig target_contract og3694updates/
3968forwards i første pass, ingen plan/ROOT/CLAIM/admisjon publisert.
MAIN_METADATAPROOF SHAe3e1b9581672f60c19a7238d1b3169eaf17df40731e9ccbc4cb1e51c3560de7e.
Neste er eksakt MAIN-admisjon etter frisk preflight og separat SOURCE-backup;
fersk fabrikk, to hele passer/7388updates, ikke tredje pass. Gjenbruk original
heleTRAIN-INITIAL; ingen ny fullINITIAL-TRAIN-sweep. MAIN er ennå ikke startet.
Første signerte sensorlesning har to ganger gitt2s-timeout før barn/CLAIM;
originale feil beholdes. Friske svar/genuine preflight kreves fortsatt. Én
signert lesediagnose før canonicalguard gir ingen autoritet og endrer ingen
2s/7s-, varme-, minne-, effekt- eller tidsgrense. Ingen PC-/tjenesterestart.

E2: `/home/andre2/GX1_RUNS/GX1_NATIVE_TA_BATCH_ORDER_PREPARATION_20261130_002`,
SOURCE_DESIGN SHA15a2246b085d2911cf53c029477eb6796f8ce2e024ea75638198ea1dab9c733c.
Kausal rekkefølgeeffekt, faktisk kvalitetsforbedring, senere generalisering og
økonomisk edge er fortsatt ubevist. TEST fra juli brukes ikke.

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
