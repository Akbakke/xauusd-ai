# CURRENT HANDOVER — GX1, 30.11.2026

## Aktivt mål: bedre accuracy og mindre UP-/ACTIVE-skjevhet

Brukerens nye mål30.11 er aktivt. Første ekte checkpointmåling er fullført,
CLOSED_CONSUMED_COMPLETE og fysisk FINAL-verifisert på separat Mac. Ingen
modellprosess er aktiv; alle seks globale treningsflagg er false. Den gamle
30-epokerskampanjen nedenfor er fortsatt terminal og skal aldri relanseres.
Aktiv stage: `native_ta_batch_order_preparation_20261130_001`.

Scorer001 evaluerte opprinnelig BEST2 på alle354550 TRAIN-rader2021–2025,
og opprinnelig BEST2/4/5 på identiske34934 utviklings-VAL-rader Jan–Jun2026.
1796 ekte forwards, tre full10-restores, fire parvise arkiver, null optimizer-
steg/backwards/TEST. Alle seks bookends og original checkpoint-immutabilitet
bestod; firewall0. Målingen tok1393.647s. GPU topp62C/minne70C/draw189.63W,
200W-limit; ingen stopp. FINAL er registrert i policy. Ingen ny fit er startet.
88 unike fokuserte CPUtester og ekte seks-API metadataprobe bestod før kjøring.
En første ikke-konsumerende maskinvarepreflight fikk2s telemetritimeout uten
Pythonbarn/ROOT/CLAIM/admisjon. Originale logger er bevart. Friske signerte
svar og ny preflight bestod; ingen tjeneste-/PCrestart eller vaktendring.

Nå faktisk målt for valgt BEST2: M5 VAL accuracy54.0920%, balansert53.9421%,
AUC.554388, Brier.247510 mot frossenTRAIN-prior.249755. Activity-AUC.742205
selv om fast.5-terskel sier100%ACTIVE; dette er egne binære oppgaver, ikke
samlet markeds-/handelsaccuracy. H4/D1 side er svake også på frosset TRAIN:
AUC.49825/.50752 og Brier.26782/.25756 mot prior.24715/.24798. MeanpUP er
12.80/9.47 prosentpoeng over faktisk TRAIN-prevalens. Dette er ikke bare
VAL-skift. Online TRAIN-tall var skiftende vekter, ikke endelig modell.

Neste vedtatte, avgrensede hypotese er bare batchrekkefølge: to fulle passer
fra samme genuine fabrikk-INITIAL, samme tap/AdamW/B96 og alle femTF, med en
forhåndsbestemt etikettuavhengig permutasjon av hele3694 batcher, gjentatt
som samme P||P i begge pass; privat PCG64-frø20261130.
Bevar radrekkefølge inne i batch/vinduer og den ekte22-radersbatchen. Sammenlign
7388 updates med opprinnelig BEST2, samme masker/VAL og accuracy/balansert
accuracy/klassevis recall/AUC/Brier/log-tap/meanbias. Årsak og forbedring er
ennå ubevist. Ingen klassekvoter, VAL-tilpasset terskel eller ny fitadmisjon.
Gjenbruk eksisterende steg/full10/INITIAL og kvalifiser minste plan/kildeendring.
Design og autentiske før-snapshots ligger i
`/home/andre2/GX1_RUNS/GX1_NATIVE_TA_BATCH_ORDER_PREPARATION_20261130_001`;
SOURCE_DESIGN SHA bb696d93b93beeb300e4d339591551a7daa9627afc39c507fdb8383d98f047f4.
Genuin REF2/INT1/COLD1-kvalifisering er fire tekniske updates, aldri MAIN-vekter.
Ny kilde er fryst med172 eiere og118 fokuserte CPUtester PASS. Seks-API
aktuell metadataprobe på ekte REF-planbygger bestod, null CUDA/Module/NPZ/PT/
modell/optimizer-konstruksjon; ingen plan/ROOT/CLAIM/admisjon ble skrevet.
SOURCE_QUALIFICATION SHA4e868a8e68b6864f02bd3ab78aebc3047f82317a2c21606250918619f38662ca;
FINAL_METADATA_PROOF SHA7e175ae191940b25c845a56cacc3e7cdf0292a4239a1c8b927f0310dab638b85.
Ekte fire-stegs kvalifisering er fortsatt PENDING, ikke et ferdig PASS.
COMPARISON_SPEC SHA4c1469d4b74d42da521de3304a549f079d6d21b65481da349ff99a1665131e11
er fryst før NN: bedre side-makro accuracy/balansert/AUC/Brier og mindre
meanbias, behold M5 og aktivitetskvalitet; kalibrering alene fullfører ikke målet.

Design, kvitteringer, diagnose og originale feillogger:
`/home/andre2/GX1_RUNS/GX1_NATIVE_TA_ACCURACY_BIAS_PREPARATION_20261130_001`.
Faktiske parvise resultater/score:
`/home/andre2/GX1_RUNS/NATIVE_TA_ACCURACY_BIAS_EVALUATION_20261130_001`.
`FIXED_CHECKPOINT_DIAGNOSIS.json` og eksakte refs eies av policy. Ingen løfte
om bedre læring, senere generalisering eller økonomisk edge følger av PASS.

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
