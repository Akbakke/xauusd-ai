# CURRENT HANDOVER — GX1, 30.11.2026

## Seneste grense: fire epoker og faktiske modellmålinger

Samme kampanje002 har fullført4epoker/14776logiskeoptimizeroppdateringer.
011 ble COMPLETE/exit0 med eksakte440resterendeTRAIN+137VAL-forwards,
34934VAL-rader/22556sertifiserteM5-sider, alle6bookendstrue/firewall0,
full10 uendret og TESTubrukt. Prosessen er borte; FINAL er fysisk verifisert
på separat Mac og registrert. LAST er011/EPOCH004_COMPLETE_CAMPAIGN.json;
eksaktref står i NEXT_RUN_POLICY. Alle seks flagg erfalse ved dette snapshotet.

Første faktiske accuracy fra ordinær Jan–Jun2026 utviklings-VAL:

| TF | Side-accuracy | Alltid UP | Predikert UP |
|---|---:|---:|---:|
| M5 |53.8837%|51.6537%|61.4870%|
| M15 |53.5086%|51.9829%|71.8455%|
| H1 |53.5858%|53.2380%|96.1938%|
| H4 |53.8089%|53.8979%|96.0032%|
| D1 |52.0180%|52.0180%|100%|

Dette er conditional-side på egne sertifiserte masker, ikke samlettreklasse-
ellerhandelsaccuracy. M5balansertaccuracy53.5076%, Brier0.2474747. M5activity
vedfast0.5 velger100%ACTIVE:accuracy92.0820%==alltidACTIVE,balansert50%.
Dette beviser ingen faktiskFLATklassifisering. Samtidig eraktivitetensBrier
0.0690399 bedre enn selv beste konstante sannsynlighet på sammeVAL0.0729106;
ikke konkluder at sannsynlighetene er uteninformasjon fra terskelen alene.
AUC er ikke målt; TEST/generalisering og økonomiskedge erikke bevist.
H4/D1 erfortsattsterktUP-skjeve og oppfyllerikke alene målet omnyttigealleTF.

BCE: baseline0.69265761 →ep1 .68861084 →ep2 .68814836 →ep3 .68818639
→ep4 .68807639. Ep4errawlavest, men forbedringen.00007198 fraBEST2 erunder
forhåndsvalgtmin_delta.0001; derforBEST2/bad_epochs2. Detteerikke en portfeil.
Nesteepoke måslå valgtBEST medavtaltminimum, ellerspatience3 girEARLY_STOP.
Ingen etterfølgende terskel-/taps-/oppskriftsjustering foråjage nye målinger.

Rapportering bleutelatt da kampanje-VAL blelaget i017e53c94;det varingen
senereav/på-deaktivering. Q5 legger3beskrivenderapportblokker i sammeVAL-pass:
sideUP/DOWN og separatkjentactivityACTIVE/FLAT,accuracy/confusion/sann+predikert
klassefordeling/fastklassereferanse/Brier/middelsannsynlighet påalle5TF.
Ukjent bliraldriFLAT; fastlogit>=0/tiepositiv. IngenekstraNN-forwards.
Strippesblokker erengine byte-identiskmedoriginal4830089d. BCE/modus/full10/
tellere/retur/trening/ONLINE erbevart.97faktiskeCPUtesterbestod; Q5binder164eiere.
Kvalifisering/metadataprobe målte0CUDA/Module/NPZ/PT/modell/optimizer og ingenplan.

Q5 SOURCE_QUALIFICATION_005/QUALIFICATION_ACCEPTANCE_005/CAMPAIGN_CONTRACT_005
ligger i `/home/andre2/GX1_RUNS/GX1_NATIVE_TA_30EPOCH_PREPARATION_20261129_002`.
Nye bevis/CPUtester/projeksjoner/pause/ekteVAL/sammendrag/tolkning ligger i
`/home/andre2/GX1_RUNS/GX1_NATIVE_TA_ACCURACY_REPORTING_PREPARATION_20261130_001`.
FIRST_REAL_VALIDATION_BEHAVIOR_SUMMARY.json SHA
`e7ff829269b6e35e5ba9d3a3d134d17b9744d1c42b804a383cb0dcb2c96af249`.
Samme mappe under separatMac GX1_BACKUP harfull metadataarkiv/manifest/F_FULLFSYNC
og uavhengigmedlemsreadback. Originale162Q4-sourcebytes erbevart iSOURCE_BEFORE
og009FINAL; nye raporteringskilder/checkpoints/VAL er i011SOURCE/FINAL.
010bleavvistførCLAIMpåsignerttelemetritimeout ogpensjonert;aldri relanser010.
Treetterfølgendeferske2sforespørslerbestod og011sin egen signertepreflightbestod.
Rawavvisningen erbevart; ingen vakt/timeout bleomgått.

Neste:commit/pushdenneeksakteoppdateringen ogvidereføre LAST14776 gjennomfersk
plan012ogvanligpreflight/SOURCE/snapshot/admit, samecampaign/max30/patience3.
BarefaktiskCLAIM/prosess/guard viser livekjøring; ingenkilde/HEAD/policyendring
underNN. Metadatakonsistens erstatterikke måltprognosekvalitet.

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
