# CURRENT HANDOVER — GX1, 30.11.2026

## Seneste grense: manglende modellrapportering rettet

Kampanjens VAL-rute ble laget i017e53c94 med bare BCE-rapportering. Accuracy
ble ikke slått av senere; den ble aldri koblet inn i denne nye ruten. Dette
var en reell rapporteringsmangel og skulle ha blitt fanget før hovedtrening.
Modellens fem side-/aktivitetshoder og genuine indikatorer var fortsatt aktive.

På brukerens krav ble009 kontrollert stanset med pidfdSIGTERM. RESULT/TERMINAL
er autentisk FAILED_CONSUMED, alle seks bookends true, firewall0. Normale
ressursvakter rapporterte ingen stopp/fatal.009 er lukket/rem0/FINAL-verifisert
på separat Mac; aldri relanser009. Siste varige punkt er global14336,
epoke4 batch3254/3694.14361 steg var observert;25 ulagrede steg må gjentas.
Tre hele epoker er fullført. Det gjenstår440 TRAIN-steg mot14776 og heleVAL.
Registrert LAST er009/UPDATE014336_CAMPAIGN.json SHA
`384859254353cc9ac998d074c7142d21d2f8e4627d211ff9de1b7805fbe700bd`.

Q5 legger tre rapportblokker i eksisterende evaluate_validation. De gir per TF
M5/M15/H1/H4/D1: conditional-side UP/DOWN og separat kjent activity ACTIVE/FLAT,
accuracy/TP/TN/FP/FN, sanne/predikerte klasseantall, konstante klassereferanser,
Brier og gjennomsnittlig positiv sannsynlighet. Hver oppgave bruker egen ekte
maske; ukjent side gjøres aldri FLAT. Fast logit>=0;0 er positivklasse. Dette
er to binære diagnostikker, ikke samlet treklasse-/handelsaccuracy. AUC måles ikke.

Alle137 vanlige VAL-forwards gjenbrukes; ingen ekstra modellpasseringer. Når
rapportblokkene fjernes er hele motorfilen byte-identisk med original4830089d.
BCE/full10/modus/tellere/retur og all trening/ONLINE-funksjon er bevart.97 faktiske
CPU-tester bestod (32 eksisterende motor,6 nye metrics,23 ny kvalifisering og
36 beholdte telemetritester). Én foreldet Q4-prepareassertion er eksplisitt
ersattet av Q5-test; ingen skjult generell testutelatelse. Første Brier-test-
orakelfeil er bevart; referansen er rettet til deklarert faktisk F32-sigmoid.
Metadatabyggeren målte0CUDA/Module/NPZ/PT/modell/optimizer og skapte ingen plan.

Q5 binder164 eiere og den eksakte rapporteringsprojeksjonen. Ingen ny INITIAL,
normalisering, prior, target, modell-/tapsoppskrift eller treningstrajektorie.
Kvalifiseringen heter SOURCE_QUALIFICATION_005.json/QUALIFICATION_ACCEPTANCE_005.json/
CAMPAIGN_CONTRACT_005.json i
`/home/andre2/GX1_RUNS/GX1_NATIVE_TA_30EPOCH_PREPARATION_20261129_002`.
Nye kode-/test-/pause-/projeksjonsbevis og rapport ligger i
`/home/andre2/GX1_RUNS/GX1_NATIVE_TA_ACCURACY_REPORTING_PREPARATION_20261130_001`.
Eksakte SHAer står i NEXT_RUN_POLICY. Alle162 originale Q4-kilder er bevart i
SOURCE_BEFORE og i009s fysiske FINAL. Originale kvitteringer/checkpoints beholdes.

Ved dette snapshotet er alle seks flagg false/ingen NN. Etter commit/push skal
fersk Q5-plan010 videreføre14336→14776, samme kampanje002, og produsere første
faktiske accuracy i EPOCH004_VAL.json. Tallene er ikke målt ennå i dette snapshotet.
Ingen endring av fryst kilde/HEAD/policy under NN. Resterende normaliserings-/
preflight-/SOURCE-/snapshot-/admisjons-/maskinvarekrav består uendret.
Maks30/patience3/min_delta0.0001 på M5 sertifisert-side middel-BCE er uendret.

Siste komplette utviklings-VAL: baseline0.6926576095753939,
ep1 0.6886108415196351, ep2/BEST 0.6881483640838206,
ep3 0.6881863880393183 og bad_epochs1. Historisk trent accuracy ble ikke lagret
og kan ikke finnes på i ettertid. Første ekte nye måling må leses fra faktiskVAL.
200W target/250W nødstopp, samme alle åtte familier/femTF/egne D1-felt og TEST-segl.
Hardreset uten RESULT/TERMINAL forblir ukvalifisert. Korrekte tekniske tall er
ikke bevist generell prognoseverdi eller handelsedge.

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
