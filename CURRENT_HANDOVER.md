# CURRENT HANDOVER — TRAIN source and measured timing qualification

Arbeid bare i `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
Start med branch/log5 og `bash scripts/gx1_handover.sh --check`.
NEXT_RUN_POLICY.json er eneste arbeidsstatus; root eier policy, launch og Git.
E=/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001.

## Faktisk tilstand

Ingen aktiv tungjobb. Alle seks treningsporter er false; active/prepared=None.
Genuine WARM003 og COLD003 er COMPLETE, exit0, uavhengig gjennomgått og
fysisk FINAL-verifisert på Mac. Original HEAD var
36cb4d076253e6183650487f00614446830be745; originalplaner/Q/vekter/kvitteringer
bevares uendret. Aksept er
M5_PRICE_FACT_GENUINE_WARM_COLD_20261211_003_ACCEPTANCE_CORRECTION.json,
SHA48f052781b84ec21e123362784c51801e03de8c80238672d2f4b29f50946cd7c.
Første aggregat med kort display-SHA er bevart/superseded, ikke autoritet.

WARM003: 137,263164209s,2updates/3forwards/214rader,13gradientgrupper PASS.
RESULTb5dd11f5, TERMINALd5ff0b9f; FINAL11 manifest72da0bbc/receiptfb36afde.
COLD003:117,35281859s,1update/1forward22rader,1restore; fresh-process,
full10/outside og neste steg er bitidentiske med egen WARM003.
RESULT821ea954, TERMINALe94ce2a0; FINAL9 manifest279af723/receipt655924e5.
Faktisk boot25,2026-12-11T15:14:11.5000000Z; dette er ikke ny admission.
MekanikkPASS beviser ikke læring, full TRAIN-støtte, generalisering eller edge.
WARM001/002 feilet førCLAIM/payload/NN og er forbrukt/avbrutt, remaining0;
aldri relanser. Feilreceipts747f36e8/249fd7a3 og originale logger beholdes.
ForegroundSSH må beholdes til terminal; ikke detach WSL-jobben.

## Aktuelt arbeid og neste steg

Fryst003-kjøring er avsluttet. Minste nye endring implementerer én komplett
kronologisk TRAIN-pass og TRAIN_FINAL-readout, ekte separat INITIAL-referanse,
15checkpoints og eksakte tellere; ingen restore av gamle vekter. SCI er stengt
med SCI_SCOPE=None inntil faktisk fasetiming og eksplisitt ressursbudsjett.
TimingWARM004 endrer kun tidsobservasjon med monotonic/CUDA-synkronisering;
modellmatematikk, steg, recipe og opprinnelige full10-definisjoner bevares.
Nye004/privateSCI-kilder har235distinct fokuserte cappedCPU-casePASS:233
i første run og2 fixture-only rettelser i omkjøring. Ingen prodendring mellom
kjøringene. CPUreceipt PRICE_FACT_SCI_TIMING004_FOCUSED_CPU_20261211_001_RECEIPT.json
SHA2109efa658cb390d28d17c42dacaa44e181f1565a1c44c3124cce3dfc07ddce9.
Kildekvittering PRICE_FACT_SCI_AND_TIMING004_SOURCE_PREPARATION_20261211_001_RECEIPT.json
SHA289807e1f37ebc61192a859c9d1beffd310ece8b41a359930a231188b0f72a9d.
SCI-OPS-utkast er separate DRAFT-filer med lukkede None-holdere; ikke autoritet.

Neste: avslutt fokusert CPU/review, syntaks/stale-path/diffcheck; commit/push.
Publiser Q med full ny HEAD og faktiske source-eiere. Ny WARM004 krever fersk
helvertklarering, fysisk reboot, signert/NVML200W, metadata, egen SOURCE/Mac
og identisk komplett lukket preflight før én ny optimizeradmisjon.
Bruk målt B96/B22/oppstart/checkpoint-tid og INITIAL-totalen som uttrykkelig
merket readoutproxy til SCI-budsjett. Ingen oppdiktet presis ETA.
Deretter bind kvalifisert SCI-scope/OPS, ny Q/sourcebridge som separat validerer
original003 og ny kilde, fersk SCI-reboot/SOURCE/preflight og én ny cappedTRAIN.
Gjenbruk original DATA/targets/norm/INITIAL og beståtte kontroller.

## Baseline og ubeviste grenser

DATA001 og INITIAL_20261211_001 er COMPLETE og forbrukt. Modell568c685f,
M743949693,7250outputs/13hoder,354550TRAIN/B96/3694/tail22. INITIAL hadde
0updates og faktisk total7612,836656699s. Aksept23f59ce6, RESULT1d5d3308;
MacSOURCE434 d060d642/ed4cdaec og FINAL41 0f4853ae/03b19262 bevares.
Ufittet INITIAL er alltidUP52,7982%, lik alltidUP; ingen bevist prognosegevinst.
Auxquality/full_requested_scope er FAIL.17869 manglende strictTRAIN-slotter
mangler også i originalresponsene; full historisk kalender/asof er UNKNOWN.

Alle288 punkter5–1440min, femTF, åttefamilier, egneD1-felt,1617feltposter og
40TF-porter bevares. EXACT_ZERO/lokalFLAT/UNKNOWN/usikkerhet skilles.
M1 er forbudt. GC/MBP og57eksterne makrofelt er utsatt. TEST fra2026-07-01
forseglet, juni er bruktDEV. Ingen live/paper/broker/ordre/spending/promotion.

## Oppryddingsgrense og drift

Opprydding verifisert:251,164116610GB logiske filer på3090,68,497764751GB
påMac og9,927538353GB WindowsC. Ikke lik målt fysisk friøkning.
Retention004 DELETE_COMPLETE d9978f6c/originaleb63903e,30619filer/1006mapper,
174547651438logiskeB; målt friøkning145239592960B. Tre/karantene er borte.
Ti linkedworktrees fjernet. Alle238 kandidater og180 komponenter uten aktive
innkommende referanser er borte (indeks9669cd37). Gjenværende15kallested/
93testkomponenter har levende eiere eller trenger konkret vurdering; ingen
flere slettinger er bevist trygge. DATA/RUNS ryddes bare via retentioneieren.
Bevar GX1_ENGINE/.git (CURRENTs fellesGit), SOURCE_DESIGNf4addbf1,
originalMacSOURCE7,79MB, seks andre aktiveSOURCE-par, sourcegapFINAL/produsent,
controller45da, aktive tmpkilderbc07/e64 og alle originalkvitteringer.

Én tung CURRENT-jobb gjennom cappedrunner med alle maskinvarevakter.
Ingen kilde/policy/HEAD-endring under fryst kjøring. Stabil langjobb sjekkes
15–30min eller sjeldnere. Korte jobber avventes til faktisk terminal, ingen
fast15minpause. Oppstartstjenester må avslutte ordinært; ikke whitelist/stopp
vakter. Mål konkrete blokkere i fersk helvertinventar, ikke blind25minventing.
Macstdinadapter i GX1_BACKUP/E/gx1_remote_stdin_durable_20261211.py bruker
frossen controller45da, hold foregroundSSH åpen. Stående pushautorisasjon
gjelder ferdig kode/docs/interne stier/aggregerte bevis; aldri rådata/vekter/secrets.
