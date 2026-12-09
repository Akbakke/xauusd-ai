# CURRENT HANDOVER — GX1, 09.12.2026

Status eies av NEXT_RUN_POLICY.json, current_work.direction_low_adverse_work.direction_path_work.
Goal 01a2574c-5060-7e32-82b8-183a5387018e er aktivt, ikke oppnådd. Arbeid bare i
/home/andre2/src/GX1_CURRENT, work/gx1-current. HEAD 99c97371c er pushet;
ny kode er dirty implementasjon, ikke kvalifisert. Alle seks globale porter er false.
Ingen aktiv/prepared numeriskjobb. Brukeren har bedt root fortsette og restarte uten nye spørsmål.

Retning prioriteres før inngang. UP10min→DOWN10min er to riktige forløp også ved netto0.
M5 er oppdateringsklokke, ikke krav om handel hver bar. Vi trenger gjentakende stabile
prognoser og empirisk kalibrert sikkerhet. NEUTRAL, quiet, UNKNOWN og usikkerhet er ulike.
[Designkontrakten](docs/DIRECTION_PATH_LEARNING_CONTRACT_20261209.json), SHA ba71decdf,
definerer 49 statequeryer på alle fem TF, 288 M5-hazards og 48 rå prisintervaller.
2321 scalaroutputs/13 predictionarrays; alle inputs og old50/35 beholdes. Native20 er
avledede state/CDF-visninger uten ekstra NN eller duplisert tapsobservasjon. Ingen nye
støyterskler eller nyttevekter. Fint forløp til4t;1440state/førsteevent er ikke full døgnbane.

Inputreview 9879e7fb:261 signal/75ctx/1cat/256MTF, alle8×5 ruter/fire tekniske D1-felt.
Ingen200-cutoff; aliaser er ikke uavhengige indikatorer. Forwardkobling er ikke featureverdi.
Gapreview 687a12bc skiller FSM, netto og interne leggs. Begge refs står i policy.
Targets, objective/scorer og modell er append-implementert; gamle50/70-prefixer er byteuendret.
Worker/execution DATA/INITIAL integreres. CORE_CPU001:43 tests,38PASS/5FAIL, alle samme
indekseringsfeil i ny loss. Én linje er rettet (objective bbebba22); alle fem er gjentatt og bestod.
Original JUnit/log beholdes. UP10/DOWN10-testen bestod. Nå162 latest fokuserte PASS, med38 gjenbrukte; ingen fersk162-suite. Capped-rute/backup og matched evaluering er kontrollert. Ingen ny genuin DATA/INITIAL/læring ennå.

Gamle DATA002 og INITIAL003/ade3 er kvalifisert og fysisk bevart, aldri ny2321-baseline.
INITIAL003:354550 rader/3694 forwards/0 updates; RESULT4c1b3de9/TERMINALa09c6903,
reviewa7f98b6c, FINAL23 medlemmer7847413f/e4f131f2. Historiske refs ligger i forrige
policy-node dynamic_state_transition_work. Ingen gammel WARM-plan/CLAIM/optimizer er startet.
Ny source-only scope M5_DIRECTION_PATH_SOURCE_20261209_001_SCOPE.json, SHA58e413d8.
E=/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001
Mac=/Users/andrekildalbakke/GX1_BACKUP/GX1_DIRECTION_LOW_ADVERSE_20261203_001
SSH gx1-3090/Ubuntu-22.04. Siste PCboot19/12:59:23.5UTC, WSL256388d1.
Signert200W bestod; post13:04 hadde MoUso/svchost10080-sperrer. Krev fersk tomgang før NN.
Ikke stopp tjenester eller force-restart for PASS.

Neste: global SOURCEPAUSE, fokuserte tester og minste observerte rettelser. Fullfør worker/
execution, syntax/stale-path/diffcheck/handover, commit/push, nyQ til faktisk HEAD og fysisk
SOURCE/MacFSYNC før exact engangs-DATA. Gjenbruk raw59/fullstate20/oldtarget19, ingen FSM-
eller featurecache-refit. Ny compact22-fasit/stats→egen INITIAL→WARM/COLD med ny PCboot før
hver optimizer→én kronologisk TRAIN-pass→fryst juni-DEV. Ikke avslutt ved teknisk PASS.

Én capped CURRENT-jobb; ingen kilde-/policyendring under fryst kjøring. DATA4G; NN20G/512M,
8 tråder/affinity0-18/pids128/VRAM12GiB/CPU80C125W/GPU75C/mem80C, faktisk signed+NVML200W.
Ny INITIAL bruker eksisterende9000/8970-tak uten updates; gamle1800-profiler står.
Stabile jobber sjekkes15–30min, ikke minuttvis modellpolling. TEST frajuli er forseglet,
juni er reusedDEV. GC/MBP/57 eksternmakro er utsatt, ikke varig fjernet; M1 er stengt.
Ingen Entry/Exit/live/paper/broker/ordre/spending/promotion eller maxhold/tapsregel.
Ingen DATA/RUNS-sletting uten retentioneier. 33 private OOF-planer urørt. Stående push til
Akbakke/xauusd-ai/work/gx1-current gjelder kode/docs/aggregat, aldri rådata/vekter/secrets.

Sekvenskontroll: lokale96M5-rader og nativeTF-sekvenser16/64/96/96/252 er kausale. Mean+last-komprimerte familier blandes med axial/crossTF/global attention. M5/H1-ekstremavstander har felles M5pris/ATR-anker; ingen eksplisitt konfluensfeature eller bevist lært konfluens. HverM5 gir ny vurdering30min–timer/dager; old35motbevegelsesfakta bevares.
