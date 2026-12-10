# CURRENT HANDOVER — GX1, 10.12.2026

Eneste arbeidsstatus: NEXT_RUN_POLICY.json → current_work.direction_low_adverse_work.direction_path_work.
Arbeidssted: /home/andre2/src/GX1_CURRENT, work/gx1-current. HEAD 14cdd6576; full-day-koden er committet og current SOURCE-Q er publisert.
Mål 01a2574c-5060-7e32-82b8-183a5387018e er aktivt. Ingen aktiv numerisk jobb, optimizer eller rebootdispatch. A/B-lagringsproben er avsluttet.
Alle seks globale porter er false. Root eier policy, launch og samlet kontroll.

Brukerens mål er framtidig markedsoversikt med alle 261 signaler og M5/M15/H1/H4/D1 før strategi og innganger.
M5 er oppdateringsklokke. Det kreves ikke korrekthet på hvert minutt eller handel hver bar.
Brukeren påpekte det reelle 4–24t-hullet: første vending og ett 24t-punkt er ikke et løpende døgnsforløp.

Aktiv kandidat: native_m5_direction_full_day. Design ffa48b57; DATA/INITIAL-scope cc813ca1.
State, rå påfølgende prisintervaller og førstevendingshazard har nå alle 288 punkter, 5–1440 minutter.
Alle fem TF har egne state/hazardmål; rå M5-intervaller bruker sammensatt kontekst. Native D1-indeks er 287.
6386 outputs; samme native encoder, alle familier/inputs, gammel50/all35 og valgt FSM/ATR-semantikk beholdes.
Det er ingen full flerdøgnsbane, kjent intrabarrekkefølge eller bevist felles prisbanelov.
Kjente observerte prisfakta beholdes selv når valgt tilstand ikke er bekreftet; UNKNOWN er ikke FLAT.

Minnekrav fra faktiske shapes ved 354550 rader: kompakt22-fasit 4053215600 byte, prediksjon13 9074707250 byte.
Derfor bygges DATA i 4096-raders biter til strengt avgrensede midlertidige filbuffere utenfor DATA/RUNS.
Ny NPZ-rute bruker diskstaging, begrenset hash og ZIP/NPY-kontroll, samme atomiske no-replace/fsync og tre fysiske åpninger.
Detaljerte metrics beholder alle TF/lead/måned/bin/referanser i 18 plainJSON-filer, én TF/referanse om gangen.
RESULT forblir liten; SCI skal replaye genuine INITIAL-pakker med eksisterende F64-toleranse.
CPU-CDF bruker inkrementelle F64-prefikser fremfor gjentatte fulle prefiksskann. NN/projection96 og CPUscore4096 beholdes.

Gjort: kildeimplementasjon, 372 valgte offentlige tester og 28 private backuptester PASS. Dekning78495052, privatCPU1a7b8e71. Metadataimport9983334e: ingen Torch/payload eller avvist IO.
Ikke gjort: full geometri/minnekontroll eller nye genuine DATA/INITIAL. Source-review er publisert; kildefeil/navneforventninger og 6024-row-grense er rettet med fokuserte retester.
TRAIN/PHYS/DEV har fortsatt gamle immutable scope/kontraktreferanser som avviser ny full-day-kjøring.
A/B resource002 bestod: RESULT7abe7436/TERMINAL41649465/launch a00037ec. Full22/13-geometri,87chunks/22midlertidige filer/6arkivåpninger og alle bookends stemmer. Cgrouppeak4GiB/max1262/oom0/swap0; helNN20G eller genuine labels er ikke kvalifisert. DATA-metadataforsøk med SOURCE-Q003/d730a53c stoppet før publisering: worker beholdt gamle4h scope/navn. Execution-eieren har korrekt full-day-scope/navn. Workerens fire identitetskonstanter bruker nå execution-eieren direkte. Ekte importregresjon1/1 PASS (f1baa42e), all øvrig numerisk kode uendret. Ny SOURCE-Q kreves før nytt forsøk. Første importforsøk stoppet på Numba-cache før output/geometri; NUMBA_DISABLE_JIT=1 er bundet i ny002-helper. Originaler/feilkvittering er bevart. ProbeC/komplett kalenderrapport og helNN20G-peak er fortsatt ubevist.
A/B kvalifiserer lagring/publisering, ikke genuine labels, prediksjonsverdi eller fullNN-minne. Ny DATA kan deretter kvalifiseres separat; egen INITIAL krever også rapportkontroll og ny fysisk vertskvalifikasjon.
Ny TRAIN-scope/M/priors/modelSHA bindes først til faktisk ny DATA. Ingen gjetting eller skalering av gammel M.

Historisk firetimerskandidat ce310ac8/2321 er bevart under previous_4h_generation i policy.
DATA001 RESULT714d702c/TERMINAL0f032538, FINAL19 499d1cbc/7caffb39 var genuine og verifiserte.
INITIAL001 RESULTbf914875/TERMINAL9ccc9a8d, FINAL24 67e4ba92/577a738c var genuine, 354550/3694/0updates.
De er ikke nye full-day-resultater og relanseres eller ommerkes aldri. Inputs/norm/native kilde/fullstate/gamle50/35 kan gjenbrukes.

Vertskontroll er separat kvalifisert: collector6cf83136, scopef8fe05ae/helpera11654eb, private36+execution176 PASS.
Eksakt gammelboot/deleteddbus mappedELF/systemd/package/idle og signert RegIdleBackup queued/zero instances.
Alle gamle klassifikatorer/Windowsquery og 31 PHYS-funksjoner er bevart. CONTROL38 MacFSYNC/readback f9e389ba/38b7b674.
Fysisk WARM-konfig002 5cb4506e er ubrukt og supersedert for gammel kandidat; ingen PRE/INTENT/dispatch.
Ny fysisk PC-boot kreves før hver ny optimizerrolle. Ny boot, tomgang og signert+NVML200W må måles.

Ressurser: én capped CURRENT-jobb. Audit4G/512M/CPU0–7/thread1/pids64; NN20G/512M/CPU0–18/thread8/pids128.
VRAM12GiB, CPU80C125W, GPU75C/mem80C; faktisk200W, monitor250W-vakt uendret.
Stabil langkjøring kontrolleres hver15–30min eller sjeldnere; ingen minuttvise modellrunder eller fyllarbeid.
TEST fra juli er forseglet. Juni er gjenbrukt DEV. Ingen ekstra seed/epoch/HPO eller seleksjon på senere score.
GC/26mMBP/57eksternmakro er utsatt, M1 stengt. Ingen live/paper/broker/ordre/spending/promotion.
Ingen DATA/RUNS-sletting uten retention-eier. 33 private OOF-planer urørt.
Push ferdig kode/docs/interne refs/aggregerte bevis til Akbakke/xauusd-ai/work/gx1-current er autorisert; aldri rådata/vekter/secrets/force.
