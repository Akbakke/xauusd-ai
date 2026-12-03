# CURRENT HANDOVER — GX1, 03.12.2026

NEXT_RUN_POLICY.json er eneste arbeidsstatus. Faktiske prosesser, terminaler
og eksakte kvitteringer overstyrer prosa. Denne filen gir ingen launchautoritet.

## Aktivt mål og overtakelse

Arbeid bare i `/home/andre2/src/GX1_CURRENT`, `work/gx1-current`.
Mac-checkout og andre worktrees er lagring. SSH: `gx1-3090`, deretter
`wsl.exe -d Ubuntu-22.04 -u andre2 -- bash -lc`.
Start med branch, git log -5, hele GX1_RULES.md og
`bash scripts/gx1_handover.sh --check`. Les denne filen og aktuelle felt i
`current_work.direction_low_adverse_work`: status/current_stage/next_action,
active_stage/active_plan, diagnostic_summary/next_candidate og seks globale
treningsflagg. Gamle twelve_point_research og oof_prefix_work er avsluttet.

Brukeren har 03.12 godkjent trinnvis offline edgearbeid og bestilt aktivt mål:
meningsfulle OPP/NED-bevegelser med liten konservativ MAE før gunstig MFE,
fra minutter til timer/dager, som grunnlag for senere handler. Støy/lite
retning er ikke målmuligheter. Ingen terskel eller nyttevekt gjettes/velges
på SCORE. Goal-thread `01a23a8f-9fcd-7702-a730-f73fb275203a` er aktivt,
ikke oppnådd. Handelsautoritet følger ikke av dette målet.

Status er `DIRECTION_LOW_ADVERSE_INITIAL_MECHANICS_SOURCE_READY`.
Kildene for egen INITIAL og teknisk gradient/gjenopptakelse er kontrollert. Ingen CURRENT-jobb er aktiv;
active_stage/active_plan er null og alle seks treningsflagg er false.
Ingen INITIAL, teknisk update eller vitenskapelig fit er innrømmet.
33 utrackede `configs/research/NATIVE_TA_OOF_*`-planer beholdes; ikke slett,
stage, push eller relanser dem for å rydde arbeidstreet. --check kan avslutte0
med BLOCK_DIRTY_WORKTREE/OPEN_QUALIFICATION_REQUIREMENTS; ingen generell port.

## Målt retning og motbevegelse

Gamle F1–F4/META og 12-punktpakken er fullført/konsumert; ingen ble relansert.
Direkte H1-q90 first-cause SIDE-kontroller bruker FIT 2021 / SCORE 2022, allerede
utvikling. De bevarer genuine familier/femTF, men bare fire historikkpunkter
per vindu. De er ikke en fullnative test. Ingen vinner er valgt.

Output-only diagnose 001 og korrigert kohort-/vektingsdiagnose 002 er COMPLETE,
konsumert og har fysisk verifisert SOURCE/FINAL på separat Mac-disk.
Ingen modellforward/fit/featuregather/TEST i disse to jobbene. Eksakte refs
står i latest_readout/jobs. Ingen nye output-only løkker er nødvendige nå.

SCORE har 70 881 issues; 13 203 kjent betinget første-SIDE. Disse deler 4 846
første native treffrader; 8 357 gjentakelser, maks 12 per treffrad. 9 579 kjente
issues er tilknyttet 890 komplette H1-episoder; alle 954 komplette H1-episoder
og 434 sensurerte fragmenter føres separat. Etterpå kjent hendelse/komplett
bane brukes aldri som kausalt prognosefilter.

NLL minus frossen FIT-prior; negative tall er beskrivende bedre:

| Kontroll | Alle 13 203 | Lik treffvekt, samme 13 203 | Samme 9 579 uvektet | Lik vekt per 890 tilknyttede episoder |
|---|---:|---:|---:|---:|
| Lineær | -0,000248 | -0,000148 | -0,000175 | +0,000028 |
| TCN | -0,002787 | -0,001083 | -0,002180 | +0,002899 |
| Patch | -0,002465 | -0,000877 | +0,000863 | +0,008404 |
| Fryst AE-probe | -0,001215 | +0,000065 | -0,001114 | +0,002389 |
| LightGBM | +0,011957 | +0,013738 | +0,010397 | -0,004569 |

Kohortendring er skilt fra vekting. TCN pooled er bedre i 10/12 måneder og ved
sletting av hver enkelt uke, men episodevekting på samme kohort reverserer
fortegnet. Ingen IID/signifikans/CI eller robust generaliseringsfordel hevdes.

H1 har 68 290 komplette baner. TCN fortegn: signert MFE 13,610809 bps,
konservativ preMFE-MAE-upper 5,929029 bps. AlltidDOWN på samme issues:
13,555012 / 5,927563 bps; alltidUP 13,359309 / 6,028833 bps. Ingen lav-MAE-fordel
kvalifisert. Komplette baner: M5 70 614, M15 70 190, H1 68 290, H4 60 694,
D1 13 680. D1 betyr 1 440 minutter veggklokke; bare ukestengingen er
unntatt. 57 151 ukjente baner mangler forventede barer; 50 er tomme.
Fredag har 12 757 komplette forventede åpne prefikser, men null kjente
24-timers terminaler. Dette er ikke dekning av en full handelsdag. Fysisk
årsak til manglende barer/daglig kalenderautoritet er UNKNOWN; refs og
minste separate neste måling står i D1_coverage_diagnosis. H1-kandidaten
endres ikke av dette. Intrabarorden er fortsatt uavklart.
Rapport 001 manglet samme episodekohort uvektet; konkret gap rettet i 002,
original 001 og alle kvitteringer bevart. Ingen vinner/terskel valgt.

## Ny fullnative kandidat og faktiske prober

Spørsmålet er om fullnative pure-XAU-historikk med et ferskt dedikert H1-q90
SIDE-hode forbedrer retning OG konservativ motbevegelse over faste komprimerte
kontroller. Samme mål/prior/populasjon bevares. Ny historie OG arkitektur
isolerer ikke historikklengde alene. Fem-TF-state og fem-TF-prisbane beholdes
som egne måledomener; ingen ny indikator-/terskel-/tapsvektsøking.

Dagens `build_native_bar_direction_model(return_backbone_only=True)` gir
pure-XAU-kroppen. Ny modell bruker `entry_q_timeframe_hidden[:,0]` og ferskt
Linear-hode; RAW9 normaliseres én gang inne i kroppen. Local 96 og
M5/M15/H1/H4/D1-vinduer 16/64/96/96/252 beholdes. Åtte familier og fire genuine
native D1-felt inngår; GC / 57 eksterne felt/M1 er ikke aktive. Gamle hoder/Exit
og andre ubrukte parametre er fryst og utelatt fra optimizer.
Modellkontrakt d563fe40d12b191c6dfe99ec39f79398f40627b9a29521a21cf2ab77a1fd8374.

CPU-probe 001 og CUDA-probe 001 er begge COMPLETE/konsumert med fysisk
SOURCE/FINAL. Hver har 2 ekte FIT-forwards, første 1 + første 96 kjente rader,
97 totalt; nulloptimizer/backward/SCORE/TEST. Fabrikkprioren er bitidentisk,
modell/RNG/modi/buffere uendret. CPU-B96 forward 9,427992 s. CUDA-B96transfer+
forward 0,367779 s, packet 0,046479 s; peak reserved 499 122 176 bytes,
peak allocated 378 040 320 bytes. Hele 70 579 FIT trenger 736 B96 / tail 19;
én-batcharitmetikk tilsier 305 s pluss øvrig IO/setup, ingen garanti.

CUDA-planens første signerte telemetriforespørsel timet ut før claim; andre
preflight og faktisk probe bestod uendrede vakter med korrekt signert 200 W.
Ingen tjeneste-/firewall-/vaktendring. Begge logger bevart, årsak UNKNOWN.
Terminalene mangler eget source_unchanged-felt: latest_terminal er eksakt
path/sha-ref, source_unchanged_at_terminal=null. source_bookend_witness viser
til terminalbundet RESULT med faktisk source/policy/input-bookend-bevis.

## Neste minste port

Ingen gammel probe eller plan kan relanseres. Kildene er klare for tre nye
separate engangsroller, uten vitenskapelig fit-handler:

1. INITIAL: fersk funksjon, alle 70 579 FIT-rader / 736 forwards / tail 19; nulloptimizer/
   backward. Fullakse-logits, proper score på 12 927 sanne SIDE-masker og egen
   fersk modellreferanse; model/RNG/modi/buffere skal bevares.
2. WARM: teknisk kvalifisering av første 96 og faktisk siste 63 kjente FIT-rader,
   eksplisitt to-batch-kvalifiseringsrekkefølge. Checkpoint etter første update,
   referanse etter andre; faktisk encoder-datagradient etter første hodeupdate.
3. COLD: egen ekte prosess, strict restore første checkpoint og samme tail 63
   neste update. Modell, valgt AdamW, full RNG/cursor/modes skal matche referansen
   bitidentisk. Ingen obligatorisk fysisk Windowsreboot følger av denne porten.

Konkret kompatibilitetsgap er rettet: delt checkpoint-eier støtter eksplisitt,
trajectorybundet positiv optimizerliste; standardens all-parameterliste beholdes.
96 fokuserte tester bestått. Ny INITIAL/WARM/COLD-vakt bruker eksisterende
20G/512M, 900/870 s, 128 tasks, 8 threads, CPU 0–18, 12 GiB VRAM og uendret signert
hardwareguard. 467 avgrensede vakt-/legacytester bestått. Samlet kontroll av alle endrede eiere har 170 tester, syntaks, kildebro og
faktisk metadata-only INITIAL-bygger bestått (37 inputs, null arrays/modell/CUDA).
Eksakt ny source qualification etter commit, plan/preflight/fysisk SOURCE gjenstår. Ingen teknisk PASS hevdes å være kjørt INITIAL eller læring.
INITIAL beholder alle seks flagg false. WARM/COLD åpner bare to tekniske
treningsflagg via egen eksakt policy; full_epoch_training_allowed er false.
Kvalifiseringsvekter kan aldri bli vitenskapelig modell eller velges på SCORE.

Før et separat vitenskapelig forsøk: alle portene over må faktisk bestås,
ressursbudsjett må bindes og én ny eksakt plan må innrømmes. Ingen automatisk
ekstra epoke/F1–F4-serie. FIT-læring alene oppfyller ikke målet. Senere
utviklingsscore, hendelses-/episodevekting og konservativ prisbane vurderes
separat fra økonomi. Støyutvelgelse må være kausal og testes på hele issueaksen. Eksisterende
MAE-rapporter har bare min/max/middel, ikke haleprofil. H1 høyeste upper-MAE
er 133,753675 bps for både TCN og alltidDOWN; frekvensen er ennå ikke målt.
Neste nye kandidatmåling skal inkludere forhåndsregistrerte deskriptive
kvantiler 0/50/90/95/99/100 prosent på samme issue-/hendelses-/episodestøtte,
ikke valgt handelsterskel. Ingen ekstra gammel output-only jobb nå.

## Bevis og åpne grenser

WSL `/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
Mac `/Users/andrekildalbakke/GX1_BACKUP/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
SOURCE/FINAL har F_FULLFSYNC og uavhengig medlemsreadback. Eksakte gate/job/
inputrefs står i policy; gjenbruk ferdige inputs/targets/statistikker/outputs.

H1-hodets bruk på hele issueaksen/andre horisonter er beskrivende,
ikke ubetinget retningssannsynlighet eller kausal mulighetsutvelgelse.
Known SIDE, UNKNOWN/noevent, FLAT-marked og senere FLAT-handling er ulike.
2022 og senere tidligere brukte år er utvikling. TEST fra juli 2026 er forseglet;
juni 2026 er gjenbrukt utviklings-VAL. Quote-markout/MFE er ikke fills.
Kostnader/latens/slippage/finansiering/likviditet/impact/fill_probability og
nettoøkonomi er UNKNOWN. Ingen M1, Entry/Exit, live/paper/demo, broker/ordre,
spending eller promotion. Ingen fast tapsgrense/maksimal holdetid. Én tung
CURRENT-jobb, kildefrys og alle vakter består. DATA/RUNS ryddes bare av
retention-eieren; originale kvitteringer/checkpoints slettes ikke.
