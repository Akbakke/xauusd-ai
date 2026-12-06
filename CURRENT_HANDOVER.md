# CURRENT HANDOVER — GX1, 06.12.2026

## Aktivt årsaksmål og status

`M5_CAUSE_DIAGNOSIS_ACTIVE_MATCHED_LATER2023_SOURCE_PREPARATION`.
Brukeren06.12 ber om målrettet årsaksarbeid: hvorfor gir genuine indikatorer og
fem TF ikke stabile prognoser om nyttige svingninger med liten konservativ MAE
før MFE? Målet er aktivt, ikke oppnådd. Teknisk PASS er ikke prognosenytte/edge.
NEXT_RUN_POLICY er eneste statuseier. Prosess og eksakte kvitteringer overstyrer prosa.

Siste ekte terminal er `M5_MATCHED_SAVED_QA_20261206_002`, COMPLETE/exit0,
forbrukt1/1/0. Ingen aktiv eller forberedt plan; alle seks globale treningsporterfalse.
Ny scientific001 er også COMPLETE/forbrukt1/1/0; det ene fitbudsjettet er brukt.
Ingen relaunch, ekstraepoch, ekstra controlfit, adopsjon eller TEST er innrømmet.
TERMINAL mangler source_unchanged; null beholdes med separat RESULT-vitne.
Originalkvitteringer og checkpoints er urørt.

## Hovedfunn så langt

Originalmodellen lærer lite Q/A-kontrast på heleFIT og overfører svakt til senere
eksponert utvikling2022/2023. Alle fem TF er inputs, men kandidaten har bare sju
M5+300s-mål. Dette kvalifiserer ikke egne prognoser over timer/dager.
[Opprinnelig diagnose](docs/M5_POST2023_ZERO_FIT_DIAGNOSIS_20261206.json).

FINAL/TRAIN96-audit001/002: alle seks tapsgradienter når88familie-/TF-ruter og
557tensorer. Ingen frakoblede genuine kontinuerlige felt målt på panelet;
82nullpartials er75dedupliserte kontekstaliaser+7nominale kategorier. Kontakt er
ikke indikatornytte. LowerMAE/kontrast motvirker hverandre i30/35backbonegrupper,
men samlet lokalt F64-AdamW-forslag støtter kontrast.99,9853% av forslagsnorm² er
backbone; rå readoutgradientdominans beviser ikke stillestående backbone.
Nativeendeligsteg/historiskårsak er ikke bevist; ingen gjettet global feilgrense.
[Gradient](docs/M5_FINAL_TRAIN96_GRADIENT_REVIEW_20261206.json),
[optimizer](docs/M5_FINAL_TRAIN96_OPTIMIZER_REVIEW_20261206.json).

## Matchet kausal kontroll er gjennomført

Bare direkte lowerUP/DOWN-supervisjon er fjernet: ACTIVE(0,1,3,4,6)/original7.
Samme genuineinputs/femTF, targets/masks/RMS, arkitektur/physicaldecode, factory/
RNG/seed, kronologisk batchorden, AdamW/clipping og toF1-pass/1472updates.
[Design](docs/M5_MATCHED_LOWER_SUPERVISION_DESIGN_20261206.json).
Lowerlatentene får fortsatt upper-gradient; lowerutgangene er ikke identifiserte
superviserte middelverdier i nyarm. All7/lowerfeil er deskriptive, ingen adopsjon.

Egen INITIAL002 matcher originalens vekter/buffere/RNG og heleFITprognoser
bitidentisk når bare kontraktidentitetsbufferen projiseres eksternt. WARM001 og
COLD001 beviser nytap/headmasker/88ruter og freshprocess full10/outside bitparitet.
[INITIAL](docs/M5_MATCHED_LOWER_INITIAL_REVIEW_20261206.json),
[WARM/COLD](docs/M5_MATCHED_LOWER_WARM_COLD_REVIEW_20261206.json).

Scientific001: COMPLETE2780,458334s;1472updates,2301forwards/353197rowvisits,
énfreshmodel/tomAdamW,0checkpointloads/restores/statfits/TEST. Alle1472batchhashes
matcher originalkontrollen; samme273sourceeiere og bokenderbestod.736batch/pass,
tail19 beholdt. HeleFIT70579 etterbeggepass; fastSCORE2022 70881 etter sistepass.
378uavhengige JSON-kontroller,0avvik. Fysisk SOURCE382/FINAL136 på separatMac.

Native perhead-MSE manglet Q/A-kryssresidualene. SavedQA002 leste derfor kun seks
lagredeNPZ/26felt,12SHA-bokender,0NN/model/fit/updates.16gamle Q/A-positivkontroller
har residual0;153uavhengige sammenligninger ga0avvik. FIT70311known+268UNKNOWN,
SCORE2022 70614+267 beholdt;0knowninvalid.001 var superseded førCLAIM fordi privat
publisher vistefinalnavn førfsync;002 bruker eksisterende atomiskpublisher.001 er urørt.

| MSE-endring ny−original, ATR² (positivt er verre) | Q | A |
|---|---:|---:|
| HeleFIT pass2 |+0,000533449645|+0,000785339193|
| SCORE2022 |+0,000276689405|+0,000461349593|

Nyarm er fortsatt bedre enn egenFIT-konstant påFIT, men beggeQ/A er dårligere enn
konstanten i2022. Direkte lowerfjerning forbedrer ingen av de to primærkontrastene
på disse populasjonene. Lokalgradientmotvirkning er derfor ikke tilstrekkelig
forklaring på svak læring i dette ene matchede oppsettet. Énseed/tofastepass er
ikke en generell dom over loss, kapasitet eller indikatorene.

Allefire2022path-marginaler bedres, mens kontrasten forverres. Regnskapet lukker:
MSE(eU−eD)=MSE(eU)+MSE(eD)−2E[eUeD]. Fellesnivåfeilen faller; kontrastfeilen
øker. Råtverrmomentet er ikke sentrert korrelasjon eller optimizerårsak.
[Samlet scientific/Q/A-review](docs/M5_MATCHED_LOWER_SCIENTIFIC_REVIEW_20261206.json).

Scienceguard1754samples/child0:GPU63/72°C,199,76W,10066MiB;CPU47°C/36,293W;
minhost55,204GB/commit49,233GB.200W-start og alle eksisterende grenserbestod.
SavedQA-metadata25filer er F_FULLFSYNC/hash/uavhengig readback-verifisert påMac;
alle6NPZ og273kilder er bevist dekket av eksisterende fysiskeSOURCE/FINAL, ikke
kopiert om igjen. Ingen rådata, parentvekter eller nye vekter er pushet.

## Neste låste kontroll

Ny frossen2023-inferens er kildekvalifisert, men ingen plan/payload/admission ennå:
[Design](docs/M5_MATCHED_LOWER_FROZEN_2023_DESIGN_20261206.json).
Eksakt navn `M5_FROZEN_2023_INFERENCE_20261206_002`, egne FINAL001472-vekter.
Gjenbruk ferdige70684issues/70427known/257UNKNOWN, F1-statistikk og originale
DATA2023-kontrakt med opprinnelig creation-scope. Nyttscope autoriserer konsum,
ingen nydatajobb/fit.277B256forwards/tail28 og fastQ/A/uncertainty som originalen.

Bare frozenworker og dens testfil er endret fra egenSCI273:271byteuendrede.
OriginalDATA260→nyroute273:249uendrede,11endredefelles,13tilførte; eksplisitte
hashbroer skiller historiske objective/metadataendringer fra de to nye eierne.
Numerisk model/runtime/loss/metrics/contract/cap og alle vakter er uendret fraSCI.
Creation-scope og ny consumption-scope holdes eksplisitt; originalgren/default består.
71fokuserte workertester og28privatebackup-guards bestod. Første67PASS/4FAIL-logg er
bevart; konkret manglende shortjob-refprojeksjon og testfixture ble rettet minimalt.
Metadata-builder er testet med NPZ/PT/model/CUDA blokkert; ingen predictionclaim.
Overleveringsleseren fikk en separat, avgrenset metadataobservasjon for QA002s
manglende TEST-felt:382/382fokuserte testerbestod, originalterminal/sourceNone
er urørt. Reader/test ligger utenfor273jobbeiere og endrer ingen numerisk funksjon.
Fire historiske testforventninger ble forankret i faktiskgjeldende SCI/recovery-scope.

Neste: integrer/commit kilde, bygg eksakt plan, fersk preflight og fysiskSOURCE,
deretter engangsadmission under stående autoritet. Fullfør2023 selv omFIT/2022
allerede er negativt; ingen head/epoch/horizon/thresholdutvalg.2022/2023 er eksponert
utvikling, ikke urørt bekreftelse. Individuell indikator-/TF-nytte, høyerehorisonters
prognoser, stabil generalisering og handelsøkonomi er fortsatt åpne.

## Arbeidsgrenser og bevis

Bare `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`. Les GX1_RULES.md
helt, branch/log og `bash scripts/gx1_handover.sh --check`. Mac er lagring.
Bevar33private untracked `configs/research/NATIVE_TA_OOF_*`; forventet
BLOCK_DIRTY_WORKTREE og bredere OPEN_QUALIFICATION_REQUIREMENTS er ingen admission.
Integrator kvalifiserer eksakte lokale steg uten gjentatte brukerspørsmål innen
stående autoritet. Én capped tungjobb; frys kilde/policy under faktisk kjøring.
Stabil langkjøring sjekkes omtrent15–30minutt, ingen minuttvis modellpolling.
Ingen M1/GC/ekstern makroinnføring, TEST, handel/broker/spending/promotion.
DATA/RUNS ryddes bare med retention-eier. Periodisk omstart07/19Oslo beholdes med
skipvedaktivitet/ukjent; ingen omstart inngår i denne studien.
Evidensrot `/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001`;
separatMac `/Users/andrekildalbakke/GX1_BACKUP/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
EksakteSHA/status i policy/reviewene; eldre detaljer finnes i Git og bevisene.
