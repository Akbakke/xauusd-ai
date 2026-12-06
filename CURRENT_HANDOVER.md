# CURRENT HANDOVER — GX1, 06.12.2026

## Aktivt årsaksmål og status

`M5_CAUSE_DIAGNOSIS_ACTIVE_ISSUE_RELATIVE_5TF_TARGET_SUPPORT_PREPARATION`.
Brukeren06.12 ber om målrettet årsaksarbeid: hvorfor gir genuine indikatorer og
fem TF ikke stabile prognoser om nyttige svingninger med liten konservativ MAE
før MFE? Målet er aktivt, ikke oppnådd. Teknisk PASS er ikke prognosenytte/edge.
NEXT_RUN_POLICY er eneste statuseier. Prosess og eksakte kvitteringer overstyrer prosa.

Siste ekte terminal er `M5_FROZEN_2023_INFERENCE_20261206_002`, COMPLETE/exit0,
181,819988s, forbrukt1/1/0. Hele matchedkontrollen er fullført, vitenskapelig negativ.
Ingen aktiv eller forberedt plan; alle seks globale treningsporterfalse. EgenSCI001,
SavedQA002 og frossen2023_002 er lukket/forbrukt, ingen relaunch eller nyfit.
TERMINALs manglende source_unchanged beholdesnull med separat RESULT-vitne=true.
Originalkvitteringer/checkpoints er urørt. Hovedmålet er fortsatt aktivt, ikke oppnådd.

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
| SCORE2023 |+0,000230335871|+0,000486846838|

Nyarm er fortsatt bedre enn egenFIT-konstant påFIT, men beggeQ/A er dårligere enn
konstanten i både2022 og2023. Direkte lowerfjerning forbedrer ingen av de to primærkontrastene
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

## Frossen2023 er også gjennomført

EgneFINAL001472-vekter, samme ferdige2023data/creation-scope og låst Q/A/uncertainty.
70684issues/70427known/257UNKNOWN beholdt;277B256forward/tail28. Én modell/strict
model-onlyrestore, full10/RNG/modes og alle source/policy/inputbokenderbevart.
0optimizer/backward/updates/refit/F1-targetpayload/TEST.19fysiske payloadåpninger,
3NPZ/47felt+1PT; begge IO-vakter denied0.493uavhengige kontroller,0avvik.
SOURCE447/FINAL183 fysisk F_FULLFSYNC/hash/uavhengig medlemsreadback på separatMac.

Vitenskapelig `COMPLETE_NOT_QUALIFIED`: alle6pooledpunkter har gunstig fortegn,
men bare4/12dag-/ukeintervaller støtter, alle mot egenT. Alle8intervaller mot
alltidLONG/SHORT krysser0.309dag-/52ukeblokker,10000gyldige replikater hver,
0udefinerte; ingen n_eff/uavhengighetsgaranti. Old/new-utvalgte pathmidler er ikke
sammenlignet på ulike sidekohorter. Q/A-heleknownMSE er direkte sammenlignbar.
NyQ er verre ennoriginal9/12måneder, A10/12, kun deskriptivt/ingen nyevalg.

Guard120samples/child0:GPU60/66°C,189,04W,1534MiB;CPU41°C/26,054W;
minhost52,885GB/commit55,422GB. Faktisk200W-start og alle opprinnelige grenserPASS.
Første signerte2s-probe feilet førpreflight/CLAIM; uendret andreprobe/preflightbestod,
ingen nettverk-/timeout-/vaktendring. Varig timeoutårsak er ikke fastslått.
71workercases,28privatebackup-guards og382readercases bestod; uendrede tester gjenbrukes.
Bare to av273jobbeiere ble endret til nyfrossenroute; numerisk core/guards uendret.

## Neste falsifiserbare årsakskontroll

Aktivscope: `next_issue_relative_5TF_target_support_audit`, kilde/testkvalifisert.
Ingen nyplan, payloadjobb, NN eller fit er innrømmet. Gammelmatched/frozen-scope er
lukket og kan ikke brukes pånytt. Nybounded TRAIN-only audit kan kvalifiseres under
stående lokal autoritet uten rutinemessig brukerspørsmål.

Nytt dokumentert dekningsgap: aktivsupervisjon er M5/300s/førstesju targets.
HøyereTF-inputs innebærer ikke supervisjon av prognoser over timer/dager. Eksisterende
arkiv har allerede35ATR-targets for issue-relative5/15/60/240/1440minutter. Dette er
elapsedvinduer fra M5-issue, ikke neste hele nativeTF-bar. Terminal krever eksakt
M5-close på issue+varighet; kjent availability=endpoint og endpoint<TRAINcutoff.
ATR er egenTFs sist tilgjengeligeWilderATR14 etter deklarert kontrakt. D1=24timer,
ingen fler-døgns-/holdregel. Ingen nyepriser/targets trenger genereres for støtteauditen.

Eksisterende coverage-metadata deklarerer path-known av70579:
M5=70311,M15=69871,H1=67901,H4=60215,D1=13002. D1 har57529sensurerte issues med
code2(manglende forventet åpenbar) og48empty. Dette er en faktisk metadataindikert
støttebegrensning, ikke en bevist klokke-/rådatadefekt eller forklaring på M5-fit.

Minste nestejobb leser kun issue_ns/source_rows/regression/regression_mask/
regression_available_ns fra det ene eksisterende F1_FIT_TARGETS.npz. Verifiser35
kolonner/dtype/UNKNOWN/domene/endpointmodenhet og støtte i alle736B96batcher/tail19,
uten å fjerneissues/fylle/klippe/endrecensor. Gjenbruk schema/cert/coverage i stedet
for å beviseeksistens/horizonter en gangtil. Dagens allhead-positive tapsgate kan
ikke ukritisk gjenbrukes før nullstøttebatcher er målt.

Støttekoden er additiv i eksisterende metrics-eier; hele tidligerefunksjonsprefikset
er byteuendret.61puremetrics-,20operator-/metadata- og37backupguard-casesPASS.
Actualmetadata matcher model_schema-eieren; originalcerten deklarerer56arkivfelt,
men bare5skal dekodes. Første hardkodede57-forventning ble avvist førplan/CLAIM/
payload og rettet til certens eksaktefeltsett; feilloggbevart. Ingen actualsupport-
PASS påstås før engangsjobben.307386681byte-F1arkivet er allerede fysiskdekket av
EVENTS_001_FINAL med matchende ae5ba534…-medlem; ikke kopier råarkivet pånytt.

Disse5feltene kan ikke selv revidere rååpningstidsklokke, ATR-asof eller nativebar-
alignment. Eventuell gapårsaksrevisjon krever separat bundne råfelt; ukjent bevares.
Individuell indikator-/TF-nytte, lengrehorisonters prognosenytte, stabil generalisering
og handelsøkonomi er fortsatt åpne. Alle2022/2023resultater er eksponert utvikling,
ikke urørt bekreftelse. Ingen adopsjon eller loss-/horizon-/threshold-/epochutvalg.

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
