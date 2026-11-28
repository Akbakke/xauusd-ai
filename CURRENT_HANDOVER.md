# CURRENT_HANDOVER — GX1

## Autoritet og arbeidssted

- Bare `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
- Les `GX1_RULES.md` helt; uendret SHA256
  `2c7f0fc9e564d5986db59157dee6cc947bdfd3260f742bacc464853a28683a58`.
- `NEXT_RUN_POLICY.json` er eneste arbeidsstatus. Originale terminaler,
  prosessobservasjon og hashbundne kvitteringer overstyrer prosa.
- Overtakelse: branch/log, `bash scripts/gx1_handover.sh --check`, dette
  dokumentet og aktuelle policyfelt. Eldre bevis åpnes bare ved konkret behov.
- Root eier policy, launch og integrasjon. Andre agenter har avgrenset eierskap.
  Historikk ligger i Git og originalkvitteringer, uten nye historikkmapper.

## Gjeldende status og neste arbeid

Nyeste felt er `native_v3_m5_side_mean_initial_20261128_001`:
SOURCE_QUALIFIED_PLAN_PENDING, execution/training/optimizer=false,
remaining_invocations=0/relaunch=false. Alle seks globale flagg er false.
Forelderen `native_v3_m5_primary_side_mean_20261128_001` har kvalifisert
M5-side-mean-kode; egne INITIAL/cold/fit-bevis finnes ennå ikke. Edge er uoppfylt.
Siste faktiske NN-jobb er fortsatt forbrukt shared-objective-gradient001;
ingen ny NN-root/CLAIM er opprettet ved kildefrysing. ROOT/TERMINAL og prosess
avgjør eventuell senere kjørestatus; NEXT_RUN_POLICY er eneste arbeidsstatus.

Neste: fryst107kilders commit, eksakt ny plan/runtime, faktisk CLI-/host-
preflight og fysisk SOURCE-backup før egen snapshot-først engangsadmisjon.
Kun INITIAL-forwards og egen uoppdatert modellsnapshot kan innrømmes her;
ingen optimizer, ny fit eller automatisk neste NN. Gamle planer relanseres ikke.

INITIAL-design `V3_M5_SIDE_MEAN_INITIAL_DESIGN_20261128_001.json`, SHA
`cfe2c0b4a5b424a5b1e8eb3aa5f23ee1556b1850d354eb6cee0de05eef9264c4`,
låser1385faktiske EVAL/no_grad/equal-TF-forwards, batch256/siste246, alle354550
TRAIN-rader.20727kohortrader hentes fra samme faktiske F32-capture ved eksakt
V3 searchsorted(full_context.positions,selected_positions), tids-/kilde-/rang-
hasher og frossent medlemskap. Ingen81ekstraforwards eller målbasert utvalg.
Full og kohort skåres av uendrede legacy-prior-/proper-/review-eiere med begge
vektinger og alle25TF×målår. Ny faktisk modellidentitet merkes separat.

Én fersk kandidat bygges, ingen gamle parametercheckpoints lastes. Kun tre
identitetsbuffere erstattes i en separat state-dict-visning; hash må være lik
autentisk gammel INITIAL og fullRNG identisk. Kandidatens egen fullmodellhash
lagres separat. Ingen modellmutasjon eller ekstra modellkonstruksjon for denne
kontrollen. Egen INITIAL.pt+JSON skrives før forward med weights_only trygg
prepublication-/diskreadback og fullstate/RNG-proof; optimizer=None/updates0.
To F32-logitarkiver publiseres og leses tilbake. Alle26tellere er låst;
14V3-targetarrays dekodes én gang, ikke16 (sertifikat er JSON-metadata).

Hverforward kontrollerer625EVAL-modi,fullRNG,60ikke-persistente buffere oggradNone.
Fullmodellhash kontrolleres før/etter og ved sisteforward før gammel scorers
mode/RNG-cleanup; ingen1385fulle modellhashinger. Full egen state etter cleanup
kreves; ingen parameter-/optimizerreload kan skjule endring. Eksisterende
20G/512M/GPU12GiB/CPU-/temperatur-/effekt-/hostvakter og INITIAL3600/3570s består.

107eiere = kvalifiserte104 + ny INITIAL-eier og to tester. Alle102gamle ikke-
guard-eiere er byte-uendret; guard/shell-tillegg reverseres byteeksakt tilf465f445d.
110nye fokuserte CPU-kontroller PASS; tidligere115 gjenbrukes uten ny kjøring.
Første nye pakke stoppet på korrekt avdekket produksjonsfeil: gammel gradient-
CLI stod i ny matcher/dispatch. Bare disse nye fragmentene og bridgekopiene
ble rettet; gamle ruter/strenge krav er uendret. Feilkvittering001 beholdes,
ny110PASS er002. AST/bash-n/diff/stale-CLI-kontroller PASS.
Fersk reell metadata-/planbuilderkontroll inkl.prosjektimport: null modeller,
optimizer, PT-/NPZ-dekoding og CUDA-init;107kilder/26tellere/SEG-oppsett/ny modell-
identitet/fysisk binding/all6false verifisert. Runtime/fysiske metadata/modell-
kontrakt er eksakte innebygde typer, ikke TorchVersion-subklasser.
Dette er kildekvalifisering, ikke actual INITIAL eller læringsgevinst.

## Implementert og kontrollert denne bølgen

Den vedtatte enkeltkandidaten er `training_objective='M5_side_mean'`:

`L = S_side_M5/N_side_M5 + (sum S_activity + sum øvrige S_side)/A_b`.

M5-side får egen middelverdi over sertifisert støtte; de andre ni oppgavene
beholder sine masker og A_b-nevner. Ved N_side_M5=0 er M5-leddet og direkte
gradient null, fortsatt koblet til logits. M5-head får gradienttensor, slik at
AdamW-slotsteg følger øvrige heads; momentum kan fremdeles flytte vekten.
Bare A_b=0 gir opprinnelig whole-batch-skip. Ingen nye terskler/kalibratorer,
lambda-grid, feature-/TF-fjerning eller endret optimizer/klipp er innført.

M5 bruker fortsatt M15/H1/H4/D1, alle åtte familier og D1/makro før sitt head:
familie-/TF-attention, kryss-TF-blanding og delt representasjon. Egne outputs
er ikke uavhengige modeller. `backbone_gradient_policy=None` er bevart;
kandidaten kan ikke kombineres med den gamle detach-referansen M5_primary.

Fem eksisterende eiere har minste opt-in-endring: objective/model,
core.future_cuda_step, faktisk step-observer og training_step sin A=0-rute.
Den gamle None-ruten beholder kontraktdict/hash, statekeys, prior-/skåringseiere,
initialisering/RNG og numerikk. Kandidaten har egen objektiv-/readout-/modell-
identitet og endrede identitetsbuffere; gammel state avvises før parametercopy.
Legacy physical_input_identity er bare referanse: ny modell-SHA bindes til de
samme input-/normaliserings-/målkomponentene. Prior-/skåringsidentitet er fortsatt
legacy; den er ikke retagget eller refittet som ny treningsidentitet.

Core krever eksplisitt plan.training_objective og full model_contract som
stemmer med faktisk modell/readout før zero_grad/forward. Feil legacy/candidate-
kobling avvises begge veier. Observatøren bruker N_side_M5 for kandidatens
M5-biasgradient, A_b for andre TF, og merker kandidattelemetri eksplisitt.
Gamle rapporters form og nevner er uendret.

104 kildeeiere: de gamle101 minus5 endrede + de samme5 + ny metadataeier og
to testfiler. Alle96 øvrige gamle eiere er byte-uendret. Ingen guard/shell-
eller datakode er endret. Metadataeier:
`gx1/audit/native_future_state_m5_primary_side_mean_v1.py`.
Den binder design003, eksakt gammel source-plan-SHA6c22985e..., ny modell-/
inputidentitet, frosne priors og den originale første issue-mix-passeringen.

115 fokuserte CPU-kontroller PASS på første kjøring:37nye (22tap/modell +15step)
og78 relevante gamle objective/model/observer/core-cases. Eksisterende capped
4G/512M/CPU0–7/én numerisk tråd, CUDA eksplisitt sperret. Dekker uavhengig F32-
taps-/gradientuttrykk, masker/støtte, N=0/A=0, faktiske step-/observerkoblinger,
AdamW-slotsteg, observer on/off state/RNG og gamle default-/restoregarantier.
AST, syntaks og avgrenset diff--check PASS. Ingen bred fullsuite er gjentatt.

Fersk kontroll mot faktiske JSON-metadata PASS, også gjennom prosjektimport:
null model-/optimizerkonstruksjoner, checkpoint-/NPZ-dekoding eller CUDA-init.
Gammelt defaultmodelcontract er eksakt originalt; ny kandidatmodell og fysisk
identitet er forskjellige som vedtatt. Prior-/skårings-/truth-funksjoner er
AST-identiske. Input/norm/target/prior og alle TF består. Kandidaten har ingen
INITIAL-reference eller gjenbrukt parametercheckpoint. Det er kilde- og
syntetisk CPU-kvalifisering, ikke ny produksjonsgradient, CUDA-replay eller læring.

SOURCE-backup138filer/3491259arkivbytes er fysisk F_FULLFSYNC og allemedlemmer-
verifisert på separat Mac. Alle104kilder,115testers råXML/logg, kvalifisering og
design er kontrollert mot manifestet. Arkiv-SHA
`09c1672cb22adaca12b79c0fe7709988baf6c8d37810f6b7d5a657f2ac513012`.
Ingen kandidatcheckpoint er produsert eller gjenbrukt; gammel kildebackup er
bare referanse. Etterfølgende policy-/overleveringsbinding beholdes i Git.

## Låst neste INITIAL, replay og læring

Gjeldende design: `V3_M5_PRIMARY_SIDE_MEAN_DESIGN_20261128_003.json` SHA
`d02836f9580baeed534db7a866a0a8e6c0c2f8bf7d448b2a7c48d036c696413b`.
Egen fresh INITIAL kreves på354550input-TRAIN-rader og20727kohort med samme
seed20260911. Gjenbruk kvalifisert featurecache, whole-TRAIN-normalisering,
fabrikk-/kohortprior og skåringsmatematikk. Ingen ny norm-/priorfit. Ny modell-
state/RNG-proof bindes; gammel full model-state-SHA er ikke ny kandidatproof.
Deretter kreves egen kald optimizer/disk-readback/full10-kvalifisering med den
endrede treningsfunksjonen, via eksisterende R/C2-metode og egne eksakte porter.

Første senere læringsbudsjett er én passering,216oppdateringer, batch96,
originale issue-mix-takes0..215:20727rader én gang, uendret AdamW/klipp.
Metadata har kontrollert alle216take-hasher og full disjunkt medlemskap; ingen
ny shuffle eller målbasert reseleksjon. Sammenlign mot egen fresh INITIAL,
frosne priors og autentisert originalPASS1 ved samme216budsjett; aldri1080.
OriginalPASS1 er bundet til egen RESULT/TERMINAL og scoring etter216steg i
original issue_mix_physical. Det finnes/kreves ingen216checkpoint/full10.
Original/current scoringfunksjon var AST-identisk ved siste kontroll.

Full20727kohort på alle5TF: rad-/målbar-NLL/Brier, kalibrering/rangering,
aktivitet, alle25TF×UTC-målår og eksisterende spec/masker/UNKNOWN. Målbar-AUC
forblir NOT_IMPLEMENTED der eksisterende spec mangler implementasjon.
M5-forbedring må måles; bedre hjelpetall/lokal cosine erstatter ikke dette.
Ingen automatisk andre passering, viderefit eller justering etter TEST.

## Målt begrunnelse og ubeviste grenser

Den fullførte, frosne1080diagnosen hadde én lokal motrettet samlet rågradient
av tre TRAIN-pakker; EVAL hadde ingen av tre. Gram-algebra for én vedtatt
middelverdiregel støttet å studere kandidaten, ikke optimalitet eller effekt
av faktisk AdamW/klipping/momentum. Alle inputs/TF ble beholdt. Kun288disjunkte
TRAIN-rader og én TRAIN-dropoutrealisasjon per pakke; ingen kohortprevalens.

Ekte FINAL1080 er fortsatt M5TRAINFAIL på proper scores. Ny kandidat har ingen
læringsresultater. Ny INITIAL/cold/fit er ikke startet. Ingen senere kronologisk
generalisering eller økonomisk edge er målt. TEST er fortsatt forseglet.

## Kvalifisert datagrunnlag og funksjon

- Native OANDA practice/XAU_USD M5 MBA finnes fra 2009 til juni 2026.
  Alle kildeår/TF er skannet. Separat rettet provider-observasjonsreferanse
  har 542 753 høyere-TF-barer og 7 055 789 eksakte feltsammenligninger uten avvik.
- 1 410 restaurerte M5-observasjoner er utenfor vedtatt PAIR_WEEKCLOSED-domene.
  Referansen er ikke innført som modellinput eller ny featurehistorikk.
- 354 550 TRAIN-rader (2021–2025) har null tapte/ekstra rader fra lagret råkilde til
  canonical/CAPTURE. Alle 17 870 ukentlig-grid-fravær er allerede fravær i råsvar;
  ingen priser skal oppdiktes eller gap automatisk klassifiseres som stengt.
- V3 har 1 772 410 modne, kjente aktivitetsceller og 340 umodne haler
  (M5/M15/H1/H4/D1: 1/3/12/48/276). Tvetydig side blir aldri FLAT.
  Originale nominal-/kompletthets-/sourcegap-/kausale ATR-masker beholdes.
- Full fersk V3 INITIAL på 354 550 rader og egen C2-kald replay er kvalifisert.
  Låst COHORT-scoring skiller factoryreferanse, INITIAL og COHORT-prior;
  alle fem TF vurderes med rad-/målbarvekting, kalibrering og 25 tidsblokker.
- Åtte genuine spesialistfamilier og D1/makro samarbeider med M5 som hovedklokke
  og M15/H1/H4/D1-kontekst. M30 trenger egen kontrakt-/nyttevurdering.
- De 18 interne recurrence-/squeeze-prefixfunnene ble avkreftet før faktisk
  konsumhistorikk. Ingen ny inputbit eller gjentatt full replay er begrunnet.

## Fortsatt ubevist

13/3/4-statusen er ikke oppgradert av teknisk logging, dataparitet eller replay.
Historiske V1/V2 FAIL er ikke gjeldende V3-nevnere eller nye V3-læringsresultater.

- 03/07: historisk samme-feed markedskalender/quote-tilgjengelighet og relevant
  source-known/asof er uavklart. Fravær alene beviser ikke markedsstenging.
- 09: relevant publisering/revisjonsvintage for makro er fortsatt uavklart.
  44 av 61 felt er OANDA-prisderivater fra 11 instrumenter; øvrige 17 er
  COT4/Treasury9/VIX2/GLD2. Ingen aktuell OANDA44-lookahead er målt.
  May18 Treasury er kjent 2467 s før første faktiske input; Apr1 før faktisk
  input 2022-04-03T22:05Z er UNKNOWN. Deklarert 2022-04-03T04:00Z er et separat,
  sterkere klokkekrav; begge publiseringspåstander er ubevist.
  Ingen automatisk arkiv-/HTTP-retry.
- 11/12: provider-HLC-observasjon er ikke ubetinget markedskompletthet eller
  representativitet. Nominal klokke og observerte providerbarer er ulike bevis.
- 15/19: V3-læring og senere generalisering er ikke kvalifisert. TRAIN-år med
  whole-TRAIN-statistikk er ikke kronologisk OOF eller uavhengig senere evaluering.

Full kalender/vintage er ikke et universelt hinder for alle lokale tekniske
kontroller. En avgrenset fit trenger egen eksakt admission; læring og senere
generalisering må måles som utfall, ikke antas bevist før første fit.

## Varige kjøre- og oppryddingsgrenser

- Det varige M5/MTF/26-måneders-MBP-målet i `GX1_RULES.md` består.
  Målet er nyttige tosidige prognoser og senere LONG/SHORT med liten MAE før MFE;
  GC/orderbok er utsatt, ikke slettet. Metode: `docs/NATIVE_LEARNING.md`.
  Én tung CURRENT-jobb via `scripts/gx1_capped_run.sh`, lås og eksisterende
  hardware-/hostvakter; frosne kilder/policy under kjøring. Stabile lange
  kjøringer kontrolleres omtrent hvert 15.–30. minutt, ikke minuttvis.
- Ingen TEST-tilpasning, M1-retningsinput/fasit/normalisering/utvalg, GC,
  Entry/Exit, broker/live/paper/ordre/spending/promotion i denne bølgen.
  TEST er forseglet; juni 2026 er gjenbrukt utviklings-VAL.
- Ingen fast tapsgrense/maksimal holdetid eller fjerning av genuine familier/TF.
  Teknisk PASS, alltid FLAT/HOLD og TRAIN-score beviser ikke handelsnytte.
- Alle originale MAIN-/recovery-checkpoints, kvitteringer, inputs og backuper
  beholdes. Intet nytt slettevedtak foreligger.
  `full_project_retention_cleanup_20261120_001` er forbrukt med resterende 0.
  DATA/RUNS ryddes bare av `gx1.scripts.cleanup_gx1_evidence_v1` etter regel 9,
  med fersk dry-run, kanonisk prosjektlås, verifisert eierskap/referanseomfang
  og eksakt godkjent inventar.

## Bevis som åpnes ved konkret behov

E = /home/andre2/GX1_RUNS/GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001.
Policy binder eksakte SHA og originalkvitteringer.

- V3_M5_SIDE_MEAN_INITIAL_SOURCE_QUALIFICATION_20261128_001.json:
 107eiere/110nye tester/0metadata-modeller eller payload; INITIAL ennå ikke kjørt.
- V3_M5_PRIMARY_SIDE_MEAN_SOURCE_QUALIFICATION_20261128_001.json:
 104eiere/115fokuserte tester/ferske metadata/0payload-model-CUDA/ny identitet.
- V3_M5_PRIMARY_SIDE_MEAN_SOURCE_BACKUP/SOURCE_BINDING_20261128_001.json:
 138fysisk verifiserte medlemmer, alle104kilder og115tester bundet; ingen ny NN.
- V3_M5_PRIMARY_SIDE_MEAN_DESIGN_20261128_003.json:
  egen INITIAL/replay kreves; første fit er låst216steg, ikke innrømmet.
- V3_M5_SHARED_OBJECTIVE_GRADIENT_ACTUAL_REVIEW/ASSESSMENT_20261128_001.json:
  forbrukt6forwards/60autograd/0updates og lokale state/RNG/Gram-bevisgrenser.
- V3_M5_SHARED_OBJECTIVE_GRADIENT_FINAL_BACKUP_20261128_001.json:
 193fysisk verifiserte medlemmer på separat Mac, inkludert gamle kilder/bevis.
- V3_FIXED_CONTINUATION_FINAL_BACKUP_20261128_004.json:
 186medlemmer/ekte1080råvektbackup utenfor Git; bare historisk referanse.

Aktuell kandidat har ingen NN-root/CLAIM/admission. Eldre fullførte/avbrutte
planer relanseres aldri; gamle byte-/funksjonsvakter svekkes ikke for å kjøre
dem med ny kilde. Åpne eldre bevis bare ved konkret avvik/gatebehov via policy/Git.
