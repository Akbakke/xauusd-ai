# CURRENT_HANDOVER — GX1

## Autoritet og arbeidssted

- Arbeid bare i `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
- Les `GX1_RULES.md` helt; uendret SHA256
  `2c7f0fc9e564d5986db59157dee6cc947bdfd3260f742bacc464853a28683a58`.
- `NEXT_RUN_POLICY.json` er eneste arbeidsstatus. Originale terminaler,
  prosessobservasjon og hashbundne kvitteringer overstyrer prosa.
- Overtakelse: branch/log, `bash scripts/gx1_handover.sh --check`, dette
  dokumentet og aktuelle policyfelt. Eldre bevis åpnes bare ved konkret behov.
- Root eier policy, launch og samlet kontroll. Andre agenter har avgrenset eierskap.
- Historikk ligger i Git og originalkvitteringer; ingen nye historikkmapper.

## Gjeldende status og neste steg

Siste faktiske jobb er `native_v3_m5_shared_objective_gradient_20261128_001`:
CLOSED_CONSUMED_COMPLETE, remaining_invocations=0, relaunch_allowed=false,
execution_authorized=false og training_authorized=false. Alle seks globale
flagg var false ved admission, CLAIM og lukking. Ingen NN-jobb kjører.
Edge-målet er aktivt og uoppfylt. Gjeldende neste felt er
`native_v3_m5_primary_side_mean_20261128_001`, kun lukket design/kildeklargjøring;
ingen ny NN eller fit er innrømmet. NEXT_RUN_POLICY er eneste arbeidsstatus.

**M5 bruker allerede de andre tidsrammene som hjelp.** Faktisk forward har
familie-/TF-attention, kryss-TF-blanding og felles D1/makro-kontekst før M5-head.
Dette er én delt MTF-modell med egne outputs. `backbone_gradient_policy=None`
lar alle oppgaver lære i den delte modellen. Alle åtte genuine familier,
M5/M15/H1/H4/D1 og kausale inputs er bevart. Kobling beviser ikke nyttig M5-edge.

Dagens native tap summerer kjent aktivitet og sertifisert side på alle fem TF,
delt på samlet kjent aktivitet. M5 har ingen særskilt prioritet i dette tapet.
En lokal gradientkonflikt er målt; den begrunner ikke fjerning av høyere-TF-input.

## Siste måling og bevisgrense

Frosset kildecommit `ea47a12f2`, plan-SHA
`6c22985eb54f3c496bd314d66355806dc342eca4a720bf6518a8518302d67e87`.
Faktisk 154.22 s, indre/ytre exit0 og alle seks bookends PASS. Eksakte 24 tellere:
seks model/backbone/readout-forwards, 60 autograd-kall og seks observasjoner;
én model/optimizer/cache/target/checkpoint-load/precheck/strict-restore;
null optimizeroppdateringer, backward, nye checkpoints, logitarkiver eller fits.

Egen autentisk FINAL1080 med full10-proof brukes. Rekkefølge:
EVAL_GRAD takes216/323/430, deretter TRAIN_GRAD samme tre pakker. Hver pakke
har96rader, samlet288disjunkte av20727TRAIN-rader, alle2021–25 og alle fem TF.
Utvalget dekker258av1377kildevalgte22h-døgn; dette er ikke kalenderbevis.
Begge modus bruker grad_enabled=true/equal_tf=false. EVAL-grad er ikke den
lagrede equal_tf=true/no_grad-skåringsruten. Kun én TRAIN-dropoutrealisasjon
per pakke, sekvensielt fra autentisk1080RNG; ingen reset mellom TRAIN-pakkene.
Autograd gir ingen ekstra RNG-trekk. Paired medlemskap, truth og support er like.

Samlet rågradient mot M5-side, over hele backbone:

| Modus | take216 | take323 | take430 |
|---|---:|---:|---:|
| EVAL, cosine | +0.053613 | +0.032094 | +0.004739 |
| TRAIN, cosine | +0.037385 | +0.032898 | -0.003821 |

TRAIN430: M5-side selv bidrar +0.000468370, M5-aktivitet +0.000009555 og
øvrige åtte oppgaver -0.000512153; samlet dot=-0.00003422847, klart utenfor
F64-margin2.40e-11. Øvrige åtte oppgaver motarbeider M5-side i323/430 i begge
modus. M5-aktivitet motarbeider M5-side i216 i begge modus. Dette er lokale
superviserte oppgavegradienter, ingen dom over nytten av TF-input eller features.

Gram-algebra bygger på separat målte nativeF32-komponentgradienter. F64-
gamma/Cauchy/ULP-marginer dekker skalarmåling og Gramreduksjon, ikke nativeF32
joint-backward, faktisk AdamW/klipping/momentum/decay eller historisk årsak.
Gruppen all_backbone er unionen, ikke en ekstra disjunkt familie som kan summeres.
UNKNOWN og manglende støtte bevares. Tre pakker/én TRAIN-realisasjon måler
ikke konfliktens forekomst i hele kohorten eller forventning over dropout.

Alle immutable stateproof,625navngitte modi,60nonpersistente buffere og
parameter-gradNone er kontrollert før cleanup. Bare opprinnelige modi og full
RNG restaureres etter kontroll; ingen model/optimizer/checkpoint-reload skjuler
feil. STATE=PASS og siste full10 er eksakt autentisk1080. Ingen nye vekter.

Alle hardwarevakter bestod:103signerte målinger, ingen stop/fatal/maintenance,
peakGPU53C/minne54C/187.44W/9938MiB, CPU40C/41.76W. Hostledig minst54.764GB,
commitmargin49.519GB;20G/512M/CPU/VRAM/temperatur/effekt/tidsgrenser uendret.
Windowsboot4/WSLboot5e297a5c-dffd-4219-9c59-a944fe992542 uendret.
CLAIM PID1491701/start50242657 er avsluttet.

101 kildeeiere og125fokuserte kontroller (38eier+87guard) PASS. Av de gamle98
kildene er96ikke-guard-filer byte-uendret; de to guard/shell-tilleggene reverseres
eksakt til75bd0315b. Originale10task-/45par-løkker er AST-identiske. Fresh egen
1080lineage/input/metadata, nullmetadata-model/optimizer/PT/NPZ/CUDAinit, også
under prosjektimport. Før første test ble bare foreldet CLI, manglende
precleanup-modekontroll og syntetisk fixturetail rettet i nye eiere.
Én kald hostforespørsel traff2s før CLAIM; neste samme2sforespørsel og faktisk
CLI/hardware-preflight bestod. Ingen vakt/timeout ble endret. SOURCE-backup147
filer er fysisk F_FULLFSYNC/allemedlemmer-verifisert på separat Mac.
Original1080Macarkiv ble fysisk rehashet identisk; alle ni foreldrebindinger er
allerede dekket. Ingen ny checkpointkopi trengs. Alle gamle feil/CP/backuper beholdes.
FINAL-backup193filer/7323997arkivbytes er fysisk F_FULLFSYNC og allemedlemmer-
verifisert på separat Mac, inkludert alle NN-resultater/tilstandsbevis, kilder og
gjeldende enkeltkandidatdesign. Arkiv-SHA
`c3a5783f0b697fd9927e2ce44030256ed7c23c9eac3a31cec79b43b9c9f19c08`.
Sluttbindingen kontrollerer alle101kildeeiere og alle ROOT-/metodebindinger.
Etterfølgende policy-/overleveringsbinding beholdes i Git uten selvrefererende hash.

## Én konkret neste læringskandidat

Lukket design `V3_M5_PRIMARY_SIDE_MEAN_DESIGN_20261128_003.json` gjelder bare:

`Lnew = S_side_M5/N_side_M5 + (sum S_activity + sum øvrige S_side)/A_b`.

M5-side får egen støttenormalisert middelverdi. De andre ni oppgavene beholder
sine masker og A_b-denominator; alle TF-input/heads/familier/None beholdes.
Ved null M5-side-støtte er bare dette leddet/gradienten null; øvrige oppgaver
fortsetter, og den opprinnelige whole-batch-skip gjelder bare når A_b=0.
Dette er en eksplisitt ny vektingsregel og kontrakt, ikke en tallfeilrettelse.

Modellfri reskalering av lagret Gram gir positiv samlet M5-dot i alle seks
observasjoner, med alpha=A_b/N_side_M5 på7.27–8.73. Dette er et argument for å
teste denne ene kandidaten, ingen målt ny nativeF32-autograd eller læringsgevinst.
Sterkere M5-gradient kan endre global klipping og alle AdamW-oppdateringer.
Ingen lambda-grid, etterkalibrering, terskelfit eller kandidatvalg er gjort.

Neste arbeid er minste opt-in objektiv-/identitetsendring og fokuserte faktiske
F32-tap/gradient/masketester. Uendret default og gamle checkpoints bevares.
Ny modell-/treningsidentitet beregnes eksplisitt: gammel physical_input_identity
inneholder gammel model_contract_sha256 og er bare referanse, aldri ny identitet.
Frosne prior-/skåringskontrakter beholdes under sin kvalifiserte legacy-identitet.
Deretter kreves egen fersk INITIAL på354550TRAIN-rader og20727kohort, samme
seed20260911, samt egen kald optimizer/full10-kvalifisering. Gjenbruk input,
cache, normalisering, priors, replay- og skåringseiere. Ingen ny norm/priorfit.

Første fremtidige læringsbudsjett er låst til én passering:216oppdateringer,
originale issue-mix-takes0..215,20727rader én gang, batch96, samme AdamW/klipp.
Egen sluttilstand og full kohortskår på alle fem TF kreves. Sammenlign mot egen
fersk INITIAL/frosne priors og autentisert originalPASS1 ved samme216budsjett;
1080 er ikke matchet sammenligning. OriginalPASS1 er bundet via egen
RESULT/TERMINAL og scoring etter216steg i originalkilde; ingen216checkpoint
finnes eller kreves. Original/current issue_mix_physical er AST-identiske. Rad-/målbar-NLL/Brier, kalibrering/rangering,
aktivitet og alle25TF×målår rapporteres med eksisterende spec/UNKNOWN.
M5-forbedring skal måles, ikke erstattes av bedre hjelpetall eller lokal cosine.
Eksakt plan/tellere/runtime og separat aktuell admission kreves før enhver NN.
Ingen automatisk andre passering eller viderefit. Alle seks globale flagg er false;
training_enabled=false stenger trening. TEST og alle vakter består.

Ekte FINAL1080 er fortsatt TRAINFAIL for M5 proper. Tidligere frosset2×2 viste
M5-forverring ved backbone864→1080 under begge readouts, samtidig med readout-
forbedring under begge backbones; det er funksjonsavhengighet, ikke historisk
optimizerårsak. Ingen senere kronologisk generalisering eller økonomi er målt.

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
Policy binder eksakte SHA, originalkvitteringer og egne snapshots.

- V3_M5_SHARED_OBJECTIVE_GRADIENT_ACTUAL_REVIEW/ASSESSMENT_20261128_001.json:
  faktisk6forwards/60autograd/0updates, state/RNG/Gram og lokale bevisgrenser.
- V3_M5_SHARED_OBJECTIVE_GRADIENT_NORMALIZATION_ALGEBRA_20261128_001.json:
  kun lagret F64-Gram-algebra for én regel; ingen ny modellkjøring.
- V3_M5_PRIMARY_SIDE_MEAN_DESIGN_20261128_003.json:
  lukket enkeltkandidat, egne INITIAL/replay-krav og216oppdateringers startbudsjett.
- V3_M5_SHARED_OBJECTIVE_GRADIENT_SOURCE_QUALIFICATION/PREFLIGHT_20261128_001.json:
  101eiere/125tester og egen metadata/host/CLI-kvalifisering.
- V3_M5_SHARED_OBJECTIVE_GRADIENT_SOURCE/FINAL_BACKUP_20261128_001.json:
  separate fysiske Mac-backuper; aktuell fullføringsstatus og manifeste i policy.
- V3_FIXED_CONTINUATION_FINAL_BACKUP_20261128_004.json:
 186medlemmer/ekte1080råvektbackup utenfor Git, fysisk rehashet identisk.

Aktuell root /home/andre2/GX1_RUNS/NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT_20261128_001
har original COMPLETE-terminal og er forbrukt. Neste M5-side-mean-design har ingen
NN-root/CLAIM/admission. Eldre fullførte/avbrutte planer relanseres aldri; åpne
eldre bevis bare ved konkret avvik/gatebehov via policy/Git.
