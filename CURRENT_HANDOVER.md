# CURRENT HANDOVER — GX1, 03.12.2026

Dette er gjeldende overlevering. Historikk finnes i Git. Originale planer,
feilkvitteringer, checkpoints og SOURCE/FINAL er bevart. Faktiske prosesser,
terminaler og policy overstyrer prosa; dokumentet gir ingen launchautoritet.

## Startpunkt for neste agent

Arbeid bare i `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
Mac-checkout og andre worktrees/grener er lagring. SSH-alias fra Mac er
`gx1-3090`; SSH starter i Windows. Linux-ruten er
`wsl.exe -d Ubuntu-22.04 -u andre2 -- bash -lc`.

Start i CURRENT:

```bash
git branch --show-current
git log -5 --oneline
cat GX1_RULES.md
bash scripts/gx1_handover.sh --check
```

Les deretter bare denne filen og aktuelle felt i `NEXT_RUN_POLICY.json`:
`current_work.direction_low_adverse_work.status`, `current_stage`, `next_action`,
`active_stage`, `active_plan`, samt de seks globale treningsflaggene.
`current_work.direction_low_adverse_work` er aktuell arbeidsstatuseier.
`current_work.twelve_point_research` bevarer den avsluttede12punktpakken.
`current_work.oof_prefix_work` tilhører den avsluttede F1–F4/META-kampanjen.
Åpne eldre kvitteringer bare ved et konkret avvik eller en nødvendig ny gate.

Status: `DIRECTION_LOW_ADVERSE_DEPENDENCE_DIAGNOSIS`.
Brukeren har03.12 godkjent planen og bestilt et aktivt mål: meningsfulle
OPP/NED-bevegelser med liten konservativ MAE før gunstig MFE fra minutter
til timer/dager, som grunnlag for senere handler. Første steg er ny eksakt
output-only diagnose fra ferdige prognoser/targets/episoder uten fit.
Ingen støy-/MAE-terskel eller nyttevekt gjettes. Fullnative historikk er
en senere hypotese, ikke målt forbedring. Den gamle12punktpakken er COMPLETE.
Forskningspakken med 12 punkter er fullført innen dokumentert scope.
Det varige GX1-målet om dokumentert handelsedge er fortsatt uoppfylt.

Ved overleveringskontrollen var ingen CURRENT-forskningsjobb aktiv,
`active_stage`/`active_plan` var null, alle seks treningsflagg false og ingen
forskningsport hadde execution/training-autorisasjon eller gjenværende invokasjon.
De 33 utrackede `configs/research/NATIVE_TA_OOF_*`-planene er beholdt.
Ikke slett, stage, push eller relanser dem for å få et rent arbeidstre.
Siste `--check` avsluttet med 0, men viste `BLOCK_DIRTY_WORKTREE` og
`OPEN_QUALIFICATION_REQUIREMENTS`. Overleveringen er leseklar og gir ingen
generell kilde-/fit-admisjon; nye planer må fortsatt kvalifiseres separat.

## Gjort og viktigste resultater

Den gamle F1–F4 statekampanjen og META er ferdige og konsumert. De ble ikke
relansert. Senere modellforsøk var avgrenset til F1: FIT 2021 og SCORE 2022.
SCORE 2022 er eksponert utvikling, ikke urørt bekreftelse.

Store bevegelser varsles bedre enn retningen: SURV first-any H1-q90 ACT-AUC
0,78799; marginal UP/DOWN-AUC 0,75809/0,76402 mot kausal ATR 0,72417/0,72824.
Samme SCORE-risikosett gir NLL 1,544142 mot frossen FIT-prior 1,585481
(2,6074 % forbedring), men første-SIDE-AUC bare 0,50750.

Egen direkte H1-q90 first-cause SIDE-fasit har FIT 12927 kjente
(6426 UP/6501 DOWN) og SCORE 13203 (6952 UP/6251 DOWN). Hele aksene
70579/70881 og sanne UNKNOWN-masker er bevart. Egen FIT-prior er 0,4970990949;
SCORE prior-NLL/Brier er 0,693472/0,250162. Samme 6264 genuine koordinater,
full-FIT-normalizer, åtte familier, fem TF og fire native D1-felt beholdes.
Fire-landmark-viewet komprimerer historikken; dette er ikke full-native-historie.

| Direkte F1-kontroll | FIT AUC | SCORE AUC | SCORE NLL | SCORE Brier | SCORE accuracy |
|---|---:|---:|---:|---:|---:|
| Lineær, 2 pass/270 updates | 0,64869 | 0,52720 | 0,693224 | 0,250039 | 48,6935 % |
| TCN, 2 pass/270 updates | 0,68531 | 0,53606 | 0,690685 | 0,248772 | 52,5714 % |
| Patch, 2 pass/270 updates | 0,65733 | 0,52985 | 0,691007 | 0,248934 | 52,1927 % |
| Fryst AE-probe, 2 pass/270 updates | 0,53305 | 0,53098 | 0,692257 | 0,249555 | 51,8897 % |
| LightGBM, 64 trær | 0,94463 | 0,51692 | 0,705429 | 0,255754 | ikke rapportert |

Alltid UP har 52,6547 % accuracy på samme kjente SIDE-rader. De fire nevrale
kontrollene slår ikke dette ved fast 0,5; GBDT-accuracy gjettes ikke.
AUC er rangering, ikke treffprosent. Ingen modell eller terskel er valgt/promotert.
Faste naive ranks: siste M5-retur AUC 0,51321, lukket H1 EMA20-helning 0,50927.
F32-null/kvantiseringsties bevares separat. Alle fem SCI-resultater er COMPLETE
med egen INITIAL/mekanikk og fysisk verifisert FINAL. Ingen tekniske vekter
initialiserte SCI; SCORE ble først dekodet etter fit.

De 12 punktene, med detaljer og typedrefs i policyens `items` og evidensfelt:

1. Issue-relativ prisbane: RAW/EVENTS på 354550 unike issues, 991230 logiske rader,
   alle fem TF; original statefasit bevart.
2. Signert MFE/konservativ preMFE-MAE og ekte MBA quote-bounds på hele unionen.
3. Fire egne FIT-nivåsett; 2126430 q-nabosammenligninger uten ordningsbrudd.
4. Faktisk sensurert førstetreff-/tidsmodell og frossen SCORE-priorsammenligning.
5. 12275 komplette close-legs, øvrige fragmenter og lead/capture-kontroller.
   Lineær fast p>=0,5 fanget 0; dette beviser ingen tålmodighet eller handel.
6. Kausal storhendelsesprognose målt mot ATR-kontroll.
7. Separate UP/DOWN-prosesser og direkte first-cause SIDE med ekte masker.
8. Fem faste matchede SIDE-kontroller og to naive referanser som vist ovenfor.
9. Samme-FIT-kurver og lokal SURV-encoder-gradient: første96 har 17 SIDE-ledd/
   5760 trajectories, SIDE-vekt 0,00295139 og encoder-cosine mot fulltap -0,322124.
   Hale19 har 0 SIDE/UNKNOWN. Ingen historisk konflikt-/klippfrekvens er bevist.
10. Fullnative F4 B1: 88/88 ruter, 49/49 endrede armer og 1795/1877 koordinater
    med ikke-null derivat. 75 null er aliaser, 7 er kategorier. Native D1 4/4 med.
    Original kjøring er FAILED; separat metadata-recovery binder observasjonene.
11. Frosne C/O/cal/pool-feil og år/måned/session/egen-FIT-volatilitet kontrollert;
    ingen stabil profildominans, ingen nye fits eller profilvalg.
12. Past-only AE på 70579 rader, 1472 updates: MSE 0,411372→0,299843 uten futureY/
    SCORE. Egen fryst SIDE-probe er faktisk kjørt. GC/MBP-1/makrodekning vurdert.

## Ikke bevist og faglig hindring

Retningen generaliserer fortsatt svakt. GBDT FIT-AUC 0,94463 mot SCORE 0,51692
viser stor FIT-kapasitet og svak senere generalisering. De små, avgrensede
forsøkene avgjør ikke hva hele native modellen eller markedet kan oppnå.

- Ingen urørt bekreftelse eller dokumentert netto handelsedge. Overlappende
  targetrader er ikke uavhengige hendelser.
- Quote-marks/MFE er ikke fills. Totalkostnader, finansiering, slippage, latens,
  likviditet, impact, fill_probability og intrabarrekkefølge er UNKNOWN.
- Historisk OANDA-daglig markedskalender og uavhengig sensurering er uavklart;
  ikke imputer markedsstenging eller påstå ubetinget CDF/kalibrering.
- Lokal konsum-/gradientmåling beviser ikke unik prognoseverdi for hvert felt.
- AE-proben har ekstra pretraining/bottleneck; ingen lik-compute-konklusjon.
- GC26måneders-MBP og 57 eksterne makrofelt er ikke aktive inputs. As-of/vintage,
  roll/basis og dekning må kvalifiseres separat; ekte native D1-felt beholdes.

Ingen teknisk jobb står fast nå. LGBM-rettelsene er gjennomført og verifisert:
hele canonical checkpointdump + eksakt prediktiv tilstand/raw-SHA gjennom to
public lagringsrunder; COLD003 har bitlikt neste tre fra stoppet WARM002.
COLD beholder bare 323898912 bytes ekte aktive F32-rader via public get_data,
uten private flagg eller rebin. SCI64 fullførte på 124,558 s/peak 9,243 GB under
12G-cap. Hypoteser som feilet, originale feil og checkpoints er bevart.

## Artefakter og gjenbruk

Evidensrot i WSL:
`/home/andre2/GX1_RUNS/GX1_M5_PRICE_PATH_RESEARCH_20261202_001`

Separat fysisk Mac-backup:
`/Users/andrekildalbakke/GX1_BACKUP/GX1_M5_PRICE_PATH_RESEARCH_20261202_001`
SOURCE/FINAL har F_FULLFSYNC og uavhengig medlemsreadback. Eksakte SHA/terminal/
receipt/manifest-bindinger står i `conditional_direction_comparison` og øvrige
navngitte felt under `current_work.twelve_point_research`; de kopieres ikke her.

Ferdige inputviews: `STUDY_F1_TCN_FEATURES_001`.
Direkte SIDE-labels: `F1_H1_Q90_CONDITIONAL_FIRST_CAUSE_DATA_001`.
SCI-runs: `F1_SIDE_LINEAR_LOGISTIC_SCIENTIFIC_002`,
`F1_SIDE_TCN_SCIENTIFIC_001`, `F1_SIDE_PATCH_SCIENTIFIC_001`,
`F1_SIDE_FROZEN_PROBE_SCIENTIFIC_001`,
`F1_CONDITIONAL_SIDE_LIGHTGBM_SCIENTIFIC_001`.
Gjenbruk ferdige inputs/targets/outputs/priorer og beståtte kontroller.
Ingen ny gather/materialisering eller fullsuite trengs for ren overtakelse.

Mac-operatørhelper for eksakt eksisterende SSH-rute:
`/Users/andrekildalbakke/GX1_BACKUP/GX1_M5_PRICE_PATH_RESEARCH_20261202_001/MAC_RESEARCH_OPERATOR.py`. `runpy.run_path(path)['remote'](bash, check=False)`
gir stdout/stderr som bytes. Dette er operatørkode; ikke kjør gamle launch-looper.

## Neste handling og grenser

Aktivt mål er03.12-bestillingen om retning med liten motbevegelse.
Klargjør og kvalifiser én ny output-only-plan med hele issueaksen, sanne
masker, hendelsesavhengighet/ledetid og signert MFE/konservativ preMFE-MAE.
Output-only DIRECTION_PATH_READOUT_20261203_001 er COMPLETE og konsumert;
fysisk FINAL er verifisert. Ingen jobb er aktiv.
Et konkret rapportgap avklares før ny modell: pooled13203 versus episode-
delmengde9579 skiller ikke utvalgsendring fra vekting. Ny null-fit-plan skal
rapportere samme delmengde uvektet og alle kjente rader med lik førstetreffvekt.
Ingen fit er innrømmet; alle seks treningsflagg er false.
Det finnes ingen ventende modellkjøring eller automatisk checkpoint-resume.
Bruk `current_work.direction_low_adverse_work.next_action`; den avsluttede
12punktpakkens gamle execution_scope åpner ingen ny kjøring.

Ved videre edgearbeid er det konkrete observerte spørsmålet gapet mellom FIT
og senere retning, ikke flere identiske runder. Bruk ferdige outputs og riktige
known-/episodepopulasjoner som beslutningsgrunnlag. En ny hypotese må være
falsifiserbar og ha stopkriterium og målt budsjett før en ny eksakt plan
kvalifiseres/admitteres av integrator innen gjeldende stående autorisasjon.
Ingen automatisk F1–F4-omkjøring, ekstra epoke, tapsvekt-/terskel-/modellvalg
på senere SCORE eller relansering av konsumerte planer.

TEST fra juli2026 er forseglet; juni2026 er gjenbrukt utviklings-VAL.
Ingen M1-retningsdata, live/paper/demo, Entry/Exit, broker/ordre, spending eller
promotion. Alle genuine familier/TF, fire native D1-felt og alle kapasitets-/
maskinvarevakter består. Ingen fast tapsgrense/maks holdetid. DATA/RUNS ryddes
bare via retention-eieren; ikke slett originalkvitteringer eller checkpoints.
