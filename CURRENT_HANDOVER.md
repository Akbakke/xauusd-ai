# CURRENT HANDOVER — GX1, 01.12.2026

Dette dokumentet erstatter tidligere overlevering. Historikk finnes i Git;
originale planer, checkpoints og kvitteringer er bevart. Ingen trening startes
av denne overleveringen.

## Overtakelse og faktisk tilstand

Arbeid bare i `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
SSH-alias fra Mac: `gx1-3090`; kommandoskallet på PC-en er WSL/Linux.
Mac-prosjektet og andre worktrees er lagring, aldri arbeidssteder.

Ved oppstart i CURRENT:

```bash
git branch --show-current
git log -5 --oneline
cat GX1_RULES.md
bash scripts/gx1_handover.sh --check
```

Les så denne filen og aktuelle felt i `NEXT_RUN_POLICY.json`:
`current_work.oof_prefix_work`, `current_work.status`,
`current_work.current_activity`, `current_work.current_training_scope`,
`current_work.next_action` (samsvarer med global `next_action`) og de seks globale treningsflaggene.
Status fra prosess og autentiserte kvitteringer overstyrer prosa.

Verifisert ved denne oppdateringen: ingen aktiv CURRENT-modell-/treningsjobb.
Alle seks globale flagg er false, og alle åtte DATA/INITIAL/WARM/COLD/C1/C2/O1/O2-
porter er `CLOSED_CONSUMED_COMPLETE`, med null gjenstående invokasjoner.
Aktiv status er `COMPLETE_F1_PILOT_NO_F2_F4_ADMISSION`.
Det finnes ingen F2–F4-admisjon eller startet OOF-metafit. Eldre campaign- og
`current_generation_*`-felt i policy bevares for lineage; de er ikke F2-autoritet.

F1-kjøringenes fryste kildecommit var `a15e34342`. Senere commits har oppdatert
status/overlevering; kontroller aktuell HEAD med kommandoene over.
Git har åtte bevisst usporede `configs/research/NATIVE_TA_OOF_*.json`-planer.
NN-planene inneholder fitstatistikk/readout-initialbiaser. Alle inngår i original
lineage; bevar dem på eksakte stier, aldri slett/omdøp eller push dem til Git.
Siste handover-kontroll viste `BLOCK_DIRTY_WORKTREE` fra disse filene og
`OPEN_QUALIFICATION_REQUIREMENTS`; dette er ikke ny kjøreautoritet.

## Gjort: datagrunnlag, mekanikk og F1

Aktiv profil bruker genuine XAUUSD-tekniske features, åtte familier og
M5/M15/H1/H4/D1, inkludert fire egne D1-felt. GC og 57 eksterne makrofelt er
utsatt. M1 brukes ikke til retning. Mål, loss og NN-arkitektur ble ikke endret
for prefix/F1-arbeidet; treningsobjektivet er fortsatt `M5_side_mean`.

Alle fire modne prefixdatasett, egne normaliseringer/priorer/inputbindinger
og åtte sertifiserte targetprojeksjoner er materialisert: 32 artefakter,
ingen nye råfeaturekopier. De opprinnelige observasjonssertifikatene er
bevart; foldprojeksjoner har egne sertifikater og strengt modenhetscutoff.

| Fold | FIT-år | FIT-rader | SCORE-år | SCORE-rader | NN-status |
|---|---|---:|---:|---:|---|
| F1 | 2021 | 70 579 | 2022 | 70 881 | Begge grener, to pass, COMPLETE |
| F2 | 2021–2022 | 141 460 | 2023 | 70 684 | Kun data materialisert |
| F3 | 2021–2023 | 212 144 | 2024 | 71 208 | Kun data materialisert |
| F4 | 2021–2024 | 283 352 | 2025 | 70 922 | Kun data materialisert |

F1 har egen full-prefix fabrikk-INITIAL: 276 ekte forwards, null oppdateringer
og bitlik egenprior. WARM brukte 96+19+96 rader; COLD gjenopptok etter den
reelle 19-radershalen og reproducerte neste steg med alle ti tilstandsbevis
identiske. Tekniske kvalifiseringsvekter ble aldri vitenskapelig initializer.

En konkret manglende allocatorpolicy-kobling ble rettet før/etter scoring
med eksisterende `release_phase_allocator_cache`. Åtte faktiske frigjøringer
bevarte modell, AdamW, RNG, liveallokering og peak-tellere. Ingen numerisk
modell-/stependring. DATA/INITIAL/WARM ble gjenbrukt gjennom en eksakt
fire-eierbro; 197 øvrige kildeeiere var uendret.

C er kronologisk kontroll. O bruker den forhåndsvalgte private PCG64-
permutasjonen av hele batcher, gjentatt identisk i begge pass. Begge har
samme fabrikk, seed og recipe: B96, to pass, AdamW lr1e-4/decay1e-4,
seed20260911, ordenseed20261130. C1/O1 var ferske fabrikker; C2/O2 gjenopptok
kun eget pass1. Hver gren fullførte 1472 oppdateringer, 2944 totalt.
Alle fire vitenskapelige engangsplaner har eksakte tellere, seks bookends,
0 firewallavslag og uavhengig fysisk SOURCE/FINAL-backup på Mac.
Ingen nye norm-/prior-/kalibreringsfits eller TEST/M1/GC i disse fire jobbene.

Gjeldende sourcekvalifisering dekker 201 eiere og 779 unike aktuelle PASS:
79 tester ble kjørt sist; 700 uendrede tidligere PASS ble gjenbrukt.
Uavhengig numerisk og mekanisk sluttkontroll bestod. Originalkvitteringer
og eventuelle tidligere konsumerte feil beholdes; ingen gammel plan relanseres.

Overtakelsesleseren `scripts/collect_gx1_handover_readonly.py` gjenkjenner nå
ekte lukkede OOF-terminaler. Kilde-/TEST-vitnet autentiseres fra RESULT og
akseptkjeden; original TERMINAL er uendret og `run_authority=false`.
Leseren og dens fokuserte tester ligger utenfor de201 fryste NN-kildeeierne.
Den faktiske `gx1_handover.sh --check` består med riktig F1 O_PASS2-vitne.

Tidligere i samme arbeidsbølge ble full TRAIN/utviklings-VAL målt med F64,
atomisk no-replace metadata innført og en ekte fryst to-NN-adapter kvalifisert.
Originale batchpakker var bitlike; B1-median var 924,477 ms ved 200 W.
B1 mot B256 var ikke bitlikt (maks F32-avvik 2,384e-7), uten binære
beslutningsavvik på den faste prøven. Dette er avgrenset inferensevidens.
Samlerapporten for disse leveransene er referert i
`current_work.four_improvements_goal.result`; de er fullført og skal gjenbrukes.

## Målt læring og gjenværende kvalitetsproblemer

Begge grener bestod den forhåndsvalgte full-FIT-testen: M5 SIDE NLL og Brier
bedre enn egen INITIAL og prior med mer enn1e-12 under både rad- og målbarvekting.
NLL: INITIAL0,6929996 → C0,6899963 / O0,6885479.
Brier: INITIAL0,2499262 → C0,2484323 / O0,2477114.
Dette viser egen fitkapasitet, ikke tilstrekkelig generalisering.

2022 M5, samme populasjoner og låste oppskrifter:

| Metrikk | C | O |
|---|---:|---:|
| Conditional SIDE accuracy | 51,1646 % | 51,9582 % |
| Joint DOWN/FLAT/UP accuracy | 44,8226 % | 45,5727 % |
| Joint balansert accuracy | 37,7447 % | 39,2473 % |
| FLAT recall | 14,0257 % | 18,2165 % |

SIDE har 46 241 kjente etiketter. Joint har 53 328 = 46 241 SIDE + 7 087 FLAT
av 70 881 utstedelser. De 17 553 uløste blir aldri ommerket til FLAT.
Predikert UP på kjent SIDE er C75,9953 % / O50,1892 %.
C har svakere senere SIDE NLL/Brier enn prior; O forbedrer bare svakt.
FLAT underpredikeres. H1/H4/D1 SIDE proper scores er svakere enn prior i
begge grener, og D1 FLAT-recall er0. D1/MTF-kvalitet er ikke ferdig løst.
Ingen vinner, ny terskel, klassekvote, lossvekt eller recipe er valgt på2022.

2021–2025 er tidligere forskningseksponert TRAIN. OOF er intern kronologisk
utvikling; Jan–Jun2026 er gjenbrukt utviklings-VAL. TEST fra juli2026 forblir
forseglet. Generalisering, Entry/Exit, realisert økonomi og edge er ubevist.
De tidligere 17 870 råklokkehullene/sourcekalender/vintage-gapene ble ikke
lukket av F1-arbeidet. Ingen ny DATA/RUNS-opprydding ble utført.

## Nøkkelevidens og gjenbruk

`E=/home/andre2/GX1_RUNS/GX1_NATIVE_TA_OOF_PREFIX_PREPARATION_20261201_001`.
Gjeldende typedrefs i policy er autoriteten; ikke erstatt stier med lignende filer.

| Fil under E | SHA256 |
|---|---|
| F1_RESULT_SUMMARY.json | 7f727216b184e911f3cdf56a49c895fb653e4098bce933a27a06300381f6968d |
| F1_CAPACITY_REVIEW.json | 640e7b2ccf3a7a7cf0a1b1b76a0b08fed039bd7ae32ec501417f89b0d4e09c04 |
| SOURCE_QUALIFICATION_002.json | d189eb62b126ca187eecf23449d4f544463c85715203085a334e24a43dba4288 |

`E/OOF_PROCEDURE.json` binder den faste metoden. `E/SOURCE_DESIGN.json` og
`E/SOURCE_SCOPE.json` er den fullførte prefix/F1-scopen, ikke en F2-launchplan.
`technical_readiness`, `independent_reviews`, `branch_results`,
`scientific_FINALs` og `derived_review_backup` finnes i policyens OOF-blokk.
Alle fire foldmanifester er bundet i `data_result.report.folds` under
`/home/andre2/GX1_RUNS/NATIVE_TA_OOF_PREFIX_DATA_20261201_001`: filene
`F1_MANIFEST.json`, `F2_MANIFEST.json`, `F3_MANIFEST.json`, `F4_MANIFEST.json`.
Bruk eksisterende `data.metadata()` for autentisert metadata; ingen ny NPZ-
eller råfeaturedekoding bare for å rekonstruere denne overleveringen.

Uavhengig Mac-backup av samlerapporter og operatørkilde:
`/Users/andrekildalbakke/GX1_BACKUP/GX1_NATIVE_TA_OOF_PREFIX_PREPARATION_20261201_001/F1_FINAL_REVIEW_001`.
Eksakte Mac-stier til hver original SOURCE/FINAL ligger i backupkvitteringene
bundet i den enkelte stagegate.
Metadata og kilder er hash-/F_FULLFSYNC-verifisert. Vekter/rådata/private
fitstatistikker skal ikke pushes; bruk eksplisitte Git-stier ved commit.

## Konkret neste arbeid — ikke en startkommando

F2–F4-data finnes; kjørerutene er ennå ikke implementert eller kvalifisert.
Det er ikke nok å endre run-ID, dato eller sekvensnummer i F1-planene.

1. Les låst OOF-prosedyre og eksisterende F2-manifest. Definer én konkret
   F2-kildescope med falsifiserbart spørsmål, stopregel og tidsbudsjett basert
   på målt throughput. Ikke refitt ferdige prefixstats eller bruk F1-vekter.
2. Utvid eksisterende eiere minimalt: `gx1/audit/native_future_state_oof_campaign_v1.py`
   (`build_plan`, `_reject_completed_kind`, fold/run-/parentbinding), eksisterende
   `native_future_state_oof_campaign_runtime_v1.py` (WARM har tail19-literal),
   `gx1/contracts/gx1_capped_execution_v1.py`, `scripts/gx1_capped_run.sh` og
   `scripts/gx1_guarded_trainer_exec.sh`. Nåværende dispatch, cap736 og tidsgrenser
   gjelder F1. Gjenbruk prefix-loader, `make_schedule/step/score` og checkpoint-
   eierne; ingen nytt rammeverk eller forebyggende refaktorering.
3. Kvalifiser ny kildegenerasjon med fokuserte tester og ekte metadatafeller;
   behold201-kildebevis/F1-output som originalhistorikk. Q002s eksakte
   allocatorbro skal ikke omskrives for å gjøre ny kilde gyldig.
4. F2 trenger egen full-prefix INITIAL og nødvendig ekte tail-/restorebevis,
   ferske engangsplaner, faktisk preflight, fysisk SOURCE-backup og eksakt
   policyadmisjon før NN. Gamle F1-engangsplaner er konsumert og skal aldri relanseres; gjenbruk
   fungerende operatørfunksjoner ved ny kildekvalifisering. Den gamle F1-
   supervisoren er ikke en F2-launcher. Dokumentoppdateringen starter ingen jobb.
5. Etter genuine F1+F2 C/O-output: forsegl rå OOF2022–23, kvalifiser egen
   engangsrute for de forhåndsvalgte35 metaparametrene og forsegl koeffisientene
   før F3/F4-rapport på2024–25. Dagens `KINDS` har ingen metafitautoritet.
   Gjenbruk `gx1/models/native_chronological_oof_profile_v1.py`; ingen gammel
   fullTRAIN-/VAL-kalibrator på tidligere folds, ingen tilpasning på2024–25.

Integratoren kan kvalifisere lokale planer innen eksisterende brukerautorisasjon
etter GX1_RULES; en ny brukerbekreftelse kreves ikke rutinemessig. Ingen fit er
likevel admitted nå. Original30-epokerskampanje er terminal EARLY_STOP etter fem
epoker; gamle hoved-/resumeplaner er heller ikke startpunkter.

## Drift og ubeviste grenser

Én tung CURRENT-jobb gjennom `scripts/gx1_capped_run.sh`, ingen fryst kilde-
eller policyendring.200W mål/250W nødstopp; GPU75°C/minne80°C/VRAM12GiB,
CPU80°C/125W og hostminne-/commitheadroom minst8GiB. Bevar faktiske vakter.
Stabile langkjøringer kontrolleres omtrent hvert15.–30.minutt eller sjeldnere;
ingen minuttvis modellpolling eller arbeid for å fylle ventetiden.

F1s fire segmenter tok6022,917s(1t40m23), uten preflight/operator/SOURCE/FINAL.
Et fullt F1-pass tok omtrent21,5min. En hel354550-raders epoke og generell
2t-garanti er ikke målt her. Faktiske topper var196,19W/core63°C/minne72°C,
CUDAreserved10089398272bytes(9,40GiB). Reboot skjer bare ved trygg avsluttet
jobbgrense og konkret behov; ingen automatisk midt-jobb-restart.
Ingen live/paper/broker/ordre/spending/promotion eller nye taps-/holdetidsregler.
DATA/RUNS slettes bare via retention-eieren etter GX1_RULES9.
