# CURRENT HANDOVER — GX1, 01.12.2026

Dette dokumentet erstatter tidligere overlevering. Historikk finnes i Git;
originale planer, checkpoints og kvitteringer er bevart. Ingen trening startes
av denne overleveringen.

## Overtakelse og faktisk tilstand

Arbeid bare i `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
SSH-alias fra Mac: `gx1-3090`; SSH starter i Windows; bruk eksplisitt WSL Ubuntu-22.04 som andre2.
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

Verifisert etter F2: begge C/O-grener har fullført to pass,
5896vitenskapelige oppdateringer totalt, med eksakte tellere, seks bokstøtter
og fysisk SOURCE/FINAL. Ingen aktiv CURRENT-jobb; alle seks treningsflaggfalse.
F2 har egen INITIAL141460/553/0 og WARM96+52+96/COLDfull10, begge uavhengig
kontrollert. F2 består låst full-FIT M5SIDEkapasitetsregel i begge grener.
Senere2023 er blandet, ikke dokumentert edge.

Aktiv status er `GEN4_SOURCE_QUALIFIED_NO_META_OR_F3_F4_ADMISSION`.
`GEN4_SOURCE_SCOPE.json`/`GEN4_SOURCE_DESIGN.json` binder nødvendig neste
kildearbeid: én35parameterCPUmetafit på råF1/F2-OOF, deretter F3/F4 med
metaseal før execution og fast F64readout etter begge grener. GEN4-kilde er kvalifisert; ingen META/F3/F4-plan er innrømmet nå.
F1/F2originale kildegenerasjoner og kvitteringer bevares. Ingen data-/stats-
rebuild, ny oppskrift, HPO, TEST, M1 eller GC åpnes.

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
| F2 | 2021–2022 | 141 460 | 2023 | 70 684 | Begge grener, to pass, COMPLETE |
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

## F2 fullført; GEN4 kvalifisert, ingen admisjon

F2 INITIAL002:141460rader/553forwards/0updates og bitlik egen prior.
WARM001:96+52+96rader. COLD001 gjenopptok etter52-halen og gjenskapte
neste steg med alle ti tilstandsbevis bitlike. Ingen tekniske vekter
initialiserte vitenskapelig trening. C2/O2 gjenopptok bare eget pass1.
De fire segmentene fullførte5896oppdateringer på11583,768s(3t13m04),
uten operator/preflight/SOURCE/FINAL, med eksakte tellere/seks bokstøtter,
firewall0/forbidden0/TESTM1GC0 og separate fysisk verifiserte backuper.

INITIAL001 ble avvist før CLAIM fordi signert telemetri timet ut.
Eksisterende Windows-oppgave GX1HostTelemetryBridge ble startet på nytt;
fersk signert måling bestod. Ingen guard-/grenseendring, ingen relaunch av001.
Originale feilkvitteringer bevares. F2s kildecommit var44d504c0a.

Begge grener består låst full-FIT M5 SIDE-kapasitet under rad-/målbarvekting:
NLL INITIAL0,693121815 → C0,690723858/O0,690986015,
Brier0,249987317 → C0,248791786/O0,248921462.
Senere2023 SIDEaccuracy C51,8183%/O51,7344%, jointaccuracy44,9827%/45,3199%,
FLATrecall5,9082%/14,2571%, predUP på kjentSIDE50,8225%/70,7611%.
KjentSIDE45289/joint52787 av70684;17897uløste blir aldri FLAT.
C forbedrer senere M5 proper scores mot prior; O gjør det ikke.
D1FLATrecall er0begge. Ingen oppskrift/vinner/kvote/terskel er valgt.
Dette er intern kronologisk forskningseksponert TRAIN-OOF, ikke urørt TEST
eller dokumentert økonomisk edge.

Gjeldende typedrefs til F2_RESULT_SUMMARY.json, F2_CAPACITY_REVIEW.json,
F2_INDEPENDENT_MECHANICAL_REVIEW.json og alle individuelle SOURCE/FINAL
ligger i policy. Eksisterende F1-data/resultater og Q002-allocatorbro bevares.

GEN4_SOURCE_SCOPE.json, GEN4_SOURCE_DESIGN.json og SOURCE_QUALIFICATION_004.json
binder nødvendige nye ruter i eksisterende campaign/runtime/cap-eiere.
Nøyaktig sju NN-kildeeiere er endret,194av201uendret; underliggende modell,
targets, loss, optimizer, recipe, projeksjon og F64-eiere er uendret.
Wrapperen er byteidentisk.479aktuelle NN-fokustester og131handovertester
består;585gamle uendrede PASS gjenbrukes innen opprinnelig scope.
Dette er ingen ny1064test-fullsuite. Første runde hadde én gammel F2-fixture
som kolliderte med faktisk fullført INITIAL002; kun fixturen ble isolert,
hele95case-campaignfila rerun med PASS. Mislykket testkvittering er bevart.
GEN4_INDEPENDENT_SOURCE_REVIEW_001.json bestod; syntaks/shell/diffkontroll består.

Readeren utenfor201eiere bruker eksplisitte historiske F1/F2-design og
aktiv GEN4-design med SHA, closedgate/acceptance/bookends og run_authority=false.
META001, F3/F4 og readout gjenkjennes; ingen fallback eller runautoritet.

OOF_TRAINING_MANIFEST.json er atomisk forseglet fra fire genuine C/O-output:
141565OOF-rader2022–23,0NN/0fit ved manifestbygging. Eksisterende puremodel
eier nøyaktig35metaparametre og fast0,5ACT-pool. Neste eksakte steg:

1. META_FIT001 trenger faktisk metadatafelle, canonical CPU-preflight,
   fysisk SOURCE og engangscalibration-admisjon. Identitet måles, fit én gang,
   strict JSON-readback/seal og fysisk FINAL.0NN/norm/prior og alle6NNflaggfalse.
2. Ingen F3/F4-execution før samme lukkede META-resultat/aksept/fysiske FINAL
   og faktiske metaseal er bundet i produsentplanen før preflight/CLAIM.
3. Egne INITIALer:F3 212144rader/829forwards, F4 283352/1107. Egne80-/56-haler
   og COLDfull10 før begge C/O to pass. Ingen gamle/tekniske vekter som initializer.
4. Etter begge grener: én fast F64-readout rawC/rawO/calibratedO/pooled, ingen fit.
   Root kontrollerer låst full-FIT-kapasitet før neste fold; ingen automatisk
   videreføring fra gamle planer eller nytt oppskriftsutvalg.
5. Ingen METAfit/oppskriftsutvalg på2024/2025. F4s forhåndsvalgte NN-FIT inkluderer
   2024, slik foldtabellen krever; dette endrer ikke metakoeffisientene.

F3 har2210oppdateringer/pass/hale80, F4 2952/hale56. Nye eksakte veggbudsjetter
er bundet i GEN4-design fra kvalifisert F1-budsjett skalert med ekte FIT-radforhold
og avrundet opp60s. CPUmeta/readout bruker eksisterende20Gproducertransport,
1800/1740s og alle hardwarevakter. Ingen ny råfeature-/stats-/priorbuild.

Private NN-planer inneholder fitstatistikk/initialbiaser. Behold på eksakte
stier og aldri push dem. Commit bare eksplisitte kode-/dokument-/policystier.
Integrator kan innrømme kvalifiserte lokale engangsplaner innen stående
brukerautorisasjon; denne teksten er ingen launchkommando.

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
