# CURRENT_HANDOVER — GX1

## Autoritet og nastatus

Bare `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`, er arbeidssted.
`GX1_RULES.md` er lest helt; SHA
`78243d84403f94f4d00aac3cb674387a08ca529444cb8439086768d21b77dc89`.
`NEXT_RUN_POLICY.json` er eneste arbeidsstatus. Faktiske prosesser og originale
CLAIM/RESULT/TERMINAL overstyrer beskrivende status. Eldre avsnitt nedenfor er
bevarte forberedelsesbevis, ikke autoritet til gamle engangsplaner.

**SAME CAMPAIGN002 — REGISTERED LAST256 — 200W RESUME QUALIFIED.**
Bruker30.11: «Kjør200W da». NVIDIA-powerlimit er eksplisitt satt til200W igjen;
requested/enforced var200W både før og etter. Signert keeper er fortsatt200W.
Kvittering: `/home/andre2/GX1_RUNS/GX1_NATIVE_TA_POWER_RECOVERY_20261130_001/HARDWARE_200W_APPLY.json`.
Ingen klokkeendring. Effektspissens årsak er ikke fastslått og erklæres ikke løst.

Kampanje002s fabrikk-kjøring EPOCH003 stoppet29.11 kl22:18:19UTC ved power_draw;
registrert topp254,11W over250W-vakten. GPU62C/minne70C/CPU46C og øvrige målte
ressurser var innenfor grensene. Vedlikeholdsflagg varfalse. Rapportert200W-grense
på andre målinger beviser ikke den eksakte grensen ved den ikke-bevarte toppmålingen.
Raw FAILED_CONSUMED/SIGTERM15,418 observerte steg og alle seks PASS-bookends er
bevart; ingen resultatfil er omskrevet til PASS.0 hele epoker er fullført.

Etterbehandlingen avviste tidligere enhver hardwarestopp og FINAL-pakkeren avviste
sin egen recoverable-failed-status. Minste rettelse lar en autentisert power_draw-
SIGTERM med friske øvrige målte grenser, rene bookends, full10IO og varig LAST
lukkes som FAILED_STOPPED_RECOVERABLE_CHECKPOINT. Feil PID, endret PT/kilde,
annet stopp, eldre checkpoint og terminal kampanje avvises. Resume-teller er global.
Framtidig preflight og alle faktiske maskinvarevakter er uendret.

Siste varige checkpoint er UPDATE000256 fra EPOCH003. Det og egenINITIAL, originale
FAILED-bevis og guardlogger er FINAL-verifisert på separat Mac med F_FULLFSYNC og
uavhengig medlemsreadback. Arkivmappen er
`/Users/andrekildalbakke/GX1_BACKUP/NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_EPOCH_20261129_003_FINAL`.
FINAL inneholder autentiske497/Q2-kildebytes under opprinnelige manifeststier;
ye kildebytes utgis aldri for å være de gamle. Policyens LAST-register peker256,
ikke418. De162 ikke-varig lagrede oppdateringene må beregnes igjen.

157 fokuserte tester bestod:29 nye resource-recovery og128 tidligere aktuelle.
Fire tidligere eksplisitt erstattede testtilfeller er fortsatt dokumentert;
ingen nye skip eller gamle testendringer.157 av gamle159 kildeeiere er uendret;
kun kampanjeautoritet og operator er operasjonelt rettet, pluss en ny testfil.
Alle160 aktuelle kildehasher bindes i E2/SOURCE_QUALIFICATION_003.json,
SHA `e1a0721c3e01e7d28f792ea8d8a5e4d83d35fc7d52bd06329b951ce4d90bcf24`.
E2/QUALIFICATION_ACCEPTANCE_003.json har status
PASS_SOURCE_COMPATIBLE_OPERATIONAL_RECOVERY og SHA
`8cbd25bd7369af716727d1f434e3da689dfe2edd5405f48e2912ae53a5e14c00`.
E2 er `/home/andre2/GX1_RUNS/GX1_NATIVE_TA_30EPOCH_PREPARATION_20261129_002`.
P er `/home/andre2/GX1_RUNS/GX1_NATIVE_TA_POWER_RECOVERY_20261130_001`;
P/SOURCE_AND_TEST_QUALIFICATION_001.json samler tester/kildebro/fokuserte avgrensninger.

Faktisk metadata-bygger for RESUME fra LAST256 bestod med0 CUDA/Module/NPZ/PT/
modell-/optimizerkonstruksjon. P/RESUME_METADATA_IDENTITY_001.json binder dette.
Den er en precommit-kontroll, aldri en launchplan; kontrolleren bygger fersk runtime
og eksakt plan ved nesteprepare. Modellen, engine, targets, inputcache, norm/prior,
trajectory og full10-restoremotor er uendret. Ingen ny GPU-replay eller INITIAL
påstås. Eksisterende kvalifiserte numeriske/crossboot-bevis gjenbrukes med eksakt
kildeidentitet. Q2/QA2/CONTRACT og alle opprinnelige bevis er immutable.

Samme kampanje `NATIVE_V3_M5_TECHNICAL_ONLY_30EPOCH_20261129_002` fortsetter,
uten fabrikkreset: startcursor256, epoke1 slutter3694,3438 treningssteg gjenstår.
Alle354550 lagrede TRAIN-rader2021–2025 per hel epoke, B96/siste22. Hele34934
utviklings-VAL Jan–Jun2026/B256/137forwards ved hver epokeslutt. BEST/bad-epochs
og RNG/AdamW/scheduler videreføres fra sammecheckpoint. Maks30, patience3,
min_delta0.0001 på M5-sertifisert-side middel-BCE. Baseline er BESTepoke0.
Gamle kampanje001 er forlatt; dens vekter brukes aldri i002. TEST fra juli er
forseglet. Ingen M1/GC/ekstern makro/handel. Ingen ny funksjon eller baseline.

200W er driver-/keeper-target.250W er uendret nødstopp for målt GPU-effekt.
GPUcore75C/mem80C/VRAM12GiB, CPU80C/125W og hostminne/commit8GiB beholdes;
20G/512M,8tråder/CPU0–18/tasks128 og12000/11970s per epoke/rest beholdes.
Hel gjeldende epoketid og totimersmål er fortsatt ikke bevist. Ingen automatisk
PC-restart, overvåkingsomgåelse eller service-/sertifikat-/brannmurendring.

Kontroller `scripts/gx1_native_ta_campaign_controller.py` gjenbrukes uendret og
arbeider serialt fra registrertLAST: eksakt preflight/SOURCE/snapshot før NN,
lukking og separatFINAL etterpå. Scoped caffeinate holder Mac våken mens den kjører.
Alle seks flagg er lukket ved denne overleveringen; livegaten og CLAIM/PID/TERMINAL
avgjør kjørestatus. Ingen kilde/policy/HEAD-endring under NN. Stabil kjøring ses
omtrent hver15.–30.minutt, ingen minuttvis modellpolling eller ekstra modellrunder.

Start med branch/log og `bash scripts/gx1_handover.sh --check` til `/tmp`, les dette
og aktive policyfelt. Root eier policy/launch/integrasjon. Eksakte terminalbevis
overstyrer prosa. Teknisk recovery/fit beviser ikke generalisering eller økonomi.

## Aktiv teknisk profil

GC og makro er ulike featuregrupper. GC var allerede utsatt. Nå utsettes også57
eksterne makro-/kryssmarkedsfelt. Gamle data, kode og originalresultater beholdes;
gammel makro-known-by-use er fortsatt UNKNOWN og er ikke ommerket til PASS.

Profil `entry_only_native_xau_technical_mtf_v1`, hash `a0fdaf47…`, beholder alle
åtte genuine XAUUSD-indikatorfamilier og M5/M15/H1/H4/D1. **M5 bruker de øvrige
TF som kontekst.** Fire egne tekniske D1-felt beholdes: logavkastning1/5/20d og
20d realisert volatilitet. Disse er avledet på nytt fra bundet native M5 gjennom
den eksisterende lukkede D1-klokken; ingen ekstern makroprovider brukes.

Faktisk materialisert omfang:261 signal-/75 kontinuerlige kontekst-/1 kategorisk
felt, samt fem TF-sekvenser à256 felt. Alle354550 TRAIN-rader/issue-/kildeakser er
bevart; ingen helrad-dropping eller NaN-fylling skjuler utsatte felt. Fersk
normalisering bruker samme fulle TRAIN-fitpopulasjon2021–2025. Target, prior,
sannhetsmasker og fullklokke er gjenbrukt uendret. Modellkontrakt `335a1117…`.

## Prosjektgjennomgang og treningsoptimalisering

Hele repoet er inventert:2455filer etter ny regresjonstest.1545opprinnelige
Python-filer AST-/kompilert,821JSON strict-parset for duplikatnøkler/nonfinite,
9shellskript og9PowerShell-filer syntakskontrollert. Endrede/nye kilder har
fersk syntakskontroll; øvrige kildehasher gjenbruker uendrede resultater.
Alle interne Markdown-lenker finnes. Alle711kilde-/script-/hookstier er
fordelt og eksplisitt dekket i agentinventarene;54filer har navngitt manuell
funksjons-/grensegjennomgang. Dette er ikke manuell revisjon av enhver
historisk funksjon eller atferdstesting av hele den beholdte testsuiten.

To konkrete feil utenfor MAINs137fryste kilder er rettet:

- `backfill_xauusd_m5_from_oanda.py`: begge feilstier bevarer nå staging uten
  observer; direkte sletting uten retention-eier er fjernet.143tester bestod.
- `qualify_market_state_ta_integrated_preflight_v1.py`: forbrukt historisk CLI
  manglet eksakt engangsport og er nå eksplisitt sperret før modell-/kildeimport,
  ROOT/CLAIM/payload. Tre regresjonstester bestod;18søsterruter har egne porter.

De to rutene er parkert og er ikke dagens MAIN-avhengigheter. Ingen prosjekt-
eller DATA/RUNS-filer er slettet. README/SYSTEM_MAP/DATA_CONTRACT/LEARNING_GATE,
FEATURE_AUDIT og den daterte effektivitetsrapporten skiller nå aktiv teknisk
profil/tilstandsprognose fra historisk Entry/makro/B64/TRAIN+VAL-evidens.
Alle75normaliseringsaliaser og femTFs256felt er avstemt mot faktiske bundne
metadata;354550kontekst-/354645lokale fit-rader stemmer. Ingen ny aktiv
mål-/maske-/normaliserings-/gradient-/optimizer-/RNG-feil er påvist.

21Ruffvarsler er kildevurdert:11utsatte typeannotasjoner,2soft-keyword-parser-
feil i Ruff og8kontrollflyt-/closure-falske positiver; ingen bevist udefinert
runtimevariabel.11direkte avhengighetspinner matcher installert miljø; pipcheck
bestod.188uendrede collectortester fra klargjøringen er gjenbrukt, ikke kjørt
på nytt.146berørte tester i denne revisjonen bestod.

Eksisterende kvalifisert optimalisering beholdes: ferdig cache/target/norm/prior/
egen INITIAL, engangsarkivlasting, basisarray-gather, B96/siste22 og B256/grouped
FINAL-EVAL. Ingen nye modeller/fits, presisjonskutt, feature-/TF-fjerning eller
vaktendring. Ingen ny speedup eller isolert flaskehals er målt. INITIAL002s
1038,93s er bare1385eval-forwards, ikke fulltreningstid;12000/11970s er hardstopp,
ikke ETA. Et ubrukt pooled-projeksjonsresultat er kun en umålt profilkandidat.

Samlet rapport og inventar:
`/home/andre2/GX1_RUNS/GX1_WHOLE_PROJECT_AUDIT_20261129_001/REPORT.json`,
SHA `fba246af…`; FINAL_FILE_INVENTORY og FINAL_CANONICAL_PREFLIGHT samme sted.
Rapport/kilder/bevis er fysisk sikret på separat Mac i
`/Users/andrekildalbakke/GX1_BACKUP/GX1_WHOLE_PROJECT_AUDIT_20261129_001`:44medlemmer,
F_FULLFSYNC og full uavhengig readback. PHYSICAL_BACKUP_RECEIPT samme E binder
arkiv-SHA `e4b97aee…`. Ingen rådata eller vekter kopiert.
Fersk ekte kanonisk preflight i revisjonen bestod outer-exit0/signert hardware,
0modeller/optimizere/payloaddekoding/CUDA/CLAIM. MAIN-plan27984741, HEADfe5b507f
og alle137kildehasher er uendret; alle seks flagg false, rem0, ingen MAIN-root.

## Faktisk fullført og kvalifisert

- Cache `NATIVE_M5_TECHNICAL_ONLY_CACHE_20261129_001`: COMPLETE/exit0,122.8s;
  ny cache, normalisering, binding og scope-bevis. Null modell/optimizer/forwards.
- Egen `NATIVE_V3_M5_TECHNICAL_ONLY_INITIAL_20261129_002`: COMPLETE/exit0,1038.9s;
  alle354550 rader i1385 B256-batcher, siste246. Null optimizer/backward/autograd,
  gammel checkpoint-init eller kohort. Alle26 tellere og seks bookends bestod.
  Fersk state `a0cd9a4a…`, RNG `bc64ee9f…`; originalprosess er avsluttet.
- Uavhengig CPU-review: faktisk F32-logitarkiv og14 targetfelt, bit-for-bit lik
  frosset prior; ingen modell/PT/featurecache/CUDA. Ny sammenligningsspec er
  publisert etter egen INITIAL, med uendrede V3-regler/target/prior/populasjoner.
  Streng forbedrings-/rankingdom ved utrent INITIAL er forventet FAIL fordi
  logits er identiske med prior; dette er ikke en læringsmåling.
- `NATIVE_V3_M5_TECHNICAL_ONLY_REFERENCE_20261129_001`: COMPLETE/exit0,49.6s,
  to tekniske oppdateringer på fullklokkens batch0/B96 og batch3693/B22.
- `NATIVE_V3_M5_TECHNICAL_ONLY_COLD_20261129_001`: COMPLETE/exit0,46.6s;
  fersk prosess/fabrikk/optimizer, kun egen REF-C1 lastet, ett B22-steg gjentatt.
  Alle ti C2-tilstandsbevis er bit-identiske med REF, med observer OFF/ON.
  Modes/nonpersistent buffers/grad-none, faktisk tail-støtte, F32-gradientkontroll
  og AdamW1→2 bestod. Begge25-tellersett og seks bookends bestod. Alle3694 reelle
  batchhasher/full354550-kontekst ble validert i begge kjøringer.
- Fysiske SOURCE/FINAL-backuper er verifisert på separat Mac med F_FULLFSYNC og
  uavhengig medlemsreadback: INITIAL182/202, REF198/214, COLD207/220 medlemmer.
  Originale checkpoints/kvitteringer beholdes. **Tekniske treningsvekter brukes
  aldri som MAIN-initialisator.** Alle tre prosesser og engangsgater er lukket.
- 137 fryste kilder fra commit `7e3e43b4e` er uendret gjennom alle NN-kjøringer.
  412 fokuserte kildetester er kvalifisert; uendrede tilfeller gjenbrukt,135 berørte
  metadata-/oppskriftstilfeller bestod siste batch. Seks kildeforbudstellere var0.
  MAINs faktiske `final_metadata()` har bestått med seks forbudsteller0, uten
  ny modell, runtime-query, payloaddekoding eller MAIN-plan.

## Konkrete feil som ble rettet

Ny profils aliaser kom først i kontekstrekkefølge, mens normaliseringskontrakten
krever signalrekkefølge. Compiler-sortering og invers kontekstprojeksjon ble
rettet og kontrollert med faktisk normaliseringsfit, deretter full materialisering.

INITIAL001 stoppet etter32s før modelltilstanden var opprettet:
`NATIVE_M5_NORMALIZATION_ARCHITECTURE_SCOPE`. Tre profilgrener i eksisterende
arkitektureier manglet ny261/75-profil. Minste rettelse omfatter forventet bredde,
observert bredde og native-normaliseringsscope. Failed001 er lukket/rem0/allauthfalse,
null optimizeroppdateringer og utilgjengelig STATE; utilgjengelige tellere er
ikke erstattet med oppdiktet0. Alle seks bookends bestod. FINAL187 medlemmer er
verifisert på separat Mac. Plan001/CLAIM/terminal ombrukes eller relanseres aldri.

Kildekontrollen fant også at mekanikk/MAIN pekte på INITIALs forward-oppskrift.
Egen `training_recipe` er nå bundet til den autentiske gamle fulltreningsoppskriften;
INITIAL beholder `no_optimization`. B96/optimizer/clip/seed og matematikk er uendret.
Mekanikk/MAIN kontrollerer korrekt oppskriftsidentitet før modellkonstruksjon.

Sluttkontrollen fant også en foreldet `current_work`-peker til den gamle20-punktsrunden.
Statusvisningen rettes til den nye tekniske forberedelsen og autentisk COLD-terminal;
hele den gamle kvalifiseringsoversikten og dens åpne vitenskapelige punkter beholdes.
55 fokuserte collectortester bestod, og ekte `gx1_handover.sh --check` viser nå
`PREPARED_CLOSED_NOT_ADMITTED` for TA-MAIN/run_authority=false samtidig som hele
20-punktsoversikten fortsatt står åpen. Kun observer/observasjonstest ble endret
etter NN-bevisene; begge ligger utenfor de137 modellkildene. Junit-beviset er
`V3_M5_TECHNICAL_ONLY_HANDOVER_COLLECTOR_TESTS_20261129_001.xml` i E.

## Klar MAIN-plan og neste kjøreagent

MAIN `NATIVE_V3_M5_TECHNICAL_ONLY_FULL_TRAIN_20261129_001` er nå faktisk publisert:
`configs/research/NATIVE_V3_M5_TECHNICAL_ONLY_FULL_TRAIN_20261129_001.json`,
SHA `27984741be79da5e4a94a40a862a82706aada844ba28ec97334daf62f61d42e6`.
Plan og fersk runtime binder HEAD `fe5b507f881fc46dd1a4ffb8202d84fb8f956447`,
Windows-boot4 og WSL-boot `5e297a5c-dffd-4219-9c59-a944fe992542`.
**Ikke kjør prepare på nytt eller commit/endre HEAD før planen er konsumert.**
Dokument-/policy- og statusobserverendringer ligger utenfor de137 fryste kildene;
alle137 er fysisk hashkontrollert og uendret. Arbeidstreet bevares for denne planen.

Omfanget er alle354550 kvalifiserte lagrede TRAIN-rader i2021–2025, cutoff
2026-01-01; det er ikke hele råarkivet fra2009 eller en komplett markedskalender.
Én passering,3694 B96-oppdateringer, siste22, uten shuffle/drop. Deretter1385
FINAL-EVAL B256-forwards, siste246. Totalt5079 forwards og17 checkpoints med
PRE_EVAL3694/FINAL3694. Ingen CONTROL/VAL/TEST, refit, ny hyperparameter eller
automatisk ekstra epoke. Start fra fersk fabrikk som matcher egen INITIAL002;
REF/COLD-vekter er aldri MAIN-initialisator.

Faktisk kanonisk preflight002 bestod med outer-exit0 og akseptert hardwareguard.
Den rapporterte0 modeller/optimizere/payload-dekodinger, CUDA_initialized=false
og CLAIM_created=false. Kvittering i E:
`V3_M5_TECHNICAL_ONLY_FULL_TRAIN_PREFLIGHT_20261129_001.json`, SHA `ca206718…`.
Første forsøk001 stoppet med exit75 før modell på utilgjengelig signert telemetri.
Originale launch-/guardlogger er bevart. Direkte signert forespørsel og neste
kanoniske preflight bestod; ingen tjeneste, kilde eller vakt ble endret. Årsaken
til den første transportfeilen er ikke fastslått.

SOURCE er fysisk verifisert på separat Mac:192 medlemmer/4 810 377 bytes,
F_FULLFSYNC og uavhengig full medlemsreadback. Mappe:
`/Users/andrekildalbakke/GX1_BACKUP/V3_M5_TECHNICAL_ONLY_MAIN_OPS_20261129_001_SOURCE`.
Kvittering i E `V3_M5_TECHNICAL_ONLY_FULL_TRAIN_SOURCE_BACKUP_20261129_001.json`,
SHA `8b87460e…`; arkiv-SHA `14497505…`. Kilder, plan, nødvendig metadata,
faktiske preflightlogger og statusobserver/testbevis er inkludert. Ingen rådata
eller treningsvekter ble kopiert. SOURCE inneholder dokument-/policysnapshot
fra før selve backupkvitteringen ble registrert; alle gatekrevde bindinger bestod.

Statusobserveren forstod først bare tilstanden før MAIN-plan. Minste rettelse
lar den kontrollere faktisk lukket plan/preflight/SOURCE uten launchautoritet;
alle gamle vitenskapelige statusverdier er bevart. Hele collector-testfilen
bestod188/188 under capped audit4G/512M; AST og diff --check bestod.
JUnit `/tmp/gx1_technical_published_collector_20261129_003.xml` ligger også i SOURCE.
En foreldet aktiv-statusassertion fra20.11 ble rettet til nåværende TA-scope;
historiske rebuild-/repairkontroller er bevart.

Den generelle source_identity-visningen viser BLOCK_DIRTY_WORKTREE fordi den
nye planen, policy, dokumentrettelser, statusobserver og de to parkerte
feilstirettelsene er ukommittert.
Dette omgås eller omskrives ikke. MAINs eksakte HEAD-/137-kilde-/input-/
preflight-/SOURCE-gater er separat kontrollert og bestått; de krever samme HEAD,
ikke et generelt rent arbeidstre. Commit/push utsettes til planen er konsumert,
slik at fryst source_commit ikke blir ugyldig. Før admisjon må faktisk idle
runtime/boot/hardware kontrolleres på nytt; ingen admisjon eller trening her.

WSL-operatørhjelper `/tmp/gx1_technical_only_main_ops_controller_20261129_001.py`
har prepare/preflightreceipt/admit/close. prepare og preflightreceipt er allerede
utført; disse gjentas ikke. Før launch: kontroller branch/log, handover og policy;
kontroller fersk idle runtime/boot/hardware via eksakt kanonisk kommando med
`--preflight` og en ny loggsti. Ikke overskriv tidligere logger/kvitteringer.
Ved endret HEAD/boot/kilde eller reelt avvik: stopp og bevar planen; ikke omskriv
immutabel plan eller omgå gaten.

```bash
PYTHONPATH=. bash scripts/gx1_capped_run.sh --class trainer --mem 20G --swap 512M -- /home/andre2/src/GX1_CURRENT/.venv/bin/python -m gx1.audit.native_future_state_m5_side_mean_full_run_v1 --v3-m5-technical-only-full-train-plan-sha256 27984741be79da5e4a94a40a862a82706aada844ba28ec97334daf62f61d42e6 --preflight
```

Etter fersk godkjent livekontroll og verifisert SOURCE: kjør controllerens `admit`
i capped audit4G/512M. Den lager eksakt admisjonssnapshot før policy åpner bare
fire MAIN-flagg; VAL/Exit forblir false. Deretter samme kanoniske kommando/SHA
uten `--preflight`, én gang. Denne klargjøringen utfører verken admit eller launch.
12000s ytre/11970s indre tak er en stoppgrense, ikke målt fullføringstid. Stabil
langkjøring kontrolleres omtrent hvert15.–30.minutt.

Etter ekte terminal og prosessavslutning: controller `close --launch-log LOG
--outer-exit-code CODE` med faktisk observert kode, resultatvurdering og fysisk
FINAL via eksisterende pack/backup/record-hjelpere. Alle eksisterende vakter,
originalkvitteringer og checkpoints beholdes; ingen automatisk relansering.
De ni opprinnelige operatorskriptene finnes varig i
`/Users/andrekildalbakke/GX1_BACKUP/TECHNICAL_ONLY_NEXT_AGENT_OPS_20261129_001`;
MAIN-SOURCE inkluderer også aktuell packhjelper, statusobserver og fokuserte tester.

## Aktive bevis og grenser

Bevisbase E:
`/home/andre2/GX1_RUNS/GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001`.
Aktiv prep-policy `native_v3_m5_technical_only_preparation_20261129_001` binder
alle faktiske refs. MAIN-policy `native_v3_m5_technical_only_full_train_20261129_001`
binder faktisk lukket plan, preflight og SOURCE-beredskap; ingen launchadmisjon er gitt.

- Readiness: `V3_M5_TECHNICAL_ONLY_FULL_TRAIN_CLOSED_READINESS_20261129_001.json`,
  `2f650ddf…`, READY_CLOSED_FOR_NEXT_AGENT_FULL_TRAINING.
- MAIN-design `02b27c0b…`, source-design `e065b679…`, source-qualification `e4698c06…`.
- INITIAL-kildekvalifisering002 `795ade1b…`; faktisk review002 `ed7e5fd4…`;
  uavhengig CPU-resultat002 `688e9366…`; mekanikkkvalifisering `956363b1…`.
- Ny V3-spec i `configs/research/NATIVE_V3_M5_TECHNICAL_ONLY_COMPARISON_SPEC_20261129_001.json`,
  filhash `e57aeedb…`. Hele eksakte SHAer står i policy/immutabelt bevis.

Full fit, dens fullføringstid, senere generalisering, indikatorers prediktive nytte og
økonomisk Edge er fortsatt ubevist. De tre tekniske oppdateringene er mekanikk,
ikke en kandidat eller full epoke. Makro-known-by-use forblir UNKNOWN utenfor
aktiv profil. Juni2026 er gjenbrukt utviklings-VAL; TEST fra juli2026 er forseglet.
Ingen M1, Entry/Exit, live/paper/broker/ordre/spending/promotion. Ingen fast
maksimal holdetid eller tapsgrense er innført.

Aktive henvisninger er ryddet. Ingen tilkoblet kildefil er bevist unødvendig;
ingen kode eller DATA/RUNS/evidens/checkpoints er slettet. Retention-planen fra
20.11 er forbrukt/rem0; DATA/RUNS krever retention-eier og nytt eksakt inventar.
Git er gjenopprettingskilden; ingen nye historikkmapper i repoet.
