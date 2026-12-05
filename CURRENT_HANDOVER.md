# CURRENT HANDOVER — GX1, 05.12.2026

## Gjeldende status og arbeidssted

Eneste arbeidsrepo er `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
Les GX1_RULES.md helt, branch/log og kjør `bash scripts/gx1_handover.sh --check`.
NEXT_RUN_POLICY er eneste statuseier; prosesser og faktiske kvitteringer vinner.
Mac og andre worktrees er lagring. Bevar de 33 untracked
`configs/research/NATIVE_TA_OOF_*`; disse gir forventet BLOCK_DIRTY_WORKTREE.
Eldre metode-/resultathistorikk finnes i Git og åpnes bare ved konkret behov.

Det aktive edge-målet videreføres nå med et nytt M5-delmål: forklar svak
terminalretning og tapet mot alltid-SHORT, og kvalifiser én konkret løsning.
INGEN NY TRENING. TEST forblir forseglet. Tre agenter har avgrenset lesetilgang
til kilde/JSON; root eier policy, eventuell éngangs saved-output CPU-diagnose og
samlet konklusjon. Den første null-fit-diagnosen er COMPLETE, 5.518s, 7NPZ/40felt/21åpninger,
alle17 modell-/fit-/TEST-tellere0. Resultatet viser et konkret gjenstående
sammenligningsgap: Pareto lar4310SCOREissues væreuløste; ny side og endret cohort
må isoleres på identiske rader. Én ny minimal4NPZ/18felt bridge er derfor separat
forhåndsbundet, ingen gammel plan relanseres. Scope/design under bridge_scope_authorization/
bridge_design; kvalifisert minste bridge-utvidelse og faktisk metadata med payload/modell sperret.
Original diagnoseprefiks og alle248 NN-kildeeiere er bytebevart; ingen ny arrayjobb innrømmet ennå. Seks globale porter false.
Ny statuseier: current_work.direction_low_adverse_work.next_M5_direction_diagnosis.
Låst null-fit-design: M5_DIRECTION_PRICE_PATH_DIAG_DESIGN_20261205_001.json.
Panelene skiller T=terminal, Q=MFE-sideforskjell, A=øvre-MAE-fordel og
S=framtidig close-midtpunkt; unequal-RMS common/contrast/cross lukker originaltapet.
Én streng Pareto-lesning er forhåndsbundet diagnostikk, aldri valgt vinner.
Ukjent/uløst er ikke markeds-FLAT. Ingen nye model/target/statistikkfits.
Scope: M5_DIRECTION_PRICE_PATH_DIAG_SCOPE_20261205_001.json. Det gamle M5-forsøket
er fullført og vitenskapelig avvist; alle fem engangsplaner er forbrukt og lukkede.
Målet nedenfor og tidligere resultater beholdes; teknisk PASS er ikke edge.

## Implementasjon og kvalifisering

Sju originale F64 M5-mål: signert terminal, MFE UP/DOWN og nedre/øvre
pre-MFE-MAE UP/DOWN. Egen TRAIN-mean/RMS, maskert proper MSE og separat faktisk
F32 INITIAL. MAE-dekoding er ikke-negativ og ordnet, uten etterfølgende klipping.
Ingen ny lav-MAE-terskel, utilityvekt, state-relabel, tapsgrense eller holdetidsregel.

Full native historikk: lokal96, M5=16, M15=64, H1=96, H4=96, D1=252. Alle åtte
genuine familier og fire egne tekniske D1-kontekstfelt er beholdt. Ni rå provider-
inputs normaliseres én gang i eksisterende backbone. Ingen firepunktsvisning,
M1, GC eller de 57 eksterne makrofeltene i denne kandidaten. Det varige M5/MTF/
26-måneders-MBP-målet beholdes; dette forsøket avgjør ikke verdien av utelatte
GC/makro-data eller selvstendig merverdi av hver TF/indikator.

269 unike avgrensede kildecases er kvalifisert, inkludert gjenbrukte uendrede
kontroller og de to berørte masketellercasene etter 3→6 radbesøk. Modell47,
runtime30, mål31, DATA23, metrics24, execution75 og wrapper39. Påkrevde
pre-commit-vakter bestod. Ingen gjentatt fullsuite eller parameterleting.

| Rolle | Faktisk arbeid | Status |
|---|---|---|
| DATA001 | Hele 70579 TRAIN / 70881 SCORE, eget TRAIN-statistikkfit1, NN0 | PASS |
| INITIAL001 | 736 forwards / 70579 TRAIN, 0 updates, 280.499s | Egen F32-baseline bitidentisk |
| WARM001 | 2 updates, 3 native forwards, 211 radbesøk, 37.996s | Kontakt/masker PASS |
| COLD001 | 1 update, 19 rader, 31.577s | Fersk prosess, full10/outside bitidentisk |
| SCI001 | 2 faste pass, 1472 updates, 2301 forwards, 2769.471s | Teknisk COMPLETE, prisbane FAIL |

DATA bevarte original F64 og UNKNOWN: kjent70311/70614, ukjent268/267 per mål.
Alle736 B96-batcher har alle7 mål støttet (min18); ingen labelbasert radfiltrering.
State-evaluering matcher kun identiske M5-vinduer; den endrer ikke treningsaksen.
WARM viste ikke-null gradientkontakt i alle88 lokale/familie-TF/gate-ruter;
head-proben beviste eksakt null ukjent-gradient og faktisk parametergradient mot
kjent-rad-oracle. Kontaktproben bevarte modell/optimizer/RNG/moduser.

Root rettet før NN: walltime ut av deterministiske checkpoint-steg, en ugyldig
proof-selfreferanse og for streng sammenligning av informativ jobbstatus.
Ny NN-CLI installerer navngitt M5-IO-firewall før numeriske imports og bookender
null avvisninger. Den allerede konsumerte DATA-CLI manglet denne navngitte
preimportvakten: dens faktiske fire-NPZ-allowlist og alle kildebokender bestod.
Identisk import/metadataplan ble separat gjentatt med navngitt firewall, null
avvisninger og null payload/NN. DATA-kilden og opprinnelige kvitteringer er bevart.

Aktuell numerisk kildecommit er `20e03d283e1c126e786b893795f96e5493dbcbac`;
forberedende commit `fd44d063b775ccb148f8884d8427a5d1332d1028`.
Alle248 kildeeiere var uendret gjennom NN-jobbene, inkludert alle240 DATA-eiere.
Kjørekilde, policy og inputs ble fryst og bookendet. Fysisk SOURCE/FINAL på separat
Mac er verifisert med F_FULLFSYNC og uavhengig medlemsreadback for alle roller;
SCI FINAL er545245441B og inneholder seks egne checkpoints, aldri rå inputkopier.
Ingen vekter eller rådata skal pushes til Git.

## Vitenskapelig resultat

2021 er TRAIN og2022 er tidligere eksponert utviklings-SCORE, ikke urørt TEST.
Endelig pass2 var primær på forhånd; ingen beste-pass/checkpoint/TF/måned/terskel
ble valgt. Alle tolv UTC-måneder, sju koordinater og UNKNOWN-ledgere er rapportert.

| Måling | TRAIN pass2 | Senere utviklings-SCORE |
|---|---:|---:|
| Samlet normalisert MSE, modell |0.5733124022|0.5786917258|
| Samme feil, egen F64 TRAIN-mean |0.6159576936|0.6018465117|
| Meningsfull M5-side, rå mean-rang AUC |0.5316761366|0.5153797015|

Samlet SCORE-feil er3.84729% lavere. Terminal-MSE forbedres bare0.0069201%.
Alle12 SCORE-måneder har mean7-forbedring og punkt-AUC>0.5; usikkerhet/avhengighet
og statistisk signifikans er ikke etablert. Terminalleddet står for0.0414393% av
samlet forbedring i de sju normaliserte feilleddene; seks MFE/MAE-ledd står for
99.9585607%. Dette er tapsaritmetikk, ikke kausal featurebidragsanalyse.

Valgt side på alle70881 issues er terminalmeanens forhåndslåste fortegn
(UP44255/DOWN26626/EXACT_ZERO0); alle267 ukjente prisbaner beholdes i ledgeren.
På samme70614 kjente baner: valgt MFE0.5028699535ATR mot alltid-SHORT0.5037022673;
valgt øvre preMAE0.5038300536 mot alltid-SHORT0.5031983368. LONG slås på begge,
men kriteriet krevde begge konstante referanser. Dermed6/7 nødvendige punktkrav
PASS og prisbanekravet FAIL. MAE-domeneavvik0. Ingen selektivitet, lønnsomhet,
stabil edge eller selvstendig TF-nytte er bevist. PreMAE er et konservativt mål
med ukjent intrabar ekstremrekkefølge, ikke eksakt målt handels-PnL.

H4s tidligere avviste fullprefix-forsøk forblir lukket. M5-resultatet er ingen
generell dom over prosjektet; full forklaring på tidligere overkonfidens og
ustabil generalisering er fortsatt ikke isolert. Her er et målt gap mellom
forbedrede MFE/MAE-prognoser og tilstrekkelig god retning/prisbane.

## Bevis, hindring og neste grense

Evidensrot WSL:
`/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
Separat Mac:
`/Users/andrekildalbakke/GX1_BACKUP/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.

- M5_LOW_ADVERSE_NATIVE_INTEGRATED_SOURCE_QUALIFICATION_20261205_001.json
- M5_LOW_ADVERSE_ACTUAL_QUALIFICATION_20261205_001.json
- M5_LOW_ADVERSE_SCI_20261205_001/RESULT.json
- M5_LOW_ADVERSE_ONE_CANDIDATE_FINAL_REVIEW_20261205_001.json
- M5_LOW_ADVERSE_SCI_NUMERIC_REVIEW_20261205_001.json
- M5_LOW_ADVERSE_SCI_JSON_PROTOCOL_REVIEW_20261205_001.json

Alle eksakte SHA-bindinger, arkivkvitteringer og sluttkontroller ligger i policyens
final_review. Ikke relanser noen av de fem engangsplanene. Kandidatbudsjettet er
forbrukt. Ingen automatisk ny fit, feature/TF-utvalg eller terskeltilpasning følger
av resultatet. Neste forskningsdesign må knyttes til det målte retnings-/prisbanegapet
og kvalifiseres separat innen ny relevant autorisasjon; TEST forblir forseglet.

En transporttimeout før første NN-preflight oppstod før CLAIM/modell. Fersk signert
2s-probe og ny preflight bestod, deretter alle faktiske jobber uten vaktendring.
Ingen nettverksendring eller ny omstart ble gjort; varig timeoutårsak er uavklart.
Omstartsplanen er fortsatt07/19 Europe/Oslo, bare ved bevist tom maskin, skip ved
aktivitet/ukjent. Siste bekreftede boot8 er05.12 kl15:49:01.500UTC; vedlikeholdssjekk002
ble utsatt uten dispatch. Ikke gjenkjør dens konsumerte operatør. DATA/RUNS ryddes
bare med retention-eieren etter GX1_RULES regel9.
