# CURRENT HANDOVER — GX1, 05.12.2026

## Start her

Eneste arbeidsrepo er `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
Start med branch/log, les GX1_RULES.md helt og kjør `bash scripts/gx1_handover.sh --check`.
Les aktuelle policyfelt. Prosesser og terminalkvitteringer overstyrer prosa;
NEXT_RUN_POLICY eier status. Mac og andre worktrees er lagring.

Status: H4_CONTRIBUTION_SOURCE_QUALIFIED. Målet om tidsstabilitet og overkonfidens
fra lagrede H4-prognoser er FULLFØRT. Prosjektets edge-/handelsmål er UOPPNÅDD.
Ingen nye fits, endrede prognoser, kalibratorer eller CONTROL-utvalg. Alle seks
globale porter er false; ingen aktiv eller forberedt plan eller jobb.
Bevar 33 utracked `configs/research/NATIVE_TA_OOF_*`; disse forklarer
BLOCK_DIRTY_WORKTREE. OPEN_QUALIFICATION_REQUIREMENTS er forventet, ingen universell fit-PASS.

## Bidragsanalyse: kilde kvalifisert, engangsplan gjenstår

Brukerbestilling05.12: implementer, kvalifiser og kjør frossen bidragsanalyse;
ingen ny trening og TEST forseglet. Et avgrenset mål er aktivt i arbeidsøkten.
Policy `current_work.direction_low_adverse_work.next_H4_frozen_contribution`
eier aktuell status. Tidligere målte H4-resultater nedenfor er bevart.

Ny opt-in-profil `h4_frozen_contribution` i eksisterende studieeier bruker
samme `_h4_linear_context`/`_h4_linear_matrix`, én delt provider og hele
FIT-/CONTROL-matrisen hver for seg. Kanonisk prediktor, solver, normalisering,
inputkontrakt og alle tidligere numeriske funksjoner er uendret. En eksakt
kildeprojeksjon bevarer historiske source bridges før tidligere reversering.
Ren bidragsrapport er lagt til eksisterende sannsynlighetseier; alle22gamle
funksjoner og hele gamle kildeprefikset er byteidentiske.

Kildekvalifikasjon: `H4_CONTRIBUTION_SOURCE_QUALIFICATION_20261205_001.json`, SHA
`075ecf4c9c936f430012d329587e0be1cce31e5eac52f588914cc5c0e8e9d68d`.
60 fokuserte tilfeller bestod:15ren beregning/paritet og45worker-/gate-/
bridge-/F64-batchtilfeller. De14beståtte lineage-testene er gjenbrukt uten
uendret omkjøring. En feil i testfixturet ble rettet; bare sju berørte
feiltilfeller ble gjentatt. Ingen reell fit eller payload var involvert.
Syntaks/stalepath/diffcheck bestod; faktisk metadataforløp og foreldres
SOURCE/FINAL-bindinger bestod med alle array-/modell-/optimizerlesinger sperret.
234kildefiler er bundet. Ingen faktisk saved-logit-paritet er ennå målt.

Designet `H4_FROZEN_CONTRIBUTION_DESIGN_20261205_001.json` står ved lag.
Det krever hele6264kolonner fra `flat_column_lineage()`,49kanoniske
familie/overflategrupper, allefemTF, to ulikeM5historier,75kontekstaliaser,
kategorier/static ogfireegneXAU-D1felt. Intercept rapporteres separat.
Før attribusjon skal begge lagrede F32-logitkolonner, issue/source-akse og
validmasker bli bitidentiske via uendret fullmatrise-F64→F32-prediktor.
Bidrags-/kovariansidentiteter har operasjonstelleravledede F64-feilgrenser;
gruppesummer erstatter aldri primitive logits. Alle rader/måneder, sanne
masker og frossen prior beholdes. Ingen kalibrator, featurekassering,
C-/modell-/terskelvalg påCONTROL eller ny fasit tillates.

Neste: publiser én eksakt plan, kjør faktisk CLI-preflight gjennom eksisterende
producer12G/512M/900s, verifiser separat fysiskSOURCE og innrøm engangsporten.
Ingen endring av cappedrunner eller vakter er nødvendig. Jobben må faktisk
telle sju unikeNPZ, åtteåpninger og78arraydekodinger;28logiskeparent-truthfelt
ogtoekstra source_rows-dekodinger er forskjellige tellere. FullF64matrise
1750211712 FIT /1786643136 CONTROL bytes, featurearrays1233362731bytes.
Peak-RSS/kjøretid er ennå ikke målt for denne workeren; dette er ingen ETA.
Koden sperrer fit/NN/optimizer/CUDA/checkpointlast under den nye datakjøringen.

Ingen ny plan/claim er opprettet nå; alle seks globale porter erfalse,
TEST er forseglet. Ikke relanser fullførte SCI002/stabilitetsplaner.
Etter faktisk kjøring: kontroller logitparitet, alle teller-/kilde-/input-/
policybookends, fysiskFINAL og undersøk skift i inputbidrag/labelkobling.
Årsak, featureutility, stabil edge og økonomi er fortsatt ubevist.

## Målt diagnose

DIRECTION_H4_STABILITY_20261205_001 er CLOSED_CONSUMED_COMPLETE, exit0, 2,001371s.
Samlet bevis: H4_STABILITY_SCIENTIFIC_REVIEW_001.json,
SHA f1a1524ad9acc2f0133e5877e2f1c21a0c65cd316775c1d7b64b9d2bca70f20b.
RESULT SHA 4ecea19b87a91de30f80f9f2a2a213e977bf157daad39673de4c4fa86564043a;
rapportsegl 01db3fd21261e37724de77476a2b87f90f3691aa215260c7b254940ad050b9bf.

Tallene gjelder retrospektivt kjent UP/DOWN-fasit og fast binær diagnoseregel.
De gjelder ikke forecastvalgte handler, handelstreffrate eller økonomi.

| Måling | Lineær FIT | Lineær CONTROL | Native FIT | Native CONTROL |
|---|---:|---:|---:|---:|
| Side-AUC |1,000000|0,486125|0,859114|0,499744|
| Riktig binær retning |99,9934%|47,9144%|77,9731%|49,7773%|
| Gj.snittlig betinget konfidens |97,9488%|97,7151%|73,6504%|73,0219%|
| ECE, ti faste bins |0,020446|0,498007|0,059836|0,232458|
| Side-NLL |0,021941|9,260804|0,485585|0,895396|
| Side-Brier, én kvadratfeil |0,002471|0,503446|0,157893|0,319375|

Tidligere H4 conditional Brier er TO kvadratfeil, nøyaktig 2× denne binary Brier.
Lineærmodellen beholder konfidensen, mens kovariansfordelen fra FIT forsvinner:
Var(P) 0,231574→0,233365 og 2Cov(P,Y) 0,478720→−0,020082. Native 2Cov går
0,161486→−0,000209 mens konfidensen nesten består. Dette lokaliserer feilen
aritmetisk, uten å bevise memorering, regimeskifte, feil regularisering eller featurefeil.

UP-andelen i kjent UP/DOWN-fasit flytter seg 48,0443→49,4261%; lineær meanP(UP)
i CONTROL er 48,8583%. Nesten riktig samlet andel skjuler feilaktig individuell
sikkerhet. Eksakt momentidentitet, med populasjonsmomenter og frossen prior q:
BS=π(1−π)+(meanP−π)²+Var(P)−2Cov(P,Y); priorBS=π(1−π)+(q−π)².
Lineær ekstra side-Brier 0,253288 består av varians 0,233365, −2Cov 0,020082 og
netto meanbias−priorshift −0,000159. Priorklasseskiftleddet alene er 0,000191.
99,86% av side-NLL kommer fra 8304 feilretninger, med gj.snittlig konfidens 97,72%.
Alle seks CONTROL-måneder har lineær ECE 0,4627–0,5442 og native 0,1986–0,2868.

Lineærevent, UP/DOWN-preferanse versus UNRES, svikter også: CONTROL AUC 0,495745,
konfidens 91,7394%, accuracy 50,2499%, NLL 2,677771 mot prior 0,692379. Nativeevent
ligger nær prior; sidedelen dominerer natives joint-tapsgap. UNRES betyr relativ
MFE/MAE-konflikt/likhet, ikke automatisk støy, rolig marked eller FLAT.

## Tids- og avhengighetskontroller

Alle 12 UTC-måneder, alle uker og alle 48 faste H4-faser beholdes uten utvalg.
Alle 48 CONTROL-faser har joint-NLL verre enn prior: lineærdelta 5,7135–7,8066;
nativedelta 0,06344–0,15448. Etter sletting av hver av 27 CONTROL-uker er gapet
fortsatt positivt: lineær 6,3165–6,5669, native 0,10115–0,11055. Dette er
evalueringssletting fra radsum/count, ingen CV, refit eller konfidensintervall.

Fase=(issue_ns//TICK_NS)%48 fra 240min/5min, fast Unix/UTC-anker. Innen hver fase
er utfallsvinduenes interiører ikkeoverlappende. Modellene ble fortsatt trent på
original FIT; dette tester ikke trening på tynnede data. Fasene overlapper
hverandre, og inputhistorier/marked kan deles. Fase-AUC gjennomsnittes aldri til pooled.

FIT/CONTROL har 8936/9270 labelrun-fragmenter. UNKNOWN, klokkehull og klasseendring
bryter runs. CONTROL UP/DOWN har i snitt 3,21/3,31 issues per fragment; observert
første–siste-span er 11,04/11,55min. Dette er ikke markedshendelser eller regimevarighet.
Eksakte lagpar bruker native 5/15/60/240/1440min, ikke radforskyvning. På samme kjente
UP/DOWN-endepunktpar i CONTROL er 4h label-Pearson 0,06194, mot lineær/native
logit-Pearson 0,72930/0,41568. Lagpopulasjonene varierer; interne gap/UNKNOWN og
støtte er rapportert separat. Tall fra alle lagpar er ikke nevner for sidekorrelasjonene.

Cachedtargets har ingen ekte event-ID. preference_available_ns=issue+240min er
labelmodning, aldri markedsledetid. Uavhengig hendelsesantall, onset, intrabartid
og kausal forhåndsfangst er fortsatt ubevist. Ingen 2022-SCORE-episodes ble gjenbrukt.

## Gjennomføring og kontrollbevis

Design H4_STABILITY_DESIGN_20261205_001.json,
SHA 23bb553dd77ca75583f9123edb8886b9c88d6611bdc7240a90570a1145049614;
metodeprotokoll c4c133e15cf31a613c916825e9e7bd81ba5d5b78cdc2fba8dd1229858562904c.
Bare seks NPZ/26 felt: fire originale prognosepakker og to cached H4-fasitpakker.
Labels kommer fra temporalmanifest[fit/score].arrays, aldri certens eldre 70579-alias.
Tre COMPLETE-foreldre med SOURCE/FINAL er autentisert. 36 flate inputrefs:
30 JSON og seks NPZ; ingen rekursiv state-flattening eller feature-/råcache.

Audit4G/512M/900s, CPU0–7, tråd1, pids64 og prosjektlås; gamle producer12G-ruter
beholdes. Decode_counts er eksakt 6/26: fire predictionarkiver/16 felt, to targets/10.
Alle 13 zero_work er 0: fit, konstruksjon, NN, optimizer, features, cache, provider,
projection, normalizer, targetstats, state, checkpoint og TEST. Globalflagg var
false før, under og etter kjøringen. Kildecommit 2388ca0c7 er pushet. Kilde-, input-
og policybookends bestod; payloaddenials=0. SOURCE3289225B og FINAL4313626B er fysisk
verifisert på separat Mac med F_FULLFSYNC og uavhengig medlemsreadback. Originale
kvitteringer, logger og admitted-policy er bevart. Port1claim/1complete/0remaining.

19 pure- og 156 worker-case, syntax/stalepath/diffcheck og faktisk canonical metadata
med np.load/evaluator sperret bestod. Gammel worker rekonstrueres eksakt til20e642e69;
hele gamle pure-prefix og 12 funksjoner er byteidentiske. Rapportseglet bevares under
RESULT.stability_report. H4_STABILITY_AGGREGATE_CHECK_001.json og uavhengig review
bekrefter 44 JSON/SHA-bindinger, 330 segl, fire bitidentiske originale proper-dicts,
12 partisjonsrekonstruksjoner og 324 ukeslettinger. NLL-sumavrunding maks5,82e−11.
Sluttreviewer åpnet ikke råarkiver; fysisk backup er roots separate kontroll.

## Originalmodellene og neste grense

Samme tidligere2021 FIT/senere2021 CONTROL som SCI003: 34926/35653 issues,
29774/30418 kjente, 5152/5235 UNKNOWN; conditional UP/DOWN 15186/15943.
Streng cutoff01.07.2021UTC med issue+240min<cutoff; 23 grenseutfall er UNKNOWN.
Aksen slutter30.12kl22UTC. Alle åtte genuine familier, fem TF, fire egne D1-felt
og egen kausal prefix-normalisering beholdes. Lineær har fire landmarks per strøm,
native fulle sekvenser og ulik optimizer/INITIAL. Dette isolerer ikke arkitekturårsaken.
CONTROL er eksponert utvikling. Originalkontroll: H4_LINEAR_SCIENTIFIC_REVIEW_002.json,
SHA fe9a887c9ec738311b1258eaf24993b903360915069b662f4f96c0fd3b1875e8.

Vi har dokumentert svak senere rangering og overkonfidens; kausal opprinnelse gjenstår.
Neste forslag er en avgrenset analyse av frosne lineære logitbidrag fra alle kanoniske
featurefamilier/TF gjennom FIT→CONTROL og egne prefix-inputfordelinger/labels. Det er
IKKE startet. Ingen nye fits, temperatur-/C-/terskelsøk eller CONTROL-utvalg følger.
Årsak, featureutility, ekte hendelser/ledetid, øvrige TF, stabil edge og økonomi er ubevist.

GX1_RULES gjelder. TEST fra juli2026 er forseglet, bare vedtatt månedlig forward-journal;
juni2026 er utviklings-VAL. Ingen M1/GC/ekstern makro/Entry/Exit/broker/ordre/live/paper/
demo/spending/promotion. Ingen fast taps- eller holdetidsgrense; H4 er beregningshorisont.
Én tung jobb via cappedrunner og kildefrys; stabil kontroll15–30min, ingen minuttpolling.
DATA/RUNS bare med retention-eier; ingen sletting. Stående16.11-adgang til nye kvalifiserte
lokale ikkeGC-planer innen aktivt mål består; aldri relaunch av brukt plan. Push tillatt
for ferdig kode/docs/interne refs/aggregerte bevis, aldri rådata/vekter/secrets/forcepush.
Git er historikkilden, ingen daglige vedlegg. Varig M5/MTF/26-månedersmål består.

WSL: `/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
Mac: `/Users/andrekildalbakke/GX1_BACKUP/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
Figur: H4_STABILITY_CONFIDENCE_20261205_001.png i Macmappen, aggregert og visuelt kontrollert.
