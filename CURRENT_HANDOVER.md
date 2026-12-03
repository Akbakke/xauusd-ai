# CURRENT HANDOVER — GX1, 03.12.2026

NEXT_RUN_POLICY.json er eneste arbeidsstatus. Faktiske prosesser, terminaler og
hashbundne kvitteringer overstyrer prosa. Denne filen gir ingen launchautoritet.

## Aktivt mål og overtakelse

Arbeid bare i `/home/andre2/src/GX1_CURRENT`, `work/gx1-current`.
Mac-checkout/andre worktrees er lagring. SSH `gx1-3090`, deretter WSL.
Start med branch, git log -5, GX1_RULES.md og
`bash scripts/gx1_handover.sh --check`. Les aktuelle status/current_stage/
next_action/active_stage/active_plan/next_question i
`current_work.direction_low_adverse_work`; åpne gamle bevis bare ved konkret
avvik eller nødvendig ny port. Gamle OOF-/12punkt-planer er konsumert.

Brukerens mål: meningsfulle OPP/NED-bevegelser med liten konservativ MAE før
gunstig MFE, fra minutter til timer/dager, som grunnlag for senere handler.
Støy/lite retning er ikke målmuligheter. Goal-thread
`01a23a8f-9fcd-7702-a730-f73fb275203a` er aktivt, ikke oppnådd.

Status: `DIRECTION_LOW_ADVERSE_PAIRED_MEAN_SOURCE_QUALIFIED_NOT_ADMITTED`.
Ingen jobb er aktiv. Alle seks globale treningsflagg er false; ingen ny fit,
modellvinner, terskel, lav-MAE-edge eller handelsberedskap er innrømmet.
33 utrackede `configs/research/NATIVE_TA_OOF_*` beholdes urørt. --check kan gi
BLOCK_DIRTY_WORKTREE/OPEN_QUALIFICATION_REQUIREMENTS uten generell runautoritet.

## Fullført native forsøk: ingen kvalifisert lav-MAE-fordel

SCI002 er COMPLETE/konsumert og har fysisk verifisert SOURCE/FINAL.
Fersk fabrikkmodell matchet egen INITIAL, ingen kvalifiseringsvekter brukt.
Fast 2021 FIT / eksponert 2022 utviklings-SCORE, 270 updates/to passer,
2481 forwards/237893 rader. Kun fast-final SCORE etter varig FINAL270/full10.
Tid 1201,938s; peak allocated9580608000/reserved9770631168/RSS3497377792 bytes.
Kilde/policy/inputs var uendret; ingen ekstraepoke følger.

Pure-XAU RAW9 normaliseres én gang. Local96 og native M5/M15/H1/H4/D1-vinduer
16/64/96/96/252 beholdes med åtte familier og fire genuine native D1-felt.
Ferskt H1q90 conditional-SIDE-hode fra entry_q_timeframe_hidden[:,0]. Gamle
hoder/Exit fryst/utenfor optimizer. GC/57 eksterne felt/M1 inaktive. Ny historie
OG arkitektur isolerer ikke historikklengde alene eller fem lærte prisbanehoder.
Alle åtte lokale familier har faktisk datagradienthistorikk i FINAL270;
tidlige nuller vedupdate2 var residualbootstrap. Individuell nytte er ubevist.

På samme13203 kjente SIDE-issues: native NLL0,690279 mot prior0,693472 og
TCN0,690685; AUC0,532165 mot TCN0,536059. Liten pooled propergevinst. På samme9579
tilknyttede issues går NLL-minus-prior fra-0,001929 uvektet til+0,002941 ved lik
vekt per890 episoder. Ingen IID-inferens eller robust generalisering hevdes.

Samme68290 komplette H1-baner, bps:

| Retning | MFE snitt | konservativ preMFE-MAE snitt | MAE p90 | MAE p99 |
|---|---:|---:|---:|---:|
| Native SCI002 | 13,470138 | 5,982630 | 13,146509 | 31,548071 |
| TCN | 13,610809 | 5,929029 | 12,946976 | 31,224508 |
| Alltid OPP | 13,359309 | 6,028833 | 13,245698 | 32,746496 |
| Alltid NED | 13,555012 | 5,927563 | 13,156296 | 30,804723 |

Native har høyere MAE-snitt/p90/p99 enn alle fem frosne kontroller. AlltidNED
har høyere MFE og lavere MAE-snitt; referanse, ingen valgt strategi. Med lik
episodevekt på samme9575 baner er native MFE23,754052/MAE9,185871, svakere enn
begge naive retninger. Proper9579/path9575 og proper13203/kjent-fullpath13179
er ulike kohorter; ikke bland kohort og vekting. Eksakte refs står i
scientific_comparative_review/next_candidate. SCI002 skal aldri relanseres.

## Fullført ACT×SIDE-diagnose og målt resultat

`DIRECTION_ACT_SIDE_READOUT_20261203_001` er COMPLETE/konsumert, fysisk
SOURCE/FINAL verifisert på separat Mac-disk med F_FULLFSYNC og uavhengig
medlemsreadback. Fast20 intervaller med bredde0,05 pluss ACT-unavailable,
70881 issues, seks faste retningsmodeller,14164 episode-legs. Alle seks
har identisk gyldig ikke-tie issue-maske. Ekte kjøretid14,000452s.
Null modeller/forwards/backward/optimizer/fit/raw featuregather/CUDA.
Kilde/policy/alle inputs uendret. ORIGINAL RESULT/CLAIM/terminal og eksakte
admitted-policy-bytes er bevart; alle porter er lukket igjen.

ACT er lagret H1q90 competing_ACT CIF=1−S ved fast endpoint (index2,3,2).
Kilde viser modell/issue-klokke/FIT-støtte, aldri framtidig observert risiko-
prefiks eller targetmaske. CompetingUP+DOWN er bare aritmetikkontroll; ingen
sum av uavhengige marginaler/probabilitetsmultiplikasjon. Maksresidual
6,66e-16 < kildeavledet gamma64-grense7,11e-15, ingen klipping/renormalisering.

Alle20 intervaller er rapportert:18 med data, to tomme over0,90; unavailable0.
Kohorter summerer nøyaktig til70881 issues/13203 kjent SIDE/68290 komplette
H1-baner/13179 kjent-fullpath/9575 tilknyttet-fullpath. ACT øker stort sett
med både MFE og MAE. Størrelsesrangering gir ikke alene ønsket retning.

Native har høyere MFE-snitt OG lavere MAE-snitt enn TCN i4/18 intervaller;
med både MAE-p90 og p99 lavere gjelder1/18. Ingen intervall slår samtidig alle
fem kontroller og begge naive retninger på begge middelmål. Alle intervaller,
også svake/små/tomme, beholdes. Ingen beste bøtte, operasjonsterskel, modell
eller handelsregel er valgt; ingen lav-MAE-edge/generaliseringsfordel bevist.

Grupper går på tvers av intervaller:4839 unike path-treffgrupper gir8645
binmedlemskap;890 episoder gir3946. Overskytende3806/3056 er ekstra
binmedlemskap, ikke antall distinkte grupper med overlapp. Ikke uavhengige bevis.
Innen intervallene er like kohorter uvektet/lik treff-/episodevekt ført separat.
Genuin global sammenlikning mot SCI002 har null struktur-/heltallsavvik;
226 flyttallsreduksjoner avviker, maks1,42e-14. Ingen bitidentitets- eller
reparasjons-/klippingspåstand; opprinnelige resultater beholdes.

Review: `ACT_SIDE_COMPARATIVE_REVIEW_001.json` SHA
`75772b17bc231e4fcc4af641133817eed4c0be3a4488d251d67b964f3e75cc0c`.
RESULT SHA `c1b0cdb3577bf713db08401ddc5a771965751eec74b6fa5242592dbf45a30b5d`.
FINAL-receipt SHA `1169caffb015cb08e804a3d01816db3e23ccee8b8c0aa590ffdcb4cb2f5334a9`.
FINAL-arkiv6261244bytes. Kilde2ad78a6ee,230 kildeeiere,149 fokuserte tester,
fire syntakskontroller og metadata-only builder med dekode-/modelltraps bestod.
Gamle executor/policy/foreldre/IO-livsløp er gjenbrukt; CPU12G/512M/900s uendret.
En operatørkontroll brukte relativ sti før launch; absolutt read-only kontroll
rettet dette. Null claim da; nøyaktig én virkelig analyseclaim totalt.

## Neste avgrensede spørsmål før ny modell

Undersøk om allerede trente, parvise MFE/preMAE-middelprognoser inneholder
nyttig RELATIV OPP/NED-informasjon, utover felles størrelses-/volatilitetssignal.
Koden for dette output-only spørsmålet er nå kvalifisert; eksakt plan,
preflight, fysisk SOURCE og engangsadmisjon gjenstår. Ingen ny dataanalyse kjørt.

Eksisterende primær lineær modell brukte35 MSE+40 BCE-hoder/fire historikkpunkter
og to passer. Små MSE-gevinster er målt; de er ikke lav realisert MAE.
Gammel MAE_descriptive er absolutt prognosefeil. Fullførte studier målte MSE,
barrierer og episodeassosiasjon ved fastp≥0,5, ikke parvis MFE/MAE-preferanse.
Ingen ny native head eller ny trening skal foreslås før denne outputinformasjonen
er undersøkt. Ingen gammel plan eller terskel gjenåpnes.

Pakken er `STUDY_F1_LINEAR_LOGISTIC_SCIENTIFIC_001/SCORE_PREDICTIONS.npz`,
SHA `8f8690b41bf93e65fc08d9fd17776a2b221fa5539565dd56743b7a6e2c855710`.
F64 regression[70881,35] med egen gyldighetsmaske. H1 UP MFE/lower/upper er
kolonner15/16/17; DOWN18/19/20, alle ekte issue-kausale ATR-enheter etter samme
lagrede TRAIN-RMS-export. De er ikke utility/Q/probabiliteter/kvantiler.
Navn, foreldrekjede, byteinventar og samme koordinat-/målpopulasjon må bindes.

Gjenbruk gammel geometri-revisjon på eksakt samme arkiv: RESULT
`F1_DISTRIBUTION_CONSISTENCY_001/RESULT.json` SHA
`dd78e494467f0e545ea008d398ac03b77d103d3d4cfebe3e105f80d7ccc0f7dd`.
Alle ni H1-forecast-geometrisjekker hadde70881 sammenliknbare rader og null
brudd; dette er målt her, ingen generell garanti fra uavhengige lineære hoder.

Mål parvise MFE-/MAE-forskjeller og eventuell streng vektorforkjærlighet fra
prognosene alene; ingen gjettet nyttevekt eller ny pris-/støygrense. Eksakte
ties/uenighet/ugyldighet beholdes som uavklart, ikke marked-FLAT eller bevist
selektivitet. Ikke lag syntetiske logits/probabiliteter for å presse disse
middelprognosene inn i conditional-SIDE-kontrakten. Like kausalt valgte
kohorter, alle nevnte utfallsmasker, kontroller/naive referanser og faktisk
MFE/MAE må føres, med hele issueaksen bevart. Ingen handel/capture-påstand.
Før neste kjøring kreves én konkret kontrakt, minste readout-endring med
fokuserte tester, egen bounded plan, fysisk SOURCE og eksakt ny engangsport.

## Bevarte grenser

TEST fra juli2026 forseglet; juni2026 gjenbrukt utviklings-VAL. Ingen M1,
Entry/Exit, broker/ordre, live/paper/demo, spending/promotion. Quote-MFE er
hypotetiske prisbaner; fills, latens, slippage, finansiering, likviditet/impact
og nettoøkonomi er UNKNOWN. Intrabarorden uavklart; MAE-upper er konservativ.
Ingen fast tapsgrense/maksimal holdetid. Én tung CURRENT-jobb gjennom capped-
runner; kildefrys og alle vakter. Ny modellfunksjon trenger egen INITIAL/mekanikk.
D1=1440veggklokkeminutter med bare ukestenging unntatt:13680 komplette forventede
prefikser,57151 manglende-barer,50 tomme. Fredag12757 prefikser/0 eksakte24h-
terminaler. Daglig historisk kalenderautoritet/fysisk årsak UNKNOWN; dager er
fortsatt prosjektmål, ingen heldagskvalitet er bevist. Alle genuine familier og
M5/M15/H1/H4/D1/fire native D1-felt beholdes; GC/ekstern makro utsatt.

WSL-evidens `/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
Mac-backup `/Users/andrekildalbakke/GX1_BACKUP/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
Bare retention-eieren rydder DATA/RUNS; originalkvitteringer/checkpoints beholdes.

Aktuell paired-mean kildekvalifikasjon: `PAIRED_MEAN_SOURCE_QUALIFICATION_001.json`
SHA `ada7c4e7778ff8beda6c434c2856524255bbcf0056fb11053b2c4ea4d5551e4a`.171 fokuserte tester,230
kildeeiere og fire syntakskontroller bestod. Metadata-only builder med forbudt
np.load/modell/optimizer/CUDA bestod uten plan/claim/payloaddecode.97 inputs/
12 avsluttede foreldre/10NPZ,70881 issues/14164 legs, fire kausale kohorter.
Historiske geometri-digester gir ordinær perarray-SHA-validering; den ubrukte
eksterne descriptoren ble ikke innrømmet som ny input. Full original FITstats-
SHA2823f142... er rekonstruert fra publisert metadata; ingen nye statistikker.
Alle14 gamle pure-funksjoner og executor/policy/foreldre/IO-livsløp er AST-
uendret. SURV-headerinventar er eksakt bevart; CPU12G/512M/900s består.
