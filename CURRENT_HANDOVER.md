# CURRENT HANDOVER — GX1, 06.12.2026

## Aktivt mål og status

`M5_CAUSE_DIAGNOSIS_ACTIVE_MATCHED_SCIENTIFIC_PREPARATION`.
Brukeren06.12 har bestilt målrettet årsaksarbeid: hvorfor gir genuine indikatorer
og fem TF ikke stabile prognoser om nyttige svingninger med liten konservativ
MAE før MFE? Målet er aktivt, ikke oppnådd. Teknisk PASS er ikke prediktiv nytte.
NEXT_RUN_POLICY er eneste statuseier; prosess og eksakte kvitteringer overstyrer prosa.

Siste ekte terminal er egen `M5_LOW_ADVERSE_COLD_20261206_001`, COMPLETE/exit0,
32,865287s, forbrukt1/1/0. Ingen aktiv eller forberedt plan. Alle seks globale
treningsporterfalse. Ingen ny scientificfit er innrømmet eller startet.
TERMINAL mangler source_unchanged; policy beholdernull og bruker separat
hashautentisert RESULT-vitne=true. Originalkvitteringer er urørt.

## Påvist og fortsatt ubevist

Originalmodellens to2021FIT-pass/1472updates lærer lite retningskontrast:
Q-MSE-gevinsten mot egen FIT-konstant er0,001487867ATR² og A-gevinsten0,001318846.
I2022 er de0,000077737/−0,000014450; i2023 −0,000033054/−0,000179122.
HeleFIT70579/known70311,2022 70881/70614,2023 70684/70427; alle UNKNOWN beholdt.
Senere2022/2023 er eksponert utvikling, ikke urørt bekreftelse. Originalkandidaten
har ikke kvalifisert stabil forbedring eller handelsøkonomi.
[Samlet diagnose](docs/M5_POST2023_ZERO_FIT_DIAGNOSIS_20261206.json).

FINAL/TRAIN96-audit001/002 er COMPLETE og forbrukt, hver én evalforward/seksVJP,
null parameterupdates. Alle seks tapsgradienter når88familie-/TF-ruter/557tensorer.
Ingen genuine kontinuerlige felt var frakoblet på panelet;82nullpartials var
75bevisst dedupliserte kontekstaliaser og7nominale kategorier. Dette viser kontakt,
ikke indikatornytte. LowerMAE/kontrast motvirker hverandre i30/35 backbonegrupper.
Samlet F64-AdamW-forslag støtter likevel kontrast lokalt: dot−0,000143643648,
backbone−0,000072005251; lowerMAE-bidraget er+0,000037761019.99,9853% av
forslagsnorm² ligger i backbone. Rå readoutgradientdominans beviser ikke at
backbone står stille. Native endelig steg og historisk læringsårsak er ikke bevist;
F64-closure og målt nativeVJP-residual har ingen gjettet global feilgrense.
[Gradient](docs/M5_FINAL_TRAIN96_GRADIENT_REVIEW_20261206.json),
[optimizer](docs/M5_FINAL_TRAIN96_OPTIMIZER_REVIEW_20261206.json).

Aktiv modell har sju M5+300s-mål. M15/H1/H4/D1 som inputs kvalifiserer ikke egne
prognoser over timer/dager. AllTF-/indikatornytte og bredere målhorisonter er åpne.
Ingen fast tapsgrense, maksimal holdetid, M1/GC/ekstern makro eller TEST er innført.

## Aktuell kausal kontroll og kvalifisering

[Design](docs/M5_MATCHED_LOWER_SUPERVISION_DESIGN_20261206.json) binder én
matchet arm: bare direkte lowerUP/DOWN-supervisjon fjernes, ACTIVE(0,1,3,4,6)/7.
Samme genuineinputs, femTF, mål/masker/RMS, arkitektur, physicaldecode, seed,
chronologisk batchorden, AdamW/clipping og toF1-pass/1472updates. Lowerlatentene
mottar fortsatt upper-gradient; lowerutgangene er ikke identifiserte superviserte
middelverdier i denne armen. Ingen adopsjon eller ny lossvekt-/terskel-/epochjakt.

273kildeeiere; samme bytes gjennom eget INITIAL/WARM/COLD. Gammeldefault er
bevart. OriginalDATA240 har237uendrede eiere; to avgrensede executionmetadata-
/testutvidelser og eksakt capkildebro. Cap/ressursvakter er uendret. Eksisterende
runtime/roller brukes; ingen ny treningssløyfe eller launcher.268fokuserte cases
og23pureloss bestod; etter minste sibling-env-fix bestod165contract/study og
19privatebackup-guards, uendrede tester gjenbrukes. INITIAL001 stoppet førCLAIM
på inaktive siblingexports,0forsøk; bevart superseded. Ny INITIAL002 brukes.

Egen INITIAL002: COMPLETE282,0386s/736B96forward/70579FIT,0backward/update/fit.
Bare modellidentitetsbufferen ble projisert eksternt ved sammenligning; alleandre
vekter/buffere/RNG/modes og heleFITprognoser/NPZ/metrikker matcher originalINITIAL
bitidentisk. Ingen gammelcheckpointinitializer.420uavhengige kontroller,0avvik.
SOURCE354/FINAL94 fysiskverifisert på separatMac.
[INITIAL-review](docs/M5_MATCHED_LOWER_INITIAL_REVIEW_20261206.json).

WARM001: COMPLETE38,3884s,96+19rader/to tekniskeupdates,88genuineruter.
Tre headcases viser eksakt0 direkte loweradjoint med4/2/2kjente nonzeroresidualer,
bevart upper→lowerlatent-kjede og eksakt0UNKNOWNadjoint. Kontaktproben bevarer
full10/RNG/modes.477uavhengige JSON-kontroller,0avvik. SOURCE356/FINAL95 bevart.
COLD001: egenWARM CURSOR001-restoring og én tail19-update(18known/1UNKNOWN).
Nyprosess full10 og outside bitidentisk med egenREFERENCE_CURSOR002. To lagrede
steps inkluderer det arvede første steget, ikke en ekstra kjørt update.
369uavhengige kontroller,0avvik. SOURCE367/FINAL105 bevart. All F_FULLFSYNC/hash/
uavhengig medlemsreadback på separatMac. Ingen parentvekter/råinputs kopiert.
[WARM/COLD-review](docs/M5_MATCHED_LOWER_WARM_COLD_REVIEW_20261206.json).

COLDguard25samples: GPU45/48°C,130,42W,2458MiB;CPU39°C/31,051275W;
minhost56,168GB/commit57,681GB. Faktisk200W-start og alle eksisterende grenserPASS.
WARM/COLD og INITIAL-prosesser er avsluttet. Ingen CURRENT-/GPU-jobb observert.
Teknisk paritet er kvalifisert; nyarms læring og senere generalisering er ikke målt.

## Neste falsifiserbare steg

Integrator kvalifiserer eksakt `M5_LOW_ADVERSE_SCI_20261206_001`: freshfactory/
optimizer, én matchet arm/toF1-pass/1472updates, ikke tekniskeweights som initializer.
Originalkontrollen gjenbrukes etter faktisk match; ingen ekstra canonicalfit.
Plan, fersk preflight, fysiskSOURCE og eksakt engangsadmission må bestå først.
Så sammenlignes heleFIT Q/A og låst senere2022/2023 uten head/epoch/horizon/threshold-
utvalg; sistepass er primært. ForbedretFIT alene støtter ikke bedre overføring.
Gamle protokoller/planer forblir forbrukt; ingen relaunch. TEST er forseglet.

## Arbeidsgrenser og bevis

Bare `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`. Les GX1_RULES.md
helt, branch/log og `bash scripts/gx1_handover.sh --check`. Mac er lagring.
Bevar33private untracked `configs/research/NATIVE_TA_OOF_*`; forventet
BLOCK_DIRTY_WORKTREE og bredere OPEN_QUALIFICATION_REQUIREMENTS er ikke nyadmission.
Bruk stående autoritet til eksakte kvalifiserte lokale steg, uten gjentatte spørsmål.
Én capped tungjobb, ingen kilde-/policyendring under faktisk kjøring; sjekk stabil
langkjøring omtrent15–30minutt, ingen minuttvis modellpolling. Ingen handel/broker/
spending/promotion. DATA/RUNS ryddes bare med retention-eier.

Evidensrot: `/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
SeparatMac: `/Users/andrekildalbakke/GX1_BACKUP/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
EksakteSHA ligger i policyens next_M5_matched_loss_ablation_design og reviewene.
Eldre logger/planer/receipts/checkpoints er bevart; detaljer finnes i Git og bevisene,
ikke i nye daglige historikkvedlegg. Periodisk omstart07/19Oslo beholdes med
skipvedaktivitet/ukjent; ingen omstart inngår i denne studien.
