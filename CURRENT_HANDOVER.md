# CURRENT HANDOVER — GX1, 03.12.2026

NEXT_RUN_POLICY.json er eneste arbeidsstatus. Prosesser, terminaler og eksakte
kvitteringer overstyrer prosa. Denne filen gir ingen launchautoritet.

## Aktivt mål og arbeidssted

Arbeid bare i `/home/andre2/src/GX1_CURRENT`, `work/gx1-current`.
Mac-checkout/andre worktrees er lagring. SSH `gx1-3090`, deretter WSL.
Start med branch, git log -5, hele GX1_RULES.md og
`bash scripts/gx1_handover.sh --check`. Les aktuelle felt i
`current_work.direction_low_adverse_work`. Gamle 12-punkt-/OOF-planer er konsumert.

Brukerens aktive mål fra 03.12 er meningsfulle OPP/NED-bevegelser med liten
konservativ MAE før gunstig MFE, fra minutter til timer/dager, som grunnlag
for senere handler. Støy/lite retning er ikke målmuligheter. Goal-thread
`01a23a8f-9fcd-7702-a730-f73fb275203a` er aktivt, ikke oppnådd.
Status: `DIRECTION_LOW_ADVERSE_ACT_SIDE_SOURCE_QUALIFIED_NOT_ADMITTED`.
Ingen jobb er aktiv. Alle seks globale treningsflagg og scientific_fit_authorized er
false. Ingen valgt modell/terskel, lav-MAE-edge eller handelsberedskap.
33 utrackede `configs/research/NATIVE_TA_OOF_*` beholdes urørt. --check kan gi
BLOCK_DIRTY_WORKTREE/OPEN_QUALIFICATION_REQUIREMENTS uten generell runautoritet.

## Fullført fullnative forsøk og faktisk konklusjon

SCI002 er COMPLETE/konsumert med fysisk verifisert SOURCE/FINAL på separat
Mac-disk. Fersk fabrikkmodell matchet egen INITIAL; ingen kvalifiseringsvekter.
Fast2021 FIT, eksponert2022 utviklings-SCORE;270 updates/to passer,2481 forwards
og237893 rader. Kun fast-final SCORE etter varig FINAL270/full10. Tid1201,938s.
Peak allocated9580608000/reserved9770631168/RSS3497377792 bytes.
Kilde/policy/inputs uendret under kjøring. Ingen ekstraepoke er tillatt.

Pure-XAU: RAW9 normaliseres én gang; local96 og native M5/M15/H1/H4/D1-vinduer
16/64/96/96/252. Åtte familier og fire native D1-felt bevart. Ferskt H1q90
conditional-SIDE-hode fra entry_q_timeframe_hidden[:,0]. Gamle hoder/Exit
fryst/utenfor optimizer. GC/57 eksterne felt/M1 inaktive. Historie OG arkitektur
ble endret; forsøket isolerer ikke historikklengde alene.

Samme13203 kjente SIDE-issues: native NLL0,690279 mot prior0,693472/TCN0,690685;
AUC0,532165 mot TCN0,536059. Liten pooled propergevinst. På samme9579 tilknyttede
issues går native NLL-minus-prior fra-0,001929 uvektet til+0,002941 med lik vekt
per890 episoder. Ingen IID-inferens eller robust generalisering hevdes.

Samme68290 komplette H1-baner, bps:

| Prognoseretning | MFE snitt | konservativ preMFE-MAE snitt | MAE p90 | MAE p99 |
|---|---:|---:|---:|---:|
| Native SCI002 | 13,470138 | 5,982630 | 13,146509 | 31,548071 |
| TCN | 13,610809 | 5,929029 | 12,946976 | 31,224508 |
| Alltid OPP | 13,359309 | 6,028833 | 13,245698 | 32,746496 |
| Alltid NED | 13,555012 | 5,927563 | 13,156296 | 30,804723 |

Native MAE-snitt/p90/p99 er høyere enn alle fem frosne komprimerte kontroller.
AlltidNED har både høyere MFE-snitt og lavere MAE-snitt; referanse, ingen valgt
strategi. Med lik episodevekt på samme9575 baner har native MFE23,754052/
MAE9,185871 mot alltidOPP24,311410/9,004307 og alltidNED24,266165/9,078532.
Proper9579/path9575 og proper13203/kjent-fullpath13179 er ulike kohorter;
ikke bland kohortendring og vekting. Lav-MAE-kvalitet er ikke kvalifisert.

Alle 88 familie-/TF-ruter kalt/autogradkoblet vedupdate2;80 fikk positiv
aktiveringsgradient. De åtte lokale nullene var tidlig zero-init residualbootstrap:
FINAL270 har positive AdamW-momenter for alle åtte lokale familier. Lokale encoder/
projeksjonsrøtter fikk datagradient update3–270 (268updates). Kontakt er bevist,
ikke individuell prediktiv verdi. Ingen arkitekturreparasjon begrunnes av dette.

Reviewref i scientific_comparative_review:
`SCIENTIFIC_LOW_ADVERSE_COMPARATIVE_REVIEW_001.json`, SHA
`a4a3845e24eadb2027ab820b050de5452e211342680ab79d7c4fe1a5d39d19f1`.
RESULT SHA `c1ecadd35224bbc75d4d4737c2f9b30b6eb991e370b6bf09e70731da913f776f`.
FINAL-receipt SHA `c52457f53662931444601d702dcc7e8e3ce65694ec608b35f092cef60fc63122`.
Arkiv181599849bytes; separat Mac-disk/F_FULLFSYNC/uavhengig medlemsreadback.

## Neste minste spørsmål og videre vei mot handler

Vedtatt neste spørsmål er output-only ACT×SIDE. Koden er kvalifisert med149
fokuserte tester; eksakt plan/preflight/SOURCE/admisjon gjenstår. Ingen ny
dataanalyse eller modellkjøring er utført.
Native valgte OPP65133/70881 ganger på hele aksen uten støyutvelgelse. Kan en
allerede trent prognose for stor bevegelse avgrense deler der retning gir bedre
MFE OG konservativ MAE? Dette er et åpent spørsmål, ikke en virkende strategi.

1. Gjenbruk frossen survival-ACT SCORE og native SIDE/path/episoder. Survival
   H1q90 ACT-AUC0,787988 var målt; SIDE nær tilfeldig. Ingen relevant ferdig
   rapport kobler ACT-prognosestrata til native SIDE sin MAE. Null nye modeller,
   forwards, optimizer/fit, normalisering eller raw featuregather i neste analyse.
2. Frys ACT-definisjon/faste sannsynlighetsintervaller før kjøring; vis alle,
   også tomme/ukjente. Ingen SCORE-kvantiler/beste bøtte. FIT har bare aggregerte
   ACT-kurver; ingen radprognoser. FIT-kvantiler krever separat ny inferens og
   er ikke tilgjengelige fra cache. Ingen slik inferens er innrømmet.
3. Behold hele issueaksen, kjent/ukjent/noevent, like kohorter, alltidOPP/NED og
   kontroller, gjentatte treff/episodevekting og MFE/MAE lower/upper/haler i
   bps/ATR. ACT/SIDE-probabiliteter er ikke automatisk kalibrert felles P.
   Ingen capture, handelsterskel, etterpå valgt intervall eller økonomipåstand.
4. Avgjør først etter målingen om konkret læringsendring trengs. Direkte
   MFE/preMAE er allerede forsøkt:35MSE+40BCE lineære firepunkts-hoder/to passer,
   små MSE-gevinster, ingen lav-MAE-handelsfordel. Ikke gjenta som nytt forsøk.
   Ny funksjon krever eget initialbaseline/mekanikk og eksakt separat plan.
5. Utvid bare dokumentert kvalitet til øvrige horisonter/senere forhåndsbundet
   utviklingskontroll. Før handler må kausal mulighetsutvelgelse, timing,
   kostnader og åpne posisjoner måles. Quote-MFE er ikke fills. Dagens mål gir
   ingen broker-/ordre-/live-/paper-autoritet.

next_action/next_diagnostic angir neste arbeid: bruk kvalifisert readout,
publiser én canonical output-only plan, capped preflight, fysisk SOURCE og
eksakt separat policyport før claim. Ingen ny trening,
ekstraepoke, ny head eller relansering er innrømmet.

## Kvalifikasjoner, grenser og bevis

Egen INITIAL fullFIT70579/736B96/zero updates, WARM to updates og COLD fersk
prosess med neste tail63/full10 bitidentisk er bevist; engangsplanene konsumert.
SCI har 230 kildeeiere.264 tester bestod; konkret builder-loopvariabel ga SCI001
feil navn før preflight/SOURCE/claim/modell. Minste rettelse+ekte builder/vakt-
identitetstest gir265 distinkte kvalifiserte tester (51retestede/214uendrede
bevart). Avvist SCI001 og originale dårlige planer beholdes, aldri kjøres.

H1-SIDE er betinget på framtidig firstcause; fortegn på hele aksen/andre
horisonter er beskrivende, ikke kausal mulighetsutvelgelse. Etterpå kjent bane/
episode er ikke et prognosefilter. D1=1440veggklokkeminutter, bare ukestenging
unntatt:13680 komplette forventede prefikser,57151 mangler forventede barer,
50 tomme. Fredag12757 slike prefikser men0 eksakte24h-terminaler. Daglig
historisk kalenderautoritet/fysisk årsak UNKNOWN; heldagskvalitet ikke bevist.

TEST fra juli2026 er forseglet; juni2026 gjenbrukt utviklings-VAL. Ingen M1,
Entry/Exit, broker/ordre, live/paper/demo, spending/promotion. Fills, latens,
slippage, finansiering, likviditet/impact/nettoøkonomi UNKNOWN. Intrabarorden
uavklart; konservativ MAE-upper brukes. Ingen fast tapsgrense/maksimal holdetid.
Én tung CURRENT-jobb gjennom capped-runner, kildefrys/alle vakter beholdes.

WSL-evidens `/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
Mac-backup `/Users/andrekildalbakke/GX1_BACKUP/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
Bare retention-eieren rydder DATA/RUNS. Historikk i Git/eksakte bevis; les bare
nødvendige gamle refs ved konkret avvik eller ny portkontroll.

Aktuell ACT-kvalifikasjon: `ACT_SIDE_SOURCE_QUALIFICATION_001.json` SHA
`d3bd9f4606420f78cbd42dbc76f7966110a9be25f8312db4695cab47b3ae66c2`.149 tester,230 kildeeiere,4 syntakskontroller.
Ekte metadata-only builder med forbudt np.load/modell/optimizer/CUDA bestod;
87 inputs/11 avsluttede foreldre/10NPZ,70881 issues/14164 legs. Lagret ACT
er kausalt fast H1-vindu; femdelte prosesser er kilderevidert. Gamle executor-/
policy-/foreldre-/IO-vakter er AST-identiske og CPU12G/512M/900s uendret.
20 faste intervaller med bredde0,05 og ACT-unavailable, alle6 modeller og
like issues bevares. Gamle5modell-globalreadout tok7.509000s;
ny intervall-/kvantilkostnad er umålt.900s er hardstop, ingen tidsløfte.
