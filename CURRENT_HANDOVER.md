# CURRENT HANDOVER — GX1, 01.12.2026

## Nytt arbeid: OOF-prefix og første genuine F1-pilot

Brukeren har bedt om neste punkter og retting av konkrete mangler. Aktivscope:
`/home/andre2/GX1_RUNS/GX1_NATIVE_TA_OOF_PREFIX_PREPARATION_20261201_001/SOURCE_SCOPE.json`.
Arbeidsstatus eies av NEXT_RUN_POLICY.current_work.oof_prefix_work.
DATA001, F1INITIAL001 og F1WARM001 er COMPLETE med eksakte tellinger,
seks bookends og fysisk uavhengig Mac-FINAL. Fire egne prefixnormer/priorer,
åtte sertifiserte projeksjoner/32artefakter er laget. INITIAL dekker hele
F1-prefixet70579rader/276genuine NN-forwards og bitlik egenprior. WARM har
3ekte oppdateringer96+19+96rader og tre full10-readback checkpoints; ingen
vitenskapelig F1-fit er startet. Ingen fullført engangsplan relanseres.

En konkret manglende kobling til oppskriftens eksisterende allocatorpolicy
rettes før scoring: frigjør bare ubrukt CUDA-cache før/etter score med
eksisterende state/RNG/AdamW/gradNone-kontroll; ingen nullstilling av peak.
Bare runtime, authority og deres to tester endres. En eksakt avgrenset
kildebro skal bevare DATA/INITIAL/WARM fra kvalifisering001; øvrige197eiere
og numeriske primitiver er uendret. Sourcekvalifisering002 er PASS:779unikeaktuelle tester (79kjørt nå,
700uendrede PASS gjenbrukt),201eiere; SHA
d189eb62b126ca187eecf23449d4f544463c85715203085a334e24a43dba4288.
Policy har autentisert gjeldende referanse.
Alle6globale treningsflagg er false mens korreksjonen kvalifiseres.
Neste konkrete steg er kald replay fra WARMcursor2 til cursor3/full10,
deretter F1s to genuine grener/to pass hver. Ingen automatisk F2–F4-
skalering; F1 har forhåndslåst ROOT-review/stoppgrense.
Eksisterende mål/tap/arkitektur/terskler/vakter og TEST-forsegling beholdes.

## Fire avtalte leveranser fullført — alle porter lukket

Mål01a22717-150b-78a1-bf7a-ce0767d5e218 har levert F64/profilmåling,
atomisk metadata, ekte fryst to-NN-kvalifisering og kronologisk TRAIN-OOF-plan.
Ingen nyfit/TEST/sletting/promotion. Alle6globale treningsflagg false;
CPU001/native001/native002 er terminale, ingen aktivCURRENTjobb.
NEXT_RUN_POLICY.current_work.four_improvements_goal er eneste arbeidsstatus.

Samlerapport: `/home/andre2/GX1_RUNS/GX1_FOUR_IMPROVEMENTS_PREPARATION_20261201_002/RESULT_SUMMARY.json`
SHA5893da2baf4a68fb0d50d0a0f07eecd5f2ac6678999a19e6cb3a8defcae01274.
415unike aktuelle CPUtester PASS/190kildeeiere; siste source/gate-kontroll
bekrefter alle190hashersamsvar, null åpne nativeporter og alle6flaggfalse.
Uavhengig sluttkontroll PASS; eksakte originale refs finnes i samlerapport/policy.

## Gjort og målt

1. Hele354550TRAIN2021–2025 og34934Jan–Jun2026utviklings-VAL er avlest med
   tapsfriF64, UTC-issueår/-måneder, perTF/rad-/målbarvekting og faktoriserte
   DOWN/FLAT/UP. Alle20gamle binære paneler er eksaktlike. Ekte validity/
   maturitet er brukt; ukjentSIDE er aldriFLAT.0NN/fit/featureprovider/TEST.
2. Bare campaign_ops.put er endret til eksisterende atomiske no-replace-
   publisher, med uendret kanoniskJSON/SHA, fsync/idempotens/avvisning.
   26fokuserte feil-/suksesscaser og14eksisterende operatørcaser PASS.
3. Native002 bruker genuinefeatures og begge originale full10-restorerte
   checkpoints. Fire originale batchpakker er F32-/F64-bitlike referansene.
   20faktiske NN/backbone/readout-forwards,0optimizer/backward/fit/TEST;
   full10/moduser/buffere/RNG uendret, seks bookends true, firewall0.
   Seks B1-kjøringer er innbyrdesbitlike, femtimede: median924.477ms,
   maks931.956ms. PeakCUDAreserved1713373184bytes(1.60GiB); driver2363MiB.
   Signert/NVML200W-grense, peakdraw171.02W/core51C/memory50C. B1motB256
   er ikke bitlikt: maksF32absavvik2.384e-7,0binære beslutningsavvik på
   den faste prøven. Dette er avgrenset inferenskvalifisering, ikke full-
   populasjon/B1-serving-SLA eller hel epoke. SOURCE/FINAL fysiskMac-verifisert;
   nativeFINALSHA92a42eb1907bd790f6af5e2d3ad3753a9ca8a1334c7e0756fb321da885386dcd.
4. OOF_PLAN_QUALIFIED i preparering001, SHAaea6e788d493fce68bed7a31224ca3bf3bffb361a702cc02db160eec997afb92:
   QUALIFIED_PLAN_ONLY_EXECUTION_CLOSED. Fit2021→score2022, deretter voksende
   tidligere prefix→2023/2024/2025. Faktisk modnefitrader70579/141460/212144/
   283352;276umodnegrensrader utelatt per fold. Egen norm/prior/fabrikk per
   fold. Meta-fitOOF2022–23, koeffisientsegl før2024–25-rapport. Tidligere
   forskning brukte hele2021–25; dette er intern kronologisk utvikling,
   ikke urørt generalisering/TEST. Obligatorisk perTF/joint/mask/maturity/
   rad-/målbarrapport, ingen nye VAL-tilpassede terskler/kvoter.

## Målte kvalitetsgrenser og ikke gjort

M5VALjoint accuracy48.6810%/balansert36.5494% på25322kjente rader(72.49%),
motfrystTRAINprior46.0114%. FLATrecall35/2766=1.2654%; D1FLATrecall0.
Tidligere54.5265% er conditionalSIDE med annen støtte/mål. Ingen ny
modellkvalitetsforbedring hevdes i dette målet. Jan–JunVAL er gjenbrukt
utvikling; generalisering/Entry/Exit/økonomi/edge er fortsatt ubevist.

F1-piloten har fast70579rader,736oppdateringer/pass og to pass pergren
(2944oppdateringer totalt). Begge egne full-prefix postfit M5SIDE NLL og
Brier må slå egen INITIAL/prior under både rad- og målbarvekting før
skalering vurderes. OOF2022 er rapport, ikke valg av oppskrift. Senere
metafit krever genuine F1+F2-output og segl før2024–25. Ingen målt ny
accuracygevinst eller generell2t-epokegaranti foreligger ennå.

## Bevarte feil og minste rettelse

Native001 FAILED_CONSUMED er bevart med originalRESULT/TERM/FINAL. TRAIN-
paritet bestod, VAL feilet fordi adapteren tvang TRAINs equal_tf=True på
originalVALs equal_tf=False. Bare originalprotokoll perpopulasjon er rettet;
B1 bruker VALFalse. Nyplan002 bestod;001 relanseres aldri. CPU001s16
syntetiskefixturefeil og første signerttelemetri-timeout er også bevart;
rettede caser/ferskpreflight bestod uten endrede toleranser eller vakter.

## Varige rammer og neste steg

Arbeid bare `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
GX1_RULES er bindende; prosess/kvitteringer overstyrer prosa. Én tungCURRENT-
jobb gjennom capped/vakter, ingen frystkildeendring. Stabil langkjøring ses
omtrent15–30min eller sjeldnere.200Wtarget/250Wnødstopp, GPU75C/minne80C/
VRAM12GiB,CPU80C/125W, hostminne-/commitheadroom8GiB beholdes.

8genuineXAU-familier, M5/M15/H1/H4/D1 og4egneD1felt beholdes; GC/57eksterne
makrofelt utsatt, M1 ikke i retning. TEST fra juli2026 forseglet. Ingen live/
paper/broker/ordre/spending/promotion eller fast taps-/holdetidsregel.
354550TRAIN er lagretproviderhistorikk;17870råklokkehull/sourcekalender/vintage
og historisk20punkts13PASS/3FAIL/4UNKNOWN er ikke løst av dette målet.

Originalmax30-kampanje er terminalEARLY_STOP5epoker/18470updates/patience3,
BEST2kontroll; fasttopassNN er ogsåterminal. Ingen gamleplanrelauncher.
Ingen nyDATA/RUNS-opprydding: bare retention-eier etterGX1_RULES9;
365.09GBgammeltinventar/1.33GBslettet/29.39GBhardlinkaliaser er historiske
målinger, ikke nytt lagringsbevis. Prosjektrevisjonens øvrige forslag står i
GX1_PROJECT_REVIEW_20261201_001/REPORT.json; historikken finnes i Git.

Aktuell OOF-prefix/F1-scope er konkret autorisert av siste brukerbeskjed;
se øverst og policy. Gamle fullførte mål gir ingen ny launcherautoritet.
