# CURRENT HANDOVER — GX1, 01.12.2026

## OOF-prefix og ekte F1-pilot fullført — alle porter lukket

Brukerens «kjør neste punkter og rett opp i alt» er gjennomført innen den
konkrete prefix/F1-scopen. NEXT_RUN_POLICY.current_work.oof_prefix_work er
arbeidsstatus. Ingen aktiv CURRENT-NN-jobb eller automatisk F2–F4-kjøring.
Samlerapport: `/home/andre2/GX1_RUNS/GX1_NATIVE_TA_OOF_PREFIX_PREPARATION_20261201_001/F1_RESULT_SUMMARY.json`
SHA7f727216b184e911f3cdf56a49c895fb653e4098bce933a27a06300381f6968d.

Fire egne modne TRAIN-prefixer med norm/prior og åtte sertifiserte target-
projeksjoner/32artefakter er materialisert. F1 fit bruker hele2021-prefixet
70579rader; begge grener skårer hele2022s70881rader. F2–F4 er materialisert,
men ikke trent. Ingen ny råfeaturekopi eller tidligere fullTRAIN-vekter.

Egen full-prefix INITIAL/276forwards er bitlik egenprior. WARM96+19+96 og
COLD fra cursor2 til3 er genuine; alle10checkpointbevis er bitlike. En
konkret manglende allocatorpolicy-kobling før/etter scoring er rettet med
uendret eksisterende cache-only-eier. Åtte faktiske frigjøringer bevarte
modell/AdamW/RNG/liveallokering og peak. DATA/INITIAL/WARM ble gjenbrukt med
originale kilder via eksakt avgrenset fire-eierbro;197øvrige eiere uendret.
Source002:201eiere,779unikeaktuelle PASS (79kjørt sist,700uendrede gjenbrukt),
SHAd189eb62b126ca187eecf23449d4f544463c85715203085a334e24a43dba4288.

Begge genuine C/O-grener har to fulle pass/1472updates hver,2944totalt.
C1/O1 er egne ferske fabrikker; C2/O2 gjenopptar bare eget pass1. Alle fire
engangsplaner er COMPLETE med eksakte tellinger, seks bookends og fysiske
SOURCE/FINAL på uavhengig Mac-disk. Fryst kilde-HEAD for dem var a15e34342.
Ingen norm/prior/metafit/TEST/M1/GC i de vitenskapelige segmentene.

F1_CAPACITY_REVIEW SHA640e7b2ccf3a7a7cf0a1b1b76a0b08fed039bd7ae32ec501417f89b0d4e09c04:
begge grener består alle forhåndsvalgte M5SIDE NLL/Brier-forbedringer mot
egen INITIAL/prior, både rad- og målbarvekting. FullFIT SIDE NLL er C0.6899963/
O0.6885479 motINITIAL0.6929996; dette viser egen fitkapasitet.

2022 M5 (samme populasjoner og faste oppskrifter, ingen vinnerutvelgelse):

| Metrikk | C | O |
|---|---:|---:|
| Conditional SIDE accuracy | 51.1646% | 51.9582% |
| Joint DOWN/FLAT/UP accuracy | 44.8226% | 45.5727% |
| Joint balansert accuracy | 37.7447% | 39.2473% |
| FLAT recall | 14.0257% | 18.2165% |

SIDE har46241kjente etiketter; joint53328=46241SIDE+7087FLAT av70881issues.
17553er uløste og aldri relabeltFLAT. O er mindre retningsskjev:50.1892%UP
motCs75.9953% på kjentSIDE. OOFsannsynlighetsscore er bare svakt bedre enn
prior for O og svakere for C. H1/H4/D1SIDE proper scores er svakere ennprior
for begge; D1FLATrecall er0. FLAT er fortsatt underpredikert. Ingen generell
lærings-/kalibrerings-/handelsgevinst er bevist.2022 er intern kronologisk
TRAIN-utvikling med tidligere forskningseksponering, ikke urørt TEST.

Uavhengig numerisk og mekanisk sluttkontroll PASS; originalrefs er i
samlerapport/policy.200W signert/NVML i alle fire segmenter, faktisk topp
196.19W/core63C/minne72C/driver10374MiB/CUDAreserved10089398272bytes(9.40GiB).
Segmentene tok samlet6022.917s(1t40m23), uten operator/preflight/SOURCE/FINAL.
Et fullt F1-pass tok omtrent21.5min; en hel354550-raders epoke/2tgaranti er
ikke målt her. Alle6globale flagg og alle8OOF-engangsporter er lukket.

Neste grense er egne konkrete F2–F4-planer og deretter den forhåndsvalgte
OOF-metafiten på2022–23, med segl før2024–25. Dette er ikke admitted av
F1-closeout. Ingen OOF-metafit, ny terskel/kvote eller recipevalgrett fra2022.
Genererte F1-planer inneholder egne fitstatistikker/readout-initialbiaser og
bevares i originale artefakter/fysiske backups; de skal ikke pushes til Git.
Kun kilde/dokumentasjon/refs/aggregerte bevis er publisert.
Sluttrapporter/operatørkilde og policy-snapshot er også F_FULLFSYNC-/hash-
verifisert på Mac i GX1_BACKUP/GX1_NATIVE_TA_OOF_PREFIX_PREPARATION_20261201_001/
F1_FINAL_REVIEW_001. Kvittering og manifest er bundet i gjeldende policy.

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
Tidligere54.5265% er conditionalSIDE med annen støtte/mål. Den forrige fryste VAL-målingen er ikke et nytt urørt kvalitetsbevis. Jan–JunVAL er gjenbrukt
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

Prefix/F1-scopen er fullført; se øverst og policy for gjort, kvalitetsgrenser
og neste ikke-admitted etappe. Gamle fullførte mål gir ingen ny launcherautoritet.
