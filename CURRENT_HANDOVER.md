# CURRENT HANDOVER — GX1, 03.12.2026

Denne filen erstatter forrige overlevering. Historikk finnes i Git; originale
planer, checkpoints, feilkvitteringer og SOURCE/FINAL er bevart.
Prosess, eksakt policy og terminal overstyrer prosa. Dokumentet gir ingen launchautoritet.

## Overtakelse og faktisk sluttstatus

Arbeid bare i /home/andre2/src/GX1_CURRENT, branch work/gx1-current.
SSH-alias fra Mac: gx1-3090. SSH starter i Windows; bruk eksplisitt
wsl.exe -d Ubuntu-22.04 -u andre2 -- bash -lc for Linux-kommandoen.
Mac-prosjektet og andre worktrees er lagring, aldri arbeidssteder.

Start med git branch --show-current og git log -5, les GX1_RULES.md helt,
kjør bash scripts/gx1_handover.sh --check. Les denne filen og aktuelle felt i
current_work.oof_prefix_work, status/current_activity/current_training_scope/
next_action og de seks globale treningsflaggene. Ikke åpne gammel historikk
uten konkret avvik eller nødvendig ny gatekontroll.

Status: TWELVE_POINT_RESEARCH_COMPLETE_BOUNDED_F1_NO_EDGE_QUALIFIED.

Forskningsmålet «fullfør ALLE disse12punktene» er fullført innen avgrenset scope.
Alle12 har genuine målinger og eksplisitte ubeviste grenser. Handelsedge er fortsatt ubevist. Den gamle F1–F4
statekampanjen er ferdig og skal aldri relanseres. Nye diagnostiske studier er
avgrenset til F1 FIT2021/SCORE2022; ingen automatisk F2/F3/F4-fit. SCORE2022 er
allerede eksponert utvikling, ikke urørt bekreftelse. current_work.twelve_point_research
er eneste arbeidsstatus. Ingen tung jobb kjører ved oppdateringen; alle seks
treningsflagg er false. Ingen modell-/terskelvinner eller økonomiskedge er kvalifisert.

Førstetreff-SURV er COMPLETE/FINAL: to ferske pass/1472updates, FIT-NLL
1,564547858→1,508665052. Frossen SCORE-prior1,585481110 mot modell1,544142037
på identiske70881 rader/4236840 trajectories/107856080 risikoceller:2,6074% gevinst.
Store H1-q90 UP/DOWN-AUC0,75809/0,76402 slår kausal ATR0,72417/0,72824.
First-any ACT-AUC0,78799, men første-SIDE-AUC0,50750 på13203 kjente events.
Dette motiverte en egen retningstest, ikke en ny bred F1–F4-kampanje.

Direkte conditional-first-cause H1q90 SIDE: FIT12927 kjente (6426UP/6501DOWN),
SCORE13203 (6952UP/6251DOWN), alle fulle70579/70881 akser og UNKNOWN bevart.
EgenFIT-prior0,4970990949; SCORE prior-NLL0,693472056/Brier0,250162436.
Samme6264 genuine inputkoordinater, alle8familier/5TF/4nativeD1 beholdt med
uendret fullF1-FIT-normalizer og kvalifisert fire-landmark-view. Dette komprimerte
viewet hevdes ikke å være hele native historien. Conditional SIDE er ikke P(any),
urørt generalisering eller handelssignal. Ingen maks holdetid/tapsgrense innført.

De fire nevrale kontrollene nedenfor er COMPLETE/FINAL etter egen fresh INITIAL, ekte first96/
eligible-tail63 WARM og stoppet separat COLD med bitlikt neste steg. Hver science
har to ferske pass/270updates, ingen tekniske vekter og SCORE først etter fit:

| F1-kontroll | FIT AUC etter2pass | SCORE AUC | SCORE NLL | SCORE Brier | Accuracy |
|---|---:|---:|---:|---:|---:|
| Lineær |0,64869|0,52720|0,693224|0,250039|48,6935%|
| TCN |0,68531|0,53606|0,690685|0,248772|52,5714%|
| Patch |0,65733|0,52985|0,691007|0,248934|52,1927%|
| Fryst AE-probe |0,53305|0,53098|0,692257|0,249555|51,8897%|
| LightGBM64trær |0,94463|0,51692|0,705429|0,255754|ikke rapportert|

AlltidUP har52,6547% accuracy på samme kjente SIDE-rader. De fire nevrale
modellene slår ikke dette ved fast0,5; GBDT-accuracy ble ikke rapportert og
gjettes ikke. Proper-score/rangering er skilt fra accuracy, ingen ny terskel valgt.
Naive, forhåndsfaste causal-ranks er også COMPLETE/FINAL uten fit: sisteM5-retur
AUC0,51321 og lukketH1EMA20-helning0,50927. Eksakt F32 fysisk-nullgrense;
26 M5-kjente null/kvantiseringsties blir UNKNOWN i signkontrollen, inkludert i AUC.

Punkt12 past-only AE er faktisk trent:70579 rader/442106856 genuine koordinater,
1472updates/2pass; MSE0,411371570→0,320281274→0,299843200. Ingen futureY,
SCORE, norm/priorfit eller native gather. Den fryste SIDE-proben ovenfor bruker
egen ferdig AE-encoder, ny head og encoderhash/gradient0 gjennom hele kjøringen.
Ekstra pretraining og bottleneck gjør dette ingen lik-compute/arkitekturkonkurranse.
Representasjonsverdi er målt, men svak retning/økonomiskedge er fortsatt ubevist.

Punkt9 shared-encoder-gradient er COMPLETE/FINAL: fryst SURV-SCI,2forwards/
4autograd,0updates/statfit. Fast første96 har17 H1q90SIDE-ledd/5760trajectories;
SIDE-vekt0,00295139, encoder-L2 SIDE0,0019495 mot full0,8170034 og cosine−0,322124.
Hale19 har0SIDE og UNKNOWN, ingen reselect. Dette er lokal faktisk oppgavekonflikt,
ikke historisk konflikt-/klippfrekvens eller hel-FIT-påstand. Alle state/RNG-bookends bestod.

Øvrige punkter har genuine lukkede målinger og typedrefs i policy:
- RAW/EVENTS:354550 unike issues/991230 logiske rader, egne FIT-nivåer og sanne
  modenhets-/sensurmasker for alle fem TF. Original statefasit er bevart.
- MBA: ekte ask/bid-OHLC-bounds for alle354550 issues, støtten matcherMID.
  Marks/MFE er ikke fills. Fees/finansiering/slippage/latens/likviditet/impact/
  fill_probability og intrabarrekkefølge er UNKNOWN; ingen netto-PnL hevdes.
- Fordeling:70881issues,2126430 q-nabosammenligninger,0q-/mean-geometribrudd.
  Headspesifikke kjente utfall er ingen kvalifisert ubetinget CDF.
- Episode:12275 komplette close-legs (M5/M15/H1/H4/D1=7766/3452/954/100/3),
 1889andrefragmenter/219gapresets. Lineær fastp>=0,5 fanget0, ingen tålmodighetsbevis.
- Fullnative F4 B1:50forwards/1autograd,88/88 ruter,49/49 endrede armer,
 1795/1877 koordinater nonzero.75zero er aliases,7kategorier, ingen bevist deadcode.
 NativeD1 har4/4 avledninger i kontekst/sekvens. Original FAILED beholdes; separat
 metadata-recovery kvalifiserer Torch-virtuelle filer. Ingen native probe ble gjentatt.
- Frosne C/O/cal/pool: originale profil-SHA reprodusert, år/måned/session/ownFIT-
 volatilitet og feiloverlapp målt uten refit/valg. Ingen stabil profildominans.
- Historisk daglig OANDA-kalender er ukvalifisert; ikke imputer markedsstenging.
 GC26måneders-MBP/57eksterne makrofelt er ikke aktive; asof/vintage/dekning
 begrenser integrasjon. Alle genuine nativefelt bevares; TEST fra juli2026 forseglet.

LightGBM én conditionalSIDE-head er også COMPLETE/FINAL: én fersk64-tree-fit,
FIT-AUC0,944635/NLL0,472396 mot SCORE-AUC0,516924/NLL0,705429, Brier0,255754.
SCORE-prior-NLL0,693472/Brier0,250162 er bedre. Dette viser stor FIT-kapasitet
og svak senere generalisering, ikke en vinner.124,558s/peak9,243GB under12G-cap,
0Torch/norm/prior/statfit/nativegather. Alle6264genuine inputs og fulle akser beholdt;
SCOREdata først dekodet etter64fit. Ingen videre trær, epoker, terskler eller folds valgt.

Teknisk LGBM-rettelse er målt og avsluttet: installed-resource-import ble isolert
uten modeller/data, fire faktiske ressurser bundet, ingen bred venv-exception.
Opprinnelig whole-dump-SHA endret intern diagnostikkpresisjon ved serialisering;
rawprediksjonene var bitlike. En split_gain-F32-hypotese ble testet og avkreftet.
Ny WARM002 beviser to stabile offentlige lagringsrunder, uendret eksakt prediktiv
trestruktur/leafverdier/terskler og raw-query-SHA; hele canonical dumpen hashes.
Diagnostiske metadataavvik holdes separat. COLD003 bestod eksakt neste tre/rawSHA
fra stoppet WARM002 i ny prosess. Kun COLD beholder324MB ekte aktive F32-rader via
public construct/get_data, uten private flagg, rebin eller labelendring. Faktisk
trainhistogram/peak7,57GB kvalifiserte én fast64tree-fit; originalfeil/CP er bevart.

Alle12 forskningspunkter er målt: nytt target, excursions/quotegrenser, egne
størrelsesnivåer, første-treff/tid, episodefangst, storhendelser, separate sider,
fem matchede modeller/to naive referanser, læring/lokal gradient, faktisk native
feature/TF-konsum, C/O-stabilitet og lært past-only representasjon/kildemuligheter.
Ingen flere kjøringer gjenstår i denne pakken. Ingen automatisk F1–F4-retrening,
ingen gamle engangsplaner relanseres. Ny forskning må avgrenses i en ny konkret
plan med samme TEST-segl og ekte kilder. Utfalls-/kostnads-/kalenderusikkerhet
over er beholdt, og prosjektets handelsedge er fortsatt ikke dokumentert.

Ingen live/paper, Entry/Exit, broker/ordre/spending/promotion. Originale feil,
checkpoints og SOURCE/FINAL-kvitteringer er bevart. NN-cachefeil ble målt uten
modell/data (62 originale .pyc-denials→0 med egen cacheprefix); guardcallbacksmoke bestod.
Én SCI-plan feilet før0forward/0fit på supervisorens unødvendige WARM-checkpointinput;
minstekorreksjonen fjernet inputtet og egen ny plan fullførte, uten kilde-/matteendring.

Fullført og forbrukt; ingen av engangsplanene skal relanseres:
- QUALIFICATION001: 1536 logiske /1248 unike native queries på alle åtte
  FIT/SCORE-grupper med egne cutoffs; 7,853s totalt. Separat SOURCE/FINAL verifisert.
- RAW001: 354550 unike issues fra 991230 logiske rader; 207,275s råberegning /
  227,313s hele jobben. Fire egne FIT-nivåpopulasjoner, ingen modell-/inputnorm-
  eller priorfit. Alle 40 nivåer per fold har støtte. Separat FINAL verifisert.
- EVENTS_PROBE001: 1536 logiske queries; 0,713708s projeksjon /7,636863s totalt.
  Første backupkvittering manglet planbinding. Neste metadata-plan ble korrekt
  avvist; ny fysisk FINAL_V002 bestod. Originalene er bevart, datajobben ble
  ikke relansert. Probe/RAW-gatene er lukket og konsumert.
- EVENTS001: alle åtte egne FIT/SCORE-populasjoner, 991230 logiske /354550 unike
  issues; 516,272s innen målt budsjett 1361s. Ingen regather, nivårefit, modell-,
  inputnorm- eller priorfit. Alle source/policy/input-bookends bestod, IO-vakt0.
  Alle fem TF har 35 regresjons- og40 separate UP/DOWN-eventakser med sanne
  masker. Genererte NPZ: 4316927738 bytes. Fysisk FINAL: 977252662 bytes,
  F_FULLFSYNC og uavhengig medlemsreadback. Typedrefs står i policy.

Målt datagrense: full prisbane M5/M15/H1/H4/D1 har støtte
353230/351107/341589/303767/67930 av354550 issues. D1-terminal er kjent for
281482. D1-fullpath ligger bare torsdag4642/fredag63288; terminal fredag0.
Nivåene er positive-komplette FIT-referanser, ikke ubetingede markedskvartiler.
Kjent-utfall-BCE er dermed en betinget referanse, ikke ubetinget storbevegelses-P.
Alle TF og UNKNOWN-masker beholdes; ingen gapfylling eller TF-fjerning.

Kalender-QA bekrefter OANDA Practice v20 native MBA. Den bundne repo-kontrakten
utelukker bare fredag17–søndag18 i America/New_York. Dagens offisielle økter
støtter en daglig stengningshypotese, men historisk autoritet for2021–25,
riktig divisjon, effective dates og helligdager mangler. APIcomplete=true er
ikke bevis for gapfri dekning. Ingen utelatt daily-kontrakt/sourcebug ble funnet
i de eksakte eierne. Øvrige hull forblir UNKNOWN. Den nye OANDA-auditen binder
kilder og grenser og bevarer ett mislykket NPZ-tekstleseforsøk uten arraydekoding
eller avledninger. Dette endret ingen data, kilde eller labels.

Gen3 source qualification binder222 eiere og346 unike scopedcases med
uttrykkelig gjenbruk. 150 aktuelle cases ble kjørt:149PASS/1FAIL. En ekte
planbuilder-feil la til egen framtidig completion før inputlikheten ble sjekket.
Én linje ble flyttet; alle tre berørte cases bestod, fixture og krav uendret.
Syntaks, stale-path-scan og diffcheck bestod. Ingen ny fullsuite eller edgepåstand.
Kildecommit88e826e83 er pushet. SRC/RAW/Events-kvitteringer er immutable.

Klare komponenter: sensurbevisst first-hit/composite-likelihood med immutable
B96-ledgerbatcher; hele close-bekreftede forløp; past-only AE/frossen probe;
matchede feature/INITIAL/WARM/COLD/scientific-ruter for lineær/TCN/patch.
F32-views gjenbruker eksakt egen normalisering, ekte kategorier og både fysisk/
arraySHA. Native IO-vakt installeres før CLI-modelimports. Parentartefakters
fysiske FINAL-medlemskap kontrolleres. Dette var kildekvalifisering før de nå gjennomførte
modellforsøkene øverst.

F1 PROBE001 er COMPLETE/forbrukt med fysisk FINAL:384 genuine rader,
3,285s inputarbeid; lineær/TCN/patch-forward0,030/0,036/0,012s. Peak RSS2,51GB,
0 modellfit/updates, én egen statistikkpassasje. Dette er ikke hel-FIT INITIAL.
F1 FEATURES001 er COMPLETE/forbrukt med fysisk FINAL: alle70579 FIT +70881
SCORE-rader, full F32view/ekte kategorier og arraySHA.1232,553s viewarbeid /
1260,890s totalt, peak RSS2,987GB,0 nyinputnorm/modellfit/updates.
20-minutterskontroll: stabil éntrådsdrift, cgrouppeak2,75GB,0 grense/OOMevents.
Fysisk FINAL1032965524bytes er readback-/F_FULLFSYNC-verifisert. Dette
mellomlageret skal gjenbrukes; ingen ny gather på hver modellpassasje.

Gen4 er kilde-/fokuskvalifisert: bundle230 eiere, hver ny worker-scopedplan226
(222 uendrede gamle +nyroot/test +valgtworker/test). Gamle NEW_SOURCES og
alle222 kilde-SHAer er byteuendret.94 nye cases er dekket:93PASS/1FAIL først.
Feilen var en faktisk mutable-ref-alias i SURVpreparedidentity; deepcopy før
forsegling rettet det uten matematikkendring, ogalle6SURVcases bestod etterpå.
Root/REP inputprojeksjon, separate steptider ogEPfelt/rulebinding ble kontrollert.
Ekte metadata-smoke forAE/SURV/EPprober bestod med0payload/CLAIM/modeller og
IO-vakt0; énPath-vs-typedref-feil i første smoke ble rettet ogkvittering bevart.
SOURCE_QUALIFICATION004 binder440 unike scopedcases med eksplisitt gjenbruk;
ingen ny fullsuite. De senere vitenskapelige fitene er målt og oppsummert øverst.

Aktuell neste handling står øverst og i policy; komponentkvalifisering alene
fullfører ingen lærings-/edgepåstand. Originalene og alle engangsporter bevares.

Følgende beskriver den avsluttede F2–F4-kampanjen:
Alle forespurte F2–F4-jobber er fullført. Ingen aktiv CURRENT-modelljobb;
alle seks globale NN-flagg er false. Alle brukte engangsporter er lukket,
konsumert og har remaining_invocations=0. Ingen ny epoke/refit er admitted.
Original30-epokerskampanje er fortsatt terminal EARLY_STOP etter fem epoker.

Aktiv profil: genuine tekniske XAUUSD-features, åtte familier,
M5/M15/H1/H4/D1 og fire egne D1-pris-/volatilitetsfelt.
GC og 57 eksterne makrofelt er utsatt. M1 brukes aldri til retning.
TEST fra juli2026 er forseglet. Ingen Entry/Exit/broker/ordre/spending/promotion.

## Fullført kjøring og bevis

| Fold | Eget modent FIT | Senere SCORE | B96/pass/hale | C/O vitenskapelige updates |
|---|---|---|---|---:|
|F1|2021 /70579|2022 /70881|736 /19|2944, ferdig før denne overtakelsen|
|F2|2021–22 /141460|2023 /70684|1474 /52|5896, COMPLETE|
|F3|2021–23 /212144|2024 /71208|2210 /80|8840, COMPLETE|
|F4|2021–24 /283352|2025 /70922|2952 /56|11808, COMPLETE|

F2–F4:26544 vitenskapelige NN-updates i12 segmenter. F1–F4 samlet29488.
Tekniske WARM/COLD-updates er egne mekanikkbevis og inngår ikke i disse tallene.
F2 tok11583,768s, F3 17197,286s, F4 22930,363s vitenskapelig runtime,
uten operator/preflight/SOURCE/FINAL. Ingen generell kjøretidsgaranti følger.

Begge grener har to pass: C kronologisk; O privat PCG64seed20261130-permutasjon
av hele B96-batcher, gjentatt P||P med reell hale. Samme seed20260911,
AdamW lr/decay1e-4 og uendret modell/target/loss/recipe.
C1/O1 er ferske egne fabrikker. C2/O2 gjenopptok bare eget pass1.
Ingen tekniske eller gamle F1/F2-vekter initialiserte senere folds.

Alle fire prefixdatasett/stats/priorer/inputbindinger og åtte sertifiserte
targetprojeksjoner ble gjenbrukt; ingen ny råfeaturekopi eller normalizer/priorfit.
Egne INITIAL: F2 141460rader/553forwards/0updates,
F3 212144/829/0, F4 283352/1107/0; bitlik egen fabrikkprior.
WARM brukte96+52/80/56+96. COLD gjenopptok etter egen hale og reproducerte
neste steg med alle ti tilstandsbevis bitlike: modell/AdamW/RNG/cursor m.m.

Hver fullført jobb har eksakte tellere, seks bokstøtter, firewall0 og ingen
forbudte forsøk/TEST/M1/GC. Original SOURCE/FINAL er hash-/readback-/
F_FULLFSYNC-verifisert på separat Mac-disk.
F2 INITIAL001 ble avvist før CLAIM ved telemetritimeout; eksisterende
Windows-oppgave GX1HostTelemetryBridge ble startet på nytt, signert måling
bestod og ny INITIAL002 ble brukt. Ingen vakt ble svekket eller001 relansert.

META_FIT001: én CPUfit,35parametre,0NN på141565 F1/F2-OOF-rader2022–23.
Faktisk NLL før/etter identitet ble målt på alle5SIDE+ACT med egne masker.
Full Brier/AUC/joint/pool-FIT-profil for F1/F2 ble ikke målt og er ingen ekstra port.
META_INDEPENDENT_REVIEW_002.json presiserer dette og trekker tilbake en for bred
tidlig UNMEASURED-tolkning. Originale review001/002 er bevart.

META-modell og seal var forseglet og fysisk FINAL før alle F3/F4-CLAIM.
Alle35koeffisienter er uendret etter begge år. Ingen METAfit på2024/2025.
F4s forhåndsvalgte NN-FIT inkluderer2024; dette endrer ikke META.
F3/F4 har hver én0fit/0NN F64-readout av rawC/rawO/calibratedO/pooled.

## Målt kvalitet — ikke økonomisk edge

Alle F1–F4-grener består låst full-FIT M5 conditional SIDE:
rad-/målbarvektet NLL og Brier bedre enn egen INITIAL/prior med mer enn1e-12.
Dette dokumenterer egen fitkapasitet, ikke ferdig trening eller generalisering.

| Senere år | Rå C SIDE acc | Rå O SIDE acc | Cal/pool SIDE acc | Egen prior/alltid-UP |
|---|---:|---:|---:|---:|
|2023/F2|51,8183%|51,7344%|Ikke rapportert; året inngår senere i METAfit|Se bundet F2-score|
|2024/F3|52,0225%|52,0982%|51,6548%|51,5012%|
|2025/F4|51,7324%|52,7569%|52,6164%|52,8067%|

SIDE gjelder bare kjente sider, ikke alle issues eller treklassene samlet.
F3:46230SIDE/52837joint av71208;18371uløste.
F4:46265SIDE/52155joint av70922;18767uløste.
Ukjent er aldri fylt som FLAT.

2023: C forbedrer M5proper mot prior, O gjør ikke.
2024: rawC/rawO M5proper forbedres; cal/pool slår ikke råmodellene.
2025: rawO og cal/pool M5proper forbedres, rawC gjør ikke.
2025 cal/pool forbedrer NLL med0,0013148994/Brier0,0006563314 mot egen prior,
men hard SIDEaccuracy er svakere enn alltid-UP. RåO AUC er0,52452.
Ingen profilvinner/terskel/klassekvote/oppskrift er valgt.
Høyere TF har fortsatt svakheter; D1 FLATrecall er0 i alle F3/F4-profiler.
Alle10ACT/SIDE-hoder trenes direkte; M5_side_mean prioriterer M5SIDE,
men inkluderer5ACT+de øvrige4SIDE. D1-problemet er ikke et utrent ACT-hode.

2021–2025 er tidligere forskningseksponert TRAIN, altså intern kronologisk
utvikling; Jan–Jun2026 er gjenbrukt utviklings-VAL. Ingen urørt TEST-påstand.
Entry/Exit, ubetinget fem-TF-kvalitet, featureutility og økonomisk edge er ubevist.
Tidligere kilde-/kalender-/vintage-gap er ikke lukket av vellykket kjøring.

## Brukerens spørsmål om store bevegelser — faktisk0fitdiagnose

Brukeren02.12 ønsker å fange større nyttige bevegelser og ber om alle smarte
forslag, inkludert target/terskel/modell. Ingen ny target/terskel/modell er valgt.

OOF_MOVE_SIZE_AUDIT_001: én canonical4G/512M-jobb,5,47s,9NPZloads.
0NN/parameterupdates/fits/PT/features/TEST/labelendringer, ingenforbud.
Native firewall, source/projeksjon/akse/cutoff-SHA og før/etter-bookends bestod.
Alle fire opprinnelige profilhash og M5-metrikker ble reprodusert.
BIN-grenser er hver folds tidligere FIT-kvartiler/øvre desil, ikke valgt på senere score.
Full kurve og kumulative cuts for alle fire profiler er bevart.

| Senere år, største FIT-definerte desil | Ratio nedregrense | KjentSIDE/issues | Rå O acc | Alltid UP | AUC |
|---|---:|---:|---:|---:|---:|
|2024|1,63968 ATR|4204/6527|50,880%|51,808%|0,50393|
|2025|1,62908 ATR|4310/6514|49,768%|50,441%|0,50277|

NLL/Brier er svakere enn uendret prefixprior i denne desilen begge år.
Kalibrering/pool løser ikke retningsproblemet. HLC er observert for alle disse
issues; ukjentSIDE35,59%/33,83% er bevart.
Dette er etterfølgende realisert high–low-range, ikke fangbar gevinst,
ingen kausal størrelsesfilter/traderegel og ingen ny label.
Hevet targetterskel MED ny trening er ikke testet og kan ikke avvises herfra.

Dagens target er neste helt framtidige bars high–low >=0,5issue-kausalATR14,
med eksklusivt endpointbevis C−L vsH−C. Den er lokal statefasit,
ikke direkte signert avkastning fra issue/Entry, tidsforløp eller kostet fangst.
Loss har ingen direkte gevinststørrelses-/MAE-/nettooperand.
En høyere aktivitetsgrense endrer også SIDE/UNKNOWN-populasjonen;
gammel52% kan ikke uten videre sammenlignes med ny oppgave.

## Tolvpunktsarbeid — nå bestilt, ny fit krever kvalifisert eksakt plan

1. Bruk målt størrelse-/labeldiagnose til én falsifiserbar targetkandidat
   for nyttig nativeM5-prisbane: signert bevegelse, gunstig/ugunstig utslag
   og tid. Bevar eksisterende statefasit; aldri ommerk dens betydning i det stille.
2. Definer stor relativt til issue-kausal volatilitet og genuine kostreferanser.
   Ingen gjettet ATR/pipverdi, ingen kvote eller valgtcut fra2024/2025.
   Ny targetidentitet krever egne masker/prior/loss/score/INITIAL/cold før fit.
3. Gjenbruk eksisterende metode for senere direkte middelverdikonsistent
   Q=netto−preMAE (NATIVE_LEARNING.md1331–1358), men den er ikke implementert/
   kvalifisert som dagens nativeM5-læring. MFE/hindsight-exit er ikke realisert gevinst.
4. Kandidater: størrelsesfordeling/kvantiler, flere forhåndsbundne bevegelsesnivåer,
   konkurrerende første treff/tid med sann sensurering, separate gunstige/ugunstige
   hendelser når eksklusivSIDE er ukjent. Begge grenser i sammeM5bar gir ukjent
   rekkefølge/intervall; ingen M1, prisfylling, stop-loss eller maxholdregel innføres.
5. Mål fangst per stort forløp, ledetid, ugunstig bevegelse først, oversette
   muligheter og hele modellens avståtte populasjon, ikke bare bartreff.
6. Matchede kausale baselines: persistence, lukket-bar trend, lineær/logistisk,
   deretter liten GBDT/TCN/MLP-kontroll på samme target/inputs/split.
   Eldre Transformer/TCN-smoke på annetGC/M1grunnlag er ikke dagens sammenligning.
7. Undersøk regime/kompresjon/ekspansjon/session, prognoseavstand og unike
   målbarer. Ikke tving TF-enighet eller bruk framtidig regimesegmentering som input.
8. Revider taskstøtte/gradientkonflikt og læringskurve på samme faste populasjon
   før flere epoker/vekter/encodere. M5-prioritering/rekkefølge er allerede prøvd.
9. C/O-feiloverlapp, kronologisk kalibrering, eventuell lært SIDE-TF-kombinasjon,
   selvsupervisert past-only-representasjon og patchmodell er senere kontroller,
   ikke automatisk nye modeller. Offsetkalibrering endrer ikke SIDE-AUC.
10. GC/order-flow/ekstern makro er egne senere kvalifiserte datakandidater,
    med faktisk as-of/roll/basis/dekning. MBP-1 er ingen dypere bok; ukjent aggressor
    og gammel makrotilgjengelighet blir ikke kjent ved å legge til modellen.

Markedstilstand og modellens lærte WAIT/handlingsverdi holdes atskilt.
Ingen håndskrevet konfidens-/trendveto eller hardclassquota utenfor den ene
native beslutningsautoriteten. Ingen økonomisk tolkning av Huber/kvantil som
forventet verdi uten riktig mean-consistent target/proof.
Ingen ny stor fitserie er begrunnet av teknisk PASS alene.

## Kilde, bevis og gjenbruk

E=/home/andre2/GX1_RUNS/GX1_NATIVE_TA_OOF_PREFIX_PREPARATION_20261201_001.
Aktuelle typedrefs i NEXT_RUN_POLICY er autoritet.
F2_F4_FINAL_SUMMARY.json samler resultatene uten pooledAUC på skiftende priorer
eller profilvinner. Størrelsesaudit har egne PLAN/CLAIM/REPORT/TERMINAL/LAUNCH ogscript.
F2/F3/F4_RESULT_SUMMARY/CAPACITY_REVIEW/INDEPENDENT_MECHANICAL_REVIEW,
META_INDEPENDENT_REVIEW_002 og alle individuelle SOURCE/FINAL er bevart.

Siste NN-kildecommit f62a54e76; F2s kilde44d504c0a.
Q004 binder201NN-kildeeiere:7endrede/194uendrede, uendret numerisk NN/target/loss/recipe.
479aktuelle NN-fokustester+131handovertester bestod;585gamle uendrede PASS ble
gjenbrukt innen sitt scope, ingen ny1064test-fullsuite.
Kun testfixtures ble rettet etter to observerte fixturefeil; feilkvitteringer er bevart.
Wrapperen er byteidentisk. Reader utenfor201eiere kjenner eksakte historiske
F1/F2 og GEN4META/F3/F4/readout-terminaler, med SHA/gates/bookends og run_authority=false.

Private NN-planer inneholder fitstats/initialbiaser: bevar eksakte stier og
aldri push/slett/omdøp dem. Handover kan rapportere BLOCK_DIRTY_WORKTREE fra disse
bevisst usporede planene; det er ingen kjøreautoritet eller svekking av201kildebevis.
Bruk eksplisitte Git-stier. Kode/dokument/policy/aggregerte bevis kan pushes
til Akbakke/xauusd-ai work/gx1-current etter stående autorisasjon; aldri vekter/rådata/hemmeligheter.

Separate metadata-backuper/rapportkopier på Mac:
 /Users/andrekildalbakke/GX1_BACKUP/GX1_NATIVE_TA_OOF_PREFIX_PREPARATION_20261201_001/FINAL_REVIEW_20261202_001

## Drift

Én tung CURRENT-jobb via gx1_capped_run.sh og eksisterende vakter.
200W mål/250W nødstopp; GPU75°C/minne80°C/VRAM12GiB, CPU80°C/125W,
hostminne/commitheadroom minst8GiB. Alle grenser er bevart.
Stabil drift kontrolleres omtrent15.–30.minutt eller sjeldnere, ingen minuttpolling.
Ingen aktiv jobb står igjen. DATA/RUNS slettes bare via retention-eieren; ingen sletting gjort.
