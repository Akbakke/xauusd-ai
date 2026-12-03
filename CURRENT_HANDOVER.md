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

Status: F1_CONDITIONAL_DIRECTION_DATA_COMPLETE_MATCHED_BASELINES_PENDING.

Målet «fullfør ALLE disse12punktene» er aktivt og ikke fullført. Den gamle
F1–F4 statekampanjen er ferdig og skal aldri relanseres. Etter brukerens
presisering avgrenses nye forsøk til konkrete F1-spørsmål; ingen automatisk
F2/F3/F4-fit. current_work.twelve_point_research er eneste arbeidsstatus.
Alle seks globale NN-flagg er false og ingen tung jobb kjører ved oppdateringen.

Ny lineær F1-pilot er COMPLETE/FINAL: FIT2021/SCORE2022, to ferske pass/1472
vitenskapelige updates etter egen INITIAL/WARM/COLD. H1-q90 UP/DOWN-AUC er
0,67945/0,71115, mens enkel issue-kausal ATR14_M5/ATR14_H1 er0,72417/0,72824.
Minst ett stortH1treff: rangering0,71690 mot ATR0,74955; summen av marginal-P
er bare rankingscore, ikke P(union). Blant12874 kjente ensidigeH1treff er
UP-minus-DOWN-logit-AUC0,51616; accuracy46,947% mot alltidUP53,053%.
Dette er ikke førstetreff-side eller økonomi. ATR-kontrollen er ettersett
forklarende diagnostikk, ikke urørt bekreftelse. Alle utfall/UNKNOWN er bevart.

Frosne0fit-auditer er COMPLETE/forbrukt/fysisk FINAL-verifisert:
- Læring på samme FIT: alle35 MSE/40 NLL forbedres, median relativ gevinst
  0,5991%/0,04364%. Lineære hoder har separate parameterblokker; null kryssdotter
  beviser ingen konfliktfri delt encoder. Panelklippfaktor0,279–0,312 er ikke
  hel-fit-klippfrekvens. Ingen nye lossvekter/epoker er valgt.
- Hele SCORE2022:70881 issues,12275 komplette close-forløp; M5/M15/H1/H4/D1
  7766/3452/954/100/3.1889 øvrige fragmenter bevares;219 gap-reset per skala.
  Fast diagnostikk p>=0,5 fanger0. Dette er ingen handelsregel/tålmodighets-
  eller edgebevis. H1-assosiasjons-AUC0,72237/0,72184 er ikke P(episode).
- MBA quotegrenser:354550 issues, issuequotes alle kjent; fullpath/terminal
  matcher MID-støtte på alle fem TF.1166,731s, peak RSS636874752bytes.
  Stabil16:47-kontroll: én arbeider99,8% CPU, peakcgroup1,225GB, ingen grense/OOM.
  Ask/bid-OHLC-marks er ikke fills/netto. Fees/finansiering/slippage/latens/
  likviditet/impact/fill_probability og intrabarrekkefølge er UNKNOWN.
- Prognosekonsistens:70881 issues,30 q-nabopar/2126430 sammenligninger;
  0 q-, mean-geometri- eller truth-brudd. D1-terminal/fullpath bruker ulike
  FIT-populasjoner og har0 felles kjente SCORE-envelope-truth-rader.
  Headspesifikk known-outcome-BCE er fortsatt ingen kvalifisert ubetinget CDF.
- Gamle C/O/cal/pool: alle originale profil-SHA reprodusert; feiloverlapp,
  proper scores og år/måned/session/egenFIT-volatilitet målt uten refit/valg.
  Rå O taper mot C i alle8 M5/H1-ATR-bins i2024; vinner2/4 M5- og3/4 H1-bins
  i2025. F4 H1 Q1 har bare17 kjente SIDE-rader. Ingen stabil profilvinner.
  Volatilitetsanalysen er ettersett/deskriptiv, med uendret prior og masker.

Fullnative F4 B1-probe er målt med separat metadata-recovery. To feiljobber
stoppet før modellen: venv-kodeklassifisering og Numba-cacheprobe i kildeområdet.
Minste rettelser beholdt guards og flyttet bare runtime-cache til egen output.
Tredje jobb gjennomførte50forwards/1autograd,88/88 ruter og49/49 endrede armer,
med uendret modell/buffere/modes/grads/RNG og source/input/policy-bookends.
Deretter feilet modulfilinventering på Torch-virtuelle _ops.py/_classes.py.
Original FAILED og avbrutt inventering er bevart; metadata-recovery binder
installert Torch-kilde og fysisk FINAL. Ingen ny forward ble kjørt for recovery.
1877 rapporterte feltkoordinater er1795 nonzero/82zero;75zero er kontekstaliaser,
7 er kategorisk swing-state, ikke bevist frakobling. Native D1 har4/4 derivater
i kontekst/sekvens. Dette er lokal B1-sensitivitet, ikke unik/prediktiv verdi.

F1 SURV/AE-prober og egne hele-FIT INITIAL er COMPLETE/forbrukt/FINAL,0updates:
- SURV:70579 rader/736forwards,4218660 trajectories/108188807 risikoceller.
  Fabrikk-NLL1,56454785777 mot globalFIT-risk1,56454784607 (F32/F64-forskjell,
  ingen læring).155,684s/peak5,638GB. Én egen statistisk risikoprior og én
  ubrukt generisk identitetsstatistikkpassasje er skilt fra NN-fit.
- AE:70579 rader/442106856 koordinater, MSE0,411371570084;19,088s/peak2,447GB.
  Bare fem FIT-inputnøkler, ingen Y/SCORE/availability-arrays. Null decoder
  hevdes ikke å være FIT-mean-optimum. Læring/prognoseverdi er ubevist.
Sensuruavhengighet, ubetinget kalibrering og full felles prisbane er ubevist.

F1 førstetreff-studien er nå COMPLETE/forbrukt/FINAL etter egen WARM/COLD.
To ferske pass/1472updates forbedrer samme-FIT NLL1,56454785777→1,51834228780
→1,50866505206 (3,5718%). Alle pass har4218660 trajectories/108188807 risikoceller.
4419forwards,545,264s, peak5,445GiB; ingen tekniske vekter initialiserte fit.
Frossen SCORE-referanse003 er COMPLETE/FINAL uten fit/NN-forward: samme70881
rader/4236840 trajectories/107856080 risikoceller. Prior-NLL1,58548111005
mot modell1,54414203696 gir2,6074% lavere NLL på eksponert utviklingsår2022.
Store H1-q90 UP/DOWN: AUC0,75809/0,76402 mot kausal ATR0,72417/0,72824.
ACT første-stortreff-AUC0,78799. Men førstetreff-SIDE blant13203 kjente events
har AUC0,50750, Brier0,249287 mot prior0,250162. H4-SIDE-AUC0,50561.
Dette viser bedre hendelsesvarsling; retning/økonomiskedge er fortsatt ubevist.
To referansefeil er bevart. Minste descriptor-reparasjoner bandt fem eager-kilder
og konkret målte pytz zoneinforessurser; ingen modell/resept/tidssoneregler ble
endret og vitenskapelig fit ble ikke gjentatt. Alle engangsgater er lukket.

TCN/patch egne75head-INITIAL og GBDT to-marginal-head-INITIAL er COMPLETE/FINAL
med0updates. De trenes ikke automatisk etter dette funnet. LightGBM data/bin-
kapasitet bestod med109,253s/peak11,027GB før Boost; dette kvalifiserer ikke
trainhistogrammer/75headfit. AE har egen uendret FIT-only baseline, læring gjenstår.

Neste vedtatte, avgrensede F1-spørsmål er retning gitt faktisk første stortreff:
first_cause.H1.q90.UP_given_first_any_event fra eksisterende COMPETING-ledger.
Alle fulle populasjonsakser og sanne UNKNOWN beholdes; loss bruker bare kjent
første-side. Ingen nye cutoffs eller native featuregather. Alle6264 ekte input-
koordinater/8familier/5TF/4nativeD1 bevares med eksisterende fullFIT-normalizer.
Datajobben er COMPLETE/FINAL: FIT12927 kjente (6426UP/6501DOWN), egenFIT-prior
0,4970990949; SCORE13203 kjente (6952UP/6251DOWN), alle UNKNOWN bevart.
20,945s/peak1,687GB;0modell/NN/gather/normfit, én eksplisitt statistisk klasseprior.
Ny oppgave krever egen fersk INITIAL, teknisk WARM/COLD og eksakt engangs-
autorisasjon før eventuell fast F1-fit. Lineær/TCN/patch/GBDT-kontroll skal
avklare om den målte retningssvikten skyldes oppgaveblanding eller representasjon.
Dette er betinget SIDE, ikke P(bevegelse), urørt bekreftelse eller handelssignal.
Ingen F2/F3/F4-fit eller automatisk ny F1–F4-kampanje. Ingen fit admitted nå.

Matchede retningskontroller, delt-encoder-gradientdiagnose, lært AE/probe og
samlede12punktkonklusjoner gjenstår. Ingen modell-/terskelvinner, live/paper,
Entry/Exit, broker/ordre/spending/promotion eller økonomiskedge er kvalifisert.
GC/57eksterne makrofelt er utsatt. Alle originalkvitteringer/checkpoints bevares.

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
fysiske FINAL-medlemskap kontrolleres. Dette er testet kilde, ikke gjennomført
modellforskning.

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
ingen ny fullsuite. Nye kjøreruter er ikke gjennomførte vitenskapelige fits.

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
