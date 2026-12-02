# CURRENT HANDOVER — GX1, 02.12.2026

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

Status: FROZEN_QUOTES_DISTRIBUTION_C_O_STABILITY_MEASURED_NO_FURTHER_FIT.

Brukerbestilling 02.12: «Perfekt. Lag deg et mål og fullfør ALLE disse 12 punktene».
Ny presisering fra brukeren: ingen automatisk ny F1–F4-serie er begrunnet.
Den gamle statekampanjen er ferdig. Ny forskning avgrenses først til én F1-pilot
på allerede ferdige nye targets og F32-views. Hel-FIT lineær INITIAL er
COMPLETE/FINAL med70579rader og0updates. Deretter bestod egen WARM/COLD med
bitlikt neste steg fra en separat stoppet prosess. Én liten lineær F1-pilot er nå
COMPLETE/FINAL: to ferske pass/1472 vitenskapelige updates, FIT2021/SCORE2022.
Frosne prognoser er nå målt mot faste FIT-referanser og hele forløp;
ingen videre fit er admitted. Neste steg er kun avgrensede 0fit-auditer. Primært rapporteres
H1-q90 UP/DOWN, sekundært H4/M5 og alle faste akser uten valgt vinner. Flere
modeller/folds må begrunnes i målt pilotreadout og ressursnytte; ingen automatisk
utvidelse eller ny F2/F3/F4-fit er admitted. Alle12 punkter består som forskningsmål,
men krever ikke fire nye treningsserier. Alle seks globale NN-flagg er false.

Frossen0fit pilotreadout er nå utført på70881 SCORE2022-rader, uten nyfit,
NN-forward eller normalisering. H1-q90 UP/DOWN: modell-AUC0,67945/0,71115,
men enkel issue-kausal ATR14_M5/ATR14_H1 rangerer bedre:0,72417/0,72824.
For minst ett stortH1treff er rangering0,71690 mot ATR-ratio0,74955; summen
avmarginal-P brukes bare som rankingscore, ikke union-sannsynlighet.
Blant12874 rader med kjent ensidigH1treff er UP-minus-DOWN-logit-AUC0,51616,
diagnostisk accuracy46,947% mot alltidUP53,053%. Dette er ikke trade-/førstetreff-
sidebevis. H4tilsvarendeAUC0,52551. Alle både/neither/unknowncounts er bevart.
ATR-kontrollen ble valgt somforklarende0fit-diagnose etterpiloten, ikke som urørt
konfirmasjonstest. Bare observerte utfall er skåret; ingen økonomiskedgepåstand.
Resultatene begrunner ingen ny firefold-serie ogavviser ikke alle andre modeller.
Neste steg er årsaksdiagnose ogfangst mot enkle referanser; alle viderefitsstengt.
Typedreports og fulle faste75akser ligger i policy. De to0fit-auditene tok
2,54s og1,98s. Den vitenskapelige lineærberegningen tok44,95s; øvrig tid var
input-/sikkerhets-/backuparbeid. Ingen av de gamle F1–F4-jobbene er relansert.

Målet er aktivt. current_work.twelve_point_research er eneste status for denne
nye forskningen. Ingen videre NN-fit er admitted eller gjennomført etter F1-piloten. Statefasit,
TEST-forsegling, alle fem TF, åtte familier og originalkvitteringer bevares.
Ukjente kostnader, fyllinger og intrabarrekkefølge oppfinnes ikke.

Samme FIT-populasjon i INITIAL/pass1/pass2 viser liten faktisk læring: alle35
MSE og40 NLL forbedres; median relativ gevinst0,5991% og0,04364%.
Regresjon står for88,53–91,64% av norm² i de målte gradientpanelene;
beregnet global klippfaktor0,279–0,312 er ikke målt klippfrekvens for hele fit.
Null kryssdotter følger separate lineære headblokker og sier ikke at en delt
encoder er fri for konflikt. Ingen ny epoke/lossvekt/terskel ble valgt.

Hele SCORE2022 er nå episodebehandlet:70881 native closes, ekte kausal ATR-
paritet på alle fem TF,0NN/fit.13,50s kontekst og15,69s frossen readout.
Komplette forløp M5/M15/H1/H4/D1:7766/3452/954/100/3;1889 øvrige fragmenter
beholdes med sensurstatus.219 gap-reset per skala gjør særlig D1 begrenset.
Alle12275 komplette forløp og alle70881 prognoser inngår. Fast diagnostikk
p>=0,5 fanger0; dette er ingen handelsregel, tålmodighets- eller edgebevis.
Deskriptiv H1 UP/DOWN-assosiasjons-AUC0,72237/0,72184 er heller ikke
kalibrert P(episode), førstetreff-side eller realisert økonomi. Alle skalaer og
full rangeringskurve er bevart uten valgt terskel. Egen context/readout-probe,
full context og full readout er COMPLETE/forbrukt/fysisk FINAL-verifisert.

Nye 0fit-auditer er COMPLETE/forbrukt/fysisk FINAL-verifisert. Native MBA
quotegrenser dekker alle354550 issues; fullpath og terminal har eksakt samme
støtte som MID på alle fem TF.1166,731s totalt, peak RSS636874752bytes.
16:47-kontroll: én arbeider99,8% CPU, cgrouppeak1,225GB, ingen high/max/OOMevents.
Dette er hypotetiske ask/bid-OHLC-prismerker, ikke fyllinger eller nettoøkonomi.
Fees/finansiering/slippage/latens/likviditet/impact/fill_probability er UNKNOWN.

F1 prognosekonsistens:70881 issues,30 q-nabopar/2126430 sammenligninger,
0 brudd i q-rekkefølge, mean-geometri og originale truth-invarianter.3,692s.
D1-terminal/fullpath har ulike FIT-populasjoner og0 felles kjente SCORE-truth-
rader for envelope. Headspesifikk known-outcome-BCE er fortsatt ingen kvalifisert
ubetinget CDF; disse tekniske resultatene beviser ikke modellkvalitet/edge.

Gamle frosne C/O/cal/pool-profiler er reprodusert med alle originale array-SHA.
Feiloverlapp, proper scores og år/måned/session er målt. Ny separat0fit-audit
har fire egne FIT-ATR14-kvartilsett M5/H1, eksakte FIT/SCORE-indexjoins,
0 ATR-UNKNOWN/degenererte og uendret prefixprior. Rå O taper begge proper scores
mot C i alle8 volatilitetspartisjoner i2024; i2025 vinner O i2/4 M5- og3/4
H1-bins. F4 H1 Q1 har bare17 kjente SIDE-rader. Ingen stabil profilvinner er
påvist. Volatilitetsauditen tok27,205s,9NPZ og0fit/NN/PT/features/Torch/TEST.
Dette er ettersett deskriptiv utviklingsanalyse, ikke urørt bekreftelsestest.

Fullnative B1-konsum er ennå ikke målt. To separate jobber stoppet før modell,
features eller forwards; begge er lukket/forbrukt/FINAL og bookends bestod.
Første jobb avdekket at bibliotekskode under .venv ble feilklassifisert som
prosjektkilde; dette er rettet uten å åpne datalesing eller skriving. Neste jobb
ble korrekt stoppet da Numba ville prøve å skrive cache i kildeområdets
__pycache__. Minste ferdige repair flytter bare denne jobbens NUMBA_CACHE_DIR
til fersk egen output/_numba_cache. Alle guards, første SCORErad, CP, kontrakter
og modell er bevart. Ingen av de to feilplanene skal relanseres.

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

Neste steg er fersk0fit native B1-repair og deretter egne F1 SURV-kapasitets-
og AE FIT-only withholding-prober med0NN-fit. SURV regner én egen statistisk
FIT-risikoprior, tydelig skilt fra modellfit. Ingen ny vitenskapelig fit eller
F2/F3/F4-utvidelse er admitted. GBDT/andre matchede kontroller, ekte SURV/AE-
læring og samlede forskningskonklusjoner gjenstår. AE får kun egne FIT-inputs,
ingen framtidige target-/availability-/outcomemask-arrays. Enhver senere fit
må ha konkret målt begrunnelse, fersk kvalifisert plan, fysisk SOURCE og eksakt
engangsadmisjon. Ingen modell, nivå, cut eller profil er valgt som vinner.
Alle seks globale NN-flagg er false; ingen aktiv tung CURRENT-jobb ved denne
oppdateringen. Målet med alle12punkter er fortsatt aktivt.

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
