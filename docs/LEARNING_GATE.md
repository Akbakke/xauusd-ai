# Læringsport for GX1

## Aktiv prognosefase

Gjeldende fase er native M5/MTF-tilstandsprognose før Entry/Exit, med den
tekniske XAUUSD-profilen valgt29.11.2026. De historiske Entry-målingene nedenfor
beholder sitt opprinnelige omfang; de er ikke den aktive profilens baseline
eller kjøreautoritet. Aktuell funksjon, exact TRAIN-plan og terminalbevis eides
av den arkiverte NEXT_RUN_POLICY.json og CURRENT_HANDOVER.md.

Aktivitet, FLAT og sertifisert side må bruke samme masker/sannsynlighet i
fasit, prior, loss og proper scores. M5-side-mean-trening har egen
objektivhash og denominator; prior/proper scoring beholder sine matchede
referansekontrakter. Ukjent side blir aldri FLAT. Sammenlign
samme kvalifiserte TRAIN-rader med egen fersk INITIAL og frossen matchet prior;
mål senere kronologisk generalisering separat. En kald teknisk replay er
mekanikkbevis. I første-treff-studien skal gjenopptakelse knyttes til
modellparets eget kontrollpunkt, AdamW-tilstand og tilfeldighetsgeneratorer.
Alltid OPP på felles retningsrader kan gi bedre samlet sannsynlighetsskår
uten at modellen skiller begge retninger ved beslutningsgrensen.

Den separate FULL_RESUME-ruten ble kvalifisert 29.11 med faktisk
SIGTERM, fysisk Windows-/WSL-omstart og identisk neste MAIN-batch på alle ti
tilstandshasher. Dette beviset gjelder et prefiks i den daværende kampanjen.
Det kvalifiserer verken første-treff-modellen, full MAIN-kjøring eller edge.
Ingen blind ekstra epoke, TEST-tilpasning, Entry/Exit eller handel følger av
teknisk klargjøring. Hele20-punktskvalifiseringen beholder sine åpne krav.

## Historisk Entry-kvalifisering

Det uavhengige Entry-målet fra 09.10 er målt før/etter 256 native optimizersteg.
NATIVE_ENTRY_OBSERVED_SMOKE_20261009_001 feilet læringsporten: alle 256 TRAIN-
og 256 CONTROL-rader gir FLAT, og CONTROL slår ikke TRAIN-konstantene.
Teknisk native/Windows-PASS åpner ingen større trening. Samlet læring,
generalisering og kostnadsjustert økonomi er ubevist. Originale targets,
outputs, checkpoints og separat ekte nullmåling er bevart.
Den separate kontrollen av steg192–256 ga bit-for-bit identisk treningstilstand
etter fysisk Windows-omstart; ingen nye unike TRAIN-rader eller CONTROL-forwards.
Begge engangstillatelsene er lukket. Resume-PASS endrer ikke læringsporten.
Nåstatus og launchomfang eies av STATUS.md, ikke historiske resultater.

## Før mer omfattende trening

1. Samme ordnede features, tidsrammer, normalisering, mål, masker, successors,
   reference-policy, cutoff og utvalg bindes før sammenligningen.
   En endret ONLINE-funksjon krever egen fersk nullstegsinitialisering;
   lik vekthash er ikke funksjonsparitet. Historiske lærere er ikke ny baseline.
2. Entry LONG/SHORT/FLAT og Exit HOLD/EXIT_NOW vurderes separat på begge sider,
   mot samme ferske initialisering og kausalt tilpassede TRAIN-konstanter.
   Rapporter MSE, sentrert feil, korrelasjon, verdi-/målfordeling og LONG−SHORT-
   kontrast. Ren biasflytting er ikke tilstandsavhengig læring.
3. Behold handlingenes fordeling, referanseverdi/regret og tidsblokk-usikkerhet.
   Alltid FLAT er ikke dokumentert selektivitet; alltid HOLD er ikke dokumentert
   tålmodighet. Entry alene består ikke samlet Entry/Exit-port. Siden 11.10.2026
   håndhever checkpoint-policyen dette ved valg: en VAL-epoke med konstant
   Entry-handling kan aldri bli beste checkpoint.
4. Skill gjenbrukt TRAIN-fit fra senere CONTROL/VAL-generaliseringsmåling.
   Reference-policyverdier og lærerestimater er ikke realisert strategiprofitt.
   Rapportér alle deklarerte perioder i faktisk gjeldende populasjon, ikke en
   tidligere recipes faste månedstall.
5. Bruk forhåndsbundne kriterier fra gjeldende design/kontrakteier.
   Ingen terskel velges etter resultatet. Effekt, baselines, variasjon og
   usikkerhet avgjør; uklart utfall er ikke PASS og åpner ingen utvidelse.

Operatørens designskifte09.10 bruker en eksplisitt Entry-only fase. Dens
fasit er observert BID/ASK-markout netto under bundet kostpolicy ved den
opprinnelige TRAIN-eide horisonten; ingen Exit-modell inngår i Entry-targetet.
Eksisterende multihorisont- og risiko-hjelpemål består. I denne fasen gjelder
de parvise læringskravene Entry LONG/SHORT og deres retningskontrast.
Exit-målinger er rapporterte diagnoser, ikke et krav om eller bevis for
Exit-læring uten Exit-optimizersteg. Større Entry-trening krever at Entry-
læring, stabilitet, usikkerhet og driftskontroller består. Dette åpner ikke
samlet Entry/Exit-port: den krever separat Exit-trening som bevarer godkjent
Entry-funksjon, og etterfølgende komplett økonomivurdering.

For v38 gjelder fryst TRAIN256 og CONTROL256, høyst4096 Entries/256 optimizersteg,
før eventuell separat, endelig budsjettregistrering. Ny målbaseline er
verifisert og den ene smoken er konsumert. Review var forhåndsbundet i
den arkiverte NEXT_RUN_POLICY.current_work.native_entry_observed_smoke_20261009 og er nå
fullført med REJECT_EXPANSION_ENTRY_LEARNING_OR_ACTION_GATE_FAILED.
LONG, SHORT og LONG-minus-SHORT må forbedre MSE og sentrert MSE mot
initial og TRAIN-konstant på begge grupper. CONTROL krever også negativ
øvre95-prosentgrense for parvis kvadratfeil-differanse under den opprinnelige
uke-bootstrapen. Ties feiler lukket; konstant handlingsvalg og manglende
usikkerhet er ikke PASS. Alle deklarerte perioder rapporteres; samlet
numerisk PASS krever fortsatt periodestabilitets- og drifts-/resume-review.
Exit-diagnoser godkjenner aldri Entry-læring eller samlet økonomi.
Ingen full epoch/full VAL eller automatisk utvidelse er åpnet.

## Generalisering og økonomi

Juni 2026 er gjenbrukt utviklings-VAL, ikke urørt holdout. TEST er forseglet.
Økonomi krever gjennomførbare bid/ask-priser, alle kostnader/finansiering,
samlet kapitalregnskap og alle valgte handler inklusive åpne posisjoner.
Lukkede vinnere alene eller en prognosefeil alene viser ikke lønnsomhet.
Langhorisontreferansen er forhåndsvalgt alltid-LONG/kjøp-og-hold.

Svakt resultat skal diagnostiseres fra bevarte mål-, gradient- og outputbevis.
Ingen blind ekstra trening, brede søk, featurekassering, fast tapsgrense eller
maksimal holdetid. Native paritets-/resume-/ytelses-/maskinvareporter består.
Syntetiske tester beviser kontrakter, aldri kvalitet på genuine markedsdata.

En særskilt forhåndsbundet resume-ekvivalenstest kan gjenskape en allerede
trent del av samme prefix i en separat sesjon, uten nye unike rader eller
CONTROL-målinger. Den sammenligner komplett tilstand med originalen og er
driftsbevis; den endrer ikke den negative læringsporten eller treningsbudsjettet
til den opprinnelige kandidaten. Bare eksakt scope i den arkiverte NEXT_RUN_POLICY.json gjaldt.

## Ny forhåndsregistrert læringsstudie

Den senere bestillingen10.10 åpner bare den separate finite studien i
configs/research/ENTRY_LEARNING_STUDY_20261010.json. Den endrer ikke smokens
REJECT eller fulltreningsporten. Liten TRAIN-memorisering er en fit-diagnose.
Den nye kurven har fersk initialbaseline, fast sluttpunkt, samme targets og
kostnader og en TRAIN-konstant fra de samme 262144 radene.

På senere CONTROL4096 er seks primære parvise sammenligninger forhåndsvalgt:
LONG/SHORT/kontrast mot initial og TRAIN-konstant. Samme ukeblokktrekk brukes
for alle seks; Bonferroni-justerte intervaller, sentrerte feil, handlinger og
alle måneder rapporteres. HGB er enkel informasjonsreferanse, ikke ny
beslutningsautoritet. Numerisk skjerm krever fortsatt periode- og driftsreview.
Bare kvalifisert Entry kan begrunne etterfølgende Entry-bevarende Exit og
komplett økonomi; manglende kriterier gir ingen forlengelse eller trading-PASS.
