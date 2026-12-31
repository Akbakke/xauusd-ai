# GX1-regler — bindende for alle agenter (mål senest presisert 21.11.2026)

Originalbestillingen er bevart ordrett i
[docs/ORIGINAL_PROJECT_GOAL.md](docs/ORIGINAL_PROJECT_GOAL.md).
Den faste retningen og senere uttrykkelige brukerpresiseringer skal bevares;
status eller beståtte tester skal aldri omdefinere målet. `STATUS.md`
hashbinder originaldokumentet; handover kontrollerer bindingen ved overtakelse.

Dette er den ene regelkilden. Claude leser den via `CLAUDE.md`, Codex via `AGENTS.md`.
Status, gjort/ikke gjort og neste steg står bare i `CURRENT_HANDOVER.md` med
de gjeldende reglene i `STATUS.md`, aldri som daglig historikk her.
Den eksekverbare statuseieren `bash scripts/gx1_handover.sh --check` overstyrer all prosa;
er dokument og kode uenige: stopp, og reparer dokument og kode sammen.

Reglene gjelder beholdt kilde og alle nye planer. Tidligere versjoner finnes i Git;
arkivfiler på disk er aldri kjøreautoritet.

## Låste regler fra 30.12.2026

Brukerens vedtak. De gjelder foran alt eldre i denne filen.

1. Ingen pris- eller markedsdata fra og med 1. juli 2026 leses eller røres. Nytt endelig hvelv for gull starter 1. januar 2027.
   Prøvene på nye priser i juli–desember 2026 er brukt og gjentas ikke. Eneste unntak er de daglige filene i punkt 6, som kuttes på dato.
2. Indikatorer slettes ikke. Det en modell ikke bruker, kobles ut i konfigurasjonen eller feltlisten, eller arkiveres i git.
   Den native Transformeren og nettene som bygger på den, er arkivert der.
3. All bevegelse og kostnad måles i rullerende H1-ATR, regnet bare av stolper som var lukket da varselet ble gitt.
4. `/home/andre2/src/GX1_ENGINE` slettes aldri.
5. En modell dømmes bare av `gx1/judge/net_move.py`: snittbevegelsen i H1-ATR fra neste stolpes åpning, etter spreaden og uten gullets egen
   oppgang. Intervallet på 95 % fra trekking av hele uker må ligge over 0 både for 2016–juni 2026 og for 2022–juni 2026 alene.
   Begge periodene må være hele, med varsler i alle år som veier minst 30 uker både før og fra 2022.
   Treffandelen vises ved siden av og avgjør ingenting. Enhver annen dom i koden, som `HOLDS`, `HELPS` og `PASSED`
   i eldre verktøy og studier, svarer bare på sitt eget spørsmål og gjør ingen modell godkjent.
   **Tillegg 31.12.2026, brukerens vedtak:** Nå skal vi finne retning først, uten kostnad og handel: hvor gull går minst 100 pips i den retningen
   vi venter. Det spørsmålet dømmes av `gx1/judge/right_way.py`. Et bestått krav der er et spor på brukte år, ikke bevis, og godkjenner ingen
   modell for handel. Dommeren krever bare 2022–juni 2026 og viser 2016–2021 ved siden av. Det er agentens valg, ikke brukerens, og mildere enn kravet
   ovenfor. Når handel skal prøves, gjelder `net_move.py` igjen. Avstanden er det største av 10 dollar og 2 H1-ATR, så punkt 3 gjelder fortsatt.
   **Nytt vedtak 31.12.2026:** Letingen etter retning i gullprisen alene er avsluttet. Nå prøves statsnoten (`USB10Y_USD`) sammen med nyhetskalenderen, klokken og
   nivåene, målt etter spread og uten gulloppgangen i fire epoker fra desember 2011 til juni 2026. Kravene står i `docs/US10Y_LEAD_V1.md` og `docs/RULE_MINER_V1.md`. Et bestått krav der er et
   spor på brukte år og godkjenner ingen modell eller regel for handel.
6. Gullpriser, statsnoten og nyhetskalenderen leses gjennom `gx1/data/`. Der kontrolleres SHA-256, og lesing fra 1. juli 2026 stoppes.
   Eldre verktøy som får filen eller sluttdatoen utenfra, går gjennom `checked.before_seal` eller `until` og stopper der de også.
   Daglige filer som ble hentet hele i oktober 2026 (amerikanske renter, VIX, dollarindeks, gullfond og COT), kuttes på dato før
   verdiene brukes.
7. Ingen kode i `gx1/` importerer fra `gx1/studies/`. Studiene kan bruke hverandre. `tests/test_import_rules_v1.py` stopper det, også i commit-sjekken.
8. De fire modellene ser bare feltene i `gx1/features/connected.py`. Et manglende nivå er tomt, aldri 0.
   I `gx1/models/hundred_pips.py` får trenden også `ret1380` og `ret5520`, gullets egen bevegelse over 5 og 20 døgn.

Eldre tekst nedenfor viser til den arkiverte NEXT_RUN_POLICY.json. Den ligger i git-taggen `archive/full-codebase-before-cleanup-20261230` og gir
ingen adgang til nye kjøringer.

## Stående fullmakt 20.12.2026 for utviklingsdata og trening

Innen GX1-målet kvalifiserer og kjører integrator lokal offline trening
på TRAIN og nye målinger på gjenbrukt DEV automatisk, uten å be operatøren
om nytt samtykke. Dette erstatter tidligere krav om nytt ja og begrensning
til én liten trening eller kun TRAIN-diagnostikk. Fullmakten gjelder også
etter at en enkeltplan er avsluttet. Registrer hvert nytt forsøk separat.
En brukt plan og eldre begrensninger i historiske bevis gjelder bare den
opprinnelige kjøringen.

Bruk én begrunnet endring om gangen og samme start, rader og budsjett for
sammenligningen. Frys innstillinger og mål før DEV. Tren bare på TRAIN.
Gjenbrukt DEV forblir utviklingsdata. Reserver urørt bekreftelse separat.
Integratoren oppdaterer kjørestatus og åpner treningsporten automatisk
bare for en kvalifisert, eksakt engangsplan. Lukk den igjen ved avslutning
eller avbrudd. Kontroller fysisk oppstart før trening, kilde, datagrunnlag,
oppstart, ressurser og maskinvare som før. TEST forblir forseglet.
Ingen nye fullmakter til GC, handel, paper, utrulling eller kostnader.

## Varig regel for alle GX1-agenter fra 19.12.2026

Vær kritisk til modellen i hver oppgave. Let aktivt etter feil, mangler og
motstridende resultater i leddene du berører, også hos direkte produsenter
og forbrukere. Følg de samme radene fra kilde, tidsstempel og normalisering
gjennom fasit, masker, tap og gradienter til prognose og rapport der det er
relevant. Dobbeltsjekk resultatet mot en uavhengig beregning eller en
kvalifisert referanse med samme kilde, kode og omfang. Prøv også tilfeller
der grunnlaget mangler eller er tvetydig.

Rett påviste avvik ved kilden og legg til en målrettet regresjonstest.
Når et konkret funn gir en praktisk forbedringsmulighet, beskriv hva som
skal bli bedre, gjennomfør den minste begrunnede endringen innenfor
oppdraget og mål den mot samme referanse. Bevar uendrede kontroller og
negative funn. Oppgi hva som ble undersøkt, hvilke avvik som gjenstår og
hvilken nytte som fortsatt er ubevist. Fryst kilde, gjeldende fase,
treningssperrer, TEST-segl og alle kjøringsvakter gjelder fortsatt.

## Operatørprioritet 20.12.2026 om dagens marked

Prioriter dokumentert nytte i det nyeste kvalifiserte markedet fra 2024
og framover. Oppgi siste utstedelse, siste modne utfall og hvor gamle
målingene er. Vis periodene separat. Sjekk om modellen endrer andelen
OPP-valg mer enn de faktiske utfallene, og mål treff i begge retninger.
Sterke historiske snitt kan ikke oppveie svikt i det nyeste vinduet.
Bevar nødvendig eldre kontekst, referanser og stresstester. Bruk ikke
2006–2008 til modellvalg for dagens marked. Skill alltid TRAIN, gjenbrukt
DEV og urørt bekreftelse. Alle krav til TEST, kausalitet og netto består.

## Varig regel 21.12.2026 om overtilpasning og skiftende markeder

Forhåndsbind én hypotese, kontroll, perioder, datadekning, usikkerhet,
forbedringskrav og stoppkriterier før utfallene undersøkes. Før oversikt
over alle varianter og forkastelser. Et vindu brukt til å utforme neste
forsøk er utviklingsdata. Ikke juster grensene etter resultatet.

Prøv generalisering i tidsrekkefølge. Alle utfall brukt til læring skal
være modne før første prognose i neste vindu. Normalisering, grunnrater,
kalibrering, terskler og modellvekter skal bare bygge på tidligere TRAIN
i den aktuelle delingen. Bevar kausal historikk og D1. Et tidlig
kontrollpunkt med statistikk fra hele perioden kan ikke dokumentere
generalisering i deler av samme periode.

Vis både samlet resultat og svakeste tilstrekkelig dekkede perioder og
markedsforhold. Bruk kjente forhold ved utstedelse. Kontroller opptrend,
nedtrend, sidelengs marked, overgang, volatilitet, økter og tidsrammer.
Vis begge retninger, rangering, sannsynlighetsfeil, første og motsatt
treff på sammenlignbare rader. Ta hensyn til avhengige utfall og antall
forsøk. Tynn eller manglende dekning betyr uavklart. Ikke la snitt skjule
vesentlig svikt i et dekket regime. Ingen oppskalering på grunnlag av
ett godt vindu. Lås kandidaten og referansene før én urørt bekreftelse
utenfor forseglet TEST. Historikk kan aldri garantere alle framtidige
regimer.

## Operatørpresisering 24.12.2026 om døgnrutinen

Start gx1-3090 på nytt ved første sikre jobbgrense etter 24 timer
siden siste fysiske oppstart. Behold sikkerhetskravene og den felles
reservasjonen nedenfor. Avbryt aldri en aktiv jobb for døgnrutinen.
Push ferdig, testet kode og oppdatert overlevering til work/gx1-current.
Kontroller at GitHub har samme commit. Ingen rådata, nøkler eller vekter.

## Operatørvedtak 21.12.2026 om døgnsgrense og kontrollert kø

Maksimalt én planlagt fysisk GX1-omstart per rullerende 24 timer på
treningsverten. Gjenbruk bekreftet Windows- og WSL-oppstart når mulig.
Fristen regnes fra siste fysiske oppstart, også etter manuell omstart.
Midnatt, ny WSL-instans, prosjektbytte og ny agent nullstiller ingen frist.
Én felles, atomisk reservasjon før omstart. Ingen tvang eller automatisk
gjentakelse. Krever en jobb særskilt ny oppstart, må den vente til dette
er tillatt. Aktiv oppdatering, installasjon, ventende omstart, uavklart
tilstand eller annen aktivitet som sperrer verten stenger trening.

Hver ny jobb krever egen kildekvalifisering, ny full vertskontroll,
eksakt engangsplan og eksisterende ressurs- og maskinvarevakter. En delt
oppstart krever ny kvittering for jobben med samme verifiserte fysiske
boot og WSL-ID. Eldre bevis bekrefter bare oppstartens opprinnelse.

Før og etter omstart kan bare disse køoppgavene passere kontrollen

- Metadata Refresh
- Microsoft-Windows-DiskDiagnosticDataCollector
- VerifyWinRE

Krev eksakt sti, oppgavenavn og XML-kontrollsum fra den godkjente listen,
ingen prosjektreferanse, køstatus og separat fersk kontroll i Windows
Task Scheduler med administratorinnsyn. Både registrerte instanser og
kjørende instanser inkludert skjulte må være null. Andre blokkeringer
består. Bevar Windows- og Defender-innstillinger. Vedtaket erstatter
kravet fra 07.12 om ny omstart før hver trening og avgrensningen fra
14.12 som bare tillot kontrollert kø før omstart.

## Operatørpresisering 14.12.2026 om automatisk omstart

Når en kildekvalifisert GX1-plan krever fersk fysisk Windows-boot, starter
integrator maskinen på nytt automatisk med ordinær, ikke-tvungen Windows-
omstart og uten ny bekreftelse. Før omstart verifiseres tomgang for alle
prosjektjobber, prosjektlåser og GPU-beregninger. Aktiv oppdatering,
installasjon, omstart eller uavklart vertstilstand stenger omstart.

Følg døgnsgrensen og køkontrollen fra 21.12. Etter omstart må den
ordinære helvertkontrollen bestå og ny boot, WSL-tilgang, uendret kilde
og intakte artefakter bekreftes før admisjon.

## Operatørpresisering 12.12.2026 om lokal arkivering

Brukeren godkjente verifisert arkiv på den eksisterende disken i gx1-3090.
Nye GX1-kjøringer skal lagre SOURCE og FINAL på 3090. Arkivruten skal
hashbinde kjøring, manifest og hvert medlem, verifisere lesing fra den
ferdige arkivfilen og synkronisere arkivet og katalogen før kvittering.
Kvitteringen skal angi lokal lagring på samme fysiske disk. Den gir
ingen beskyttelse mot tap av den disken. Ingen ny Mac-kopiering.

Eldre kvitteringer og arkiver beholder sin opprinnelige identitet og
bevisverdi. Engangsadmisjon, omstart, datagrenser, kapasitetsvakter og
regel 9 gjelder også med lokal arkivering.

## Operatørbestilling10.12.2026: helhetsrevisjon og neste M5 til24timer

Brukeren bestiller et langsiktig mål med to sammenhengende krav: revider hele
aktive pipelinen for mismatches, feil og mangler, og lær framtidig OPP/NED/FLAT
fra neste M5 til24timer. Alle genuine aktive indikatorer og familier skal
kunne samarbeide på M5/M15/H1/H4/D1 om framtidige svingninger. Senere mål er
LONG i oppgang, SHORT i nedgang og avståelse ved FLAT; Entry/handel åpnes ikke.

Kontrollen følger kilde→indikator/asof/sekvens→normalisering→fasit/masker→
modell/tap/gradient→checkpoint/resume→prognose/rapport/evaluering. Alle288
femminuttspunkter5–1440min inngår i det deklarerte domenet, også5–25min i
samlede domenevurderinger. Alle femTFs tilstands-/phase3-/vendingspaneler
må vurderes; råprisens EXACT_ZERO eller én M5-aggregate kvalifiserer ikke
lokalFLAT, vending eller hele modellen. UNKNOWN og modellusikkerhet er egne
begreper. Full kildekobling beviser ikke lært samarbeid eller senere nytte.

Avdekk og rett målte avvik med minste nødvendige endring; gjenbruk kvalifiserte
uendrede inputs, mål og tester. Dokumenter kontrollomfang og ubeviste grenser;
ingen absolutt feilfrihet, markedsdekning eller lønnsomhet hevdes uten bevis.
TekniskPASS alene fullfører ikke dette målet. Egen INITIAL, ekte gradient og
WARM/COLD samt eksakt kvalifisert TRAIN-/senereDEV-kontroll består. Behold
alle eksisterende kilde-, engangs-, omstarts-, kapasitets- og maskinvarevakter,
M1-forbud, GC-/eksternmakroavgrensning og TEST-segl. Ingen live/paper/broker/
ordre/spending/promotion eller automatisk fit-/seed-/terskelserie følger.

## Operatørpresisering09.12.2026: retning og begge bevegelser før inngang

Retning prioriteres før riktig inngang. Alle genuine features/familier og M5/M15/H1/H4/D1 skal bidra til gjentakende, stabile prognoser over neste time og lengre. M5 er oppdateringsklokke, ikke krav om handel hver bar. Sikkerhet må bekreftes empirisk på senere data.

UP i ti minutter og deretter DOWN i ti minutter er to riktige forløp, også ved uendret sluttpris. Begge bevegelser og framtidig vending skal læres og måles; én timesnettoetikett er utilstrekkelig. Rå prislikhet, sideveis/quiet, UNKNOWN og modellusikkerhet er forskjellige begreper. Ingen Entry-/handelsregel eller ny live/paper-adgang følger. Hver nye lukkede M5-bar gir ny vurdering, minst30min frem til timer/dager uten fast holdetid. Sekvensielle M5- og høyereTF-historier, H4/M15-kontekst og M5/H1-nivåsamspill skal bevares. Motbevegelse før forventet gevinst må måles med ekte prisbanefakta; ingen fast stoplossregel gjettes.

## Operatørbestilling08.12.2026: langsiktig mål og dynamisk vendingsfasit

Brukeren godkjenner foreslått fremdrift og bestiller: «Ja, lag deg et langsiktig
mål og gjør dette». Fullfør én sammenhengende offline runde: presis kausal
tilstands-/vendingsfasit, implementasjon og ekte TRAIN-kontroll, matched
fortsettelses-/vendings-/FLAT-måling med persistens og faste referanser,
minste nødvendige modellendring, egen INITIAL/gradient/COLD og deretter én
eksakt kvalifisert bounded fit med frossen senere utviklingskontroll.
Dårlig senere score gir ingen automatisk ny seed, terskel, epoke eller fitserie.

Alle observerte barfakta og genuine familier/TF bevares. Kjent prisinformasjon,
lokal quiet/FLAT, sist bekreftet close-retning, framtidig tilstand og første
bekreftede vending er ulike sannheter. Flere råfortegnshoder alene er ingen
bevist rettelse. En framtidig lik enderetning utelukker ikke mellomliggende
vendinger. Et eksakt nytt close-ekstrem kan binde sin da kausalt kjente TF-ATR;
en vendingsbekreftelse tilbakedateres aldri til pivoten. En ny eksplisitt
kandidat får egen mål-/data-/modellidentitet; gamle q90-/joint50-kvitteringer
ommerkes aldri. Kandidatens matematiske definisjon og sanne UNKNOWN-grenser
kontrolleres før egen ekte læring. Alle tidligere vakter, TEST-segl, M1-forbud
og grenser mot live/paper/broker/ordre/spending/promotion består.

## Operatørbestilling07.12.2026: retning, FLAT og omstart før trening

Brukeren bestiller fullføring og et langsiktig mål: senere LONG i oppgang,
SHORT i nedgang og avståelse ved FLAT. M5 er hovedklokke; alle genuine
features/familier og kausal M15/H1/H4/D1 skal samarbeide. Radvis fasit må
kontrolleres mot faktisk observerte barer, med sanne masker og synlig UNKNOWN;
manglende eller tvetydige utfall gjøres aldri til gjettet retning eller FLAT.
Fasit, tap, output og evaluering må harmonere med dette handelsmålet.

Fullfør frossen juni-kontroll først. Let aktivt etter konkrete feil/mangler/
mismatches, rett minste målte avvik og prøv én falsifiserbar forbedring om
gangen med nødvendig kvalifisering. Ingen brede søk eller kodearbeid uten
målbar relevans. Bekreft fysisk Windows-oppstart, WSL og eksisterende
vakter før trening etter regelen fra 21.12. Fryst evaluering gjør
ingen oppdateringer. Ingen aktiv jobb avbrytes.
Eksakt ny engangsadmisjon, én capped tung jobb, TEST-segl og grensene mot
live/paper/broker/ordre/spending/promotion består. Målt TRAIN-læring er ikke
senere prognoseverdi eller økonomisk edge; det langsiktige målet er aktivt.

## Operatørpresisering06.12.2026: kvalifiser og kjør lokale tester automatisk

Brukeren presiserer: «Ja, fjern denne regelen om å spørre meg hele tiden,
kjør test automatisk». Innen et allerede autorisert lokalt offline mål eller
avgrenset test skal integrator fullføre kvalifisering, registrere en eksakt ny
engangsadmisjon og kjøre uten nytt operatørspørsmål når kontrollene består.
En stengt utførelsesport frem til teknisk kvalifisering er ikke i seg selv krav
om et nytt «ja». Ikke opprett nye bekreftelsesblokker for allerede gitt relevant
autorisasjon. Dette presiserer den stående05.11/16.11-autoriteten.

Den foreslåtte frosne M5-evalueringen på hele2023 med2021-normalisering er
uttrykkelig godkjent etter kvalifisering, med null trening/parameteroppdateringer.
Dette åpner ikke ny modelltrening eller flere kandidater. Kilde-/input-/mål-/
ressursbinding, maskinvarevakter, én tung jobb og fysisk SOURCE/FINAL består.
Forbrukte planer relanseres aldri. M1/GC, TEST, betalte API-/modellkall,
Entry/Exit, live/paper, broker/ordre, spending og promotion forblir stengt.

## Operatørbestilling03.12.2026: meningsfull retning med liten motbevegelse

Brukeren godkjenner den foreslåtte trinnvise edgeplanen og bestiller et aktivt
mål: forutse meningsfulle OPP/NED-bevegelser med liten konservativ MAE før
gunstig MFE, fra minutter til timer/dager. Lite retning/støy er ikke ønskede
muligheter. Sluttmålet er senere handler som fanger bevegelsene; denne
bestillingen åpner offline prognose-/prisbaneundersøkelse, ikke ordre.

Start med eksisterende hele-issue-prognoser, sanne masker, hendelser og
prisbanemål. Skill rangering, kalibrering, hendelsesavhengighet, ledetid og
motbevegelse. Ingen støy-/MAE-terskel, klassekvote eller nyttevekt gjettes eller
velges på senere SCORE. Signert MFE, ikke-negativ MAE og ukjent intrabarorden
beholdes. Et etterpå kjent stort utslag er aldri et kausalt prognosefilter.

Deretter kvalifiseres én falsifiserbar kandidat om gangen etter målte mangler.
Eksisterende fulle native sekvenser/encodere og genuine familier prioriteres
til avgrenset sammenligning. Ny funksjon trenger egen input-/mål-/modellidentitet,
INITIAL og mekanikkbevis. Kronologiske delvinduer trenger egne tidligere,
målmodne statistikker/priorer. Dette åpner ingen brukt plan eller automatisk
F1–F4/META-serie. Alle fem TF og fire native D1-felt beholdes; nåværende domene
hevdes ikke å dekke vilkårlige dager. GC/ekstern makro er fortsatt utsatt.

Eksakt ny policyadmisjon, én tung jobb, kildefrys, alle vakter, M1-forbud og
TEST-segl består. Entry/Exit, live/paper/demo, broker/ordre, spending og
promotion er stengt. Prognoseskår/quote-markout er ikke handelsøkonomi.
Aktuell arbeidsstatus eies av current_work.direction_low_adverse_work i policy.

## Operatørbestilling02.12.2026: tolv forskningspunkter

Brukeren bestiller: «Perfekt. Lag deg et mål og fullfør ALLE disse 12 punktene»
på anbefalingene om issue-relativ prisbane, størrelse/preMAE, multilevel,
første treff/tid, hendelsesfangst, kausal storhendelsesprognose, separate
opp/ned-hendelser, matchede modeller, læring/gradienter, alle familier/TF,
C/O-komplementaritet/stabilitet og representasjon/nye datakilder.

Dette åpner nødvendig ny kode, datakvalifisering og individuelt kvalifiserte
lokale offline forskningsplaner. Integrator registrerer eksakt engangsadmisjon;
brukte F1–F4/META-planer gjenåpnes aldri. Ingen brede hyperparametersøk eller
valg av terskel/modell på senere score følger. Målte negative resultater
bevares; hvert punkt trenger faktisk bevis eller presis ekstern begrensning.

Issue-relativ prisbane er et separat forskningsmål som bevarer gjeldende
fem-TF-tilstandsfasit og alle genuine tekniske familier. De fem eksisterende
TF-varighetene brukes som beregningsdomene, ingen holdetidsregel. Signert MFE,
konservativ preMFE-MAE, terminal/prisbane-/hendelsesmasker og ukjent
intrabarrekkefølge skal ha egne sanne betydninger. Direkte middelverdiprognoser
bruker middelverdikonsistent tap; forskningsprognoser får ingen Entry-Q- eller
handlingsautoritet. Bid/ask kan kvalifiseres fra allerede bundet native kilde;
spreadjustert quote-markout er ikke fyllinger eller komplett nettoøkonomi.

GC/MBP-1/ekstern makro vurderes med faktisk as-of/roll/basis/dekning; de blir
ikke automatisk aktive inputs. Alle åtte familier, M5/M15/H1/H4/D1 og fire
native D1-felt, M1-forbud, forseglet TEST, én tung jobb, kildefrys og eksisterende
maskinvare-/ressursvakter består. Entry/Exit/broker/ordre/spending/promotion
forblir stengt. Faktisk status og bevis eies av STATUS.md og handover.

## Operatørpresisering29.11.2026: rene tekniske indikatorer først

Brukeren utsetter GC og ekstern makro til en senere separat vurdering. Aktiv
forberedelse skal bruke genuine tekniske XAUUSD-indikatorer på M5 med kausal
M15/H1/H4/D1-kontekst og alle åtte tekniske spesialistfamilier. D1-tidsrammen
og egne XAUUSD-pris-/volatilitetsindikatorer beholdes. Fire egne D1-logret-/
volatilitetsfelt som tidligere lå i makrogruppen avledes nå fra bundet native
M5 og den eksisterende lukkede D1-klokken; de skal ikke fjernes sammen med
57 eksterne felt. Eksterne verdier, aliaser og observasjonsavhengigheter skal
faktisk ut av den aktive profilen, aldri bare omdøpes eller NaN-fylles.

Dette er en eksplisitt profilavgrensning som avløser kravet om ekstern makro
i den aktive første fasen. GC-/makrokilde, kode og originale bevis beholdes
for senere kvalifisert sammenligning. Historisk ukjent makrotilgjengelighet
omklassifiseres ikke til PASS. Ny inputfunksjon krever egen materialisering,
input-/normaliseringsidentitet, fersk INITIAL og nødvendig mekanikkbevis.
Uendrede targets, prior, TRAIN-populasjon og klokke kan gjenbrukes med bevis.

Brukeren bestiller oppdatert overlevering, nødvendig opprydding og full
klargjøring; stor trening skal utføres av neste agent. Ingen stor fit eller
full epoke startes av denne forberedelsen. Nullstegs INITIAL og nødvendige
avgrensede mekanikkontroller følger fortsatt egne eksakte engangsporter og
alle eksisterende vakter. TEST, M1, Entry/Exit, broker, handel og spending
forblir stengt. DATA/RUNS-opprydding følger fortsatt regel9.

## Varig prosjektmål og arbeidsmåte

Operatørpresiseringen21.11 om M5-hovedklokke, nyttig samarbeid og neste
helt framtidige TF-bar/tilstand styrer den aktive prognosefasen.
01.11-definisjonen av markedstilstand består. Eldre daterte beskrivelser
er bakgrunn der de er avløst.

Operatørbestilling 18.10.2026 er gjeldende prosjektretning: bygg en
fullautomatisk XAUUSD-bot med M5 Entry og kausal, lukket M15/H1/H4/D1-kontekst.
LONG skal kunne lære bullish tilstander og SHORT bearish tilstander. Prioriter
handelskvalitet og liten MAE før gunstig MFE fremfor antall handler; verken kort
eller lang holdetid er et mål i seg selv. M30 vurderes bare med en eksplisitt
sammenligning av tilført verdi. MFE/MAE er etterfølgende utfall, aldri inputs fra
framtiden. Ingen fast tapsgrense eller maksimal holdetid innføres av dette.
Operatøren presiserte18.10 eksplisitt: M5-prisforløp og MAE før MFE er hovedmål;
1/5/20dagers og øvrige lengre horisonter er støtte. Siste presisering18.10:
Entry skal lære faktisk prisretning fra ett minutt til mange timer, sammen
med signert MFE og liten konservativ MAE før første MFE. Dager er støtte;
fast95min er ikke hovedfasit. Exit vurderes eller trenes ikke i denne bølgen.
Dette avløser tidligere primær-h20-/fast95-vedtak, ikke lang kontekst eller
historiske kildekvitteringer.

Presisering05.11.2026 (faseprioriteten avløst06.11): M5-Entry var da
planlagt først. De tekniske klokkevalgene består for senere Entry: lukkede
M5-barer med kausal M15/H1/H4/D1-kontekst, M1-avledet nåtilstand bare
ved M5-tidspunkter, og ingen egen M1-Entry-klokke. Tettere overvåking av
en åpen handel og Exit hører til senere faser.

## Operatørpresisering21.11.2026: nyttig samarbeid med M5 som hovedklokke

M5 er hovedklokke for prognoser og senere handelsbeslutninger med støtte fra
M15/H1/H4/D1. Scalp, intradag og swing kan følge den lærte muligheten; M5 betyr
ikke fem minutters holdetid. Ingen fast tapsgrense eller maksimal holdetid innføres.
M1 er bare for senere hands-on-analyse/oppfølging av en allerede åpen handel,
aldri for retningsinputs, fasit, normalisering, utvalg eller trening.

Alle åtte spesialistfamilier og D1/makro skal samarbeide om nyttig prognose.
OHLC-geometri, spikes/veker, candle-/chart-formasjoner, støtte/motstand, trend,
EMA/ATR og øvrige genuine felt bevares. Barenes slutt er observasjonsklokke;
high/low og prisforløpets form skal ikke reduseres til bare sluttfortegn.
Modellen skal lære betinget betydning av kombinasjonene, ikke håndskrevne stemmer
eller et krav om at alle TF peker samme vei. Kildekobling alene beviser ikke nytte.

Operatøren avklarte at dette gjelder samtlige TF: hver tidsramme skal bruke
sine genuine indikator-/OHLC-/chart-/nivåfamilier til å vurdere neste helt
framtidige bar/tilstand, slik M5 må vurdere den kommende M5-baren. M5 er
hovedklokke, ikke eneste meningsfulle læringsoppgave. Neste fullt framtidige
TF-bar har nominell start ved eller etter utstedelsen; pågående bars observerte
utvikling beholdes som kausal kontekst. Eksakte mål-/tilstands-/dekningsmasker
må bindes før ny fit, uten å ommerke gamle barfakta eller NEUTRAL_NET til FLAT.
Operatørvalget21.11 «H4/d1? M5 til D1 skal vi jo ha! Ta high/low (anbefalt)»
binder lokalvinduet til high–low i selve neste helt framtidige TF-bar. Alle
nåværende M5/M15/H1/H4/D1 beholdes; H4/D1 skal ikke fjernes på grunn av
manglende dekningsbevis. Eksisterende0,5ATR14-aktivitet kvalifiseres på dette
vinduet; skalaen er issue-kausal, aldri målbarens framtidige ATR. Eksakt komplett
nullrange er FLAT uten gjettet epsilon. Positiv delrange kan bevise AKTIV som
nedre grense; ufullstendig liten range beviser ikke FLAT. Ukjent side beholdes.
Kandidatens konservative sidebevis er unik vesentlig endpointbevegelse
C−L versus H−C ved samme skala, med komplett forventet kildevindu; begge/ingen
forblir ukjent. Dette hevder ikke kjent ekstremarekkefølge eller universell
latent sluttregime. Bare allerede manifestbundet ukestenging kan unntas fra
forventet M5-klokke; daglige/helligdagsgap gjettes ikke. Dette åpner nødvendig
native kandidat-/output-/prior-/scorekvalifisering, ikke ny treningsadmisjon.

M30 er en ønsket ekstra strøm som skal vurderes ved siden av M15. Den aktive
kjørte modellen har M5/M15/H1/H4/D1; M30 er ikke allerede implementert.
Utvidelsen krever egen sammenhengende data-/modell-/mål-/normaliseringsidentitet
og målt nytte; ingen vinduslengde, oppgavevekt eller merverdi antas.

Beste shared-gradientopplegg må kvalifiseres på faktisk gjeldende oppgave.
Dagens M5-primary-rute beholdes som referanse inntil en konkret kandidat er
målt; et tidligere lite gradientavvik er ingen generell dom over multitasklæring.
Denne presiseringen åpner nødvendig design/kvalifisering, ingen automatisk
treningsserie, mål-/klassevektendring, TEST, Entry/Exit, broker eller handel.

## Operatørpresisering20.11.2026: eksisterende FLAT videreføres

Brukeren bekrefter at FLAT betyr sideveis marked, at eksakt like priser
inngår i FLAT, og at dette skal fortsette som før. Dette er en avklaring
av den eksisterende markedsbetydningen, ikke bestilling av nye terskler.
Manglende svar om FLAT skal ikke lenger være en arbeidsblokkering.

Alle rå åpning-/sluttfakta fra19.11 beholdes som lavere/lik/høyere uten
ATR-port. Disse faktaene skal ikke alene erstatte den valgte løpende
markedsdefinisjonen: null fra np.sign dekker bare eksakt prislikhet.
Eksakt likhet er et FLAT-tilfelle, mens sideveis marked også skal fanges
av den eksisterende valgte markeds-/skaladefinisjonen. Modellusikkerhet
og manglende observasjon er fortsatt egne begreper, aldri gjettet FLAT.
Bevar lokal aktivitet og nettoendring der eksisterende S/F-eier skiller
dem; store motgående bevegelser skal ikke skjules i en nettosammenligning.

Gjenbruk tidligere vedtatt FLAT-eier og valgte skalaer, ikke nye gjettede
tall eller klassekvoter. Native M5/høyere kilde, framtidstidspunkt,
dekning/gap, target, output, loss, prior og score må samsvare. Historisk
M1-kode/kvitteringer åpnes aldri igjen. Gammel native D1-span/dekning
må kvalifiseres fysisk før læringspåstander. Avklaringen åpner ingen
gammel engangsplan, trening, TEST, Entry/Exit, broker eller handel.

## Operatørpresisering 19.11.2026: vedvarende retningsvekting

Brukeren ber om et mål som fortsetter til vi er fornøyde med OPP/NED/FLAT.
Første konkrete steg er en sammenligning der bare rekkefølgen av hele TRAIN-
batcher endres, med samme kausale vinduer, senere CONTROL og øvrig matematikk.
Klassekvoter skal ikke tvinges. Eksakt LIK prisfasit, sideveis FLAT-marked og
modellusikkerhet holdes atskilt; uavklart FLAT-semantikk gir ingen ny terskel
eller målomskriving. Videre arbeid bygger på målte avvik og minste rettelse.
En teknisk PASS eller én kort test avslutter ikke dette vedvarende målet.
Hver tung jobb krever fortsatt egen eksakt kvalifikasjon/admisjon og vakter;
ingen automatisk fitserie eller utvalg på CONTROL. GC er fortsatt utsatt.

## Operatørpresisering 19.11.2026: indikatorer før GC

Aktivt retningsarbeid skal først søke edge uten GC. Genuine ikke-GC-
indikatorer, alle åtte spesialistfamilier og D1/makro-kontekst beholdes på
native M5 med kausalt lukkede M15/H1/H4/D1. GC utsettes til en senere,
separat kvalifisert sammenligning; dette avløser tidligere GC-prioritet
for den aktive fasen. Bevar GC-kilde, kode og originale artefakter.
Siste full-GC-kjøring er full-GC-evidens og kvalifiserer ingen fersk
baseline eller læring for funksjonen uten GC. M1-forbudet består.
UP-skjevhet skal undersøkes før ny trening; flere epoker er ikke en
automatisk rettelse. Gjeldende baseline- og treningsporter består.

## Operatørpresisering19.11.2026: barretning på alle tidsrammer

Fasit skal kjenne faktiske prisendringer for samtlige observerte barer
på M5, M15, H1, H4 og D1. Åpning sammenlignes med forrige observerte
bars åpning, og slutt med forrige observerte bars slutt. Begge fortegn
lagres separat som lavere, lik eller høyere. Likhet er et kjent utfall.
Ulike åpnings- og sluttfortegn beholdes som to kjente opplysninger.

Disse sammenligningene har ingen ATR-, størrelses- eller intrabarport.
Gap registreres separat og fjerner ikke kjent åpning/slutt fra en
observert bar med kjent forgjenger. Bare faktisk manglende kilde eller
forgjenger gir ukjent fasit. Tilstrekkelig forhistorie skal gi full
dekning på alle fem tidsrammer. Bestillingen19.11 omfatter all tilgjengelig,
tillatt historikk, med sammenhengende forgjenger over årsskifter. Første
faktiske bar uten forgjenger rapporteres ukjent. Forseglet TEST åpnes ikke;
gjenbrukt utviklings-VAL kan kontrolleres for prisfakta uten fit eller utvalg.

Prognoser utstedes ved lukket M5. Framtidig sluttmål peker til neste
faktiske TF-barslutt etter utstedelsen. Bare modne, observerte utfall
skåres. Framtidige tidsstempler, barindekser og utfallsmasker er målmetadata
og mates aldri som modellinput. Åpningen på en høyere TF kan allerede
være observerbar ved utstedelsen; prediksjon av sluttretning måles separat.

Dette avløser den tidligere lokale S-fasiten med 0,5 ATR og krav til
bevist intrabarretning. ATR og øvrige genuine indikatorer inngår fortsatt
i den deklarerte M5/MTF-featurekjeden. M1-forbudet nedenfor gjelder hele
retningsarbeidet.

## Operatørpresisering18.11.2026: aldri M1 til retning

Retning vurderes på native M5 med kausalt lukkede M15/H1/H4/D1-barer.
M1 skal aldri inngå i retningsinputs, fasit, labels, masker, radutvalg,
priorer, normalisering, tapsgrunnlag, modellutvalg eller evaluering.
Forbudet gjelder også indirekte avhengigheter i dataklargjøring og metadata.
M1 er for senere oppfølging av en allerede åpnet handel. Entry, Entry-Q,
Exit og handel kommer etter kvalifiserte retningsprognoser.

Dette avløser alle tidligere tillatelser til M1 i retningsarbeidet,
inkludert unntaket for historisk fasit. Gamle M1-baserte resultater og
artefakter bevares historisk og kan ikke kvalifisere den nye retningen.
M1-avledede modeller/checkpoints brukes heller ikke som warmstart.
En ny retningskjede binder native M5-kilde, M5-baserte akser og utvalg,
høyere TF, mål, masker og evaluering uten M1. Ingen kilde eller kvittering
kan ommerkes fra M1 til M5.

## Operatørpresisering06.11.2026: markedstilstand før Entry

Aktiv fase er å definere og lære løpende markedstilstand riktig **før** vi
bestemmer hvor en Entry skal ligge. Entry-beslutning, Entry-Q, Exit, ordre
og handel kommer senere og skal ikke brukes som suksessmål eller treningsmål
i denne bølgen. M5 er tidspunktet for nye prognoser; M15/H1/H4/D1 er kausalt
lukket kontekst og har egne framtidige tilstandsmål. Etter presiseringen18.11
bruker også fasit native M5 eller høyere. 01.11-definisjonen av dynamisk OPP/NED/FLATT, lokale skalaer,
retning/størrelse/tidsforløp, ukjente utfall og ingen fast prisanker består.

Før en ny fit skal målkontrakten beskrive meningsfull bevegelse og FLATT på
hver TF, tids- og hendelsesreferanse, framtidig gyldighetsdomene,
observerbarhetsmasker, output, tap og samme evalueringsmål. Når komplett
lokal range beviser FLATT/ikke-FLATT, men intraminuttorden ikke beviser
OPP/NED, skal aktivitet og retning ha separate, sanne masker i mål,
tap og måling ved relevante framtidstidspunkter. Ukjent retning fylles
aldri som FLATT eller en gjettet side. På den faktiske trenbare headen
må autograd bevise null direkte gradient til betinget sidekoordinat når
fasitsiden er ukjent, mens aktivitetsgradienten består. En test som holder
samlet aktivitetsmasse fast uten å teste frie head-parametre er utilstrekkelig;
samme faktoriserte sannsynlighet skal brukes i output, tap og skår. Kandidaten
0,5 × ATR(14) er ingen ferdig fasit før den er kontrollert på eksisterende
TRAIN-prisforløp. Alle genuine indikatorer, EMA/ATR, støtte/motstand, GC,
alle fem TF, åtte spesialister og D1/makro skal få kontrollerte formler,
enheter, warmup, masker, kausal tidskobling, normalisering og faktisk
modellkonsum. Numerisk gyldighet er ikke prediktiv verdi.

De eksisterende 26 månedene kan brukes til kronologisk utviklings-OOF;
trening på tidligere rader og scoring på senere rader må bruke modne mål
og foldspesifikk TRAIN-normalisering. Tidligere avgrensede fits/én epoke
beviser ikke at modellen er ferdigtrent eller at markedet mangler signal.
Forseglet TEST, Entry, Exit, broker og handel åpnes ikke av presiseringen.
`training_enabled=false` består til mål, indikatorgrunnlag og en eksakt
kronologisk treningsplan er kvalifisert og innrømmet.

Operatørvalg07.11 etter fysisk TRAIN-kontroll: ved et fullt observert lokalt
vindu betyr `R < 0,5 × ATR14` FLATT og `R ≥ 0,5 × ATR14` AKTIV. I
0,5–1,0 ATR-sonen er retningen uavklart inntil separat konservativt
sidebevis; den merkes `{NED,OPP}`, aldri FLATT eller gjettet side.
Manglende kilde/ATR og ufullstendige vinduer beholder egne ukjent-/
post-gap-regler. Dette er valgt aktivitetssemantikk, ikke ferdig radvis
fem-TF-fasit eller treningsadmisjon. Fasit, output, tap, skår og
kronologiske referanser bindes til samme valgte semantikk før fit.

Stående arbeidsbestilling05.11.2026: Brukeren ber om langsiktig, aktivt arbeid
mot senere retningsedge ved M5-Entry via den aktive markedstilstandsfasen
uten gjentatte «fortsett». Gå videre mellom
konkrete, allerede autoriserte lokale milepæler; avdekk og rett målte mangler,
gjenbruk kvitteringer og klargjør én begrunnet kandidat om gangen. Ikke fyll
ventetid med nye modellrunder eller gjentatte uendrede kontroller. Fullfør
lokalt beslutningsgrunnlag før integrator innrømmer en ny eksakt plan i policy.

Senere operatørpresisering05.11.2026: «Ja, og ikke spør meg hver jævla gang.
ALT som ikke koster penger/tokens/Api tokens gjør du uten å spørre».
Lokalt GX1-arbeid til 0 USD uten betalte eksterne API-/modelltoken kan derfor
fortsette uten nye operatørspørsmål. Operatøren presiserte 16.11.2026 at
kravet om nytt «ja» for hver stor lokal ikke-GC M5/MTF-kjøring skal slettes.
Integratoren kan selv innrømme teknisk kvalifiserte engangsplaner innen det
aktive målet; dette gjelder også en ny plan etter en konkret teknisk feil.
Hver ny kjøring skal fortsatt ha egen nøyaktig policyadmisjon, kilde-/
ressursbinding og nødvendige maskinvarevakter;
brukte engangsplaner relanseres aldri. Før policy-claim av ny engangsplan må
oppstart/import fra den eksakte planlagte kommandoen, arbeidskatalogen og
miljøet røykprøves lesende uten å lage CLAIM/OUTPUT. En lett preflight må
også kontrollere alle brukte kvitteringsnøkler mot de faktiske bundne filene,
utføre den samme kilde-/kvitterings-/visningsporten som jobben når før første
modellforward, og kontrollere både suksess- og feilvei i rapporteringen med
små syntetiske verdier.
Før ny native fit skal den faktiske bundne feature-/normaliseringsidentiteten
valideres lesende mot checkpointkontrakten; syntetisk form alene er ikke nok.
Ingen full data-/modelljobb gjentas for denne kontrollen.
Denne presiseringen åpner ingen Full GC, TEST,
broker, ordre, handel, spending eller Exit. Modellporten `training_enabled=false`
endres først etter en egen kvalifisert, eksakt modelladmisjon og trygg omstart
når ruten krever det. Den tidligere arbeidsbestillingen alene ga ikke
treningsadgang; presiseringen 16.11 gir integrator adgang til å innrømme nye
kvalifiserte, lokale ikke-GC-engangsplaner uten gjentatt operatørspørsmål.
Konsumerte planer, desembergjenbruk, TEST, broker, handel, spending og Exit
åpnes ikke. Uavklart fysisk UTC stenger
påstander om ONLINE-punktlighet, ikke kilde-/syntetisk forberedelse av
historisk TRAIN-OOF. Status og neste milepæl eies fortsatt av STATUS.md;
teknisk kvalifikasjon, TRAIN-læring, uavhengig retningsverdi og økonomi er
separate beviskrav.

Presisering21.10: Entry tar beslutninger på lukkede M5-barer. M1 brukes i
denne bølgen til etterfølgende prisfasit og MAE/MFE-oppløsning, ikke M1-Entry.
En prognose-/observasjonshorisont på ett minutt er ikke Entry-tidsrammen,
Exit-logikk eller en fast holdetid. M1-Exit hører bare til neste bølge etter
Entry-edge. Behold separate navn for beslutningstidsramme, framtidig
målehorisont og senere Exit-tidsramme i dokumentasjon og rapporter. LONG, SHORT og FLAT skal kontrolleres, også
kvaliteten på muligheter modellen avstår fra. Alltid-FLAT er ingen suksess.

Retningsmarkout og forløpskvalitet får egne observasjonsmasker. Eksakte
start-/sluttquotes kan bevise terminal prisendring selv når mellomliggende
MAE/MFE er ukjent. Ingen slik markout beviser realisert handelsøkonomi.
Fremtidige quotes, masker, peak og faktisk framtidig forløp er aldri inputs.
Ingen skjult max/snitt av framtidens fasit over horisonter kan bli Entry-Q.
En ny kvalitetsscore er en kandidat inntil enheten, eneste native autoritet,
kontrakt, fersk baseline og faktisk beslutningskvalifisering er bundet.

Revider hver genuine indikator: formel, enhet, kilde, familie, warmup, maske,
kausal tilgjengelighet, samtlige tidsrammer og faktisk vei inn i modellen.
Omtrent150 er brukerens anslag, ikke et godkjent antall. Tell eierne og skill
indikatorformler, signalverdier, aliaser og observasjonsmasker. Åtte
spesialistfamilier og den niende D1/makro-konteksten beholdes; forslag til nye
eller ubrukelige indikatorer avgjøres på dokumentert kilde og måling.

Prioriter de eksisterende26månedene med GC MBP-1 før utvidelse til hele
OHLC-historikken. Bruk all genuint observerbar handels-, BBO-, volum-,
profil-, footprint- og strukturinformasjon. MBP-1 viser BBO, ingen skjulte ordre,
ordreidentitet eller dypere bok. Ukjent aggressor forblir ukjent. GC er en
futuresinput til XAUUSD; kontraktskifte, faktisk dekning, kildeklokke og basis
skal følge featureverdien. Komplett og delvis observert bøtte er ulike domener.
Bevar price-grid og redegjør for informasjonstap i modellens sammendrag.

En kort CPU-, regel- eller smoketest kan aldri konkludere med at prosjektet
eller en ny MBP-Transformer ikke kan fungere. Fjern slike generelle dommer fra
aktive instrukser; bevar originale målinger og kvitteringer med eksakt omfang.
Ingen måling omskrives til positivt resultat. Inputkonsistens, kapasitet til
TRAIN-fit, generalisering og nettoøkonomi kontrolleres hver for seg.

Operatørpresisering11.11.2026: korte kjøringer brukes bevisst til å kontrollere
mekanikk, finne feil og kvalifisere rettelser. Det kreves ikke trening på hele
historikken ved hver rettelse. Svak score etter slike runder beviser verken
ferdig trening, modellens kapasitetsgrense eller manglende markedssignal.
Når input, mål, sammensetting og læringsforløp er kvalifisert, er retningen
trening på alle tilgjengelige kvalifiserte TRAIN-år og eventuelt30–40epoker.
Dette er senere skalering, ikke en garanti om edge eller en umiddelbar
kjøringsordre. TEST-forsegling og en eksakt ny treningsadmisjon består.
Aktivt arbeid skal isolere målte årsaker til svak retningslæring med minst
nødvendig kontroll og rettelse, med gjenbruk av eksisterende evidens.

Operatørpresisering17.11.2026: Arbeid direkte mot dokumenterbar M5-retnings- og
prisbaneedge. Søk fra nå aktivt etter feil og mismatches gjennom faktisk
kilde → input → fasit → tap → prognose → valg → kostet utfall. Hver endring må
ha ett konkret målt avvik eller en nødvendig gate og den minste begrunnede
rettelsen. Bruk tokens konservativt: ingen brede omskrivninger, modellrunder
eller arbeid for å fylle ventetid. Flere avgrensede agenter kan kontrollere
ulike deler samtidig; én integrator eier policy, launch og samlet bevis.
Gjennomgå referanser, importer, tester og eierskap før bevist frakoblet
repo-kode fjernes. Frigjør DATA/RUNS bare via retention-eieren etter regel 9.
Teknisk PASS, positivt terminaltall på gjenbrukt utvikling og ufittet tap er
ikke edge; skill alltid læring, generalisering og økonomi.
Etter negativ senere score: mål først feilen med eksisterende output. Ingen
serie av små tapsendringer fulgt av lange fits. Før en ny tung plan må ett
falsifiserbart edge-spørsmål, stopkriterium og forventet kjøretid fra målt
throughput være konkret. Stabil ventetid fylles ikke med meldinger eller
minuttpolling.

Bruk eksisterende fungerende eiere og beståtte kontroller. Rett målte
blokkeringer og vedtatte designgap fortløpende med minst nødvendig endring;
ikke bruk tid på kosmetisk ombygging. Dobbeltsjekk utført arbeid. Usikre
målvalg spørres operatøren om mens uavhengig arbeid fortsetter.

## Presisering24.10.2026: retning først

Operatøren prioriterer nå bedre OPP/NED-prognoser før selve trades.
Prisbanens størrelse, MFE/MAE, risiko og Exit utsettes i denne bølgen; de varige
prosjektkravene og genuine inputs/TF beholdes. Første forskning bruker245s
observerte, ikke-null midtprisretning ved1/5/15min med separate masker og alle
foreldre/ties/manglende utfall rapportert. Dette er et avgrenset sammenlignings-
domene, ingen erstatning for minutt-til-timer-målet eller en handelsregel.

Et eget forskningshode på eksisterende native representasjon kan kvalifiseres
med ren, uvektet retningsloss. Det får en sannferdig separat målidentitet;
backbone-fasens gamle prisbaneheads får ingen påstand om å være trent av dette.
Sannsynlighetsprognoser har ingen native Entry-/Exit-/ordreautoritet. Endret
samlet forskningsfunksjon krever fersk egeninitial, faktisk gradient-/resume-
kvalifikasjon og korrekt prefixnormalisering før genuine fit. Hel-TRAIN-
statistikk kan ikke brukes som normalisering i tidligere kronologiske folds.
Den arkiverte NEXT_RUN_POLICY.json bandt hver konkret source-/test-/fitadmisjon; dette vedtaket
åpner ingen kjøring eller TEST. Teknisk PASS er fortsatt ingen retningsedge.

## Operatørpresisering01.11.2026: OPP/NED/STILLE før handler

Gjeldende læringsmål er å forutse meningsfull oppgang, nedgang eller et
stille marked. Scalping, intradag og swing er relevante etter bevegelsen;
ingen hard60minuttersgrense eller fast holdetid skal definere prosjektmålet.
Dette presiserer retning-først-vedtaket24.10 og avløser begrensningen om at
dager bare kan være støtte i målbeskrivelsen. M5-beslutningstakt, kausal
M15/H1/H4/D1-kontekst, åtte familier og D1/makro beholdes. Handler, Exit og
økonomisk beslutningslogikk kommer i en senere fase.
Presiseringen gjelder først en markedsprognose; Entry kommer senere og
velger eventuelt en handel. M5 er her prognosens eksisterende observasjonstakt.
Ingen forecast-klasse, bevegelsesgrense eller tidsforespørsel er en Entry-regel.

Markedets stillstand er forskjellig fra modellens usikkerhet, manglende
observasjon og en senere FLAT-handling. P(OPP)=0,5 er ikke en prognose om
stillstand. Liten terminalendring beviser heller ikke at prisbanen var rolig.
Et prognosemål må ha eksplisitt tids-/hendelsesreferanse og en begrunnet
bevegelsesdefinisjon; dette innfører ingen maksimal holdetid. Ingen terskel
for «meningsfull» eller ny horisontliste er vedtatt som et gjettet tall.

Siste brukerpresisering01.11 gjelder løpende, dynamisk OPP/NED/FLATT på
M5, M15, H1, H4 og D1. Markedet har ingen fast startpris eller nullstrek som
må krysses for at retningen skal skifte. Det tidligere tur–retur-eksemplet
avgrenser ikke målet: det kreves verken retur, et bestemt vendepunkt eller
et par med nøyaktig to bevegelser. Fortsatt oppgang, fortsatt nedgang, flate
perioder og alle skifter mellom dem inngår i det løpende forløpet.

Tilstanden må beskrive den lokale prisutviklingen på den aktuelle skalaen,
ikke bare prisens nivå over/under prisen da prognosen ble laget. Bevegelsenes
retning, størrelse og tidsforløp skal kunne vurderes, og meningsfulle bevegelser
i begge retninger må ikke kanselleres av en liten nettoendring. FLATT betyr
ingen retningsbevegelse av betydning på den definerte skalaen; usikkerhet,
manglende fasit og store motgående bevegelser er ikke automatisk FLATT.

Målet er å forutse fortsettelse og tilstandsskifter før de relevante framtidige
utfallene blir observerbare. Å gjenkjenne en allerede inntruffet bevegelse er
ikke i seg selv framtidig prediksjon. Prognosens tidsstempel brukes til å
kontrollere hva modellen visste; det er ingen startpris eller handelsstart.
Løpende prognoser oppdateres ved nye kausalt tilgjengelige observasjoner.

Alle fem TF skal ha egne eksplisitte mål og kvalitetsmålinger. En kort
nedgang på M5 kan inngå i en opptrend på D1; enighet mellom TF er ikke et
krav. Fem inputstrømmer beviser ikke fem lærte prognosemål. Tidsramme,
framtidig målehorisont og kildeoppløsning holdes atskilt, uten fast60minutters-
grense eller maksimal bevegelses-/holdetid. Overlappende observasjoner på
flere TF er ikke uavhengige bevis. Alle genuine indikatorer revideres helt
fram til faktisk konsum; åtte spesialister og D1/makro beholdes.

Kontrakten må binde dynamisk tilstandsfasit, observerbarhet, output, tap og
måling til samme mål på hver TF. Brukeren godkjente02.11 forslaget om
0,5 × ATR(14), beregnet fra kausalt lukkede barer på hver av de fem TF, som
kandidat til minste relevante lokale bevegelse. Selve merkingen kontrolleres
på eksisterende TRAIN-prisforløp før definisjonen låses; faktoren velges ikke
ut fra modelltreff eller VAL. Dette er ingen pip-, handels- eller stopregel.
Eksakt lokal segmentering, flathet, tidsdomene og ukjente utfall må fortsatt
være entydige og samsvare i fasit, output, loss og måling.
Kontrollen02.11 viste at en helgestenging kunne gi D1-FLAT etter bare to
observerte M1-barer. Lokal flathets-/path-historikk skal derfor dekke faktisk
observerte markedsminutter; dokumenterte pauser bruker ikke opp vinduet.
Ukjente hull forblir ukjente. ATR-faktoren og prognosens framtidige
veggklokketidspunkter endres ikke av denne rettelsen.

Den gjennomførte binære1..60minuttersforskningen er et snevrere mål:
den har ingen lært STILLE-klasse og skiller ikke små fra store fortegn.
En samsvarende ny target-/loss-/outputkontrakt er implementert som kandidat.
Kildekontroller er bestått, men ekte mål-/modellkvalifikasjon gjenstår. Gjenbruk eksisterende
utfallseiere, masker og prisbaner før ny mekanikk vurderes. Endrede mål må
kontrolleres mot denne bestillingen før noen eventuell modellkjøring.

Siste brukerbestilling01.11 åpner nødvendige mål-/kodejusteringer og faktisk
kvalifisering før én ny kort trening, med trygg PC-omstart først. De tidligere
engangsplanene, chart-avbruddet og kapasitetstesten relanseres ikke. Ny source,
fasit, inputprofil, output, loss, måling og recipe/campaign må samsvare og
kvalifiseres før launch. Tidligere modellforbud er avløst bare innen denne nye
bestillingen; training_enabled forblir false til riktig eksakt admisjon finnes.

Brukeren presiserte at om lag2–3timer er et anslag for én kort runde som de
sju tidligere, ikke en hard7200s-grense. Avgrens genuine TRAIN-populasjon og
oppdateringsomfang før launch, behold eksisterende invokasjons-/hardguards,
og bevar checkpoint/resultat. Ingen automatisk ny runde eller full trening
følger av dette; full trening vurderes først etter resultatet. TEST, broker,
handel, Exit-trening og gjentakelse av konsumerte planer forblir stengt.

## Første kompakte treningsprofil, operatørpresisering19.10.2026

Brukeren ønsker først MBP-1, SMC, EMA, ATR og minste nødvendige kontekst,
med candlestick-/chart-pattern- og overlappende felt parkert for raskere
læringsrunder. Hele rådata-/featurebiblioteket og fullmodellens åtte
spesialistfamilier bevares. Kravet om alle genuine felt i hver første
treningsprofil er avløst av denne avgrensede profilplanleggingen; feltvalg,
familie-/encoderstier og MTF-vinduer må være eksplisitt navngitt og hashbundet
før trening. Reell skip/reduksjon i beregning skilles fra bare nullmaskering.
Ingen felt erklæres støy uten måling. Eksakte aliaser skilles fra korrelerte
signaler; MBP-informasjon droppes aldri ved å gjette fra familienavnet.
Aktuell latency/minne måles på reelle data;30dagers trening er ingen målt
forutsetning. Kausalitet, kostnader, TRAIN-fit, fersk profilbundet baseline,
konsum/paritet/Entry-only/resume/maskinvare og alle sikkerhetsgrenser består.
Ingen ny epoke/HPO, Exit eller TEST-adgang følger av profilvalget.
Faktisk dynamisk paritet og Entry-only optimizer/resume må kvalifiseres før
epoken. Eventuelle tekniske updates krever egen eksakt hashbundet policy,
recipe/campaign og training_enabled=true, mens full_epoch_training_allowed
forblir false. Nullstegs initialmåling beholder training_enabled=false.
Kvalifiseringsvekter brukes ikke til hovedepoken eller modellutvalg.

Første navngitte profil er `compact_mbp_smc_ema_atr_clock_macro_entry_v1`,
kompilert av eksisterende featuregruppe-eier og bundet som eksakt
`entry_execution_profile={name,contract_sha256}` i metadata/recipe/modell/state.
None beholder fullmodellen. Full fysisk055validering kommer før intern gather;
aktive rapporteringsgater må følge samme profil. Syntetiske rute-/gradienttester
er ikke genuin konsum-/latency-/læringsmåling.

Kvalifisert filhashgjenbruk er avgrenset til én eksplisitt valideringsoperasjon:
første faktiske SHA bindes til stabil canonicalpath/dev/inode/mode/size/mtime_ns/
ctime_ns, kontrollert før/etter lesing. Hvert kall kontrollerer fortsatt filtype,
symlink, aktuell identitet og forventetSHA samt alle semantiske porter. Ny
operasjon eller endret identitet krever fysisk hash på nytt. Ingen varig cache
eller treningsadgang følger av dette; reell metadata-kjøretid skal måles.

Brukervedtak19.10: organiser datalesing og trening for minst mulig unødvendig
arbeid. Gjenbruk ferdige features, targets, normalisering og beståtte kontroller
innen deres eksakte uendrede omfang. Skill engangsvalidering fra batcharbeid;
ingen gjentatte fullscan/hashinger av samme input inne i batchløkka. Innen én
metadataoperasjon brukes eksisterende verifisert hasheier én gang per stabil
filidentitet. Ingen cache føres gjennom modell-/state-/checkpointarbeid.
Mål oppstart/validering, modellkonstruksjon, batchlesing, GPU-steg og checkpoint
separat før videre ytelsesendringer. Skill logiske lesevolumer/rchar fra
faktiske disklesinger/read_bytes; ingen TB-/hastighets-/ETA-påstand uten
korrekt målerolle. Rett målte flaskehalser med minste endring og bevar kausalitet,
masker, features/MTF og alle sikkerhetsvakter.

For checkpointpolicy kan en eksplisitt, runtime-only Session-kontekst binde én
full fysisk og semantisk inputkontroll til eksakt sessionkontrakt/prefix/monitor/
policy. Alle faktisk verifiserte immutable input- og kostavhengigheter fanges,
og filidentitet revalideres samlet før beviset forsegles. Hver gjenbruk krever
uendret canonicalpath/type/symlink/dev/inode/mode/size/mtime_ns/ctime_ns og
eksakte kontrakt-/prefix-/monitor-/policybindinger; endring feiler lukket uten
automatisk ny binding. En ny Session, også resume/read-only, gjør fersk fysisk
validering. Beviset serialiseres aldri og mates aldri tilbake til filhasheren.
Det erstatter ikke mutable checkpointfilers eksisterende SHA/load/save-kontroll.
Selve filhash-memoet er fortsatt avgrenset til den korte metadataoperasjonen.

Loss-only enheter kan tilpasses fra den eksakte wholeTRAIN-targetpopulasjonen
med separate koordinat-/horisontmasker og counts, etter erklært kontrakt og
egen capped fit-binding. Rå mål, prognoser og beslutningsverdier beholdes i bps.
Inputnormalisering refittes ikke av dette. TRAIN-RMS innebærer ingen sentrering,
epsilon, klipping eller gjettet relativ taskvekt; en uobservert eller nullskala
for en lærbar koordinat stopper før optimizer. Analytisk FLAT0 beholdes som
kjent null med eksisterende denominator. VAL-targetstatistikk er diagnostikk,
aldri fitgrunnlag, og CONTROL-resultater velger ingen skala. Rå prognosefeil og
dimensjonsløst optimeringstap rapporteres separat. En loss-endring eller fit
åpner ingen ny epoke, og erstatter ingen ny kilde-/baseline-/paritetskontroll.

## Én kodebase, avgrensede agentoppgaver

- Eneste kodebase: `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`. Andre
  worktrees og grener er git-lagring, aldri arbeidssteder.
- Operatørbestilling 18.10 åpner flere agenter med eksplisitt oppgave- og
  fileierskap.
  Ingen agent starter en egen tung jobb eller endrer en annens filer uten
  koordinering. Alle arbeider i CURRENT og bygger på eksisterende arbeid.
- Én tung CURRENT-jobb om gangen. Ingen kilde- eller policyendringer mens den
  bundne jobben kjører. Leseagenter utfører bare lette kilde-/metadatakontroller.


Operatørvedtak 28.09.2026: separate prosjekter kan arbeide parallelt. CURRENT
bruker en egen prosjektlås; én tung jobb om gangen gjelder fortsatt innen CURRENT.
Den tidligere maskinfelles låsen slettes ikke. Cgroup-tak, krav til ledig minne,
CPU-/trådgrenser og GPU-/temperaturvakter består. Dette åpner ikke trening.

## Omfang

Aktiv fase er offline prognose av dynamisk markedstilstand på fem TF ved M5-takt.
Entry på native M5 (eller en høyere lukket tidsramme når det er vedtatt) og
Exit på native M1 er senere faser. De samme åtte kausale feature-eierne og
offline train/OOS/replay-evidens beholdes. Live, paper, demo, broker,
daemon, collector, publisher, promotion, drift og online-adaptasjon er
forbudt og kan ikke gjenåpnes av historiske moduler på disk.

## Ikke-forhandlbare regler

1. **Kun XAUUSD-eksponering.** Operatørvedtak 29.09.2026 tillater kryss-aktiva- og
   makrodata som inputs i navngitte offline forskningsarmer. Kilde, serie, hentemetode,
   tilgjengelighet og tillatt omfang bindes i et immutabelt manifest før henting;
   mottatte bytes og historiske dataversjoner hash-bindes før bruk. Faktisk
   publikasjonstid og det vedtatte publikasjonslaget skal respekteres.
   Operatørvedtak 11.10.2026 åpner navngitte andre instrumenter som manifestbundne
   forskningsinputs og som forskningsmål i offline backtest (pooled estimering,
   porteføljespor); se eget avsnitt nederst. Native Entry-/Exit-kontrakter og
   serving forblir XAUUSD; innføring der krever egen operatørbeslutning på
   deklarert evidens. Kun manifestbundet forskningshenting innen det godkjente omfanget
   åpnes. Broker, collector, live/paper, ordre og øvrige nedlastingsruter forblir stengt.
2. **Ingen fallback, gjettet default, mutable `latest`, foreldet artefakt, syntetisk
   beslutningsinput eller myk gjennomslipp** — heller ikke i evidensen for beslutninger om
   koden:
   a. Hvert beslutningspåvirkende tall har nøyaktig én opprinnelse: navngitt konstant i en
      kontrakteier, statistikk tilpasset på ekte deklarerte data, eller eksplisitt
      CLI/recipe-input. Kan opprinnelsen ikke sies i én setning, er det en gjettet default.
   b. Aldri finn på en størrelse for å få noe til å virke; følg konvensjonen koden allerede
      bruker og si hvilken. Å fjerne et unntak er lov; å finne på et tall er ikke.
   c. Syntetiske, tilfeldige, placeholder- eller leketøysdata beviser bare at koden kjører.
      Konklusjoner krever ekte deklarerte bytes i ekte dimensjoner, eller bevis fra
      kilde/algebra som holder uavhengig av data.
   d. Oppgi evidensklasse for hver påstand: bevist fra kilde, målt på ekte data, målt på
      syntetiske data, eller ubevist. Nedgrader eller trekk tilbake straks klassen viser seg
      svakere, og dokumenter tilbaketrekningen.
   e. Et diagnoseinstrument rapporterer bare det som er gyldig der det kjører; utelat feltet
      heller enn å skrive null eller placeholder.
   f. En terskel mot en samplet statistikk må være minst statistikkens samplingfeil ved den
      faktiske utvalgsstørrelsen, eller sammenligningen tas på hele populasjonen. Oppgi n og
      grensen når en terskel innføres eller flyttes.
   g. Mål der beslutningen tas: på radene modellen trener/serverer på, når størrelsen er
      live, etter deklarert warmup, gjennom samme indeksmapping. Bevis at en gate så på
      riktige rader før du tror den om systemet.
   h. Verifiser mot sjekkens egen kode, aldri mot din modell av den: repliker gatens
      sammenligning felt for felt (inkludert sti-oppløsning, dtype og avrunding) før noe dyrt
      startes. Byte-like kopier på ulike stier er ikke utskiftbare når gaten binder stien.
3. **Én beslutningsautoritet.** Entry-retning kommer bare fra den aksepterte modellens unike
   argmax over sine handlingsverdier i bps (`entry_action_q_bps`, eller en eksplisitt vedtatt
   etterfølger), Exit bare fra samme bundle og delte encoders `unified_exit_action`
   (HOLD/EXIT_NOW). Dette er forventede verdier, ikke kalibrerte sannsynligheter. Ingen
   post-modell trend-, sesjons-, konfidens-, nytte-, terskel- eller lukkeregel kan veto-,
   snu- eller skape en handling. En separat Exit-modell er forbudt. Eksakte ties og
   manglende evidens feiler lukket.
4. **Alle genuine featurefamilier blir i den lærte stien.** Å pensjonere en regel fjerner
   aldri markedsevidensen den bygde på; håndskrevne stemmer erstattes av primitivene de ble
   bygd av. Sammensetningen eies av tuplene i `gx1/contracts/entry_model_native_signal_v1.py`
   — les tall ved å eksekvere eieren, aldri fra dokumenter.
5. **Mål og tap eies av kontraktene** (`gx1/contracts/entry_model_native_training_objective_v1.py`,
   `entry_model_native_train_recipe_v1.py` (arkivert), `entry_fitted_q_v1.py`,
   `unified_exit_fitted_q_v1.py`, `unified_exit_reference_policy_v1.py` (arkivert)); les skjema, nøkler og
   flagg ved eksekvering. Sizing har aldri retningsautoritet og kan aldri skape en ordre når
   retningen er FLAT eller ugyldig.
6. **Train er lik serve**: eksakte ordnede felt, dimensjoner, normalisering,
   tidsrammekonstruksjon, hasher og beslutningssemantikk. Ubevist inntil samme bundne bundle
   har emittert og bestått en ekte paritetshendelse.
7. **Nyeste gyldige terminale evidens for samme funksjon/data/omfang vinner.**
   Nyere relevant rødt blokkerer eldre grønt; manglende eller misformet evidens
   er rødt for den aktuelle gaten. En gammel regeltest sperrer ikke et annet
   erklært mål eller en ny korrekt generasjon. Et GRØNT datasett slipper bare de bytene til neste gate —
   ikke en modell, retning, bundle eller launch.
8. **Run-ID er lineage, ikke godkjenning.** Hver rebuild har én immutabel build-`--run-id`;
   hver trening sin egen output-`--run-id` pluss en `dataset_run_id` som matcher build og alle
   split-manifester. Aldri auto-promoter en artefakt.
9. **Aldri slett under `/home/andre2/GX1_DATA` eller en aktiv run-sti** uten verifisert
   opprydningsvedtak, rekkeviddebevis som dekker manifest-til-manifest-referanser, og
   aktiv-prosess-sjekk — heller ikke bytes du selv laget. Eneste rute er retention-eieren
   `gx1.scripts.cleanup_gx1_evidence_v1` (plan → godkjenn → utfør, hash-bundet inventar;
   `resume` fullfører en avbrutt STAGED-transaksjon), kjørt i bakgrunnen. Opprydding er en
   stående plikt i samme bølge som foreldet artefaktene; en artefakt som er navngitt som
   baseline eller autoritet i et gjeldende dokument ryddes først etter dokumentendring og
   operatørvedtak, med oppgitt størrelse. En eiernektelse kan aldri overstyres av et
   håndbygd bevis.
10. **Fjern frakoblet kode og foreldede dokumenter** når call-site-scan, tester og
    evidenseierskap viser at de er unødvendige.
11. **Aldri eksponer hemmeligheter, force-push, hard-reset delt arbeid eller overskriv
    ikke-relaterte endringer.** Andres arbeid bygges på, aldri reverseres.
12. **Avslutt hver endring** med fokuserte tester, syntaks-sjekk, stale-path-scan,
    `git diff --check` og en ærlig liste over hva som er ubevist.
13. **Kildekoblingsrevisjoner må bevise import og kjørende bruk av eksakt kontrakteier.** En
    gjentatt modus-, dimensjons- eller feltliteral er ikke eierskap.
14. **Trening får beslutningspåvirkende verdier bare fra den kanoniske recipe-eieren.**
    Ambient miljø, wrapper-defaults og håndskrevet recipe-evidens er forbudt.
15. **Datasett-build- og treningsoutput-identitet er separate roller**; recipe, wrapper,
    trener, bundle og handover binder begge. Manglende, kollapset eller split-brain lineage
    feiler lukket.
16. **Framtidsutfall-måldomener er eksakte.** Spread-aware MFE og path-quality er signerte
    gjennom validering og tap; MAE er en ikke-negativ størrelse. Klipping, absoluttverdier
    eller parkerte nuller er forbudt målomskriving.
17. **Head-liveness krever de eksakte batch-nøklene** Dataset-mappingen emitter; aliaser,
    defaults eller dupliserte mål for å tilfredsstille en sjekk er forbudt.
18. **Input-normalisering tilpasses én gang på hele den fysiske TRAIN-populasjonen** før
    sampling i én native fit. I kronologisk utviklings-OOF er hver folds tidligere,
    målmodne TRAIN-rader den eneste fit-populasjonen for den foldens statistikk.
    Statistikk, kategoriske domener og hasher er immutabel bundle-tilstand.
    VAL, TEST og serve refitter aldri. Første vedtatte fem-endepunkts-OOF
    bruker samme fysiske fitpopulasjon for inputstatistikk og modell:
    `decision_ns < offisiell_foldgrense_ns − 1 440 × MINUTE_NS`. Alle fem
    framtidsmål er da tidsmessig modne; opprinnelige scoregrenser beholdes,
    og manglende observerbar fasit maskeres. De fem gamle prefixstatistikkene
    kan ikke ommerkes til dette utvalget; nye stats og parvis prior trengs.
    Dette er en treningsmodningsgrense, ingen handelsregel eller holdetid,
    og gir ingen fit- eller TEST-admisjon.
19. **Hvert kontekstfelt har nøyaktig én spesialisteier**; aliaser oppdages fra det faktiske
    signalmanifestet, må være bit-identiske og kan ikke skape en ny normaliseringseier.
20. **Kun atomisk publisering**: ingen bundle eller immutabel hendelse under endelig navn før
    alle bytes, hasher, strict-load og `fsync` er ferdige; atomisk no-replace rename med
    eksakt inventar.
21. **Bygg på eksisterende eier.** Ingen ny versjon eller parallell fil for en liten endring,
    alias eller workaround; en ny fil krever en genuint ny avgrenset autoritet.
22. **Avansert nok til å handle, aldri mer.** Mål eksisterende system → endre én
    recipe-verdi → utvid eksisterende eier → først da noe nytt. Diagnostiser før du bygger;
    av to like fail-closed-design velges det minste.
23. **Overtakelsesautoritet beskriver den aktive grensen.** Kildeimplementasjon, faktisk
    kjøring og aksept er tre tilstander; slå dem aldri sammen til «klar».
24. **En endret-sti-telling er ikke kildeidentitet.** Ignorerte filer (`.git/info/exclude`,
    `.claude/`) er usynlige for arbeidstre-fingeravtrykket; les `git worktree list
    --porcelain` og diffen før fortsettelse autoriseres.
25. **Gate-grønt er ikke kvalitets-grønt.** Svar i tre klasser: *målt* (tall, populasjon,
    dato), *bevist konsistent* (sier ingenting om kvalitet) og *ikke undersøkt* (oppgis
    uoppfordret). Kjør dyprevisjonen før du påstår noe, sveip en funnet defektklasse over alle
    eiere i samme bølge, og dokumenter hva som ble og ikke ble verifisert. Operatøren
    presiserte21.11 at hver kodeendring alltid skal følges av feilsøking også i
    direkte tilknyttede oppstrøms-/nedstrømseiere, ikke bare den endrede funksjonen.

26. **Gjeldende M5/MTF-læringsport.** Fall i samlet treningstap over ulike
    kronologiske batcher er ikke bevist retningslæring. Sammenlign S/F-side på
    samme frosne FIT-rader mot FIT-prioren med AUC, Brier og log-tap, og mål
    uendrede senere rader separat. Ny epoke, batchrekkefølge eller tapsvekt
    krever ett konkret, målt og falsifiserbart avvik når tilsvarende fit allerede
    feilet; ingen rutinegjentakelse. Et Huber-/ensidig MAE-trent output kan ikke
    brukes som forventet økonomisk verdi uten separat middelverdikonsistent
    mål og kalibreringsbevis på riktig populasjon. TEST forblir forseglet.

## Operatørvedtak09.10.2026: uavhengig Entry-læring

Entry skal lære stabile retningsmuligheter fra observerte markedsutfall,
uavhengig av et Exit-modellestimat. Dette åpner en eksplisitt bundet etterfølger
til dagens Entry-target, samt trinnvis trening der Exit-tap ikke får endre
Entry. Entry kontrolleres først; senere Exit-trening må bevare den godkjente
Entry-funksjonen. Samme bundle, alle genuine features og kausale tidsrammer
består. Ingen ny serving-autoritet finnes før kontrakt, native recipe og
faktisk målt evidens er oppdatert. Targets med flere observasjonshorisonter
innfører ingen maksimal holdetid. Konfidens må måles; den antas aldri.

## Beholdte forskningsgrenser

Operatørvedtakene 29.09–01.10.2026 åpnet bare navngitt, forhåndsregistrert offline
forskning med manifestbundne kilder, as-of/versjonshistorikk, populasjon, targets,
kostnader, baselines, inferens og beslutningsregel før utførelse.
CPU-fits må også gjennom capped audit/producer; de åpner ikke native trening.
Sju D1-felt i forskningsarmen erstatter ingen native featurefamilie.
Forskningsbaselines kan ha egen deklarert enkel logikk uten å endre native
modell-/head-/handlingsautoritet. Brede indikator-/modell-/terskel-/tapsvektsøk
er stengt. Fullførte engangsplaner skal aldri relanseres.

Den tidligere forskningsarmen B (FRED-serier, høyst 15 felt) og MACRO_CORE er
avløst av swing-programmets manifestbundne primærkilder (CFTC, OANDA, Treasury,
Cboe, SPDR). Flaten, kildene og tilgjengelighetsreglene sto i
den arkiverte NEXT_RUN_POLICY.json. Manglende kilder lukkes eksplisitt, ikke ved stille
fjerning av målet. Native innføring krever egen vedtatt kontrakt/evidens.

Kausal sweep-ankret pris-/aktivitetsrepresentasjon ble bestilt i eksisterende
SMC-eier og M5/M1-featurekjede. Negativ håndskrevet regeltest beviser ikke
manglende lært featureverdi. Ingen fast bekreftelses-, taps- eller holdetidsregel
følger med. Prisoppdateringsantall er ikke ekte utført volum/order flow.
Ingen ny modellarkitektur eller featurekassering utover det vedtaket
11.10.2026 (kveld) binder nedenfor.

## Kapasitet og vakter

Hver tung produsent, datasett-build, audit, trening eller replay går gjennom
scripts/gx1_capped_run.sh, eneste kapasitetsautoritet: én tung CURRENT-jobb,
hard cgroup-grense, begrenset swap, CPU-affinitet og tråder. Verdiene eies av
skriptet og bundne vakter, aldri av prosa eller ambient miljø.
Den native treningsruten på GPU er arkivert. Ny trening på GPU krever en egen, kildebundet plan og går
gjennom de etablerte maskinvarevaktene.
Manglende host-tilstand/cgroup, låskonflikt eller overskredet grense er hard feil.
Aldri omgå, svekk, dupliser eller ubevoktet start en tung jobb.
Delvis output etter stopp/krasj/reboot er ugyldig uten completion-manifest/hasher.

Utnytt målt CPU-/GPU-kapasitet effektivt innen eksisterende verifiserte
kapasitets-, temperatur-, effekt- og minnevakter. «Maks» åpner ingen omgåelse.
Stabile kjøringer kontrolleres omtrent én gang i timen; aldri minuttvise
modellrunder eller arbeid bare for å fylle ventetid.
Sporadisk PC-omstart gjøres ved trygg grense mellom fullførte kjøringer.
Bevar terminalkvitteringer; alle prosjektjobber, GPU-beregninger og prosjektlåser
på maskinen må være ledige. Ingen aktiv jobb avbrytes for periodisk omstart.
Etterpå bekreftes ny boottid, WSL/tilkobling, uendret kilde og intakte artefakter
gjennom eksisterende vakter. Native profiler kan kreve fersk fysisk Windows-boot.


Operatørpresisering31.10.2026: unngå hyppige rutinemessige PC-omstarter
mellom deltestene i den matchede indikatorfamiliestudien. De navngitte
familie-private kontrollene, ettpass-fit og etterfølgende skåring kan bruke
samme fysiske Windows-oppstart ved verifiserte grenser mellom avsluttede
jobber. Dette krever først en kvalifisert, eksplisitt hashbundet familie-
admisjon og en fersk engangs idle-kvittering med faktisk Windows-/WSL-
observasjon, kilde, plan, vindu, boot og foregående terminal/checkpoint.
Eksisterende kapasitets-, lås-, temperatur-, effekt-, minne-, kilde- og
engangsvakter beholdes. Ingen automatisk kjøringssløyfe eller omstart
innføres. Omstart vurderes ved konkret teknisk behov; tidligere konsumerte
planer omskrives ikke, og øvrige scopes beholder sine eksisterende krav.
Før implementasjon og fokuserte kontroller består, er den nye ruten stengt.

## Brukte engangstillatelser

Operatørunntak 26.12.2026: «Ja, prøv den» åpner forseglede priser 01.07.–09.10.2026 for
én kjøring av den fryste `PANEL_BOT_V1` med `gx1/audit/panel_bot_test_v1.py`. Kode, priser og
modell er hashbundet i `panel_bot_v1.sealed_run`. Ingen tilpasning, ny kjøring, ordre,
kontotilgang eller pengebruk. For alle andre modeller består TEST-seglet. Konsumert
27.12.2026 og gjenåpnes ikke.

Operatørunntak 27.12.2026: brukerens ja åpner ett uttrekk av lukkede timepriser fra OANDA
practice for de elleve panelmarkedene, 10.10.–27.12.2026, etter manifestet
`configs/research/OANDA_PANEL_PRICES_20261227_001.json` med `gx1/scripts/fetch_panel_prices_v1.py`,
og én kjøring av `gx1/audit/panel_bot_second_test_v1.py`. Prisene 01.07.–09.10.2026 er da bare
indikatorhistorikk. Ingen kontolesing, tilpasning, ny kjøring, ordre eller pengebruk. For alle
andre modeller består seglet. Uttrekk og kjøring er konsumert 27.12.2026 og gjenåpnes ikke.

Operatørunntak 27.12.2026, nummer to: brukerens ja åpner ett uttrekk av lukkede M5-priser for XAU_USD fra OANDA
practice, 01.09.–24.12.2026, etter manifestet `configs/research/OANDA_GOLD_M5_20261227_001.json` med
`gx1/scripts/fetch_gold_m5_v1.py`, og én kjøring av `gx1/audit/gbdt_sealed_test_v1.py` på 01.07.–24.12.2026.
Ingen kontolesing, justering av modellen, ny kjøring, ordre eller pengebruk. For alle andre modeller består
seglet. Uttrekk og kjøring er konsumert 27.12.2026 og gjenåpnes ikke.

Operatørunntak05.11.2026: «Ja, kjør plan 003 én gang» åpner bare `configs/research/XAU_INPUT_PHYSICAL_CLOCK_20261105_003.json`, SHA256 `197f1cf0bf330109989b471af8b60e4a5937a3b0ce3339da39053cb0c1c68de4`: én M5-kilde-/ATR-observasjon med høyst tre M5- og ett M1-candle-GET fra OANDA practice XAU_USD. Uendret 35 dagers oppvarming, ATR på fem TF, capped audit 2 GiB/512 MiB og 900 sekunder pluss 10 sekunders kill-frist. Ingen retry, redirect, konto-/ordreoppslag, modell, target/TEST, handel, spending eller klokkeendring. Begge tidligere forsøk er konsumert og gjenåpnes ikke. Status og faktisk konsum eies av den arkiverte NEXT_RUN_POLICY.json og immutable kvitteringer.

Operatørunntak05.11.2026: «Ja, tillat ett diagnosekall» åpner bare `configs/research/XAU_HTTP400_DIAGNOSTIC_20261105_002.json`, SHA256 `4b1142d498713dc0f0c8db2fe4af18f426ea89ae3da8ccc9f8917c6c64572742`: ett identisk OANDA practice XAU_USD/M5/MBA-GET for 1.–16. oktober 2026 kl. 09:45 UTC. Det begrensede svaret bevares privat. Eksisterende capped audit-rute, 2 GiB minne/512 MiB swap og 900 sekunder pluss 10 sekunders kill-frist. Ingen retry, redirect, endret forespørsel, automatisk videreføring, ATR, modell, target/TEST, konto-/ordreoppslag, handel eller spending. Den gamle firekallsplanen forblir konsumert. Faktisk konsum og status står bare i den arkiverte NEXT_RUN_POLICY.json og immutable kvitteringer.

Operatørunntak05.11.2026: «Ja, tillat disse fire lesekallene» åpner kun planen `configs/research/XAU_INPUT_PHYSICAL_CLOCK_20261105_001.json`, SHA256 `6fa21f44183032137c70330bd7af50c5e5abb68340c39efabbcd1500990f2d9e`: høyst tre M5-candle-GET for 35 dagers oppvarming og ett M1-candle-GET for fem minutter fra OANDA practice XAU_USD. Én M5-observasjon gjennom eksisterende capped audit-rute, 2 GiB minne/512 MiB swap og 900 sekunder pluss 10 sekunders kill-frist. Ingen retry, redirect, konto-/transaksjons-/ordreoppslag, modell, target-/TEST-tilgang, handel, spending eller klokkeendring. M1-beregningen beholdes; Entry bare på M5. Dette unntaket åpner ingen øvrig broker-adgang. Faktisk konsum og status står bare i den arkiverte NEXT_RUN_POLICY.json og immutable kvitteringer.

COST_TERMS_REVALIDATION_001 brukte det særskilte lesekall-unntaket 02.10.2026:
maksimalt ett GET for practice-kontovilkår og ett for XAUUSD-vilkår, ingen retry,
redirect, transaksjonsoppslag, ordre eller spending. Det er konsumert og kan
aldri gjenbrukes som broker-adgang. Nye kall krever ny eksplisitt autorisasjon.
Claimede benchmark-/auditplaner har samme ikke-relaunch-grense.

Operatørunntak19.10.2026: «Tillat kun de to leseoppslagene» åpner én ny,
eksakt bundet engangsplan med ett GET for konfigurert practice-kontosammendrag
og ett GET for XAU_USD-instrumentvilkår. Ingen retry, redirect, kontolisting,
nye transaksjonsoppslag, ordre eller kontoendring. Frosne tidligere
observasjoner gjenbrukes; aktuelle vilkår beviser ikke historisk kostsannhet.
Ingen øvrig broker-/live-/paperadgang følger av dette. Faktisk konsum står
bare i den arkiverte NEXT_RUN_POLICY.json og immutable request-/terminalkvitteringer.


Repo-opprydding omfatter verifiserte repo-filer og regenererbare cacher;
DATA/RUNS følger alltid regel 9. Brukerens særskilte godkjenning 06.10.2026
tillater retting/synkronisering av konkrete CURRENT-referanser i installerte
Claude-vakter og tilhørende hook-kommandoer. Andre globale innstillinger er urørt.

## Konsumerte vedtak 10.10.2026

De fire avgrensede Entry-edge-stegene og den endelige Entry-læringsundersøkelsen
(ENTRY_LEARNING_CURVE_20261010_001) er gjennomført og lukket; resultat og
bindinger står i den arkiverte NEXT_RUN_POLICY.json. De autoriserer ingen ny kjøring.
Operatørvedtaket 09.10 om uavhengig Entry-læring (observert markedsmål uten
Exit-estimat, trinnvis trening) består som grunnlag for etterfølgeren nedenfor.

## Operatørvedtak 11.10.2026: regel 1 åpnes for navngitte instrumenter

Brukeren vedtok: «Åpne regel 1 med andre instrumenter (det var initielt for å
ikke blande EURUSD men dette er parkert).» Bundet omfang: navngitte instrumenter
kan brukes som manifestbundne forskningsinputs og som forskningsmål i offline
backtest, herunder pooled/hierarkisk estimering av delte signaler over et panel
og et porteføljespor der et svakt signal måles på flere instrumenter. Hvert
instrument, hver kilde og hver periode forhåndsregistreres med kilde, serie,
hentemetode, tilgjengelighet, publikasjonslag og hashbundne bytes før bruk.
Native Entry-/Exit-kontrakter, serving og eventuell handel forblir XAUUSD til
et eget vedtak på målt evidens. Broker, collector, live/paper, ordre og spending
forblir stengt; ingen ny nedlastingsrute åpnes uten manifest.

Samme dag vedtok brukeren: (a) swing på D1 med 5 og 20 dagers horisont var
primærspor (18.10 setter M5/MTF/MBP som prosjektretning; gjeldende targetvalg
må bindes eksplisitt); (b) én native GPU-jobb og én CPU-forskningsjobb kan gå samtidig
innen CURRENT, hver under egen capped cgroup, minne- og trådgrense, aldri to av
samme slag; (c) OANDA-API brukes som manifestbundet lesetilgang til historiske
candles for navngitte instrumenter, aldri ordre eller kontoendring; (d)
candlestick-/mønsterfelt pauses ut av D1-forskningens inputsett uten sletting,
native beholder alle åtte familier. Programmet står i
docs/ENTRY_DIRECTION_SWING_PROGRAM_20261011.md.

## Operatørvedtak 26.12.2026: logg for selektiv retningsmodell

Brukeren vedtok «Ja, start loggen» for den fryste modellen i
`selective_direction_v1`. `gx1.scripts.log_selective_direction_v1` får lese
lukkede XAU_USD M5-stolper fra OANDA practice fra og med 30.06.2026 kl. 12
UTC, og en systemd-timer kjører den hvert femte minutt. Stolpene fra
01.07.2026 brukes som inndata og til å avgjøre prognoser som allerede er
logget. De brukes ikke til tilpasning, modellvalg eller treff på perioden
før loggen startet. Ingen prognose fylles inn i etterkant. Vedtaket åpner
ikke konto, ordre, handel, M1, andre instrumenter, øvrig TEST-lesing eller
andre faste jobber. Timeren kan stanses under en kjøring som krever tom vert:
`systemctl --user stop gx1-selective-direction-log.timer`.

Senere samme dag vedtok brukeren: «nei, vi skal ikke ha M5 pr. nå. stopp dette.
fortsett på ordrebok». Timeren er stanset og slått av før noen prognose ble
logget. Den startes ikke igjen uten nytt vedtak. Loggmappen bevares, og prisene i
den brukes ikke til trening eller vurdering. Vedtaket åpner lokal forskning på de 26
månedene med GC MBP-1 som ligger på disk. Det åpner ikke kjøp av data, GC i aktiv
profil, TEST, ordre eller handel.

## Operatørvedtak 11.10.2026 (kveld): forward-journal og native D1-kontekst

**Punkt 1 er stengt 30. desember 2026.** Regel 1 øverst gjelder: ingen leser eller scorer priser fra 1. juli 2026, heller ikke journalen.

Brukeren vedtok «Ja, gjør begge» på de to forslagene etter stage C:

(1) **Forward-journal.** Den frosne 68-feltsflaten (A-pristilstand, COT 088691,
kryss-panel over 11 OANDA-instrumenter, Treasury/VIX/GLD-drivere) med
swing_ridge h20/h5 på XAU D1 (H1-rute) scores én kalendermåned om gangen av
eieren `run-swing-forward-journal`: fit bare på rader hvis 20-dagersutfall
lukket før måneden, hver måned scores nøyaktig én gang, immutable hashlenkede
månedsfiler, utfall løses i egne filer, og et fullført journalår evalueres med
den forhåndsregistrerte innen-år-regelen. Journalen leser forseglet periode
etter 2026-07-01 bare for de navngitte manifestbundne kildene og bare til
`scored_end_utc` i policyblokken `forward_journal_20261011`; hver forlengelse
er en eksplisitt policyendring. Native TEST-split leses aldri. Ingen refit på
scorede rader, ingen flateendring, ingen prediktor innrømmes av journalen.
Dette er den eneste bekreftelsesruten for D1-signalet.

(2) **Native D1-kontekst og horisont.** Transformerens neste steg er ikke flere
epoker på 95-minuttersmålet. Vedtatt: observert markedsmål på 1/5/20
handelsdager (eksplisitt bundet etterfølger etter vedtaket 09.10) og en ny
kontekstfamilie med D1-posisjonering, kryss-panel og makrodrivere med samme
as-of-tilgjengelighet som forskningsflaten. Dette krever egen kontrakt,
signalmanifest, normaliseringseier, datasett-rebuild og treningsbudsjett;
ingenting av dette er lansert av vedtaket. Åtte eksisterende familier,
kausalitet, vakter og TEST-forsegling for tilpasning består. Designet står i
docs/NATIVE_D1_CONTEXT_HORIZON_DECISION_20261011.md.

## Operatørvedtak 12.10.2026: minimum native læring på D1-horisontmålet

Brukeren vedtok «ja gjør dette … Bruk minimum nå i starten for å se at alt
fungerer som det skal, så kan vi vurdere å legge på fler ting senere».
Bundet omfang (docs/NATIVE_D1_MINIMUM_LEARNING_PLAN_20261012.md): Entry-only
læring (Exit-tap og Exit-gradienter inaktive, samme bundle) på det observerte
markedsmålet ved 20 handelsdager som eneste mål i tapet, med 1 og 5 dager
observert; full native v10-funksjon på NATIVE_D1-generasjonens inputs; ett
seed; avgrensede faser smoke 256 → fit 1 024 → kurve 4 096 steg med
CONTROL4096-observasjoner; forhåndsregistrert gjennomgangsregel. Brukerens
forslag om å sløyfe M5-sekvens, candlestick-/mønsterfelt og M1-Exit er ikke
åpnet: regel 4, Multi-TF og Exit på M1 består. Ingen full epoke, full VAL,
seleksjon på CONTROL, hyperparametersøk, TEST-lesing eller launch utenfor
den bundne campaignen. Hver fase krever egen policybinding og budsjett.

## Operatørvedtak 14.10.2026: gjennomgang før epoke, retention-autoritet og mindre vindu

Brukeren bestilte en grundig gjennomgang før noen epokekjøring («lag deg fler
agenter og let aktivt etter feil/mangler/mismatches/opprydd og slett alt vi
ikke trenger»), vedtok «ja, dette må fikses på. Så klart skal vi kunne
godkjenne, og så klart skal vi slette opptil ca 256 GB om vi ikke trenger
dette», og presiserte «vi trenger ikke kjøre alle 5 årene med train/val og
test, vi kan ta et mindre utgangspunkt på f eks et år for å se om pipelinen er
good og justeringer trengs, før "stor trening"».

Bundet: (a) Retention-eieren er den eneste sletteruten (regel 9) og skal kunne
akseptere en plan: launch-kontrakten beskytter eksplisitt deklarerte leaves
(`retention_protected_leaves`), bare deklarerte nøkler er referanser, og et mål
som et gjeldende dokument navngir med absolutt sti nektes til dokumentet er
endret. Opprydding av ureferert, foreldet evidens inntil omtrent 256 GB er
vedtatt gjennom plan → godkjenn → utfør i bakgrunnen; målene og størrelsene
bokføres per bølge i docs/RUN_LOG.md. (b) Neste læringsfase bruker et
mindre kronologisk vindu (størrelsesorden ett år av TRAIN) før noen full
epoke; full epoke krever et læringssignal i det mindre vinduet og eget vedtak.
Ingen seleksjon på CONTROL, ingen TEST-lesing, ingen featurekassering,
training_enabled=false består. Agentene i gjennomgangen var leserettede;
Dette tidligere en-agent-kravet er avløst av18.10-vedtaket om koordinerte
agenter; én tung jobb og fryst kilde består.

## Operatørvedtak 17.10.2026: separat Transformer-/TCN-undersøkelse

Brukeren bestilte teknisk kartlegging, kvalifisering av korrigerte h20-mål og
en separat avgrenset GC/M5-sekvensstudie med liten Transformer og TCN.
Dette åpner kode og capped datakvalifisering i den nye bundne forskningsplanen,
ikke relansering av P0 eller automatisk trening. Native Transformer beholdes (fra 30.12.2026 i git-taggen archive/full-codebase-before-cleanup-20261230);
D1/h20 og GC/M5 skilles. Modellfits krevde egen binding i den arkiverte NEXT_RUN_POLICY.json
etter kvalifisering. All26GCmåneder er utvikling; TEST, native baseline/Exit,
handel, broker, spending og omfattende GPU-trening forblir lukket.

Samme17.10 godkjente brukeren avgrenset train/smoke på26månedersmaterialet etter
kontroll av informative features. Dette binder027/028: alle254 kvalifiserte
native markedsfelt og eksisterende F/L/V/basis/sesjon, fem kronologiske fold,
to faste lineære fits og128 steg hver for liten Transformer/TCN per fold,
maksimalt20fits/10nevrale fits,4G CPU-audit og1800s totalt. Ingen HPO eller
utvidelse. Makro med uavklart publisering og manglende signert flow fylles ikke.
Native h20/GPU/TEST og produksjon forblir lukket.

## Operatørpresisering 17.–18.10.2026: nytt rådatasett og én native epoke

Brukeren presiserte at CPU-ministudien ikke oppfylte oppgaven: nytt datasett fra
starten på26måneder med MBP-1 og alle genuine features i den faktiske native
Transformer-stien, deretter én full epoke (forventet12timer+). Dette er nytt
vedtak for en ny datasett-/treningsidentitet, ikke relansering av gamle planer.
H20 var beholdt i dette vedtaket;18.10 er M5-prisforløp hovedmål og H20 støtte.
Siste fordelingsønske er omtrent20måneder TRAIN og siste måneder
VAL/TEST; eksakte datoer bindes før normalisering/mål/trening. Alle26måneder
er tidligere undersøkt utvikling, så retrospektiv TEST er ikke urørt bekreftelse.
Brukeren ba også kontrollere full MBP-1-utnyttelse, herunder footprint og kausale
volumstøttede order-block-proxyer. Ukjent aggressor, manglende bokhistorikk og
ikke-observert dybde/ordreidentitet skal aldri konstrueres.

Én epoke er nå eksplisitt bestilt; den tidligere begrensede CPU-oppskriften og
kravet om enda et eget epokevedtak brukes ikke til å avvise denne bestillingen.
Før native launch består de faktiske datakvalitets-, mål-, kausalitets-,
normaliserings-, fersk-baseline-, paritets-, maskinvare- og campaign-gatene.
training_enabled=false er korrekt inntil en eksakt ny campaign er kvalifisert
og bundet. Ingen automatisk ekstra epoke/HPO, TEST fra juli, broker eller handel.
