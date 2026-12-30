# De fire fagfelt-modellene, versjon 1

Bestilt 30. desember 2026. **Planen og kravet ble låst og lagt på GitHub før modellene ble trent.** Resultatet føres inn nederst, og planen
endres ikke etterpå.

## Spørsmålet

Er bevegelsen de fire modellene finner sammen, større enn spreaden? Og blir varslene bedre når fire små modeller ser hvert sitt fagfelt,
enn når én modell ser alt?

Prøven er på fire timer. Alt kortere ligger under 0 for hele perioden i alle oppsettene vi har målt.

## Modellene

| Modell | Ser bare | Felt |
|---|---|---:|
| Struktur | nivåer, strukturbrudd og sveip på H1 og H4, gårsdagens topp og bunn, H4- og dagskanal | 20 |
| Prisform | topper og bunner, veker, kropp og avvisning på M15, H1 og H4 | 18 |
| Trend | tre glidende snitt, det tregeste på 20 H4-stolper, og tre avkastninger på inntil en dag | 6 |
| Regime og makro | uro, volum, klokke, nyheter og den tiårige statsnoten | 15 |

Alle fire får samme spørsmål ved slutten av hver M5-stolpe: Hvor langt fra neste åpning slutter prisen om fire timer, i H1-ATR og med fortegn?

- **Trærne er de samme som i `close_model` på fire timer:** LightGBM og CatBoost med samme innstillinger. De lærer av tydelige bevegelser,
  over 0,4 H1-ATR og kuttet på 3.
- **De lærer fra 2010 til et halvt år før runden.** De tre neste månedene bestemmer hvor mange trær det blir. De tre siste gir grensen for de 10 %
  sikreste, så andelen varsler blir omtrent 10 %. Hver runde tester to nye måneder.
- **Ingen felt velges på svarene.** Hver modell får alle sine felt i hver runde. Feltlisten ble låst etter at verdiene, ikke svarene, ble
  sammenlignet mellom 2015–2017 og 2022–2024. Fire felt ble holdt utenfor da.
- **Hver rad læres også opp ned.** Da kan en modell ikke lære at gull pleier å stige. Speilingen er kontrollert ved å snu hele prisbåndet
  og regne alle feltene på nytt.
- **Regime-modellen har bare en mening gjennom statsnoten.** Uro, volum, klokke og nyheter peker verken opp eller ned. Uten notepris tier den.
- **Ett tomt felt fylles.** Nyhetskalenderen slutter 30. juni 2026, så de siste fire handelsdagene vet ikke når neste nyhet kommer. Der brukes den
  vanlige ventetiden. Trærne ville ellers lest tomt som at nyheten kommer nå. Det gjelder 954 av 743 481 stolper.

## Slik legges de sammen

- **Samlet** (`TOGETHER`): Snittet av de fire svarene. Alle teller likt, og ingenting læres av hvordan de passer sammen. Når signalene er svake,
  er lærte vekter lett å lure. Derfor er dette hovedprøven.
- **Vektet** (`WEIGHED`): En femte modell ser de fire svarene og regimefeltene, og lærer hvem den skal høre på når. Dette er selve
  Mixture-of-Experts-delen. Den lærer bare av svar som ble gitt før prisene var kjent, fra 2013.
- **Én modell med alle 59 feltene** (`ONE_MODEL`) er kontrollen. Den kan ikke bestå.

## Kravet

Dommeren er `gx1/judge/net_move.py`, uten endringer. Den måler snittbevegelsen etter spread og uten gulloppgangen for de 10 % sikreste varslene.
Tallet må ligge sikkert over 0 både for 2016–juni 2026 og for 2022–juni 2026 alene.

1. **Hovedprøven er Samlet**, med 95 %-intervall.
2. **Fem prøver til:** Vektet og hver av de fire alene, med 99 %-intervall. Fem prøver gir fem sjanser til flaks, og derfor er kravet strengere.
3. **Oppdelingen hjelper** bare hvis Samlet minus kontrollen har et 95 %-intervall helt over 0 i begge periodene. Ellers vet vi det ikke. Dette
   avgjør ikke om noe består.

Vist ved siden av, uten å avgjøre noe: de fire uten én av dem, de 5 % sikreste, hvert år og fire kortere perioder, hva det ville gitt å bare
kjøpe i de samme stolpene, og forskjellen mot den lagrede `close_model`-kjøringen. Målingen kjøres én gang.

## Hva svaret betyr

- **Består den**, er den ikke bevist. Årene er brukt mange ganger. Da låses den uendret og prøves én gang på priser fra 1. januar 2027.
- **Stryker den**, justeres den ikke på de samme årene. Hverken felt, filter, vekter eller nivå endres for å få et bedre tall.
- **Prøven ser bare store virkninger.** En modell som i virkeligheten tjener 0,05 H1-ATR etter spread, består omtrent én av ni ganger. En som
  tjener 0,10, består knapt annenhver gang. En som ikke tjener noe, består omtrent én av hundre ganger. Det er regnet ut med 3 330 oppdiktede markeder.

## Slik kjøres den

```
bash scripts/gx1_capped_run.sh --class producer --mem 16G -- .venv/bin/python -m gx1.models.four_experts --out NY_MAPPE --workers 12
```

## Kontroller før kjøringen

- Hele løpet er prøvd med falske svar på de ekte feltene. Uten noe å finne sa dommeren nei til alt. Med et plantet mønster sa den ja.
- Tre uavhengige kontroller fant ingen feil som gir gale tall, og ingen fremtidskikking. De regnet alle tallene på nytt med egen kode.
- 22 feil ble plantet med vilje i kopier av koden. Testene i `tests/test_four_experts_v1.py` fanget alle.

## Resultat

Kjørt én gang, 30. desember 2026 kl. 23.50, etter at planen var låst i commit `306373402`. Mappen er `FOUR_EXPERTS_V1_20261230_001`.

**Ingen av de seks prøvene består.** Tabellen viser de 10 % sikreste varslene i H1-ATR, etter spread og uten gulloppgangen. Intervallene er på 95 %.

| Modell | Igjen 2016–juni 2026 | Igjen 2022–juni 2026 | Bevegelse fra 2022 | Spread fra 2022 | Riktig vei fra 2022 |
|---|---:|---:|---:|---:|---:|
| **Samlet (hovedprøven)** | −0,050 [−0,102, +0,000] | −0,032 [−0,102, +0,034] | +0,034 | 0,065 | 50,0 % |
| Vektet | −0,066 [−0,126, −0,008] | −0,047 [−0,133, +0,036] | +0,020 | 0,066 | 50,2 % |
| Struktur | −0,055 [−0,116, +0,010] | +0,010 [−0,074, +0,095] | +0,076 | 0,066 | 51,1 % |
| Prisform | −0,061 [−0,117, −0,005] | −0,044 [−0,117, +0,030] | +0,022 | 0,067 | 49,8 % |
| Trend | −0,042 [−0,081, −0,002] | −0,027 [−0,087, +0,028] | +0,035 | 0,062 | 50,4 % |
| Regime og makro | −0,070 [−0,118, −0,021] | −0,037 [−0,106, +0,034] | +0,025 | 0,063 | 51,0 % |
| Én modell med alle feltene (kontroll) | +0,014 [−0,059, +0,085] | −0,027 [−0,134, +0,078] | +0,041 | 0,069 | 51,1 % |

De fem sideprøvene krever 99 %, og med det er intervallene enda bredere. Ingen av intervallene ligger helt over 0.

### Svarene

1. **Bevegelsen er ikke større enn spreaden.** Samlet finner 0,047 H1-ATR før spread i hele perioden, og spreaden er 0,097. Fra 2022 er det
   0,034 mot 0,065.
2. **Oppdelingen er ikke vist å hjelpe.** Samlet minus kontrollen er −0,064 [−0,126, +0,001] for hele perioden og −0,004 [−0,101, +0,090] fra
   2022. Vi kan heller ikke si sikkert at den skader. Det øvre tallet for hele perioden havner over eller under 0 etter hvordan ukene trekkes.
3. **Å lære hvem man skal høre på, hjalp ikke.** Samlet minus Vektet er +0,016 [−0,040, +0,073] og +0,015 [−0,060, +0,089].
4. **Ingen av de fire skiller seg ut.** Tar vi bort én av dem, endrer Samlet seg med høyst 0,016, og ingen av forskjellene er sikre.
5. **Samlet er svakere enn `close_model` for hele perioden:** −0,086 [−0,158, −0,018]. Fra 2022 er forskjellen −0,090 [−0,187, +0,005], og den er ikke
   sikker. `close_model` velger 18 av sine egne 70 felt i hver runde. Vi vet derfor ikke om det er feltene eller oppdelingen som gjør forskjellen. `close_model` består heller ikke.

### Fant modellene retning i det hele tatt?

Dette sto ikke i planen og avgjør ingenting. Varslene ble flyttet et helt antall uker i tid, på alle mulige måter, for å se hva ren flaks gir.

- **De sikreste varslene til Samlet, Vektet og de fire er ikke sikkert bedre enn flaks** når vi regner med at det er sju modeller. Det gjelder både hele
  perioden og fra 2022.
- **Kontrollen er bedre enn flaks for hele perioden**, med 0,117 før spread, også når vi regner med sju modeller. Årene er brukt
  mange ganger før, så det er ikke et bevis. Det meste kommer fra 2016–2021. Fra 2022 er det 0,041, og det kan være flaks.
- **Over alle stolpene er det et svakt utslag** for Samlet i hele perioden: en sammenheng på 0,02 mellom svaret og bevegelsen. Litt av det er gulloppgangen,
  og det er altfor lite til å betale spreaden.

### Etterprøving

- Alle 450 treningene ble gjort på nytt med egen kode. Svarene ble like på alle 743 481 stolpene, og ikke ett varsel var annerledes.
- Tallene ble regnet på nytt fra prisene uten dommerens kode. Snittene er like til fjerde desimal.
- Tapet for hele perioden kommer ikke av noen få uker. Uten de fem verste og de fem beste ukene er Samlet −0,047. Fra 2022 er tapet så lite at fem
  uker avgjør fortegnet: Uten de fem verste er det +0,003.
- Hovedprøven var trolig skarpere enn planen sa. Med svingningene Samlet faktisk hadde, ville en modell som tjener 0,10, bestått den omtrent åtte av ti
  ganger, og en som tjener 0,05, omtrent én av fire. Dette er et anslag og gjelder ikke sideprøvene, som har strengere krav.
- `RESULT.json` lagrer også innstillinger denne kjøringen ikke brukte: `most_rows` 150000, `every`, `keep`, `twins`, `answer`, `objective` og `loss_function`.
  Den lærte av høyst 100 000 rader, som er grensen i `close_model.py`. Den brukte ikke feltvalg og hadde bevegelsen som fasit, slik planen sier.
- Andelen varsler er 10 % i snitt, men går fra 5 til 16 % mellom rundene for Samlet.

### Hva det betyr

De fire modellene legges bort slik de er. Felt, filter, vekter og nivå justeres ikke på de samme årene. Feltmodulene og treneren beholdes.

En prøve på nye priser tar lang tid. Med svingningene fra 2022 til 2026 må en modell som virkelig tjener 0,10 H1-ATR, måles i 2 til 5 år før den er sikkert
over 0 i halvparten av tilfellene. Tjener den 0,05, tar det 9 år eller mer. Dette er et anslag.
