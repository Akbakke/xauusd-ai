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

Ikke kjørt ennå.
