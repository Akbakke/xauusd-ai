# GX1 · Kontroll av grunnlag, nett og ressursbruk

Se [vurderingen](NATIVE_M5_HYBRID_FAIR_RESULTS_V1.md), [alle måletabeller](NATIVE_M5_HYBRID_FAIR_TABLES_V1.md) og [forhåndsbindingen](NATIVE_M5_HYBRID_FAIR_V1.md). Alle tider er UTC. Ingen rådata eller modellvekter ligger i Git.

## Fra rå OHLC til T1

FXAUDIT 003 sammenholdt alle 283 363 opprinnelige TRAIN-tidspunkter i 2021–24 med arkivets native M5-rader, avslutning, MTF-klokker, siste kjente inngang og tilgjengelighet. Oppvarming er med i antallet unike stolper. Forrige slutt og forrige åpning, opp, ned og likhet, samt horisontene i den opprinnelige modellen er bevart. Se [inngangskontrakt og vindusregnskap](NATIVE_M5_HYBRID_INPUTS_V1.md).

| Tid | Bredde i T | Lukket historikk ved start | Unike stolper | Felter fra råpris | Aliaser kontrollert | Ukjent plassering | Avvik |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M5 | 16 | 826 030 | 283 378 | 40 | 30 | 67 | 0 |
| M15 | 64 | 276 257 | 94 535 | 40 | 1 | 6 | 0 |
| H1 | 96 | 69 875 | 23 725 | 40 | 2 | 0 | 0 |
| H4 | 96 | 17 932 | 6 276 | 40 | 2 | 0 | 0 |
| D1 | 252 | 2 999 | 1 283 | 40 | 4 | 0 | 0 |

Hvert felt ble sammenlignet i lagret FP32. M5- og H1-ATR ble også kontrollert direkte mot målbladets skala. I tillegg kommer rå RSI14 og kopien i signalet per klokke samt XAUUSD D1-avkastning over 1, 5 og 20 dager og realisert D1-volatilitet over 20 dager. Kravet om minst 471 avsluttede D1 ved kaldstart ble kontrollert før videre kjøring. Null spenn gir maskert plassering. Ingen eksterne makrofelt.

| Familie | Uavhengig beregnet på alle fem tidsrammer |
| --- | --- |
| chart_geometry_encoder | `close_position_range20` |
| momentum_flow_encoder | `rsi14_centered`, `mom_5_atr`, `mom_20_atr` |
| price_action_candle_encoder | `close_open_atr`, `mtf_candle_raw_body_signed_range`, `mtf_candle_raw_upper_wick_share`, `mtf_candle_raw_lower_wick_share`, `close_distance_below_high_range_fraction`, `close_range_observed` |
| session_regime_encoder | `session_change_flag` |
| smc_liquidity_encoder | `mtf_level_round_number_dist_50_atr`, `mtf_level_round_number_dist_100_atr` |
| structure_swing_encoder | `swing_dist_last_swing_high_atr`, `swing_dist_last_swing_low_atr`, `swing_bars_since_swing_high`, `swing_bars_since_swing_low` |
| trend_ema_encoder | `ema20_dist_atr`, `ema50_dist_atr`, `ema100_dist_atr`, `ema200_dist_atr`, `ema20_slope_atr`, `ema50_slope_atr`, `ema100_slope_atr`, `ema200_slope_atr`, `ema50_200_spread_delta_5_atr`, `ema_stack_aligned_v2`, `ema20_50_bull_state`, `ema20_50_cross_up`, `ema20_50_cross_down`, `ema50_200_bull_state`, `ema50_200_cross_up`, `ema50_200_cross_down`, `price_x_ema20_cross_up`, `price_x_ema20_cross_down`, `price_x_ema50_cross_up`, `price_x_ema50_cross_down`, `price_x_ema200_cross_up`, `price_x_ema200_cross_down` |
| vol_compression_encoder | `atr_bps_14` |

Full gjenlesing av T1 fra de arkiverte skjulte 128 verdiene på alle utstedelser. Et separat rått modellpass kontrollerte tre utvalgte rader i hver årsmodell i den opprinnelige geometrien på 256. Ved derivasjon brukes en annen batch på 32, derfor vises forskjellen i U separat. Tall for gradientkontakt gjelder inngangsposisjoner, inkludert gjentatte felt. Det er ingen opptelling av uavhengige signaler.

| År | Alle prognoser | Største avvik T1 | Numeriske med kontakt | Innebygde med kontakt | U-avvik ved derivasjon | Byttet side | U påvirket ved rute- og encoderbytte |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2022 | 70 881 | 0,0000000 | 1 795 / 1 795 | 26 / 26 | 0,0000031743 | 0 | 14 / 14 og 48 / 48 |
| 2023 | 70 684 | 0,0000000 | 1 795 / 1 795 | 27 / 27 | 0,0000008836 | 0 | 14 / 14 og 48 / 48 |
| 2024 | 70 943 | 0,0000000 | 1 795 / 1 795 | 26 / 26 | 0,0000018197 | 0 | 14 / 14 og 48 / 48 |

| År | Kontrollrad UTC | Giver UTC | U fryst | U i derivatberegningen |
| --- | --- | --- | --- | --- |
| 2022 | 2022-01-02 23.05 | 2021-12-26 23.05 | 0,5207296 | 0,5207264 |
| 2022 | 2022-07-03 23.50 | 2022-06-26 23.50 | 0,5004313 | 0,5004300 |
| 2022 | 2022-12-30 03.15 | 2022-12-23 03.15 | 0,4856746 | 0,4856740 |
| 2023 | 2023-01-02 23.05 | 2022-12-26 23.05 | 0,5368591 | 0,5368596 |
| 2023 | 2023-07-03 09.05 | 2023-06-26 09.05 | 0,4978130 | 0,4978139 |
| 2023 | 2023-12-29 19.40 | 2023-12-22 19.40 | 0,4904127 | 0,4904121 |
| 2024 | 2024-01-01 23.05 | 2023-12-25 23.05 | 0,5148607 | 0,5148605 |
| 2024 | 2024-07-01 20.00 | 2024-06-24 20.00 | 0,5143851 | 0,5143860 |
| 2024 | 2024-12-30 20.20 | 2024-12-23 20.20 | 0,4884509 | 0,4884527 |

## Hva skjer når informasjon gjøres eldre

FXPROBE 002 gjorde 1 440 framoverpass uten vektendringer. 8 192 faste plasseringer per år og én utskifting om gangen. Siste observerbare giver minst en uke tilbake ga henholdsvis 8 124, 8 106 og 8 107 ulike giverindekser. Gjenbruk ved hull beholder alle 24 576 prognosepar. Alle de 14 byttene endret U på samtlige rader. 9 548 hadde entydig utfall. Δ er byttet minus original T1, så negativt betyr lavere tap etter byttet. Intervallene er eksplorative, uten korreksjon for 14 målinger.

| Rute | Snitt absolutt ΔU | Δlogg | 95 % nedre | 95 % øvre | ΔBrier | Δlogg 2022 | 2023 | 2024 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chart_geometry_encoder | 0,0020208 | 0,0000710 | -0,0000154 | 0,0001908 | 0,0000356 | 0,0001005 | 0,0000953 | 0,0000172 |
| momentum_flow_encoder | 0,0084477 | 0,0002517 | -0,0001521 | 0,0006991 | 0,0001253 | -0,0000038 | 0,0004459 | 0,0003211 |
| price_action_candle_encoder | 0,0014025 | -0,0000667 | -0,0001597 | 0,0000414 | -0,0000332 | -0,0001451 | -0,0000173 | -0,0000355 |
| session_regime_encoder | 0,0018215 | 0,0001299 | 0,0000098 | 0,0002443 | 0,0000646 | 0,0003295 | 0,0000703 | -0,0000145 |
| smc_liquidity_encoder | 0,0092452 | -0,0003434 | -0,0009094 | 0,0002304 | -0,0001715 | -0,0000831 | -0,0006807 | -0,0002776 |
| structure_swing_encoder | 0,0076472 | -0,0001957 | -0,0007570 | 0,0003673 | -0,0000982 | 0,0000552 | -0,0005044 | -0,0001485 |
| trend_ema_encoder | 0,0047749 | -0,0001241 | -0,0003286 | 0,0001403 | -0,0000618 | -0,0002619 | -0,0003041 | 0,0001920 |
| vol_compression_encoder | 0,0061523 | -0,0004607 | -0,0008125 | -0,0000550 | -0,0002307 | -0,0006439 | -0,0005455 | -0,0001916 |
| native_D1 | 0,0013263 | 0,0001056 | 0,0000284 | 0,0002001 | 0,0000525 | 0,0002730 | 0,0000670 | -0,0000266 |
| D1 | 0,0031951 | 0,0002105 | 0,0000446 | 0,0004027 | 0,0001045 | 0,0004762 | 0,0002320 | -0,0000803 |
| H1 | 0,0032875 | -0,0000407 | -0,0001757 | 0,0001517 | -0,0000205 | -0,0002585 | -0,0000904 | 0,0002291 |
| H4 | 0,0028144 | -0,0000672 | -0,0002157 | 0,0000769 | -0,0000336 | -0,0001687 | 0,0001248 | -0,0001519 |
| M15 | 0,0036456 | 0,0001231 | -0,0000602 | 0,0003217 | 0,0000612 | -0,0000624 | -0,0000006 | 0,0004324 |
| M5 | 0,0149801 | -0,0002537 | -0,0010173 | 0,0005005 | -0,0001258 | -0,0003801 | -0,0006725 | 0,0002844 |

Byttet kan bryte den innbyrdes sammenhengen mellom felt. Et resultat her sier noe om hvordan T1 reagerer på inngrep. En ulik prognose viser kontakt. Endret senere tap må vurderes separat. Testen fjerner ingen familie, lærer ingen ny Transformer og isolerer ikke hvert enkelt EMA- eller RSI-felt.

## Hva TS2Vec faktisk brukte

Hver årsmodell starter på nytt. Prefiksbesøkene overlapper mellom år. Ingen trening fra WARM-vektene. Samme 96-utsnitt og masker på tvers av bredde, MTF og tilleggsoppgave. På 192 trekkes nye utsnitt. Siste M5 kan bidra som kontekst uten å være i direkte kontrast.

| Arm | År | Eksempler | Steg | Parametere i encoder | Direkte ved t | Synlig t venstre / høyre | Inputgradient t begge utsnitt | Rekonstruksjon med gradient | U endret av 64 | Snitt absolutt ΔU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fxorig | 2022 | 70 590 | 2 206 | 637 824 | 2 513 | 1 243 / 4 078 | 5 321 | 0 | 64 | 0,0155719 |
| fxorig | 2023 | 141 736 | 4 430 | 637 824 | 5 041 | 2 502 / 8 447 | 10 949 | 0 | 64 | 0,0097346 |
| fxorig | 2024 | 212 420 | 6 639 | 637 824 | 7 932 | 3 990 / 12 757 | 16 747 | 0 | 64 | 0,0082916 |
| fxcompact | 2022 | 70 590 | 2 206 | 65 744 | 2 513 | 1 243 / 4 078 | 5 321 | 0 | 64 | 0,0153412 |
| fxcompact | 2023 | 141 736 | 4 430 | 65 744 | 5 041 | 2 502 / 8 447 | 10 949 | 0 | 64 | 0,0095084 |
| fxcompact | 2024 | 212 420 | 6 639 | 65 744 | 7 932 | 3 990 / 12 757 | 16 747 | 0 | 64 | 0,0070147 |
| fxlong | 2022 | 70 590 | 2 206 | 637 824 | 1 197 | 575 / 2 451 | 3 026 | 0 | 64 | 0,0178209 |
| fxlong | 2023 | 141 736 | 4 430 | 637 824 | 2 347 | 1 130 / 4 976 | 6 106 | 0 | 64 | 0,0106187 |
| fxlong | 2024 | 212 420 | 6 639 | 637 824 | 3 929 | 1 911 / 7 608 | 9 519 | 0 | 64 | 0,0085965 |
| fxmtf | 2022 | 70 590 | 2 206 | 640 640 | 2 513 | 1 243 / 4 078 | 5 321 | 0 | 64 | 0,0133986 |
| fxmtf | 2023 | 141 736 | 4 430 | 640 640 | 5 041 | 2 502 / 8 447 | 10 949 | 0 | 64 | 0,0064982 |
| fxmtf | 2024 | 212 420 | 6 639 | 640 640 | 7 932 | 3 990 / 12 757 | 16 747 | 0 | 64 | 0,0045304 |
| fxmarket | 2022 | 70 590 | 2 206 | 637 824 | 2 513 | 1 243 / 4 078 | 5 321 | 70 590 | 64 | 0,0161134 |
| fxmarket | 2023 | 141 736 | 4 430 | 637 824 | 5 041 | 2 502 / 8 447 | 10 949 | 141 736 | 64 | 0,0100693 |
| fxmarket | 2024 | 212 420 | 6 639 | 637 824 | 7 932 | 3 990 / 12 757 | 16 747 | 212 420 | 64 | 0,0082973 |

Siste tolv stolper i de to viste lengdene. Direkte teller ett overlapp per par. Skjult gradient teller bidragene fra begge utsnitt. Inngangsgradient teller synlige observasjoner med gradient i hvert utsnitt, også utenfor direkte overlapp. FXMARKET fikk dessuten gradient til den latente representasjonen for alle 424 746 rekonstruksjoner og null til det skjulte punktet ved t.

| Arm | Posisjon | Direkte par | Skjult gradient | Synlige | Inngangsgradient |
| --- | --- | --- | --- | --- | --- |
| fxorig | t−11 | 150 552 | 301 104 | 212 421 | 212 421 |
| fxorig | t−10 | 140 420 | 280 840 | 200 471 | 200 471 |
| fxorig | t−9 | 130 180 | 260 360 | 189 826 | 189 826 |
| fxorig | t−8 | 119 506 | 239 012 | 177 929 | 177 929 |
| fxorig | t−7 | 108 439 | 216 878 | 164 540 | 164 540 |
| fxorig | t−6 | 96 436 | 192 872 | 150 901 | 150 901 |
| fxorig | t−5 | 84 031 | 168 062 | 134 963 | 134 963 |
| fxorig | t−4 | 71 121 | 142 242 | 118 331 | 118 331 |
| fxorig | t−3 | 58 422 | 116 844 | 101 159 | 101 159 |
| fxorig | t−2 | 44 744 | 89 488 | 81 680 | 81 680 |
| fxorig | t−1 | 30 251 | 60 502 | 59 131 | 59 131 |
| fxorig | t | 15 486 | 30 972 | 33 017 | 33 017 |
| fxlong | t−11 | 83 995 | 167 990 | 135 896 | 135 896 |
| fxlong | t−10 | 77 775 | 155 550 | 128 519 | 128 519 |
| fxlong | t−9 | 71 175 | 142 350 | 119 731 | 119 731 |
| fxlong | t−8 | 64 764 | 129 528 | 111 194 | 111 194 |
| fxlong | t−7 | 58 558 | 117 116 | 102 087 | 102 087 |
| fxlong | t−6 | 51 849 | 103 698 | 92 898 | 92 898 |
| fxlong | t−5 | 45 017 | 90 034 | 83 343 | 83 343 |
| fxlong | t−4 | 37 906 | 75 812 | 71 381 | 71 381 |
| fxlong | t−3 | 30 444 | 60 888 | 60 404 | 60 404 |
| fxlong | t−2 | 23 224 | 46 448 | 48 153 | 48 153 |
| fxlong | t−1 | 15 577 | 31 154 | 34 636 | 34 636 |
| fxlong | t | 7 473 | 14 946 | 18 651 | 18 651 |

Ved følsomhetsprøven ble de sju priskanalene ved t byttet samlet til verdier tolv observerte stolper tidligere på 64 isolerte rader per år. Både representasjon og U endret seg på alle prøvene. Dette er en teknisk responsprøve. Den utgjør ingen naturlig kontrafaktisk prisbane.

## Forutsetninger for sammenligning

| År | Modne TRAIN | Siste treningsrad | Moden ved | Første prognose | Siste prognose | Siste timesfasit | T SHA-256, prefiks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2022 | 70 590 | 2021-12-30 23.55 | 2021-12-31 23.55 | 2022-01-02 23.05 | 2022-12-30 22.00 | 2022-12-30 22.00 | 25658f1a79ac |
| 2023 | 141 736 | 2022-12-30 22.00 | 2022-12-31 22.00 | 2023-01-02 23.05 | 2023-12-29 22.00 | 2023-12-29 22.00 | 1d48d465b478 |
| 2024 | 212 420 | 2023-12-29 22.00 | 2023-12-30 22.00 | 2024-01-01 23.05 | 2024-12-30 23.55 | 2024-12-31 00.55 | e433da5bbe3e |

De seks grenene med likt prisgrunnlag har identisk T-hash innen år. 1 088, 448, 448, 2 144, 640 og 2 656 felt med T. Lik L2-verdi gir ikke nødvendigvis lik effektiv regularisering når antall og korrelasjon mellom felt varierer. Hver komprimert v1-bank ble rekonstruert før evaluering uten projeksjon. De separate PCA-variantene fra tidligere er gjenbrukte prognoser.

| Bank | År | Felt | Aktive | Maks avvik TRAIN | Maks avvik senere | Frosset tilstand, SHA-256 prefiks |
| --- | --- | --- | --- | --- | --- | --- |
| fxmr | 2022 | 2 016 | 2 012 | 0,0000000 | 0,0000000 | 0971a132c9ca |
| fxmr | 2023 | 2 016 | 2 012 | 0,0000000 | 0,0000000 | 59a19db94a88 |
| fxmr | 2024 | 2 016 | 2 012 | 0,0000000 | 0,0000000 | b01cb66a08ac |
| fxhd | 2022 | 512 | 512 | 0,0000000 | 0,0000000 | 75334aafc6d6 |
| fxhd | 2023 | 512 | 512 | 0,0000000 | 0,0000000 | 9c5d1c38b97f |
| fxhd | 2024 | 512 | 512 | 0,0000000 | 0,0000000 | 77fcf2442b90 |

## Ressurser og numerikk

Årets bredde er antall kolonner før det logistiske hodet. Kolonnene for avlesning viser batchtid delt på alle 212 508 utstedelser og FP64-størrelsen av hodet inkludert TRAIN-statistikk i 2024. For encoder vises tilsvarende mikrosekunder per tidsstempel bare der det finnes eget tidsmål. FXORIG beregnet også utgangene til FXZERO og FXPOOL. Bankene bruker gjenlagrede transformasjoner. En tankestrek betyr ingen separat måling. Ingen av disse tidene måler forsinkelse i livebruk.

| Arm | Bredde | Maks steg i hode | Maks rågradient | Avlesning μs | Encoder μs | Hode KiB | Sekunder til fit av hoder |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fxorig | 320 | 8 | 4.56e-08 | 1,276 | 147,822 | 17,58 | 8,2 |
| fxcompact | 128 | 7 | 1.59e-08 | 0,653 | 50,432 | 7,08 | 3,2 |
| fxzero | 320 | 7 | 1.02e-07 | 1,301 | – | 17,58 | 8,0 |
| fxpool | 320 | 7 | 4.85e-08 | 1,278 | – | 17,58 | 7,9 |
| fxlong | 320 | 8 | 6.91e-08 | 1,412 | 82,881 | 17,58 | 8,2 |
| fxmtf | 320 | 7 | 7.63e-08 | 1,410 | 77,598 | 17,58 | 8,1 |
| fxmr | 2 016 | 10 | 6.59e-08 | 11,288 | – | 110,33 | 110,2 |
| fxhd | 512 | 6 | 4.95e-08 | 2,354 | – | 28,08 | 13,6 |
| fxr | 2 528 | 11 | 7.37e-08 | 14,048 | – | 138,33 | 163,4 |
| fxraw | 1 088 | 10 | 8.67e-08 | 5,939 | – | 59,58 | 41,6 |
| fxsplus | 448 | 10 | 6.61e-08 | 1,961 | – | 24,58 | 11,9 |
| fxzplus | 448 | 10 | 7.09e-08 | 1,957 | – | 24,58 | 12,4 |
| fxmrplus | 2 144 | 11 | 7.67e-08 | 12,092 | – | 117,33 | 124,4 |
| fxhdplus | 640 | 9 | 6.53e-08 | 3,065 | – | 35,08 | 19,2 |
| fxrplus | 2 656 | 12 | 8.57e-08 | 14,810 | – | 145,33 | 179,3 |
| fxmarket | 320 | 8 | 9.19e-08 | 1,435 | 74,698 | 17,58 | 8,1 |

Tidsmålet for hodet inkluderer initialgradienten. FXORIG har 637 824 encoderparametere i FP32, om lag 2,43 MiB per år. Avleseren og eventuelle lagrede representasjoner kommer i tillegg. I CUDA-utførelsen evalueres den samme tidskonvolusjonen med ett matriseprodukt, med nuller utenfor vinduet. CPU-test med direkte konvolusjon kontrollerte utgang, inngangsgradient og alle parametergradienter innen rtol 1e−5 og atol 1e−6 for fire lengder. Vi har ikke målt bitlikhet med referansens CUDA-kjerne.

Sekunder er terminalens wall_seconds. RSS er prosessens topp. CUDA er PyTorch-topp for reservert minne der registrert. Filer omfatter også komprimerte representasjoner og starttilstander. Summen for 22 fullførte jobber er 9935,7 sekunder uten kvalifisering, avbrudd og arkivering. De 61 filene utgjør 7,324 GB.

| Rolle | Tid s | RSS MiB | CUDA MiB | Oppdateringer | Filer | MiB | Kilde | Terminal SHA-256, prefiks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fxaudit | 72,5 | 4522,3 | 3032,0 | 0 | 1 | 17,2 | 0f2b74419 | 8edd08bc7127d8ff |
| fxinit | 52,5 | 1374,9 | 296,0 | 0 | 3 | 29,1 | 4f1e2b836 | 43d58ea172071e90 |
| fxwarm | 28,3 | 1767,2 | 480,0 | 30 | 3 | 90,9 | 4f1e2b836 | a22519d284aedac1 |
| fxcold | 28,0 | 1777,3 | 330,0 | 15 | 3 | 90,9 | 4f1e2b836 | 9f26de8d2e8b1a1f |
| fxorig | 1392,9 | 4088,9 | 302,0 | 13 353 | 3 | 2146,5 | 4f1e2b836 | 0526751f7bfa2f70 |
| fxcompact | 865,6 | 2060,4 | 178,0 | 13 348 | 3 | 18,5 | 4f1e2b836 | 62fe9a7b280c9144 |
| fxzero | 109,7 | 1896,3 | – | 79 | 3 | 740,2 | 4f1e2b836 | ac203e2d8e5241c1 |
| fxpool | 45,7 | 1882,9 | – | 72 | 3 | 17,8 | 4f1e2b836 | 94121dc7ba5fde81 |
| fxlong | 1233,3 | 2565,2 | 752,0 | 13 359 | 3 | 24,6 | 4f1e2b836 | 83666d4540e0c0d5 |
| fxmtf | 1160,3 | 2567,2 | 306,0 | 13 344 | 3 | 24,6 | 4f1e2b836 | 5291d296eb4cc045 |
| fxmr | 1002,0 | 6923,6 | – | 106 | 3 | 2856,8 | 4f1e2b836 | 4138f5ab1709bc4b |
| fxhd | 329,7 | 2392,3 | – | 63 | 3 | 765,0 | 4f1e2b836 | 59dad9f806d5163d |
| fxr | 231,6 | 7533,7 | – | 109 | 3 | 18,1 | 4f1e2b836 | 1f219725ec9d3bcd |
| fxraw | 62,4 | 3889,6 | – | 110 | 3 | 17,9 | 4f1e2b836 | 673aa2c55909a46c |
| fxsplus | 52,9 | 2031,8 | – | 103 | 3 | 17,8 | 4f1e2b836 | fccbe57d29bf1f3e |
| fxzplus | 37,6 | 2029,4 | – | 103 | 3 | 17,8 | 4f1e2b836 | 4a24d25fb40118ec |
| fxmrplus | 183,9 | 6519,6 | – | 120 | 3 | 18,0 | 4f1e2b836 | 00c1c4680ac25ab1 |
| fxhdplus | 47,2 | 2506,4 | – | 100 | 3 | 17,8 | 4f1e2b836 | 7fa4cd99fdfd3188 |
| fxrplus | 250,0 | 7908,6 | – | 119 | 3 | 18,1 | 4f1e2b836 | 718ae411004149a0 |
| fxmarket | 1561,1 | 2598,3 | 390,0 | 13 354 | 3 | 24,6 | 4f1e2b836 | 5c5829347df27662 |
| fxprobe | 847,1 | 4839,0 | 1120,0 | 0 | 3 | 12,8 | 6bcd68eec | c740effc95661eea |
| fxscore | 341,4 | 2260,1 | – | 0 | 0 | 0,0 | 6bcd68eec | 61bd10feed4e91de |

## Kjede og avbrudd

Lokal rot er `/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001`. Bruk `NEXT_RUN_POLICY.json` under `current_work.direction_low_adverse_work.paired_path_goal.direction_program.hybrid_fair_v1` for planen og rollelisten. Hver rolletast på toppnivå peker til PLAN, CLAIM, TERMINAL, RESULT, SOURCE og FINAL med eksakt SHA-256. Årsfiler har dessuten hash per array i RESULT. Fryste data, mål, nett og prognoser forblir lokale.

Alle 22 vellykkede kjøringer fikk egen vertskontroll, preflight, separat siste inspeksjon, én invokasjon, arkiver og gjenlesing. Kildebevis er avstemt mot riktig revisjon. 527 ulike kildefiler, 12 578 SOURCE-medlemmer og 281 FINAL-medlemmer med gjentakelser på tvers av kjøringer. Ytterligere seks arkiver med 1 746 medlemmer dekker de tre avbruddene. Oppsummert 25 forbrukte planer og 50 verifiserte arkiver. En ubenyttet kildekvalifikasjon fikk ingen plan.

- FXAUDIT 001 krevde klokken day_mature_ns fra en leser som bare leverer input. 002 ble stanset i kvalifiseringen før plan og claim. 003 brukte utstedelse pluss 24 timer og sjekket hver prefiksnøkkel mot T1.
- FXINIT 001 ble stoppet eksternt etter 84 målinger da signert Windows-telemetri uteble innen to sekunder. Ingen modellfil, jobbresultat eller terminal fra arbeideren. GUARD_STOP registrerer avbruddet. To ferske målinger tok 567 ms hver før ny kvalifisering. 002 beholdt alle grenser og fullførte.
- FXPROBE 001 møtte flere prognoser med samme giver rundt markedsbrudd. 002 leste unike kilder og tilbakeførte dem til hver opprinnelig posisjon. Ingen prognoser fjernet.
- Ved to midlertidige vertssperrer ventet kjeden på ny full inspeksjon før arbeidet fortsatte. Ingen prosesser ble avsluttet for å få godkjenning.

## Identifikasjon av resultatfiler

Filprefikser etter ordenen 2022, 2023, 2024. FXAUDIT har én felles FOUNDATION.npz og FXSCORE har bare det aggregerte resultatet. FXSCORE leser de fryste prognosene og reproduserer hovedtap, tidsnøkler, masker og parede intervaller. Den andre kontrollberegningen av intervallene stemte innen 1e−12. Tre agenter leste aggregerte kvitteringer separat for dataprefikser, TS2Vec og statistikk. Dette gir en intern verifikasjon på utviklingsdata.

| Rolle | Resultat SHA-256, prefiks | Årsfilenes SHA-256, prefikser |
| --- | --- | --- |
| FXAUDIT_20261225_003 | 61da5b57d299a3bf | 7ab5e93637963b42 |
| FXINIT_20261225_002 | bb47962cea3246ac | 4f0cf05a68f1f970 · 37a95b3691c084ed · 0378086c4a069ba6 |
| FXWARM_20261225_001 | 69255044c0428c9c | 4b4f2e7581206060 · dfd5ce2ad458781b · 81711f6779f52c86 |
| FXCOLD_20261225_001 | 98dae38f46b64d39 | b4ae3cc6d2ddfc02 · 791c2da43e3d9f87 · 2b0e5f59cf0a8f25 |
| FXORIG_20261225_001 | 648efe1294abd07a | 85f0e149d86b8681 · b2adc2b416aa8e82 · 178391606d41c812 |
| FXCOMPACT_20261225_001 | b2031a7e501a542c | d781fcd83f0420b3 · 6233c8a42106d89e · 1a9ac328c8fd2bfc |
| FXZERO_20261225_001 | ee49bb2d89b6318e | 05945cf68599d6a3 · 8e4f5260dfaf1dc8 · a316fab372bb963d |
| FXPOOL_20261225_001 | 302de36b19470280 | 6463ec5b5d7024b0 · fefea16aea248fea · f793745b08b36b46 |
| FXLONG_20261225_001 | 8bcfa9b7f4c92c42 | fc39b2018a3dc2f1 · f3539397914ea18e · 8b14e334c8d34b0d |
| FXMTF_20261225_001 | 632f8f22b3842501 | 02db84f3da6f9e14 · 40b6d41a72879108 · 9fbe0c57a98b9cee |
| FXMR_20261225_001 | 8120769cc401b6ef | 9c29593cdd0c1977 · 1a7d2560065a9b9b · aab3a77845dc0582 |
| FXHD_20261225_001 | ff2b85d27063c677 | ecb2a8999df0c649 · 70ad213dd98fb208 · 1826ef6fbadbb6c4 |
| FXR_20261225_001 | f0b8244ae35f595d | 9e024adb6dfbe9cc · 338dfd3b53f14c68 · 59705db562ab1b63 |
| FXRAW_20261225_001 | 78c8a3d3685bff94 | f246bcb6d469ef1c · 36b304d8ab7b1e9d · c8caca4503de755d |
| FXSPLUS_20261225_001 | a4c691e5bdea937c | 47ed834e95aa2fe1 · 116447c59d91602a · 098f155ac50a2b0e |
| FXZPLUS_20261225_001 | 4572ca5d22a6bfc5 | f404328428ca2aa4 · f985fa094af49b32 · c9328c52c0f3bb05 |
| FXMRPLUS_20261225_001 | 973078fc8ce5b823 | 9c9d617dfe42bfa3 · 982f8380694182ce · 7172a29e18c4b08f |
| FXHDPLUS_20261225_001 | 241f46a813d392bc | 4193e964389e3fc8 · 010d72349e63ab0b · 3fc5188974d8a95e |
| FXRPLUS_20261225_001 | 9502f8b3e11b2a97 | 0fd4ad69c295f84e · 4b337f744729394c · b2aa5ec1ea578fdd |
| FXMARKET_20261225_001 | 52e73620d07e1436 | 804afcc78ec086ff · 16ea82b10d7845b8 · b3ff20508bdf9724 |
| FXPROBE_20261225_002 | 7883eec1498ada3a | 3cec3fcd3f3c565c · b340c625d505a4e9 · db74acfaf8cfa11d |
| FXSCORE_20261225_001 | 75ac73353e103108 | – |

Full FXSCORE-resultathash er `75ac73353e1031080853eca1b64149db982b8c0d4841ff5bc56b70223826f040`. Terminalen er `61bd10feed4e91de7dee8f2e0ae75554dd8e7443cccc8a58c1934609b5b9397b`.
