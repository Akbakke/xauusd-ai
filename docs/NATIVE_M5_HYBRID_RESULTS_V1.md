# GX1 · HYBRID v1 · avvist på kronologisk TRAIN

**25. desember 2026.** T1 gir bedre sannsynligheter for første retning enn den forhåndsvalgte regimehybriden i alle tre år. I 2024 er T1 også best på dette målet blant alle de sammenlignbare grenene. Behold den opprinnelige Transformeren og bruk T1 som felles forskningskontroll. Stopp oppskaleringen av denne kandidaten og spesialisten for oppfølging etter treff.

[Forhåndsbinding](NATIVE_M5_HYBRID_V1.md) · [Datakilder, klokker og indikatorkontroll](NATIVE_M5_HYBRID_INPUTS_V1.md) · [Alle tabeller, usikkerhet, kostnader og kvitteringer](NATIVE_M5_HYBRID_TABLES_V1.md)

## Tilførte de nye grenene retningsinformasjon?

Nei, forsøket dokumenterer ingen stabil merverdi for første retning. På 82 796 entydige førstetreff økte antall riktige fra 42 271 til 42 565, samtidig som begge sannsynlighetstap steg. Oppgang ble fanget 1 947 færre ganger og nedgang 2 241 flere ganger. T1 vant på betinget loggtap i 22 av 36 måneder, deriblant ni måneder i 2024.

| Senere utfall | U-tap T1 | U-tap regime | Δ regime minus T1 | T1 rett | Regime rett |
|---|---:|---:|---:|---:|---:|
| 2022 | 0,6931770 | 0,6932594 | +0,0000824 | 14 119 | 14 482 |
| 2023 | 0,6930681 | 0,6930975 | +0,0000294 | 13 623 | 13 651 |
| 2024 | 0,6922804 | 0,6930684 | +0,0007879 | 14 529 | 14 432 |
| 2022–24 | 0,6928390 | 0,6931423 | +0,0003032 | 42 271 | 42 565 |

Primærforskjellene er kandidat minus referanse. Lavere er bedre. Samme 10 000 parede uttrekk av fire sammenhengende kalenderuker innen hvert år. Høyre grense i 95 %-intervallet er også den ensidige korrigerte øvre grensen i familien med to primære hypoteser.

| Hypotese | U n | Δ loggtap | 95 % intervall | Δ Brier | 95 % intervall |
|---|---:|---:|---:|---:|---:|
| Regime mot T1, 2022–24 | 82 796 | +0,0003032 | [−0,0002803, +0,0009392] | +0,0001504 | [−0,0001411, +0,0004674] |
| Regime mot konstant, 2023–24 | 54 868 | −0,0000104 | [−0,0000415, +0,0000139] | −0,0000052 | [−0,0000207, +0,0000069] |

Begge intervallene for loggtap omfatter null. Regimeeffekten alene er **uavklart**. Kandidaten som helhet er **avvist** etter de låste kravene til retning, stabilitet, treff på oppgang, fortsettelser og helhet. Dette er ingen påstand om sikkert tap i alle markeder.

Regimet valgte opp 19 926 ganger (24,07 %), faktisk opp var 41 227 (49,79 %). Oppfanget andel var 25,37 % opp og 77,23 % ned, mot T1s 30,10 % og 71,84 %. På de 19 926 opp-prognosene anslo hybriden i snitt 51,14 % og observerte 52,50 %. Blant 62 849 utstedelser med U fra 40 til under 50 % var tilsvarende 47,83 % og 48,92 %. Den laveste ikke-tomme gruppen hadde bare 21 observasjoner og er for liten for en konklusjon.

På 81 905 felles rader traff siste times fortegn 41 968, T1 41 783 og hybriden 42 090. 891 manglet gyldig foregående time. 54 uendrede timer ble bokført som bom for regelen. Det er ingen sannsynlighet eller handelsøkonomi knyttet til denne harde referansen.

## Hva skyldtes bedringen mot grunnraten?

På 203 187 komplette timer gikk seksklasseloggtap fra 1,054154 ved tidligere grunnrate til 0,955915 ved regime og 0,934761 ved T1. Fordi sannsynligheten til riktig klasse er et produkt av de aktuelle betingelsene, er klassens loggtap summen av de maskerte deltapene. Vekt hvert deltap med antall støttede utfall delt på 203 187.

- For hybriden forklarte A **94,51 %** av gevinsten mot grunnrate. U bidro bare **0,09 %**. Resten var J og de to motsatte treffene. Det isolerte bidraget fra U var 0,0000885 per komplett time. For T1 var det 0,0002121. Kontrollen erstattet U med den tidligere grunnraten og beholdt A, J og begge R.
- Mot T1 tapte hybriden på alle fem deltap. Forskjellen i aktivitet forklarte 88,05 % av økningen på 0,021154 i seksklasseloggtap. Aktivitets-Brier gikk fra 0,191651 til 0,198463. Flerkategori-Brier gikk fra 0,506841 til 0,516008.
- Selvveiledet trening ga 350 flere riktige enn S0. U-loggtapet steg fra 0,692736 til 0,694048, og U-Brier fra 0,249795 til 0,250436. S tapte på U-loggtap i alle tre år. Aktivitets-Brier ble bedre fra 0,219037 til 0,211928. Gevinsten i A alene var større enn hele gevinsten i seksklasseloggtap.
- HYDRA ga U-loggtap 0,694153, MultiRocket 0,694681 og R 0,695866. R forbedret aktivitets-Brier mot begge enkeltbankene og tapte på retning mot begge. R var svakest i 2024 med 0,695755 og 13 854 rett av 27 940. S var svakest i desember med 0,697035 på 2 160 entydige utfall.
- T1 + S med lik vekt traff 42 904, flest av alle, men U-loggtap 0,692856 og U-Brier 0,249852 slo ikke T1. Den faste tregrenmodellen tapte på U-loggtap mot T1 + S og vant mot T1 + R og S + R. Ingen modell ble valgt i etterkant. S0s lille punktfordel mot T1 i loggtap, −0,000103 med 95 % intervall [−0,001107, +0,000865], er diagnostisk.

## Vekter og robusthet

Modellene leste bare sitt eget tidligere datagrunnlag. M5-sekvensene inneholder 96 observerte prisstolper og eksplisitte tidsavstander. T1 mottok 128 fryste Transformer-verdier. S0 og S brukte samme start. S fikk ett selvveiledet pass i hvert prefiks. De to mønsterbankene ble skalert hver for seg og projisert til 64 verdier hver. R gjenbrukte disse 128. Kode for [kanaler og encodere](../gx1/audit/native_m5_hybrid_encoders_v1.py), [sannsynligheter og vekter](../gx1/audit/native_m5_hybrid_v1.py) og [kronologisk utførelse](../gx1/audit/native_m5_hybrid_experiment_v1.py).

De tre hovedgrenene leverte samme arkiverte sannsynligheter til alle blandinger. 2022 var oppstart. Konstanten og regimet lærte av 27 928 tidligere entydige utfall før 2023 og 54 856 før 2024. I de aktive årene var gjennomsnittsvektene for T1, S og R 34,09 / 33,44 / 32,46 % mot 34,23 / 33,26 / 32,51 % ved konstant vekting. Ingen vekt oversteg 95 %. Mot like vekter var forskjellen i U-loggtap −0,0000310 [−0,0000662, −0,0000034]. Denne diagnostiske forskjellen kan også skyldes de lærte konstantleddene.

Nye relative volatilitetsgrupper var alle representert i hvert av de seks halvårene. Ingen av de 798 Holm-korrigerte testene for forverring slo ut ved 100 000 trekk. 216 forble uavklarte. 106 gruppekontraster manglet støtte og to hadde tomme uttrekk, med to tap per kontrast. Største dekkede økning mot T1 samlet var +0,002469 i mtf_UUUUU på 12 362 utfall. I 2024 var økningen +0,003888 på 5 214 i samme gruppe. Ingen korrigert skade er dokumentert. Tynne grupper begrenser hva vi kan utelukke.

## Rekkefølge og vendinger

Etter et observert treff hadde 31 681 starter entydig kjent tidligere side og 18 833 en entydig ny side. Inntil tolv tidligere starter kan nå et førstetreff ved samme slutt. Enighet teller én gang, motstrid og samtidig treff gir ingen side. Prognosen gjelder en ny time med ny pris og skala.

| Årsakse | Vendinger fanget av 9 057 | Fortsettelser fanget av 9 776 | Riktig | Netto mot fortsettelse |
|---|---:|---:|---:|---:|
| Fortsettelse | 0 | 9 776 | 9 776 | 0 |
| T1 | 4 148 | 5 478 | 9 626 | −150 |
| Regime | 4 303 | 5 391 | 9 694 | −82 |

Regimet vant 155 vendinger og tapte 87 fortsettelser mot T1. Det tok 4 303 vendinger, men varslet også 4 385 falske vendinger. I 2024 vant det 171 vendinger og mistet 172 fortsettelser mot T1. For begge treff i kjent rekkefølge ga betinget opp-ned mot ned-opp 2 306 av 4 374 for regime og 2 361 for T1. De 327 samtidige er med i begge berøringsmarginaler.

Første treff kom etter 32,08 minutter i snitt på 83 123 timer med treff. Ved begge grenser var siste treff etter 40,66 minutter fra start, 23,32 minutter etter første. Samtidig teller null minutters mellomrom. Gjennomsnittlig sluttendring var +0,0207 i pris, største oppgang 2,5418 og nedgang 2,5856. For hybridens valgte side var gunstig og ugunstig utslag 2,6123 og 2,5151. Ved treff på valgt side lå gjennomsnittlig ugunstig utslag før treff mellom 0,2988 og 0,3201 terskelenheter på 45 093 tilfeller. Rekkefølgen inne i M5 er ukjent. Dette er banefakta. Ingen nye prognosehoder for timing, MAE, topper, bunner, lokal FLAT eller de 288 bevarte horisontene ble trent.

## Egen RFIT-kontroll og historikk

[RFIT](../gx1/audit/native_m5_post_hit_recheck_fit_v1.py) endret bare hvilke treningsrader som bidro til det normaliserte tapet. Tidligere 40 945 ble sammenlignet med 9 134 fordelt på 3 041, 3 029 og 3 064. Samme 128 verdier, prior, skala, effektiv ridge, start og 12 Newton-steg. Prognoser for alle 106 901 senere halvårsvurderinger. På 41 637 entydige førstetreff falt treff fra 21 028 til 20 932.

| Halvår i andre del av året | Oppfølging U | Kontroll rett | Spesialist rett | Fortsettelse rett |
|---|---:|---:|---:|---:|
| 2022 | 3 199 | 1 623 | 1 624 | 1 661 |
| 2023 | 3 095 | 1 567 | 1 515 | 1 556 |
| 2024 | 3 350 | 1 732 | 1 712 | 1 738 |
| Samlet | 9 644 | 4 922 | 4 851 | 4 955 |

Spesialisten vant 998 og mistet 1 069 mot kontrollen. Tapet på 71 treff tilsvarer −0,74 prosentpoeng [−1,94, +0,22]. Loggtap steg med 0,004326 [0,002582, 0,006242]. Spesialisten tok 1 757 vendinger og beholdt 3 094 fortsettelser. RFIT er avvist. RFIT 001 stoppet før spesialisttilpasning ved ulik kontrollhash med åtte BLAS-tråder. 002 brukte IRECHECKs ene tråd for begge avlesningene, gjenskapte kontrollen og stoppet på arkivnøkler med ledende siffer. 003 brukte gyldige nøkler og verifiserte kontrollens prognoser før tilpasning. Alle tre engangsplanene er lukket.

| Eldre måling og SHA-256-prefiks på resultat | Kontrollert utvalg og observasjon |
|---|---|
| IREAD 001 · `e23053f6588e` | Direkte 1 350 verdier traff 29 257 av 40 945 (71,45 %) under tilpasning, senere 20 459 av 41 637 (49,14 %). De 128 fryste verdiene traff 22 632 (55,27 %) og 21 028 (50,50 %). |
| H1_T75_FIRST_SCORE 001 · `5ed0fa507c5d` | 42 107 av 82 796. På 81 905 med siste time 41 657 mot 41 968, −311. |
| H1_T75_SCORE 002 · `eb46b72e8324` | To berøringer. Felles aktivitet forklarte 99,46 % av Brier-bedringen 0,15664343 til 0,15372559. Denne dekomponeringen har annet mål enn seksklasseloggtap. |
| IRECHECK 001 · `e4314530f509` | 4 922 av 9 644, med 1 844 vendinger vunnet og 1 877 fortsettelser tapt mot å fortsette. |
| REGIME 001 · `eee381a37db2` | Den faste grensen på 26,1083374 basispunkter la 34 370 av 34 370 kvalifiserte tidspunkt i høy gruppe i første halvår 2026. |

## Etterprøvbarhet og stopp

Kildegrunnlag `57d295cd0`. Låst design, data og T i `18663ce57`, separate treninger og sammenligning i `c09734458`. [Mål](../gx1/audit/native_m5_hybrid_scores_v1.py), [rapport og beslutningsregel](../gx1/audit/native_m5_hybrid_comparison_v1.py) og [separat kontroll](../gx1/audit/native_m5_hybrid_check_v1.py). INITIAL uten oppdateringer, to WARM-steg og ett separat COLD-steg per årsmodell med identisk forventet tilstand. Hver faktisk kjøring krevde egen admisjon og brukte prosjektets ressursvakter. Den signerte telemetritjenesten ble tilgjengelig igjen etter fornyelse av den eksisterende GX1-portvideresendingen med uendrede endepunkter. Vertskontrollen ventet på Windows-tjenester. Ingen vakter ble svekket.

Under `/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001` finnes alle rå resultater lokalt. `M5_FIRST_PASSAGE_HYREPORT_20261225_001/RESULT.json` har SHA-256 `8fa7418e9d84a741e6f2a69589ef892a9c7f3ea28354c6a07ef36568e4073650`. Se `windows`, `months`, `contexts`, `contrasts`, `robustness` og `costs`. `M5_FIRST_PASSAGE_POST_HIT_HYBRID_CHECK_20261225_001/RESULT.json` har SHA-256 `257edd0939ab0e54145980ba2f08bc31861c679f6c0aff3c8832f115c146162a`. Den åpnet 28 fryste filer, rekonstruerte utfallsmasker og oppfølgingsklokker, avstemte alle tolv nye varianter i hvert år og gjenskapte begge primærintervaller med en egen blokkberegning. Den tidligere datakontrollen verifiserte klassene direkte fra M5 og mot de opprinnelige målene.

**Stopp ved fase E.** Det finnes ingen kvalifisert hybridmåling på 2025 eller første halvår 2026. Ny relativ volatilitetsfordeling for dette halvåret er uavklart. Den gjenbrukte TRAIN-aksen og overlappende vinduer gir ingen uavhengig bekreftelse. Ingen ny DEV, TEST, handel, kostnadssimulering eller kapitalbeslutning. Ingen dokumentert økonomisk fordel.
