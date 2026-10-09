# Specyfikacja danych syntetycznych: kołek widziany z kamery na chwytaku robota

> Realizacja: `scripts/synthetic/generate_outdoor_dataset.py` (+ `outdoor_scene.py`).
> Różnice względem tekstu poniżej: model kołka to `assets/erc_probe.glb` (ten sam układ osi
> co opisany `kolek.stl`), nazwa datasetu BOP/YOLO to `probe`, model palca chwytaka to
> `assets/gripper_claw.stl`, a jego położenie względem kamery jest dopasowane do zdjęć
> (`scripts/calibration/fit_gripper_pose.py` → `data/calibration/gripper_pose.json`).
> Mocowanie chwytaka jest przybliżone białymi klockami w dolnych rogach kadru.
>
> Zmiany po przeglądzie:
> - nogi z butami i kostka z AprilTagami trafiły do prawdziwych zdjęć przypadkiem - generator ich nie dodaje;
> - więcej fałszywych pozytywów: paliki ze szpicem, plastikowe paliki, rury PVC, pręty zbrojeniowe,
>   butelki, puszki, markery, śrubokręty, trzonki narzędzi, rolki tektury (część tuż obok sondy,
>   część wbita w ziemię) oraz ~10% scen bez sondy;
> - wszystkie fazy podnoszenia: poszukiwanie (0.45-1.2 m), naprowadzanie (0.12-0.45 m), chwyt
>   (palce wokół głowicy wbitej sondy albo w poprzek leżącej, tuż przed i w trakcie zamykania),
>   wyciąganie z ziemi (czubek jeszcze w ziemi -> v = 0), podnoszenie i przenoszenie w chwytaku;
> - płaska krawędź palców jest po wewnętrznej stronie chwytaka.

## 1. Cel

Wygenerować w BlenderProc obrazy RGB z adnotacjami (format BOP, potem YOLO-pose z 4 punktami kluczowymi na osi kołka), naśladujące obraz z kamery stereo **Luxonis OAK-D SR** zamontowanej na końcu ramienia robota, tuż przy chwytaku. Robot zbiera kołki na podwórku: kołki leżące na ziemi i wbite w ziemię.

## 2. Kamera

- Rozdzielczość 1280 × 800, rektyfikowana. Macierz K: fx = fy = 904,936, cx = 625,816, cy = 398,922 (konwencja OpenCV, podawać do `set_intrinsics_from_K_matrix` bez zmian).
- **Para stereo:** prawdziwe obrazy pochodzą z obu kamer. Prawa kamera jest przesunięta o **19,91 mm** w osi X kamery. Należy renderować obie kamery albo losowo jedną z nich, bo chwytak jest bardzo blisko i jego położenie w kadrze **wyraźnie różni się między lewym a prawym obrazem** (paralaksa rzędu 100–200 px).
- Tryb tonów `Standard` (nie Filmic).
- **Odległość od kołka: 0,12–1,2 m**, przy czym większość ujęć to 0,2–0,6 m. Najbliższe ujęcia: głowica (średnica 30 mm) zajmuje ok. 200 px średnicy. Najdalsze: głowica ma ok. 20–25 px, a kołek to mały element na dużej płaszczyźnie trawy.
- **Kierunek patrzenia:** prawie zawsze w dół. Ok. 50% ujęć niemal pionowo z góry (odchylenie od pionu 0–20°), reszta skośnie (20–50° od pionu). Brak ujęć poziomych.
- Obrót wokół osi optycznej dowolny względem świata (nadgarstek robota się obraca), ale **chwytak zawsze jest w tym samym miejscu kadru** (patrz punkt 3).
- Kołek jest zwykle w **środkowej kolumnie obrazu, między palcami chwytaka**, najczęściej w środkowej lub górnej połowie kadru (robot naprowadza się na kołek). W ok. 20–25% ujęć kołek jest przy krawędzi kadru, częściowo obcięty, albo daleko.

## 3. Chwytak widoczny w kadrze (bardzo ważne)

Chwytak jest sztywno związany z kamerą i widoczny na **każdym** obrazie.

- **Dwa palce** typu Fin Ray: trójkątne, czarne, matowe, wydrukowane w 3D (widoczne warstwy wydruku, miejscami kurz i jasne zarysowania na krawędziach). Zewnętrzna krawędź jest pełna, a wnętrze to ażurowa kratownica z ukośnych żeber.
- Palce wychodzą od **dolnej krawędzi obrazu** i zwężają się ku górze. Lewy palec zajmuje u podstawy ok. x = 150–470 px, prawy ok. x = 650–1000 px. **Czubki palców sięgają mniej więcej połowy wysokości obrazu (y ≈ 360–440 px)**. Rozstaw czubków to ok. 200–350 px i zmienia się, bo **chwytak bywa w różnym stopniu otwarty**.
- **W dolnych rogach obrazu** (ok. x < 220 i x > 1000, y > 700) widać jasne, białawe, zaokrąglone elementy mocowania chwytaka. Często są **prześwietlone**, a wokół nich pojawia się mleczna poświata (flara) zachodząca na dolną część obrazu.
- Model 3D chwytaka i mocowania zostanie dostarczony osobno. Do tego czasu można użyć przybliżenia: dwie czarne trójkątne płytki z otworami.

## 4. Kołek

- **Geometria:** plik `kolek.stl` w metrach, oś Z modelu to oś kołka. Czubek w z = −0,200 m, początek układu w środku płaskiej ściany głowicy. Kształt: stożek 40 mm (od Ø 1,6 do Ø 20 mm), trzon Ø 20 mm długości 110 mm, głowica Ø 30 mm długości 50 mm.
- **Wygląd:** matowy filament o barwie **oliwkowo-khaki, szarozielonej do lekko mosiężnej**, o niskim nasyceniu i słabym połysku. Widoczne drobne poprzeczne prążki warstw wydruku i plamki brudu. Stożkowe ostrze jest często bardziej szare.
- **Płaska ściana głowicy** (widoczna przy ujęciach z góry) jest **wyraźnie jaśniejsza** od boków: kremowo-beżowa do prawie białej przy świetle z góry, z widocznym wzorem równoległych linii wypełnienia wydruku i czasem małym wytłoczonym znakiem.
- **Stany (proporcje w przykładach):**
  - **wbity pionowo lub prawie pionowo (ok. 50%):** widoczna głowica i 0–7 cm trzonu (łącznie 5–12 cm nad ziemią), pochylenie do ok. 15°. Ostrze i dolna część trzonu pod ziemią. Przy ujęciu z góry dominuje okrągła ściana głowicy, a trzon jest widoczny jako krótki odcinek „pod” nią w perspektywie. Wokół podstawy czasem odrobina ziemi lub wbita ściółka,
  - **leżący (ok. 50%):** na ziemi, w dowolnym kierunku. W trawie częściowo przykryty źdźbłami, na liściach częściowo przez nie zasłonięty.
- Zwykle **jeden kołek w kadrze**.

## 5. Podłoże (losować z podobnymi proporcjami)

- **Trawnik:** krótko skoszona, gęsta trawa (zielona z domieszką suchej, żółtej). Przy ujęciach z bliska widać pojedyncze źdźbła, które **muszą być trójwymiarowe** (zasłaniają kołek i rzucają cienie).
- **Dłuższa, nierówna trawa i chwasty** (kępy, liście babki i mniszka).
- **Ściółka z kory sosnowej:** duże, płaskie, brązowo-szare kawałki kory (2–8 cm) z suchą trawą. Wyraźnie trójwymiarowa.
- **Ziemia / ubita gleba** z drobnymi patykami i liśćmi.
- **Drobny żwir** (szary, kamyki 0,5–2 cm), czasem z pojedynczymi chwastami.
- **Kostka granitowa** (szara, ziarnista, ok. 10 cm) z mchem, trawą i ziemią w szczelinach.
- **Betonowa kostka w jodełkę,** miejscami mokra i ciemniejsza.
- Pojedynczo: drewniana belka lub krawężnik w kadrze, metalowy właz kanalizacyjny z kratką, wnętrze (biurko z bałaganem). Tych ostatnich ok. 5%.

## 6. Zakłócacze

- **Opadłe liście (bardzo częste, jesień):** żółte, brązowe, suche, płaskie lub lekko pozwijane, 3–12 cm. Na wielu zdjęciach pokrywają 20–60% podłoża, czasem częściowo przykrywają kołek.
- Cienkie patyki i gałązki, suche łodygi, drobne rośliny.
- Kamienie różnej wielkości.
- **Ludzkie nogi i buty** (ciemne spodnie, granatowe trampki) przy krawędzi kadru, ok. 10% ujęć.
- Sześcian z markerami AprilTag (biały, z czarnymi kodami, ok. 6 cm), ok. 5% ujęć.
- Przedmioty wydłużone podobne do kołka (pręty, patyki, rurki) jako trudne negatywy.

## 7. Oświetlenie

- **Głównie rozproszone światło dzienne:** pochmurno lub późne popołudnie, miękkie cienie, niski kontrast. Mapy HDRI zewnętrzne, pochmurne i wieczorne.
- Ok. 20–30%: bezpośrednie słońce z twardymi cieniami (także cień robota lub ramienia na ziemi).
- Ok. 10%: zmrok lub sztuczne światło (latarnia, wnętrze), ciemny i zaszumiony obraz.
- **Cień rzucany przez chwytak i ramię** na podłoże pod kamerą jest częsty.

## 8. Wygląd obrazu (do odtworzenia w postprocessingu, nie w renderze)

- Mocne wyostrzanie z widoczną obwódką na krawędziach.
- Silne odszumianie dające efekt „akwareli” lub „obrazu olejnego” na drobnych teksturach, szczególnie przy słabym świetle.
- Lekka mgiełka i spadek kontrastu w dolnej części obrazu (flara od jasnych elementów chwytaka).
- Zmienny balans bieli: czasem niebieskawy lub fioletowy odcień cieni, czasem ciepły.
- Szum widoczny w ciemnych obszarach.

## 9. Adnotacje

- 4 punkty na osi kołka (współrzędne modelu w mm): 1 = czubek (0, 0, −200), 2 = koniec stożka (0, 0, −160), 3 = stopień trzon–głowica (0, 0, −50), 4 = środek ściany głowicy (0, 0, 0).
- **Punkty pod ziemią** (współrzędna Z w układzie świata < 0) oznaczać jako nieznane (v = 0), a nie zasłonięte.
- Punkty zasłonięte przez inne obiekty (liście, trawę, chwytak) oznaczać jako zasłonięte (v = 1).
- Chwytak, nogi i inne przedmioty to tło, bez adnotacji.

## Uwagi

- Paralaksa chwytaka między lewą a prawą kamerą jest łatwa do przeoczenia, a ważna.
- Liście, kora i trawa muszą być trójwymiarowe — to one zasłaniają kołek.
- Prawdziwe zdjęcia to surowe obrazy bez rektyfikacji. Przed oceną trzeba je przepuścić przez
  `scripts/calibration/rectify_images.py` (mapy `l1/l2` dla `left_*`, `r1/r2` dla `right_*`).
