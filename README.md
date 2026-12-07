# WallSpace AI inference

Mały serwis HTTP (FastAPI + onnxruntime) do segmentacji ścian (SegFormer / ADE20K),
działający na Google Cloud Run. Docelowo wspólne „AI-zaplecze": kolejne modele = kolejne
endpointy, wołane zarówno przez sklep (Next), jak i przez n8n.

Endpointy:
- `GET /health` → `{"ok": true, ...}` (m.in. `geometry_model_revision` — rewizja HF wag geometrii)
- `POST /segment` (multipart, pole `image`) → PNG maski (biel = ściana), w rozmiarze wgranego zdjęcia
  - wymaga nagłówka `X-API-Key: <sekret>`, jeśli ustawiono zmienną `API_SECRET`

---

## 1. Wrzuć kod na GitHub

```bash
cd wallspace-ai-inference
git init && git add . && git commit -m "AI inference service"
# utwórz puste repo na GitHub, potem:
git remote add origin git@github.com:<ty>/wallspace-ai-inference.git
git push -u origin main
```

## 2. Deploy na Cloud Run (z konsoli, bez lokalnego Dockera)

1. [console.cloud.google.com](https://console.cloud.google.com) → wybierz/utwórz projekt.
2. W wyszukiwarce u góry wpisz **Cloud Run** → wejdź.
3. **Create service** → **Continuously deploy from a repository** → **Set up with Cloud Build**.
4. Połącz konto GitHub → wybierz repo `wallspace-ai-inference`, branch `main`.
5. Build type: **Dockerfile** (zostaw domyślną ścieżkę `/Dockerfile`). **Save**.
6. Ustawienia usługi:
   - **Authentication**: *Allow unauthenticated invocations* (chronimy sekretem w nagłówku).
   - **Region**: `europe-central2` (Warszawa) lub `europe-west1`.
   - **Resources**: Memory **2 GiB**, CPU **2**.
   - **Requests**: Request timeout **120**, Max concurrent requests per instance **1**
     (usługa hostuje też `/analyze` — patrz „Cloud Run — ustawienia dla `/analyze`" niżej).
   - **Autoscaling**: Min instances **0**, Max instances **5**.
   - Rozwiń **Container, Networking, Security** → włącz **Startup CPU boost** (szybszy zimny start).
   - **Variables & Secrets** → dodaj zmienną `API_SECRET` = długi losowy ciąg (zapisz go — wkleisz w sklepie i w n8n).
7. **Create**. Po chwili dostaniesz URL: `https://wallspace-ai-inference-xxxx.run.app`.

> Od teraz każdy `git push` na `main` automatycznie przebuduje i wdroży usługę.

## 3. Test

```bash
curl https://<twoj-url>.run.app/health
# {"ok":true}

curl -X POST https://<twoj-url>.run.app/segment \
  -H "X-API-Key: <sekret>" \
  -F "image=@pokoj.jpg" \
  --output maska.png
# maska.png — biel tam, gdzie model widzi ścianę
```

Pierwsze wywołanie po przerwie (min=0) potrwa ~4–10 s (zimny start). Kolejne ~1–3 s.

## 4. Użycie z n8n

Node **HTTP Request**: metoda `POST`, URL `https://<url>.run.app/segment`,
nagłówek `X-API-Key: <sekret>`, body typu `Form-Data` z polem `image` (binarne).

## Konfiguracja (zmienne środowiskowe)

| Zmienna | Domyślnie | Opis |
|---|---|---|
| `API_SECRET` | — | jeśli ustawione, każdy request musi mieć nagłówek `X-API-Key` |
| `ORT_THREADS` | `2` | liczba wątków CPU (zrównaj z CPU usługi; na Cloud Run ustawione `4`) |
| `MODEL_PATH` | `model.onnx` | ścieżka do modelu (zapieczony w obrazie) |
| `INPUT_SIZE` | `512` | krótszy bok zdjęcia skalowany do tej wartości (proporcje zachowane, jeśli eksport ONNX ma dynamiczne osie H×W; `GET /health` zwraca `dynamic_hw`) |
| `MAX_SIDE` | `768` | limit dłuższego boku przy inferencji |
| `TTA_FLIP` | `0` | `1` = uśrednianie z odbiciem lustrzanym (gładsze krawędzie, ~2× czas) |
| `MAX_UPLOAD_BYTES` | `12582912` (12 MB) | większy `Content-Length` → `413` (middleware, przed czytaniem body) |
| `MAX_IMAGE_PIXELS` | `40000000` (40 MP) | większe zdjęcie po dekodowaniu → `413`; ustawia też `PIL.Image.MAX_IMAGE_PIXELS` |

## Zmiana modelu / jakości

Domyślnie pełna precyzja `b4` (najlepsza jakość z rodziny SegFormer na CPU). Wagi są
**przypięte do konkretnej rewizji HF + sha256** (`MODEL_REVISION` =
`0f92f0b465567a1a1f004ec33110992b6158edbc`, `MODEL_SHA256` =
`936ab0904982dc98f625b412c55089be64d70ef77ba8a4122bcde0298ad076f8`), więc upstream nie
podmieni nam pliku pod nogami — dokładnie jak przy modelu geometrii. Mniejszy/szybszy obraz:
```
--build-arg MODEL_FILE=model_quantized.onnx     # kwantyzacja int8, ~4× mniejszy plik
--build-arg MODEL_REPO=Xenova/segformer-b2-finetuned-ade-512-512   # ~2× szybszy, nieco gorsze krawędzie
```
⚠️ Każda z tych podmian wymaga podania **także** `--build-arg MODEL_SHA256=<nowy sha>`
(i zwykle `MODEL_REVISION`), inaczej build celowo się wywali na `sha256sum -c`.
Weryfikacja lokalna: `shasum -a 256 model.onnx`.

## Test lokalny (opcjonalnie)

```bash
pip install -r requirements.txt
python -c "import urllib.request as u; u.urlretrieve('https://huggingface.co/Xenova/segformer-b2-finetuned-ade-512-512/resolve/main/onnx/model.onnx','model.onnx')"
uvicorn main:app --reload --port 8080
```

---

## Model geometrii: decyzja (2026-09-21)

- **Model: MoGe-2 ViT-S (normal)** — `Ruicheng/moge-2-vits-normal-onnx`, plik `model.onnx`,
  rewizja `e50ffda41565591092adea54c6ac83d6212e1e23`, FP32, 140 852 051 B,
  sha256 `24eacb5dc7a2c54c7bc98f7de085ffbed79ad006ea5b664c2c2cdc02ff3a52f0`
  (weryfikacja: `shasum -a 256 model_geometry.onnx`). Eksport oficjalny (autorzy MoGe), nie nasz —
  patrz [docs/onnx.md](https://github.com/microsoft/MoGe/blob/main/docs/onnx.md).
- **Plik:** lokalnie `model_geometry.onnx` w katalogu repo (ignorowany przez git).
  Wgranie do GCS i ustawienie `GEOMETRY_MODEL_URL` (build-arg) — poza zakresem A2.
  Do czasu wgrania pobranie 1:1:
  `huggingface_hub.hf_hub_download('Ruicheng/moge-2-vits-normal-onnx', 'model.onnx', revision='e50ffda41565591092adea54c6ac83d6212e1e23')`
- **Wejścia (2!):**
  | nazwa | kształt | dtype |
  |---|---|---|
  | `image` | `[batch_size, 3, height, width]` (dynamiczne H×W) | `float32` |
  | `num_tokens` | `[]` (skalar) | `int64` |
- **Wyjścia:** (H, W = takie jak wejściowe `image`)
  | nazwa | kształt | dtype | zakres |
  |---|---|---|---|
  | `points` | `[B, H, W, 3]` | `float32` | afiniczna mapa punktów (nie metryczna) |
  | `normal` | `[B, H, W, 3]` | `float32` | wektory jednostkowe, [-1, 1] |
  | `mask` | `[B, H, W]` | `float32` | sigmoid; próg 0,5 |
  | `scale` | `[B]` | `float32` | `metric_scale` z docs; ~2,3–3,2 dla naszych zdjęć |
  > Uwaga: czwarte wyjście nazywa się w grafie **`scale`**, nie `metric_scale` jak w docs/onnx.md.
- **Preprocessing:** RGB, **`/255.0` i nic więcej** — normalizacja ImageNet jest *zapieczona
  w grafie* (inicjalizatory `encoder.image_mean` = [0.485, 0.456, 0.406],
  `encoder.image_std` = [0.229, 0.224, 0.225]). Podanie znormalizowanego wejścia daje śmieci.
  Układ NCHW, `float32`, contiguous. **H×W nie musi być wielokrotnością 14** — enkoder
  sam skaluje obraz do `(base_h*14, base_w*14)` wyliczonego z `num_tokens` i proporcji,
  a wyjścia interpoluje z powrotem do H×W wejścia.
- **`num_tokens` steruje kosztem, nie rozdzielczość wejścia.** Model liczy
  `base_h, base_w = round(sqrt(num_tokens / ar)), round(sqrt(num_tokens * ar))`.
  Zakres wspierany przez model: `num_tokens_range = [1200, 3600]` (sugerowany w kodzie 1200–2500).
  Używamy **`num_tokens = 1200`** (dolna granica) przy krótszym boku 512 px.
- **Postprocessing (do zrobienia w Task A3, `.infer()` nie jest w ONNX):**
  1. `mask_binary = mask > 0.5`
  2. `focal, shift = recover_focal_shift(points, mask_binary)` — focal względem połowy przekątnej
  3. `fx = focal/2 * sqrt(1+ar²)/ar`, `fy = focal/2 * sqrt(1+ar²)` → `intrinsics` (→ FOV)
  4. `points[..., 2] += shift`; `depth = points[..., 2]`
  5. reprojekcja `depth_map_to_point_map(depth, intrinsics)` (force_projection)
  6. skala metryczna: `points *= scale`, `depth *= scale`
  7. maskowanie nieprawidłowych pikseli
  (referencja: `moge/model/v2.py::MoGeModel.infer`, commit `74fbce05`)
- **Czas na 2 wątkach CPU** (Apple M2 Pro, onnxruntime 1.30.0, `intra_op_num_threads=2`,
  mediana z 5–7 przebiegów po rozgrzewce, `tests/fixtures/rooms/any.jpg`).
  Kolumna **peak RSS** pochodzi z `/usr/bin/time -l` (cały proces: model + sesja ORT);
  sam `bench_geometry.py` jej **nie** wypisuje — drukuje tylko medianę/min i kształty wyjść:
  | model | krótszy bok | num_tokens | mediana | min | peak RSS |
  |---|---|---|---|---|---|
  | MoGe-2 ViT-S | **512** (574×518) | **1200** | **2,27–2,40 s** | 2,23 s | 0,99 GB |
  | MoGe-2 ViT-S | 512 (574×518) | 1517 (auto = H/14·W/14) | 3,51 s | 2,99 s | 0,82 GB |
  | MoGe-2 ViT-S | 384 (434×378) | 837 (auto) | 1,61–1,79 s | 1,57 s | 0,67 GB |
  | UniDepth v2 ViT-S | 364×644 (stałe) | — | 1,73 s | 1,70 s | 1,01 GB |

  Rozrzut na 5 zdjęciach przy konfiguracji wybranej: 2,27 / 2,28 / 2,27 / 2,34 / 2,46 s —
  czas nie zależy od proporcji zdjęcia, bo `num_tokens` jest stałe.
- **Wniosek: CPU**, MoGe-2 ViT-S przy 512 px i `num_tokens=1200` — 2,3 s, mieści się
  w kryterium ≤ 2,5 s. UniDepth v2 odpada mimo podobnego czasu: nie zwraca normalnych,
  ma sztywne wejście 364×644 (utrata proporcji) i zajmuje 2,2× więcej miejsca (312 MB).
  ⚠️ **Pomiar jest z Apple M2 Pro, nie z Cloud Run (2 vCPU x86).** Na Cloud Run należy
  się spodziewać istotnie wolniejszego wyniku; jeśli po wdrożeniu przekroczy budżet,
  zejście na `--size 384` / `num_tokens` ~840 daje ~1,6 s przy tej samej jakości modelu.
- **Benchmark:** `python tools/bench_geometry.py model_geometry.onnx tests/fixtures/rooms/any.jpg --size 512 --threads 2 --num-tokens 1200`

---

## `POST /analyze` (task A8)

Segmentacja + geometria (MoGe-2) + dopasowanie płaszczyzn/wielokątów/załamań w jednym
wywołaniu. Zwraca `multipart/mixed` z dwoma częściami:

**Request:**
```
POST /analyze
Content-Type: multipart/form-data
X-API-Key: <sekret>          # jeśli ustawiono API_SECRET

image: <plik>                # jedyne pole
```

**Response** (`multipart/mixed; boundary=wallspace-analysis`):
- część `analysis` (`application/json`) — patrz schemat niżej,
- część `labels` (`image/png`) — 8-bitowa mapa etykiet w rozmiarze `analysisSize`;
  wartość piksela = `id` płaszczyzny z `analysis.planes` (0 = brak płaszczyzny/tło).

**Schemat JSON `analysis`** (wszystkie współrzędne znormalizowane do 0..1 względem
`analysisSize`; `quad` w kolejności TL, TR, BR, BL):

```jsonc
{
  "version": 1,
  "analysisSize": { "width": 768, "height": 512 },   // px, w tym rozmiarze liczone są planes/folds/labels
  "fovDeg": 58.2,                 // pole widzenia kamery (poziome), null jeśli brak geometrii
  "roomHeightCm": 288,            // wysokość pomieszczenia, null jeśli nieznana (brak sufitu/podłogi albo brak metryki)
  "roomHeightConfidence": 0.93,   // 0..1
  "planes": [
    {
      "id": 1,                    // 1..N, w kolejności malejącego areaRatio; 0 w labels = brak płaszczyzny
      "kind": "wall",              // "wall" | "slope" (skos sufitu traktowany jak malowalna ściana)
      "normal": [0.03, -0.02, -1.0],   // wektor jednostkowy w układzie kamery
      "polygon": [[x, y], ...],   // dopasowany wielokąt, ZAWSZE 4–12 wierzchołków, obrys ściany na zdjęciu
      "quad": [[x, y], [x, y], [x, y], [x, y]],  // czworokąt TL/TR/BR/BL do naciągania grafiki
      "sizeCm": { "width": 462, "height": 278 },  // fizyczne wymiary ściany, null jeśli brak metryki (fallback bbox)
      "confidence": 0.85,          // 0..1, 0 gdy sizeCm jest null
      "areaRatio": 0.1073          // udział powierzchni płaszczyzny w kadrze, 0..1
    }
  ],
  "folds": [
    {
      "a": 1, "b": 3,              // id sąsiadujących płaszczyzn (np. narożnik pokoju)
      "edge": [[x, y], [x, y]],    // wspólna krawędź na zdjęciu
      "sideA": "left", "sideB": "right"   // patrz niżej: bok WŁASNEGO prostokąta danej płaszczyzny
    }
  ]
}
```

#### `sideA` / `sideB` — co dokładnie znaczą

`sideA` to **bok własnego prostokąta (`quad`) płaszczyzny `a`, przy którym leży
załamanie** — i analogicznie `sideB` dla płaszczyzny `b`. Nie jest to „po której
stronie krawędzi leży płaszczyzna" w układzie zdjęcia. Bok liczony jest w układzie
płaszczyzny (jej „wyprostowanym", fronto-równoległym widoku), gdzie `u` = w prawo na
zdjęciu, `v` = w dół na zdjęciu; stąd `top` = bliżej sufitu, `left` = bliżej lewej
krawędzi ściany. Klient (`unfold.layoutSheet`) dokleja sąsiednią ścianę dokładnie po
tej stronie, więc zwracany bok jest zawsze **równoległy do załamania**: pionowe
załamanie daje `left`/`right`, poziome `top`/`bottom` — dla OBU płaszczyzn.

#### Fallback

Gdy model geometrii jest niedostępny albo `geometry.run()` rzuci (za mało poprawnych
pikseli / nieudane odzyskanie ogniskowej), `/analyze` degraduje się do jednej
płaszczyzny = bounding box maski ściany, `sizeCm: null`, `confidence: 0`,
`fovDeg`/`roomHeightCm`: `null` — klient wtedy pyta użytkownika o szerokość ściany.

Jeśli geometria **policzyła się poprawnie**, a pusty okazał się dopiero dopasowany
zbiór płaszczyzn (nic nie przeszło klasyfikacji ściana/skos albo filtra wypełnienia
otoczki), fallback jest ten sam, ale `fovDeg` **zostaje** — to nadal użyteczna
informacja dla klienta, mimo że płaszczyzn nie ma.

#### Filtry jakości płaszczyzn

- **Scalanie**: dwie płaszczyzny są łączone, gdy ich normalne różnią się o ≤ 8° **i**
  ≥ 80% pikseli mniejszej leży w granicy `tol` (2% mediany głębi) od płaszczyzny
  większej. Sam test odległości `d` (poprzednie podejście) łączył ze sobą dwie różne
  ściany oddalone o kilka stopni.
- **Otwarcie maski**: przed wielokątem maska każdej płaszczyzny przechodzi otwarcie
  morfologiczne (`maskops.open_mask`, promień 1,5% krótszego boku). Cienkie pasma
  źle sklasyfikowanych pikseli (oparcie sofy, listwa przy podłodze) rozciągały otoczkę
  i wymiar ściany (461 cm zamiast 268 cm na `room2.jpg`). Otoczka wypukła liczona ze
  skrajnych pikseli każdego wiersza, nie ze wszystkich pikseli (fit ~1,5 s → ~0,15 s).
- **Wypełnienie otoczki**: płaszczyzna, której maska pokrywa < 35% pola własnego
  wielokąta, jest odrzucana — rozrzucone „ściany" rozciągnięte na cały kadr (825×249 cm
  na `room4_corner.jpg`) nie są ścianami, a klient naciągnąłby na nie tapetę.
- **Szerokie FOV**: gdy `fovDeg > 100`, od `confidence` każdej płaszczyzny odejmowane
  jest 0,3 (z obcięciem do ≥ 0) — odzyskana ogniskowa jest wtedy mało wiarygodna
  (spec §6).
- **Sanityzacja współrzędnych**: wierzchołek, który po rektyfikacji wypada nieskończony
  albo dalej niż 5× dłuższy bok kadru, jest zastępowany bboxem maski, a `sizeCm`
  ustawiane na `null` i `confidence` na 0 — w parze współrzędnych nigdy nie pojawia
  się `null`.

### Nowe zmienne środowiskowe

| Zmienna | Domyślnie | Opis |
|---|---|---|
| `GEOMETRY_MODEL_PATH` | `model_geometry.onnx` | ścieżka do modelu geometrii (MoGe-2 ViT-S) |
| `GEOMETRY_INPUT_SIZE` | `512` | krótszy bok zdjęcia podawany do modelu geometrii |
| `GEOMETRY_NUM_TOKENS` | `1200` | budżet tokenów ViT modelu geometrii (koszt, nie rozdzielczość — patrz sekcja "Model geometrii" wyżej) |
| `GEOMETRY_MODEL_REVISION` | `e50ffda4…e1e23` | rewizja HF przypięta w Dockerfile; tylko do raportowania w `GET /health` |
| `PLANE_MIN_AREA` | `0.015` | minimalny udział kadru, żeby dopasowana płaszczyzna w ogóle się liczyła |
| `PLANE_MAX_COUNT` | `6` | maksymalna liczba dopasowywanych płaszczyzn ścian |
| `SNAP_BAND_PX` | `6` | ±szerokość pasa (px), w którym krawędź wielokąta szuka gradientu na zdjęciu |
| `ALLOW_MISSING_MODEL` | — | `1` pozwala odpalić moduł `main` bez `model.onnx` na dysku (`segmenter = None`, `/segment` i `/analyze` zwracają 503) — używane w testach na checkoucie bez wag |

Brak `model_geometry.onnx` NIE jest fatalny (w przeciwieństwie do brakującego
`model.onnx`): `/analyze` po prostu degraduje się do fallbacku bbox opisanego wyżej;
`GET /health` pokazuje to przez `"geometry": false`.

### Cloud Run — ustawienia dla `/analyze`

`/analyze` jest znacznie cięższy niż `/segment` (dwa modele, plane fitting, fold
detection na CPU) — inne ustawienia niż w sekcji 2 wyżej:

| Ustawienie | Wartość |
|---|---|
| Min instances | **0** (decyzja 2026-09-22 przy ~100 wizualizacjach/mies.; zimny start ~15–20 s, w zamian brak stałego kosztu ~200 $/mies.) |
| Memory | **4 GiB** |
| CPU | **4** (+ `ORT_THREADS=4`; zmierzone 2026-09-22: 4,1–5,6 s vs 6,2–7,7 s na 2 vCPU, koszt requestu +20%) |
| Request timeout | **60** |
| Max concurrent requests per instance | **1** |

Deploy (zawsze z `--cpu 4`, inaczej cofnie ustawienie):

```
gcloud run deploy wallspace-ai-inference --source . --region europe-central2 \
  --memory 4Gi --cpu 4 --concurrency 1 --timeout 60 --min-instances 0 --cpu-boost \
  --update-env-vars ORT_THREADS=4
```

⚠️ **Concurrency = 1 to świadome odejście od spec §4.6 (tam: 2).** `/analyze` to ~5 s
czystego CPU, a onnxruntime i tak zajmuje wszystkie vCPU (`ORT_THREADS` = liczba vCPU): przy dwóch
równoległych requestach nie ma z czego wziąć mocy — oba tylko zwalniają dwukrotnie,
a szczyt zużycia pamięci się podwaja (dwa razy komplet map punktów/normalnych).
Przy `1` Cloud Run sam dokłada instancję zamiast spowalniać obie odpowiedzi.
Handlery `/segment` i `/analyze` są zwykłymi `def` (nie `async def`), więc Starlette
puszcza je w threadpoolu i pętla zdarzeń nigdy nie stoi na inferencji.

⚠️ **Min instances = 1 nie jest ustawiane automatycznie przez Cloud Build/Dockerfile —
trzeba to ręcznie zmienić w konsoli Cloud Run** (Edit & Deploy New Revision →
Autoscaling → Minimum instances), inaczej `/analyze` będzie się zachowywać jak przy
min=0 (zimne starty).

### Wydajność

Zmierzone lokalnie (Apple M2 Pro, onnxruntime 1.30.0, `ORT_THREADS` domyślne,
SegFormer-b4 + MoGe-2 ViT-S przy `GEOMETRY_INPUT_SIZE=512`/`GEOMETRY_NUM_TOKENS=1200`,
5 zdjęć z `tests/fixtures/rooms/`): **4,7–6,3 s / zdjęcie** na całe `/analyze`
(segmentacja + geometria + plane fitting + polygon/quad/fold).

`tests/test_perf.py` pilnuje tego progu na maszynie deweloperskiej (próg `< 8,0 s` —
luźniejszy niż budżet produktowy, żeby nie łapać fałszywych regresji przy wolniejszym
sprzęcie CI; test pomija się (`SKIP`), gdy `model.onnx`/`model_geometry.onnx` nie ma na
dysku).

**Budżet produktowy to 5 s** i musi zostać zmierzony na docelowym Cloud Run (2 vCPU),
nie na tej maszynie — Cloud Run x86 będzie prawdopodobnie wolniejszy niż M2 Pro ARM.
Jeśli po wdrożeniu pomiar na Cloud Run przekroczy 5 s, do wyboru (decyzja użytkownika):
1. Zejść z modelem geometrii na `GEOMETRY_INPUT_SIZE=384` / `GEOMETRY_NUM_TOKENS=840`
   (patrz tabela w sekcji "Model geometrii" wyżej — ok. 1,6 s zamiast 2,3 s na M2 Pro,
   ta sama jakość modelu), albo
2. Przejść na GPU (Cloud Run **L4**) zamiast CPU.

### Logi

Każdy request zostawia jedną linię JSON na stdout (Cloud Logging parsuje ją jako
strukturę, więc można filtrować po polach):

```json
{"ev":"analyze","ms_seg":1980.4,"ms_geo":2310.7,"ms_fit":640.2,"ms_total":4931.3,"planes":2,"folds":1,"fov":70.2,"fallback":"none","w":768,"h":432}
{"ev":"segment","ms_total":1712.8,"w":1280,"h":960,"bytes":18244}
```

`fallback` mówi, dlaczego odpowiedź jest (albo nie jest) zdegradowana:
`none` | `no_geometry` (brak wag) | `geometry_error` (`geometry.run()` rzucił) |
`no_planes` (geometria OK, ale nie została żadna płaszczyzna).

### Raport wizualny (`tools/report.py`)

Rysuje na każdym zdjęciu z `tests/fixtures/rooms/` dopasowany wielokąt (kolor obrysu),
czworokąt (cienka linia w tym samym kolorze) i załamania (biała linia), oraz dokleja
surowe JSON-y (bez `planes`, dla czytelności) — do szybkiej wzrokowej weryfikacji po
zmianach w `analysis.py`/`planes.py`/`polygon.py`/`folds.py`.

```bash
MODEL_PATH=model.onnx python tools/report.py   # wymaga prawdziwych wag (nie działa z ALLOW_MISSING_MODEL=1)
open report/index.html
```

Wymaga prawdziwych wag obu modeli (`model.onnx`, `model_geometry.onnx`) na dysku —
`report/` jest w `.gitignore`, wynik nie trafia do repo.
