# 🧍 3D Body Scan Analysis — Web Interface

Interaktywna aplikacja webowa do analizy skanów 3D ciała z plików `.ply`.

## Funkcjonalności

- **Upload PLY** — wgraj skan 3D przez przeglądarkę
- **Segmentacja** — automatyczny podział na 8 partii ciała (głowa, barki, ramiona, przedramiona, uda, podudzia, miednica, klatka)
- **Odbicie lustrzane** — symetryczna replika skanu
- **ICP Alignment** — dopasowanie ICP oryginalnego i lustrzanego skanu
- **Wizualizacja 3D** — interaktywny podgląd w przeglądarce (Three.js)
- **Screenshot** — zapisywanie wyników jako PNG

## Szybki start

### 1. Instalacja zależności

```bash
cd /workspace/testowa/2.\ iniphy/webapp

# Główne zależności
pip install -r ../requirements.txt

# Dodatkowe zależności webowe
pip install -r requirements-web.txt
```

### 2. Uruchomienie serwera

```bash
python server.py
```

Serwer wystartuje na `http://localhost:8000`

### 3. Otwarcie w przeglądarce

Otwórz adres **http://localhost:8000** w dowolnej przeglądarce.

## Użycie

1. **Wgraj plik `.ply`** — kliknij "Wybierz plik" i wybierz skan 3D
2. **Wybierz opcje przetwarzania:**
   - ☑ Segmentacja — podział na 8 partii ciała
   - ☑ Odbicie lustrzane — symetryczna replika
   - ☑ ICP Alignment — dopasowanie skanów
3. **Kliknij "Prześlij i przetwórz"**
4. **Interaktywna wizualizacja 3D:**
   - Lewy przycisk myszy → obrót
   - Prawy przycisk myszy → przesuwanie
   - Scroll → zoom
5. **Toggle widoczności** — pokaż/ukryj original, mirrored, aligned
6. **Screenshot** — zapisz wynik jako PNG

## Architektura

```
webapp/
├── server.py              # FastAPI backend (segmentacja, ICP, API)
├── static/
│   ├── app.js             # Three.js frontend (wizualizacja 3D)
│   └── style.css          # Stylowanie ciemnego motywu
├── requirements-web.txt   # Zależności webowe
└── README.md              # Ten plik

../src/
├── io.py                  # PLY I/O (load/save, mirror, normalize)
├── mirror.py              # Odbicie lustrzane
├── alignment.py           # ICP alignment (P2P, P2PL, RANSAC, Symmetric)
├── segmentation.py        # Segmentacja ciała (Point Transformer)
└── visualization.py       # Wizualizacja 3D + konwersje kolorów
```

## API Endpoints

| Method | Endpoint | Opis |
|--------|----------|------|
| `GET` | `/` | Interfejs webowy (Three.js viewer) |
| `POST` | `/upload` | Upload PLY + przetwarzanie |
| `GET` | `/scan/{id}` | Pobierz przetworzony skan |
| `DELETE` | `/scan/{id}` | Usuń skan z pamięci |

### POST /upload — parametry formularza

| Pole | Typ | Opis |
|------|-----|------|
| `file` | File (PLY) | Wgrywany plik skanu 3D |
| `segment` | boolean | Czy uruchomić segmentację |
| `mirror` | boolean | Czy wygenerować odbicie lustrzane |
| `align` | boolean | Czy wykonać ICP alignment |

### Przykład curl:

```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@scan.ply" \
  -F "segment=true" \
  -F "mirror=true" \
  -F "align=true"
```

## Wymagania systemowe

- Python 3.10+
- OpenGL (dla open3d)
- Przeglądarka z WebGL (Chrome, Firefox, Edge, Safari)

### Linux — brakujące biblioteki X11/OpenGL:

```bash
sudo apt install libgl1-mesa-glx libxrandr2 libxrender1 libxi6 libxext6
```

## Rozwiązywanie problemów

| Problem | Rozwiązanie |
|---------|-------------|
| `libX11.so.6: cannot open shared object file` | Zainstaluj biblioteki X11 (patrz wyżej) |
| WebGL nie działa | Sprawdź czy przeglądarka obsługuje WebGL |
| Serwer nie startuje | Upewnij się że port 8000 jest wolny (`lsof -i :8000`) |
| Plik nie ładuje | Sprawdź rozmiar — maksymalnie 500K punktów w przeglądarce |
