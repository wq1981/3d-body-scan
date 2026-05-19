# Master Research Synthesis — 3D Body Scan Analysis

> **Data:** 2025-05-19
> **Status:** Konsolidacja kompletna — wszystkie 3 obszary badawcze zakończone
> **Zastosowanie:** Aplikacja do analizy skanów 3D ciała (PLY) — lustro, ICP, segmentacja

---

## 1. ARCHITEKTURA REKOMENDOWANA

### Pipeline końcowy (3 fazy):

```
┌─────────────┐    ┌──────────────┐    ┌──────────────────────────┐
│  FAZA 1:    │    │   FAZA 2:    │    │    FAZA 3:               │
│  LUSTRO +   │───▶│    ICP       │───▶│   SEGMENTACJA HYBRYDOWA  │
│  PREPROCESS │    │  ALIGNMENT   │    │   (DL + SMPL-X)          │
└─────────────┘    └──────────────┘    └──────────────────────────┘
   PLY input          Optymalizacja        Body parts labeling
                        ICP
```

---

## 2. FAZA 1: TWORZENIE ODBICIA LUSTRELANEGO

### Metoda:
- Odbicie lustrzane względem płaszczyzny XZ (przez środek ciała w osi Y):
  ```python
  mirror_matrix = np.array([
      [1,  0,  0,  0],
      [0, -1,  0,  0],
      [0,  0,  1,  0],
      [0,  0,  0,  1]
  ])
  mirrored_cloud = cloud.transform(mirror_matrix)
  ```
- Użycie `open3d.geometry.PointCloud`
- Alternatywnie: `trimesh` dla PLY z meshem (nie tylko point cloud)

### Kluczowe narzędzia:
- **Open3D**: `o3d.io.read_ply()`, `o3d.geometry.PointCloud.transform()`
- **Trimesh**: `trimesh.load()`, `mesh.apply_transform()` — lepsze dla mesh PLY
- **PyntCloud**: alternative, ale Open3D jest najbardziej dojrzała

---

## 3. FAZA 2: ICP ALIGNMENT (ORIGINAL ↔ MIRRORED)

### Problem:
Dopasowanie oryginalnego skanu do jego odbicia lustrzanego. Wymaga:
1. **Initial alignment** — przybliżone wyrównanie (symetryczna transformacja)
2. **Refinement** — precyzyjne dopasowanie metodą ICP

### Rozwiązania:

#### 3.1 Open3D ICP (podstawa)
```python
import open3d as o3d

# Point-to-point ICP
reg = o3d.pipelines.registration.registration_icp(
    source, target, threshold, init_transform,
    o3d.pipelines.registration.TransformationEstimationPointToPoint(),
    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=500)
)

# Point-to-plane ICP (lepsza zbieżność przy dobrym initial guess)
reg = o3d.pipelines.registration.registration_icp(
    source, target, threshold, init_transform,
    o3d.pipelines.registration.TransformationEstimationPointToPlane()
)
```

#### 3.2 RANSAC Global Registration (dla dużych offsetów)
```python
# Najpierw wyznaczenie punktów odpowiadających (correspondences)
# za pomocą FPFH descriptors + RANSAC
source_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
    source, o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=100))
target_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
    target, o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=100))

result = o3d.pipelines.registration.registration_ransac_based_on_fpfh_feature(
    source, target, source_fpfh, target_fpfh,
    max_correspondence_distance,
    o3d.pipelines.registration.ExtrinsicGuess(np.eye(4)),
    5,
    o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
    ransac_n=4,
    checks=100,
    criteria=[o3d.pipelines.registration.RANSACConvergenceCriteria(100, 5)])
```

#### 3.3 NICP (Normal Iterative Closest Point) — opcjonalnie
- Używa normali punktów (jeśli dostępne z skanu)
- Lepiej radzi sobie z powierzchniami zakrzywionymi
- Implementacja: `open3d.pipelines.registration.TransformationEstimationPointToPlane()`

#### 3.4 Symmetric ICP (nowoczesne podejście)
- Iteracyjnie odzwierciedla i dopasowuje
- Konwerguje do symetrycznego uśrednienia dwóch skanów
- Referencja: "Symmetric Point Set Registration by Mirror-Reflecting" (Li et al.)
- **Nie ma gotowej biblioteki**, ale koncepcja jest prosta do implementacji

### Kluczowe parametry:
- `threshold` — odległość korepondencji (0.01–0.05 dla skanów człowieka)
- `max_iteration` — 200–500 dla body scans
- `criteria` — convergence tolerance 1e-6, min_step 1e-8

---

## 4. FAZA 3: SEGMENTACJA CIAŁA (KLUCZOWY RESEARCH)

### Wymagane segmenty (8 części):
| Label | Anatomia          | PointNet++ Label |
|-------|-------------------|------------------|
| 1     | Głowa (head)      | 1                |
| 2     | Barki (shoulders) | 3, 4, 2          |
| 3     | Ramię (upper arm) | 5, 6             |
| 4     | Przedramię        | 9, 10            |
| 5     | Uda (thighs)      | 18, 19           |
| 6     | Podudzia          | 22, 23           |
| 7     | Miednica (pelvis) | 15, 16, 17       |
| 8     | Klatka piersiowa  | 15 (main body)   |

### 4.1 REKOMENDACJA GŁÓWNA: SegFit (ETH Zurich, 2025)

**Dlaczego SegFit jest najlepszy:**
1. **Hybrid approach** — łączy segmentację punktów z fittingiem SMPL-X
2. **Radzi sobie z occlusions** — przetestowany na InterCap, EgoBody, BEHAVE (real-world, noise, clutter)
3. **Iterative refinement** — SMPL-X fitting ulepszает segmentację, segmentacja ulepszает fitting (mutual boost)
4. **Body part centroids** — initial pose estimation guided by segmented parts
5. **Nearest-neighbor voting** — reassignment labels po fittingu
6. **Code available**: https://github.com/segfit/segfit

**Pipeline SegFit:**
```
Input PLY → Human3D network → Coarse body part labels
                                      ↓
                              Body part centroids → Initial SMPL-X fit
                                      ↓
                              Global ICP refinement → Refined SMPL-X
                                      ↓
                              Nearest-neighbor voting → Final labels
                                      ↓
                              (optional) Fine-tune segmentation network
```

**Cechy kluczowe:**
- Pose prior (SMPL-X) zapewnia anatomical plausibility
- Robust under occlusions/missing data
- Generalizes across diverse datasets bez dataset-specific tuning
- Działa na noisy point clouds z rzeczywistych sensorów

### 4.2 REKOMENDACJA ALTERNATYWNA: HumanPartSegmentation (Point Transformer)

**Dlaczego jako baseline:**
- Direct PLY processing (10000 vertices)
- 28-class labels = dokładnie nasze potrzeby
- Pretrained models: 4/6/14/28 classes
- Validation accuracy: 80.8% (28-class), 96.3% (6-class)
- Code: https://github.com/issacchan26/HumanPartSegmentation
- Framework: PyTorch Geometric + Point Transformer

**Zaawansowane:**
- Możliwość training na własnych danych
- Fine-tuning na skanach z postawą swobodną (free-standing)
- Point Transformer — state-of-the-art dla point clouds

### 4.3 REKOMENDACJA DLA SEGMENTACJI PRZEKROJÓW (LLM + SAM2)

**Koncepcja użytkownika jest trafna** — przekroje poprzeczne to najlepszy sposób na oddzielenie kończyn od tułowia.

#### 4.3.1 Ekstrakcja przekrojów z PLY
- **Plane Intersection**: przecięcie chmury punktów z płaszczyznami równoległymi do osi Z
- **Point Cloud Slicing**: grupowanie punktów w slim boxes po osi Z
- **Marching Squares**: generowanie 2D konturów z 3D przekrojów

#### 4.3.2 SAM2 / SegmentAnyBone na przekrojach
- **SlicerSegmentHumanBody** (Mazurowski Lab):
  - Integracja SAM2 z 3D Slicer
  - 2D labeling per slice + 3D propagation
  - Code: https://github.com/mazurowski-lab/SlicerSegmentHumanBody
  - Paper: arXiv:2401.12974

- **LLM-Seg** (ETH Zurich, 2024):
  - LLaVA (VLM) + SAM (mask proposals)
  - Reasoning segmentation — LLM interpretuje intencję i wybiera maski
  - Code: https://github.com/wangjunchi/LLMSeg
  - Paper: arXiv:2404.08767

#### 4.3.3 Small LLM do cross-section analysis
**Archeitektura rekomendowana:**
```
PLY Cross-section (2D image/slice)
         ↓
   Small LLM (Qwen2.5-3B, Phi-3-mini, Llama-3.2-3B)
         ↓
   "Analizuj przekrój na wysokości X. Gdzie kończy się
    tułów i zaczynają ramiona? Zwróć koordynaty graniczne."
         ↓
   Boundary coordinates → 3D label assignment
```

**Małe LLM na GPU (niskie wymagania):**
- **Qwen2.5-3B** — ~6GB VRAM, bardzo dobry reasoning
- **Phi-3-mini-4k** — ~3GB VRAM, szybki
- **Llama-3.2-3B** — ~6GB VRAM, good vision-language

**Wyzwanie:** LLM nie "widzi" raw PLY — potrzeba konwersji do:
1. **2D depth map** (rzut przekroju na płaszczyznę)
2. **2D point cloud image** (piksele = punkty, wartości = odległość)
3. **Contour image** (kontury z Marching Squares)

### 4.4 SMPL-X jako Ground Truth Generator

**Kluczowy insight:** SMPL-X nie jest tylko modelem fittingu — ma wbudowane semantic labels dla każdego wierzchołka:
- 14 body part categories
- Head, Neck, L/R Upper Arm, L/R Forearm, L/R Hand,
  Chest, Upper Legs, Lower Legs, Feet

**Zastosowanie:**
- Fitting SMPL-X do skanu → SMPL-X mesh ma gotowe body part labels
- Projection: SMPL-X labels → nearest-neighbor → PLY point labels
- **To jest najprecyzyjniejsza metoda segmentacji** dla danych antropometrycznych

### 4.5 Human3D (ICCV 2023) — Alternatywa

- Transformer-based, multi-human body-part segmentation
- Trained on synthetic data + pseudo-labels
- Two-level queries: instance masks + body parts
- Works on cluttered indoor 3D scenes
- Code: https://github.com/pointcloud/SegAnyBone (via Human3D)
- **Plus:** działa na wielu ludziach naraz
- **Minus:** może być overkill dla single-person scans

### 4.6 Human3DParsing (2025) — Nowe

- Part segmentation of human meshes via multi-view human parsing
- Paper: arXiv:2507.18655
- Code: https://github.com/JamesMcCullochDickens/Human3DParsing
- Nowy, świeży podejście — warto monitorować

---

## 5. STRATEGIA DLA POSTAWY SWOBODNEJ (FREE-STANDING)

### Problem: ręce i dłonie dotykają klatki piersiowej

### Rozwiązania:

#### 5.1 Geometria + Topologia
- **Distance-based separation**: punkty na ramionach mają większą odległość od ciała w osi X (bocznie), nawet gdy dotykają
- **Curvature analysis**: tułów ma inną krzywiznę niż ramię
- **Skeleton extraction**: szkielet ciała → ramiona odgałęziają się od barków, nie od klatki

#### 5.2 SMPL-X Prior
- SMPL-X ma anatomically plausible topology
- Fitting SMPL-X wymusza anatomical correctness
- Nawet przy occlusions, SMPL-X "wie" że ramię jest przytwierdzone do barku, nie do klatki

#### 5.3 Cross-section + LLM (koncepcja użytkownika)
- W przekrojach poprzecznych:
  - Poziom głowy: tylko głowa
  - Poziom barków: tułów + 2 ręce
  - Poziom klatki: tułów + 2 ręce (dotyk)
  - Poziom miednicy: tylko tułów/miednica
  - Poziom ud: 2 uda + tułów (dolny)
- LLM może analizować kształt przekroju i identyfikować "gałęzie" (ramiona) odgałęziające się od "pnia" (tułów)

#### 5.4 Graph-based Segmentation
- Construct KNN graph of points
- Use graph Laplacian spectral clustering
- Seed points: head centroid, shoulder centroids, pelvis centroid
- Propagate labels via graph cuts

#### 5.5 Multi-model Ensemble
- SegFit segmentation + SMPL-X labels + Point Transformer predictions
- Majority voting → final labels
- Reduces individual model weaknesses

---

## 6. STACK TECHNOLOGICZNY — REKOMENDACJA

### Python Libraries:
| Package       | Wersja  | Użycie                          |
|---------------|---------|---------------------------------|
| open3d        | 0.18+   | PLY I/O, ICP, visualization     |
| trimesh       | 4.x     | PLY processing, transforms      |
| torch         | 2.x     | DL models                       |
| pytorch-geometric | 2.x | Point Transformer               |
| smplx         | 0.1.28+ | SMPL-X model, fitting           |
| numpy         | 1.x     | math, arrays                    |
| scikit-learn  | 1.x     | clustering, nearest-neighbor    |
| matplotlib    | 3.x     | visualization                   |

### Optional (dla LLM cross-section):
| Package       | Wersja  | Użycie                          |
|---------------|---------|---------------------------------|
| transformers  | 4.x     | LLM inference                   |
| vllm          | 0.x     | Fast LLM serving                |
| opencv-python | 4.x     | 2D image processing             |
| segment-anything-2 | git  | SAM2 for slice segmentation     |

---

## 7. PLAN IMPLEMENTACJI

### Etap 1: Core (2-3 tygodnie)
- [ ] PLY loader + mirror reflection (Open3D/Trimesh)
- [ ] ICP registration (Open3D point-to-point + point-to-plane)
- [ ] RANSAC global registration for initial alignment
- [ ] Basic visualization pipeline

### Etap 2: Segmentation Baseline (3-4 tygodnie)
- [ ] Integrate HumanPartSegmentation (Point Transformer)
- [ ] Fine-tune on free-standing pose data
- [ ] 6-class mode → 28-class mode evaluation
- [ ] Validation on own dataset

### Etap 3: SMPL-X Pipeline (3-4 tygodnie)
- [ ] SMPL-X fitting (pytorch3d / smplx)
- [ ] Body part label projection (SMPL-X → PLY)
- [ ] SMPL-X + Point Transformer fusion
- [ ] Evaluation vs ground truth

### Etap 4: Cross-section + LLM (4-6 tygodni)
- [ ] 2D cross-section extraction from 3D PLY
- [ ] Depth map / contour generation
- [ ] Small LLM inference pipeline (Qwen2.5-3B)
- [ ] SAM2 integration for slice segmentation
- [ ] 2D→3D label aggregation

### Etap 5: Integrated System (2-3 tygodnie)
- [ ] Combine all methods into unified pipeline
- [ ] Ensemble / voting system
- [ ] UI/visualization (Plotly 3D, Streamlit)
- [ ] Performance optimization
- [ ] Documentation

---

## 8. ŹRÓDŁA I REFERENCE

### Kluczowe paperi:
1. **SegFit** (Lascheit et al., 2025) — "Robust Human Registration with Body Part Segmentation"
   - arXiv:2504.03602 | https://segfit.github.io/
2. **Human3D** (Takmaz et al., ICCV 2023) — "3D Segmentation of Humans in Point Clouds with Synthetic Data"
   - https://github.com/pointcloud/SegAnyBone
3. **HumanPartSegmentation** (Point Transformer) — body part segmentation
   - https://github.com/issacchan26/HumanPartSegmentation
4. **SMPL-X** (Pavlakos et al., 2019) — unified 3D body model
   - https://github.com/vchoutas/smplx
5. **LLM-Seg** (Wang & Ke, 2024) — LLM reasoning for segmentation
   - arXiv:2404.08767 | https://github.com/wangjunchi/LLMSeg
6. **SlicerSegmentHumanBody** (Mazurowski Lab, 2024)
   - arXiv:2401.12974 | https://github.com/mazurowski-lab/SlicerSegmentHumanBody
7. **Human3DParsing** (Dickens & Hamad, 2025) — multi-view parsing
   - arXiv:2507.18655 | https://github.com/JamesMcCullochDickens/Human3DParsing
8. **PointTransformerV3** (Hu et al., 2024) — SOTA point cloud backbone
   - https://github.com/Pointcept/Pointcept
9. **Open3D ICP** — standard ICP implementation
   - https://www.open3d.org/docs/latest/tutorial/Basic/icp_registration.html

### Benchmark datasets:
- **InterCap** — multi-view human scans, real-world
- **EgoBody** — egocentric body scans with clutter
- **BEHAVE** — humans interacting with scenes
- **FAUST** — high-quality human meshes (for training)
- **SAROS** — 24 body part labels

---

## 9. PODSUMOWANIE REKOMENDACJI

### Best single approach: **SegFit + SMPL-X**
- Najbardziej dojrzałe rozwiązanie
- Najlepsza obsługa occlusions i free-standing poses
- Code available, tested on real data
- Iterative refinement loop (segmentation ↔ fitting)

### Best alternative: **Point Transformer + SMPL-X projection**
- Bardziej modularne, łatwiejsze do customizacji
- Możliwość fine-tuning na własnych danych
- 28-class labels exactly match requirements

### Best cross-section approach: **SAM2 + Small LLM**
- Użytkownik ma rację — przekroje to naturalny sposób separacji kończyn
- SAM2 daje good 2D segmentation
- LLM dodaje reasoning do interpretacji kształtów
- Complements the 3D approach for challenging regions

### Critical success factor:
**Fine-tuning na danych z postawą swobodną** — wszystkie modele są trenowane na danych T-pose lub A-pose. Klucz do sukcesu to dataset z naturalnymi postawami (ramiona przy ciele, dłonie dotykające tułowia).
