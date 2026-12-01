# GEOINTEL — AI-Powered Visual Geolocation & Intelligence Platform

> **Answering "Where might this photograph have been taken?" through PyTorch computer vision, FAISS similarity retrieval, and uncertainty-aware geospatial intelligence.**

---

## 1. Project Overview

**GEOINTEL** is a full-stack, production-oriented visual geolocation and geospatial intelligence platform. Given an uploaded photograph, GEOINTEL validates and sanitizes the image (stripping sensitive EXIF/GPS metadata), extracts deep visual embeddings using PyTorch (`ResNet50` / `CLIP ViT-B/32`), retrieves the closest matching open-licensed reference photographs via **FAISS**, performs hierarchical geographic region prediction, and renders the estimated location and geodesic uncertainty bounds on an interactive **MapLibre GL JS** world map.

## 2. Problem Statement

Determining the geographic origin of an image without reliable metadata is a challenging multimodal problem. Naive classifiers often overclaim exact GPS coordinates or leak spatial proximity during evaluation. GEOINTEL addresses this by combining:
- **Hierarchical geographic estimation** (Country → Region → Local Estimate only when consensus and similarity thresholds are met).
- **Explicit geodesic uncertainty visualization** (rendered as Haversine-derived GeoJSON uncertainty circles rather than misleading exact pins).
- **Leakage-free spatial evaluation** (preventing duplicate images and nearby capture clusters from straddling train/test splits).
- **Privacy-by-design** (EXIF stripping, no facial recognition, no personal address inference, and user-controlled deletion).

## 3. Project Objectives

1. Ingest and index legitimate, open-licensed geotagged visual datasets (Wikimedia Commons, Mapillary, OpenStreetMap, GeoNames).
2. Perform real-time computer vision feature extraction and similarity retrieval using PyTorch and FAISS.
3. Provide evidence-based, non-fabricated model explanations grounded in objective CV metrics and nearest-neighbor retrieval.
4. Expose a clean, documented FastAPI REST API with PostgreSQL/PostGIS persistence (and SQLite local fallback) plus Celery/Redis async job support.
5. Deliver a dark-mode geospatial SaaS interface with 9 functional analytical modules.

## 4. Core Features

- **Command Dashboard (`Overview`)**: Live telemetry on analyses run, countries represented, average inference latency, active model version, and global coverage map.
- **Image Analysis Lab**: Drag-and-drop upload, format/size validation, automatic EXIF stripping, OpenCV quality scoring, PyTorch inference, and interactive result map.
- **Geolocation Map**: MapLibre GL JS world map with uncertainty area polygons, alternative region markers, and live coordinate readout.
- **Visual Similarity Explorer**: Side-by-side comparison of the query photograph against top FAISS reference matches with cosine similarity scores and licensing attribution.
- **Prediction Intelligence**: Objective OpenCV metrics (sharpness, edge density, vegetation/sky/arid ratios, K-means dominant colors), semantic cues, reasoning, and limitations.
- **Analysis History**: Searchable, filterable audit log with one-click inspection and permanent deletion.
- **Dataset Center**: Live Wikimedia Commons geosearch ingestion, quality/deduplication stats, and connector status for Mapillary and OSM/GeoNames.
- **Model Performance Center**: Measured evaluation metrics on spatially-isolated test splits, Haversine distance thresholds, and confusion matrix.
- **Settings & Privacy Governance**: Runtime diagnostics, privacy safeguards, and Swagger API documentation link.

## 5. Real-World Applications

- Open-source geospatial research and environmental monitoring
- Cultural heritage and public landmark cataloging
- Disaster response and infrastructure assessment (verifying regional context of public field imagery)
- Academic computer vision benchmarking for cross-view / visual place recognition

## 6. System Architecture

```mermaid
flowchart LR
    U[React + TypeScript + MapLibre UI] -->|REST / Multipart| API[FastAPI Backend]
    API --> VAL[Image Validation & EXIF Stripping]
    VAL --> CV[OpenCV Quality & Visual Stats]
    CV --> ML[PyTorch Backbone: ResNet50 / CLIP]
    ML --> HEAD[HierarchicalGeoClassifier]
    ML --> FAISS[FAISS IndexFlatIP Cosine Search]
    HEAD --> GEO[Haversine & Shapely Uncertainty GeoJSON]
    FAISS --> GEO
    GEO --> DB[(PostgreSQL + PostGIS / SQLite)]
    API -.->|Optional Async| CEL[Celery Worker + Redis]
    CEL --> ML
```

## 7. Machine Learning Architecture

1. **Feature Extraction Backbone**:
   - Primary: `CLIP (openai/clip-vit-base-patch32)` when cached/configured, producing 512-D L2-normalized multimodal embeddings and zero-shot visual-semantic cue scores.
   - Fallback / Lightweight Default: `ResNet50 (ImageNet-1K)` (`torchvision.models.resnet50`) with deterministic 512-D L2-normalized projection.
2. **Hierarchical GeoClassifier (`HierarchicalGeoClassifier`)**:
   - PyTorch MLP (`Linear(512→256) → LayerNorm → GELU → Dropout → Linear(256→128)`) with dual classification heads for **Country** and **Region**.
3. **FAISS Retrieval & Geodesic Estimation**:
   - `faiss.IndexFlatIP` computes exact cosine similarity over L2-normalized reference embeddings.
   - Weighted geodesic centroid and neighbor dispersion determine whether granularity is `local_estimate`, `region`, or `country`, and compute the `uncertainty_radius_km`.

## 8. Image Processing Workflow

1. **Validation**: Verifies JPEG/PNG/WEBP magic bytes via Pillow `Image.verify()`, enforces dimensions (`64×64` to `12000×12000`) and size (`≤ 15 MB`).
2. **Privacy Sanitization**: Applies `ImageOps.exif_transpose` and re-encodes a clean RGB buffer, stripping all EXIF/GPS/device tags.
3. **Deduplication**: Computes both `SHA-256` cryptographic hash and perceptual hash (`imagehash.phash`).
4. **Objective CV Metrics**: Computes Laplacian sharpness variance, brightness, contrast, Canny edge density, HSV vegetation/sky/arid/built ratios, and 3-color K-means palette.

## 9. Dataset Sources & Licensing

| Connector | Implementation Status | License | Notes |
|---|---|---|---|
| **Wikimedia Commons** | **Live External API** (`commons.wikimedia.org/w/api.php`) | CC BY-SA / Public Domain (per-file recorded) | Geosearch + Imageinfo API; downloads & validates real geotagged landmark images |
| **Mapillary** | **Live API v4 Connector** (`graph.mapillary.com`) | CC BY-SA 4.0 | Requires user-supplied `MAPILLARY_ACCESS_TOKEN` in `.env` |
| **OpenStreetMap & GeoNames** | **Metadata / Gazetteer Connector** | ODbL 1.0 / CC BY 4.0 | Place metadata & attribution |

> No restricted services (such as Google Street View) are scraped, and no GPS labels are fabricated.

## 10. Geographic Prediction & Similarity Methodology

- **Similarity**: Cosine similarity on L2-normalized 512-D vectors via FAISS `IndexFlatIP`, supporting country-code and category metadata filtering.
- **Granularity Safeguard**: Coordinates are only labeled `local_estimate` when top cosine similarity `≥ 0.78`, neighbor spread `≤ 50 km`, and confidence `≥ 0.68`. Otherwise predictions are explicitly surfaced as `region` or `country` estimates with an expanded uncertainty polygon.
- **Non-Proof Disclaimer**: Visually similar reference images are presented as supporting evidence, never as proof of identical capture location.

## 11. Model Evaluation Methodology

- **Leakage-Free Spatial Split** (`geographical_train_test_split` in `backend/app/geospatial/utils.py`):
  - Deduplicates by `SHA-256` and `phash`.
  - Groups records into spatial grid cells sized to `≥ 25 km` separation so nearby photographs and capture sequences never straddle train and test splits.
- **Metrics Computed**:
  - Country Top-1 Accuracy, Region Accuracy, Top-5 Accuracy
  - Mean & Median Haversine Geodesic Distance Error (km)
  - Percentage of predictions within `10 km`, `50 km`, and `100 km`
  - Confusion Matrix on held-out spatial test records

## 12. Technology Stack

- **Frontend**: React 18, TypeScript, Vite, Tailwind CSS, Framer Motion, Recharts, TanStack Query, MapLibre GL JS, Lucide Icons
- **Backend**: Python 3.12+/3.14, FastAPI, Pydantic v2, SQLAlchemy 2, GeoAlchemy2, SlowAPI
- **ML & CV**: PyTorch, Torchvision, HuggingFace Transformers (CLIP), OpenCV, Pillow, ImageHash, Scikit-learn, NumPy, Pandas
- **Similarity & Geospatial**: FAISS (`faiss-cpu`), Shapely, Geopy, GeoPandas, PostgreSQL + PostGIS (with SQLite local dev fallback)
- **Infrastructure**: Celery, Redis, Docker, Docker Compose, GitHub Actions

## 13. Complete Folder Structure

```text
geo-intel/
├── .github/workflows/ci.yml
├── backend/
│   ├── app/
│   │   ├── api/routes.py
│   │   ├── core/{config.py,logging.py}
│   │   ├── database/session.py
│   │   ├── geospatial/utils.py
│   │   ├── ml/{engine.py,evaluation.py,preprocessing.py}
│   │   ├── models/entities.py
│   │   ├── schemas/api.py
│   │   ├── services/{analysis_service.py,dataset_ingestion.py}
│   │   ├── similarity/faiss_index.py
│   │   ├── workers/{celery_app.py,tasks.py}
│   │   └── main.py
│   └── tests/
│       ├── test_api.py
│       ├── test_geospatial.py
│       └── test_preprocessing_and_similarity.py
├── frontend/
│   ├── src/
│   │   ├── components/{GeoMap.tsx,Sidebar.tsx,ui/Primitives.tsx}
│   │   ├── lib/api.ts
│   │   ├── pages/{OverviewPage.tsx,AnalysisLabPage.tsx,GeolocationMapPage.tsx,SimilarityExplorerPage.tsx,PredictionIntelligencePage.tsx,HistoryPage.tsx,DatasetCenterPage.tsx,ModelPerformancePage.tsx,SettingsPage.tsx}
│   │   ├── test/{App.test.tsx,setup.ts}
│   │   ├── types/geointel.ts
│   │   ├── App.tsx
│   │   └── main.tsx
│   ├── package.json
│   └── vite.config.ts
├── datasets/
├── model_artifacts/
├── notebooks/
├── scripts/seed_and_evaluate.py
├── docs/
├── screenshots/
├── docker-compose.yml
├── Dockerfile
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## 14. Prerequisites & Installation

- **Python** 3.12+ (tested on 3.12 & 3.14)
- **Node.js** 20+ & **npm**
- Optional for production: **Docker & Docker Compose**, **PostgreSQL 16 + PostGIS 3.4**, **Redis 7**

### Quick Local Setup (Windows / macOS / Linux)

```bash
cd geo-intel
cp .env.example .env

# 1. Backend virtual environment
python -m venv backend/.venv
# Windows PowerShell:
.\backend\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source backend/.venv/bin/activate

pip install -r requirements.txt

# 2. Seed genuine Wikimedia Commons dataset & evaluate initial model
python scripts/seed_and_evaluate.py

# 3. Start FastAPI backend
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

In a second terminal:

```bash
cd geo-intel/frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser. API documentation is at `http://localhost:8000/docs`.

### Docker Compose Setup (PostgreSQL + PostGIS + Redis + Celery)

```bash
cd geo-intel
cp .env.example .env
docker compose up --build
```

## 15. API Documentation

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Service, DB dialect, ML backbone, and FAISS vector count |
| `POST` | `/api/analysis/upload` | Validate image, strip EXIF, compute hashes & CV stats |
| `POST` | `/api/analysis/predict` | Run PyTorch + FAISS geolocation inference |
| `GET` | `/api/analysis/{analysis_id}` | Retrieve full analysis result & GeoJSON uncertainty |
| `DELETE` | `/api/analysis/{analysis_id}` | Permanently delete analysis record & uploaded file |
| `GET` | `/api/geolocation/{analysis_id}` | Spatial prediction & uncertainty polygon |
| `GET` | `/api/geolocation/alternatives` | Alternative regions or dataset country distribution |
| `POST` | `/api/similarity/search` | Filtered FAISS cosine similarity search |
| `GET` | `/api/similarity/{analysis_id}` | Similarity matches for an analysis |
| `GET` | `/api/datasets` | List dataset connectors and statistics |
| `GET` | `/api/datasets/{dataset_id}` | Inspect dataset records & attributions |
| `POST` | `/api/datasets/ingest` | Trigger live Wikimedia Commons dataset ingestion |
| `GET` | `/api/models` | List evaluated model versions |
| `GET` | `/api/models/metrics` | Active model evaluation summary |
| `POST` | `/api/models/evaluate` | Train & evaluate on spatially-isolated split |
| `GET` | `/api/history` | Search & filter analysis history |
| `GET` | `/api/monitoring/metrics` | Dashboard telemetry & country distribution |

## 16. Testing

```bash
# Backend Pytest suite
cd geo-intel
./backend/.venv/Scripts/python -m pytest backend/tests -v

# Frontend React Testing Library (Vitest)
cd geo-intel/frontend
npm run test
npm run build
```

## 17. Privacy, Security & Limitations

- **Privacy**: All EXIF/IPTC/GPS metadata is stripped before saving uploaded images. No facial recognition, person tracking, or private address inference is performed. Users can delete any analysis immediately via `DELETE /api/analysis/{analysis_id}`.
- **Known Limitations**: Small reference corpora may yield broad regional/country uncertainty circles; unseen countries in a strict spatial split cannot be classified by supervised heads until representative samples from multiple spatial clusters are ingested.

## 18. License

MIT License. Individual dataset images retain their respective Wikimedia Commons / Mapillary / OpenStreetMap licenses as recorded in the database.
