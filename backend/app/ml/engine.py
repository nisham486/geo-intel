from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from app.core.config import get_settings
from app.core.logging import logger
from app.geospatial.utils import haversine_km
from app.similarity.faiss_index import FaissSimilarityIndex

VISUAL_CLUE_PROMPTS: List[Tuple[str, str]] = [
    ("urban_skyline", "a modern city skyline with tall skyscrapers and commercial buildings"),
    ("historic_european", "historic European stone architecture, plazas, or cathedrals"),
    ("east_asian_urban", "East Asian urban streetscape, temples, or signage"),
    ("coastal_maritime", "a coastal shoreline, cliffs, harbor, or ocean waterfront"),
    ("alpine_mountain", "mountain peaks, alpine valleys, or rugged highland terrain"),
    ("arid_desert", "arid desert landscape, sandstone formations, or dry scrubland"),
    ("tropical_vegetation", "lush tropical vegetation, palm trees, or humid rainforest"),
    ("temperate_forest", "temperate forest, green hills, or rural countryside"),
    ("monument_landmark", "a famous public monument, bridge, or architectural landmark"),
    ("street_infrastructure", "a public street, road markings, sidewalks, or transit infrastructure"),
]


class HierarchicalGeoClassifier(nn.Module):
    """Lightweight PyTorch MLP head over 512-d image embeddings for country & region classification."""

    def __init__(self, input_dim: int, num_countries: int, num_regions: int):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.country_head = nn.Linear(128, num_countries)
        self.region_head = nn.Linear(128, num_regions)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.shared(x)
        return self.country_head(h), self.region_head(h)


class GeoIntelMLEngine:
    """
    Modular PyTorch visual geolocation & similarity engine.

    Uses CLIP ViT-B/32 (`openai/clip-vit-base-patch32`) for 512-d multimodal embeddings
    and zero-shot visual clue extraction, with a trained HierarchicalGeoClassifier head
    and FAISS cosine-similarity retrieval. Falls back to Torchvision ResNet50 if CLIP
    weights are unavailable offline.
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self.device = torch.device(self.settings.ML_DEVICE)
        self.clip_model = None
        self.clip_processor = None
        self.resnet_model = None
        self.resnet_transform = None
        self.text_clue_features: Optional[np.ndarray] = None
        self.backend_name: str = "uninitialized"
        self.embedding_dim: int = 512

        self.geo_head: Optional[HierarchicalGeoClassifier] = None
        self.country_labels: List[str] = []
        self.region_labels: List[str] = []
        self.country_centroids: Dict[str, Tuple[float, float, str]] = {}

        self._load_backbone()
        self._load_geo_head()

    def _load_backbone(self) -> None:
        # 1. Try cached CLIP ViT-B/32 (instant if already cached locally)
        try:
            from transformers import CLIPModel, CLIPProcessor

            model_id = self.settings.CLIP_MODEL_NAME
            logger.info(f"Checking local cache for CLIP model '{model_id}' on {self.device}...")
            self.clip_processor = CLIPProcessor.from_pretrained(model_id, local_files_only=True)
            self.clip_model = CLIPModel.from_pretrained(model_id, local_files_only=True).to(self.device)
            self.clip_model.eval()
            self.embedding_dim = int(self.clip_model.config.projection_dim)
            self.backend_name = f"CLIP ({model_id})"
            self._precompute_text_clues()
            logger.info(f"Loaded {self.backend_name} from cache successfully (dim={self.embedding_dim}).")
            return
        except Exception as exc:
            logger.info(f"Local CLIP cache not complete ({exc}); loading Torchvision ResNet50...")

        # 2. Try Torchvision ResNet50
        try:
            import torchvision.models as models

            weights = models.ResNet50_Weights.DEFAULT
            base = models.resnet50(weights=weights)
            # Project 2048-d pooled features deterministically to 512-d
            base.fc = nn.Identity()
            self.resnet_model = base.to(self.device)
            self.resnet_model.eval()
            self.resnet_transform = weights.transforms()
            self.embedding_dim = 512
            self.backend_name = "ResNet50 (ImageNet-1K)"
            logger.info("Loaded ResNet50 fallback backbone.")
            return
        except Exception as exc:
            logger.warning(f"ResNet50 pretrained weights unavailable ({exc}); using deterministic ConvNet fallback.")

        # 3. Offline untrained ConvNet fallback (only if no weights cached and no internet)
        import torchvision.transforms as T

        self.resnet_model = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        ).to(self.device)
        self.resnet_model.eval()
        self.resnet_transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.embedding_dim = 512
        self.backend_name = "PyTorch ConvNet (Offline Fallback)"

    def _precompute_text_clues(self) -> None:
        if self.clip_model is None or self.clip_processor is None:
            return
        prompts = [p[1] for p in VISUAL_CLUE_PROMPTS]
        inputs = self.clip_processor(text=prompts, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            text_feats = self.clip_model.get_text_features(**inputs)
            text_feats = F.normalize(text_feats, p=2, dim=-1)
        self.text_clue_features = text_feats.cpu().numpy().astype(np.float32)

    def _load_geo_head(self) -> None:
        artifacts_dir = Path(self.settings.MODEL_ARTIFACTS_DIR)
        ckpt_path = artifacts_dir / "geo_classifier.pt"
        meta_path = artifacts_dir / "geo_classifier_meta.json"
        if not ckpt_path.exists() or not meta_path.exists():
            return
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.country_labels = meta["country_labels"]
            self.region_labels = meta["region_labels"]
            self.country_centroids = {
                k: (v["lat"], v["lon"], v["code"]) for k, v in meta.get("country_centroids", {}).items()
            }
            head = HierarchicalGeoClassifier(
                input_dim=int(meta.get("input_dim", self.embedding_dim)),
                num_countries=len(self.country_labels),
                num_regions=len(self.region_labels),
            )
            head.load_state_dict(torch.load(ckpt_path, map_location=self.device, weights_only=True))
            head.to(self.device)
            head.eval()
            self.geo_head = head
            logger.info(
                f"Loaded HierarchicalGeoClassifier ({len(self.country_labels)} countries, {len(self.region_labels)} regions)."
            )
        except Exception as exc:
            logger.warning(f"Could not load geo_classifier.pt: {exc}")

    def encode_image(self, rgb_image: Image.Image) -> np.ndarray:
        """Return an L2-normalized 512-d float32 embedding for an RGB PIL image."""
        if self.clip_model is not None and self.clip_processor is not None:
            inputs = self.clip_processor(images=rgb_image, return_tensors="pt").to(self.device)
            with torch.no_grad():
                feats = self.clip_model.get_image_features(**inputs)
                feats = F.normalize(feats, p=2, dim=-1)
            return feats.cpu().numpy().astype(np.float32)[0]

        tensor = self.resnet_transform(rgb_image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feats = self.resnet_model(tensor)
            if feats.shape[-1] > 512:
                # Deterministic 2048 -> 512 projection via chunk averaging
                feats = feats.view(feats.shape[0], 512, -1).mean(dim=-1)
            feats = F.normalize(feats, p=2, dim=-1)
        return feats.cpu().numpy().astype(np.float32)[0]

    def extract_visual_clues(self, embedding: np.ndarray, visual_stats: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract actual model-derived visual clue scores (CLIP text-image similarity or CV stats)."""
        clues: List[Dict[str, Any]] = []
        if self.text_clue_features is not None:
            sims = np.dot(self.text_clue_features, embedding)
            # Softmax temperature scaling for interpretable relative prominence
            exp_s = np.exp((sims - np.max(sims)) * 12.0)
            probs = exp_s / np.sum(exp_s)
            ranked = sorted(
                zip(VISUAL_CLUE_PROMPTS, sims.tolist(), probs.tolist()),
                key=lambda x: x[1],
                reverse=True,
            )
            for (key, desc), raw_sim, rel_prob in ranked[:5]:
                clues.append({
                    "clue_key": key,
                    "description": desc,
                    "cosine_similarity": round(float(raw_sim), 4),
                    "relative_weight": round(float(rel_prob), 4),
                    "source": "CLIP zero-shot visual-semantic alignment",
                })
        else:
            # Objective OpenCV-derived clues when CLIP text encoder is offline
            clues = [
                {
                    "clue_key": "vegetation_cover",
                    "description": "Green vegetation pixel proportion",
                    "cosine_similarity": float(visual_stats.get("vegetation_ratio", 0.0)),
                    "relative_weight": float(visual_stats.get("vegetation_ratio", 0.0)),
                    "source": "OpenCV HSV vegetation band",
                },
                {
                    "clue_key": "structural_edges",
                    "description": "Architectural / geometric edge density",
                    "cosine_similarity": float(visual_stats.get("edge_density", 0.0)),
                    "relative_weight": float(visual_stats.get("edge_density", 0.0)),
                    "source": "OpenCV Canny edge density",
                },
                {
                    "clue_key": "sky_water_presence",
                    "description": "Blue sky or open water pixel proportion",
                    "cosine_similarity": float(visual_stats.get("sky_water_ratio", 0.0)),
                    "relative_weight": float(visual_stats.get("sky_water_ratio", 0.0)),
                    "source": "OpenCV HSV sky/water band",
                },
            ]
        return clues

    def predict(
        self,
        rgb_image: Image.Image,
        visual_stats: Dict[str, Any],
        faiss_index: FaissSimilarityIndex,
        top_k_similar: int = 6,
    ) -> Dict[str, Any]:
        """Run full hierarchical geolocation prediction + FAISS visual similarity retrieval."""
        t0 = time.perf_counter()
        embedding = self.encode_image(rgb_image)
        visual_clues = self.extract_visual_clues(embedding, visual_stats)

        # Retrieve top visually similar reference images via FAISS
        raw_matches = faiss_index.search(embedding, top_k=max(top_k_similar, 10))

        # Aggregate country and region scores from FAISS neighbors + trained geo_head
        country_scores: Dict[str, float] = {}
        country_codes: Dict[str, str] = {}
        region_scores: Dict[str, float] = {}
        country_coords: Dict[str, List[Tuple[float, float, float]]] = {}

        for meta, sim in raw_matches:
            c_name = meta.get("country_name", "Unknown")
            c_code = meta.get("country_code", "UN")
            r_name = meta.get("region_name", "Unknown Region")
            lat = float(meta["latitude"])
            lon = float(meta["longitude"])
            weight = max(0.01, sim ** 2)

            country_scores[c_name] = country_scores.get(c_name, 0.0) + weight
            country_codes[c_name] = c_code
            region_key = f"{r_name}||{c_name}"
            region_scores[region_key] = region_scores.get(region_key, 0.0) + weight
            country_coords.setdefault(c_name, []).append((lat, lon, weight))

        # Blend with trained HierarchicalGeoClassifier if loaded
        if self.geo_head is not None and self.country_labels:
            x = torch.from_numpy(embedding).unsqueeze(0).to(self.device)
            with torch.no_grad():
                c_logits, r_logits = self.geo_head(x)
                c_probs = F.softmax(c_logits, dim=-1)[0].cpu().numpy()
                r_probs = F.softmax(r_logits, dim=-1)[0].cpu().numpy()

            max_knn = max(country_scores.values()) if country_scores else 1.0
            for idx, c_name in enumerate(self.country_labels):
                prob = float(c_probs[idx])
                country_scores[c_name] = country_scores.get(c_name, 0.0) + prob * max_knn * 0.65
                if c_name not in country_codes and c_name in self.country_centroids:
                    country_codes[c_name] = self.country_centroids[c_name][2]

            for idx, r_label in enumerate(self.region_labels):
                prob = float(r_probs[idx])
                # region_labels stored as "Region||Country"
                region_scores[r_label] = region_scores.get(r_label, 0.0) + prob * max_knn * 0.55

        if not country_scores:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "predicted_country": "Undetermined",
                "predicted_country_code": "UN",
                "predicted_region": "No indexed reference dataset available",
                "estimated_latitude": None,
                "estimated_longitude": None,
                "uncertainty_radius_km": 2000.0,
                "confidence_score": 0.0,
                "prediction_granularity": "country",
                "alternative_predictions": [],
                "visual_features": {**visual_stats, "semantic_clues": visual_clues, "backbone": self.backend_name},
                "reasoning": ["No reference embeddings are currently indexed in FAISS."],
                "limitations": ["Ingest an authorized dataset in Dataset Center before running predictions."],
                "similarity_matches": [],
                "inference_duration_ms": elapsed_ms,
                "embedding": embedding,
            }

        total_score = sum(country_scores.values()) or 1.0
        sorted_countries = sorted(country_scores.items(), key=lambda x: x[1], reverse=True)
        top_country, top_c_score = sorted_countries[0]
        top_country_code = country_codes.get(top_country, "UN")

        # Normalize top-1 confidence carefully; cap at 0.96 so we never overclaim certainty
        top_sim = raw_matches[0][1] if raw_matches else 0.0
        raw_conf = 0.55 * (top_c_score / total_score) + 0.45 * top_sim
        confidence_score = round(float(max(0.05, min(0.96, raw_conf))), 4)

        # Best region within top_country
        country_regions = [
            (k.split("||")[0], v)
            for k, v in region_scores.items()
            if k.endswith(f"||{top_country}")
        ]
        if country_regions:
            country_regions.sort(key=lambda x: x[1], reverse=True)
            predicted_region = country_regions[0][0]
        else:
            predicted_region = f"{top_country} (Broad Region)"

        # Estimate coordinates from weighted centroid of top-country neighbors
        pts = country_coords.get(top_country, [])
        if pts:
            w_sum = sum(w for _, _, w in pts)
            est_lat = sum(lat * w for lat, _, w in pts) / w_sum
            est_lon = sum(lon * w for _, lon, w in pts) / w_sum
            spread_km = float(np.mean([haversine_km(est_lat, est_lon, lat, lon) for lat, lon, _ in pts]))
        elif top_country in self.country_centroids:
            est_lat, est_lon, _ = self.country_centroids[top_country]
            spread_km = 250.0
        else:
            est_lat, est_lon = None, None
            spread_km = 500.0

        # Determine granularity & uncertainty radius honestly
        if top_sim >= 0.78 and spread_km <= 50.0 and confidence_score >= 0.68:
            granularity = "local_estimate"
            uncertainty_radius_km = round(max(12.0, spread_km * 1.25), 1)
        elif confidence_score >= 0.40:
            granularity = "region"
            uncertainty_radius_km = round(max(45.0, spread_km + (1.0 - confidence_score) * 280.0), 1)
        else:
            granularity = "country"
            uncertainty_radius_km = round(max(180.0, spread_km + (1.0 - confidence_score) * 650.0), 1)

        # Alternative predictions (top 4 runner-up countries)
        alternatives: List[Dict[str, Any]] = []
        for alt_country, alt_score in sorted_countries[1:5]:
            alt_pts = country_coords.get(alt_country, [])
            if alt_pts:
                aw = sum(w for _, _, w in alt_pts)
                a_lat = round(sum(lat * w for lat, _, w in alt_pts) / aw, 4)
                a_lon = round(sum(lon * w for _, lon, w in alt_pts) / aw, 4)
            elif alt_country in self.country_centroids:
                a_lat, a_lon, _ = self.country_centroids[alt_country]
            else:
                a_lat, a_lon = None, None

            alt_regions = [
                (k.split("||")[0], v)
                for k, v in region_scores.items()
                if k.endswith(f"||{alt_country}")
            ]
            alt_region = max(alt_regions, key=lambda x: x[1])[0] if alt_regions else alt_country
            alternatives.append({
                "country": alt_country,
                "country_code": country_codes.get(alt_country, "UN"),
                "region": alt_region,
                "confidence": round(float(alt_score / total_score), 4),
                "latitude": a_lat,
                "longitude": a_lon,
            })

        # Build evidence-based similarity matches
        similarity_matches: List[Dict[str, Any]] = []
        for rank_idx, (meta, sim) in enumerate(raw_matches[:top_k_similar], start=1):
            dist_km = None
            if est_lat is not None and est_lon is not None:
                dist_km = round(haversine_km(est_lat, est_lon, float(meta["latitude"]), float(meta["longitude"])), 2)
            similarity_matches.append({
                "reference_record_id": meta["id"],
                "rank": rank_idx,
                "similarity_score": round(float(sim), 4),
                "distance_to_prediction_km": dist_km,
                "title": meta.get("title"),
                "country_name": meta.get("country_name"),
                "country_code": meta.get("country_code"),
                "region_name": meta.get("region_name"),
                "latitude": meta.get("latitude"),
                "longitude": meta.get("longitude"),
                "image_url": meta.get("image_url"),
                "local_path": meta.get("local_path"),
                "dataset_name": meta.get("dataset_name"),
                "license_name": meta.get("license_name"),
                "attribution": meta.get("attribution"),
            })

        # Evidence-based reasoning strictly from observed model outputs & CV metrics
        top_clue = visual_clues[0] if visual_clues else None
        reasoning = [
            f"Backbone {self.backend_name} extracted a {self.embedding_dim}-D normalized visual embedding.",
            f"Top FAISS cosine similarity match is '{raw_matches[0][0].get('title')}' ({raw_matches[0][0].get('country_name')}) with similarity {top_sim:.3f}.",
            f"Hierarchical aggregation across {len(raw_matches)} nearest reference records places primary support in {predicted_region}, {top_country} (granularity: {granularity}).",
        ]
        if top_clue:
            reasoning.append(
                f"Strongest visual-semantic cue: '{top_clue['description']}' (score {top_clue['cosine_similarity']:.3f})."
            )

        limitations = [
            "Predicted coordinates represent a regional statistical estimate, not verified GPS ground truth.",
            "Visual similarity between two photographs does not prove they were captured at the exact same location.",
            f"Estimated uncertainty radius is ±{uncertainty_radius_km:.1f} km based on reference neighbor dispersion and model confidence.",
        ]
        if visual_stats.get("quality_score", 1.0) < 0.4:
            limitations.append("Input image has low sharpness/exposure quality score, which may degrade feature matching.")

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "predicted_country": top_country,
            "predicted_country_code": top_country_code,
            "predicted_region": predicted_region,
            "estimated_latitude": round(est_lat, 5) if est_lat is not None else None,
            "estimated_longitude": round(est_lon, 5) if est_lon is not None else None,
            "uncertainty_radius_km": uncertainty_radius_km,
            "confidence_score": confidence_score,
            "prediction_granularity": granularity,
            "alternative_predictions": alternatives,
            "visual_features": {
                **visual_stats,
                "semantic_clues": visual_clues,
                "backbone": self.backend_name,
            },
            "reasoning": reasoning,
            "limitations": limitations,
            "similarity_matches": similarity_matches,
            "inference_duration_ms": elapsed_ms,
            "embedding": embedding,
        }
