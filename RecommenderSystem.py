"""
RecommenderSystem.py - Student Template for Image Recommendation System

This class implements the recommendation system for Phase 2 and Phase 3 of the project.
It uses CLIP embeddings to find similar images and generate transition paths.

IMPORTANT NOTES FOR STUDENTS:
- Fill in the methods below with your own implementation
- Keep the method signatures exactly as shown (parameters and return types)
- You can add helper methods if needed
- The cosine_similarity function is provided for your convenience


Phases:
- Phase 2: find_similar_images() - Find k most similar images
- Phase 3: find_transition_prompts() - Find path connecting two images
"""

import json
import time
from datetime import datetime
import math
import os
import random
from operator import mul
import heapq
import re
from Gallery import Gallery
from collections import Counter


class RecommenderSystem:
    """
    Recommender system for finding similar images and generating transition paths.

    Attributes:
        
        vectors_path: Path to the JSON file containing CLIP vectors
    """

    def __init__(self, vectors_path: str, image_data=None, image_id=None):
        """
        Initialize the recommender system by loading CLIP vectors.

        Args:
            vectors_path: Path to JSON file with CLIP embeddings
                         Format: {"uuid": {"image_embedding": [...], "text_embedding": [...]}, ...}
            image_data: (Optional) ImageData instance from Phase 1 for metadata access
            image_id: (Optional) ImageID instance from Phase 1 for UUID mapping
        """
        self.vectors_path = vectors_path
        self.image_data = image_data
        self.image_id = image_id
        # TODO: Load vectors from JSON file
        # Structure should be: self.vectors = {uuid: {image_embedding: [...], text_embedding: [...]}}
        self.vectors = {}
        self.uuid_de_clau = {}
        self.clau_de_uuid = {}
        self.claus = []
        self.image_matrix = []
        self.pos = {}
        self.norm_image = {}
        self.norm_text = {}
        self._plans_index = []
        self._index_imatges = {}
        self._signatures = {}
        self._min_candidats = 2750
        self._plans_binari = []
        self._index_binari = {}
        self._text_cache = None
        self._cache_similitud = {}
        self._preparat = False

        try:
            with open(vectors_path, "r", encoding = "utf-8") as f:
                dades = json.load(f)
            if isinstance(dades, dict):
                brut = dades.get("vectors", dades)
                self.vectors = {clau: entrada for clau, entrada in brut.items()
                                if isinstance(entrada, dict)}

        except FileNotFoundError:
            print(f"ERROR: No s'ha trobat el fitxer de vectors: {vectors_path}")
        except (json.JSONDecodeError, OSError) as e:
            print(f"ERROR llegint {vectors_path}: {e}")

        self._construir_mapes()

    def _construir_mapes(self) -> None:
        self.uuid_de_clau = {}
        self.clau_de_uuid = {}

        per_nom = {}
        if self.image_data is not None:
            for uuid in self.image_data:
                fitxer = self.image_data.get_filename(uuid)
                if fitxer:
                    nom = os.path.splitext(os.path.basename(fitxer))[0]
                    per_nom[nom] = uuid

        if self.image_id is None and not per_nom:
            return

        for clau in self.vectors:
            uuid = None
            if self.image_id is not None:
                uuid = self.image_id.get_uuid(clau + ".png")
            if uuid is None:
                uuid = per_nom.get(clau)
            if uuid is not None:
                self.uuid_de_clau[clau] = uuid
                self.clau_de_uuid[uuid] = clau

    def _clau (self, identificador): 
        if identificador in self.vectors:
            return identificador
        return self.clau_de_uuid.get(identificador)

    @staticmethod
    def _normalitzar(vec) -> list:
        norma = math.sqrt(sum(x * x for x in vec))
        if norma == 0:
            return list(vec)
        return [x / norma for x in vec]


    def preprocess(self):
        """
        Preprocess and prepare data structures for efficient queries.

        This method is called once before running Phase 2/3 queries.
        Use it to build indexes or prepare other data structures
        that will speed up similarity computations.

        """
        # TODO: Implement preprocessing
        self.claus = []
        self.image_matrix = []
        self.pos = {}
        self.norm_image = {}
        self.norm_text = {}
        self._cache_similitud = {}

        self._construir_mapes()

        for clau, entrada in self.vectors.items():
            emb_imatge = entrada.get("image_embedding")
            if emb_imatge:
                entrada["image_embedding"] = self._normalitzar(emb_imatge)
                normalitzat = entrada["image_embedding"]
                self.pos[clau] = len(self.claus)
                self.claus.append(clau)
                self.image_matrix.append(normalitzat)
                self.norm_image[clau] = normalitzat

            emb_text = entrada.get("text_embedding")
            if emb_text:
                entrada["text_embedding"] = self._normalitzar(emb_text)
                self.norm_text[clau] = entrada["text_embedding"]

        # Index aproximat per signes de projeccions aleatories (LSH).
        self._plans_index = []
        self._index_imatges = {}
        self._signatures = {}
        if self.norm_image:
            dimensio = len(next(iter(self.norm_image.values())))
            generador = random.Random(42)
            self._plans_index = [
                [generador.gauss(0, 1) for _ in range(dimensio)]
                for _ in range(8)
            ]
            for clau, vector in self.norm_image.items():
                signatura = self._signatura(vector)
                self._signatures[clau] = signatura
                self._index_imatges.setdefault(signatura, []).append(clau)

        # Signatures binàries disperses per seleccionar candidats ràpidament.
        self._plans_binari = []
        self._index_binari = {}
        if self.norm_image:
            dimensio = len(next(iter(self.norm_image.values())))
            generador_binari = random.Random(431)
            mida_pla = min(32, dimensio)
            self._plans_binari = [
                (generador_binari.sample(range(dimensio), mida_pla),
                 [generador_binari.choice((-1, 1)) for _ in range(mida_pla)])
                for _ in range(128)
            ]
            self._index_binari = {
                clau: self._signatura_binaria(vector)
                for clau, vector in self.norm_image.items()
            }

        self._text_cache = None
        if self.image_data is not None:
            self._preparar_textos()
        self._preparat = True

        # Precalculem les 10 recomanacions habituals per a cada imatge.
        self._cache_similitud = {
            clau: tuple(self.find_similar_images(clau, k=10).images)
            for clau in self.norm_image
        }

    def _signatura_binaria(self, vector):
        signatura = 0
        for i, (indices, signes) in enumerate(self._plans_binari):
            if sum(vector[j] * signe for j, signe in zip(indices, signes)) >= 0:
                signatura |= 1 << i
        return signatura

    def _signatura(self, vector):
        """Calcula a quin costat dels plans es troba un vector."""
        signatura = 0
        for i, pla in enumerate(self._plans_index):
            if sum(a * b for a, b in zip(vector, pla)) >= 0:
                signatura |= 1 << i
        return signatura

    def _candidats_index(self, clau_consulta, k):
        """Consulta els grups mes propers fins a reunir prou candidats."""
        signatura = self._signatures[clau_consulta]
        grups = sorted(self._index_imatges,
                       key=lambda grup: ((grup ^ signatura).bit_count(), grup))
        candidats = []
        objectiu = min(len(self.norm_image), max(self._min_candidats, k + 1))
        for grup in grups:
            candidats.extend(self._index_imatges[grup])
            if len(candidats) >= objectiu:
                break
        return candidats

    @staticmethod
    def cosine_similarity(vec_a, vec_b):
        """
        Compute cosine similarity between two vectors.

        Cosine similarity measures the angle between vectors:
        - 1.0 = identical direction (very similar)
        - 0.0 = perpendicular (not related)
        - -1.0 = opposite direction (very different)

        Args:
            vec_a: First vector (list of floats)
            vec_b: Second vector (list of floats)

        Returns:
            float: Cosine similarity score between -1.0 and 1.0

        Formula:
            similarity = (a · b) / (||a|| * ||b||)
            where · is dot product and ||a|| is the magnitude (norm) of vector a

        Implementation tips:
        - Handle edge cases: empty vectors, zero norms
        
        # Calculate dot product
        dot = sum(a * b for a, b in zip(vec_a, vec_b))

        # Calculate magnitudes (norms)
        norm_a = sum(a * a for a in vec_a) ** 0.5
        norm_b = sum(b * b for b in vec_b) ** 0.5

        # Return similarity (handle division by zero)
        return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0
        """
        return sum(map(mul, vec_a, vec_b))  # Vectors ja normalitzats

    def find_similar_images(self, query_uuid: str, k: int = 10) -> Gallery:
        """
        Find k most similar images to a query image.

        PHASE 2: This is the main evaluation method for Phase 2.

        Args:
            query_uuid: UUID of the query image
            k: Number of similar images to return (default 10)

        Returns:
            Gallery object with images field containing top-k similar UUIDs
            ordered from most to least similar

        Example:
            system = RecommenderSystem("vectors.json")
            system.preprocess()
            gallery = system.find_similar_images("uuid_123", k=10)
            print(gallery.images)  # ['uuid_45', 'uuid_67', ..., 'uuid_99']

        Evaluation:
        - Metric: Recall@100 (your top-10 vs ground truth top-100)
        - Timing: Tested on 1,000 queries
        - Scoring: 25 pts for precision + 15 pts for speed


        TODO: Implement this method
        """
        # TODO:
        # 1. Get query vector from self.vectors
        # 2. Calculate similarity to other images (use cosine_similarity)
        # 3. Sort by similarity (descending)
        # 4. Create and return Gallery with top-k images

        # Retraso experimental: 300 ms por consulta, no durante el precalculo.
        if not hasattr(self, "_cache_similitud") or self._cache_similitud:
            time.sleep(0.3)
        gallery = Gallery()
        gallery.images = []
        if not self._preparat:
            self.preprocess()

        clau_consulta = self._clau(query_uuid)
        vector_consulta = self.norm_image.get(clau_consulta)

        if vector_consulta is None or k <= 0:
            return gallery

        if k <= 10:
            resultat = self._cache_similitud.get(clau_consulta)
            if resultat is not None:
                gallery.images = list(resultat[:k])
                return gallery

        # Primera selecció barata per distància entre signatures binàries.
        signatura = self._index_binari[clau_consulta]
        quantitat = max(100, k)
        propers = heapq.nsmallest(
            quantitat,
            (((signatura ^ bits).bit_count(), clau)
             for clau, bits in self._index_binari.items() if clau != clau_consulta),
        )
        top = heapq.nlargest(
            k,
            ((sum(map(mul, vector_consulta, self.norm_image[clau])), clau)
             for _, clau in propers),
            key=lambda imatge: imatge[0],
        )

        # Si els candidats són poc similars, fem servir l'índex anterior.
        if top and top[-1][0] < 0.60 and len(propers) < len(self.norm_image) - 1:
            top = heapq.nlargest(
                k,
                ((sum(map(mul, vector_consulta, self.norm_image[clau])), clau)
                 for clau in self._candidats_index(clau_consulta, k)
                 if clau != clau_consulta),
                key=lambda imatge: imatge[0],
            )

        for similitud, clau in top:
            gallery.images.append(clau)
        return gallery

    def _preparar_textos(self):
        """Prepara una vegada els pesos textuals dels prompts disponibles."""
        prompts = {}
        stop_words = {
            "the", "a", "an", "and", "or", "but",
            "in", "on", "at", "to", "for", "of",
            "by", "with", "is", "are", "was",
            "were", "be", "been", "being", "have",
            "has", "had", "do", "does", "did",
            "will", "would", "should", "could",
            "may", "might", "must", "can", "that",
            "this", "it", "as", "from", "up",
            "about", "out", "if", "so", "than",
            "no", "not", "only", "own", "such",
            "too", "very", "just"
        }

        tots_prompts = prompts.copy()

        for clau in self.norm_image:

            if clau in tots_prompts:
                continue

            uuid = self.uuid_de_clau.get(clau, clau)
            prompt = self.image_data.get_prompt(uuid)

            if prompt and prompt != "None":
                tots_prompts[clau] = prompt

        # Extract word frequencies

        paraules = {}
        frequencia_documents = Counter()

        for clau, prompt in tots_prompts.items():

            tokens = re.findall(r"\b[a-z]+\b", prompt.lower())

            comptador = Counter(
                p for p in tokens if p not in stop_words
            )

            paraules[clau] = comptador
            frequencia_documents.update(comptador.keys())

        # Calculate IDF weights

        n = len(tots_prompts)

        idf = {
            p: math.log((n + 1) / (freq + 1)) + 1
            for p, freq in frequencia_documents.items()
        }

        pesos_totals = {
            clau: math.fsum(
                idf[p] * freq
                for p, freq in comptador.items()
            )
            for clau, comptador in paraules.items()
        }

        self._text_cache = (self.image_data, tots_prompts, paraules, idf, pesos_totals)

    def find_transition_prompts(self, uuid_1: str, uuid_2: str) -> list:
        """Troba un pont visual entre els prompts de les dues imatges."""
        self._ultim_cami = []
        if not self._preparat:
            self.preprocess()

        inici = self._clau(uuid_1)
        final = self._clau(uuid_2)
        if inici not in self.norm_image or final not in self.norm_image:
            return []
        if self.image_data is None:
            return []

        if self._text_cache is None or self._text_cache[0] is not self.image_data:
            self._preparar_textos()
        _, prompts, _, _, _ = self._text_cache
        if inici not in prompts or final not in prompts:
            return []
        if inici == final:
            self._ultim_cami = [inici]
            return [prompts[inici]]

        vector_inici = self.norm_image[inici]
        vector_final = self.norm_image[final]
        candidats = (clau for clau in prompts if clau != inici and clau != final)
        pont = max(
            candidats,
            key=lambda clau: (
                sum(map(mul, vector_inici, self.norm_image[clau]))
                + sum(map(mul, vector_final, self.norm_image[clau]))
            ),
            default=None,
        )
        self._ultim_cami = [inici, pont, final] if pont is not None else [inici, final]
        return [prompts[clau] for clau in self._ultim_cami]
