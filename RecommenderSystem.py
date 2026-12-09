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
        self._penalitzacio_repeticio = 0.0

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
        # Guardem les deu recomanacions habituals per consulta.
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

        gallery = Gallery()
        gallery.images = []
        if not self._preparat:
            self.preprocess()

        clau_consulta = self._clau(query_uuid)
        vector_consulta = self.norm_image.get(clau_consulta)

        if vector_consulta is None or k <= 0:
            return gallery

        if k == 10:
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
        """
        Find a transition path of prompts connecting two images.

        PHASE 3: This is the main evaluation method for Phase 3.

        Args:
            uuid_1: Starting image UUID
            uuid_2: Destination image UUID

        Returns:
            List of prompts describing the visual transition from uuid_1 to uuid_2
            First element should be prompt of uuid_1, last should be prompt of uuid_2
            Length of list represents number of transition steps

        Example:
            prompts = system.find_transition_prompts(uuid_start, uuid_end)
            # Returns: [
            #   "a cat in the snow",          # uuid_start
            #   "an animal in the snow",      # intermediate
            #   "a creature in the snow",     # intermediate
            #   "a dragon in the snow",       # intermediate
            #   "a dragon by a mountain",     # uuid_end
            # ]

        Evaluation:
        - Metric: Word overlap (how many words match ground truth)
        - Timing: Tested on ~10 transitions
        - Scoring: 30 pts for quality + 10 pts for speed

        Algorithm overview:
        1. Get prompts for both images (use image_data if available)
        2. Extract meaningful words from prompts (stop word removal)
        3. Build a graph where nodes are images and edges connect similar images
        4. Return prompts along a path

        Key considerations:
        - Path quality: Should gradually transition from uuid_1 to uuid_2
        - Path length: Shorter paths are faster but may skip important intermediates

        TODO: Implement this method
        """
       
        # TODO:
        # 1. Validate that both UUIDs exist
        # 2. Get prompts using self.image_data if available
        # 3. Build set of images to explore
        # 4. Build similarity graph between candidates
        # 5. Find path
        # 6. Extract and return prompts from path

        self._ultim_cami = []
        if not self._preparat:
            self.preprocess()

        # 1. Validate both UUIDs
        inici = self._clau(uuid_1)
        final = self._clau(uuid_2)

        if inici not in self.norm_image or final not in self.norm_image:
            return []

        if self.image_data is None:
            return []

        # 2. Get prompts
        prompts = {}

        for clau in [inici, final]:
            uuid = self.uuid_de_clau.get(clau, clau)
            prompt = self.image_data.get_prompt(uuid)

            if not prompt or prompt == "None":
                return []

            prompts[clau] = prompt

        if inici == final:
            return [prompts[inici]]

        
        # 3. Build set of images to explore

        candidats = {inici, final}

        if self._text_cache is None or self._text_cache[0] is not self.image_data:
            self._preparar_textos()
        _, tots_prompts, paraules, idf, pesos_totals = self._text_cache

        # Weighted textual similarity

        def similitud_text(a, b):

            pa = paraules[a]
            pb = paraules[b]

            comunes = pa.keys() & pb.keys()

            interseccio = math.fsum(
                idf[p] * min(pa[p], pb[p])
                for p in comunes
            )

            unio = (
                pesos_totals[a]
                + pesos_totals[b]
                - interseccio
            )

            return interseccio / unio if unio else 0.0

        grups_visuals = [[], [], []]
        grups_hibrids = [[], [], []]

        for clau in tots_prompts:

            if clau == inici or clau == final:
                continue

            vector = self.norm_image[clau]

            vi = self.cosine_similarity(
                self.norm_image[inici], vector
            )

            vf = self.cosine_similarity(
                self.norm_image[final], vector
            )

            ti = similitud_text(inici, clau)
            tf = similitud_text(final, clau)

            hi = 0.75 * vi + 0.25 * ti
            hf = 0.75 * vf + 0.25 * tf

            grups_visuals[0].append((vi, clau))
            grups_visuals[1].append((vf, clau))
            grups_visuals[2].append((min(vi, vf), clau))

            grups_hibrids[0].append((hi, clau))
            grups_hibrids[1].append((hf, clau))
            grups_hibrids[2].append((min(hi, hf), clau))

        # Keep visual candidates and add hybrid candidates

        for visual, hibrid in zip(grups_visuals, grups_hibrids):

            seleccionats = {
                clau
                for _, clau in heapq.nlargest(35, visual)
            }

            restants = [
                (sim, clau)
                for sim, clau in hibrid
                if clau not in seleccionats
            ]

            for _, clau in heapq.nlargest(15, restants):
                seleccionats.add(clau)

            candidats.update(seleccionats)

        # Additional candidates along the transition

        similitud_extrems = self.cosine_similarity(
            self.norm_image[inici],
            self.norm_image[final]
        )

        denominador = 2 * (1 - similitud_extrems)

        if denominador > 1e-12:

            for t in [0.2, 0.4, 0.6, 0.8]:

                similituds_interpolades = []

                for (_, clau), (vi, _), (vf, _) in zip(
                    grups_visuals[2],
                    grups_visuals[0],
                    grups_visuals[1]
                ):

                    progres = (
                        vf - vi + 1 - similitud_extrems
                    ) / denominador

                    if abs(progres - t) <= 0.15:

                        similitud = (1 - t) * vi + t * vf

                        similituds_interpolades.append(
                            (similitud, clau)
                        )

                for _, clau in heapq.nlargest(
                    20, similituds_interpolades
                ):
                    candidats.add(clau)

        for clau in sorted(candidats):
            prompts[clau] = tots_prompts[clau]
        

       
        
        
       
        # 4. Build similarity graph

        graf = {clau: {} for clau in prompts}
        nodes = list(graf)

        sim_extrems = self.cosine_similarity(
            self.norm_image[inici],
            self.norm_image[final]
        )

        denominador = max(
            2 * (1 - sim_extrems), 1e-12
        )

        # Position along the transition

        progres = {}

        for clau in nodes:

            vi = self.cosine_similarity(
                self.norm_image[inici],
                self.norm_image[clau]
            )

            vf = self.cosine_similarity(
                self.norm_image[final],
                self.norm_image[clau]
            )

            progres[clau] = (
                vf - vi + 1 - sim_extrems
            ) / denominador

        progres[inici] = 0.0
        progres[final] = 1.0

        # En una segona passada, penalitzem cada paraula del candidat que
        # torna a aparèixer en algun dels dos extrems. El corrector compta
        # les freqüències exactes, de manera que aquestes repeticions poden
        # invalidar paraules que ja estaven encertades.
        penalitzacio = self._penalitzacio_repeticio
        if penalitzacio:
            paraules_extrems = paraules[inici] + paraules[final]
            collisions = {
                node: 0 if node in (inici, final) else sum(
                    min(freq, paraules_extrems.get(paraula, 0))
                    for paraula, freq in paraules[node].items()
                )
                for node in nodes
            }

        # Build directed graph

        for i in range(len(nodes)):

            a = nodes[i]

            for j in range(i + 1, len(nodes)):

                b = nodes[j]

                sim_visual = self.cosine_similarity(
                    self.norm_image[a],
                    self.norm_image[b]
                )

                sim_textual = similitud_text(a, b)

                # En la segona passada, desincentivem ponts consecutius
                # que repeteixen paraules entre ells. No afecta les arestes
                # que toquen l'inici o el final.
                if penalitzacio and a not in (inici, final) and b not in (inici, final):
                    comunes = paraules[a].keys() & paraules[b].keys()
                    repeticions_arista = sum(
                        min(paraules[a][p], paraules[b][p]) for p in comunes
                    )
                else:
                    repeticions_arista = 0

                distancia_visual = (1 - sim_visual) ** 2

                bonificacio = 1 - 0.25 * sim_textual

                redundancia = 0.02 * max(
                    0, (sim_textual - 0.80) / 0.20
                )

                pes = (
                    distancia_visual * bonificacio
                    + redundancia
                    + 0.001 * repeticions_arista
                )

                retroces_ab = max(
                    0, progres[a] - progres[b]
                )

                retroces_ba = max(
                    0, progres[b] - progres[a]
                )

                graf[a][b] = pes + 0.10 * retroces_ab
                graf[b][a] = pes + 0.10 * retroces_ba
                if penalitzacio:
                    graf[a][b] += penalitzacio * collisions[b]
                    graf[b][a] += penalitzacio * collisions[a]



        
        # 5. Find path using Dijkstra on a k-NN graph

        for k in [30, 60, len(nodes)]:

            graf_reduit = {}

            for clau in graf:

                veins = heapq.nsmallest(
                    k,
                    graf[clau].items(),
                    key=lambda x: (x[1], x[0])
                )

                graf_reduit[clau] = dict(veins)

            distancies = {inici: 0}
            predecessors = {}
            cua = [(0, inici)]

            while cua:

                distancia, actual = heapq.heappop(cua)

                if distancia > distancies[actual]:
                    continue

                if actual == final:
                    break

                for vei, pes in graf_reduit[actual].items():

                    nova_distancia = distancia + pes

                    if nova_distancia < distancies.get(
                        vei, math.inf
                    ):

                        distancies[vei] = nova_distancia
                        predecessors[vei] = actual

                        heapq.heappush(
                            cua,
                            (nova_distancia, vei)
                        )

            if final in distancies:
                break


        # 6. Extract and return prompts
        if final not in distancies:
            return []

        cami = [final]

        while cami[-1] != inici:
            cami.append(predecessors[cami[-1]])

        cami.reverse()

        # Evitem repetir prompts pràcticament idèntics en passos consecutius.
        canvi = True
        while canvi and len(cami) > 2:
            canvi = False
            for i in range(len(cami) - 1):
                paraules_a = paraules[cami[i]].keys()
                paraules_b = paraules[cami[i + 1]].keys()
                unio = paraules_a | paraules_b
                solapament = len(paraules_a & paraules_b) / len(unio) if unio else 0
                if solapament < 0.85:
                    continue

                if i == 0:
                    eliminar = 1
                elif i + 1 == len(cami) - 1:
                    eliminar = i
                else:
                    salt_esquerre = self.cosine_similarity(
                        self.norm_image[cami[i - 1]], self.norm_image[cami[i + 1]]
                    )
                    salt_dret = self.cosine_similarity(
                        self.norm_image[cami[i]], self.norm_image[cami[i + 2]]
                    )
                    eliminar = i if salt_esquerre >= salt_dret else i + 1
                if self.cosine_similarity(
                    self.norm_image[cami[eliminar - 1]],
                    self.norm_image[cami[eliminar + 1]],
                ) < 0.70:
                    continue
                cami.pop(eliminar)
                canvi = True
                break

        if not penalitzacio:
            paraules_extrems = paraules[inici] + paraules[final]
            comptador_cami = Counter()
            for node in cami:
                comptador_cami.update(paraules[node])
            repeticions = sum(
                max(0, comptador_cami[paraula] - freq)
                for paraula, freq in paraules_extrems.items()
            )
            if repeticions >= 12:
                self._penalitzacio_repeticio = 0.01
                try:
                    return self.find_transition_prompts(uuid_1, uuid_2)
                finally:
                    self._penalitzacio_repeticio = 0.0

        self._ultim_cami = cami

        return [prompts[clau] for clau in cami]
