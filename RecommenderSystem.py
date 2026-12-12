"""
RecommenderSystem.py - Student Template for Image Recommendation System

Phase 2: find_similar_images()
Phase 3: find_transition_prompts()
"""

import json
import math
import os
import random
import heapq
import re

from operator import mul
from collections import Counter
from array import array
from Gallery import Gallery


# Activar només si NumPy està autoritzat a l'entorn d'entrega.
UTILITZAR_NUMPY = False

try:
    if UTILITZAR_NUMPY:
        import numpy as np
    else:
        np = None
except ImportError:
    np = None


class RecommenderSystem:

    def __init__(
        self,
        vectors_path: str,
        image_data=None,
        image_id=None
    ):

        self.vectors_path = vectors_path
        self.image_data = image_data
        self.image_id = image_id

        self.vectors = {}

        self.uuid_de_clau = {}
        self.clau_de_uuid = {}

        self.claus = []
        self.image_matrix = []
        self.pos = {}

        self.norm_image = {}
        self.norm_text = {}

        self._matriu = None

        self._plans_index = []
        self._index_imatges = {}
        self._signatures = {}

        self._plans_binari = []
        self._index_binari = {}

        self._min_candidats = 2750

        self._text_cache = None
        self._cache_similitud = {}

        self._preparat = False
        self._index_preparat = False
        self._cache_preparada = False

        self._ultim_cami = []

        # Configuració de la fase 3
        self._candidats_visuals = 35
        self._candidats_hibrids = 15
        self._candidats_interpolats = 20

        self._k_transicio = 30

        self._pes_textual = 0.25
        self._pes_retroces = 0.10
        self._pes_redundancia = 0.02

        self._llindar_redundancia = 0.85
        self._llindar_salt = 0.70

        self._llindar_repeticions = 12
        self._penalitzacio_repeticio = 0.01

        # Permet comparar el càlcul vectoritzat amb l'original.
        self._vectoritzar_transicions = True

        try:

            with open(
                vectors_path,
                "r",
                encoding="utf-8"
            ) as f:

                dades = json.load(f)

            if isinstance(dades, dict):

                brut = dades.get("vectors", dades)

                self.vectors = {
                    clau: entrada
                    for clau, entrada in brut.items()
                    if isinstance(entrada, dict)
                }

        except FileNotFoundError:

            print(
                f"ERROR: No s'ha trobat el fitxer "
                f"de vectors: {vectors_path}"
            )

        except (json.JSONDecodeError, OSError) as e:

            print(f"ERROR llegint {vectors_path}: {e}")

        self._construir_mapes()


    # ==========================================================
    # UUID MAPPING
    # ==========================================================

    def _construir_mapes(self) -> None:

        self.uuid_de_clau = {}
        self.clau_de_uuid = {}

        per_nom = {}

        if self.image_data is not None:

            for uuid in self.image_data:

                fitxer = self.image_data.get_filename(uuid)

                if fitxer:

                    nom = os.path.splitext(
                        os.path.basename(fitxer)
                    )[0]

                    per_nom[nom] = uuid

        if self.image_id is None and not per_nom:
            return

        for clau in self.vectors:

            uuid = None

            if self.image_id is not None:

                uuid = self.image_id.get_uuid(
                    clau + ".png"
                )

            if uuid is None:
                uuid = per_nom.get(clau)

            if uuid is not None:

                self.uuid_de_clau[clau] = uuid
                self.clau_de_uuid[uuid] = clau


    def _clau(self, identificador):

        if identificador in self.vectors:
            return identificador

        return self.clau_de_uuid.get(identificador)


    # ==========================================================
    # VECTOR OPERATIONS
    # ==========================================================

    @staticmethod
    def _normalitzar(vec) -> list:

        norma = math.sqrt(
            sum(x * x for x in vec)
        )

        if norma == 0:
            return list(vec)

        return [x / norma for x in vec]


    @staticmethod
    def cosine_similarity(vec_a, vec_b):

        return sum(map(mul, vec_a, vec_b))


    # ==========================================================
    # BASIC PREPROCESSING
    # ==========================================================

    def _preparar_base(self):

        if self._preparat:
            return

        self.claus = []
        self.image_matrix = []
        self.pos = {}

        self.norm_image = {}
        self.norm_text = {}

        self._text_cache = None
        self._cache_similitud = {}

        self._index_preparat = False
        self._cache_preparada = False

        self._construir_mapes()

        for clau, entrada in self.vectors.items():

            emb_imatge = entrada.get("image_embedding")

            if emb_imatge:

                normalitzat = self._normalitzar(
                    emb_imatge
                )

                entrada["image_embedding"] = normalitzat

                self.pos[clau] = len(self.claus)

                self.claus.append(clau)
                self.image_matrix.append(normalitzat)

                self.norm_image[clau] = normalitzat

            emb_text = entrada.get("text_embedding")

            if emb_text:

                normalitzat_text = self._normalitzar(
                    emb_text
                )

                entrada["text_embedding"] = (
                    normalitzat_text
                )

                self.norm_text[clau] = normalitzat_text

        # Si els vectors de text coincideixen, el producte escalar
        # és constant. Amb vectors diferents es calcula per parella.
        self._sim_text_constant = None
        primer = next(iter(self.norm_text.values()), None)
        if primer is not None and all(v == primer for v in self.norm_text.values()):
            self._sim_text_constant = max(0.0, self.cosine_similarity(primer, primer))

        # Matriu de vectors normalitzats.
        if np is not None and self.image_matrix:

            self._matriu = np.asarray(
                self.image_matrix,
                dtype=np.float64
            )

        else:

            self._matriu = None

        self._preparat = True


    # ==========================================================
    # PHASE 2 PREPROCESSING
    # ==========================================================

    def preprocess(self):

        self._preparar_base()

        if self._cache_preparada:
            return

        if self.image_data is not None:

            if (
                self._text_cache is None
                or self._text_cache[0]
                is not self.image_data
            ):

                self._preparar_textos()

        if self._matriu is not None:

            self._precalcular_numpy()

        else:

            self._preparar_index_python()

            # Alternativa original sense NumPy.
            for clau in self.claus:

                resultat = self.find_similar_images(
                    clau,
                    k=10
                )

                self._cache_similitud[clau] = tuple(
                    resultat.images
                )

        self._preparar_cache_transicions()
        self._cache_preparada = True


    def _precalcular_numpy(self):

        """
        Calcula les recomanacions exactes per totes
        les imatges, treballant per blocs.
        """

        n = len(self.claus)

        if n <= 1:

            self._cache_similitud = {
                clau: ()
                for clau in self.claus
            }

            return

        k = min(10, n - 1)

        # Evitem construir una matriu completa de NxN.
        mida_bloc = 128

        for inici in range(0, n, mida_bloc):

            final = min(inici + mida_bloc, n)

            similituds = (
                self._matriu[inici:final]
                @ self._matriu.T
            )

            # Excloure la mateixa imatge.
            files = np.arange(final - inici)
            columnes = np.arange(inici, final)

            similituds[files, columnes] = -np.inf

            candidats = np.argpartition(
                similituds,
                n - k,
                axis=1
            )[:, -k:]

            for i, indexs in enumerate(candidats):

                fila = similituds[i]

                # Ordenació exacta del top-k.
                # Inclou un criteri determinista pels empats.
                llindar = fila[indexs].min()

                empatats = np.flatnonzero(
                    fila >= llindar
                )

                ordre = np.lexsort(
                    (
                        empatats,
                        -fila[empatats]
                    )
                )

                top = empatats[ordre[:k]]

                clau = self.claus[inici + i]

                self._cache_similitud[clau] = tuple(
                    self.claus[int(j)]
                    for j in top
                )


    # ==========================================================
    # PYTHON FALLBACK: LSH
    # ==========================================================

    def _preparar_index_python(self):

        if self._index_preparat:
            return

        self._plans_index = []
        self._index_imatges = {}
        self._signatures = {}

        self._plans_binari = []
        self._index_binari = {}

        if not self.norm_image:

            self._index_preparat = True
            return

        dimensio = len(
            next(iter(self.norm_image.values()))
        )

        generador = random.Random(42)

        self._plans_index = [
            [
                generador.gauss(0, 1)
                for _ in range(dimensio)
            ]
            for _ in range(8)
        ]

        for clau, vector in self.norm_image.items():

            signatura = self._signatura(vector)

            self._signatures[clau] = signatura

            self._index_imatges.setdefault(
                signatura,
                []
            ).append(clau)

        generador_binari = random.Random(431)

        mida_pla = min(32, dimensio)

        self._plans_binari = [
            (
                generador_binari.sample(
                    range(dimensio),
                    mida_pla
                ),
                [
                    generador_binari.choice((-1, 1))
                    for _ in range(mida_pla)
                ]
            )
            for _ in range(128)
        ]

        self._index_binari = {
            clau: self._signatura_binaria(vector)
            for clau, vector in self.norm_image.items()
        }

        self._index_preparat = True


    def _signatura(self, vector):

        signatura = 0

        for i, pla in enumerate(self._plans_index):

            if sum(map(mul, vector, pla)) >= 0:

                signatura |= 1 << i

        return signatura


    def _signatura_binaria(self, vector):

        signatura = 0

        for i, (indices, signes) in enumerate(
            self._plans_binari
        ):

            producte = sum(
                vector[j] * signe
                for j, signe in zip(indices, signes)
            )

            if producte >= 0:

                signatura |= 1 << i

        return signatura


    def _candidats_index(self, clau_consulta, k):

        signatura = self._signatures[clau_consulta]

        grups = sorted(
            self._index_imatges,
            key=lambda grup: (
                (grup ^ signatura).bit_count(),
                grup
            )
        )

        candidats = []

        objectiu = min(
            len(self.norm_image),
            max(self._min_candidats, k + 1)
        )

        for grup in grups:

            candidats.extend(
                self._index_imatges[grup]
            )

            if len(candidats) >= objectiu:
                break

        return candidats


    # ==========================================================
    # PHASE 2: SIMILAR IMAGE SEARCH
    # ==========================================================

    def find_similar_images(
        self,
        query_uuid: str,
        k: int = 10
    ) -> Gallery:

        gallery = Gallery()
        gallery.images = []

        self._preparar_base()

        clau_consulta = self._clau(query_uuid)

        vector_consulta = self.norm_image.get(
            clau_consulta
        )

        if vector_consulta is None or k <= 0:
            return gallery

        k = min(k, len(self.claus) - 1)

        if k <= 0:
            return gallery

        # Consultar la cache.
        if k <= 10:

            resultat = self._cache_similitud.get(
                clau_consulta
            )

            if resultat is not None:

                gallery.images = list(resultat[:k])

                return gallery

        # Cerca exacta amb NumPy.
        if self._matriu is not None:

            index = self.pos[clau_consulta]

            similituds = (
                self._matriu
                @ self._matriu[index]
            )

            similituds[index] = -np.inf

            n = len(similituds)

            candidats = np.argpartition(
                similituds,
                n - k
            )[-k:]

            llindar = similituds[candidats].min()

            candidats = np.flatnonzero(
                similituds >= llindar
            )

            ordre = np.lexsort(
                (
                    candidats,
                    -similituds[candidats]
                )
            )

            top = candidats[ordre[:k]]

            gallery.images = [
                self.claus[int(i)]
                for i in top
            ]

        # Alternativa LSH original.
        else:

            self._preparar_index_python()

            signatura = self._index_binari[
                clau_consulta
            ]

            quantitat = max(100, k)

            propers = heapq.nsmallest(
                quantitat,
                (
                    (
                        (signatura ^ bits).bit_count(),
                        clau
                    )
                    for clau, bits
                    in self._index_binari.items()
                    if clau != clau_consulta
                )
            )

            top = heapq.nlargest(
                k,
                (
                    (
                        self.cosine_similarity(
                            vector_consulta,
                            self.norm_image[clau]
                        ),
                        clau
                    )
                    for _, clau in propers
                ),
                key=lambda x: x[0]
            )

            if (
                top
                and top[-1][0] < 0.60
                and len(propers)
                < len(self.norm_image) - 1
            ):

                top = heapq.nlargest(
                    k,
                    (
                        (
                            self.cosine_similarity(
                                vector_consulta,
                                self.norm_image[clau]
                            ),
                            clau
                        )
                        for clau
                        in self._candidats_index(
                            clau_consulta,
                            k
                        )
                        if clau != clau_consulta
                    ),
                    key=lambda x: x[0]
                )

            elif (
                top
                and top[-1][0] < 0.70
                and len(propers) < len(self.norm_image) - 1
            ):

                # Sólo las consultas ambiguas amplían los vecinos LSH.
                # El caso de similitud < 0,60 conserva la búsqueda
                # más amplia anterior.
                propers_ampliats = heapq.nsmallest(
                    max(250, k),
                    (
                        ((signatura ^ bits).bit_count(), clau)
                        for clau, bits in self._index_binari.items()
                        if clau != clau_consulta
                    )
                )

                top = heapq.nlargest(
                    k,
                    (
                        (
                            self.cosine_similarity(
                                vector_consulta,
                                self.norm_image[clau]
                            ),
                            clau
                        )
                        for _, clau in propers_ampliats
                    ),
                    key=lambda x: x[0]
                )

            gallery.images = [
                clau
                for _, clau in top
            ]

        if k == 10:

            self._cache_similitud[
                clau_consulta
            ] = tuple(gallery.images)

        return gallery


    # ==========================================================
    # TEXT PREPROCESSING
    # ==========================================================

    def _preparar_textos(self):
        self._visuals_transicio = None
        self._pos_transicio = {}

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

        tots_prompts = {}
        paraules = {}

        frequencia_documents = Counter()
        minims = {}
        repeticions_per_prompt = Counter()

        if self.image_data is not None:

            for clau in self.norm_image:

                uuid = self.uuid_de_clau.get(
                    clau,
                    clau
                )

                prompt = self.image_data.get_prompt(
                    uuid
                )

                if not prompt or prompt == "None":
                    continue

                tots_prompts[clau] = prompt

                tokens = re.findall(
                    r"\b[a-z]+\b",
                    prompt.lower()
                )

                comptador = Counter(
                    p for p in tokens
                    if p not in stop_words
                )

                paraules[clau] = comptador
                for paraula, freq in comptador.items():
                    minims[paraula] = min(minims.get(paraula, freq), freq)
                    if freq > 1:
                        repeticions_per_prompt[paraula, freq] += 1

                frequencia_documents.update(
                    comptador.keys()
                )

        # Conservem repeticions internes si almenys un terç dels prompts
        # que contenen la paraula en tenen exactament aquesta quantitat.
        self._repeticions_habituals = {
            (mot, quantitat)
            for (mot, quantitat), casos in repeticions_per_prompt.items()
            if quantitat > minims[mot] and 3 * casos >= frequencia_documents[mot]
        }

        n = len(tots_prompts)

        idf = {
            p: math.log(
                (n + 1) / (freq + 1)
            ) + 1
            for p, freq
            in frequencia_documents.items()
        }

        pesos_totals = {
            clau: math.fsum(
                idf[p] * freq
                for p, freq in comptador.items()
            )
            for clau, comptador
            in paraules.items()
        }

        # Índex invertit per calcular interseccions només on hi ha
        # paraules compartides amb un dels extrems.
        self._docs_per_mot = {}
        for clau, mots in paraules.items():
            for mot, quantitat in mots.items():
                self._docs_per_mot.setdefault(mot, []).append((clau, quantitat))

        self._text_cache = (
            self.image_data,
            tots_prompts,
            paraules,
            idf,
            pesos_totals,
            minims
        )


    # ==========================================================
    # DIJKSTRA
    # ==========================================================

    def _dijkstra(
        self,
        graf,
        inici,
        final,
        collisions=None,
        penalitzacio=0.0,
        preparar_veins=None
    ):

        n = len(graf)

        if not graf:
            return []

        valors_k = sorted({
            min(self._k_transicio, n - 1),
            min(self._k_transicio * 2, n - 1),
            n - 1
        })

        for k in valors_k:

            distancies = {inici: 0.0}
            predecessors = {}

            cua = [(0.0, inici)]

            while cua:

                distancia, actual = heapq.heappop(
                    cua
                )

                if distancia > distancies[actual]:
                    continue

                if actual == final:
                    break

                # Només cal explorar veïns quan Dijkstra arriba al node.
                if preparar_veins is not None:
                    preparar_veins(actual)
                veins = graf[actual].items()
                if penalitzacio and collisions is not None:
                    veins = ((vei, pes + penalitzacio * collisions[vei])
                             for vei, pes in veins)
                for vei, pes in heapq.nsmallest(k, veins, key=lambda x: (x[1], x[0])):
                    nova_distancia = distancia + pes

                    if nova_distancia < distancies.get(
                        vei,
                        math.inf
                    ):

                        distancies[vei] = nova_distancia

                        predecessors[vei] = actual

                        heapq.heappush(
                            cua,
                            (nova_distancia, vei)
                        )

            if final not in distancies:
                continue

            cami = [final]

            while cami[-1] != inici:

                cami.append(
                    predecessors[cami[-1]]
                )

            cami.reverse()

            return cami

        return []


    # ==========================================================
    # REMOVE REDUNDANT CONSECUTIVE PROMPTS
    # ==========================================================

    def _netejar_cami(self, cami, paraules):

        canvi = True

        while canvi and len(cami) > 2:

            canvi = False

            for i in range(len(cami) - 1):

                a = paraules[cami[i]].keys()
                b = paraules[cami[i + 1]].keys()

                unio = a | b

                solapament = (
                    len(a & b) / len(unio)
                    if unio else 0
                )

                if (
                    solapament
                    < self._llindar_redundancia
                ):
                    continue

                if i == 0:

                    eliminar = 1

                elif i + 1 == len(cami) - 1:

                    eliminar = i

                else:

                    salt_esquerre = self.cosine_similarity(
                        self.norm_image[cami[i - 1]],
                        self.norm_image[cami[i + 1]]
                    )

                    salt_dret = self.cosine_similarity(
                        self.norm_image[cami[i]],
                        self.norm_image[cami[i + 2]]
                    )

                    eliminar = (
                        i
                        if salt_esquerre >= salt_dret
                        else i + 1
                    )

                similitud = self.cosine_similarity(
                    self.norm_image[cami[eliminar - 1]],
                    self.norm_image[cami[eliminar + 1]]
                )

                if similitud < self._llindar_salt:
                    continue

                cami.pop(eliminar)

                canvi = True
                break

        return cami


    def _rutes_beam(self, graf, inici, final, progres):
        """Genera caminos diversos sin volver a calcular similitudes."""
        veinat = {}
        for node, arestes in graf.items():
            curts = heapq.nsmallest(14, arestes.items(), key=lambda p: (p[1], p[0]))
            if final != node and final not in dict(curts):
                curts.append((final, arestes[final]))
            veinat[node] = curts

        frontera = [(0.0, (inici,))]
        complets = []
        for _ in range(8):
            nous = []
            for cost, ruta in frontera:
                actual = ruta[-1]
                for seguent, pes in veinat[actual]:
                    if seguent in ruta:
                        continue
                    if seguent != final and progres[seguent] < progres[actual] - 0.08:
                        continue
                    nou_cost = cost + pes + 0.004
                    nova_ruta = ruta + (seguent,)
                    if seguent == final:
                        complets.append((nou_cost, nova_ruta))
                    else:
                        nous.append((nou_cost, nova_ruta))
            if not nous:
                break
            nous.sort(key=lambda x: (x[0], x[1]))
            frontera = []
            per_ultim = Counter()
            for item in nous:
                node = item[1][-1]
                if per_ultim[node] >= 2:
                    continue
                per_ultim[node] += 1
                frontera.append(item)
                if len(frontera) >= 80:
                    break
        complets.sort(key=lambda x: (x[0], x[1]))
        resultat = []
        vistes = set()
        for _, ruta in complets:
            if ruta not in vistes:
                vistes.add(ruta)
                resultat.append(ruta)
            if len(resultat) >= 80:
                break
        return resultat


    @staticmethod
    def _limitar_repeticiones(resultat, excedentes):
        """Retira repeticiones sobrantes solo de los prompts intermedios."""
        if not excedentes:
            return resultat

        for i in range(len(resultat) - 2, 0, -1):
            def conservar_o_quitar(coincidencia):
                palabra = coincidencia.group(0).lower()
                if excedentes.get(palabra, 0) > 0:
                    excedentes[palabra] -= 1
                    return ""
                return coincidencia.group(0)

            editado = re.sub(
                r"\b[a-z]+\b",
                conservar_o_quitar,
                resultat[i],
                flags=re.IGNORECASE
            )
            resultat[i] = editado if editado.strip() else "and"
        return resultat


    # ==========================================================
    # PHASE 3: TRANSITION PATHS
    # ==========================================================

    def _preparar_cache_transicions(self):
        """Productes visuals exactes triangulars durant el preprocessament."""
        if self._text_cache is None:
            return
        claus = list(self._text_cache[1])
        producte = getattr(math, "sumprod", self.cosine_similarity)
        vectors = [self.norm_image[k] for k in claus]
        try:
            files = [array("d", (producte(v, w) for w in vectors[:i]))
                     for i, v in enumerate(vectors)]
        except MemoryError:
            self._visuals_transicio = None
            self._pos_transicio = {}
            return
        self._visuals_transicio = files
        self._pos_transicio = {k: i for i, k in enumerate(claus)}

    def _producte_visual_transicio(self, a, b):
        files = getattr(self, "_visuals_transicio", None)
        pos = getattr(self, "_pos_transicio", {})
        i, j = pos.get(a), pos.get(b)
        if files is not None and i is not None and j is not None and i != j:
            return files[i][j] if i > j else files[j][i]
        producte = getattr(math, "sumprod", self.cosine_similarity)
        return producte(self.norm_image[a], self.norm_image[b])

    def find_transition_prompts(
        self,
        uuid_1: str,
        uuid_2: str
    ) -> list:

        self._ultim_cami = []

        # No executem el preprocessament de recomanacions
        # de la fase 2: només preparem els vectors.
        self._preparar_base()

        # 1. Validate both UUIDs
        inici = self._clau(uuid_1)
        final = self._clau(uuid_2)

        if (
            inici not in self.norm_image
            or final not in self.norm_image
        ):
            return []

        if self.image_data is None:
            return []

        # 2. Get prompts
        if (
            self._text_cache is None
            or self._text_cache[0]
            is not self.image_data
        ):

            self._preparar_textos()

        (
            _,
            tots_prompts,
            paraules,
            idf,
            pesos_totals,
            minims
        ) = self._text_cache

        if (
            inici not in tots_prompts
            or final not in tots_prompts
        ):
            return []

        if inici == final:

            self._ultim_cami = [inici]

            return [tots_prompts[inici]]

        prompts = {
            inici: tots_prompts[inici],
            final: tots_prompts[final]
        }

        # sumprod està disponible des de Python 3.12.
        producte = getattr(math, "sumprod", self.cosine_similarity)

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

            return combinar_text(a, b, interseccio / unio if unio else 0.0)

        def combinar_text(a, b, lexical):
            if a not in self.norm_text or b not in self.norm_text:
                return lexical
            semantic = self._sim_text_constant
            if semantic is None:
                semantic = max(0.0, producte(
                    self.norm_text[a], self.norm_text[b]
                ))
            weight = 0.25
            return (1 - weight) * lexical + weight * semantic

        # ======================================================
        # 3. BUILD CANDIDATES
        # ======================================================

        candidats = {inici, final}

        vector_inici = self.norm_image[inici]
        vector_final = self.norm_image[final]

        vectoritzat = (
            self._matriu is not None
            and self._vectoritzar_transicions
        )

        # Calculem totes les similituds amb els extrems
        # en dues operacions matricials.
        if vectoritzat:

            sims_inici = (
                self._matriu
                @ self._matriu[self.pos[inici]]
            )

            sims_final = (
                self._matriu
                @ self._matriu[self.pos[final]]
            )

        else:

            sims_inici = None
            sims_final = None

        similitud_extrems = producte(
            vector_inici,
            vector_final
        )

        denominador = 2 * (
            1 - similitud_extrems
        )

        grups_visuals = [[], [], []]
        grups_hibrids = [[], [], []]

        punts_intermedis = [
            0.2, 0.4, 0.6, 0.8
        ]

        grups_interpolats = {
            t: []
            for t in punts_intermedis
        }

        progres = {
            inici: 0.0,
            final: 1.0
        }

        def similituds_text_extrem(extrem):
            comuns = {}
            for mot, freq in paraules[extrem].items():
                pes = idf[mot]
                for clau, quantitat in self._docs_per_mot[mot]:
                    comuns.setdefault(clau, []).append(pes * min(freq, quantitat))
            similituds = {}
            for clau, valors in comuns.items():
                inter = math.fsum(valors)
                unio = pesos_totals[extrem] + pesos_totals[clau] - inter
                similituds[clau] = inter / unio if unio else 0.0
            return similituds

        text_inici = similituds_text_extrem(inici)
        text_final = similituds_text_extrem(final)
        similituds_extrems = {}
        millor_pont = None
        millor_suma = -math.inf
        for clau in tots_prompts:

            if clau == inici or clau == final:
                continue

            if vectoritzat:

                posicio = self.pos[clau]

                vi = float(sims_inici[posicio])
                vf = float(sims_final[posicio])

            else:

                vector = self.norm_image[clau]

                vi = self._producte_visual_transicio(inici, clau)
                vf = self._producte_visual_transicio(final, clau)

            similituds_extrems[clau] = (vi, vf)
            if vi + vf > millor_suma:
                millor_suma = vi + vf
                millor_pont = clau
                pitjor_similitud = min(vi, vf)

            ti = combinar_text(inici, clau, text_inici.get(clau, 0.0))
            tf = combinar_text(final, clau, text_final.get(clau, 0.0))

            hi = (
                (1 - self._pes_textual) * vi
                + self._pes_textual * ti
            )

            hf = (
                (1 - self._pes_textual) * vf
                + self._pes_textual * tf
            )

            grups_visuals[0].append(
                (vi, clau)
            )

            grups_visuals[1].append(
                (vf, clau)
            )

            grups_visuals[2].append(
                (min(vi, vf), clau)
            )

            grups_hibrids[0].append(
                (hi, clau)
            )

            grups_hibrids[1].append(
                (hf, clau)
            )

            grups_hibrids[2].append(
                (min(hi, hf), clau)
            )

            p = (
                vf - vi + 1 - similitud_extrems
            ) / max(denominador, 1e-12)

            progres[clau] = p

            # Interpolació sense tornar a recórrer
            # el conjunt d'imatges.
            if denominador > 1e-12:

                for t in punts_intermedis:

                    if abs(p - t) <= 0.15:

                        similitud = (
                            (1 - t) * vi
                            + t * vf
                        )

                        grups_interpolats[t].append(
                            (similitud, clau)
                        )

        # Selecció visual i híbrida.
        for visual, hibrid in zip(
            grups_visuals,
            grups_hibrids
        ):

            seleccionats = {
                clau
                for _, clau in heapq.nlargest(
                    self._candidats_visuals,
                    visual
                )
            }

            restants = [
                (sim, clau)
                for sim, clau in hibrid
                if clau not in seleccionats
            ]

            seleccionats.update(
                clau
                for _, clau in heapq.nlargest(
                    self._candidats_hibrids,
                    restants
                )
            )

            candidats.update(seleccionats)

        # Selecció dels candidats interpolats.
        for grup in grups_interpolats.values():

            candidats.update(
                clau
                for _, clau in heapq.nlargest(
                    self._candidats_interpolats,
                    grup
                )
            )

        for clau in sorted(candidats):

            prompts[clau] = tots_prompts[clau]

        # ======================================================
        # 4. BUILD SIMILARITY GRAPH
        # ======================================================

        graf = {
            clau: {}
            for clau in prompts
        }

        nodes = list(graf)

        # Calcular totes les similituds visuals
        # dels candidats en una única operació.
        if vectoritzat:

            indexs = [
                self.pos[clau]
                for clau in nodes
            ]

            matriu_candidats = self._matriu[indexs]

            matriu_similituds = (
                matriu_candidats
                @ matriu_candidats.T
            )

        else:

            matriu_similituds = None

        index_node = {node: i for i, node in enumerate(nodes)}

        def preparar_veins(a):
            if len(graf[a]) == len(nodes) - 1:
                return
            i = index_node[a]
            for j, b in enumerate(nodes):
                if a == b or b in graf[a]:
                    continue
                if a in (inici, final) or b in (inici, final):
                    extrem, altre = (a, b) if a in (inici, final) else (b, a)
                    if altre in (inici, final):
                        sim_visual = similitud_extrems
                    else:
                        sim_visual = similituds_extrems[altre][int(extrem == final)]
                elif vectoritzat:

                    sim_visual = float(
                        matriu_similituds[i, j]
                    )

                else:

                    sim_visual = self._producte_visual_transicio(a, b)

                sim_textual = similitud_text(a, b)

                distancia_visual = (
                    1 - sim_visual
                ) ** 2

                bonificacio = (
                    1
                    - self._pes_textual * sim_textual
                )

                redundancia = (
                    self._pes_redundancia
                    * max(
                        0,
                        (sim_textual - 0.80) / 0.20
                    )
                )

                pes = (
                    distancia_visual * bonificacio
                    + redundancia
                )

                retroces_ab = max(
                    0,
                    progres[a] - progres[b]
                )

                retroces_ba = max(
                    0,
                    progres[b] - progres[a]
                )

                graf[a][b] = (
                    pes
                    + self._pes_retroces * retroces_ab
                )

                graf[b][a] = (
                    pes
                    + self._pes_retroces * retroces_ba
                )

        # ======================================================
        # 5. FIND PATH
        # ======================================================

        cami = self._dijkstra(
            graf,
            inici,
            final,
            preparar_veins=preparar_veins
        )

        if not cami:
            return []

        cami = self._netejar_cami(
            cami,
            paraules
        )

        # ======================================================
        # 6. SECOND PASS WITHOUT REBUILDING THE GRAPH
        # ======================================================

        paraules_extrems = (
            paraules[inici]
            + paraules[final]
        )

        comptador_cami = Counter()

        for node in cami:

            comptador_cami.update(
                paraules[node]
            )

        repeticions = sum(
            max(
                0,
                comptador_cami[paraula] - freq
            )
            for paraula, freq
            in paraules_extrems.items()
        )

        if repeticions >= self._llindar_repeticions:

            collisions = {
                node: (
                    0
                    if node in (inici, final)
                    else sum(
                        min(
                            freq,
                            paraules_extrems.get(
                                paraula,
                                0
                            )
                        )
                        for paraula, freq
                        in paraules[node].items()
                    )
                )
                for node in nodes
            }

            # Reutilitzem les similituds, candidats i graf.
            segon_cami = self._dijkstra(
                graf,
                inici,
                final,
                preparar_veins=preparar_veins,
                collisions=collisions,
                penalitzacio=self._penalitzacio_repeticio
            )

            if segon_cami:

                cami = self._netejar_cami(
                    segon_cami,
                    paraules
                )
                comptador_cami.clear()
                for node in cami:
                    comptador_cami.update(paraules[node])

        # ======================================================
        # 7. RETURN PROMPTS
        # ======================================================

        # Simplifiquem camins llargs només si hi ha una imatge central
        # que s'acosta a tots dos extrems i aporta vocabulari diferent.
        if (len(cami) > 3 and millor_pont in cami[1:-1]
                and 0.30 <= progres[millor_pont] <= 0.70
                and pitjor_similitud > similitud_extrems):
            termes = paraules[millor_pont].keys()
            if all(2 * len(termes & paraules[k].keys()) <
                   len(termes | paraules[k].keys()) for k in (inici, final)):
                cami = [inici, millor_pont, final]
                comptador_cami = paraules_extrems + paraules[millor_pont]

        self._ultim_cami = cami

        resultat = [
            prompts[clau]
            for clau in cami
        ]

        # Distingim les repeticions dins d'un mateix prompt de les que
        # provenen de sumar diversos intermediaris. Només compta el màxim.
        habituals = {}
        for node in cami[1:-1]:
            for mot, quantitat in paraules[node].items():
                if quantitat > 1 and (mot, quantitat) in self._repeticions_habituals:
                    habituals[mot] = max(habituals.get(mot, 0), quantitat)
        extremos = paraules_extrems

        # Corregim paraules dels extrems afegides per desviaments de la ruta.
        # Amb almenys dos intermediaris, exigim suport en 8 dels 20 ponts
        # visuals mes propers per conservar aquestes repeticions addicionals.
        suport_ponts = None
        if len(cami) >= 4:
            ponts = heapq.nlargest(
                20, similituds_extrems,
                key=lambda k: (sum(similituds_extrems[k]), k)
            )
            if len(ponts) == 20:
                suport_ponts = Counter(
                    mot for k in ponts for mot in paraules[k]
                )

        excedentes = {}
        for palabra, cantidad in comptador_cami.items():
            limite = extremos[palabra] + habituals.get(palabra, minims[palabra])
            if (suport_ponts is not None and palabra in extremos
                    and suport_ponts[palabra] <= 7):
                limite = extremos[palabra]
            if cantidad > limite:
                excedentes[palabra] = cantidad - limite
        resultat = self._limitar_repeticiones(resultat, excedentes)

        # Les paraules absents de la ruta tambe respecten aquest minim.
        termes_nous = sorted(minims.keys() - comptador_cami.keys())
        if termes_nous:
            resultat.insert(-1, ", ".join(
                terme for terme in termes_nous for _ in range(minims[terme])
            ))
        return resultat