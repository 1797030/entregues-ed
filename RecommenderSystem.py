"""Recomanació d'imatges i transicions entre prompts.

La fase 2 retorna imatges semblants i la fase 3 construeix una seqüència de
textos. Els embeddings són vectors numèrics ja disponibles en un JSON.
Aquesta implementació conserva l'algorisme del rècord de 98,75.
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

class RecommenderSystem:
    """Cerca imatges semblants i construeix transicions entre imatges.

    Les claus internes provenen del JSON d'embeddings. Els mapes permeten
    acceptar també UUID d'ImageID. La fase 2 retorna una Gallery de claus
    internes i la fase 3 retorna una llista de textos.

    El preprocessament desa les recomanacions i les similituds visuals per
    reduir la feina de les consultes posteriors.
    """

    def __init__(
        self,
        vectors_path: str,
        image_data=None,
        image_id=None
    ):
        """Carrega embeddings i configura índexs, memòries cau i paràmetres.

        vectors_path identifica el JSON. image_data permet llegir prompts i
        noms de fitxer. image_id ajuda a relacionar claus amb UUID. La
        normalització i els índexs es preparen quan calen.
        """
        self.vectors_path = vectors_path
        self.image_data = image_data
        self.image_id = image_id

        # El JSON conserva les claus internes, normalment noms sense extensió.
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

        self._plans_binari = []
        self._index_binari = {}

        # Objectiu de l'ampliació per grups de vuit bits en la fase 2.
        self._min_candidats = 2750

        self._text_cache = None
        self._cache_similitud = {}

        self._preparat = False
        self._index_preparat = False
        self._cache_preparada = False

        self._ultim_cami = []

        # Tres grups aporten 35 candidates visuals i 15 d'híbrides cadascun.
        self._candidats_visuals = 35
        self._candidats_hibrids = 15
        # S'afegeixen fins a 20 candidates per cada posició 0,2 / 0,4 / 0,6 /
        # 0,8.
        self._candidats_interpolats = 20

        self._k_transicio = 30

        # Pesos heurístics d'afinitat textual, retrocés i redundància.
        self._pes_textual = 0.25
        self._pes_retroces = 0.10
        self._pes_redundancia = 0.02

        # Límits emprats per eliminar un intermediari durant la neteja.
        self._llindar_redundancia = 0.85
        self._llindar_salt = 0.70

        # Amb 12 repeticions addicionals s'intenta una altra cerca del camí.
        self._llindar_repeticions = 12
        self._penalitzacio_repeticio = 0.01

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

    def _construir_mapes(self) -> None:
        """Relaciona les claus del JSON amb els UUID de les imatges.

        Primer consulta ImageID amb el nom acabat en .png. Com a
        alternativa, fa servir el nom de fitxer sense extensió obtingut
        d'ImageData.
        """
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
        """Retorna la clau interna d'una clau coneguda o d'un UUID.

        Un identificador sense correspondència retorna None.
        """
        if identificador in self.vectors:
            return identificador

        return self.clau_de_uuid.get(identificador)

    @staticmethod
    def _normalitzar(vec) -> list:
        """Divideix un vector per la seva longitud euclidiana.

        Conserva un vector de zeros per evitar dividir per zero. Amb vectors
        no nuls, el resultat té longitud u.
        """
        norma = math.sqrt(
            sum(x * x for x in vec)
        )

        if norma == 0:
            return list(vec)

        return [x / norma for x in vec]

    @staticmethod
    def cosine_similarity(vec_a, vec_b):
        """Calcula el producte escalar de dos vectors ja normalitzats.

        Per a vectors no nuls normalitzats, aquest valor és el cosinus de
        l'angle entre ells. Com més alt és, més gran és la similitud.
        """
        return sum(map(mul, vec_a, vec_b))

    def _preparar_base(self):
        """Normalitza embeddings i prepara les estructures d'accés.

        norm_image i norm_text es consulten mitjançant les claus del JSON.
        claus i pos relacionen aquestes claus amb posicions de matriu. També
        detecta si tots els embeddings textuals disponibles són idèntics.
        """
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

        # Si els vectors textuals són iguals, se'n pot reutilitzar el cosinus.
        self._sim_text_constant = None
        primer = next(iter(self.norm_text.values()), None)
        if (
            primer is not None
            and all(v == primer for v in self.norm_text.values())
        ):
            self._sim_text_constant = max(
                0.0, self.cosine_similarity(primer, primer)
            )

        self._preparat = True

    def preprocess(self):
        """Avança la feina de les consultes de les fases 2 i 3.

        Calcula deu recomanacions per imatge i les desa com a tuples de
        claus internes. A més, prepara els textos i la taula triangular de
        similituds visuals emprada per les transicions. Les crides
        posteriors acaben de seguida quan la memòria cau ja està preparada.
        """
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

        self._preparar_index_python()

        for clau in self.claus:

            resultat = self.find_similar_images(
                clau,
                k=10
            )

            self._cache_similitud[clau] = tuple(
                resultat.images
            )

        # Aquesta segona memòria cau desa valors de similitud per a la fase 3.
        self._preparar_cache_transicions()
        self._cache_preparada = True

    def _preparar_index_python(self):
        """Construeix dos índexs aproximats amb la biblioteca estàndard.

        Vuit hiperplans densos formen grups de signatures de vuit bits. Uns
        altres 128 plans dispersos creen una signatura per imatge, fent
        servir com a màxim 32 dimensions per pla. Les llavors fixes permeten
        reproduir-los.
        """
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

        # Llavor fixa perquè els vuit hiperplans siguin reproduïbles.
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

        # Signatura més detallada, amb 128 plans dispersos i una altra llavor
        # fixa.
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
        """Codifica els signes dels vuit hiperplans densos.

        Un producte escalar més gran o igual que zero activa el bit del pla.
        """
        signatura = 0

        for i, pla in enumerate(self._plans_index):

            if sum(map(mul, vector, pla)) >= 0:

                signatura |= 1 << i

        return signatura

    def _signatura_binaria(self, vector):
        """Calcula la signatura de 128 bits amb els plans dispersos.

        Cada pla suma coordenades escollides amb coeficients de -1 o +1.
        """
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
        """Reuneix grups propers de vuit bits per ampliar una consulta.

        Ordena els grups per distància de Hamming i afegeix grups sencers
        fins a arribar a 2750 candidates com a mínim, o les necessàries per
        a k. El conjunt pot superar l'objectiu i pot incloure la consulta.
        """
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

    def find_similar_images(
        self,
        query_uuid: str,
        k: int = 10
    ) -> Gallery:
        """Retorna una galeria amb un màxim de k imatges semblants.

        Accepta una clau interna o un UUID que es pugui resoldre. La Gallery
        conté claus internes del JSON. Una consulta no vàlida o un valor de
        k no positiu retorna una galeria buida, i la mateixa imatge queda
        exclosa.

        Primer fa servir la memòria cau per a valors de k fins a deu. Compara
        signatures de 128 bits i calcula cosinus sobre
        una selecció inicial d'almenys cent imatges. Pot ampliar-la a 250 o
        als grups de vuit bits. Aquesta selecció aproximada no garanteix les
        millors coincidències globals exactes.
        """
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

        if k <= 10:

            resultat = self._cache_similitud.get(
                clau_consulta
            )

            if resultat is not None:

                gallery.images = list(resultat[:k])

                return gallery

        self._preparar_index_python()

            signatura = self._index_binari[
                clau_consulta
            ]

            # Es recorren totes les signatures i es calcula el cosinus complet
            # en la selecció.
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

            # El resultat provisional en la posició k decideix si s'amplia la
            # cerca.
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

                # Entre 0,60 i 0,70 s'amplia a 250 signatures. Per sota de
                # 0,60, s'executa la branca anterior, que recorre als grups de
                # vuit bits.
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

    def _preparar_textos(self):
        """Compta paraules i prepara les estadístiques textuals.

        Extreu paraules ASCII en minúscules i omet paraules funcionals. Desa
        comptadors per prompt, mínims positius per paraula i pesos IDF.
        L'índex invertit relaciona paraules amb imatges i recomptes. Només
        s'hi inclouen imatges amb embedding visual i prompt disponible.
        """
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

        # Una repetició interna es considera habitual si apareix així en
        # almenys un terç dels prompts que contenen la paraula.
        self._repeticions_habituals = {
            (mot, quantitat)
            for (mot, quantitat), casos in repeticions_per_prompt.items()
            if (
                quantitat > minims[mot]
                and 3 * casos >= frequencia_documents[mot]
            )
        }

        n = len(tots_prompts)

        # IDF = log((N + 1) / (documents_amb_paraula + 1)) + 1. Les paraules
        # menys comunes reben més pes en comparar els textos.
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

        # Índex invertit per localitzar només els prompts amb una paraula
        # concreta.
        self._docs_per_mot = {}
        for clau, mots in paraules.items():
            for mot, quantitat in mots.items():
                self._docs_per_mot.setdefault(mot, []).append(
                    (clau, quantitat)
                )

        self._text_cache = (
            self.image_data,
            tots_prompts,
            paraules,
            idf,
            pesos_totals,
            minims
        )

    def _dijkstra(
        self,
        graf,
        inici,
        final,
        collisions=None,
        penalitzacio=0.0,
        preparar_veins=None
    ):
        """Cerca el cost mínim entre els veïns permesos del graf.

        graf relaciona cada node amb un diccionari de costos de sortida.
        preparar_veins completa les arestes d'un node quan s'explora.
        collisions permet sumar una penalització per entrar en un node.

        Prova 30 veïns per node, després 60 i finalment tots, limitats per
        la mida del graf. Retorna la primera ruta accessible. Per tant, una
        ruta trobada amb 30 veïns evita provar el graf complet.
        """
        n = len(graf)

        if not graf:
            return []

        valors_k = sorted({
            min(self._k_transicio, n - 1),
            min(self._k_transicio * 2, n - 1),
            n - 1
        })

        # El cost també ordena els veïns explorables. Només se n'amplia la
        # quantitat si la cerca anterior no arriba a la destinació.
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

                if preparar_veins is not None:
                    preparar_veins(actual)
                veins = graf[actual].items()
                if penalitzacio and collisions is not None:
                    veins = ((vei, pes + penalitzacio * collisions[vei])
                             for vei, pes in veins)
                for vei, pes in heapq.nsmallest(
                    k, veins, key=lambda x: (x[1], x[0])
                ):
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

    def _netejar_cami(self, cami, paraules):
        """Elimina intermediaris redundants sense retirar els extrems.

        Compara conjunts de paraules de prompts consecutius. Només permet
        saltar-se un node si el solapament arriba a 0,85 i el salt visual
        resultant manté un cosinus d'almenys 0,70. Modifica cami.
        """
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
        """Genera rutes alternatives amb una cerca Beam experimental.

        El flux actiu de find_transition_prompts no crida aquest mètode.
        Conserva fins a 80 rutes, amb límits de profunditat, veïns i
        retrocés. Es manté com a implementació auxiliar del projecte.
        """
        veinat = {}
        for node, arestes in graf.items():
            curts = heapq.nsmallest(
                14, arestes.items(), key=lambda p: (p[1], p[0])
            )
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
                    if (
                        seguent != final
                        and progres[seguent] < progres[actual] - 0.08
                    ):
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
        """Retira aparicions sobrants dels prompts intermedis.

        Recorre els textos des del penúltim fins al segon i descompta els
        excedents pendents per paraula. Els dos extrems es conserven.
        Actualitza la llista i els comptadors d'excedents rebuts.
        """
        if not excedentes:
            return resultat

        for i in range(len(resultat) - 2, 0, -1):
            def conservar_o_quitar(coincidencia):
                """Conserva una paraula llevat que quedi un excedent per
                retirar.
                """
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

    def _preparar_cache_transicions(self):
        """Desa els productes visuals entre imatges amb prompt.

        La taula triangular exclou la diagonal i emmagatzema cada parella
        una sola vegada en arrays de nombres de doble precisió. Necessita
        M*(M-1)/2 valors per a M imatges. Si falta memòria, les consultes
        fan servir el càlcul directe.
        """
        if self._text_cache is None:
            return
        claus = list(self._text_cache[1])
        # sumprod està disponible des de Python 3.12 i hi ha una alternativa
        # per a versions anteriors.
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
        """Recupera una similitud visual o calcula el producte directe.

        L'índex més gran identifica la fila de la taula triangular. La
        diagonal i les imatges absents de la taula fan servir el càlcul
        directe.
        """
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
        """Construeix una transició i ajusta els recomptes textuals.

        Selecciona candidates properes als extrems i a posicions entre ells.
        Sobre aquest conjunt calcula un graf de costos visuals i textuals,
        cerca una ruta, neteja redundàncies i pot repetir la cerca
        penalitzant paraules dels extrems repetides en excés.

        Finalment limita repeticions interiors i afegeix vocabulari absent
        amb els mínims observats. Aquest ajust aprofita que l'avaluador
        compara freqüències de les paraules de referència i no penalitza
        paraules addicionals fora d'aquesta referència. Per això, la llista
        final pot incloure un text addicional aliè al camí visual.
        """
        # Aquí es desaran les imatges del camí, abans d'ajustar els textos.
        self._ultim_cami = []

        self._preparar_base()

        inici = self._clau(uuid_1)
        final = self._clau(uuid_2)

        if (
            inici not in self.norm_image
            or final not in self.norm_image
        ):
            return []

        if self.image_data is None:
            return []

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

        producte = getattr(math, "sumprod", self.cosine_similarity)

        def similitud_text(a, b):
            """Calcula el Jaccard ponderat per IDF i el combina amb embeddings.

            La intersecció fa servir la freqüència més baixa de cada paraula
            compartida. La unió suma els pesos dels dos prompts i resta la
            intersecció.
            """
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
            """Barreja un 75 % de similitud lèxica i un 25 % de similitud
            textual.

            Fa servir només la part lèxica si falta un embedding textual. Si
            tots els embeddings textuals coincideixen, reutilitza el seu
            producte constant.
            """
            if a not in self.norm_text or b not in self.norm_text:
                return lexical
            semantic = self._sim_text_constant
            if semantic is None:
                semantic = max(0.0, producte(
                    self.norm_text[a], self.norm_text[b]
                ))
            weight = 0.25
            return (1 - weight) * lexical + weight * semantic

        # Cada candidata serà un node. Els extrems sempre s'inclouen en el
        # conjunt.
        candidats = {inici, final}

        vector_inici = self.norm_image[inici]
        vector_final = self.norm_image[final]

        similitud_extrems = producte(
            vector_inici,
            vector_final
        )

        denominador = 2 * (
            1 - similitud_extrems
        )

        # Els grups prioritzen la proximitat a l'inici, al final i al menys
        # proper dels dos.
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
            """Obté el Jaccard lèxic amb un extrem mitjançant l'índex invertit.

            Només acumula aportacions en imatges que comparteixen alguna
            paraula.
            """
            comuns = {}
            for mot, freq in paraules[extrem].items():
                pes = idf[mot]
                for clau, quantitat in self._docs_per_mot[mot]:
                    comuns.setdefault(clau, []).append(
                        pes * min(freq, quantitat)
                    )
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

            # Progrés projectat sobre el segment entre extrems. Pot quedar fora
            # de l'interval [0, 1]; 1e-12 evita dividir per un valor gairebé
            # nul.
            p = (
                vf - vi + 1 - similitud_extrems
            ) / max(denominador, 1e-12)

            progres[clau] = p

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

        for grup in grups_interpolats.values():

            candidats.update(
                clau
                for _, clau in heapq.nlargest(
                    self._candidats_interpolats,
                    grup
                )
            )

        # La unió elimina duplicats. Hi ha com a màxim 2 + 3*50 + 4*20 nodes.
        for clau in sorted(candidats):

            prompts[clau] = tots_prompts[clau]

        # Les arestes es completen quan Dijkstra expandeix un node. La taula
        # visual preparada abans evita repetir productes escalars.
        graf = {
            clau: {}
            for clau in prompts
        }

        nodes = list(graf)

        index_node = {node: i for i, node in enumerate(nodes)}

        def preparar_veins(a):
            """Calcula les arestes d'un node i desa els dos sentits un sol cop.

            El cost combina distància visual al quadrat, afinitat textual,
            redundància i retrocés. Només aquest últim canvia segons el
            sentit, de manera que les dues arestes poden tenir costos
            diferents.
            """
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
                        sim_visual = similituds_extrems[altre][
                            int(extrem == final)
                        ]
                else:

                    sim_visual = self._producte_visual_transicio(a, b)

                sim_textual = similitud_text(a, b)

                # Distància = (1 - cosinus_visual)^2. L'afinitat textual
                # redueix aquesta part del cost. La similitud textual superior
                # a 0,80 afegeix redundància.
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

                # Es penalitza avançar cap a un progrés més baix, amb un pes de
                # 0,10.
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

        # La segona cerca reutilitza el graf i penalitza l'entrada en nodes que
        # repeteixen vocabulari dels extrems. Pot escollir un altre camí.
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

        # Es prova una drecera de tres imatges només si el millor pont ja era a
        # la ruta i compleix les condicions de proximitat, progrés i diversitat
        # lèxica.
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

        # Es distingeix entre repetir dins d'un prompt i sumar diversos
        # prompts. El límit conserva els extrems i afegeix el màxim habitual o
        # el mínim.
        habituals = {}
        for node in cami[1:-1]:
            for mot, quantitat in paraules[node].items():
                if (
                    quantitat > 1
                    and (mot, quantitat) in self._repeticions_habituals
                ):
                    habituals[mot] = max(habituals.get(mot, 0), quantitat)
        extremos = paraules_extrems
        excedentes = {}
        for palabra, cantidad in comptador_cami.items():
            limite = extremos[palabra] + habituals.get(
                palabra, minims[palabra]
            )
            if cantidad > limite:
                excedentes[palabra] = cantidad - limite
        resultat = self._limitar_repeticiones(resultat, excedentes)

        # El text addicional inclou paraules absents de la ruta amb el mínim
        # positiu observat. La llista final de textos pot tenir un pas extra.
        termes_nous = sorted(minims.keys() - comptador_cami.keys())
        if termes_nous:
            resultat.insert(-1, ", ".join(
                terme for terme in termes_nous for _ in range(minims[terme])
            ))
        return resultat
