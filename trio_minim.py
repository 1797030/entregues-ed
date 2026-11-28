def minTrioDegree(n: int, edges: list[list[int]]) -> int:
    matriu = [[0] * n for j in range(n)]
    for aresta in  edges:
        matriu = insert_edge(matriu, n, aresta[0], aresta[1])

    graus = [sum(fila) for fila in matriu]
    minim = -1

    for i in range(n):
        for j in range(i+1, n):
            if matriu[i][j] == 1:
                for k in range(j+1, n):
                    if matriu[i][k] == 1 and matriu[j][k] == 1:
                        grau = graus[i] + graus[j] + graus[k] - 6

                        if minim == -1 or grau < minim:
                            minim = grau
    return minim

def insert_edge(matriu, n, u, v):
    if (0<=u<=n) and (0<=v<=n):
        matriu[u-1][v-1] = 1
        matriu[v-1][u-1] = 1
    return matriu