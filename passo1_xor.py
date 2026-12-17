"""
Passo 1 — Rede neural do zero, só com NumPy.

Problema: XOR. A saída é 1 quando as duas entradas são diferentes.
    (0,0) -> 0   (0,1) -> 1   (1,0) -> 1   (1,1) -> 0

Por que XOR? Porque um neurônio sozinho NÃO consegue aprender isso
(não dá pra separar os 1s dos 0s com uma única linha reta).
Com uma camada escondida, consegue. É a demonstração clássica de
por que redes têm "camadas".
"""
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")  # acentos certos no terminal do Windows

rng = np.random.default_rng(42)  # semente fixa: o resultado sai igual toda vez

# Dados: 4 exemplos, 2 entradas cada
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)


def sigmoid(z):
    """Espreme qualquer número para entre 0 e 1 (vira uma 'probabilidade')."""
    return 1 / (1 + np.exp(-z))


def perda(p, y):
    """Entropia cruzada: o quanto a rede errou. Quanto menor, melhor."""
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


# ---------------------------------------------------------------
# A) Um neurônio sozinho:  p = sigmoid(X·W + b)
# ---------------------------------------------------------------
def neuronio_sozinho(epocas=5000, taxa=1.0):
    W = rng.normal(0, 1, (2, 1))  # pesos: começam aleatórios
    b = np.zeros((1, 1))          # viés
    for _ in range(epocas):
        p = sigmoid(X @ W + b)    # 1. palpite (forward)
        erro = (p - y) / len(X)   # 2. quanto errou em cada exemplo
        W -= taxa * X.T @ erro    # 3. ajusta os pesos na direção que reduz o erro
        b -= taxa * erro.sum(axis=0, keepdims=True)
    return p


# ---------------------------------------------------------------
# B) Rede com uma camada escondida de `ocultos` neurônios
#    entrada(2) -> escondida(ocultos, tanh) -> saída(1, sigmoid)
# ---------------------------------------------------------------
def rede_com_camada(ocultos=4, epocas=5000, taxa=1.0):
    W1 = rng.normal(0, 1, (2, ocultos)); b1 = np.zeros((1, ocultos))
    W2 = rng.normal(0, 1, (ocultos, 1)); b2 = np.zeros((1, 1))

    for epoca in range(epocas + 1):
        # 1. FORWARD: o dado atravessa a rede
        h = np.tanh(X @ W1 + b1)       # camada escondida
        p = sigmoid(h @ W2 + b2)       # saída

        if epoca % 1000 == 0:
            print(f"  época {epoca:5d}  perda = {perda(p, y):.4f}")

        # 2. BACKPROPAGATION: o erro volta, camada por camada
        d2 = (p - y) / len(X)                  # erro na saída
        dW2 = h.T @ d2
        db2 = d2.sum(axis=0, keepdims=True)
        dh = (d2 @ W2.T) * (1 - h ** 2)        # erro "culpando" a camada escondida
        dW1 = X.T @ dh
        db1 = dh.sum(axis=0, keepdims=True)

        # 3. GRADIENTE DESCENDENTE: um passinho na direção certa
        W2 -= taxa * dW2; b2 -= taxa * db2
        W1 -= taxa * dW1; b1 -= taxa * db1
    return p


def mostrar(titulo, p):
    print(f"\n{titulo}")
    for entrada, alvo, palpite in zip(X, y, p):
        ok = "OK" if abs(palpite[0] - alvo[0]) < 0.5 else "ERROU"  # 0.500 = "não sei" = erro
        print(f"  {entrada.astype(int)} -> esperado {int(alvo[0])}, "
              f"rede disse {palpite[0]:.3f}  {ok}")


if __name__ == "__main__":
    mostrar("A) Neurônio sozinho (vai falhar):", neuronio_sozinho())
    print("\nB) Treinando rede com camada escondida...")
    mostrar("B) Rede com camada escondida (vai acertar):", rede_com_camada())
