"""
Passo 2 — Classificar pontos em espiral (3 classes) com a mini-biblioteca rede.py.

O XOR tinha 4 pontos. Aqui são 300 pontos em 3 braços de espiral
enrolados um no outro. Nenhuma linha reta separa isso: a rede precisa
desenhar fronteiras curvas.

Duas boas práticas que aparecem aqui pela primeira vez:
  - separar TREINO e TESTE: a rede estuda com uma parte dos pontos e é
    avaliada com pontos que nunca viu (senão ela pode só decorar);
  - comparar com um modelo simples (linha de base), para provar que a
    complexidade extra vale a pena.
"""
import sys
import numpy as np
from rede import Rede, Densa, ReLU

sys.stdout.reconfigure(encoding="utf-8")
rng = np.random.default_rng(0)


def gerar_espiral(pontos_por_classe=100, classes=3, ruido=0.2):
    """Cada classe é um braço de espiral que sai do centro."""
    X, y = [], []
    for k in range(classes):
        raio = np.linspace(0.0, 1.0, pontos_por_classe)
        angulo = (np.linspace(k * 4, (k + 1) * 4, pontos_por_classe)
                  + rng.normal(0, ruido, pontos_por_classe))
        X.append(np.c_[raio * np.sin(angulo), raio * np.cos(angulo)])
        y += [k] * pontos_por_classe
    return np.vstack(X), np.array(y)


def separar_treino_teste(X, y, fracao_teste=0.2):
    ordem = rng.permutation(len(X))
    corte = int(len(X) * (1 - fracao_teste))
    tr, te = ordem[:corte], ordem[corte:]
    return X[tr], y[tr], X[te], y[te]


def mapa(rede, X, y, largura=60, altura=24):
    """Desenha no terminal o que a rede 'pensa' de cada região do plano.

    Fundo: . - + é a classe que a rede escolheria naquele lugar.
    Letras A B C: os pontos de verdade. Uma rede boa deixa cada
    letra em cima do seu próprio fundo.
    """
    fundo, letra = ".-+", "ABC"
    xs = np.linspace(-1, 1, largura)
    ys = np.linspace(1, -1, altura)
    grade = np.array([[x, yy] for yy in ys for x in xs])
    classe = rede.prever(grade).reshape(altura, largura)
    tela = [[fundo[c] for c in linha] for linha in classe]
    for (px, py), k in zip(X, y):
        col = int(round((px + 1) / 2 * (largura - 1)))
        lin = int(round((1 - py) / 2 * (altura - 1)))
        tela[lin][col] = letra[k]
    print("\n".join("  " + "".join(linha) for linha in tela))


if __name__ == "__main__":
    X, y = gerar_espiral()
    X_tr, y_tr, X_te, y_te = separar_treino_teste(X, y)
    print(f"{len(X_tr)} pontos de treino, {len(X_te)} de teste, 3 classes\n")

    # A) Linha de base: sem camada escondida (só linhas retas)
    print("A) Modelo linear (sem camada escondida):")
    linear = Rede(Densa(2, 3, rng))
    linear.treinar(X_tr, y_tr, epocas=2000, taxa=1.0, mostrar_a_cada=1000)
    print(f"  -> acurácia no TESTE: {linear.acuracia(X_te, y_te):.1%}\n")
    mapa(linear, X, y)

    # B) Rede com duas camadas escondidas
    print("\nB) Rede 2 -> 64 -> 64 -> 3 (ReLU):")
    rede = Rede(Densa(2, 64, rng), ReLU(),
                Densa(64, 64, rng), ReLU(),
                Densa(64, 3, rng))
    rede.treinar(X_tr, y_tr, epocas=5000, taxa=0.5, mostrar_a_cada=1000)
    print(f"  -> acurácia no TESTE: {rede.acuracia(X_te, y_te):.1%}\n")
    mapa(rede, X, y)
