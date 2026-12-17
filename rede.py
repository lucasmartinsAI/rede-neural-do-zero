"""
Mini-biblioteca de rede neural, só com NumPy.

No passo 1 a rede estava "soldada" dentro do código de treino.
Aqui cada camada vira uma peça de encaixar, como um bloco de LEGO.
Toda peça sabe fazer duas coisas:

    forward(x)            -> recebe a entrada e devolve a saída
    backward(grad, taxa)  -> recebe o erro que veio de trás,
                             ajusta os próprios pesos (se tiver)
                             e devolve o erro para a peça anterior

Com isso, montar uma rede é só empilhar peças:
    Rede(Densa(2, 64), ReLU(), Densa(64, 3))
"""
import numpy as np


class Densa:
    """Camada totalmente conectada: saída = entrada · W + b."""

    def __init__(self, entradas, saidas, rng=None):
        rng = rng or np.random.default_rng()
        # Inicialização "He": pesos pequenos, na escala certa para ReLU.
        # Pesos grandes demais ou pequenos demais travam o aprendizado.
        self.W = rng.normal(0, np.sqrt(2 / entradas), (entradas, saidas))
        self.b = np.zeros((1, saidas))

    def forward(self, x):
        self.x = x  # guarda a entrada: o backward precisa dela
        return x @ self.W + self.b

    def backward(self, grad, taxa):
        grad_W = self.x.T @ grad                  # culpa de cada peso
        grad_b = grad.sum(axis=0, keepdims=True)  # culpa de cada viés
        grad_entrada = grad @ self.W.T            # erro que segue para trás
        self.W -= taxa * grad_W
        self.b -= taxa * grad_b
        return grad_entrada


class ReLU:
    """Ativação ReLU: deixa passar o positivo e zera o negativo.

    É a "dobra" que deixa a rede desenhar fronteiras curvas.
    Sem ativação, empilhar camadas Densa dá na mesma que uma só.
    """

    def forward(self, x):
        self.ligado = x > 0
        return x * self.ligado

    def backward(self, grad, taxa):
        return grad * self.ligado  # o erro só passa por onde o sinal passou


class Tanh:
    """Ativação tangente hiperbólica (a do passo 1): espreme entre -1 e 1."""

    def forward(self, x):
        self.saida = np.tanh(x)
        return self.saida

    def backward(self, grad, taxa):
        return grad * (1 - self.saida ** 2)


def softmax(z):
    """Transforma as notas da última camada em probabilidades que somam 1."""
    z = z - z.max(axis=1, keepdims=True)  # truque numérico: evita estouro no exp
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class Rede:
    """Uma pilha de camadas, com saída softmax para classificar em N classes."""

    def __init__(self, *camadas):
        self.camadas = camadas

    def probabilidades(self, x):
        for camada in self.camadas:
            x = camada.forward(x)
        return softmax(x)

    def prever(self, x):
        return self.probabilidades(x).argmax(axis=1)

    def acuracia(self, x, y):
        return np.mean(self.prever(x) == y)

    def treinar(self, X, y, epocas=1000, taxa=0.5, mostrar_a_cada=None):
        n = len(X)
        for epoca in range(epocas + 1):
            # 1. FORWARD
            p = self.probabilidades(X)

            # Entropia cruzada: penaliza pouca confiança na classe certa
            perda = -np.mean(np.log(p[np.arange(n), y] + 1e-12))
            if mostrar_a_cada and epoca % mostrar_a_cada == 0:
                print(f"  época {epoca:5d}  perda = {perda:.4f}  "
                      f"acurácia = {self.acuracia(X, y):.1%}")

            # 2. BACKPROPAGATION: softmax + entropia cruzada juntas dão
            #    um gradiente simples: (probabilidade - resposta certa)
            grad = p.copy()
            grad[np.arange(n), y] -= 1
            grad /= n
            # 3. O erro volta peça por peça, da última para a primeira
            for camada in reversed(self.camadas):
                grad = camada.backward(grad, taxa)
