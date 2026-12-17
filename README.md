# Rede neural do zero

Uma rede neural escrita só com Python e NumPy, sem PyTorch nem TensorFlow, para entender
o que acontece dentro dela. O projeto vai em passos, e cada passo é um arquivo que roda sozinho.

## Como rodar

```bash
pip install numpy
python passo1_xor.py
python passo2_espiral.py
```

## Passos

| Passo | Arquivo | O que mostra | Status |
|---|---|---|---|
| 1 | `passo1_xor.py` | Um neurônio sozinho não aprende XOR, e uma camada escondida resolve | ✅ |
| 2 | `rede.py` + `passo2_espiral.py` | A rede vira peças de encaixar (camadas) e separa 3 espirais enroladas | ✅ |
| 3 | — | Reconhecer dígitos escritos à mão (MNIST) com a mesma rede | ⏳ |
| 4 | — | Refazer o passo 3 em PyTorch e comparar | ⏳ |

## Passo 1: resultado

```
A) Neurônio sozinho:            responde 0.500 para tudo (não aprende)
B) Rede com camada escondida:   acerta os 4 casos, perda 0.8067 -> 0.0004
```

## Passo 2: resultado

300 pontos em 3 braços de espiral. A rede estuda com 240 e é avaliada com 60 que nunca viu.

| Modelo | Acurácia no teste |
|---|---|
| Linear (sem camada escondida) | 68,3% |
| Rede 2 → 64 → 64 → 3 com ReLU | **98,3%** |

O script desenha no terminal o mapa de decisão de cada modelo: o linear só consegue cortar
o plano com retas, e a rede curva as fronteiras para acompanhar cada braço da espiral.

## A ideia em 3 linhas

1. **Forward**: a entrada passa pelas camadas (soma ponderada + função de ativação) e vira um palpite.
2. **Backpropagation**: o erro do palpite volta pelas camadas, calculando quanto cada peso contribuiu.
3. **Gradiente descendente**: cada peso é ajustado um pouquinho na direção que reduz o erro. Repete milhares de vezes.

---

Licença MIT: pode estudar, copiar e reutilizar, mantendo o aviso de autoria. Veja `LICENSE`.
