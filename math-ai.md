# Matemática para Inteligência Artificial

Este material reúne a matemática necessária para entender os algoritmos de
inteligência artificial em uso hoje: aprendizado de máquina, redes neurais
profundas (*deep learning*), *large language models* (LLMs) e, em especial,
os **Transformers**.

Cada tópico traz:

- **Descrição**: o que é e por que importa para IA
- **Definições**: os conceitos, com rigor
- **Fórmulas**: as relações que você vai usar
- **Exemplos resolvidos**: pelo menos 5, passo a passo
- **Exercícios de fixação**: 10, com gabarito ao final do tópico

Convenções:

- Vetores são colunas e escritos em negrito minúsculo ($\mathbf{x}$);
  matrizes em negrito maiúsculo ($\mathbf{W}$); escalares em itálico ($a$)
- $\ln$ é o logaritmo natural (base $e$); $\log_2$ é o logaritmo na base 2
- Índices começam em 1, salvo indicação contrária
- Números decimais usam vírgula: $0,5$

## Conteúdo

**Parte I — Fundamentos**

1. [Notação, conjuntos e funções](#1-notação-conjuntos-e-funções)
2. [Funções elementares](#2-funções-elementares)

**Parte II — Álgebra Linear**

3. [Vetores](#3-vetores)
4. [Produto interno, norma e similaridade](#4-produto-interno-norma-e-similaridade)
5. [Matrizes e operações](#5-matrizes-e-operações)
6. [Sistemas lineares, independência e posto](#6-sistemas-lineares-independência-e-posto)
7. [Determinante e inversa](#7-determinante-e-inversa)
8. [Autovalores e autovetores](#8-autovalores-e-autovetores)
9. [SVD, PCA e posto baixo](#9-svd-pca-e-posto-baixo)
10. [Tensores e broadcasting](#10-tensores-e-broadcasting)

**Parte III — Cálculo**

11. [Limites e continuidade](#11-limites-e-continuidade)
12. [Derivadas](#12-derivadas)
13. [Derivadas parciais e gradiente](#13-derivadas-parciais-e-gradiente)
14. [Regra da cadeia e Jacobiana](#14-regra-da-cadeia-e-jacobiana)
15. [Hessiana e série de Taylor](#15-hessiana-e-série-de-taylor)
16. [Integrais](#16-integrais)

**Parte IV — Probabilidade e Estatística**

17. [Probabilidade, condicional e Bayes](#17-probabilidade-condicional-e-bayes)
18. [Variáveis aleatórias, esperança e variância](#18-variáveis-aleatórias-esperança-e-variância)
19. [Distribuições importantes](#19-distribuições-importantes)
20. [Máxima verossimilhança e MAP](#20-máxima-verossimilhança-e-map)

**Parte V — Teoria da Informação**

21. [Entropia, entropia cruzada, KL e perplexidade](#21-entropia-entropia-cruzada-kl-e-perplexidade)

**Parte VI — Otimização**

22. [Convexidade e pontos críticos](#22-convexidade-e-pontos-críticos)
23. [Gradiente descendente e variantes](#23-gradiente-descendente-e-variantes)
24. [Regularização](#24-regularização)

**Parte VII — Aprendizado de Máquina e Redes Neurais**

25. [Regressão linear](#25-regressão-linear)
26. [Regressão logística e softmax](#26-regressão-logística-e-softmax)
27. [Redes neurais e funções de ativação](#27-redes-neurais-e-funções-de-ativação)
28. [Backpropagation](#28-backpropagation)
29. [Inicialização e normalização](#29-inicialização-e-normalização)
30. [Convolução](#30-convolução)
31. [Redes recorrentes](#31-redes-recorrentes)

**Parte VIII — Transformers e LLMs**

32. [Tokenização e embeddings](#32-tokenização-e-embeddings)
33. [Codificação posicional](#33-codificação-posicional)
34. [Atenção](#34-atenção)
35. [Multi-head attention e o bloco Transformer](#35-multi-head-attention-e-o-bloco-transformer)
36. [Treinamento, geração e escala de LLMs](#36-treinamento-geração-e-escala-de-llms)

---

## Parte I — Fundamentos

### 1. Notação, conjuntos e funções

#### Descrição

Toda a matemática de IA é escrita numa linguagem comum: conjuntos (onde os
números "moram"), funções (que transformam entradas em saídas) e símbolos
compactos como $\sum$ e $\prod$. Uma rede neural é, no fundo, **uma função
gigante** composta de funções menores, e o treinamento é a busca pelo
**argumento que minimiza** uma função de erro.

#### Definições

- **Conjuntos numéricos**: $\mathbb{N} = \{0, 1, 2, \ldots\}$ (naturais),
  $\mathbb{Z}$ (inteiros), $\mathbb{Q}$ (racionais), $\mathbb{R}$ (reais)
- $\mathbb{R}^n$: conjunto das listas ordenadas $(x_1, \ldots, x_n)$ de $n$
  números reais
- $\mathbb{R}^{m \times n}$: conjunto das matrizes reais com $m$ linhas e $n$
  colunas
- **Função** $f: A \to B$: regra que associa a **cada** elemento $x \in A$
  (domínio) **exatamente um** elemento $f(x) \in B$ (contradomínio). O
  conjunto $\{f(x) : x \in A\}$ é a **imagem**
- **Composição**: $(f \circ g)(x) = f(g(x))$. Uma rede de $L$ camadas é
  $f = f_L \circ f_{L-1} \circ \cdots \circ f_1$
- **Somatório**: $\sum_{i = 1}^{n} a_i = a_1 + a_2 + \cdots + a_n$
- **Produtório**: $\prod_{i = 1}^{n} a_i = a_1 \cdot a_2 \cdots a_n$
- **Máximo e argumento do máximo**: $\max_x f(x)$ é o **maior valor** de
  $f$; $\arg\max_x f(x)$ é o **ponto** $x$ onde esse valor ocorre.
  Analogamente, $\min$ e $\arg\min$
- **Função indicadora**: $\mathbb{1}[P] = 1$ se a proposição $P$ é
  verdadeira e $0$ caso contrário

#### Fórmulas

- Linearidade do somatório:

$$
\sum_{i = 1}^{n} (a x_i + b y_i) = a \sum_{i = 1}^{n} x_i + b \sum_{i = 1}^{n}
y_i
$$

- Somas notáveis:

$$
\sum_{i = 1}^{n} c = n c, \qquad \sum_{i = 1}^{n} i = \frac{n(n + 1)}{2},
\qquad \sum_{i = 1}^{n} i^2 = \frac{n(n + 1)(2n + 1)}{6}
$$

- Somatório duplo de produto separável:

$$
\sum_{i = 1}^{m} \sum_{j = 1}^{n} a_i b_j = \left( \sum_{i = 1}^{m} a_i
\right) \left( \sum_{j = 1}^{n} b_j \right)
$$

- Logaritmo de um produtório (base da *log-verossimilhança*):

$$
\ln \prod_{i = 1}^{n} a_i = \sum_{i = 1}^{n} \ln a_i, \qquad a_i > 0
$$

- O $\arg\max$ não muda por funções estritamente crescentes:

$$
\arg\max_x f(x) = \arg\max_x \ln f(x), \qquad f(x) > 0
$$

#### Exemplos resolvidos

**Exemplo 1:** Calcule $\sum_{i = 1}^{4} (2i + 1)$.

$$
(2 + 1) + (4 + 1) + (6 + 1) + (8 + 1) = 3 + 5 + 7 + 9 = 24
$$

Pela linearidade: $2 \cdot \frac{4 \cdot 5}{2} + 4 \cdot 1 = 20 + 4 = 24$.

**Exemplo 2:** Calcule $\prod_{i = 1}^{3} i^2$.

$$
1^2 \cdot 2^2 \cdot 3^2 = 1 \cdot 4 \cdot 9 = 36
$$

**Exemplo 3:** Sejam $f(x) = 2x + 1$ e $g(x) = x^2$. Calcule
$(f \circ g)(3)$ e $(g \circ f)(3)$.

- $(f \circ g)(3) = f(g(3)) = f(9) = 19$
- $(g \circ f)(3) = g(f(3)) = g(7) = 49$

A composição **não é comutativa**: a ordem das camadas importa.

**Exemplo 4:** Um classificador produz as probabilidades
$\mathbf{p} = (0,1;\ 0,7;\ 0,2)$ para as classes 1, 2 e 3. Determine
$\max_i p_i$ e $\arg\max_i p_i$.

O maior valor é $0,7$, que ocorre na posição $2$. Logo $\max_i p_i = 0,7$
e $\arg\max_i p_i = 2$: o modelo prevê a classe 2.

**Exemplo 5:** Três eventos independentes têm probabilidades $0,5$, $0,2$ e
$0,1$. Calcule $\ln$ da probabilidade conjunta usando somatório.

$$
\ln (0,5 \cdot 0,2 \cdot 0,1) = \ln 0,5 + \ln 0,2 + \ln 0,1 = -0,6931 -
1,6094 - 2,3026 = -4,6052
$$

Conferindo: $\ln 0,01 = -4,6052$. Em IA trabalhamos com somas de logaritmos
porque produtos de muitas probabilidades pequenas causam *underflow*
numérico.

#### Exercícios de fixação

1. Calcule $\sum_{i = 1}^{5} i^2$.
2. Calcule $\sum_{i = 1}^{100} 3$.
3. Calcule $\sum_{i = 1}^{10} i$ usando a fórmula fechada.
4. Calcule $\prod_{i = 1}^{4} \frac{1}{2}$.
5. Sejam $f(x) = x^2 - 1$ e $g(x) = 3x$. Calcule $f(g(2))$ e $g(f(2))$.
6. Determine $\min_x f(x)$ e $\arg\min_x f(x)$ para
   $f(x) = (x - 3)^2 + 1$, $x \in \mathbb{R}$.
7. Determine $\arg\max_i v_i$ para $\mathbf{v} = (2, -1, 5, 0)$.
8. Calcule $\sum_{i = 1}^{3} \sum_{j = 1}^{2} i j$.
9. Qual é o domínio de $f(x) = \ln(x - 2)$?
10. Calcule $\ln \prod_{i = 1}^{3} a_i$ com $a_1 = e$, $a_2 = e^2$,
    $a_3 = e^3$.

#### Gabarito

1. $1 + 4 + 9 + 16 + 25 = 55$
2. $100 \cdot 3 = 300$
3. $\frac{10 \cdot 11}{2} = 55$
4. $\left(\frac{1}{2}\right)^4 = \frac{1}{16}$
5. $f(6) = 35$; $g(3) = 9$
6. $\min = 1$ e $\arg\min = 3$
7. $3$ (o valor máximo é $5$)
8. $(1 + 2 + 3)(1 + 2) = 18$
9. $x > 2$, isto é, $(2, \infty)$
10. $1 + 2 + 3 = 6$

---

### 2. Funções elementares

#### Descrição

Algumas funções aparecem em todo lugar em IA. A **exponencial** e o
**logaritmo** estão na softmax, na entropia cruzada e na verossimilhança.
As **funções de ativação** (sigmoide, tanh, ReLU, GELU, SiLU) dão às redes
neurais a não linearidade sem a qual elas seriam apenas uma grande
multiplicação de matrizes.

#### Definições

- **Exponencial**: $e^x$, com $e \approx 2,71828$. Sempre positiva
- **Logaritmo natural**: $\ln x$ é o número $y$ tal que $e^y = x$, definido
  para $x > 0$. É a inversa da exponencial
- **Sigmoide** (logística): comprime $\mathbb{R}$ no intervalo $(0, 1)$,
  usada para probabilidades binárias e portas (*gates*)

$$
\sigma(x) = \frac{1}{1 + e^{-x}}
$$

- **Tangente hiperbólica**: comprime $\mathbb{R}$ em $(-1, 1)$

$$
\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}
$$

- **ReLU** (*Rectified Linear Unit*): $\text{ReLU}(x) = \max(0, x)$
- **Leaky ReLU**: $x$ se $x > 0$; $\alpha x$ se $x \le 0$ (com $\alpha$
  pequeno, ex.: $0,01$)
- **Softplus**: $\text{softplus}(x) = \ln(1 + e^x)$, versão suave da ReLU
- **GELU** (usada em BERT e GPT): $\text{GELU}(x) = x \, \Phi(x)$, onde
  $\Phi$ é a função de distribuição acumulada da normal padrão
- **SiLU/Swish** (usada em LLaMA, via SwiGLU): $\text{SiLU}(x) = x \,
  \sigma(x)$

#### Fórmulas

- Propriedades da exponencial e do logaritmo:

$$
e^{a + b} = e^a e^b, \quad (e^a)^b = e^{ab}, \quad \ln(ab) = \ln a + \ln b,
\quad \ln\frac{a}{b} = \ln a - \ln b, \quad \ln a^b = b \ln a
$$

- Mudança de base:

$$
\log_b x = \frac{\ln x}{\ln b}
$$

- Propriedades da sigmoide:

$$
\sigma(-x) = 1 - \sigma(x), \qquad \sigma'(x) = \sigma(x) \bigl(1 -
\sigma(x)\bigr), \qquad \sigma^{-1}(p) = \ln \frac{p}{1 - p}
$$

- Relação entre $\tanh$ e $\sigma$:

$$
\tanh(x) = 2 \sigma(2x) - 1
$$

#### Exemplos resolvidos

**Exemplo 1:** Calcule $e^{\ln 5}$, $\ln e^3$ e $\log_2 8$.

- $e^{\ln 5} = 5$ e $\ln e^3 = 3$ (funções inversas)
- $\log_2 8 = \frac{\ln 8}{\ln 2} = \frac{3 \ln 2}{\ln 2} = 3$

**Exemplo 2:** Calcule $\sigma(0)$ e $\sigma(2)$.

- $\sigma(0) = \frac{1}{1 + 1} = 0,5$
- $\sigma(2) = \frac{1}{1 + e^{-2}} = \frac{1}{1 + 0,1353} = 0,8808$

**Exemplo 3:** Mostre que $\sigma(-x) = 1 - \sigma(x)$.

$$
1 - \sigma(x) = \frac{1 + e^{-x} - 1}{1 + e^{-x}} = \frac{e^{-x}}{1 +
e^{-x}} = \frac{1}{e^{x} + 1} = \sigma(-x)
$$

(multiplicamos numerador e denominador por $e^x$).

**Exemplo 4:** Calcule $\tanh(1)$.

$$
\tanh(1) = \frac{2,7183 - 0,3679}{2,7183 + 0,3679} = \frac{2,3504}{3,0862}
= 0,7616
$$

**Exemplo 5:** Aplique a ReLU, elemento a elemento, ao vetor
$(-2;\ 0,5;\ 3;\ -0,1)$.

$$
\text{ReLU}(-2;\ 0,5;\ 3;\ -0,1) = (0;\ 0,5;\ 3;\ 0)
$$

Negativos viram zero; positivos passam intactos.

#### Exercícios de fixação

1. Simplifique $\ln(e^2 \cdot e^5)$.
2. Calcule $\log_2 1024$.
3. Calcule $\sigma(-2)$.
4. Prove que $\tanh(x) = 2\sigma(2x) - 1$.
5. Dê a imagem de $\sigma$, $\tanh$ e ReLU.
6. Calcule $\text{softplus}(0)$.
7. Resolva $\sigma(x) = 0,75$.
8. Calcule $e^{\ln 2 + \ln 3}$.
9. Calcule $\text{GELU}(1)$, sabendo que $\Phi(1) = 0,8413$.
10. Aplique a Leaky ReLU com $\alpha = 0,01$ ao vetor $(-3, 2)$.

#### Gabarito

1. $2 + 5 = 7$
2. $2^{10} = 1024 \Rightarrow 10$
3. $1 - \sigma(2) = 0,1192$
4. $2\sigma(2x) - 1 = \frac{2 - 1 - e^{-2x}}{1 + e^{-2x}} = \frac{1 -
   e^{-2x}}{1 + e^{-2x}}$; multiplicando por $e^x$ em cima e embaixo,
   obtém-se $\frac{e^x - e^{-x}}{e^x + e^{-x}} = \tanh x$
5. $(0, 1)$, $(-1, 1)$ e $[0, \infty)$
6. $\ln 2 \approx 0,6931$
7. $x = \ln \frac{0,75}{0,25} = \ln 3 \approx 1,0986$
8. $e^{\ln 6} = 6$
9. $1 \cdot 0,8413 = 0,8413$
10. $(-0,03;\ 2)$

---

## Parte II — Álgebra Linear

### 3. Vetores

#### Descrição

Em IA, **tudo vira vetor**: uma imagem, um áudio, uma palavra (o
*embedding*), o estado interno de uma rede. Um vetor é uma lista ordenada de
números que pode ser vista como um **ponto** ou uma **seta** no espaço
$\mathbb{R}^n$. Operar com vetores é operar com significado: em espaços de
*embeddings*, direções codificam conceitos.

#### Definições

- **Vetor** de dimensão $n$:

$$
\mathbf{x} = \begin{pmatrix} x_1 \\ x_2 \\ \vdots \\ x_n \end{pmatrix} \in
\mathbb{R}^n
$$

- **Soma**: $\mathbf{x} + \mathbf{y} = (x_1 + y_1, \ldots, x_n + y_n)$
- **Multiplicação por escalar**: $c\mathbf{x} = (c x_1, \ldots, c x_n)$
- **Vetor nulo**: $\mathbf{0} = (0, \ldots, 0)$
- **Combinação linear** de $\mathbf{v}_1, \ldots, \mathbf{v}_k$: qualquer
  vetor da forma $a_1 \mathbf{v}_1 + \cdots + a_k \mathbf{v}_k$, com
  $a_i \in \mathbb{R}$
- **Espaço vetorial**: conjunto fechado sob soma e multiplicação por escalar
  que satisfaz os axiomas usuais (comutatividade, associatividade, elemento
  neutro, oposto, distributividade). $\mathbb{R}^n$ é o exemplo principal
- **Combinação convexa**: combinação linear com $a_i \ge 0$ e
  $\sum a_i = 1$. A saída da atenção é uma combinação convexa de vetores

#### Fórmulas

- Propriedades (para $\mathbf{u}, \mathbf{v}, \mathbf{w} \in \mathbb{R}^n$ e
  $a, b \in \mathbb{R}$):

$$
\mathbf{u} + \mathbf{v} = \mathbf{v} + \mathbf{u}, \quad (\mathbf{u} +
\mathbf{v}) + \mathbf{w} = \mathbf{u} + (\mathbf{v} + \mathbf{w}), \quad
a(\mathbf{u} + \mathbf{v}) = a\mathbf{u} + a\mathbf{v}, \quad (a + b)
\mathbf{u} = a\mathbf{u} + b\mathbf{u}
$$

- Média de $k$ vetores:

$$
\bar{\mathbf{x}} = \frac{1}{k} \sum_{i = 1}^{k} \mathbf{x}_i
$$

- Interpolação linear entre $\mathbf{a}$ e $\mathbf{b}$, $t \in [0, 1]$:

$$
\mathbf{x}(t) = (1 - t)\mathbf{a} + t\mathbf{b}
$$

#### Exemplos resolvidos

**Exemplo 1:** Com $\mathbf{u} = (1, 2, 3)$ e $\mathbf{v} = (4, -1, 0)$,
calcule $\mathbf{u} + \mathbf{v}$ e $2\mathbf{u} - \mathbf{v}$.

- $\mathbf{u} + \mathbf{v} = (5, 1, 3)$
- $2\mathbf{u} - \mathbf{v} = (2 - 4, 4 + 1, 6 - 0) = (-2, 5, 6)$

**Exemplo 2:** Escreva $\mathbf{w} = (3, 5)$ como combinação linear de
$(1, 1)$ e $(1, 2)$.

$a(1, 1) + b(1, 2) = (3, 5) \Rightarrow a + b = 3$ e $a + 2b = 5$.
Subtraindo, $b = 2$ e $a = 1$. Logo $\mathbf{w} = 1 \cdot (1, 1) + 2 \cdot
(1, 2)$.

**Exemplo 3:** Num espaço de *embeddings* de brinquedo, com
$\text{rei} = (0,9;\ 0,8)$, $\text{homem} = (0,5;\ 0,1)$ e
$\text{mulher} = (0,5;\ 0,9)$, calcule
$\text{rei} - \text{homem} + \text{mulher}$.

$$
(0,9 - 0,5 + 0,5;\ 0,8 - 0,1 + 0,9) = (0,9;\ 1,6)
$$

O resultado deve ficar próximo do vetor de "rainha": a diferença
$\text{mulher} - \text{homem}$ codifica a direção de "gênero".

**Exemplo 4:** Calcule a média dos vetores $(1, 2)$, $(3, 4)$ e $(5, 0)$
(como no *mean pooling* de *embeddings*).

$$
\frac{1}{3}(1 + 3 + 5,\ 2 + 4 + 0) = \frac{1}{3}(9, 6) = (3, 2)
$$

**Exemplo 5:** Interpole entre $\mathbf{a} = (0, 0)$ e
$\mathbf{b} = (4, 2)$ com $t = 0,25$.

$$
0,75 \cdot (0, 0) + 0,25 \cdot (4, 2) = (1;\ 0,5)
$$

#### Exercícios de fixação

1. Calcule $(2, -1, 4) + (0, 3, -2)$.
2. Calcule $3(1, 0, -2) - 2(2, 1, 1)$.
3. Escreva $(7, 4)$ como combinação linear de $(1, 0)$ e $(1, 1)$.
4. Encontre $\mathbf{x}$ tal que $2\mathbf{x} + (1, 1) = (5, -3)$.
5. Calcule a média de $(2, 4, 6)$, $(0, 0, 0)$ e $(4, 2, 0)$.
6. Interpole entre $(2, 6)$ e $(4, 0)$ com $t = 0,5$.
7. O vetor $(1, 2, 3)$ é combinação linear de $(1, 0, 0)$ e $(0, 1, 0)$?
   Justifique.
8. Um vocabulário tem $50.000$ *tokens*, cada um com *embedding* em
   $\mathbb{R}^{768}$. Quantos números reais são armazenados?
9. Prove que $\mathbf{u} + \mathbf{v} = \mathbf{v} + \mathbf{u}$ em
   $\mathbb{R}^n$.
10. Encontre $a, b$ tais que $a(1, 2) + b(3, 1) = (5, 5)$.

#### Gabarito

1. $(2, 2, 2)$
2. $(3 - 4, 0 - 2, -6 - 2) = (-1, -2, -8)$
3. $b = 4$, $a = 3$: $3(1, 0) + 4(1, 1)$
4. $2\mathbf{x} = (4, -4) \Rightarrow \mathbf{x} = (2, -2)$
5. $(2, 2, 2)$
6. $(3, 3)$
7. Não: qualquer combinação $a(1,0,0) + b(0,1,0) = (a, b, 0)$ tem terceira
   componente nula, e $3 \ne 0$
8. $50.000 \cdot 768 = 38.400.000$
9. $u_i + v_i = v_i + u_i$ para cada $i$, pela comutatividade dos reais
10. $a + 3b = 5$ e $2a + b = 5 \Rightarrow a = 2$, $b = 1$

---

### 4. Produto interno, norma e similaridade

#### Descrição

O **produto interno** (ou produto escalar) mede o quanto dois vetores
"apontam na mesma direção". Ele é **o coração da atenção** nos Transformers:
o *score* entre uma *query* e uma *key* é exatamente um produto interno. A
**norma** mede tamanho, e a **similaridade de cosseno** mede semelhança de
significado entre *embeddings*, independente do tamanho.

#### Definições

- **Produto interno** em $\mathbb{R}^n$:

$$
\mathbf{u} \cdot \mathbf{v} = \mathbf{u}^\top \mathbf{v} = \sum_{i = 1}^{n}
u_i v_i
$$

- **Norma euclidiana** ($L_2$): $\|\mathbf{u}\|_2 = \sqrt{\mathbf{u} \cdot
  \mathbf{u}} = \sqrt{\sum u_i^2}$
- **Norma $L_1$**: $\|\mathbf{u}\|_1 = \sum |u_i|$
- **Norma $L_\infty$**: $\|\mathbf{u}\|_\infty = \max_i |u_i|$
- **Norma $L_p$**: $\|\mathbf{u}\|_p = \left(\sum |u_i|^p\right)^{1/p}$,
  $p \ge 1$
- **Vetor unitário**: $\|\mathbf{u}\| = 1$. **Normalizar** é fazer
  $\hat{\mathbf{u}} = \mathbf{u} / \|\mathbf{u}\|$
- **Ortogonalidade**: $\mathbf{u} \perp \mathbf{v} \iff \mathbf{u} \cdot
  \mathbf{v} = 0$
- **Distância euclidiana**: $d(\mathbf{u}, \mathbf{v}) = \|\mathbf{u} -
  \mathbf{v}\|_2$
- **Similaridade de cosseno**: cosseno do ângulo entre os vetores

$$
\cos\theta = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\| \,
\|\mathbf{v}\|} \in [-1, 1]
$$

#### Fórmulas

- Desigualdade de Cauchy–Schwarz:

$$
|\mathbf{u} \cdot \mathbf{v}| \le \|\mathbf{u}\| \, \|\mathbf{v}\|
$$

- Desigualdade triangular: $\|\mathbf{u} + \mathbf{v}\| \le \|\mathbf{u}\| +
  \|\mathbf{v}\|$
- Expansão do quadrado da distância:

$$
\|\mathbf{u} - \mathbf{v}\|^2 = \|\mathbf{u}\|^2 - 2\,\mathbf{u} \cdot
\mathbf{v} + \|\mathbf{v}\|^2
$$

- Projeção de $\mathbf{u}$ sobre $\mathbf{v}$:

$$
\text{proj}_{\mathbf{v}} \mathbf{u} = \frac{\mathbf{u} \cdot
\mathbf{v}}{\mathbf{v} \cdot \mathbf{v}} \, \mathbf{v}
$$

- Se $\mathbf{u}, \mathbf{v}$ são unitários, $\|\mathbf{u} - \mathbf{v}\|^2 =
  2 - 2\cos\theta$: distância e cosseno ordenam vizinhos da mesma forma

#### Exemplos resolvidos

**Exemplo 1:** Calcule $(1, 2, 3) \cdot (4, -5, 6)$.

$$
1 \cdot 4 + 2 \cdot (-5) + 3 \cdot 6 = 4 - 10 + 18 = 12
$$

**Exemplo 2:** Calcule as normas $L_2$, $L_1$ e $L_\infty$ de $(3, -4)$.

- $\|(3, -4)\|_2 = \sqrt{9 + 16} = 5$
- $\|(3, -4)\|_1 = 3 + 4 = 7$
- $\|(3, -4)\|_\infty = 4$

**Exemplo 3:** Calcule a similaridade de cosseno entre $(1, 0, 1)$ e
$(1, 1, 0)$.

$$
\cos\theta = \frac{1}{\sqrt{2} \sqrt{2}} = 0,5 \Rightarrow \theta = 60^\circ
$$

**Exemplo 4:** Normalize $(3, 4)$.

$$
\frac{(3, 4)}{5} = (0,6;\ 0,8), \qquad \sqrt{0,36 + 0,64} = 1
$$

**Exemplo 5:** Projete $\mathbf{u} = (2, 3)$ sobre $\mathbf{v} = (1, 1)$.

$$
\frac{2 + 3}{1 + 1} (1, 1) = 2,5 \cdot (1, 1) = (2,5;\ 2,5)
$$

O resíduo $\mathbf{u} - \text{proj} = (-0,5;\ 0,5)$ é ortogonal a
$\mathbf{v}$: $(-0,5)(1) + (0,5)(1) = 0$.

#### Exercícios de fixação

1. Calcule $(2, -1, 0) \cdot (1, 3, 5)$.
2. Calcule $\|(1, 2, 2)\|_2$.
3. Calcule $\|(-1, 2, -3)\|_1$.
4. Calcule o cosseno entre $(1, 1)$ e $(-1, 1)$. O que isso significa?
5. Encontre $k$ tal que $(1, k) \perp (2, 4)$.
6. Normalize $(1, 2, 2)$.
7. Projete $(4, 2)$ sobre $(1, 1)$.
8. Calcule a distância euclidiana entre $(1, 1)$ e $(4, 5)$.
9. Prove que $\|\mathbf{u} - \mathbf{v}\|^2 = \|\mathbf{u}\|^2 -
   2\,\mathbf{u} \cdot \mathbf{v} + \|\mathbf{v}\|^2$.
10. Calcule a similaridade de cosseno entre $(1, 2, 3)$ e $(2, 4, 6)$ e
    explique o resultado.

#### Gabarito

1. $2 - 3 + 0 = -1$
2. $\sqrt{1 + 4 + 4} = 3$
3. $1 + 2 + 3 = 6$
4. $\frac{-1 + 1}{2} = 0$: os vetores são ortogonais ($90^\circ$)
5. $2 + 4k = 0 \Rightarrow k = -\frac{1}{2}$
6. $\left(\frac{1}{3}, \frac{2}{3}, \frac{2}{3}\right)$
7. $\frac{6}{2}(1, 1) = (3, 3)$
8. $\sqrt{9 + 16} = 5$
9. $(\mathbf{u} - \mathbf{v}) \cdot (\mathbf{u} - \mathbf{v}) = \mathbf{u}
   \cdot \mathbf{u} - 2\,\mathbf{u} \cdot \mathbf{v} + \mathbf{v} \cdot
   \mathbf{v}$, pela bilinearidade e simetria do produto interno
10. $\frac{28}{\sqrt{14}\sqrt{56}} = \frac{28}{28} = 1$: os vetores têm a
    mesma direção ($(2, 4, 6) = 2(1, 2, 3)$)

---

### 5. Matrizes e operações

#### Descrição

Uma **matriz** é uma tabela retangular de números e representa uma
**transformação linear**. Uma camada de rede neural é essencialmente
$\mathbf{y} = \mathbf{W}\mathbf{x} + \mathbf{b}$, e um Transformer é,
em grande parte, uma sequência de multiplicações de matrizes. Entender o
produto matricial, suas dimensões e seu custo é indispensável.

#### Definições

- **Matriz** $\mathbf{A} \in \mathbb{R}^{m \times n}$: $m$ linhas, $n$
  colunas, entrada $a_{ij}$ na linha $i$ e coluna $j$
- **Soma** e **multiplicação por escalar**: elemento a elemento
- **Produto matricial**: se $\mathbf{A} \in \mathbb{R}^{m \times n}$ e
  $\mathbf{B} \in \mathbb{R}^{n \times p}$, então $\mathbf{C} = \mathbf{A}
  \mathbf{B} \in \mathbb{R}^{m \times p}$ com

$$
c_{ij} = \sum_{k = 1}^{n} a_{ik} b_{kj}
$$

  (o número de colunas de $\mathbf{A}$ deve ser igual ao de linhas de
  $\mathbf{B}$)

- **Transposta**: $(\mathbf{A}^\top)_{ij} = a_{ji}$
- **Matriz identidade** $\mathbf{I}_n$: 1 na diagonal e 0 fora dela
- **Matriz diagonal**: $a_{ij} = 0$ para $i \ne j$
- **Matriz simétrica**: $\mathbf{A} = \mathbf{A}^\top$
- **Produto de Hadamard** (elemento a elemento): $(\mathbf{A} \odot
  \mathbf{B})_{ij} = a_{ij} b_{ij}$
- **Traço**: $\text{tr}(\mathbf{A}) = \sum_i a_{ii}$
- **Norma de Frobenius**: $\|\mathbf{A}\|_F = \sqrt{\sum_{i,j} a_{ij}^2}$

#### Fórmulas

- Propriedades do produto:

$$
(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C}), \quad
\mathbf{A}(\mathbf{B} + \mathbf{C}) = \mathbf{A}\mathbf{B} +
\mathbf{A}\mathbf{C}, \quad \mathbf{A}\mathbf{I} = \mathbf{I}\mathbf{A} =
\mathbf{A}
$$

- Em geral, $\mathbf{A}\mathbf{B} \ne \mathbf{B}\mathbf{A}$
- Transposta do produto:

$$
(\mathbf{A}\mathbf{B})^\top = \mathbf{B}^\top \mathbf{A}^\top
$$

- Produto matriz-vetor como **combinação das colunas** $\mathbf{a}_j$:

$$
\mathbf{A}\mathbf{x} = x_1 \mathbf{a}_1 + x_2 \mathbf{a}_2 + \cdots + x_n
\mathbf{a}_n
$$

- Custo: $\mathbf{A}_{m \times n}\mathbf{B}_{n \times p}$ exige $mnp$
  multiplicações (e cerca de $2mnp$ operações de ponto flutuante)
- Camada linear (afim) com lote $\mathbf{X} \in \mathbb{R}^{B \times
  d_{in}}$:

$$
\mathbf{Y} = \mathbf{X}\mathbf{W} + \mathbf{b}, \qquad \mathbf{W} \in
\mathbb{R}^{d_{in} \times d_{out}}
$$

#### Exemplos resolvidos

**Exemplo 1:** Com $\mathbf{A} = \begin{pmatrix} 1 & 2 \\ 3 & 4
\end{pmatrix}$ e $\mathbf{B} = \begin{pmatrix} 0 & 1 \\ 1 & 0
\end{pmatrix}$, calcule $\mathbf{A}\mathbf{B}$ e $\mathbf{B}\mathbf{A}$.

$$
\mathbf{A}\mathbf{B} = \begin{pmatrix} 2 & 1 \\ 4 & 3 \end{pmatrix}, \qquad
\mathbf{B}\mathbf{A} = \begin{pmatrix} 3 & 4 \\ 1 & 2 \end{pmatrix}
$$

$\mathbf{B}$ troca colunas quando multiplica à direita e troca linhas quando
multiplica à esquerda: o produto não é comutativo.

**Exemplo 2:** Calcule $\mathbf{A}\mathbf{x}$ com $\mathbf{A} =
\begin{pmatrix} 1 & 2 & 0 \\ 0 & 1 & -1 \end{pmatrix}$ e $\mathbf{x} = (1,
1, 2)$.

$$
\mathbf{A}\mathbf{x} = \begin{pmatrix} 1 + 2 + 0 \\ 0 + 1 - 2 \end{pmatrix}
= \begin{pmatrix} 3 \\ -1 \end{pmatrix}
$$

**Exemplo 3:** Para $\mathbf{A} = \begin{pmatrix} 1 & 2 & 3 \\ 4 & 5 & 6
\end{pmatrix}$, calcule $\mathbf{A}^\top$ e $\mathbf{A}\mathbf{A}^\top$.

$$
\mathbf{A}^\top = \begin{pmatrix} 1 & 4 \\ 2 & 5 \\ 3 & 6 \end{pmatrix},
\qquad \mathbf{A}\mathbf{A}^\top = \begin{pmatrix} 14 & 32 \\ 32 & 77
\end{pmatrix}
$$

Note que $\mathbf{A}\mathbf{A}^\top$ é sempre simétrica: é a matriz de
produtos internos entre as linhas (como $\mathbf{Q}\mathbf{K}^\top$ na
atenção).

**Exemplo 4:** Calcule a saída da camada $\mathbf{y} = \mathbf{W}\mathbf{x}
+ \mathbf{b}$ com $\mathbf{W} = \begin{pmatrix} 0,5 & -1 \\ 2 & 0
\end{pmatrix}$, $\mathbf{x} = (2, 1)$ e $\mathbf{b} = (0, 1)$.

$$
\mathbf{W}\mathbf{x} = \begin{pmatrix} 1 - 1 \\ 4 + 0 \end{pmatrix} =
\begin{pmatrix} 0 \\ 4 \end{pmatrix}, \qquad \mathbf{y} = \begin{pmatrix} 0
\\ 5 \end{pmatrix}
$$

**Exemplo 5:** Quantas multiplicações custa multiplicar uma matriz
$4096 \times 4096$ por um vetor de dimensão $4096$?

$$
m n p = 4096 \cdot 4096 \cdot 1 = 16.777.216
$$

#### Exercícios de fixação

1. Calcule $\begin{pmatrix} 2 & 0 \\ 1 & 3 \end{pmatrix} + 2
   \begin{pmatrix} 1 & 1 \\ 0 & -1 \end{pmatrix}$.
2. Calcule $\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix} \begin{pmatrix} 2
   & 0 \\ 1 & 2 \end{pmatrix}$.
3. Se $\mathbf{A}$ é $3 \times 4$ e $\mathbf{B}$ é $4 \times 2$, quais as
   dimensões de $\mathbf{A}\mathbf{B}$? $\mathbf{B}\mathbf{A}$ existe?
4. Calcule $\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix} \odot
   \begin{pmatrix} 2 & 0 \\ 1 & -1 \end{pmatrix}$.
5. Calcule $\text{tr}\begin{pmatrix} 5 & 1 \\ 2 & -3 \end{pmatrix}$.
6. Verifique $(\mathbf{A}\mathbf{B})^\top = \mathbf{B}^\top
   \mathbf{A}^\top$ com as matrizes do exercício 2.
7. A matriz $\begin{pmatrix} 1 & 7 \\ 7 & 2 \end{pmatrix}$ é simétrica?
8. Um lote $\mathbf{X}$ tem dimensão $32 \times 512$ e
   $\mathbf{W}$ é $512 \times 2048$. Qual a dimensão de
   $\mathbf{X}\mathbf{W}$? Quantos parâmetros tem a camada (pesos e
   vieses)?
9. Calcule $\begin{pmatrix} 2 & -1 \\ 0 & 3 \\ 1 & 1 \end{pmatrix}
   \begin{pmatrix} 1 \\ 2 \end{pmatrix}$.
10. Mostre que $\mathbf{A}\mathbf{I}_2 = \mathbf{A}$ para uma matriz
    $2 \times 2$ genérica.

#### Gabarito

1. $\begin{pmatrix} 4 & 2 \\ 1 & 1 \end{pmatrix}$
2. $\begin{pmatrix} 4 & 4 \\ 10 & 8 \end{pmatrix}$
3. $3 \times 2$; $\mathbf{B}\mathbf{A}$ não existe ($2 \ne 3$)
4. $\begin{pmatrix} 2 & 0 \\ 3 & -4 \end{pmatrix}$
5. $5 - 3 = 2$
6. $(\mathbf{A}\mathbf{B})^\top = \begin{pmatrix} 4 & 10 \\ 4 & 8
   \end{pmatrix}$ e $\mathbf{B}^\top\mathbf{A}^\top = \begin{pmatrix} 2 & 1
   \\ 0 & 2 \end{pmatrix} \begin{pmatrix} 1 & 3 \\ 2 & 4 \end{pmatrix} =
   \begin{pmatrix} 4 & 10 \\ 4 & 8 \end{pmatrix}$
7. Sim, pois $a_{12} = a_{21} = 7$
8. $32 \times 2048$; $512 \cdot 2048 + 2048 = 1.050.624$
9. $(0, 6, 3)$
10. $\begin{pmatrix} a & b \\ c & d \end{pmatrix} \begin{pmatrix} 1 & 0 \\ 0
    & 1 \end{pmatrix} = \begin{pmatrix} a & b \\ c & d \end{pmatrix}$

---

### 6. Sistemas lineares, independência e posto

#### Descrição

Resolver $\mathbf{A}\mathbf{x} = \mathbf{b}$ é o problema central da
álgebra linear. Os conceitos de **independência linear**, **base**,
**dimensão** e **posto** dizem quanta "informação real" existe numa matriz.
Eles explicam, por exemplo, por que o LoRA funciona: as atualizações de
pesos durante o ajuste fino têm **posto baixo**.

#### Definições

- **Sistema linear**: $\mathbf{A}\mathbf{x} = \mathbf{b}$. Pode ter
  solução única, infinitas soluções ou nenhuma
- **Independência linear**: $\mathbf{v}_1, \ldots, \mathbf{v}_k$ são
  linearmente independentes (LI) se

$$
a_1 \mathbf{v}_1 + \cdots + a_k \mathbf{v}_k = \mathbf{0} \Rightarrow a_1 =
\cdots = a_k = 0
$$

  Caso contrário, são linearmente dependentes (LD): algum deles é
  combinação dos outros

- **Espaço gerado** (*span*): conjunto de todas as combinações lineares
- **Base**: conjunto LI que gera o espaço. **Dimensão**: número de vetores
  de uma base
- **Posto** (*rank*) de $\mathbf{A}$: número máximo de colunas (ou linhas)
  LI. Sempre $\text{posto}(\mathbf{A}) \le \min(m, n)$
- **Núcleo** (*kernel*): $N(\mathbf{A}) = \{\mathbf{x} : \mathbf{A}\mathbf{x}
  = \mathbf{0}\}$; sua dimensão é a **nulidade**
- **Eliminação gaussiana**: operações elementares nas linhas (trocar,
  multiplicar por escalar não nulo, somar múltiplo de outra) que levam a
  matriz à forma escalonada sem alterar as soluções

#### Fórmulas

- Teorema do posto e nulidade ($\mathbf{A} \in \mathbb{R}^{m \times n}$):

$$
\text{posto}(\mathbf{A}) + \text{nulidade}(\mathbf{A}) = n
$$

- Posto de um produto:

$$
\text{posto}(\mathbf{A}\mathbf{B}) \le \min\bigl(\text{posto}(\mathbf{A}),
\text{posto}(\mathbf{B})\bigr)
$$

- Teorema de Rouché–Capelli: o sistema tem solução se e só se
  $\text{posto}(\mathbf{A}) = \text{posto}([\mathbf{A} \mid \mathbf{b}])$;
  a solução é única se, além disso, esse posto é $n$

#### Exemplos resolvidos

**Exemplo 1:** Resolva $x + y = 3$ e $2x - y = 0$.

Somando as equações: $3x = 3 \Rightarrow x = 1$; então $y = 2$.

**Exemplo 2:** Os vetores $(1, 2)$ e $(2, 4)$ são LI?

Não: $(2, 4) = 2(1, 2)$, logo $2(1, 2) - 1(2, 4) = \mathbf{0}$ com
coeficientes não nulos.

**Exemplo 3:** Os vetores $(1, 0, 1)$, $(0, 1, 1)$ e $(1, 1, 0)$ são LI?

Calculamos o determinante da matriz com esses vetores nas linhas:

$$
\det \begin{pmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \\ 1 & 1 & 0 \end{pmatrix} =
1(0 - 1) - 0 + 1(0 - 1) = -2 \ne 0
$$

Logo são LI e formam uma base de $\mathbb{R}^3$.

**Exemplo 4:** Determine o posto de $\begin{pmatrix} 1 & 2 & 3 \\ 2 & 4 & 6
\\ 1 & 0 & 1 \end{pmatrix}$.

A linha 2 é o dobro da linha 1; as linhas 1 e 3 não são múltiplas. Posto
$= 2$.

**Exemplo 5:** Resolva por eliminação gaussiana:

$$
\begin{cases} x + y + z = 6 \\ 2y + 5z = -4 \\ 2x + 5y - z = 27
\end{cases}
$$

- $L_3 \leftarrow L_3 - 2L_1$: $3y - 3z = 15 \Rightarrow y - z = 5$
- De $L_2$: $2y + 5z = -4$. Com $y = 5 + z$: $10 + 2z + 5z = -4
  \Rightarrow z = -2$
- $y = 3$ e $x = 6 - 3 + 2 = 5$

Solução: $(5, 3, -2)$.

#### Exercícios de fixação

1. Resolva $2x + y = 5$ e $x - y = 1$.
2. Classifique o sistema $x + 2y = 4$, $2x + 4y = 8$.
3. Classifique o sistema $x + 2y = 4$, $2x + 4y = 9$.
4. Os vetores $(1, 1)$ e $(1, -1)$ são LI?
5. Determine o posto de $\begin{pmatrix} 1 & 2 & 3 \\ 2 & 3 & 4 \\ 3 & 4 &
   5 \end{pmatrix}$.
6. Determine o posto de $\begin{pmatrix} 1 & 0 \\ 0 & 0 \end{pmatrix}$.
7. Os vetores $(2, 1)$ e $(4, 2)$ formam uma base de $\mathbb{R}^2$?
8. Resolva $x + y + z = 3$, $x - y = 0$, $y - z = 0$.
9. Encontre as coordenadas de $(5, 1)$ na base $\{(1, 1), (1, -1)\}$.
10. Uma matriz $5 \times 3$ tem posto 2. Qual é a sua nulidade? Qual o
    posto máximo possível de uma matriz $5 \times 3$?

#### Gabarito

1. $3x = 6 \Rightarrow x = 2$, $y = 1$
2. Possível e indeterminado (infinitas soluções): a 2ª equação é o dobro da
   1ª
3. Impossível: $2x + 4y$ não pode valer $8$ e $9$ ao mesmo tempo
4. Sim: $a + b = 0$ e $a - b = 0 \Rightarrow a = b = 0$
5. $L_1 + L_3 = 2L_2$; $L_1$ e $L_2$ são LI. Posto $= 2$
6. $1$
7. Não: $(4, 2) = 2(2, 1)$, são LD
8. $x = y = z = 1$
9. $a + b = 5$, $a - b = 1 \Rightarrow a = 3$, $b = 2$
10. Nulidade $= 3 - 2 = 1$; posto máximo $= \min(5, 3) = 3$

---

### 7. Determinante e inversa

#### Descrição

O **determinante** de uma matriz quadrada diz por quanto ela "estica" áreas
e volumes e se ela é inversível. A **inversa** desfaz a transformação. Em IA
aparecem na solução fechada da regressão linear, na densidade da normal
multivariada, nos *normalizing flows* (que usam $\ln|\det|$) e nas
**matrizes ortogonais** (rotações), base da codificação posicional RoPE.

#### Definições

- **Determinante $2 \times 2$**:

$$
\det \begin{pmatrix} a & b \\ c & d \end{pmatrix} = ad - bc
$$

- **Determinante $3 \times 3$** (expansão de Laplace pela 1ª linha):

$$
\det \mathbf{A} = a_{11}(a_{22}a_{33} - a_{23}a_{32}) - a_{12}(a_{21}a_{33}
- a_{23}a_{31}) + a_{13}(a_{21}a_{32} - a_{22}a_{31})
$$

- **Interpretação geométrica**: $|\det \mathbf{A}|$ é o fator pelo qual
  $\mathbf{A}$ multiplica áreas ($n = 2$) ou volumes ($n = 3$); o sinal
  indica se a orientação é invertida
- **Matriz inversa**: $\mathbf{A}^{-1}$ tal que $\mathbf{A}\mathbf{A}^{-1} =
  \mathbf{A}^{-1}\mathbf{A} = \mathbf{I}$. Existe se e só se $\det
  \mathbf{A} \ne 0$
- **Matriz singular**: $\det \mathbf{A} = 0$ (colunas LD, não inversível)
- **Matriz ortogonal**: $\mathbf{Q}^\top \mathbf{Q} = \mathbf{I}$, ou seja,
  colunas ortonormais. Preserva normas e produtos internos

#### Fórmulas

- Inversa $2 \times 2$:

$$
\begin{pmatrix} a & b \\ c & d \end{pmatrix}^{-1} = \frac{1}{ad - bc}
\begin{pmatrix} d & -b \\ -c & a \end{pmatrix}
$$

- Propriedades do determinante ($\mathbf{A}, \mathbf{B} \in \mathbb{R}^{n
  \times n}$):

$$
\det(\mathbf{A}\mathbf{B}) = \det\mathbf{A} \det\mathbf{B}, \quad
\det(\mathbf{A}^\top) = \det\mathbf{A}, \quad \det(c\mathbf{A}) = c^n
\det\mathbf{A}, \quad \det(\mathbf{A}^{-1}) = \frac{1}{\det\mathbf{A}}
$$

- Matriz triangular: $\det$ é o produto da diagonal
- Propriedades da inversa:

$$
(\mathbf{A}\mathbf{B})^{-1} = \mathbf{B}^{-1}\mathbf{A}^{-1}, \qquad
(\mathbf{A}^\top)^{-1} = (\mathbf{A}^{-1})^\top
$$

- Solução de sistema: $\mathbf{A}\mathbf{x} = \mathbf{b} \Rightarrow
  \mathbf{x} = \mathbf{A}^{-1}\mathbf{b}$
- Matriz de rotação no plano (ortogonal, $\det = 1$):

$$
\mathbf{R}(\theta) = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta
& \cos\theta \end{pmatrix}, \qquad \mathbf{R}(\theta)^{-1} =
\mathbf{R}(\theta)^\top = \mathbf{R}(-\theta)
$$

#### Exemplos resolvidos

**Exemplo 1:** Calcule $\det \begin{pmatrix} 3 & 1 \\ 2 & 4
\end{pmatrix}$.

$$
3 \cdot 4 - 1 \cdot 2 = 10
$$

A transformação multiplica áreas por 10.

**Exemplo 2:** Calcule $\det \begin{pmatrix} 2 & 0 & 1 \\ 1 & 3 & 2 \\ 1 & 1
& 1 \end{pmatrix}$.

$$
2(3 - 2) - 0(1 - 2) + 1(1 - 3) = 2 - 2 = 0
$$

A matriz é singular: de fato, $L_3 = \frac{1}{3}(L_1 + L_2)$.

**Exemplo 3:** Inverta $\mathbf{A} = \begin{pmatrix} 4 & 7 \\ 2 & 6
\end{pmatrix}$.

$\det \mathbf{A} = 24 - 14 = 10$, logo

$$
\mathbf{A}^{-1} = \frac{1}{10}\begin{pmatrix} 6 & -7 \\ -2 & 4
\end{pmatrix} = \begin{pmatrix} 0,6 & -0,7 \\ -0,2 & 0,4 \end{pmatrix}
$$

Verificação da 1ª entrada de $\mathbf{A}\mathbf{A}^{-1}$: $4 \cdot 0,6 + 7
\cdot (-0,2) = 2,4 - 1,4 = 1$.

**Exemplo 4:** Resolva $\begin{pmatrix} 2 & 1 \\ 1 & 1 \end{pmatrix}
\mathbf{x} = \begin{pmatrix} 3 \\ 2 \end{pmatrix}$ pela inversa.

$\det = 1$, $\mathbf{A}^{-1} = \begin{pmatrix} 1 & -1 \\ -1 & 2
\end{pmatrix}$, então $\mathbf{x} = (3 - 2, -3 + 4) = (1, 1)$.

**Exemplo 5:** Escreva $\mathbf{R}(90^\circ)$, aplique-a a $(1, 0)$ e
verifique que é ortogonal.

$$
\mathbf{R}(90^\circ) = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}, \qquad
\mathbf{R}\begin{pmatrix} 1 \\ 0 \end{pmatrix} = \begin{pmatrix} 0 \\ 1
\end{pmatrix}
$$

$\mathbf{R}^\top\mathbf{R} = \begin{pmatrix} 0 & 1 \\ -1 & 0 \end{pmatrix}
\begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix} = \mathbf{I}$ e
$\det\mathbf{R} = 0 + 1 = 1$.

#### Exercícios de fixação

1. Calcule $\det \begin{pmatrix} 5 & 2 \\ 3 & 1 \end{pmatrix}$.
2. Calcule $\det \begin{pmatrix} 1 & 2 & 3 \\ 0 & 4 & 5 \\ 0 & 0 & 6
   \end{pmatrix}$.
3. Inverta $\begin{pmatrix} 2 & 1 \\ 5 & 3 \end{pmatrix}$.
4. Para que valor de $k$ a matriz $\begin{pmatrix} k & 2 \\ 3 & 6
   \end{pmatrix}$ é singular?
5. Sejam $\mathbf{A}, \mathbf{B}$ matrizes $2 \times 2$ com $\det\mathbf{A}
   = 3$ e $\det\mathbf{B} = -2$. Calcule $\det(\mathbf{A}\mathbf{B})$,
   $\det(2\mathbf{A})$, $\det(\mathbf{A}^\top)$ e $\det(\mathbf{A}^{-1})$.
6. Resolva $\begin{pmatrix} 1 & 2 \\ 3 & 5 \end{pmatrix}\mathbf{x} =
   \begin{pmatrix} 4 \\ 11 \end{pmatrix}$ usando a inversa.
7. Calcule a área do paralelogramo gerado por $(3, 0)$ e $(1, 2)$.
8. Mostre que $\mathbf{Q} = \begin{pmatrix} 0,6 & -0,8 \\ 0,8 & 0,6
   \end{pmatrix}$ é ortogonal.
9. Prove que $(\mathbf{A}\mathbf{B})^{-1} = \mathbf{B}^{-1}
   \mathbf{A}^{-1}$.
10. Calcule $\det \begin{pmatrix} 1 & 0 & 2 \\ 2 & 1 & 0 \\ 0 & 3 & 1
    \end{pmatrix}$.

#### Gabarito

1. $5 - 6 = -1$
2. $1 \cdot 4 \cdot 6 = 24$ (triangular)
3. $\det = 1$: $\begin{pmatrix} 3 & -1 \\ -5 & 2 \end{pmatrix}$
4. $6k - 6 = 0 \Rightarrow k = 1$
5. $-6$; $2^2 \cdot 3 = 12$; $3$; $\frac{1}{3}$
6. $\det = -1$, $\mathbf{A}^{-1} = \begin{pmatrix} -5 & 2 \\ 3 & -1
   \end{pmatrix}$, $\mathbf{x} = (2, 1)$
7. $|3 \cdot 2 - 0 \cdot 1| = 6$
8. Colunas unitárias ($0,36 + 0,64 = 1$) e ortogonais
   ($0,6 \cdot (-0,8) + 0,8 \cdot 0,6 = 0$), logo $\mathbf{Q}^\top\mathbf{Q}
   = \mathbf{I}$
9. $(\mathbf{A}\mathbf{B})(\mathbf{B}^{-1}\mathbf{A}^{-1}) = \mathbf{A}
   (\mathbf{B}\mathbf{B}^{-1})\mathbf{A}^{-1} = \mathbf{A}\mathbf{A}^{-1} =
   \mathbf{I}$
10. $1(1 - 0) - 0 + 2(6 - 0) = 13$

---

### 8. Autovalores e autovetores

#### Descrição

Um **autovetor** de uma matriz é uma direção que a transformação apenas
**estica ou encolhe**, sem girar; o fator é o **autovalor**. Eles revelam a
"estrutura interna" de uma matriz: as direções principais dos dados (PCA), a
curvatura de uma função de perda (Hessiana) e por que gradientes explodem
ou desaparecem em redes recorrentes profundas.

#### Definições

- $\lambda \in \mathbb{R}$ é **autovalor** de $\mathbf{A} \in \mathbb{R}^{n
  \times n}$ e $\mathbf{v} \ne \mathbf{0}$ é **autovetor** associado se

$$
\mathbf{A}\mathbf{v} = \lambda \mathbf{v}
$$

- **Polinômio característico**: $p(\lambda) = \det(\mathbf{A} - \lambda
  \mathbf{I})$; os autovalores são suas raízes
- **Raio espectral**: $\rho(\mathbf{A}) = \max_i |\lambda_i|$
- **Matriz positiva definida** (PD): $\mathbf{x}^\top\mathbf{A}\mathbf{x} > 0$
  para todo $\mathbf{x} \ne \mathbf{0}$. **Semidefinida** (PSD): $\ge 0$
- **Diagonalização**: $\mathbf{A} = \mathbf{P}\boldsymbol{\Lambda}
  \mathbf{P}^{-1}$, com autovetores nas colunas de $\mathbf{P}$ e
  autovalores na diagonal de $\boldsymbol{\Lambda}$

#### Fórmulas

- Soma e produto dos autovalores:

$$
\sum_i \lambda_i = \text{tr}(\mathbf{A}), \qquad \prod_i \lambda_i =
\det(\mathbf{A})
$$

- Para $2 \times 2$: $\lambda^2 - \text{tr}(\mathbf{A})\lambda +
  \det(\mathbf{A}) = 0$
- Teorema espectral: se $\mathbf{A}$ é **simétrica**, seus autovalores são
  reais e existe $\mathbf{Q}$ ortogonal com

$$
\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top = \sum_{i =
1}^{n} \lambda_i \mathbf{q}_i \mathbf{q}_i^\top
$$

- Potências e funções: se $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$, então
  $\mathbf{A}^k\mathbf{v} = \lambda^k\mathbf{v}$, $\mathbf{A}^{-1}\mathbf{v}
  = \lambda^{-1}\mathbf{v}$ e $(\mathbf{A} + c\mathbf{I})\mathbf{v} =
  (\lambda + c)\mathbf{v}$
- Simétrica é PD $\iff$ todos os $\lambda_i > 0$
- Quociente de Rayleigh: $R(\mathbf{x}) = \frac{\mathbf{x}^\top \mathbf{A}
  \mathbf{x}}{\mathbf{x}^\top\mathbf{x}}$, cujo máximo (para simétrica) é
  $\lambda_{\max}$
- Iteração da potência: $\mathbf{v}_{k + 1} = \mathbf{A}\mathbf{v}_k$
  (normalizando) converge para o autovetor do maior $|\lambda|$

#### Exemplos resolvidos

**Exemplo 1:** Encontre autovalores e autovetores de $\begin{pmatrix} 2 & 0
\\ 0 & 3 \end{pmatrix}$.

Matriz diagonal: $\lambda_1 = 2$ com $\mathbf{v}_1 = (1, 0)$ e
$\lambda_2 = 3$ com $\mathbf{v}_2 = (0, 1)$.

**Exemplo 2:** Encontre autovalores e autovetores de $\mathbf{A} =
\begin{pmatrix} 4 & 1 \\ 2 & 3 \end{pmatrix}$.

$\text{tr} = 7$, $\det = 10$: $\lambda^2 - 7\lambda + 10 = 0 \Rightarrow
\lambda = 5$ ou $\lambda = 2$.

- $\lambda = 5$: $(\mathbf{A} - 5\mathbf{I})\mathbf{v} = \begin{pmatrix} -1
  & 1 \\ 2 & -2 \end{pmatrix}\mathbf{v} = \mathbf{0} \Rightarrow \mathbf{v}
  = (1, 1)$
- $\lambda = 2$: $\begin{pmatrix} 2 & 1 \\ 2 & 1 \end{pmatrix}\mathbf{v} =
  \mathbf{0} \Rightarrow \mathbf{v} = (1, -2)$

**Exemplo 3:** Faça a decomposição espectral de $\mathbf{A} =
\begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$.

$\lambda^2 - 4\lambda + 3 = 0 \Rightarrow \lambda = 3, 1$, com autovetores
unitários $\mathbf{q}_1 = \frac{1}{\sqrt{2}}(1, 1)$ e $\mathbf{q}_2 =
\frac{1}{\sqrt{2}}(1, -1)$, ortogonais entre si.

$$
\mathbf{A} = 3 \cdot \frac{1}{2}\begin{pmatrix} 1 & 1 \\ 1 & 1
\end{pmatrix} + 1 \cdot \frac{1}{2}\begin{pmatrix} 1 & -1 \\ -1 & 1
\end{pmatrix} = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}
$$

**Exemplo 4:** Numa RNN linear $\mathbf{h}_t = \mathbf{W}\mathbf{h}_{t - 1}$
com $\mathbf{W} = \begin{pmatrix} 0,5 & 0 \\ 0 & 1,2 \end{pmatrix}$ e
$\mathbf{h}_0 = (1, 1)$, calcule $\mathbf{h}_{10}$.

$$
\mathbf{h}_{10} = \mathbf{W}^{10}\mathbf{h}_0 = (0,5^{10};\ 1,2^{10}) =
(0,00098;\ 6,1917)
$$

A componente com $|\lambda| < 1$ **desaparece** e a com $|\lambda| > 1$
**explode**: é o problema dos gradientes em RNNs.

**Exemplo 5:** Verifique que $\mathbf{A} = \begin{pmatrix} 2 & -1 \\ -1 & 2
\end{pmatrix}$ é positiva definida.

Autovalores: $\lambda^2 - 4\lambda + 3 = 0 \Rightarrow 1, 3 > 0$. Ou
diretamente:

$$
\mathbf{x}^\top\mathbf{A}\mathbf{x} = 2x^2 - 2xy + 2y^2 = x^2 + y^2 + (x -
y)^2 > 0 \text{ para } (x, y) \ne (0, 0)
$$

#### Exercícios de fixação

1. Encontre os autovalores de $\begin{pmatrix} 3 & 0 \\ 0 & -1
   \end{pmatrix}$.
2. Encontre autovalores e autovetores de $\begin{pmatrix} 1 & 2 \\ 2 & 1
   \end{pmatrix}$.
3. Encontre os autovalores de $\begin{pmatrix} 2 & 5 \\ 0 & 4
   \end{pmatrix}$.
4. Verifique que $(1, 2)$ é autovetor de $\begin{pmatrix} 1 & 1 \\ 4 & 1
   \end{pmatrix}$ e dê o autovalor.
5. Uma matriz $2 \times 2$ tem traço 7 e determinante 12. Quais são seus
   autovalores?
6. Se $\mathbf{A}\mathbf{v} = 2\mathbf{v}$, quais os autovalores associados
   a $\mathbf{v}$ em $\mathbf{A}^3$, $\mathbf{A}^{-1}$ e $\mathbf{A} +
   5\mathbf{I}$?
7. A matriz $\begin{pmatrix} 1 & 2 \\ 2 & 1 \end{pmatrix}$ é positiva
   definida?
8. Encontre os autovalores de $\begin{pmatrix} 0 & 1 \\ 1 & 0
   \end{pmatrix}$.
9. Qual o raio espectral de $\begin{pmatrix} 0,9 & 0 \\ 0 & 0,3
   \end{pmatrix}$? O que acontece com $\mathbf{W}^t\mathbf{h}_0$ quando
   $t \to \infty$?
10. Aplique 3 passos da iteração da potência (sem normalizar) a
    $\begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$ com $\mathbf{v}_0 = (1,
    0)$ e estime $\lambda_{\max}$ pelo quociente de Rayleigh.

#### Gabarito

1. $3$ e $-1$
2. $\lambda = 3$, $\mathbf{v} = (1, 1)$; $\lambda = -1$, $\mathbf{v} = (1,
   -1)$
3. $2$ e $4$ (triangular: diagonal)
4. $(1 + 2, 4 + 2) = (3, 6) = 3(1, 2)$: $\lambda = 3$
5. $\lambda^2 - 7\lambda + 12 = 0 \Rightarrow 3$ e $4$
6. $8$, $\frac{1}{2}$ e $7$
7. Não: tem autovalor $-1 < 0$ (ex.: $\mathbf{x} = (1, -1)$ dá
   $\mathbf{x}^\top\mathbf{A}\mathbf{x} = -2$)
8. $\lambda^2 - 1 = 0 \Rightarrow \pm 1$
9. $\rho = 0,9 < 1$: $\mathbf{W}^t\mathbf{h}_0 \to \mathbf{0}$
10. $\mathbf{v}_1 = (2, 1)$, $\mathbf{v}_2 = (5, 4)$, $\mathbf{v}_3 = (14,
    13)$; $\mathbf{A}\mathbf{v}_3 = (41, 40)$,
    $R = \frac{14 \cdot 41 + 13 \cdot 40}{14^2 + 13^2} = \frac{1094}{365}
    \approx 2,997 \approx 3$

---

### 9. SVD, PCA e posto baixo

#### Descrição

A **decomposição em valores singulares** (SVD) funciona para **qualquer**
matriz, não só quadradas, e mostra que toda transformação linear é uma
rotação, seguida de um esticamento, seguida de outra rotação. Ela fundamenta
a **PCA** (redução de dimensionalidade), a **compressão** de matrizes e a
técnica **LoRA** de ajuste fino de LLMs, que aprende atualizações de pesos
de posto baixo.

#### Definições

- **SVD**: toda $\mathbf{A} \in \mathbb{R}^{m \times n}$ pode ser escrita
  como

$$
\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top
$$

  com $\mathbf{U} \in \mathbb{R}^{m \times m}$ e $\mathbf{V} \in
  \mathbb{R}^{n \times n}$ ortogonais e $\boldsymbol{\Sigma} \in
  \mathbb{R}^{m \times n}$ diagonal com $\sigma_1 \ge \sigma_2 \ge \cdots
  \ge 0$ (os **valores singulares**)

- **Posto**: número de valores singulares não nulos
- **Aproximação de posto $k$**: manter apenas os $k$ maiores valores
  singulares
- **PCA** (*Principal Component Analysis*): encontra as direções
  ortogonais de **maior variância** dos dados. Passos: centralizar os
  dados, calcular a matriz de covariância, tomar seus autovetores
  (componentes principais) ordenados pelos autovalores
- **LoRA** (*Low-Rank Adaptation*): congela $\mathbf{W}_0 \in
  \mathbb{R}^{d \times k}$ e aprende $\Delta\mathbf{W} = \mathbf{B}
  \mathbf{A}$, com $\mathbf{B} \in \mathbb{R}^{d \times r}$,
  $\mathbf{A} \in \mathbb{R}^{r \times k}$ e $r \ll \min(d, k)$

#### Fórmulas

- Relação com autovalores:

$$
\sigma_i = \sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}
$$

  (as colunas de $\mathbf{V}$ são autovetores de $\mathbf{A}^\top\mathbf{A}$
  e as de $\mathbf{U}$, de $\mathbf{A}\mathbf{A}^\top$)

- Forma de soma de matrizes de posto 1:

$$
\mathbf{A} = \sum_{i = 1}^{r} \sigma_i \mathbf{u}_i \mathbf{v}_i^\top
$$

- Teorema de Eckart–Young: a melhor aproximação de posto $k$ (em norma de
  Frobenius) é $\mathbf{A}_k = \sum_{i = 1}^{k} \sigma_i \mathbf{u}_i
  \mathbf{v}_i^\top$, com erro

$$
\|\mathbf{A} - \mathbf{A}_k\|_F = \sqrt{\sum_{i > k} \sigma_i^2}, \qquad
\|\mathbf{A}\|_F = \sqrt{\sum_i \sigma_i^2}
$$

- Covariância amostral dos dados centralizados $\mathbf{X} \in
  \mathbb{R}^{n \times d}$:

$$
\mathbf{C} = \frac{1}{n - 1}\mathbf{X}^\top\mathbf{X}
$$

- Fração da variância explicada pelas $k$ primeiras componentes:

$$
\frac{\lambda_1 + \cdots + \lambda_k}{\lambda_1 + \cdots + \lambda_d}
$$

- Parâmetros do LoRA: $r(d + k)$ em vez de $dk$

#### Exemplos resolvidos

**Exemplo 1:** Encontre uma SVD de $\mathbf{A} = \begin{pmatrix} 3 & 0 \\ 0
& -2 \end{pmatrix}$.

Valores singulares são não negativos: $\sigma_1 = 3$, $\sigma_2 = 2$. O
sinal vai para $\mathbf{V}$:

$$
\mathbf{A} = \underbrace{\begin{pmatrix} 1 & 0 \\ 0 & 1
\end{pmatrix}}_{\mathbf{U}} \underbrace{\begin{pmatrix} 3 & 0 \\ 0 & 2
\end{pmatrix}}_{\boldsymbol{\Sigma}} \underbrace{\begin{pmatrix} 1 & 0 \\ 0
& -1 \end{pmatrix}}_{\mathbf{V}^\top}
$$

**Exemplo 2:** Calcule os valores singulares de $\mathbf{A} =
\begin{pmatrix} 3 & 0 \\ 4 & 5 \end{pmatrix}$.

$$
\mathbf{A}^\top\mathbf{A} = \begin{pmatrix} 25 & 20 \\ 20 & 25
\end{pmatrix} \Rightarrow \lambda^2 - 50\lambda + 225 = 0 \Rightarrow
\lambda = 45, 5
$$

$\sigma_1 = \sqrt{45} \approx 6,708$ e $\sigma_2 = \sqrt{5} \approx 2,236$.
Conferência: $\sigma_1\sigma_2 = 15 = |\det\mathbf{A}|$.

**Exemplo 3:** Forme a matriz $\mathbf{u}\mathbf{v}^\top$ com $\mathbf{u} =
(1, 2)$ e $\mathbf{v} = (3, 1, 2)$ e determine seu posto.

$$
\mathbf{u}\mathbf{v}^\top = \begin{pmatrix} 3 & 1 & 2 \\ 6 & 2 & 4
\end{pmatrix}
$$

Posto 1 (a linha 2 é o dobro da linha 1). Armazená-la como fatores custa
$2 + 3 = 5$ números, em vez de 6.

**Exemplo 4:** Aplique PCA aos pontos (já centralizados) $(3, 1)$,
$(-3, -1)$, $(1, 3)$ e $(-1, -3)$.

$\sum x_1^2 = 20$, $\sum x_2^2 = 20$, $\sum x_1x_2 = 12$:

$$
\mathbf{C} = \frac{1}{3}\begin{pmatrix} 20 & 12 \\ 12 & 20 \end{pmatrix}
$$

Autovalores de $\begin{pmatrix} 20 & 12 \\ 12 & 20 \end{pmatrix}$: $32$
(direção $(1, 1)$) e $8$ (direção $(1, -1)$). A 1ª componente principal é
$\frac{1}{\sqrt{2}}(1, 1)$ e explica $\frac{32}{40} = 80\%$ da variância. A
projeção de $(3, 1)$ nela é $\frac{3 + 1}{\sqrt{2}} \approx 2,828$.

**Exemplo 5:** Compare o número de parâmetros de uma atualização completa
e de um LoRA com $d = k = 4096$ e $r = 8$.

- Completa: $4096^2 = 16.777.216$
- LoRA: $8 \cdot (4096 + 4096) = 65.536$, ou seja, $0,39\%$ do total

#### Exercícios de fixação

1. Dê os valores singulares e o posto de $\text{diag}(5, -3, 0)$.
2. Calcule os valores singulares de $\begin{pmatrix} 1 & 1 \\ 1 & 1
   \end{pmatrix}$.
3. Escreva $\begin{pmatrix} 2 & 4 \\ 1 & 2 \end{pmatrix}$ como
   $\mathbf{u}\mathbf{v}^\top$.
4. Uma matriz tem valores singulares $10$, $5$ e $1$. Calcule
   $\|\mathbf{A}\|_F$ e o erro da melhor aproximação de posto 1.
5. Qual a relação entre os valores singulares de $\mathbf{A}$ e os
   autovalores de $\mathbf{A}^\top\mathbf{A}$?
6. A covariância de um conjunto de dados tem autovalores $6$, $3$ e $1$. Que
   fração da variância as duas primeiras componentes explicam?
7. Quantos parâmetros tem um LoRA com $d = k = 1024$ e $r = 4$? E a
   atualização completa?
8. Quais são os valores singulares de uma matriz ortogonal?
9. Quantos números são necessários para armazenar uma matriz $1000 \times
   1000$ de posto 10 na forma fatorada? E na forma cheia?
10. Aplique PCA aos pontos $(1, 2)$, $(3, 4)$ e $(5, 6)$: centralize,
    calcule a covariância e a 1ª componente principal.

#### Gabarito

1. $5, 3, 0$; posto 2
2. $\mathbf{A}^\top\mathbf{A} = \begin{pmatrix} 2 & 2 \\ 2 & 2
   \end{pmatrix}$, autovalores $4, 0$: $\sigma = 2, 0$ (posto 1)
3. $\mathbf{u} = (2, 1)$, $\mathbf{v} = (1, 2)$
4. $\sqrt{126} \approx 11,22$; $\sqrt{25 + 1} = \sqrt{26} \approx 5,10$
5. $\sigma_i^2 = \lambda_i(\mathbf{A}^\top\mathbf{A})$
6. $\frac{9}{10} = 90\%$
7. $4 \cdot 2048 = 8.192$; $1024^2 = 1.048.576$
8. Todos iguais a 1 ($\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$)
9. $10 \cdot (1000 + 1000) = 20.000$; $1.000.000$
10. Média $(3, 4)$; centralizados $(-2, -2)$, $(0, 0)$, $(2, 2)$;
    $\mathbf{C} = \frac{1}{2}\begin{pmatrix} 8 & 8 \\ 8 & 8 \end{pmatrix} =
    \begin{pmatrix} 4 & 4 \\ 4 & 4 \end{pmatrix}$; autovalores $8$ e $0$;
    1ª componente $\frac{1}{\sqrt{2}}(1, 1)$, explicando $100\%$

---

### 10. Tensores e broadcasting

#### Descrição

Na prática, redes neurais operam sobre **tensores**: arrays com qualquer
número de eixos. Um lote de textos num Transformer é um tensor de forma
$(B, T, d)$ (lote, posição, dimensão), e os *scores* de atenção têm forma
$(B, h, T, T)$. Saber ler formas (*shapes*), remodelar eixos e aplicar
*broadcasting* é o que permite traduzir fórmulas em código.

#### Definições

- **Tensor**: array de números indexado por $k$ índices; $k$ é a **ordem**
  (número de eixos). Escalar: ordem 0; vetor: 1; matriz: 2
- **Forma** (*shape*): tupla com o tamanho de cada eixo. O número de
  elementos é o produto dos tamanhos
- **Reshape**: reorganiza os elementos numa nova forma com o mesmo total
  (em ordem *row-major*, o último eixo varia mais rápido)
- **Transpose/permute**: reordena os eixos
- **Redução**: soma, média ou máximo ao longo de um eixo, que é eliminado
- **Matmul em lote**: multiplica as duas últimas dimensões, tratando as
  anteriores como lote: $(\ldots, m, n) \times (\ldots, n, p) \to (\ldots,
  m, p)$
- **Broadcasting**: regra que permite operar tensores de formas
  diferentes. Alinham-se as formas **pela direita**; cada par de tamanhos
  deve ser igual ou um deles ser $1$ (ou ausente); o eixo de tamanho 1 é
  "replicado"
- **Notação de Einstein** (`einsum`): índices repetidos são somados. Ex.:
  $y_i = \sum_j A_{ij}x_j$ é `ij,j->i`

#### Fórmulas

- Número de elementos: $\prod_k n_k$
- Memória: $\text{elementos} \times \text{bytes por elemento}$ (fp32: 4;
  fp16/bf16: 2; int8: 1)
- Divisão em cabeças na atenção:

$$
(B, T, d) \xrightarrow{\text{reshape}} (B, T, h, d/h)
\xrightarrow{\text{permute}} (B, h, T, d/h)
$$

- *Scores* de atenção: $(B, h, T, d_k) \times (B, h, d_k, T) \to (B, h, T,
  T)$

#### Exemplos resolvidos

**Exemplo 1:** Qual a forma e o número de elementos de um lote de 16
imagens RGB de $224 \times 224$?

Forma $(16, 3, 224, 224)$; elementos: $16 \cdot 3 \cdot 224 \cdot 224 =
2.408.448$.

**Exemplo 2:** Some o vetor de viés $\mathbf{b} = (10, 20, 30)$ a cada
linha de $\mathbf{X} = \begin{pmatrix} 1 & 2 & 3 \\ 4 & 5 & 6
\end{pmatrix}$ por *broadcasting*.

Formas $(2, 3)$ e $(3)$ são compatíveis pela direita:

$$
\mathbf{X} + \mathbf{b} = \begin{pmatrix} 11 & 22 & 33 \\ 14 & 25 & 36
\end{pmatrix}
$$

**Exemplo 3:** Qual a forma resultante de somar tensores de formas $(8, 1,
5)$ e $(4, 1)$?

Alinhando pela direita: $(8, 1, 5)$ e $(\cdot, 4, 1)$. Eixo a eixo:
$5$ com $1 \to 5$; $1$ com $4 \to 4$; $8$ com ausente $\to 8$. Resultado:
$(8, 4, 5)$.

**Exemplo 4:** Num Transformer com $B = 2$, $T = 10$, $d = 512$ e $h = 8$
cabeças, acompanhe as formas de $\mathbf{Q}$ até os *scores*.

$(2, 10, 512) \to (2, 10, 8, 64) \to (2, 8, 10, 64)$. Os *scores*
$\mathbf{Q}\mathbf{K}^\top$ têm forma $(2, 8, 10, 64) \times (2, 8, 64, 10)
\to (2, 8, 10, 10)$.

**Exemplo 5:** Para $\mathbf{X} = \begin{pmatrix} 1 & 2 \\ 3 & 4 \\ 5 & 6
\end{pmatrix}$, calcule a soma no eixo 0, a soma no eixo 1 e a média no
eixo 1.

- Eixo 0 (soma das linhas, por coluna): $(9, 12)$
- Eixo 1 (soma de cada linha): $(3, 7, 11)$
- Média no eixo 1: $(1,5;\ 3,5;\ 5,5)$ (é o que a LayerNorm calcula por
  *token*)

#### Exercícios de fixação

1. Dê a ordem de: um escalar, um vetor, uma matriz e um tensor $(B, T, d)$.
2. Quantos elementos tem um tensor de forma $(4, 128, 768)$?
3. Quantos bytes ocupa esse tensor em fp16?
4. Qual a forma de $(3, 1) + (1, 4)$? Calcule
   $\begin{pmatrix} 1 \\ 2 \\ 3 \end{pmatrix} + \begin{pmatrix} 10 & 20 &
   30 & 40 \end{pmatrix}$.
5. A soma de formas $(3, 4)$ e $(3)$ é válida? E $(3, 4)$ com $(4)$?
6. Qual a forma de $(B, h, T, d_k) \times (B, h, d_k, T)$?
7. Remodele o vetor $(1, 2, 3, 4, 5, 6)$ para as formas $(2, 3)$ e
   $(3, 2)$.
8. O que calcula `ij,ij->`? Aplique a $\begin{pmatrix} 1 & 2 \\ 3 & 4
   \end{pmatrix}$ e $\mathbf{I}_2$.
9. Quanta memória ocupa o tensor de *scores* de atenção com $B = 1$,
   $h = 32$ e $T = 4096$ em fp16?
10. Qual a forma de um tensor $(2, 3, 4)$ após transpor os dois últimos
    eixos?

#### Gabarito

1. $0$, $1$, $2$ e $3$
2. $4 \cdot 128 \cdot 768 = 393.216$
3. $786.432$ bytes $= 768$ KiB
4. $(3, 4)$: $\begin{pmatrix} 11 & 21 & 31 & 41 \\ 12 & 22 & 32 & 42 \\ 13 &
   23 & 33 & 43 \end{pmatrix}$
5. Não ($4 \ne 3$ no último eixo); sim, resulta em $(3, 4)$
6. $(B, h, T, T)$
7. $\begin{pmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{pmatrix}$ e
   $\begin{pmatrix} 1 & 2 \\ 3 & 4 \\ 5 & 6 \end{pmatrix}$
8. $\sum_{i,j} A_{ij}B_{ij}$ (produto interno de Frobenius): $1 + 4 = 5$
9. $32 \cdot 4096^2 \cdot 2 = 1.073.741.824$ bytes $= 1$ GiB (cresce com
   $T^2$!)
10. $(2, 4, 3)$

---

## Parte III — Cálculo

### 11. Limites e continuidade

#### Descrição

O **limite** descreve o comportamento de uma função quando a entrada se
aproxima de um valor. É a base da derivada (e, portanto, do treinamento por
gradiente). Em IA, limites explicam a **saturação** da sigmoide (gradiente
quase zero para entradas grandes), o efeito da **temperatura** na softmax e
por que a ReLU é contínua mas não derivável em zero.

#### Definições

- **Limite**: $\lim_{x \to a} f(x) = L$ se, para todo $\varepsilon > 0$,
  existe $\delta > 0$ tal que

$$
0 < |x - a| < \delta \Rightarrow |f(x) - L| < \varepsilon
$$

- **Limites laterais**: $\lim_{x \to a^-}$ (pela esquerda) e
  $\lim_{x \to a^+}$ (pela direita). O limite existe se e só se ambos
  existem e são iguais
- **Limite no infinito**: $\lim_{x \to \infty} f(x) = L$ se $f(x)$ fica tão
  perto de $L$ quanto se queira para $x$ suficientemente grande
- **Continuidade** em $a$: $f(a)$ existe, o limite existe e
  $\lim_{x \to a} f(x) = f(a)$
- **Formas indeterminadas**: $\frac{0}{0}$, $\frac{\infty}{\infty}$,
  $0 \cdot \infty$, $\infty - \infty$, $1^\infty$, $0^0$, $\infty^0$

#### Fórmulas

- Limites notáveis:

$$
\lim_{x \to 0}\frac{\sin x}{x} = 1, \qquad \lim_{x \to 0}\frac{e^x - 1}{x}
= 1, \qquad \lim_{x \to 0}\frac{\ln(1 + x)}{x} = 1, \qquad \lim_{n \to
\infty}\left(1 + \frac{a}{n}\right)^n = e^a
$$

- Regra de L'Hôpital (formas $\frac{0}{0}$ ou $\frac{\infty}{\infty}$):

$$
\lim_{x \to a}\frac{f(x)}{g(x)} = \lim_{x \to a}\frac{f'(x)}{g'(x)}
$$

- Quociente de polinômios de mesmo grau no infinito: razão dos
  coeficientes líderes
- Limites das ativações: $\lim_{x \to \infty}\sigma(x) = 1$,
  $\lim_{x \to -\infty}\sigma(x) = 0$, $\lim_{x \to \pm\infty}\tanh x =
  \pm 1$

#### Exemplos resolvidos

**Exemplo 1:** Calcule $\lim_{x \to 2}\frac{x^2 - 4}{x - 2}$.

Forma $\frac{0}{0}$. Fatorando: $\frac{(x - 2)(x + 2)}{x - 2} = x + 2 \to
4$.

**Exemplo 2:** Calcule $\lim_{x \to \infty}\sigma(x)$ e
$\lim_{x \to -\infty}\sigma(x)$.

- $x \to \infty$: $e^{-x} \to 0$, logo $\sigma(x) \to \frac{1}{1 + 0} = 1$
- $x \to -\infty$: $e^{-x} \to \infty$, logo $\sigma(x) \to 0$

**Exemplo 3:** Calcule $\lim_{x \to 0}\frac{\sin 3x}{x}$.

$$
\lim_{x \to 0} 3 \cdot \frac{\sin 3x}{3x} = 3 \cdot 1 = 3
$$

**Exemplo 4:** A ReLU é contínua em $0$?

$\lim_{x \to 0^-}\max(0, x) = 0$, $\lim_{x \to 0^+}\max(0, x) = 0$ e
$\text{ReLU}(0) = 0$. Sim, é contínua.

**Exemplo 5:** Com *logits* $(2, 1)$ e temperatura $T$, a probabilidade da
1ª classe é $p(T) = \frac{e^{2/T}}{e^{2/T} + e^{1/T}}$. Calcule
$\lim_{T \to 0^+} p(T)$.

Dividindo por $e^{2/T}$: $p(T) = \frac{1}{1 + e^{-1/T}}$. Quando $T \to
0^+$, $-1/T \to -\infty$ e $e^{-1/T} \to 0$, logo $p \to 1$: a softmax vira
um $\arg\max$ (decodificação gulosa).

#### Exercícios de fixação

1. Calcule $\lim_{x \to 3}\frac{x^2 - 9}{x - 3}$.
2. Calcule $\lim_{x \to \infty}\frac{3x^2 + 1}{x^2 - 5}$.
3. Calcule $\lim_{x \to 0}\frac{e^x - 1}{x}$ por L'Hôpital.
4. Calcule $\lim_{x \to \infty}\left(1 + \frac{2}{x}\right)^x$.
5. Calcule $\lim_{x \to \infty}\tanh x$.
6. A função $f(x) = x^2$ para $x < 1$ e $f(x) = 2x - 1$ para $x \ge 1$ é
   contínua em $x = 1$?
7. Calcule $\lim_{x \to 0}\frac{\ln(1 + x)}{x}$.
8. Calcule $\lim_{x \to 0^+} x\ln x$.
9. A função degrau $H(x) = \mathbb{1}[x \ge 0]$ é contínua em $0$? Por que
   ela não serve como ativação treinada por gradiente?
10. Com *logits* $(2, 1)$, calcule $\lim_{T \to \infty}$ das probabilidades
    da softmax com temperatura $T$.

#### Gabarito

1. $x + 3 \to 6$
2. $3$
3. $\lim \frac{e^x}{1} = 1$
4. $e^2$
5. $1$
6. Sim: limites laterais $1$ e $1$, e $f(1) = 1$
7. $\lim \frac{1/(1 + x)}{1} = 1$
8. $\lim \frac{\ln x}{1/x} = \lim \frac{1/x}{-1/x^2} = \lim(-x) = 0$
9. Não: $\lim_{x \to 0^-} H = 0 \ne 1 = H(0)$. Sua derivada é zero em todo
   ponto onde existe, então o gradiente não carrega informação
10. $e^{2/T}, e^{1/T} \to 1$: $(0,5;\ 0,5)$, distribuição uniforme

---

### 12. Derivadas

#### Descrição

A **derivada** mede a taxa de variação instantânea de uma função: quanto a
saída muda quando a entrada muda um pouquinho. Treinar uma rede neural é
ajustar pesos na direção que diminui o erro, e essa direção vem das
derivadas. Conhecer as derivadas das ativações é essencial para entender
o fluxo do gradiente.

#### Definições

- **Derivada** de $f$ em $x$:

$$
f'(x) = \frac{df}{dx} = \lim_{h \to 0}\frac{f(x + h) - f(x)}{h}
$$

- Geometricamente: inclinação da reta tangente ao gráfico em $x$
- $f$ é **derivável** em $x$ se o limite existe. Derivável implica
  contínua, mas não o contrário (ex.: $|x|$ e ReLU em $0$)
- **Subgradiente**: em pontos de "bico" de funções convexas, qualquer
  inclinação entre as derivadas laterais. Na prática,
  $\text{ReLU}'(0) := 0$
- **Ponto crítico**: $f'(x) = 0$. Se $f''(x) > 0$, mínimo local; se
  $f''(x) < 0$, máximo local
- **Derivada numérica** (diferença central), usada para conferir
  gradientes (*gradient checking*):

$$
f'(x) \approx \frac{f(x + h) - f(x - h)}{2h}, \qquad \text{erro } O(h^2)
$$

#### Fórmulas

- Regras:

$$
(c)' = 0, \quad (x^n)' = nx^{n - 1}, \quad (f + g)' = f' + g', \quad (cf)'
= cf'
$$

$$
(fg)' = f'g + fg', \qquad \left(\frac{f}{g}\right)' = \frac{f'g -
fg'}{g^2}, \qquad (f(g(x)))' = f'(g(x))\,g'(x)
$$

- Tabela:

| $f(x)$                | $f'(x)$                                     |
| --------------------- | ------------------------------------------- |
| $e^x$                 | $e^x$                                       |
| $a^x$                 | $a^x \ln a$                                 |
| $\ln x$               | $\frac{1}{x}$                               |
| $\sin x$              | $\cos x$                                    |
| $\cos x$              | $-\sin x$                                   |
| $\sigma(x)$           | $\sigma(x)(1 - \sigma(x))$                  |
| $\tanh x$             | $1 - \tanh^2 x$                             |
| $\text{ReLU}(x)$      | $\mathbb{1}[x > 0]$                         |
| $\text{softplus}(x)$  | $\sigma(x)$                                 |
| $x\,\sigma(x)$ (SiLU) | $\sigma(x) + x\,\sigma(x)(1 - \sigma(x))$   |

#### Exemplos resolvidos

**Exemplo 1:** Derive $f(x) = 3x^4 - 2x + 7$.

$$
f'(x) = 12x^3 - 2
$$

**Exemplo 2:** Derive $f(x) = x^2 e^x$.

Regra do produto: $f'(x) = 2xe^x + x^2e^x = xe^x(2 + x)$.

**Exemplo 3:** Derive $f(x) = \ln(1 + x^2)$.

Regra da cadeia com $u = 1 + x^2$: $f'(x) = \frac{1}{1 + x^2} \cdot 2x =
\frac{2x}{1 + x^2}$.

**Exemplo 4:** Prove que $\sigma'(x) = \sigma(x)(1 - \sigma(x))$ e calcule
$\sigma'(0)$.

$$
\sigma(x) = (1 + e^{-x})^{-1} \Rightarrow \sigma'(x) = -(1 + e^{-x})^{-2}
\cdot (-e^{-x}) = \frac{1}{1 + e^{-x}} \cdot \frac{e^{-x}}{1 + e^{-x}}
$$

O 2º fator é $1 - \sigma(x)$. Em $0$: $0,5 \cdot 0,5 = 0,25$, o **máximo**
da derivada; por isso gradientes encolhem ao passar por muitas sigmoides.

**Exemplo 5:** Estime $f'(2)$ para $f(x) = x^3$ com diferença central e
$h = 0,01$.

$$
\frac{2,01^3 - 1,99^3}{0,02} = \frac{8,120601 - 7,880599}{0,02} =
\frac{0,240002}{0,02} = 12,0001
$$

O valor exato é $3 \cdot 2^2 = 12$.

#### Exercícios de fixação

1. Derive $5x^3 + 2x^2 - x$.
2. Derive $x\ln x$.
3. Derive $e^{3x}$.
4. Derive $\frac{x}{1 + x}$.
5. Derive $\tanh x$ e calcule a derivada em $0$.
6. Mostre que $\frac{d}{dx}\text{softplus}(x) = \sigma(x)$.
7. Calcule $\text{ReLU}'(-2)$ e $\text{ReLU}'(3)$. O que ocorre em $0$?
8. Encontre e classifique os pontos críticos de $f(x) = x^3 - 3x$.
9. Seja $f(w) = \frac{1}{2}(y - wx)^2$. Calcule $f'(w)$ e avalie em $x =
   2$, $y = 5$, $w = 1$.
10. Calcule a derivada da SiLU em $x = 0$.

#### Gabarito

1. $15x^2 + 4x - 1$
2. $\ln x + 1$
3. $3e^{3x}$
4. $\frac{(1 + x) - x}{(1 + x)^2} = \frac{1}{(1 + x)^2}$
5. $1 - \tanh^2 x$; em $0$ vale $1$
6. $\frac{e^x}{1 + e^x} = \frac{1}{1 + e^{-x}} = \sigma(x)$
7. $0$ e $1$. Em $0$ não é derivável (derivadas laterais $0$ e $1$);
   usa-se a convenção $0$
8. $f'(x) = 3x^2 - 3 = 0 \Rightarrow x = \pm 1$; $f''(x) = 6x$: $x = 1$ é
   mínimo local ($f = -2$) e $x = -1$ é máximo local ($f = 2$)
9. $f'(w) = -x(y - wx)$; $-2(5 - 2) = -6$
10. $\sigma(0) + 0 = 0,5$

---

### 13. Derivadas parciais e gradiente

#### Descrição

Uma rede neural tem milhões ou bilhões de parâmetros, e a perda é uma
função de **todos** eles. A **derivada parcial** mede o efeito de mudar um
único parâmetro; o **gradiente** junta todas as parciais num vetor que
aponta para a direção de **maior crescimento** da função. O treinamento
anda na direção oposta: $-\nabla L$.

#### Definições

- **Derivada parcial** de $f(x_1, \ldots, x_n)$ em relação a $x_i$:
  derivada tratando as demais variáveis como constantes

$$
\frac{\partial f}{\partial x_i} = \lim_{h \to 0}\frac{f(\ldots, x_i + h,
\ldots) - f(\ldots, x_i, \ldots)}{h}
$$

- **Gradiente**:

$$
\nabla f(\mathbf{x}) = \left(\frac{\partial f}{\partial x_1}, \ldots,
\frac{\partial f}{\partial x_n}\right)
$$

- **Derivada direcional** na direção unitária $\mathbf{u}$:
  $D_{\mathbf{u}}f = \nabla f \cdot \mathbf{u}$
- **Curva de nível**: $\{\mathbf{x} : f(\mathbf{x}) = c\}$. O gradiente é
  perpendicular às curvas de nível
- **Gradiente em relação a uma matriz**: matriz de mesma forma que
  $\mathbf{W}$ com entradas $\frac{\partial f}{\partial w_{ij}}$

#### Fórmulas

- $D_{\mathbf{u}}f = \|\nabla f\|\cos\theta$: máxima quando $\mathbf{u}$
  aponta na direção de $\nabla f$, mínima na direção oposta
- Gradientes úteis (com $\mathbf{A}$ constante):

$$
\nabla_{\mathbf{x}}(\mathbf{a}^\top\mathbf{x}) = \mathbf{a}, \qquad
\nabla_{\mathbf{x}}\|\mathbf{x}\|^2 = 2\mathbf{x}, \qquad
\nabla_{\mathbf{x}}(\mathbf{x}^\top\mathbf{A}\mathbf{x}) = (\mathbf{A} +
\mathbf{A}^\top)\mathbf{x}
$$

- Erro quadrático médio:

$$
\nabla_{\mathbf{w}}\frac{1}{n}\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2 =
\frac{2}{n}\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})
$$

- Forma bilinear:

$$
\frac{\partial(\mathbf{a}^\top\mathbf{W}\mathbf{b})}{\partial\mathbf{W}} =
\mathbf{a}\mathbf{b}^\top
$$

#### Exemplos resolvidos

**Exemplo 1:** Calcule as parciais de $f(x, y) = x^2y + 3y$.

$$
\frac{\partial f}{\partial x} = 2xy, \qquad \frac{\partial f}{\partial y} =
x^2 + 3
$$

**Exemplo 2:** Calcule $\nabla f(1, 2)$ para $f(x, y) = x^2 + y^2$ e sua
norma.

$\nabla f = (2x, 2y) = (2, 4)$; $\|\nabla f\| = \sqrt{20} \approx 4,47$.

**Exemplo 3:** Calcule a derivada direcional de $f(x, y) = x^2 + 3xy$ em
$(1, 1)$ na direção de $(3, 4)$.

$\nabla f = (2x + 3y, 3x) = (5, 3)$; $\mathbf{u} = (0,6;\ 0,8)$:

$$
D_{\mathbf{u}}f = 5 \cdot 0,6 + 3 \cdot 0,8 = 5,4
$$

**Exemplo 4:** Para regressão linear com $\mathbf{X} = \begin{pmatrix} 1 &
1 \\ 1 & 2 \end{pmatrix}$ (1ª coluna para o viés), $\mathbf{y} = (1, 3)$ e
$\mathbf{w} = (0, 0)$, calcule o gradiente do erro quadrático médio.

$\mathbf{X}\mathbf{w} - \mathbf{y} = (-1, -3)$;
$\mathbf{X}^\top(-1, -3) = (-4, -7)$; com $n = 2$:

$$
\nabla = \frac{2}{2}(-4, -7) = (-4, -7)
$$

Para descer, aumentamos os dois pesos.

**Exemplo 5:** Calcule $\nabla(\mathbf{x}^\top\mathbf{A}\mathbf{x})$ com
$\mathbf{A} = \begin{pmatrix} 2 & 1 \\ 1 & 3 \end{pmatrix}$ em $\mathbf{x} =
(1, -1)$.

$\mathbf{A}$ é simétrica, então $\nabla = 2\mathbf{A}\mathbf{x} = 2(2 - 1,
1 - 3) = (2, -4)$.

#### Exercícios de fixação

1. Calcule as parciais de $f(x, y) = 3x^2y^3$.
2. Calcule as parciais de $f(x, y) = e^{xy}$.
3. Calcule $\nabla f(1, 1, 1)$ para $f = x^2 + 2y^2 + 3z^2$.
4. Dê a direção unitária de maior decréscimo de $f = x^2 + y^2$ em $(3, 4)$.
5. Calcule $\nabla_{\mathbf{x}}(\mathbf{a}^\top\mathbf{x})$ com
   $\mathbf{a} = (1, -2, 3)$.
6. Calcule $\nabla\|\mathbf{x}\|^2$ em $\mathbf{x} = (1, 2, 3)$.
7. Calcule a derivada direcional de $f = xy$ em $(2, 3)$ na direção
   $(1, 0)$.
8. Para $f(\mathbf{w}) = (w_1x_1 + w_2x_2 - y)^2$ com $\mathbf{x} = (1, 2)$,
   $y = 1$ e $\mathbf{w} = (1, 1)$, calcule $\nabla f$.
9. Calcule $\frac{\partial(\mathbf{a}^\top\mathbf{W}\mathbf{b})}{\partial
   \mathbf{W}}$ para $\mathbf{a} = (1, 2)$ e $\mathbf{b} = (3, 4)$.
10. Verifique que o gradiente de $f = x^2 + y^2$ em $(3, 4)$ é perpendicular
    à curva de nível que passa por esse ponto.

#### Gabarito

1. $f_x = 6xy^3$, $f_y = 9x^2y^2$
2. $f_x = ye^{xy}$, $f_y = xe^{xy}$
3. $(2, 4, 6)$
4. $-\frac{(6, 8)}{10} = (-0,6;\ -0,8)$
5. $(1, -2, 3)$
6. $(2, 4, 6)$
7. $f_x = y = 3$
8. Resíduo $r = 1 + 2 - 1 = 2$; $\nabla f = 2r\mathbf{x} = (4, 8)$
9. $\mathbf{a}\mathbf{b}^\top = \begin{pmatrix} 3 & 4 \\ 6 & 8
   \end{pmatrix}$
10. A curva é o círculo de raio 5, com tangente $(-4, 3)$ em $(3, 4)$;
    $\nabla f = (6, 8)$ e $(6, 8) \cdot (-4, 3) = 0$

---

### 14. Regra da cadeia e Jacobiana

#### Descrição

Uma rede neural é uma **composição** de funções, e a derivada de uma
composição é dada pela **regra da cadeia**. Quando as funções levam vetores
em vetores, as derivadas formam uma matriz, a **Jacobiana**, e a regra da
cadeia vira **produto de Jacobianas**. O *backpropagation* é exatamente a
regra da cadeia aplicada de trás para frente, de forma eficiente.

#### Definições

- **Regra da cadeia (uma variável)**: se $y = g(x)$ e $z = f(y)$, então

$$
\frac{dz}{dx} = \frac{dz}{dy}\frac{dy}{dx}
$$

- **Regra da cadeia (várias variáveis)**: se $z$ depende de $y_1, \ldots,
  y_m$ e cada $y_j$ depende de $x_i$:

$$
\frac{\partial z}{\partial x_i} = \sum_{j = 1}^{m}\frac{\partial
z}{\partial y_j}\frac{\partial y_j}{\partial x_i}
$$

- **Jacobiana** de $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$: matriz $m
  \times n$

$$
\mathbf{J}_{ij} = \frac{\partial f_i}{\partial x_j}
$$

- **Grafo computacional**: representação de uma expressão como nós
  (operações) e arestas (valores), sobre o qual se aplica a regra da cadeia

#### Fórmulas

- Composição: $\mathbf{J}_{\mathbf{f} \circ \mathbf{g}}(\mathbf{x}) =
  \mathbf{J}_{\mathbf{f}}(\mathbf{g}(\mathbf{x}))\,
  \mathbf{J}_{\mathbf{g}}(\mathbf{x})$
- Produto vetor-Jacobiana (o passo do *backprop*): se $\mathbf{y} =
  \mathbf{g}(\mathbf{x})$ e $L$ é escalar,

$$
\nabla_{\mathbf{x}}L = \mathbf{J}_{\mathbf{g}}^\top\,\nabla_{\mathbf{y}}L
$$

- Jacobianas notáveis:
  - Linear $\mathbf{y} = \mathbf{W}\mathbf{x}$: $\mathbf{J} = \mathbf{W}$;
    e $\nabla_{\mathbf{W}}L = (\nabla_{\mathbf{y}}L)\,\mathbf{x}^\top$
  - Elemento a elemento $\mathbf{y} = \phi(\mathbf{x})$: $\mathbf{J} =
    \text{diag}(\phi'(\mathbf{x}))$
  - Softmax $\mathbf{s} = \text{softmax}(\mathbf{z})$:

$$
\frac{\partial s_i}{\partial z_j} = s_i(\mathbb{1}[i = j] - s_j), \qquad
\mathbf{J} = \text{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top
$$

#### Exemplos resolvidos

**Exemplo 1:** Derive $\sin(x^2)$.

$$
\cos(x^2) \cdot 2x
$$

**Exemplo 2:** Seja $z = x^2y$ com $x = t^2$ e $y = 3t$. Calcule
$\frac{dz}{dt}$.

$$
\frac{dz}{dt} = \frac{\partial z}{\partial x}\frac{dx}{dt} + \frac{\partial
z}{\partial y}\frac{dy}{dt} = 2xy \cdot 2t + x^2 \cdot 3 = 12t^4 + 3t^4 =
15t^4
$$

Conferindo: $z = t^4 \cdot 3t = 3t^5$, e $(3t^5)' = 15t^4$.

**Exemplo 3:** Calcule a Jacobiana de $\mathbf{f}(x, y) = (x^2y,\ x + \sin
y)$ em $(1, 0)$.

$$
\mathbf{J} = \begin{pmatrix} 2xy & x^2 \\ 1 & \cos y \end{pmatrix} =
\begin{pmatrix} 0 & 1 \\ 1 & 1 \end{pmatrix}
$$

**Exemplo 4:** Calcule a Jacobiana da softmax em $\mathbf{s} = (0,7;\ 0,2;\
0,1)$.

$$
\mathbf{J} = \begin{pmatrix} 0,21 & -0,14 & -0,07 \\ -0,14 & 0,16 & -0,02 \\
-0,07 & -0,02 & 0,09 \end{pmatrix}
$$

Cada linha soma zero, porque $\sum_i s_i = 1$ é constante.

**Exemplo 5:** Seja $L = \frac{1}{2}\|\mathbf{y}\|^2$ com $\mathbf{y} =
\mathbf{W}\mathbf{x}$, $\mathbf{W} = \begin{pmatrix} 1 & 2 \\ 0 & 1
\end{pmatrix}$ e $\mathbf{x} = (1, 1)$. Calcule $\nabla_{\mathbf{x}}L$ e
$\nabla_{\mathbf{W}}L$.

- $\mathbf{y} = (3, 1)$ e $\nabla_{\mathbf{y}}L = \mathbf{y} = (3, 1)$
- $\nabla_{\mathbf{x}}L = \mathbf{W}^\top(3, 1) = (3, 6 + 1) = (3, 7)$
- $\nabla_{\mathbf{W}}L = (3, 1)^\top(1, 1) = \begin{pmatrix} 3 & 3 \\ 1 &
  1 \end{pmatrix}$

#### Exercícios de fixação

1. Derive $e^{-x^2/2}$.
2. Calcule $\frac{\partial}{\partial w}\sigma(wx + b)$.
3. Derive $\ln\sigma(x)$.
4. Seja $z = xy$ com $x = \cos t$ e $y = \sin t$. Calcule
   $\frac{dz}{dt}$.
5. Calcule a Jacobiana de $(x + y,\ xy)$ em $(2, 3)$.
6. Qual a Jacobiana de $\mathbf{y} = \mathbf{W}\mathbf{x}$ com $\mathbf{W}
   \in \mathbb{R}^{3 \times 2}$? Qual sua forma?
7. Calcule a Jacobiana da ReLU elemento a elemento em $(-1, 2, 3)$.
8. Calcule a Jacobiana da softmax em $\mathbf{s} = (0,5;\ 0,5)$.
9. Seja $f(u) = u^2$ com $u = 3x + 2y$. Calcule $\nabla_{(x, y)}f$ em
   $(1, 1)$.
10. Seja $L = (y - t)^2$ com $y = w_2\,\text{ReLU}(w_1x)$, $x = 2$,
    $w_1 = 1,5$, $w_2 = -1$ e $t = 1$. Calcule $\frac{\partial L}{\partial
    w_2}$ e $\frac{\partial L}{\partial w_1}$.

#### Gabarito

1. $-xe^{-x^2/2}$
2. $\sigma(wx + b)(1 - \sigma(wx + b))\,x$
3. $\frac{\sigma(1 - \sigma)}{\sigma} = 1 - \sigma(x)$
4. $-\sin^2 t + \cos^2 t = \cos 2t$
5. $\begin{pmatrix} 1 & 1 \\ y & x \end{pmatrix} = \begin{pmatrix} 1 & 1 \\
   3 & 2 \end{pmatrix}$
6. A própria $\mathbf{W}$, de forma $3 \times 2$
7. $\text{diag}(0, 1, 1)$
8. $\begin{pmatrix} 0,25 & -0,25 \\ -0,25 & 0,25 \end{pmatrix}$
9. $u = 5$: $2u(3, 2) = (30, 20)$
10. $h = 3$, $y = -3$, $\frac{\partial L}{\partial y} = 2(-3 - 1) = -8$;
    $\frac{\partial L}{\partial w_2} = -8 \cdot 3 = -24$;
    $\frac{\partial L}{\partial h} = -8 \cdot (-1) = 8$;
    $\frac{\partial L}{\partial w_1} = 8 \cdot 1 \cdot 2 = 16$

---

### 15. Hessiana e série de Taylor

#### Descrição

O gradiente diz para onde a função sobe; a **Hessiana** (matriz das
segundas derivadas) diz **como ela se curva**. A **série de Taylor**
aproxima uma função por um polinômio perto de um ponto: a aproximação de
1ª ordem justifica o gradiente descendente, e a de 2ª ordem explica a
escolha da taxa de aprendizado, o método de Newton e os pontos de sela que
aparecem no treinamento de redes profundas.

#### Definições

- **Hessiana** de $f: \mathbb{R}^n \to \mathbb{R}$:

$$
\mathbf{H}_{ij} = \frac{\partial^2 f}{\partial x_i\,\partial x_j}
$$

  Se as segundas derivadas são contínuas, $\mathbf{H}$ é simétrica
  (teorema de Schwarz)

- **Série de Taylor** em torno de $a$:

$$
f(x) = \sum_{k = 0}^{\infty}\frac{f^{(k)}(a)}{k!}(x - a)^k
$$

- Classificação de um ponto crítico ($\nabla f = \mathbf{0}$):
  - $\mathbf{H}$ positiva definida: **mínimo local**
  - $\mathbf{H}$ negativa definida: **máximo local**
  - $\mathbf{H}$ indefinida (autovalores de sinais opostos): **ponto de
    sela**
- **Número de condição**: $\kappa = \lambda_{\max}/\lambda_{\min}$ da
  Hessiana. Valores grandes indicam vales estreitos, difíceis para o
  gradiente descendente

#### Fórmulas

- Aproximações de Taylor multivariadas:

$$
f(\mathbf{x} + \boldsymbol{\delta}) \approx f(\mathbf{x}) + \nabla
f(\mathbf{x})^\top\boldsymbol{\delta} +
\frac{1}{2}\boldsymbol{\delta}^\top\mathbf{H}(\mathbf{x})\boldsymbol{\delta}
$$

- Séries clássicas (em torno de $0$):

$$
e^x = 1 + x + \frac{x^2}{2!} + \frac{x^3}{3!} + \cdots, \qquad \ln(1 + x) =
x - \frac{x^2}{2} + \frac{x^3}{3} - \cdots \ (|x| < 1)
$$

- Método de Newton:

$$
\mathbf{x}_{k + 1} = \mathbf{x}_k - \mathbf{H}^{-1}\nabla f(\mathbf{x}_k)
\qquad \left(\text{1D: } x_{k + 1} = x_k -
\frac{f'(x_k)}{f''(x_k)}\right)
$$

- Estabilidade do gradiente descendente numa quadrática com curvatura
  máxima $\lambda_{\max}$: é preciso $0 < \eta < \frac{2}{\lambda_{\max}}$

#### Exemplos resolvidos

**Exemplo 1:** Aproxime $e^{0,1}$ pela série de Taylor de ordem 3.

$$
1 + 0,1 + \frac{0,01}{2} + \frac{0,001}{6} = 1,105167
$$

O valor exato é $1,105171$.

**Exemplo 2:** Calcule a Hessiana de $f(x, y) = x^3 + 2xy + y^2$.

$f_x = 3x^2 + 2y$, $f_y = 2x + 2y$:

$$
\mathbf{H} = \begin{pmatrix} 6x & 2 \\ 2 & 2 \end{pmatrix}
$$

**Exemplo 3:** Classifique o ponto crítico de $f(x, y) = x^2 - y^2$.

$\nabla f = (2x, -2y) = \mathbf{0}$ em $(0, 0)$. $\mathbf{H} =
\text{diag}(2, -2)$ tem autovalores de sinais opostos: **ponto de sela**
(sobe em $x$, desce em $y$).

**Exemplo 4:** Encontre e classifique o ponto crítico de $f(x, y) = x^2 +
xy + y^2 - 3x$.

$\nabla f = (2x + y - 3,\ x + 2y) = \mathbf{0} \Rightarrow x = -2y$, $-4y +
y = 3 \Rightarrow y = -1$, $x = 2$. $\mathbf{H} = \begin{pmatrix} 2 & 1 \\
1 & 2 \end{pmatrix}$ tem autovalores $3$ e $1$: **mínimo**, com $f(2, -1) =
4 - 2 + 1 - 6 = -3$.

**Exemplo 5:** Aplique dois passos de Newton a $f(x) = x^2 - \ln x$ a partir
de $x_0 = 1$.

$f'(x) = 2x - \frac{1}{x}$ e $f''(x) = 2 + \frac{1}{x^2}$.

- $x_1 = 1 - \frac{1}{3} = 0,6667$
- $f'(0,6667) = -0,1667$, $f''(0,6667) = 4,25$: $x_2 = 0,6667 + 0,0392 =
  0,7059$

O mínimo exato é $\frac{1}{\sqrt{2}} \approx 0,7071$.

#### Exercícios de fixação

1. Escreva a aproximação de 2ª ordem de $\ln(1 + x)$ em torno de $0$ e
   avalie em $x = 0,1$.
2. Escreva a aproximação de 1ª ordem de $\sigma(x)$ em torno de $0$.
3. Calcule a Hessiana de $f(x, y) = x^2y + y^3$.
4. Qual a Hessiana de $f(\mathbf{x}) = \frac{1}{2}\mathbf{x}^\top\mathbf{A}
   \mathbf{x}$, com $\mathbf{A}$ simétrica?
5. Classifique o ponto crítico de $f = 3x^2 + 2y^2$.
6. Classifique o ponto crítico de $f = xy$.
7. Qual o número de condição da Hessiana de $f(\mathbf{w}) = \frac{1}{2}
   \mathbf{w}^\top\text{diag}(10;\ 0,1)\mathbf{w}$?
8. No gradiente descendente sobre $f(w) = \frac{1}{2}\lambda w^2$, a
   atualização é $w \leftarrow (1 - \eta\lambda)w$. Para quais $\eta$ o
   método converge? E com $\lambda = 10$?
9. Aplique um passo de Newton a $f(x) = x^4 - 3x^2 + 2$ a partir de
   $x_0 = 2$.
10. Aproxime $f(1,1;\ 1,9)$ para $f = x^2y$ usando Taylor de 2ª ordem em
    torno de $(1, 2)$ e compare com o valor exato.

#### Gabarito

1. $x - \frac{x^2}{2}$; $0,1 - 0,005 = 0,095$ (exato: $0,09531$)
2. $\sigma(x) \approx 0,5 + \frac{x}{4}$
3. $\begin{pmatrix} 2y & 2x \\ 2x & 6y \end{pmatrix}$
4. $\mathbf{A}$
5. $\mathbf{H} = \text{diag}(6, 4)$, PD: mínimo
6. $\mathbf{H} = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}$, autovalores
   $\pm 1$: ponto de sela
7. $\kappa = \frac{10}{0,1} = 100$
8. $|1 - \eta\lambda| < 1 \iff 0 < \eta < \frac{2}{\lambda}$; com
   $\lambda = 10$, $\eta < 0,2$
9. $f'(2) = 32 - 12 = 20$, $f''(2) = 48 - 6 = 42$: $x_1 = 2 - \frac{20}{42}
   \approx 1,5238$
10. $f = 2$, $\nabla f = (4, 1)$, $\boldsymbol{\delta} = (0,1;\ -0,1)$,
    $\mathbf{H} = \begin{pmatrix} 4 & 2 \\ 2 & 0 \end{pmatrix}$:
    $2 + 0,3 + \frac{1}{2}(0,04 - 0,04) = 2,3$. Exato: $1,21 \cdot 1,9 =
    2,299$

---

### 16. Integrais

#### Descrição

A **integral** soma infinitas contribuições infinitesimais: área sob uma
curva, probabilidade acumulada, valor esperado. Em IA, integrais aparecem
sempre que há variáveis contínuas: densidades de probabilidade (que devem
integrar 1), esperanças, constantes de normalização, VAEs e modelos de
difusão. Quando não podem ser calculadas, são **estimadas por Monte Carlo**.

#### Definições

- **Primitiva** (antiderivada) de $f$: função $F$ com $F' = f$. Notação:
  $\int f(x)\,dx = F(x) + C$
- **Integral definida** (soma de Riemann):

$$
\int_a^b f(x)\,dx = \lim_{n \to \infty}\sum_{i = 1}^{n} f(x_i^*)\,\Delta x,
\qquad \Delta x = \frac{b - a}{n}
$$

- **Integral imprópria**: com limite infinito, $\int_a^\infty f(x)\,dx =
  \lim_{b \to \infty}\int_a^b f(x)\,dx$
- **Integral dupla**: $\iint_R f(x, y)\,dA$, calculada como integrais
  iteradas (teorema de Fubini)
- **Estimativa de Monte Carlo**: se $X \sim p$, então
  $\mathbb{E}[g(X)] = \int g(x)p(x)\,dx \approx \frac{1}{N}\sum_{i = 1}^{N}
  g(x_i)$, com $x_i$ amostrados de $p$

#### Fórmulas

- Teorema Fundamental do Cálculo:

$$
\int_a^b f(x)\,dx = F(b) - F(a)
$$

- Primitivas básicas:

$$
\int x^n\,dx = \frac{x^{n + 1}}{n + 1} + C \ (n \ne -1), \quad \int
\frac{1}{x}\,dx = \ln|x| + C, \quad \int e^{ax}\,dx = \frac{e^{ax}}{a} + C
$$

- Substituição: $\int f(g(x))\,g'(x)\,dx = \int f(u)\,du$, com $u = g(x)$
- Por partes:

$$
\int u\,dv = uv - \int v\,du
$$

- Integral gaussiana:

$$
\int_{-\infty}^{\infty} e^{-x^2}\,dx = \sqrt{\pi}
$$

#### Exemplos resolvidos

**Exemplo 1:** Calcule $\int_0^2 (3x^2 + 1)\,dx$.

$$
\left[x^3 + x\right]_0^2 = 8 + 2 = 10
$$

**Exemplo 2:** Calcule $\int_0^1 2xe^{x^2}\,dx$.

Com $u = x^2$, $du = 2x\,dx$, e os limites viram $0$ e $1$:

$$
\int_0^1 e^u\,du = e - 1 \approx 1,7183
$$

**Exemplo 3:** Calcule $\int_0^1 xe^x\,dx$.

Por partes com $u = x$, $dv = e^x\,dx$:

$$
\left[xe^x\right]_0^1 - \int_0^1 e^x\,dx = e - (e - 1) = 1
$$

**Exemplo 4:** Mostre que $f(x) = \lambda e^{-\lambda x}$ ($x \ge 0$) é uma
densidade e calcule sua média.

$$
\int_0^\infty \lambda e^{-\lambda x}\,dx = \left[-e^{-\lambda
x}\right]_0^\infty = 0 - (-1) = 1
$$

Por partes: $\int_0^\infty x\lambda e^{-\lambda x}\,dx = \left[-xe^{-\lambda
x}\right]_0^\infty + \int_0^\infty e^{-\lambda x}\,dx = 0 +
\frac{1}{\lambda}$.

**Exemplo 5:** Estime $\int_0^1 x^2\,dx$ por Monte Carlo com as amostras
uniformes $0,1$; $0,4$; $0,7$; $0,9$.

$$
\frac{0,01 + 0,16 + 0,49 + 0,81}{4} = \frac{1,47}{4} = 0,3675
$$

O valor exato é $\frac{1}{3} \approx 0,3333$; o erro diminui como
$\frac{1}{\sqrt{N}}$.

#### Exercícios de fixação

1. Calcule $\int_1^3 2x\,dx$.
2. Calcule $\int_0^1 e^x\,dx$.
3. Calcule $\int_1^e \frac{1}{x}\,dx$.
4. Calcule $\int_0^\pi \sin x\,dx$.
5. Encontre $c$ para que $f(x) = cx^2$ em $[0, 3]$ seja uma densidade.
6. Calcule $\int_0^1 x(1 - x)\,dx$.
7. Calcule $\int_0^\infty e^{-2x}\,dx$.
8. Use a integral gaussiana para calcular $\int_{-\infty}^{\infty}
   e^{-x^2/2}\,dx$.
9. Calcule $\int_0^1 x\ln x\,dx$.
10. Calcule $\int_0^1\int_0^2 xy\,dy\,dx$.

#### Gabarito

1. $[x^2]_1^3 = 9 - 1 = 8$
2. $e - 1$
3. $\ln e - \ln 1 = 1$
4. $[-\cos x]_0^\pi = 1 + 1 = 2$
5. $c \cdot \frac{27}{3} = 9c = 1 \Rightarrow c = \frac{1}{9}$
6. $\frac{1}{2} - \frac{1}{3} = \frac{1}{6}$
7. $\frac{1}{2}$
8. Com $x = \sqrt{2}u$, $dx = \sqrt{2}\,du$: $\sqrt{2}\sqrt{\pi} =
   \sqrt{2\pi}$
9. Por partes ($u = \ln x$, $dv = x\,dx$): $\left[\frac{x^2}{2}\ln
   x\right]_0^1 - \int_0^1\frac{x}{2}\,dx = 0 - \frac{1}{4} = -\frac{1}{4}$
10. $\int_0^1 x \cdot 2\,dx = 1$

---

## Parte IV — Probabilidade e Estatística

### 17. Probabilidade, condicional e Bayes

#### Descrição

Modelos de IA lidam com **incerteza**: um classificador não "sabe" a
resposta, ele atribui probabilidades. Um LLM é, literalmente, um modelo de
probabilidade sobre sequências de *tokens*, construído com a **regra do
produto**: a probabilidade de um texto é o produto das probabilidades de
cada *token* dado o que veio antes. O **teorema de Bayes** é a regra para
atualizar crenças com evidências.

#### Definições

- **Espaço amostral** $\Omega$: conjunto de todos os resultados possíveis
- **Evento**: subconjunto $A \subseteq \Omega$
- **Axiomas de Kolmogorov**: $P(A) \ge 0$; $P(\Omega) = 1$; se $A_1, A_2,
  \ldots$ são disjuntos, $P(\bigcup A_i) = \sum P(A_i)$
- **Probabilidade condicional** ($P(B) > 0$):

$$
P(A \mid B) = \frac{P(A \cap B)}{P(B)}
$$

- **Independência**: $P(A \cap B) = P(A)P(B)$, equivalente a $P(A \mid B)
  = P(A)$
- **Partição**: eventos $B_1, \ldots, B_k$ disjuntos cuja união é $\Omega$
- **Prior** $P(H)$, **verossimilhança** $P(E \mid H)$, **evidência**
  $P(E)$ e **posterior** $P(H \mid E)$

#### Fórmulas

- Complemento e união:

$$
P(A^c) = 1 - P(A), \qquad P(A \cup B) = P(A) + P(B) - P(A \cap B)
$$

- Regra do produto (cadeia):

$$
P(x_1, x_2, \ldots, x_n) = \prod_{t = 1}^{n} P(x_t \mid x_1, \ldots,
x_{t - 1})
$$

  É assim que um LLM autorregressivo modela texto: $P(\text{texto}) =
  \prod_t P(\text{token}_t \mid \text{tokens anteriores})$

- Probabilidade total:

$$
P(A) = \sum_{i = 1}^{k} P(A \mid B_i)P(B_i)
$$

- Teorema de Bayes:

$$
P(H \mid E) = \frac{P(E \mid H)P(H)}{P(E)} \propto P(E \mid H)P(H)
$$

#### Exemplos resolvidos

**Exemplo 1:** Lança-se um dado. Calcule $P(\text{par} \cup \text{maior que
} 4)$.

$P(\text{par}) = \frac{3}{6}$, $P(> 4) = \frac{2}{6}$, $P(\text{par} \cap >
4) = P(\{6\}) = \frac{1}{6}$:

$$
\frac{3}{6} + \frac{2}{6} - \frac{1}{6} = \frac{4}{6} = \frac{2}{3}
$$

**Exemplo 2:** Lançam-se dois dados. Calcule $P(\text{soma} = 8 \mid
\text{1º dado} = 3)$.

Dado que o 1º é 3, a soma é 8 só se o 2º for 5: $\frac{1}{6}$.

**Exemplo 3:** 20% dos e-mails são *spam*. A palavra "grátis" aparece em 60%
dos *spams* e em 5% dos legítimos. Um e-mail contém "grátis": qual a
probabilidade de ser *spam*?

$$
P(\text{g}) = 0,6 \cdot 0,2 + 0,05 \cdot 0,8 = 0,12 + 0,04 = 0,16, \qquad
P(\text{spam} \mid \text{g}) = \frac{0,12}{0,16} = 0,75
$$

**Exemplo 4:** Uma doença tem prevalência de 1%. O teste tem sensibilidade
99% e especificidade 95%. Se o teste deu positivo, qual a probabilidade de
doença?

$$
P(+) = 0,99 \cdot 0,01 + 0,05 \cdot 0,99 = 0,0099 + 0,0495 = 0,0594,
\qquad P(D \mid +) = \frac{0,0099}{0,0594} \approx 0,167
$$

O *prior* baixo domina: mesmo um bom teste gera muitos falsos positivos.

**Exemplo 5:** Um modelo de linguagem dá $P(\text{o}) = 0,1$,
$P(\text{gato} \mid \text{o}) = 0,05$ e $P(\text{dorme} \mid \text{o gato})
= 0,4$. Calcule $P(\text{o gato dorme})$.

$$
0,1 \cdot 0,05 \cdot 0,4 = 0,002
$$

#### Exercícios de fixação

1. Uma moeda é lançada 3 vezes. Qual a probabilidade de sair ao menos uma
   cara?
2. Com $P(A) = 0,5$, $P(B) = 0,4$ e $P(A \cap B) = 0,2$, calcule
   $P(A \cup B)$. $A$ e $B$ são independentes?
3. Calcule $P(A \mid B)$ se $P(A \cap B) = 0,1$ e $P(B) = 0,4$.
4. Uma urna tem 3 bolas vermelhas e 2 azuis. Retiram-se 2 sem reposição.
   Qual a probabilidade de ambas serem vermelhas?
5. A fábrica A produz 60% das peças (2% defeituosas) e a B, 40% (5%
   defeituosas). Uma peça é defeituosa: qual a probabilidade de ser de A?
6. Num classificador *Naive Bayes* de sentimento, $P(\text{pos}) =
   P(\text{neg}) = 0,5$, $P(\text{ótimo} \mid \text{pos}) = 0,3$,
   $P(\text{ótimo} \mid \text{neg}) = 0,05$ e $P(\text{filme} \mid
   \text{pos}) = P(\text{filme} \mid \text{neg}) = 0,1$. Calcule
   $P(\text{pos} \mid \text{"ótimo filme"})$, supondo independência
   condicional das palavras.
7. Calcule $P(a, b, c)$ se $P(a) = 0,2$, $P(b \mid a) = 0,5$ e $P(c \mid a,
   b) = 0,3$.
8. Mostre que, se $A$ e $B$ são independentes e $P(B) > 0$, então $P(A \mid
   B) = P(A)$.
9. Um modelo de bigramas dá $P(\text{eu}) = 0,05$, $P(\text{gosto} \mid
   \text{eu}) = 0,1$, $P(\text{de} \mid \text{gosto}) = 0,6$ e
   $P(\text{café} \mid \text{de}) = 0,02$. Calcule a probabilidade e a
   log-probabilidade de "eu gosto de café".
10. Mostre que dois eventos disjuntos com probabilidades positivas não
    podem ser independentes.

#### Gabarito

1. $1 - \left(\frac{1}{2}\right)^3 = \frac{7}{8}$
2. $0,5 + 0,4 - 0,2 = 0,7$; sim, pois $0,5 \cdot 0,4 = 0,2$
3. $\frac{0,1}{0,4} = 0,25$
4. $\frac{3}{5} \cdot \frac{2}{4} = 0,3$
5. $P(\text{def}) = 0,012 + 0,020 = 0,032$; $\frac{0,012}{0,032} = 0,375$
6. $\text{pos} \propto 0,5 \cdot 0,3 \cdot 0,1 = 0,015$; $\text{neg}
   \propto 0,5 \cdot 0,05 \cdot 0,1 = 0,0025$; $\frac{0,015}{0,0175}
   \approx 0,857$
7. $0,2 \cdot 0,5 \cdot 0,3 = 0,03$
8. $P(A \mid B) = \frac{P(A)P(B)}{P(B)} = P(A)$
9. $0,05 \cdot 0,1 \cdot 0,6 \cdot 0,02 = 0,00006$; $\ln 0,00006 \approx
   -9,721$
10. $P(A \cap B) = 0 \ne P(A)P(B) > 0$

---

### 18. Variáveis aleatórias, esperança e variância

#### Descrição

Uma **variável aleatória** associa números a resultados aleatórios. A
**esperança** é o valor médio de longo prazo e a **variância** mede a
dispersão. Esses conceitos explicam a perda esperada que minimizamos, o
*dropout*, a inicialização de pesos e o famoso fator $\frac{1}{\sqrt{d_k}}$
da atenção, que existe para controlar a variância dos produtos internos.

#### Definições

- **Variável aleatória (VA)** $X$: função $X: \Omega \to \mathbb{R}$
- **Discreta**: função de probabilidade $p(x) = P(X = x)$, com $\sum_x p(x)
  = 1$
- **Contínua**: densidade $f(x) \ge 0$ com $\int f(x)\,dx = 1$ e $P(a \le X
  \le b) = \int_a^b f(x)\,dx$
- **Função de distribuição acumulada**: $F(x) = P(X \le x)$
- **Esperança**:

$$
\mathbb{E}[X] = \sum_x x\,p(x) \quad \text{ou} \quad \mathbb{E}[X] =
\int x f(x)\,dx
$$

- **Variância**: $\text{Var}(X) = \mathbb{E}[(X - \mathbb{E}[X])^2]$;
  **desvio padrão**: $\sigma = \sqrt{\text{Var}(X)}$
- **Covariância**: $\text{Cov}(X, Y) = \mathbb{E}[(X - \mathbb{E}X)(Y -
  \mathbb{E}Y)]$
- **Correlação**: $\rho = \frac{\text{Cov}(X, Y)}{\sigma_X\sigma_Y} \in
  [-1, 1]$
- **Independência**: $P(X \le x, Y \le y) = P(X \le x)P(Y \le y)$ para
  todos $x, y$

#### Fórmulas

- Linearidade da esperança (sempre vale, mesmo sem independência):

$$
\mathbb{E}[aX + bY + c] = a\mathbb{E}[X] + b\mathbb{E}[Y] + c
$$

- Esperança de função: $\mathbb{E}[g(X)] = \sum_x g(x)p(x)$
- Fórmulas da variância:

$$
\text{Var}(X) = \mathbb{E}[X^2] - (\mathbb{E}[X])^2, \qquad \text{Var}(aX +
b) = a^2\text{Var}(X)
$$

$$
\text{Var}(X + Y) = \text{Var}(X) + \text{Var}(Y) + 2\,\text{Cov}(X, Y)
$$

- Covariância: $\text{Cov}(X, Y) = \mathbb{E}[XY] - \mathbb{E}[X]
  \mathbb{E}[Y]$ (zero se independentes)
- Para $X_1, \ldots, X_n$ i.i.d. com variância $\sigma^2$:

$$
\text{Var}\left(\sum X_i\right) = n\sigma^2, \qquad \text{Var}(\bar{X}) =
\frac{\sigma^2}{n}
$$

- Produto de independentes com média zero: $\text{Var}(XY) =
  \text{Var}(X)\text{Var}(Y)$
- **Lei dos Grandes Números**: $\bar{X}_n \to \mathbb{E}[X]$
- **Teorema Central do Limite**: $\frac{\bar{X}_n - \mu}{\sigma/\sqrt{n}}
  \to N(0, 1)$ em distribuição

#### Exemplos resolvidos

**Exemplo 1:** Calcule a esperança e a variância de um dado honesto.

$$
\mathbb{E}[X] = \frac{1 + \cdots + 6}{6} = 3,5, \qquad \mathbb{E}[X^2] =
\frac{1 + 4 + \cdots + 36}{6} = \frac{91}{6}
$$

$$
\text{Var}(X) = \frac{91}{6} - 3,5^2 = \frac{35}{12} \approx 2,917
$$

**Exemplo 2:** Para o dado, calcule $\mathbb{E}[2X + 3]$ e $\text{Var}(2X +
3)$.

$2 \cdot 3,5 + 3 = 10$ e $4 \cdot \frac{35}{12} \approx 11,667$ (a constante
não altera a variância).

**Exemplo 3:** $X, Y \in \{0, 1\}$ com $P(0, 0) = P(1, 1) = 0,4$ e $P(0, 1)
= P(1, 0) = 0,1$. Calcule $\text{Cov}(X, Y)$ e $\rho$.

$\mathbb{E}[X] = \mathbb{E}[Y] = 0,5$, $\mathbb{E}[XY] = 0,4$:
$\text{Cov} = 0,4 - 0,25 = 0,15$. $\text{Var}(X) = \text{Var}(Y) = 0,25$,
logo $\rho = \frac{0,15}{0,25} = 0,6$.

**Exemplo 4:** Sejam $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{d}$ com
componentes independentes de média 0 e variância 1. Calcule
$\text{Var}(\mathbf{q} \cdot \mathbf{k})$ e explique o fator
$\frac{1}{\sqrt{d}}$ da atenção.

Cada termo $q_ik_i$ tem média 0 e variância $1 \cdot 1 = 1$, e os termos são
independentes:

$$
\text{Var}\left(\sum_{i = 1}^{d} q_ik_i\right) = d
$$

Com $d = 64$, o desvio padrão é 8: *scores* grandes saturam a softmax.
Dividindo por $\sqrt{64} = 8$, a variância volta a 1.

**Exemplo 5:** Calcule a esperança e a variância de $X \sim U[0, 1]$.

$$
\mathbb{E}[X] = \int_0^1 x\,dx = \frac{1}{2}, \qquad \mathbb{E}[X^2] =
\frac{1}{3}, \qquad \text{Var}(X) = \frac{1}{3} - \frac{1}{4} =
\frac{1}{12}
$$

#### Exercícios de fixação

1. $X$ assume $1, 2, 3$ com probabilidades $0,2$; $0,5$; $0,3$. Calcule
   $\mathbb{E}[X]$ e $\text{Var}(X)$.
2. Para o $X$ do exercício 1, calcule $\mathbb{E}[3X - 2]$ e $\text{Var}(3X
   - 2)$.
3. $X$ e $Y$ são independentes com variâncias 4 e 9. Calcule $\text{Var}(X
   + Y)$, $\text{Var}(X - Y)$ e $\text{Var}(2X - Y)$.
4. Qual a variância e o desvio padrão da média de 100 VAs i.i.d. com
   variância 25?
5. Calcule $\text{Cov}(X, Y)$ se $\mathbb{E}[XY] = 10$, $\mathbb{E}[X] = 2$
   e $\mathbb{E}[Y] = 4$.
6. Com $\text{Cov}(X, Y) = 2$, $\text{Var}(X) = 4$ e $\text{Var}(Y) = 9$,
   calcule $\rho$.
7. Para a densidade $f(x) = 2x$ em $[0, 1]$, calcule $\mathbb{E}[X]$ e
   $\text{Var}(X)$.
8. No *dropout* invertido, a saída é $\frac{m\,a}{1 - p}$ com $m \sim
   \text{Bernoulli}(1 - p)$. Mostre que a esperança é $a$.
9. Com $d_k = 128$, qual o desvio padrão de $\mathbf{q} \cdot \mathbf{k}$
   (componentes i.i.d., média 0, variância 1)? E após dividir por
   $\sqrt{d_k}$?
10. $S$ é a soma de 100 VAs i.i.d. com média 1 e variância 4. Use o TCL para
    aproximar $P(S > 140)$.

#### Gabarito

1. $\mathbb{E}[X] = 2,1$; $\mathbb{E}[X^2] = 4,9$; $\text{Var} = 4,9 - 4,41
   = 0,49$
2. $3 \cdot 2,1 - 2 = 4,3$; $9 \cdot 0,49 = 4,41$
3. $13$; $13$; $4 \cdot 4 + 9 = 25$
4. $\frac{25}{100} = 0,25$; desvio $0,5$
5. $10 - 8 = 2$
6. $\frac{2}{2 \cdot 3} = \frac{1}{3}$
7. $\int_0^1 2x^2\,dx = \frac{2}{3}$; $\mathbb{E}[X^2] = \frac{1}{2}$;
   $\text{Var} = \frac{1}{2} - \frac{4}{9} = \frac{1}{18}$
8. $\mathbb{E}\left[\frac{ma}{1 - p}\right] = \frac{a}{1 - p}\mathbb{E}[m]
   = \frac{a}{1 - p}(1 - p) = a$
9. $\sqrt{128} \approx 11,31$; após a escala, $1$
10. $S \approx N(100, 400)$: $P\left(Z > \frac{40}{20}\right) = P(Z > 2)
    \approx 0,0228$

---

### 19. Distribuições importantes

#### Descrição

Algumas distribuições aparecem o tempo todo em IA. A **Bernoulli** modela
saídas binárias; a **categórica** modela a escolha do próximo *token* de um
LLM; a **normal** (gaussiana) modela ruído, inicializa pesos e é a base de
VAEs e modelos de difusão. Conhecer suas fórmulas é saber ler as funções de
perda e os processos de amostragem.

#### Definições

- **Bernoulli**($p$): $X \in \{0, 1\}$, $P(X = 1) = p$
- **Binomial**($n, p$): número de sucessos em $n$ Bernoullis
  independentes
- **Categórica**($\mathbf{p}$): $X \in \{1, \ldots, K\}$ com $P(X = k) =
  p_k$, $\sum p_k = 1$. Codificada como vetor *one-hot*
- **Uniforme**$[a, b]$: densidade constante $\frac{1}{b - a}$
- **Normal** $N(\mu, \sigma^2)$: densidade em forma de sino
- **Normal padrão**: $Z \sim N(0, 1)$, com acumulada $\Phi(z)$
- **Normal multivariada** $N(\boldsymbol{\mu}, \boldsymbol{\Sigma})$: vetor
  com média $\boldsymbol{\mu}$ e matriz de covariância
  $\boldsymbol{\Sigma}$ (simétrica, PD)

#### Fórmulas

| Distribuição        | Probabilidade / densidade                                   | Média       | Variância          |
| ------------------- | ----------------------------------------------------------- | ----------- | ------------------ |
| Bernoulli($p$)      | $p^x(1 - p)^{1 - x}$                                        | $p$         | $p(1 - p)$         |
| Binomial($n, p$)    | $\binom{n}{x}p^x(1 - p)^{n - x}$                            | $np$        | $np(1 - p)$        |
| Categórica          | $\prod_k p_k^{\mathbb{1}[x = k]}$                           | —           | —                  |
| Uniforme$[a, b]$    | $\frac{1}{b - a}$                                           | $\frac{a + b}{2}$ | $\frac{(b - a)^2}{12}$ |
| Normal              | $\frac{1}{\sigma\sqrt{2\pi}}e^{-\frac{(x - \mu)^2}{2\sigma^2}}$ | $\mu$   | $\sigma^2$         |

- Normal multivariada em $\mathbb{R}^d$:

$$
f(\mathbf{x}) = \frac{1}{(2\pi)^{d/2}|\boldsymbol{\Sigma}|^{1/2}}\exp\left(
-\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}
(\mathbf{x} - \boldsymbol{\mu})\right)
$$

- Padronização: $Z = \frac{X - \mu}{\sigma} \sim N(0, 1)$
- Regra 68–95–99,7: $P(|Z| < 1) \approx 0,6827$, $P(|Z| < 2) \approx
  0,9545$, $P(|Z| < 3) \approx 0,9973$
- Truque da reparametrização (VAEs e difusão):

$$
X = \mu + \sigma\varepsilon, \quad \varepsilon \sim N(0, 1) \Rightarrow X
\sim N(\mu, \sigma^2)
$$

- Soma de normais independentes: $N(\mu_1, \sigma_1^2) + N(\mu_2,
  \sigma_2^2) = N(\mu_1 + \mu_2, \sigma_1^2 + \sigma_2^2)$

#### Exemplos resolvidos

**Exemplo 1:** $X \sim \text{Binomial}(10;\ 0,3)$. Calcule $P(X = 2)$.

$$
\binom{10}{2}0,3^2 \cdot 0,7^8 = 45 \cdot 0,09 \cdot 0,05765 \approx 0,2335
$$

**Exemplo 2:** Um LLM prevê o próximo *token* com distribuição categórica
$\mathbf{p} = (0,5;\ 0,3;\ 0,2)$. Qual a probabilidade de amostrar o
*token* 2 em duas gerações independentes? Qual a esperança do vetor
*one-hot*?

$0,3^2 = 0,09$. A esperança do *one-hot* é o próprio $\mathbf{p}$, pois
$\mathbb{E}[\mathbb{1}[X = k]] = p_k$.

**Exemplo 3:** $X \sim N(100, 15^2)$. Calcule $P(X > 130)$.

$$
P\left(Z > \frac{130 - 100}{15}\right) = P(Z > 2) = 1 - 0,9772 = 0,0228
$$

**Exemplo 4:** Num VAE, o *encoder* produz $\mu = 2$ e $\sigma = 0,5$, e
sorteia-se $\varepsilon = -1,2$. Qual a amostra latente?

$$
x = 2 + 0,5 \cdot (-1,2) = 1,4
$$

O gradiente flui por $\mu$ e $\sigma$, pois o acaso está isolado em
$\varepsilon$.

**Exemplo 5:** Calcule a densidade de $N(\mathbf{0}, \mathbf{I}_2)$ em
$(0, 0)$ e em $(1, 1)$.

$|\mathbf{I}| = 1$ e $\mathbf{x}^\top\mathbf{x}$ é $0$ e $2$:

$$
f(0, 0) = \frac{1}{2\pi} \approx 0,1592, \qquad f(1, 1) =
\frac{e^{-1}}{2\pi} \approx 0,0585
$$

#### Exercícios de fixação

1. Calcule a média e a variância de uma Bernoulli($0,3$).
2. $X \sim \text{Binomial}(5;\ 0,5)$: calcule $P(X = 3)$, a média e a
   variância.
3. Calcule a média e a variância de $U[2, 6]$.
4. Para $Z \sim N(0, 1)$, dê $P(-1 < Z < 1)$ e $P(Z < 1,96)$.
5. $X \sim N(50, 10^2)$: calcule $P(X < 35)$ ($\Phi(-1,5) = 0,0668$).
6. Se $Z \sim N(0, 1)$, qual a distribuição de $3Z + 5$?
7. Pesos são inicializados com $N(0;\ 0,02^2)$. Que fração fica em $|w| <
   0,04$?
8. Qual a distribuição de $X + Y$ com $X \sim N(1, 4)$ e $Y \sim N(2, 5)$
   independentes?
9. Para a categórica $(0,1;\ 0,2;\ 0,7)$, qual a probabilidade de duas
   amostras independentes serem iguais?
10. Calcule a densidade de $N(0, 1)$ em $x = 0$ e em $x = 1$.

#### Gabarito

1. $0,3$ e $0,21$
2. $\frac{10}{32} = 0,3125$; $2,5$; $1,25$
3. $4$ e $\frac{16}{12} = \frac{4}{3}$
4. $\approx 0,6827$ e $0,975$
5. $P(Z < -1,5) = 0,0668$
6. $N(5, 9)$
7. $P(|Z| < 2) \approx 95,45\%$
8. $N(3, 9)$
9. $0,01 + 0,04 + 0,49 = 0,54$
10. $\frac{1}{\sqrt{2\pi}} \approx 0,3989$ e $\frac{e^{-1/2}}{\sqrt{2\pi}}
    \approx 0,2420$

---

### 20. Máxima verossimilhança e MAP

#### Descrição

Como escolher os parâmetros de um modelo? A **máxima verossimilhança**
(MLE) escolhe os parâmetros que tornam os dados observados **mais
prováveis**. Quase toda função de perda vem daí: o erro quadrático vem de
ruído gaussiano, a entropia cruzada vem da distribuição categórica, e o
pré-treinamento de um LLM é MLE sobre o próximo *token*. O **MAP** adiciona
uma crença prévia sobre os parâmetros, que vira **regularização**.

#### Definições

- **Verossimilhança** de dados i.i.d. $x_1, \ldots, x_n$:

$$
L(\theta) = \prod_{i = 1}^{n} p(x_i \mid \theta)
$$

- **Log-verossimilhança**: $\ell(\theta) = \sum_{i = 1}^{n}\ln p(x_i \mid
  \theta)$
- **Estimador de máxima verossimilhança**: $\hat{\theta}_{MLE} =
  \arg\max_\theta \ell(\theta)$
- **NLL** (*negative log-likelihood*): $-\ell(\theta)$, a perda que se
  minimiza
- **MAP** (*maximum a posteriori*):

$$
\hat{\theta}_{MAP} = \arg\max_\theta p(\theta \mid \mathcal{D}) =
\arg\max_\theta\bigl[\ln p(\mathcal{D} \mid \theta) + \ln p(\theta)\bigr]
$$

#### Fórmulas

- Bernoulli ($k$ sucessos em $n$): $\hat{p} = \frac{k}{n}$
- Normal: $\hat{\mu} = \bar{x}$ e $\hat{\sigma}^2 = \frac{1}{n}\sum(x_i -
  \bar{x})^2$
- Exponencial: $\hat{\lambda} = \frac{1}{\bar{x}}$
- Ruído gaussiano $y = f_\theta(x) + \varepsilon$, $\varepsilon \sim N(0,
  \sigma^2)$:

$$
-\ln p(y \mid x, \theta) = \frac{(y - f_\theta(x))^2}{2\sigma^2} +
\text{const} \Rightarrow \text{MLE} = \text{mínimos quadrados}
$$

- Saída categórica $q_\theta(\cdot \mid x)$ e rótulo $y$: $-\ln
  q_\theta(y \mid x)$ é a **entropia cruzada**
- *Prior* gaussiano $N(0, \tau^2)$ nos pesos $\Rightarrow$ penalidade $L_2$;
  *prior* de Laplace $\Rightarrow$ penalidade $L_1$
- MAP Bernoulli com *prior* Beta($\alpha, \beta$):

$$
\hat{p}_{MAP} = \frac{k + \alpha - 1}{n + \alpha + \beta - 2}
$$

#### Exemplos resolvidos

**Exemplo 1:** Em 10 lançamentos, saíram 7 caras. Deduza o MLE de $p$.

$$
\ell(p) = 7\ln p + 3\ln(1 - p), \qquad \ell'(p) = \frac{7}{p} - \frac{3}{1
- p} = 0 \Rightarrow 7(1 - p) = 3p \Rightarrow \hat{p} = 0,7
$$

**Exemplo 2:** Ajuste uma normal por MLE aos dados $2, 4, 6, 8$.

$\hat{\mu} = 5$ e $\hat{\sigma}^2 = \frac{9 + 1 + 1 + 9}{4} = 5$.

**Exemplo 3:** Um modelo atribui aos *tokens* corretos as probabilidades
$0,5$; $0,25$; $0,8$. Calcule a NLL total e média.

$$
-(\ln 0,5 + \ln 0,25 + \ln 0,8) = 0,6931 + 1,3863 + 0,2231 = 2,3026
$$

Média: $0,7675$ por *token*.

**Exemplo 4:** Mostre que, sob ruído gaussiano, maximizar a verossimilhança
equivale a minimizar o erro quadrático.

$$
-\sum_i\ln p(y_i \mid x_i) = \frac{1}{2\sigma^2}\sum_i(y_i -
f_\theta(x_i))^2 + \frac{n}{2}\ln(2\pi\sigma^2)
$$

O 2º termo não depende de $\theta$ e $\frac{1}{2\sigma^2} > 0$; logo, o
$\arg\min$ é o mesmo do erro quadrático.

**Exemplo 5:** Com *prior* Beta(2, 2) e 7 caras em 10, calcule o MAP.

$$
\hat{p}_{MAP} = \frac{7 + 1}{10 + 2} = \frac{8}{12} \approx 0,667
$$

O *prior* "puxa" a estimativa para $0,5$.

#### Exercícios de fixação

1. Calcule o MLE de $p$ com 3 sucessos em 12 ensaios de Bernoulli.
2. Para Poisson, $p(x) = \frac{\lambda^xe^{-\lambda}}{x!}$. Deduza o MLE de
   $\lambda$ e calcule-o para $2, 3, 1, 4, 0$.
3. Calcule o MLE de $\lambda$ da exponencial para os dados $1, 2, 3$.
4. Ajuste uma normal por MLE aos dados $1, 3, 5$.
5. Calcule a log-verossimilhança de 4 observações sob Bernoulli($0,5$).
6. Mostre que o MAP de regressão com ruído $N(0, \sigma^2)$ e *prior*
   $\mathbf{w} \sim N(\mathbf{0}, \tau^2\mathbf{I})$ minimiza $\sum(y_i -
   f(x_i))^2 + \lambda\|\mathbf{w}\|^2$ e encontre $\lambda$.
7. Com *prior* Beta(3, 3) e 2 sucessos em 2 ensaios, compare MAP e MLE.
8. Qual *prior* gera a penalidade $L_1$?
9. Um modelo dá probabilidade $0,9$ ao *token* correto em cada um de 1000
   *tokens*. Qual a NLL total?
10. Calcule $0,9^{1000}$ e explique por que se usa a log-verossimilhança.

#### Gabarito

1. $\frac{3}{12} = 0,25$
2. $\ell = \sum x_i\ln\lambda - n\lambda + c$; $\ell' = 0 \Rightarrow
   \hat{\lambda} = \bar{x} = 2$
3. $\hat{\lambda} = \frac{1}{2}$
4. $\hat{\mu} = 3$; $\hat{\sigma}^2 = \frac{4 + 0 + 4}{3} = \frac{8}{3}$
5. $4\ln 0,5 \approx -2,7726$
6. $-\ln p = \frac{\sum(y_i - f)^2}{2\sigma^2} +
   \frac{\|\mathbf{w}\|^2}{2\tau^2} + c$; multiplicando por $2\sigma^2$:
   $\lambda = \frac{\sigma^2}{\tau^2}$
7. MAP $= \frac{2 + 2}{2 + 4} \approx 0,667$; MLE $= 1$
8. *Prior* de Laplace, $p(w) \propto e^{-|w|/b}$
9. $1000 \cdot 0,10536 \approx 105,36$
10. $e^{-105,36} \approx 1,75 \cdot 10^{-46}$: produtos de muitas
    probabilidades sofrem *underflow*; somas de logaritmos são estáveis e
    têm o mesmo $\arg\max$

---

## Parte V — Teoria da Informação

### 21. Entropia, entropia cruzada, KL e perplexidade

#### Descrição

A teoria da informação mede **surpresa** e **incerteza**. A **entropia
cruzada** é a função de perda de praticamente todo classificador e de todo
LLM. A **divergência KL** mede o quão diferente uma distribuição é de outra
e aparece em VAEs, destilação de modelos e no RLHF (para impedir que o
modelo ajustado se afaste demais do original). A **perplexidade** é a
métrica clássica de modelos de linguagem.

#### Definições

- **Informação** (surpresa) de um evento de probabilidade $p$: $-\log p$.
  Eventos raros são mais informativos
- **Unidades**: com $\log_2$, **bits**; com $\ln$, **nats**. $1 \text{ nat}
  = \frac{1}{\ln 2} \approx 1,4427$ bits
- **Entropia** de uma distribuição $p$: surpresa média

$$
H(p) = -\sum_x p(x)\log p(x)
$$

- **Entropia cruzada** de $q$ em relação a $p$: surpresa média ao usar $q$
  quando os dados vêm de $p$

$$
H(p, q) = -\sum_x p(x)\log q(x)
$$

- **Divergência de Kullback–Leibler**:

$$
D_{KL}(p \,\|\, q) = \sum_x p(x)\log\frac{p(x)}{q(x)}
$$

- **Perplexidade** de um modelo num texto de $N$ *tokens*:

$$
\text{PPL} = \exp\left(-\frac{1}{N}\sum_{t = 1}^{N}\ln q(x_t \mid x_{<t})
\right)
$$

  Interpretação: o modelo está, em média, tão indeciso quanto se escolhesse
  uniformemente entre PPL opções

- **Informação mútua**: $I(X; Y) = H(X) - H(X \mid Y) = D_{KL}(p(x, y) \,\|\,
  p(x)p(y))$

#### Fórmulas

- $0 \le H(p) \le \log K$ ($K$ resultados), com máximo na uniforme
- Decomposição:

$$
H(p, q) = H(p) + D_{KL}(p \,\|\, q)
$$

- $D_{KL}(p \,\|\, q) \ge 0$, com igualdade só se $p = q$ (desigualdade de
  Gibbs). **Não é simétrica**: $D_{KL}(p \| q) \ne D_{KL}(q \| p)$ em geral
- Com alvo *one-hot* na classe $y$: $H(p, q) = -\ln q_y$
- Como $H(p)$ não depende do modelo, **minimizar a entropia cruzada =
  minimizar a KL** até os dados
- $\text{PPL} = e^{\text{perda média em nats}} = 2^{\text{perda em bits}}$

#### Exemplos resolvidos

**Exemplo 1:** Calcule a entropia, em bits, de uma moeda honesta e de uma
moeda com $p = 0,9$.

- Honesta: $-2 \cdot 0,5\log_2 0,5 = 1$ bit
- $p = 0,9$: $-(0,9\log_2 0,9 + 0,1\log_2 0,1) = 0,1368 + 0,3322 \approx
  0,469$ bit

A moeda viciada é mais previsível.

**Exemplo 2:** Calcule a entropia da uniforme sobre 8 resultados.

$$
-8 \cdot \frac{1}{8}\log_2\frac{1}{8} = \log_2 8 = 3 \text{ bits}
$$

**Exemplo 3:** O alvo é a classe 1 e o modelo prevê $\mathbf{q} = (0,7;\
0,2;\ 0,1)$. Calcule a entropia cruzada.

$$
H(p, q) = -\ln 0,7 \approx 0,3567 \text{ nats}
$$

**Exemplo 4:** Com $p = (0,5;\ 0,5)$ e $q = (0,9;\ 0,1)$, calcule
$D_{KL}(p\|q)$ e $D_{KL}(q\|p)$.

$$
D_{KL}(p\|q) = 0,5\ln\frac{0,5}{0,9} + 0,5\ln\frac{0,5}{0,1} = -0,2939 +
0,8047 = 0,5108
$$

$$
D_{KL}(q\|p) = 0,9\ln 1,8 + 0,1\ln 0,2 = 0,5290 - 0,1609 = 0,3681
$$

Valores diferentes: a KL não é uma distância simétrica.

**Exemplo 5:** Um modelo atribui $0,5$; $0,25$ e $0,8$ aos *tokens* corretos
de um texto. Calcule a perplexidade.

NLL média $= 0,7675$ (seção 20), logo $\text{PPL} = e^{0,7675} \approx
2,154$. Conferindo: $\frac{1}{\sqrt[3]{0,5 \cdot 0,25 \cdot 0,8}} =
\frac{1}{0,4642} \approx 2,154$ (inverso da média geométrica).

#### Exercícios de fixação

1. Calcule, em bits, a entropia de $(0,5;\ 0,25;\ 0,25)$.
2. Qual a entropia máxima, em bits, de uma distribuição sobre um
   vocabulário de 50.000 *tokens*?
3. Calcule a entropia cruzada (nats) quando o modelo dá $0,05$ ao *token*
   correto.
4. Um LLM recém-inicializado prevê a uniforme sobre $V = 32.000$ *tokens*.
   Qual a perda inicial esperada em nats?
5. Calcule $D_{KL}(p\|p)$.
6. Prove que $H(p, q) = H(p) + D_{KL}(p\|q)$.
7. Qual a perplexidade de um modelo com perda média de 2 nats por *token*?
8. Qual a perplexidade de um modelo que prevê sempre a uniforme sobre $K$
   opções?
9. Converta 1 nat em bits.
10. Calcule $D_{KL}(\text{Bernoulli}(0,5) \,\|\, \text{Bernoulli}(0,25))$
    em nats.

#### Gabarito

1. $0,5 \cdot 1 + 0,25 \cdot 2 + 0,25 \cdot 2 = 1,5$ bits
2. $\log_2 50000 \approx 15,61$ bits
3. $-\ln 0,05 \approx 2,9957$
4. $\ln 32000 \approx 10,37$
5. $0$
6. $H(p) + D_{KL} = -\sum p\log p + \sum p\log p - \sum p\log q = -\sum
   p\log q$
7. $e^2 \approx 7,389$
8. $K$
9. $\frac{1}{\ln 2} \approx 1,4427$ bits
10. $0,5\ln 2 + 0,5\ln\frac{2}{3} = 0,3466 - 0,2027 \approx 0,1438$

---

## Parte VI — Otimização

### 22. Convexidade e pontos críticos

#### Descrição

Treinar um modelo é resolver um problema de **otimização**: encontrar os
parâmetros que minimizam a perda. Em funções **convexas** (como na regressão
linear e logística), todo mínimo local é global e o gradiente descendente
encontra a solução. Redes profundas **não** são convexas, mas os conceitos
de convexidade, pontos de sela, desigualdade de Jensen e multiplicadores de
Lagrange continuam essenciais para entender perdas, a não negatividade da
KL e problemas com restrições.

#### Definições

- **Conjunto convexo** $C$: para $\mathbf{x}, \mathbf{y} \in C$ e $t \in
  [0, 1]$, $t\mathbf{x} + (1 - t)\mathbf{y} \in C$ (o segmento entre dois
  pontos fica dentro)
- **Função convexa**: para todo $\mathbf{x}, \mathbf{y}$ e $t \in [0, 1]$,

$$
f(t\mathbf{x} + (1 - t)\mathbf{y}) \le tf(\mathbf{x}) + (1 -
t)f(\mathbf{y})
$$

  (o gráfico fica abaixo de qualquer corda). **Estritamente convexa**:
  desigualdade estrita para $\mathbf{x} \ne \mathbf{y}$, $t \in (0, 1)$.
  $f$ é **côncava** se $-f$ é convexa

- **Mínimo local**: $f(\mathbf{x}^*) \le f(\mathbf{x})$ numa vizinhança;
  **global**: para todo $\mathbf{x}$
- **Ponto de sela**: ponto crítico que não é mínimo nem máximo
- **Problema com restrição**: minimizar $f(\mathbf{x})$ sujeito a
  $g(\mathbf{x}) = 0$

#### Fórmulas

- Condições para funções duas vezes deriváveis:

$$
f \text{ convexa} \iff f''(x) \ge 0 \ \ (1\text{D}) \iff
\mathbf{H}(\mathbf{x}) \text{ PSD para todo } \mathbf{x}
$$

- Para $f$ convexa e derivável: $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla
  f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x})$ (a tangente fica abaixo do
  gráfico). Logo $\nabla f(\mathbf{x}^*) = \mathbf{0}$ implica mínimo
  **global**
- Operações que preservam convexidade: soma, multiplicação por escalar
  positivo, máximo de funções convexas, composição com função afim
- Desigualdade de Jensen ($f$ convexa):

$$
f(\mathbb{E}[X]) \le \mathbb{E}[f(X)]
$$

- Multiplicadores de Lagrange: os candidatos a ótimo satisfazem

$$
\nabla f(\mathbf{x}) = \lambda\nabla g(\mathbf{x}), \qquad g(\mathbf{x}) =
0
$$

  (equivalente a anular o gradiente de $\mathcal{L} = f - \lambda g$)

#### Exemplos resolvidos

**Exemplo 1:** Verifique a convexidade de $x^2$ e de $x^3$ em
$\mathbb{R}$.

$(x^2)'' = 2 > 0$: convexa. $(x^3)'' = 6x$, negativa para $x < 0$: não é
convexa.

**Exemplo 2:** Verifique a definição para $f(x) = |x|$ com $x = -1$, $y = 3$
e $t = 0,5$.

$$
f(0,5 \cdot (-1) + 0,5 \cdot 3) = f(1) = 1 \le 0,5 \cdot 1 + 0,5 \cdot 3 =
2
$$

**Exemplo 3:** Verifique Jensen com $f(x) = x^2$ e $X$ um dado honesto.

$f(\mathbb{E}[X]) = 3,5^2 = 12,25 \le \mathbb{E}[X^2] = 15,17$. A diferença
é exatamente $\text{Var}(X)$. Aplicando Jensen à função convexa $-\ln$
prova-se que $D_{KL} \ge 0$.

**Exemplo 4:** Mostre que a perda logística $\ell(z) = \ln(1 + e^{-z})$ é
convexa.

$$
\ell'(z) = \frac{-e^{-z}}{1 + e^{-z}} = \sigma(z) - 1, \qquad \ell''(z) =
\sigma(z)(1 - \sigma(z)) > 0
$$

**Exemplo 5:** Minimize $x^2 + y^2$ sujeito a $x + y = 1$.

$\nabla f = (2x, 2y) = \lambda(1, 1) \Rightarrow x = y$. Com $x + y = 1$:
$x = y = 0,5$, e o mínimo é $0,5$ (o ponto da reta mais próximo da origem).

#### Exercícios de fixação

1. $e^x$ é convexa?
2. $\ln x$ é convexa em $(0, \infty)$?
3. $f(x, y) = x^2 + y^2$ é convexa?
4. $f(x, y) = x^2 - y^2$ é convexa?
5. Mostre que $f(x) = x^2 + |x|$ é convexa.
6. A ReLU é convexa? Justifique.
7. Verifique Jensen para a função côncava $\ln$ com $X \in \{1, 4\}$
   equiprováveis: $\ln\mathbb{E}[X] \ge \mathbb{E}[\ln X]$.
8. Minimize $x^2 + y^2$ sujeito a $x + 2y = 5$.
9. Maximize $H(\mathbf{p}) = -\sum_{i = 1}^{3}p_i\ln p_i$ sujeito a $\sum
   p_i = 1$.
10. Prove que todo mínimo local de uma função convexa é global.

#### Gabarito

1. Sim: $(e^x)'' = e^x > 0$
2. Não, é côncava: $(\ln x)'' = -\frac{1}{x^2} < 0$
3. Sim: $\mathbf{H} = 2\mathbf{I}$ é PD
4. Não: $\mathbf{H} = \text{diag}(2, -2)$ é indefinida
5. Soma de convexas ($x^2$ e $|x|$) é convexa
6. Sim: $\max(0, x)$ é máximo de duas funções afins
7. $\ln 2,5 \approx 0,916 \ge \frac{0 + 1,386}{2} = 0,693$
8. $2x = \lambda$, $2y = 2\lambda \Rightarrow y = 2x$; $5x = 5 \Rightarrow
   (1, 2)$, com $f = 5$
9. $-\ln p_i - 1 = \lambda$ para todo $i \Rightarrow$ todos os $p_i$ iguais:
   $p_i = \frac{1}{3}$, $H = \ln 3$
10. Se $\mathbf{x}^*$ é mínimo local e $f(\mathbf{y}) < f(\mathbf{x}^*)$,
    então, para $t$ pequeno, $f(\mathbf{x}^* + t(\mathbf{y} -
    \mathbf{x}^*)) \le (1 - t)f(\mathbf{x}^*) + tf(\mathbf{y}) <
    f(\mathbf{x}^*)$, contradizendo a minimalidade local

---

### 23. Gradiente descendente e variantes

#### Descrição

O **gradiente descendente** é o algoritmo que treina praticamente todas as
redes neurais: dar pequenos passos na direção oposta ao gradiente. Na
prática usa-se a versão **estocástica** (*mini-batches*), com melhorias como
**momentum** e **Adam/AdamW** (o otimizador padrão dos LLMs), além de
**agendamento da taxa de aprendizado** (*warmup* e decaimento cosseno) e
**clipping** do gradiente.

#### Definições

- **Gradiente descendente** (GD), com taxa de aprendizado $\eta > 0$:

$$
\boldsymbol{\theta}_{t + 1} = \boldsymbol{\theta}_t - \eta\nabla
L(\boldsymbol{\theta}_t)
$$

- **SGD com mini-batch**: o gradiente é estimado num lote $B$ de exemplos,
  $\mathbf{g}_t = \frac{1}{|B|}\sum_{i \in B}\nabla\ell_i$. É um estimador
  **não viesado** do gradiente completo
- **Época**: uma passagem completa pelos dados
- **Momentum**: acumula uma "velocidade" que suaviza o caminho

$$
\mathbf{v}_t = \beta\mathbf{v}_{t - 1} + \mathbf{g}_t, \qquad
\boldsymbol{\theta}_{t + 1} = \boldsymbol{\theta}_t - \eta\mathbf{v}_t
$$

- **RMSProp**: divide o passo pela raiz de uma média móvel de
  $\mathbf{g}^2$, adaptando a taxa por parâmetro
- **Adam**: combina momentum (1º momento) e RMSProp (2º momento), com
  correção de viés
- **AdamW**: Adam com *weight decay* desacoplado
- **Clipping por norma**: se $\|\mathbf{g}\| > c$, faz-se $\mathbf{g}
  \leftarrow c\,\frac{\mathbf{g}}{\|\mathbf{g}\|}$

#### Fórmulas

- Adam (todas as operações elemento a elemento; padrões $\beta_1 = 0,9$,
  $\beta_2 = 0,999$, $\varepsilon = 10^{-8}$):

$$
\mathbf{m}_t = \beta_1\mathbf{m}_{t - 1} + (1 - \beta_1)\mathbf{g}_t,
\qquad \mathbf{v}_t = \beta_2\mathbf{v}_{t - 1} + (1 -
\beta_2)\mathbf{g}_t^2
$$

$$
\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1 - \beta_1^t}, \qquad
\hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_2^t}, \qquad
\boldsymbol{\theta}_{t + 1} = \boldsymbol{\theta}_t -
\eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \varepsilon}
$$

- AdamW: soma-se $-\eta\lambda\boldsymbol{\theta}_t$ à atualização
- *Warmup* linear até $\eta_{\max}$ em $W$ passos: $\eta_t =
  \eta_{\max}\frac{t}{W}$
- Decaimento cosseno em $T$ passos:

$$
\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 +
\cos\frac{\pi t}{T}\right)
$$

- Com gradiente constante $g$, o momentum chega a $\mathbf{v} =
  \frac{g}{1 - \beta}$ (amplificação de $\frac{1}{1 - \beta}$)

#### Exemplos resolvidos

**Exemplo 1:** Aplique GD a $f(x) = x^2$ com $x_0 = 4$ e $\eta = 0,1$.

$x_{t + 1} = x_t - 0,1 \cdot 2x_t = 0,8x_t$: $x_1 = 3,2$, $x_2 = 2,56$ e, em
geral, $x_t = 4 \cdot 0,8^t \to 0$.

**Exemplo 2:** Repita com $\eta = 1,1$.

$x_{t + 1} = (1 - 2,2)x_t = -1,2x_t$: $4 \to -4,8 \to 5,76 \to \cdots$ O
método **diverge**, pois $\eta > \frac{2}{\lambda_{\max}} = 1$.

**Exemplo 3:** Aplique um passo de GD a $f(\mathbf{w}) = (w_1 - 1)^2 +
2(w_2 + 1)^2$ com $\mathbf{w}_0 = (0, 0)$ e $\eta = 0,1$.

$\nabla f = (2(w_1 - 1), 4(w_2 + 1)) = (-2, 4)$:

$$
\mathbf{w}_1 = (0, 0) - 0,1(-2, 4) = (0,2;\ -0,4)
$$

**Exemplo 4:** Aplique dois passos de momentum ($\beta = 0,9$, $\eta = 0,1$)
a $f(x) = x^2$ com $x_0 = 4$.

- $g = 8$, $v = 8$, $x_1 = 4 - 0,8 = 3,2$
- $g = 6,4$, $v = 0,9 \cdot 8 + 6,4 = 13,6$, $x_2 = 3,2 - 1,36 = 1,84$

Mais rápido que o GD puro ($2,56$).

**Exemplo 5:** Calcule o 1º passo do Adam ($\eta = 0,001$) com $g = 0,5$.

$m_1 = 0,1 \cdot 0,5 = 0,05$, $v_1 = 0,001 \cdot 0,25 = 0,00025$;
$\hat{m}_1 = \frac{0,05}{0,1} = 0,5$, $\hat{v}_1 = \frac{0,00025}{0,001} =
0,25$:

$$
\Delta\theta = -0,001 \cdot \frac{0,5}{\sqrt{0,25}} = -0,001
$$

No início, o passo do Adam tem tamanho $\approx \eta$ independentemente da
escala do gradiente.

#### Exercícios de fixação

1. Aplique dois passos de GD a $f(x) = (x - 3)^2$ com $x_0 = 0$ e $\eta =
   0,25$.
2. Para $f(x) = \frac{1}{2}ax^2$ com $a = 4$, para quais $\eta$ o GD
   converge? Qual $\eta$ converge em um passo?
3. Quantos passos tem uma época com 50.000 exemplos e lotes de 128?
4. Aplique *clipping* com norma máxima 1 ao gradiente $(3, 4)$.
5. Qual o fator de amplificação do momentum com $\beta = 0,9$ sob
   gradiente constante?
6. Calcule o 1º passo do Adam com $g = -2$.
7. Com *warmup* linear até $3 \cdot 10^{-4}$ em 2000 passos, qual a taxa no
   passo 500?
8. Com decaimento cosseno de $\eta_{\max} = 10^{-3}$ a $\eta_{\min} = 0$,
   calcule $\eta$ em $t = T/2$ e $t = T/3$.
9. No AdamW com $\theta = 2$, $\eta = 0,01$ e $\lambda = 0,1$, quanto o
   *weight decay* sozinho altera $\theta$?
10. Mostre que o gradiente de um exemplo sorteado uniformemente é um
    estimador não viesado do gradiente de $L = \frac{1}{n}\sum\ell_i$.

#### Gabarito

1. $f' = 2(x - 3)$: $x_1 = 0 + 0,25 \cdot 6 = 1,5$; $x_2 = 1,5 + 0,25 \cdot
   3 = 2,25$
2. $0 < \eta < \frac{2}{a} = 0,5$; $\eta = \frac{1}{a} = 0,25$
3. $\lceil 50000/128 \rceil = 391$
4. $(0,6;\ 0,8)$
5. $\frac{1}{1 - 0,9} = 10$
6. $\hat{m} = -2$, $\hat{v} = 4$: $\Delta\theta = -\eta\frac{-2}{2} =
   +\eta$
7. $3 \cdot 10^{-4} \cdot \frac{500}{2000} = 7,5 \cdot 10^{-5}$
8. $\frac{1}{2}(1 + \cos\frac{\pi}{2}) \cdot 10^{-3} = 5 \cdot 10^{-4}$;
   $\frac{1}{2}(1 + 0,5) \cdot 10^{-3} = 7,5 \cdot 10^{-4}$
9. $\theta \leftarrow 2 - 0,01 \cdot 0,1 \cdot 2 = 1,998$
10. $\mathbb{E}[\nabla\ell_I] = \sum_{i = 1}^{n}\frac{1}{n}\nabla\ell_i =
    \nabla L$

---

### 24. Regularização

#### Descrição

Um modelo com muitos parâmetros pode **decorar** os dados de treino e
falhar em dados novos (*overfitting*). A **regularização** é o conjunto de
técnicas que melhora a **generalização**: penalidades nos pesos ($L_2$,
$L_1$), *weight decay*, *dropout*, *label smoothing*, parada antecipada. A
**decomposição viés–variância** explica o equilíbrio entre modelos simples
demais e complexos demais.

#### Definições

- **Overfitting**: erro baixo no treino e alto na validação.
  **Underfitting**: erro alto em ambos
- **Regularização $L_2$** (*ridge*): $L(\mathbf{w}) +
  \lambda\|\mathbf{w}\|_2^2$. Encolhe os pesos
- **Regularização $L_1$** (*lasso*): $L(\mathbf{w}) +
  \lambda\|\mathbf{w}\|_1$. Zera pesos, gerando **esparsidade**
- **Weight decay**: multiplicar os pesos por $(1 - \eta\lambda)$ a cada
  passo
- **Dropout**: durante o treino, zera cada ativação com probabilidade $p$ e
  escala as restantes por $\frac{1}{1 - p}$; no teste, não faz nada
- **Label smoothing**: troca o alvo *one-hot* por uma versão suavizada
- **Early stopping**: interromper o treino quando a perda de validação para
  de cair

#### Fórmulas

- Gradiente das penalidades:

$$
\nabla\lambda\|\mathbf{w}\|_2^2 = 2\lambda\mathbf{w}, \qquad
\partial\lambda\|\mathbf{w}\|_1 = \lambda\,\text{sinal}(\mathbf{w})
$$

- Ridge (solução fechada):

$$
\mathbf{w} = (\mathbf{X}^\top\mathbf{X} +
\lambda\mathbf{I})^{-1}\mathbf{X}^\top\mathbf{y}
$$

  (sempre inversível para $\lambda > 0$)

- Limiar suave (operador proximal do $L_1$):

$$
S_t(z) = \text{sinal}(z)\max(|z| - t, 0)
$$

- *Label smoothing* com $K$ classes e parâmetro $\varepsilon$:

$$
\mathbf{y}^{LS} = (1 - \varepsilon)\mathbf{y} + \frac{\varepsilon}{K}
$$

- Decomposição viés–variância (perda quadrática):

$$
\mathbb{E}[(y - \hat{f}(x))^2] = \text{viés}^2 + \text{variância} +
\sigma^2_{\text{ruído}}
$$

#### Exemplos resolvidos

**Exemplo 1:** Calcule a penalidade $L_2$ com $\lambda = 0,01$ e
$\mathbf{w} = (1, -2, 3)$, e o termo que ela soma ao gradiente.

$0,01 \cdot (1 + 4 + 9) = 0,14$; gradiente extra: $2\lambda\mathbf{w} =
(0,02;\ -0,04;\ 0,06)$.

**Exemplo 2:** Calcule a penalidade $L_1$ para os mesmos dados.

$0,01 \cdot (1 + 2 + 3) = 0,06$.

**Exemplo 3:** Ajuste $y = wx$ (sem viés) com ridge aos dados $x = (1, 2)$,
$y = (2, 4)$, para $\lambda = 0$ e $\lambda = 5$.

Minimizando $\sum(y_i - wx_i)^2 + \lambda w^2$: $w = \frac{\sum
x_iy_i}{\sum x_i^2 + \lambda} = \frac{10}{5 + \lambda}$. Com $\lambda = 0$,
$w = 2$; com $\lambda = 5$, $w = 1$ (encolhido).

**Exemplo 4:** Aplique *label smoothing* com $\varepsilon = 0,1$ e $K = 4$
ao alvo da classe 2.

$$
(0,025;\ 0,925;\ 0,025;\ 0,025)
$$

**Exemplo 5:** Aplique *dropout* invertido com $p = 0,5$ às ativações $(2,
4, 6, 8)$ com máscara $(1, 0, 1, 0)$.

$$
\frac{(2, 0, 6, 0)}{0,5} = (4, 0, 12, 0)
$$

#### Exercícios de fixação

1. Calcule a penalidade $L_2$ com $\lambda = 0,1$ e $\mathbf{w} = (3, 4)$.
2. Calcule a penalidade $L_1$ para os mesmos dados.
3. Com perda $\lambda w^2$ apenas ($\lambda = 0,5$), $w = 1$ e $\eta =
   0,1$, faça um passo de GD.
4. Ajuste $y = wx$ por ridge aos dados $x = (1, 1, 2)$, $y = (1, 2, 2)$
   com $\lambda = 0$ e $\lambda = 1$.
5. Aplique o limiar suave com $t = 0,5$ a $(0,3;\ -1,2;\ 2)$.
6. Aplique *label smoothing* com $\varepsilon = 0,2$ e $K = 5$.
7. Calcule a entropia cruzada entre o alvo suavizado $(0,9;\ 0,05;\ 0,05)$
   e a previsão $(0,8;\ 0,1;\ 0,1)$.
8. Um estimador tem viés $0,3$ e variância $0,16$, e o ruído tem variância
   $0,25$. Qual o erro quadrático esperado?
9. Com *dropout* invertido de $p = 0,1$, qual o fator de escala no treino?
   O que acontece no teste?
10. Explique por que a penalidade $L_1$ produz pesos exatamente nulos e a
    $L_2$ não.

#### Gabarito

1. $0,1 \cdot 25 = 2,5$
2. $0,1 \cdot 7 = 0,7$
3. $w \leftarrow 1 - 0,1 \cdot 2 \cdot 0,5 \cdot 1 = 0,9$
4. $\sum xy = 7$, $\sum x^2 = 6$: $w = \frac{7}{6} \approx 1,167$ e $w =
   \frac{7}{7} = 1$
5. $(0;\ -0,7;\ 1,5)$
6. Correta: $0,8 + 0,04 = 0,84$; demais: $0,04$
7. $-(0,9\ln 0,8 + 0,1\ln 0,1) = 0,2008 + 0,2303 \approx 0,4311$
8. $0,09 + 0,16 + 0,25 = 0,5$
9. $\frac{1}{0,9} \approx 1,111$; no teste, o *dropout* é desligado
10. O subgradiente do $L_1$ tem módulo constante $\lambda$ mesmo para pesos
    pequenos, empurrando-os até zero (limiar suave zera $|z| \le t$); o
    gradiente do $L_2$, $2\lambda w$, some quando $w \to 0$, então os pesos
    só encolhem

---

## Parte VII — Aprendizado de Máquina e Redes Neurais

### 25. Regressão linear

#### Descrição

A **regressão linear** é o modelo mais simples de aprendizado
supervisionado: prever um número como combinação linear das entradas. Ela
reúne tudo que vimos — álgebra linear (equações normais), cálculo
(gradiente), probabilidade (MLE com ruído gaussiano) — e cada neurônio de
uma rede é, antes da ativação, uma regressão linear.

#### Definições

- **Modelo**: $\hat{y} = \mathbf{w}^\top\mathbf{x} + b$. Incluindo uma
  coluna de 1s em $\mathbf{X}$, escreve-se $\hat{\mathbf{y}} =
  \mathbf{X}\mathbf{w}$
- **Resíduo**: $r_i = y_i - \hat{y}_i$
- **Erro quadrático médio**: $\text{MSE} = \frac{1}{n}\sum r_i^2$
- **Coeficiente de determinação**:

$$
R^2 = 1 - \frac{SQE}{SQT} = 1 - \frac{\sum(y_i - \hat{y}_i)^2}{\sum(y_i -
\bar{y})^2}
$$

- Geometricamente, $\hat{\mathbf{y}}$ é a **projeção ortogonal** de
  $\mathbf{y}$ no espaço gerado pelas colunas de $\mathbf{X}$

#### Fórmulas

- Regressão simples:

$$
\hat{\beta}_1 = \frac{S_{xy}}{S_{xx}} = \frac{\sum(x_i - \bar{x})(y_i -
\bar{y})}{\sum(x_i - \bar{x})^2}, \qquad \hat{\beta}_0 = \bar{y} -
\hat{\beta}_1\bar{x}
$$

- Equações normais e solução de mínimos quadrados:

$$
\mathbf{X}^\top\mathbf{X}\mathbf{w} = \mathbf{X}^\top\mathbf{y}
\Rightarrow \mathbf{w} =
(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}
$$

- Ortogonalidade dos resíduos: $\mathbf{X}^\top(\mathbf{y} -
  \mathbf{X}\mathbf{w}) = \mathbf{0}$
- Gradiente do MSE: $\frac{2}{n}\mathbf{X}^\top(\mathbf{X}\mathbf{w} -
  \mathbf{y})$

#### Exemplos resolvidos

**Exemplo 1:** Ajuste uma reta a $x = (1, 2, 3, 4)$, $y = (2, 4, 5, 4)$.

$\bar{x} = 2,5$, $\bar{y} = 3,75$, $S_{xx} = 5$ e

$$
S_{xy} = (-1,5)(-1,75) + (-0,5)(0,25) + (0,5)(1,25) + (1,5)(0,25) = 3,5
$$

$\hat{\beta}_1 = 0,7$ e $\hat{\beta}_0 = 3,75 - 1,75 = 2$: $\hat{y} = 2 +
0,7x$.

**Exemplo 2:** Calcule o MSE e o $R^2$ do ajuste anterior.

Previsões $2,7;\ 3,4;\ 4,1;\ 4,8$; resíduos $-0,7;\ 0,6;\ 0,9;\ -0,8$;
$SQE = 2,3$ e $\text{MSE} = 0,575$. $SQT = 4,75$, logo $R^2 = 1 -
\frac{2,3}{4,75} \approx 0,516$.

**Exemplo 3:** Resolva as equações normais com $\mathbf{X} =
\begin{pmatrix} 1 & 0 \\ 1 & 1 \\ 1 & 2 \end{pmatrix}$ e $\mathbf{y} = (1,
2, 4)$.

$$
\mathbf{X}^\top\mathbf{X} = \begin{pmatrix} 3 & 3 \\ 3 & 5 \end{pmatrix},
\quad \mathbf{X}^\top\mathbf{y} = \begin{pmatrix} 7 \\ 10 \end{pmatrix},
\quad \mathbf{w} = \frac{1}{6}\begin{pmatrix} 5 & -3 \\ -3 & 3
\end{pmatrix}\begin{pmatrix} 7 \\ 10 \end{pmatrix} = \begin{pmatrix} 5/6 \\
3/2 \end{pmatrix}
$$

**Exemplo 4:** Para os dados do exemplo 3, faça um passo de GD a partir de
$\mathbf{w} = \mathbf{0}$ com $\eta = 0,1$.

$\nabla = \frac{2}{3}\mathbf{X}^\top(\mathbf{0} - \mathbf{y}) =
\frac{2}{3}(-7, -10) \approx (-4,667;\ -6,667)$, logo $\mathbf{w}_1 \approx
(0,467;\ 0,667)$.

**Exemplo 5:** Com $\mathbf{w} = (0,5;\ -1;\ 2)$, $b = 1$ e $\mathbf{x} =
(2;\ 1;\ 0,5)$, calcule $\hat{y}$.

$$
\hat{y} = 1 - 1 + 1 + 1 = 2
$$

#### Exercícios de fixação

1. Ajuste uma reta a $x = (0, 1, 2)$, $y = (1, 3, 5)$.
2. Ajuste uma reta a $x = (1, 2, 3)$, $y = (2, 2, 5)$.
3. Calcule o MSE do modelo $\hat{y} = 2x$ em $x = (1, 2, 3)$, $y = (2, 5,
   5)$.
4. Calcule $R^2$ se $SQE = 2$ e $SQT = 10$.
5. Resolva as equações normais com $\mathbf{X} = \begin{pmatrix} 1 & 1 \\ 1
   & 2 \\ 1 & 3 \end{pmatrix}$ e $\mathbf{y} = (1, 2, 2)$.
6. Para $L(w) = \frac{1}{n}\sum(wx_i - y_i)^2$ com $x = (1, 2)$, $y = (2,
   3)$ e $w = 1$, calcule $L'(w)$.
7. Verifique que os resíduos do exercício 5 são ortogonais às colunas de
   $\mathbf{X}$.
8. Quantos parâmetros tem uma regressão linear com 100 variáveis de
   entrada e viés?
9. Dê um exemplo em que $\mathbf{X}^\top\mathbf{X}$ não é inversível e
   explique como o ridge resolve.
10. Interprete o coeficiente $3$ em $\text{preço} = 50 + 3 \cdot
    \text{área}$.

#### Gabarito

1. $\hat{\beta}_1 = 2$, $\hat{\beta}_0 = 1$ (ajuste perfeito)
2. $S_{xx} = 2$, $S_{xy} = 3$: $\hat{\beta}_1 = 1,5$, $\hat{\beta}_0 = 3 -
   3 = 0$
3. Resíduos $0, 1, -1$: $\frac{2}{3}$
4. $0,8$
5. $\mathbf{X}^\top\mathbf{X} = \begin{pmatrix} 3 & 6 \\ 6 & 14
   \end{pmatrix}$, $\mathbf{X}^\top\mathbf{y} = (5, 11)$: $\mathbf{w} =
   \left(\frac{2}{3}, \frac{1}{2}\right)$
6. $\frac{2}{2}[(1 - 2) \cdot 1 + (2 - 3) \cdot 2] = -3$
7. Resíduos $\left(-\frac{1}{6}, \frac{1}{3}, -\frac{1}{6}\right)$: soma
   $0$ e $-\frac{1}{6} + \frac{2}{3} - \frac{1}{2} = 0$
8. $101$
9. Colunas $(1, 2)$ e $(2, 4)$ (uma é o dobro da outra): posto 1, $\det = 0$.
   $\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I}$ é PD para $\lambda > 0$
10. Cada unidade a mais de área aumenta o preço previsto em 3, mantidas as
    demais variáveis

---

### 26. Regressão logística e softmax

#### Descrição

Para **classificar**, a saída linear é transformada em probabilidade: com a
**sigmoide** (duas classes) ou a **softmax** (várias classes). A camada
final de um LLM é exatamente uma regressão logística multinomial sobre o
vocabulário: projeta o estado oculto em *logits* e aplica a softmax. O
gradiente da entropia cruzada em relação aos *logits* tem a forma elegante
$\mathbf{q} - \mathbf{y}$.

#### Definições

- **Logit**: valor real antes da normalização, $z = \mathbf{w}^\top
  \mathbf{x} + b$
- **Regressão logística binária**: $P(y = 1 \mid \mathbf{x}) = \sigma(z)$.
  O logit é o **log-odds**: $z = \ln\frac{p}{1 - p}$
- **Fronteira de decisão**: $\{\mathbf{x} : z = 0\}$, um hiperplano
- **Entropia cruzada binária** (BCE):

$$
\ell = -[y\ln p + (1 - y)\ln(1 - p)]
$$

- **Softmax** de $\mathbf{z} \in \mathbb{R}^K$:

$$
\text{softmax}(\mathbf{z})_k = \frac{e^{z_k}}{\sum_{j = 1}^{K}e^{z_j}}
$$

- **Entropia cruzada categórica** com rótulo $y$: $\ell = -\ln q_y$
- **Log-sum-exp**: $\text{LSE}(\mathbf{z}) = \ln\sum_j e^{z_j}$

#### Fórmulas

- Gradientes (BCE e entropia cruzada com softmax):

$$
\frac{\partial\ell}{\partial z} = p - y, \qquad \nabla_{\mathbf{w}}\ell =
(p - y)\mathbf{x}, \qquad \nabla_{\mathbf{z}}\ell = \mathbf{q} - \mathbf{y}
$$

- Invariância a deslocamento (base da estabilidade numérica):

$$
\text{softmax}(\mathbf{z} + c) = \text{softmax}(\mathbf{z}), \qquad
\text{LSE}(\mathbf{z}) = m + \ln\sum_j e^{z_j - m}, \ m = \max_j z_j
$$

- Com duas classes: $\text{softmax}(z_1, z_2)_1 = \sigma(z_1 - z_2)$
- $\ell = -z_y + \text{LSE}(\mathbf{z})$

#### Exemplos resolvidos

**Exemplo 1:** Com $\mathbf{w} = (2, -1)$, $b = 0,5$ e $\mathbf{x} = (1,
3)$, calcule $P(y = 1)$.

$z = 2 - 3 + 0,5 = -0,5$ e $\sigma(-0,5) \approx 0,3775$.

**Exemplo 2:** Se o rótulo é $y = 1$, calcule a BCE.

$$
-\ln 0,3775 \approx 0,9742
$$

**Exemplo 3:** Calcule os gradientes em relação a $\mathbf{w}$ e $b$.

$p - y = -0,6225$: $\nabla_{\mathbf{w}} = -0,6225(1, 3) = (-0,6225;\
-1,8675)$ e $\frac{\partial\ell}{\partial b} = -0,6225$.

**Exemplo 4:** Calcule $\text{softmax}(2, 1, 0)$.

$e^2 = 7,389$, $e^1 = 2,718$, $e^0 = 1$, soma $11,107$:

$$
(0,6652;\ 0,2447;\ 0,0900)
$$

**Exemplo 5:** Com rótulo na classe 1, calcule o gradiente da entropia
cruzada em relação aos *logits* do exemplo 4. Calcule também
$\text{softmax}(1000, 999, 998)$.

$\mathbf{q} - \mathbf{y} = (-0,3348;\ 0,2447;\ 0,0900)$: sobe o *logit*
correto e desce os demais. Calcular $e^{1000}$ estoura o ponto flutuante,
mas subtraindo o máximo obtém-se $\text{softmax}(0, -1, -2)$, igual ao do
exemplo 4.

#### Exercícios de fixação

1. Com $w = 3$, $b = -6$ e $x = 2$, calcule $P(y = 1)$. Onde fica a
   fronteira de decisão?
2. Calcule o log-odds de $p = 0,8$.
3. Calcule a BCE para $y = 0$ e $p = 0,9$.
4. Calcule $\text{softmax}(0, 0, 0, 0)$.
5. Calcule $\text{softmax}(1, 2, 3)$.
6. Prove que $\text{softmax}(\mathbf{z} + c) = \text{softmax}(\mathbf{z})$.
7. Calcule a entropia cruzada do exercício 5 com rótulo na classe 3.
8. Calcule o gradiente em relação aos *logits* no exercício 7.
9. Mostre que, com duas classes, a softmax se reduz a uma sigmoide.
10. Calcule $\text{LSE}(1000, 1000)$ de forma estável.

#### Gabarito

1. $\sigma(0) = 0,5$; fronteira em $x = 2$
2. $\ln 4 \approx 1,386$
3. $-\ln 0,1 \approx 2,3026$
4. $(0,25;\ 0,25;\ 0,25;\ 0,25)$
5. $(0,0900;\ 0,2447;\ 0,6652)$
6. $\frac{e^{z_k + c}}{\sum_j e^{z_j + c}} = \frac{e^ce^{z_k}}{e^c\sum_j
   e^{z_j}}$
7. $-\ln 0,6652 \approx 0,4076$
8. $(0,0900;\ 0,2447;\ -0,3348)$
9. $\frac{e^{z_1}}{e^{z_1} + e^{z_2}} = \frac{1}{1 + e^{-(z_1 - z_2)}} =
   \sigma(z_1 - z_2)$
10. $1000 + \ln(e^0 + e^0) = 1000 + \ln 2 \approx 1000,6931$

---

### 27. Redes neurais e funções de ativação

#### Descrição

Uma **rede neural** empilha camadas, cada uma fazendo uma transformação
linear seguida de uma **ativação não linear**. Sem a não linearidade, a rede
inteira colapsaria numa única transformação linear. Com ela, redes
suficientemente largas aproximam qualquer função contínua (teorema da
aproximação universal). O bloco *feed-forward* (FFN) de um Transformer é
exatamente uma rede de duas camadas aplicada a cada *token*.

#### Definições

- **Neurônio**: $a = \phi(\mathbf{w}^\top\mathbf{x} + b)$, com pesos
  $\mathbf{w}$, viés $b$ e ativação $\phi$
- **Perceptron**: neurônio com ativação degrau, $\phi(z) = \mathbb{1}[z \ge
  0]$
- **Camada densa**: $\mathbf{h} = \phi(\mathbf{W}\mathbf{x} + \mathbf{b})$,
  com $\mathbf{W} \in \mathbb{R}^{n_{out} \times n_{in}}$
- **MLP** (*multilayer perceptron*) com $L$ camadas:

$$
\mathbf{h}^{(0)} = \mathbf{x}, \qquad \mathbf{h}^{(l)} =
\phi\left(\mathbf{W}^{(l)}\mathbf{h}^{(l - 1)} + \mathbf{b}^{(l)}\right),
\qquad \hat{\mathbf{y}} = \mathbf{W}^{(L)}\mathbf{h}^{(L - 1)} +
\mathbf{b}^{(L)}
$$

- **Profundidade**: número de camadas; **largura**: número de neurônios
  por camada
- **Linearmente separável**: as classes podem ser separadas por um
  hiperplano. O XOR **não** é
- **Teorema da aproximação universal**: uma rede com uma camada oculta e
  ativação não polinomial aproxima qualquer função contínua num compacto,
  com erro arbitrariamente pequeno, se tiver neurônios suficientes
- **FFN do Transformer**: $\text{FFN}(\mathbf{x}) =
  \mathbf{W}_2\,\phi(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1) +
  \mathbf{b}_2$, com dimensão interna $d_{ff}$ (tipicamente $4d$)
- **SwiGLU** (LLaMA e outros):

$$
\text{FFN}_{\text{SwiGLU}}(\mathbf{x}) = \mathbf{W}_2\left(\text{SiLU}(
\mathbf{W}_1\mathbf{x}) \odot \mathbf{W}_3\mathbf{x}\right)
$$

#### Fórmulas

- Composição de camadas lineares é linear:

$$
\mathbf{W}_2(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2 =
(\mathbf{W}_2\mathbf{W}_1)\mathbf{x} + (\mathbf{W}_2\mathbf{b}_1 +
\mathbf{b}_2)
$$

- Parâmetros de um MLP com larguras $n_0, n_1, \ldots, n_L$:

$$
\sum_{l = 1}^{L}(n_{l - 1}n_l + n_l)
$$

- Parâmetros da FFN: $2dd_{ff} + d_{ff} + d$ (com vieses); da SwiGLU:
  $3dd_{ff}$ (sem vieses)

#### Exemplos resolvidos

**Exemplo 1:** Calcule a saída de um neurônio ReLU com $\mathbf{w} =
(0,5;\ -0,3)$, $b = 0,1$ e $\mathbf{x} = (2, 1)$.

$z = 1 - 0,3 + 0,1 = 0,8$ e $\text{ReLU}(0,8) = 0,8$.

**Exemplo 2:** Mostre que duas camadas lineares sem ativação equivalem a uma.

Pela fórmula acima, $\mathbf{W} = \mathbf{W}_2\mathbf{W}_1$ e $\mathbf{b} =
\mathbf{W}_2\mathbf{b}_1 + \mathbf{b}_2$: profundidade sem não linearidade
não aumenta a expressividade.

**Exemplo 3:** Construa uma rede ReLU que calcula o XOR.

$h_1 = \text{ReLU}(x_1 + x_2)$, $h_2 = \text{ReLU}(x_1 + x_2 - 1)$, $y = h_1
- 2h_2$.

| $(x_1, x_2)$ | $h_1$ | $h_2$ | $y$ |
| ------------ | ----- | ----- | --- |
| $(0, 0)$     | 0     | 0     | 0   |
| $(1, 0)$     | 1     | 0     | 1   |
| $(0, 1)$     | 1     | 0     | 1   |
| $(1, 1)$     | 2     | 1     | 0   |

**Exemplo 4:** Faça o *forward* de um MLP com $\mathbf{x} = (1, 2)$,
$\mathbf{W}_1 = \begin{pmatrix} 1 & -1 \\ 0 & 1 \\ 2 & 0 \end{pmatrix}$,
$\mathbf{b}_1 = (0, -1, -3)$, ReLU, $\mathbf{W}_2 = (1, 1, 1)$ e $b_2 =
0,5$.

$\mathbf{z}_1 = (1 - 2, 2 - 1, 2 - 3) = (-1, 1, -1)$, $\mathbf{h} = (0, 1,
0)$ e $y = 1 + 0,5 = 1,5$.

**Exemplo 5:** Conte os parâmetros de um MLP $784 \to 256 \to 128 \to 10$.

$$
(784 \cdot 256 + 256) + (256 \cdot 128 + 128) + (128 \cdot 10 + 10) =
200.960 + 32.896 + 1.290 = 235.146
$$

#### Exercícios de fixação

1. Calcule a saída de um neurônio sigmoide com $\mathbf{w} = (1, 1)$, $b =
   -1$ e $\mathbf{x} = (0,5;\ 0,5)$.
2. Verifique que o perceptron com $\mathbf{w} = (1, 1)$ e $b = -1,5$
   calcula o AND lógico.
3. Prove que nenhum perceptron calcula o XOR.
4. Conte os parâmetros de um MLP $10 \to 20 \to 1$.
5. Calcule $\tanh(\mathbf{W}\mathbf{x} + \mathbf{b})$ com $\mathbf{W} =
   \begin{pmatrix} 2 & 1 \\ 1 & 3 \end{pmatrix}$, $\mathbf{x} = (1, -1)$ e
   $\mathbf{b} = (0, 1)$.
6. Conte os parâmetros da FFN (com vieses) de um Transformer com $d = 768$
   e $d_{ff} = 3072$.
7. Conte os parâmetros de uma FFN SwiGLU com $d = 4096$ e $d_{ff} =
   11008$.
8. Por que redes profundas preferem ReLU a sigmoide nas camadas ocultas?
9. Escreva $|x|$ usando ReLUs.
10. Qual a forma de $\mathbf{W}$ numa camada $\mathbf{y} =
    \mathbf{W}\mathbf{x}$ que leva $\mathbb{R}^{512}$ em
    $\mathbb{R}^{2048}$?

#### Gabarito

1. $z = 0$: $\sigma(0) = 0,5$
2. $(1, 1)$: $z = 0,5 \ge 0 \to 1$; $(1, 0)$ e $(0, 1)$: $z = -0,5 \to 0$;
   $(0, 0)$: $z = -1,5 \to 0$
3. Exigiria $b < 0$, $w_1 + b \ge 0$, $w_2 + b \ge 0$ e $w_1 + w_2 + b <
   0$. Somando a 2ª e a 3ª: $w_1 + w_2 + b \ge -b > 0$, contradição
4. $(10 \cdot 20 + 20) + (20 + 1) = 241$
5. $\mathbf{W}\mathbf{x} + \mathbf{b} = (1, -1)$: $(0,7616;\ -0,7616)$
6. $2 \cdot 768 \cdot 3072 + 3072 + 768 = 4.722.432$
7. $3 \cdot 4096 \cdot 11008 = 135.266.304$
8. A derivada da ReLU é 1 para entradas positivas; a da sigmoide é no
   máximo $0,25$, e o produto de muitas delas faz o gradiente desaparecer
9. $|x| = \text{ReLU}(x) + \text{ReLU}(-x)$
10. $2048 \times 512$

---

### 28. Backpropagation

#### Descrição

O **backpropagation** calcula o gradiente da perda em relação a **todos**
os parâmetros com um custo de apenas cerca de duas vezes o do *forward*. É
a regra da cadeia aplicada sistematicamente no grafo computacional, de
trás para frente, reaproveitando resultados intermediários. Frameworks como
PyTorch e JAX fazem isso automaticamente (**diferenciação automática** em
modo reverso), mas entender o mecanismo é indispensável para diagnosticar
gradientes que somem, explodem ou "morrem".

#### Definições

- **Forward pass**: calcula e guarda as ativações de cada camada até a
  perda
- **Backward pass**: propaga $\frac{\partial L}{\partial(\cdot)}$ da saída
  para a entrada
- **Gradiente local**: derivada de um nó em relação às suas entradas
- **Gradiente a montante** (*upstream*): $\frac{\partial L}{\partial
  \text{saída do nó}}$. Regra: gradiente a jusante = local $\times$ a
  montante
- **Sinal de erro** da camada $l$: $\boldsymbol{\delta}^{(l)} = \frac{\partial
  L}{\partial\mathbf{z}^{(l)}}$, com $\mathbf{z}^{(l)} =
  \mathbf{W}^{(l)}\mathbf{h}^{(l - 1)} + \mathbf{b}^{(l)}$
- Regras dos nós: **soma** distribui o gradiente igualmente; **produto**
  troca os fatores; **máximo** envia o gradiente só para o maior
- **Gradientes que desaparecem/explodem**: o gradiente na camada 1 é um
  produto de $L$ Jacobianas; se elas encolhem (ou esticam) vetores, o
  produto vai a zero (ou ao infinito)

#### Fórmulas

- Equações do *backprop* num MLP:

$$
\boldsymbol{\delta}^{(L)} = \nabla_{\mathbf{z}^{(L)}}L, \qquad
\boldsymbol{\delta}^{(l)} = \left(\mathbf{W}^{(l + 1)\top}
\boldsymbol{\delta}^{(l + 1)}\right) \odot \phi'(\mathbf{z}^{(l)})
$$

$$
\nabla_{\mathbf{W}^{(l)}}L = \boldsymbol{\delta}^{(l)}\mathbf{h}^{(l -
1)\top}, \qquad \nabla_{\mathbf{b}^{(l)}}L = \boldsymbol{\delta}^{(l)}
$$

- Com lote: $\nabla_{\mathbf{W}}L = \boldsymbol{\Delta}^\top\mathbf{H}$
  (soma dos produtos externos dos exemplos)
- Conexão residual $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$:

$$
\frac{\partial\mathbf{y}}{\partial\mathbf{x}} = \mathbf{I} +
\frac{\partial F}{\partial\mathbf{x}}
$$

  o termo $\mathbf{I}$ cria uma "estrada" para o gradiente

#### Exemplos resolvidos

**Exemplo 1:** Para $f = (x + y)z$ com $x = -2$, $y = 5$ e $z = -4$,
calcule os gradientes.

*Forward*: $q = x + y = 3$, $f = qz = -12$. *Backward*:
$\frac{\partial f}{\partial z} = q = 3$, $\frac{\partial f}{\partial q} = z =
-4$, e a soma distribui: $\frac{\partial f}{\partial x} = \frac{\partial
f}{\partial y} = -4$.

**Exemplo 2:** Um neurônio $a = \sigma(wx + b)$ com perda $L = (a - t)^2$,
$w = 1$, $b = 0$, $x = 2$ e $t = 1$. Calcule $\frac{\partial L}{\partial w}$
e $\frac{\partial L}{\partial b}$.

$z = 2$, $a = 0,8808$; $\frac{\partial L}{\partial a} = 2(a - t) =
-0,2384$; $\frac{\partial a}{\partial z} = a(1 - a) = 0,1050$;
$\frac{\partial L}{\partial z} = -0,02503$. Logo $\frac{\partial
L}{\partial w} = -0,02503 \cdot 2 = -0,05006$ e $\frac{\partial L}{\partial
b} = -0,02503$.

**Exemplo 3:** Rede $\mathbf{x} = (1, 2)$, $\mathbf{W}_1 = \begin{pmatrix} 1
& 0 \\ -1 & 1 \end{pmatrix}$, ReLU, $\mathbf{w}_2 = (2, 1)$, $y =
\mathbf{w}_2^\top\mathbf{h}$, $L = \frac{1}{2}(y - t)^2$ com $t = 1$.
Calcule $\nabla_{\mathbf{w}_2}L$ e $\nabla_{\mathbf{W}_1}L$ (sem vieses).

*Forward*: $\mathbf{z}_1 = (1, 1)$, $\mathbf{h} = (1, 1)$, $y = 3$, $L = 2$.
*Backward*: $\frac{\partial L}{\partial y} = 2$;
$\nabla_{\mathbf{w}_2} = 2\mathbf{h} = (2, 2)$;
$\nabla_{\mathbf{h}} = 2\mathbf{w}_2 = (4, 2)$;
$\boldsymbol{\delta}_1 = (4, 2) \odot (1, 1) = (4, 2)$;

$$
\nabla_{\mathbf{W}_1} = \boldsymbol{\delta}_1\mathbf{x}^\top =
\begin{pmatrix} 4 & 8 \\ 2 & 4 \end{pmatrix}
$$

**Exemplo 4:** Na última camada de um classificador, $\mathbf{h} = (1,
2)$, $\mathbf{W} = \mathbf{I}_2$, $\mathbf{z} = \mathbf{W}\mathbf{h}$, softmax
e entropia cruzada com rótulo na classe 1. Calcule $\nabla_{\mathbf{W}}L$.

$\mathbf{q} = \text{softmax}(1, 2) = (0,2689;\ 0,7311)$ e
$\boldsymbol{\delta} = \mathbf{q} - \mathbf{y} = (-0,7311;\ 0,7311)$:

$$
\nabla_{\mathbf{W}}L = \boldsymbol{\delta}\mathbf{h}^\top = \begin{pmatrix}
-0,7311 & -1,4621 \\ 0,7311 & 1,4621 \end{pmatrix}
$$

**Exemplo 5:** Estime o fator de encolhimento do gradiente ao atravessar 10
camadas sigmoide (pesos iguais a 1).

Cada camada multiplica por, no máximo, $\sigma' \le 0,25$:

$$
0,25^{10} \approx 9,5 \cdot 10^{-7}
$$

O gradiente praticamente desaparece nas primeiras camadas.

#### Exercícios de fixação

1. Para $f = xy + z$ com $x = 2$, $y = 3$ e $z = 4$, calcule $\nabla f$.
2. Para $f = (ab)^2$ com $a = 1$ e $b = 2$, calcule $\frac{\partial
   f}{\partial a}$ e $\frac{\partial f}{\partial b}$.
3. Para $f = \max(x, y)$ com $x = 3$ e $y = 5$, calcule $\nabla f$.
4. Para $y = \text{ReLU}(wx + b)$ e $L = (y - t)^2$, com $w = 2$, $b = -1$,
   $x = 1$ e $t = 3$, calcule $\frac{\partial L}{\partial w}$ e
   $\frac{\partial L}{\partial b}$.
5. Repita o exercício 4 com $x = -1$. O que aconteceu?
6. Para $\mathbf{z} = \mathbf{W}\mathbf{h} + \mathbf{b}$ com
   $\boldsymbol{\delta} = (1, -2)$ e $\mathbf{h} = (3, 1)$, calcule
   $\nabla_{\mathbf{W}}L$ e $\nabla_{\mathbf{b}}L$.
7. Com $\mathbf{W} = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}$ e
   $\boldsymbol{\delta} = (1, -1)$, calcule $\nabla_{\mathbf{h}}L$.
8. Numa rede de 50 blocos residuais escalares $y = x + F(x)$ com $F' =
   0,01$, qual o fator do gradiente? E sem as conexões residuais ($y =
   F(x)$)?
9. Verifique o gradiente de $f(w) = w^3$ em $w = 1$ por diferença central
   com $h = 10^{-3}$.
10. Por que o *backprop* precisa guardar as ativações do *forward*? Qual a
    consequência para a memória durante o treino?

#### Gabarito

1. $(y, x, 1) = (3, 2, 1)$
2. $2ab \cdot b = 8$ e $2ab \cdot a = 4$
3. $(0, 1)$
4. $z = 1$, $y = 1$, $\frac{\partial L}{\partial y} = -4$, ReLU passa:
   $\frac{\partial L}{\partial w} = -4 \cdot 1 = -4$ e $\frac{\partial
   L}{\partial b} = -4$
5. $z = -3 < 0$: $y = 0$ e todos os gradientes são zero (neurônio
   "morto" para essa entrada)
6. $\nabla_{\mathbf{W}} = \begin{pmatrix} 3 & 1 \\ -6 & -2 \end{pmatrix}$ e
   $\nabla_{\mathbf{b}} = (1, -2)$
7. $\mathbf{W}^\top\boldsymbol{\delta} = (1 - 3, 2 - 4) = (-2, -2)$
8. $1,01^{50} \approx 1,645$; sem residual, $0,01^{50} = 10^{-100}$
9. $\frac{1,003003001 - 0,997002999}{0,002} = 3,000001$; exato: $3$
10. As derivadas locais (ex.: $\phi'(\mathbf{z})$ e $\mathbf{h}^{(l - 1)}$
    em $\nabla_{\mathbf{W}}$) dependem dos valores do *forward*. A memória
    cresce com profundidade, lote e comprimento de sequência (daí técnicas
    como *gradient checkpointing*)

---

### 29. Inicialização e normalização

#### Descrição

Para que uma rede profunda treine, os sinais (no *forward*) e os gradientes
(no *backward*) não podem explodir nem desaparecer. A **inicialização**
escolhe a variância dos pesos para preservar a escala entre camadas, e a
**normalização** (BatchNorm, LayerNorm, RMSNorm) reescala as ativações
durante o treino. Todo Transformer moderno usa LayerNorm ou RMSNorm em cada
bloco.

#### Definições

- **Quebra de simetria**: se todos os pesos começam iguais, todos os
  neurônios de uma camada recebem o mesmo gradiente e permanecem iguais.
  Por isso a inicialização é aleatória
- **Xavier/Glorot** (para tanh/sigmoide): $\text{Var}(w) = \frac{2}{n_{in} +
  n_{out}}$
- **He/Kaiming** (para ReLU): $\text{Var}(w) = \frac{2}{n_{in}}$
- **BatchNorm**: normaliza cada característica usando média e variância
  **do lote**
- **LayerNorm**: normaliza cada exemplo (cada *token*) usando média e
  variância **das suas próprias características**
- **RMSNorm**: como a LayerNorm, mas sem subtrair a média (só divide pela
  raiz da média dos quadrados)
- $\boldsymbol{\gamma}$ (escala) e $\boldsymbol{\beta}$ (deslocamento) são
  parâmetros aprendidos; $\varepsilon$ é uma pequena constante de
  estabilidade
- **Pre-LN** (padrão atual): normaliza antes de cada subcamada,
  $\mathbf{x} + F(\text{LN}(\mathbf{x}))$. **Post-LN** (original):
  $\text{LN}(\mathbf{x} + F(\mathbf{x}))$

#### Fórmulas

- Propagação de variância (pesos e entradas independentes, média zero):

$$
\text{Var}(z) = n_{in}\,\text{Var}(w)\,\text{Var}(x)
$$

  Para preservar a escala: $\text{Var}(w) = \frac{1}{n_{in}}$ (a ReLU zera
  metade das entradas, daí o fator 2 do He)

- Uniforme de Xavier: $w \sim U\left[-\sqrt{\frac{6}{n_{in} + n_{out}}},
  \sqrt{\frac{6}{n_{in} + n_{out}}}\right]$
- LayerNorm de $\mathbf{x} \in \mathbb{R}^d$:

$$
\mu = \frac{1}{d}\sum_{i = 1}^{d}x_i, \quad \sigma^2 = \frac{1}{d}\sum_{i =
1}^{d}(x_i - \mu)^2, \quad y_i = \gamma_i\frac{x_i - \mu}{\sqrt{\sigma^2 +
\varepsilon}} + \beta_i
$$

- RMSNorm:

$$
y_i = \gamma_i\frac{x_i}{\sqrt{\frac{1}{d}\sum_j x_j^2 + \varepsilon}}
$$

#### Exemplos resolvidos

**Exemplo 1:** Com $n_{in} = 100$ e $\text{Var}(x) = 1$, compare
$\text{Var}(w) = 0,01$ e $\text{Var}(w) = 0,1$ ao longo de 10 camadas
lineares.

Com $0,01$: $\text{Var}(z) = 100 \cdot 0,01 = 1$ em todas as camadas. Com
$0,1$: o fator é 10 por camada, chegando a $10^{10}$ — explosão.

**Exemplo 2:** Calcule a inicialização de Xavier para uma camada $256 \to
128$.

$\text{Var} = \frac{2}{384} \approx 0,00521$, desvio $\approx 0,0722$; na
versão uniforme, limite $\sqrt{\frac{6}{384}} = 0,125$.

**Exemplo 3:** Calcule a inicialização de He para $n_{in} = 512$.

$\text{Var} = \frac{2}{512} \approx 0,0039$, desvio $0,0625$.

**Exemplo 4:** Aplique LayerNorm ($\gamma = 1$, $\beta = 0$, $\varepsilon
\approx 0$) a $\mathbf{x} = (1, 2, 3, 6)$.

$\mu = 3$, $\sigma^2 = \frac{4 + 1 + 0 + 9}{4} = 3,5$, $\sigma \approx
1,8708$:

$$
\mathbf{y} \approx (-1,0690;\ -0,5345;\ 0;\ 1,6036)
$$

**Exemplo 5:** Aplique RMSNorm ($\gamma = 1$) ao mesmo vetor.

$\text{RMS} = \sqrt{\frac{1 + 4 + 9 + 36}{4}} = \sqrt{12,5} \approx
3,5355$:

$$
\mathbf{y} \approx (0,2828;\ 0,5657;\ 0,8485;\ 1,6971)
$$

#### Exercícios de fixação

1. Por que não se inicializam todos os pesos com zero?
2. Calcule a variância e o desvio de Xavier para uma camada $100 \to 100$.
3. Calcule o desvio de He para $n_{in} = 2048$.
4. Calcule $\text{Var}(z)$ com $n_{in} = 50$, $\text{Var}(w) = 0,04$ e
   $\text{Var}(x) = 2$.
5. Aplique LayerNorm ($\gamma = 1$, $\beta = 0$) a $(2, 4, 6)$.
6. Repita o exercício 5 com $\gamma = 2$ e $\beta = 1$.
7. Uma característica vale $10, 20, 30, 40$ nos 4 exemplos de um lote.
   Aplique a normalização do BatchNorm.
8. Aplique RMSNorm ($\gamma = 1$) a $(3, 4)$.
9. Prove que a saída da LayerNorm (com $\gamma = 1$, $\beta = 0$,
   $\varepsilon = 0$) tem média 0 e variância 1.
10. Quantos parâmetros aprendíveis têm uma LayerNorm e uma RMSNorm com
    $d = 4096$?

#### Gabarito

1. Simetria: neurônios idênticos recebem gradientes idênticos e nunca se
   diferenciam
2. $\frac{2}{200} = 0,01$; desvio $0,1$
3. $\sqrt{\frac{2}{2048}} = \frac{1}{32} = 0,03125$
4. $50 \cdot 0,04 \cdot 2 = 4$
5. $\mu = 4$, $\sigma^2 = \frac{8}{3}$, $\sigma \approx 1,633$: $(-1,2247;\
   0;\ 1,2247)$
6. $(-1,4495;\ 1;\ 3,4495)$
7. $\mu = 25$, $\sigma^2 = 125$, $\sigma \approx 11,18$: $(-1,342;\
   -0,447;\ 0,447;\ 1,342)$
8. $\text{RMS} = \sqrt{12,5} \approx 3,5355$: $(0,8485;\ 1,1314)$
9. Média: $\frac{1}{d}\sum\frac{x_i - \mu}{\sigma} = \frac{1}{\sigma}(\mu -
   \mu) = 0$. Variância: $\frac{1}{d}\sum\frac{(x_i -
   \mu)^2}{\sigma^2} = \frac{\sigma^2}{\sigma^2} = 1$
10. LayerNorm: $2d = 8192$; RMSNorm: $d = 4096$

---

### 30. Convolução

#### Descrição

A **convolução** aplica o mesmo pequeno filtro em todas as posições de uma
entrada, detectando padrões locais (bordas, texturas, n-gramas). O
**compartilhamento de pesos** torna as CNNs muito mais econômicas que
camadas densas e dá a elas **equivariância à translação**. CNNs dominaram
a visão computacional, e convoluções 1D aparecem em modelos de áudio, de
sequência e em arquiteturas híbridas com Transformers.

#### Definições

- **Convolução discreta** (matemática):

$$
(f * g)[n] = \sum_m f[m]\,g[n - m]
$$

- **Correlação cruzada** (o que as bibliotecas de DL chamam de
  "convolução"):

$$
y[i] = \sum_{m = 0}^{k - 1}x[i + m]\,w[m], \qquad Y[i, j] = \sum_{m}\sum_{n}
X[i + m, j + n]\,K[m, n]
$$

- **Kernel/filtro**: matriz de pesos $k \times k$
- **Stride** $s$: passo entre aplicações do filtro
- **Padding** $p$: bordas de zeros adicionadas à entrada
- **Canais**: a entrada tem $C_{in}$ canais e cada um dos $C_{out}$ filtros
  tem forma $k \times k \times C_{in}$
- **Pooling**: resume regiões (máximo ou média), reduzindo a resolução
- **Campo receptivo**: região da entrada que influencia uma saída
- **Equivariância à translação**: deslocar a entrada desloca a saída da
  mesma forma

#### Fórmulas

- Tamanho da saída:

$$
n_{out} = \left\lfloor\frac{n + 2p - k}{s}\right\rfloor + 1
$$

- Parâmetros de uma camada convolucional 2D:

$$
k_h k_w C_{in} C_{out} + C_{out}
$$

- Campo receptivo de $L$ convoluções $k \times k$ empilhadas com stride 1:
  $1 + L(k - 1)$
- Convolução $1 \times 1$: camada linear aplicada a cada posição

#### Exemplos resolvidos

**Exemplo 1:** Calcule a correlação cruzada de $\mathbf{x} = (1, 2, 3, 4,
5)$ com $\mathbf{w} = (1, 0, -1)$.

$$
(1 - 3,\ 2 - 4,\ 3 - 5) = (-2, -2, -2)
$$

O filtro mede a "inclinação" local (detector de bordas).

**Exemplo 2:** Calcule a correlação cruzada de $\mathbf{X} =
\begin{pmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \\ 7 & 8 & 9 \end{pmatrix}$ com
$\mathbf{K} = \begin{pmatrix} 1 & 0 \\ 0 & -1 \end{pmatrix}$.

Cada saída é $X[i, j] - X[i + 1, j + 1]$: $1 - 5$, $2 - 6$, $4 - 8$, $5 -
9$:

$$
\mathbf{Y} = \begin{pmatrix} -4 & -4 \\ -4 & -4 \end{pmatrix}
$$

**Exemplo 3:** Calcule o tamanho da saída para $n = 32$, $k = 5$, $p = 2$,
com $s = 1$ e com $s = 2$.

$s = 1$: $\frac{32 + 4 - 5}{1} + 1 = 32$ (*padding* "same"). $s = 2$:
$\lfloor\frac{31}{2}\rfloor + 1 = 16$.

**Exemplo 4:** Compare os parâmetros de uma convolução $3 \times 3$ de 64
para 128 canais com uma camada densa entre mapas $32 \times 32$.

- Convolução: $3 \cdot 3 \cdot 64 \cdot 128 + 128 = 73.856$
- Densa: $(32 \cdot 32 \cdot 64) \cdot (32 \cdot 32 \cdot 128) = 65.536
  \cdot 131.072 \approx 8,6 \cdot 10^9$

**Exemplo 5:** Aplique *max pooling* $2 \times 2$ com stride 2 a
$\begin{pmatrix} 1 & 3 & 2 & 4 \\ 5 & 6 & 1 & 2 \\ 7 & 2 & 9 & 0 \\ 1 & 8
& 3 & 4 \end{pmatrix}$.

$$
\begin{pmatrix} 6 & 4 \\ 8 & 9 \end{pmatrix}
$$

#### Exercícios de fixação

1. Calcule a correlação cruzada de $(2, 0, 1, 3)$ com $(1, 1)$.
2. Calcule a correlação cruzada de $(1, 2, 3)$ com $(1, 2, 1)$ usando
   *padding* 1.
3. Qual o tamanho da saída para $n = 28$, $k = 3$, $p = 0$, $s = 1$?
4. Qual o tamanho da saída para $n = 224$, $k = 7$, $p = 3$, $s = 2$?
5. Quantos parâmetros tem uma convolução $5 \times 5$ de 3 para 16 canais?
6. Qual o campo receptivo de 3 convoluções $3 \times 3$ empilhadas com
   stride 1?
7. Aplique *average pooling* $2 \times 2$ a $\begin{pmatrix} 1 & 3 \\ 5 & 7
   \end{pmatrix}$.
8. Calcule a correlação cruzada de $\begin{pmatrix} 0 & 1 & 2 \\ 3 & 4 & 5
   \\ 6 & 7 & 8 \end{pmatrix}$ com $\begin{pmatrix} 1 & 1 \\ 1 & 1
   \end{pmatrix}$.
9. Mostre a equivariância à translação: correlacione $(0, 1, 2, 0, 0)$ e
   $(0, 0, 1, 2, 0)$ com $(1, -1)$.
10. Quantos parâmetros tem uma convolução $1 \times 1$ de 256 para 64
    canais? A que ela equivale?

#### Gabarito

1. $(2, 1, 4)$
2. Entrada $(0, 1, 2, 3, 0)$: $(4, 8, 8)$
3. $26$
4. $\lfloor\frac{223}{2}\rfloor + 1 = 112$
5. $5 \cdot 5 \cdot 3 \cdot 16 + 16 = 1.216$
6. $1 + 3 \cdot 2 = 7$
7. $4$
8. $\begin{pmatrix} 8 & 12 \\ 20 & 24 \end{pmatrix}$
9. $(-1, -1, 2, 0)$ e $(0, -1, -1, 2)$: a saída é deslocada de uma posição,
   como a entrada
10. $256 \cdot 64 + 64 = 16.448$; uma camada densa aplicada a cada pixel

---

### 31. Redes recorrentes

#### Descrição

Antes dos Transformers, sequências (texto, fala) eram processadas por
**redes recorrentes** (RNNs), que leem um elemento por vez e mantêm um
**estado oculto** como memória. Elas sofrem com gradientes que desaparecem
ou explodem ao longo do tempo, o que motivou a **LSTM** e a **GRU**, com
portas que controlam o fluxo de informação. Entender as limitações das RNNs
(processamento sequencial, dificuldade com dependências longas) explica por
que a atenção as substituiu.

#### Definições

- **RNN simples** (Elman):

$$
\mathbf{h}_t = \tanh(\mathbf{W}_{hh}\mathbf{h}_{t - 1} +
\mathbf{W}_{xh}\mathbf{x}_t + \mathbf{b}), \qquad \mathbf{y}_t =
\mathbf{W}_{hy}\mathbf{h}_t
$$

  Os mesmos pesos são usados em todos os passos de tempo

- **BPTT** (*backpropagation through time*): *backprop* no grafo
  "desenrolado" no tempo
- **LSTM**: estado de célula $\mathbf{c}_t$ e portas de esquecimento
  ($\mathbf{f}$), entrada ($\mathbf{i}$) e saída ($\mathbf{o}$), cada uma
  $\sigma(\mathbf{W}[\mathbf{h}_{t - 1}, \mathbf{x}_t] + \mathbf{b})$
- **GRU**: versão simplificada com portas de atualização ($\mathbf{z}$) e
  de reinício ($\mathbf{r}$)

#### Fórmulas

- Gradiente ao longo do tempo:

$$
\frac{\partial\mathbf{h}_T}{\partial\mathbf{h}_1} = \prod_{t =
2}^{T}\text{diag}(\tanh'(\mathbf{a}_t))\,\mathbf{W}_{hh}
$$

  Se $\rho(\mathbf{W}_{hh}) < 1$, tende a desaparecer; se é grande, pode
  explodir

- LSTM:

$$
\tilde{\mathbf{c}}_t = \tanh(\mathbf{W}_c[\mathbf{h}_{t - 1},
\mathbf{x}_t] + \mathbf{b}_c), \qquad \mathbf{c}_t = \mathbf{f}_t \odot
\mathbf{c}_{t - 1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t, \qquad
\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)
$$

  Como $\frac{\partial\mathbf{c}_t}{\partial\mathbf{c}_{t - 1}} =
  \text{diag}(\mathbf{f}_t)$, com $\mathbf{f} \approx 1$ o gradiente
  atravessa muitos passos

- GRU: $\mathbf{h}_t = (1 - \mathbf{z}_t) \odot \mathbf{h}_{t - 1} +
  \mathbf{z}_t \odot \tilde{\mathbf{h}}_t$
- Parâmetros: RNN $d_h(d_x + d_h + 1)$; LSTM $4d_h(d_x + d_h + 1)$; GRU
  $3d_h(d_x + d_h + 1)$

#### Exemplos resolvidos

**Exemplo 1:** Uma RNN escalar $h_t = \tanh(0,5h_{t - 1} + x_t)$, com $h_0 =
0$, recebe $x = (1, 0, -1)$. Calcule os estados.

- $h_1 = \tanh(1) = 0,7616$
- $h_2 = \tanh(0,3808) = 0,3634$
- $h_3 = \tanh(0,1817 - 1) = \tanh(-0,8183) = -0,6741$

**Exemplo 2:** Numa RNN linear escalar $h_t = wh_{t - 1}$, calcule
$\frac{\partial h_{20}}{\partial h_0}$ para $w = 0,5$ e $w = 1,5$.

$0,5^{20} \approx 9,5 \cdot 10^{-7}$ (desaparece) e $1,5^{20} \approx
3325$ (explode).

**Exemplo 3:** Calcule um passo de uma LSTM escalar com $f = 0,9$, $i =
0,2$, $\tilde{c} = 0,5$, $c_{t - 1} = 1$ e $o = 0,8$.

$c_t = 0,9 + 0,1 = 1$ e $h_t = 0,8\tanh(1) = 0,6093$.

**Exemplo 4:** Conte os parâmetros de uma RNN e de uma LSTM com $d_x = 10$ e
$d_h = 20$.

RNN: $20 \cdot (10 + 20 + 1) = 620$. LSTM: $4 \cdot 620 = 2.480$.

**Exemplo 5:** Explique o "carrossel de erro constante" da LSTM com $f = 1$
e $i = 0$.

$c_t = c_{t - 1}$: a memória é preservada intacta e $\frac{\partial
c_t}{\partial c_{t - 1}} = 1$, então o gradiente não encolhe ao atravessar
os passos.

#### Exercícios de fixação

1. Para $h_t = \tanh(h_{t - 1} + x_t)$, $h_0 = 0$ e $x = (0,5;\ 0,5)$,
   calcule $h_1$ e $h_2$.
2. Na RNN linear $h_t = 0,9h_{t - 1}$, após quantos passos $h_t$ fica abaixo
   de 1% de $h_0$?
3. Calcule um passo de LSTM com $f = 0,5$, $i = 0,5$, $\tilde{c} = -1$, $c_{t
   - 1} = 2$ e $o = 1$.
4. Conte os parâmetros de uma LSTM com $d_x = d_h = 128$.
5. Por que uma RNN não pode ser paralelizada ao longo do tempo no
   treinamento?
6. Numa GRU, com $z = 0,3$, $h_{t - 1} = 1$ e $\tilde{h} = -1$, calcule $h_t$.
7. O gradiente de uma RNN tem norma 50 e o limite de *clipping* é 5. Qual o
   fator de escala aplicado?
8. $\mathbf{W}_{hh}$ tem autovalores $1,1$ e $0,5$. O que ocorre a longo
   prazo numa RNN linear?
9. Numa RNN desenrolada por $T = 3$ passos, quantas parcelas tem
   $\frac{\partial L_3}{\partial\mathbf{W}_{hh}}$?
10. Compare o comprimento do caminho entre o *token* 1 e o *token* 100
    numa RNN e num Transformer.

#### Gabarito

1. $h_1 = \tanh(0,5) = 0,4621$; $h_2 = \tanh(0,9621) \approx 0,7452$
2. $0,9^t < 0,01 \Rightarrow t > \frac{\ln 0,01}{\ln 0,9} \approx 43,7$:
   44 passos
3. $c_t = 1 - 0,5 = 0,5$; $h_t = \tanh(0,5) = 0,4621$
4. $4 \cdot 128 \cdot (128 + 128 + 1) = 131.584$
5. $\mathbf{h}_t$ depende de $\mathbf{h}_{t - 1}$: os passos são
   necessariamente sequenciais
6. $0,7 \cdot 1 + 0,3 \cdot (-1) = 0,4$
7. $\frac{5}{50} = 0,1$
8. A componente na direção do autovetor de $1,1$ cresce como $1,1^t$
   (explode); a de $0,5$ desaparece
9. Três, uma para cada uso de $\mathbf{W}_{hh}$ (passos 1, 2 e 3), somadas
10. RNN: 99 passos sequenciais; Transformer: 1 (a atenção conecta
    diretamente quaisquer duas posições)

---

## Parte VIII — Transformers e LLMs

### 32. Tokenização e embeddings

#### Descrição

Um LLM não lê letras nem palavras: lê **tokens**, pedaços de texto
definidos por um algoritmo de **tokenização** (geralmente BPE). Cada token
é um número inteiro, que é convertido num vetor denso, o **embedding**,
por uma simples consulta a uma tabela (uma matriz). Nesse espaço vetorial,
proximidade geométrica (cosseno) reflete proximidade de significado.

#### Definições

- **Token**: unidade básica de texto (palavra, subpalavra, caractere ou
  byte)
- **Vocabulário** $\mathcal{V}$, de tamanho $V$: conjunto de todos os tokens
  possíveis, cada um com um índice em $\{1, \ldots, V\}$
- **BPE** (*Byte Pair Encoding*): começa com caracteres (ou bytes) e
  repetidamente **funde o par adjacente mais frequente** num novo token,
  até atingir o tamanho de vocabulário desejado
- **Codificação one-hot** do token $i$: vetor $\mathbf{e}_i \in
  \mathbb{R}^V$ com 1 na posição $i$ e 0 nas demais
- **Matriz de embeddings** $\mathbf{E} \in \mathbb{R}^{V \times d}$: a
  linha $i$ é o vetor do token $i$
- **Weight tying**: reutilizar $\mathbf{E}$ na camada de saída para
  produzir os *logits*
- **Taxa de compressão**: média de caracteres (ou bytes) por token

#### Fórmulas

- Consulta como produto matricial (seleciona uma linha):

$$
\mathbf{x}_i = \mathbf{E}^\top\mathbf{e}_i = \mathbf{E}[i, :]
$$

- Sequência de $T$ tokens $\Rightarrow$ matriz $\mathbf{X} \in
  \mathbb{R}^{T \times d}$
- Parâmetros: $Vd$ (e outros $Vd$ se a saída não for compartilhada)
- *Logits* com *weight tying*, a partir do estado final $\mathbf{h}$:

$$
\mathbf{z} = \mathbf{E}\mathbf{h} \in \mathbb{R}^V, \qquad z_i =
\mathbf{E}[i, :] \cdot \mathbf{h}
$$

- Similaridade de cosseno entre embeddings: $\frac{\mathbf{x}_i \cdot
  \mathbf{x}_j}{\|\mathbf{x}_i\|\|\mathbf{x}_j\|}$

#### Exemplos resolvidos

**Exemplo 1:** Aplique BPE ao texto `aaabdaaabac` até três fusões.

Pares adjacentes: `aa` aparece 4 vezes, `ab` 2, os demais 1. Funde-se `aa`
$\to$ `Z`: `ZabdZabac`. Agora `Za` e `ab` empatam com 2; fundindo `ab`
$\to$ `Y`: `ZYdZYac`. Depois `ZY` $\to$ `X`: `XdXac`. A sequência de 11
símbolos virou 5 tokens.

**Exemplo 2:** Com $V = 4$, $d = 3$ e $\mathbf{E} = \begin{pmatrix} 0,1 &
0,2 & 0,3 \\ 0,4 & 0,5 & 0,6 \\ 0,7 & 0,8 & 0,9 \\ 1,0 & 1,1 & 1,2
\end{pmatrix}$, obtenha o embedding do token 3.

$\mathbf{e}_3 = (0, 0, 1, 0)$ e $\mathbf{E}^\top\mathbf{e}_3 = (0,7;\ 0,8;\
0,9)$, a 3ª linha.

**Exemplo 3:** Quantos parâmetros tem a tabela de embeddings com $V =
50.257$ e $d = 768$ (GPT-2 pequeno)?

$$
50.257 \cdot 768 = 38.597.376
$$

**Exemplo 4:** Com $\text{gato} = (1, 2, 0)$, $\text{cachorro} = (2, 3,
1)$ e $\text{carro} = (-1, 0, 3)$, compare as similaridades.

$$
\cos(\text{gato}, \text{cachorro}) = \frac{8}{\sqrt{5}\sqrt{14}} \approx
0,956, \qquad \cos(\text{gato}, \text{carro}) = \frac{-1}{\sqrt{5}\sqrt{10}}
\approx -0,141
$$

**Exemplo 5:** Com *weight tying*, $\mathbf{h} = (1, 0, 1)$ e linhas de
$\mathbf{E}$ iguais a $(1, 0, 0)$, $(0, 1, 1)$ e $(1, 1, 1)$, calcule as
probabilidades do próximo token.

*Logits*: $(1, 1, 2)$. Softmax: $\frac{(e, e, e^2)}{2e + e^2} \approx
(0,2119;\ 0,2119;\ 0,5761)$.

#### Exercícios de fixação

1. Quantos tokens tem `banana` numa tokenização por caracteres? Qual o
   vocabulário mínimo?
2. Aplique a primeira fusão do BPE ao texto `aab aab ab` (pares não cruzam
   espaços).
3. Escreva o one-hot do token 2 com $V = 5$.
4. Com a matriz $\mathbf{E}$ do exemplo 2, obtenha o embedding do token 1.
5. Quantos parâmetros têm os embeddings com $V = 32.000$ e $d = 4096$? E
   com uma camada de saída não compartilhada?
6. Quanta memória ocupam esses dois conjuntos de parâmetros em bf16?
7. Calcule o cosseno entre $(1, 1, 0)$ e $(0, 1, 1)$.
8. Prove que $\mathbf{E}^\top\mathbf{e}_i$ é a $i$-ésima linha de
   $\mathbf{E}$.
9. Um texto de 1000 caracteres virou 250 tokens. Qual a taxa de
   compressão? Quantos tokens teria 1 milhão de caracteres desse texto?
10. Com *weight tying*, $\mathbf{h} = (2, -1)$ e linhas de $\mathbf{E}$
    iguais a $(1, 0)$, $(0, 1)$ e $(1, 1)$, calcule os *logits* e o token
    escolhido por decodificação gulosa.

#### Gabarito

1. 6 tokens; vocabulário $\{\text{b}, \text{a}, \text{n}\}$, com 3 tokens
2. `aa`: 2, `ab`: 3. Funde-se `ab` $\to$ `Z`: `aZ aZ Z`
3. $(0, 1, 0, 0, 0)$
4. $(0,1;\ 0,2;\ 0,3)$
5. $131.072.000$; $262.144.000$
6. $262.144.000 \cdot 2$ bytes $= 524.288.000$ bytes $= 500$ MiB
7. $\frac{1}{\sqrt{2}\sqrt{2}} = 0,5$
8. $(\mathbf{E}^\top\mathbf{e}_i)_k = \sum_j E_{jk}(\mathbf{e}_i)_j =
   E_{ik}$
9. 4 caracteres por token; $250.000$ tokens
10. $(2, -1, 1)$; token 1

---

### 33. Codificação posicional

#### Descrição

A atenção trata a entrada como um **conjunto**: se embaralharmos os tokens,
as saídas são apenas embaralhadas da mesma forma (equivariância a
permutações). Mas "o cão mordeu o homem" e "o homem mordeu o cão" têm
significados diferentes! A **codificação posicional** injeta a ordem. Os
métodos principais são as senoides do Transformer original, embeddings
aprendidos, **RoPE** (rotações, usado em LLaMA e na maioria dos LLMs
atuais) e ALiBi (vieses lineares).

#### Definições

- **Codificação senoidal** (Vaswani et al., 2017), para posição $pos$ e
  dimensão $d$:

$$
PE(pos, 2i) = \sin\left(\frac{pos}{10000^{2i/d}}\right), \qquad PE(pos, 2i
+ 1) = \cos\left(\frac{pos}{10000^{2i/d}}\right)
$$

  Somada ao embedding: $\mathbf{x}_{pos} + PE(pos)$

- **Embeddings posicionais aprendidos**: uma tabela $\mathbf{P} \in
  \mathbb{R}^{T_{\max} \times d}$
- **RoPE** (*Rotary Position Embedding*): agrupa as coordenadas de
  $\mathbf{q}$ e $\mathbf{k}$ em pares e **gira** o par $i$ da posição $m$
  pelo ângulo $m\theta_i$, com $\theta_i = 10000^{-2i/d}$:

$$
\begin{pmatrix} q'_{2i} \\ q'_{2i + 1} \end{pmatrix} = \begin{pmatrix}
\cos m\theta_i & -\sin m\theta_i \\ \sin m\theta_i & \cos m\theta_i
\end{pmatrix}\begin{pmatrix} q_{2i} \\ q_{2i + 1} \end{pmatrix}
$$

- **ALiBi**: soma ao *score* um viés $-m\,|i - j|$, penalizando tokens
  distantes (cada cabeça tem sua inclinação $m$)

#### Fórmulas

- Deslocamento senoidal é uma rotação (fórmulas de adição):

$$
\begin{pmatrix} \sin(\omega(p + k)) \\ \cos(\omega(p + k)) \end{pmatrix} =
\begin{pmatrix} \cos\omega k & \sin\omega k \\ -\sin\omega k & \cos\omega k
\end{pmatrix}\begin{pmatrix} \sin\omega p \\ \cos\omega p \end{pmatrix}
$$

- Propriedade-chave do RoPE ($\mathbf{R}$ ortogonal, $\mathbf{R}(\alpha)^\top
  \mathbf{R}(\beta) = \mathbf{R}(\beta - \alpha)$):

$$
\langle\mathbf{R}_m\mathbf{q}, \mathbf{R}_n\mathbf{k}\rangle =
\langle\mathbf{q}, \mathbf{R}_{n - m}\mathbf{k}\rangle
$$

  O *score* depende só da **posição relativa** $n - m$

- Comprimento de onda do par $i$: $2\pi \cdot 10000^{2i/d}$, de $2\pi$ até
  cerca de $2\pi \cdot 10000$

#### Exemplos resolvidos

**Exemplo 1:** Calcule $PE(1)$ com $d = 4$.

Frequências: $i = 0 \to 1$; $i = 1 \to 10000^{-1/2} = 0,01$.

$$
PE(1) = (\sin 1, \cos 1, \sin 0,01, \cos 0,01) \approx (0,8415;\ 0,5403;\
0,0100;\ 1,0000)
$$

**Exemplo 2:** Calcule $PE(0)$ com $d = 4$.

$(\sin 0, \cos 0, \sin 0, \cos 0) = (0, 1, 0, 1)$.

**Exemplo 3:** Explique por que, sem codificação posicional, a atenção não
distingue a ordem.

Os *scores* $\mathbf{q}_i \cdot \mathbf{k}_j$ só dependem dos conteúdos.
Permutando as linhas de $\mathbf{X}$ por $\mathbf{P}$, obtém-se
$\text{Atenção}(\mathbf{P}\mathbf{X}) = \mathbf{P}\,\text{Atenção}(
\mathbf{X})$: as mesmas saídas, apenas reordenadas.

**Exemplo 4:** Com RoPE em 2D e $\theta = \frac{\pi}{4}$, sejam
$\mathbf{q} = \mathbf{k} = (1, 0)$. Compare o *score* para posições $(m,
n) = (2, 3)$ e $(3, 4)$.

- $(2, 3)$: $\mathbf{R}_2\mathbf{q} = (\cos\frac{\pi}{2}, \sin\frac{\pi}{2})
  = (0, 1)$ e $\mathbf{R}_3\mathbf{k} \approx (-0,7071;\ 0,7071)$: *score*
  $0,7071$
- $(3, 4)$: $(-0,7071;\ 0,7071)$ e $(-1, 0)$: *score* $0,7071$

Iguais, pois $n - m = 1$ nos dois casos: $\cos\frac{\pi}{4} = 0,7071$.

**Exemplo 5:** Com $d = 512$, quais os comprimentos de onda mínimo e
máximo da codificação senoidal?

Mínimo ($i = 0$): $2\pi \approx 6,28$ posições. Máximo ($i = 255$): $2\pi
\cdot 10000^{510/512} \approx 60.600$ posições. As dimensões baixas
distinguem posições vizinhas; as altas, posições distantes.

#### Exercícios de fixação

1. Calcule $PE(0)$ com $d = 6$.
2. Calcule $PE(2)$ com $d = 2$.
3. Calcule as frequências $\theta_i$ para $d = 8$.
4. Use $\sin(a + b)$ e $\cos(a + b)$ para mostrar que $PE(pos + k)$ é uma
   função linear de $PE(pos)$.
5. Gire $(2, 1)$ por $90^\circ$, como faria o RoPE.
6. Prove que $\langle\mathbf{R}(\alpha)\mathbf{q}, \mathbf{R}(\beta)
   \mathbf{k}\rangle = \langle\mathbf{q}, \mathbf{R}(\beta -
   \alpha)\mathbf{k}\rangle$.
7. Mostre que o RoPE preserva a norma e calcule $\|\mathbf{R}\mathbf{q}\|$
   para $\mathbf{q} = (3, 4)$.
8. No ALiBi com $m = 0,5$, quais os vieses da consulta na posição 5 para as
   chaves nas posições 1 a 5?
9. Quantos parâmetros têm embeddings posicionais aprendidos com $T_{\max}
   = 2048$ e $d = 768$?
10. Com $d = 2$ (frequência 1), mostre que $PE(p) \cdot PE(p + k) = \cos
    k$.

#### Gabarito

1. $(0, 1, 0, 1, 0, 1)$
2. $(\sin 2, \cos 2) \approx (0,9093;\ -0,4161)$
3. $10000^{-2i/8}$ para $i = 0, 1, 2, 3$: $1;\ 0,1;\ 0,01;\ 0,001$
4. $\sin(\omega p + \omega k) = \sin\omega p\cos\omega k + \cos\omega
   p\sin\omega k$ e $\cos(\omega p + \omega k) = \cos\omega p\cos\omega k -
   \sin\omega p\sin\omega k$: coeficientes dependem só de $k$
5. $(-1, 2)$
6. $(\mathbf{R}(\alpha)\mathbf{q})^\top\mathbf{R}(\beta)\mathbf{k} =
   \mathbf{q}^\top\mathbf{R}(-\alpha)\mathbf{R}(\beta)\mathbf{k} =
   \mathbf{q}^\top\mathbf{R}(\beta - \alpha)\mathbf{k}$
7. $\|\mathbf{R}\mathbf{q}\|^2 = \mathbf{q}^\top\mathbf{R}^\top\mathbf{R}
   \mathbf{q} = \|\mathbf{q}\|^2$; $5$
8. $(-2;\ -1,5;\ -1;\ -0,5;\ 0)$
9. $2048 \cdot 768 = 1.572.864$
10. $\sin p\sin(p + k) + \cos p\cos(p + k) = \cos(p + k - p) = \cos k$

---

### 34. Atenção

#### Descrição

A **atenção** é o mecanismo central dos Transformers. Cada token produz uma
**consulta** (*query*: "o que procuro?"), uma **chave** (*key*: "o que
ofereço?") e um **valor** (*value*: "o que transmito"). A compatibilidade
entre consulta e chave é um **produto interno**; a softmax transforma as
compatibilidades em pesos; e a saída é a **média ponderada** dos valores. É
como um dicionário "suave": em vez de buscar uma única chave, mistura todas
segundo a semelhança.

#### Definições

- Projeções lineares da entrada $\mathbf{X} \in \mathbb{R}^{T \times d}$:

$$
\mathbf{Q} = \mathbf{X}\mathbf{W}_Q, \qquad \mathbf{K} =
\mathbf{X}\mathbf{W}_K, \qquad \mathbf{V} = \mathbf{X}\mathbf{W}_V
$$

  com $\mathbf{W}_Q, \mathbf{W}_K \in \mathbb{R}^{d \times d_k}$ e
  $\mathbf{W}_V \in \mathbb{R}^{d \times d_v}$

- **Atenção por produto escalar escalonado**:

$$
\text{Atenção}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) =
\text{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} +
\mathbf{M}\right)\mathbf{V}
$$

  com softmax aplicada a **cada linha**

- **Matriz de atenção** $\mathbf{A}$: linhas não negativas que somam 1;
  $A_{ij}$ é quanto o token $i$ "presta atenção" ao token $j$
- **Autoatenção** (*self-attention*): $\mathbf{Q}$, $\mathbf{K}$,
  $\mathbf{V}$ vêm da mesma sequência. **Atenção cruzada**: $\mathbf{Q}$ vem
  de uma sequência (ex.: decodificador) e $\mathbf{K}, \mathbf{V}$ de outra
  (ex.: codificador)
- **Máscara causal** $\mathbf{M}$: $M_{ij} = 0$ se $j \le i$ e $-\infty$
  se $j > i$. Impede que um token veja o futuro (LLMs autorregressivos)
- **KV cache**: na geração, guardam-se $\mathbf{K}$ e $\mathbf{V}$ dos
  tokens anteriores para não recalculá-los

#### Fórmulas

- Saída do token $i$, combinação convexa dos valores:

$$
\mathbf{o}_i = \sum_{j = 1}^{T}A_{ij}\mathbf{v}_j, \qquad A_{ij} =
\frac{\exp(\mathbf{q}_i \cdot \mathbf{k}_j/\sqrt{d_k})}{\sum_{l}\exp(
\mathbf{q}_i \cdot \mathbf{k}_l/\sqrt{d_k})}
$$

- Formas: $\mathbf{Q}\mathbf{K}^\top \in \mathbb{R}^{T \times T}$ e saída
  $\in \mathbb{R}^{T \times d_v}$
- Custo: $O(T^2d_k)$ operações e $O(T^2)$ memória para os *scores*
- KV cache: $2 \cdot L \cdot T \cdot d \cdot \text{bytes}$ por sequência
  ($L$ camadas)

#### Exemplos resolvidos

**Exemplo 1:** Com $\mathbf{q} = (1, 0)$, chaves $\mathbf{k}_1 = (1, 0)$,
$\mathbf{k}_2 = (0, 1)$, $\mathbf{k}_3 = (1, 1)$ e valores $\mathbf{v}_1 =
(1, 0)$, $\mathbf{v}_2 = (0, 1)$, $\mathbf{v}_3 = (2, 2)$, calcule a saída
da atenção ($d_k = 2$).

- *Scores*: $\frac{(1, 0, 1)}{\sqrt{2}} = (0,7071;\ 0;\ 0,7071)$
- Pesos: $e^{0,7071} = 2,0281$; soma $5,0562$: $(0,4011;\ 0,1978;\ 0,4011)$
- Saída: $0,4011(1, 0) + 0,1978(0, 1) + 0,4011(2, 2) = (1,2033;\ 1,0000)$

**Exemplo 2:** Calcule a autoatenção de $\mathbf{X} = \mathbf{I}_2$ com
$\mathbf{W}_Q = \mathbf{W}_K = \mathbf{W}_V = \mathbf{I}_2$.

$\mathbf{Q}\mathbf{K}^\top/\sqrt{2} = \text{diag}(0,7071;\ 0,7071)$. Linha
1: $\text{softmax}(0,7071;\ 0) = (0,6698;\ 0,3302)$; linha 2 simétrica.
Como $\mathbf{V} = \mathbf{I}$:

$$
\mathbf{O} = \begin{pmatrix} 0,6698 & 0,3302 \\ 0,3302 & 0,6698
\end{pmatrix}
$$

Cada token mistura um pouco do outro, mas presta mais atenção a si mesmo.

**Exemplo 3:** Aplique a máscara causal a *scores* (já escalonados) iguais a
$(1, 2, 3)$ em todas as linhas, com $T = 3$.

- Linha 1: vê só o token 1: $(1, 0, 0)$
- Linha 2: $\text{softmax}(1, 2) = (0,2689;\ 0,7311;\ 0)$
- Linha 3: $\text{softmax}(1, 2, 3) = (0,0900;\ 0,2447;\ 0,6652)$

**Exemplo 4:** Com $\mathbf{X} = \begin{pmatrix} 1 & 0 \\ 1 & 1
\end{pmatrix}$, $\mathbf{W}_Q = \begin{pmatrix} 1 & 1 \\ 0 & 1
\end{pmatrix}$ e $\mathbf{W}_K = \begin{pmatrix} 1 & 0 \\ 1 & 1
\end{pmatrix}$, calcule $\mathbf{Q}$, $\mathbf{K}$ e os *scores*
escalonados.

$$
\mathbf{Q} = \begin{pmatrix} 1 & 1 \\ 1 & 2 \end{pmatrix}, \quad \mathbf{K}
= \begin{pmatrix} 1 & 0 \\ 2 & 1 \end{pmatrix}, \quad
\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{2}} = \frac{1}{\sqrt{2}}
\begin{pmatrix} 1 & 3 \\ 1 & 4 \end{pmatrix} \approx \begin{pmatrix} 0,71 &
2,12 \\ 0,71 & 2,83 \end{pmatrix}
$$

**Exemplo 5:** Quantas multiplicações custa $\mathbf{Q}\mathbf{K}^\top$
com $T = 8192$ e $d_k = 4096$? E com $T$ dobrado?

$T^2d_k = 8192^2 \cdot 4096 \approx 2,75 \cdot 10^{11}$. Dobrando $T$, o
custo **quadruplica**: é o gargalo dos contextos longos.

#### Exercícios de fixação

1. Com $\mathbf{q} = (1, 1)$, $\mathbf{k}_1 = (1, 0)$, $\mathbf{k}_2 = (0,
   -1)$ e $d_k = 2$, calcule os pesos de atenção.
2. Com os pesos do exercício 1 e $\mathbf{v}_1 = (10, 0)$, $\mathbf{v}_2 =
   (0, 10)$, calcule a saída.
3. Mostre que cada coordenada da saída da atenção fica entre o mínimo e o
   máximo da coordenada correspondente dos valores.
4. Escreva a máscara causal para $T = 4$.
5. Se todos os *scores* de uma linha são iguais, qual a saída? Calcule-a
   para valores escalares $2, 4, 6$.
6. Compare os pesos de $\text{softmax}(1, 0)$ e $\text{softmax}(10, 0)$. O
   que acontece quando os *scores* são grandes?
7. Com $T = 5$, $d = 16$ e $d_k = d_v = 8$, dê as formas de $\mathbf{Q}$,
   $\mathbf{K}$, dos *scores* e da saída.
8. Calcule a memória do KV cache com $L = 32$, $T = 4096$, $d = 4096$, fp16
   e lote 1.
9. Na atenção cruzada, o decodificador tem 3 tokens e o codificador 7. Qual
   a forma da matriz de *scores*?
10. Com $d_k = 64$, um *score* típico tem desvio 8. Compare
    $\text{softmax}(8, 0)$ e $\text{softmax}(1, 0)$ e explique o
    escalonamento por $\sqrt{d_k}$.

#### Gabarito

1. *Scores* $(0,7071;\ -0,7071)$; pesos $(\sigma(1,4142);\ 1 -
   \sigma(1,4142)) \approx (0,8044;\ 0,1956)$
2. $(8,044;\ 1,956)$
3. $o_{ik} = \sum_j A_{ij}v_{jk}$ com $A_{ij} \ge 0$ e $\sum_j A_{ij} = 1$
   é uma média ponderada, que fica entre $\min_j v_{jk}$ e $\max_j v_{jk}$
4. $\begin{pmatrix} 0 & -\infty & -\infty & -\infty \\ 0 & 0 & -\infty &
   -\infty \\ 0 & 0 & 0 & -\infty \\ 0 & 0 & 0 & 0 \end{pmatrix}$
5. A média simples dos valores: $4$
6. $(0,7311;\ 0,2689)$ e $(0,99995;\ 0,00005)$: a softmax satura, vira
   quase *one-hot* e os gradientes quase somem
7. $\mathbf{Q}, \mathbf{K}$: $5 \times 8$; *scores*: $5 \times 5$; saída:
   $5 \times 8$
8. $2 \cdot 32 \cdot 4096 \cdot 4096 \cdot 2 = 2.147.483.648$ bytes $= 2$
   GiB
9. $3 \times 7$
10. $\sigma(8) \approx 0,99966$ (quase *one-hot*) contra $\sigma(1) =
    0,7311$. Dividir por $\sqrt{d_k}$ devolve os *scores* à variância 1
    (seção 18), mantendo a softmax na região de gradientes úteis

---

### 35. Multi-head attention e o bloco Transformer

#### Descrição

Uma única atenção captura um tipo de relação por vez. A **multi-head
attention** roda $h$ atenções em paralelo, cada uma em um subespaço de
dimensão $d/h$, e concatena os resultados: uma cabeça pode seguir a
sintaxe, outra a correferência, outra a posição. O **bloco Transformer**
combina atenção, FFN, conexões residuais e normalização. Um LLM é uma pilha
de dezenas desses blocos.

#### Definições

- **Cabeça** $i$:

$$
\text{head}_i = \text{Atenção}(\mathbf{X}\mathbf{W}_Q^{(i)},
\mathbf{X}\mathbf{W}_K^{(i)}, \mathbf{X}\mathbf{W}_V^{(i)}), \qquad d_k =
d_v = \frac{d}{h}
$$

- **Multi-head attention**:

$$
\text{MHA}(\mathbf{X}) = \text{Concat}(\text{head}_1, \ldots,
\text{head}_h)\,\mathbf{W}_O, \qquad \mathbf{W}_O \in \mathbb{R}^{d \times
d}
$$

- **Bloco Pre-LN** (GPT-2 em diante, LLaMA):

$$
\mathbf{X}' = \mathbf{X} + \text{MHA}(\text{LN}(\mathbf{X})), \qquad
\mathbf{Y} = \mathbf{X}' + \text{FFN}(\text{LN}(\mathbf{X}'))
$$

- **Bloco Post-LN** (original): $\mathbf{X}' = \text{LN}(\mathbf{X} +
  \text{MHA}(\mathbf{X}))$, $\mathbf{Y} = \text{LN}(\mathbf{X}' +
  \text{FFN}(\mathbf{X}'))$
- **Arquiteturas**: só codificador (BERT, atenção bidirecional), só
  decodificador (GPT, LLaMA, atenção causal), codificador–decodificador
  (T5, tradução original)
- **MQA/GQA**: várias cabeças de consulta compartilham as mesmas cabeças
  de chave e valor, reduzindo o KV cache
- **Fluxo residual**: o vetor de cada token atravessa a pilha e cada
  subcamada **soma** uma contribuição a ele

#### Fórmulas

- Parâmetros por bloco (com $d_{ff} = 4d$, ignorando vieses e
  normalizações):

$$
\underbrace{4d^2}_{\text{atenção}} + \underbrace{8d^2}_{\text{FFN}} =
12d^2
$$

- Total aproximado de um LLM com $L$ blocos e vocabulário $V$:

$$
N \approx 12Ld^2 + Vd
$$

- FLOPs: $\approx 2N$ por token na inferência e $\approx 6N$ por token no
  treino (*forward* + *backward*)
- Concatenação seguida de $\mathbf{W}_O$ equivale a somar projeções de cada
  cabeça: $\text{Concat}(\text{head}_i)\mathbf{W}_O = \sum_i
  \text{head}_i\mathbf{W}_O^{(i)}$, com $\mathbf{W}_O^{(i)}$ o bloco de
  linhas correspondente

#### Exemplos resolvidos

**Exemplo 1:** Com $d = 512$, $h = 8$ e $T = 10$, dê $d_k$ e as formas de
cada cabeça.

$d_k = 64$; $\mathbf{Q}^{(i)}, \mathbf{K}^{(i)}, \mathbf{V}^{(i)} \in
\mathbb{R}^{10 \times 64}$; *scores* $10 \times 10$; concatenação $10
\times 512$.

**Exemplo 2:** Conte os parâmetros da MHA com $d = 768$, com vieses.

$$
4 \cdot 768^2 + 4 \cdot 768 = 2.359.296 + 3.072 = 2.362.368
$$

**Exemplo 3:** Estime os parâmetros do GPT-2 pequeno: $L = 12$, $d = 768$,
$V = 50.257$ e contexto 1024.

- Blocos: $12 \cdot 12 \cdot 768^2 = 84.934.656$
- Embeddings de tokens: $38.597.376$; de posições: $1024 \cdot 768 =
  786.432$

Total $\approx 124,3$ milhões, de acordo com os 124M oficiais.

**Exemplo 4:** Num bloco Pre-LN, $\mathbf{x} = (1, 3)$ e a
subcamada é $F(\mathbf{z}) = 0,5\mathbf{z}$. Calcule $\mathbf{x}'$.

$\text{LN}(1, 3)$: $\mu = 2$, $\sigma = 1$, logo $(-1, 1)$;
$F = (-0,5;\ 0,5)$; $\mathbf{x}' = (1, 3) + (-0,5;\ 0,5) = (0,5;\ 3,5)$.

**Exemplo 5:** Duas cabeças produzem $(1, 2)$ e $(3, 4)$ para um token. Com
$\mathbf{W}_O = \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 0 \\ 0 & 1
\end{pmatrix}$, calcule a saída.

Concatenação $(1, 2, 3, 4)$; saída $(1 + 3, 2 + 4) = (4, 6)$, igual a
$(1, 2)\mathbf{I} + (3, 4)\mathbf{I}$: soma das contribuições das cabeças.

#### Exercícios de fixação

1. Com $d = 1024$ e $h = 16$, quanto vale $d_k$?
2. Com $d = 4096$, $h = 32$ e $T = 100$, qual a forma de $\mathbf{Q}$ de
   cada cabeça?
3. Quantos parâmetros tem um bloco com $d = 1024$ (aproximação $12d^2$)?
4. Estime os parâmetros de um modelo com $L = 24$, $d = 1024$ e $V =
   50.000$.
5. Estime os FLOPs de treino de um modelo de $10^9$ parâmetros em $2 \cdot
   10^{10}$ tokens.
6. Estime os FLOPs por token gerado de um modelo de $7 \cdot 10^9$
   parâmetros.
7. Um modelo tem 32 cabeças de consulta e usa GQA com 8 cabeças de
   chave/valor. Quanto o KV cache diminui?
8. Escreva as equações de um bloco Pre-LN e de um Post-LN.
9. Mostre que $\text{Concat}(\text{head}_1, \text{head}_2)\mathbf{W}_O =
   \text{head}_1\mathbf{W}_O^{(1)} + \text{head}_2\mathbf{W}_O^{(2)}$.
10. Que fração dos parâmetros de um bloco está na FFN (com $d_{ff} = 4d$)?

#### Gabarito

1. $64$
2. $100 \times 128$
3. $12 \cdot 1024^2 = 12.582.912$
4. $12 \cdot 24 \cdot 1024^2 + 50.000 \cdot 1024 = 301.989.888 + 51.200.000
   \approx 353$ milhões
5. $6ND = 6 \cdot 10^9 \cdot 2 \cdot 10^{10} = 1,2 \cdot 10^{20}$
6. $2N = 1,4 \cdot 10^{10}$
7. 4 vezes ($32/8$)
8. Pre-LN: $\mathbf{X}' = \mathbf{X} + \text{MHA}(\text{LN}(\mathbf{X}))$,
   $\mathbf{Y} = \mathbf{X}' + \text{FFN}(\text{LN}(\mathbf{X}'))$.
   Post-LN: $\mathbf{X}' = \text{LN}(\mathbf{X} + \text{MHA}(\mathbf{X}))$,
   $\mathbf{Y} = \text{LN}(\mathbf{X}' + \text{FFN}(\mathbf{X}'))$
9. Particionando $\mathbf{W}_O = \begin{pmatrix} \mathbf{W}_O^{(1)} \\
   \mathbf{W}_O^{(2)} \end{pmatrix}$, o produto por blocos de
   $(\text{head}_1 \mid \text{head}_2)$ dá a soma
10. $\frac{8d^2}{12d^2} = \frac{2}{3}$

---

### 36. Treinamento, geração e escala de LLMs

#### Descrição

Esta seção junta tudo. Um LLM é **pré-treinado** minimizando a entropia
cruzada do próximo token (MLE) em trilhões de tokens; depois é **ajustado**
com instruções (SFT) e com preferências humanas (RLHF ou DPO). Na
**geração**, amostra-se token a token da distribuição prevista, controlando
a aleatoriedade com temperatura, *top-k* e *top-p*. As **leis de escala**
dizem como a perda cai com mais parâmetros, dados e computação.

#### Definições

- **Objetivo de pré-treino** (*next-token prediction*) numa sequência de
  $T$ tokens:

$$
\mathcal{L}(\boldsymbol{\theta}) = -\frac{1}{T}\sum_{t = 1}^{T}\ln
p_{\boldsymbol{\theta}}(x_t \mid x_{<t})
$$

- **Teacher forcing**: no treino, o modelo recebe os tokens verdadeiros
  anteriores (não os que ele mesmo gerou), e todas as posições são
  treinadas em paralelo graças à máscara causal
- **SFT** (*supervised fine-tuning*): mesma perda, calculada só nos tokens
  da resposta
- **Decodificação gulosa**: escolhe $\arg\max$ a cada passo
- **Temperatura** $\tau$: $\mathbf{p} = \text{softmax}(\mathbf{z}/\tau)$.
  $\tau < 1$ concentra; $\tau > 1$ espalha
- **Top-k**: mantém os $k$ tokens mais prováveis e renormaliza
- **Top-p** (*nucleus*): mantém o menor conjunto de tokens mais prováveis
  cuja probabilidade acumulada é $\ge p$ e renormaliza
- **Modelo de recompensa** (Bradley–Terry): probabilidade de a resposta
  $y_w$ ser preferida a $y_l$:

$$
P(y_w \succ y_l) = \sigma(r(y_w) - r(y_l))
$$

- **RLHF**: maximiza a recompensa sem se afastar do modelo de referência:

$$
\max_\pi\ \mathbb{E}_{y \sim \pi}[r(y)] - \beta\,D_{KL}(\pi \,\|\,
\pi_{\text{ref}})
$$

- **DPO** (*Direct Preference Optimization*): otimiza as preferências
  diretamente, sem modelo de recompensa explícito:

$$
\mathcal{L}_{DPO} = -\ln\sigma\left(\beta\left[\ln\frac{\pi(y_w)}{
\pi_{\text{ref}}(y_w)} - \ln\frac{\pi(y_l)}{\pi_{\text{ref}}(y_l)}\right]
\right)
$$

- **Quantização** int8 simétrica: $q = \text{round}(w/s)$ com $s =
  \frac{\max|w|}{127}$; reconstrói-se $\hat{w} = qs$

#### Fórmulas

- Perplexidade: $\text{PPL} = e^{\mathcal{L}}$
- Lei de escala (forma de Chinchilla), com $N$ parâmetros e $D$ tokens:

$$
L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}
$$

  ($E$ é a perda irredutível; $\alpha, \beta \approx 0,3$)

- Computação de treino: $C \approx 6ND$ FLOPs
- Regra de Chinchilla para alocação ótima: $D \approx 20N$
- Memória dos pesos: $N \times$ bytes por parâmetro (fp16: 2; int8: 1;
  int4: 0,5)

#### Exemplos resolvidos

**Exemplo 1:** O modelo atribui $0,6$; $0,3$; $0,9$; $0,05$ aos tokens
corretos de uma sequência. Calcule a perda e a perplexidade.

$$
\mathcal{L} = \frac{0,5108 + 1,2040 + 0,1054 + 2,9957}{4} \approx 1,2040,
\qquad \text{PPL} = e^{1,2040} \approx 3,333
$$

Conferência: média geométrica $(0,6 \cdot 0,3 \cdot 0,9 \cdot 0,05)^{1/4} =
0,0081^{1/4} = 0,3$, e $\frac{1}{0,3} = 3,333$.

**Exemplo 2:** Com *logits* $(2, 1, 0)$, calcule as probabilidades com
$\tau = 0,5$ e $\tau = 2$.

- $\tau = 0,5$: $\text{softmax}(4, 2, 0) \approx (0,8668;\ 0,1173;\
  0,0159)$
- $\tau = 2$: $\text{softmax}(1;\ 0,5;\ 0) \approx (0,5065;\ 0,3072;\
  0,1863)$

**Exemplo 3:** Aplique *top-k* com $k = 2$ e *top-p* com $p = 0,8$ e $p =
0,9$ a $(0,5;\ 0,3;\ 0,15;\ 0,05)$.

- *Top-k* 2: $\frac{(0,5;\ 0,3)}{0,8} = (0,625;\ 0,375)$
- *Top-p* 0,8: acumulado $0,5 \to 0,8 \ge 0,8$: o mesmo resultado
- *Top-p* 0,9: precisa de 3 tokens (acumulado $0,95$): $\frac{(0,5;\ 0,3;\
  0,15)}{0,95} \approx (0,5263;\ 0,3158;\ 0,1579)$

**Exemplo 4:** Com orçamento $C = 10^{21}$ FLOPs, use $C = 6ND$ e $D = 20N$
para dimensionar o modelo.

$$
C = 120N^2 \Rightarrow N = \sqrt{\frac{10^{21}}{120}} \approx 2,9 \cdot
10^9, \qquad D \approx 5,8 \cdot 10^{10} \text{ tokens}
$$

**Exemplo 5:** Calcule a perda de Bradley–Terry com $r(y_w) = 2$ e $r(y_l)
= 0,5$, e a perda DPO com $\beta = 0,1$ e log-razões $+3$ (preferida) e
$-2$ (rejeitada).

- Bradley–Terry: $\sigma(1,5) \approx 0,8176$; perda $-\ln 0,8176 \approx
  0,2014$
- DPO: $\beta(3 - (-2)) = 0,5$; perda $-\ln\sigma(0,5) = -\ln 0,6225
  \approx 0,4741$

#### Exercícios de fixação

1. Calcule a perda e a perplexidade quando as probabilidades dos tokens
   corretos são $0,25$ e $0,5$.
2. Qual token a decodificação gulosa escolhe com $\mathbf{p} = (0,1;\ 0,6;\
   0,3)$?
3. Com *logits* $(1, 0)$, calcule a probabilidade do 1º token com $\tau =
   0,1$ e quando $\tau \to \infty$.
4. Aplique *top-k* com $k = 3$ a $(0,4;\ 0,3;\ 0,2;\ 0,1)$.
5. Aplique *top-p* com $p = 0,5$ a $(0,4;\ 0,3;\ 0,2;\ 0,1)$.
6. Pela regra de Chinchilla, quantos tokens um modelo de $7 \cdot 10^9$
   parâmetros deveria ver? Qual a computação de treino?
7. Calcule a perda de Bradley–Terry quando $r(y_w) = r(y_l) = 1$.
8. Uma amostra $y$ tem $\pi(y) = 0,5$ e $\pi_{\text{ref}}(y) = 0,25$.
   Estime a contribuição da KL e a recompensa ajustada $r - \beta\ln
   \frac{\pi}{\pi_{\text{ref}}}$ com $r = 1$ e $\beta = 0,1$.
9. Quantize em int8 os pesos $(0,5;\ -1,27;\ 0,02)$ e reconstrua-os.
10. Quanta memória ocupam os pesos de um modelo de 70 bilhões de
    parâmetros em fp16? E em int4?

#### Gabarito

1. $\frac{1,3863 + 0,6931}{2} \approx 1,0397$; $\text{PPL} = e^{1,0397}
   \approx 2,828$ ($= \frac{1}{\sqrt{0,125}}$)
2. O token 2
3. $\sigma(10) \approx 0,99995$; $0,5$
4. $\frac{(0,4;\ 0,3;\ 0,2)}{0,9} \approx (0,4444;\ 0,3333;\ 0,2222)$
5. Acumulado $0,4 < 0,5$; $0,7 \ge 0,5$: $\frac{(0,4;\ 0,3)}{0,7} \approx
   (0,5714;\ 0,4286)$
6. $D = 1,4 \cdot 10^{11}$ tokens; $C = 6 \cdot 7 \cdot 10^9 \cdot 1,4
   \cdot 10^{11} \approx 5,9 \cdot 10^{21}$ FLOPs
7. $-\ln\sigma(0) = \ln 2 \approx 0,6931$
8. $\ln 2 \approx 0,6931$; $1 - 0,0693 = 0,9307$
9. $s = 0,01$: $q = (50, -127, 2)$; reconstrução $(0,5;\ -1,27;\ 0,02)$
10. $140$ GB; $35$ GB

---

## Roteiro de estudo

O caminho mínimo até entender um Transformer:

1. Vetores, produto interno e matrizes (seções 3–5)
2. Derivadas, gradiente e regra da cadeia (seções 12–14)
3. Probabilidade, MLE e entropia cruzada (seções 17, 20 e 21)
4. Gradiente descendente e Adam (seção 23)
5. Softmax, redes neurais e *backprop* (seções 26–28)
6. Normalização (seção 29)
7. Embeddings, posições, atenção e o bloco Transformer (seções 32–35)
8. Treino, geração e escala (seção 36)

## Referências

- Deisenroth, Faisal e Ong. *Mathematics for Machine Learning*. Cambridge
  University Press, 2020
- Goodfellow, Bengio e Courville. *Deep Learning*. MIT Press, 2016
- Strang. *Introduction to Linear Algebra*. Wellesley-Cambridge Press
- Bishop. *Pattern Recognition and Machine Learning*. Springer, 2006
- Cover e Thomas. *Elements of Information Theory*. Wiley
- Vaswani et al. *Attention Is All You Need*. NeurIPS, 2017
- Kingma e Ba. *Adam: A Method for Stochastic Optimization*. 2014
- Ba, Kiros e Hinton. *Layer Normalization*. 2016
- Su et al. *RoFormer: Enhanced Transformer with Rotary Position
  Embedding*. 2021
- Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models*. 2021
- Hoffmann et al. *Training Compute-Optimal Large Language Models*
  (Chinchilla). 2022
- Ouyang et al. *Training Language Models to Follow Instructions with Human
  Feedback*. 2022
- Rafailov et al. *Direct Preference Optimization*. 2023
