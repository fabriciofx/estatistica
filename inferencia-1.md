# Inferência Estatística I

## Introdução

### População

- É o conjunto de **todos** os elementos (pessoas, objetos, medidas) que
  possuem a característica de interesse
- É descrita por uma variável aleatória $X$ com distribuição $f(x; \theta)$,
  em que $\theta$ é desconhecido
- Pode ser **finita** (com $N$ elementos) ou **infinita**

### Amostra

- É um **subconjunto** da população, efetivamente observado
- **Amostra aleatória (a.a.)** de tamanho $n$: variáveis $X_1, X_2, \ldots,
  X_n$ **independentes e identicamente distribuídas (i.i.d.)**, com a mesma
  distribuição de $X$
- Os valores observados são denotados em minúsculas: $x_1, x_2, \ldots, x_n$
- Em populações finitas, a amostragem **com reposição** gera uma a.a.; **sem
  reposição**, as observações deixam de ser independentes

### Principais conceitos

- **Parâmetro** ($\theta$): medida que descreve a **população**. É fixo e,
  em geral, desconhecido. Ex.: $\mu$, $\sigma^2$, $p$
- **Estatística** ($T$): qualquer função da **amostra** que não depende de
  parâmetros desconhecidos. É uma variável aleatória. Ex.: $\bar{X}$, $S^2$,
  $\hat{p}$
- **Estimador** ($\hat{\theta}$): estatística usada para estimar um parâmetro
- **Estimativa**: valor numérico do estimador calculado com uma amostra
  observada
- **Inferência estatística**: conjunto de técnicas para tirar conclusões
  sobre a população a partir da amostra

| Medida            | Parâmetro (população) | Estatística (amostra) |
| ----------------- | --------------------- | --------------------- |
| Média             | $\mu$                 | $\bar{X}$             |
| Variância         | $\sigma^2$            | $S^2$                 |
| Desvio padrão     | $\sigma$              | $S$                   |
| Proporção         | $p$                   | $\hat{p}$             |
| Tamanho           | $N$                   | $n$                   |

### Fórmulas

- Média amostral:

$$
\bar{X} = \frac{1}{n} \sum_{i = 1}^{n} X_i
$$

- Variância amostral (divide por $n - 1$ para ser não viesada):

$$
S^2 = \frac{1}{n - 1} \sum_{i = 1}^{n} (X_i - \bar{X})^2 = \frac{1}{n - 1}
\left( \sum_{i = 1}^{n} X_i^2 - n \bar{X}^2 \right)
$$

- Proporção amostral ($X$ é o número de sucessos na amostra):

$$
\hat{p} = \frac{X}{n}
$$

### Exemplos

**Exemplo 1:** Para estimar a renda média das famílias de uma cidade, foram
entrevistadas 500 famílias, obtendo renda média de R\$ 3.200,00.

- População: todas as famílias da cidade
- Amostra: as 500 famílias entrevistadas
- Parâmetro: renda média $\mu$ de todas as famílias (desconhecida)
- Estatística: $\bar{X}$; estimativa: $\bar{x} = 3.200$

**Exemplo 2:** Em uma pesquisa eleitoral com 1.000 eleitores, 420 declararam
voto no candidato A.

- Parâmetro: proporção $p$ de eleitores de A em toda a população
- Estimativa: $\hat{p} = \frac{420}{1000} = 0,42$

**Exemplo 3:** Calcule $\bar{x}$ e $s^2$ da amostra $4, 7, 5, 8, 6$.

$$
\bar{x} = \frac{4 + 7 + 5 + 8 + 6}{5} = 6
$$

$$
s^2 = \frac{(-2)^2 + 1^2 + (-1)^2 + 2^2 + 0^2}{5 - 1} = \frac{10}{4} = 2,5
$$

## Distribuições Amostrais

### Definição

- Como a estatística é uma função de variáveis aleatórias, ela também é uma
  **variável aleatória**
- A **distribuição amostral** de uma estatística é a distribuição de
  probabilidade dos valores que ela assume em todas as amostras possíveis de
  tamanho $n$
- É a ponte entre a amostra e a população: permite calcular probabilidades
  sobre a estatística e construir estimadores e intervalos

### Distribuições auxiliares

Sejam $Z \sim N(0, 1)$, $U \sim \chi^2_m$ e $V \sim \chi^2_k$ independentes:

- **Qui-quadrado:** soma de quadrados de normais padrão independentes

$$
Z_1^2 + Z_2^2 + \ldots + Z_k^2 \sim \chi^2_k, \quad E = k, \quad Var = 2k
$$

- **t de Student:**

$$
T = \frac{Z}{\sqrt{V / k}} \sim t_k
$$

- **F de Snedecor:**

$$
F = \frac{U / m}{V / k} \sim F_{m, k}
$$

- Notação dos quantis: $z_{\alpha}$, $t_{k; \alpha}$, $\chi^2_{k; \alpha}$
  e $F_{\alpha; m, k}$ deixam área $\alpha$ **à direita**

### Distribuição da média

- Para qualquer população com média $\mu$ e variância $\sigma^2$:

$$
E[\bar{X}] = \mu, \quad Var(\bar{X}) = \frac{\sigma^2}{n}, \quad
\sigma_{\bar{X}} = \frac{\sigma}{\sqrt{n}}
$$

- $\sigma_{\bar{X}}$ é chamado de **erro padrão** da média
- Se a população é **normal**, a distribuição é exatamente normal:

$$
\bar{X} \sim N\left(\mu, \frac{\sigma^2}{n}\right) \Rightarrow Z =
\frac{\bar{X} - \mu}{\sigma / \sqrt{n}} \sim N(0, 1)
$$

- Se $\sigma$ é **desconhecido** e a população é normal, usa-se $S$ e a
  distribuição passa a ser $t$:

$$
T = \frac{\bar{X} - \mu}{S / \sqrt{n}} \sim t_{n - 1}
$$

- População **finita** de tamanho $N$, amostragem sem reposição (fator de
  correção):

$$
Var(\bar{X}) = \frac{\sigma^2}{n} \cdot \frac{N - n}{N - 1}
$$

**Exemplo 1:** O QI de uma população segue $N(100, 15^2)$. Em uma amostra de
$n = 25$ pessoas, qual a probabilidade de a média ser maior que $106$?

$$
\sigma_{\bar{X}} = \frac{15}{\sqrt{25}} = 3 \Rightarrow P(\bar{X} > 106) =
P\left(Z > \frac{106 - 100}{3}\right) = P(Z > 2) = 0,0228
$$

**Exemplo 2:** A vida útil de lâmpadas tem $\mu = 800$ h e $\sigma = 40$ h
(distribuição normal). Para $n = 16$, calcule $P(790 < \bar{X} < 810)$.

$$
\sigma_{\bar{X}} = \frac{40}{4} = 10 \Rightarrow P(-1 < Z < 1) = 0,6826
$$

**Exemplo 3:** Uma população normal tem $\mu = 50$. Uma amostra de $n = 16$
tem $s = 8$. Calcule $P(\bar{X} > 54,262)$.

$$
P\left(T > \frac{54,262 - 50}{8 / 4}\right) = P(T_{15} > 2,131) = 0,025
$$

### Distribuição da proporção

- Seja $X \sim Bin(n, p)$ o número de sucessos e $\hat{p} = X / n$:

$$
E[\hat{p}] = p, \quad Var(\hat{p}) = \frac{p(1 - p)}{n}
$$

- Para $n$ grande ($np \ge 5$ e $n(1 - p) \ge 5$), pelo TCL:

$$
\hat{p} \approx N\left(p, \frac{p(1 - p)}{n}\right) \Rightarrow Z =
\frac{\hat{p} - p}{\sqrt{p(1 - p) / n}} \approx N(0, 1)
$$

**Exemplo 1:** Em uma população, $40\%$ das pessoas são fumantes. Em uma
amostra de 100 pessoas, calcule $P(\hat{p} > 0,45)$.

$$
\sigma_{\hat{p}} = \sqrt{\frac{0,4 \cdot 0,6}{100}} = 0,049 \Rightarrow
P\left(Z > \frac{0,05}{0,049}\right) = P(Z > 1,02) = 0,1539
$$

**Exemplo 2:** Uma moeda honesta é lançada 400 vezes. Calcule a probabilidade
de a proporção de caras estar entre $0,45$ e $0,55$.

$$
\sigma_{\hat{p}} = \sqrt{\frac{0,5 \cdot 0,5}{400}} = 0,025 \Rightarrow
P(-2 < Z < 2) = 0,9544
$$

**Exemplo 3:** Uma máquina produz $10\%$ de peças defeituosas. Em um lote de
225 peças, qual a probabilidade de mais de $13\%$ serem defeituosas?

$$
\sigma_{\hat{p}} = \sqrt{\frac{0,1 \cdot 0,9}{225}} = 0,02 \Rightarrow
P\left(Z > \frac{0,03}{0,02}\right) = P(Z > 1,5) = 0,0668
$$

### Distribuição da variância

- Se a população é **normal** $N(\mu, \sigma^2)$:

$$
\frac{(n - 1) S^2}{\sigma^2} \sim \chi^2_{n - 1}
$$

- Consequências:

$$
E[S^2] = \sigma^2, \quad Var(S^2) = \frac{2 \sigma^4}{n - 1}
$$

- Para populações normais, $\bar{X}$ e $S^2$ são **independentes**

**Exemplo 1:** Para $n = 10$ e $\sigma^2 = 4$, encontre $c$ tal que
$P(S^2 > c) = 0,05$.

$$
P\left(\chi^2_9 > \frac{9c}{4}\right) = 0,05 \Rightarrow \frac{9c}{4} =
16,919 \Rightarrow c = 7,52
$$

**Exemplo 2:** Para $n = 16$ e $\sigma = 3$, encontre $c$ tal que
$P(S^2 < c) = 0,05$.

$$
P\left(\chi^2_{15} < \frac{15c}{9}\right) = 0,05 \Rightarrow \frac{15c}{9} =
7,261 \Rightarrow c = 4,36
$$

**Exemplo 3:** Para $n = 21$ e $\sigma^2 = 10$, calcule a média e a variância
de $S^2$.

$$
E[S^2] = 10, \quad Var(S^2) = \frac{2 \cdot 10^2}{20} = 10
$$

### Distribuição da diferença de duas médias

- Duas populações **independentes**, com amostras de tamanhos $n_1$ e $n_2$
- **Variâncias conhecidas** (populações normais ou $n$ grandes):

$$
\bar{X}_1 - \bar{X}_2 \sim N\left(\mu_1 - \mu_2, \frac{\sigma_1^2}{n_1} +
\frac{\sigma_2^2}{n_2}\right)
$$

- **Variâncias desconhecidas e iguais** ($\sigma_1^2 = \sigma_2^2$): usa-se a
  variância combinada (*pooled*)

$$
S_p^2 = \frac{(n_1 - 1) S_1^2 + (n_2 - 1) S_2^2}{n_1 + n_2 - 2}
$$

$$
T = \frac{(\bar{X}_1 - \bar{X}_2) - (\mu_1 - \mu_2)}{S_p \sqrt{\frac{1}{n_1}
+ \frac{1}{n_2}}} \sim t_{n_1 + n_2 - 2}
$$

- **Variâncias desconhecidas e diferentes** (Welch):

$$
T = \frac{(\bar{X}_1 - \bar{X}_2) - (\mu_1 - \mu_2)}{\sqrt{\frac{S_1^2}{n_1}
+ \frac{S_2^2}{n_2}}} \approx t_{\nu}, \quad \nu = \frac{\left(
\frac{S_1^2}{n_1} + \frac{S_2^2}{n_2} \right)^2}{\frac{(S_1^2 / n_1)^2}{n_1
- 1} + \frac{(S_2^2 / n_2)^2}{n_2 - 1}}
$$

**Exemplo 1:** População A: $\mu_A = 50$, $\sigma_A = 10$, $n_A = 25$.
População B: $\mu_B = 45$, $\sigma_B = 8$, $n_B = 16$. Calcule
$P(\bar{X}_A > \bar{X}_B)$.

$$
Var(\bar{X}_A - \bar{X}_B) = \frac{100}{25} + \frac{64}{16} = 8
\Rightarrow \sigma = 2,828
$$

$$
P(\bar{X}_A - \bar{X}_B > 0) = P\left(Z > \frac{0 - 5}{2,828}\right) =
P(Z > -1,77) = 0,9616
$$

**Exemplo 2:** Duas populações têm a mesma média e $\sigma_1 = \sigma_2 = 6$.
Com $n_1 = n_2 = 18$, calcule $P(|\bar{X}_1 - \bar{X}_2| > 3)$.

$$
Var = \frac{36}{18} + \frac{36}{18} = 4 \Rightarrow \sigma = 2 \Rightarrow
P(|Z| > 1,5) = 2 \cdot 0,0668 = 0,1336
$$

**Exemplo 3:** Calcule a variância combinada para $n_1 = 10$, $s_1^2 = 20$,
$n_2 = 12$ e $s_2^2 = 30$.

$$
s_p^2 = \frac{9 \cdot 20 + 11 \cdot 30}{20} = \frac{510}{20} = 25,5, \quad
\text{com } 20 \text{ graus de liberdade}
$$

### Distribuição da razão de duas variâncias

- Duas populações **normais independentes**:

$$
F = \frac{S_1^2 / \sigma_1^2}{S_2^2 / \sigma_2^2} \sim F_{n_1 - 1, n_2 - 1}
$$

- Se $\sigma_1^2 = \sigma_2^2$, então $\frac{S_1^2}{S_2^2} \sim
  F_{n_1 - 1, n_2 - 1}$
- Quantis inferiores, obtidos invertendo os graus de liberdade:

$$
F_{1 - \alpha; m, k} = \frac{1}{F_{\alpha; k, m}}
$$

**Exemplo 1:** Para $n_1 = n_2 = 11$ e $\sigma_1^2 = \sigma_2^2$, encontre $c$
tal que $P(S_1^2 / S_2^2 > c) = 0,05$.

$$
c = F_{0,05; 10, 10} = 2,98
$$

**Exemplo 2:** No mesmo cenário, encontre $d$ tal que
$P(S_1^2 / S_2^2 < d) = 0,05$.

$$
d = F_{0,95; 10, 10} = \frac{1}{F_{0,05; 10, 10}} = \frac{1}{2,98} = 0,336
$$

**Exemplo 3:** Para $n_1 = 7$, $n_2 = 10$ e $\sigma_1^2 = 2 \sigma_2^2$,
encontre $c$ tal que $P(S_1^2 / S_2^2 > c) = 0,05$.

$$
P\left(\frac{S_1^2}{S_2^2} > c\right) = P\left(F_{6, 9} > \frac{c}{2}\right)
= 0,05 \Rightarrow \frac{c}{2} = 3,37 \Rightarrow c = 6,74
$$

### Resultados assintóticos

- **Desigualdade de Chebyshev:** para qualquer distribuição com variância
  finita

$$
P(|X - \mu| \ge k \sigma) \le \frac{1}{k^2}
$$

- **Lei (Fraca) dos Grandes Números (LGN):** a média amostral converge em
  probabilidade para a média populacional

$$
\lim_{n \to \infty} P(|\bar{X} - \mu| > \varepsilon) = 0, \quad \forall
\varepsilon > 0
$$

- **Teorema Central do Limite (TCL):** para **qualquer** população com média
  $\mu$ e variância $\sigma^2$ finitas, quando $n$ é grande (na prática,
  $n \ge 30$):

$$
Z = \frac{\bar{X} - \mu}{\sigma / \sqrt{n}} \xrightarrow{d} N(0, 1)
$$

- **Teorema de Slutsky:** o resultado continua válido trocando $\sigma$ por
  $S$, pois $S \to \sigma$ em probabilidade:

$$
\frac{\bar{X} - \mu}{S / \sqrt{n}} \xrightarrow{d} N(0, 1)
$$

- **Método Delta:** se $g$ é derivável e $g'(\mu) \neq 0$:

$$
\sqrt{n} \left( g(\bar{X}) - g(\mu) \right) \xrightarrow{d} N\left(0,
[g'(\mu)]^2 \sigma^2\right)
$$

**Exemplo 1:** Um dado honesto é lançado 105 vezes. Qual a probabilidade de a
média dos resultados ser maior que $3,8$?

$\mu = 3,5$ e $\sigma^2 = \frac{35}{12} \approx 2,917$. Pelo TCL:

$$
\sigma_{\bar{X}} = \sqrt{\frac{2,917}{105}} = 0,1667 \Rightarrow
P\left(Z > \frac{0,3}{0,1667}\right) = P(Z > 1,8) = 0,0359
$$

**Exemplo 2:** O tempo de atendimento segue uma exponencial com média de
2 minutos (logo $\sigma = 2$). Para $n = 64$ atendimentos, calcule
$P(\bar{X} < 1,5)$.

$$
\sigma_{\bar{X}} = \frac{2}{8} = 0,25 \Rightarrow P\left(Z <
\frac{1,5 - 2}{0,25}\right) = P(Z < -2) = 0,0228
$$

**Exemplo 3:** Qual o tamanho de amostra que garante
$P(|\bar{X} - \mu| < 0,1 \sigma) \ge 0,95$?

- Por Chebyshev (vale para qualquer distribuição):

$$
\frac{1}{k^2} = 0,05 \Rightarrow k = 4,472 \Rightarrow \frac{k
\sigma}{\sqrt{n}} = 0,1 \sigma \Rightarrow n = 2000
$$

- Pelo TCL:

$$
\frac{1,96 \sigma}{\sqrt{n}} = 0,1 \sigma \Rightarrow n = 384,16
\Rightarrow n = 385
$$

- Chebyshev é muito mais **conservador**, pois não usa a forma da
  distribuição

**Exemplo 4:** Seja $X \sim Poisson(\lambda)$. Pelo método delta, encontre a
distribuição aproximada de $\sqrt{\bar{X}}$.

$g(x) = \sqrt{x}$, $g'(\lambda) = \frac{1}{2 \sqrt{\lambda}}$ e
$\sigma^2 = \lambda$:

$$
\sqrt{\bar{X}} \approx N\left(\sqrt{\lambda}, \frac{1}{4 \lambda} \cdot
\frac{\lambda}{n}\right) = N\left(\sqrt{\lambda}, \frac{1}{4n}\right)
$$

A variância não depende mais de $\lambda$ (transformação estabilizadora da
variância).

## Estimação Pontual

### Definição

- Consiste em usar um **único valor** (a estimativa) para estimar o parâmetro
  desconhecido $\theta$
- Um mesmo parâmetro pode ter vários estimadores. As propriedades a seguir
  servem para escolher o melhor

### Principais propriedades dos estimadores

- **Não viés (não tendenciosidade):** o estimador acerta "em média"

$$
E[\hat{\theta}] = \theta
$$

- **Viés:**

$$
B(\hat{\theta}) = E[\hat{\theta}] - \theta
$$

- **Assintoticamente não viesado:** $\lim_{n \to \infty} E[\hat{\theta}] =
  \theta$
- **Erro Quadrático Médio (EQM):** combina variância e viés

$$
EQM(\hat{\theta}) = E[(\hat{\theta} - \theta)^2] = Var(\hat{\theta}) +
[B(\hat{\theta})]^2
$$

- **Eficiência:** entre dois estimadores não viesados, o mais eficiente é o
  de **menor variância**. Eficiência relativa:

$$
ER(\hat{\theta}_1, \hat{\theta}_2) = \frac{Var(\hat{\theta}_2)}{
Var(\hat{\theta}_1)}
$$

- **Consistência:** o estimador converge em probabilidade para $\theta$
  quando $n \to \infty$. Condição suficiente:

$$
\lim_{n \to \infty} EQM(\hat{\theta}) = 0
$$

- **Limite inferior de Cramér-Rao:** nenhum estimador não viesado tem
  variância menor que

$$
Var(\hat{\theta}) \ge \frac{1}{n I(\theta)}, \quad I(\theta) = E\left[
\left( \frac{\partial \ln f(X; \theta)}{\partial \theta} \right)^2 \right]
= -E\left[ \frac{\partial^2 \ln f(X; \theta)}{\partial \theta^2} \right]
$$

- $I(\theta)$ é a **informação de Fisher**. Um estimador não viesado que
  atinge o limite é **eficiente** (UMVU)
- **Suficiência:** $T$ é suficiente para $\theta$ se resume toda a informação
  da amostra sobre $\theta$. Critério da fatoração:

$$
L(\theta) = g(T(\mathbf{x}); \theta) \cdot h(\mathbf{x})
$$

**Exemplo 1:** $\bar{X}$ é não viesado e consistente para $\mu$.

$$
E[\bar{X}] = \frac{1}{n} \sum E[X_i] = \frac{n \mu}{n} = \mu, \quad
EQM(\bar{X}) = \frac{\sigma^2}{n} \to 0
$$

**Exemplo 2:** O estimador $\hat{\sigma}^2 = \frac{1}{n} \sum (X_i -
\bar{X})^2$ é viesado.

$$
E[\hat{\sigma}^2] = \frac{n - 1}{n} \sigma^2 \Rightarrow B(\hat{\sigma}^2) =
-\frac{\sigma^2}{n}
$$

Por isso usa-se $S^2 = \frac{n}{n - 1} \hat{\sigma}^2$, que é não viesado.
Como $B \to 0$, $\hat{\sigma}^2$ é assintoticamente não viesado.

**Exemplo 3:** Compare $T_1 = \bar{X}$ e $T_2 = \frac{X_1 + X_n}{2}$ como
estimadores de $\mu$.

Ambos são não viesados, mas:

$$
Var(T_1) = \frac{\sigma^2}{n}, \quad Var(T_2) = \frac{\sigma^2}{2}
\Rightarrow ER(T_1, T_2) = \frac{n}{2}
$$

$T_1$ é mais eficiente para $n > 2$; $T_2$ não é consistente, pois sua
variância não diminui com $n$.

**Exemplo 4:** Na $U(0, \theta)$, compare $T_1 = 2 \bar{X}$ e
$T_2 = \frac{n + 1}{n} X_{(n)}$, com $X_{(n)} = \max X_i$.

Ambos são não viesados, mas:

$$
Var(T_1) = \frac{\theta^2}{3n}, \quad Var(T_2) = \frac{\theta^2}{n(n + 2)}
$$

$T_2$ é mais eficiente para $n > 1$.

**Exemplo 5:** Mostre que $\bar{X}$ é eficiente para $\lambda$ na
$Poisson(\lambda)$.

$$
\ln f = x \ln \lambda - \lambda - \ln x! \Rightarrow
\frac{\partial^2 \ln f}{\partial \lambda^2} = -\frac{x}{\lambda^2}
\Rightarrow I(\lambda) = \frac{1}{\lambda}
$$

$$
\text{Limite} = \frac{\lambda}{n} = Var(\bar{X}) \Rightarrow \bar{X}
\text{ é eficiente}
$$

### Método dos Momentos

#### Definição

- Iguala os **momentos populacionais** (que dependem dos parâmetros) aos
  **momentos amostrais** correspondentes e resolve o sistema
- Para $k$ parâmetros, usam-se os $k$ primeiros momentos

#### Fórmulas

- Momento populacional de ordem $r$: $\mu_r = E[X^r]$
- Momento amostral de ordem $r$:

$$
m_r = \frac{1}{n} \sum_{i = 1}^{n} X_i^r
$$

- Sistema:

$$
\mu_r(\theta_1, \ldots, \theta_k) = m_r, \quad r = 1, \ldots, k
$$

- É simples, mas os estimadores podem ser pouco eficientes ou até
  impossíveis (fora do espaço paramétrico)

#### Exemplos

**Exemplo 1:** $X \sim Exp(\lambda)$, com $E[X] = \frac{1}{\lambda}$.

$$
\frac{1}{\lambda} = \bar{X} \Rightarrow \hat{\lambda} = \frac{1}{\bar{X}}
$$

**Exemplo 2:** $X \sim N(\mu, \sigma^2)$, com $E[X] = \mu$ e
$E[X^2] = \sigma^2 + \mu^2$.

$$
\hat{\mu} = \bar{X}, \quad \hat{\sigma}^2 = m_2 - \bar{X}^2 = \frac{1}{n}
\sum (X_i - \bar{X})^2
$$

**Exemplo 3:** $X \sim U(0, \theta)$, com amostra $1,2;\ 3,5;\ 2,8;\ 0,9;\
4,1$.

$$
E[X] = \frac{\theta}{2} = \bar{X} \Rightarrow \hat{\theta} = 2 \bar{X} =
2 \cdot 2,5 = 5,0
$$

Se uma observação fosse maior que $2\bar{x}$, a estimativa seria impossível:
uma fraqueza do método.

**Exemplo 4:** $X \sim Gama(\alpha, \beta)$, com $E[X] = \alpha \beta$ e
$Var(X) = \alpha \beta^2$.

$$
\hat{\beta} = \frac{\hat{\sigma}^2}{\bar{X}}, \quad \hat{\alpha} =
\frac{\bar{X}^2}{\hat{\sigma}^2}
$$

### Método de Máxima Verossimilhança

#### Definição

- Escolhe o valor de $\theta$ que torna a amostra observada **mais provável**
- **Função de verossimilhança:** a densidade conjunta da amostra, vista como
  função de $\theta$

$$
L(\theta) = \prod_{i = 1}^{n} f(x_i; \theta)
$$

- O **Estimador de Máxima Verossimilhança (EMV)** $\hat{\theta}$ maximiza
  $L(\theta)$

#### Fórmulas

- Na prática, maximiza-se a **log-verossimilhança** (produto vira soma):

$$
\ell(\theta) = \ln L(\theta) = \sum_{i = 1}^{n} \ln f(x_i; \theta)
$$

- Equação de verossimilhança e condição de máximo:

$$
\frac{d \ell}{d \theta} = 0, \quad \frac{d^2 \ell}{d \theta^2} < 0
$$

- **Invariância:** se $\hat{\theta}$ é EMV de $\theta$, então
  $g(\hat{\theta})$ é EMV de $g(\theta)$
- **Propriedades assintóticas:** o EMV é consistente e

$$
\hat{\theta} \approx N\left(\theta, \frac{1}{n I(\theta)}\right)
$$

- Quando o suporte depende de $\theta$, a derivada não funciona: analisa-se
  $L(\theta)$ diretamente

#### Exemplos

**Exemplo 1:** $X \sim Bernoulli(p)$. Em 100 peças, 12 são defeituosas.

$$
\ell(p) = \sum x_i \ln p + \left(n - \sum x_i\right) \ln(1 - p)
$$

$$
\frac{d\ell}{dp} = \frac{\sum x_i}{p} - \frac{n - \sum x_i}{1 - p} = 0
\Rightarrow \hat{p} = \bar{X} = \frac{12}{100} = 0,12
$$

**Exemplo 2:** $X \sim Poisson(\lambda)$, com amostra $2, 0, 3, 1, 4, 2$.

$$
\ell(\lambda) = \sum x_i \ln \lambda - n \lambda - \sum \ln x_i!
\Rightarrow \frac{d\ell}{d\lambda} = \frac{\sum x_i}{\lambda} - n = 0
$$

$$
\hat{\lambda} = \bar{X} = \frac{12}{6} = 2
$$

**Exemplo 3:** $X \sim Exp(\lambda)$. Encontre o EMV de $\lambda$ e de
$P(X > 1)$.

$$
\ell(\lambda) = n \ln \lambda - \lambda \sum x_i \Rightarrow
\frac{n}{\lambda} - \sum x_i = 0 \Rightarrow \hat{\lambda} =
\frac{1}{\bar{X}}
$$

Pela invariância, como $P(X > 1) = e^{-\lambda}$:

$$
\widehat{P(X > 1)} = e^{-1 / \bar{X}}
$$

**Exemplo 4:** $X \sim N(\mu, \sigma^2)$.

$$
\ell(\mu, \sigma^2) = -\frac{n}{2} \ln(2 \pi \sigma^2) - \frac{1}{2
\sigma^2} \sum (x_i - \mu)^2
$$

Derivando em relação a $\mu$ e a $\sigma^2$:

$$
\hat{\mu} = \bar{X}, \quad \hat{\sigma}^2 = \frac{1}{n} \sum (X_i -
\bar{X})^2
$$

**Exemplo 5:** $X \sim U(0, \theta)$, com amostra $1,2;\ 3,5;\ 2,8;\ 0,9;\
4,1$.

$$
L(\theta) = \frac{1}{\theta^n}, \quad \text{se } \theta \ge x_{(n)}
$$

$L$ é decrescente em $\theta$, logo o máximo ocorre no menor valor
permitido:

$$
\hat{\theta} = X_{(n)} = 4,1
$$

### Método dos Mínimos Quadrados

#### Definição

- Usado quando a média da variável depende de parâmetros por meio de um
  **modelo**, com erros $\varepsilon_i$ de média $0$:

$$
Y_i = g(x_i; \theta) + \varepsilon_i
$$

- Escolhe $\theta$ que **minimiza a soma dos quadrados dos erros**:

$$
SQ(\theta) = \sum_{i = 1}^{n} [y_i - g(x_i; \theta)]^2
$$

- Não exige conhecer a distribuição dos erros. Se os erros são
  $N(0, \sigma^2)$ independentes, coincide com o EMV

#### Fórmulas

- **Regressão linear simples:** $Y_i = \beta_0 + \beta_1 x_i +
  \varepsilon_i$

$$
\hat{\beta}_1 = \frac{S_{xy}}{S_{xx}}, \quad \hat{\beta}_0 = \bar{y} -
\hat{\beta}_1 \bar{x}
$$

$$
S_{xy} = \sum (x_i - \bar{x})(y_i - \bar{y}) = \sum x_i y_i - n \bar{x}
\bar{y}, \quad S_{xx} = \sum (x_i - \bar{x})^2 = \sum x_i^2 - n \bar{x}^2
$$

- Estimador não viesado da variância dos erros:

$$
\hat{\sigma}^2 = \frac{SQ_{Res}}{n - 2} = \frac{\sum (y_i - \hat{y}_i)^2}{n
- 2}
$$

#### Exemplos

**Exemplo 1:** Modelo $Y_i = \mu + \varepsilon_i$.

$$
\frac{d}{d\mu} \sum (y_i - \mu)^2 = -2 \sum (y_i - \mu) = 0 \Rightarrow
\hat{\mu} = \bar{Y}
$$

**Exemplo 2:** Ajuste a reta para os dados abaixo.

| $x$ | 1 | 2 | 3 | 4 | 5 |
| --- | - | - | - | - | - |
| $y$ | 2 | 4 | 5 | 4 | 5 |

$\bar{x} = 3$, $\bar{y} = 4$, $S_{xx} = 10$ e $S_{xy} = 4 + 0 + 0 + 0 + 2 =
6$:

$$
\hat{\beta}_1 = \frac{6}{10} = 0,6, \quad \hat{\beta}_0 = 4 - 0,6 \cdot 3 =
2,2 \Rightarrow \hat{y} = 2,2 + 0,6x
$$

Resíduos: $-0,8;\ 0,6;\ 1,0;\ -0,6;\ -0,2$. Logo:

$$
SQ_{Res} = 2,4 \Rightarrow \hat{\sigma}^2 = \frac{2,4}{3} = 0,8
$$

**Exemplo 3:** Modelo pela origem $Y_i = \beta x_i + \varepsilon_i$, com
$x = (1, 2, 3)$ e $y = (2, 3, 7)$.

$$
\frac{d}{d\beta} \sum (y_i - \beta x_i)^2 = 0 \Rightarrow \hat{\beta} =
\frac{\sum x_i y_i}{\sum x_i^2} = \frac{29}{14} \approx 2,071
$$

## Estimação por Intervalo

### Definição

- Em vez de um único valor, fornece um **intervalo** de valores plausíveis
  para $\theta$, com uma confiança associada
- **Intervalo de confiança (IC)** com coeficiente de confiança
  $\gamma = 1 - \alpha$:

$$
P(L_1 \le \theta \le L_2) = 1 - \alpha
$$

- $L_1$ e $L_2$ são **aleatórios**; $\theta$ é fixo
- **Interpretação:** se repetíssemos a amostragem muitas vezes, cerca de
  $100(1 - \alpha)\%$ dos intervalos construídos conteriam $\theta$. **Não** é
  correto dizer que "$\theta$ tem probabilidade $1 - \alpha$ de estar no
  intervalo calculado"
- **Margem de erro** ($E$): metade da amplitude do intervalo
- Quanto **maior** a confiança, **mais largo** o intervalo; quanto **maior**
  $n$, **mais estreito**

| Confiança $1 - \alpha$ | $\alpha$ | $z_{\alpha / 2}$ |
| ---------------------- | -------- | ---------------- |
| $90\%$                 | $0,10$   | $1,645$          |
| $95\%$                 | $0,05$   | $1,960$          |
| $99\%$                 | $0,01$   | $2,576$          |

### Método da Quantidade Pivotal

#### Definição

- Uma **quantidade pivotal** $Q(X_1, \ldots, X_n; \theta)$ é uma função da
  amostra **e** do parâmetro cuja distribuição **não depende** de $\theta$
- Roteiro:
  1. Encontrar uma quantidade pivotal $Q$
  2. Encontrar $a$ e $b$ tais que $P(a \le Q \le b) = 1 - \alpha$
  3. Isolar $\theta$ na desigualdade $a \le Q \le b$

#### Quantidades pivotais usuais

| Parâmetro              | Quantidade pivotal                                                    | Distribuição           |
| ---------------------- | --------------------------------------------------------------------- | ---------------------- |
| $\mu$ ($\sigma$ conh.) | $\dfrac{\bar{X} - \mu}{\sigma / \sqrt{n}}$                            | $N(0, 1)$              |
| $\mu$ ($\sigma$ desc.) | $\dfrac{\bar{X} - \mu}{S / \sqrt{n}}$                                 | $t_{n - 1}$            |
| $\sigma^2$             | $\dfrac{(n - 1) S^2}{\sigma^2}$                                       | $\chi^2_{n - 1}$       |
| $\sigma_1^2 / \sigma_2^2$ | $\dfrac{S_1^2 / \sigma_1^2}{S_2^2 / \sigma_2^2}$                   | $F_{n_1 - 1, n_2 - 1}$ |
| $\lambda$ (exponencial) | $2 \lambda \sum X_i$                                                 | $\chi^2_{2n}$          |
| $\theta$ (uniforme)    | $\dfrac{X_{(n)}}{\theta}$                                             | $P(Q \le t) = t^n$     |

#### Exemplos

**Exemplo 1:** Deduza o IC para $\mu$ de uma normal com $\sigma$ conhecido.

$$
P\left(-z_{\alpha / 2} \le \frac{\bar{X} - \mu}{\sigma / \sqrt{n}} \le
z_{\alpha / 2}\right) = 1 - \alpha
$$

Isolando $\mu$:

$$
P\left(\bar{X} - z_{\alpha / 2} \frac{\sigma}{\sqrt{n}} \le \mu \le \bar{X}
+ z_{\alpha / 2} \frac{\sigma}{\sqrt{n}}\right) = 1 - \alpha
$$

**Exemplo 2:** $X \sim Exp(\lambda)$, com $n = 10$ e $\sum x_i = 25$.
Construa um IC de $95\%$ para $\lambda$.

Como $2 \lambda X_i \sim \chi^2_2$, a soma $2 \lambda \sum X_i \sim
\chi^2_{20}$:

$$
P\left(9,591 \le 2 \lambda \sum X_i \le 34,170\right) = 0,95
\Rightarrow \lambda \in \left[\frac{9,591}{50}; \frac{34,170}{50}\right] =
[0,192; 0,683]
$$

**Exemplo 3:** $X \sim U(0, \theta)$, com $n = 10$ e $x_{(n)} = 4,1$.
Construa um IC de $95\%$ para $\theta$.

Como $P(X_{(n)} / \theta \le t) = t^n$:

$$
P\left(\alpha^{1/n} \le \frac{X_{(n)}}{\theta} \le 1\right) = 1 - \alpha
\Rightarrow \theta \in \left[X_{(n)}; \frac{X_{(n)}}{\alpha^{1/n}}\right]
$$

$$
0,05^{1/10} = 0,7411 \Rightarrow \theta \in \left[4,1; \frac{4,1}{0,7411}
\right] = [4,10; 5,53]
$$

### Intervalos de Confiança para Populações Normais

#### Média com variância conhecida

$$
IC(\mu; 1 - \alpha) = \bar{x} \pm z_{\alpha / 2} \frac{\sigma}{\sqrt{n}}
$$

- Tamanho de amostra para uma margem de erro $E$:

$$
n = \left( \frac{z_{\alpha / 2} \, \sigma}{E} \right)^2
$$

**Exemplo 1:** $n = 36$, $\bar{x} = 52$ e $\sigma = 6$. IC de $95\%$:

$$
52 \pm 1,96 \cdot \frac{6}{6} = 52 \pm 1,96 \Rightarrow [50,04; 53,96]
$$

**Exemplo 2:** Com $\sigma = 6$, qual $n$ garante erro máximo $E = 1$ com
$95\%$ de confiança?

$$
n = \left( \frac{1,96 \cdot 6}{1} \right)^2 = 138,3 \Rightarrow n = 139
$$

(arredonda-se sempre **para cima**)

#### Média com variância desconhecida

$$
IC(\mu; 1 - \alpha) = \bar{x} \pm t_{n - 1; \alpha / 2} \frac{s}{\sqrt{n}}
$$

**Exemplo 3:** $n = 16$, $\bar{x} = 20$ e $s = 4$. IC de $95\%$:

$$
20 \pm 2,131 \cdot \frac{4}{4} = 20 \pm 2,131 \Rightarrow [17,869; 22,131]
$$

#### Variância

$$
IC(\sigma^2; 1 - \alpha) = \left[ \frac{(n - 1) s^2}{\chi^2_{n - 1;
\alpha / 2}}; \frac{(n - 1) s^2}{\chi^2_{n - 1; 1 - \alpha / 2}} \right]
$$

- O IC para $\sigma$ é obtido tirando a raiz dos extremos
- O intervalo **não** é simétrico em torno de $s^2$

**Exemplo 4:** $n = 10$ e $s^2 = 4$. IC de $95\%$ para $\sigma^2$ e
$\sigma$:

$$
\chi^2_{9; 0,025} = 19,023, \quad \chi^2_{9; 0,975} = 2,700
$$

$$
\sigma^2 \in \left[ \frac{36}{19,023}; \frac{36}{2,700} \right] = [1,892;
13,333] \Rightarrow \sigma \in [1,376; 3,651]
$$

#### Diferença de duas médias

- Variâncias **conhecidas**:

$$
IC(\mu_1 - \mu_2) = (\bar{x}_1 - \bar{x}_2) \pm z_{\alpha / 2}
\sqrt{\frac{\sigma_1^2}{n_1} + \frac{\sigma_2^2}{n_2}}
$$

- Variâncias **desconhecidas e iguais**:

$$
IC(\mu_1 - \mu_2) = (\bar{x}_1 - \bar{x}_2) \pm t_{n_1 + n_2 - 2; \alpha /
2} \, s_p \sqrt{\frac{1}{n_1} + \frac{1}{n_2}}
$$

- Variâncias **desconhecidas e diferentes** ($\nu$ de Welch):

$$
IC(\mu_1 - \mu_2) = (\bar{x}_1 - \bar{x}_2) \pm t_{\nu; \alpha / 2}
\sqrt{\frac{s_1^2}{n_1} + \frac{s_2^2}{n_2}}
$$

- Se o intervalo **contém o zero**, não há evidência de diferença entre as
  médias

**Exemplo 5:** $n_1 = 40$, $\bar{x}_1 = 75$, $\sigma_1 = 8$; $n_2 = 50$,
$\bar{x}_2 = 70$, $\sigma_2 = 10$. IC de $95\%$:

$$
5 \pm 1,96 \sqrt{\frac{64}{40} + \frac{100}{50}} = 5 \pm 1,96 \cdot 1,897 =
5 \pm 3,719 \Rightarrow [1,28; 8,72]
$$

**Exemplo 6:** $n_1 = 10$, $\bar{x}_1 = 25$, $s_1^2 = 20$; $n_2 = 12$,
$\bar{x}_2 = 22$, $s_2^2 = 30$, variâncias iguais. IC de $95\%$:

$$
s_p = \sqrt{25,5} = 5,050, \quad t_{20; 0,025} = 2,086
$$

$$
3 \pm 2,086 \cdot 5,050 \sqrt{\frac{1}{10} + \frac{1}{12}} = 3 \pm 4,51
\Rightarrow [-1,51; 7,51]
$$

Contém o zero: não há evidência de diferença entre as médias.

#### Dados pareados

- As duas medidas são feitas no **mesmo** indivíduo (antes/depois).
  Trabalha-se com as diferenças $d_i = x_i - y_i$:

$$
IC(\mu_D) = \bar{d} \pm t_{n - 1; \alpha / 2} \frac{s_d}{\sqrt{n}}
$$

**Exemplo 7:** As diferenças de peso (antes $-$ depois) de 5 pacientes em uma
dieta foram $2, 4, 1, 3, 5$ kg. IC de $95\%$:

$$
\bar{d} = 3, \quad s_d = \sqrt{2,5} = 1,581, \quad t_{4; 0,025} = 2,776
$$

$$
3 \pm 2,776 \cdot \frac{1,581}{\sqrt{5}} = 3 \pm 1,963 \Rightarrow [1,04;
4,96]
$$

#### Razão de duas variâncias

$$
IC\left(\frac{\sigma_1^2}{\sigma_2^2}\right) = \left[ \frac{s_1^2 /
s_2^2}{F_{\alpha / 2; n_1 - 1, n_2 - 1}}; \frac{s_1^2}{s_2^2} \cdot
F_{\alpha / 2; n_2 - 1, n_1 - 1} \right]
$$

- Se o intervalo **contém o 1**, não há evidência de que as variâncias sejam
  diferentes

**Exemplo 8:** $n_1 = 11$, $s_1^2 = 12$; $n_2 = 16$, $s_2^2 = 5$. IC de
$95\%$:

$$
F_{0,025; 10, 15} = 3,06, \quad F_{0,025; 15, 10} = 3,52
$$

$$
\left[ \frac{2,4}{3,06}; 2,4 \cdot 3,52 \right] = [0,784; 8,448]
$$

Contém o 1: as variâncias podem ser consideradas iguais.

#### Proporção (amostras grandes)

$$
IC(p; 1 - \alpha) = \hat{p} \pm z_{\alpha / 2} \sqrt{\frac{\hat{p}(1 -
\hat{p})}{n}}
$$

- Tamanho de amostra (o caso **conservador** usa $p = 0,5$, que maximiza
  $p(1 - p)$):

$$
n = \frac{z_{\alpha / 2}^2 \, p(1 - p)}{E^2} \le \frac{z_{\alpha / 2}^2}{4
E^2}
$$

**Exemplo 9:** Em 400 entrevistados, 240 aprovam o governo. IC de $95\%$:

$$
\hat{p} = 0,6 \Rightarrow 0,6 \pm 1,96 \sqrt{\frac{0,6 \cdot 0,4}{400}} =
0,6 \pm 0,048 \Rightarrow [0,552; 0,648]
$$

**Exemplo 10:** Qual o tamanho de amostra para estimar uma proporção com erro
máximo de $3\%$ e $95\%$ de confiança, sem informação prévia?

$$
n = \frac{1,96^2}{4 \cdot 0,03^2} = 1067,1 \Rightarrow n = 1068
$$

### Resumo dos intervalos

| Parâmetro                 | Condição                        | Intervalo                                                                 |
| ------------------------- | ------------------------------- | ------------------------------------------------------------------------- |
| $\mu$                     | $\sigma$ conhecido              | $\bar{x} \pm z_{\alpha/2} \frac{\sigma}{\sqrt{n}}$                        |
| $\mu$                     | $\sigma$ desconhecido           | $\bar{x} \pm t_{n-1; \alpha/2} \frac{s}{\sqrt{n}}$                        |
| $\sigma^2$                | População normal                | $\left[\frac{(n-1)s^2}{\chi^2_{sup}}; \frac{(n-1)s^2}{\chi^2_{inf}}\right]$ |
| $\mu_1 - \mu_2$           | $\sigma_1, \sigma_2$ conhecidos | $(\bar{x}_1 - \bar{x}_2) \pm z_{\alpha/2} \sqrt{\frac{\sigma_1^2}{n_1} + \frac{\sigma_2^2}{n_2}}$ |
| $\mu_1 - \mu_2$           | $\sigma_1 = \sigma_2$ desc.     | $(\bar{x}_1 - \bar{x}_2) \pm t_{n_1+n_2-2; \alpha/2} \, s_p \sqrt{\frac{1}{n_1} + \frac{1}{n_2}}$ |
| $\mu_D$                   | Dados pareados                  | $\bar{d} \pm t_{n-1; \alpha/2} \frac{s_d}{\sqrt{n}}$                      |
| $\sigma_1^2 / \sigma_2^2$ | Populações normais              | $\left[\frac{s_1^2/s_2^2}{F_{\alpha/2; n_1-1, n_2-1}}; \frac{s_1^2}{s_2^2} F_{\alpha/2; n_2-1, n_1-1}\right]$ |
| $p$                       | $n$ grande                      | $\hat{p} \pm z_{\alpha/2} \sqrt{\frac{\hat{p}(1-\hat{p})}{n}}$            |

## Exercícios

### Introdução

1. Para estimar a altura média dos 5.000 alunos de uma universidade, mediu-se
   200 alunos, obtendo média de 1,70 m. Identifique a população, a amostra, o
   parâmetro, a estatística e a estimativa.
2. Calcule $\bar{x}$ e $s^2$ da amostra $3, 8, 5, 6, 8$.

### Distribuições amostrais

3. Uma população segue $N(80, 12^2)$. Para $n = 36$, calcule
   $P(\bar{X} < 77)$.
4. Em uma população, $20\%$ dos clientes são inadimplentes. Para uma amostra
   de 400 clientes, calcule $P(\hat{p} > 0,24)$.
5. Uma população normal tem $\sigma^2 = 25$. Para $n = 20$, encontre $c$ tal
   que $P(S^2 > c) = 0,05$.
6. Duas populações normais têm médias iguais, $\sigma_1^2 = 40$ e
   $\sigma_2^2 = 60$. Para $n_1 = 10$ e $n_2 = 15$, calcule
   $P(\bar{X}_1 - \bar{X}_2 > 4)$.
7. Duas populações normais têm variâncias iguais. Para $n_1 = n_2 = 16$,
   encontre $c$ tal que $P(S_1^2 / S_2^2 > c) = 0,05$.
8. O número de chamadas por minuto segue uma $Poisson(4)$. Em 100 minutos,
   qual a probabilidade de a média de chamadas ser maior que $4,3$?

### Estimação pontual

9. Mostre que $\bar{X}$ é um estimador consistente para $\mu$.
10. Sejam $X_1, X_2, X_3$ uma a.a. com média $\mu$ e variância $\sigma^2$.
    Considere $T_1 = \frac{X_1 + X_2 + X_3}{3}$,
    $T_2 = \frac{X_1 + 2X_2 + X_3}{4}$ e $T_3 = \frac{X_1 + X_2}{3}$. Quais
    são não viesados? Qual é o mais eficiente?
11. Mostre que $\bar{X}$ atinge o limite de Cramér-Rao para $p$ na
    $Bernoulli(p)$.
12. $X \sim Geométrica(p)$ (número de tentativas até o primeiro sucesso), com
    $E[X] = \frac{1}{p}$. Encontre o estimador de $p$ pelo método dos
    momentos e calcule a estimativa para a amostra $3, 1, 4, 2, 5$.
13. Encontre o EMV de $\theta$ para $f(x; \theta) = \theta x^{\theta - 1}$,
    $0 < x < 1$.
14. Os tempos (em horas) entre falhas de um equipamento, supostos
    exponenciais, foram $2,1;\ 0,5;\ 1,4;\ 3,0;\ 1,0$. Encontre o EMV de
    $\lambda$ e de $P(X > 2)$.
15. Encontre o EMV de $\sigma^2$ na $N(\mu, \sigma^2)$ com $\mu$
    **conhecido**.
16. Ajuste a reta de mínimos quadrados para $x = (1, 2, 3, 4)$ e
    $y = (3, 5, 6, 8)$.

### Estimação por intervalo

17. $n = 25$, $\bar{x} = 48$ e $\sigma = 5$. Construa os IC de $95\%$ e $99\%$
    para $\mu$. O que acontece com a amplitude?
18. $n = 9$, $\bar{x} = 12$ e $s = 3$ (população normal). Construa o IC de
    $95\%$ para $\mu$.
19. Com $\sigma = 10$, qual o tamanho de amostra para estimar $\mu$ com erro
    máximo de 2 e $99\%$ de confiança?
20. $n = 21$ e $s^2 = 9$ (população normal). Construa o IC de $90\%$ para
    $\sigma^2$.
21. Em 500 peças inspecionadas, 150 apresentaram defeito. Construa o IC de
    $95\%$ para a proporção de defeituosas.
22. Duas máquinas produzem peças. Máquina 1: $n_1 = 8$, $\bar{x}_1 = 30$,
    $s_1 = 4$. Máquina 2: $n_2 = 10$, $\bar{x}_2 = 26$, $s_2 = 5$.
    Supondo variâncias iguais, construa o IC de $95\%$ para $\mu_1 - \mu_2$.
23. $n_1 = n_2 = 11$, $s_1^2 = 8$ e $s_2^2 = 4$. Construa o IC de $90\%$ para
    $\sigma_1^2 / \sigma_2^2$.
24. $X \sim Exp(\lambda)$, com $n = 5$ e $\sum x_i = 10$. Usando a quantidade
    pivotal $2 \lambda \sum X_i$, construa o IC de $90\%$ para $\lambda$.

## Gabarito

### Introdução

1. População: os 5.000 alunos. Amostra: os 200 medidos. Parâmetro: altura
   média $\mu$ dos 5.000. Estatística: $\bar{X}$. Estimativa:
   $\bar{x} = 1,70$ m
2. $\bar{x} = 6$; $s^2 = \frac{9 + 4 + 1 + 0 + 4}{4} = 4,5$

### Distribuições amostrais

3. $\sigma_{\bar{X}} = 2$: $P(Z < -1,5) = 0,0668$
4. $\sigma_{\hat{p}} = \sqrt{\frac{0,2 \cdot 0,8}{400}} = 0,02$:
   $P(Z > 2) = 0,0228$
5. $\frac{19c}{25} = \chi^2_{19; 0,05} = 30,144 \Rightarrow c = 39,66$
6. $Var = 4 + 4 = 8$, $\sigma = 2,828$:
   $P(Z > 1,41) \approx 0,079$
7. $c = F_{0,05; 15, 15} = 2,40$
8. Pelo TCL, $\bar{X} \approx N(4; 0,04)$, $\sigma_{\bar{X}} = 0,2$:
   $P(Z > 1,5) = 0,0668$

### Estimação pontual

9. $\bar{X}$ é não viesado e $EQM(\bar{X}) = Var(\bar{X}) =
   \frac{\sigma^2}{n} \to 0$
10. $T_1$ e $T_2$ são não viesados; $T_3$ é viesado
    ($E[T_3] = \frac{2\mu}{3}$). $Var(T_1) = \frac{\sigma^2}{3}$ e
    $Var(T_2) = \frac{6\sigma^2}{16} = \frac{3\sigma^2}{8}$: $T_1$ é o mais
    eficiente
11. $\ln f = x \ln p + (1 - x) \ln(1 - p)$;
    $I(p) = \frac{1}{p(1 - p)}$. Limite: $\frac{p(1 - p)}{n} =
    Var(\bar{X})$
12. $\frac{1}{p} = \bar{X} \Rightarrow \hat{p} = \frac{1}{\bar{X}}$.
    $\bar{x} = 3 \Rightarrow \hat{p} = \frac{1}{3}$
13. $\ell = n \ln \theta + (\theta - 1) \sum \ln x_i$:
    $\hat{\theta} = -\dfrac{n}{\sum \ln x_i}$
14. $\bar{x} = 1,6 \Rightarrow \hat{\lambda} = 0,625$. Pela invariância,
    $\widehat{P(X > 2)} = e^{-2 \cdot 0,625} = e^{-1,25} \approx 0,2865$
15. $\hat{\sigma}^2 = \frac{1}{n} \sum (X_i - \mu)^2$ (não viesado, pois
    $\mu$ é conhecido)
16. $\bar{x} = 2,5$, $\bar{y} = 5,5$, $S_{xx} = 5$, $S_{xy} = 8$:
    $\hat{\beta}_1 = 1,6$, $\hat{\beta}_0 = 1,5$. $\hat{y} = 1,5 + 1,6x$

### Estimação por intervalo

17. $95\%$: $48 \pm 1,96 \Rightarrow [46,04; 49,96]$.
    $99\%$: $48 \pm 2,576 \Rightarrow [45,42; 50,58]$. A amplitude aumenta
    com a confiança
18. $t_{8; 0,025} = 2,306$: $12 \pm 2,306 \Rightarrow [9,694; 14,306]$
19. $n = \left(\frac{2,576 \cdot 10}{2}\right)^2 = 165,9 \Rightarrow
    n = 166$
20. $\chi^2_{20; 0,05} = 31,410$ e $\chi^2_{20; 0,95} = 10,851$:
    $\left[\frac{180}{31,410}; \frac{180}{10,851}\right] = [5,731; 16,588]$
21. $\hat{p} = 0,3$: $0,3 \pm 1,96 \cdot 0,0205 = 0,3 \pm 0,040 \Rightarrow
    [0,260; 0,340]$
22. $s_p^2 = \frac{7 \cdot 16 + 9 \cdot 25}{16} = 21,06$, $s_p = 4,589$,
    $t_{16; 0,025} = 2,120$: $4 \pm 2,120 \cdot 4,589 \cdot 0,4743 =
    4 \pm 4,61 \Rightarrow [-0,61; 8,61]$. Contém o zero
23. $F_{0,05; 10, 10} = 2,98$: $\left[\frac{2}{2,98}; 2 \cdot 2,98\right] =
    [0,671; 5,96]$. Contém o 1
24. $2 \lambda \sum X_i \sim \chi^2_{10}$, $\chi^2_{10; 0,95} = 3,940$ e
    $\chi^2_{10; 0,05} = 18,307$:
    $\left[\frac{3,940}{20}; \frac{18,307}{20}\right] = [0,197; 0,915]$
