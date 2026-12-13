# $p\text{-}valor$

## Definição

- O $p\text{-}valor$ (ou **valor-p**, do inglês _p-value_) é a probabilidade
  de, **supondo $H_0$ verdadeira**, obter um valor da estatística do teste
  **tão extremo quanto o observado, ou mais extremo**, na direção indicada por
  $H_1$
- Mede o quanto os dados observados são **compatíveis com $H_0$**:
  - $p\text{-}valor$ **pequeno**: o resultado seria raro se $H_0$ fosse
    verdadeira, logo há evidência **contra** $H_0$
  - $p\text{-}valor$ **grande**: o resultado é plausível sob $H_0$, logo não há
    evidência suficiente contra $H_0$
- Também é chamado de **nível descritivo** ou **nível de significância
  observado**: é o **menor** $\alpha$ para o qual $H_0$ seria rejeitada com os
  dados obtidos
- É um número entre $0$ e $1$ calculado **a partir da amostra**; já o nível de
  significância $\alpha$ é fixado **antes** de coletar os dados

Formalmente, sendo $T$ a estatística do teste e $t_{obs}$ o seu valor
observado:

$$
p\text{-}valor = P(T\ \text{tão ou mais extremo que}\ t_{obs} \mid H_0\
\text{verdadeira})
$$

### O que o $p\text{-}valor$ **não** é

- **Não** é a probabilidade de $H_0$ ser verdadeira: $p\text{-}valor = P(dados
  \mid H_0)$, e não $P(H_0 \mid dados)$
- **Não** é a probabilidade de o resultado ter ocorrido "por acaso"
- **Não** mede o **tamanho** nem a **importância prática** de um efeito: com
  $n$ muito grande, diferenças irrelevantes geram $p\text{-}valores$ minúsculos
- $p\text{-}valor \gt \alpha$ **não prova** que $H_0$ é verdadeira; apenas
  indica que os dados não trazem evidência suficiente para rejeitá-la
- $0,05$ não é um limite mágico: $p = 0,049$ e $p = 0,051$ representam
  praticamente a mesma evidência

## Fórmulas

### Regra de decisão

$$
\begin{cases}
p\text{-}valor \le \alpha & \Rightarrow \text{rejeitamos}\ H_0 \\
p\text{-}valor \gt \alpha & \Rightarrow \text{não rejeitamos}\ H_0
\end{cases}
$$

### Caso geral

Seja $T$ a estatística do teste e $t_{obs}$ o valor observado. Sob $H_0$:

| Tipo de teste           | $H_1$                   | $p\text{-}valor$                                       |
| ----------------------- | ----------------------- | ------------------------------------------------------ |
| Unilateral à direita    | $\theta \gt \theta_0$   | $P(T \ge t_{obs})$                                     |
| Unilateral à esquerda   | $\theta \lt \theta_0$   | $P(T \le t_{obs})$                                     |
| Bilateral               | $\theta \neq \theta_0$  | $2 \cdot \min\{P(T \le t_{obs}),\ P(T \ge t_{obs})\}$  |

### Estatística $Z$ (distribuição simétrica)

Sendo $\Phi$ a função de distribuição acumulada da normal padrão $N(0, 1)$:

| $H_1$                   | $p\text{-}valor$                              |
| ----------------------- | --------------------------------------------- |
| $\theta \gt \theta_0$   | $1 - \Phi(z_{obs})$                           |
| $\theta \lt \theta_0$   | $\Phi(z_{obs})$                               |
| $\theta \neq \theta_0$  | $2 \cdot [1 - \Phi(\lvert z_{obs} \rvert)]$   |

Para a $t$ de Student com $gl$ graus de liberdade vale o mesmo, trocando $\Phi$
pela acumulada $F_{t_{gl}}$.

### Estatísticas mais usadas

- Média com $\sigma$ conhecido:

$$
Z = \frac{\bar{X} - \mu_0}{\sigma / \sqrt{n}} \sim N(0, 1)
$$

- Média com $\sigma$ desconhecido:

$$
T = \frac{\bar{X} - \mu_0}{S / \sqrt{n}} \sim t_{n - 1}
$$

- Proporção (com $n p_0 \ge 5$ e $n (1 - p_0) \ge 5$):

$$
Z = \frac{\hat{p} - p_0}{\sqrt{\dfrac{p_0 (1 - p_0)}{n}}} \approx N(0, 1)
$$

- Variância de uma população normal:

$$
\chi^2 = \frac{(n - 1) S^2}{\sigma_0^2} \sim \chi^2_{n - 1}
$$

### Caso discreto (teste binomial exato)

Se $X \sim Bin(n, p_0)$ sob $H_0$ e foram observados $x$ sucessos:

$$
p\text{-}valor = P(X \ge x) = \sum_{k = x}^{n} \binom{n}{k} p_0^k
(1 - p_0)^{n - k} \quad (H_1: p \gt p_0)
$$

$$
p\text{-}valor = P(X \le x) = \sum_{k = 0}^{x} \binom{n}{k} p_0^k
(1 - p_0)^{n - k} \quad (H_1: p \lt p_0)
$$

### Propriedades

- Se $T$ é contínua e $H_0$ é verdadeira, o $p\text{-}valor$ tem distribuição
  **uniforme** em $[0, 1]$. Por isso:

$$
P(p\text{-}valor \le \alpha \mid H_0) = \alpha
$$

  ou seja, a regra "rejeitar se $p\text{-}valor \le \alpha$" tem probabilidade
  de erro tipo I igual a $\alpha$
- **Relação com intervalo de confiança**: num teste bilateral, $p\text{-}valor
  \le \alpha$ se e somente se $\theta_0$ **não pertence** ao intervalo de
  confiança de $100(1 - \alpha)\%$
- Num teste unilateral na direção do efeito observado, o $p\text{-}valor$ é a
  **metade** do $p\text{-}valor$ bilateral

### Procedimento de utilização

1. Definir as hipóteses nula ($H_0$) e alternativa ($H_1$)
2. Coletar os dados
3. Escolher o nível de significância $\alpha$
4. Calcular a estatística do teste
5. Calcular o $p\text{-}valor$
6. Comparar o $p\text{-}valor$ com o $\alpha$
7. Interpretar o resultado

## Exemplos

**Exemplo 1 (teste $Z$ unilateral à direita):**

Um pacote de café deve conter, em média, $500\ g$, com desvio padrão conhecido
$\sigma = 20\ g$. Um fiscal suspeita que a máquina está colocando café **a
mais**. Em uma amostra de $n = 36$ pacotes, obteve $\bar{x} = 507\ g$. Teste
com $\alpha = 5\%$.

1. Definir as hipóteses
   - $H_0$: $\mu = 500$
   - $H_1$: $\mu \gt 500$ (unilateral à direita)
2. Coletar os dados
   - $n = 36$, $\bar{x} = 507$, $\sigma = 20$
3. Escolher o nível de significância
   - $\alpha = 0,05$
4. Calcular a estatística do teste
   - $z_{obs} = \dfrac{507 - 500}{20 / \sqrt{36}} = \dfrac{7}{3,333} = 2,10$
5. Calcular o $p\text{-}valor$
   - $p\text{-}valor = P(Z \ge 2,10) = 1 - \Phi(2,10) = 1 - 0,9821 = 0,0179$
6. Comparar o $p\text{-}valor$ com o $\alpha$
   - $0,0179 \le 0,05$, portanto rejeitamos $H_0$
7. Interpretar o resultado
   - Há evidência, ao nível de $5\%$, de que a máquina coloca em média mais de
     $500\ g$ por pacote. Note que, com $\alpha = 1\%$, **não** rejeitaríamos
     $H_0$, pois $0,0179 \gt 0,01$

**Exemplo 2 (proporção, teste bilateral):**

Historicamente, $30\%$ dos clientes de uma loja compram pelo aplicativo. Após
uma mudança no layout, em uma amostra de $n = 400$ clientes, $138$ compraram
pelo aplicativo. A proporção mudou? Use $\alpha = 5\%$.

1. Definir as hipóteses
   - $H_0$: $p = 0,30$
   - $H_1$: $p \neq 0,30$ (bilateral)
2. Coletar os dados
   - $\hat{p} = \dfrac{138}{400} = 0,345$
3. Escolher o nível de significância
   - $\alpha = 0,05$
4. Calcular a estatística do teste
   - $\sqrt{\dfrac{0,30 \cdot 0,70}{400}} = 0,02291$
   - $z_{obs} = \dfrac{0,345 - 0,30}{0,02291} = 1,964$
5. Calcular o $p\text{-}valor$
   - $p\text{-}valor = 2 \cdot [1 - \Phi(1,964)] = 2 \cdot (1 - 0,97523) =
     0,0495$
6. Comparar o $p\text{-}valor$ com o $\alpha$
   - $0,0495 \le 0,05$, portanto rejeitamos $H_0$
7. Interpretar o resultado
   - Há evidência de que a proporção mudou. Porém, o $p\text{-}valor$ está
     **muito próximo** de $\alpha$: a evidência é fraca e deve ser relatada
     com cautela (ex.: $p = 0,0495$), e não apenas como "significativo"

**Exemplo 3 (teste $t$ unilateral à esquerda):**

Um fabricante afirma que seus cabos suportam, em média, $50\ kg$. Uma amostra
de $n = 16$ cabos apresentou $\bar{x} = 47,5\ kg$ e $s = 4\ kg$. Há evidência
de que a carga média é **menor** que a anunciada? Use $\alpha = 5\%$.

1. Definir as hipóteses
   - $H_0$: $\mu = 50$
   - $H_1$: $\mu \lt 50$ (unilateral à esquerda)
2. Coletar os dados
   - $n = 16$, $\bar{x} = 47,5$, $s = 4$
3. Escolher o nível de significância
   - $\alpha = 0,05$
4. Calcular a estatística do teste
   - $\sigma$ desconhecido, então usamos $t$ de Student com $gl = 15$
   - $t_{obs} = \dfrac{47,5 - 50}{4 / \sqrt{16}} = \dfrac{-2,5}{1} = -2,5$
5. Calcular o $p\text{-}valor$
   - $p\text{-}valor = P(T_{15} \le -2,5) \approx 0,0123$
   - Pela tabela: $t_{15; 0,025} = 2,131$ e $t_{15; 0,01} = 2,602$, logo
     $0,01 \lt p\text{-}valor \lt 0,025$
6. Comparar o $p\text{-}valor$ com o $\alpha$
   - $0,0123 \le 0,05$, portanto rejeitamos $H_0$
7. Interpretar o resultado
   - Há evidência de que a carga média suportada é inferior a $50\ kg$

**Exemplo 4 (binomial exato, caso discreto):**

Um tratamento tem taxa de cura de $60\%$. Um novo tratamento foi aplicado em
$n = 20$ pacientes e curou $16$. O novo tratamento é melhor? Use $\alpha = 5\%$.

1. Definir as hipóteses
   - $H_0$: $p = 0,6$
   - $H_1$: $p \gt 0,6$
2. Coletar os dados
   - $x = 16$ curas em $n = 20$; sob $H_0$, $X \sim Bin(20; 0,6)$
3. Escolher o nível de significância
   - $\alpha = 0,05$
4. Calcular a estatística do teste
   - A própria contagem $X$ é a estatística do teste: $x_{obs} = 16$
5. Calcular o $p\text{-}valor$
   - $p\text{-}valor = P(X \ge 16) = \displaystyle\sum_{k = 16}^{20}
     \binom{20}{k} 0,6^k \cdot 0,4^{20 - k}$

| $k$                | $16$     | $17$     | $18$     | $19$     | $20$     |
| ------------------ | -------- | -------- | -------- | -------- | -------- |
| $P(X = k)$         | $0,0350$ | $0,0123$ | $0,0031$ | $0,0005$ | $0,0000$ |

   - $p\text{-}valor = 0,0350 + 0,0123 + 0,0031 + 0,0005 + 0,0000 \approx 0,051$
6. Comparar o $p\text{-}valor$ com o $\alpha$
   - $0,051 \gt 0,05$, portanto **não** rejeitamos $H_0$
7. Interpretar o resultado
   - Embora $\hat{p} = 0,8$ seja bem maior que $0,6$, com apenas $20$ pacientes
     não há evidência suficiente, ao nível de $5\%$, de que o novo tratamento
     seja melhor. Isso **não** prova que ele é igual ao antigo

**Exemplo 5 (variância, teste bilateral com $\chi^2$):**

O diâmetro de peças segue distribuição normal e a especificação exige
$\sigma^2 = 4\ mm^2$. Em uma amostra de $n = 25$ peças obteve-se $s^2 = 9\
mm^2$. A variância é diferente da especificada? Use $\alpha = 1\%$.

1. Definir as hipóteses
   - $H_0$: $\sigma^2 = 4$
   - $H_1$: $\sigma^2 \neq 4$ (bilateral)
2. Coletar os dados
   - $n = 25$, $s^2 = 9$
3. Escolher o nível de significância
   - $\alpha = 0,01$
4. Calcular a estatística do teste
   - $\chi^2_{obs} = \dfrac{(25 - 1) \cdot 9}{4} = 54$, com $gl = 24$
5. Calcular o $p\text{-}valor$
   - $P(\chi^2_{24} \ge 54) \approx 0,00043$ e $P(\chi^2_{24} \le 54) \approx
     0,99957$
   - $p\text{-}valor = 2 \cdot \min\{0,99957;\ 0,00043\} = 0,00085$
6. Comparar o $p\text{-}valor$ com o $\alpha$
   - $0,00085 \le 0,01$, portanto rejeitamos $H_0$
7. Interpretar o resultado
   - Há forte evidência de que a variância do diâmetro difere de $4\ mm^2$

**Exemplo 6 (um mesmo $p\text{-}valor$, vários $\alpha$):**

Como o $p\text{-}valor$ é o menor $\alpha$ que leva à rejeição, basta calculá-lo
uma vez para decidir em qualquer nível. Para o Exemplo 1 ($p\text{-}valor =
0,0179$):

| $\alpha$  | Comparação          | Decisão              |
| --------- | ------------------- | -------------------- |
| $0,10$    | $0,0179 \le 0,10$   | Rejeita $H_0$        |
| $0,05$    | $0,0179 \le 0,05$   | Rejeita $H_0$        |
| $0,01$    | $0,0179 \gt 0,01$   | Não rejeita $H_0$    |

## Exercícios

### Conceitos

1. Explique, com suas palavras, o que significa obter $p\text{-}valor = 0,03$
   em um teste de hipóteses.
2. Classifique como verdadeira ou falsa e justifique:
   1. Se $p\text{-}valor = 0,02$, a probabilidade de $H_0$ ser verdadeira é
      $2\%$.
   2. Se $p\text{-}valor = 0,40$, então $H_0$ é verdadeira.
   3. Quanto menor o $p\text{-}valor$, mais forte a evidência contra $H_0$.
   4. Um $p\text{-}valor$ muito pequeno garante que o efeito tem importância
      prática.
3. Um teste resultou em $p\text{-}valor = 0,07$. Qual a decisão para $\alpha =
   0,01$, $\alpha = 0,05$ e $\alpha = 0,10$?
4. Por que, num teste bilateral, o $p\text{-}valor$ é multiplicado por $2$?

### Cálculo

5. Em um teste $Z$, obteve-se $z_{obs} = 1,80$. Calcule o $p\text{-}valor$
   para $H_1: \mu \gt \mu_0$ e para $H_1: \mu \neq \mu_0$. Em quais casos
   rejeita-se $H_0$ ao nível de $5\%$?
6. Uma garrafa deve ter $100\ ml$ e $\sigma = 6\ ml$. Em $n = 49$ garrafas,
   $\bar{x} = 98,2\ ml$. Teste $H_0: \mu = 100$ contra $H_1: \mu \lt 100$
   calculando o $p\text{-}valor$, com $\alpha = 5\%$.
7. Uma moeda foi lançada $225$ vezes e deu $126$ caras. Calcule o
   $p\text{-}valor$ para testar se a moeda é honesta e conclua com $\alpha =
   5\%$.
8. O tempo médio de entrega de uma empresa era de $5$ dias. Em uma amostra de
   $n = 25$ entregas, $\bar{x} = 5,4$ e $s = 0,8$ dias. Teste se o tempo médio
   aumentou com $\alpha = 1\%$ (use $P(T_{24} \ge 2,5) \approx 0,0098$).
9. Um site afirma que $25\%$ dos visitantes clicam em um anúncio. Em $15$
   visitantes, apenas $1$ clicou. Calcule o $p\text{-}valor$ exato para $H_1:
   p \lt 0,25$ e conclua com $\alpha = 5\%$.
10. Um processo deve ter $\sigma^2 \le 0,0016$. Uma amostra de $n = 20$ itens
    apresentou $s^2 = 0,0025$. Teste $H_1: \sigma^2 \gt 0,0016$ com $\alpha =
    5\%$ (use $P(\chi^2_{19} \ge 29,69) \approx 0,056$).

### Interpretação

11. Uma pesquisa com $n = 1.000.000$ pessoas encontrou diferença de $0,1$ ponto
    na média de uma escala de $0$ a $100$, com $p\text{-}valor \lt 0,0001$. O
    resultado é estatisticamente significativo? É relevante na prática?
12. O intervalo de confiança de $95\%$ para $\mu$ é $[48,3;\ 53,1]$. Sem
    fazer contas, diga se o $p\text{-}valor$ do teste bilateral de $H_0: \mu =
    50$ é maior ou menor que $0,05$. E para $H_0: \mu = 47$?
13. Em uma amostra de $n = 10$, obteve-se $\bar{x} = 52,8$ e $s = 4,5$. Teste
    $H_0: \mu = 50$ contra $H_1: \mu \neq 50$ com $\alpha = 5\%$ (use
    $P(T_9 \ge 1,968) \approx 0,0403$). O que mudaria se $H_1$ fosse $\mu \gt
    50$?

## Gabarito

### Conceitos

1. Se $H_0$ fosse verdadeira, haveria apenas $3\%$ de chance de obter um
   resultado tão ou mais extremo que o observado. Rejeita-se $H_0$ para
   qualquer $\alpha \ge 0,03$
2. 1. Falsa: o $p\text{-}valor$ é $P(dados \mid H_0)$, não $P(H_0 \mid
      dados)$
   2. Falsa: apenas não há evidência para rejeitar $H_0$
   3. Verdadeira
   4. Falsa: significância estatística não implica relevância prática
3. $\alpha = 0,01$: não rejeita; $\alpha = 0,05$: não rejeita; $\alpha =
   0,10$: rejeita
4. Porque, em $H_1: \theta \neq \theta_0$, valores extremos nas **duas**
   caudas contam como evidência contra $H_0$; somam-se as duas caudas, que
   são iguais em distribuições simétricas

### Cálculo

5. Unilateral: $1 - \Phi(1,80) = 0,0359$ (rejeita). Bilateral: $2 \cdot
   0,0359 = 0,0719$ (não rejeita)
6. $z_{obs} = \dfrac{98,2 - 100}{6 / 7} = -2,10$; $p\text{-}valor =
   \Phi(-2,10) = 0,0179 \le 0,05$: rejeita $H_0$; o volume médio é menor que
   $100\ ml$
7. $\hat{p} = 0,56$; $z_{obs} = \dfrac{0,56 - 0,5}{\sqrt{0,25 / 225}} =
   \dfrac{0,06}{0,0333} = 1,80$; $p\text{-}valor = 2 \cdot 0,0359 = 0,0719
   \gt 0,05$: não rejeita $H_0$; não há evidência de que a moeda seja viciada
8. $t_{obs} = \dfrac{5,4 - 5}{0,8 / 5} = 2,5$, $gl = 24$; $p\text{-}valor
   \approx 0,0098 \le 0,01$: rejeita $H_0$; o tempo médio aumentou
9. $X \sim Bin(15; 0,25)$: $P(X = 0) = 0,75^{15} = 0,0134$ e $P(X = 1) = 15
   \cdot 0,25 \cdot 0,75^{14} = 0,0668$; $p\text{-}valor = P(X \le 1) =
   0,0802 \gt 0,05$: não rejeita $H_0$
10. $\chi^2_{obs} = \dfrac{19 \cdot 0,0025}{0,0016} = 29,69$, $gl = 19$;
    $p\text{-}valor \approx 0,056 \gt 0,05$: não rejeita $H_0$ (mas
    rejeitaria com $\alpha = 10\%$)

### Interpretação

11. É estatisticamente significativo, pois $p\text{-}valor \lt \alpha$ para
    qualquer $\alpha$ usual, mas a diferença ($0,1$ em $100$) é
    irrelevante na prática: com $n$ enorme, efeitos ínfimos são detectados
12. $50 \in [48,3;\ 53,1]$, logo $p\text{-}valor \gt 0,05$. $47 \notin
    [48,3;\ 53,1]$, logo $p\text{-}valor \le 0,05$
13. $t_{obs} = \dfrac{52,8 - 50}{4,5 / \sqrt{10}} = 1,968$; bilateral:
    $p\text{-}valor = 2 \cdot 0,0403 = 0,0806 \gt 0,05$: não rejeita $H_0$.
    Com $H_1: \mu \gt 50$, $p\text{-}valor = 0,0403 \le 0,05$: rejeitaria
    $H_0$. Por isso $H_1$ deve ser escolhida **antes** de ver os dados
