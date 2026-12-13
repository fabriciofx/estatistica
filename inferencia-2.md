# Inferência Estatística II

## Teste de Hipóteses

### Hipótese nula ($H_0$)

- É a hipótese padrão, a que representa a ausência de efeito, mudança ou
  diferença
- Representa o que se assume como verdadeiro até prova em contrário
- **Sempre** contém e igualdade ($=$, $\ge$ ou $\le$)
- É a afirmação que representa "não mudou nada"

### Hipótese alternativa ($H_1$)

- É a hipótese que queremos testar ou evidenciar
- É a afirmação que representa a mudança que se quer detectar
- **Nunca** tem igualdade
- Também conhecida como a "hipótese do pesquisador" (o que o pesquisador quer
  provar?)
- É a frase que contiver "suspeita-se", "quer verificar" ou "quer saber se"

**Exemplos:**

**Média**

Um fabricante afirma que a vida média de uma bateria é de 100 horas.

- $H_0$: $\mu = 100$
- $H_1$: $\mu \neq 100$

Uma máquina deveria encher garrafas com 500 ml. Suspeita-se que a máquina não
está enchendo corretamente.

- $H_0$: $\mu = 500$
- $H_1$: $\mu \neq 500$

**Teste unilateral**

Queremos saber se um remédio aumenta o tempo de vida de um paciente.

- $H_0$: $\mu \le 100$
- $H_1$: $\mu \gt 100$

Queremos saber se um fertilizante aumenta a produção média.

- $H_0$: $\mu \le \mu_0$
- $H_1$: $\mu \gt \mu_0$

**Proporção**

Uma moeda é honesta?

- $H_0$: $p = 0,5$
- $H_1$: $p \neq 0,5$

## $p\text{-}valor$

- A probabilidade de observar um resultado tão extremo quanto o obtido (ou mais
extremo), assumindo que a hipótese nula $H_0$ é verdadeira.
- Serve para decidir de rejeitamos ou não a hipótese nula ($H_0$)
- Responde à pergunta: se $H_0$ fosse verdadeira, qual a chance de obter um
  resultado como esse?
  - Se $p\text{-}valor$ for pequeno, resultado raro sob $H_0$
  - Se $p\text{-}valor$ for grande, resultado plausível sob $H_0$

Formalmente:

$p\text{-}valor = P(resultado\ tão\ extremo\ quanto\ o\ observado\ |\ H_0\
verdadeira)$

### Procedimento de utilização

1. Definir as hipóteses nula ($H_0$) e alternativa ($H_1$)
2. Coletar dados
3. Escolher o nível de significância (por exemplo, $\alpha = 5\% (0,05)$)
4. Calcular a estatística do teste
5. Calcular o $p\text{-}valor$
6. Comparar o $p\text{-}valor$ com o $\alpha$:
   - Se $p\text{-}valor \le \alpha$, rejeitamos $H_0$
   - Se $p\text{-}valor \gt \alpha$, não rejeitamos $H_0$
7. Interpretar o resultado

**Exemplo 1:**

Verificar se uma determinada moeda é justa. Se uma moeda é justa, a
probabilidade $p$ de sair cara é $0,5$.

1. Definir as hipóteses
   - $H_0$: $p = 0,5$ (moeda justa)
   - $H_1$: $p \neq 0,5$ (moeda não justa)
   - Observe que este é um teste bilateral
2. Coletar os dados
   - Jogamos a moeda 100 vezes ($n = 100$) e obtivemos 70 ($x = 70$) caras.
     Logo, a proporção amostral é $\hat{p} = \displaystyle\frac{x}{n} =
     \displaystyle\frac{70}{100} = 0,7$
3. Escolher o nível de significância
   - Vamos escolher um $\alpha = 5\% (0,05)$
4. Calcular a estatística do teste
   - Como é uma proporção, usamos o **teste Z**:<br>
    $Z = \displaystyle\frac{\hat{p} - p_0}{\sqrt{\frac{p_0 (1 - p_0)}{n}}} =
    \displaystyle\frac{0,7 - 0,5}{\sqrt{\frac{0,5 (1 - 0,5)}{100}}} = 4$
5. Calcular o $p\text{-}valor$
   - $P(|Z| \ge 4)$
   - Na tabela da distribuição normal, temos $P(|Z| \ge 4) \approx 0,00003$
   - Como teste é bilateral, temos: $p\text{-}valor = 2 \cdot 0,00003 = 0,00006$
6. Comparar o $p\text{-}valor$ com o $\alpha$
   - $p\text{-}valor \lt \alpha$
   - $0,00006 \le 0,05$
   - Portanto, rejeitamos $H_0$
7. Interpretar o resultado
   - Como rejeitamos $H_0$, existe evidência estatística de que a moeda
     provavelmente não é honesta.

**Exemplo 2:**

Uma empresa afirma que a vida média ($\mu$) de suas baterias é de pelo menos 10
horas. Queremos verificar se na prática as baterias duram menos que isso.

1. Definir as hipóteses
   - $H_0$: $\mu \ge 10$
   - $H_1$: $\mu \lt 10$
2. Coletar os dados
   - Foram testadas 25 baterias ($n = 25$) e a média observada foi de 9,2 horas
     ($\bar{x} = 9,2$) com desvio padrão amostral de 2 ($s = 2$).
3. Escolher o nível de significância
   - Vamos escolher um $\alpha = 5\% (0,05)$
4. Calcular a estatística do teste
   - Como o desvio populacional é desconhecido, usamos o **teste t de
     Student**:<br>
    $T = \displaystyle\frac{\bar{x} - \mu_0}{s / \sqrt{n}} =
    \displaystyle\frac{9,2 - 10}{2 / \sqrt{25}} = -2$
   - Graus de liberdade:<br>
    $gl = n - 1 = 25 - 1 = 24$
5. Calcular o $p\text{-}valor$
   - $P(T \le -2)$
   - Ver este valor na tabela t de Student com 24 graus de liberade:<br>
    $p\text{-}valor \approx 0,03$
6. Comparar o $p\text{-}valor$ com o $\alpha$
   - $p\text{-}valor \lt \alpha$
   - $0,03 \le 0,05$
   - Portanto, rejeitamos $H_0$
7. Interpretar o resultado
   - Como rejeitamos $H_0$, existe evidência estatística de que a vida média da
     bateria seja menor que 10 horas.

## Teste sobre uma população normal com média e variância conhecidas

Sejam $X_1,...,X_n$ uma amostra aleatória de tamanho $n$ de distribuição $X
\sim \mathcal{N}(\mu, \sigma^2)$ com $\mu$ e $\sigma^2$ conhecidas.

**Teste Z:**

$Z_c = \displaystyle\frac{\bar{x} - \mu_0}{\sigma/\sqrt{n}}$

**Exemplo 1:**

Os Brasileiros que deram entrada na declaração do imposto de renda de 2011 antes
de 31 de março de 2012 tem uma restituição média de R\$ 1.056,00. Considere a
população de entregadores de "última hora" que despacharam suas declarações
durante os últimos cinco dias do período de entrega do imposto de renda (26 até
30 de abril). Sabe-se que o desvio padrão populacional ($\sigma$) é de R\$
800,00. Um pesquisador sugere que uma das razões para que os indivíduos esperem
até os últimos dias para entregar suas declarações é que em média eles tem uma
restituição mais baixa do que os primeiros entregadores. Para uma amostra de 100
indivíduos que entregaram a declaração nos últimos 5 dias, a restituição média
da amostra foi de R\$ 950,00. Qual é a sua conclusão? Considere um nível de
significância de 5%.

1. Definir as hipóteses nula ($H_0$) e alternativa ($H_1$)
   - $H_0$: $\mu \ge 1056$
   - $H_1$: $\mu \lt 1056$
2. Coletar dados
   - $\bar{x} = 950$, $\mu_0 = 1.056$, $\sigma = 800$ e $n = 100$
3. Escolher o nível de significância
   - $\alpha = 5\% (0,05)$
4. Calcular a estatística do teste
   - $Z_c = \displaystyle\frac{\bar{x} - \mu_0}{\sigma / \sqrt{n}} = \frac{950 -
     1056}{800 / \sqrt{100}} = -1,325$
   - Como $\alpha = 5\%$, o limite da RC é $z_{0,05} = -1,65$. Comparando com a
     estatística do teste, temos: $−1,325 \gt −1,65$ então, não rejeitamos
     $H_0$, ou seja, não temos evidência suficientes para rejeitar $H_0$.
5. Calcular o $p\text{-}valor$
   - Da tabela da normal temos que $P(Z \le -1,325) \approx 0,0934$
   - $P(Z \le Z_c) = P(Z \le -1,325) = 0,0934$
6. Comparar o $p\text{-}valor$ com o $\alpha$
   - Como $0,0934 \gt 0,05$, então, não rejeitamos $H_0$, ou seja, não temos
     evidências suficientes para rejeitar $H_0$.
7. Interpretar o resultado
   - Como não rejeitamos $H_0$, não podemos afirmar que aqueles que entregaram a
     declaração do imposto de renda de última hora são aqueles que têm uma menor
     restituição a receber.

**Exemplo 2:**

Uma fábrica de automóveis anuncia que seus carros consomem em média 9,4 km/L,
com desvio padrão populacional ($\sigma$) de 0,79 litros. Uma revista com base
em resultados preliminares desconfia da afirmação acima do fabricante e resolve
testar tal hipótese analisando 32 automóveis dessa marca, obtendo 9 km/L como
consumo médio. O que a revista pode concluir sobre o anúncio da fábrica ao nível
de significância de 5%.

1. Definir as hipóteses nula ($H_0$) e alternativa ($H_1$)
   - $H_0$: $\mu = 9,4$
   - $H_1$: $\mu \neq 9,4$
   - Observe que o teste será bilateral.
2. Coletar dados
   - $\bar{x} = 9$, $\mu_0 = 9,4$, $\sigma = 0,79$ e $n = 32$
3. Escolher o nível de significância
   - $\alpha = 5\% (0,05)$
4. Calcular a estatística do teste
   - $Z_c = \displaystyle\frac{\bar{x} - \mu_0}{\sigma / \sqrt{n}} = \frac{9 -
     9,4}{0,79 / \sqrt{32}} = -2,86$
   - Como $\alpha = 5\%$ e o teste é bilateral, os limites da RC são $z_{0,025}
     = -1,96$ e $z_{0,975} = 1,96$. Comparando com a estatística do teste,
     temos: $−2,86 \lt −1,96$, então, rejeitamos $H_0$, ou seja, temos
     evidências suficientes para rejeitar $H_0$.
5. Calcular o $p\text{-}valor$
   - Da tabela da normal, temos que $P(Z \le -2,86) = 0,0021$
   - $P(Z \le Z_c) = P(Z \le -2,86) = 0,0021$
   - Como o teste é bilateral, multiplicamos por 2: $p\text{-}valor = 2 \cdot
     0,0021 = 0,0042$
6. Comparar o $p\text{-}valor$ com o $\alpha$
   - Como $0,0042 \lt 0,05$, então, rejeitamos $H_0$, ou seja, temos evidências
     suficientes para rejeitar $H_0$.
7. Interpretar o resultado
   - Como rejeitamos $H_0$, podemos concluir que a revista está certa ao
     suspeitar que o consumo de combustível dos carros da fábrica não é de 9,4
     km/L.

## Teste sobre uma população com média e variância desconhecidas

Sejam $X_1,...,X_n$ uma amostra aleatória de tamanho $n$ da distribuição de $X
\sim \mathcal{N}(\mu, \sigma^2)$ com $\mu$ e $\sigma^2$ desconhecidas.

**Teste t:**

$T_c = \displaystyle\frac{\bar{x} - \mu_0}{S / \sqrt{n}}$

**Exemplo 3:**

Um fabricante afirma que seus cigarros contêm não mais que 30 mg de nicotina.
Uma amostra de 31 cigarros fornecem média de 31,5 mg e desvio padrão de 3 mg. Ao
nível de significância de 5%, os dados refutam ou não a afirmação do fabricante?

1. Definir as hipóteses nula ($H_0$) e alternativa ($H_1$)
   - $H_0$: $\mu \le 30$
   - $H_1$: $\mu \gt 30$
2. Coletar dados
   - $\bar{x} = 31,5$, $\mu_0 = 30$, $S = 3$ e $n = 31$
3. Escolher o nível de significância
   - $\alpha = 5\% (0,05)$
4. Calcular a estatística do teste
   - $T_c = \displaystyle\frac{\bar{x} - \mu_0}{S / \sqrt{n}} = \frac{31,5 -
     30}{3 / \sqrt{31}} = 2,78$
   - Como $\alpha = 5\%$ os limites da RC são $t_{(31 - 1; 1 - 0,05)} = t_{(30;
     0,95)} = 1,69$. Comparando com a estatística do teste temos: $2,78 \gt
     1,69$, então, rejeitamos $H_0$, ou seja, temos evidências suficientes para
     rejeitar $H_0$.
5. Calcular o $p\text{-}valor$
   - $P(T \ge T_c) = P(T \ge 2,78) = 0,0046481$
6. Comparar o $p\text{-}valor$ com o $\alpha$
   - Como $0,0046481 \lt 0,05$, então, rejeitamos $H_0$, ou seja, temos
     evidências suficientes para rejeitar $H_0$.
7. Interpretar o resultado
   - Como rejeitamos $H_0$, podemos concluir que o nível de nicotina dos
     cigarros do fabricante é maior que 30 mg.

**Exemplo 4:**

Uma empresa paga atualmente aos seus operários um salário médio de R\$ 15,00 a
hora. A empresa está planejando construir uma nova fábrica e está considerando
diversos locais. A disponibilidade de mão de obra a uma taxa menor que R\$ 15,00
a hora é um grande fator na decisão do local. Uma amostra de 41 trabalhadores
forneceu um salário horário médio atual de R\$ 14,00 e um desvio padrão de R\$
2,40. Com um nível de confiança de 1%, os dados da amostra indicam que o local
tem uma taxa de salário médio significativamente abaixo da taxa de R\$ 15,00 por
hora?

1. Definir as hipóteses nula ($H_0$) e alternativa ($H_1$)
   - $H_0$: $\mu \ge 15$
   - $H_1$: $\mu \lt 15$
2. Coletar dados
   - $\bar{x} = 14$, $\mu_0 = 15$, $S = 2,40$ e $n = 41$
3. Escolher o nível de significância
   - $\alpha = 1\% (0,01)$
4. Calcular a estatística do teste
   - $T_c = \displaystyle\frac{\bar{x} - \mu_0}{S/\sqrt{n}} = \frac{14 -
     15}{2,40 / \sqrt{41}} = -2,66$
   - Como $\alpha = 1\%$, os limites da RC são $t_{(41 - 1; 1 - 0,01)} = t_{(40;
     0,99)} = -2,42$. Comparando com a estatística do teste, temos: $-2,66 \lt
     -2,42$, então, rejeitamos $H_0$, ou seja, temos evidências suficientes para
     rejeitar $H_0$.
5. Calcular o $p\text{-}valor$
   - $P(T \ge T_c) = P(T \ge -2,66) = 0,005594038$
6. Comparar o $p\text{-}valor$ com o $\alpha$
   - Como $0,005594038 \lt 0,01$, então, rejeitamos $H_0$, ou seja, temos
     evidências suficientes para rejeitar $H_0$.
1. Interpretar o resultado
   - Como rejeitamos $H_0$, podemos concluir que o local tem uma taxa de salário
     médio abaixo da taxa de R\$ 15,00 por hora.

## Teste sobre a proporção populacional

Sejam $X_1,...,X_n$ uma amostra aleatória de tamanho $n$ de distribuição $X
\sim Bernoulli(p)$.

**Teste Z:**

$Z_c = \displaystyle\frac{\bar{x} - p_0}{\sqrt{\frac{p_0(1 - p_0)}{n}}}$

**Exemplo 5:**

Dentre 1.655 pacientes tratados com um medicamento A, 2,1% tiveram reações
adversas. A empresa que fabrica o medicamento afirma que apenas 1,2% dos
usuários tem algum tipo de reação adversa. Teste, ao nível de significância de
1%, a afirmativa da empresa pode ser considerada verdadeira.

1. Definir as hipóteses nula ($H_0$) e alternativa ($H_1$)
   - $H_0$: $p \le 0,012$
   - $H_1$: $p \gt 0,012$
2. Coletar dados
   - $\bar{x} = 0,021$, $p_0 = 0,012$, e $n = 1655$
3. Escolher o nível de significância
   - $\alpha = 1\% (0,01)$
4. Calcular a estatística do teste
   - $Z_c = \displaystyle\frac{\bar{x} - p_0}{\sqrt{\frac{p_0(1 - p_0)}{n}}} =
     \frac{0,021 - 0,012}{\sqrt{\frac{0,012(1 - 0,012)}{1655}}} \approx 3,36$
   - Como $\alpha = 1\%$, os limites da RC são $z_{(1 - 0,01)} = t_{(0,99)} =
     2,33$. Comparando com a estatística do teste, temos: $3,36 \gt 2,33$,
     então, rejeitamos $H_0$, ou seja, temos evidências suficientes para
     rejeitar $H_0$.
5. Calcular o $p\text{-}valor$
   - Da tabela normal, temos que $P(Z \le 3,36) \approx 0,99961$
   - $P(Z \ge Z_c) = P(Z \ge 3,36) = 1 - P(Z \le 3,36) = 1 - 0,99961 \approx
     0,00039$
6. Comparar o $p\text{-}valor$ com o $\alpha$
   - Como $0,00039 \lt 0,01$, então, rejeitamos $H_0$, ou seja, temos evidências
     suficientes para rejeitar $H_0$.
7. Interpretar o resultado
   - Como rejeitamos $H_0$, podemos concluir que mais do que 1,2% dos pacientes
     tratados com o medicamento A possuem reações adversas.

**Exemplo 6:**

Até o ano passado, apenas 40% dos estudantes de uma certa cantina universitária
aprovaram a qualidade das refeições servidas no seu refeitório. Após uma série
de medidas corretivas, 40 estudantes foram escolhidos ao acaso, entrevistados, e
o número daqueles que aprovaram a qualidade das refeições foram usados para
verificar se as medidas corretivas surtiram efeito. O número dos que ficaram
satisfeitos foi 22. Realize o teste de hipóteses apropriado usando o nível de
significância de 5%. Podemos afirmar que as medidas corretivas surtiram efeito?
E se adotarmos um nível de significância de 1%?

1. Definir as hipóteses nula ($H_0$) e alternativa ($H_1$)
   - $H_0$: $p \le 0,4$
   - $H_1$: $p \gt 0,4$
2. Coletar dados
   - $\bar{x} = 0,55$, $p_0 = 0,4$, e $n = 40$
3. Escolher o nível de significância
   - $\alpha = 5\% (0,05)$
4. Calcular a estatística do teste
   - $Z_c = \displaystyle\frac{\bar{x} - p_0}{\sqrt{\frac{p_0(1 - p_0)}{n}}} =
     \frac{0,55 - 0,4}{\sqrt{\frac{0,4(1 - 0,4)}{40}}} \approx 1,93$
   - Como $\alpha = 5\%$, os limites da RC são $z_{(1 - 0,05)} = t_{(0,95)} =
     1,64$. Comparando com a estatística do teste, temos: $1,93 \gt 1,64$,
     então, rejeitamos $H_0$, ou seja, temos evidências suficientes para
     rejeitar $H_0$.
5. Calcular o $p\text{-}valor$
   - $P(Z \ge Z_c) = P(Z \ge 1,93) \approx 0,02680342$
6. Comparar o $p\text{-}valor$ com o $\alpha$
   - Como $0,02680342 \lt 0,05$, então, rejeitamos $H_0$, ou seja, temos
     evidências suficientes para rejeitar $H_0$.
7. Analisar com outro nível de significância
   - $\alpha = 1\% (0,01)$
8. Calcular a estatística do teste
   - $Z_c = \displaystyle\frac{\bar{x} - p_0}{\sqrt{\frac{p_0(1 - p_0)}{n}}} =
     \frac{0,55 - 0,4}{\sqrt{\frac{0,4(1 - 0,4)}{40}}} \approx 1,93$
   - Como $\alpha = 1\%$, o limite da RC é $z_{(1 - 0,01)} = t_{(0,99)} =
     2,33$. Comparando com a estatística do teste, temos: $1,93 \lt 233$, então,
     não rejeitamos $H_0$, ou seja, não temos evidências suficientes para
     rejeitar $H_0$.
9. Calcular o $p\text{-}valor$
   - $P(Z \ge Z_c) = P(Z \ge 1,93) \approx 0,02680342$
10. Comparar o $p\text{-}valor$ com o $\alpha$
   - Como $0,02680342 \gt 0,01$, então, não rejeitamos $H_0$, ou seja, não temos
     evidências suficientes para rejeitar $H_0$.
11. Interpretar o resultado
   - Como vimos, utilizando um nível de significância a 5% rejeitamos $H_0$, mas
     ao nível de significância de 1% não rejeitamos $H_0$ então a escolha
     depende do nível de rigorosidade do cliente: se ele escolher com 95% de
     confiança, podemos afirmar que as medidas surtiram efeito, mas a 99%
     afirmamos que não surtiram efeito.

## Teste sobre a variância de uma população com média conhecida

Sejam $X_1,...,X_n$ uma amostra aleatória de tamanho $n$ de distribuição $X
\sim \mathcal{N}(\mu, \sigma^2)$ com $\mu$ conhecida.

**Teste:**

$C_c = \displaystyle\sum_{i=1}^{n}\frac{(x_i - \mu)^2}{\sigma_0^2}$

**Exemplo 7:**

Sabe-se que o tempo de vida de certa lâmpada tem distribuição aproximadamente
normal, com média conhecida de 300 horas. Uma amostra de 26 lâmpadas forneceu
$\displaystyle\sum_{i=1}^{26}(x_i - \mu)^2 = 129.000$. Testar ao nível de 5% se
a variância é menor que $3.600\ h^2$.

1. Definir as hipóteses nula ($H_0$) e alternativa ($H_1$)
   - $H_0$: $\sigma^2 \ge 3.600$
   - $H_1$: $\sigma^2 \lt 3.600$
2. Coletar dados
   - $\displaystyle\sum_{i=1}^{26}(x_i - \mu)^2 = 129.000$ e  $\sigma_0^2 =
     3.600$
3. Escolher o nível de significância
   - $\alpha = 5\% (0,05)$
4. Calcular a estatística do teste
   - $C_c = \displaystyle\sum_{i=1}^{n}\frac{(x_i - \mu)^2}{\sigma_0^2} =
     \frac{129.000}{3.600} = 35,833$
   - Como $\alpha = 5\%$, o limite da RC é $\chi^2_{(n=26;\alpha=0,05)} =
     \chi^2_{(26;0,05)} = 15,379$. Comparando com a estatística do teste,
     temos: $35,833 \gt 15,379$, então, não rejeitamos $H_0$, ou seja,
     não temos evidências suficientes para rejeitar $H_0$.
5. Calcular o $p\text{-}valor$
   - $P(C \le C_c) = P(C \le 35,833) = 0,9052165$
6. Comparar o $p\text{-}valor$ com o $\alpha$
   - Como $0,9052165 \gt 0,05$, então, não rejeitamos $H_0$, ou seja, não temos
     evidências suficientes para rejeitar $H_0$.
7. Interpretar o resultado
   - Como não rejeitamos $H_0$, não há evidências suficientes de que a
     variância do tempo de vida das lâmpadas seja menor que $3.600\ h^2$.

**Exemplo 8:**

Uma indústria fabrica peças cujo diâmetro tem distribuição normal com média $\mu
= 50\ mm$ (estabelecida pelo projeto) e variância desconhecida. O controle de
qualidade deseja verificar se a variância atual é diferente de $4\ mm^2$. Para
isso, coletou-se uma amostra de $n = 20$ peças e obtém
$\displaystyle\sum_{i=1}^{20}(x_i - \mu)^2 = 95,6$. Teste ao nível de $\alpha =
5\%$ se a variância populacional é diferente de 4.

1. Definir as hipóteses nula ($H_0$) e alternativa ($H_1$)
   - $H_0$: $\sigma^2 = 4$
   - $H_1$: $\sigma^2 \neq 4$
   - Observe que o teste será bilateral
2. Coletar dados
   - $\displaystyle\sum_{i=1}^{20}(x_i - \mu)^2 = 95,6$ e  $\sigma_0^2 = 4$
3. Escolher o nível de significância
   - $\alpha = 5\% (0,05)$
4. Calcular a estatística do teste
   - $C_c = \displaystyle\sum_{i=1}^{20}\frac{(x_i - \mu)^2}{\sigma_0^2} =
     \frac{95,6}{4} = 23,9$
   - Como $\alpha = 5\%$, os limites da RC são $\chi^2_{(n=20;\alpha/2=0,025)} =
     \chi^2_{(20;0,025)} = 9,591$ e $\chi^2_{(n=20;\alpha/2=0,975)} =
     \chi^2_{(20;0,975)} = 34,17$. Comparando com a estatística do teste, temos:
     $9,591 \lt 23,9 \lt 34,17$, então, não rejeitamos $H_0$, ou seja, não temos
     evidências suficientes para rejeitar $H_0$.
5. Calcular o $p\text{-}valor$
   - $P(C \le C_c) = P(C \le 23,9) = 0,7532123$
   - $P(C \ge C_c) = P(C \ge 23,9) = 0,2467877$
   - $p\text{-}valor = 2 \cdot min\{0,7532123, 0,2467877\} = 2 \cdot 0,2467877 =
     0,4935$
6. Comparar o $p\text{-}valor$ com o $\alpha$
   - Como $0,4935 \gt 0,05$, então, não rejeitamos $H_0$, ou seja, não temos
     evidências suficientes para rejeitar $H_0$.
7. Interpretar o resultado
   - Como não rejeitamos $H_0$, não há evidências suficientes de que a
     variância do diâmetro das peças seja diferente de $4\ mm^2$.

## Teste sobre a variância de uma população com média desconhecida

Sejam $X_1,...,X_n$ uma amostra aleatória de tamanho $n$ de distribuição $X
\sim \mathcal{N}(\mu, \sigma^2)$ com $\mu$ desconhecida, estimada por
$\bar{x}$.

**Teste:**

$C_c = \displaystyle\sum_{i=1}^{n}\frac{(x_i - \bar{x})^2}{\sigma_0^2} =
\frac{(n - 1) s^2}{\sigma_0^2} \sim \chi^2_{n - 1}$

**Exemplo 9:**

Uma máquina deve produzir peças com diâmetro seguindo uma distribuição normal
com variância $\sigma^2 = 4\ mm^2$. O controle de qualidade suspeita que a
variância mudou. Para verificar essa suspeita, uma amostra aleatória de $n = 15$
peças foi coletada, e
$\displaystyle\sum_{i=1}^{15}(x_i - \bar{x})^2 = 4,05077$.
Teste, ao nível de $\alpha = 5\%$, se a variância populacional é diferente de
$4\ mm^2$.

1. Definir as hipóteses nula ($H_0$) e alternativa ($H_1$)
   - $H_0$: $\sigma^2 = 4$
   - $H_1$: $\sigma^2 \neq 4$
   - Observe que o teste será bilateral
2. Coletar dados
   - $\displaystyle\sum_{i=1}^{15}(x_i - \bar{x})^2 = 4,05077$ e
     $\sigma_0^2 = 4$
3. Escolher o nível de significância
   - $\alpha = 5\% (0,05)$
4. Calcular a estatística do teste
   - $C_c = \displaystyle\sum_{i=1}^{15}\frac{(x_i - \bar{x})^2}{\sigma_0^2} =
     \frac{4,05077}{4} = 1,01269$
   - Como $\alpha = 5\%$, os limites da RC são $\chi^2_{(n-1=14;\alpha/2=0,025)} =
     \chi^2_{(14;0,025)} = 5,629$ e $\chi^2_{(n-1=14;\alpha/2=0,975)} =
     \chi^2_{(14;0,975)} = 26,119$. Comparando com a estatística do teste, temos:
     $1,01269 \lt 5,629$ então, rejeitamos $H_0$, ou seja, temos
     evidências suficientes para rejeitar $H_0$.
5. Calcular o $p\text{-}valor$
   - $P(C \le C_c) = P(C \le 1,01269) = 0,00000108$
   - $P(C \ge C_c) = P(C \ge 1,01269) = 0,9999$
   - $p\text{-}valor = 2 \cdot min\{0,00000108, 0,9999\} = 2 \cdot 0,00000108 =
     0,00000216$
6. Comparar o $p\text{-}valor$ com o $\alpha$
   - Como $0,00000216 \le 0,05$, então, rejeitamos $H_0$, ou seja, temos
     evidências suficientes para rejeitar $H_0$.
7. Interpretar o resultado
   - Como rejeitamos $H_0$, podemos concluir que a variância do diâmetro das
     peças é diferente de $4\ mm^2$.
