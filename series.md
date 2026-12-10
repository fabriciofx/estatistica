# Séries

## Sequências

### Definição

- Uma sequência é uma lista ordenada e infinita de números
  $(a_1, a_2, a_3, \ldots)$, denotada por $(a_n)$
- $a_n$ é o **termo geral** da sequência
- A sequência **converge** para $L$ se os termos se aproximam de $L$ quando
  $n$ cresce:

$$
\lim_{n \to \infty} a_n = L
$$

- Se o limite não existe (ou é infinito), a sequência **diverge**

### Exemplos

**Exemplo 1:** $a_n = \dfrac{1}{n}$: $\left(1, \dfrac{1}{2}, \dfrac{1}{3},
\ldots\right)$ converge para $0$.

**Exemplo 2:** $a_n = \dfrac{2n + 1}{n}$: converge para $2$, pois
$\dfrac{2n + 1}{n} = 2 + \dfrac{1}{n} \to 2$.

**Exemplo 3:** $a_n = (-1)^n$: $(-1, 1, -1, 1, \ldots)$ diverge, pois oscila e
não se aproxima de nenhum valor.

## Séries

### Definição

- Uma **série** é a soma dos infinitos termos de uma sequência:

$$
\sum_{n = 1}^{\infty} a_n = a_1 + a_2 + a_3 + \ldots
$$

- Como não é possível somar infinitos termos diretamente, define-se a
  **soma parcial** $S_n$, que é a soma dos $n$ primeiros termos:

$$
S_n = \sum_{k = 1}^{n} a_k = a_1 + a_2 + \ldots + a_n
$$

- A série é o limite da sequência de somas parciais $(S_n)$

### Convergência e divergência

- A série **converge** se a sequência de somas parciais tem limite finito $S$,
  chamado de **soma da série**:

$$
\sum_{n = 1}^{\infty} a_n = \lim_{n \to \infty} S_n = S
$$

- Caso contrário (limite infinito ou inexistente), a série **diverge**
- **Atenção:** não confundir a sequência $(a_n)$ com a série $\sum a_n$. A
  sequência $a_n = \frac{1}{n}$ converge para $0$, mas a série
  $\sum \frac{1}{n}$ diverge

### Propriedades

Se $\sum a_n = A$ e $\sum b_n = B$ convergem e $c$ é uma constante:

$$
\sum_{n = 1}^{\infty} c \cdot a_n = c \cdot A
$$

$$
\sum_{n = 1}^{\infty} (a_n \pm b_n) = A \pm B
$$

- Retirar ou acrescentar uma quantidade **finita** de termos não altera a
  convergência (mas altera o valor da soma)
- Se $\sum a_n$ converge e $\sum b_n$ diverge, então $\sum (a_n + b_n)$ diverge

## Teste da Divergência

### Definição

- Também chamado de **teste do $n$-ésimo termo**
- Se a série converge, os termos precisam tender a zero. Logo:

$$
\lim_{n \to \infty} a_n \neq 0 \quad \text{(ou não existe)} \quad
\Rightarrow \quad \sum a_n \text{ diverge}
$$

- **Atenção:** a recíproca é **falsa**. Se $\lim a_n = 0$, o teste é
  **inconclusivo** (ex.: série harmônica)
- É sempre o **primeiro** teste a ser aplicado

### Exemplos

**Exemplo 1:** $\displaystyle\sum_{n = 1}^{\infty} \frac{n}{n + 1}$

$$
\lim_{n \to \infty} \frac{n}{n + 1} = 1 \neq 0 \Rightarrow \text{diverge}
$$

**Exemplo 2:** $\displaystyle\sum_{n = 1}^{\infty} (-1)^n$

O limite de $(-1)^n$ não existe, logo a série diverge. As somas parciais
oscilam entre $-1$ e $0$.

**Exemplo 3:** $\displaystyle\sum_{n = 1}^{\infty} \cos\left(\frac{1}{n}
\right)$

$$
\lim_{n \to \infty} \cos\left(\frac{1}{n}\right) = \cos(0) = 1 \neq 0
\Rightarrow \text{diverge}
$$

## Série Geométrica

### Definição

- Cada termo é obtido multiplicando o anterior por uma constante $r$, chamada
  de **razão**
- $a$ é o primeiro termo

$$
\sum_{n = 0}^{\infty} a r^n = a + ar + ar^2 + ar^3 + \ldots
$$

### Fórmulas

- Soma parcial ($r \neq 1$):

$$
S_n = a \cdot \frac{1 - r^n}{1 - r}
$$

- Convergência:

$$
\sum_{n = 0}^{\infty} a r^n =
\begin{cases}
\dfrac{a}{1 - r} & \text{se } |r| < 1 \text{ (converge)} \\
\text{diverge} & \text{se } |r| \ge 1
\end{cases}
$$

- **Dica:** a soma é sempre $\dfrac{\text{primeiro termo}}{1 - r}$,
  independente de o índice começar em $0$ ou $1$

### Exemplos

**Exemplo 1:** $\displaystyle\sum_{n = 0}^{\infty} \left(\frac{1}{2}
\right)^n = 1 + \frac{1}{2} + \frac{1}{4} + \ldots$

$a = 1$, $r = \frac{1}{2}$, $|r| < 1$:

$$
S = \frac{1}{1 - \frac{1}{2}} = 2
$$

**Exemplo 2:** $\displaystyle\sum_{n = 1}^{\infty} \frac{5}{3^n} =
\frac{5}{3} + \frac{5}{9} + \frac{5}{27} + \ldots$

Primeiro termo $\frac{5}{3}$, $r = \frac{1}{3}$:

$$
S = \frac{\frac{5}{3}}{1 - \frac{1}{3}} = \frac{\frac{5}{3}}{\frac{2}{3}} =
\frac{5}{2}
$$

**Exemplo 3:** Mostre que $0,999\ldots = 1$.

$$
0,999\ldots = \frac{9}{10} + \frac{9}{100} + \frac{9}{1000} + \ldots =
\frac{\frac{9}{10}}{1 - \frac{1}{10}} = \frac{\frac{9}{10}}{\frac{9}{10}} = 1
$$

**Exemplo 4:** $\displaystyle\sum_{n = 0}^{\infty} 2^n = 1 + 2 + 4 + \ldots$

$r = 2$, $|r| \ge 1 \Rightarrow$ diverge.

## Série de Encaixe (Telescópica)

### Definição

- É uma série cujo termo geral pode ser escrito como uma **diferença** de
  termos consecutivos de uma mesma sequência:

$$
a_n = b_n - b_{n + 1}
$$

- Na soma parcial, os termos intermediários se **cancelam** (como um telescópio
  que se fecha), sobrando apenas o primeiro e o último:

$$
S_n = (b_1 - b_2) + (b_2 - b_3) + \ldots + (b_n - b_{n + 1}) = b_1 - b_{n + 1}
$$

### Fórmula

$$
\sum_{n = 1}^{\infty} (b_n - b_{n + 1}) = b_1 - \lim_{n \to \infty} b_{n + 1}
$$

- Converge se, e somente se, $\lim b_n$ existe e é finito
- Geralmente é necessário usar **frações parciais** para escrever $a_n$ como
  uma diferença

### Exemplos

**Exemplo 1:** $\displaystyle\sum_{n = 1}^{\infty} \frac{1}{n(n + 1)}$

Por frações parciais: $\dfrac{1}{n(n + 1)} = \dfrac{1}{n} -
\dfrac{1}{n + 1}$

$$
S_n = \left(1 - \frac{1}{2}\right) + \left(\frac{1}{2} - \frac{1}{3}\right) +
\ldots + \left(\frac{1}{n} - \frac{1}{n + 1}\right) = 1 - \frac{1}{n + 1}
$$

$$
S = \lim_{n \to \infty} \left(1 - \frac{1}{n + 1}\right) = 1
$$

**Exemplo 2:** $\displaystyle\sum_{n = 1}^{\infty} \frac{1}{(2n - 1)(2n + 1)}$

Por frações parciais: $\dfrac{1}{(2n - 1)(2n + 1)} = \dfrac{1}{2}\left(
\dfrac{1}{2n - 1} - \dfrac{1}{2n + 1}\right)$

$$
S_n = \frac{1}{2}\left(1 - \frac{1}{2n + 1}\right) \Rightarrow S = \frac{1}{2}
$$

**Exemplo 3:** $\displaystyle\sum_{n = 1}^{\infty} \frac{1}{n(n + 2)}$

Por frações parciais: $\dfrac{1}{n(n + 2)} = \dfrac{1}{2}\left(\dfrac{1}{n} -
\dfrac{1}{n + 2}\right)$

Aqui o cancelamento pula um termo, sobrando os **dois** primeiros positivos e
os dois últimos negativos:

$$
S_n = \frac{1}{2}\left(1 + \frac{1}{2} - \frac{1}{n + 1} - \frac{1}{n + 2}
\right) \Rightarrow S = \frac{1}{2} \cdot \frac{3}{2} = \frac{3}{4}
$$

**Exemplo 4:** $\displaystyle\sum_{n = 1}^{\infty} \ln\left(\frac{n}{n + 1}
\right)$

$\ln\left(\dfrac{n}{n + 1}\right) = \ln n - \ln(n + 1)$

$$
S_n = \ln 1 - \ln(n + 1) = -\ln(n + 1) \to -\infty \Rightarrow \text{diverge}
$$

## Série Harmônica e Série-$p$

### Definição

- **Série harmônica:**

$$
\sum_{n = 1}^{\infty} \frac{1}{n} = 1 + \frac{1}{2} + \frac{1}{3} + \ldots
$$

- Ela **diverge**, mesmo com $\frac{1}{n} \to 0$. Agrupando os termos:

$$
1 + \frac{1}{2} + \underbrace{\left(\frac{1}{3} + \frac{1}{4}\right)}_{>
\frac{1}{2}} + \underbrace{\left(\frac{1}{5} + \ldots + \frac{1}{8}\right)}_{>
\frac{1}{2}} + \ldots = \infty
$$

- **Série-$p$:** generaliza a série harmônica ($p = 1$)

### Fórmula

$$
\sum_{n = 1}^{\infty} \frac{1}{n^p}
\begin{cases}
\text{converge} & \text{se } p > 1 \\
\text{diverge} & \text{se } p \le 1
\end{cases}
$$

- É muito usada como **referência** nos testes de comparação

### Exemplos

**Exemplo 1:** $\displaystyle\sum_{n = 1}^{\infty} \frac{1}{n^2}$: $p = 2 > 1
\Rightarrow$ converge (sua soma é $\frac{\pi^2}{6}$, o problema da Basileia).

**Exemplo 2:** $\displaystyle\sum_{n = 1}^{\infty} \frac{1}{\sqrt{n}}$:
$p = \frac{1}{2} \le 1 \Rightarrow$ diverge.

**Exemplo 3:** $\displaystyle\sum_{n = 1}^{\infty} \frac{1}{n^{1,001}}$:
$p = 1,001 > 1 \Rightarrow$ converge (ainda que muito lentamente).

## Teste da Integral

### Definição

- Seja $f$ uma função **contínua, positiva e decrescente** em $[1, \infty)$,
  com $a_n = f(n)$. Então a série e a integral imprópria têm o **mesmo
  comportamento**:

$$
\sum_{n = 1}^{\infty} a_n \text{ converge} \iff \int_{1}^{\infty} f(x) \, dx
\text{ converge}
$$

- **Atenção:** o valor da integral **não** é a soma da série

### Exemplos

**Exemplo 1:** $\displaystyle\sum_{n = 2}^{\infty} \frac{1}{n \ln n}$

$$
\int_{2}^{\infty} \frac{1}{x \ln x} \, dx = \lim_{b \to \infty} \Big[
\ln(\ln x) \Big]_{2}^{b} = \infty \Rightarrow \text{diverge}
$$

**Exemplo 2:** $\displaystyle\sum_{n = 1}^{\infty} \frac{1}{n^2 + 1}$

$$
\int_{1}^{\infty} \frac{1}{x^2 + 1} \, dx = \lim_{b \to \infty} \Big[
\arctan x \Big]_{1}^{b} = \frac{\pi}{2} - \frac{\pi}{4} = \frac{\pi}{4}
\Rightarrow \text{converge}
$$

**Exemplo 3:** $\displaystyle\sum_{n = 1}^{\infty} n e^{-n^2}$

$$
\int_{1}^{\infty} x e^{-x^2} \, dx = \lim_{b \to \infty} \left[
-\frac{1}{2} e^{-x^2} \right]_{1}^{b} = \frac{1}{2e} \Rightarrow
\text{converge}
$$

## Teste da Comparação

### Definição

- Sejam $\sum a_n$ e $\sum b_n$ séries de termos **positivos**, com
  $a_n \le b_n$ para todo $n$ (a partir de algum ponto):
  - Se a **maior** $\sum b_n$ converge, então a menor $\sum a_n$ converge
  - Se a **menor** $\sum a_n$ diverge, então a maior $\sum b_n$ diverge
- As séries de referência mais usadas são a **geométrica** e a **série-$p$**

### Exemplos

**Exemplo 1:** $\displaystyle\sum_{n = 1}^{\infty} \frac{1}{n^2 + n}$

$$
\frac{1}{n^2 + n} \le \frac{1}{n^2} \text{ e } \sum \frac{1}{n^2} \text{
converge} \Rightarrow \text{converge}
$$

**Exemplo 2:** $\displaystyle\sum_{n = 1}^{\infty} \frac{1}{2^n + 1}$

$$
\frac{1}{2^n + 1} \le \frac{1}{2^n} \text{ e } \sum \frac{1}{2^n} \text{
converge (geométrica)} \Rightarrow \text{converge}
$$

**Exemplo 3:** $\displaystyle\sum_{n = 3}^{\infty} \frac{\ln n}{n}$

$$
\frac{\ln n}{n} \ge \frac{1}{n} \text{ para } n \ge 3 \text{ e } \sum
\frac{1}{n} \text{ diverge} \Rightarrow \text{diverge}
$$

## Teste da Comparação no Limite

### Definição

- Sejam $\sum a_n$ e $\sum b_n$ séries de termos **positivos** e:

$$
L = \lim_{n \to \infty} \frac{a_n}{b_n}
$$

- Se $0 < L < \infty$, as duas séries têm o **mesmo comportamento** (ambas
  convergem ou ambas divergem)
- É mais prático que a comparação direta: basta escolher $b_n$ como o termo
  **dominante** de $a_n$ (maior potência do numerador sobre a maior do
  denominador)

### Exemplos

**Exemplo 1:** $\displaystyle\sum_{n = 1}^{\infty} \frac{2n + 1}{n^3 + 4}$

Termo dominante: $\dfrac{2n}{n^3} = \dfrac{2}{n^2}$. Tomando
$b_n = \dfrac{1}{n^2}$:

$$
L = \lim_{n \to \infty} \frac{(2n + 1) n^2}{n^3 + 4} = 2 \Rightarrow
\text{converge (como } \textstyle\sum \frac{1}{n^2} \text{)}
$$

**Exemplo 2:** $\displaystyle\sum_{n = 1}^{\infty} \frac{1}{\sqrt{n^2 + 1}}$

Tomando $b_n = \dfrac{1}{n}$:

$$
L = \lim_{n \to \infty} \frac{n}{\sqrt{n^2 + 1}} = 1 \Rightarrow
\text{diverge (como } \textstyle\sum \frac{1}{n} \text{)}
$$

**Exemplo 3:** $\displaystyle\sum_{n = 1}^{\infty} \sin\left(\frac{1}{n}
\right)$

Tomando $b_n = \dfrac{1}{n}$ e usando $\lim_{x \to 0} \frac{\sin x}{x} = 1$:

$$
L = \lim_{n \to \infty} \frac{\sin\left(\frac{1}{n}\right)}{\frac{1}{n}} = 1
\Rightarrow \text{diverge}
$$

## Teste da Razão (d'Alembert)

### Definição

$$
L = \lim_{n \to \infty} \left| \frac{a_{n + 1}}{a_n} \right|
$$

- Se $L < 1$, a série **converge** (absolutamente)
- Se $L > 1$ (ou $L = \infty$), a série **diverge**
- Se $L = 1$, o teste é **inconclusivo**
- Indicado para termos com **fatoriais** ($n!$) e **exponenciais** ($c^n$)

### Exemplos

**Exemplo 1:** $\displaystyle\sum_{n = 1}^{\infty} \frac{n}{2^n}$

$$
L = \lim_{n \to \infty} \frac{n + 1}{2^{n + 1}} \cdot \frac{2^n}{n} =
\lim_{n \to \infty} \frac{n + 1}{2n} = \frac{1}{2} < 1 \Rightarrow
\text{converge}
$$

**Exemplo 2:** $\displaystyle\sum_{n = 0}^{\infty} \frac{1}{n!}$

$$
L = \lim_{n \to \infty} \frac{n!}{(n + 1)!} = \lim_{n \to \infty}
\frac{1}{n + 1} = 0 < 1 \Rightarrow \text{converge (sua soma é } e \text{)}
$$

**Exemplo 3:** $\displaystyle\sum_{n = 1}^{\infty} \frac{n!}{10^n}$

$$
L = \lim_{n \to \infty} \frac{(n + 1)!}{10^{n + 1}} \cdot \frac{10^n}{n!} =
\lim_{n \to \infty} \frac{n + 1}{10} = \infty \Rightarrow \text{diverge}
$$

**Exemplo 4:** $\displaystyle\sum_{n = 1}^{\infty} \frac{n^n}{n!}$

$$
L = \lim_{n \to \infty} \frac{(n + 1)^{n + 1}}{(n + 1)!} \cdot
\frac{n!}{n^n} = \lim_{n \to \infty} \left(1 + \frac{1}{n}\right)^n = e > 1
\Rightarrow \text{diverge}
$$

## Teste da Raiz (Cauchy)

### Definição

$$
L = \lim_{n \to \infty} \sqrt[n]{|a_n|}
$$

- Se $L < 1$, a série **converge** (absolutamente)
- Se $L > 1$ (ou $L = \infty$), a série **diverge**
- Se $L = 1$, o teste é **inconclusivo**
- Indicado quando o termo geral está **elevado a $n$**: $(\ldots)^n$

### Exemplos

**Exemplo 1:** $\displaystyle\sum_{n = 1}^{\infty} \left(\frac{2n + 3}{3n + 2}
\right)^n$

$$
L = \lim_{n \to \infty} \frac{2n + 3}{3n + 2} = \frac{2}{3} < 1 \Rightarrow
\text{converge}
$$

**Exemplo 2:** $\displaystyle\sum_{n = 2}^{\infty} \frac{1}{(\ln n)^n}$

$$
L = \lim_{n \to \infty} \frac{1}{\ln n} = 0 < 1 \Rightarrow \text{converge}
$$

**Exemplo 3:** $\displaystyle\sum_{n = 1}^{\infty} \left(1 + \frac{1}{n}
\right)^{n^2}$

$$
L = \lim_{n \to \infty} \left(1 + \frac{1}{n}\right)^n = e > 1 \Rightarrow
\text{diverge}
$$

## Séries Alternadas

### Definição

- Os termos alternam de sinal:

$$
\sum_{n = 1}^{\infty} (-1)^{n + 1} b_n = b_1 - b_2 + b_3 - b_4 + \ldots,
\quad b_n > 0
$$

### Teste de Leibniz

A série alternada **converge** se:

1. $b_{n + 1} \le b_n$ (os termos são **decrescentes** em módulo)
2. $\displaystyle\lim_{n \to \infty} b_n = 0$

### Estimativa do erro

- Ao aproximar a soma $S$ pela soma parcial $S_n$, o erro é menor que o
  primeiro termo desprezado:

$$
|S - S_n| \le b_{n + 1}
$$

### Exemplos

**Exemplo 1:** $\displaystyle\sum_{n = 1}^{\infty} \frac{(-1)^{n + 1}}{n} =
1 - \frac{1}{2} + \frac{1}{3} - \ldots$ (harmônica alternada)

$b_n = \frac{1}{n}$ é decrescente e tende a $0 \Rightarrow$ converge (sua soma
é $\ln 2$).

**Exemplo 2:** $\displaystyle\sum_{n = 1}^{\infty} \frac{(-1)^n n}{n + 1}$

$b_n = \frac{n}{n + 1} \to 1 \neq 0 \Rightarrow$ diverge (pelo teste da
divergência).

**Exemplo 3:** Aproxime $\displaystyle\sum_{n = 1}^{\infty}
\frac{(-1)^{n + 1}}{n^2}$ com 4 termos e estime o erro.

$$
S_4 = 1 - \frac{1}{4} + \frac{1}{9} - \frac{1}{16} \approx 0,7986
$$

$$
|S - S_4| \le b_5 = \frac{1}{25} = 0,04
$$

## Convergência Absoluta e Condicional

### Definição

- $\sum a_n$ converge **absolutamente** se $\sum |a_n|$ converge
- $\sum a_n$ converge **condicionalmente** se $\sum a_n$ converge, mas
  $\sum |a_n|$ diverge
- Teorema: convergência absoluta **implica** convergência

$$
\sum |a_n| \text{ converge} \Rightarrow \sum a_n \text{ converge}
$$

### Exemplos

**Exemplo 1:** $\displaystyle\sum_{n = 1}^{\infty} \frac{(-1)^n}{n^2}$

$\sum \left|\frac{(-1)^n}{n^2}\right| = \sum \frac{1}{n^2}$ converge
$\Rightarrow$ converge **absolutamente**.

**Exemplo 2:** $\displaystyle\sum_{n = 1}^{\infty} \frac{(-1)^{n + 1}}{n}$

Converge por Leibniz, mas $\sum \frac{1}{n}$ diverge $\Rightarrow$ converge
**condicionalmente**.

**Exemplo 3:** $\displaystyle\sum_{n = 1}^{\infty} \frac{\sin n}{n^2}$

Não é alternada, mas $\left|\frac{\sin n}{n^2}\right| \le \frac{1}{n^2}$, que
converge $\Rightarrow$ converge **absolutamente**.

## Séries de Potências

### Definição

- É uma série em que os termos dependem de uma variável $x$, centrada em $a$:

$$
\sum_{n = 0}^{\infty} c_n (x - a)^n = c_0 + c_1(x - a) + c_2(x - a)^2 +
\ldots
$$

- Funciona como um "polinômio de grau infinito"
- Para cada $x$, a série pode convergir ou divergir. Há três possibilidades:
  - Converge apenas em $x = a$ ($R = 0$)
  - Converge para todo $x$ ($R = \infty$)
  - Converge para $|x - a| < R$ e diverge para $|x - a| > R$
- $R$ é o **raio de convergência**
- O **intervalo de convergência** é $(a - R, a + R)$, mais as extremidades em
  que a série converge. As extremidades **sempre** devem ser testadas
  separadamente

### Fórmulas

- Raio de convergência (vindo do teste da razão):

$$
R = \lim_{n \to \infty} \left| \frac{c_n}{c_{n + 1}} \right|
$$

- Ou (vindo do teste da raiz):

$$
R = \frac{1}{\displaystyle\lim_{n \to \infty} \sqrt[n]{|c_n|}}
$$

- Dentro do raio de convergência, a série pode ser **derivada** e
  **integrada** termo a termo (o raio não se altera):

$$
\frac{d}{dx} \sum_{n = 0}^{\infty} c_n x^n = \sum_{n = 1}^{\infty} n c_n
x^{n - 1}
$$

$$
\int \sum_{n = 0}^{\infty} c_n x^n \, dx = C + \sum_{n = 0}^{\infty}
\frac{c_n x^{n + 1}}{n + 1}
$$

### Exemplos

**Exemplo 1:** $\displaystyle\sum_{n = 0}^{\infty} x^n$

É uma série geométrica de razão $x$. Converge para $|x| < 1$:

$$
\sum_{n = 0}^{\infty} x^n = \frac{1}{1 - x}, \quad R = 1, \quad I = (-1, 1)
$$

**Exemplo 2:** $\displaystyle\sum_{n = 1}^{\infty} \frac{x^n}{n}$

$$
R = \lim_{n \to \infty} \frac{n + 1}{n} = 1
$$

- Em $x = 1$: $\sum \frac{1}{n}$ (harmônica) diverge
- Em $x = -1$: $\sum \frac{(-1)^n}{n}$ converge (Leibniz)

$$
I = [-1, 1)
$$

**Exemplo 3:** $\displaystyle\sum_{n = 0}^{\infty} \frac{x^n}{n!}$

$$
R = \lim_{n \to \infty} \frac{(n + 1)!}{n!} = \lim_{n \to \infty} (n + 1) =
\infty \Rightarrow I = (-\infty, \infty)
$$

**Exemplo 4:** $\displaystyle\sum_{n = 0}^{\infty} n! \, x^n$

$$
R = \lim_{n \to \infty} \frac{n!}{(n + 1)!} = 0 \Rightarrow \text{converge
apenas em } x = 0
$$

**Exemplo 5:** $\displaystyle\sum_{n = 1}^{\infty} \frac{(x - 2)^n}{n
\cdot 3^n}$

Centro $a = 2$:

$$
R = \lim_{n \to \infty} \frac{(n + 1) 3^{n + 1}}{n \cdot 3^n} = 3
$$

- Em $x = 5$: $\sum \frac{3^n}{n \cdot 3^n} = \sum \frac{1}{n}$ diverge
- Em $x = -1$: $\sum \frac{(-3)^n}{n \cdot 3^n} = \sum \frac{(-1)^n}{n}$
  converge

$$
I = [-1, 5)
$$

**Exemplo 6:** Obtenha uma série para $\ln(1 + x)$.

Substituindo $x$ por $-x$ na série geométrica:

$$
\frac{1}{1 + x} = \sum_{n = 0}^{\infty} (-1)^n x^n
$$

Integrando termo a termo (com $\ln(1 + 0) = 0$):

$$
\ln(1 + x) = \sum_{n = 0}^{\infty} \frac{(-1)^n x^{n + 1}}{n + 1} = x -
\frac{x^2}{2} + \frac{x^3}{3} - \ldots, \quad |x| < 1
$$

## Séries de Taylor e Maclaurin

### Definição

- É a representação de uma função $f$ (infinitamente derivável) como uma série
  de potências centrada em $a$
- Os coeficientes são obtidos a partir das derivadas de $f$ em $a$
- Quando $a = 0$, recebe o nome de **série de Maclaurin**
- O **polinômio de Taylor** de grau $n$ (série truncada) aproxima $f$ perto de
  $a$

### Fórmulas

- Série de Taylor:

$$
f(x) = \sum_{n = 0}^{\infty} \frac{f^{(n)}(a)}{n!} (x - a)^n = f(a) + f'(a)
(x - a) + \frac{f''(a)}{2!}(x - a)^2 + \ldots
$$

- Série de Maclaurin ($a = 0$):

$$
f(x) = \sum_{n = 0}^{\infty} \frac{f^{(n)}(0)}{n!} x^n
$$

### Séries de Maclaurin importantes

| Função              | Série                                                          | Convergência    |
| ------------------- | -------------------------------------------------------------- | --------------- |
| $\dfrac{1}{1 - x}$  | $\displaystyle\sum_{n = 0}^{\infty} x^n$                         | $(-1, 1)$       |
| $e^x$               | $\displaystyle\sum_{n = 0}^{\infty} \frac{x^n}{n!}$              | $\mathbb{R}$    |
| $\sin x$            | $\displaystyle\sum_{n = 0}^{\infty} \frac{(-1)^n x^{2n + 1}}{(2n + 1)!}$ | $\mathbb{R}$ |
| $\cos x$            | $\displaystyle\sum_{n = 0}^{\infty} \frac{(-1)^n x^{2n}}{(2n)!}$  | $\mathbb{R}$    |
| $\ln(1 + x)$        | $\displaystyle\sum_{n = 1}^{\infty} \frac{(-1)^{n + 1} x^n}{n}$   | $(-1, 1]$       |
| $\arctan x$         | $\displaystyle\sum_{n = 0}^{\infty} \frac{(-1)^n x^{2n + 1}}{2n + 1}$ | $[-1, 1]$   |
| $(1 + x)^k$         | $\displaystyle\sum_{n = 0}^{\infty} \binom{k}{n} x^n$             | $(-1, 1)$       |

### Exemplos

**Exemplo 1:** Obtenha a série de Maclaurin de $e^x$.

Todas as derivadas são $e^x$, logo $f^{(n)}(0) = 1$:

$$
e^x = \sum_{n = 0}^{\infty} \frac{x^n}{n!} = 1 + x + \frac{x^2}{2!} +
\frac{x^3}{3!} + \ldots
$$

**Exemplo 2:** Obtenha a série de Maclaurin de $\sin x$.

As derivadas em $0$ seguem o ciclo $0, 1, 0, -1, \ldots$, restando apenas as
potências ímpares:

$$
\sin x = x - \frac{x^3}{3!} + \frac{x^5}{5!} - \ldots = \sum_{n = 0}^{\infty}
\frac{(-1)^n x^{2n + 1}}{(2n + 1)!}
$$

**Exemplo 3:** Obtenha a série de Maclaurin de $e^{-x^2}$.

Substituindo $x$ por $-x^2$ na série de $e^x$:

$$
e^{-x^2} = \sum_{n = 0}^{\infty} \frac{(-x^2)^n}{n!} = \sum_{n = 0}^{\infty}
\frac{(-1)^n x^{2n}}{n!} = 1 - x^2 + \frac{x^4}{2!} - \ldots
$$

- Essa série é importante na Estatística: $e^{-x^2}$ é a base da distribuição
  normal e não tem primitiva elementar, então suas integrais são calculadas por
  séries

**Exemplo 4:** Obtenha a série de Taylor de $\ln x$ centrada em $a = 1$.

$f(1) = 0$, $f'(x) = \frac{1}{x}$, $f''(x) = -\frac{1}{x^2}$,
$f'''(x) = \frac{2}{x^3}$, ... logo $f^{(n)}(1) = (-1)^{n + 1}(n - 1)!$:

$$
\ln x = \sum_{n = 1}^{\infty} \frac{(-1)^{n + 1}}{n} (x - 1)^n = (x - 1) -
\frac{(x - 1)^2}{2} + \frac{(x - 1)^3}{3} - \ldots
$$

## Estratégia para Testar a Convergência

```
1. lim a_n ≠ 0?                     → DIVERGE (teste da divergência)
2. É geométrica (a·rⁿ)?             → converge se |r| < 1
3. É série-p (1/nᵖ)?                → converge se p > 1
4. É diferença de termos (encaixe)? → calcule S_n e o limite
5. Tem n! ou cⁿ?                    → teste da razão
6. Tudo elevado a n: (...)ⁿ?        → teste da raiz
7. É alternada (-1)ⁿ?               → teste de Leibniz
8. É fração de polinômios/raízes?   → comparação no limite com 1/nᵖ
9. f(n) fácil de integrar?          → teste da integral
```

| Teste               | Quando usar                        | Conclusão                               |
| ------------------- | ---------------------------------- | --------------------------------------- |
| Divergência         | Sempre, primeiro                   | Só prova divergência                    |
| Geométrica          | $a r^n$                            | Converge se $\lvert r \rvert < 1$       |
| Série-$p$           | $\frac{1}{n^p}$                    | Converge se $p > 1$                     |
| Encaixe             | $b_n - b_{n + 1}$                  | Calcula a soma exata                    |
| Integral            | $f$ positiva e decrescente         | Mesmo comportamento da integral         |
| Comparação          | Termos positivos, desigualdade     | Herda da série de referência            |
| Comparação no limite| Frações de polinômios              | Mesmo comportamento se $0 < L < \infty$ |
| Razão               | Fatoriais e exponenciais           | $L < 1$ converge, $L > 1$ diverge       |
| Raiz                | $(\ldots)^n$                       | $L < 1$ converge, $L > 1$ diverge       |
| Leibniz             | Alternadas                         | Converge se $b_n \downarrow 0$          |

## Exercícios

### Série geométrica

1. Calcule $\displaystyle\sum_{n = 1}^{\infty} \frac{4}{5^n}$.
2. Calcule $\displaystyle\sum_{n = 0}^{\infty} \left(-\frac{2}{3}\right)^n$.
3. Escreva a dízima periódica $0,272727\ldots$ como uma fração.
4. Verifique se $\displaystyle\sum_{n = 1}^{\infty} \frac{3^n}{2^{n + 1}}$
   converge.

### Série de encaixe

5. Calcule $\displaystyle\sum_{n = 1}^{\infty} \frac{2}{n(n + 2)}$.
6. Calcule $\displaystyle\sum_{n = 1}^{\infty} \frac{1}{n^2 + 3n + 2}$.
7. Calcule $\displaystyle\sum_{n = 2}^{\infty} \frac{1}{n^2 - 1}$.

### Testes de convergência

Verifique se as séries convergem ou divergem, indicando o teste usado:

8. $\displaystyle\sum_{n = 1}^{\infty} \frac{n^2}{2n^2 + 1}$
9. $\displaystyle\sum_{n = 1}^{\infty} \frac{1}{n \sqrt{n}}$
10. $\displaystyle\sum_{n = 1}^{\infty} \frac{1}{n^3 + 1}$
11. $\displaystyle\sum_{n = 1}^{\infty} \frac{n + 1}{n^2 + 5}$
12. $\displaystyle\sum_{n = 2}^{\infty} \frac{1}{n (\ln n)^2}$
13. $\displaystyle\sum_{n = 1}^{\infty} \frac{3^n}{n!}$
14. $\displaystyle\sum_{n = 1}^{\infty} \frac{n^2}{2^n}$
15. $\displaystyle\sum_{n = 1}^{\infty} \left(\frac{n}{2n + 1}\right)^n$

### Séries alternadas

Classifique como absolutamente convergente, condicionalmente convergente ou
divergente:

16. $\displaystyle\sum_{n = 1}^{\infty} \frac{(-1)^{n + 1}}{\ln(n + 1)}$
17. $\displaystyle\sum_{n = 1}^{\infty} \frac{(-1)^n}{n^3}$
18. $\displaystyle\sum_{n = 1}^{\infty} \frac{(-1)^n \cdot 2n}{n + 5}$

### Séries de potências

Determine o raio e o intervalo de convergência:

19. $\displaystyle\sum_{n = 1}^{\infty} \frac{x^n}{n \cdot 2^n}$
20. $\displaystyle\sum_{n = 1}^{\infty} n x^n$
21. $\displaystyle\sum_{n = 1}^{\infty} \frac{(x + 1)^n}{n^2}$
22. $\displaystyle\sum_{n = 0}^{\infty} \frac{(3x)^n}{n!}$

### Séries de Taylor e Maclaurin

23. Obtenha a série de Maclaurin de $\cos(2x)$.
24. Obtenha a série de Maclaurin de $x e^x$.
25. Usando os 4 primeiros termos da série de $e^{-x^2}$, aproxime
    $\displaystyle\int_{0}^{1} e^{-x^2} \, dx$ e estime o erro.
26. Derivando a série geométrica, mostre que
    $\displaystyle\sum_{n = 1}^{\infty} \frac{n}{2^n} = 2$.

## Gabarito

### Série geométrica

1. Primeiro termo $\frac{4}{5}$, $r = \frac{1}{5}$:
   $S = \dfrac{\frac{4}{5}}{\frac{4}{5}} = 1$
2. $a = 1$, $r = -\frac{2}{3}$: $S = \dfrac{1}{1 + \frac{2}{3}} =
   \dfrac{3}{5}$
3. $\dfrac{27}{100} + \dfrac{27}{10000} + \ldots =
   \dfrac{\frac{27}{100}}{\frac{99}{100}} = \dfrac{27}{99} = \dfrac{3}{11}$
4. $r = \frac{3}{2} > 1 \Rightarrow$ diverge

### Série de encaixe

5. $\dfrac{2}{n(n + 2)} = \dfrac{1}{n} - \dfrac{1}{n + 2}$:
   $S = 1 + \dfrac{1}{2} = \dfrac{3}{2}$
6. $\dfrac{1}{(n + 1)(n + 2)} = \dfrac{1}{n + 1} - \dfrac{1}{n + 2}$:
   $S = \dfrac{1}{2}$
7. $\dfrac{1}{n^2 - 1} = \dfrac{1}{2}\left(\dfrac{1}{n - 1} -
   \dfrac{1}{n + 1}\right)$: $S = \dfrac{1}{2}\left(1 + \dfrac{1}{2}\right) =
   \dfrac{3}{4}$

### Testes de convergência

8. Diverge (teste da divergência): $\lim a_n = \frac{1}{2} \neq 0$
9. Converge (série-$p$): $\frac{1}{n^{3/2}}$, $p = \frac{3}{2} > 1$
10. Converge (comparação): $\frac{1}{n^3 + 1} \le \frac{1}{n^3}$
11. Diverge (comparação no limite com $\frac{1}{n}$): $L = 1$
12. Converge (integral): $\displaystyle\int_{2}^{\infty}
    \frac{dx}{x (\ln x)^2} = \frac{1}{\ln 2}$
13. Converge (razão): $L = \lim \frac{3}{n + 1} = 0$ (sua soma é $e^3 - 1$)
14. Converge (razão): $L = \lim \frac{(n + 1)^2}{2n^2} = \frac{1}{2}$
15. Converge (raiz): $L = \lim \frac{n}{2n + 1} = \frac{1}{2}$

### Séries alternadas

16. Condicionalmente convergente: converge por Leibniz, mas
    $\frac{1}{\ln(n + 1)} \ge \frac{1}{n + 1}$ e $\sum \frac{1}{n + 1}$
    diverge
17. Absolutamente convergente: $\sum \frac{1}{n^3}$ converge ($p = 3$)
18. Divergente: $\frac{2n}{n + 5} \to 2 \neq 0$

### Séries de potências

19. $R = 2$. Em $x = 2$: harmônica, diverge. Em $x = -2$: harmônica
    alternada, converge. $I = [-2, 2)$
20. $R = 1$. Em $x = \pm 1$ os termos não tendem a $0$, diverge.
    $I = (-1, 1)$
21. $R = 1$, centro $-1$. Em $x = 0$: $\sum \frac{1}{n^2}$ converge. Em
    $x = -2$: $\sum \frac{(-1)^n}{n^2}$ converge. $I = [-2, 0]$
22. $R = \infty$, $I = (-\infty, \infty)$ (é a série de $e^{3x}$)

### Séries de Taylor e Maclaurin

23. Substituindo $x$ por $2x$ na série de $\cos x$:
    $\cos(2x) = \displaystyle\sum_{n = 0}^{\infty}
    \frac{(-1)^n 4^n x^{2n}}{(2n)!} = 1 - 2x^2 + \frac{2x^4}{3} - \ldots$
24. Multiplicando a série de $e^x$ por $x$:
    $x e^x = \displaystyle\sum_{n = 0}^{\infty} \frac{x^{n + 1}}{n!} = x + x^2
    + \frac{x^3}{2!} + \ldots$
25. Integrando termo a termo:
    $\displaystyle\int_{0}^{1} \left(1 - x^2 + \frac{x^4}{2} -
    \frac{x^6}{6}\right) dx = 1 - \frac{1}{3} + \frac{1}{10} - \frac{1}{42}
    \approx 0,7429$. Como é alternada, o erro é menor que o próximo termo:
    $\frac{1}{9 \cdot 4!} = \frac{1}{216} \approx 0,0046$
26. Derivando $\displaystyle\sum_{n = 0}^{\infty} x^n = \frac{1}{1 - x}$:
    $\displaystyle\sum_{n = 1}^{\infty} n x^{n - 1} = \frac{1}{(1 - x)^2}$.
    Multiplicando por $x$: $\displaystyle\sum_{n = 1}^{\infty} n x^n =
    \frac{x}{(1 - x)^2}$. Em $x = \frac{1}{2}$:
    $\dfrac{\frac{1}{2}}{\frac{1}{4}} = 2$
