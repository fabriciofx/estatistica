# Análise Combinatória

## Princípio Fundamental da Contagem

- Se um evento é composto por $k$ etapas sucessivas e independentes, e a etapa
  $i$ pode ocorrer de $n_i$ maneiras, então o total de maneiras de o evento
  ocorrer é:

$$
n_1 \cdot n_2 \cdot \ldots \cdot n_k
$$

- É a base de todas as fórmulas a seguir

**Exemplo:** Uma pessoa tem 3 camisas e 4 calças. De quantas maneiras pode se
vestir?

$$
3 \cdot 4 = 12 \text{ maneiras}
$$

## Fatorial

### Definição

- O fatorial de um número natural $n$, denotado por $n!$, é o produto de todos
  os números naturais de $1$ até $n$
- Por definição, $0! = 1$ e $1! = 1$

### Fórmulas

$$
n! = n \cdot (n - 1) \cdot (n - 2) \cdot \ldots \cdot 2 \cdot 1
$$

$$
n! = n \cdot (n - 1)!
$$

- A segunda fórmula é a mais útil para **simplificar** frações com fatoriais:
  expande-se o fatorial maior até chegar ao menor

### Exemplos

**Exemplo 1:** Calcule $5!$.

$$
5! = 5 \cdot 4 \cdot 3 \cdot 2 \cdot 1 = 120
$$

**Exemplo 2:** Simplifique $\dfrac{7!}{5!}$.

$$
\frac{7!}{5!} = \frac{7 \cdot 6 \cdot 5!}{5!} = 7 \cdot 6 = 42
$$

**Exemplo 3:** Simplifique $\dfrac{(n + 1)!}{n!}$.

$$
\frac{(n + 1)!}{n!} = \frac{(n + 1) \cdot n!}{n!} = n + 1
$$

**Exemplo 4:** Calcule $\dfrac{10!}{8! \cdot 2!}$.

$$
\frac{10!}{8! \cdot 2!} = \frac{10 \cdot 9 \cdot 8!}{8! \cdot 2} =
\frac{90}{2} = 45
$$

### Tabela de referência

| $n$  | $n!$      |
| ---- | --------- |
| $0$  | $1$       |
| $1$  | $1$       |
| $2$  | $2$       |
| $3$  | $6$       |
| $4$  | $24$      |
| $5$  | $120$     |
| $6$  | $720$     |
| $7$  | $5040$    |
| $8$  | $40320$   |
| $9$  | $362880$  |
| $10$ | $3628800$ |

## Permutação

### Definição

- É o número de maneiras de **ordenar** $n$ elementos, usando **todos** eles
- A **ordem importa**: trocar dois elementos de lugar gera uma nova permutação
- Pergunta-chave: "de quantas maneiras posso **organizar** todos os elementos?"

### Permutação simples

- Todos os $n$ elementos são distintos

$$
P_n = n!
$$

### Permutação com repetição

- Há elementos repetidos: um elemento aparece $a$ vezes, outro $b$ vezes, e
  assim por diante
- Divide-se pelo fatorial das repetições, pois trocar elementos iguais de lugar
  não gera uma nova ordenação

$$
P_n^{a, b, \ldots} = \frac{n!}{a! \cdot b! \cdot \ldots}
$$

### Permutação circular

- Os $n$ elementos são dispostos em círculo (ex.: mesa redonda)
- Rotações da mesma disposição são consideradas iguais, por isso fixa-se um
  elemento e permutam-se os demais

$$
PC_n = (n - 1)!
$$

### Exemplos

**Exemplo 1:** Quantos anagramas tem a palavra AMOR?

São 4 letras distintas:

$$
P_4 = 4! = 24
$$

**Exemplo 2:** De quantas maneiras 5 pessoas podem formar uma fila?

$$
P_5 = 5! = 120
$$

**Exemplo 3:** Quantos anagramas da palavra LIVRO começam com L?

Fixando o L na primeira posição, sobram 4 letras para permutar:

$$
P_4 = 4! = 24
$$

**Exemplo 4:** Quantos anagramas tem a palavra BANANA?

São 6 letras, com A repetido 3 vezes e N repetido 2 vezes:

$$
P_6^{3, 2} = \frac{6!}{3! \cdot 2!} = \frac{720}{6 \cdot 2} = 60
$$

**Exemplo 5:** De quantas maneiras 6 pessoas podem se sentar em uma mesa
redonda?

$$
PC_6 = (6 - 1)! = 5! = 120
$$

## Arranjo

### Definição

- É o número de maneiras de **escolher e ordenar** $p$ elementos dentre $n$
  elementos distintos ($p \le n$)
- A **ordem importa**: $(a, b)$ é diferente de $(b, a)$
- Pergunta-chave: "de quantas maneiras posso **escolher $p$ elementos para
  posições/funções diferentes**?"
- A permutação simples é um caso particular do arranjo, quando $p = n$

### Arranjo simples

$$
A_{n, p} = \frac{n!}{(n - p)!}
$$

- Na prática, multiplicam-se $p$ fatores decrescentes a partir de $n$:

$$
A_{n, p} = \underbrace{n \cdot (n - 1) \cdot \ldots \cdot (n - p + 1)}_{p
\text{ fatores}}
$$

### Arranjo com repetição

- Os elementos podem se repetir (ex.: senhas, placas)

$$
AR_{n, p} = n^p
$$

### Exemplos

**Exemplo 1:** Em uma corrida com 8 atletas, de quantas maneiras pode ser
formado o pódio (1º, 2º e 3º lugares)?

A ordem importa (ouro, prata e bronze são posições diferentes):

$$
A_{8, 3} = \frac{8!}{5!} = 8 \cdot 7 \cdot 6 = 336
$$

**Exemplo 2:** Quantas senhas de 4 dígitos **distintos** podem ser formadas com
os algarismos de 0 a 9?

$$
A_{10, 4} = \frac{10!}{6!} = 10 \cdot 9 \cdot 8 \cdot 7 = 5040
$$

**Exemplo 3:** Em um grupo de 10 pessoas, de quantas maneiras podem ser
escolhidos um presidente e um vice-presidente?

$$
A_{10, 2} = \frac{10!}{8!} = 10 \cdot 9 = 90
$$

**Exemplo 4:** Quantas senhas de 4 dígitos (podendo repetir) podem ser formadas
com os algarismos de 0 a 9?

$$
AR_{10, 4} = 10^4 = 10000
$$

## Combinação

### Definição

- É o número de maneiras de **escolher** $p$ elementos dentre $n$ elementos
  distintos ($p \le n$), **sem** importar a ordem
- A **ordem não importa**: $\{a, b\}$ é igual a $\{b, a\}$
- Pergunta-chave: "de quantas maneiras posso **formar um grupo** de $p$
  elementos?"
- Também chamada de **coeficiente binomial**, lido "$n$ escolhe $p$"

### Fórmula

$$
C_{n, p} = \binom{n}{p} = \frac{n!}{p! \cdot (n - p)!}
$$

- Relação com o arranjo: cada grupo de $p$ elementos pode ser ordenado de $p!$
  maneiras, então

$$
C_{n, p} = \frac{A_{n, p}}{p!}
$$

### Propriedades

- Combinações complementares: escolher $p$ elementos equivale a deixar de fora
  $n - p$ elementos

$$
\binom{n}{p} = \binom{n}{n - p}
$$

- Relação de Stifel:

$$
\binom{n}{p} + \binom{n}{p + 1} = \binom{n + 1}{p + 1}
$$

- Soma de todas as combinações (total de subconjuntos):

$$
\sum_{p = 0}^{n} \binom{n}{p} = 2^n
$$

- Casos particulares: $\binom{n}{0} = \binom{n}{n} = 1$ e $\binom{n}{1} = n$

### Exemplos

**Exemplo 1:** De quantas maneiras pode ser formada uma comissão de 3 pessoas a
partir de um grupo de 10?

A ordem não importa (não há cargos diferentes):

$$
C_{10, 3} = \frac{10!}{3! \cdot 7!} = \frac{10 \cdot 9 \cdot 8}{3 \cdot 2
\cdot 1} = \frac{720}{6} = 120
$$

**Exemplo 2:** Quantas saladas diferentes com 3 frutas podem ser feitas a
partir de 5 frutas disponíveis?

$$
C_{5, 3} = \frac{5!}{3! \cdot 2!} = \frac{120}{6 \cdot 2} = 10
$$

**Exemplo 3:** Na Mega-Sena são sorteados 6 números dentre 60. Quantos jogos
simples diferentes existem?

$$
C_{60, 6} = \frac{60!}{6! \cdot 54!} = \frac{60 \cdot 59 \cdot 58 \cdot 57
\cdot 56 \cdot 55}{720} = 50.063.860
$$

Logo, a probabilidade de acertar com um jogo simples é
$\dfrac{1}{50.063.860}$.

**Exemplo 4:** De um grupo de 5 homens e 6 mulheres, quantas comissões podem
ser formadas com 2 homens e 3 mulheres?

Escolhem-se os homens e as mulheres separadamente e aplica-se o princípio
fundamental da contagem:

$$
C_{5, 2} \cdot C_{6, 3} = 10 \cdot 20 = 200
$$

## Como decidir qual usar

```
Usa todos os elementos?
├── Sim → PERMUTAÇÃO
│         ├── Há repetidos?       → P = n! / (a! b! ...)
│         ├── Disposição em roda? → PC = (n - 1)!
│         └── Senão               → P = n!
└── Não (escolhe p de n)
          A ordem importa?
          ├── Sim → ARRANJO     → A = n! / (n - p)!
          └── Não → COMBINAÇÃO  → C = n! / (p! (n - p)!)
```

- **Dica:** troque dois elementos escolhidos de lugar. Se o resultado muda,
  é **arranjo**; se continua o mesmo, é **combinação**

| Situação                            | Ordem importa? | Tipo       |
| ----------------------------------- | -------------- | ---------- |
| Pódio de uma corrida                | Sim            | Arranjo    |
| Presidente, vice e tesoureiro       | Sim            | Arranjo    |
| Senha com dígitos distintos         | Sim            | Arranjo    |
| Comissão sem cargos                 | Não            | Combinação |
| Aposta na loteria                   | Não            | Combinação |
| Apertos de mão entre pessoas        | Não            | Combinação |
| Anagramas de uma palavra            | Sim (todos)    | Permutação |
| Fila com todas as pessoas           | Sim (todos)    | Permutação |

## Exercícios

### Fatorial

1. Calcule $6!$.
2. Simplifique $\dfrac{12!}{10!}$.
3. Calcule $0! + 1! + 2! + 3!$.
4. Resolva a equação $\dfrac{(n + 2)!}{n!} = 56$.

### Permutação

5. Quantos anagramas tem a palavra BRASIL?
6. Quantos anagramas da palavra BRASIL começam e terminam com vogal?
7. Quantos anagramas tem a palavra MATEMATICA (desconsidere o acento)?
8. De quantas maneiras 4 livros de Matemática e 3 livros de Física podem ser
   arrumados em uma estante, de modo que os livros de uma mesma matéria fiquem
   sempre juntos?
9. De quantas maneiras 8 pessoas podem se sentar em uma mesa circular?

### Arranjo

10. Calcule $A_{7, 3}$.
11. Um clube tem 12 membros. De quantas maneiras pode ser escolhida uma
    diretoria com presidente, vice-presidente e tesoureiro?
12. Quantos números de 3 algarismos distintos podem ser formados com os
    algarismos de 1 a 9?
13. Quantos números de 3 algarismos distintos podem ser formados com os
    algarismos de 0 a 9?
14. Resolva a equação $A_{n, 2} = 30$.

### Combinação

15. Calcule $C_{8, 3}$.
16. Uma turma tem 20 alunos. De quantas maneiras pode ser formada uma comissão
    de 4 alunos?
17. Quantos triângulos podem ser formados com 7 pontos de um plano, sabendo que
    3 deles nunca estão alinhados?
18. Quantas diagonais tem um decágono (polígono de 10 lados)?
19. Em uma reunião com 15 pessoas, cada uma cumprimenta todas as outras uma
    única vez. Quantos apertos de mão acontecem?
20. De um grupo de 6 homens e 4 mulheres, quantas comissões de 5 pessoas podem
    ser formadas com **pelo menos** 2 mulheres?

### Mistos

21. Uma senha é formada por 3 letras (26 possíveis) seguidas de 2 algarismos,
    podendo haver repetição. Quantas senhas existem?
22. Quantas mãos diferentes de 5 cartas podem ser formadas com um baralho de 52
    cartas?
23. Em uma prova com 10 questões, o aluno deve escolher 7 para responder.
    Quantas escolhas são possíveis? E se as 3 primeiras forem obrigatórias?

## Gabarito

### Fatorial

1. $6! = 720$
2. $\dfrac{12 \cdot 11 \cdot 10!}{10!} = 132$
3. $1 + 1 + 2 + 6 = 10$
4. $(n + 2)(n + 1) = 56 \Rightarrow n^2 + 3n - 54 = 0 \Rightarrow n = 6$
   (descarta-se $n = -9$)

### Permutação

5. $P_6 = 6! = 720$
6. Vogais A e I nas pontas: $2!$ maneiras; 4 consoantes no meio: $4!$. Total:
   $2 \cdot 24 = 48$
7. 10 letras, com M (2), A (3) e T (2):
   $\dfrac{10!}{2! \cdot 3! \cdot 2!} = \dfrac{3628800}{24} = 151200$
8. Ordem dos blocos: $2!$; dentro de cada bloco: $4!$ e $3!$. Total:
   $2 \cdot 24 \cdot 6 = 288$
9. $PC_8 = 7! = 5040$

### Arranjo

10. $7 \cdot 6 \cdot 5 = 210$
11. $A_{12, 3} = 12 \cdot 11 \cdot 10 = 1320$
12. $A_{9, 3} = 9 \cdot 8 \cdot 7 = 504$
13. O primeiro algarismo não pode ser 0: $9 \cdot 9 \cdot 8 = 648$
14. $n(n - 1) = 30 \Rightarrow n = 6$ (descarta-se $n = -5$)

### Combinação

15. $\dfrac{8 \cdot 7 \cdot 6}{3!} = 56$
16. $C_{20, 4} = \dfrac{20 \cdot 19 \cdot 18 \cdot 17}{24} = 4845$
17. $C_{7, 3} = 35$
18. Segmentos ligando 2 vértices menos os lados: $C_{10, 2} - 10 = 45 - 10 =
    35$
19. $C_{15, 2} = \dfrac{15 \cdot 14}{2} = 105$
20. Total menos os casos com 0 ou 1 mulher:
    $C_{10, 5} - C_{6, 5} - C_{4, 1} \cdot C_{6, 4} = 252 - 6 - 60 = 186$

### Mistos

21. $26^3 \cdot 10^2 = 17576 \cdot 100 = 1.757.600$
22. $C_{52, 5} = 2.598.960$
23. $C_{10, 7} = C_{10, 3} = 120$; com as 3 primeiras obrigatórias, escolhem-se
    4 dentre as 7 restantes: $C_{7, 4} = 35$
