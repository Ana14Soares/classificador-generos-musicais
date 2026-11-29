# Relatório Técnico

## Classificação Supervisionada de Gêneros Musicais com Naive Bayes

**Disciplina:** Probabilidade e Estatística
**Curso:** Engenharia da Computação — Instituto Federal do Ceará (IFCE)
**Professor:** Valberto Feitosa
**Base de dados:** Spotify Tracks Dataset (Kaggle)

---

## Sumário

1. [Objetivo](#1-objetivo)
2. [A base de dados](#2-a-base-de-dados)
3. [Definição do problema de classificação](#3-definição-do-problema-de-classificação)
4. [Análise exploratória dos dados](#4-análise-exploratória-dos-dados)
5. [Pré-processamento](#5-pré-processamento)
6. [Seleção e justificativa das variáveis](#6-seleção-e-justificativa-das-variáveis)
7. [Treinamento do modelo](#7-treinamento-do-modelo)
8. [Avaliação do modelo](#8-avaliação-do-modelo)
9. [Salvamento do modelo](#9-salvamento-do-modelo)
10. [A aplicação web](#10-a-aplicação-web)
11. [Limitações e trabalhos futuros](#11-limitações-e-trabalhos-futuros)
12. [Conclusão](#12-conclusão)

---

## 1. Objetivo

Desenvolver uma solução completa de *Machine Learning* para um problema de
**classificação supervisionada**, abrangendo desde a análise da base de dados
até a disponibilização do modelo treinado em uma aplicação web interativa.

A pergunta que o sistema responde é:

> A partir das características acústicas de uma faixa musical, qual é o seu
> gênero?

O algoritmo utilizado é o **Naive Bayes**, conforme exigido pelo enunciado.

---

## 2. A base de dados

### 2.1. Origem

A base escolhida é o **Spotify Tracks Dataset**, disponível publicamente no
Kaggle:

> https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset

Os atributos acústicos foram extraídos pela própria API do Spotify, que calcula
indicadores como dançabilidade, energia e acusticidade a partir do áudio.

### 2.2. Características principais

| Característica | Valor |
|---|---|
| Quantidade de observações | **114.000 faixas** |
| Quantidade de colunas | 20 |
| Colunas de identificação | 4 (`track_id`, `artists`, `album_name`, `track_name`) |
| Variáveis preditoras candidatas | 15 |
| Variáveis preditoras usadas no modelo final | **9** |
| Variável-alvo | `track_genre` (categórica) |
| Classes na variável-alvo | **114 gêneros** |
| Faixas por gênero | exatamente 1.000 (base balanceada) |
| Valores ausentes | 3 (uma única faixa, nas colunas descritivas) |

### 2.3. Dicionário das variáveis

| Variável | Tipo | Descrição |
|---|---|---|
| `popularity` | inteiro (0–100) | Índice de popularidade da faixa |
| `duration_ms` | inteiro | Duração em milissegundos |
| `explicit` | booleano | Indica letra explícita |
| `danceability` | real (0–1) | Adequação da faixa para dançar |
| `energy` | real (0–1) | Intensidade e atividade percebidas |
| `key` | inteiro (0–11) | Tonalidade da faixa |
| `loudness` | real (dB) | Volume médio |
| `mode` | binário | Modo maior (1) ou menor (0) |
| `speechiness` | real (0–1) | Proporção de palavras faladas |
| `acousticness` | real (0–1) | Confiança de que a faixa é acústica |
| `instrumentalness` | real (0–1) | Confiança de que não há vocais |
| `liveness` | real (0–1) | Indício de gravação com plateia |
| `valence` | real (0–1) | Positividade musical transmitida |
| `tempo` | real (BPM) | Andamento estimado |
| `time_signature` | inteiro | Fórmula de compasso estimada |
| `track_genre` | **categórica** | **Variável-alvo: gênero musical** |

A base é adequada ao trabalho porque possui uma **variável-alvo categórica** e
variáveis preditoras numéricas que permitem a aplicação do Naive Bayes em um
problema de classificação supervisionada.

---

## 3. Definição do problema de classificação

### 3.1. O problema dos 114 gêneros

Uma análise direta dos rótulos revela que os 114 gêneros **não são mutuamente
exclusivos do ponto de vista acústico**. A base contém, por exemplo:

> `rock`, `hard-rock`, `punk-rock`, `alt-rock`, `rock-n-roll`, `punk`,
> `grunge`, `emo`, `indie`, `indie-pop`, `alternative`, `psych-rock`,
> `power-pop`…

Esses são rótulos **comerciais** de catálogo, não categorias acústicas
distintas. Além disso, **24.259 faixas (`track_id`) aparecem em mais de um
gênero** na base original — a mesma música rotulada de formas diferentes.

Nenhum classificador consegue separar classes cujos rótulos se sobrepõem.

### 3.2. Experimento de validação da escolha

Para fundamentar a decisão com evidência, e não com opinião, o script
`src/00_justificativa_subconjunto.py` aplica **o mesmo algoritmo, as mesmas
features e os mesmos hiperparâmetros** a três recortes diferentes:

| Recorte | Classes | Faixas | Acurácia | F1-macro | Ganho sobre o acaso |
|---|---|---|---|---|---|
| (a) Todos os gêneros originais | 114 | 113.392 | 0,2726 | 0,2535 | 31,1× |
| (b) 10 gêneros **próximos** (rock e variações) | 10 | 6.160 | 0,5438 | 0,4917 | 5,4× |
| (c) 10 gêneros **contrastantes** (adotado) | 10 | 9.435 | **0,8283** | **0,8261** | 8,3× |

*(valores obtidos com o conjunto original de 12 variáveis; a conclusão não
depende do número de variáveis)*

A leitura é decisiva:

* O recorte **(a)** mostra que o modelo aprende de verdade (31× melhor que o
  acaso), mas a acurácia absoluta de 27 % é baixa demais para uma aplicação
  útil.
* O recorte **(b)** prova que **o problema não é a quantidade de classes**:
  com apenas 10 rótulos, porém sobrepostos, o desempenho permanece fraco
  (54 %).
* O recorte **(c)** mantém 10 classes e atinge 83 %, porque os gêneros ocupam
  regiões distintas do espaço de atributos.

**Conclusão:** o fator limitante é a *definição das classes*, não o algoritmo.

### 3.3. Classes adotadas

O trabalho adota um problema de **classificação multiclasse com 10 gêneros
acusticamente contrastantes**:

| Gênero | Rótulo | Justificativa da inclusão |
|---|---|---|
| `classical` | Música Clássica | Alta acusticidade, baixa energia |
| `comedy` | Comédia / Falado | `speechiness` muito alta (conteúdo falado) |
| `death-metal` | Death Metal | Energia máxima, acusticidade quase nula |
| `forro` | Forró | Gênero brasileiro, alta dançabilidade e valência |
| `hip-hop` | Hip-Hop | Fala moderada, dançabilidade alta |
| `jazz` | Jazz | Acústico, energia intermediária |
| `opera` | Ópera | Vocal acústico, baixa dançabilidade |
| `reggaeton` | Reggaeton | Dançabilidade máxima, ritmo marcado |
| `sleep` | Sleep / Relaxamento | Energia e volume mínimos, instrumental |
| `techno` | Techno | Eletrônico instrumental, faixas longas |

O conjunto cobre música instrumental e vocal, acústica e eletrônica, calma e
agressiva, além de incluir um gênero brasileiro (`forro`) e um caso-limite de
conteúdo falado (`comedy`).

---

## 4. Análise exploratória dos dados

> Script: `src/01_analise_exploratoria.py`
> Figuras: `relatorio/figuras/` · Tabelas: `resultados/`

### 4.1. Distribuição das classes

![Distribuição das classes](figuras/01_distribuicao_classes.png)

A base original é **perfeitamente balanceada**: 1.000 faixas por gênero. Após
o pré-processamento, o conjunto de modelagem mantém entre 862 e 999 faixas
por classe, com coeficiente de variação de apenas **6,16 %**.

**Implicações estatísticas:**

* A **acurácia é uma métrica confiável** (não há classe dominante que a
  inflacione artificialmente);
* A linha de base do acaso é 1/10 = **10 %**;
* As **médias macro** de precisão, revocação e F1 são representativas, pois
  todas as classes têm peso semelhante.

### 4.2. Estatísticas descritivas

Estatísticas das 9 variáveis preditoras do modelo final no conjunto de
modelagem (`resultados/aed_estatisticas_features.csv`):

| Variável | Média | Desvio | Mín | Mediana | Máx | Assimetria |
|---|---|---|---|---|---|---|
| `danceability` | 0,519 | 0,216 | 0,051 | 0,537 | 0,964 | −0,23 |
| `loudness` | −10,845 | 7,828 | −46,591 | −8,033 | 0,550 | **−1,43** |
| `speechiness` | 0,150 | 0,241 | 0,024 | 0,054 | 0,965 | **+2,64** |
| `acousticness` | 0,468 | 0,383 | 0,000 | 0,449 | 0,996 | +0,06 |
| `instrumentalness` | 0,237 | 0,371 | 0,000 | 0,000 | 1,000 | **+1,09** |
| `valence` | 0,412 | 0,282 | 0,000 | 0,385 | 0,980 | +0,29 |
| `tempo` | 115,851 | 31,886 | 30,200 | 113,965 | 214,864 | +0,40 |
| `duration_ms` | 224.814 | 132.022 | 17.453 | 204.352 | 4.120.258 | **+8,12** |
| `popularity` | 29,471 | 22,347 | 0 | 26 | 99 | +0,25 |

### 4.3. Achado central: as variáveis não são normais

![Histogramas das features](figuras/02_histogramas_features.png)

Este é **o achado mais importante da análise exploratória** e o que direcionou
toda a modelagem.

Várias variáveis apresentam assimetria severa:

* `duration_ms` — assimetria **+8,12** (há faixas de mais de uma hora);
* `speechiness` — assimetria **+2,64** (concentrada perto de zero, com cauda
  longa para o conteúdo falado);
* `loudness` — assimetria **−1,43**;
* `instrumentalness` — distribuição **bimodal**, concentrada em 0 e em 1.

A formulação clássica do Naive Bayes para atributos contínuos, a
`GaussianNB`, assume que **cada variável segue uma distribuição normal dentro
de cada classe**. Os dados mostram claramente que essa hipótese não se
sustenta aqui.

Esse diagnóstico gerou a hipótese de trabalho testada na
[seção 7](#7-treinamento-do-modelo): *se a suposição de normalidade é o
gargalo, variantes do Naive Bayes que não dependem dela devem ter desempenho
superior.*

### 4.4. Poder discriminante das variáveis

![Poder discriminante](figuras/05_poder_discriminante.png)

Teste ANOVA (razão F) de cada uma das 12 variáveis candidatas entre as 10
classes:

| Posição | Variável | Razão F | *p*-valor | No modelo final? |
|---|---|---|---|---|
| 1 | `speechiness` | 3.391,5 | < 0,001 | Sim |
| 2 | `danceability` | 2.398,5 | < 0,001 | Sim |
| 3 | `acousticness` | 2.339,3 | < 0,001 | Sim |
| 4 | `loudness` | 1.827,6 | < 0,001 | Sim |
| 5 | `energy` | 1.558,7 | < 0,001 | Não (redundante) |
| 6 | `instrumentalness` | 1.120,0 | < 0,001 | Sim |
| 7 | `valence` | 965,8 | < 0,001 | Sim |
| 8 | `liveness` | 592,0 | < 0,001 | Não (redundante) |
| 9 | `explicit` | 539,2 | < 0,001 | Não (redundante) |
| 10 | `popularity` | 260,8 | < 0,001 | Sim |
| 11 | `tempo` | 190,5 | < 0,001 | Sim |
| 12 | `duration_ms` | 85,2 | < 0,001 | Sim |

**Todas as 12 candidatas são individualmente significativas** (*p* < 0,001).
Mas significância individual não garante utilidade conjunta: uma variável
pode ser forte sozinha e, ainda assim, não acrescentar nada quando outras já
carregam a mesma informação. É o caso de `energy`, que tem F alto mas é
redundante com `loudness` e `acousticness`
([seção 6.3](#63-redução-de-12-para-9-variáveis-eliminação-retroativa)).

### 4.5. Separação visual das classes

![Boxplots por classe](figuras/03_boxplots_por_classe.png)

Os *boxplots* confirmam a separação esperada:

* `comedy` tem `speechiness` muito acima dos demais — é conteúdo falado;
* `classical`, `opera`, `jazz` e `sleep` formam o bloco acústico
  (`acousticness` alta, `loudness` baixo);
* `death-metal` e `techno` ocupam o extremo oposto (volume alto, acusticidade
  quase nula);
* `reggaeton`, `hip-hop` e `forro` concentram a dançabilidade alta.

### 4.6. Perfil médio de cada gênero

![Perfil médio dos gêneros](figuras/06_perfil_medio_generos.png)

O mapa de calor resume a "assinatura acústica" de cada gênero. Alguns
contrastes marcantes:

| Gênero | Assinatura |
|---|---|
| `sleep` | Volume médio de −24,5 dB e dançabilidade 0,19 — o extremo da calma |
| `death-metal` | Volume de −5,3 dB e acusticidade 0,01 — o extremo oposto |
| `comedy` | `speechiness` 0,76 — não é música, é fala |
| `reggaeton` | Dançabilidade 0,76 — a mais alta do conjunto |
| `techno` | Duração média de 312.413 ms (≈ 5min 12s) — faixas longas |

### 4.7. Correlação entre as variáveis

![Matriz de correlação](figuras/04_matriz_correlacao.png)

Pares mais correlacionados entre as candidatas (Spearman):

| Variável A | Variável B | ρ |
|---|---|---|
| `energy` | `loudness` | **+0,720** |
| `energy` | `acousticness` | **−0,698** |
| `loudness` | `acousticness` | −0,625 |
| `danceability` | `valence` | +0,615 |
| `instrumentalness` | `valence` | −0,518 |

Essas correlações **violam a hipótese de independência condicional** do Naive
Bayes — é exatamente o "ingênuo" (*naive*) do nome do algoritmo.

Os dois pares mais fortes envolvem `energy`. Isso antecipou o resultado da
seleção de variáveis: `energy` foi a **primeira** variável eliminada, pois o
que ela informa já está em `loudness` e `acousticness`. A remoção reduz a
redundância, mas não a elimina — `loudness` × `acousticness` (−0,63) e
`danceability` × `valence` (+0,62) continuam no modelo.

O Naive Bayes é notoriamente robusto a essa violação quando o objetivo é
**classificar** (escolher a classe de maior probabilidade), e não estimar
probabilidades exatas. A consequência é conhecida e foi medida na
[seção 8.5](#85-calibração-das-probabilidades): as probabilidades ficam
super-confiantes. A interface da aplicação declara essa limitação
explicitamente.

---

## 5. Pré-processamento

> Implementação: `src/preparacao.py`, função `preparar_dados()`

Todas as etapas estão centralizadas em um único módulo, reutilizado pela
análise exploratória, pelo treinamento e pela aplicação web. Isso garante que
o pré-processamento aplicado na predição seja **exatamente o mesmo** usado no
treinamento.

| Etapa | Ação | Registros restantes |
|---|---|---|
| — | Base bruta | 114.000 |
| 1 | Remoção de valores ausentes nas colunas descritivas | 113.999 |
| 2 | Remoção de duplicatas exatas (`track_id` + gênero) | 113.549 |
| 3 | Filtragem dos 10 gêneros selecionados | 9.908 |
| 4 | **Remoção de faixas ambíguas** | 9.576 |
| 5 | Conversão de `explicit` (booleano → 0/1) | 9.576 |
| 6 | Remoção de registros inválidos (`tempo` ou duração = 0) | **9.435** |

### Justificativa de cada etapa

**Etapa 2 — duplicatas exatas.** A base contém a mesma faixa repetida no mesmo
gênero. Manter duplicatas enviesaria as estimativas de probabilidade e poderia
colocar a mesma música em treino e teste, inflando artificialmente a avaliação.

**Etapa 4 — faixas ambíguas (a mais importante).** 24.259 `track_id` aparecem
em mais de um gênero na base completa. Dentro do recorte adotado, essas faixas
representam **rótulos contraditórios para o mesmo ponto do espaço de
atributos**: o modelo recebe vetores idênticos com respostas diferentes.
Mantê-las significaria avaliar o modelo contra rótulos impossíveis de acertar.

**Etapa 6 — registros inválidos.** Faixas com `tempo = 0` BPM ou duração zero
são falhas de extração da API, não música real.

Ao final, **9.435 faixas** (8,3 % da base original) compõem o conjunto de
modelagem. A redução é grande porque o recorte usa 10 dos 114 gêneros.

---

## 6. Seleção e justificativa das variáveis

A seleção foi feita em duas etapas, ambas medidas por validação cruzada
estratificada (5 *folds*) **apenas no conjunto de treinamento** — o conjunto
de teste não participou de nenhuma escolha.

### 6.1. Variáveis descartadas de início

| Variável | Motivo do descarte |
|---|---|
| `track_id`, `artists`, `album_name`, `track_name` | Identificadores. Usá-los faria o modelo **memorizar faixas** em vez de aprender padrões acústicos — vazamento de dados |
| `key` (tonalidade) | Variável nominal (0–11) sem ordem natural: tratada como número, induz uma relação de grandeza que não existe na música |
| `mode` (maior/menor) | Binária, com baixo poder discriminante |
| `time_signature` | 89 % dos registros têm o mesmo valor (compasso 4/4) — variância quase nula |

### 6.2. Primeira etapa: quais grupos de variáveis ajudam

> Script: `src/00b_selecao_de_features.py` (parte 1)

Quatro conjuntos de variáveis foram comparados, com as duas variantes
relevantes do Naive Bayes:

| Conjunto | Nº de features | Yeo-Johnson + `GaussianNB` | Discretização + `CategoricalNB` |
|---|---|---|---|
| (A) Apenas atributos acústicos | 10 | 0,6768 | 0,7299 |
| (B) A + `key`, `mode`, `time_signature` | 13 | 0,6671 | 0,7308 |
| (C) A + `explicit`, `popularity` | 12 | 0,6069 | 0,8138 |
| (D) Todas as variáveis disponíveis | 15 | 0,5976 | 0,8144 |

*(valores em F1-Score macro)*

* **Acrescentar `explicit` e `popularity` produz o único ganho expressivo**
  (de 0,730 para 0,814).
* **`key`, `mode` e `time_signature` não trazem ganho útil** (+0,0006 de C
  para D, dentro da variação entre *folds*) e foram excluídas.

Essa etapa resultou em 12 variáveis candidatas.

Vale registrar o contraste entre as duas colunas: `popularity` *ajuda* o
`CategoricalNB` e *atrapalha* o `GaussianNB`. A razão está na forma da sua
distribuição: **20,2 % das faixas têm popularidade exatamente zero**, formando
um pico isolado, seguido de um vale e de um segundo pico em torno de 20 — uma
distribuição **multimodal e achatada** (curtose −0,77). Uma curva normal não
representa esse formato; a discretização por quantis isola o pico em zero em
sua própria faixa e preserva o sinal.

### 6.3. Redução de 12 para 9 variáveis (eliminação retroativa)

> Script: `src/00b_selecao_de_features.py` (parte 2)

A primeira etapa compara grupos fixos, mas não diz se **cada variável
individualmente** é necessária. Para reduzir o número de entradas do modelo
— e do formulário da aplicação — aplicou-se a **eliminação retroativa**
(*backward elimination*):

1. Começa-se com as 12 candidatas;
2. Testa-se a remoção de cada variável restante e elimina-se aquela cuja
   ausência produz o **maior F1-macro** (a que menos faz falta);
3. Repete-se até restar uma única variável.

| Nº de variáveis | Removida nesta etapa | F1-macro (CV) | Desvio |
|---|---|---|---|
| 12 | — | 0,8090 | — |
| 11 | `energy` | 0,8105 | 0,0047 |
| 10 | `liveness` | 0,8105 | 0,0032 |
| **9** | **`explicit`** | **0,8105** | **0,0032** |
| 8 | `valence` | 0,8087 | 0,0038 |
| 7 | `loudness` | 0,8031 | 0,0064 |
| 6 | `tempo` | 0,7940 | 0,0037 |
| 5 | `duration_ms` | 0,7796 | 0,0064 |
| 4 | `speechiness` | 0,7569 | 0,0073 |
| 3 | `instrumentalness` | 0,7137 | 0,0057 |
| 2 | `danceability` | 0,6347 | 0,0150 |
| 1 | `acousticness` | 0,3636 | 0,0157 |

**Leitura da curva:**

* De 12 até 9 variáveis o desempenho **não cai** — fica estável em 0,81;
* A partir de 8 começa a perda, que se acelera abaixo de 6;
* O ponto de 9 variáveis é o **menor conjunto sem perda mensurável**.

**Por que essas três saíram:**

* **`energy`** — redundante com `loudness` (ρ = +0,72) e `acousticness`
  (ρ = −0,70), como a análise de correlação já indicava
  ([seção 4.7](#47-correlação-entre-as-variáveis)). Removê-la também reduz a
  violação da independência condicional do Naive Bayes.
* **`liveness`** — o único gênero em que é relevante (`opera`, gravações ao
  vivo) já é bem separado por `acousticness` e `speechiness`.
* **`explicit`** — a primeira etapa mostrou que o par `explicit` +
  `popularity` traz grande ganho; a eliminação retroativa revela que esse
  ganho vem quase todo de `popularity`. O sinal de `explicit` (marcador de
  `hip-hop` e `death-metal`) já está contido em `speechiness` e `popularity`.

**Decisão:** adotar 9 variáveis, por **parcimônia** — mesmo desempenho com
25 % menos entradas, um formulário mais simples e um modelo mais fácil de
explicar.

### 6.4. Variáveis do modelo final (9)

| # | Variável | Justificativa |
|---|---|---|
| 1 | `speechiness` | Maior poder discriminante (F = 3.391). Separa `comedy` dos demais |
| 2 | `danceability` | F = 2.398. Separa `reggaeton`/`forro`/`hip-hop` de `classical`/`sleep` |
| 3 | `acousticness` | F = 2.339. Eixo acústico × eletrônico |
| 4 | `loudness` | F = 1.828. Separa `sleep` (−24,5 dB) de `death-metal` (−5,3 dB) |
| 5 | `instrumentalness` | F = 1.120. Separa instrumental (`techno`, `sleep`) de vocal |
| 6 | `valence` | F = 966. Separa `forro` (alegre) de `sleep`/`classical` |
| 7 | `popularity` | F = 261. Gêneros de nicho têm popularidade sistematicamente menor |
| 8 | `tempo` | F = 190. Andamento característico (`forro` 140 BPM × `sleep` 98 BPM) |
| 9 | `duration_ms` | F = 85. `techno` é sistematicamente mais longo |

### 6.5. Nota sobre `popularity`

A variável `popularity` não é acústica, mas é **informação legítima disponível
no momento da predição** (consta da API do Spotify, como as demais). Ela não
constitui vazamento: não deriva do rótulo `track_genre`, apenas se correlaciona
com ele — gêneros de nicho como `opera` e `classical` têm popularidade média de
25,4 e 14,0, contra 42,8 do `hip-hop`.

---

## 7. Treinamento do modelo

> Script: `src/02_treinar_modelo.py`

### 7.1. Divisão dos dados

| Conjunto | Faixas | Proporção |
|---|---|---|
| Treinamento | 7.548 | 80 % |
| Teste | 1.887 | 20 % |

A divisão é **estratificada** (`stratify=y`), preservando a proporção de cada
gênero nos dois conjuntos, e usa semente fixa (`random_state=42`) para
garantir reprodutibilidade.

### 7.2. As três variantes testadas

A hipótese levantada na análise exploratória — de que a suposição de
normalidade seria o gargalo — foi testada comparando três formulações do
Naive Bayes:

| Variante | Suposição sobre os dados |
|---|---|
| **`GaussianNB`** | Cada variável segue uma normal dentro de cada classe |
| **Yeo-Johnson + `GaussianNB`** | Idem, após transformação que aproxima cada variável de uma normal |
| **Discretização + `CategoricalNB`** | Nenhuma. Cada variável é dividida em faixas por quantis e tratada como categórica |

### 7.3. Resultado da comparação

![Comparação dos modelos](figuras/07_comparacao_modelos.png)

Validação cruzada estratificada com 5 *folds* no conjunto de treinamento, com
as 9 variáveis:

| Modelo | Acurácia | F1-macro |
|---|---|---|
| Linha de base (classe majoritária) | 0,1056 ± 0,0003 | — |
| `GaussianNB` | 0,5428 ± 0,0151 | 0,5256 ± 0,0149 |
| Yeo-Johnson + `GaussianNB` | 0,7273 ± 0,0063 | 0,7170 ± 0,0084 |
| **Discretização + `CategoricalNB`** | **0,8112 ± 0,0044** | **0,8081 ± 0,0051** |

**A hipótese foi confirmada.** O ganho de 0,526 para 0,808 no F1-macro não veio
de um algoritmo mais sofisticado — é o mesmo Naive Bayes —, mas de **abandonar
uma suposição que os dados não sustentavam**. A transformação Yeo-Johnson
recupera parte do desempenho (0,717) justamente por atacar a assimetria, o que
reforça o diagnóstico.

A discretização por quantis venceu porque:

* Não assume forma alguma para as distribuições;
* Lida naturalmente com a bimodalidade de `instrumentalness` e com o pico em
  zero de `popularity`;
* É robusta a valores extremos (a faixa de 4,1 milhões de ms cai no último
  quantil, sem distorcer médias e variâncias).

### 7.4. Ajuste de hiperparâmetros

![Ajuste de hiperparâmetros](figuras/08_ajuste_hiperparametros.png)

`GridSearchCV` com **48 combinações**, validação cruzada de 5 *folds* e
F1-macro como critério:

| Hiperparâmetro | Valores testados | Escolhido |
|---|---|---|
| `n_bins` (faixas de discretização) | 8, 12, 16, 20, 24, 32 | **32** |
| `strategy` (estratégia) | `quantile`, `uniform` | **`quantile`** |
| `alpha` (suavização de Laplace) | 0,1 · 0,5 · 1,0 · 2,0 | **0,1** |

Melhor F1-macro em validação cruzada: **0,8133**

**Verificação de sobreajuste:**

| Medida | F1-macro |
|---|---|
| Treino | 0,8440 |
| Validação | 0,8133 |
| **Diferença** | **+0,0307** |

A diferença de cerca de 3 pontos percentuais indica que **não há sobreajuste
relevante** — o modelo generaliza bem, o que é confirmado pelo desempenho no
conjunto de teste (seção 8), praticamente igual ao da validação.

A estratégia `quantile` superou a `uniform` porque distribui as observações
igualmente entre as faixas, evitando categorias vazias nas variáveis
assimétricas. O `alpha = 0,1` (suavização de Laplace) evita probabilidade zero
para combinações não observadas no treinamento.

---

## 8. Avaliação do modelo

### 8.1. Métricas globais (conjunto de teste, 1.887 faixas)

| Métrica | Valor |
|---|---|
| **Acurácia** | **0,8278** (82,78 %) |
| **Precisão (macro)** | **0,8263** |
| **Revocação (macro)** | **0,8255** |
| **F1-Score (macro)** | **0,8251** |
| Precisão (ponderada) | 0,8288 |
| Revocação (ponderada) | 0,8278 |
| F1-Score (ponderado) | 0,8275 |

Como o conjunto é praticamente balanceado, as médias macro e ponderada quase
coincidem — indício de que o modelo **não favorece nenhuma classe**.

O modelo é **8,3× melhor que o acaso** (10 % para 10 classes balanceadas).

**Comparação com o modelo de 12 variáveis:** acurácia de 82,83 % e F1-macro de
0,8261. A redução para 9 variáveis custou 0,05 ponto percentual de acurácia —
dentro da variação esperada para um conjunto de teste de 1.887 faixas.

### 8.2. Métricas por gênero

![Métricas por classe](figuras/10_metricas_por_classe.png)

| Gênero | Precisão | Revocação | F1-Score | Suporte |
|---|---|---|---|---|
| Death Metal | 0,883 | 0,949 | **0,915** | 198 |
| Forró | 0,887 | 0,945 | **0,915** | 200 |
| Comédia / Falado | 0,908 | 0,889 | **0,898** | 199 |
| Sleep / Relaxamento | 0,885 | 0,844 | 0,864 | 173 |
| Techno | 0,856 | 0,805 | 0,830 | 200 |
| Jazz | 0,851 | 0,756 | 0,801 | 197 |
| Ópera | 0,763 | 0,779 | 0,771 | 190 |
| Reggaeton | 0,741 | 0,791 | 0,765 | 177 |
| Música Clássica | 0,771 | 0,736 | 0,753 | 178 |
| Hip-Hop | 0,719 | 0,760 | 0,739 | 175 |
| **Média macro** | **0,826** | **0,826** | **0,825** | 1.887 |

Todas as classes ficam entre 0,739 e 0,915 de F1 — **nenhuma classe foi
abandonada pelo modelo**, o que é consequência direta do balanceamento.

### 8.3. Matriz de confusão

![Matriz de confusão](figuras/09_matriz_confusao.png)

|  | classical | comedy | death-metal | forro | hip-hop | jazz | opera | reggaeton | sleep | techno |
|---|---|---|---|---|---|---|---|---|---|---|
| **classical** | **131** | 7 | 0 | 3 | 1 | 6 | 16 | 0 | 12 | 2 |
| **comedy** | 0 | **177** | 0 | 0 | 5 | 3 | 2 | 7 | 0 | 5 |
| **death-metal** | 0 | 1 | **188** | 0 | 0 | 0 | 2 | 0 | 1 | 6 |
| **forro** | 0 | 0 | 0 | **189** | 2 | 4 | 1 | 3 | 0 | 1 |
| **hip-hop** | 1 | 0 | 1 | 2 | **133** | 4 | 0 | 30 | 0 | 4 |
| **jazz** | 7 | 0 | 1 | 8 | 9 | **149** | 15 | 2 | 1 | 5 |
| **opera** | 13 | 7 | 7 | 1 | 1 | 5 | **148** | 0 | 5 | 3 |
| **reggaeton** | 0 | 0 | 0 | 10 | 26 | 0 | 0 | **140** | 0 | 1 |
| **sleep** | 18 | 0 | 0 | 0 | 0 | 3 | 6 | 0 | **146** | 0 |
| **techno** | 0 | 3 | 16 | 0 | 8 | 1 | 4 | 7 | 0 | **161** |

*(linhas = gênero real, colunas = gênero previsto)*

### 8.4. Análise dos erros

Os erros mais frequentes **não são aleatórios — são musicalmente coerentes**:

| Gênero real | Previsto como | Casos | % da classe | Interpretação musical |
|---|---|---|---|---|
| Hip-Hop | Reggaeton | 30 | 17,1 % | Ambos urbanos, dançabilidade e fala semelhantes |
| Reggaeton | Hip-Hop | 26 | 14,7 % | Confusão simétrica à primeira |
| Sleep | Música Clássica | 18 | 10,4 % | Boa parte das faixas de `sleep` é piano clássico |
| Música Clássica | Ópera | 16 | 9,0 % | Ópera **é** música clássica com voz |
| Techno | Death Metal | 16 | 8,0 % | Volume no extremo superior e acusticidade nula em ambos |
| Jazz | Ópera | 15 | 7,6 % | Ambos acústicos com presença vocal |
| Ópera | Música Clássica | 13 | 6,8 % | Confusão simétrica |

Observa-se a formação de **dois agrupamentos de confusão**:

1. **Bloco acústico:** `classical` ↔ `opera` ↔ `sleep` ↔ `jazz`
2. **Bloco urbano:** `hip-hop` ↔ `reggaeton`

Esses erros refletem **proximidade musical real**, não falha do modelo: um
ouvinte humano também hesitaria entre música clássica e ópera a partir apenas
de indicadores acústicos agregados.

Em relação ao modelo de 12 variáveis, a confusão `techno` → `death-metal`
**diminuiu** (de 23 para 16 casos), enquanto `hip-hop` ↔ `reggaeton`
**aumentou** (de 44 para 56 casos somados) — coerente com a saída de
`explicit`, que ajudava a separar esses dois gêneros.

Em contraste, os gêneros com fronteiras nítidas atingem desempenho alto:
`death-metal` e `forro` (F1 = 0,915) e `comedy` (0,898).

### 8.5. Calibração das probabilidades

| Situação | Confiança média do modelo |
|---|---|
| Quando **acerta** | 0,928 |
| Quando **erra** | 0,733 |

A confiança é **sistematicamente alta**, mesmo nos erros. Esse é o efeito
previsto da violação da hipótese de independência
([seção 4.7](#47-correlação-entre-as-variáveis)): como `loudness` e
`acousticness`, e também `danceability` e `valence`, são correlacionadas, o
Naive Bayes multiplica evidências redundantes e satura as probabilidades
perto de 0 ou 1.

**Consequência prática:** as probabilidades de `predict_proba` devem ser lidas
como **ordem de preferência entre os gêneros**, não como probabilidades
calibradas. Há um sinal útil — a confiança média cai de 0,928 para 0,733 nos
erros —, mas o valor absoluto é otimista.

A interface da aplicação **declara essa limitação explicitamente** ao usuário.

---

## 9. Salvamento do modelo

Conforme exigido pelo enunciado, o modelo treinado é persistido com
**`joblib`**:

```python
joblib.dump(modelo, "modelo/modelo_naive_bayes.joblib", compress=3)
```

| Arquivo | Conteúdo |
|---|---|
| `modelo/modelo_naive_bayes.joblib` | *Pipeline* completo (discretizador + `CategoricalNB`) |
| `modelo/metadados_modelo.json` | Métricas, features, classes, hiperparâmetros, versões |
| `modelo/exemplos.json` | 30 faixas reais usadas na interface |

**Ponto importante:** o objeto salvo é o ***pipeline* completo**, não apenas o
classificador. O discretizador treinado (com os pontos de corte dos quantis
aprendidos no treino) viaja junto com o modelo. Isso garante que a aplicação
web aplique exatamente a mesma transformação usada no treinamento — eliminando
a principal fonte de erro silencioso entre treino e produção.

O script de treinamento inclui uma **verificação de integridade**: após
salvar, o modelo é recarregado e suas previsões são comparadas com as do
objeto original. A verificação passa com predições idênticas.

---

## 10. A aplicação web

### 10.1. Arquitetura

```
Navegador                     Servidor Flask                 Modelo
---------                     --------------                 ------
index.html  ──formulário──►   POST /prever
aplicacao.js                        │
                                    ├─ valida tipo e intervalo
                                    ├─ monta DataFrame
                                    │                         │
                                    ├────────────────────────► predict()
                                    │                         predict_proba()
                                    │ ◄────────────────────────┘
            ◄────JSON────────  classe + ranking
atualiza a interface
```

### 10.2. Front-end

Construído com **HTML, CSS e JavaScript puros** (sem *frameworks*):

* **Formulário com os 9 campos** correspondentes exatamente às variáveis do
  treinamento — gerados automaticamente a partir da lista `FEATURES` de
  `preparacao.py`, de modo que modelo e formulário nunca ficam dessincronizados;
* Cada campo possui **controle deslizante e campo numérico sincronizados**,
  limitados à faixa válida da variável, com descrição em *tooltip*;
* **Botão “Prever gênero”**, conforme exigido pelo enunciado;
* **Botão “Carregar faixa real da base”**: preenche o formulário com uma música
  verdadeira e, após a previsão, informa se o modelo acertou — recurso pensado
  para a apresentação do trabalho;
* **Resultado** com o gênero previsto, a confiança e o **ranking completo das
  10 classes** com barras de probabilidade;
* Painel **“Sobre o modelo”** com as métricas de avaliação;
* Validação de entrada com mensagens de erro específicas;
* Layout **responsivo** (desktop e celular) e suporte a
  `prefers-reduced-motion`.

### 10.3. Back-end

Desenvolvido em **Flask**:

| Rota | Método | Função |
|---|---|---|
| `/` | GET | Renderiza a página com o formulário |
| `/prever` | POST | Valida a entrada, aplica o modelo, devolve classe e probabilidades |
| `/exemplo` | GET | Devolve uma faixa real da base, opcionalmente filtrada por gênero |
| `/sobre` | GET | Devolve os metadados do modelo em JSON |

Características da implementação:

* O modelo é carregado **uma única vez**, na inicialização do servidor;
* A validação verifica **presença, tipo e intervalo** de cada um dos 9 campos,
  devolvendo HTTP 400 com mensagem específica;
* A rota aceita tanto **JSON** quanto **dados de formulário**;
* Mensagem de erro clara caso o modelo ainda não tenha sido treinado.

### 10.4. Fluxo da aplicação

1. O usuário acessa a aplicação;
2. Preenche os campos do formulário (ou carrega uma faixa real da base);
3. Clica no botão **“Prever”**;
4. O back-end valida os dados e monta o vetor de atributos;
5. O modelo Naive Bayes realiza a previsão;
6. O resultado é exibido com a classe prevista e as probabilidades associadas.

---

## 11. Limitações e trabalhos futuros

### Limitações

1. **Escopo das classes.** O modelo reconhece apenas os 10 gêneros treinados.
   Uma faixa de reggae será forçosamente classificada em uma dessas classes.
2. **Probabilidades não calibradas.** Conforme a
   [seção 8.5](#85-calibração-das-probabilidades), a confiança é
   sistematicamente otimista.
3. **Atributos agregados.** Os indicadores do Spotify descrevem a faixa inteira
   com um único número, perdendo a evolução temporal da música.
4. **Rótulos de catálogo.** O gênero da base é atribuição comercial do Spotify,
   não classificação musicológica.

### Trabalhos futuros

* Aplicar **calibração** (`CalibratedClassifierCV`, Platt scaling) para tornar
  as probabilidades interpretáveis;
* Comparar o Naive Bayes com **Random Forest** e **Gradient Boosting**, que
  capturam interações entre atributos;
* Integrar a **API do Spotify** para que o usuário informe apenas o nome da
  música e os atributos sejam buscados automaticamente;
* Implementar **rejeição de classificação**: quando a confiança for baixa,
  responder "gênero indeterminado" em vez de forçar uma classe.

---

## 12. Conclusão

O trabalho percorreu o ciclo completo de um projeto de *Machine Learning*:

1. **Escolha e análise da base** — Spotify Tracks Dataset, 114.000 faixas,
   caracterizada em origem, dimensões, tipos e distribuição das classes;
2. **Definição do problema** — classificação multiclasse com 10 gêneros,
   fundamentada por experimento controlado e não por conveniência;
3. **Análise exploratória** — estatísticas descritivas, distribuição das
   classes, correlações e poder discriminante, com 10 figuras de apoio;
4. **Seleção justificada das variáveis** — de 15 candidatas para 9, em duas
   etapas medidas por validação cruzada, com registro explícito do que foi
   descartado e por quê;
5. **Pré-processamento documentado** — seis etapas, cada uma com justificativa
   estatística;
6. **Treinamento com Naive Bayes** — três variantes comparadas por validação
   cruzada e hiperparâmetros ajustados por `GridSearchCV`;
7. **Avaliação completa** — acurácia, precisão, revocação, F1-Score e matriz de
   confusão, com análise dos erros;
8. **Salvamento com joblib** — *pipeline* completo, com verificação de
   integridade;
9. **Aplicação web** — front-end em HTML/CSS/JS e back-end em Flask.

### Resultado final

> **Acurácia de 82,78 %** e **F1-Score macro de 0,8251** em um problema
> balanceado de 10 classes, em que o acaso acertaria 10 %, usando apenas
> **9 variáveis de entrada**.

### O que o projeto demonstra sobre estatística aplicada

O aprendizado central não foi a implementação do algoritmo — a `CategoricalNB`
do scikit-learn cabe em duas linhas. Foi perceber que **a análise estatística
dos dados determina as decisões de modelagem**:

* A análise de assimetria revelou que a hipótese de normalidade não se
  sustentava, e trocar `GaussianNB` por uma variante que não a exige elevou o
  F1-macro de **0,526 para 0,808** — sem mudar de algoritmo;
* A análise das classes mostrou que o gargalo estava na **definição do
  problema**, não na modelagem: o mesmo modelo rende 27 % com 114 rótulos
  sobrepostos e 83 % com 10 rótulos bem definidos;
* A análise de correlação indicou que `energy` era redundante, e a eliminação
  retroativa confirmou: **3 das 12 variáveis podiam sair sem perda**, deixando
  o modelo mais simples sem custo de desempenho;
* A mesma análise de correlação antecipou a **super-confiança** das
  probabilidades, confirmada na medição (0,928 de confiança média nos
  acertos e 0,733 nos erros).

Em todos esses casos, a estatística descritiva aplicada **antes** da
modelagem foi o que orientou as escolhas e explicou os resultados obtidos.