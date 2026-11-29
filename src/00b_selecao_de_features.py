"""
00b_selecao_de_features.py
==========================
Experimentos que fundamentam a selecao das variaveis preditoras.

A analise exploratoria mostra que todas as 12 variaveis candidatas sao
estatisticamente significativas (ANOVA, p < 0,001). Este script responde a
duas perguntas complementares.

PARTE 1 - Incluir mais variaveis melhoraria o modelo?
Sao comparados quatro conjuntos de features, com o mesmo algoritmo:

  (A) apenas os 10 atributos acusticos continuos;
  (B) conjunto A + variaveis musicais categoricas (key, mode, time_signature);
  (C) conjunto A + explicit + popularity  -> as 12 candidatas;
  (D) todas as variaveis disponiveis.

Cada conjunto e avaliado com as duas variantes relevantes do Naive Bayes,
para verificar se a conclusao se mantem independentemente da formulacao.

PARTE 2 - Quais das 12 candidatas sao realmente necessarias?
Eliminacao retroativa (backward elimination): a cada passo, remove-se a
variavel cuja ausencia produz o MAIOR F1-macro (a que menos faz falta), ate
restar uma. Avaliacao feita apenas no conjunto de treinamento, para que o
conjunto de teste nao participe da escolha. Resultado: 9 variaveis adotadas.

Execucao:
    python src/00b_selecao_de_features.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, PowerTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent))

from preparacao import (  # noqa: E402
    ALVO,
    DIR_RESULTADOS,
    FEATURES_CANDIDATAS,
    PROPORCAO_TESTE,
    SEMENTE,
    carregar_base_completa,
    garantir_diretorios,
    preparar_dados,
)

warnings.filterwarnings("ignore")

ACUSTICAS = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "duration_ms",
]

CONJUNTOS = {
    "(A) apenas atributos acusticos": ACUSTICAS,
    "(B) A + key, mode, time_signature": ACUSTICAS + ["key", "mode", "time_signature"],
    "(C) A + explicit, popularity [12 candidatas]": ACUSTICAS + ["explicit", "popularity"],
    "(D) todas as variaveis disponiveis": ACUSTICAS + ["explicit", "popularity",
                                                       "key", "mode", "time_signature"],
}


def modelo_categorico() -> Pipeline:
    return Pipeline([
        ("discretizar", KBinsDiscretizer(n_bins=24, encode="ordinal",
                                         strategy="quantile")),
        ("nb", CategoricalNB(alpha=0.1)),
    ])


MODELOS = {
    "Yeo-Johnson + GaussianNB": Pipeline([
        ("transformar", PowerTransformer(method="yeo-johnson", standardize=True)),
        ("nb", GaussianNB()),
    ]),
    "Discretizacao + CategoricalNB": modelo_categorico(),
}


# ---------------------------------------------------------------------------
# Parte 1 - comparacao de conjuntos
# ---------------------------------------------------------------------------

def comparar_conjuntos(df: pd.DataFrame, cv) -> None:
    print("\n" + "=" * 78)
    print("PARTE 1 - COMPARACAO DE CONJUNTOS DE VARIAVEIS")
    print("Validacao cruzada estratificada (5 folds), metrica: F1-macro")
    print("=" * 78 + "\n")

    y = df[ALVO]
    linhas = []
    for nome_conj, feats in CONJUNTOS.items():
        registro = {"conjunto": nome_conj, "n_features": len(feats)}
        saida = [f"{nome_conj:<44} ({len(feats):>2} features)"]
        for nome_mdl, mdl in MODELOS.items():
            pontos = cross_val_score(mdl, df[feats], y, cv=cv,
                                     scoring="f1_macro", n_jobs=-1)
            registro[nome_mdl] = round(pontos.mean(), 4)
            saida.append(f"    {nome_mdl:<32} F1-macro = {pontos.mean():.4f}")
        linhas.append(registro)
        print("\n".join(saida) + "\n")

    pd.DataFrame(linhas).to_csv(DIR_RESULTADOS / "selecao_de_features.csv",
                                index=False)

    print("-" * 78)
    print(
        "1) 'explicit' e 'popularity' (A -> C) produzem o unico ganho expressivo\n"
        "   (0,7299 -> 0,8138 no modelo adotado).\n"
        "2) 'key', 'mode' e 'time_signature' (C -> D) NAO trazem ganho util\n"
        "   (+0,0006, dentro da variacao entre folds) e foram excluidas.\n"
        "   Resultado da parte 1: 12 variaveis candidatas."
    )


# ---------------------------------------------------------------------------
# Parte 2 - eliminacao retroativa
# ---------------------------------------------------------------------------

def eliminacao_retroativa(df: pd.DataFrame, cv) -> None:
    print("\n" + "=" * 78)
    print("PARTE 2 - ELIMINACAO RETROATIVA (12 -> 1 variavel)")
    print("Apenas conjunto de treinamento; validacao cruzada de 5 folds")
    print("=" * 78 + "\n")

    X, y = df[FEATURES_CANDIDATAS], df[ALVO]
    X_tr, _, y_tr, _ = train_test_split(
        X, y, test_size=PROPORCAO_TESTE, random_state=SEMENTE, stratify=y)

    def avaliar(colunas):
        notas = cross_val_score(modelo_categorico(), X_tr[colunas], y_tr,
                                cv=cv, scoring="f1_macro", n_jobs=-1)
        return notas.mean(), notas.std()

    atuais = list(FEATURES_CANDIDATAS)
    media, _ = avaliar(atuais)
    print(f"{len(atuais):>2} variaveis   F1-macro = {media:.4f}")

    while len(atuais) > 1:
        _, removida = max(
            (avaliar([c for c in atuais if c != f])[0], f) for f in atuais)
        atuais.remove(removida)
        media, desvio = avaliar(atuais)
        print(f"{len(atuais):>2} variaveis   F1-macro = {media:.4f} "
              f"(+/- {desvio:.4f})   removida: {removida}")

    print("-" * 78)
    print(
        "De 12 ate 9 variaveis o F1-macro nao cai (~0,81); a partir de 8 comeca\n"
        "a perda. Foram removidas energy (redundante com loudness e\n"
        "acousticness), liveness e explicit (sinal ja contido em speechiness e\n"
        "popularity). Decisao por PARCIMONIA: 9 variaveis no modelo final."
    )


def main() -> None:
    garantir_diretorios()
    df = preparar_dados(carregar_base_completa(), verbose=False)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
    comparar_conjuntos(df, cv)
    eliminacao_retroativa(df, cv)


if __name__ == "__main__":
    main()