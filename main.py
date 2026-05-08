import os
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

from scripts.preprocessamento import carregar_corpus, preprocessar
from scripts.vetorizacao import criar_vetorizadores
from scripts.treinamento import criar_modelos, treinar_com_validacao_cruzada, salvar_modelo
from scripts.avaliacao import salvar_resultados_csv, salvar_resultados_json, exibir_tabela_resultados
from scripts.explicabilidade import extrair_termos_relevantes, salvar_termos_relevantes
from scripts.visualizacao import gerar_todos_graficos

# ============================================================
# CONFIGURAÇÕES
# ============================================================
CAMINHO_CORPUS = 'data/pre-processed.csv'
PASTA_RESULTADOS = 'results'
PASTA_MODELOS = 'models'

# ============================================================
# 1. CARREGAR E PRÉ-PROCESSAR DADOS
# ============================================================
print("\n[1/5] Carregando e pré-processando dados...")
X, y = carregar_corpus(CAMINHO_CORPUS)
X = preprocessar(X)

# Divisão treino/teste para salvar modelos finais
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ============================================================
# 2. TREINAMENTO E AVALIAÇÃO COM VALIDAÇÃO CRUZADA
# ============================================================
print("\n[2/5] Treinando e avaliando modelos...")
modelos = criar_modelos()
vetorizadores = criar_vetorizadores()
resultados = []

for nome_vet, vet in vetorizadores.items():
    for nome_mod, mod in modelos.items():
        print(f"\n  → {nome_mod} + {nome_vet}")
        pipeline = Pipeline([
            ('vetorizador', vet),
            ('modelo', mod)
        ])
        resultado = treinar_com_validacao_cruzada(pipeline, X, y)
        resultado['modelo'] = nome_mod
        resultado['vetorizador'] = nome_vet
        resultados.append(resultado)
        print(f"     F1={resultado['f1_score']} | "
              f"Acurácia={resultado['acuracia']} | "
              f"Tempo={resultado['tempo_segundos']}s")

# ============================================================
# 3. SALVAR RESULTADOS
# ============================================================
print("\n[3/5] Salvando resultados...")
df_resultados = exibir_tabela_resultados(resultados)
salvar_resultados_csv(resultados, PASTA_RESULTADOS)
salvar_resultados_json(resultados, PASTA_RESULTADOS)

# ============================================================
# 4. EXPLICABILIDADE (XAI)
# ============================================================
print("\n[4/5] Gerando explicabilidade (XAI)...")
termos_por_modelo = {}

for nome_vet, vet in vetorizadores.items():
    for nome_mod, mod in modelos.items():
        # Treinar modelo final no conjunto completo de treino
        vet_ajustado = criar_vetorizadores()[nome_vet]
        X_treino_vec = vet_ajustado.fit_transform(X_treino)
        mod.fit(X_treino_vec, y_treino)

        # Extrair termos relevantes
        chave = f"{nome_mod}_{nome_vet}"
        termos = extrair_termos_relevantes(mod, vet_ajustado, nome_mod)
        termos_por_modelo[chave] = termos

        # Salvar modelo
        tamanho = salvar_modelo(mod, chave, PASTA_MODELOS)
        resultados_idx = next(
            i for i, r in enumerate(resultados)
            if r['modelo'] == nome_mod and r['vetorizador'] == nome_vet
        )
        resultados[resultados_idx]['tamanho_kb'] = tamanho

        print(f"  → XAI gerada: {chave}")

salvar_termos_relevantes(termos_por_modelo, PASTA_RESULTADOS)

# ============================================================
# 5. GERAR GRÁFICOS
# ============================================================
print("\n[5/5] Gerando gráficos...")
gerar_todos_graficos(df_resultados, termos_por_modelo, PASTA_RESULTADOS)

# Salvar resultados finais com tamanho dos modelos
salvar_resultados_csv(resultados, PASTA_RESULTADOS)
salvar_resultados_json(resultados, PASTA_RESULTADOS)

print("\n✓ Projeto concluído. Resultados em:", os.path.abspath(PASTA_RESULTADOS))