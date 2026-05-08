import matplotlib
matplotlib.use('Agg')
import json
import pandas as pd
from scripts.visualizacao import gerar_todos_graficos

# Carregar resultados salvos
with open('results/resultados.json', 'r', encoding='utf-8') as f:
    resultados = json.load(f)

with open('results/termos_relevantes.json', 'r', encoding='utf-8') as f:
    termos_por_modelo = json.load(f)

df_resultados = pd.DataFrame(resultados)
gerar_todos_graficos(df_resultados, termos_por_modelo, 'results')

print("Gráficos gerados com sucesso!")