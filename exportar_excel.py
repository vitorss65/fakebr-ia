import pandas as pd
import json
from openpyxl import load_workbook
from openpyxl.drawing.image import Image as XLImage
import os

# Carregar resultados
df = pd.read_csv('results/resultados.csv')

# Carregar termos relevantes
with open('results/termos_relevantes.json', 'r', encoding='utf-8') as f:
    termos = json.load(f)

# Formatar termos em dataframe
termos_rows = []
for chave, dados in termos.items():
    termos_rows.append({
        'modelo_vetorizador': chave,
        'termos_fake': ', '.join(dados.get('fake', [])),
        'termos_true': ', '.join(dados.get('true', [])),
        'aviso': dados.get('aviso', '')
    })
df_termos = pd.DataFrame(termos_rows)

# Exportar para Excel com múltiplas abas
caminho = 'results/resultados_fakebr_ia.xlsx'
with pd.ExcelWriter(caminho, engine='openpyxl') as writer:
    df.to_excel(writer, sheet_name='Métricas', index=False)
    df_termos.to_excel(writer, sheet_name='Termos XAI', index=False)

    # Aba para cada gráfico de métrica
    graficos_metricas = [
        'grafico_acuracia.png',
        'grafico_f1_score.png',
        'grafico_precisao.png',
        'grafico_recall.png',
        'grafico_tempo.png',
    ]
    for nome_grafico in graficos_metricas:
        nome_aba = nome_grafico.replace('grafico_', '').replace('.png', '').capitalize()
        pd.DataFrame().to_excel(writer, sheet_name=nome_aba, index=False)

    # Aba para gráficos XAI
    pd.DataFrame().to_excel(writer, sheet_name='XAI', index=False)

# Inserir imagens após criar o arquivo
wb = load_workbook(caminho)

# Inserir gráficos de métricas
graficos_metricas = [
    ('grafico_acuracia.png', 'Acuracia'),
    ('grafico_f1_score.png', 'F1_score'),
    ('grafico_precisao.png', 'Precisao'),
    ('grafico_recall.png', 'Recall'),
    ('grafico_tempo.png', 'Tempo'),
]

for nome_arquivo, nome_aba in graficos_metricas:
    caminho_img = os.path.join('results', nome_arquivo)
    if os.path.exists(caminho_img):
        ws = wb[nome_aba]
        img = XLImage(caminho_img)
        img.width = 700
        img.height = 420
        ws.add_image(img, 'A1')

# Inserir gráficos XAI
ws_xai = wb['XAI']
graficos_xai = [f for f in os.listdir('results') if f.startswith('grafico_xai')]
linha = 1
for i, nome_arquivo in enumerate(graficos_xai):
    caminho_img = os.path.join('results', nome_arquivo)
    img = XLImage(caminho_img)
    img.width = 700
    img.height = 420
    # Posiciona cada gráfico abaixo do anterior (aprox 30 linhas por gráfico)
    celula = f'A{linha}'
    ws_xai.add_image(img, celula)
    linha += 32

wb.save(caminho)
print(f"Planilha com gráficos exportada: {caminho}")