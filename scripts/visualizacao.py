import matplotlib
matplotlib.use('Agg')  
import matplotlib.pyplot as plt
import pandas as pd
import os

def configurar_estilo():
    """Configura o estilo padrão dos gráficos."""
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 11
    plt.rcParams['axes.titlesize'] = 13
    plt.rcParams['axes.labelsize'] = 11

def grafico_metrica(df, metrica, pasta='../results'):
    """Gera gráfico de barras comparativo para uma métrica específica."""
    os.makedirs(pasta, exist_ok=True)
    configurar_estilo()

    df = df.copy()
    df['modelo_vet'] = df['modelo'] + '\n' + df['vetorizador']
    df = df.sort_values(metrica, ascending=False)

    fig, ax = plt.subplots()
    bars = ax.bar(df['modelo_vet'], df[metrica], color='steelblue', edgecolor='white')

    # Adiciona valores em cima das barras
    for bar, val in zip(bars, df[metrica]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f'{val:.4f}',
            ha='center', va='bottom', fontsize=9
        )

    ax.set_title(f'Comparação de {metrica.upper()} entre modelos')
    ax.set_ylabel(metrica.capitalize())
    ax.set_ylim(0, 1.1)
    ax.set_xlabel('Modelo + Vetorizador')
    plt.tight_layout()

    caminho = os.path.join(pasta, f'grafico_{metrica}.png')
    plt.savefig(caminho, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Gráfico salvo: {caminho}")
    return caminho

def grafico_tempo(df, pasta='../results'):
    """Gera gráfico de barras do tempo de treinamento por modelo."""
    os.makedirs(pasta, exist_ok=True)
    configurar_estilo()

    df = df.copy()
    df['modelo_vet'] = df['modelo'] + '\n' + df['vetorizador']
    df = df.sort_values('tempo_segundos', ascending=True)

    fig, ax = plt.subplots()
    bars = ax.barh(df['modelo_vet'], df['tempo_segundos'], color='coral', edgecolor='white')

    for bar, val in zip(bars, df['tempo_segundos']):
        ax.text(
            bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f'{val}s',
            ha='left', va='center', fontsize=9
        )

    ax.set_title('Tempo de treinamento por modelo (segundos)')
    ax.set_xlabel('Tempo (s)')
    plt.tight_layout()

    caminho = os.path.join(pasta, 'grafico_tempo.png')
    plt.savefig(caminho, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Gráfico salvo: {caminho}")
    return caminho

def grafico_termos_relevantes(termos, nome_modelo, pasta='../results'):
    """Gera gráfico com os termos mais associados a fake e true."""
    os.makedirs(pasta, exist_ok=True)
    configurar_estilo()

    if 'aviso' in termos:
        # MLP — só uma lista
        fig, ax = plt.subplots()
        ax.barh(termos['fake'][::-1], range(len(termos['fake'])), color='steelblue')
        ax.set_title(f'Termos relevantes — {nome_modelo} (aproximação)')
        ax.set_xlabel('Relevância relativa')
        plt.tight_layout()
    else:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        ax1.barh(termos['fake'][::-1], range(len(termos['fake'])), color='tomato')
        ax1.set_title('Termos associados a FAKE')
        ax1.set_xlabel('Relevância relativa')

        ax2.barh(termos['true'][::-1], range(len(termos['true'])), color='steelblue')
        ax2.set_title('Termos associados a TRUE')
        ax2.set_xlabel('Relevância relativa')

        plt.suptitle(f'Explicabilidade — {nome_modelo}', fontsize=13)
        plt.tight_layout()

    caminho = os.path.join(pasta, f'grafico_xai_{nome_modelo}.png')
    plt.savefig(caminho, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Gráfico XAI salvo: {caminho}")
    return caminho

def gerar_todos_graficos(df, termos_por_modelo, pasta='../results'):
    """Gera todos os gráficos do projeto."""
    print("\nGerando gráficos...")
    for metrica in ['acuracia', 'precisao', 'recall', 'f1_score']:
        grafico_metrica(df, metrica, pasta)
    grafico_tempo(df, pasta)
    for nome_modelo, termos in termos_por_modelo.items():
        grafico_termos_relevantes(termos, nome_modelo, pasta)
    print("Todos os gráficos gerados.")