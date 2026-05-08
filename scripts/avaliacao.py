import pandas as pd
import json
import os

def salvar_resultados_csv(resultados, pasta='../results'):
    """Salva os resultados em arquivo CSV."""
    os.makedirs(pasta, exist_ok=True)
    caminho = os.path.join(pasta, 'resultados.csv')
    df = pd.DataFrame(resultados)
    df.to_csv(caminho, index=False, encoding='utf-8-sig')
    print(f"Resultados salvos em: {caminho}")
    return caminho

def salvar_resultados_json(resultados, pasta='../results'):
    """Salva os resultados em arquivo JSON."""
    os.makedirs(pasta, exist_ok=True)
    caminho = os.path.join(pasta, 'resultados.json')
    with open(caminho, 'w', encoding='utf-8') as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)
    print(f"Resultados salvos em: {caminho}")
    return caminho

def exibir_tabela_resultados(resultados):
    """Exibe tabela comparativa dos resultados no terminal."""
    df = pd.DataFrame(resultados)
    df = df.sort_values('f1_score', ascending=False)
    
    print("\n" + "="*80)
    print("RESULTADOS COMPARATIVOS")
    print("="*80)
    print(df[[
        'modelo', 'vetorizador', 
        'acuracia', 'precisao', 
        'recall', 'f1_score', 
        'tempo_segundos'
    ]].to_string(index=False))
    print("="*80)
    
    melhor = df.iloc[0]
    print(f"\nMelhor modelo: {melhor['modelo']} + {melhor['vetorizador']}")
    print(f"F1-score: {melhor['f1_score']} | Acurácia: {melhor['acuracia']}")
    
    return df

if __name__ == '__main__':
    # Teste com dados simulados
    resultados_teste = [
        {
            'modelo': 'Naive_Bayes',
            'vetorizador': 'BoW_unigrama',
            'acuracia': 0.8386,
            'precisao': 0.8200,
            'recall': 0.8145,
            'f1_score': 0.8145,
            'tempo_segundos': 27.29
        },
        {
            'modelo': 'Regressao_Logistica',
            'vetorizador': 'BoW_unigrama',
            'acuracia': 0.9657,
            'precisao': 0.9665,
            'recall': 0.9661,
            'f1_score': 0.9661,
            'tempo_segundos': 32.4
        },
        {
            'modelo': 'MLP',
            'vetorizador': 'BoW_unigrama',
            'acuracia': 0.9343,
            'precisao': 0.9370,
            'recall': 0.9365,
            'f1_score': 0.9365,
            'tempo_segundos': 2181.05
        },
    ]
    
    exibir_tabela_resultados(resultados_teste)
    salvar_resultados_csv(resultados_teste)
    salvar_resultados_json(resultados_teste)