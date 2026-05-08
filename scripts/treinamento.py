from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
import pickle
import os
import time

def criar_modelos():
    """Retorna dicionário com os modelos configurados."""
    modelos = {
        'Naive_Bayes': MultinomialNB(),
        'Regressao_Logistica': LogisticRegression(
            max_iter=1000,
            random_state=42
        ),
        'MLP': MLPClassifier(
            hidden_layer_sizes=(100,),
            max_iter=300,
            random_state=42
        ),
    }
    return modelos

def treinar_com_validacao_cruzada(pipeline, X, y, n_splits=10):
    """
    Executa validação cruzada estratificada e retorna métricas.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scoring = ['accuracy', 'precision', 'recall', 'f1']
    
    inicio = time.time()
    scores = cross_validate(pipeline, X, y, cv=skf, scoring=scoring)
    tempo = round(time.time() - inicio, 2)
    
    resultado = {
        'acuracia': round(scores['test_accuracy'].mean(), 4),
        'precisao': round(scores['test_precision'].mean(), 4),
        'recall': round(scores['test_recall'].mean(), 4),
        'f1_score': round(scores['test_f1'].mean(), 4),
        'tempo_segundos': tempo,
    }
    
    return resultado

def salvar_modelo(modelo, nome, pasta='../models'):
    """Salva o modelo treinado em disco."""
    os.makedirs(pasta, exist_ok=True)
    caminho = os.path.join(pasta, f'{nome}.pkl')
    with open(caminho, 'wb') as f:
        pickle.dump(modelo, f)
    tamanho = round(os.path.getsize(caminho) / 1024, 2)
    print(f"Modelo salvo: {caminho} ({tamanho} KB)")
    return tamanho

def carregar_modelo(nome, pasta='../models'):
    """Carrega um modelo salvo em disco."""
    caminho = os.path.join(pasta, f'{nome}.pkl')
    with open(caminho, 'rb') as f:
        modelo = pickle.load(f)
    return modelo

if __name__ == '__main__':
    from preprocessamento import carregar_corpus, preprocessar
    from vetorizacao import criar_vetorizadores
    from sklearn.pipeline import Pipeline

    X, y = carregar_corpus('../data/pre-processed.csv')
    X = preprocessar(X)

    modelos = criar_modelos()
    vetorizadores = criar_vetorizadores()

    for nome_vet, vet in vetorizadores.items():
        for nome_mod, mod in modelos.items():
            print(f"\nTreinando: {nome_mod} + {nome_vet}")
            pipeline = Pipeline([
                ('vetorizador', vet),
                ('modelo', mod)
            ])
            resultado = treinar_com_validacao_cruzada(pipeline, X, y)
            print(resultado)