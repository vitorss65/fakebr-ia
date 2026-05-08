import pandas as pd
import re
import nltk
import spacy

nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords

# Carregar modelo de português do spaCy
nlp = spacy.load('pt_core_news_sm')
stop_words = set(stopwords.words('portuguese'))

def carregar_corpus(caminho_csv):
    """Carrega o corpus Fake.Br e retorna X e y."""
    df = pd.read_csv(caminho_csv)
    X = df['preprocessed_news']
    y = (df['label'] == 'fake').astype(int)  # fake=1, true=0
    print(f"Corpus carregado: {len(X)} amostras")
    print(f"Distribuição: {y.value_counts().to_dict()}")
    return X, y

def limpar_texto(texto):
    """Remove pontuação, acentos e normaliza o texto."""
    texto = texto.lower()
    texto = re.sub(r'[^a-z\s]', '', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    return texto

def remover_stopwords(texto):
    """Remove stopwords em português."""
    tokens = texto.split()
    tokens = [t for t in tokens if t not in stop_words]
    return ' '.join(tokens)

def lematizar(texto):
    """Aplica lematização usando spaCy."""
    doc = nlp(texto)
    tokens = [token.lemma_ for token in doc if not token.is_stop]
    return ' '.join(tokens)

def preprocessar(X, lematizar_texto=False):
    """Pipeline completo de pré-processamento."""
    print("Iniciando pré-processamento...")
    X = X.apply(limpar_texto)
    X = X.apply(remover_stopwords)
    if lematizar_texto:
        print("Aplicando lematização (pode demorar)...")
        X = X.apply(lematizar)
    print("Pré-processamento concluído.")
    return X

if __name__ == '__main__':
    X, y = carregar_corpus('../data/pre-processed.csv')
    X_proc = preprocessar(X)
    print(X_proc.head())