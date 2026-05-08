from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

def criar_vetorizadores():
    """Retorna dicionário com os vetorizadores configurados."""
    vetorizadores = {
        'BoW_unigrama': CountVectorizer(
            ngram_range=(1, 1),
            max_features=50000
        ),
        'TF-IDF_unigrama': TfidfVectorizer(
            ngram_range=(1, 1),
            max_features=50000
        ),
    }
    return vetorizadores

def vetorizar(X_treino, X_teste, vetorizador):
    """
    Ajusta o vetorizador no treino e transforma treino e teste.
    Retorna X_treino vetorizado, X_teste vetorizado e o vetorizador ajustado.
    """
    X_treino_vec = vetorizador.fit_transform(X_treino)
    X_teste_vec = vetorizador.transform(X_teste)
    
    print(f"Vocabulário: {len(vetorizador.get_feature_names_out())} termos")
    print(f"Shape treino: {X_treino_vec.shape}")
    print(f"Shape teste: {X_teste_vec.shape}")
    
    return X_treino_vec, X_teste_vec, vetorizador

if __name__ == '__main__':
    from preprocessamento import carregar_corpus, preprocessar
    from sklearn.model_selection import train_test_split

    X, y = carregar_corpus('../data/pre-processed.csv')
    X = preprocessar(X)
    
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    vetorizadores = criar_vetorizadores()
    for nome, vet in vetorizadores.items():
        print(f"\nVetorizador: {nome}")
        vetorizar(X_treino, X_teste, vet)