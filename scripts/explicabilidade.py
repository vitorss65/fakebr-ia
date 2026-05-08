import numpy as np
import json
import os

def extrair_termos_relevantes(modelo, vetorizador, nome_modelo, top_n=10):
    """
    Extrai os termos mais influentes de cada modelo.
    Retorna dicionário com termos associados a fake e true.
    """
    feature_names = vetorizador.get_feature_names_out()
    termos = {}

    if nome_modelo == 'Regressao_Logistica':
        coefs = modelo.coef_[0]
        idx_fake = np.argsort(coefs)[-top_n:][::-1]
        idx_true = np.argsort(coefs)[:top_n]

        termos['fake'] = [feature_names[i] for i in idx_fake]
        termos['true'] = [feature_names[i] for i in idx_true]

    elif nome_modelo == 'Naive_Bayes':
        log_probs_fake = modelo.feature_log_prob_[1]
        log_probs_true = modelo.feature_log_prob_[0]

        idx_fake = np.argsort(log_probs_fake)[-top_n:][::-1]
        idx_true = np.argsort(log_probs_true)[-top_n:][::-1]

        termos['fake'] = [feature_names[i] for i in idx_fake]
        termos['true'] = [feature_names[i] for i in idx_true]

    elif nome_modelo == 'MLP':
        # MLP tem interpretabilidade limitada
        # Usamos os pesos da primeira camada como aproximação
        pesos = np.abs(modelo.coefs_[0]).mean(axis=1)
        idx_relevantes = np.argsort(pesos)[-top_n:][::-1]

        termos['fake'] = [feature_names[i] for i in idx_relevantes]
        termos['true'] = []
        termos['aviso'] = (
            'MLP tem interpretabilidade limitada. '
            'Termos extraídos são uma aproximação pelos pesos da primeira camada.'
        )

    return termos

def gerar_explicacao_textual(texto, modelo, vetorizador, nome_modelo, classe_predita):
    """
    Gera frase explicativa com base nos termos mais influentes
    presentes no texto analisado.
    """
    feature_names = vetorizador.get_feature_names_out()
    vetor = vetorizador.transform([texto]).toarray()[0]

    if nome_modelo == 'Regressao_Logistica':
        coefs = modelo.coef_[0]
        pesos = vetor * coefs
    elif nome_modelo == 'Naive_Bayes':
        classe_idx = 1 if classe_predita == 1 else 0
        pesos = vetor * modelo.feature_log_prob_[classe_idx]
    else:
        pesos = vetor * np.abs(modelo.coefs_[0]).mean(axis=1)

    idx_top = np.argsort(np.abs(pesos))[-3:][::-1]
    top_termos = [feature_names[i] for i in idx_top if vetor[i] > 0]

    classe_str = 'falsa' if classe_predita == 1 else 'verdadeira'

    if top_termos:
        frase = (
            f"A notícia foi classificada como {classe_str}. "
            f"Os termos que mais influenciaram essa decisão foram: "
            f"{', '.join(top_termos)}."
        )
    else:
        frase = (
            f"A notícia foi classificada como {classe_str}. "
            f"Não foi possível identificar termos determinantes no texto analisado."
        )

    return frase

def salvar_termos_relevantes(termos_por_modelo, pasta='../results'):
    """Salva os termos relevantes de todos os modelos em JSON."""
    os.makedirs(pasta, exist_ok=True)
    caminho = os.path.join(pasta, 'termos_relevantes.json')
    with open(caminho, 'w', encoding='utf-8') as f:
        json.dump(termos_por_modelo, f, ensure_ascii=False, indent=2)
    print(f"Termos relevantes salvos em: {caminho}")
    return caminho