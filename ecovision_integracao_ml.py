import pickle
import numpy as np
import random
from sklearn.preprocessing import StandardScaler
from datetime import datetime

# --- VARIÁVEIS GLOBAIS PARA O MODELO ---
MODELO_KMEANS = None
SCALER_ML = None

# ==============================================================================
# 1. FUNÇÕES DE CARREGAMENTO E CLASSIFICAÇÃO ML
# ==============================================================================

def carregar_modelo_ml(caminho_modelo='modelo_ecovision_kmeans.pkl', caminho_scaler='scaler_ecovision.pkl'):
    """Carrega o modelo K-Means treinado e o scaler salvos no disco."""
    global MODELO_KMEANS, SCALER_ML
    try:
        # Carrega o modelo de agrupamento (K-Means)
        with open(caminho_modelo, 'rb') as file:
            MODELO_KMEANS = pickle.load(file)
        
        # Carrega o Scaler (regra de normalização)
        with open(caminho_scaler, 'rb') as file:
            SCALER_ML = pickle.load(file)
            
        print("----------------------------------------------------------")
        print("[ML SUCESSO] Modelo K-Means e Scaler carregados com sucesso.")
        print("----------------------------------------------------------")
        return True
    
    except FileNotFoundError:
        print("\n[ERRO CRÍTICO ML] Arquivo do modelo ou scaler não encontrado.")
        print(">>> A CLASSIFICAÇÃO ML NÃO PODE SER EXECUTADA! <<<")
        print("Certifique-se de ter executado o script 'ecovisionml.py' primeiro na mesma pasta.")
        return False
    except Exception as e:
        print(f"\n[ERRO CRÍTICO ML] Falha ao carregar modelo. {e}")
        return False

def classificar_ecossistema(arvores, florestas, p_verde, indice_densidade):
    """Classifica as features PDI usando o modelo K-Means treinado."""
    
    if MODELO_KMEANS is None or SCALER_ML is None:
        return "NÃO CLASSIFICADO (Modelo ML Indisponível)"

    # 1. Agrupa as 4 features na ORDEM CORRETA do treinamento
    # Ordem: (arvores_individuais, florestas_aglomerados, porcentagem_verde, indice_densidade_contorno)
    features_brutas = np.array([[arvores, florestas, p_verde, indice_densidade]])

    # 2. ESCALA os dados (mesma transformação aplicada no treinamento)
    features_escaladas = SCALER_ML.transform(features_brutas)

    # 3. PREDIÇÃO (O K-Means retorna o ID do cluster)
    cluster_id = MODELO_KMEANS.predict(features_escaladas)[0]
    
    # 4. TRADUÇÃO do ID do Cluster para o nome do Contexto
    
    # IMPORTANTE: Você deve ajustar este mapeamento (0, 1, 2) após 
    # rodar o ecovisionml.py e entender quais clusters correspondem a quais tipos.
    
    if cluster_id == 0:
        return f"ID {cluster_id}: Contexto 0 (Baixa Densidade Vegetal/Urbano)"
    elif cluster_id == 1:
        return f"ID {cluster_id}: Contexto 1 (Média Densidade/Misto)"
    elif cluster_id == 2:
        return f"ID {cluster_id}: Contexto 2 (Alta Densidade Vegetal/Florestal)"
    else:
        return f"Cluster ID: {cluster_id} (Padrão Inesperado)"


# ==============================================================================
# 2. FUNÇÃO QUE SIMULA O FLUXO COMPLETO (PDI + ML) - Isto estaria no seu "Analisar Imagem"
# ==============================================================================

def analisar_imagem_final(caminho_imagem):
    """Simula o fluxo que ocorre ao clicar em 'Analisar Imagem' no seu GUI."""
    
    print(f"\n[ANÁLISE INICIADA] Imagem: {caminho_imagem}")
    
    # --- SIMULAÇÃO DE PROCESSAMENTO PDI ---
    # Na sua GUI, esta parte seria o retorno da função 'analisar_cobertura_ecovision_sem_display'
    
    # Valores simulados:
    arvores = random.randint(5, 100)
    florestas = random.randint(0, 5)
    p_verde = random.uniform(5.0, 50.0) 
    indice_densidade = random.uniform(10.0, 500.0)
    
    # Ajuste para simular um cenário Florestal/Denso
    if 'floresta' in caminho_imagem.lower():
        arvores = random.randint(80, 200)
        florestas = random.randint(5, 15)
        p_verde = random.uniform(50.0, 95.0) 
        indice_densidade = random.uniform(500.0, 1500.0)


    print(f"[PDI CALCULADO] Arvores: {arvores}, Florestas: {florestas}, %Verde: {p_verde:.2f}, Densidade: {indice_densidade:.2f}")

    # ------------------------------------------------------------------
    #  3. INTEGRAÇÃO ML: AQUI OCORRE A CLASSIFICAÇÃO
    # ------------------------------------------------------------------
    
    resultado_classificacao = classificar_ecossistema(
        arvores, florestas, p_verde, indice_densidade
    )
    
    # ------------------------------------------------------------------
    
    print("----------------------------------------------------------")
    print(f"[RESULTADO FINAL] Classificação do Ecossistema: {resultado_classificacao}")
    print("----------------------------------------------------------")


# ==============================================================================
# EXECUÇÃO PRINCIPAL
# ==============================================================================

if __name__ == '__main__':
    
    # Tenta carregar o modelo e o scaler antes de qualquer análise
    if not carregar_modelo_ml():
        exit() # Sai se os arquivos .pkl não forem encontrados

    print("\n--- TESTANDO A INTEGRAÇÃO COM AMOSTRAS SIMULADAS ---")
    
    # 1. Simulação de uma imagem Urbana/Baixa Densidade
    analisar_imagem_final("imagem_urbana_001.png")
    
    # 2. Simulação de uma imagem Mista/Média Densidade
    analisar_imagem_final("imagem_mista_002.png")
    
    # 3. Simulação de uma imagem Florestal/Alta Densidade
    analisar_imagem_final("imagem_floresta_003.png")

    print("\n[FIM DOS TESTES] A integração ML está completa. O 'resultado_classificacao' pode ser exibido na sua GUI.")