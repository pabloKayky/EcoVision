import mysql.connector
import pandas as pd
from sklearn.cluster import KMeans       # NOVO MODELO ML
from sklearn.preprocessing import StandardScaler # NOVO: Para normalizar os dados
import joblib
import warnings
import numpy as np

# Ignorar avisos futuros do scikit-learn
warnings.simplefilter(action='ignore', category=FutureWarning)

# --- 1. Configuração do Banco de Dados ---
config_db = {
    'host': 'localhost',      
    'user': 'root',           
    'password': '5056',       
    'database': 'ecovision_db' 
}

# O modelo agora salva o K-Means e o Scaler
MODEL_FILENAME = 'modelo_ecovision_kmeans.pkl' # Renomeamos o arquivo para melhor clareza

def treinar_e_salvar_modelo_nao_supervisionado():
    """
    Busca dados no MySQL, treina um modelo K-Means (não supervisionado) e o salva.
    """
    print("[INFO] Conectando ao banco de dados...")
    conexao = None
    try:
        conexao = mysql.connector.connect(**config_db)
        
        # --- 2. Busca de Dados (Apenas as features de contexto) ---
        query = """
        SELECT 
            a.arvores_individuais, 
            a.florestas_aglomerados, 
            (i.largura_pixels * i.altura_pixels) AS area_total,
            a.indice_densidade_contorno 
        FROM analises a
        JOIN imagens_ml i ON a.nome_arquivo = i.nome_arquivo
        """
        
        df = pd.read_sql(query, conexao)
        
        if df.empty or len(df) < 5:
            print(f"[AVISO TREINO] Apenas {len(df)} amostras de dados encontradas. São necessárias no mínimo 5 para o K-Means.")
            print("[AVISO TREINO] Por favor, salve mais análises no sistema GUI antes de rodar este script.")
            return

        df = df.dropna()
        
        print(f"[INFO] {len(df)} amostras de dados válidas encontradas.")

        # --- 3. Preparação e Padronização dos Dados ---
        features = ['arvores_individuais', 'florestas_aglomerados', 'area_total', 'indice_densidade_contorno']
        X = df[features]
        
        # Padroniza os dados, crucial para K-Means
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # --- 4. Treinamento do Modelo K-Means ---
        K = 3 # Definimos 3 grupos de contexto: ex: Urbano, Misto, Rural
        modelo_kmeans = KMeans(n_clusters=K, random_state=42, n_init=10) 
        modelo_kmeans.fit(X_scaled)
        
        print(f"[INFO] Treinamento K-Means concluído com {K} clusters.")

        # --- 5. Salvamento do Modelo e do Scaler ---
        # Salva o modelo K-Means E o scaler, pois ambos são necessários para a previsão no GUI
        joblib.dump((modelo_kmeans, scaler), MODEL_FILENAME)
        print(f"[SUCESSO] Modelo K-Means e Scaler salvos em '{MODEL_FILENAME}'.")
        
        # Opcional: Mostrar os centros dos clusters para interpretação
        cluster_centers = scaler.inverse_transform(modelo_kmeans.cluster_centers_)
        print("\nCentros dos Clusters (Média das Features por Contexto):")
        centers_df = pd.DataFrame(cluster_centers, columns=features)
        centers_df['Cluster ID'] = centers_df.index
        print(centers_df)

    except mysql.connector.Error as err:
        print(f"[ERRO SQL] Falha na conexão ou query. Certifique-se de que o MySQL está ativo. Erro: {err}")
    except Exception as e:
        print(f"[ERRO CRÍTICO] Falha no treinamento: {e}")
    finally:
        if conexao and conexao.is_connected():
            conexao.close()
            print("[INFO] Conexão com o BD encerrada.")

if __name__ == '__main__':
    treinar_e_salvar_modelo_nao_supervisionado()