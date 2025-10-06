import cv2
import numpy as np
import os
import mysql.connector
from datetime import datetime
import pandas as pd
import warnings
import time
import random

# --- Bibliotecas do Robô de Coleta ---
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from PIL import Image

# Ignora warnings do Pandas/Sklearn
warnings.simplefilter(action='ignore', category=FutureWarning)

# --- CONFIGURAÇÕES GLOBAIS ---
TEMP_DIR = "dados_coletados"
COORDS_BRAZIL_LIMITS = {
    'lat_min': -33.7, 'lat_max': 5.2,  # Latitude (Extremos do Brasil)
    'lon_min': -73.9, 'lon_max': -34.7 # Longitude (Extremos do Brasil)
}
ZOOM_LEVEL = 18 # Zoom ideal para ver detalhes (árvores)

# --- CONFIGURAÇÃO DE CREDENCIAIS DO BANCO DE DADOS (AJUSTAR SE NECESSÁRIO) ---
config_db = {
    'host': 'localhost',      
    'user': 'root',           
    'password': '5056',       
    'database': 'ecovision_db' 
}


# ==============================================================================
# FUNÇÕES DE INFRAESTRUTURA (Criação de BD)
# ==============================================================================

def inicializar_banco_de_dados():
    """
    Cria as tabelas analises e imagens_ml se elas não existirem, 
    garantindo que a estrutura esteja correta (incluindo indice_densidade_contorno).
    """
    
    # SQL para criar a tabela de features, com a coluna que faltava
    CREATE_TABLE_ANALISES = """
    CREATE TABLE IF NOT EXISTS analises (
        id INT AUTO_INCREMENT PRIMARY KEY,
        nome_arquivo VARCHAR(255) NOT NULL UNIQUE,
        data_analise DATETIME DEFAULT CURRENT_TIMESTAMP,
        arvores_individuais INT NOT NULL,
        florestas_aglomerados INT NOT NULL,
        porcentagem_verde DECIMAL(5, 2) NOT NULL,
        porcentagem_nao_verde DECIMAL(5, 2) NOT NULL,
        resolucao_imagem VARCHAR(50),
        indice_densidade_contorno DECIMAL(10, 2) NOT NULL
    )
    """

    # SQL para criar a tabela manifesto de imagens
    CREATE_TABLE_IMAGENS_ML = """
    CREATE TABLE IF NOT EXISTS imagens_ml (
        id INT AUTO_INCREMENT PRIMARY KEY,
        nome_arquivo VARCHAR(255) UNIQUE NOT NULL,
        caminho_local_ou_url VARCHAR(512),
        largura_pixels INT,
        altura_pixels INT,
        data_upload DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """
    
    conexao = None
    try:
        # Apenas tenta conectar, sem usar 'database' ainda, caso o DB não exista
        conexao = mysql.connector.connect(
            host=config_db['host'],
            user=config_db['user'],
            password=config_db['password']
        )
        cursor = conexao.cursor()

        # 1. Garante que o DB existe
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS {config_db['database']}")
        
        # 2. Conecta ao DB específico
        conexao.database = config_db['database']
        
        # 3. Cria as tabelas necessárias com a estrutura correta
        cursor.execute(CREATE_TABLE_ANALISES)
        cursor.execute(CREATE_TABLE_IMAGENS_ML)
        
        print("[SETUP DB] Banco de dados e tabelas verificados e criados com sucesso.")
        return True

    except mysql.connector.Error as err:
        print(f"[ERRO CRÍTICO DB] Falha ao inicializar o MySQL. Verifique suas credenciais e se o MySQL Server está rodando. Erro: {err}")
        return False
        
    finally:
        if conexao is not None and conexao.is_connected():
            cursor.close()
            conexao.close()


# ==============================================================================
# FUNÇÕES COPIADAS DO ECOVISION-TESTE.PY (PDI e DB)
# ==============================================================================

def safe_find_contours(img, mode, method):
    """Wrapper para lidar com inconsistências de retorno do cv2.findContours."""
    resultado = cv2.findContours(img, mode, method)
    tamanho_retorno = len(resultado)
    if tamanho_retorno not in [2, 3]:
        raise ValueError("cv2.findContours retornou um número inesperado de elementos.")
    return resultado[tamanho_retorno - 2:]

def calcular_metricas_e_contornos(imagem_base, mascara):
    """Calcula contornos e métricas a partir de uma máscara binária."""
    h_img, w_img, _ = imagem_base.shape 
    contornos, _ = safe_find_contours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    arvores_detectadas = 0
    florestas_detectadas = 0
    limite_area_floresta = 8000 
    limite_area_minima = 100    
    
    for contorno in contornos:
        area = cv2.contourArea(contorno)
        if area > (h_img * w_img * 0.95): continue 
        if area > limite_area_floresta:
            florestas_detectadas += 1
        elif area > limite_area_minima:
            arvores_detectadas += 1

    total_pixels_verdes = cv2.countNonZero(mascara)
    total_pixels_imagem = h_img * w_img
    
    porcentagem_verde = (total_pixels_verdes / total_pixels_imagem) * 100
    porcentagem_nao_verde = 100.0 - porcentagem_verde

    total_contornos_detectados = arvores_detectadas + florestas_detectadas
    if total_contornos_detectados > 0:
        indice_densidade = total_pixels_verdes / total_contornos_detectados
    else:
        indice_densidade = 0.0

    return arvores_detectadas, florestas_detectadas, porcentagem_verde, porcentagem_nao_verde, indice_densidade

def analisar_cobertura_ecovision_sem_display(caminho_completo_imagem):
    """Processa a imagem para detecção inicial de vegetação (PDI) sem exibir a GUI."""
    
    imagem_original = cv2.imread(caminho_completo_imagem)
    
    if imagem_original is None:
        raise FileNotFoundError(f"Não foi possível carregar a imagem em {caminho_completo_imagem}")
        
    altura_original, largura_original, _ = imagem_original.shape 

    # Para fins de PDI, redimensionamos para um tamanho padrão (800 de largura)
    largura_display = 800 
    altura_display = int(altura_original * (largura_display / largura_original))
    imagem_redimensionada = cv2.resize(imagem_original, (largura_display, altura_display))
    
    # --- Lógica de Processamento de Imagem (K-Means + NDVI Simulado) ---
    imagem_hsv = cv2.cvtColor(imagem_redimensionada, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(imagem_hsv) 
    clahe = cv2.createCLAHE(clipLimit=8.0, tileGridSize=(8, 8)) 
    v_equalizado = clahe.apply(v) 
    imagem_final_contraste = cv2.cvtColor(cv2.merge([h, s, v_equalizado]), cv2.COLOR_HSV2BGR)

    pixels = np.float32(imagem_final_contraste.reshape((-1, 3)))
    criterio = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, rotulos, centros = cv2.kmeans(pixels, 3, None, criterio, 10, cv2.KMEANS_RANDOM_CENTERS)
    centros = np.uint8(centros)
    imagem_segmentada = centros[rotulos.flatten()].reshape(imagem_final_contraste.shape)

    b, g, r = cv2.split(imagem_segmentada) 
    denominador = (g.astype(float) + r.astype(float))
    denominador[denominador == 0] = 0.001
    ndvi = (g.astype(float) - r.astype(float)) / denominador
    ndvi_normalizado = np.uint8((ndvi + 1) * 127.5) 

    _, mascara_ndvi = cv2.threshold(ndvi_normalizado, 130, 255, cv2.THRESH_BINARY)
    kernel_limpeza = np.ones((5, 5), np.uint8) 
    mascara_final = cv2.morphologyEx(mascara_ndvi, cv2.MORPH_OPEN, kernel_limpeza, iterations=2) 
    mascara_final = cv2.morphologyEx(mascara_final, cv2.MORPH_CLOSE, kernel_limpeza, iterations=2) 
    mascara_final[0:2, :] = 0; mascara_final[-2:, :] = 0; mascara_final[:, 0:2] = 0; mascara_final[:, -2:] = 0

    # Cálculo final das features
    arvores, florestas, p_verde, p_nao_verde, indice_densidade = \
        calcular_metricas_e_contornos(imagem_redimensionada.copy(), mascara_final.copy())

    # Retorna PDI metrics, features e a resolução original
    return arvores, florestas, p_verde, p_nao_verde, largura_original, altura_original, indice_densidade

def salvar_analise_mysql(nome_arquivo, caminho_completo, arvores, florestas, p_verde, p_nao_verde, largura_img, altura_img, indice_densidade):
    """Salva os resultados da análise (PDI e Feature Engineering) no MySQL."""
    
    conexao = None
    try:
        # Conecta usando a configuração global (que agora já sabemos que o DB existe)
        conexao = mysql.connector.connect(**config_db)
        cursor = conexao.cursor()

        # Insere a imagem no manifesto
        query_img = """
        INSERT IGNORE INTO imagens_ml 
        (nome_arquivo, caminho_local_ou_url, largura_pixels, altura_pixels) 
        VALUES (%s, %s, %s, %s)
        """
        dados_img = (nome_arquivo, caminho_completo, largura_img, altura_img)
        cursor.execute(query_img, dados_img)
        
        # Insere os dados da análise (rótulo) - 7 valores
        query_analise = """
        INSERT INTO analises 
        (nome_arquivo, arvores_individuais, florestas_aglomerados, porcentagem_verde, porcentagem_nao_verde, resolucao_imagem, indice_densidade_contorno) 
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        """
        
        dados_analise = (
            nome_arquivo, arvores, florestas, round(p_verde, 2), 
            round(p_nao_verde, 2), f"{largura_img}x{altura_img}", round(indice_densidade, 2)
        )

        cursor.execute(query_analise, dados_analise)
        conexao.commit() 
        
        print(f"[BD SUCESSO] Análise de '{nome_arquivo}' salva no MySQL.")
        return True

    except mysql.connector.Error as err:
        print(f"[ERRO SQL] Falha ao salvar no MySQL. Verifique a estrutura da tabela. Erro: {err}")
        return False
        
    finally:
        if conexao is not None and conexao.is_connected():
            cursor.close()
            conexao.close()


# ==============================================================================
# FUNÇÕES DE AUTOMAÇÃO E COORDENADAS
# ==============================================================================

def gerar_coordenada_aleatoria():
    """Gera um par de Lat/Lon aleatório dentro dos limites definidos."""
    lat = random.uniform(COORDS_BRAZIL_LIMITS['lat_min'], COORDS_BRAZIL_LIMITS['lat_max'])
    lon = random.uniform(COORDS_BRAZIL_LIMITS['lon_min'], COORDS_BRAZIL_LIMITS['lon_max'])
    return lat, lon

def capturar_e_processar_imagem(driver, lat, lon):
    """
    Usa o Selenium para capturar a imagem e chama as funções PDI/DB.
    """
    
    coordenada_str = f"{lat:.5f},{lon:.5f}"
    # Atenção: Este URL do Google Maps funciona para forçar a visualização de satélite e zoom
    url = f"https://www.google.com/maps/@{coordenada_str},{ZOOM_LEVEL}z/data=!3m1!1e3" 
    nome_arquivo_temp = os.path.join(TEMP_DIR, f"captura_{lat:.5f}_{lon:.5f}.png")
    
    print(f"\n--- AMOSTRA ---")
    print(f"[ROBÔ] Coordenada gerada: Lat={lat:.5f}, Lon={lon:.5f}")
    print(f"[ROBÔ] Acessando URL: {url}")
    driver.get(url)

    try:
        # 1. Espera o mapa carregar: Esperamos pelo elemento de mapa principal
        WebDriverWait(driver, 20).until(
            EC.presence_of_element_located((By.ID, "app-container"))
        )
        # Opcional: Esperar um pouco mais para a renderização da imagem de satélite
        time.sleep(3) 

        # 2. Tira o Screenshot
        screenshot_path = os.path.join(TEMP_DIR, "full_screenshot.png")
        driver.save_screenshot(screenshot_path)
        
        # 3. Corta o screenshot para focar apenas na área do mapa
        map_element = driver.find_element(By.ID, "app-container")
        
        # Usa PIL para abrir e cortar a imagem
        img = Image.open(screenshot_path)
        
        # Coordenadas de corte (baseado no elemento do mapa)
        left = map_element.location['x']
        top = map_element.location['y']
        right = map_element.location['x'] + map_element.size['width']
        bottom = map_element.location['y'] + map_element.size['height']
        
        img_cropped = img.crop((left, top, right, bottom))
        img_cropped.save(nome_arquivo_temp)
        
        os.remove(screenshot_path) # Limpa o screenshot completo
        
        print(f"[ROBÔ] Captura salva como: {nome_arquivo_temp}")
        
        # 4. Processamento PDI e Salvamento no BD
        arvores, florestas, p_verde, p_nao_verde, largura, altura, indice_densidade = \
            analisar_cobertura_ecovision_sem_display(nome_arquivo_temp)
            
        print(f"[PDI SUCESSO] Features extraídas. Verde: {p_verde:.2f}%, Densidade: {indice_densidade:.2f}")

        salvar_analise_mysql(
            nome_arquivo=f"mapa_{lat:.5f}_{lon:.5f}.png",
            caminho_completo=nome_arquivo_temp,
            arvores=arvores, florestas=florestas, 
            p_verde=p_verde, p_nao_verde=p_nao_verde, 
            largura_img=largura, altura_img=altura, 
            indice_densidade=indice_densidade
        )
        
    except Exception as e:
        print(f"[ERRO ROBÔ] Falha na captura ou processamento desta coordenada. Erro: {e}")
        # Tenta deletar o arquivo temporário se existir
        if os.path.exists(nome_arquivo_temp):
             os.remove(nome_arquivo_temp)

# ==============================================================================
# MAIN
# ==============================================================================

if __name__ == '__main__':
    
    # 1. SETUP DE DIRETÓRIOS E BANCO DE DADOS
    if not os.path.exists(TEMP_DIR):
        os.makedirs(TEMP_DIR)
        
    if not inicializar_banco_de_dados():
        print("[AVISO] O robô não pode prosseguir sem uma conexão válida com o MySQL.")
        exit()

    num_amostras = input("Quantas amostras você deseja coletar? (Recomendado: 50+): ")
    try:
        num_amostras = int(num_amostras)
    except ValueError:
        print("Entrada inválida. Usando 10 amostras como padrão.")
        num_amostras = 10

    print(f"\n[INICIANDO] Robô de Coleta de Dados Automatizada para {num_amostras} amostras...")

    driver = None
    try:
        # Configura o driver do Chrome
        service = Service(ChromeDriverManager().install())
        driver = webdriver.Chrome(service=service)
        driver.set_window_size(1200, 900) # Tamanho da janela para melhor captura
        
        for i in range(1, num_amostras + 1):
            print(f"\n--- INICIANDO AMOSTRA {i}/{num_amostras} ---")
            lat, lon = gerar_coordenada_aleatoria()
            
            capturar_e_processar_imagem(driver, lat, lon)
            
            # Pausa aleatória para não sobrecarregar o Google Maps e parecer mais "humano"
            time.sleep(random.uniform(5, 10)) 

    except Exception as e:
        print(f"\n[ERRO CRÍTICO GERAL] O robô falhou. {e}")
        
    finally:
        if driver:
            print("[FINALIZADO] Encerrando o navegador...")
            driver.quit()

    print("\n[SUCESSO] Coleta e processamento de dados concluídos.")
    print("Próximo passo: Execute o script de treinamento (ecovisionml.py) novamente para que o modelo aprenda com os novos dados.")