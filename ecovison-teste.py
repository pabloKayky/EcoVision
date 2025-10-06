# Importação de Bibliotecas
import cv2                        
import numpy as np                
import os                         
import tkinter as tk              
from tkinter import filedialog, messagebox, ttk 
from PIL import Image, ImageTk    
import mysql.connector            
import joblib                     
import pandas as pd               
import warnings                   
from datetime import datetime     

# Ignora warnings do Pandas/Sklearn
warnings.simplefilter(action='ignore', category=FutureWarning)

# ---
## FUNÇÃO DE COMPATIBILIDADE CV2 
# ---

def safe_find_contours(img, mode, method):
    """
    Função wrapper para cv2.findContours que usa fatiamento (slicing) para lidar 
    com as inconsistências de retorno (2 ou 3 valores) entre versões do OpenCV.
    Garante que sempre retornará apenas (contornos, hierarquia).
    """
    resultado = cv2.findContours(img, mode, method)
    
    tamanho_retorno = len(resultado)

    # DEBUG CRÍTICO: Se o retorno não for 2 ou 3, algo está fundamentalmente errado.
    if tamanho_retorno != 2 and tamanho_retorno != 3:
        print(f"[ERRO CRÍTICO DEBUG] cv2.findContours retornou {tamanho_retorno} elementos. Versão CV2: {cv2.__version__}")
        raise ValueError(f"cv2.findContours retornou um número inesperado de elementos ({tamanho_retorno}).")
    
    # Solução Robusta: Pega os dois últimos elementos
    contornos, hierarquia = resultado[tamanho_retorno - 2:]
        
    return contornos, hierarquia


# ---
## FUNÇÃO DE PERSISTÊNCIA: SALVAR NO BANCO DE DADOS (MySQL)
# ---

def salvar_analise_mysql(nome_arquivo, caminho_completo, arvores, florestas, p_verde, p_nao_verde, largura_img, altura_img, indice_densidade):
    """
    Salva os resultados da análise (PDI ou ML) no MySQL, incluindo o novo índice de densidade.
    """
    
    # CONFIGURAÇÃO DE CREDENCIAIS DO BANCO DE DADOS (AJUSTAR SE NECESSÁRIO)
    config_db = {
        'host': 'localhost',      
        'user': 'root',           
        'password': '5056',       
        'database': 'ecovision_db' 
    }
    
    conexao = None
    try:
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
        
        # Insere os dados da análise (rótulo)
        query_analise = """
        INSERT INTO analises 
        (nome_arquivo, arvores_individuais, florestas_aglomerados, porcentagem_verde, porcentagem_nao_verde, resolucao_imagem, indice_densidade_contorno) 
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        """
        
        dados_analise = (
            nome_arquivo,
            arvores,               
            florestas,             
            round(p_verde, 2),        
            round(p_nao_verde, 2),    
            f"{largura_img}x{altura_img}",
            round(indice_densidade, 2) # NOVO VALOR
        )

        cursor.execute(query_analise, dados_analise)
        conexao.commit() 
        
        print(f"[INFO BD] Análise de '{nome_arquivo}' salva com sucesso.")
        return True

    except mysql.connector.Error as err:
        print(f"[ERRO SQL] Falha ao salvar a análise no MySQL. Certifique-se de que o BD está configurado. Erro: {err}")
        return False
        
    finally:
        if conexao is not None and conexao.is_connected():
            cursor.close()
            conexao.close()


# ---
## FUNÇÃO DE PDI: RECALCULAR CONTORNOS E MÉTRICAS
# ---

def calcular_metricas_e_contornos(imagem_base, mascara):
    """
    Calcula contornos e métricas a partir de uma máscara binária, incluindo o Índice de Densidade.
    """
    
    h_img, w_img, _ = imagem_base.shape 
    
    # Chama a função de compatibilidade para obter contornos
    contornos, _ = safe_find_contours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    arvores_detectadas = 0
    florestas_detectadas = 0
    limite_area_floresta = 8000 
    limite_area_minima = 100    

    for contorno in contornos:
        area = cv2.contourArea(contorno)
        
        if area > (h_img * w_img * 0.95): continue 

        if area > limite_area_floresta:
            cv2.drawContours(imagem_base, [contorno], -1, (255, 0, 0), 3) # Azul
            x, y, w, h = cv2.boundingRect(contorno)
            cv2.putText(imagem_base, "FLORESTA", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            florestas_detectadas += 1
            
        elif area > limite_area_minima:
            cv2.drawContours(imagem_base, [contorno], -1, (0, 255, 0), 2) # Verde
            x, y, w, h = cv2.boundingRect(contorno)
            cv2.putText(imagem_base, "ARVORE", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            arvores_detectadas += 1

    total_pixels_verdes = cv2.countNonZero(mascara)
    total_pixels_imagem = h_img * w_img
    
    porcentagem_verde = (total_pixels_verdes / total_pixels_imagem) * 100
    porcentagem_nao_verde = 100.0 - porcentagem_verde

    # CÁLCULO DO NOVO ÍNDICE DE DENSIDADE DE CONTORNO
    total_contornos_detectados = arvores_detectadas + florestas_detectadas
    if total_contornos_detectados > 0:
        # Área verde / número de objetos
        indice_densidade = total_pixels_verdes / total_contornos_detectados
    else:
        indice_densidade = 0.0

    return imagem_base, arvores_detectadas, florestas_detectadas, porcentagem_verde, porcentagem_nao_verde, indice_densidade


# ---
## FUNÇÃO DE PDI: ANÁLISE INICIAL
# ---

def analisar_cobertura_ecovision(caminho_completo_imagem):
    """Processa a imagem para detecção inicial de vegetação (PDI)."""
    
    imagem_original = cv2.imread(caminho_completo_imagem)
    
    if imagem_original is None:
        raise FileNotFoundError("Não foi possível carregar a imagem. Verifique o caminho/formato.")
        
    altura_original, largura_original, _ = imagem_original.shape 

    largura_display = 800 
    altura_display = int(altura_original * (largura_display / largura_original))
    imagem_redimensionada = cv2.resize(imagem_original, (largura_display, altura_display))
    
    # Pré-processamento e Segmentação (CLAHE, HSV, K-Means, NDVI Simulado)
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

    # Máscara Binária e Refinamento
    _, mascara_ndvi = cv2.threshold(ndvi_normalizado, 130, 255, cv2.THRESH_BINARY)
    kernel_limpeza = np.ones((5, 5), np.uint8) 
    mascara_final = cv2.morphologyEx(mascara_ndvi, cv2.MORPH_OPEN, kernel_limpeza, iterations=2) 
    mascara_final = cv2.morphologyEx(mascara_final, cv2.MORPH_CLOSE, kernel_limpeza, iterations=2) 
    
    mascara_final[0:2, :] = 0; mascara_final[-2:, :] = 0; mascara_final[:, 0:2] = 0; mascara_final[:, -2:] = 0

    # Cálculo Inicial e Contornos, incluindo o Índice de Densidade
    imagem_com_contornos, arvores_detectadas, florestas_detectadas, porcentagem_verde, porcentagem_nao_verde, indice_densidade = \
        calcular_metricas_e_contornos(imagem_redimensionada.copy(), mascara_final.copy())

    # Retorna PDI metrics e a resolução original
    return imagem_com_contornos, mascara_final, arvores_detectadas, florestas_detectadas, porcentagem_verde, porcentagem_nao_verde, largura_original, altura_original, indice_densidade


# ---
## CLASSE DA INTERFACE GRÁFICA (GUI - TKINTER)
# ---

class EcoVisionApp:
    
    def __init__(self, master):
        """Inicializa a aplicação e seus componentes."""
        self.master = master
        master.title("EcoVision - Monitoramento Ambiental (GUI Desktop)")
        
        self.file_path = None     
        self.photo = None         
        self.modelo_ml = self.carregar_modelo_ml() 

        # Variáveis de estado
        self.mascara_pdi = None
        self.largura_original = 0
        self.altura_original = 0
        self.area_total = 0
        self.current_analysis_data = {} 

        # Variáveis de controle para campos editáveis
        self.arvores_var = tk.StringVar(value="0")
        self.florestas_var = tk.StringVar(value="0")
        self.densidade_var = tk.StringVar(value="0.00") # Novo campo para exibir o índice

        # Configuração de Estilos
        style = ttk.Style()
        style.configure('TFrame', background='#f0f0f0')
        style.configure('Legend.TLabel', font=('Arial', 9, 'bold'))

        # --- Estrutura de Frames (Containers) ---
        self.frame_top = ttk.Frame(master, padding="10")
        self.frame_top.pack(fill='x')
        
        self.frame_results = ttk.Frame(master, padding="10")
        self.frame_results.pack(fill='x')
        
        self.frame_legend = ttk.Frame(master, padding="5", relief=tk.GROOVE) 
        self.frame_legend.pack(fill='x', padx=10, pady=5)
        
        self.frame_image = ttk.Frame(master, padding="10", relief=tk.RIDGE)
        self.frame_image.pack(fill='both', expand=True)
        
        # --- Botões de Ação ---
        self.btn_select = ttk.Button(self.frame_top, text="1. Selecionar Imagem", command=self.select_image)
        self.btn_select.pack(side='left', padx=5)
        
        self.btn_analyze = ttk.Button(self.frame_top, text="2. Analisar Imagem (PDI/ML)", command=self.run_analysis, state=tk.DISABLED)
        self.btn_analyze.pack(side='left', padx=5)
        
        self.btn_save_results = ttk.Button(self.frame_top, text="3. Salvar Análise no BD", command=self.save_analysis_to_db, state=tk.DISABLED)
        self.btn_save_results.pack(side='left', padx=15)
        
        # --- Labels e Entradas de Resultado ---
        self.lbl_file = ttk.Label(self.frame_results, text="Arquivo: N/A", font=('Arial', 10, 'bold'))
        self.lbl_file.pack(pady=5)

        ttk.Label(self.frame_results, text="Árvores Individuais:").pack(pady=2, padx=10, side='left')
        self.entry_arvores = ttk.Entry(self.frame_results, textvariable=self.arvores_var, width=5, state='readonly') 
        self.entry_arvores.pack(pady=2, padx=5, side='left')

        ttk.Label(self.frame_results, text="Florestas/Aglomerados:").pack(pady=2, padx=10, side='left')
        self.entry_florestas = ttk.Entry(self.frame_results, textvariable=self.florestas_var, width=5, state='readonly') 
        self.entry_florestas.pack(pady=2, padx=5, side='left')

        ttk.Label(self.frame_results, text="Índice Densidade:").pack(pady=2, padx=10, side='left')
        self.entry_densidade = ttk.Entry(self.frame_results, textvariable=self.densidade_var, width=8, state='readonly')
        self.entry_densidade.pack(pady=2, padx=5, side='left')
        
        self.lbl_cobertura = ttk.Label(self.frame_results, text="Cobertura Vegetal: 0.00%", font=('Arial', 10, 'bold'))
        self.lbl_cobertura.pack(pady=2, padx=10, side='left')
        
        self.lbl_nao_verde = ttk.Label(self.frame_results, text="Área Não-Vegetal: 0.00%", font=('Arial', 10, 'bold'))
        self.lbl_nao_verde.pack(pady=2, padx=10, side='left')

        # --- Legenda de Cores ---
        ttk.Label(self.frame_legend, text="Legenda dos Contornos:", style='Legend.TLabel').pack(side='left', padx=5)
        self.create_legend_item(self.frame_legend, color='green', text='Árvore Individual (PDI)').pack(side='left', padx=10)
        self.create_legend_item(self.frame_legend, color='blue', text='Aglomerado/Floresta (PDI)').pack(side='left', padx=10)
        
        # Canvas
        self.canvas_image = tk.Canvas(self.master, bg='lightgray')
        self.canvas_image.pack(fill='both', expand=True)
        
    # ----------------------------------------------------------------------
    # Métodos Auxiliares e ML
    # ----------------------------------------------------------------------

    def create_legend_item(self, parent_frame, color, text):
        """Cria um pequeno quadrado colorida e o texto da legenda."""
        frame = ttk.Frame(parent_frame)
        color_canvas = tk.Canvas(frame, width=15, height=15, bg=color, highlightthickness=1, highlightbackground='gray')
        color_canvas.pack(side='left', padx=3)
        ttk.Label(frame, text=text).pack(side='left')
        return frame

    def carregar_modelo_ml(self):
        """Carrega o modelo de regressão treinado."""
        caminho_modelo = 'modelo_ecovision_regressao.pkl'
        try:
            return joblib.load(caminho_modelo)
        except FileNotFoundError:
            print(f"[AVISO ML] Modelo '{caminho_modelo}' não encontrado. Rodar script de treino antes.")
            return None
        except Exception as e:
            print(f"[ERRO ML] Falha ao carregar o modelo: {e}")
            return None

    # ----------------------------------------------------------------------
    # Métodos de Persistência
    # ----------------------------------------------------------------------

    def save_analysis_to_db(self):
        """Salva os resultados atuais (PDI ou ML) no Banco de Dados."""
        if not self.current_analysis_data:
            messagebox.showerror("Erro", "Execute a Análise PDI/ML (2) primeiro.")
            return
            
        dados = self.current_analysis_data
        
        if not messagebox.askyesno("Confirmar Salvamento", "Salvar os resultados da análise no Banco de Dados?"):
            return

        salvo_com_sucesso = salvar_analise_mysql(
            nome_arquivo=os.path.basename(self.file_path),
            caminho_completo=self.file_path, 
            arvores=dados['arvores'],       
            florestas=dados['florestas'],   
            p_verde=dados['p_verde'],  
            p_nao_verde=dados['p_nao_verde'],
            largura_img=self.largura_original,
            altura_img=self.altura_original,
            indice_densidade=dados['indice_densidade'] # NOVO VALOR
        )

        if salvo_com_sucesso:
            messagebox.showinfo("Sucesso", "Análise salva no Banco de Dados!")
            self.btn_save_results.config(state=tk.DISABLED)
        else:
            messagebox.showwarning("Aviso BD", "Falha ao salvar a análise no Banco de Dados.")


    # ----------------------------------------------------------------------
    # Métodos de Visualização e Controle da GUI
    # ----------------------------------------------------------------------

    def display_image(self, path_or_array, processed=False):
        """Exibe a imagem no canvas, ajustando o tamanho."""
        try:
            self.canvas_image.delete("all")
            
            if processed:
                img = cv2.cvtColor(path_or_array, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(img)
            else:
                img = Image.open(path_or_array)
                
            max_w = 800 
            w_percent = (max_w/float(img.size[0]))
            hsize = int((float(img.size[1])*float(w_percent)))
            
            if img.size[0] > max_w:
                img = img.resize((max_w, hsize), Image.Resampling.LANCZOS)
            
            self.photo = ImageTk.PhotoImage(img)
            
            canvas_w = self.canvas_image.winfo_width()
            canvas_h = self.canvas_image.winfo_height()
            x = (canvas_w - img.width) // 2
            y = (canvas_h - img.height) // 2

            self.canvas_image.config(width=img.width, height=img.height)
            self.canvas_image.create_image(x, y, image=self.photo, anchor='nw', tags="current_image")
            self.canvas_image.image = self.photo 

        except Exception as e:
            messagebox.showerror("Erro de Exibição", str(e))

    def select_image(self):
        """Abre o diálogo para selecionar um arquivo de imagem."""
        self.file_path = filedialog.askopenfilename(
            defaultextension=".png",
            filetypes=[("Image Files", "*.png;*.jpg;*.jpeg")]
        )
        if self.file_path:
            self.lbl_file.config(text=f"Arquivo: ...{os.path.basename(self.file_path)}")
            self.btn_analyze.config(state=tk.NORMAL) 
            self.btn_save_results.config(state=tk.DISABLED)
            
            # Carrega a imagem para pegar a área total para a Previsão ML inicial
            img_cv = cv2.imread(self.file_path)
            if img_cv is not None:
                self.altura_original, self.largura_original, _ = img_cv.shape
                self.area_total = self.largura_original * self.altura_original
            
            self.display_image(self.file_path, processed=False) 
            self._reset_labels()
        else:
            self.btn_analyze.config(state=tk.DISABLED)
            self._reset_labels()

    def _reset_labels(self):
        self.lbl_cobertura.config(text="Cobertura Vegetal: 0.00%")
        self.lbl_nao_verde.config(text="Área Não-Vegetal: 0.00%")
        self.arvores_var.set("0")
        self.florestas_var.set("0")
        self.densidade_var.set("0.00")

    def run_analysis(self):
        """Executa a análise de PDI e, se possível, a previsão ML."""
        if not self.file_path:
            messagebox.showerror("Erro", "Selecione um arquivo.")
            return

        try:
            # 1. Executa a análise PDI para obter os contornos e as features
            imagem_processada_array, self.mascara_pdi, arvores_pdi, florestas_pdi, porcentagem_verde_pdi, porcentagem_nao_verde_pdi, self.largura_original, self.altura_original, indice_densidade = \
                analisar_cobertura_ecovision(self.file_path)

            # 2. Inicializa os resultados com os dados PDI (fallback)
            final_p_verde = porcentagem_verde_pdi
            final_p_nao_verde = porcentagem_nao_verde_pdi
            label_prefix = "(PDI)"
            
            # 3. Se o modelo ML estiver carregado, faça a previsão
            if self.modelo_ml:
                try:
                    # Incluindo a nova feature no DataFrame de previsão
                    X_features = pd.DataFrame(
                        [[arvores_pdi, florestas_pdi, self.area_total, indice_densidade]], 
                        columns=['arvores_individuais', 'florestas_aglomerados', 'area_total', 'indice_densidade_contorno']
                    )
                    
                    # Previsão
                    previsao_verde = self.modelo_ml.predict(X_features)[0]
                    
                    # Garantir que a porcentagem esteja entre 0 e 100
                    final_p_verde = np.clip(previsao_verde, 0, 100)
                    final_p_nao_verde = 100.0 - final_p_verde
                    label_prefix = "(ML)"
                    
                    print(f"[INFO ML] Previsão ML (Verde): {final_p_verde:.2f}%")
                    
                except Exception as ml_err:
                    print(f"[ERRO ML] Falha ao executar previsão. Usando dados PDI. Verifique se o treino incluiu a nova feature. Erro: {ml_err}")


            # 4. Atualiza os campos de resultado
            self.arvores_var.set(str(arvores_pdi))
            self.florestas_var.set(str(florestas_pdi))
            self.densidade_var.set(f"{indice_densidade:.2f}") # Exibe o novo índice
            self.lbl_cobertura.config(text=f"Cobertura Vegetal {label_prefix}: {final_p_verde:.2f}%", foreground='green')
            self.lbl_nao_verde.config(text=f"Área Não-Vegetal {label_prefix}: {final_p_nao_verde:.2f}%", foreground='red')
            
            # 5. Armazena os dados finais (ML ou PDI) para o salvamento
            self.current_analysis_data = {
                'arvores': arvores_pdi,
                'florestas': florestas_pdi,
                'p_verde': final_p_verde,
                'p_nao_verde': final_p_nao_verde,
                'indice_densidade': indice_densidade # NOVO VALOR SALVO
            }

            # 6. Exibe a imagem processada (Contornos PDI)
            self.display_image(imagem_processada_array, processed=True)
            
            # 7. Habilita o botão de salvar
            self.btn_save_results.config(state=tk.NORMAL)
            messagebox.showinfo("Sucesso", f"Análise concluída {label_prefix}. Clique em 'Salvar Análise no BD'.")

        except Exception as e:
            messagebox.showerror("Erro no Processamento", str(e))
            print(f"[ERRO CRÍTICO PDI/ML] {e}")
            self._reset_labels()
            self.btn_save_results.config(state=tk.DISABLED)


# ==============================================================================
# INICIALIZAÇÃO DO APLICATIVO
# ==============================================================================
if __name__ == '__main__':
    root = tk.Tk()
    root.geometry("1100x750") 
    app = EcoVisionApp(root)
    root.mainloop()