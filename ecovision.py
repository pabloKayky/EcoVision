import cv2 
import numpy as np 
import os 
import tkinter as tk 
from tkinter import filedialog, messagebox, ttk 
from PIL import Image, ImageTk 

# ==============================================================================
# FUNÇÃO CENTRAL: O CÉREBRO DA ANÁLISE DE IMAGEM (LÓGICA DO BACK-END)
# ==============================================================================

def analisar_cobertura_ecovision(caminho_completo_imagem):
    """
    Processa a imagem para detectar, contar e classificar (Árvore Isolada vs. Floresta/Hectare)
    a vegetação com alta precisão, usando contornos para visualização.
    """
    
    print(f"\n[INFO] Iniciando análise para: {caminho_completo_imagem}")
    
    # --------------------------------------------------------------------------
    # 1. LEITURA E PREPARAÇÃO DA IMAGEM
    # --------------------------------------------------------------------------
    imagem_original = cv2.imread(caminho_completo_imagem)
    
    if imagem_original is None:
        raise FileNotFoundError("Não foi possível carregar a imagem. Verifique o caminho/formato.")

    largura = 800
    altura = int(imagem_original.shape[0] * (largura / imagem_original.shape[1]))
    imagem_redimensionada = cv2.resize(imagem_original, (largura, altura))
    
    imagem_com_contornos = imagem_redimensionada.copy()
    
    # --------------------------------------------------------------------------
    # 2. PRÉ-PROCESSAMENTO AVANÇADO: CLAHE (Ajuste de Contraste Local)
    # --------------------------------------------------------------------------
    imagem_hsv = cv2.cvtColor(imagem_redimensionada, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(imagem_hsv) 

    # CALIBRAÇÃO: clipLimit=8.0 (Maior correção de contraste)
    clahe = cv2.createCLAHE(clipLimit=8.0, tileGridSize=(8, 8)) 
    v_equalizado = clahe.apply(v) 

    imagem_hsv_equalizada = cv2.merge([h, s, v_equalizado])
    imagem_final_contraste = cv2.cvtColor(imagem_hsv_equalizada, cv2.COLOR_HSV2BGR)
    
    # --------------------------------------------------------------------------
    # 3. SEGMENTAÇÃO POR K-MEANS (Agrupamento de Cores)
    # --------------------------------------------------------------------------
    pixels = imagem_final_contraste.reshape((-1, 3))
    pixels = np.float32(pixels)

    criterio = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    k = 3 
    
    _, rotulos, centros = cv2.kmeans(pixels, k, None, criterio, 10, cv2.KMEANS_RANDOM_CENTERS)
    
    centros = np.uint8(centros)
    imagem_segmentada = centros[rotulos.flatten()]
    imagem_segmentada = imagem_segmentada.reshape(imagem_final_contraste.shape)

    # --------------------------------------------------------------------------
    # 4. NDVI SIMULADO (Índice de Vegetação)
    # --------------------------------------------------------------------------
    b, g, r = cv2.split(imagem_segmentada) 
    
    denominador = (g.astype(float) + r.astype(float))
    denominador[denominador == 0] = 0.001
    
    ndvi = (g.astype(float) - r.astype(float)) / denominador
    
    ndvi_normalizado = np.uint8((ndvi + 1) * 127.5) 
    
    # --------------------------------------------------------------------------
    # 5. MÁSCARA BINÁRIA E REFINAMENTO MORFOLÓGICO
    # --------------------------------------------------------------------------
    
    # CALIBRAÇÃO: Limiar NDVI 140
    _, mascara_ndvi = cv2.threshold(ndvi_normalizado, 140, 255, cv2.THRESH_BINARY)
    
    kernel_limpeza = np.ones((5, 5), np.uint8) 
    
    mascara_final = cv2.morphologyEx(mascara_ndvi, cv2.MORPH_OPEN, kernel_limpeza, iterations=2) 
    mascara_final = cv2.morphologyEx(mascara_final, cv2.MORPH_CLOSE, kernel_limpeza, iterations=2) 

    # --------------------------------------------------------------------------
    # 7. DETECÇÃO E CLASSIFICAÇÃO DE CONTORNOS (Contagem e Diferenciação)
    # --------------------------------------------------------------------------
    contornos, _ = cv2.findContours(mascara_final, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    arvores_detectadas = 0
    florestas_detectadas = 0
    
    # Limiares de área
    limite_area_floresta = 8000 
    limite_area_minima = 100    

    for contorno in contornos:
        area = cv2.contourArea(contorno)
        
        if area > limite_area_floresta:
            # CLASSIFICAÇÃO: FLORESTA / GRANDE AGLOMERADO (Contorno AZUL)
            # Desenha o contorno exato da área de floresta
            cv2.drawContours(imagem_com_contornos, [contorno], -1, (255, 0, 0), 3) # Cor azul (BGR) e espessura 3
            
            # Adiciona o texto "FLORESTA" (ainda usando boundingRect para posicionar)
            x, y, w, h = cv2.boundingRect(contorno)
            cv2.putText(imagem_com_contornos, "FLORESTA", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            florestas_detectadas += 1
            
        elif area > limite_area_minima:
            # CLASSIFICAÇÃO: ÁRVORE INDIVIDUAL (Contorno VERDE)
            # Desenha o contorno exato da área da árvore
            cv2.drawContours(imagem_com_contornos, [contorno], -1, (0, 255, 0), 2) # Cor verde (BGR) e espessura 2
            
            # Adiciona o texto "ARVORE"
            x, y, w, h = cv2.boundingRect(contorno)
            cv2.putText(imagem_com_contornos, "ARVORE", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            arvores_detectadas += 1

    # --------------------------------------------------------------------------
    # 8. CÁLCULO DA PORCENTAGEM DE COBERTURA
    # --------------------------------------------------------------------------
    total_pixels_verdes = cv2.countNonZero(mascara_final)
    total_pixels_imagem = imagem_redimensionada.shape[0] * imagem_redimensionada.shape[1]
    
    porcentagem_verde = (total_pixels_verdes / total_pixels_imagem) * 100
    porcentagem_nao_verde = 100.0 - porcentagem_verde

    return imagem_com_contornos, arvores_detectadas, florestas_detectadas, porcentagem_verde, porcentagem_nao_verde


# ==============================================================================
# CLASSE DA INTERFACE GRÁFICA (GUI - FRONT-END)
# ==============================================================================

class EcoVisionApp:
    """Gerencia a janela do aplicativo, botões e exibição de resultados."""
    def __init__(self, master):
        self.master = master
        master.title("EcoVision - Monitoramento Ambiental (GUI Desktop)")
        
        self.file_path = None 
        self.photo = None     
        
        # Configuração de Estilos e Frames para a GUI
        style = ttk.Style()
        style.configure('TFrame', background='#f0f0f0')
        style.configure('TButton', font=('Arial', 10), padding=10)
        style.configure('TLabel', font=('Arial', 12))

        # Estrutura da Janela
        self.frame_top = ttk.Frame(master, padding="10")
        self.frame_top.pack(fill='x')
        
        self.frame_results = ttk.Frame(master, padding="10")
        self.frame_results.pack(fill='x')
        
        self.frame_image = ttk.Frame(master, padding="10", relief=tk.RIDGE)
        self.frame_image.pack(fill='both', expand=True)
        
        # Componentes Top (Botões de Ação)
        self.btn_select = ttk.Button(self.frame_top, text="1. Selecionar Imagem (JPG/PNG)", command=self.select_image)
        self.btn_select.pack(side='left', padx=10)
        
        self.btn_analyze = ttk.Button(self.frame_top, text="2. Analisar Imagem", command=self.run_analysis, state=tk.DISABLED)
        self.btn_analyze.pack(side='left', padx=10)
        
        # Labels para Resultados
        self.lbl_file = ttk.Label(self.frame_results, text="Arquivo: N/A", font=('Arial', 10, 'bold'))
        self.lbl_file.pack(pady=5)

        self.lbl_arvores = ttk.Label(self.frame_results, text="Árvores Individuais: 0")
        self.lbl_florestas = ttk.Label(self.frame_results, text="Florestas/Aglomerados: 0")
        self.lbl_cobertura = ttk.Label(self.frame_results, text="Cobertura Vegetal: 0.00%")
        self.lbl_nao_verde = ttk.Label(self.frame_results, text="Área Não-Vegetal: 0.00%")
        
        self.lbl_arvores.pack(pady=2, padx=20, side='left')
        self.lbl_florestas.pack(pady=2, padx=20, side='left')
        self.lbl_cobertura.pack(pady=2, padx=20, side='left')
        self.lbl_nao_verde.pack(pady=2, padx=20, side='left')
        
        # Componente de Imagem
        self.lbl_image = ttk.Label(self.frame_image, text="Área de Visualização da Imagem", background='lightgray')
        self.lbl_image.pack(fill='both', expand=True)

    def select_image(self):
        """Abre o diálogo de seleção de arquivo, permitindo ao usuário escolher a imagem."""
        self.file_path = filedialog.askopenfilename(
            defaultextension=".png",
            filetypes=[("Image Files", "*.png;*.jpg;*.jpeg")]
        )
        if self.file_path:
            self.lbl_file.config(text=f"Arquivo: ...{os.path.basename(self.file_path)}")
            self.btn_analyze.config(state=tk.NORMAL) 
            self.display_image(self.file_path, processed=False) 
        else:
            self.btn_analyze.config(state=tk.DISABLED)

    def display_image(self, path_or_array, processed=False):
        """Exibe a imagem na área de visualização, garantindo que o tamanho seja ajustado."""
        try:
            if processed:
                img = cv2.cvtColor(path_or_array, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(img)
            else:
                img = Image.open(path_or_array)
                
            # Lógica de redimensionamento para caber na janela
            max_w = 700 
            w_percent = (max_w/float(img.size[0]))
            hsize = int((float(img.size[1])*float(w_percent)))
            
            if img.size[0] > max_w:
                img = img.resize((max_w, hsize), Image.Resampling.LANCZOS)
            
            self.photo = ImageTk.PhotoImage(img)
            self.lbl_image.config(image=self.photo, text="")
            self.lbl_image.image = self.photo 
            
        except Exception as e:
            self.lbl_image.config(text=f"Erro ao exibir imagem: {e}")

    def run_analysis(self):
        """Executa a análise de PDI e atualiza a interface com os resultados."""
        if not self.file_path:
            messagebox.showerror("Erro", "Por favor, selecione um arquivo primeiro.")
            return

        try:
            # 1. Executa a análise de PDI
            imagem_processada_array, arvores, florestas, porcentagem_verde, porcentagem_nao_verde = \
                analisar_cobertura_ecovision(self.file_path)

            # 2. Atualiza os resultados numéricos na tela
            self.lbl_arvores.config(text=f"Árvores Individuais: {arvores}")
            self.lbl_florestas.config(text=f"Florestas/Aglomerados: {florestas}")
            self.lbl_cobertura.config(text=f"Cobertura Vegetal: {porcentagem_verde:.2f}%")
            self.lbl_nao_verde.config(text=f"Área Não-Vegetal: {porcentagem_nao_verde:.2f}%")
            
            # 3. Exibe a imagem final, com os contornos de detecção
            self.display_image(imagem_processada_array, processed=True)
            
            messagebox.showinfo("Sucesso", "Análise EcoVision concluída com sucesso!")

        except Exception as e:
            # Tratamento de erros
            messagebox.showerror("Erro no Processamento", str(e))
            print(f"[ERRO CRÍTICO] {e}")


# ==============================================================================
# INICIALIZAÇÃO DO APLICATIVO
# ==============================================================================
if __name__ == '__main__':
    root = tk.Tk()
    root.geometry("1100x750") 
    app = EcoVisionApp(root)
    root.mainloop()