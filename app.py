import streamlit as st
import mediapipe as mp
import cv2
import numpy as np
from PIL import Image

# Configuração da Página
st.set_page_config(page_title="Tony HandX", page_icon="🖐️", layout="centered")

# Estilo Futurista
st.markdown("""
    <style>
    .title {
        text-align: center;
        font-size: 40px;
        color: #00FFAA;
        font-family: 'Courier New', monospace;
    }
    </style>
    """, unsafe_allow_html=True)

st.markdown('<div class="title">🖐️ TONY HAND-X</div>', unsafe_allow_html=True)
st.write("### O Raio-X Digital das suas mãos")

# --- CONFIGURAÇÃO DO MEDIAPIPE (O Cérebro) ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Função de Processamento com Precisão Cirúrgica
def processar_mao(image_input):
    # Converter PIL Image para Numpy Array
    image_np = np.array(image_input)
    
    # O MediaPipe e o OpenCV trabalham com cores diferentes, precisamos ajustar
    # O Streamlit manda RGB, o OpenCV usa BGR.
    # Mas aqui vamos manter RGB para o MediaPipe
    
    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.5) as hands:
        
        results = hands.process(image_np)
        
        # Criar uma cópia para desenhar o esqueleto em cima
        annotated_image = image_np.copy()
        
        detected = False
        
        if results.multi_hand_landmarks:
            detected = True
            for hand_landmarks in results.multi_hand_landmarks:
                # Desenhar o esqueleto (conexoes e pontos)
                mp_drawing.draw_landmarks(
                    annotated_image,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style())
        
        return annotated_image, detected

# --- INTERFACE ---
option = st.radio("Selecione o Modo:", ["Upload de Foto", "Webcam (Beta)"])

if option == "Upload de Foto":
    uploaded_file = st.file_uploader("Tire uma foto da sua mão ou suba um arquivo:", type=["jpg", "png", "jpeg"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        
        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Imagem Original", use_column_width=True)
            
        with st.spinner("O Tony está mapeando seus ossos digitais..."):
            result_img, detected = processar_mao(image)
            
            with col2:
                st.image(result_img, caption="Esqueleto Detectado", use_column_width=True)
                
            if detected:
                st.success("Mão detectada com sucesso! Estrutura óssea mapeada.")
            else:
                st.warning("Não encontrei nenhuma mão. Tente melhorar a iluminação.")

elif option == "Webcam (Beta)":
    img_file_buffer = st.camera_input("Tire uma foto agora:")
    
    if img_file_buffer is not None:
        image = Image.open(img_file_buffer)
        
        with st.spinner("Processando..."):
            result_img, detected = processar_mao(image)
            st.image(result_img, caption="Resultado em Tempo Real", use_column_width=True)

st.markdown("---")
st.caption("Tecnologia MediaPipe | Implementação por Tony Specialist")
