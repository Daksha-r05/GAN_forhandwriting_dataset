import streamlit as st
import torch
import torch.nn as nn
from model import Generator
import numpy as np
import matplotlib.pyplot as plt
import os
import time

# Page config and styling
st.set_page_config(page_title="Synthetic Handwriting GAN", layout="wide")
st.markdown("""
<style>
    .main {
        background-color: #f0f2f6;
        padding-top: 1rem !important;
    }
    .stButton>button {
        width: 100%;
        padding: 0.25rem 0.5rem !important;
        margin: 0.25rem 0 !important;
    }
    h1 {
        margin-bottom: 0.5rem !important;
        font-size: 1.8rem !important;
    }
    h2, h3 {
        margin-top: 0.5rem !important;
        margin-bottom: 0.5rem !important;
        font-size: 1.2rem !important;
    }
    .element-container {
        margin-bottom: 0.5rem !important;
    }
    .stRadio, .stSlider, .stSelectbox {
        margin-bottom: 0.5rem !important;
    }
    div[data-testid="stMarkdownContainer"] p {
        margin-bottom: 0.25rem !important;
    }
    .stAlert {
        padding: 0.5rem !important;
        margin: 0.5rem 0 !important;
    }
    hr {
        margin: 0.5rem 0 !important;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Load the latest checkpoint
    checkpoints = [f for f in os.listdir('checkpoints') if f.startswith('generator')]
    if not checkpoints:
        return None, device
    
    # Sort to get the latest
    latest_checkpoint = sorted(checkpoints, key=lambda x: int(x.split('_')[-1].split('.')[0]))[-1]
    checkpoint_path = os.path.join('checkpoints', latest_checkpoint)
    
    z_dim = 100
    model = Generator(z_dim=z_dim).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    return model, device

st.title("✍️ Synthetic Handwriting Generator")
st.markdown("Generate handwritten characters using a Conditional GAN trained on EMNIST.")

model, device = load_model()

if 'generated_img' not in st.session_state:
    st.session_state.generated_img = None
if 'current_label' not in st.session_state:
    st.session_state.current_label = None

if model is None:
    st.warning("No model checkpoints found. Please run `python src/train.py` first.")
else:
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Controls")
        
        # Input selection
        input_type = st.radio("Select Character Type", ["Digit (0-9)", "Uppercase (A-Z)", "Lowercase (a-z, etc.)"])
        
        label_idx = 0
        display_char = ''
        
        if input_type == "Digit (0-9)":
            char_val = st.slider("Select Digit", 0, 9, 0)
            label_idx = char_val
            display_char = str(char_val)
        elif input_type == "Uppercase (A-Z)":
            char_val = st.selectbox("Select Letter", list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
            label_idx = 10 + (ord(char_val) - ord('A'))
            display_char = char_val
        else:
            # Balanced split lowercase:
            # 36-46 (a,b,d,e,f,g,h,n,q,r,t)
            available_lower = ['a', 'b', 'd', 'e', 'f', 'g', 'h', 'n', 'q', 'r', 't']
            char_val = st.selectbox("Select Letter", available_lower)
            label_idx = 36 + available_lower.index(char_val)
            display_char = char_val
            
        st.info(f"Generating class index: {label_idx} ('{display_char}')")
        
        if st.button("Generate New Sample"):
            # Generate image
            z = torch.randn(1, 100).to(device)
            labels = torch.LongTensor([label_idx]).to(device)
            
            with torch.no_grad():
                img = model(z, labels)
                
            # Post-process
            img = img.cpu().squeeze().numpy()
            img = (img + 1) / 2
            
            st.session_state.generated_img = img
            st.session_state.current_label = display_char

        # Save functionality
        st.markdown("---")
        st.subheader("Save Dataset")
        
        if st.button("💾 Save Image to Dataset"):
            if st.session_state.generated_img is not None:
                save_dir = os.path.join("user_generated_dataset", str(st.session_state.current_label))
                os.makedirs(save_dir, exist_ok=True)
                
                timestamp = int(time.time() * 1000)
                filename = f"sample_{timestamp}.png"
                filepath = os.path.join(save_dir, filename)
                
                plt.imsave(filepath, st.session_state.generated_img, cmap='gray')
                st.success(f"Saved to {filepath}")
            else:
                st.error("Generate an image first!")

    with col2:
        st.subheader("Generated Output")
        
        if st.session_state.generated_img is not None:
            fig, ax = plt.subplots(figsize=(1, 1))
            ax.imshow(st.session_state.generated_img, cmap='gray')
            ax.axis('off')
            st.pyplot(fig)
            st.caption(f"Synthetic '{st.session_state.current_label}'")
        else:
            st.info("Click 'Generate New Sample' to start.")
