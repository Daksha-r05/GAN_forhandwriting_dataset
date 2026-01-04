import streamlit as st
import torch
import torch.nn as nn
from model import Generator
import numpy as np
import matplotlib.pyplot as plt
import os

# Page config and styling
st.set_page_config(page_title="Synthetic Handwriting GAN", layout="wide")
st.markdown("""
<style>
    .main {
        background-color: #f0f2f6;
    }
    .stButton>button {
        width: 100%;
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
            # Trigger rerun
            pass

    with col2:
        st.subheader("Generated Output")
        
        # Generate image
        z = torch.randn(1, 100).to(device)
        labels = torch.LongTensor([label_idx]).to(device)
        
        with torch.no_grad():
            img = model(z, labels)
            
        # Post-process
        img = img.cpu().squeeze().numpy()
        # Scale back to [0, 1]
        img = (img + 1) / 2
        
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(img, cmap='gray')
        ax.axis('off')
        st.pyplot(fig)
        
        st.caption(f"Synthetic '{display_char}'")
