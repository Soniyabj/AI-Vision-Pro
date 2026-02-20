import streamlit as st
import cv2
import pytesseract
import numpy as np
from ultralytics import YOLO
from gtts import gTTS
import json
from datetime import datetime
from PIL import Image, ImageEnhance
import os

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

st.set_page_config(page_title="AI Vision Pro", page_icon="🔮", layout="centered")

# Initialize session state for history
if 'history' not in st.session_state:
    st.session_state['history'] = []

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    * {font-family: 'Inter', sans-serif;}
    .stApp {background: #0a0a0a;}
    .main {background: #0a0a0a;}
    .block-container {max-width: 1000px; padding: 2rem 1rem;}
    
    /* Reduce all image sizes */
    img {max-width: 250px; height: auto; margin: 0 auto; display: block;}
    [data-testid="stImage"] {max-width: 250px; margin: 0 auto;}
    
    .header-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 1.5rem;
        border-radius: 20px;
        margin-bottom: 2rem;
        box-shadow: 0 20px 60px rgba(102, 126, 234, 0.3);
    }
    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        color: white;
        text-align: center;
        margin: 0;
        letter-spacing: -1px;
    }
    .main-subtitle {
        font-size: 1rem;
        color: rgba(255,255,255,0.9);
        text-align: center;
        margin-top: 0.8rem;
        font-weight: 300;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 1.5rem;
        background: #1a1a1a;
        padding: 1rem;
        border-radius: 15px;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border: 2px solid #333;
        border-radius: 10px;
        padding: 0.8rem 1.5rem;
        color: #999;
        font-weight: 600;
        transition: all 0.3s;
        font-size: 0.9rem;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea, #764ba2);
        border-color: #667eea;
        color: white;
    }
    
    div[data-testid="stFileUploader"] {
        background: linear-gradient(135deg, #1a1a1a 0%, #2d2d2d 100%);
        border: 3px dashed #667eea;
        padding: 3rem;
        border-radius: 20px;
        transition: all 0.3s;
    }
    div[data-testid="stFileUploader"]:hover {
        border-color: #764ba2;
        transform: translateY(-5px);
        box-shadow: 0 20px 40px rgba(102, 126, 234, 0.2);
    }
    
    .pro-card {
        background: linear-gradient(135deg, #1a1a1a 0%, #2d2d2d 100%);
        border: 1px solid #333;
        border-radius: 20px;
        padding: 2rem;
        margin: 1.5rem 0;
        box-shadow: 0 10px 40px rgba(0,0,0,0.5);
        transition: all 0.3s;
    }
    .pro-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 20px 60px rgba(102, 126, 234, 0.3);
        border-color: #667eea;
    }
    .card-title {
        font-size: 1.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1.5rem;
    }
    
    .stDownloadButton button {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.8rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
    }
    .stDownloadButton button:hover {
        transform: translateY(-3px);
        box-shadow: 0 15px 40px rgba(102, 126, 234, 0.5);
    }
    
    .object-tag {
        display: inline-block;
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        padding: 0.8rem 1.5rem;
        border-radius: 25px;
        margin: 0.5rem;
        font-weight: 600;
        font-size: 1rem;
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.3);
        transition: all 0.3s;
    }
    .object-tag:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 25px rgba(102, 126, 234, 0.5);
    }
    
    .stTextArea textarea {
        background: #1a1a1a;
        border: 2px solid #333;
        border-radius: 12px;
        color: #e0e0e0;
        font-size: 1rem;
        padding: 1rem;
    }
    
    .stAlert {
        background: #1a1a1a;
        border-left: 4px solid #667eea;
        border-radius: 12px;
        color: #e0e0e0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

def text_to_speech(text):
    tts = gTTS(text=text, lang='en')
    tts.save("output.mp3")
    with open("output.mp3", "rb") as f:
        return f.read()

def draw_bounding_boxes(image, results):
    img_with_boxes = image.copy()
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = f"{r.names[cls]} {conf:.2f}"
            
            # Draw thicker rectangle with bright color
            cv2.rectangle(img_with_boxes, (x1, y1), (x2, y2), (255, 0, 255), 4)
            
            # Add background for text
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.rectangle(img_with_boxes, (x1, y1-text_height-10), (x1+text_width, y1), (255, 0, 255), -1)
            cv2.putText(img_with_boxes, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img_with_boxes

def apply_filter(image, filter_type):
    if filter_type == "Original":
        return image
    elif filter_type == "Grayscale":
        return cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    elif filter_type == "Blur":
        return cv2.GaussianBlur(image, (15, 15), 0)
    elif filter_type == "Sharpen":
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        return cv2.filter2D(image, -1, kernel)
    elif filter_type == "Edge Detection":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    elif filter_type == "Brightness+":
        pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        enhancer = ImageEnhance.Brightness(pil_img)
        enhanced = enhancer.enhance(1.5)
        return cv2.cvtColor(np.array(enhanced), cv2.COLOR_RGB2BGR)
    elif filter_type == "Contrast+":
        pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        enhancer = ImageEnhance.Contrast(pil_img)
        enhanced = enhancer.enhance(1.5)
        return cv2.cvtColor(np.array(enhanced), cv2.COLOR_RGB2BGR)
    return image

def add_to_history(image, analysis_type, result):
    history_item = {
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'type': analysis_type,
        'result': result,
        'image': image,
        'is_batch': False
    }
    st.session_state['history'].insert(0, history_item)
    if len(st.session_state['history']) > 10:
        st.session_state['history'] = st.session_state['history'][:10]

def add_batch_to_history(images, analysis_type, results):
    history_item = {
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'type': analysis_type,
        'result': f"{len(images)} images processed",
        'images': images,
        'results': results,
        'is_batch': True
    }
    st.session_state['history'].insert(0, history_item)
    if len(st.session_state['history']) > 10:
        st.session_state['history'] = st.session_state['history'][:10]

st.markdown("""
<div class='header-container'>
    <h1 class='main-title'>🔮 AI Vision Pro</h1>
    <p class='main-subtitle'>Advanced Image Analysis • Text Extraction • Object Detection</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs(["📤 Upload", "📝 Text OCR", "🎯 Objects", "🎨 Filters", "📜 History"])

with tab1:
    st.markdown("<h3 style='color: #667eea;'>Single Image Upload</h3>", unsafe_allow_html=True)
    uploaded_file = st.file_uploader("📤 Drop your image here", type=['jpg', 'jpeg', 'png'], key="single")
    
    st.markdown("<h3 style='color: #667eea; margin-top: 2rem;'>Batch Upload (Multiple Images)</h3>", unsafe_allow_html=True)
    uploaded_files = st.file_uploader("📤 Upload multiple images", type=['jpg', 'jpeg', 'png'], accept_multiple_files=True, key="batch")
    
    if uploaded_file:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        st.session_state['image'] = image.copy()
        st.session_state['batch_images'] = None
        
        st.markdown("<div class='pro-card'>", unsafe_allow_html=True)
        st.markdown("<h3 class='card-title'>📸 Your Image</h3>", unsafe_allow_html=True)
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), width=250)
        st.markdown("</div>", unsafe_allow_html=True)
        st.success("✅ Image uploaded! Navigate to other tabs for analysis.")
    
    if uploaded_files:
        batch_images = []
        for file in uploaded_files:
            file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            batch_images.append(img.copy())
        st.session_state['batch_images'] = batch_images
        st.session_state['image'] = None
        
        st.success(f"✅ {len(batch_images)} images uploaded! Navigate to other tabs for batch analysis.")
        cols = st.columns(min(len(batch_images), 3))
        for idx, img in enumerate(batch_images[:6]):
            with cols[idx % 3]:
                st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption=f"Image {idx+1}", width=180)

with tab2:
    st.markdown("<h3 style='color: #667eea;'>Multi-Language OCR</h3>", unsafe_allow_html=True)
    lang_option = st.selectbox("Select Language", ["English", "Spanish", "French", "German", "Chinese", "Arabic", "Hindi"])
    lang_codes = {"English": "eng", "Spanish": "spa", "French": "fra", "German": "deu", "Chinese": "chi_sim", "Arabic": "ara", "Hindi": "hin"}
    
    if 'image' in st.session_state and st.session_state['image'] is not None:
        image = st.session_state['image']
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("<div class='pro-card'>", unsafe_allow_html=True)
            st.markdown("<h3 class='card-title'>📸 Source Image</h3>", unsafe_allow_html=True)
            st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), width=250)
            st.markdown("</div>", unsafe_allow_html=True)
        
        with col2:
            with st.spinner("🔄 Extracting text..."):
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                text = pytesseract.image_to_string(gray, lang=lang_codes[lang_option])
                
                if text.strip():
                    st.markdown("<div class='pro-card'>", unsafe_allow_html=True)
                    st.markdown("<h3 class='card-title'>📝 Extracted Text</h3>", unsafe_allow_html=True)
                    st.text_area("", text, height=200, label_visibility="collapsed")
                    audio_bytes = text_to_speech(f"The image contains the following text. {text}")
                    st.audio(audio_bytes, format='audio/mp3')
                    st.download_button("🎵 Download Audio", audio_bytes, "text_audio.mp3", "audio/mp3", use_container_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)
                    add_to_history(image, "Text Extraction", text[:100])
                else:
                    st.warning("⚠️ No text found")
    
    elif 'batch_images' in st.session_state and st.session_state['batch_images']:
        st.info("🔄 Processing batch images...")
        batch_results = []
        for idx, img in enumerate(st.session_state['batch_images']):
            st.markdown(f"<h4 style='color: #667eea;'>Image {idx+1}</h4>", unsafe_allow_html=True)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            text = pytesseract.image_to_string(gray, lang=lang_codes[lang_option])
            if text.strip():
                st.text_area(f"Text {idx+1}", text, height=100, key=f"text_{idx}")
                audio_bytes = text_to_speech(f"Image {idx+1}. {text}")
                st.audio(audio_bytes, format='audio/mp3')
                st.download_button(f"🎵 Download Audio {idx+1}", audio_bytes, f"text_audio_{idx+1}.mp3", "audio/mp3", key=f"audio_text_{idx}")
                batch_results.append(text[:50])
            else:
                st.warning(f"No text in image {idx+1}")
                batch_results.append("No text")
        add_batch_to_history(st.session_state['batch_images'], "Batch Text Extraction", batch_results)
    else:
        st.info("📤 Please upload an image in the 'Upload' tab first")

with tab3:
    if 'image' in st.session_state and st.session_state['image'] is not None:
        image = st.session_state['image']
        show_boxes = st.checkbox("Show Bounding Boxes", value=True)
        
        with st.spinner("🔄 Detecting objects..."):
            model = load_model()
            result = model(image)
            objects = set()
            for r in result:
                for box in r.boxes:
                    objects.add(model.names[int(box.cls[0])])
            
            col_pad1, col1, col2, col_pad2 = st.columns([0.5, 2, 2, 0.5])
            
            with col1:
                if show_boxes and objects:
                    img_with_boxes = draw_bounding_boxes(image, result)
                    st.markdown("<div class='pro-card'>", unsafe_allow_html=True)
                    st.markdown("<h3 class='card-title'>📸 With Bounding Boxes</h3>", unsafe_allow_html=True)
                    st.image(cv2.cvtColor(img_with_boxes, cv2.COLOR_BGR2RGB), width=250)
                    st.markdown("</div>", unsafe_allow_html=True)
                else:
                    st.markdown("<div class='pro-card'>", unsafe_allow_html=True)
                    st.markdown("<h3 class='card-title'>📸 Source Image</h3>", unsafe_allow_html=True)
                    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), width=250)
                    st.markdown("</div>", unsafe_allow_html=True)
            
            with col2:
                if objects:
                    st.markdown("<div class='pro-card'>", unsafe_allow_html=True)
                    st.markdown("<h3 class='card-title'>🎯 Detected Objects</h3>", unsafe_allow_html=True)
                    st.markdown(f"<p style='color: #999; margin-bottom: 1.5rem;'>Found {len(objects)} unique objects</p>", unsafe_allow_html=True)
                    for obj in objects:
                        st.markdown(f"<span class='object-tag'>{obj}</span>", unsafe_allow_html=True)
                    st.markdown("<br><br>", unsafe_allow_html=True)
                    audio_bytes = text_to_speech(f"The image contains the following objects. {'. '.join(objects)}")
                    st.audio(audio_bytes, format='audio/mp3')
                    st.download_button("🎵 Download Audio", audio_bytes, "objects_audio.mp3", "audio/mp3", use_container_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)
                    add_to_history(image, "Object Detection", f"{len(objects)} objects")
                else:
                    st.warning("⚠️ No objects detected")
    
    elif 'batch_images' in st.session_state and st.session_state['batch_images']:
        st.info("🔄 Processing batch images...")
        model = load_model()
        show_boxes = st.checkbox("Show Bounding Boxes", value=True)
        batch_results = []
        
        for idx, img in enumerate(st.session_state['batch_images']):
            st.markdown(f"<h4 style='color: #667eea;'>Image {idx+1}</h4>", unsafe_allow_html=True)
            result = model(img)
            objects = set()
            for r in result:
                for box in r.boxes:
                    objects.add(model.names[int(box.cls[0])])
            
            if objects:
                col1, col2 = st.columns(2)
                with col1:
                    if show_boxes:
                        img_with_boxes = draw_bounding_boxes(img, result)
                        st.image(cv2.cvtColor(img_with_boxes, cv2.COLOR_BGR2RGB), caption="With Bounding Boxes", width=200)
                    else:
                        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Original", width=200)
                with col2:
                    st.markdown(f"<p style='color: #667eea; font-weight: 600;'>Detected Objects:</p>", unsafe_allow_html=True)
                    for obj in objects:
                        st.markdown(f"<span class='object-tag'>{obj}</span>", unsafe_allow_html=True)
                    st.markdown("<br>", unsafe_allow_html=True)
                    audio_bytes = text_to_speech(f"Image {idx+1} contains {'. '.join(objects)}")
                    st.audio(audio_bytes, format='audio/mp3')
                    st.download_button(f"🎵 Download Audio {idx+1}", audio_bytes, f"objects_audio_{idx+1}.mp3", "audio/mp3", key=f"audio_obj_{idx}")
                batch_results.append(', '.join(objects))
            else:
                st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), width=250)
                st.warning(f"No objects in image {idx+1}")
                batch_results.append("No objects")
        add_batch_to_history(st.session_state['batch_images'], "Batch Object Detection", batch_results)
    else:
        st.info("📤 Please upload an image in the 'Upload' tab first")

with tab4:
    if 'image' in st.session_state and st.session_state['image'] is not None:
        image = st.session_state['image']
        
        st.markdown("<h3 style='color: #667eea;'>Image Enhancement & Filters</h3>", unsafe_allow_html=True)
        filter_type = st.selectbox("Select Filter", ["Original", "Grayscale", "Blur", "Sharpen", "Edge Detection", "Brightness+", "Contrast+"])
        
        filtered_image = apply_filter(image, filter_type)
        
        col_pad1, col1, col2, col_pad2 = st.columns([0.5, 2, 2, 0.5])
        with col1:
            st.markdown("<div class='pro-card'>", unsafe_allow_html=True)
            st.markdown("<h3 class='card-title'>📸 Original</h3>", unsafe_allow_html=True)
            st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), width=250)
            st.markdown("</div>", unsafe_allow_html=True)
        
        with col2:
            st.markdown("<div class='pro-card'>", unsafe_allow_html=True)
            st.markdown(f"<h3 class='card-title'>✨ {filter_type}</h3>", unsafe_allow_html=True)
            st.image(cv2.cvtColor(filtered_image, cv2.COLOR_BGR2RGB), width=250)
            st.markdown("</div>", unsafe_allow_html=True)
        
        _, buffer = cv2.imencode('.jpg', filtered_image)
        st.download_button("💾 Download Filtered Image", buffer.tobytes(), f"filtered_{filter_type}.jpg", "image/jpeg", use_container_width=True)
    
    elif 'batch_images' in st.session_state and st.session_state['batch_images']:
        st.markdown("<h3 style='color: #667eea;'>Batch Image Filters</h3>", unsafe_allow_html=True)
        
        for idx, img in enumerate(st.session_state['batch_images']):
            st.markdown(f"<h4 style='color: #667eea;'>Image {idx+1}</h4>", unsafe_allow_html=True)
            filter_type = st.selectbox(f"Select Filter for Image {idx+1}", ["Original", "Grayscale", "Blur", "Sharpen", "Edge Detection", "Brightness+", "Contrast+"], key=f"filter_{idx}")
            filtered_image = apply_filter(img, filter_type)
            
            col1, col2 = st.columns(2)
            with col1:
                st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Original", width=200)
            with col2:
                st.image(cv2.cvtColor(filtered_image, cv2.COLOR_BGR2RGB), caption=filter_type, width=200)
            
            _, buffer = cv2.imencode('.jpg', filtered_image)
            st.download_button(f"💾 Download Image {idx+1}", buffer.tobytes(), f"filtered_{idx+1}_{filter_type}.jpg", "image/jpeg", key=f"download_{idx}")
    else:
        st.info("📤 Please upload an image in the 'Upload' tab first")

with tab5:
    st.markdown("<h3 style='color: #667eea;'>Recent Analysis History</h3>", unsafe_allow_html=True)
    
    if st.session_state['history']:
        for idx, item in enumerate(st.session_state['history']):
            st.markdown("<div class='pro-card'>", unsafe_allow_html=True)
            if item.get('is_batch', False):
                st.markdown(f"<p style='color: #667eea; font-weight: 600; font-size: 1.2rem;'>{item['type']}</p>", unsafe_allow_html=True)
                st.markdown(f"<p style='color: #999; font-size: 0.9rem;'>{item['timestamp']}</p>", unsafe_allow_html=True)
                st.markdown(f"<p style='color: #e0e0e0; font-size: 1rem;'>{item['result']}</p>", unsafe_allow_html=True)
                cols = st.columns(min(len(item['images']), 4))
                for i, img in enumerate(item['images'][:4]):
                    with cols[i]:
                        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), width=120)
                        st.markdown(f"<p style='color: #667eea; font-weight: 600; font-size: 0.85rem; text-align: center;'>Image {i+1}</p>", unsafe_allow_html=True)
                        st.markdown(f"<p style='color: #e0e0e0; font-size: 0.8rem; text-align: center;'>{item['results'][i]}</p>", unsafe_allow_html=True)
            else:
                col1, col2 = st.columns([1, 2])
                with col1:
                    st.image(cv2.cvtColor(item['image'], cv2.COLOR_BGR2RGB), width=180)
                with col2:
                    st.markdown(f"<p style='color: #667eea; font-weight: 600; font-size: 1.2rem;'>{item['type']}</p>", unsafe_allow_html=True)
                    st.markdown(f"<p style='color: #999; font-size: 0.9rem;'>{item['timestamp']}</p>", unsafe_allow_html=True)
                    st.markdown(f"<p style='color: #e0e0e0; font-size: 1rem;'>{item['result']}</p>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
        
        if st.button("🗑️ Clear History"):
            st.session_state['history'] = []
            st.rerun()
    else:
        st.info("📭 No analysis history yet. Start analyzing images!")
