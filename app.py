import streamlit as st
import cv2
import numpy as np
import tensorflow.lite as tflite
import time
import psutil

# Streamlit Page Configuration
st.set_page_config(page_title="Edge Drowsiness Detector", layout="wide", initial_sidebar_state="collapsed")

# Custom CSS for Aesthetics
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    h1 {
        color: #00e676;
        text-align: center;
        font-family: 'Inter', sans-serif;
    }
    .metric-card {
        background: #1e222b;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        text-align: center;
        margin-bottom: 20px;
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: bold;
        color: #00e676;
    }
    .metric-label {
        font-size: 1rem;
        color: #a0aabf;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1>👁️ Edge-Optimized Drowsiness Detection</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #a0aabf;'>Running locally using an ultra-lightweight TFLite model (<50MB, <100ms).</p>", unsafe_allow_html=True)

@st.cache_resource
def load_tflite_model(model_path):
    interpreter = tflite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter

def preprocess_image(frame, input_shape):
    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Resize to model input shape
    resized = cv2.resize(gray, (input_shape[1], input_shape[2]))
    # Expand dims to match (1, 64, 64, 1) and normalize
    input_data = np.expand_dims(resized, axis=-1)
    input_data = np.expand_dims(input_data, axis=0)
    input_data = input_data.astype(np.float32) / 255.0
    return input_data

def run_inference(interpreter, input_data):
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    interpreter.set_tensor(input_details[0]['index'], input_data)
    
    start_time = time.time()
    interpreter.invoke()
    end_time = time.time()
    
    output_data = interpreter.get_tensor(output_details[0]['index'])
    latency_ms = (end_time - start_time) * 1000
    
    return output_data[0][0], latency_ms

# Load Model
try:
    interpreter = load_tflite_model("drowsiness_model.tflite")
    input_details = interpreter.get_input_details()
    input_shape = input_details[0]['shape']
except Exception as e:
    st.error(f"Failed to load model. Please run train_model.py first. Error: {e}")
    st.stop()

# Layout
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### Live Camera Feed")
    frame_placeholder = st.empty()
    run_button = st.button("Start/Stop Camera", key="toggle_cam")

with col2:
    st.markdown("### Real-Time Metrics")
    status_placeholder = st.empty()
    latency_placeholder = st.empty()
    power_placeholder = st.empty()

# State Management
if 'run_cam' not in st.session_state:
    st.session_state.run_cam = False

if run_button:
    st.session_state.run_cam = not st.session_state.run_cam

if st.session_state.run_cam:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Could not access the webcam.")
        st.session_state.run_cam = False
    else:
        while st.session_state.run_cam:
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to read frame from camera.")
                break
            
            # Preprocess
            input_data = preprocess_image(frame, input_shape)
            
            # Inference
            pred, latency = run_inference(interpreter, input_data)
            
            # CPU Usage for Power Efficiency (mocking a score out of 100 based on low CPU and Latency)
            cpu_usage = psutil.cpu_percent(interval=None)
            # Power efficiency score: 100 is best. Penalty for high CPU and high latency.
            power_score = max(0, 100 - (cpu_usage * 0.5) - (latency * 0.2))
            
            # Determine state
            state = "Awake" if pred > 0.5 else "Drowsy"
            color = "#00e676" if state == "Awake" else "#ff1744"
            
            # Draw on frame
            cv2.putText(frame, f"State: {state} ({pred:.2f})", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0) if state=="Awake" else (0, 0, 255), 2)
            
            # Convert BGR to RGB for Streamlit
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
            
            # Update Metrics
            status_placeholder.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Driver Status</div>
                    <div class="metric-value" style="color: {color};">{state}</div>
                </div>
            """, unsafe_allow_html=True)
            
            latency_placeholder.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Inference Latency</div>
                    <div class="metric-value">{latency:.1f} ms</div>
                </div>
            """, unsafe_allow_html=True)
            
            power_placeholder.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Power Efficiency Score</div>
                    <div class="metric-value">{power_score:.1f}/100</div>
                </div>
            """, unsafe_allow_html=True)
            
            # Small delay to prevent Streamlit from freezing entirely
            time.sleep(0.05)
            
        cap.release()
        frame_placeholder.empty()
else:
    frame_placeholder.info("Camera is currently stopped. Click 'Start/Stop Camera' to begin.")
