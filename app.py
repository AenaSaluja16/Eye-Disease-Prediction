import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
import numpy as np
from recommendation import cnv, dme, drusen, normal
import tempfile
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from PIL import Image

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="OCT Retinal Analysis",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------
# Custom CSS for better styling
# -------------------------------
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2e86ab;
        margin-bottom: 1rem;
        font-weight: 600;
    }
    .card {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
        margin-bottom: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        color: #333333;
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin: 1rem 0;
    }
    .disease-info {
        background-color: #e8f4fd;
        padding: 1.5rem;
        border-radius: 10px;
        border: 1px solid #bee5eb;
        margin: 1rem 0;
        color: #333333;
    }
    .stat-box {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        text-align: center;
        margin: 0.5rem;
        border: 1px solid #e0e0e0;
        color: #333333;
    }
    .stat-box h3 {
        font-size: 2rem;
        color: #1f77b4;
        margin: 0;
        font-weight: bold;
    }
    .stat-box p {
        color: #666666;
        margin: 0.5rem 0 0 0;
        font-size: 0.9rem;
    }
    .feature-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 0.5rem;
        text-align: center;
    }
    .confidence-high {
        color: #28a745;
        font-weight: bold;
    }
    .confidence-medium {
        color: #ffc107;
        font-weight: bold;
    }
    .confidence-low {
        color: #dc3545;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------
# TensorFlow Model Prediction - FIXED VERSION
# -------------------------------
def model_prediction(test_image):
    try:
        # Check if model file exists
        if not os.path.exists("Trained_Model.h5"):
            st.error("❌ Model file 'Trained_Model.h5' not found. Please ensure the model file is in the correct directory.")
            return None, None
            
        # Load model
        model = tf.keras.models.load_model("Trained_Model.h5", compile=False)
        
        # Convert the uploaded file to PIL Image and process
        image = Image.open(test_image)
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
            
        # Resize image
        image = image.resize((224, 224))
        
        # Convert to numpy array
        img_array = np.array(image)
        
        # Expand dimensions and preprocess
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)
        
        # Make prediction
        predictions = model.predict(img_array, verbose=0)
        
        # Get the predicted class and probabilities
        result_index = np.argmax(predictions[0])
        probabilities = predictions[0]
        
        return result_index, probabilities
        
    except Exception as e:
        st.error(f"❌ Error in prediction: {str(e)}")
        return None, None

# -------------------------------
# Sidebar Navigation
# -------------------------------
st.sidebar.markdown("<h1 style='text-align: center; color: #1f77b4; font-weight: bold;'>👁️ OCT Analyzer</h1>", unsafe_allow_html=True)
st.sidebar.markdown("---")

app_mode = st.sidebar.selectbox("Navigate to", ["🏠 Home", "🔍 Disease Identification", "📊 Analytics Dashboard", "ℹ️ About"])

# Remove emojis for logic
app_mode_clean = app_mode.replace("🏠 ", "").replace("🔍 ", "").replace("📊 ", "").replace("ℹ️ ", "")

# -------------------------------
# Home Page
# -------------------------------
if app_mode_clean == "Home":
    st.markdown("<h1 class='main-header'>OCT Retinal Analysis Platform</h1>", unsafe_allow_html=True)
    
    # Welcome section
    st.markdown("""
    <div class='card'>
    <h3 style='color: #1f77b4;'>Welcome to the Retinal OCT Analysis Platform</h3>
    <p style='color: #333333; font-size: 1.1rem;'>
    Optical Coherence Tomography (OCT) is a powerful imaging technique that provides high-resolution cross-sectional images of the retina, 
    allowing for early detection and monitoring of various retinal diseases.
    </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Features section
    st.markdown("<h2 class='sub-header'>Key Features</h2>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class='feature-card'>
        <h3>🔬 Automated Analysis</h3>
        <p>State-of-the-art ML models classify OCT images into four categories with high accuracy.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class='feature-card'>
        <h3>📈 Data Analytics</h3>
        <p>Comprehensive analytics dashboard for visualizing predictions and dataset statistics.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class='feature-card'>
        <h3>👨‍⚕️ Clinical Insights</h3>
        <p>Detailed information and recommendations for each detected condition.</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Disease information
    st.markdown("<h2 class='sub-header'>Detectable Conditions</h2>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class='disease-info'>
        <h4 style='color: #1f77b4;'>👁️ Choroidal Neovascularization (CNV)</h4>
        <p style='color: #333333;'>Abnormal blood vessel growth beneath the retina with neovascular membrane and subretinal fluid.</p>
        </div>
        
        <div class='disease-info'>
        <h4 style='color: #1f77b4;'>💧 Diabetic Macular Edema (DME)</h4>
        <p style='color: #333333;'>Fluid accumulation in the macula due to diabetes with retinal thickening and intraretinal fluid.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class='disease-info'>
        <h4 style='color: #1f77b4;'>🔍 Drusen (Early AMD)</h4>
        <p style='color: #333333;'>Yellow deposits under the retina indicating early Age-Related Macular Degeneration.</p>
        </div>
        
        <div class='disease-info'>
        <h4 style='color: #1f77b4;'>✅ Normal Retina</h4>
        <p style='color: #333333;'>Healthy retina with preserved foveal contour and absence of any retinal fluid/edema.</p>
        </div>
        """, unsafe_allow_html=True)

# -------------------------------
# Disease Identification Page - FIXED
# -------------------------------
elif app_mode_clean == "Disease Identification":
    st.markdown("<h1 class='main-header'>Retinal Disease Prediction</h1>", unsafe_allow_html=True)
    
    # Add troubleshooting info
    with st.expander("🔧 Troubleshooting Tips", expanded=False):
        st.markdown("""
        **If getting wrong predictions:**
        - Ensure images are proper OCT scans (not other types of medical images)
        - Check that image is clear and not corrupted
        - Verify model file 'Trained_Model.h5' exists in the same directory
        - Ensure images are in JPG, JPEG, or PNG format
        - Try different images to test the model
        """)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("<h3 class='sub-header'>Upload OCT Image</h3>", unsafe_allow_html=True)
        test_image = st.file_uploader(
            "Choose an OCT image file",
            type=["jpg", "jpeg", "png"],
            help="Upload clear OCT scan images for best results. Supported formats: JPG, JPEG, PNG"
        )
        
        if test_image is not None:
            # Display uploaded image
            st.image(test_image, caption="Uploaded OCT Image", use_column_width=True)
            
            # Get image info
            try:
                image = Image.open(test_image)
                st.write(f"**Image Info:** {image.size[0]}x{image.size[1]} pixels, Mode: {image.mode}")
            except Exception as e:
                st.error(f"❌ Error reading image: {str(e)}")
    
    with col2:
        st.markdown("<h3 class='sub-header'>Analysis Results</h3>", unsafe_allow_html=True)
        
        if test_image is not None and st.button("🔍 Analyze Image", use_container_width=True, type="primary"):
            # Reset the file pointer to beginning
            test_image.seek(0)
            
            with st.spinner("🔬 Analyzing OCT image... This may take a few seconds."):
                result_index, probabilities = model_prediction(test_image)
                
            if result_index is not None and probabilities is not None:
                class_name = ['CNV', 'DME', 'DRUSEN', 'NORMAL']
                confidence = probabilities[result_index]
                
                # Determine confidence level
                if confidence > 0.8:
                    confidence_class = "confidence-high"
                    confidence_text = "High Confidence"
                elif confidence > 0.6:
                    confidence_class = "confidence-medium"
                    confidence_text = "Medium Confidence"
                else:
                    confidence_class = "confidence-low"
                    confidence_text = "Low Confidence"
                
                # Display prediction result with confidence
                st.markdown(f"""
                <div class='prediction-box'>
                <h2>Prediction Result</h2>
                <h1>{class_name[result_index]}</h1>
                <h3 class='{confidence_class}'>Confidence: {confidence*100:.2f}% ({confidence_text})</h3>
                </div>
                """, unsafe_allow_html=True)
                
                # Show detailed probabilities
                with st.expander("📊 Detailed Probabilities", expanded=True):
                    # Create probability data
                    prob_data = []
                    for i, (cls, prob) in enumerate(zip(class_name, probabilities)):
                        prob_data.append({
                            'Class': cls,
                            'Probability': f"{prob*100:.2f}%",
                            'Value': prob
                        })
                    
                    prob_df = pd.DataFrame(prob_data)
                    
                    # Display as bar chart
                    fig, ax = plt.subplots(figsize=(10, 6))
                    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
                    bars = ax.bar(prob_df['Class'], prob_df['Value'], color=colors)
                    ax.set_ylabel('Probability', fontsize=12)
                    ax.set_xlabel('Class', fontsize=12)
                    ax.set_title('Prediction Probabilities for All Classes', fontsize=16, fontweight='bold')
                    ax.set_ylim(0, 1)
                    
                    # Add value labels on bars
                    for bar in bars:
                        height = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width()/2., height,
                               f'{height:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
                    
                    st.pyplot(fig)
                    
                    # Also show as table
                    st.dataframe(prob_df[['Class', 'Probability']], use_container_width=True)
                
                # Model debugging info
                with st.expander("🔍 Model Debug Info", expanded=False):
                    st.write(f"**Predicted class index:** {result_index}")
                    st.write(f"**Predicted class:** {class_name[result_index]}")
                    st.write(f"**Raw probabilities:** {[f'{p:.4f}' for p in probabilities]}")
                    
                    # Check if prediction is confident
                    if confidence < 0.7:
                        st.warning("⚠️ Low confidence prediction. The model is uncertain about this classification.")
                    else:
                        st.success("✅ High confidence prediction.")
                
                # Disease information
                with st.expander("📋 Clinical Analysis & Recommendations", expanded=True):
                    if result_index == 0:
                        st.markdown("""
                        <div class='disease-info'>
                        <h3 style='color: #1f77b4;'>Choroidal Neovascularization (CNV)</h3>
                        <p style='color: #333333;'>OCT scan shows <b>CNV with subretinal fluid.</b></p>
                        </div>
                        """, unsafe_allow_html=True)
                        st.markdown(cnv)
                    elif result_index == 1:
                        st.markdown("""
                        <div class='disease-info'>
                        <h3 style='color: #1f77b4;'>Diabetic Macular Edema (DME)</h3>
                        <p style='color: #333333;'>OCT scan shows <b>DME with retinal thickening and intraretinal fluid.</b></p>
                        </div>
                        """, unsafe_allow_html=True)
                        st.markdown(dme)
                    elif result_index == 2:
                        st.markdown("""
                        <div class='disease-info'>
                        <h3 style='color: #1f77b4;'>Drusen (Early AMD)</h3>
                        <p style='color: #333333;'>OCT scan shows <b>Drusen deposits indicating early AMD.</b></p>
                        </div>
                        """, unsafe_allow_html=True)
                        st.markdown(drusen)
                    elif result_index == 3:
                        st.markdown("""
                        <div class='disease-info'>
                        <h3 style='color: #1f77b4;'>Normal Retina</h3>
                        <p style='color: #333333;'>OCT scan shows <b>Normal Retina with preserved foveal contour.</b></p>
                        </div>
                        """, unsafe_allow_html=True)
                        st.markdown(normal)
                    
            else:
                st.error("""
                **❌ Prediction failed.** Possible reasons:
                - Model file 'Trained_Model.h5' not found or corrupted
                - Image format not supported
                - Preprocessing error
                - Insufficient image quality
                - Model not properly trained
                """)
                
                # Check if model file exists
                if not os.path.exists("Trained_Model.h5"):
                    st.error("**Critical:** Model file 'Trained_Model.h5' not found in current directory!")
                    
        elif test_image is None:
            st.info("👆 Upload an OCT image and click 'Analyze Image' to get started")

# -------------------------------
# Analytics Dashboard Page
# -------------------------------
elif app_mode_clean == "Analytics Dashboard":
    st.markdown("<h1 class='main-header'>Analytics Dashboard</h1>", unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs(["📈 Dataset Statistics", "🔮 Prediction Analytics"])
    
    with tab1:
        st.markdown("<h3 class='sub-header'>Dataset Overview</h3>", unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown("""
            <div class='stat-box'>
            <h3>84,495</h3>
            <p>Total OCT Images</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class='stat-box'>
            <h3>4</h3>
            <p>Disease Categories</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class='stat-box'>
            <h3>3-Tier</h3>
            <p>Verification System</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown("""
            <div class='stat-box'>
            <h3>2013-2017</h3>
            <p>Data Collection Period</p>
            </div>
            """, unsafe_allow_html=True)

# -------------------------------
# About Page
# -------------------------------
elif app_mode_clean == "About":
    st.markdown("<h1 class='main-header'>About OCT Retinal Analysis</h1>", unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        <div class='card'>
        <h3 style='color: #1f77b4;'>About the Dataset</h3>
        <p style='color: #333333;'>
        The dataset contains retinal OCT images classified into four categories with expert verification.
        </p>
        </div>
        """, unsafe_allow_html=True)

# -------------------------------
# Footer
# -------------------------------
st.markdown("---")
st.markdown("<p style='text-align: center; color: #666;'>OCT Retinal Analysis Platform | For Clinical Use</p>", unsafe_allow_html=True)