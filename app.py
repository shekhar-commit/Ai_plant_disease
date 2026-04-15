from pathlib import Path
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from huggingface_hub import InferenceClient
from dotenv import load_dotenv
import pandas as pd
import os

# =========================
# Load Environment Variables
# =========================
load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")

# =========================
# Base directory
# =========================
BASE_DIR = Path(__file__).resolve().parent

# =========================
# Flask App
# =========================
app = Flask(__name__)

# =========================
# Upload Folder
# =========================
UPLOAD_FOLDER = BASE_DIR / "static"
UPLOAD_FOLDER.mkdir(exist_ok=True)

# =========================
# Load CSV files
# =========================
disease_info_path = BASE_DIR / "disease_info.csv"
supplement_info_path = BASE_DIR / "supplement_info.csv"

if disease_info_path.exists():
    disease_info = pd.read_csv(disease_info_path, encoding="cp1252")
else:
    disease_info = pd.DataFrame()

if supplement_info_path.exists():
    supplement_info = pd.read_csv(supplement_info_path, encoding="cp1252")
else:
    supplement_info = pd.DataFrame()

# =========================
# Hugging Face Client
# =========================
client = None
if HF_TOKEN:
    try:
        client = InferenceClient(
            provider="hf-inference",
            api_key=HF_TOKEN
        )
        print("✅ Hugging Face client initialized!")
    except Exception as e:
        print("❌ Hugging Face client init failed:", e)
else:
    print("❌ HF_TOKEN not found in .env file")

# =========================
# Confidence Threshold
# =========================
CONFIDENCE_THRESHOLD = 0.40

# =========================
# Models to try in order (fallback chain)
# =========================
HF_MODELS = [
    "ozair23/mobilenet_v2-finetuned-plant_disease",
    "linkanjarad/mobilenet_v2-finetuned-plant-disease-identification",
    "wambugu71/crop_leaf_diseases_vit"
]

# =========================
# Allowed Classes (14 classes)
# =========================
class_names = [
    "Corn___Common_Rust",
    "Corn___Gray_Leaf_Spot",
    "Corn___Healthy",
    "Corn___Leaf_Blight",
    "Invalid",
    "Potato___Early_Blight",
    "Potato___Healthy",
    "Potato___Late_Blight",
    "Rice___Brown_Spot",
    "Rice___Healthy",
    "Rice___Leaf_Blast",
    "Wheat___Brown_Rust",
    "Wheat___Healthy",
    "Wheat___Yellow_Rust"
]

# =========================
# Crop Mapping
# =========================
CROP_NAME_MAP = {
    "corn": "Corn",
    "maize": "Corn",
    "potato": "Potato",
    "patato": "Potato",
    "rice": "Rice",
    "wheat": "Wheat"
}

# =========================
# Label Mapping — covers multiple model output formats
# =========================
HF_LABEL_MAP = {
    # Original model labels
    "corn___common_rust": "Corn___Common_Rust",
    "corn___gray_leaf_spot": "Corn___Gray_Leaf_Spot",
    "corn___healthy": "Corn___Healthy",
    "corn___leaf_blight": "Corn___Leaf_Blight",
    "potato___early_blight": "Potato___Early_Blight",
    "potato___healthy": "Potato___Healthy",
    "potato___late_blight": "Potato___Late_Blight",
    "rice___brown_spot": "Rice___Brown_Spot",
    "rice___healthy": "Rice___Healthy",
    "rice___leaf_blast": "Rice___Leaf_Blast",
    "wheat___brown_rust": "Wheat___Brown_Rust",
    "wheat___healthy": "Wheat___Healthy",
    "wheat___yellow_rust": "Wheat___Yellow_Rust",
    "invalid": "Invalid",

    # ozair23 / linkanjarad model label formats (spaces instead of underscores)
    "corn common rust": "Corn___Common_Rust",
    "corn gray leaf spot": "Corn___Gray_Leaf_Spot",
    "corn healthy": "Corn___Healthy",
    "corn northern leaf blight": "Corn___Leaf_Blight",
    "corn leaf blight": "Corn___Leaf_Blight",
    "potato early blight": "Potato___Early_Blight",
    "potato healthy": "Potato___Healthy",
    "potato late blight": "Potato___Late_Blight",
    "rice brown spot": "Rice___Brown_Spot",
    "rice healthy": "Rice___Healthy",
    "rice leaf blast": "Rice___Leaf_Blast",
    "wheat brown rust": "Wheat___Brown_Rust",
    "wheat healthy": "Wheat___Healthy",
    "wheat yellow rust": "Wheat___Yellow_Rust",

    # Alternative formats seen in some models
    "tomato healthy": "Invalid",        # out-of-scope → Invalid
    "tomato early blight": "Invalid",
    "tomato late blight": "Invalid",
    "apple healthy": "Invalid",
    "grape healthy": "Invalid",
    "background without leaves": "Invalid",
}

# =========================
# LOCAL SMART ADVISORY ENGINE
# =========================
SMART_ADVISORY = {
    "Potato___Early_Blight": {
        "status": "Diseased",
        "severity": "Moderate",
        "summary": "Early blight is a fungal disease that causes brown circular spots on potato leaves and reduces plant growth.",
        "water": "Give light irrigation only when top soil becomes dry. Avoid overwatering and do not wet leaves directly.",
        "fertilizer": "Use balanced NPK fertilizer. Add potash-rich fertilizer to improve plant resistance.",
        "nitrogen": "Do not apply too much nitrogen. Use only moderate nitrogen in split doses.",
        "spray": "Spray Mancozeb or Chlorothalonil as per label recommendation.",
        "safety": "Remove infected leaves, keep field clean, improve air circulation, and avoid waterlogging.",
        "care_plan": "Day 1: Remove infected leaves\nDay 2: Spray fungicide\nDay 3: Check soil moisture\nDay 4: Add balanced fertilizer\nDay 5: Monitor new spots\nDay 6: Improve drainage\nDay 7: Recheck plant condition"
    },
    "Potato___Late_Blight": {
        "status": "Diseased",
        "severity": "High",
        "summary": "Late blight spreads rapidly in humid conditions and can damage leaves, stems, and tubers.",
        "water": "Avoid standing water. Irrigate only when needed and never keep the soil soggy.",
        "fertilizer": "Apply balanced NPK and avoid excess nitrogen during infection.",
        "nitrogen": "Reduce nitrogen temporarily until disease spread is controlled.",
        "spray": "Use copper-based fungicide or anti-blight fungicide as per label.",
        "safety": "Destroy heavily infected leaves, maintain spacing, and keep the crop dry.",
        "care_plan": "Day 1: Remove infected parts\nDay 2: Spray fungicide immediately\nDay 3: Check nearby plants\nDay 4: Improve drainage\nDay 5: Avoid excess irrigation\nDay 6: Monitor spread\nDay 7: Repeat expert-recommended spray if needed"
    },
    "Potato___Healthy": {
        "status": "Healthy",
        "severity": "None",
        "summary": "Your potato crop appears healthy and disease-free.",
        "water": "Give regular irrigation only when soil starts drying. Avoid both dryness and waterlogging.",
        "fertilizer": "Maintain balanced NPK fertilizer and add potash during tuber development.",
        "nitrogen": "Apply nitrogen in moderate split doses. Do not overuse urea.",
        "spray": "Preventive fungicide spray may be used only if weather is humid and disease risk is high.",
        "safety": "Keep field weed-free, maintain spacing, and regularly inspect leaves.",
        "care_plan": "Continue normal irrigation\nMonitor leaves weekly\nUse balanced nutrients\nAvoid overwatering\nKeep drainage proper"
    },
    "Rice___Brown_Spot": {
        "status": "Diseased",
        "severity": "Moderate",
        "summary": "Brown spot causes small brown lesions and usually appears due to weak nutrition or stress.",
        "water": "Maintain proper field moisture. Do not allow field to become fully dry for long periods.",
        "fertilizer": "Apply balanced NPK with special attention to potassium and micronutrients.",
        "nitrogen": "Apply nitrogen in proper split doses, not all at once.",
        "spray": "Use recommended fungicide suitable for brown spot as per label.",
        "safety": "Use clean field management, remove infected debris, and avoid nutrient stress.",
        "care_plan": "Improve nutrition\nMaintain water level\nSpray if disease spreads\nObserve leaves regularly"
    },
    "Rice___Leaf_Blast": {
        "status": "Diseased",
        "severity": "High",
        "summary": "Leaf blast is a serious fungal disease that forms spindle-shaped lesions on rice leaves.",
        "water": "Maintain proper standing water level and avoid sudden drying of field.",
        "fertilizer": "Avoid too much nitrogen. Apply balanced nutrients and enough potash.",
        "nitrogen": "Reduce excess nitrogen because it increases blast risk.",
        "spray": "Use blast-control fungicide recommended for rice.",
        "safety": "Avoid excess urea, maintain proper spacing, and monitor humidity-related spread.",
        "care_plan": "Day 1: Observe infected leaves\nDay 2: Reduce excess nitrogen\nDay 3: Spray recommended fungicide\nDay 4: Maintain field water\nDay 5: Monitor spread"
    },
    "Rice___Healthy": {
        "status": "Healthy",
        "severity": "None",
        "summary": "Your rice crop appears healthy and well-maintained.",
        "water": "Maintain suitable standing water as per crop stage.",
        "fertilizer": "Use balanced NPK and apply top dressing as per crop growth stage.",
        "nitrogen": "Apply urea in split doses only.",
        "spray": "No curative spray needed. Use preventive spray only if disease pressure is high.",
        "safety": "Maintain clean field, proper drainage, and monitor leaf color.",
        "care_plan": "Continue normal field care and inspect weekly."
    },
    "Corn___Common_Rust": {
        "status": "Diseased",
        "severity": "Moderate",
        "summary": "Common rust causes reddish-brown pustules on maize leaves and may reduce photosynthesis.",
        "water": "Maintain moderate irrigation and avoid crop stress.",
        "fertilizer": "Apply balanced NPK and zinc if required.",
        "nitrogen": "Use moderate nitrogen in split applications.",
        "spray": "Use recommended fungicide if infection becomes severe.",
        "safety": "Improve airflow and remove highly infected leaves if possible.",
        "care_plan": "Monitor rust spread\nMaintain nutrients\nAvoid plant stress\nSpray only if severe"
    },
    "Corn___Gray_Leaf_Spot": {
        "status": "Diseased",
        "severity": "Moderate",
        "summary": "Gray leaf spot creates rectangular lesions and spreads in humid conditions.",
        "water": "Do not over-irrigate. Keep moisture balanced.",
        "fertilizer": "Apply balanced NPK and potassium-rich fertilizer.",
        "nitrogen": "Avoid excessive nitrogen application.",
        "spray": "Use suitable fungicide if lesions increase rapidly.",
        "safety": "Maintain spacing, reduce leaf wetness, and clean infected residues.",
        "care_plan": "Observe leaves daily\nImprove airflow\nSpray if necessary\nAvoid stress"
    },
    "Corn___Leaf_Blight": {
        "status": "Diseased",
        "severity": "High",
        "summary": "Leaf blight causes long lesions and can reduce crop productivity if not controlled early.",
        "water": "Avoid excess moisture and overhead irrigation.",
        "fertilizer": "Use balanced NPK and strengthen plant with potash.",
        "nitrogen": "Do not overapply urea.",
        "spray": "Use suitable fungicide as per recommendation.",
        "safety": "Remove infected residues and maintain crop hygiene.",
        "care_plan": "Inspect field daily\nSpray if spread increases\nMaintain nutrition\nAvoid wet leaves"
    },
    "Corn___Healthy": {
        "status": "Healthy",
        "severity": "None",
        "summary": "Your corn crop appears healthy.",
        "water": "Give irrigation according to growth stage and avoid drought stress.",
        "fertilizer": "Maintain balanced NPK and zinc if needed.",
        "nitrogen": "Apply nitrogen in split doses, not one heavy dose.",
        "spray": "No treatment spray needed now.",
        "safety": "Keep field weed-free and inspect regularly.",
        "care_plan": "Continue normal crop management."
    },
    "Wheat___Brown_Rust": {
        "status": "Diseased",
        "severity": "Moderate",
        "summary": "Brown rust appears as rusty pustules and can reduce wheat leaf efficiency.",
        "water": "Avoid excess irrigation during active disease spread.",
        "fertilizer": "Use balanced NPK and avoid overfeeding nitrogen.",
        "nitrogen": "Nitrogen should be given in controlled split doses.",
        "spray": "Use suitable fungicide if rust is spreading rapidly.",
        "safety": "Monitor nearby plants and avoid overcrowding.",
        "care_plan": "Inspect leaves\nSpray if needed\nAvoid excess nitrogen\nKeep crop stress low"
    },
    "Wheat___Yellow_Rust": {
        "status": "Diseased",
        "severity": "High",
        "summary": "Yellow rust spreads fast under cool and humid conditions and appears as yellow stripes.",
        "water": "Avoid unnecessary irrigation during high humidity periods.",
        "fertilizer": "Use balanced nutrients and avoid overuse of nitrogen.",
        "nitrogen": "Reduce heavy nitrogen dose during disease spread.",
        "spray": "Use rust-control fungicide as per local recommendation.",
        "safety": "Observe stripe spread and isolate severe patches if possible.",
        "care_plan": "Day 1: Observe stripes\nDay 2: Spray if spreading\nDay 3: Avoid extra irrigation\nDay 4: Monitor neighboring plants"
    },
    "Wheat___Healthy": {
        "status": "Healthy",
        "severity": "None",
        "summary": "Your wheat crop appears healthy and stable.",
        "water": "Give irrigation according to growth stage and avoid standing water.",
        "fertilizer": "Use balanced NPK and timely top dressing.",
        "nitrogen": "Apply nitrogen in split doses only.",
        "spray": "No treatment spray required currently.",
        "safety": "Keep monitoring leaves and maintain clean field conditions.",
        "care_plan": "Continue standard field care and inspect weekly."
    }
}

# =========================
# Safe CSV Reader
# =========================
def get_safe_value(df, column_name, index, default="Not Available"):
    try:
        if not df.empty and column_name in df.columns and index < len(df):
            value = df[column_name][index]
            if pd.isna(value):
                return default
            return value
        return default
    except:
        return default

# =========================
# Normalize label from any model output
# =========================
def normalize_label(raw_label: str) -> str:
    """
    Tries multiple normalization strategies to map a raw HF label
    to one of our known class_names.
    """
    # Step 1: direct lowercase match
    key = raw_label.strip().lower()
    if key in HF_LABEL_MAP:
        return HF_LABEL_MAP[key]

    # Step 2: replace underscores with spaces and try again
    key_spaced = key.replace("_", " ")
    if key_spaced in HF_LABEL_MAP:
        return HF_LABEL_MAP[key_spaced]

    # Step 3: partial match — check if any known label is contained
    for map_key, mapped_val in HF_LABEL_MAP.items():
        if map_key in key or key in map_key:
            return mapped_val

    # Step 4: try to reconstruct into class_name format
    # e.g. "Corn Common Rust" → "Corn___Common_Rust"
    for cls in class_names:
        cls_readable = cls.replace("___", " ").replace("_", " ").lower()
        if cls_readable == key or cls_readable == key_spaced:
            return cls

    # Step 5: not recognized → Invalid
    print(f"⚠️ Unknown label not in map: '{raw_label}' → marking as Invalid")
    return "Invalid"

# =========================
# Format prediction label for UI
# =========================
def format_prediction_label(label):
    try:
        if label == "Invalid":
            return "❌ Invalid Image"
        parts = label.split("___")
        if len(parts) == 2:
            crop = parts[0]
            disease = parts[1].replace("_", " ")
            if disease.lower() == "healthy":
                return f"{crop} : Healthy ✅"
            return f"{crop} : {disease}"
        return label.replace("_", " ")
    except:
        return label

# =========================
# Find CSV index from class_names
# =========================
def find_matching_index(predicted_label):
    try:
        return class_names.index(predicted_label)
    except ValueError:
        return 0

# =========================
# Get local advisory
# =========================
def get_smart_advisory(predicted_label):
    return SMART_ADVISORY.get(predicted_label, {
        "status": "Unknown",
        "severity": "Unknown",
        "summary": "No detailed advisory available for this prediction.",
        "water": "Maintain balanced irrigation and avoid overwatering.",
        "fertilizer": "Use balanced NPK fertilizer.",
        "nitrogen": "Apply nitrogen in moderate split doses.",
        "spray": "Consult local agricultural expert if symptoms increase.",
        "safety": "Keep field clean and monitor plant condition regularly.",
        "care_plan": "Observe crop daily and maintain proper field management."
    })

# =========================
# Hugging Face Prediction — with model fallback chain
# =========================
def hf_predict(image_path):
    if client is None:
        return None, 0, [], "HF_TOKEN not found in .env file"

    last_error = "Unknown error"

    for model_name in HF_MODELS:
        try:
            print(f"\n🔄 Trying model: {model_name}")
            output = client.image_classification(
                str(image_path),
                model=model_name
            )

            if not output or len(output) == 0:
                print(f"⚠️ No output from {model_name}, trying next...")
                continue

            top_predictions = []

            print(f"\n🌿 Raw predictions from {model_name}:")
            for item in output[:10]:
                raw_label = str(item.label).strip()
                score = float(item.score)
                mapped_label = normalize_label(raw_label)
                top_predictions.append((mapped_label, score))
                print(f"  {raw_label} → {mapped_label} : {score:.4f}")

            # Filter out Invalid predictions from top picks
            valid_predictions = [(lbl, sc) for lbl, sc in top_predictions if lbl != "Invalid"]

            if not valid_predictions:
                print(f"⚠️ All predictions mapped to Invalid from {model_name}")
                continue

            best_label = valid_predictions[0][0]
            confidence = round(valid_predictions[0][1], 4)

            # Apply confidence threshold
            if confidence < CONFIDENCE_THRESHOLD:
                print(f"⚠️ Confidence {confidence} below threshold {CONFIDENCE_THRESHOLD}, trying next model...")
                last_error = f"Low confidence ({confidence:.0%}) from {model_name}"
                continue

            print(f"✅ Using model: {model_name} | Label: {best_label} | Confidence: {confidence:.2%}")
            return best_label, confidence, top_predictions, None

        except Exception as e:
            last_error = f"Model {model_name} error: {str(e)}"
            print(f"❌ {last_error}")
            continue

    # All models failed
    return "Invalid", 0, [], f"All models failed. Last error: {last_error}"

# =========================
# Routes
# =========================
@app.route('/')
def home_page():
    return render_template('home.html')

@app.route('/index')
def ai_engine_page():
    return render_template('index.html')

@app.route('/submit', methods=['GET', 'POST'])
def submit():
    if request.method == 'POST':
        try:
            # Check image upload
            if 'image' not in request.files:
                return "❌ No image uploaded"

            image = request.files['image']

            if image.filename == '':
                return "❌ No image selected"

            filename = secure_filename(image.filename)
            if filename == "":
                return "❌ Invalid file name"

            # Validate file extension
            allowed_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
            file_ext = Path(filename).suffix.lower()
            if file_ext not in allowed_extensions:
                return render_template(
                    'submit.html',
                    title="❌ Invalid File",
                    desc="Only image files are supported.",
                    prevent="Please upload a JPG, PNG, or WebP image.",
                    pred="N/A",
                    confidence=0,
                    sname="Not Available",
                    simage="",
                    buy_link="#",
                    uploaded_image="",
                    validation_error="Invalid file type. Please upload a crop leaf image.",
                    advisory=None,
                    top_predictions=[]
                )

            # Save image
            file_path = UPLOAD_FOLDER / filename
            image.save(file_path)

            # Predict
            predicted_label, confidence, top_predictions, error = hf_predict(file_path)

            # Hard failure (API down etc.)
            if error and predicted_label is None:
                return render_template(
                    'submit.html',
                    title="❌ Prediction Failed",
                    desc="Unable to process the image.",
                    prevent="Please try again with a clearer crop leaf image.",
                    pred="N/A",
                    confidence=0,
                    sname="Not Available",
                    simage="",
                    buy_link="#",
                    uploaded_image='static/' + filename,
                    validation_error=error,
                    advisory=None,
                    top_predictions=[]
                )

            # Invalid image
            if predicted_label == "Invalid":
                return render_template(
                    'submit.html',
                    title="❌ Invalid Image",
                    desc="This image does not appear to be a valid crop or leaf image.",
                    prevent="Please upload a clear, close-up photo of a crop leaf.",
                    pred="N/A",
                    confidence=confidence,
                    sname="Not Available",
                    simage="",
                    buy_link="#",
                    uploaded_image='static/' + filename,
                    validation_error="The AI model could not confidently identify a crop disease in this image.",
                    advisory=None,
                    top_predictions=[]
                )

            print("✅ Final Predicted Label:", predicted_label, "| Confidence:", confidence)

            # Find CSV index
            matched_index = find_matching_index(predicted_label)
            formatted_prediction = format_prediction_label(predicted_label)

            # Fetch CSV data
            desc = get_safe_value(disease_info, 'description', matched_index, "Description not available.")
            prevent = get_safe_value(disease_info, 'Possible Steps', matched_index, "Prevention info not available.")
            sname = get_safe_value(supplement_info, 'supplement name', matched_index, "Supplement not available.")
            simage = get_safe_value(supplement_info, 'supplement image', matched_index, "")
            buy_link = get_safe_value(supplement_info, 'buy link', matched_index, "#")

            advisory = get_smart_advisory(predicted_label)

            # Top 3 valid predictions for UI display
            top3 = [
                {"label": format_prediction_label(lbl), "score": round(sc * 100, 1)}
                for lbl, sc in top_predictions[:5]
                if lbl != "Invalid"
            ][:3]

            return render_template(
                'submit.html',
                title=formatted_prediction,
                desc=desc,
                prevent=prevent,
                pred=matched_index,
                confidence=round(confidence * 100, 1),
                sname=sname,
                simage=simage,
                buy_link=buy_link,
                uploaded_image='static/' + filename,
                validation_error=None,
                advisory=advisory,
                top_predictions=top3
            )

        except Exception as e:
            print("❌ Submit Route Error:", e)
            return f"❌ Error: {str(e)}"

    return render_template('index.html')


@app.route('/market')
def market():
    return render_template(
        'market.html',
        supplement_image=list(supplement_info['supplement image']) if not supplement_info.empty and 'supplement image' in supplement_info.columns else [],
        supplement_name=list(supplement_info['supplement name']) if not supplement_info.empty and 'supplement name' in supplement_info.columns else [],
        disease=list(disease_info['disease_name']) if not disease_info.empty and 'disease_name' in disease_info.columns else [],
        buy=list(supplement_info['buy link']) if not supplement_info.empty and 'buy link' in supplement_info.columns else []
    )


@app.errorhandler(404)
def handle_404(e):
    if request.path.startswith('/hybridaction/'):
        return '', 204
    return render_template('404.html'), 404


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)