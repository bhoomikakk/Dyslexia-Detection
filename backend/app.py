from flask import Flask, request, jsonify
import joblib
import pandas as pd
import os

from handwriting_analyzer import (
    ImageValidationError,
    analyze_handwriting_image,
    combine_assessments,
)
from ml.inference import get_model_status, preload_models

# Configure Flask to serve the React frontend build folder
frontend_dist = os.path.join(os.path.dirname(__file__), '..', 'frontend', 'dist')
app = Flask(__name__, static_folder=frontend_dist, static_url_path='')
app.config['MAX_CONTENT_LENGTH'] = 12 * 1024 * 1024  # 12 MB upload guard

# Load the game assessment Random Forest model and preload handwriting Deep Learning models once at startup
model_path = os.path.join(os.path.dirname(__file__), 'best_rfc.joblib')
model = joblib.load(model_path)
preload_models()


@app.errorhandler(413)
def handle_file_too_large(_err):
    return jsonify({'success': False, 'error': 'Image file exceeds the maximum upload limit (10 MB).'}), 413

@app.route('/')
def home():
    """
    Serve the React frontend home page.
    """
    if not os.path.exists(os.path.join(frontend_dist, 'index.html')):
        return "React frontend is not built. Please run 'npm run build' inside the 'frontend' directory.", 500
    return app.send_static_file('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Handle form submission, process input data, and return the prediction.
    """
    if request.method == 'POST':
        try:
            # Handle both JSON payloads and URL-encoded/Multipart form data
            if request.is_json:
                data = request.get_json()
            else:
                data = request.form.to_dict()
                
            df = pd.DataFrame([data])
            
            # Reorder columns to match the exact feature order the model was trained on
            expected_features = [
                'Gender', 'Age',
                'Avg_Clicks', 'Avg_Hits', 'Avg_Misses', 
                'Avg_Score', 'Avg_Accuracy', 'Avg_Missrate'
              ]
            df = df[expected_features]
            df = df.astype(float)
            
            # Get probability scores
            probabilities = model.predict_proba(df)[0]
            
            # Clinical safety override: If the child made clicks and has more misses than hits, 
            # or if their accuracy is below 50% (indicating severe letter/visual confusion),
            # classify them as high risk ("Dyslexic") to prioritize screening sensitivity.
            avg_clicks = float(data.get('Avg_Clicks', 0))
            avg_misses = float(data.get('Avg_Misses', 0))
            avg_hits = float(data.get('Avg_Hits', 0))
            avg_accuracy = float(data.get('Avg_Accuracy', 1.0))
            
            if avg_clicks > 0 and (avg_misses > avg_hits or avg_accuracy < 0.5):
                result = "Dyslexic"
            else:
                # Since the dataset is highly imbalanced, using a standard 0.5 threshold causes 
                # the model to almost never predict Dyslexia. We use an optimized threshold 
                # of 0.25 to detect dyslexic children correctly (maximizing screening sensitivity).
                result = "Dyslexic" if probabilities[1] >= 0.25 else "Not Dyslexic"
            
            return jsonify({'prediction': result})
            
        except Exception as e:
            return jsonify({'error': str(e)}), 400


@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint for backend services."""
    return jsonify({
        'status': 'ok',
        'modules': ['game_assessment', 'handwriting_analysis'],
        'dl_models': get_model_status(),
    })


@app.route('/api/handwriting/analyze', methods=['POST'])
def analyze_handwriting():
    """
    Accept a JPG, JPEG, or PNG handwriting sample, validate it, and return
    AI/ML computer-vision & OCR screening observations.
    """
    if 'image' not in request.files:
        return jsonify({'success': False, 'error': 'No image file provided. Please upload a JPG or PNG sample.'}), 400

    uploaded = request.files['image']
    if not uploaded or not uploaded.filename:
        return jsonify({'success': False, 'error': 'No image selected. Please choose a handwriting photo.'}), 400

    try:
        file_bytes = uploaded.read()
        result = analyze_handwriting_image(
            file_bytes=file_bytes,
            filename=uploaded.filename,
            mimetype=uploaded.mimetype,
        )
        return jsonify(result)
    except ImageValidationError as exc:
        return jsonify({'success': False, 'error': str(exc)}), 400
    except Exception as exc:
        return jsonify({'success': False, 'error': f'Unexpected error while analyzing handwriting: {exc}'}), 500


@app.route('/api/combined-assessment', methods=['POST'])
def combined_assessment():
    """
    Combine Game Assessment and Handwriting Analysis results into unified
    screening observations and a student-friendly report.
    """
    try:
        payload = request.get_json(silent=True) or {}
        result = combine_assessments(
            game_result=payload.get('game_result'),
            handwriting_result=payload.get('handwriting_result'),
        )
        return jsonify(result)
    except ImageValidationError as exc:
        return jsonify({'success': False, 'error': str(exc)}), 400
    except Exception as exc:
        return jsonify({'success': False, 'error': f'Failed to generate combined report: {exc}'}), 500


if __name__ == '__main__':
    app.run(debug=True)
