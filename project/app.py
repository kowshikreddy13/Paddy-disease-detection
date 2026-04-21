from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from utils.model_loader import ModelEnsemble
import os
import uuid

app = Flask(__name__, template_folder='templates', static_folder='static')
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


THIS_DIR = os.path.dirname(__file__)
MODEL_DIR = os.path.abspath(os.path.join(THIS_DIR, '..', 'models'))

cnn_finetuned = os.path.join(MODEL_DIR, 'cnn_paddy_disease_finetuned.h5')
cnn_original = os.path.join(MODEL_DIR, 'cnn_paddy_disease.h5')
cnn_path = cnn_finetuned if os.path.exists(cnn_finetuned) else cnn_original
vit_path = os.path.join(MODEL_DIR, 'vit_paddy_doctor_finetuned-1.pth')

ensemble = ModelEnsemble(cnn_path=cnn_path, vit_path=vit_path, device='cpu')


def parse_weights(s):
    try:
        parts = [float(x) for x in s.split(',')]
        if len(parts) >= 2:
            total = sum(parts[:2])
            if total == 0:
                return (1.0, 0.0)
            return (parts[0]/total, parts[1]/total)
    except Exception:
        pass
    return None

env_w = os.getenv('ENSEMBLE_WEIGHTS')
WEIGHTS = parse_weights(env_w) if env_w else (0.6, 0.4)


@app.route('/admin/set_weights', methods=['POST'])
def set_weights():
    """Admin route to update ensemble weights at runtime. POST JSON: {"cnn":0.6,"vit":0.4}"""
    try:
        data = request.get_json(force=True)
        c = float(data.get('cnn', 1.0))
        v = float(data.get('vit', 0.0))
        total = c + v
        if total == 0:
            return jsonify({'error': 'weights sum to zero'}), 400
        global WEIGHTS
        WEIGHTS = (c/total, v/total)
        return jsonify({'weights': WEIGHTS})
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/')
def index():
    return render_template('about.html')


@app.route('/diagnosis')
def diagnosis():
    return render_template('index.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/recommendations')
def recommendations():
    data = []
    if ensemble.class_names:
        for cls in ensemble.class_names:
            recs = ensemble.get_recommendations(cls)
            data.append({'name': cls, 'recs': recs})
    return render_template('recommendations.html', diseases=data)


@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400

    # avoid caching/collision by giving each upload a unique filename
    orig = secure_filename(file.filename)
    unique_name = f"{uuid.uuid4().hex}_{orig}" if orig else uuid.uuid4().hex
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_name)
    file.save(save_path)

    try:
        data = ensemble.predict_probs(save_path, weights=WEIGHTS)
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        try:
            os.remove(save_path)
        except Exception:
            pass

    # compute probabilities and choose top index
    probs = data['final_probs']
    max_idx = int(probs.index(max(probs)))
    predicted_label = ensemble.class_names[max_idx] if max_idx < len(ensemble.class_names) else data['label']

    # the previous version applied an ad‑hoc correction based on hardcoded
    # probability thresholds and incorrect index references. those
    # heuristics were causing the model to never return certain labels
    # (e.g. Tungro, Bacterial Leaf Blight, Panicle Blight) and also
    # produced surprising results for new images from outside the
    # training/validation set.  To keep correct predictions unchanged we
    # simply trust the ensemble output directly.  Users are warned when
    # the confidence is low so they know results may be unreliable.

    confidence = data['confidence']

    # build probability table for front-end
    prob_table = {cls: round(float(p) * 100, 2) for cls, p in zip(ensemble.class_names, probs)}
    low_conf = confidence < 0.5  # arbitrary threshold; tweak as needed

    try:
        recs = ensemble.get_recommendations(predicted_label)
    except Exception:
        recs = []

    return jsonify({
        'disease': predicted_label,
        'confidence': round(float(confidence) * 100, 2),
        'recommendations': recs,
        'probs': prob_table,
        'low_confidence': low_conf,
    })


@app.route('/debug_predict', methods=['POST'])
def debug_predict():
    """Return per-model probabilities and final ensemble probabilities for debugging."""
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400

    orig = secure_filename(file.filename)
    unique_name = f"{uuid.uuid4().hex}_{orig}" if orig else uuid.uuid4().hex
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_name)
    file.save(save_path)

    try:
        data = ensemble.predict_probs(save_path, weights=WEIGHTS)
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        try:
            os.remove(save_path)
        except Exception:
            pass

 
    probs = data['final_probs']
    max_idx = int(probs.index(max(probs)))
    predicted_label = ensemble.class_names[max_idx] if max_idx < len(ensemble.class_names) else data['label']
    # same reasoning as in /predict above; drop the ad‑hoc corrections

    # include same helper information as normal predict endpoint
    prob_table = {cls: round(float(p) * 100, 4) for cls, p in zip(ensemble.class_names, data['final_probs'])}
    low_conf = data['confidence'] < 0.5
    out = {
        'label': predicted_label,
        'confidence': round(float(data['confidence']) * 100, 4),
        'final_probs': [round(float(x) * 100, 6) for x in data['final_probs']],
        'cnn_probs': [round(float(x) * 100, 6) for x in data['cnn_probs']] if data.get('cnn_probs') else None,
        'vit_probs': [round(float(x) * 100, 6) for x in data['vit_probs']] if data.get('vit_probs') else None,
        'probs': prob_table,
        'low_confidence': low_conf,
    }
    try:
        out['recommendations'] = ensemble.get_recommendations(predicted_label)
    except Exception:
        out['recommendations'] = []

    return jsonify(out)


@app.route('/model_info', methods=['GET'])
def model_info():
    info = ensemble.get_model_info()
    info['class_names'] = ensemble.class_names
    return jsonify(info)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
