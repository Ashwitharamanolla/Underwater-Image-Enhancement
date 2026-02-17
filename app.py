from flask import Flask, render_template, request
import os
from werkzeug.utils import secure_filename
from uieformer_numpy import enhance_image

app = Flask(__name__)

app.config['UPLOAD_FOLDER'] = 'static/uploaded'
app.config['OUTPUT_FOLDER'] = 'static/output'

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)


@app.route('/')
def index():
    return render_template("index.html",
                           enhanced=None,
                           ssim=None,
                           mse=None,
                           psnr=None,
                           issues=None,
                           graph=None)


@app.route('/upload', methods=['POST'])
def upload():

    file = request.files['image']
    filename = secure_filename(file.filename)

    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(upload_path)

    output_filename = "enhanced_" + filename
    output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)

    ssim_score, issues, mse, psnr, graph_path = enhance_image(upload_path, output_path)

    return render_template("index.html",
                           enhanced=output_filename,
                           ssim=ssim_score,
                           mse=mse,
                           psnr=psnr,
                           issues=issues,
                           graph="graph.png")


if __name__ == '__main__':
    app.run(debug=True)
