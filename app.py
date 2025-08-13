from flask import Flask, render_template, request, redirect, url_for, send_from_directory
import os
import pandas as pd
import numpy as np
import emoji
import collections
import regex
import re
import nltk
from nltk.corpus import stopwords
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import base64
from io import BytesIO
import utils 

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['ALLOWED_EXTENSIONS'] = {'txt'}

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

def allowed_file(filename):
    return '.' in filename and \
            filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return redirect(request.url)
    
    file = request.files['file']
    if file.filename == '':
        return redirect(request.url)
    
    if file and allowed_file(file.filename):
        filename = os.path.join(app.config['UPLOAD_FOLDER'], 'whatsapp_chat.txt')
        file.save(filename)
        
        df = utils.process_whatsapp_file(filename)
        stats = utils.calculate_stats(df)
        graphs = utils.generate_graphs(df)
        
        return render_template('results.html', stats=stats, graphs=graphs)
    
    return redirect(request.url)

@app.route('/static/<path:path>')
def send_static(path):
    return send_from_directory('static', path)

if __name__ == '__main__':
    app.run(debug=True)