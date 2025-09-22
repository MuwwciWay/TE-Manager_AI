# -*- coding: utf-8 -*-
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
import os
import time
import logging
from pathlib import Path
from waitress import serve
from main import T5WhisperPipeline, get_processor
from pydub import AudioSegment
import torch
import sys
import gc
import warnings
import json
import tempfile

warnings.filterwarnings("ignore", category=UserWarning, module="ctranslate2")

# Оптимизация CPU
cpu_count = os.cpu_count() or 1
os.environ["OMP_NUM_THREADS"] = str(cpu_count)
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
torch.set_num_threads(min(8, cpu_count))

# Настройка кодировки для Windows
if sys.platform == "win32":
    os.system("chcp 65001 > nul")  
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

app = Flask(__name__)

@app.route('/')
def home():
    return "Flask App is running! Проверка связи."

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("api.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Инициализация процессора
processor = get_processor()

# Конфигурация загрузки файлов
UPLOAD_FOLDER = Path("uploads")
UPLOAD_FOLDER.mkdir(exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB

ALLOWED_EXTENSIONS = {'wav', 'mp3', 'ogg', 'm4a'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_audio(audio_path: str) -> str:
    """Оптимизация аудиофайла перед обработкой"""
    try:
        audio = AudioSegment.from_file(audio_path)
        audio = audio.set_frame_rate(16000).set_channels(1).normalize()
        output_path = str(Path(audio_path).with_suffix('.optimized.wav'))
        audio.export(output_path, format="wav")
        return output_path
    except Exception as e:
        logger.warning(f"Ошибка оптимизации аудио: {e}, используется оригинал")
        return audio_path

@app.route('/process', methods=['POST'])
def process_audio():
    # Проверяем, что в запросе есть файл с именем 'audio'
    if 'audio' not in request.files:
        return jsonify({"error": "No audio file provided"}), 400
    
    # Получаем файл из запроса
    file = request.files['audio']

    # Сохранение аудиофайла во временный файл
    with tempfile.NamedTemporaryFile(delete=False, suffix='.ogg') as temp_audio_file:
        temp_audio_file.write(file.read())
        temp_file_path = temp_audio_file.name

        try:
            # Обработка аудиофайла
            start_time = time.time()
            result = processor.process(temp_file_path)
            end_time = time.time()
            
            # Поскольку 'result' уже является словарем, мы можем вернуть его напрямую
            return jsonify(result)

        except Exception as e:
            logger.error(f"Произошла ошибка при обработке: {e}")
            return jsonify({"status": "error", "message": str(e)}), 500
        finally:
            # Этот блок гарантированно выполнится, даже если произошла ошибка
            if os.path.exists(temp_file_path):
                os.remove(temp_file_path)
                
@app.route('/system-info')
def system_info():
    return jsonify({
        'status': 'ready',
        'load_time': getattr(processor, '_load_duration', 0.0),
        'models': {
            'whisper': {
                'type': 'faster-whisper',
                'path': processor.whisper_model,
                'device': processor.device
            },
            't5': {
                'type': 'fine-tuned',
                'path': processor.model_path,
                'device': processor.device
            }
        },
        'optimizations': {
            'cpu_threads': cpu_count,
            'whisper_beam_size': 1,
            't5_num_beams': 1,
            'quantization': 'int8'
        }
    })

@app.route('/health')
def health_check():
    return jsonify({'status': 'healthy', 'timestamp': time.time()})

if __name__ == '__main__':
    logger.info("Запуск оптимизированного сервера обработки аудио")
    logger.info(f"Модели загружены за {processor._load_duration:.2f} сек")
    logger.info(f"Whisper device: {processor.device}")
    logger.info(f"T5 device: {processor.device}")
    
    if os.getenv('FLASK_ENV') == 'development':
        logger.info("Режим разработки на порту 5000")
        app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
    else:
        logger.info("Продакшен режим (Waitress, 8 потоков)")
        serve(
            app,
            host='0.0.0.0',
            port=5000,
            threads=8,
            channel_timeout=300
        )
