# -*- coding: utf-8 -*-
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
import os
import time
import logging
from pathlib import Path
from waitress import serve

from main import T5WhisperPipeline
from pydub import AudioSegment
import torch
import sys
import io
import json
import warnings
import gc

warnings.filterwarnings("ignore", category=UserWarning, module="ctranslate2")

cpu_count = os.cpu_count() or 1
os.environ["OMP_NUM_THREADS"] = str(cpu_count)
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
torch.set_num_threads(cpu_count)

app = Flask(__name__)

@app.route('/')
def home():
    return "Flask App is running! Проверка связи."

# Настройка UTF-8 для потоков вывода
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("api.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# --- ИСПРАВЛЕННЫЙ ПУТЬ: используем абсолютный путь к папке models ---
T5_MODEL_PATH = "/home/te-manager/release_1/models"

class OptimizedTaskProcessor(T5WhisperPipeline):
    def __init__(self):
        self._init_start = time.time()
        super().__init__(model_path=T5_MODEL_PATH, whisper_model="base")
        self._load_duration = time.time() - self._init_start
        logger.info(f"Модели загружены за {self._load_duration:.2f} сек")

    def preprocess_audio(self, audio_path: str) -> str:
        try:
            audio = AudioSegment.from_file(audio_path)
            if audio.frame_rate == 16000 and audio.channels == 1:
                logger.debug(f"Пропуск предобработки для {audio_path}: уже 16kHz/mono")
                return audio_path
            output_path = str(Path(audio_path).with_name(f"preprocessed_{secure_filename(Path(audio_path).name)}.wav"))
            audio = audio.set_frame_rate(16000).set_channels(1)
            audio.export(output_path, format="wav")
            return output_path
        except Exception as e:
            logger.warning(f"Ошибка оптимизации аудио: {e}, используется оригинал")
            return audio_path

    def transcribe(self, audio_path: str) -> str:
        start_time = time.perf_counter()
        optimized_path = self.preprocess_audio(audio_path)
        
        try:
            segments, _ = self.whisper.transcribe(
                optimized_path,
                beam_size=1,  # Greedy
                language="ru",
                vad_filter=False,  # Отключено
                without_timestamps=True,
                compression_ratio_threshold=1.8
            )
            text = " ".join(segment.text for segment in segments)
            logger.debug(f"Транскрипция {Path(audio_path).name} за {time.perf_counter() - start_time:.2f} сек")
            return text
        finally:
            if optimized_path != audio_path:
                Path(optimized_path).unlink(missing_ok=True)

    def _get_whisper_device(self) -> str:
        return self.device

# Инициализация процессора
processor = OptimizedTaskProcessor()

# Конфигурация загрузки файлов
UPLOAD_FOLDER = Path("uploads")
UPLOAD_FOLDER.mkdir(exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

ALLOWED_EXTENSIONS = {'wav', 'mp3', 'ogg'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/process-audio', methods=['POST'])
def process_audio():
    start_time = time.time()
    metrics = {
        'audio_preprocess': None,
        'transcription': None,
        'text_processing': None,
        'total': None
    }
    
    if 'audio' not in request.files:
        logger.warning("Не получен аудиофайл")
        return jsonify({'error': 'No audio file uploaded'}), 400
    
    audio_file = request.files['audio']
    if not audio_file or not allowed_file(audio_file.filename):
        logger.warning(f"Недопустимый формат файла: {audio_file.filename}")
        return jsonify({'error': 'Invalid file format'}), 400

    filename = secure_filename(audio_file.filename)
    audio_path = UPLOAD_FOLDER / filename
    
    try:
        audio_file.save(audio_path)
        metrics['audio_preprocess'] = time.time() - start_time
        
        transcribe_start = time.time()
        text = processor.transcribe(str(audio_path))
        metrics['transcription'] = time.time() - transcribe_start
        
        processing_start = time.time()
        result = processor.predict_json(text)
        metrics['text_processing'] = time.time() - processing_start
        
        audio_path.unlink(missing_ok=True)
        
        metrics['total'] = time.time() - start_time
        logger.info(
            f"Метрики выполнения:\n"
            f"  Подготовка аудио: {metrics['audio_preprocess']:.2f} сек\n"
            f"  Транскрипция: {metrics['transcription']:.2f} сек\n"
            f"  Обработка текста: {metrics['text_processing']:.2f} сек\n"
            f"  Общее время: {metrics['total']:.2f} сек"
        )
        
        return jsonify({
            'result': result,
            'metrics': metrics
        })
        
    except Exception as e:
        logger.error(f"Ошибка обработки: {str(e)}", exc_info=True)
        audio_path.unlink(missing_ok=True)
        return jsonify({
            'error': str(e),
            'metrics': metrics
        }), 500
    finally:
        processor.cleanup()

@app.route('/system-info')
def system_info():
    return jsonify({
        'models': {
            'whisper': {
                'type': 'faster-whisper',
                'device': processor._get_whisper_device()
            },
            't5': {
                'device': processor.device
            }
        },
        'load_time': processor._load_duration,
        'optimizations': {
            'audio_preprocessing': True,
            'whisper_beam_size': 3,
            't5_num_beams': 2,
            't5_quantization': 'dynamic' if processor.device == 'cpu' else 'FP16',
            'mobile_optimized': Path(processor.model_path).joinpath("optimized_model.pt").exists()
        }
    })

if __name__ == '__main__':
    logger.info("Запуск оптимизированного сервера")
    
    if os.getenv('FLASK_DEBUG') == '1':
        logger.info("Режим разработки")
        app.run(host='0.0.0.0', port=5000, debug=True)
    else:
        logger.info("Продакшен режим (10 потоков)")
        serve(
            app,
            host='0.0.0.0',
            port=5000,
            threads=16,
            channel_timeout=600,
            asyncore_use_poll=True
        )
