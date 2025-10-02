# -*- coding: utf-8 -*-
import os
import sys
import time
import tempfile
import logging
import warnings
from pathlib import Path

import torch
from pydub import AudioSegment
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import uvicorn

from main import get_processor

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

# Логирование
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("api.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# FastAPI app
app = FastAPI(
    title="ML API (Whisper + T5)",
    description="Сервис для обработки аудиофайлов",
    version="1.0.0"
)

# ML-процессор
processor = get_processor()

# Допустимые расширения
ALLOWED_EXTENSIONS = {"wav", "mp3", "ogg", "m4a"}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_audio(audio_path: str) -> str:
    """Оптимизация аудиофайла перед обработкой"""
    try:
        audio = AudioSegment.from_file(audio_path)
        audio = audio.set_frame_rate(16000).set_channels(1).normalize()
        output_path = str(Path(audio_path).with_suffix(".optimized.wav"))
        audio.export(output_path, format="wav")
        return output_path
    except Exception as e:
        logger.warning(f"Ошибка оптимизации аудио: {e}, используется оригинал")
        return audio_path


@app.get("/")
def home():
    return {"message": "FastAPI App is running! Проверка связи."}


@app.post("/process")
async def process_audio(file: UploadFile = File(...)):
    """Обработка аудиофайла через ML пайплайн"""
    if not allowed_file(file.filename):
        return JSONResponse(content={"error": "Неподдерживаемый формат файла"}, status_code=400)

    # сохраняем во временный файл
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    optimized_path = tmp_path
    try:
        # оптимизация аудио
        optimized_path = preprocess_audio(tmp_path)

        start_time = time.time()
        result = processor.process(optimized_path)
        result["metrics"]["total_request_time"] = time.time() - start_time
        return JSONResponse(content=result)

    except Exception as e:
        logger.error(f"Ошибка при обработке: {e}")
        return JSONResponse(content={"status": "error", "message": str(e)}, status_code=500)

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        if os.path.exists(optimized_path) and optimized_path != tmp_path:
            os.remove(optimized_path)


@app.get("/system-info")
def system_info():
    return {
        "status": "ready",
        "load_time": getattr(processor, "_load_duration", 0.0),
        "models": {
            "whisper": {
                "type": "faster-whisper",
                "path": processor.whisper_model,
                "device": processor.device
            },
            "t5": {
                "type": "fine-tuned",
                "path": processor.model_path,
                "device": processor.device
            }
        },
        "optimizations": {
            "cpu_threads": cpu_count,
            "whisper_beam_size": 1,
            "t5_num_beams": 1,
            "quantization": "int8"
        }
    }


@app.get("/health")
def health_check():
    return {"status": "healthy", "timestamp": time.time()}


if __name__ == "__main__":
    logger.info("Запуск FastAPI сервера обработки аудио")
    uvicorn.run(app, host="0.0.0.0", port=8000)
