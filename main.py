# -*- coding: utf-8 -*-
import torch
from transformers import AutoTokenizer
from faster_whisper import WhisperModel
from fastt5 import OnnxT5  # Для оптимизированного T5 с ONNX
import json
import time
import os
from pathlib import Path
import logging
from functools import lru_cache
import gc

# Настройка окружения
cpu_count = os.cpu_count() or 1
os.environ["OMP_NUM_THREADS"] = str(cpu_count)
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
torch.set_num_threads(cpu_count)

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("service.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

WHISPER_MODEL_PATH = "base"

class T5WhisperPipeline:
    def __init__(self, model_path: str, whisper_model: str):
        self.device = self._detect_device()
        self.model_path = model_path
        self.whisper_model = whisper_model
        self._init_models()
        self._warmup_models()

    def _detect_device(self) -> str:
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            return "cuda"
        return "cpu"

    def _init_models(self):
        start_time = time.time()
        
        # Whisper
        logger.info("Инициализация Whisper...")
        t0 = time.perf_counter()
        self.whisper = WhisperModel(
            model_size_or_path=self.whisper_model,
            device=self.device,
            compute_type="int8" if self.device == "cpu" else "float16"
        )
        logger.info(f"Whisper готов за {time.perf_counter()-t0:.2f}s | Device: {self.device}")

        # T5 with fastT5 (ONNX)
        logger.info("Инициализация T5...")
        t1 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, use_fast=False, local_files_only=True)
        self.model = OnnxT5(self.model_path, onnx_model='onnx_model')  # Используем экспортированную ONNX-модель
        logger.info(f"T5 готов за {time.perf_counter()-t1:.2f}s | Device: {self.device}")
        self._load_duration = time.time() - start_time
        logger.info(f"Модели загружены за {self._load_duration:.2f} сек")

    def _warmup_models(self):
        logger.info("Прогрев моделей...")
        warmup_text = "Тест"
        self.predict_json(warmup_text)
        logger.info("Прогрев завершен")

    def transcribe(self, audio_path: str) -> str:
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Аудиофайл не найден: {audio_path}")
        
        t0 = time.perf_counter()
        segments, _ = self.whisper.transcribe(
            audio_path,
            beam_size=1,  # Greedy для скорости
            language="ru",
            vad_filter=False,  # Отключено для ускорения
            without_timestamps=True,
            compression_ratio_threshold=1.8
        )
        text = " ".join(segment.text for segment in segments)
        logger.debug(f"Транскрипция {Path(audio_path).name} за {time.perf_counter()-t0:.2f}s")
        return text

    def predict_json(self, text: str) -> dict:
        if not text or text.isspace():
            logging.warning("Пустой текст на входе.")
            return {"error": "empty_text", "raw_text": ""}

        logging.info(f"Входящий текст: '{text}'")
        t0 = time.perf_counter()
        
        result = self.model.generate(
            text,
            max_length=128,
            num_beams=1,  # Greedy для скорости
            repetition_penalty=1.2
        )
        decoded = result[0]
        logging.info(f"Текст T5: '{decoded}'")

        fixed_output = decoded if decoded.startswith("{") else "{" + decoded
        fixed_output = fixed_output if fixed_output.endswith("}") else fixed_output + "}"
        
        try:
            result = json.loads(fixed_output)
        except json.JSONDecodeError as e:
            logging.error(f"Ошибка JSON: {e}")
            result = {"raw_text": decoded, "error": "invalid_json"}

        logging.debug(f"Обработка текста за {time.perf_counter()-t0:.2f}s")
        return result


    def process(self, audio_path: str) -> dict:
        """Обработка одного аудиофайла"""
        if not os.path.exists(audio_path):
            return {
                "status": "error",
                "error": f"Файл не найден: {audio_path}",
                "file": Path(audio_path).name
            }
        
        try:
            text = self.transcribe(audio_path)
            result = self.predict_json(text)
            return {
                "status": "success",
                "text": text,
                "result": result,
                "file": Path(audio_path).name
            }
        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
                "file": Path(audio_path).name
            }
        finally:
            self.cleanup()

    def batch_process(self, audio_paths: list) -> list:
        """Пакетная обработка файлов"""
        t_start = time.perf_counter()
        results = []
        
        for path in audio_paths:
            if not os.path.exists(path):
                results.append({
                    "file": Path(path).name,
                    "error": f"Файл не найден: {path}",
                    "status": "failed"
                })
                continue
            try:
                text = self.transcribe(path)
                result = self.predict_json(text)
                results.append({
                    "file": Path(path).name,
                    "text": text,
                    "result": result,
                    "status": "success"
                })
            except Exception as e:
                results.append({
                    "file": Path(path).name,
                    "error": str(e),
                    "status": "failed"
                })
            finally:
                self.cleanup()
        
        logger.info(f"Обработано {len(audio_paths)} файлов за {time.perf_counter()-t_start:.2f}s")
        return results

    def cleanup(self):
        """Очистка памяти"""
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()
        logger.info("Память очищена")
    
# Глобальный кэшированный процессор
@lru_cache(maxsize=1)
def get_processor() -> T5WhisperPipeline:
    return T5WhisperPipeline(T5_MODEL_PATH, WHISPER_MODEL_PATH)

if __name__ == "__main__":
    processor = get_processor()
    test_file = str(Path(__file__).parent / "test_audio.wav")
    
    if os.path.exists(test_file):
        result = processor.process(test_file)
        logger.info(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        logger.warning(f"Тестовый файл не найден: {test_file}")
