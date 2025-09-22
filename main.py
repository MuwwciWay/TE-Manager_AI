# -*- coding: utf-8 -*-
import torch
from torch.nn.utils import prune
from transformers import T5ForConditionalGeneration, AutoTokenizer
from faster_whisper import WhisperModel
import json
import time
import os
from pathlib import Path
import logging
from functools import lru_cache
import gc
import shutil
import subprocess
from huggingface_hub import snapshot_download
import psutil
import concurrent.futures
import re
import ast

# Настройка окружения
cpu_count = os.cpu_count() or 1
os.environ["OMP_NUM_THREADS"] = str(cpu_count)
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
torch.set_num_threads(cpu_count)

# Настройка кодировки для Windows
import sys
if sys.platform == "win32":
    os.system("chcp 65001 > nul")  # UTF-8
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

# Логирование
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("service.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Пути к моделям
T5_MODEL_PATH = os.getenv("T5_MODEL_PATH", r"/home/te-manager/release_1/models/rut5_finetuned")
WHISPER_MODEL_PATH = os.getenv("WHISPER_MODEL_PATH", "whisper-small-ct2")

def download_whisper_model():
    model_dir = Path(WHISPER_MODEL_PATH)
    required_files = ["model.bin", "config.json", "vocabulary.json"]
    
    if not model_dir.exists() or not all((model_dir / f).exists() for f in required_files):
        logger.info(f"Модель whisper-small отсутствует или неполная в {WHISPER_MODEL_PATH}. Начинаю скачивание и конвертацию...")
        max_retries = 3
        for attempt in range(1, max_retries + 1):
            try:
                if model_dir.exists():
                    shutil.rmtree(model_dir)
                model_dir.mkdir(parents=True, exist_ok=True)
                
                temp_dir = Path("temp_whisper_model")
                if temp_dir.exists():
                    shutil.rmtree(temp_dir)
                temp_dir.mkdir(parents=True, exist_ok=True)
                
                logger.info(f"Попытка {attempt}/{max_retries}: Скачивание openai/whisper-small...")
                snapshot_download(
                    repo_id="openai/whisper-small",
                    local_dir=str(temp_dir),
                    local_dir_use_symlinks=False,
                    max_workers=4,
                    force_download=True
                )
                logger.info("Скачивание завершено. Начинаю конвертацию в формат CTranslate2...")
                subprocess.run(
                    [
                        "ct2-transformers-converter",
                        "--model", str(temp_dir),
                        "--output_dir", str(model_dir),
                        "--quantization", "int8",
                        "--force"
                    ],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE
                )
                
                if not all((model_dir / f).exists() for f in required_files):
                    raise FileNotFoundError(f"Не удалось создать все необходимые файлы в {WHISPER_MODEL_PATH}")
                
                shutil.rmtree(temp_dir)
                logger.info(f"Модель whisper-small успешно скачана и конвертирована в {WHISPER_MODEL_PATH}")
                break
            except subprocess.CalledProcessError as e:
                logger.error(f"Ошибка конвертации. Выходной код: {e.returncode}. STDOUT: {e.stdout.decode()} STDERR: {e.stderr.decode()}")
                if attempt == max_retries:
                    raise Exception(f"Не удалось конвертировать модель после {max_retries} попыток.")
                time.sleep(5)
            except Exception as e:
                logger.error(f"Попытка {attempt}/{max_retries} не удалась: {str(e)}", exc_info=True)
                if attempt == max_retries:
                    raise Exception(f"Не удалось скачать/конвертировать модель после {max_retries} попыток: {str(e)}")
                time.sleep(5)
    else:
        logger.info(f"Модель whisper-small уже существует в {WHISPER_MODEL_PATH}")

class T5WhisperPipeline:
    
    # Константы для валидации
    VALID_CATEGORIES = {"Друзья", "Семья", "Финансы", "Хобби", "Здоровье", "Работа"}
    VALID_DAYS = {"понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"}
    GLOBAL_TIME_PATTERN = re.compile(
        r"^\s*(?P<day>\d{1,2})[.\-/\s](?P<month>\d{1,2})\s*$"
    )

    def __init__(self, model_path: str = T5_MODEL_PATH, whisper_model: str = WHISPER_MODEL_PATH):
        self.device = self._detect_device()
        self.model_path = model_path
        self.whisper_model = whisper_model
        download_whisper_model()
        self._init_models(local_files_only=True)

    def _detect_device(self) -> str:
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            return "cuda"
        return "cpu"

    def _init_models(self, local_files_only: bool = True, enable_pruning: bool = False, pruning_amount: float = 0.2):
        start_time = time.time()
        
        logger.info("Инициализация Whisper...")
        t0 = time.perf_counter()
        try:
            self.whisper = WhisperModel(
                model_size_or_path=self.whisper_model,
                device=self.device,
                compute_type="int8",
                cpu_threads=4,
                num_workers=1,
                local_files_only=local_files_only
            )
        except Exception as e:
            logger.error(f"Ошибка при инициализации Whisper: {str(e)}", exc_info=True)
            raise
        whisper_load_time = time.perf_counter() - t0
        logger.info(f"Whisper готов за {whisper_load_time:.2f}s | Device: {self.device} | Compute: int8")

        logger.info("Инициализация T5...")
        t1 = time.perf_counter()
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                use_fast=True,
                add_prefix_space=False,
                local_files_only=local_files_only
            )
            
            model_fp32 = T5ForConditionalGeneration.from_pretrained(
                self.model_path,
                torch_dtype=torch.float32,
                local_files_only=local_files_only
            ).eval()
            
            total_params = sum(p.numel() for p in model_fp32.parameters())
            logger.info(f"Общее количество параметров до pruning: {total_params}")

            if enable_pruning:
                logger.info(f"Применяем pruning к линейным слоям ({pruning_amount*100:.0f}% весов)...")
                for name, module in model_fp32.named_modules():
                    if isinstance(module, torch.nn.Linear):
                        prune.l1_unstructured(module, name="weight", amount=pruning_amount)
                        prune.remove(module, "weight")
                pruned_params = sum(p.numel() for p in model_fp32.parameters())
                logger.info(f"Общее количество параметров после pruning: {pruned_params}")

            self.model = torch.quantization.quantize_dynamic(
                model_fp32, {torch.nn.Linear}, dtype=torch.qint8
            )

            if torch.__version__ >= "2.0":
                try:
                    self.model = torch.compile(self.model)
                    logger.info("T5 модель скомпилирована с torch.compile")
                except Exception as e:
                    logger.warning(f"Ошибка при компиляции T5: {str(e)}")
            
        except Exception as e:
            logger.error(f"Ошибка при инициализации T5: {str(e)}", exc_info=True)
            raise
            
        t5_load_time = time.perf_counter() - t1
        logger.info(f"T5 готов за {t5_load_time:.2f}s | Device: {self.device}")
        self._load_duration = time.time() - start_time
        logger.info(f"Модели загружены за {self._load_duration:.2f} сек")
        
        # Сохраняем время загрузки для отчетности
        self.model_load_times = {
            "whisper_load_time": whisper_load_time,
            "t5_load_time": t5_load_time,
            "total_load_time": self._load_duration
        }

    def _log_system_metrics(self):
        cpu_usage = psutil.cpu_percent()
        memory = psutil.virtual_memory()
        metrics = {
            "cpu_usage_percent": cpu_usage,
            "memory_used_percent": memory.percent,
            "memory_used_mb": memory.used / 1024 / 1024
        }
        logger.info(f"Системные метрики: {json.dumps(metrics, indent=2)}")

    def transcribe(self, audio_path: str, beam_size: int = 1, language: str = "ru") -> tuple[str, float]:
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Аудиофайл не найден: {audio_path}")
        
        t0 = time.perf_counter()
        segments, _ = self.whisper.transcribe(
            audio_path,
            beam_size=beam_size,
            language=language,
            vad_filter=False,
            without_timestamps=True,
            compression_ratio_threshold=2.5,
            word_timestamps=False,
            patience=1,
            length_penalty=0.5,
            temperature=0.0
        )
        text = " ".join(segment.text for segment in segments)
        whisper_time = time.perf_counter() - t0
        logger.info(f"Whisper транскрипция выполнена за {whisper_time:.2f}s")
        self._log_system_metrics()
        return text, whisper_time

    def predict_text(self, text: str, max_length: int = 128, max_new_tokens: int = None) -> tuple[str, float]:
        if not text or text.isspace():
            return "", 0.0

        input_tokens = len(self.tokenizer.encode(text))
        if max_new_tokens is None:
            max_new_tokens = 128 if input_tokens < 50 else 256

        try:
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                max_length=max_length,
                truncation=True,
                padding=False,
                add_special_tokens=True
            ).to(self.device)

            t0 = time.perf_counter()
            with torch.inference_mode():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    num_beams=4,
                    do_sample=False,
                    repetition_penalty=1.0,
                    no_repeat_ngram_size=0,
                    num_return_sequences=1,
                    output_scores=False,
                    return_dict_in_generate=False
                )
            t5_time = time.perf_counter() - t0

            # Декодируем сгенерированную строку
            decoded_string = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
            if decoded_string.startswith('"Task":'):
                decoded_string = '{' + decoded_string + '}'  # Оберни в {} для валидного JSON
            return decoded_string, t5_time            

        except Exception as e:
            logger.error(f"Ошибка при предсказании текста: {e}", exc_info=True)
            return f"Ошибка при предсказании: {str(e)}", 0.0

    def _validate_prediction(self, prediction: dict) -> dict:
        validated_prediction = prediction.copy()
        logger.info(f"DEBUG: Input prediction = {json.dumps(prediction, ensure_ascii=False)}")

        # Валидация Category
        category = validated_prediction.get("Category")
        if category is not None and category not in self.VALID_CATEGORIES:
            logger.warning(f"Недопустимое значение 'Category': '{category}'. Заменяю на null.")
            validated_prediction["Category"] = None

        # --- Валидация Time-of-hours ---
        time_of_hours = prediction.get("Time-of-hours")
        logger.info(f"DEBUG: raw Time-of-hours = '{time_of_hours}' (type: {type(time_of_hours)})")
        validated_prediction["Time-of-hours"] = time_of_hours if time_of_hours is not None else None
        logger.info(f"DEBUG: validated Time-of-hours = '{validated_prediction['Time-of-hours']}'")

        # --- Валидация Global Time ---
        global_time = validated_prediction.get("Global Time")
        if global_time:
            raw_date = str(global_time).strip()
            match = self.GLOBAL_TIME_PATTERN.match(raw_date)
            if match:
                day = int(match.group("day"))
                month = int(match.group("month"))
                if 1 <= day <= 31 and 1 <= month <= 12:
                    validated_prediction["Global Time"] = f"{day:02d}.{month:02d}"
                else:
                    logger.warning(f"Некорректная дата: '{raw_date}' (выход за диапазон)")
                    validated_prediction["Global Time"] = None
            else:
                logger.warning(f"Не удалось распознать дату: '{raw_date}'")
                validated_prediction["Global Time"] = None

        # --- Валидация Day ---
        day = validated_prediction.get("Day")
        if day is not None and day.lower() not in self.VALID_DAYS:
            logger.warning(f"Недопустимое значение 'Day': '{day}'. Заменяю на null.")
            validated_prediction["Day"] = None

        logger.info(f"DEBUG: Output validated_prediction = {json.dumps(validated_prediction, ensure_ascii=False)}")
        return validated_prediction

    def process(
            self,
            audio_path: str,
            beam_size: int = 1,
            language: str = "ru",
            max_length: int = 128,
            max_new_tokens: int = None,
            save_to_dir: str = None
        ) -> dict:
            if not os.path.exists(audio_path):
                return {
                    "error": f"Файл не найден: {audio_path}"
                }

            try:
                transcription, whisper_time = self.transcribe(audio_path, beam_size=beam_size, language=language)
                logger.info(f"Транскрипция: {transcription}")

                prediction_result, t5_time = self.predict_text(transcription, max_length=max_length, max_new_tokens=max_new_tokens)
                logger.info(f"Предсказание T5 (RAW): {prediction_result}")

                parsed_prediction = {}
                try:
                    prediction_result = prediction_result.strip()
                    logger.info(f"DEBUG: Stripped prediction_result = '{prediction_result}'")
                    if prediction_result.startswith('"output":'):
                        prediction_result = prediction_result.replace('"output":', '', 1).strip()
                        logger.info(f"DEBUG: After removing 'output': '{prediction_result}'")
                    
                    if prediction_result.startswith('{') and prediction_result.endswith('}'):
                        parsed_prediction = json.loads(prediction_result)
                        logger.info(f"DEBUG: Parsed prediction = {json.dumps(parsed_prediction, ensure_ascii=False)}")
                    else:
                        logger.warning(f"Предсказание не является корректным JSON-объектом: {prediction_result}")
                        parsed_prediction = {"raw_output_text": prediction_result}

                except json.JSONDecodeError as e:
                    logger.error(f"Ошибка JSON-парсинга предсказания: {e}", exc_info=True)
                    parsed_prediction = {"error": f"Ошибка JSON-парсинга: {str(e)}", "raw_output": prediction_result}
                    logger.info(f"DEBUG: Parsed prediction (error case) = {json.dumps(parsed_prediction, ensure_ascii=False)}")

                # Вызываем функцию валидации для очистки данных
                validated_prediction = self._validate_prediction(parsed_prediction)
                
                # Собираем полный словарь для возврата
                final_result = {
                    "file": Path(audio_path).name,
                    "transcription": transcription,
                    "prediction": validated_prediction,
                    "raw_prediction": prediction_result,
                    "metrics": {
                        "transcription_s": whisper_time,
                        "text_processing_s": t5_time,
                        "total_processing_s": whisper_time + t5_time
                    }
                }
                
                # Сохраняем полный результат, если нужно
                if save_to_dir:
                    os.makedirs(save_to_dir, exist_ok=True)
                    out_file = Path(save_to_dir) / f"{Path(audio_path).stem}_result.json"
                    with open(out_file, "w", encoding="utf-8") as f:
                        json.dump(final_result, f, ensure_ascii=False, indent=2)
                    logger.info(f"Полный результат сохранен в: {out_file}")

                logger.info(f"DEBUG: Final result = {json.dumps(final_result, ensure_ascii=False)}")
                return final_result

            except Exception as e:
                logger.error(f"Ошибка при обработке файла: {audio_path}", exc_info=True)
                return {"error": str(e)}
    
    def batch_process(self, audio_paths: list, beam_size: int = 1, language: str = "ru", 
                      max_length: int = 128, max_new_tokens: int = None, save_to_dir: str = None) -> list:
        t_start = time.perf_counter()
        results = []
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=cpu_count) as executor:
            future_to_path = {executor.submit(self.process, path, beam_size, language, max_length, max_new_tokens, save_to_dir): path for path in audio_paths}
            for future in concurrent.futures.as_completed(future_to_path):
                path = future_to_path[future]
                try:
                    results.append(future.result())
                except Exception as e:
                    results.append({
                        "file": Path(path).name,
                        "error": str(e),
                        "status": "failed"
                    })
        
        total_time = time.perf_counter() - t_start
        logger.info(f"Обработано {len(audio_paths)} файлов за {total_time:.2f}s")
        
        # Вывод статистики по скорости
        self._print_speed_statistics(results, total_time)
        
        return results

    def _print_speed_statistics(self, results: list, total_time: float):
        """Вывод статистики по скорости обработки"""
        successful_results = [r for r in results if "error" not in r["prediction"]]
        
        if not successful_results:
            logger.warning("Нет успешных результатов для анализа скорости")
            return
        
        # Время обработки для каждого файла
        whisper_times = [r["metrics"]["transcription_s"] for r in successful_results if "metrics" in r]
        t5_times = [r["metrics"]["text_processing_s"] for r in successful_results if "metrics" in r]
        total_processing_times = [r["metrics"]["total_processing_s"] for r in successful_results if "metrics" in r]
        
        # Средняя скорость
        avg_whisper = sum(whisper_times) / len(whisper_times) if whisper_times else 0
        avg_t5 = sum(t5_times) / len(t5_times) if t5_times else 0
        avg_total_processing = sum(total_processing_times) / len(total_processing_times) if total_processing_times else 0
        
        # Скорость в реальном времени (отношение времени аудио к времени обработки)
        # Предполагаем, что аудио примерно 5-10 секунд для примера
        # В реальном приложении нужно измерять длительность аудио
        realtime_factor_whisper = 5.0 / avg_whisper if avg_whisper > 0 else 0
        realtime_factor_total = 5.0 / avg_total_processing if avg_total_processing > 0 else 0
        
        print("\n" + "="*60)
        print("СТАТИСТИКА СКОРОСТИ ОБРАБОТКИ")
        print("="*60)
        print(f"Обработано файлов: {len(successful_results)}/{len(results)}")
        print(f"Общее время выполнения: {total_time:.2f}s")
        print(f"Среднее время на файл: {total_time/len(results):.2f}s")
        print("\n--- СКОРОСТЬ МОДЕЛЕЙ ---")
        print(f"Whisper (транскрипция): {avg_whisper:.3f}s (в среднем)")
        print(f"T5 (генерация): {avg_t5:.3f}s (в среднем)")
        print(f"Общее время обработки: {avg_total_processing:.3f}s (в среднем)")
        print("\n--- СКОРОСТЬ В РЕАЛЬНОМ ВРЕМЕНИ ---")
        print(f"Whisper: {realtime_factor_whisper:.2f}x (предполагая 5с аудио)")
        print(f"Полный пайплайн: {realtime_factor_total:.2f}x (предполагая 5с аудио)")
        print("="*60)

    def cleanup(self):
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()
            logger.info("Очищена память CUDA")

@lru_cache(maxsize=1)
def get_processor() -> T5WhisperPipeline:
    return T5WhisperPipeline()

if __name__ == "__main__":
    logger.info("Начало работы скрипта. Инициализация процессора...")
    processor = get_processor()
    logger.info("Процессор инициализирован.")
    
    test_file = r"C:\Users\Redmi\Desktop\TE_manager_results_of_testing\data_0609\data\audio_Andr\1005315440_282.ogg"
    
    if os.path.exists(test_file):
        logger.info(f"Тестовый файл найден. Начинаю обработку: {test_file}")
        result = processor.process(test_file, save_to_dir="data/results")
        logger.info("Обработка завершена. Результат:")
        logger.info(result)
        
        # Вывод скорости для одиночного файла
        if "metrics" in result:
            timing = result["metrics"]
            print(f"\nСкорость обработки для файла {result['file']}:")
            print(f"Whisper: {timing['transcription_s']:.3f}s")
            print(f"T5: {timing['text_processing_s']:.3f}s")
            print(f"Общее время: {timing['total_processing_s']:.3f}s")
    else:
        logger.warning(f"Тестовый файл не найден: {test_file}")