import logging
from telegram import Update, InlineKeyboardMarkup, InlineKeyboardButton
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes,
    CallbackQueryHandler,
)
import requests
from pathlib import Path
import os
import json
import datetime

# Настройка логирования
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
logger = logging.getLogger(__name__)

# URL локального API
API_URL = "http://89.169.177.228:5000"

# Путь к папке для хранения данных
DATA_DIR = Path("data")
AUDIO_DIR = DATA_DIR / "audio"
RESPONSES_FILE = DATA_DIR / "responses.json"
FEEDBACK_DIR = DATA_DIR / "feedback"
RATINGS_FILE = FEEDBACK_DIR / "ratings.json"
COMMENTS_FILE = FEEDBACK_DIR / "comments.json"

# Создание необходимых папок
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)

# Глобальный словарь для временного хранения ID пользователей, ожидающих комментарий
users_awaiting_comment = {}

def save_to_json_file(file_path: Path, data: dict):
    """Вспомогательная функция для добавления данных в JSON-файл."""
    try:
        if not file_path.exists():
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump([], f, indent=4, ensure_ascii=False)
        
        with open(file_path, "r+", encoding="utf-8") as f:
            file_data = json.load(f)
            file_data.append(data)
            f.seek(0)
            json.dump(file_data, f, indent=4, ensure_ascii=False)
            f.truncate()
    except Exception as e:
        logger.error(f"Ошибка при сохранении в файл {file_path}: {e}")


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Обработчик команды /start"""
    message_text = (
        "Привет! Я бот для обработки аудиофайлов и голосовых сообщений. "
        "Отправь мне голосовое сообщение и я верну результат обработки." 
        "P.S. Модель находится на этапе тестирования! Постарайтесь отправлять как можно больше разнообразных голосовых сообщений, для выявления слабых сторон модели."
        "Возможность диктовать несколько задач в одном голосовом сообщении на этапе разработки, но вы можете пробовать диктовать подобные голосовые уже сейчас, это позволит сравнить качество модели до и после дообучения ;) "
    )
    
    await update.message.reply_text(message_text)
    
    # Сохраняем ответ бота
    bot_response_data = {
        "timestamp": datetime.datetime.now().isoformat(),
        "user_id": update.message.from_user.id,
        "message_id": update.message.message_id,
        "chat_id": update.message.chat_id,
        "response_text": message_text,
        "is_bot_response": True
    }
    save_to_json_file(RESPONSES_FILE, bot_response_data)


async def system_info(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Обработчик команды /info"""
    try:
        response = requests.get(f"{API_URL}/system-info")
        response.raise_for_status()
        info = response.json()
        message_text = f"Информация о системе:\n{json.dumps(info, indent=2, ensure_ascii=False)}"
        await update.message.reply_text(message_text)
        
        # Сохраняем ответ бота
        bot_response_data = {
            "timestamp": datetime.datetime.now().isoformat(),
            "user_id": update.message.from_user.id,
            "message_id": update.message.message_id,
            "chat_id": update.message.chat_id,
            "response_text": message_text,
            "is_bot_response": True
        }
        save_to_json_file(RESPONSES_FILE, bot_response_data)

    except Exception as e:
        error_message = f"Ошибка при получении информации: {str(e)}"
        await update.message.reply_text(error_message)
        bot_response_data = {
            "timestamp": datetime.datetime.now().isoformat(),
            "user_id": update.message.from_user.id,
            "message_id": update.message.message_id,
            "chat_id": update.message.chat_id,
            "response_text": error_message,
            "is_bot_response": True
        }
        save_to_json_file(RESPONSES_FILE, bot_response_data)


def format_result_message(data):
    """
    Форматирует данные из JSON в красивый и читабельный вид для Telegram.
    Использует Markdown для выделения текста.
    """
    result = data.get('result', {})
    
    if result.get('error') == 'invalid_json':
        raw_text = result.get('raw_text', 'Нет исходного текста')
        return (
            f"❌ *Ошибка:* Некорректный JSON\n"
            f"🔍 *Исходный текст:* `{raw_text}`"
        )
    else:
        task_info = result.get('Task', [])
        name = result.get('Name', 'Не указано')
        category = result.get('Category', 'Не указана')
        
        time_info = ""
        if result.get('Time-of-hours'):
            time_info += f"🕑 Время: *{result['Time-of-hours']}* часов\n"
        if result.get('Global Time'):
            time_info += f"🌍 Глобальное время: *{result['Global Time']}*\n"
        
        today = "✅ Да" if result.get('Today', 0) == 1 else "❌ Нет"
        tomorrow = "✅ Да" if result.get('Tomorrow', 0) == 1 else "❌ Нет"

        message = (
            f"✅ *Результат обработки:*\n"
            f"📝 *Задача:* {', '.join(task_info) if task_info else 'Нет задачи'}\n"
            f"🏷️ *Название:* {name}\n"
            f"📂 *Категория:* {category}\n"
        )
        
        message += time_info
        
        message += (
            f"🗓️ *Сегодня:* {today}\n"
            f"➡️ *Завтра:* {tomorrow}"
        )

        return message

async def handle_audio(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Обработчик голосовых сообщений и аудиофайлов"""
    if update.message.voice:
        audio = update.message.voice
        file_name = f"{update.message.from_user.id}_{update.message.message_id}.ogg"
    elif update.message.audio or update.message.document:
        audio = update.message.audio or update.message.document
        file_name = audio.file_name
    else:
        error_message = "Пожалуйста, отправь голосовое сообщение или аудиофайл (wav, mp3 или ogg)."
        await update.message.reply_text(error_message)
        return

    file_extension = file_name.rsplit('.', 1)[-1].lower()
    if file_extension not in ['wav', 'mp3', 'ogg']:
        error_message = "Неподдерживаемый формат файла. Используй wav, mp3 или ogg."
        await update.message.reply_text(error_message)
        return

    # Сохраняем входящее аудио
    file = await audio.get_file()
    file_path = AUDIO_DIR / file_name
    await file.download_to_drive(str(file_path))
    logger.info(f"Аудиофайл сохранен: {file_path}")

    try:
        system_response = requests.get(f"{API_URL}/system-info")
        system_response.raise_for_status()
        system_info = system_response.json()
        load_time = system_info.get("load_time", 0.0)

        with open(file_path, 'rb') as f:
            files = {'audio': (file_name, f, 'audio/' + file_extension)}
            response = requests.post(f"{API_URL}/process-audio", files=files)
            response.raise_for_status()
            result = response.json()

        metrics = result.get("metrics", {})
        transcription_time = metrics.get("transcription", 0.0)
        text_processing_time = metrics.get("text_processing", 0.0)
        total_model_time = transcription_time + text_processing_time
        
        formatted_json_message = format_result_message(result)
        
        message = (
            f"⌛️ *Время загрузки модели:* `{load_time:.2f}` сек\n"
            f"⏱️ *Общее время работы моделей:* `{total_model_time:.2f}` сек\n"
            f"- *Конвертация аудио в текст:* `{transcription_time:.2f}` сек\n"
            f"- *Конвертация текста в JSON:* `{text_processing_time:.2f}` сек\n"
            f"\n{formatted_json_message}"
        )
        
        # Создаем инлайн-кнопки для оценки от 0 до 5
        keyboard = [
            [
                InlineKeyboardButton("0️⃣", callback_data=f"rate_0_{update.message.message_id}"),
                InlineKeyboardButton("1️⃣", callback_data=f"rate_1_{update.message.message_id}"),
                InlineKeyboardButton("2️⃣", callback_data=f"rate_2_{update.message.message_id}"),
                InlineKeyboardButton("3️⃣", callback_data=f"rate_3_{update.message.message_id}"),
                InlineKeyboardButton("4️⃣", callback_data=f"rate_4_{update.message.message_id}"),
                InlineKeyboardButton("5️⃣", callback_data=f"rate_5_{update.message.message_id}")
            ]
        ]
        reply_markup = InlineKeyboardMarkup(keyboard)

        # Отправляем сообщение с кнопками
        await update.message.reply_text(message, reply_markup=reply_markup, parse_mode='Markdown')
        
        # Сохраняем ответ бота
        bot_response_data = {
            "timestamp": datetime.datetime.now().isoformat(),
            "user_id": update.message.from_user.id,
            "message_id": update.message.message_id,
            "chat_id": update.message.chat_id,
            "audio_file": file_name,
            "response_text": message,
            "is_bot_response": True
        }
        save_to_json_file(RESPONSES_FILE, bot_response_data)

    except Exception as e:
        error_message = f"Ошибка обработки: {str(e)}"
        await update.message.reply_text(error_message)
        bot_response_data = {
            "timestamp": datetime.datetime.now().isoformat(),
            "user_id": update.message.from_user.id,
            "message_id": update.message.message_id,
            "chat_id": update.message.chat_id,
            "audio_file": file_name,
            "response_text": error_message,
            "is_bot_response": True
        }
        save_to_json_file(RESPONSES_FILE, bot_response_data)
    finally:
        # Аудиофайл сохраняется, поэтому удалять его не нужно
        pass

async def button_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Обработчик нажатий на инлайн-кнопки с оценкой."""
    query = update.callback_query
    await query.answer()

    data = query.data.split('_')
    rating = int(data[1])
    message_id_to_rate = data[2]

    user_id = query.from_user.id
    
    rating_data = {
        "timestamp": datetime.datetime.now().isoformat(),
        "user_id": user_id,
        "chat_id": query.message.chat_id,
        "message_id": message_id_to_rate,
        "rating": rating
    }
    
    save_to_json_file(RATINGS_FILE, rating_data)
    logger.info(f"Получена оценка: {rating_data}")

    # Убираем кнопки и добавляем текст о принятой оценке
    await query.edit_message_reply_markup(reply_markup=None)
    
    # Сохраняем информацию о том, что этот пользователь ожидает комментарий
    users_awaiting_comment[user_id] = message_id_to_rate

    message_text = f"Спасибо за вашу оценку в *{rating}* баллов! Теперь можете написать комментарий к этому сообщению."
    await context.bot.send_message(
        chat_id=query.message.chat_id,
        text=message_text,
        parse_mode='Markdown'
    )
    
    bot_response_data = {
        "timestamp": datetime.datetime.now().isoformat(),
        "user_id": user_id,
        "message_id": query.message.message_id,
        "chat_id": query.message.chat_id,
        "response_text": message_text,
        "is_bot_response": True,
        "is_comment_prompt": True
    }
    save_to_json_file(RESPONSES_FILE, bot_response_data)


async def handle_comment(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Обработчик текстовых сообщений, которые могут быть комментариями."""
    user_id = update.message.from_user.id
    if user_id in users_awaiting_comment:
        message_id_to_rate = users_awaiting_comment.pop(user_id) # Извлекаем и удаляем
        comment = update.message.text
        
        comment_data = {
            "timestamp": datetime.datetime.now().isoformat(),
            "user_id": user_id,
            "chat_id": update.message.chat_id,
            "message_id": message_id_to_rate,
            "comment": comment
        }
        
        save_to_json_file(COMMENTS_FILE, comment_data)
        logger.info(f"Получен комментарий: {comment_data}")
        
        message_text = "Комментарий сохранен. Спасибо!"
        await update.message.reply_text(message_text)
        
        bot_response_data = {
            "timestamp": datetime.datetime.now().isoformat(),
            "user_id": user_id,
            "message_id": update.message.message_id,
            "chat_id": update.message.chat_id,
            "response_text": message_text,
            "is_bot_response": True
        }
        save_to_json_file(RESPONSES_FILE, bot_response_data)
    else:
        # Сохраняем обычное текстовое сообщение
        message_data = {
            "timestamp": datetime.datetime.now().isoformat(),
            "user_id": user_id,
            "chat_id": update.message.chat_id,
            "text": update.message.text,
            "is_bot_response": False
        }
        save_to_json_file(RESPONSES_FILE, message_data)


def main() -> None:
    """Запуск бота"""
    bot_token = "7586797071:AAGZUVBfxLQuIhNeJ8cTDEdPCeCWXoPKFN4"
    application = Application.builder().token(bot_token).build()

    # Регистрация обработчиков
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("info", system_info))
    application.add_handler(MessageHandler(filters.VOICE | filters.AUDIO | filters.Document.ALL, handle_audio))
    application.add_handler(CallbackQueryHandler(button_handler, pattern="^rate_"))
    
    # Новый обработчик для текстовых сообщений, чтобы ловить комментарии и другие тексты
    application.add_handler(MessageHandler(filters.TEXT & (~filters.COMMAND), handle_comment))

    logger.info("Запуск Telegram-бота")
    application.run_polling()

if __name__ == "__main__":
    main()
