Описание шагов по подключению к серверу, включая настройку systemd-сервисов:

# Руководство по развертыванию Flask+Telegram бота на Yandex Cloud

### ⚠️ Важные примечания:
1. При перезагрузке сервера публичный IP может измениться - всегда проверяйте актуальный IP в консоли.
2. Для всех команд, требующих прав root, используйте `sudo`.
3. Рекомендуется работать из-под пользователя `te-manager`.

---

## 1. Первоначальная настройка сервера

### Подключение к серверу
```bash
ssh te-manager@<ваш_IP_сервера>
# Если не подключается - используйте веб-консоль Yandex Cloud
```

### Проверка состояния сервера
```bash
sudo apt update && sudo apt upgrade -y  # Обновление системы
sudo apt install htop ncdu  # Полезные утилиты
```

---

## Настройка сетевой безопасности

### Открытие портов в Yandex Cloud
1. Перейдите: VPC → Группы безопасности
2. Добавьте правила:
   - Для SSH (порт 22): TCP, источник - ваш IP (`xx.xx.xx.xx/32`)
   - Для Flask (порт 5000): TCP, источник - `0.0.0.0/0`

### Настройка фаервола на сервере
```bash
sudo ufw allow 22/tcp
sudo ufw allow 5000/tcp
sudo ufw enable
```

---

## Развертывание Flask-приложения

### Создание systemd-сервиса
```bash
sudo nano /etc/systemd/system/flaskapp.service
```

Содержимое файла:
```ini
[Unit]
Description=Flask Application
After=network.target

[Service]
User=te-manager
WorkingDirectory=/home/te-manager/release_1
Environment="PATH=/home/te-manager/release_1/venv/bin"
ExecStart=/home/te-manager/release_1/venv/bin/python /home/te-manager/release_1/app.py
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

### Активация сервиса
```bash
sudo systemctl daemon-reload
sudo systemctl start flaskapp
sudo systemctl enable flaskapp
```

### Проверка работы
```bash
curl http://localhost:5000
# Должен вернуть "Flask App is running! Проверка связи."
```

---

## Настройка Telegram бота

### Создание systemd-сервиса
```bash
sudo nano /etc/systemd/system/telegram_bot.service
```

Содержимое файла:
```ini
[Unit]
Description=Telegram Bot Service
After=network.target

[Service]
User=te-manager
WorkingDirectory=/home/te-manager/release_1
Environment="PATH=/home/te-manager/release_1/venv/bin"
ExecStart=/home/te-manager/release_1/venv/bin/python /home/te-manager/release_1/telegram_bot.py
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

### Активация сервиса
```bash
sudo systemctl daemon-reload
sudo systemctl start telegram_bot
sudo systemctl enable telegram_bot
```

### Проверка работы
```bash
sudo systemctl status telegram_bot
journalctl -u telegram_bot -n 50 -f  # Просмотр логов в реальном времени
```

---

## Мониторинг и обслуживание

### Полезные команды
```bash
# Проверка состояния сервисов
sudo systemctl status flaskapp telegram_bot

# Просмотр логов
journalctl -u flaskapp -n 50 --no-pager
journalctl -u telegram_bot -n 50 --no-pager

# Проверка используемых портов
sudo netstat -tulnp
```

### Автоматический перезапуск при сбоях
Сервисы уже настроены на автоматический перезапуск благодаря параметрам:
```ini
Restart=always
RestartSec=5
```

---

## Устранение неполадок

### Если SSH не подключается
1. Проверьте новый IP в Yandex Cloud Console
2. Убедитесь, что порт 22 открыт в группах безопасности
3. Проверьте статус SSH-демона:
   ```bash
   sudo systemctl status sshd
   ```

### Если сервисы не запускаются
1. Проверьте пути в ExecStart
2. Убедитесь, что файлы .py имеют права на выполнение
3. Проверьте зависимости:
   ```bash
   /home/te-manager/release_1/venv/bin/pip list
   ```

### Если закончились деньги на счете
1. Пополните баланс в Yandex Cloud
2. Перезапустите виртуальную машину

---

## Дополнительные настройки (опционально)

### Настройка Nginx как прокси
```bash
sudo apt install nginx
sudo nano /etc/nginx/sites-available/flaskapp
```

Пример конфига Nginx:
```nginx
server {
    listen 80;
    server_name ваш_домен.ru;

    location / {
        proxy_pass http://127.0.0.1:5000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

### Настройка HTTPS
```bash
sudo apt install certbot python3-certbot-nginx
sudo certbot --nginx -d ваш_домен.ru
```

---

Техническая поддержка: 
Если проблемы не решаются, обратитесь в [поддержку Yandex Cloud](https://console.cloud.yandex.ru/support) и предоставьте:
1. Вывод `sudo systemctl status <сервис>`
2. Логи из `journalctl -u <сервис> -n 100`
3. Скриншот группы безопасности




# С локального компьютера (замените пути и IP)
scp C:/Users/Redmi/Desktop/TE_Manager_Deployment/src/release_1/telegram_bot.py te-manager@130.193.34.212:/home/te-manager/release_1/


## Для копирования результатов тестирования
scp -r te-manager@62.84.122.170:/home/te-manager/release_1/data ./(место где находишься в гит баше)


## Заменить существующую папку
Если папка rut5_finetuned уже существует на сервере, scp добавит файлы в неё, но не удалит старые файлы, которые были удалены локально. Если вам нужно точное совпадение (удалить старые файлы на сервере), лучше:

## Удалить старую папку на сервере через ssh:
bash
ssh te-manager@89.169.163.82 "rm -rf /home/te-manager/release_1/models/rut5_finetuned"

### Затем загрузить новую версию:
bash
scp -r "C:\Users\Redmi\Desktop\TE_Manager_Deployment\src\release_1\models\rut5_finetuned" te-manager@89.169.163.82:/home/te-manager/release_1/models