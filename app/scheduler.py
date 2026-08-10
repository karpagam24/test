import time
import subprocess
from datetime import datetime
from zoneinfo import ZoneInfo

IST = ZoneInfo('Asia/Kolkata')
SLOTS = {(8, 30), (21, 30)}
last = None
print('Telegram scheduler running')
while True:
    now = datetime.now(IST)
    key = (now.date(), now.hour, now.minute)
    if (now.hour, now.minute) in SLOTS and key != last:
        subprocess.run(['python', '-m', 'app.predict', '--telegram'], check=False)
        last = key
    time.sleep(20)
