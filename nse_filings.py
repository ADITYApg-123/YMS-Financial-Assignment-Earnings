"""Point-in-time NSE company announcements and advance board-meeting notices."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time, timedelta
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.parse import urlencode
from urllib.request import Request, urlopen

NSE_ROOT = 'https://www.nseindia.com/api'

EVENT_COLUMNS = ('earnings_released', 'earnings_scheduled', 'recent_earnings_meeting', 'board_outcome', 'material_filing')

# NSE cash-market closures in the February–October 2026 assignment window.
HOLIDAYS = set('20260215 20260303 20260321 20260326 20260331 20260403 20260414 20260501 '
               '20260528 20260626 20260815 20260914 20261002 20261020'.split())

RESULT_WORDS = re.compile(r'financial\s+results?|(?:audited|unaudited)\s+(?:standalone\s+|consolidated\s+)?results?|financial statements?', re.I)

MATERIAL_TOPICS = ('bagging/receiving of orders', 'award of order', 'order win', 'fraud', 'default',
                   'rating downgrade', 'approval of scheme of arrangement', 'merger', 'demerger')

def ymd(day):
    return day.strftime('%Y%m%d')

def prior_cash_session(day):
    earlier = day - timedelta(days=1)
    while earlier.weekday() > 4 or ymd(earlier) in HOLIDAYS:
        earlier -= timedelta(days=1)
    return earlier

def exchange_time(value):
    if value:
        for fmt in ('%d-%b-%Y %H:%M:%S', '%d-%b-%Y %H:%M', '%Y-%m-%d %H:%M:%S'):
            try:
                return datetime.strptime(str(value).strip(), fmt)
            except ValueError:
                continue
    return None

def last_timestamp(row, keys):
    times = [stamp for key in keys if (stamp := exchange_time(row.get(key))) is not None]
    return max(times) if times else None

def download(url):
    headers = {'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json'}
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers=headers), timeout=18) as response:
                return response.read().decode('utf-8-sig', errors='replace')
        except OSError:
            if attempt == 2:
                raise
        sleep(.5 * (attempt + 1))

def cached(cache, key, builder):
    path = cache / (key + '.json')
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    result = builder()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', dir=path.parent, delete=False, encoding='utf-8') as tmp:
        json.dump(result, tmp, separators=(',', ':'))
    Path(tmp.name).replace(path)
    return result

def event_type(row):
    subject = (row.get('desc') or '').strip().lower()
    body = row.get('attchmntText') or ''
    board = 'outcome' in subject and 'board' in subject
    released = (subject.startswith(('financial result', 'outcome - financial result', 'results-financial'))
                or (board and (RESULT_WORDS.search(body) is not None or 'period ended' in body.lower())))
    material = any(word in subject for word in MATERIAL_TOPICS)
    return [int(released), int(board and not released), int(material)]

def corporate_events(name, start, end):
    params = urlencode({'index': 'equities', 'symbol': name, 'from_date': start.strftime('%d-%m-%Y'),
                        'to_date': end.strftime('%d-%m-%Y')})
    announcements = json.loads(download(f'{NSE_ROOT}/corporate-announcements?{params}'))
    notices = json.loads(download(f'{NSE_ROOT}/corporate-board-meetings?{params}'))
    if not isinstance(announcements, list) or not isinstance(notices, list):
        raise ValueError(f'Invalid NSE response for {name}')
    filed = []
    scheduled = []
    for row in announcements:
        if row.get('symbol') != name:
            continue
        # Require an actual exchange dissemination timestamp, never the company notice date alone.
        if not exchange_time(row.get('exchdisstime')):
            continue
        ts = last_timestamp(row, ('an_dt', 'exchdisstime'))
        kinds = event_type(row)
        if any(kinds):
            filed.append([ts.isoformat(), *kinds])
    for row in notices:
        if row.get('bm_symbol') != name or not exchange_time(row.get('sysTime')):
            continue
        ts = last_timestamp(row, ('bm_timestamp', 'sysTime'))
        text = ' '.join((row.get('bm_purpose') or '', row.get('bm_desc') or ''))
        if not row.get('bm_date') or not RESULT_WORDS.search(text):
            continue
        scheduled_day = datetime.strptime(row['bm_date'], '%d-%b-%Y').date()
        scheduled.append([ts.isoformat(), ymd(scheduled_day)])
    return {'filed': sorted(filed), 'scheduled': sorted(scheduled)}

def issuer_features(history, day, start):
    start_stamp = datetime.combine(start, time(15, 30)).isoformat()
    cutoff = datetime.combine(day, time(9, 15)).isoformat()
    observed = [item for item in history['filed'] if start_stamp <= item[0] < cutoff]
    notices = [stamp for stamp, meeting in history['scheduled'] if meeting == ymd(day) and stamp < cutoff]
    recent = [stamp for stamp, meeting in history['scheduled'] if ymd(start) <= meeting < ymd(day)
              and stamp.replace('-', '')[:8] < meeting]
    values = [max((row[k] for row in observed), default=0) for k in (1, 2, 3)]
    return [values[0], int(bool(notices)), int(bool(recent)), values[1], values[2],
            max((row[0] for row in observed), default=''), max(notices + recent, default='')]


FILING_COLUMNS = (*EVENT_COLUMNS, 'filing_asof_ist', 'notice_asof_ist')


def build_calendar(dates, names, cache):
    sessions = {d: datetime.strptime(d, '%Y%m%d').date() for d in dates}
    prior = {d: prior_cash_session(day) for d, day in sessions.items()}
    start = min(prior.values()) - timedelta(days=100)
    end = max(sessions.values())
    prefix = 'nse/' + ymd(start) + '-' + ymd(end) + '-'

    def load(name):
        return name, cached(cache, prefix + name, lambda: corporate_events(name, start, end))

    with ThreadPoolExecutor(max_workers=4) as pool:
        histories = dict(pool.map(load, names))
    return {d: {n: issuer_features(histories[n], today, prior[d]) for n in names} for d, today in sessions.items()}

