from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
WORK = ROOT / 'data' / 'work'
REPORTS = ROOT / 'reports'
ARTIFACTS = ROOT / 'artifacts'
SEED = 42
HORIZON = 28
TRAIN_END = '2016-02-28'
VALID_END = '2016-03-27'
TEST_END = '2016-04-24'
IDS = ['item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']
EVENTS = ['event_name_1', 'event_type_1', 'event_name_2', 'event_type_2']
# Portfolio keeps every series and uses recent history to limit memory.
PROFILES = {
    'quick': {'items': 100, 'train_days': 120, 'rounds': 120, 'extended': False},
    'portfolio': {'items': None, 'train_days': 180, 'rounds': 300, 'extended': False},
    'extended': {'items': None, 'train_days': 365, 'rounds': 650, 'extended': True},
}
PROFILE = os.environ.get('M5_PROFILE', 'portfolio')

def settings(profile=PROFILE):
    if profile not in PROFILES:
        raise ValueError(f'Choose one of {list(PROFILES)}')
    return PROFILES[profile].copy()
