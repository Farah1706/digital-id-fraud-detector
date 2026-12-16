"""Reserve final seeds after model/configuration freeze; consumed runs cannot repeat."""
import json
import secrets
from datetime import datetime, timezone
import config


def reserve_seed(requested, run_id, snapshot_sha):
    ledger = config.OUTPUT_DIR / 'final_seed_ledger.json'
    history = json.loads(ledger.read_text()) if ledger.exists() else []
    observed = {4242, 5252, 6262, 90909, config.TEST_SEED, config.TRAIN_SEED}
    observed.update(item['seed'] for item in history)
    for path in config.OUTPUT_DIR.rglob('manifest.json'):
        try:
            observed.add(json.loads(path.read_text(encoding='utf-8')).get('seed'))
        except (ValueError, OSError):
            continue
    for folder in config.GENERATED_DIR.glob('*'):
        try:
            observed.add(int(folder.name.rsplit('-',1)[-1]))
        except ValueError:
            continue
    seed = requested
    if seed is None:
        seed = secrets.randbelow(2**31-1)
        while seed in observed:
            seed = secrets.randbelow(2**31-1)
    if not isinstance(seed, int) or seed < 1 or seed in observed:
        raise ValueError('Final seed has already been observed or is invalid; supply a new seed after freezing')
    history.append({'seed': seed, 'run_id': run_id, 'snapshot_sha256': snapshot_sha,
                    'reserved_utc': datetime.now(timezone.utc).isoformat(), 'consumed': True})
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ledger.write_text(json.dumps(history, indent=2), encoding='utf-8')
    return seed
