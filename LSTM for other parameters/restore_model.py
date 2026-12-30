from pathlib import Path
import hashlib

folder = Path(__file__).resolve().parent
output = folder / 'lstm_model_others.keras'
hash_value = hashlib.sha256()
with output.open('wb') as target:
    for number in range(1, 4):
        part = folder / 'model_parts' / f'lstm_model_others.keras.part{number}'
        with part.open('rb') as source:
            for block in iter(lambda: source.read(1024 * 1024), b''):
                target.write(block)
                hash_value.update(block)
expected = '1d21cf5b1be0f127500c340aabdcf7c9e30c358ecf9db39ed129eb14c5feeb3f'
if hash_value.hexdigest() != expected:
    raise ValueError('Model checksum mismatch; check that all parts are intact.')
print(f'Restored and verified: {output}')
