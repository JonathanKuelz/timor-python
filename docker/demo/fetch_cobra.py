"""Fill the timor cache folders with the public CoBRA data, so that the demo runs offline.

The first folder belongs to the paper's version of timor, which stops when a JSON schema is missing. The server answers
HTTP 401 for the schemata (seen in December 2026); then a schema that accepts everything is written instead. The current
version skips the validation by itself (timor/utilities/schema.py), so the other folders get none.
"""
import io
import json
from pathlib import Path
import sys
import zipfile

import requests

API = 'https://cobra.cps.cit.tum.de/api'
ROBOTS = ('modrob-gen2', 'modrob-gen2_5', 'PROMODULAR')  # not in the repository; timor would fetch them at import
SCHEMATA = ('PoseSchema', 'TaskSchema', 'ModuleSchema', 'SolutionSchema')


def main() -> None:
    """Download once, unpack into every cache folder given on the command line."""
    caches = [Path(p) for p in sys.argv[1:]]
    for robot in ROBOTS:
        archive = requests.get(f'{API}/robots/{robot}', params={'zip': 'True'}, timeout=300)
        archive.raise_for_status()
        print(f'[fetch] {robot}: {len(archive.content)} bytes')
        for cache in caches:
            with zipfile.ZipFile(io.BytesIO(archive.content)) as zipped:
                zipped.extractall(cache / 'robots' / robot)
    schema_dir = caches[0] / 'schemata'
    schema_dir.mkdir(parents=True, exist_ok=True)
    for name in SCHEMATA:
        url = f'{API}/schemas/{name}.json'
        reply = requests.get(url, timeout=30)
        if reply.ok:
            text = reply.text
            print(f'[fetch] {name}: downloaded')
        else:
            text = json.dumps({'$schema': 'https://json-schema.org/draft/2020-12/schema', '$id': url})
            print(f'[fetch] {name}: HTTP {reply.status_code}, using a schema that accepts everything')
        (schema_dir / f'{name}.json').write_text(text)


if __name__ == '__main__':
    main()
