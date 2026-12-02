#!/usr/bin/env bash
# Downloads Celeb-DF v2 (Google Drive) into ~/data/celebdf_raw/v2 and unzips it into ~/data/celebdf_raw/v2/extract.
# The link is read from ~/.celebdf_links (chmod 600) and is NEVER printed or logged (dataset terms forbid redistribution):
# all gdown output is filtered through sed to strip URLs/ids before it reaches the job log.
set -euo pipefail
. ~/.celebdf_links
ID=$(printf %s "$CELEBDF_V2_GDRIVE" | sed -E 's#.*/d/([^/]+)/.*#\1#')
D=~/data/celebdf_raw/v2; mkdir -p "$D"; cd "$D"
if [ ! -f .zip_ok ]; then
  ~/.venvs/gdown/bin/gdown --continue -O Celeb-DF-v2.zip "$ID" 2>&1 | tr '\r' '\n' | grep -vE "http|$ID|googleusercontent" | tail -n 5 || true
  python3 -c "import zipfile,sys; z=zipfile.ZipFile('Celeb-DF-v2.zip'); print(len(z.namelist()), 'entries')" && touch .zip_ok
fi
if [ ! -f .extract_ok ]; then
  python3 - <<'PY'
import zipfile, os
z = zipfile.ZipFile("Celeb-DF-v2.zip")
for n in z.namelist():  # refuse path traversal (untrusted archive)
    assert not n.startswith("/") and ".." not in n.split("/"), n
z.extractall("extract")
PY
  touch .extract_ok
fi
du -sh "$D"
find "$D/extract" -maxdepth 3 -name "List_of_testing_videos.txt" -exec wc -l {} \;
