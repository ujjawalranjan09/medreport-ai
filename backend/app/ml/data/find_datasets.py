import urllib.request, json, ssl, os

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

h = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
    'Accept': '*/*',
}

DATA_DIR = r'c:\Users\web\OneDrive\Desktop\medreport ai\backend\app\ml\data'

# ── GitHub raw CSV attempts ───────────────────────────────────────────────────
github_urls = [
    'https://raw.githubusercontent.com/aniketkr97/Dengue-Classification/main/dengue.csv',
    'https://raw.githubusercontent.com/Arslan8/Dengue/master/dengue_data.csv',
    'https://raw.githubusercontent.com/Rupal-Gupta29/Dengue-Fever-Dataset/main/dengue.csv',
    'https://raw.githubusercontent.com/Reza-Taghizadeh/dengue-prediction/main/dengue.csv',
    'https://raw.githubusercontent.com/Jhanvi-Pandya/Dengue-Fever-Prediction/main/dengue.csv',
    'https://raw.githubusercontent.com/jzamalloa1/dengue_analysis/main/dengue_data.csv',
    'https://raw.githubusercontent.com/ashish-cell/Dengue-Fever-Prediction/master/dengue_dataset.csv',
    'https://raw.githubusercontent.com/jzamalloa1/dengue_analysis/master/data/dengue.csv',
]

found = []
for url in github_urls:
    try:
        req = urllib.request.Request(url, headers=h)
        with urllib.request.urlopen(req, timeout=10, context=ctx) as r:
            content = r.read(300).decode('utf-8', errors='ignore')
            first_line = content.split('\n')[0]
            print('[OK]', url)
            print('  Header:', first_line[:120])
            found.append((url, first_line))
    except Exception as e:
        parts = url.split('/')
        print('[MISS]', '/'.join(parts[3:5]), '-', str(e)[:50])

# ── Also try Mendeley 3rd dataset (different doi) ─────────────────────────────
# From the paper: 10.17632/ttj3bwdpp8 (dengue dataset 1003 patients)
mendeley_ids = [
    'ttj3bwdpp8',
    'ywcbkdn7hd',
    'z2n7x9x85r',
    'xysfh3r4bm',
    'bbs66hrk65',
    'trmhj8n57p',
    'kw4p3v8v9n',
    'wfjz3t8phb',
    'k7c9pj3hb5',
]

print()
print('--- Mendeley ID probes ---')
for ds_id in mendeley_ids:
    url = f'https://data.mendeley.com/api/datasets/{ds_id}/files'
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json'})
        with urllib.request.urlopen(req, timeout=8) as r:
            data = json.loads(r.read())
            print('[FOUND]', ds_id)
            for f in data:
                print(' ', f.get('filename'), f.get('size'))
                dl = f.get('content_details', {}).get('download_url', '')
                print('  DL:', dl[:80])
    except Exception as e:
        print('[MISS]', ds_id, str(e)[:40])
