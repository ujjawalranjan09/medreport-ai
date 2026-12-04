import sys, os
sys.path.insert(0, 'backend')

# Delete old cache to force fresh training on real data
cache = 'backend/app/ml/dengue_model_cache.pkl'
if os.path.exists(cache):
    os.remove(cache)
    print('Old cache removed.')

print('Loading real datasets...')
from app.ml.data_loader import load_combined_dataset, DENGUE_FEATURES
X, y = load_combined_dataset(include_synthetic=True, synthetic_n=400)
print('  Total samples :', len(X))
print('  Positive      :', int((y==1).sum()))
print('  Negative      :', int((y==0).sum()))
print('  Features      :', len(DENGUE_FEATURES))
print()
print('Training DengueNet v2 on real data...')
from app.ml.dengue_model import dengue_classifier
info = dengue_classifier.get_model_info()
print()
print('Model info:')
for k, v in info.items():
    if k != 'features':
        print(' ', k, ':', v)

print()
print('Running test prediction (severe dengue profile):')
test = {
    'Platelet Count': 18000,
    'Hematocrit': 55.0,
    'WBC Count': 2200,
    'Hemoglobin': 9.5,
    'NS1 Antigen': 1.0,
    'Dengue IgM': 1.0,
    'SGOT': 380,
}
result = dengue_classifier.predict(test)
print('  Grade       :', result['predicted_grade'], '-', result['severity_label'])
print('  Color       :', result['severity_color'])
print('  Confidence  :', result['confidence'], '%')
print('  Urgent care :', result['needs_urgent_care'])
print('  Panic alerts:', result['panic_alerts'])
print()
print('  SHAP top drivers:')
for s in result['shap_explanations']:
    print('   ', s['feature'], '=', s['value'], '  SHAP:', s['shap_value'], ' (', s['direction'], ')')
print()
print('ALL OK!')
