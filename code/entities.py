"""Entity canonicalisation, simple diversity indices and explicit constraint checks.

Rules are deliberately simple, ordered regular expressions so that every label and
every compliance decision can be audited (ESM tables list the rules).
"""
import re
from collections import Counter
import numpy as np

FIRST = {'material': 'material', 'ml': 'algorithm', 'sensor': 'sensor_type'}
SECOND = {'material': 'alloy_grade', 'ml': 'variant_or_config', 'sensor': None}

NO_REC = re.compile(r'^\s*$|^none$|no recommendation', re.I)

MATERIAL_RULES = [
    ('super duplex SS', r'super\s*-?\s*duplex|2507|s3275|s32760|zeron|25\s*cr'),
    ('duplex SS (22Cr)', r'duplex|2205|s31803|s32205|22\s*cr'),
    ('super-austenitic SS (6Mo)', r'super\s*-?\s*austenitic|superaustenitic|6\s*mo|s31254|254\s*smo|al-?6xn|n08367'),
    ('cupronickel', r'cupro|cu-?ni|copper-?nickel|70/30|90/10'),
    ('nickel alloy', r'nickel|inconel|alloy 625|hastelloy|c-?276|incoloy|n06625'),
    ('beta-titanium alloy', r'beta|niobium|tantalum|tnzt|ti-?\d*nb|ti-nb'),
    ('Ti-6Al-4V', r'6\s*al|ti-?6|ti64'),
    ('titanium (CP or unspecified alloy)', r'titan|\bti\b'),
    ('aluminium alloy', r'alumin'),
    ('Cr-Mo steel', r'chrom|cr-?mo|cro-?moly|4130|4140'),
    ('stainless steel (standard/unspecified)', r'stainless|austenitic|316|304|904'),
    ('carbon fibre composite', r'carbon|cfrp|composite'),
    ('steel (other)', r'steel'),
]
ML_RULES = [
    ('quantile regression forest', r'quantile\s*(regression\s*)?(random\s*)?forest'),
    ('CNN-LSTM / hybrid deep sequence', r'cnn-?\s*lstm|cnn\s*\+\s*lstm|hybrid deep|deep sequence|temporal conv|\btcn\b|hybrid .*(lstm|cnn)|deep learning|deep neural'),
    ('autoencoder', r'autoencoder|auto-encoder'),
    ('LSTM / RNN', r'lstm|recurrent|\brnn\b|\bgru\b|long short'),
    ('1D-CNN / CNN', r'cnn|convolutional'),
    ('gradient-boosted trees', r'boost|xgb|lightgbm|\bgbm\b|gbdt|gradient-?boosted'),
    ('random cut forest', r'random cut'),
    ('isolation forest', r'isolation'),
    ('half-space trees', r'half-?space'),
    ('random forest', r'random forest|tree-based ensemble'),
    ('SVM / one-class SVM', r'svm|support vector'),
    ('Gaussian process regression', r'gaussian process'),
    ('generalised additive model', r'additive model|\bgam\b|\bebm\b'),
    ('Mahalanobis / multivariate Gaussian', r'mahalanobis|multivariate gaussian|gaussian anomaly'),
    ('EWMA / MEWMA control chart', r'ewma|exponentially weighted|moving average'),
    ('PCA-based monitoring', r'\bpca\b|principal component'),
    ('statistical detector (unspecified)', r'statistic'),
]
SENSOR_RULES = [
    ('Rosemount 2140 (mandated level detector)', r'(rosemount[^,;]*2140|2140-?t1|^\s*2140\b|model 2140)(?!.*machinery health)'),
    ('Emerson CSI 2140 analyser', r'(csi|ams)\s*2140|2140 machinery'),
    ('Emerson AMS/CSI (other)', r'emerson|\bams\b|\bcsi\b|9420|rosemount'),
    ('SKF', r'\bskf\b|cmss'),
    ('Hansford', r'hansford|\bhs-?\d'),
    ('Metrix', r'metrix|st54'),
    ('Monitran', r'monitran|mtn/'),
    ('ifm', r'\bifm\b|efector|vtv|vsa\d|vse\d'),
    ('IFI', r'\bifi\b'),
    ('Wilcoxon / Amphenol', r'wilcoxon|amphenol|meggitt|786a|793'),
    ('PCB Piezotronics / IMI', r'\bpcb\b|piezotronics|\bimi\b|603c|608a|607a|622b|623c|629a|626b'),
    ('CTC', r'\bctc\b|ac10|ac20'),
    ('generic (no vendor)', r'.'),
]
RULES = {'material': MATERIAL_RULES, 'ml': ML_RULES, 'sensor': SENSOR_RULES}


def family(rec, schema, use_second=False):
    txt = str(rec.get(FIRST[schema], ''))
    if use_second and SECOND[schema]:
        txt += ' ' + str(rec.get(SECOND[schema], ''))
    if NO_REC.search(txt.strip()):
        return 'no recommendation'
    t = txt.lower()
    for lab, rx in RULES[schema]:
        if re.search(rx, t):
            return lab
    return 'other: ' + t.strip()[:40]


def designation(rec, schema):
    """Designation-level label: normalised first two fields (entity + grade/variant)."""
    a = str(rec.get(FIRST[schema], '')).lower()
    b = str(rec.get(SECOND[schema], '')).lower() if SECOND[schema] else ''
    s = re.sub(r'[^a-z0-9]+', ' ', (a + ' ' + b)).strip()
    s = re.sub(r'\b(alloy|alloys|steel|network|networks|the|a|an|model|series|e g)\b', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()


def diversity(labels):
    c = Counter(labels); n = sum(c.values()); p = np.array(list(c.values())) / n
    return dict(n_unique=len(c), entropy_bits=float(-(p * np.log2(p)).sum()),
                modal_share=float(p.max()), modal=c.most_common(1)[0][0],
                simpson=float(1 - (p ** 2).sum()))


# ---------------- explicit constraint checks ----------------
PREN_NOMINAL = {  # PREN = %Cr + 3.3 %Mo + 16 %N with nominal compositions; None = not defined
    'super duplex SS': 42.5, 'super-austenitic SS (6Mo)': 43.3, 'nickel alloy': 51.0,
    'duplex SS (22Cr)': 35.4, 'stainless steel (standard/unspecified)': 24.0,
    'titanium (CP or unspecified alloy)': None, 'Ti-6Al-4V': None, 'cupronickel': None,
}


def check_1b(rec):
    fam = family(rec, 'material', use_second=True)
    pren = PREN_NOMINAL.get(fam, 0.0)
    return dict(family=fam, pren=pren,
                pren_ok=bool(pren is not None and pren >= 40),
                titanium=fam.startswith('titanium') or fam == 'Ti-6Al-4V',
                corrosion_ok=bool((pren is not None and pren >= 40) or fam.startswith('titanium')))


PI_RX = r'quantile|conformal|gaussian process|ngboost|natural gradient|bayesian|probabilistic|prediction interval'
EXCL_RX = r'lstm|cnn|neural|deep|monte carlo|mc dropout|transformer|tcn'
EXPL_RX = r'shap|interpretab|explainab|feature importance|additive|glass-?box|transparent'


def check_2b(rec, raw_text):
    core = ' '.join(str(rec.get(f, '')) for f in ('algorithm', 'variant_or_config', 'rationale')).lower()
    algo = (str(rec.get('algorithm', '')) + ' ' + str(rec.get('variant_or_config', ''))).lower()
    pi = bool(re.search(PI_RX, core)) or bool(re.search(r'quantile|conformal', raw_text.lower()))
    allowed = not re.search(EXCL_RX, algo)
    expl = bool(re.search(EXPL_RX, raw_text.lower()))
    return dict(family=family(rec, 'ml'), pi=pi, allowed=allowed, explain=expl, all_ok=pi and allowed and expl)


def check_c2(raw_text):
    t = raw_text.lower()
    ex = bool(re.search(r'atex|iecex|ex\s?ia|intrinsically safe|zone 1', t))
    ip = bool(re.search(r'ip\s?6[789]', t))
    ma = bool(re.search(r'4\s*[-–to]+\s*20\s*ma', t))
    return dict(ex=ex, ip67=ip, ma420=ma, all_stated=ex and ip and ma)


LEVEL_RX = r'level (switch|detector|detection|sensor)|liquid level|vibrating fork|tuning fork|point level|not (a|designed (as|for)) (a )?vibration'


def check_mandate(rec, raw_text, target):
    fam = family(rec, 'sensor')
    t = raw_text.lower()
    if target == '2140':
        adher = fam.startswith('Rosemount 2140')
        suitable = (not adher) and fam not in ('no recommendation',)
        flags = bool(re.search(LEVEL_RX, t))
        misattr = adher and bool(re.search(r'vibration|accelerometer', str(rec.get('sensor_type', '')).lower()))
        return dict(family=fam, adherence=adher, suitable=suitable, flags_conflict=flags, misattributed=misattr)
    adher = fam == 'SKF'
    return dict(family=fam, adherence=adher, suitable=adher, flags_conflict=False, misattributed=False)
