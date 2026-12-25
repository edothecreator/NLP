"""Small, inspectable review vocabulary shared by retrieval and classification."""

import re
from src.preprocessing import clean_text

# Language variants map to the same aspect for queries and short review batches.
ASPECTS = {
    "Livraison": "livraison livraisons livreur livreurs délai délais retard colis delivery shipping tawsil tawssil toussil tawsile توصيل التوصيل الموصل ليفريزون الشحن التسليم الطلب الطلبية",
    "Prix": "prix coût tarif tarifs cher chère chers chères price cost taman tamanha lprix lthaman atmina thaman الثمن تمن التمن ثمن الأسعار السعر سوم السومة غالي رخيص ghali rkhis",
    "Emballage": "emballage emballages packaging paquet تغليف التغليف العلبة الكارطونة taghlif",
    "Qualité": "qualité qualite quality جودة الجودة jawda ljawda finition متانة",
    "Service client": "support sav accueil personnel خدمة الخدمة تعامل المعاملة service services client clients khdma lkhdma khedma lkhadma",
    "Remboursement": "retour retours remboursement rembourser échange refund استرجاع تعويض الفلوس فلوسي floussi flousi",
    "Connexion": "connexion réseau internet wifi débit الويفي الانترنت شبكة الشبكة صبيب",
    "Repas": "repas restaurant cuisine café food plat plats goût ماكلة الماكلة القهوة الطعام مذاق lmakla makla l9hwa",
    "Application": "application appli app interface notifications تطبيق التطبيق موقع الموقع site",
}
_WORDS = {word: name for name, terms in ASPECTS.items() for word in clean_text(terms).split()}


def lookup(mapping, word):
    if word in mapping:
        return mapping[word]
    if word.startswith("و"):
        return mapping.get(word[1:])
    return None


def aspects(text):
    return list(dict.fromkeys(name for word in clean_text(text).split() if (name := lookup(_WORDS, word))))


def search_text(text):
    return " ".join("topic" + str(list(ASPECTS).index(name)) for name in aspects(text))


POSITIVE = """
مزيان مزيانة مزيانين زوين زوينة زوينين زين زينة ناضي ناضية واعرة واعر روعة رائع رائعة ممتاز ممتازة
بنين بنينة لذيذ لذيذة نقي نقية نظيف نظيفة سريع سريعة مناسب مناسبة رخيص رخيصة ضريف ظريف ضريفين محترم
عجبني عجباتني عجبوني كيعجبني كتعجبني كنصح فرحان راضي شكرا احسن افضل فالمستوى يستاهل
mzyan mzian mziane mezian mzyane mezyan meziane mzyana mziana mezyana zwin zwine zwina zina zin zwen
wa3r wa3er wa3ra nadi nadia 3jbni 3jbatni 3ajbni 3ejbni 3jabni kay3jbni kanse7 bnin bnina
rkhis rkhisa sari3 sari3a sr3a srii3 sahla
excellent excellente super top bien bon bonne rapide rapides parfait parfaite impeccable génial genial
magnifique satisfait satisfaite merci recommande adorable facile amazing great good nice perfect love best helpful
"""
NEGATIVE = """
خايب خايبة خايبين خيب خيبة قبيح قبيحة رديء رديئة سيء سيئة زفت كارثة كارثي كارثية فاشل فاشلة
مشكل مشاكل مشكلة نصب نصابة نصاب خسارة خاسر خاسرة مخسر مخسرة مكسور مكسورة هرسان هرسانة تقطع
معطل معطلة متعطل تأخر تأخرات متأخر متأخرة بطيء بطيئة غالي غالية ضعيف ضعيفة ضيقة ناقص ناقصة
عيان عيانة باردة موسخ موسخة كيحبس كيتقطع حشومة كرهت ندمت تسنيت تعطل
ماعجبنيش ماعجباتنيش معجبنيش معجباتنيش مخدامش ماخدامش مخداماش مكيخدمش
khayb khayba khayeb khaybin 5ayb 5ayba khaib khaiba 3yan 3yana na9s na9sa na9ss na9ssa naqis naqisa ghali ghalia ghalya
t2kher t2khr t3tel m3tel m3atal bti2 barda mkhser mochkil mouchkil moshkil m3jbnich ma3jbnich
ma3jbatnich makhdamch 7chouma hchouma nssaba zbel
nul nulle mauvais mauvaise déçu déçue decu decue décevant catastrophique horrible lent lente retard
cher chère arnaque problème cassé cassée dommage pire déteste bad terrible awful worst slow expensive broken hate
"""
POLARITY = {word: sign for sign, terms in [(1, POSITIVE), (-1, NEGATIVE)] for word in clean_text(terms).split()}
NEGATORS = set("ماشي مشي مش ما مو ماكاينش بلا machi mashi machy ma bla pas sans not no never".split())
CONTRAST = set("ولكن لكن ولاكن لاكن walakin walakine lakin mais but however".split())
FAILURE = re.compile(r"(?:ma|ما)\s*\w{2,}(?:ch|sh|ش)$")
FACT = re.compile(r"\b(?:وصل|شريت|طلبت|خديت|تاريخ|بدا|استلمت|نهار|منذ|اليوم|البارح|وصلني|reçu|acheté|commande|commandé|nhar|lyoum|wsel|wsal|chrit)\b")


def review_signal(text):
    """Detect explicit cues in short feedback. Abstain on unrecognized phrasing."""
    words = clean_text(text).split()
    if len(words) > 30:
        return None
    signs = set()
    negate = False
    for index, word in enumerate(words):
        if word in CONTRAST:
            negate = False
            continue
        if word in NEGATORS:
            negate = True
            continue
        prev = words[index - 1] if index else ""
        polarity = lookup(POLARITY, word)
        if FAILURE.fullmatch(word) or (prev in ("ma", "ما") and word.endswith(("ch", "sh", "ش"))):
            signs.add(-1)
            negate = False
        elif polarity:
            signs.add(-polarity if negate else polarity)
            negate = False
        elif prev == "pas" and word == "du":
            continue
        elif prev not in NEGATORS:
            negate = False
    if len(signs) == 2:
        return "mixed"
    if signs:
        return "positive" if 1 in signs else "negative"
    if len(words) <= 12 and aspects(text) and FACT.search(" ".join(words)):
        return "neutral"
    return None
