"""Fictional, manually specified opinion-batch fixtures for repeatable evaluation."""

# Expected labels follow each tuple's review order.
SCENARIOS = [
    ("delivery_arabic", "Livraison", [
        ("التوصيل كان سريع والخدمة زوينة", "positive"),
        ("الطلب وصل معطل والتغليف تقطع", "negative"),
        ("وصل الطلب نهار الاثنين مع العشية", "neutral"),
    ]),
    ("delivery_arabizi", "Livraison", [
        ("tawsil sr3 w service zwine bzaf", "positive"),
        ("t2kher l colis w ta wa7d ma jawbni", "negative"),
        ("tawsil zwine walakin taman ghali", "mixed"),
    ]),
    ("store", "Boutique", [
        ("الثمن مناسب والسلعة مزيانة", "positive"),
        ("الثمن غالي والجودة ضعيفة", "negative"),
        ("الجودة زوينة mais taman ghali", "mixed"),
    ]),
    ("cafe", "Café", [
        ("القهوة بنينة والناس ضريفين", "positive"),
        ("l9hwa barda w service bti2", "negative"),
        ("القهوة بنينة ولكن بلاصة ضيقة", "mixed"),
    ]),
    ("internet", "Connexion Internet", [
        ("connexion sr3a fddar mzyana", "positive"),
        ("الويفي كيتقطع كل ساعة", "negative"),
        ("الاشتراك ديال شهر بدا اليوم", "neutral"),
    ]),
    ("returns", "Retours", [
        ("بدلو ليا السلعة بلا مشاكل", "positive"),
        ("ma rdo lia flousi 7ta daba", "negative"),
        ("رجعو الفلوس ولكن تسنيت بزاف", "mixed"),
    ]),
    ("bus", "Transport", [
        ("الطوبيس جا فوقتو والمقاعد نقية", "positive"),
        ("الطوبيس عامر ومتعطل بزاف", "negative"),
        ("lbus kaydouz m3a tmnya", "neutral"),
    ]),
    ("repair", "Réparation", [
        ("صلحو الجهاز مزيان وفوقت قصير", "positive"),
        ("تصلح المشكل ولكن خلصت بزاف", "mixed"),
        ("khdaw l appareil nhar tlata", "neutral"),
    ]),
    ("app", "Application mobile", [
        ("sahla fsti3mal w kaykhdem mzyan", "positive"),
        ("التطبيق كيحبس بزاف", "negative"),
        ("interface zwina walakin notifications bzzaf", "mixed"),
    ]),
    ("food", "Commande à emporter", [
        ("الماكلة سخونة وبنينة بزاف", "positive"),
        ("lmakla barda w khassha 7aja mn commande", "negative"),
        ("التوصيل كان سريع ولكن الماكلة باردة", "mixed"),
    ]),
]
