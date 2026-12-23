"""
NutriBot PK - RAG over the "Food Composition Table for Pakistan (Revised 2001)"
Stack : Flask + FAISS + fastembed (ONNX, CPU) + Groq LLM
Runs  : locally, Google Colab, Render (free tier)

NOTE: the source PDF is a scanned image (no text layer), so the tables were
transcribed into this file.

Startup behaviour:
  1. Chunks are built instantly, so the bot answers right away using keyword search.
  2. Embeddings + FAISS index are built in a background thread; once finished,
     the bot automatically switches to semantic (vector) search.
  3. The Groq model is chosen automatically from the models your API key can use.
"""
import os, re, sys, json, time, threading, logging
import numpy as np
import faiss
faiss.omp_set_num_threads(1)
from flask import Flask, request, jsonify, Response

os.environ.setdefault("OMP_NUM_THREADS", "1")   # keep RAM/CPU low on free tiers
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("nutribot")

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
# Preferred Groq models (first available one is used). Optional env GROQ_MODEL (comma list) goes first.
PREFERRED_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b",
                    "llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
_SKIP = ("whisper", "tts", "guard", "orpheus", "playai", "safeguard", "embed", "distil")
TOP_K = int(os.getenv("TOP_K", "8"))
MAX_CHUNKS = int(os.getenv("MAX_CHUNKS", "12"))

# ----------------------------------------------------------------------------
# DATA  (per 100 g edible portion)
# row = id|English|Urdu|Scientific|energy,moisture,protein,fat,carb,fibre,ash|
#       calcium,phosphorus,iron,zinc,iodine,thiamin,riboflavin,niacin,vitC,beta-carotene,vitA,cholesterol
# "-" = not reported
# ----------------------------------------------------------------------------
FIELDS = [
    ("energy", "Energy", "kcal"), ("moisture", "Moisture", "g"), ("protein", "Protein", "g"),
    ("fat", "Fat (lipid)", "g"), ("carbs", "Carbohydrate", "g"), ("fibre", "Fibre", "g"),
    ("ash", "Ash", "g"), ("calcium", "Calcium", "mg"), ("phosphorus", "Phosphorus", "mg"),
    ("iron", "Iron", "mg"), ("zinc", "Zinc", "mg"), ("iodine", "Iodine", "ppm"),
    ("thiamin", "Thiamin (B1)", "mg"), ("riboflavin", "Riboflavin (B2)", "mg"),
    ("niacin", "Niacin", "mg"), ("vitc", "Vitamin C", "mg"),
    ("betacarotene", "Beta-carotene", "mcg"), ("vita", "Vitamin A", "mcg RE"),
    ("cholesterol", "Cholesterol", "mg"),
]
KEYS = [f[0] for f in FIELDS]
LABEL = {f[0]: (f[1], f[2]) for f in FIELDS}

RAW = {
"Cereal and Cereal Products": """
1|Barley whole grain flour|Jou|Hordeum vulgare|339,12.9,9.6,2.5,72.6,5.3,3.2|48,235,4.4,2.0,-,0.35,0.17,5.5,0,10,0,0
2|Corn whole grain flour|Makai|Zea mays|276,13.1,9.6,3.2,70.0,1.8,1.1|12,223,2.2,1.7,45,0.38,0.11,1.9,0,198,47,0
3|Corn flakes|Makai|Zea mays|375,3.7,7.4,0.4,78.6,1.5,2.5|13,45,2.0,0.3,-,0.41,0.10,2.1,0,0,140,0
4|Corn bread|Makai|Zea mays|203,51.5,5.4,2.5,38.8,1.2,0.7|13,157,2.2,0.2,-,0.21,0.11,2.1,0,270,0,0
5|Millet pearl whole grain flour|Bajra|Pennisetum typhoides|345,11.6,10.5,4.0,69.0,1.7,2.2|26,274,6.5,1.7,-,0.36,0.15,3.3,0,32,0,0
6|Oat whole grain flour|Jei|Avena sativa|354,10.9,12.6,5.9,63.2,9.5,2.9|46,372,4.2,3.9,16,0.35,0.09,1.6,0,0,0,0
7|Rye whole grain flour|Rei|Secale cereale|334,12.1,12.1,2.2,71.1,1.9,1.7|36,340,3.0,5.6,-,0.42,0.22,1.6,0,0,0,0
8|Rice polished (raw)|Chaval|Oryza sativa|360,12.1,6.7,0.9,79.5,0.4,0.5|18,128,1.5,1.2,-,0.13,0.04,2.0,0,0,0,0
9|Rice polished boiled|Chaval|Oryza sativa|163,67.6,3.2,0.3,28.8,0.1,0.2|4,68,0.6,1.7,-,0.03,0.01,0.3,0,0,0,0
10|Rice polished fried|Chaval|Oryza sativa|268,52.3,4.4,12.4,33.7,0.6,0.9|16,65,0.8,1.5,-,0.02,0.00,0.5,0,0,0,0
11|Rice flakes|Chaval|Oryza sativa|346,12.2,6.6,1.2,77.2,0.7,2.0|20,238,20.2,1.2,-,0.21,0.05,4.0,0,0,0,0
12|Sorghum whole grain flour|Cheri|Sorghum vulgare|341,11.4,10.2,3.9,72.2,2.0,1.8|31,293,4.5,1.0,-,0.40,0.15,3.5,0,47,0,0
13|Sorghum bread|Cheri|Sorghum vulgare|267,29.0,5.3,3.4,56.8,3.4,2.0|38,227,7.5,6.0,-,0.37,0.12,3.1,0,0,0,0
14|Vermicelli|Savian||345,12.6,9.6,0.6,74.6,0.2,0.7|35,106,1.9,2.3,-,0.19,0.05,1.9,0,0,0,0
15|Wheat whole grain flour (atta)|Atta|Triticum aestivum|357,12.7,10.0,1.2,75.1,1.0,0.9|32,108,4.5,2.9,-,0.30,0.06,1.8,0,0,0,0
16|Wheat flour refined (maida)|Maida|Triticum aestivum|350,12.7,10.8,1.4,75.8,0.8,0.9|27,261,2.6,2.0,8,0.24,0.08,2.4,0,0,0,0
17|Wheat flour granular (suji/semolina)|Suji|Triticum aestivum|370,9.5,10.2,2.0,77.3,0.5,0.5|20,45,3.2,2.7,8,0.28,0.12,2.6,0,0,0,0
18|Wheat bread Nan|Nan|Triticum aestivum|369,10.9,10.3,1.7,75.5,1.0,1.1|34,300,3.3,2.2,-,0.28,0.09,0,0,0,0,0
19|Wheat bread Chapati (roti)|Chapati|Triticum aestivum|259,30.9,8.8,1.2,57.0,0.8,1.6|81,56,5.6,2.0,-,0,0,0,0,0,0,0
20|Wheat bread Parata (paratha)|Parata|Triticum aestivum|364,27.4,8.6,21.4,39.8,1.9,1.8|43,274,4.6,1.8,-,0,0,0,0,0,0,0
21|Wheat bread Puri|Puri|Triticum aestivum|293,37.2,8.6,9.1,44.3,0.0,0.8|17,70,2.7,1.6,-,0,0,0,0,0,0,0
22|Wheat bread Double roti (bread loaf)|Double Roti|Triticum aestivum|263,35.4,8.4,1.3,54.8,1.5,1.3|26,186,1.9,1.8,-,0.17,0.06,0.9,0,0,0,0
23|Wheat flour biscuit|Biscuit|Triticum aestivum|440,9.2,9.1,7.2,73.7,0.5,0.7|22,69,1.3,1.8,6,1.11,0.06,0.5,0,0,0,0
""",
"Legumes": """
24|Broad bean raw|Lobia|Vicia faba|341,11.9,25.8,1.4,53.2,5.8,3.1|111,411,5.7,3.1,-,0.50,0.26,2.5,6,78,8,0
25|Broad bean cooked|Lobia|Vicia faba|175,58.5,14.2,1.2,20.9,2.7,2.5|43,170,1.7,2.6,-,0.46,0.28,2.3,2,54,12,0
26|Chickpea raw|Channa|Cicer arietinum|360,9.8,20.5,3.8,60.7,3.9,2.9|128,330,5.8,3.4,-,0.44,0.19,1.8,8,0,7,0
27|Chickpea cooked|Channa|Cicer arietinum|187,51.9,12.4,3.8,28.8,3.7,1.3|111,194,3.1,2.8,-,0.16,0.19,1.6,0,0,0,0
28|Cow pea raw|Rawan|Vigna unguiculata|346,9.5,22.1,1.4,62.2,4.2,3.2|125,433,7.1,3.4,-,0.75,0.18,2.1,0,12,5,0
29|Cow pea cooked|Rawan|Vigna unguiculata|116,67.3,9.5,0.9,20.3,1.6,1.1|59,157,2.3,2.8,-,0.53,0.20,2.1,0,12,-,0
30|Kidney bean raw|Moth|Phaseolus vulgaris|339,10.4,22.0,1.6,59.6,4.5,3.5|154,439,7.0,2.8,-,0.59,0.17,2.0,4,0,1,0
31|Kidney bean cooked|Moth|Phaseolus vulgaris|154,59.2,11.4,1.0,25.7,1.9,1.8|46,169,3.6,2.1,-,0.54,0.16,2.0,5,0,-,0
32|Lentil raw (masoor)|Masur|Lens culinaris|348,10.0,24.8,1.1,59.7,3.6,3.0|128,348,10.9,3.9,-,0.37,0.26,2.2,3,0,6,0
33|Lentil cooked (masoor)|Masur|Lens culinaris|178,68.3,11.2,1.4,16.6,2.0,2.0|69,121,2.2,3.0,-,0.14,0.20,2.4,0,0,-,0
34|Mung bean raw|Mung|Vigna radiata|337,6.8,22.5,1.4,63.8,3.5,3.4|133,315,6.1,2.7,-,0.44,0.25,2.0,10,82,11,0
35|Mung bean cooked|Mung|Vigna radiata|120,66.5,9.2,0.7,23.4,1.0,1.4|57,176,2.3,2.2,-,0.15,0.19,1.6,2,53,12,0
36|Mash bean raw (black gram)|Mash|Phaseolus radiatus|363,7.5,23.4,1.5,62.2,2.2,3.2|140,227,6.0,2.6,-,0.43,0.22,3.4,10,75,114,0
37|Mash bean cooked|Mash|Phaseolus radiatus|158,62.5,10.6,1.0,22.5,1.7,1.7|65,84,3.3,2.0,-,0.38,0.20,3.4,18,70,0,0
38|Pigeon pea raw|Arhar|Cajanus cajan|345,9.7,21.0,1.6,64.6,1.3,3.6|130,272,4.6,2.8,-,0.43,0.19,2.0,3,20,3,0
39|Pigeon pea cooked|Arhar|Cajanus cajan|135,70.2,8.8,0.8,17.1,1.9,1.2|65,137,2.0,2.2,-,0.41,0.19,1.1,0,0,0,0
40|Garden pea raw|Matter|Pisum sativum|336,12.0,23.1,1.2,58.2,4.8,2.2|165,363,5.2,1.2,13,0.56,0.18,2.0,2,70,64,0
41|Garden pea cooked|Matter|Pisum sativum|84,73.7,8.8,0.6,15.5,0.5,0.9|74,200,3.5,0.7,-,0.50,0.16,1.8,25,60,0,0
42|Soybean seed||Glycine max|411,9.5,36.0,18.3,28.9,4.3,4.8|229,545,7.6,4.9,-,1.00,0.30,2.3,0,21,2,0
43|Sunflower seed||Helianthus annuus|236,6.3,24.1,28.5,33.3,5.4,2.4|77,506,6.1,5.1,-,1.20,0.19,2.9,0,0,5,0
""",
"Vegetables": """
44|Sponge gourd (bath sponge)|Tori|Luffa segyptice|18,94.0,1.0,0.2,4.0,0.7,0.4|7,54,0.8,-,-,0.03,0.04,0.3,10,28,100,0
45|Bottle gourd|Kaddu|Legenaria vulgaris|15,94.8,1.1,0.2,3.6,0.7,0.5|12,38,0.8,-,-,0.02,0.02,0.6,9,10,21,0
46|Bitter gourd|Karela|Momordica charentia|19,93.0,1.1,0.2,4.4,1.1,0.7|21,41,2.0,-,-,0.06,0.04,0.3,64,108,55,0
47|Brinjal (eggplant)|Baingan|Solanum melongena|26,88.7,1.2,0.3,5.8,0.7,0.4|21,39,1.0,0.6,-,0.08,0.05,0.3,6,53,8,0
48|Cauliflower|Phool Gobhi|Brassica oleracea botrytis|27,92.7,1.8,0.2,4.8,0.7,0.6|25,43,0.8,0.3,-,0.07,0.07,0.4,48,55,2,0
49|Cucumber|Khira|Cucumis sativus|16,95.1,0.8,0.1,3.2,0.5,0.5|18,24,0.5,0.2,-,0.03,0.04,0.3,24,26,7,0
50|Cabbage|Band Gobhi|Brassica oleracea capitata|23,92.0,1.5,0.2,4.8,0.9,0.6|52,45,0.5,0.2,-,0.06,0.05,0.3,57,240,13,0
51|Kulfa (purslane)|Sag Kulfa|Portulaca oleracea|23,92.0,1.7,0.3,3.4,0.7,1.5|109,35,5.0,-,-,0.08,0.14,0.6,32,660,719,0
52|Lady finger (okra)|Bhindi|Hibiscus esculentus|35,88.4,2.1,0.2,7.9,1.1,1.0|74,58,1.2,-,4,0.07,0.08,0.8,19,52,70830,0
53|Lettuce|Salad|Lactuca sativum|18,94.1,1.3,0.2,3.1,0.6,0.8|49,33,1.5,0.3,-,0.06,0.11,0.4,12,919,190,0
54|Mountain ebony|Kutchnar|Bauhinia variegata|56,82.1,2.2,0.5,13.0,1.3,1.1|56,54,5.3,-,-,0.02,0.10,1.4,9,0,437,0
55|Mustard leaves|Sag Sarson|Brassica campestris var. sarson|55,86.8,3.7,0.4,7.3,1.1,1.2|172,54,8.9,-,-,0.06,0.15,0.5,40,1620,1056,0
56|Moongra (radish pods)|Mongra|Raphus sativus|25,90.5,2.0,0.2,4.6,0.6,1.0|122,45,4.3,-,-,0.08,0.25,1.1,57,0,0,0
57|Mint leaves|Podina|Mentha viridis|38,87.3,3.2,0.6,6.6,1.5,1.8|184,59,9.0,-,-,0.15,0.39,1.1,27,2388,1090,0
58|Mushroom|Khumbi|Agaricus campestris|16,91.7,2.8,0.2,3.3,0.8,0.8|9,108,0.7,0.2,-,0.10,0.37,4.6,4,0,26,0
59|Sweet pepper (capsicum)|Mirch|Capsicum annuum|25,92.3,1.3,0.3,4.8,1.3,0.6|12,31,0.9,0.1,-,0.07,0.06,1.0,134,660,63,0
60|Hot pepper (green chilli)|Mirch Suruk|Capsicum frutescens|35,89.3,1.8,0.3,9.3,2.1,0.6|13,28,0.6,0.1,-,0.09,0.12,0.7,191,400,42,0
61|Pumpkin|Halva Kaddu|Cucurbita maxima|44,86.8,1.2,0.2,10.3,0.9,0.8|27,30,0.6,0.3,-,0.05,0.09,0.6,13,1500,160,0
62|Spinach|Palak|Spinacia oleracea|27,92.7,2.1,0.4,4.2,0.6,1.1|76,84,4.3,0.5,7,0.13,0.40,0.6,57,4991,672,0
63|Tomato|Tamatar|Lycopersicum esculentum|21,93.5,1.1,0.2,4.1,0.5,0.7|14,27,0.7,0.1,10,0.07,0.04,0.5,23,424,62,0
64|Tinda|Tinda|Citrulus fistulosus|23,93.5,1.9,0.1,3.6,0.7,0.6|20,36,1.1,-,-,0.07,0.01,0.4,31,192,0,0
""",
"Roots and Tubers": """
65|Beet root|Chakunder|Beta vulgaris|45,81.0,1.6,0.2,9.9,0.8,0.9|31,39,0.7,-,-,0.02,0.04,0.3,7,20,678,0
66|Carrot|Gajor|Daucus carota|37,82.5,0.9,0.2,9.2,0.9,0.7|42,24,1.5,0.2,8,0.05,0.05,0.7,10,8836,2813,0
67|Colocasia (taro)|Arvi|Colocasia antiquorum|89,69.7,1.9,0.2,21.2,0.8,1.3|29,73,1.1,-,-,0.12,0.03,0.6,3,24,0,0
68|Garlic bulb|Lahsen|Allium sativum|121,61.0,3.7,0.3,25.7,0.8,1.2|26,122,1.4,1.2,-,0.21,0.06,0.3,9,0,0,0
69|Ginger|Adrak|Zingiber officinale|53,78.1,1.7,0.7,11.3,1.7,1.1|17,59,1.7,0.3,-,0.01,0.03,1.5,3,46,0,0
70|Onion|Piaz|Allium cepa|44,83.1,1.4,0.2,9.8,0.7,0.6|29,47,0.7,0.2,82,0.05,0.03,0.3,10,9,0,0
71|Potato|Alu|Solanum tuberosum|83,77.1,1.9,0.2,19.3,0.4,0.8|9,47,0.8,0.4,9,0.10,0.04,1.3,15,24,0,0
72|Radish|Mooli|Raphanus sativus|23,92.8,1.2,0.1,4.6,0.7,0.8|33,28,1.1,0.3,-,0.03,0.03,0.3,26,4,912,0
73|Turnip|Shalgum|Brassica rapa|26,80.4,1.1,0.2,5.9,1.0,0.6|33,30,0.46,0.3,-,0.04,0.05,0.5,25,15,0,0
""",
"Spices and Condiments": """
74|Caraway (ajwain)|Ajvain|Carum capticum|377,6.4,19.1,17.5,43.8,11.9,6.5|1147,483,15.5,5.5,-,0.00,0.00,0.0,0,0,36,0
75|Cardamom|Lachi|Elettaria cardamomum|326,10.1,12.5,5.1,60.3,9.5,5.4|75,182,19.7,0.15,-,0.87,0.70,1.2,0,0,0,0
76|Cinnamon|Dal Chenee|Cinnamomum zeylanicum|259,8.8,6.1,1.9,64.6,26.5,4.2|415,69,15.0,2.0,-,0.10,0.40,2.4,0,0,26,0
77|Cumin seed|Zera|Cuminum cyminum|336,12.8,17.6,9.6,34.2,18.7,7.1|970,431,25.3,4.8,-,0.55,0.36,2.6,3,522,127,0
78|Liquorice root|Molut|Glycerrhiza glabra|212,9.2,6.3,1.7,43.6,31.5,7.7|578,264,49.8,-,-,0.00,0.00,0.0,0,0,0,0
79|Clove|Loung|Syzygium aromaticum|304,9.1,8.1,8.1,63.4,9.1,6.4|705,132,5.5,1.1,-,0.10,0.18,2.1,0,253,53,0
80|Turmeric|Haldi|Curcuma domestica|365,11.0,8.5,6.6,67.6,3.2,5.3|145,268,16.8,4.4,-,16.8,0.05,0.1,3,80,0,0
81|Coriander (seed)|Dhania|Coriandrum sativum|327,11.6,14.6,13.5,27.8,31.9,4.7|590,380,16.7,4.7,-,0.22,0.35,1.1,0,942,0,0
82|Black pepper|Siah Mirch|Piper nigrum|268,6.4,16.1,2.9,56.9,1.0,17.2|280,277,20.8,1.4,-,0.00,0.00,0.0,0,0,19,0
""",
"Fruits": """
83|Apple|Seb|Malus sylvestris|57,84.7,0.4,0.3,13.9,0.8,0.3|11,10,0.6,0.1,8,0.03,0.03,0.2,8,39,5,0
84|Apricot|Khubani|Prunus armeniaca|53,85.2,0.8,0.3,12.5,0.8,0.6|23,24,0.9,0.3,-,0.04,0.05,0.7,10,1667,261,0
85|Banana ripe|Kela|Musa paradisiaca|96,73.5,1.3,0.4,23.6,0.5,0.8|12,30,0.7,0.2,-,0.03,0.05,0.6,10,98,8,0
86|Blackberry|Gurguray|Rubus fruticosus|64,83.0,1.1,0.5,13.0,2.5,0.6|20,27,2.8,0.3,-,0.10,0.01,12.5,9,7,16,0
87|Dates dried|Khajur|Phoenix dactylifera|293,17.7,2.9,0.5,77.3,3.3,1.8|46,68,3.0,0.2,-,0.04,0.07,1.2,2,0,2,0
88|Dates fresh|Khajur|Phoenix dactylifera|131,64.3,1.2,0.4,31.6,2.3,1.0|37,35,0.8,0.3,-,0.07,0.05,0.6,12,0,5,0
89|Fig fresh|Angeer|Ficus carica|76,80.1,1.2,0.3,17.3,1.7,0.6|82,32,2.1,0.2,-,0.06,0.05,0.5,2,82,14,0
90|Grapes blue|Angoor|Vitis vinifera|74,82.0,0.5,0.3,16.2,1.0,0.5|23,22,0.9,0.1,-,0.10,0.03,0.2,6,30,7,0
91|Grapes green|Angoor|Vitis vinifera|71,83.0,0.5,0.3,15.0,1.0,0.6|20,28,0.7,0.1,-,0.10,0.06,0.2,4,50,7,0
92|Guava whole|Amrud|Psidium guajava|73,79.9,1.0,0.4,15.3,5.6,0.6|20,26,0.9,0.2,-,0.05,0.07,1.0,217,160,79,0
93|Jaman (black plum)|Jaman|Eugenia jumbus|82,85.0,1.0,0.2,13.3,0.3,0.5|6,19,1.0,-,-,0.00,0.01,0.2,21,0,0,0
94|Lemon|Limu|Citrus limon|30,89.4,0.7,0.7,8.5,0.7,0.4|36,19,0.4,0.1,-,0.04,0.02,0.1,52,14,3,0
95|Lichi (lychee)|Lichi|Nephelium litchi|62,82.8,0.9,0.2,15.3,0.2,0.5|10,29,0.3,0.1,-,0.04,0.05,0.5,40,0,0,0
96|Lime|Lime|Citrus aurantifolia Khazi|36,89.4,0.6,0.1,7.3,0.6,0.6|15,15,0.3,0.1,-,0.02,0.02,0.1,30,12,1,0
97|Sweet lime|Mitta|Citrus aurantifolia Mitta|29,90.2,0.6,0.6,8.0,0.5,0.4|29,16,0.3,0.1,-,0.04,0.03,0.2,47,9,2,0
98|Loquat|Khajur|Eriobotrya japonica|45,87.7,0.5,0.2,10.8,0.5,0.4|23,15,0.9,0.1,-,0.03,0.04,0.2,5,854,153,0
99|Mango ripe|Aam|Mangifera indica|64,81.6,0.7,0.3,15.5,0.7,0.5|12,15,0.5,0.1,-,0.06,0.05,0.6,37,1280,389,0
100|Musk melon|Sarda|Cucumis melo|29,92.0,0.7,0.2,5.4,0.4,0.6|20,16,0.9,0.1,-,0.04,0.03,0.6,30,1500,322,0
101|Watermelon|Tarbuz|Citrullus vulgaris|23,93.3,0.4,0.1,5.5,0.2,0.3|6,9,0.2,0.1,-,0.03,0.03,0.2,6,180,37,0
102|Mulberry black|Shehtut|Morus nigra|76,80.8,1.4,1.0,15.4,0.9,0.7|52,32,2.7,0.1,-,0.04,0.08,0.7,29,0,3,0
103|Mandarin Kinno|Kinno|Citrus reticulata c.v. Kinno|44,86.7,0.7,0.2,11.6,0.6,0.4|23,20,0.5,0.2,18,0.63,0.05,0.3,25,800,98,0
104|Mandarin Narangi|Narangi|Citrus reticulata c.v. Narangi|46,87.5,0.8,0.2,10.0,0.4,0.3|28,19,0.4,0.3,18,0.06,0.03,0.3,35,1000,92,0
105|Sweet orange (Malta)|Malta|Citrus sinesis c.v. Malta|43,87.8,0.8,0.2,10.0,0.8,0.4|18,18,0.5,0.1,18,0.07,0.03,0.4,43,300,21,0
106|Peach|Aru|Prunus persica|47,86.9,0.7,0.2,11.4,0.9,0.5|11,24,1.0,0.1,-,0.02,0.04,0.7,9,59,54,0
107|Pear|Nashpati|Pyrus communis|58,84.8,0.6,0.2,13.4,1.3,0.3|14,21,0.6,0.1,4,0.03,0.03,0.4,6,55,2,0
108|Persimmon|Amlok|Diospyros kaki|68,80.7,0.8,0.3,17.0,1.1,0.5|17,22,0.4,0.1,-,0.04,0.05,0.4,21,2604,217,0
109|Pineapple|Ananos|Ananas comosus|45,87.4,0.7,0.2,11.0,0.5,0.4|15,16,0.7,0.1,-,0.06,0.03,0.3,25,18,2,0
110|Plum|Alucha|Prunus domestica|51,84.9,0.7,0.3,13.4,0.5,0.3|12,16,0.6,0.1,-,0.03,0.04,0.4,10,126,32,0
111|Pomegranate|Anar|Punica granatum|66,81.1,1.0,0.4,16.4,2.3,0.5|15,28,0.8,0.1,-,0.06,0.05,0.4,13,19,0,0
112|Papaya ripe|Papita|Carica papaya|43,87.4,0.4,0.3,11.2,0.6,0.3|20,18,0.4,0.1,-,0.03,0.04,0.3,59,666,28,0
113|Phalsa|Falsa|Grewia asiatica|78,77.8,1.6,0.5,17.9,1.2,1.1|45,39,3.2,-,-,0.06,0.00,0.3,22,418,0,0
114|Strawberry||Fragaria spp.|35,90.2,0.7,0.4,7.8,1.4,0.4|26,32,0.9,0.13,-,0.04,0.04,0.3,46,40,533,0
115|Zizyphus (jujube, desi ber)|Desi Ber|Zizyphus jujuba|79,74.8,1.6,0.4,22.4,1.1,0.7|28,31,2.4,0.2,-,0.02,0.04,0.7,66,20,15,0
116|Zizyphus (jujube, sova ber)|Sova Ber|Zizyphus jujuba|67,82.2,1.2,0.3,15.3,0.5,0.6|12,11,2.5,0.1,-,0.02,0.04,0.7,76,21,0,0
""",
"Nuts and Dry Fruits": """
117|Almond|Badam|Prunus amygdalus|613,4.3,18.3,55.0,19.3,2.6,2.8|263,467,4.5,3.4,17,0.25,0.60,4.5,0,0,1,0
118|Anise (saunf)|Sonf|Foeniculum vulgare|345,2.1,17.4,3.5,59.6,13.6,3.8|1180,330,3.6,5.3,-,0,0,0,0,0,31,0
119|Walnut|Akhrot|Juglans regia|654,3.3,17.5,63.4,13.2,1.9,1.9|94,334,2.5,3.1,-,0.45,0.09,2.4,4,0,4,0
120|Betel nut|Sipari|Areca catechu|390,11.2,4.8,10.4,65.9,13.3,1.4|293,103,4.2,-,-,0.21,0.40,1.3,0,0,0,0
121|Cashew nut|Kaju|Anacardium occidentale|528,4.7,20.3,43.7,28.4,1.3,2.5|37,442,3.3,5.6,-,0.46,0.24,1.9,1,40,0,0
122|Coconut|Kopra|Cocos nucifera|321,49.9,3.1,29.2,16.4,3.0,0.9|24,129,2.0,1.1,-,0.07,0.03,0.6,3,0,0,0
123|Chilgoza (pine nut) roasted|Chilgoza|Pinus gerardiana|572,4.7,17.3,40.0,35.2,1.0,2.4|100,375,3.1,-,-,0.32,0.30,3.6,0,0,0,0
124|Pistachio|Pista|Pistacia vera|590,4.2,22.5,55.7,14.1,1.7,2.6|130,420,6.0,2.2,-,0.70,0.19,1.6,0,26,55,0
125|Poppy seed|Khash-khash|Papaver somniferum|452,4.7,14.2,2.0,76.8,1.8,5.7|969,638,5.8,6.2,-,0.88,0.00,0.9,0,0,0,0
126|Peanut (groundnut)|Mongphali|Arachis hypogaea|552,4.5,25.0,44.1,23.1,2.5,2.5|70,362,2.6,1.8,-,0.82,0.21,14.8,0,37,0,0
127|Sesame seed|Till|Sesamum indicum|580,5.9,19.2,51.6,17.0,3.5,3.1|694,429,16.9,7.8,-,0.77,0.41,5.3,0,60,1,0
128|Raisin|Kish Mish|Vitis vinifera|312,16.8,3.1,0.8,77.1,0.7,2.0|41,78,4.1,0.3,-,-,0.08,0.5,1,0,1,0
""",
"Dairy Products": """
129|Butter milk (lassi)|Lassi||31,93.9,0.8,1.2,0.6,0,0.2|30,30,0.8,0.4,-,0.04,0,0,0,0,8,4
130|Curd (dahi)|Dahi||52,90.1,2.9,3.1,3.3,0,0.7|130,95,0.3,-,-,0.05,0.16,0.1,0,0,0,0
131|Cheese (paneer)|Paneer||35,42.4,22.4,26.7,4.2,0,4.3|545,300,2.0,3.1,27,0.05,0.40,0.3,0,400,278,105
132|Cream (balai)|Balai||361,56.4,2.3,38.9,2.2,0,0.6|60,50,0.1,-,7,0.03,0.14,0.1,1,144,252,37
133|Milk buffalo fluid whole||| 105,82.6,4.5,7.8,4.4,0,0.8|173,103,0.2,0.2,-,0.05,0.12,0.1,1,26,53,19
134|Milk cow fluid whole|||66,87.4,3.3,3.9,4.6,0,0.7|120,87,0.3,0.2,11,0.04,0.16,0.2,1,28,44,14
135|Milk goat fluid whole|||70,86.6,3.4,3.8,7.1,0,0.7|150,120,0.1,0.4,-,0.04,0.12,0.3,1,0,56,11
136|Milk human fluid whole (breast milk)|||62,86.9,1.3,3.9,7.2,0,0.2|32,19,0.2,0.2,-,0.02,0.05,0.2,5,0,64,14
137|Milk cow dried skimmed (skim milk powder)|||331,3.4,36.4,1.1,52.0,0,6.9|1272,1017,1.4,4.1,7,0.37,1.80,1.0,7,0,8,20
138|Milk cow dried whole (whole milk powder)|||466,3.7,25.2,25.1,37.2,0,5.9|938,739,0.6,3.3,-,0.28,1.36,0.9,7,0,280,97
139|Yogurt|||71,83.5,3.5,1.2,5.3,0,0.9|166,142,0.4,0.6,-,0.03,0.14,0.1,0,5,30,13
140|Ice cream|||148,67.3,3.9,4.5,22.0,0,0.8|122,105,0.1,0.7,-,0.04,0.19,0.1,1,23,117,59
""",
"Meat and Meat Products": """
141|Beef|Gai ka Ghost|Bos taurus|244,62.9,17.6,18.6,0,0,0.9|12,161,2.4,1.0,-,0.06,0.23,4.4,0,621,0,99
142|Beef liver|Kalajee|Bos taurus|136,70.5,19.1,3.4,5.3,0,1.3|6,322,7.4,3.9,150,0.31,1.59,12.1,32,2600,12301,354
143|Beef kidney|Gurday|Bos taurus|125,77.2,14.8,5.3,1.5,0,1.2|13,206,6.7,1.9,-,0.32,1.90,6.3,14,0,264,285
144|Beef heart|Dil|Bos taurus|112,77.6,15.9,4.4,1.3,0,1.1|6,164,4.3,2.4,-,0.41,0.32,6.7,3,8,0,140
145|Buffalo meat|Bains ka Ghost|Babalus buffelus|123,76.4,19.0,3.2,2.0,0,1.1|12,188,3,1.9,-,0.07,0.35,4.1,0,0,0,46
146|Chicken meat|Murghi Ghost|Gallus domesticus|187,68.7,18.8,17.6,0,0,1.1|15,187,1.9,1.5,67,0.08,0.16,7.6,0,42,16,70
147|Duck meat|Batak Ghost|Anas boschas domestica|326,56.3,16.0,27.7,0,0,0.9|14,181,1.6,1.9,-,0.09,0.22,5.5,0,0,24,77
148|Goat meat (mutton)|Bakri Ghost|Capra hirsus|164,71.5,19.6,11.2,0.1,0,1.3|10,163,2.2,4.5,-,0.16,0.18,4.5,0,0,0,84
149|Goat liver|Kalajee|Capra hirsus|152,69.7,19.2,8.3,3.4,0,1.4|8,395,5.8,-,-,0.42,3.30,18,47,2850,4091,350
150|Goat kidney|Gurday|Capra hirsus|104,77.6,18.0,2.8,0.2,0,1.2|18,264,6.4,-,-,0.45,1.60,8,7,0,0,0
151|Goat heart|Dil|Capra hirsus|126,78.8,11.0,8.3,1.8,0,0.6|10,100,4.2,-,-,1.50,2.01,22.7,8,0,0,0
152|Sheep meat|Domba Ghost||175,69.5,17.5,7.7,1.0,0,1.2|7,171,2.2,-,-,0.13,0.19,4.5,0,0,0,98
153|Pigeon meat|Kabootar Ghost|Clumba domestica|171,66.8,23.2,8.5,0,0,1.2|12,290,3.4,2.7,-,0.11,0.28,5.3,0,0,28,90
154|Crab|Kaikra|Portunus pelagicus|88,77.7,16.7,1.7,1.4,0,2.1|116,168,1.8,3.5,33,0.08,0.03,0.2,0,45,2,78
""",
"Fish": """
155|Fish Roa|Muchli|Labeo rohita|101,75.8,19.0,2.2,2.9,0,2|105,90,1.1,1.3,-,0.05,0.07,0.7,0,22,0,60
156|Fish Promfret (pomfret)|Muchli|Labeo rohita|87,77.9,18.9,1.4,1.8,0,1.5|150,225,0.9,1.2,-,0.10,0.15,2.6,0,20,0,0
157|Fish Khaga|Muchli|Labeo rohita|104,76.1,19.7,1.8,1.1,0,1.3|40,80,0.2,1.1,-,0.04,0.10,2.2,0,30,0,0
158|Fish Shanghara|Muchli|Labeo rohita|132,72.4,21.2,3.4,1.8,0,1|36,75,0.9,1.0,-,0.08,0.12,1.8,0,40,0,0
159|Fish Soal|Muchli|Ophiocephalus striatus|117,74.5,20.1,2.9,2.2,0,1.5|88,120,0.7,1.3,24,0.12,0.08,2.0,0,20,0,50
160|Fish Surmai (kingfish)|Muchli|Cybium commersonii|103,74.4,21.0,2.2,1.8,0,1.5|92,165,1.8,1.2,-,0.13,0.20,0.8,3,30,26,0
161|Lobster|Jhenga|Palaemon spp.|91,78.2,18.5,1.3,0.9,0,1.5|60,214,1.0,3.0,9,0.01,0.80,3.0,2,0,28,95
162|Prawn|Jhenga|Penaeus spp.|96,79.5,16.5,1.3,1.1,1.1,1.5|120,217,1.0,1.3,-,0.03,0.80,3.0,0,0,11,0
163|Shrimp|Jhenga|Palaemonidae|102,78.1,17.0,1.0,0,0,1.5|257,267,1.6,1.2,-,0.85,0.12,2.2,1,0,18,147
""",
"Eggs": """
164|Chicken egg white (raw)|||50,87.8,10.5,0.1,1.4,0,0.6|9,11,0.4,0.01,-,0.01,0.30,0.1,0,0,0,0
165|Chicken egg yolk (raw)|||350,51.4,16.1,31.0,0.5,0,1.8|150,538,6.5,3.1,-,0.23,0.42,0.1,0,626,584,1281
166|Chicken egg whole (raw)|||155,72.2,12.2,11.2,0.8,0,1.0|54,210,2.7,1.1,-,0.10,0.29,0.1,0,224,191,425
167|Chicken egg boiled|||163,74.3,12.8,11.7,0.8,0,0.0|63,227,3.2,1.1,-,0.10,0.37,0.1,0,0,168,424
168|Duck egg white (raw)|||53,87.1,10.5,0.1,1.6,0,0.7|5,7,0.0,1.4,-,0.00,0.00,0.2,0,0,0,0
169|Duck egg yolk (raw)|||365,47.9,13.4,32.1,4.8,0,1.8|145,326,5.0,3.2,-,0.51,0.91,0.2,0,695,1992,0
170|Duck egg whole (raw)|||183,68.0,12.8,13.5,4.3,0,1.2|56,204,2.9,1.4,-,0.15,0.35,0.2,0,198,420,884
171|Duck egg boiled|||193,71.3,13.2,14.2,0.7,0,0.0|63,220,3.6,1.2,-,0.13,0.34,0.2,0,0,467,0
""",
"Fats and Oils": """
172|Butter|||721,16.5,0.8,80.6,1.1,0,0.5|25,22,0.2,0.1,26,0.01,0.12,0.1,0,480,754,219
173|Ghee|||874,0.5,0.3,99.1,0.0,0,0.1|2,3,0.0,-,-,0,0,0,0,450,576,0
174|Ghee (buffalo)|||900,0.2,0.2,99.5,0.0,0,0.1|0,0,0.0,-,-,0,0,0,0,570,590,80
175|Lard (raw)|||899,0.0,0.2,99.9,0.0,0,0|0,0,0.0,0.1,-,0,0,0,0,0,0,95
176|Dalda (hydrogenated oil / vanaspati)|||892,0.0,0.0,100.0,0.0,0,0|0,0,0,-,-,0,0,0,0,0,0,0
177|Corn oil|||900,0.0,0.0,100.0,0.0,0,0|0,0,0,0,-,0,0,0,0,0,0,0
178|Soybean oil|||887,0.1,0.0,99.9,0.0,0,0|0,0,0,0.02,-,0,0,0,0,0,0,0
179|Sunflower oil|||900,0.0,0.0,100.0,0.0,0,0|0,0,0,-,-,0,0,0,0,0,0,0
180|Coconut oil|||884,0.0,0.0,99.9,0.0,0,0|2,3,0,0,-,0,0,0,0,0,0,0
181|Cotton oil|||882,0.0,0.0,100.0,0.0,0,0|0,0,0,0,-,0,0,0,0,0,0,0
182|Olive oil|||900,0.0,0.0,99.9,0.0,0,0|0,0,0,0.1,-,0,0,0,0,0,0,0
183|Groundnut oil|||882,0.0,0.0,100.0,0.0,0,0|0,0,0,0,-,0,0,0,0,0,0,0
184|Sesame oil|||886,0.1,0.2,99.9,0.1,0,0|10,5,0.1,0,-,0.01,0.07,0.1,0,0,0,0
""",
"Sugars, Sweets and Beverages": """
185|Sugar white|||390,0.4,0.0,0.0,99.5,0.0,0.1|6,1,0.6,0.0,2,0,0,0,0,0,0,0
186|Sugar brown|||371,2.7,0.0,0.0,95.8,0.0,1.5|80,30,2.8,2.9,2,0.01,0.03,0.2,0,0,0,0
187|Gur (jaggery)|Gur||310,5.9,0.2,0.0,90.1,0.0,3.6|45,40,3.1,0.0,2,0,0,0,3,0,0,0
188|Honey|||310,14.8,0.3,0.2,81.5,0.1,0.2|6,11,0.9,0.4,-,0.01,0.04,0.2,0,0,0,0
189|Barfi (sweet)|||384,3.4,1.5,0.8,92.2,2.5,0.9|76,15,1.7,0.2,-,0,0,0,0,0,0,0
190|Jaleebi (jalebi sweet)|||395,10.8,0.8,9.8,77.6,1.2,0.4|70,14,1.6,0.0,-,0,0,0,0,0,0,0
191|Koa (khoa, whole buffalo milk)|||401,35.6,14.6,31.2,15.5,0.0,3.1|650,420,5.8,-,-,0,0,0,0,0,0,0
192|Halwa Sohen|||481,2.4,0.3,19.9,76.3,7.9,0.1|8,7,1.0,-,-,0,0,0,0,0,0,0
193|Carbonated beverages (Pepsi, Coke, 7-UP)|||39,90.2,0.0,0.0,9.8,0.0,0.0|0,0,0.0,0.01,3,0,0,0,0,0,0,0
194|Lemon juice|||43,89.4,0.3,0.0,10.0,0.0,0.3|6,18,0.1,0.1,-,0.02,0,0.1,5,0,2,0
195|Mango juice|||74,85.5,0.4,0.4,12.8,0.5,0.4|14,16,1.3,0.2,-,0.08,0.06,0.5,0,0,0,0
196|Coffee instant (dry powder)|||134,2.6,0.0,0.0,35.0,0.0,9.7|179,383,5.6,0.4,-,0.00,0.21,30.6,0,0,0,0
197|Black tea leaves dried|||292,8.5,22.4,2.4,59.0,8.4,5.0|319,327,24.3,3.2,-,0.06,0.78,7.3,9,2700,0,0
198|Green tea leaves dried|||300,7.6,26.3,4.8,52.1,8.9,4.7|243,413,18.9,0.03,-,0.37,1.30,4.9,230,8400,0,0
""",
}

# Values that look like misprints in the printed table (kept, but flagged / excluded from rankings)
NOTES = {
    52: "Printed Vitamin A of 70830 RE is almost certainly a misprint in the source table.",
    80: "Printed Thiamin of 16.8 mg is almost certainly a misprint in the source table.",
    131: "Printed energy of 35 kcal is inconsistent with its protein/fat (roughly 350 kcal expected).",
    43: "Printed energy of 236 kcal looks inconsistent with its fat/protein content.",
}
SUSPECT = {(52, "vita"), (80, "thiamin"), (131, "energy"), (43, "energy")}

# ----------------------------------------------------------------------------
# NARRATIVE KNOWLEDGE (preface, RDAs, weaning foods, traditional dishes ...)
# ----------------------------------------------------------------------------
TRAD = [
 ("Chapati", "282 kcal; moisture 31.0 g; protein 9.7 g; fat 2.0 g; carbohydrate 54.7 g; fibre 1.0 g; ash 1.6 g; calcium 0.5 mg; iron 0.2 mg; vitamin C 0.9 mg",
  "Ingredients: wheat flour 200 g (1 cup), iodized salt (1/2 tsp), water as needed. Method: add salt to flour, knead with water to a soft dough, rest 5-10 min, make small balls, press into flat breads and bake on an iron plate at medium flame."),
 ("Daal Masoor Curry (lentil curry)", "96 kcal; moisture 75.1 g; protein 5.2 g; fat 2.5 g; carbohydrate 12.6 g; fibre 1.0 g; ash 1.2 g; calcium 0.8 mg; iron 1.1 mg; vitamin C 3.0 mg",
  "Ingredients: masoor lentil 250 g (1 cup), ghee/oil 40 g (4 tbsp), garlic 3 g (3 cloves), salt, red chilli powder 2 g, turmeric 1 g, cumin seeds 2 g, water 1000-1200 ml. Method: soak lentil 1 hour, cook with spices and water until tender, mix well; brown garlic in oil, add cumin, pour over lentil; serve hot with rice or chapati."),
 ("Alu Ghosht (potato meat curry)", "120 kcal; moisture 73.0 g; protein 7.0 g; fat 4.0 g; carbohydrate 13.0 g; fibre 2.0 g; ash 1.0 g; calcium 1.1 mg; iron 0.5 mg; vitamin C 1.4 mg",
  "Ingredients: beef 250 g, ghee/oil 50 g, potatoes 200 g, onion 100 g, tomato 100 g, garlic 5 g, ginger 2 g, coriander leaves 2 g, salt 4 g, red chilli 2 g, coriander powder 4 g, garam masala 2 g, water 1200-1500 ml. Method: fry onion, garlic, ginger; add meat, tomatoes, spices and 2 cups water; cook until meat almost tender; add potatoes and remaining water; cook until potatoes are tender and gravy thickens; sprinkle garam masala and coriander."),
 ("Kalool (kidney bean curry)", "162 kcal; moisture 58.0 g; protein 11.7 g; fat 1.5 g; carbohydrate 24.3 g; fibre 2.5 g; ash 2.0 g; calcium 1.0 mg; iron 0.8 mg; vitamin C 2.1 mg",
  "Ingredients: red kidney beans 500 g (2 cups), onion 100 g, garlic 5 g, tomatoes 150 g, ghee/oil 40 g, spices, baking soda 4 g, water 1200-1500 ml. Method: soak beans in water with soda 2 hours, boil until tender, fry onion and garlic, add tomatoes and spices, cook until tender, mix in boiled beans, cook 5-10 min, add coriander."),
 ("Kofta (meat balls)", "152 kcal; moisture 65.0 g; protein 13.5 g; fat 4.0 g; carbohydrate 14.5 g; fibre 0.0 g; ash 3.0 g; calcium 1.1 mg; iron 1.0 mg; vitamin C 0.3 mg",
  "Ingredients: minced beef 250 g, onion 100 g, green chillies 15 g, ginger 2 g, spices, chickpea powder 8 g, poppy seed powder 2 g; curry of ghee/oil 50 g, onion 100 g, tomato 100 g, garlic 5 g, ginger, spices, water. Method: chop kofta ingredients in electric chopper 4-5 min, make small balls; fry onion, garlic, ginger; add spices, tomatoes and 1/2 cup water; cook until tender; add meat balls and cook 1/2 hour."),
 ("Pulao Gosht (rice with beef)", "179 kcal; moisture 62.0 g; protein 11.0 g; fat 6.0 g; carbohydrate 18.9 g; fibre 1.1 g; ash 1.0 g; calcium 1.0 mg; iron 0.3 mg; vitamin C 0.0 mg",
  "Ingredients: beef 250 g, rice 400 g (3 cups), ghee/oil 50 g, onion 100 g, garlic 5 g, ginger 2 g, tomato 100 g, salt, chilli, garam masala, water 1500-2000 ml. Method: boil meat with water, salt, garlic until nearly tender and keep the soup; brown onions, add ginger, tomatoes, meat and spices, fry; add rice and soup; cook until water is absorbed."),
 ("Shami Kabab", "137 kcal; moisture 68.0 g; protein 10.2 g; fat 3.0 g; carbohydrate 16.3 g; fibre 0.0 g; ash 2.5 g; calcium 1.0 mg; iron 0.9 mg; vitamin C 0.4 mg",
  "Ingredients: minced beef 500 g, daal channa 250 g, onion 100 g, garlic 8 g, ginger 10 g, ghee/oil 40 g, eggs 2, salt, chilli, coriander powder, garam masala, water 1000 ml. Method: boil meat, daal, onion, ginger, garlic with spices until tender and water dries; chop in electric chopper; make small round cakes; dip in beaten egg and fry until brown."),
 ("Chapal Kabab", "134 kcal; moisture 74.0 g; protein 5.0 g; fat 6.5 g; carbohydrate 12.8 g; fibre 1.5 g; ash 1.3 g; calcium 0.3 mg; iron 1.5 mg; vitamin C 0.2 mg",
  "Ingredients: minced beef 250 g, onion 150 g, green chillies 20 g, ghee/oil 40 g, eggs 2, salt, red chilli, coriander powder, garam masala. Method: mix everything into the mince, make medium round cakes and fry well in oil; serve hot."),
 ("Chicken Curry", "167 kcal; moisture 68.0 g; protein 9.8 g; fat 8.5 g; carbohydrate 11.7 g; fibre 0.0 g; ash 1.0 g; calcium 3.0 mg; iron 0.5 mg; vitamin C 0.0 mg",
  "Ingredients: chicken 500 g, ghee/oil 100 g, onion 200 g, tomatoes 200 g, garlic 10 g, ginger 5 g, spices, water 500 ml. Method: fry chicken pieces and set aside; in same oil fry onion, ginger, garlic; add spices and tomatoes, fry to a paste; add chicken, cook until almost tender; add water, simmer 10 min; add garam masala and coriander."),
 ("Haleem", "156 kcal; moisture 62.4 g; protein 10.2 g; fat 2.0 g; carbohydrate 23.2 g; fibre 1.0 g; ash 1.0 g; calcium 31.0 mg; iron 1.2 mg; vitamin C 8.6 mg",
  "Ingredients: boneless beef 1000 g, mung, masur, channa, mash daal 125 g each, crushed wheat (dalia) 125 g, crushed oats 125 g, rice 50 g, ghee/oil 80 g, onions 150 g, tomatoes 150 g, garlic 10 g, ginger 10 g, mint 8 g, 2 lemons, spices, water 500 ml. Method: boil all daals until tender and mash; fry 1 onion and garlic in half the oil; add meat, tomatoes, water and spices; cook until meat tender; add mashed daals and mash again with meat; fry rest of onions and pour over; garnish with mint and lemon."),
 ("Machli (fried fish)", "237 kcal; moisture 58.0 g; protein 23.7 g; fat 14.2 g; carbohydrate 1.8 g; fibre 0.3 g; ash 1.1 g; calcium 42.0 mg; iron 1.5 mg; vitamin C 0.2 mg",
  "Ingredients: cleaned fish 500 g, ghee/oil 80 g, garlic 15 g, salt, red chilli, coriander powder, garam masala, ajwain 1 g, vinegar 40 ml. Method: salt the fish, rest 1 hour, wash; mix spices with garlic and vinegar; coat fish; fry in hot oil until brown."),
 ("Sajji (roasted meat)", "157 kcal; moisture 60.5 g; protein 17.2 g; fat 6.6 g; carbohydrate 1.5 g; fibre 0.0 g; ash 1.2 g; calcium 15.0 mg; iron 1.8 mg; vitamin C 0.0 mg",
  "Ingredients: lamb's leg 500 g, salt 12 g, ghee/oil 40 g. Method: salt the leg and pierce a rod through it, light coal fire, arrange leg around it, rub oil from time to time, remove when well done."),
 ("Biryani (rice with meat)", "197 kcal; moisture 57.6 g; protein 9.1 g; fat 6.7 g; carbohydrate 23.8 g; fibre 0.8 g; ash 1.2 g; calcium 52.0 mg; iron 0.9 mg; vitamin C 3.6 mg",
  "Ingredients: chicken 250 g, rice 200 g, onion 100 g, tomato 100 g, garlic 5 g, potato 80 g, ghee/oil 50 g, spices, water 2000 ml. Method: fry onion and garlic; add spices, meat, tomatoes; add 2 cups water and potatoes, cook until tender; par-cook rice and strain; mix rice and meat; cook on low heat 30 minutes."),
 ("Halwa Suji (semolina halwa)", "337 kcal; moisture 21.0 g; protein 2.9 g; fat 12.0 g; carbohydrate 52.1 g; fibre 12.0 g; ash 0.2 g; calcium 0.7 mg; iron 0.1 mg; vitamin C 0.0 mg",
  "Ingredients: semolina 150 g, ghee 100 g, sugar 120 g, cardamom 4 g, water 500 ml. Method: fry cardamom in ghee, fry semolina until golden brown, add sugar, add hot water and simmer 15-20 min."),
 ("Zarda (sweet rice)", "246 kcal; moisture 43.0 g; protein 4.5 g; fat 4.0 g; carbohydrate 46.5 g; fibre 0.5 g; ash 1.5 g; calcium 0.4 mg; iron 0.5 mg; vitamin C 0.3 mg",
  "Ingredients: rice 250 g, sugar 200 g, ghee/oil 50 g, cardamom 2 g, almonds and pistachio 50 g, orange food colour 1 g, water 1000 ml. Method: boil rice with colour until half done, strain; fry cardamom in oil, add sugar and water; add rice and simmer 10-15 min; top with almonds and pistachio."),
 ("Kheer (rice pudding)", "125 kcal; moisture 72.2 g; protein 3.6 g; fat 2.7 g; carbohydrate 18.2 g; fibre 0.2 g; ash 1.1 g; calcium 137 mg; iron 0.2 mg; vitamin C 1.7 mg",
  "Ingredients: whole milk 500 ml, cream 125 g, sugar 125 g, rice 100 g, cardamom 2 g, almond and pistachio 20 g, water 500 ml. Method: boil rice in water, mash and add milk and cream, cook until creamy, add sugar, cardamom, nuts; chill and serve."),
 ("Halwa Gajjar (carrot halwa)", "410 kcal; moisture 22.6 g; protein 5.1 g; fat 24.2 g; carbohydrate 42.0 g; fibre 2.1 g; ash 1.8 g; calcium 150 mg; iron 1.1 mg; vitamin C 2.0 mg",
  "Ingredients: red carrots (shredded) 500 g, sugar 250 g, ghee 250 g, milk 1000 ml, cardamom 2 g, almond and pistachio 20 g. Method: boil carrots with milk until milk dries and carrots tender, add sugar and cook, add ghee and cardamom and cook until the mixture leaves the ghee, add nuts and serve hot."),
]

NARRATIVE = [
("About the book",
 "Food Composition Table for Pakistan (Revised 2001), prepared by Prof. Dr. Tajammal Hussain, Department of Agricultural Chemistry, NWFP Agricultural University Peshawar, with UNICEF Islamabad and the Ministry of Planning and Development, Government of Pakistan. It covers about 200 foods plus traditional recipes and weaning/supplementary food mixes. It adds micronutrients (iron, iodine, vitamin A, beta-carotene, zinc) and cholesterol compared with the 1985 edition. All composition values are per 100 g of edible portion. Foods are grouped into: cereals, legumes, vegetables, roots and tubers, spices and condiments, fruits, nuts and dry fruits, dairy products, meat and meat products, fish, eggs, fats and oils, sugars/sweets/beverages."),
("Preface - nutrition situation in Pakistan",
 "Malnutrition is a major problem in Pakistan. About 8 million malnourished children at the start of 2000; one-third of pregnant women are malnourished; one-fourth of newborns have low birth weight. Maternal malnutrition affects 34 percent of pregnant women (severely underweight) and 48 percent of lactating women have caloric intake below 70 percent of recommended. Vitamin A deficiency affects about 30 percent of children (NWFP micronutrient survey). Iron deficiency anaemia is serious among children and women of reproductive age. Over 70 percent of the population of the Northern Areas suffers from iodine deficiency disorders and up to 40 million people in the country might be affected. Pakistan's dietary intake pattern is below the recommended level."),
("Table 1 - Desirable dietary pattern",
 "Desirable dietary pattern (percent calories share, grams per day). FAO: cereals 40% (240 g), pulses 6% (38 g), animal products 20% (200 g), added fats 10% (23 g), sugar 12% (65 g), vegetables and fruits 10% (350 g), others 1% (30 g); 2100 kcal, protein 71.5 g. 1999 dietary intake pattern in Pakistan (FBS 1990): cereals 58.4% (348 g), pulses 2.4% (14 g), animal products 8.3% (80 g), added fats 15.4% (37 g), sugar 11.6% (66 g), vegetables and fruits 3.1% (108 g), others 2 g; 1900 kcal, protein 53.2 g. 2000 benchmark adopted for Pakistan: cereals 52% (314 g), pulses 5% (31 g), animal products 15% (148 g), added fats 10% (23 g), sugar 12% (67 g), vegetables and fruits 6% (220 g); 2150 kcal, protein 66.8 g."),
("Table 2 - Pakistani food basket (2100 kcal)",
 "Pakistani food basket based on 2100 calories per day: wheat (atta) 300 g; rice 60 g; other cereals 15 g; pulses 30 g; meat products 40 g; dairy products 150 g; fats 30 g; sugar 50 g; fruits and vegetables 100 g. Requirements vary with age, sex, activity, pregnancy, lactation, infection and convalescence."),
("Table 3 - Recommended Daily Allowances (children)",
 "Recommended daily allowances for the Pakistani population (source: Khan and Khan 1980). Columns: weight, energy kcal, protein g, vitamin A RE, vitamin D ug, iron mg, iodine ug, zinc mg. Children both sexes: 0-1 yr 7.3 kg, 820 kcal, 12 g protein, 350 RE, 10 ug D, 15 mg iron, 50 ug iodine, 15 mg zinc. 1-3 yr 11.9 kg, 1250 kcal, 23 g, 400, 10, 20 mg, 90, 15. 3-5 yr 15.9 kg, 1510, 26 g, 400, 8.3, 20, 90, 15. 5-7 yr 19.6 kg, 1710, 30 g, 400, 4.2, 20, 90, 15. 7-10 yr 25.9 kg, 1880, 38 g, 400, 2.5, 25, 120, 15. Boys 10-12 yr 34.0 kg, 2170 kcal, 50 g, 500 RE, 2.5, 35 mg iron, 120, 15. Boys 12-14: 43.2 kg, 2360, 64 g, 600, 2.5, 35, 150, 15. Boys 14-16: 54.5 kg, 2620, 75 g, 600, 2.5, 30, 150, 15. Boys 16-19: 63.6 kg, 2820, 84 g, 600, 2.5, 30, 150, 15. Girls 10-12: 35.4 kg, 1925, 52 g, 500, 2.5, 30, 120, 15. Girls 12-14: 44.2 kg, 2040, 62 g, 600, 2.5, 30, 150, 15. Girls 14-16: 51.5 kg, 2135, 69 g, 550, 2.5, 20, 150, 15. Girls 16-19: 54.6 kg, 2150, 66 g, 500, 2.5, 20, 150, 15."),
("Table 3 - Recommended Daily Allowances (adults, pregnancy, lactation)",
 "Recommended daily allowances (Khan and Khan 1980). Men moderately active, average 25 years: 55.0 kg, 2550 kcal, protein 0.57 g/kg, vitamin A 750 RE, vitamin D 2.5 ug, iron 20 mg, iodine 150 ug, zinc 15 mg. Women moderately active, childbearing age: 46.0 kg, 2160 kcal, protein 0.52 g/kg, vitamin A 750 RE, vitamin D 2.5 ug, iron 30 mg, iodine 150 ug, zinc 20 mg. Pregnant women: +350 kcal, +10 g protein, vitamin A 750 RE, vitamin D 10 ug, iron 40 mg, iodine 200 ug, zinc 20 mg. Lactating women: +350 kcal, +26 g protein, vitamin A 1200 RE, vitamin D 10 ug, iron 30 mg, iodine 200 ug, zinc 25 mg."),
("Methodology - how nutrients were analysed",
 "Samples were bought from various markets and mixed into composite samples; weaning mixes and traditional dishes were prepared in NWFP Agricultural University labs using local home methods and analysed by AOAC (1994) methods. Energy: adiabatic bomb calorimeter. Moisture: direct heating at 110 C. Protein: Kjeldahl autoanalyser (nitrogen x conversion factor). Fat: Soxtec with petroleum ether. Crude fibre: Tecator Fibertec. Ash: 550-600 C furnace. Carbohydrate: by difference (100 minus moisture, protein, fat, ash, fibre). Phosphorus: colorimetry. Calcium, iron, zinc: atomic absorption spectrophotometer after wet digestion. Iodine: spectrophotometric and ion selective electrode. Thiamin and riboflavin: fluorometry. Niacin: colorimetry. Vitamin C: 2,6-dichlorophenol-indophenol dye method. Vitamin A and beta-carotene: HPLC. Cholesterol: gas liquid chromatography."),
("Statistical comparison of 2001 vs 1985 tables",
 "Paired T-tests compared the 2001 table with 1985. Cereal mean energy fell from 324.52 kcal (1985) to 320.91 (2001), not significant. Moisture changed significantly in roots and tubers and dairy. Protein changed significantly in nuts and dry fruits and eggs. Fat and carbohydrate changed significantly in fruits and condiments; sweets differed in fat. Calcium changed in vegetables and meat; phosphorus in condiments, nuts and meat; iron in fruits; thiamin in legumes; riboflavin in vegetables; niacin in vegetables and meat; vitamin C in nuts, dairy and fish. Differences may be due to varieties, methods, errors and the 16-year gap."),
("Growth chart",
 "A growth chart (Khan and Khan 1980) is used by nutritionists and health workers to monitor child growth and promote healthy growth; upper reference curve is the WHO standard median for boys and the lower line is the 3rd centile for girls."),
("Weaning foods - background",
 "Protein energy malnutrition is widely prevalent (56 percent) among Pakistani children, due to inadequate food, illiteracy, poverty, unclean water, sanitation and poor weaning practices. Best time to introduce solid food is about 4-6 months, and mothers should continue breastfeeding up to 2 years. Many Pakistani mothers delay solids until 1-1.5 years, contributing to PEM and child mortality. Low-cost weaning mixes are formulated for infants 6 months to 1 year and supplementary mixes for children 2 to 6 years using local ingredients."),
("Weaning food 1 - Kitchri",
 "Kitchri weaning food. Ingredients: rice 60 g, dal mung 30 g, iodized salt to taste, fat/oil fortified with vitamin A 5 g. Method: wash and soak rice and mung 1/2 hour; cook with 1 cup water and salt on medium flame 20-25 min until soft; mash; add 1 tsp hot oil; serve warm. Nutrient composition per 100 g: 300 kcal, protein 11.4 g, fat 5.2 g, calcium 120 mg, phosphorus 500 mg, iron 6 mg."),
("Weaning food 2 - Rice Kheer",
 "Rice kheer weaning food. Ingredients: rice 30 g, milk 120 ml, sugar 5 g. Method: wash and soak rice 1/2 hour, cook in 1/2 cup water 20-25 min until soft, mash, add sugar and milk and cook 10 min until creamy; serve warm. Per 100 g: 220 kcal, protein 5.2 g, fat 3.0 g, calcium 150 mg, phosphorus 180 mg, iron 3 mg."),
("Weaning food 3 - Feerni",
 "Feerni weaning food. Ingredients: wheat flour suji (semolina) 20 g, milk 120 ml, sugar 5 g. Method: fry suji without oil until brown, add milk and sugar, cook 10-15 min until soft and creamy; serve warm. Per 100 g: 200 kcal, protein 5.2 g, fat 3.0 g, calcium 150 mg, phosphorus 250 mg, iron 3 mg."),
("Weaning food 4 - Wheat Dalia",
 "Wheat dalia weaning food. Ingredients: dalia (shredded wheat) 20 g, milk 120 ml, sugar 5 g, water 200 ml. Method: clean and soak dalia 1/2 hour, cook in 1 cup water on low flame 15-20 min until tender, turn off flame, add milk and sugar; serve warm. Per 100 g: 400 kcal, protein 8.4 g, fat 6.0 g, calcium 300 mg, phosphorus 380 mg, iron 2 mg."),
("Weaning food 5 - Banana Kheer",
 "Banana kheer weaning food. Ingredients: banana 80 g, milk 120 ml, sugar 5 g. Method: mash peeled banana, add boiled milk and sugar, mix to creamy consistency and serve. Per 100 g: 200 kcal, protein 3.0 g, fat 2.8 g, calcium 160 mg, phosphorus 140 mg, iron 1.5 mg."),
("Supplementary food mix recipes 1 and 2",
 "Supplementary food mix Recipe-1: wheat flour 30 g, roasted channa 30 g, fat/oil 10 g, gur/raw sugar/refined sugar 30 g. Fry wheat flour with oil until brown, grind channa and sugar, mix. Per 100 g: 460 kcal, protein 10.4 g, fat 12.0 g, calcium 52 mg, phosphorus 160 mg, iron 4 mg. Recipe-2: wheat flour 40 g, groundnuts 40 g, gur/sugar 20 g. Fry wheat flour, grind roasted groundnuts and sugar, mix. Per 100 g: 520 kcal, protein 13.8 g, fat 12.2 g, calcium 60 mg, phosphorus 260 mg, iron 3 mg."),
("Supplementary food mix recipes 3 and 4",
 "Supplementary food mix Recipe-3: dal channa 35 g, groundnut 35 g, gur/sugar 30 g; grind roasted channa, groundnut and sugar and mix. Per 100 g: 610 kcal, protein 16.4 g, fat 15.8 g, calcium 100 mg, phosphorus 200 mg, iron 4 mg. Recipe-4: wheat flour 30 g, groundnut 20 g, dal mung 20 g, gur/sugar 30 g; fry wheat flour until brown, roast mung and groundnuts, grind with sugar, mix. Per 100 g: 440 kcal, protein 14.1 g, fat 11.7 g, calcium 65 mg, phosphorus 170 mg, iron 3 mg."),
("Traditional foods - overview",
 "The book gives nutrient composition and recipes of 17 popular traditional Pakistani dishes: chapati, daal masoor curry, alu ghosht, kalool (kidney bean curry), kofta, pulao gosht, shami kabab, chapal kabab, chicken curry, haleem, machli (fried fish), sajji, biryani, halwa suji, zarda, kheer, halwa gajjar. 70-80 percent of the population eats these in daily diets (Messer and Kuhnlein, 1986). Note: for the dishes, calcium and iron are printed in mg and several values look very small (e.g. calcium 0.5 mg for chapati) - they are reported exactly as printed."),
]

# ----------------------------------------------------------------------------
# BUILD DOCUMENTS
# ----------------------------------------------------------------------------
def _num(s):
    s = s.strip()
    return None if s in ("-", "") else float(s)

def fmt(v):
    return f"{v:g}"

def load_foods():
    foods = []
    for cat, block in RAW.items():
        for line in block.strip().splitlines():
            line = line.strip()
            if not line:
                continue
            p = [x.strip() for x in line.split("|")]
            if len(p) != 6:
                log.warning("Bad row skipped: %s", line[:60]); continue
            prox = [_num(x) for x in p[4].split(",")]
            micro = [_num(x) for x in p[5].split(",")]
            vals = (prox + [None] * 7)[:7] + (micro + [None] * 12)[:12]
            foods.append(dict(id=int(p[0]), name=p[1], urdu=p[2], sci=p[3], cat=cat,
                              v=dict(zip(KEYS, vals))))
    return foods

def food_text(fd):
    head = f"Food #{fd['id']} - {fd['name']}"
    if fd["urdu"]:
        head += f" (Urdu: {fd['urdu']})"
    if fd["sci"]:
        head += f" [{fd['sci']}]"
    head += f". Category: {fd['cat']}. Composition per 100 g edible portion: "
    parts = []
    for k, label, unit in FIELDS:
        v = fd["v"].get(k)
        parts.append(f"{label} {fmt(v)} {unit}" if v is not None else f"{label} not reported")
    txt = head + "; ".join(parts) + "."
    if fd["id"] in NOTES:
        txt += " NOTE: " + NOTES[fd["id"]]
    return txt

RANK_KEYS = ["energy", "protein", "fat", "carbs", "fibre", "calcium", "phosphorus", "iron", "zinc",
             "iodine", "thiamin", "riboflavin", "niacin", "vitc", "betacarotene", "vita", "cholesterol"]

def ranking_docs(foods):
    docs = []
    def rank(items, key, reverse=True):
        r = [(f, f["v"][key]) for f in items
             if f["v"].get(key) not in (None, 0) and (f["id"], key) not in SUSPECT]
        return sorted(r, key=lambda t: -t[1] if reverse else t[1])
    for key in RANK_KEYS:
        label, unit = LABEL[key]
        top = rank(foods, key)[:25]
        if top:
            s = "; ".join(f"{i+1}. {f['name']} (#{f['id']}) {fmt(v)}" for i, (f, v) in enumerate(top))
            docs.append((f"RANKING: top foods by {label}",
                         f"RANKING (top {len(top)}) of foods in the table with the HIGHEST / richest {label} ({unit} per 100 g edible portion), highest first: {s}."))
        low = rank(foods, key, reverse=False)[:15]
        if low:
            s = "; ".join(f"{i+1}. {f['name']} (#{f['id']}) {fmt(v)}" for i, (f, v) in enumerate(low))
            docs.append((f"RANKING: lowest foods by {label}",
                         f"RANKING of foods with the LOWEST non-zero {label} ({unit} per 100 g edible portion), lowest first: {s}."))
        for cat in RAW:
            items = [f for f in foods if f["cat"] == cat]
            top = rank(items, key)[:8]
            if len(top) >= 2:
                s = "; ".join(f"{i+1}. {f['name']} {fmt(v)}" for i, (f, v) in enumerate(top))
                docs.append((f"RANKING: {cat} by {label}",
                             f"RANKING within {cat}: highest {label} ({unit} per 100 g): {s}."))
    low = sorted([f for f in foods if f["v"]["energy"] and (f["id"], "energy") not in SUSPECT
                  and f["cat"] not in ("Fats and Oils",)], key=lambda f: f["v"]["energy"])[:20]
    docs.append(("RANKING: lowest energy foods",
                 "RANKING of foods with the LOWEST energy (kcal per 100 g), lowest first: " +
                 "; ".join(f"{f['name']} {fmt(f['v']['energy'])}" for f in low) + "."))
    return docs

def category_docs(foods):
    docs = []
    for cat in RAW:
        items = [f for f in foods if f["cat"] == cat]
        s = "; ".join(f"{f['name']}" + (f" ({f['urdu']})" if f["urdu"] else "") + f" #{f['id']}" for f in items)
        docs.append((f"CATEGORY LIST: {cat}", f"Category {cat} contains {len(items)} foods in the table: {s}."))
    return docs

def build_documents():
    foods = load_foods()
    docs = [(f"Food #{f['id']} {f['name']}", food_text(f), f) for f in foods]
    docs += [(t, x, None) for t, x in ranking_docs(foods)]
    docs += [(t, x, None) for t, x in category_docs(foods)]
    docs += [(t, x, None) for t, x in NARRATIVE]
    for name, nut, rec in TRAD:
        docs.append((f"Traditional dish: {name}",
                     f"Traditional Pakistani dish {name}. Nutrient composition per 100 g edible portion: {nut}. {rec}", None))
    return foods, docs

# ----------------------------------------------------------------------------
# INDEX
# ----------------------------------------------------------------------------
STATE = {"ready": False, "error": None, "foods": [], "docs": [], "index": None,
         "embedder": None, "t": 0.0, "name_toks": [], "doc_toks": [], "title_idx": {}, "progress": "starting"}

STOP = set("""the and what how much many does with from for food foods per grams gram which contain contains has have
vitamin vitamins iron protein calcium zinc energy calories calorie fat fats fibre fiber rich high low more most list give tell
about me is are in of a an to compare between vs best top than eat eating should can i my do it its on or any all
raw cooked whole grain flour fluid dried fresh boiled fried meat seed seeds juice oil milk content nutrition nutrient nutrients""".split())

def toks(s):
    out = set()
    for t in re.findall(r"[a-z]+", s.lower()):
        if len(t) >= 3 and t not in STOP:
            out.add(t[:-1] if t.endswith("s") and len(t) > 3 else t)
    return out

LSTOP = set("the and what how much many does with from for per which have has are was can you tell give about".split())

def ltoks(s):
    """Lighter tokenizer (keeps nutrient words) used for keyword fallback search."""
    return {(t[:-1] if t.endswith("s") and len(t) > 3 else t)
            for t in re.findall(r"[a-z]+", s.lower()) if len(t) >= 3 and t not in LSTOP}

def prepare():
    """Fast (<1 s): build chunks so keyword search works while embeddings build."""
    foods, docs = build_documents()
    STATE.update(foods=foods, docs=docs,
                 name_toks=[toks(f["name"] + " " + f["urdu"]) for f in foods],
                 doc_toks=[ltoks(d[0] + " " + d[1]) for d in docs],
                 title_idx={d[0]: i for i, d in enumerate(docs)},
                 progress="keyword mode - embeddings building")
    log.info("Prepared %d chunks (%d foods). Keyword search is available.", len(docs), len(foods))

def init_index():
    try:
        t0 = time.time()
        from fastembed import TextEmbedding
        docs = STATE["docs"]
        STATE["progress"] = "loading embedding model"
        log.info("Loading embedder %s ...", EMBED_MODEL)
        emb = TextEmbedding(model_name=EMBED_MODEL, threads=1)
        log.info("Embedder loaded, embedding %d chunks ...", len(docs))
        texts = [d[1][:1200] for d in docs]
        out, B = [], 16
        for i in range(0, len(texts), B):
            out.extend(list(emb.embed(texts[i:i + B], batch_size=B)))
            STATE["progress"] = f"embedding {min(i + B, len(texts))}/{len(texts)}"
            log.info("Embedded %d/%d", min(i + B, len(texts)), len(texts))
        vecs = np.array(out, dtype="float32")
        faiss.normalize_L2(vecs)
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        STATE.update(index=index, embedder=emb, ready=True, t=time.time() - t0, progress="ready")
        log.info("Index ready: %d vectors, dim %d, %.1fs", index.ntotal, vecs.shape[1], STATE["t"])
    except Exception as e:  # noqa
        STATE["error"] = repr(e)
        STATE["progress"] = "error (keyword mode still works)"
        log.exception("Index build failed")

def wait_ready(timeout=900):
    t0 = time.time()
    while not STATE["ready"] and not STATE["error"] and time.time() - t0 < timeout:
        time.sleep(1)
    return STATE["ready"]


# ---- question routing: send "top / most / lowest ..." questions to the precomputed RANKING chunks ----
NUTRIENT_PATTERNS = {
    "energy": r"calorie|kcal|energy|\bcal\b",
    "protein": r"protein",
    "fat": r"\bfats?\b|lipid",
    "carbs": r"carb|starch",
    "fibre": r"fibre|fiber",
    "calcium": r"calcium|\bca\b",
    "phosphorus": r"phosph",
    "iron": r"\biron\b|\bfe\b|haemoglobin|hemoglobin|anemi|anaemi",
    "zinc": r"\bzinc\b",
    "iodine": r"iodi",
    "thiamin": r"thiamin|\bb1\b",
    "riboflavin": r"riboflavin|\bb2\b",
    "niacin": r"niacin|\bb3\b",
    "vitc": r"vitamin\s*c\b|vit\.?\s*c\b|ascorbic",
    "betacarotene": r"carotene",
    "vita": r"vitamin\s*a\b|vit\.?\s*a\b|retinol",
    "cholesterol": r"cholesterol",
}
HIGH_WORDS = r"top|most|highest|richest|rich|best|high|source|sources|rank|greatest|maximum|max|more|zyada|ziada|zyadah|bohat|boht|which|what foods|list"
LOW_WORDS = r"lowest|least|low|minimum|fewest|less|poor|kam|without"
CATEGORY_PATTERNS = {
    "Cereal and Cereal Products": r"cereal|grain|wheat|rice|bread|roti|flour",
    "Legumes": r"legume|pulse|daal|dal\b|lentil|bean|chickpea|channa",
    "Vegetables": r"vegetable|sabzi|sabzi",
    "Roots and Tubers": r"\broots?\b|tuber",
    "Spices and Condiments": r"spice|condiment|masala",
    "Fruits": r"\bfruits?\b",
    "Nuts and Dry Fruits": r"\bnuts?\b|dry fruit|dried fruit|seeds?\b",
    "Dairy Products": r"dairy|milk",
    "Meat and Meat Products": r"\bmeat|gosht|ghost",
    "Fish": r"\bfish|seafood|muchli",
    "Eggs": r"\beggs?\b",
    "Fats and Oils": r"\boils?\b|ghee|butter|\bfats and oils",
    "Sugars, Sweets and Beverages": r"sugar|sweet|beverage|drink|tea|coffee",
}

def route_ranking(q):
    """Return doc indices of RANKING chunks that match the nutrient / category / direction in the question."""
    ql = q.lower()
    if re.search(r"\brda\b|requirement|allowance|pregnan|lactat|recommended|how much .* (need|require)|per day|daily", ql):
        return []          # requirement questions are answered from the RDA tables, not food rankings
    keys = [k for k, pat in NUTRIENT_PATTERNS.items() if re.search(pat, ql)]
    if not keys:
        return []
    low_m = re.search(r"\b(" + LOW_WORDS + r")\b", ql)
    high_m = re.search(r"\b(" + HIGH_WORDS + r")\b", ql)
    if not (low_m or high_m):
        return []          # plain lookups ("iron in palak?") are handled by name matching / vector search
    strict_high = re.search(r"\b(top|most|highest|richest|rich|best|greatest|maximum|zyada|ziada|zyadah)\b", ql)
    want_low = bool(low_m)
    want_high = bool(strict_high) or not low_m
    cats = [c for c, pat in CATEGORY_PATTERNS.items() if re.search(pat, ql)]
    tix = STATE["title_idx"]
    out = []
    for k in keys[:3]:
        label = LABEL[k][0]
        if want_high and f"RANKING: top foods by {label}" in tix:
            out.append(tix[f"RANKING: top foods by {label}"])
        if want_low and f"RANKING: lowest foods by {label}" in tix:
            out.append(tix[f"RANKING: lowest foods by {label}"])
        for c in cats[:2]:
            t = f"RANKING: {c} by {label}"
            if t in tix:
                out.append(tix[t])
    return out

def retrieve(query, history=None):
    q = query
    if history:  # include previous user turn for short follow-up questions
        prev = [m["content"] for m in history if m.get("role") == "user"]
        if prev and len(query.split()) < 8:
            q = prev[-1] + " " + query
    chosen, seen = [], set()
    # 0) ranking questions ("top 10 for calcium", "lowest fat", ...) go straight to the RANKING chunks
    try:
        for i in route_ranking(q):
            if i not in seen:
                chosen.append(i); seen.add(i)
    except Exception as e:  # noqa
        log.warning("route_ranking failed: %s", e)
    # 1) exact food-name hits (guarantees the right food record is present)
    qt = toks(q)
    if qt:
        scored = [(len(qt & nt), -len(nt), i) for i, nt in enumerate(STATE["name_toks"]) if qt & nt]
        for ov, _, i in sorted(scored, reverse=True)[:5]:
            chosen.append(i); seen.add(i)
    # 2) semantic search (FAISS) when ready, otherwise keyword fallback
    cand = []
    if STATE["ready"]:
        try:
            qv = np.array(list(STATE["embedder"].query_embed([q])), dtype="float32")
            faiss.normalize_L2(qv)
            _, idx = STATE["index"].search(qv, TOP_K)
            cand = [int(i) for i in idx[0] if i >= 0]
        except Exception as e:  # noqa
            log.warning("Vector search failed, using keywords: %s", e)
    if not cand:
        ql = ltoks(q)
        sc = sorted(((len(ql & dt), i) for i, dt in enumerate(STATE["doc_toks"])), reverse=True)
        cand = [i for s, i in sc[:TOP_K] if s > 0]
    for i in cand:
        if i not in seen:
            chosen.append(i); seen.add(i)
    return [STATE["docs"][i] for i in chosen[:MAX_CHUNKS]]

SYSTEM = """You are NutriBot PK, an assistant that answers questions ONLY from the "Food Composition Table for Pakistan (Revised 2001)" using the CONTEXT provided.
Rules:
- Use only facts in CONTEXT. If the answer is not there, say the table does not contain it - do not invent numbers.
- Food values are per 100 g edible portion unless stated. Always state units (kcal, g, mg, mcg, ppm).
- For portion questions compute: value x grams / 100, and show the calculation briefly.
- For "top / most / richest / highest / lowest / least" questions, the RANKING chunks in CONTEXT are precomputed from the whole table. Use them: list the requested number of foods (as many as the chunk contains) with their values and units. Never say the table lacks a ranking when a RANKING chunk is in CONTEXT.
- For comparisons, use the food records; name the foods with their numbers.
- Foods in the table are per 100 g; mention that rankings are per 100 g and that dry/raw items (e.g. spices, seeds) are eaten in small amounts.
- Items marked NOTE contain suspected misprints in the source - mention this when you use those values.
- 'Vit.A R.E' means retinol equivalents (mcg RE); 'Iodine' is in ppm; Beta-carotene in mcg.
- Answer in the user's language (English, Urdu or Roman Urdu), clearly and concisely. Include Urdu names where useful.
- This is general nutrition information from a reference table, not medical advice."""

_client = None
def groq_client():
    global _client
    if _client is None:
        key = os.getenv("GROQ_API_KEY")
        if not key:
            try:  # Google Colab secrets
                from google.colab import userdata
                key = userdata.get("GROQ_API_KEY")
            except Exception:
                key = None
        if not key:
            raise RuntimeError("GROQ_API_KEY is not set.")
        from groq import Groq
        _client = Groq(api_key=key)
    return _client

_models_cache = {"t": 0.0, "ids": []}

def pick_models():
    """Preferred models first, filtered by what your Groq key can actually use right now."""
    env = [m.strip() for m in os.getenv("GROQ_MODEL", "").split(",") if m.strip()]
    wanted = env + [m for m in PREFERRED_MODELS if m not in env]
    if time.time() - _models_cache["t"] > 600:
        try:
            ids = [m.id for m in groq_client().models.list().data]
            _models_cache.update(t=time.time(), ids=ids)
            log.info("Groq models available: %s", ids)
        except Exception as e:  # noqa
            log.warning("Could not list Groq models: %s", e)
            _models_cache["t"] = time.time()
    avail = _models_cache["ids"]
    if not avail:
        return wanted
    ordered = [m for m in wanted if m in avail]
    ordered += [m for m in avail if m not in ordered and not any(s in m.lower() for s in _SKIP)]
    return ordered or wanted

def answer(question, history=None):
    """Returns (answer_text, [source titles])."""
    question = (question or "").strip()
    if not question:
        return "Please type a question.", []
    if not STATE["docs"]:
        return "Starting up - please retry in a few seconds.", []
    history = [m for m in (history or []) if m.get("role") in ("user", "assistant")][-6:]
    hits = retrieve(question, history)
    context = "\n\n".join(f"[{i+1}] {t}: {x}" for i, (t, x, _) in enumerate(hits))
    msgs = [{"role": "system", "content": SYSTEM + "\n\nCONTEXT:\n" + context}]
    msgs += [{"role": m["role"], "content": str(m["content"])[:1500]} for m in history]
    msgs.append({"role": "user", "content": question})
    last = None
    try:
        models = pick_models()
    except Exception as e:  # noqa  (e.g. missing API key)
        return f"Groq setup error: {e}", []
    for model in models[:4]:
        try:
            kw = dict(model=model, messages=msgs, temperature=0.1, max_completion_tokens=2500)
            if "gpt-oss" in model:                       # reasoning models: keep thinking short
                kw["extra_body"] = {"reasoning_effort": "low"}
            r = groq_client().chat.completions.create(**kw)
            text = (r.choices[0].message.content or "").strip()
            if text:
                return text, [h[0] for h in hits]
            last = "empty response"
        except Exception as e:  # noqa
            last = e
            log.warning("Groq model %s failed: %s", model, e)
    return f"Groq API error: {last}", []

# ----------------------------------------------------------------------------
# WEB APP
# ----------------------------------------------------------------------------
app = Flask(__name__)

PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NutriBot PK</title><style>
:root{--bg:#f6f8f5;--card:#fff;--ink:#1b2a1f;--accent:#1f7a4d;--mute:#6b7a70;--line:#dfe6e0}
@media(prefers-color-scheme:dark){:root{--bg:#111713;--card:#1a221c;--ink:#e6efe8;--accent:#4cc38a;--mute:#93a398;--line:#2b372e}}
*{box-sizing:border-box}body{margin:0;font-family:system-ui,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--ink)}
.wrap{max-width:820px;margin:0 auto;padding:16px;display:flex;flex-direction:column;height:100vh}
h1{font-size:1.2rem;margin:4px 0}small{color:var(--mute)}
#chat{flex:1;overflow:auto;padding:8px 0}
.m{padding:10px 14px;border-radius:12px;margin:8px 0;white-space:pre-wrap;line-height:1.45;max-width:92%}
.u{background:var(--accent);color:#fff;margin-left:auto}.b{background:var(--card);border:1px solid var(--line)}
.src{font-size:.72rem;color:var(--mute);margin-top:6px}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0}.chips button{border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:16px;padding:5px 10px;cursor:pointer;font-size:.8rem}
form{display:flex;gap:8px}input{flex:1;padding:12px;border-radius:10px;border:1px solid var(--line);background:var(--card);color:var(--ink);font-size:1rem}
button.send{padding:0 18px;border:0;border-radius:10px;background:var(--accent);color:#fff;font-size:1rem;cursor:pointer}
</style></head><body><div class="wrap">
<h1>NutriBot PK <small>- Food Composition Table for Pakistan (2001)</small></h1>
<small id="st">Checking knowledge base...</small>
<div class="chips" id="chips"></div><div id="chat"></div>
<form id="f"><input id="q" placeholder="Ask anything, e.g. How much iron is in 150 g of palak?" autocomplete="off"><button class="send">Ask</button></form></div>
<script>
const chat=document.getElementById('chat'),q=document.getElementById('q'),st=document.getElementById('st');let hist=[];
['Which vegetables are richest in vitamin C?','Protein in 100 g of cooked masoor daal?','Compare ghee and butter','Nutrients in haleem','RDA of iron for pregnant women','Top 10 foods for calcium'].forEach(t=>{const b=document.createElement('button');b.textContent=t;b.type='button';b.onclick=()=>{q.value=t;f.requestSubmit()};chips.appendChild(b)});
function add(c,t,s){const d=document.createElement('div');d.className='m '+c;d.textContent=t;if(s&&s.length){const x=document.createElement('div');x.className='src';x.textContent='Sources: '+s.slice(0,6).join(' | ');d.appendChild(x)}chat.appendChild(d);chat.scrollTop=chat.scrollHeight;return d}
async function poll(){try{const r=await (await fetch('/health')).json();st.textContent=r.ready?('Ready - semantic search active, '+r.chunks+' chunks indexed'):(r.error?('Embedding error (keyword search still works): '+r.error):('You can ask now (keyword mode). Status: '+r.progress));if(!r.ready&&!r.error)setTimeout(poll,3000)}catch(e){setTimeout(poll,3000)}}poll();
f.onsubmit=async e=>{e.preventDefault();const t=q.value.trim();if(!t)return;q.value='';add('u',t);const w=add('b','Thinking...');
try{const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:t,history:hist})});const j=await r.json();w.remove();add('b',j.answer,j.sources);hist.push({role:'user',content:t},{role:'assistant',content:j.answer});hist=hist.slice(-8)}catch(err){w.textContent='Network error: '+err}};
</script></body></html>"""

@app.get("/")
def home():
    return Response(PAGE, mimetype="text/html")

@app.get("/health")
def health():
    return jsonify(ready=STATE["ready"], error=STATE["error"], chunks=len(STATE["docs"]),
                   progress=STATE.get("progress", "starting"))

@app.post("/ask")
def ask():
    data = request.get_json(silent=True) or {}
    text, src = answer(data.get("question", ""), data.get("history"))
    return jsonify(answer=text, sources=src)

# Chunks are built instantly (keyword search works at once); embeddings build in the background.
prepare()
threading.Thread(target=init_index, daemon=True).start()

# ----------------------------------------------------------------------------
# Colab / CLI helpers
# ----------------------------------------------------------------------------
def run_colab(port=8000, height=720):
    """In Colab:  import app as rag; rag.run_colab()"""
    threading.Thread(target=lambda: app.run(host="0.0.0.0", port=port, use_reloader=False), daemon=True).start()
    from google.colab import output
    output.serve_kernel_port_as_iframe(port, height=height)

def cli():
    print("Building index (keyword mode works immediately; waiting for semantic search) ...")
    wait_ready()
    print("Ready. Type a question (Ctrl+C to quit).")
    hist = []
    while True:
        try:
            q = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        a, _ = answer(q, hist)
        print("\nBot:", a)
        hist += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]

if __name__ == "__main__":
    if "--cli" in sys.argv:
        cli()
    else:
        app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
