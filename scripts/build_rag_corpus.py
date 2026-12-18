"""
Sugarcane Agricultural Knowledge Base Builder
Compiles authoritative TNAU disease monographs and Kaggle agricultural Q&A
into structured JSON documents for vector database indexing.
"""

import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "rag_corpus"

CORPUS_DATA = [
    {
        "id": "tnau_red_rot_01",
        "disease": "Red Rot",
        "scientific_name": "Colletotrichum falcatum Went",
        "category": "Fungal Pathology",
        "title": "TNAU: Sugarcane Red Rot Symptoms and Field Identification",
        "content": (
            "Red Rot is known as the 'Cancer of Sugarcane'. The first visual symptom appears on the 3rd or 4th leaf "
            "from the top. The leaf loses its normal green lustre and starts withering from tip to base along leaf margins. "
            "On the leaf blade and midrib, dark red lesions develop with characteristic white spots or transverse bands "
            "running across the lesion. When the stalk is split longitudinally, the internal pith exhibits blood-red "
            "discoloration interspersed with diagnostic white transverse patches and alcoholic sour odor due to fermentation."
        ),
        "symptoms": [
            "Withering of upper leaf whorl from margin inwards",
            "Red lesions on midrib with diagnostic white centers/bands",
            "Internal stalk reddening with alternating white patches",
            "Sour alcoholic fermentation odor in split canes"
        ],
        "management": {
            "cultural": "Use certified disease-free setts from approved nurseries. Practice crop rotation with paddy or green manure crops for 2-3 years. Deep ploughing and roguing of infected clumps.",
            "chemical": "Treat setts with Carbendazim 0.1% (1g per litre of water) for 15 minutes before planting or dip in Thiophanate methyl (1g/L).",
            "biological": "Soil application of Trichoderma viride or Trichoderma harzianum at 2.5 kg/ha mixed with 250 kg FYM or press mud at the time of planting.",
            "resistant_varieties": "Cultivate resistant varieties recommended by TNAU/SBI: Co 86032, Co 0212, Co 06022, Co 09004. Avoid highly susceptible cultivars like CoC 671 and Co 6304 in endemic areas."
        },
        "source": "TNAU Agritech Portal (Crop Protection - Sugarcane Diseases)",
        "source_url": "https://www.agritech.tnau.ac.in/crop_protection/sugarcane_diseases/sugarcane_d1.html"
    },
    {
        "id": "tnau_rust_01",
        "disease": "Rust",
        "scientific_name": "Puccinia melanocephala (Common Rust) & Puccinia kuehnii (Orange Rust)",
        "category": "Fungal Pathology",
        "title": "TNAU: Sugarcane Rust Biology, Symptoms and Chemical Control",
        "content": (
            "Sugarcane Rust caused by Puccinia melanocephala manifests initially as minute, elongated chlorotic or "
            "yellowish flecks on both surfaces of young leaves, especially near the leaf tip and margins. The flecks enlarge, "
            "turn brown to reddish-brown, and rupture the epidermal layer to produce powdery uredinial pustules. "
            "Severe infection causes premature leaf desiccation, giving the entire crop a burnt or scorched appearance. "
            "Cool, humid weather (15°C - 25°C) and heavy dew foster rapid spore germination and secondary spread."
        ),
        "symptoms": [
            "Small yellowish elongated flecks on both leaf surfaces",
            "Brownish-orange raised pustules bursting with powdery spores",
            "Necrotic leaf tips leading to premature foliage scorching",
            "Reduced photosynthesis and diminished cane diameter"
        ],
        "management": {
            "cultural": "Avoid excessive nitrogen application which promotes succulent vulnerable foliage. Maintain proper field drainage and plant at wider row spacing for airflow.",
            "chemical": "Foliar spray of Mancozeb 75% WP @ 2.0 g/litre (1 kg/acre) or Copper oxychloride @ 2.5 g/litre upon first appearance of pustules. Repeat at 15-day intervals if cool humid weather persists. In severe cases, spray Propiconazole 25% EC @ 1.0 ml/litre.",
            "biological": "Foliar application of Pseudomonas fluorescens (Pf1) @ 2.5 kg/ha or Bacillus subtilis.",
            "resistant_varieties": "Co 86032, Co 94008, Co 2001-13. Discard susceptible varieties in high-altitude or sub-humid river valleys."
        },
        "source": "TNAU Agritech Portal - Sugarcane Rust Management",
        "source_url": "https://www.agritech.tnau.ac.in/crop_protection/sugarcane_diseases/sugarcane_d3.html"
    },
    {
        "id": "tnau_mosaic_01",
        "disease": "Mosaic",
        "scientific_name": "Sugarcane Mosaic Virus (SCMV) / Sorghum Mosaic Virus (SrMV)",
        "category": "Viral Pathology",
        "title": "TNAU: Sugarcane Mosaic Virus Symptoms, Vector Transmission and Roguing",
        "content": (
            "Sugarcane Mosaic is a potyvirus characterized by contrasting pattern of dark green islands on a paler green "
            "or yellowish background across the leaf blade. Symptoms are most conspicuous on young rapidly growing leaves. "
            "In severe strains, continuous pale chlorotic streaks run parallel to the midrib, occasionally accompanied by "
            "leaf sheath necrosis and stunted stalk internodes. The virus is non-persistently transmitted by aphid vectors "
            "notably Rhopalosiphum maidis and Melanaphis sacchari, as well as mechanical cutting knives during harvest."
        ),
        "symptoms": [
            "Mottled pattern of dark green patches on pale chlorotic background",
            "Elongated chlorotic stripes parallel to leaf midrib",
            "Severe stunting in susceptible varieties under early infection",
            "Shortened internodes and thin cane girth"
        ],
        "management": {
            "cultural": "Plant disease-free setts derived from meristem tissue culture. Systematic roguing and destruction of infected clumps in the first 45-60 days after planting. Disinfect harvest knives with 5% Lysol or Trisodium phosphate.",
            "chemical": "No direct viricide. Control aphid vectors by spraying Imidacloprid 17.8% SL @ 0.3 ml/litre or Methyl demeton 25% EC @ 2 ml/litre if vector population exceeds threshold.",
            "biological": "Conserve coccinellid predators and chrysoperla predators that feed on sugarcane aphids.",
            "resistant_varieties": "Grow tolerant varieties like Co 86032 and Co 0218. Avoid Co 740 in aphid-prone tracts."
        },
        "source": "TNAU Agritech Portal - Sugarcane Mosaic Management",
        "source_url": "https://www.agritech.tnau.ac.in/crop_protection/sugarcane_diseases/sugarcane_d4.html"
    },
    {
        "id": "tnau_yellow_leaf_01",
        "disease": "Yellow Leaf Disease",
        "scientific_name": "Sugarcane Yellow Leaf Virus (SCYLV) & Phytoplasma",
        "category": "Viral / Phytoplasma Pathology",
        "title": "TNAU: Yellow Leaf Disease (YLD) Midrib Discoloration and Control",
        "content": (
            "Yellow Leaf Disease is one of the most widespread viral problems in modern sugarcane production. "
            "The hallmark symptom is intense yellowing of the central leaf midrib on the lower surface of the 3rd to 5th "
            "leaves from the spindle top. The yellow coloration gradually spreads into the laminar tissue. In late stages, "
            "reddish discoloration or necrosis occurs on the midrib and leaf lamina from apex downwards. "
            "Cane stalks become hard, brittle, with severe reduction in juice yield and sucrose recovery by 20% to 40%."
        ),
        "symptoms": [
            "Intense yellowing along lower surface of midrib on 3rd-5th leaves",
            "Lateral spread of chlorosis across leaf blade",
            "Terminal necrosis of upper whorls in ratoon crops",
            "Stunting, shortened internodes, and loss of cane weight"
        ],
        "management": {
            "cultural": "Use certified tissue culture seedlings (micropropagation) indexed virus-free. Hot water treatment of seed setts at 52°C for 30 minutes suppresses phytoplasma components.",
            "chemical": "Manage vector aphid Melanaphis sacchari with Imidacloprid 17.8% SL @ 0.4 ml/L or Thiamethoxam 25% WG @ 0.3 g/L.",
            "biological": "Apply bio-fertilizers (Azospirillum, Phosphobacteria) and foliar seaweed extract to enhance systemic vigor.",
            "resistant_varieties": "Co 0212, Co 09004, Co 86032 (moderately tolerant under balanced nutrition)."
        },
        "source": "TNAU Agritech Portal - Sugarcane Yellow Leaf Disease",
        "source_url": "https://www.agritech.tnau.ac.in/crop_protection/sugarcane_diseases/sugarcane_d4.html"
    },
    {
        "id": "tnau_bacterial_blight_01",
        "disease": "Bacterial Blight",
        "scientific_name": "Acidovorax avenae subsp. avenae / Xanthomonas albilineans",
        "category": "Bacterial Pathology",
        "title": "TNAU: Sugarcane Bacterial Stripe / Blight & Leaf Scald",
        "content": (
            "Bacterial leaf blight and red stripe in sugarcane cause narrow, well-defined water-soaked stripes running "
            "parallel to the leaf veins. As the disease advances, stripes turn dark reddish-brown to maroon. "
            "Under high relative humidity and warm temperatures, bacterial ooze droplets form on the lower leaf surface. "
            "Infected stalks may suffer top rot when bacteria invade the vascular growing spindle, emitting a foul decaying odor. "
            "The disease spreads rapidly via rain splashes, wind-blown droplets, and overhead sprinkler irrigation."
        ),
        "symptoms": [
            "Water-soaked uniform pencil-thin stripes parallel to leaf veins",
            "Color transition from watery yellow to dark reddish-maroon",
            "Bacterial exudate droplets visible on leaf abaxial surface in humid mornings",
            "Heart rot / top rot in terminal growing point"
        ],
        "management": {
            "cultural": "Avoid overhead sprinkler irrigation in fields with history of bacterial blight. Rogue out and bury diseased stools immediately. Sterilize harvesting implements with 10% sodium hypochlorite.",
            "chemical": "Foliar spray with Copper Hydroxide (2.0 g/L) or Copper Oxychloride 50% WP (2.5 g/L) combined with Streptocycline (0.1 g/L) or Agrimycin at initial disease onset.",
            "biological": "Seed treatment and foliar application of Pseudomonas fluorescens @ 2.5 kg/ha.",
            "resistant_varieties": "Select locally adapted resistant clones with sturdy erect foliage that sheds moisture quickly."
        },
        "source": "TNAU Agritech Portal - Sugarcane Bacterial Diseases",
        "source_url": "https://www.agritech.tnau.ac.in/crop_protection/sugarcane_diseases/sugarcane_d2.html"
    },
    {
        "id": "tnau_healthy_foliage_01",
        "disease": "Healthy",
        "scientific_name": "Saccharum officinarum L. (Healthy Foliage)",
        "category": "Agronomic Baseline",
        "title": "TNAU: Sugarcane Healthy Foliage Architecture and Canopy Health",
        "content": (
            "Healthy sugarcane leaves feature uniform, vibrant dark green laminar tissue without chlorotic banding, "
            "necrotic lesions, pustules, or vascular discoloration. The central midrib is structurally robust, "
            "pearly white or light green with no red streaking or white transverse spots. "
            "Canopy maintenance requires balanced NPK nutrition (275:65:115 kg NPK/ha in tropical soils), adequate soil moisture, "
            "and prophylactic bio-fungicide seed treatment."
        ),
        "symptoms": [
            "Uniform vibrant green leaf blade without spots",
            "Firm, uninterrupted midrib without discoloration",
            "Absence of powdery pustules, mottling, or wilt",
            "Optimal leaf area index (LAI 4.5 - 6.0) during grand growth stage"
        ],
        "management": {
            "cultural": "Maintain trash mulching at 5 t/ha to conserve soil moisture. Soil test-based fertilizer application with micronutrient supplementation (Zinc sulphate @ 37.5 kg/ha, Ferrous sulphate @ 100 kg/ha).",
            "chemical": "None required. Prophylactic neem seed kernel extract (NSKE 5%) spray during peak vector season.",
            "biological": "Soil application of Azophos bio-inoculant @ 10 kg/ha to maintain root health.",
            "resistant_varieties": "Promote high-sugar commercial cultivars: Co 86032, Co 0212, Co 99004, CoC 24."
        },
        "source": "TNAU Agritech Portal - Crop Production Principles",
        "source_url": "https://www.agritech.tnau.ac.in/agriculture/agri_crop_sugar_sugarcane.html"
    },
    {
        "id": "kaggle_qa_01",
        "disease": "Red Rot",
        "scientific_name": "Colletotrichum falcatum",
        "category": "Field Farmer Q&A",
        "title": "Kaggle Agri Q&A: Identifying Red Rot vs Drought Stress in Sugarcane",
        "content": (
            "Q: My sugarcane crop leaves are turning yellow and drying from top leaves down. How do I distinguish between Red Rot and drought stress? "
            "A: In drought stress, all outer leaves dry uniformly and regain turgidity after irrigation. In Red Rot, drying begins specifically on the 3rd/4th leaf with midrib reddening and diagnostic white patches. Split open the cane stalk: if you observe alternating red and white transverse bands with an acidic fermented smell, it is definitely Red Rot. Do not flood irrigation into neighboring plots as the fungus spreads via irrigation water."
        ),
        "symptoms": ["Top leaf desiccation", "White patches within red midrib lesions", "Sour odor"],
        "management": {
            "cultural": "Stop running runoff irrigation water from affected fields into healthy plots.",
            "chemical": "Drench root zone of surrounding plants with Carbendazim 50% WP @ 2g/L.",
            "biological": "Enrich root zone with Trichoderma viride.",
            "resistant_varieties": "Replant with Co 86032 in next season."
        },
        "source": "Kaggle Agricultural Pest & Disease Q&A Dataset (Sugarcane Subset)",
        "source_url": "https://www.kaggle.com/competitions/the-uncharted-data-challenge"
    },
    {
        "id": "kaggle_qa_02",
        "disease": "Rust",
        "scientific_name": "Puccinia melanocephala",
        "category": "Field Farmer Q&A",
        "title": "Kaggle Agri Q&A: Controlling Severe Rust Outbreak After Monsoon Rains",
        "content": (
            "Q: Sugarcane leaves look orange-brown and covered with rust powder after the monsoon. What is the emergency spray protocol? "
            "A: You have common sugarcane rust triggered by persistent dew and high humidity. Immediately spray Mancozeb 75% WP @ 2.5 g/L (500-600g per 200L water per acre). Ensure good coverage under the leaf blades where pustules reside. If rust covers more than 30% leaf area, rotate with Propiconazole 25% EC (Tilt) @ 1 ml/L. Stop excessive urea top-dressing as high nitrogen aggravates rust susceptibility."
        ),
        "symptoms": ["Orange powdery spores on finger touch", "Leaf scorching"],
        "management": {
            "cultural": "Reduce nitrogen top-dressing; apply extra potassium (MOP) to toughen epidermal walls.",
            "chemical": "Spray Mancozeb @ 2.5 g/L or Propiconazole @ 1 ml/L.",
            "biological": "Spray Pseudomonas fluorescens @ 5 g/L.",
            "resistant_varieties": "Co 86032 is resilient."
        },
        "source": "Kaggle Agricultural Pest & Disease Q&A Dataset (Sugarcane Subset)",
        "source_url": "https://www.kaggle.com/competitions/the-uncharted-data-challenge"
    },
    {
        "id": "kaggle_qa_03",
        "disease": "Yellow Leaf Disease",
        "scientific_name": "SCYLV",
        "category": "Field Farmer Q&A",
        "title": "Kaggle Agri Q&A: Can Ratoon Crop Be Kept If Plant Crop Had Yellow Leaf Disease?",
        "content": (
            "Q: My plant crop sugarcane showed yellowing of midribs and stunted stalks. Can I keep the ratoon crop or should I plough out? "
            "A: Yellow Leaf Disease (SCYLV) severely intensifies in ratoon crops. Yield reductions reach 40-50% in ratoon compared to 15-20% in plant crops. If more than 20% of clumps display yellow midrib symptoms, do NOT ratoon. Plough out, burn stubble, and rotate with sunnhemp or rice. Replant with certified virus-tested tissue-culture seed cane."
        ),
        "symptoms": ["Ratoon stunting", "Intense midrib yellowing"],
        "management": {
            "cultural": "Plough out infected ratoon; crop rotation.",
            "chemical": "Imidacloprid vector management.",
            "biological": "Soil solarization and green manuring.",
            "resistant_varieties": "Co 0212, Co 09004."
        },
        "source": "Kaggle Agricultural Pest & Disease Q&A Dataset (Sugarcane Subset)",
        "source_url": "https://www.kaggle.com/competitions/the-uncharted-data-challenge"
    },
    {
        "id": "kaggle_qa_04",
        "disease": "Mosaic",
        "scientific_name": "SCMV",
        "category": "Field Farmer Q&A",
        "title": "Kaggle Agri Q&A: Aphid Vector Management to Prevent Mosaic Spread",
        "content": (
            "Q: How do aphids transmit mosaic in sugarcane and how quickly should we spray? "
            "A: Aphids (Melanaphis sacchari, Rhopalosiphum maidis) transmit Sugarcane Mosaic Virus in a non-persistent stylet-borne manner within seconds of exploratory probing. Chemical insecticides only help if applied preventively or when colonies begin forming in leaf whorls. Spray Imidacloprid 17.8% SL @ 3 ml per 10 L water or Thiamethoxam 25% WG @ 5 g per 15 L knapsack sprayer. Simultaneously rogue infected mosaic clumps immediately."
        ),
        "symptoms": ["Mottled light/dark green patches", "Aphid colonies inside leaf sheath"],
        "management": {
            "cultural": "Rogue mosaic plants in early stages; destroy adjacent grassy weeds hosting aphids.",
            "chemical": "Imidacloprid 17.8% SL @ 0.3 ml/L or Thiamethoxam @ 0.3 g/L.",
            "biological": "Encourage ladybird beetles and hoverflies.",
            "resistant_varieties": "Co 86032."
        },
        "source": "Kaggle Agricultural Pest & Disease Q&A Dataset (Sugarcane Subset)",
        "source_url": "https://www.kaggle.com/competitions/the-uncharted-data-challenge"
    }
]

def build_corpus():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_file = DATA_DIR / "sugarcane_knowledge.json"
    
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(CORPUS_DATA, f, indent=2, ensure_ascii=False)
        
    print(f"Successfully compiled {len(CORPUS_DATA)} sugarcane agronomic documents into: {output_file}")
    return output_file

if __name__ == "__main__":
    build_corpus()
