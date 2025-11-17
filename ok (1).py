import pandas as pd
import textwrap
import re
import nltk
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from datetime import datetime
import importlib.util

from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.patches import FancyBboxPatch

try:
    import medication 
    DISEASE_GUIDANCE = medication.DISEASE_GUIDANCE
    print("✅ Successfully loaded guidance data from medication.py")
except ImportError:
    print("❌ Error: Could not find 'medication.py'. Using a placeholder.")
    DISEASE_GUIDANCE = {}
except AttributeError:
    print("❌ Error: Found 'medication.py' but could not find the 'DISEASE_GUIDANCE' dictionary inside it.")
    DISEASE_GUIDANCE = {}

DISEASE_DATA_PATHS = {
    "Acidity": "acidity_expanded.csv",
    "High Blood Pressure": "HighBp_expanded.csv",
    "Cancer": "Cancer_expanded.csv",
    "Chickenpox": "Chickenpox_expanded.csv",
    "Common Cold": "cold_expanded.csv",
    "Conjunctivitis": "conjuctivitis_expanded.csv",
    "COVID-19": "covid19_expanded.csv",
    "Cramp": "cramp_expanded.csv",
    "Depression": "depression_expanded.csv",
    "Low Blood Pressure": "lowbp_expanded.csv",
    "Diabetes": "diabetes_expanded.csv",
    "Diarrhea": "diarrhea_expanded.csv",
    "Fever": "fever_expanded.csv",
    "Malaria": "malaria_expanded.csv",
    "Migraine": "migraine_expanded.csv",
    "Obesity": "obesity_expanded.csv",
    "Stomach Flu": "stomach flu_expanded.csv",
    "Stroke": "stroke_expanded.csv",
    "Influenza": "influenza_expanded.csv",
    "Typhoid": "typhoid_expanded.csv",
    "Dengue": "dengue_expanded.csv",
    "Heart attack": "heart_attack.csv",
    "Pneumonia": "pneumonia.csv"
}

GUIDANCE_FILE_PATH = "medication.py"
LOGO_FILE_PATH = "logo.png"
REPORT_LOGO_PATH = "C:/Users/Rudra Roy/OneDrive/Desktop/Rudra/PYTHON SWASTH/logo.png"
def download_nltk_data():
    """Checks for and downloads required NLTK data packs."""
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        print("Downloading NLTK 'punkt' tokenizer...")
        nltk.download('punkt')
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        print("Downloading NLTK 'stopwords'...")
        nltk.download('stopwords')

def cs(text):
    """Cleans, tokenizes, removes stopwords, and stems text."""
    text = re.sub(r'[_\-]', ' ', text.lower())
    text = re.sub(r'[^\w\s]', '', text)
    if not text:
        return ""
    tokens = word_tokenize(text, preserve_line=True)
    stop_words = set(stopwords.words('english'))
    stemmer = PorterStemmer()
    return ' '.join([stemmer.stem(w) for w in tokens if w not in stop_words])

def build_mappings(disease_paths):
    variant_to_canonical = {}  
    canonical_to_disease = {}  
    for disease, path in disease_paths.items():
        try:
            data = pd.read_csv(path, header=None)  
        except Exception as e:
            print(f"⚠ Warning: Could not load {disease} file at '{path}'. Check file presence: {e}")
            continue
        for row in data[0]:  
            items = []
            for item in str(row).split(','):
                cleaned_item = item.strip()  
                if cleaned_item:
                    items.append(cs(cleaned_item))  
            if not items:
                continue
            canonical = items[0]
            for variant in items:
                variant_to_canonical[variant] = canonical
            if canonical not in canonical_to_disease:
                canonical_to_disease[canonical] = set()  
            canonical_to_disease[canonical].add(disease)
    return variant_to_canonical, canonical_to_disease

def score_diseases(canonicals, canonical_to_disease):
    """Scores diseases based on a list of canonical symptoms."""
    scores = {}
    for c in canonicals:
        if c in canonical_to_disease:
            for d in canonical_to_disease[c]:
                scores[d] = scores.get(d, 0) + 1
    return scores

REPORT_LOGO_PATH = "logo.png"

def add_wrapped_text(ax, x, y, text, fontsize=8, wrap_width=40,
                     weight='normal', is_list_item=False):
    lines = textwrap.wrap(text, width=wrap_width)
    line_height = 0.032 * (8 / fontsize)
    for i, line in enumerate(lines):
        prefix = "• " if is_list_item and i == 0 else ("  " if is_list_item else "")
        ax.text(x + (0.015 if is_list_item else 0.0),
                y - i * line_height,
                prefix + line,
                fontsize=fontsize, ha='left', va='top',
                weight=weight, color='black',
                transform=ax.transAxes)
    return y - len(lines) * line_height


def show_diagnostic_report(user_name, age, location,
                           top_diseases, disease_scores,
                           guidance_dict, language="english"):
    fig = plt.figure(figsize=(12, 16))
    fig.patch.set_facecolor('#f9f9f9')

    HEADER_HEIGHT = 1.2
    CONTENT_HEIGHT = 4.5
    TOTAL_HEIGHT = HEADER_HEIGHT + CONTENT_HEIGHT
    HEADER_HEIGHT_RATIO = HEADER_HEIGHT / TOTAL_HEIGHT
    header_y_bottom = 1.0 - HEADER_HEIGHT_RATIO

    gs_main = GridSpec(2, 1, height_ratios=[HEADER_HEIGHT, CONTENT_HEIGHT], hspace=0.0)
    
    fig.add_artist(Rectangle((0, header_y_bottom), 1.0, HEADER_HEIGHT_RATIO,
                              facecolor='darkorange', alpha=0.95,
                              zorder=0, transform=fig.transFigure))
    dpi = fig.get_dpi()
    fig_w_px = fig.get_size_inches()[0] * dpi
    fig_h_px = fig.get_size_inches()[1] * dpi
    logo_w_frac = 300 / fig_w_px
    logo_h_frac = 300 / fig_h_px
    x0_logo = 0.0
    y0_logo = 1.0 - logo_h_frac 
    ax_logo = fig.add_axes([x0_logo, y0_logo, logo_w_frac, logo_h_frac], zorder=31)
    ax_logo.set_axis_off()
    try:
        img = mpimg.imread(REPORT_LOGO_PATH)
        ax_logo.imshow(img, aspect='equal', interpolation='antialiased')
        ax_logo.set_xlim(0, img.shape[1])
        ax_logo.set_ylim(img.shape[0], 0)
        ax_logo.margins(0.05, 0.1)
    except Exception:
        ax_logo.add_patch(Rectangle((0, 0), 1, 1, transform=ax_logo.transAxes,
                                    facecolor='#333333', edgecolor='none'))

    ax_header = fig.add_axes([0.0, header_y_bottom, 1.0, HEADER_HEIGHT_RATIO], zorder=30)
    ax_header.set_axis_off()

    ax_header.text(0.5, 0.70, "DIAGNOSTIC REPORT",
                    fontsize=22, ha='center', va='center',
                    weight='bold', color='white',
                    transform=ax_header.transAxes)

    gen_time = datetime.now().strftime('%d %B %Y, %I:%M %p')
    user_details_text = (f"Patient: {user_name}  •  Age: {age}  •  "
                         f"Location: {location}  •  Generated: {gen_time}")
    ax_header.text(0.5, 0.40, user_details_text,
                    fontsize=10, ha='center', va='center',
                    color='white', weight='semibold',
                    transform=ax_header.transAxes)

    ax_header.text(0.5, 0.08, "CARE GUIDANCE & RECOMMENDATIONS",
                    fontsize=12, ha='center', va='center',
                    weight='bold', color='white',
                    transform=ax_header.transAxes)

    gs_content_sub = gs_main[1].subgridspec(1, 3, wspace=0.15, width_ratios=[2, 2, 1])

    ax_left = fig.add_subplot(gs_content_sub[0])
    ax_right = fig.add_subplot(gs_content_sub[1])
    ax_conf = fig.add_subplot(gs_content_sub[2]) 
    
    ax_left.set_axis_off()
    ax_right.set_axis_off()

    try:
        wm_img = mpimg.imread(REPORT_LOGO_PATH)
        wm_oi = OffsetImage(wm_img, zoom=1.8, alpha=0.10)  
        wm_oi.set_alpha(0.02)
        content_y_center = header_y_bottom / 2
        
        wm_ab = AnnotationBbox(
            wm_oi, (0.5, content_y_center), 
            xycoords='figure fraction', frameon=False,
            box_alignment=(0.5, 0.5), zorder=-5
        )
        fig.add_artist(wm_ab)        
        
    except Exception:
        pass 
    y_pos_left = 0.98
    y_pos_right = 0.98
    wrap_width = 38

    for i, disease in enumerate(top_diseases):
        ax = ax_left if i % 2 == 0 else ax_right
        y_pos = y_pos_left if i % 2 == 0 else y_pos_right

        if disease in guidance_dict and guidance_dict[disease]:
            y_pos = add_wrapped_text(ax, 0.00, y_pos, f"{disease.upper()}",
                                     fontsize=11, wrap_width=wrap_width, weight='bold')
            y_pos -= 0.01
            title_p = "• Prevention:" if language == "english" else "• रोकथाम:"
            y_pos = add_wrapped_text(ax, 0.00, y_pos, title_p,
                                     fontsize=9, wrap_width=wrap_width - 2, weight='bold')
            for item in guidance_dict[disease].get("Prevention", []):
                y_pos = add_wrapped_text(ax, 0.02, y_pos, item,
                                         fontsize=8, wrap_width=wrap_width - 6, is_list_item=True)
            y_pos -= 0.005
            title_t = "• Treatment:" if language == "english" else "• उपचार:"
            y_pos = add_wrapped_text(ax, 0.00, y_pos, title_t,
                                     fontsize=9, wrap_width=wrap_width - 2, weight='bold')
            for item in guidance_dict[disease].get("Treatment", []):
                y_pos = add_wrapped_text(ax, 0.02, y_pos, item,
                                         fontsize=8, wrap_width=wrap_width - 6, is_list_item=True)
            y_pos -= 0.005
            title_m = "• Medications:" if language == "english" else "• दवाइयाँ:"
            meds = guidance_dict[disease].get("Medications", [])
            if meds:
                y_pos = add_wrapped_text(ax, 0.00, y_pos, title_m,
                                         fontsize=9, wrap_width=wrap_width - 2, weight='bold')
                for item in meds:
                    y_pos = add_wrapped_text(ax, 0.02, y_pos, item,
                                             fontsize=8, wrap_width=wrap_width - 6, is_list_item=True)
            y_pos -= 0.02
        else:
            y_pos = add_wrapped_text(ax, 0.00, y_pos,
                                     f"{disease.upper()}: No guidance available", fontsize=9)
            y_pos -= 0.02

        if i % 2 == 0:
            y_pos_left = y_pos
        else:
            y_pos_right = y_pos

    ax_conf.set_title("Prediction Confidence (%)", fontsize=10)
    total = sum(disease_scores.values()) or 1
    sorted_scores = sorted(disease_scores.items(), key=lambda x: x[1], reverse=True)
    labels = [d for d, _ in sorted_scores]
    percentages = [(s / total) * 100 for _, s in sorted_scores]
    top_disease = sorted_scores[0][0] if sorted_scores else None

    cmap = plt.get_cmap('Pastel1')
    colors = [cmap(i / max(1, len(labels))) for i in range(len(labels))]

    if percentages:
        bars = ax_conf.barh(labels[::-1], percentages[::-1], color=colors[:len(labels)][::-1])
    else:
        bars = []

    ax_conf.set_xlim(0, 100)
    ax_conf.set_xlabel("Confidence %", fontsize=8)
    ax_conf.tick_params(axis='y', left=False)

    for bar, label in zip(bars, labels[::-1]):
        width = bar.get_width()
        ax_conf.text(width + 2, bar.get_y() + bar.get_height() / 2,
                     f"{width:.1f}%", va='center', fontsize=7)
        if label == top_disease:
            bar.set_color('red')

    plt.setp(ax_conf.get_yticklabels(), fontsize=8)
    ax_conf.tick_params(axis='x', labelsize=7)
    ax_conf.margins(y=0.1)
    for label in ax_conf.get_yticklabels():
        if label.get_text() == top_disease:
            label.set_color('red')
            label.set_weight('bold')

    plt.subplots_adjust(top=0.985, bottom=0.055, left=0.00, right=0.95, hspace=0.02)
    disclaimer_text = ("* These are purely predictions and the bot is not responsible for any further actions. "
                       "It is highly advisable to consult a professional.")
    gen_time = datetime.now().strftime('%d %B %Y, %I:%M %p')
    copyright_text = (f"© Swasth Bot. All rights reserved 26th October 2026. "
                      f"Report generated: {gen_time}.")
    fig.text(0.5, 0.035, disclaimer_text,
             ha='center', va='center', fontsize=7, color='black', style='italic')
    fig.text(0.5, 0.015, copyright_text,
             ha='center', va='center', fontsize=6, color='black')
    plt.show()
    
def main(): 
    download_nltk_data()
    print("Loading symptom data...")
    variant_to_canonical, canonical_to_disease = build_mappings(DISEASE_DATA_PATHS)
    if not variant_to_canonical:
        print("❌ Critical Error: No symptom data was loaded. Exiting.")
        return
    print("Loading care guidance...")
    try:
        img = mpimg.imread(LOGO_FILE_PATH) 
        plt.imshow(img)
        plt.axis('off')
        plt.title("Swasth Healthbot", fontsize=16)
        plt.show(block=False) 
        plt.pause(3) 
        plt.close()
    except Exception as e:
        print(f"⚠️ Warning: Could not display logo splash screen. Check '{LOGO_FILE_PATH}' file: {e}")

    print("\nHello, Welcome to Swasth, a healthbot for better disease diagnosis")
    user_name = input("Enter your name: ")
    age = input("Enter your age: ")
    location = input("Enter your location: ")
    entered_symptoms_raw = []
    canonical_symptoms = []

    print("\nPlease enter your 3 main symptoms.")
    while len(entered_symptoms_raw) < 3:
        raw_symptom = input(f"Enter Symptom {len(entered_symptoms_raw) + 1}: ")
            
        clean_symptom = cs(raw_symptom)   
        if clean_symptom and clean_symptom in variant_to_canonical:
            canonical = variant_to_canonical[clean_symptom]
            if canonical not in canonical_symptoms:
                entered_symptoms_raw.append(raw_symptom)
                canonical_symptoms.append(canonical)
                diseases = ', '.join(canonical_to_disease.get(canonical, {"Unknown"}))
                print(f"✅ Found: {canonical} (Related to: {diseases})")
            else:
                print("⚠️ You've already entered a symptom for this. Please try a different one.")
        else:
            print("❌ Symptom not recognized. Please try rephrasing (e.g., 'head pain' instead of 'my head hurts').")

    disease_scores = score_diseases(canonical_symptoms, canonical_to_disease)

    while True:
        ranked = sorted(disease_scores.items(), key=lambda x: x[1], reverse=True)
        top_candidates = [d for d, _ in ranked][:4]
        
        print(f"\nCurrently top candidates: {', '.join(top_candidates)}")

        if any(score >= 5 for score in disease_scores.values()):
            print("\nHigh confidence reached based on your symptoms.")
            break
        
        choice = input("Would you like to add more symptoms for a refined diagnosis? (yes/no): ").strip().lower()
        if choice not in ("yes", "y"):
            break 
        raw_symptom = input(f"Enter Symptom {len(canonical_symptoms) + 1}: ")
        clean_symptom = cs(raw_symptom)

        if clean_symptom and clean_symptom in variant_to_canonical:
            canonical = variant_to_canonical[clean_symptom]
            if canonical not in canonical_symptoms:
                canonical_symptoms.append(canonical)
                diseases = ', '.join(canonical_to_disease.get(canonical, {"Unknown"}))
                print(f"✅ Found: {canonical} (Related to: {diseases})")
            else:
                print("⚠️ Already covered. Try a different symptom.")
        else:
            print("❌ Symptom not recognized. Try rephrasing.")
        disease_scores = score_diseases(canonical_symptoms, canonical_to_disease)
    if not disease_scores:
        print("\nSorry, I couldn't make a diagnosis based on your symptoms.")
        print("Please consult a medical professional.")
        return

    ranked_scores = sorted(disease_scores.items(), key=lambda x: x[1], reverse=True)
    top_diseases = [d for d, _ in ranked_scores][:4]

    print("\n--- Diagnosis Complete ---")
    print(f"Based on your symptoms, the top prediction(s) are: {', '.join(top_diseases)}")
    print("Generating your full diagnostic report...")    
    
    show_diagnostic_report(
        user_name,
        age,
        location,
        top_diseases,
        disease_scores,
        DISEASE_GUIDANCE
    )
    print("\n🙏 Thank you for using Swasth.")
    print("Disclaimer: This is not a substitute for professional medical advice. Always consult a licensed healthcare professional for medical issues.")
    print("Wishing you a speedy and healthy recovery. Take care!")

if __name__ == "__main__":
    main()
