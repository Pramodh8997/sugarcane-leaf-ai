
from pathlib import Path
import ast
import shutil

PROJECT = Path(__file__).resolve().parent.parent
APP = PROJECT / "app" / "streamlit_app.py"
BACKUP = PROJECT / "app" / "streamlit_app_navigation_backup.py"

if not APP.exists():
    raise FileNotFoundError(f"Application not found: {APP}")

source = APP.read_text(encoding="utf-8")
lines = source.splitlines(keepends=True)

# Check that the original application is still present
if "tab_diagnose, tab_rag, tab_docs = st.tabs([" not in source:
    raise RuntimeError(
        "Original tabs were not found. No application changes made."
    )

# Find exact section headings
headings = [
    ("st.header(\"💧 Sugarcane Irrigation Advisor\")",
     "💧 Irrigation Advisor"),

    ("st.header(\"🌱 Sugarcane Fertilizer Advisor\")",
     "🌱 Fertilizer Advisor"),

    ("st.header(\"🐛 Sugarcane Pest-Management Advisor\")",
     "🐛 Pest Management Advisor"),

    ("st.header(\"🧠 RL-Based Irrigation Simulation\")",
     "🧠 RL-Based Irrigation Simulation"),

    ("st.header(\"📊 Model Evaluation Charts\")",
     "📊 Model Evaluation")
]

def locate(keyword):
    for index, line in enumerate(lines):
        if keyword in line:
            return index
    raise RuntimeError(f"Could not find section: {keyword}")

# Locate each section and its preceding divider
section_starts = []

for heading, page in headings:
    header_index = locate(heading)

    divider_index = header_index - 1

    while divider_index >= 0 and not lines[divider_index].strip():
        divider_index -= 1

    if divider_index < 0 or "st.divider()" not in lines[divider_index]:
        raise RuntimeError(
            f"Could not find divider before {page}. No changes made."
        )

    section_starts.append((divider_index, page))

# Create a backup before editing
if not BACKUP.exists():
    shutil.copy2(APP, BACKUP)

# Wrap the five existing sections in independent navigation conditions.
# Work from bottom to top so line positions remain stable.
section_starts.sort(reverse=True)

for position, page in section_starts:
    later_positions = [
        start for start, _ in section_starts if start > position
    ]

    end = min(later_positions) if later_positions else len(lines)

    lines[position] = f'if selected_page == "{page}":\n'

    for index in range(position + 1, end):
        if lines[index].strip():
            lines[index] = "    " + lines[index]
        else:
            lines[index] = "\n"

# Replace the original three tabs with navigation conditions
tab_replacements = {
    "with tab_diagnose:":
        'if selected_page == "🍃 Leaf Diagnosis & Explainable AI":\n',

    "with tab_rag:":
        'if selected_page == "📚 Sugarcane Agricultural Knowledge Base (RAG)":\n',

    "with tab_docs:":
        'if selected_page == "📖 System Documentation":\n'
}

for index, line in enumerate(lines):
    stripped = line.strip()

    if stripped in tab_replacements:
        indent = line[:len(line) - len(line.lstrip())]
        lines[index] = indent + tab_replacements[stripped]

# Remove the old st.tabs declaration
tab_start = locate("tab_diagnose, tab_rag, tab_docs = st.tabs([")

tab_end = None

for index in range(tab_start, len(lines)):
    if lines[index].strip() == "])":
        tab_end = index
        break

if tab_end is None:
    raise RuntimeError("Could not find the end of the old tabs declaration.")

del lines[tab_start:tab_end + 1]

# Add navigation inside the existing sidebar
main_panel = None

for index, line in enumerate(lines):
    if "# ----------------- MAIN PANEL -----------------" in line:
        main_panel = index
        break

if main_panel is None:
    raise RuntimeError("Main panel marker not found.")

navigation = [
    '    st.markdown("---")\n',
    '    st.markdown("#### 🧭 Navigation")\n',
    '    selected_page = st.radio(\n',
    '        "Select Section",\n',
    '        [\n',
    '            "🍃 Leaf Diagnosis & Explainable AI",\n',
    '            "💧 Irrigation Advisor",\n',
    '            "🌱 Fertilizer Advisor",\n',
    '            "🐛 Pest Management Advisor",\n',
    '            "📚 Sugarcane Agricultural Knowledge Base (RAG)",\n',
    '            "🧠 RL-Based Irrigation Simulation",\n',
    '            "📊 Model Evaluation",\n',
    '            "📖 System Documentation"\n',
    '        ],\n',
    '        key="main_navigation"\n',
    '    )\n',
    '\n'
]

lines[main_panel:main_panel] = navigation

# Validate the entire application before saving
updated_source = "".join(lines)

try:
    ast.parse(updated_source)
except SyntaxError as error:
    print("Syntax validation failed:", error)
    print("Original application was not overwritten.")
    raise

# Save only after successful validation
APP.write_text(updated_source, encoding="utf-8")

print("\nNavigation updated successfully!")
print("Application:", APP)
print("Backup:", BACKUP)
print("\nEight navigation sections are configured.")
