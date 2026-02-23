# NGO Volunteer Recommendation System

This small, beginner-friendly Python project suggests an NGO category based on a volunteer's skill.

Project files
- `main.py` — CLI entrypoint (trains the model, prompts user for skill)
- `model.py` — trains a scikit-learn pipeline and makes predictions
- `dataset.csv` — small labeled examples mapping skills → NGO labels
- `requirements.txt` — Python dependencies
- `README.md` — this file

Folder structure

```
NGO_Volunteer_Recommendation_System/
├─ main.py
├─ model.py
├─ dataset.csv
├─ requirements.txt
└─ README.md
```

Quick start

1. (Optional) Create and activate a virtual environment.

Windows (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the program:
```bash
python main.py
```

4. Type a skill (examples: "teaching", "cooking", "first aid", "web development", "cleaning") and press Enter. Type `quit` to exit.

Notes
- The included dataset is intentionally small so you can read and extend it. Add rows to `dataset.csv` to improve predictions.
- The model uses a `TfidfVectorizer` + `LogisticRegression` pipeline from scikit-learn.

If you'd like, I can also:
- save the trained model to disk for faster startup
- add more example rows to the dataset
- add simple unit tests
