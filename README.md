# 🔐 CipherAI — Data Encryption Studio

A Streamlit-based web application for text and file encryption/decryption with ML-powered security analysis.

---

## 📁 Project Structure

```
cipherai/
├── app.py            # Main Streamlit application
├── requirements.txt  # Python dependencies
└── README.md         # This file
```

---

## ⚙️ Installation & Setup

### 1. Clone / Download the project
Place `app.py` and `requirements.txt` in a folder, e.g. `cipherai/`.

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

---

## 🚀 Features

### 🔒 Encrypt / Decrypt Tab
- Enter any plain text and a secret key
- Choose from 4 encryption methods:
  - **Caesar Cipher** — letter-shift substitution (adjustable shift 1–25)
  - **XOR** — key-based byte XOR with Base64 output
  - **Base64** — Base64 encoding with optional key prefix
  - **Vigenère Cipher** — polyalphabetic keyword cipher
- One-click encrypt / decrypt
- Copy-ready ciphertext output

### 🤖 ML Security Analysis
- **Random Forest Classifier** trained on 360 synthetic samples
- 14 extracted features: length, entropy, char ratios, key strength, method type, etc.
- Three-class prediction: **Weak / Medium / Strong**
- Probability bars for each class
- Actionable security recommendations

### 🔑 Password Checker Tab
- Real-time password strength score (0–100)
- Visual strength bar with grade label
- 6-point feature breakdown checklist
- Improvement suggestions

### 📁 File Encryption Tab
- Upload `.txt` files
- Encrypt or decrypt the entire file
- Download the result as a new `.txt` file
- ML security verdict on the file encryption config

---

## 🛠 Technologies Used

| Component        | Technology                     |
|-----------------|-------------------------------|
| Web Framework   | Streamlit 1.35                |
| ML Model        | scikit-learn RandomForest     |
| Numerical ops   | NumPy, Pandas                 |
| Encryption      | Pure Python (no external lib) |
| Styling         | Custom CSS (dark theme)       |

---

## 📚 Encryption Algorithms

| Method          | Key Used | Strength | Notes                              |
|----------------|----------|----------|------------------------------------|
| Caesar Cipher  | Shift #  | Low      | Classic, easily brute-forced       |
| XOR            | String   | Medium   | Key-dependent, fast                |
| Base64         | String   | Low-Med  | Encoding, not true encryption      |
| Vigenère       | String   | Medium   | Polyalphabetic, stronger than Caesar |

> ⚠️ This project is for **educational purposes only**. For production security, use AES-256 or RSA via `cryptography` library.

---

## 💡 How the ML Model Works

1. **Feature Extraction** — 14 features are computed from plaintext + key + method
2. **Synthetic Training Data** — 360 labeled samples (120 per class) with added noise
3. **StandardScaler** normalizes features before training
4. **RandomForestClassifier** (100 trees) predicts Weak / Medium / Strong
5. **Probability output** gives confidence across all three classes

---

## 🎓 Learning Outcomes

- Understanding of classical encryption algorithms
- Integration of ML classification into a security context
- Building interactive web UIs with Streamlit
- Feature engineering for security metrics
