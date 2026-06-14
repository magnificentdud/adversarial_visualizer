# **Adversarial Attack Visualizer**
*A fully vibecoded, research‑grade adversarial ML toolkit with real‑time visualization, epsilon sweeps, and an interactive Streamlit webapp.*

---

## 🚀 Overview  
**Adversarial Attack Visualizer** is a Python-based adversarial ML system supporting **FGSM** and **PGD** attacks on CIFAR‑10.  
It includes:

- Pretrained CNNs (ResNet18, VGG16)  
- Full adversarial attack pipeline  
- Perturbation visualization (heatmaps, magnified noise, comparisons)  
- Epsilon‑sweep experiments with metrics + plots  
- A fully interactive **Streamlit webapp** with theme switching (dark / neon / minimal)  
- Real‑time attack preview via epsilon slider  
- CLI tools, Jupyter notebook, and a complete test suite  
- Six Cursor skills enabling **100% automated development**

This project is intentionally **vibecoded** — aesthetic, clean, expressive — while still being deeply technical and production‑structured.  
It’s built as a **portfolio‑level ML engineering project** to showcase system design, adversarial ML knowledge, visualization, and AI‑assisted development workflows.

---

## 🎯 Why I Built This  
I created this project to demonstrate the exact skills that matter in my ML/AI engineering career:

### **1. Real ML engineering depth**  
A complete adversarial ML system: attacks, pipelines, metrics, visualization, experiments, and UI.

### **2. Ability to ship polished, user‑facing tools**  
The Streamlit webapp turns adversarial ML into an interactive, intuitive experience.

### **3. Ability to design scalable, modular codebases**  
This repo mirrors real internal ML tooling projects used in industry and research labs.

### **4. Ability to leverage AI coding agents (Cursor)**  
The entire project is designed to be **Cursor‑native**, with six custom skills automating the build.

This project is both a **portfolio piece** and a **technical flex** — something that shows I can build end‑to‑end ML systems with intention, clarity, and vibe.

---

## ✨ Features  

### 🔥 Adversarial Attacks  
- FGSM (Fast Gradient Sign Method)  
- PGD (Projected Gradient Descent)  
- Configurable epsilon, steps, norms, targeted/untargeted  

### 🧠 Models  
- ResNet18 (CIFAR‑10)  
- VGG16 (CIFAR‑10)  
- Optional custom checkpoints  

### 🎨 Visualization  
- Clean vs adversarial comparison  
- Perturbation heatmaps  
- Magnified noise maps  
- FGSM vs PGD side‑by‑side  
- Epsilon‑sweep curves  

### 🌐 Streamlit Webapp  
- Live attack preview (epsilon slider)  
- Theme switching (dark / neon / minimal)  
- Real‑time perturbation rendering  
- Comparison mode  
- Lightweight sweep mode  

### 🧪 Experiments  
- Full epsilon sweeps  
- JSON/CSV export  
- Automated plotting  

### 🛠️ CLI Tools  
- `generate_adversarial.py`  
- `run_epsilon_sweep.py`  
- `launch_webapp.py`  

### 🤖 Cursor Skills  
Project skills in `.cursor/skills/`:

- `generate-adversarial` — run attacks via pipeline  
- `implement-attack` — add new attack classes  
- `build-visualizations` — create figures / API payloads  
- `run-experiments` — epsilon sweeps  
- `generate-notebook` — scaffold notebooks  
- `launch-webapp` — build and run Streamlit app  

---

## 🧩 Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python scripts/download_data.py
