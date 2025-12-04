🧠 AI Sentiment Tracker-
A Modern NLP-Based Sentiment & Emotion Analysis Dashboard (Glassmorphic UI)

📌 Overview
The AI Sentiment Tracker is a powerful NLP-based application designed to analyze text sentiment and emotions using state-of-the-art transformer models.
It features a glassmorphic dashboard UI, hybrid inference (local + HuggingFace API), real-time graphs, login/registration, history tracking, and PDF/CSV export.
This project is ideal for:
NLP research
Customer feedback monitoring
Social media sentiment analysis
Behavioral analytics
Student projects / mini projects / academic work

🚀 Features
🔍 Sentiment & Emotion Detection
POSITIVE / NEGATIVE / NEUTRAL classification
Emotion mapping (joy, anger, fear, sadness)
Supports:
Local Transformers
Hugging Face Inference API
Heuristic fallback
🖥️ Glassmorphic UI
Modern blur-glass effect
TrackMySubs-style dashboard layout
Responsive and visually appealing

👨‍💻 User Account System
Login & registration
Secure password hashing (PBKDF2-HMAC-SHA256)
SQLite database
Admin panel for user management

📊 Dashboard Analytics
Sentiment distribution charts
Confidence-over-time graph
KPIs: positive, negative, neutral count
Plotly interactive charts

🧾 Data Export
PDF report generation (FPDF)
CSV export
Downloadable logs

💾 Storage
SQLite DB
CSV backup
Data clearing option

🧩 Tech Stack
Component	Technology
Frontend	Streamlit
Backend	Python
NLP Models	Transformers, Hugging Face
Database	SQLite + CSV
Visualization	Plotly, Matplotlib
UI	Custom CSS (Glassmorphic)
Export	FPDF / CSV

📂 Project Structure
AI-Sentiment-Tracker/
│
├── app.py
├── requirements.txt
├── data/
│   ├── sentiment_log.csv
│   └── users_and_data.db
├── README.md
└── assets/ (optional)

⚙️ Installation
🔧 1. Clone the Repository
git clone https://github.com/your-username/AI-Sentiment-Tracker.git
cd AI-Sentiment-Tracker

📦 2. Install Dependencies
pip install -r requirements.txt

🗝️ 3.Set HuggingFace API Token
Add token to environment:
set HF_API_TOKEN=your_token_here
or enter it in the sidebar.

▶️ Running the Application
streamlit run app.py
Open the browser at:
👉 http://localhost:8501

🔐 User Roles
👤 Regular User
Analyze text
View dashboard
Access history

🛡️ Admin
Manage users
Promote/demote accounts
Delete users
Clear entire sentiment logs

📊 Example Output
Sentiment: POSITIVE
Score: 0.98
Emotion: joy
Dashboard showing charts and sentiment trends

🛠️ Troubleshooting
❗ HF API Error 404/410

→ Use router endpoint automatically
→ Ensure model name is correct
→ Re-enter token in sidebar

❗ Plotly Not Installed
→ Disable Plotly or install:
pip install plotly

❗ "data folder missing"
→ Create manually:
mkdir data

🧩 Future Enhancements
Multi-language sentiment analysis
Audio → sentiment
Chat log sentiment heatmaps
Cloud database integration
Real-time API endpoints
