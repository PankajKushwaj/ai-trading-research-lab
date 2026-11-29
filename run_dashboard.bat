@echo off
cd /d "E:\trade back"
"E:\trade back\.venv\Scripts\python.exe" -m streamlit run "app.py" --browser.gatherUsageStats false
