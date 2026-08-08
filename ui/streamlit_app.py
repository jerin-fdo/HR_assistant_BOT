"""
Streamlit entry point — multi-page HR Assistant app.
Run with: streamlit run ui/streamlit_app.py
"""
import sys
from pathlib import Path

# ensure project root is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st

chat_page = st.Page("app_pages/chat.py", title="HR Chat", icon=":material/chat:")
eval_page = st.Page("app_pages/evaluate.py", title="Evaluate", icon=":material/science:")
analytics_page = st.Page("app_pages/analytics.py", title="Analytics", icon=":material/bar_chart:")

pg = st.navigation([chat_page, eval_page, analytics_page])
st.set_page_config(
    page_title="HR Policy Assistant",
    page_icon=":material/policy:",
    layout="wide",
)
pg.run()
