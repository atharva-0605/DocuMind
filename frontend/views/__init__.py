"""View module registry for DocuMind Streamlit pages."""

from frontend.views.agent import render_agent_view
from frontend.views.analysis import render_analysis_view
from frontend.views.auth import render_auth_view
from frontend.views.chatbot import render_chatbot_view
from frontend.views.classification import render_classification_view
from frontend.views.dashboard import render_dashboard_view
from frontend.views.library import render_library_view
from frontend.views.privacy import render_privacy_view
from frontend.views.settings import render_settings_view

__all__ = [
    "render_agent_view",
    "render_analysis_view",
    "render_auth_view",
    "render_chatbot_view",
    "render_classification_view",
    "render_dashboard_view",
    "render_library_view",
    "render_privacy_view",
    "render_settings_view",
]
