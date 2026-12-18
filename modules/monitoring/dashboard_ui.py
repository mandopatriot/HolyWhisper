"""
Dashboard UI Components
"""

import html
import os

from modules.core import source_offer
from modules.monitoring import template_loader


def get_dashboard_html():
    """Returns the rendered HTML for the monitoring dashboard."""
    base_dir = os.path.dirname(__file__)

    combined_js = template_loader.load_javascript_bundle(base_dir, "dashboard_js_files.txt")

    page, css = template_loader.load_page_html_and_css(base_dir, "dashboard.html", "dashboard.css")
    page = page.replace("{{SOURCE_LINK}}", html.escape(source_offer.SOURCE_LINK, quote=True))
    return page.replace("/* {{DASHBOARD_CSS}} */", css).replace("// {{DASHBOARD_JS}}", combined_js)
