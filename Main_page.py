#!/usr/bin/env python
# coding: utf-8

import os
import json
import streamlit as st
import pandas as pd
from datetime import datetime

def read_json(file_path):
    with open(file_path) as file:
        access_data = json.load(file)
    return access_data

st.set_page_config(
    page_title='VectorText.AI',
    page_icon="📖",
    layout="wide",
)

# Apple-style blur effects with image
st.markdown("""
<style>
    .stApp {
        background-image: url('https://png.pngtree.com/thumb_back/fw800/background/20190222/ourmid/pngtree-fashion-atmosphere-technology-creative-ppt-template-background-material-linesbluegridtechnologyppt-backgroundppt-template-image_55417.jpg');
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }
    
    /* Main content area with blur effect */
    .main .block-container {
        background: rgba(255, 255, 255, 0.1) !important;
        backdrop-filter: blur(25px) !important;
        -webkit-backdrop-filter: blur(25px) !important;
        border: 1px solid rgba(255, 255, 255, 0.2) !important;
        border-radius: 24px !important;
        margin: 2rem auto !important;
        padding: 2rem !important;
        max-width: 1200px !important;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.36) !important;
    }
    
    .main-header {
        font-size: 3rem;
        color: #ffffff;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: 800;
        text-shadow: 0 2px 10px rgba(0, 0, 0, 0.3);
        background: linear-gradient(135deg, #ffffff 0%, #e0e0e0 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    .subtitle {
        font-size: 1.2rem;
        color: rgba(255, 255, 255, 0.9);
        text-align: center;
        margin-bottom: 3rem;
        text-shadow: 0 1px 4px rgba(0, 0, 0, 0.2);
        font-weight: 300;
    }
    
    .glass-card {
        background: rgba(255, 255, 255, 0.15) !important;
        backdrop-filter: blur(20px) !important;
        -webkit-backdrop-filter: blur(20px) !important;
        border: 1px solid rgba(255, 255, 255, 0.25) !important;
        padding: 2rem;
        border-radius: 20px;
        margin: 1rem 0;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
        transition: all 0.3s ease;
    }
    
    .glass-card:hover {
        background: rgba(255, 255, 255, 0.2) !important;
        border: 1px solid rgba(255, 255, 255, 0.35) !important;
        transform: translateY(-2px);
        box-shadow: 0 12px 40px 0 rgba(0, 0, 0, 0.3);
    }
    
    .feature-item {
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(15px);
        -webkit-backdrop-filter: blur(15px);
        border: 1px solid rgba(255, 255, 255, 0.15);
        padding: 1.2rem;
        border-radius: 16px;
        margin: 0.8rem 0;
        transition: all 0.3s ease;
        color: white;
        font-weight: 500;
    }
    
    .feature-item:hover {
        background: rgba(255, 255, 255, 0.2);
        border: 1px solid rgba(255, 255, 255, 0.25);
        transform: translateX(8px);
        box-shadow: 0 4px 20px 0 rgba(0, 0, 0, 0.15);
    }
    
    .sidebar .sidebar-content {
        background: rgba(255, 255, 255, 0.1) !important;
        backdrop-filter: blur(25px) !important;
        -webkit-backdrop-filter: blur(25px) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.2) !important;
    }
    
    .stButton button {
        background: rgba(255, 255, 255, 0.15) !important;
        backdrop-filter: blur(20px) !important;
        -webkit-backdrop-filter: blur(20px) !important;
        border: 1px solid rgba(255, 255, 255, 0.25) !important;
        color: white !important;
        border-radius: 12px !important;
        padding: 0.5rem 1.5rem !important;
        font-weight: 500 !important;
        transition: all 0.3s ease !important;
    }
    
    .stButton button:hover {
        background: rgba(255, 255, 255, 0.25) !important;
        border: 1px solid rgba(255, 255, 255, 0.4) !important;
        transform: translateY(-1px);
    }
    
    .metric-card {
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(15px);
        -webkit-backdrop-filter: blur(15px);
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        transition: all 0.3s ease;
        color: white;
    }
    
    .metric-card:hover {
        background: rgba(255, 255, 255, 0.15);
        border: 1px solid rgba(255, 255, 255, 0.3);
        transform: translateY(-3px);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0.5rem 0;
        color: white;
        text-shadow: 0 2px 8px rgba(0, 0, 0, 0.3);
    }
    
    .metric-label {
        font-size: 0.9rem;
        opacity: 0.8;
        color: rgba(255, 255, 255, 0.9);
    }
    
    .footer-glass {
        background: rgba(255, 255, 255, 0.1) !important;
        backdrop-filter: blur(20px) !important;
        -webkit-backdrop-filter: blur(20px) !important;
        border: 1px solid rgba(255, 255, 255, 0.2) !important;
        border-radius: 16px;
        padding: 1.5rem;
        margin-top: 2rem;
        color: white;
    }
    
    .footer-glass a {
        color: #e0e0ff !important;
        text-decoration: none;
        transition: color 0.3s ease;
    }
    
    .footer-glass a:hover {
        color: #ffffff !important;
        text-decoration: underline;
    }
    
    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(255, 255, 255, 0.1);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: rgba(255, 255, 255, 0.3);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: rgba(255, 255, 255, 0.5);
    }
    
    /* Text styling */
    h1, h2, h3, h4, h5, h6 {
        color: white !important;
        text-shadow: 0 2px 4px rgba(0, 0, 0, 0.2);
    }
    
    p, li, div {
        color: rgba(255, 255, 255, 0.9) !important;
    }
    
    /* Sidebar navigation items */
    .sidebar-nav-item {
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(15px);
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 12px;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0;
        color: white;
        cursor: pointer;
        transition: all 0.3s ease;
    }
    
    .sidebar-nav-item:hover {
        background: rgba(255, 255, 255, 0.2);
        border: 1px solid rgba(255, 255, 255, 0.25);
        transform: translateX(5px);
    }
    
    /* Remove default Streamlit styling */
    .st-emotion-cache-1jicfl2 {
        padding: 0 !important;
    }
</style>
""", unsafe_allow_html=True)

# Header with glass styling
st.markdown('<h1 class="main-header">🤖 VectorText.AI</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Advanced Document Intelligence & Question Generation Platform</p>', unsafe_allow_html=True)

# Sidebar with navigation
with st.sidebar:
    st.markdown("""
    <div style="background: rgba(255,255,255,0.1); backdrop-filter: blur(20px); border-radius: 16px; padding: 1.5rem; border: 1px solid rgba(255,255,255,0.2); margin-bottom: 2rem;">
        <h3 style="color: white; margin-bottom: 1rem; text-align: center;">🎯 Navigation</h3>
        <div class="sidebar-nav-item">🏠 Dashboard</div>
        <div class="sidebar-nav-item">📄 Document Upload</div>
        <div class="sidebar-nav-item">❓ Question Generation</div>
        <div class="sidebar-nav-item">🔍 RAG Pipeline</div>
        <div class="sidebar-nav-item">📊 Analytics</div>
        <div class="sidebar-nav-item">⚙️ Settings</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.success('✨ Select a module to begin')
    
    # User info in sidebar
    st.markdown("""
    <div style="background: rgba(255,255,255,0.1); backdrop-filter: blur(20px); border-radius: 16px; padding: 1.5rem; border: 1px solid rgba(255,255,255,0.2); margin-top: 2rem;">
        <h4 style="color: white; margin-bottom: 0.5rem;">👤 User Info</h4>
        <p style="color: rgba(255,255,255,0.9); margin: 0.5rem 0;">Logged in as: <strong>Demo User</strong></p>
        <p style="color: rgba(255,255,255,0.7); font-size: 0.9rem; margin: 0;">Last login: """ + datetime.now().strftime('%Y-%m-%d %H:%M') + """</p>
    </div>
    """, unsafe_allow_html=True)

# Main content with glass cards
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<h2 style="color: white; margin-bottom: 1.5rem;">✨ Core Features</h2>', unsafe_allow_html=True)
    st.markdown("""
    <div class="feature-item">
    📚 Document Processing
    <p style="color: rgba(255,255,255,0.8); margin: 0.5rem 0 0 0; font-size: 0.9rem;">Upload and process various document formats (PDF, DOCX, TXT)</p>
    </div>
    <div class="feature-item">
    ❓ Intelligent Question Generation
    <p style="color: rgba(255,255,255,0.8); margin: 0.5rem 0 0 0; font-size: 0.9rem;">Automatically generate relevant questions from documents</p>
    </div>
    <div class="feature-item">
    🔍 Retrieval-Augmented Generation
    <p style="color: rgba(255,255,255,0.8); margin: 0.5rem 0 0 0; font-size: 0.9rem;">Advanced Q&A with context retrieval using vector embeddings</p>
    </div>
    <div class="feature-item">
    📊 Analytics & Insights
    <p style="color: rgba(255,255,255,0.8); margin: 0.5rem 0 0 0; font-size: 0.9rem;">Gain insights from documents with visual analytics</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<h2 style="color: white; margin-bottom: 1.5rem;">♾️ How It Works</h2>', unsafe_allow_html=True)
    st.markdown("""
    <div style="color: white; line-height: 2.5;">
    <div style="display: flex; align-items: center; margin: 1rem 0;">
        <span style="background: rgba(255,255,255,0.2); padding: 0.5rem 0.8rem; border-radius: 8px; margin-right: 1rem; font-weight: bold;">1</span>
        <div>
            <strong>Upload Documents</strong>
            <p style="margin: 0.3rem 0 0 0; color: rgba(255,255,255,0.8); font-size: 0.9rem;">Go to Document Upload and upload your files</p>
        </div>
    </div>
    <div style="display: flex; align-items: center; margin: 1rem 0;">
        <span style="background: rgba(255,255,255,0.2); padding: 0.5rem 0.8rem; border-radius: 8px; margin-right: 1rem; font-weight: bold;">2</span>
        <div>
            <strong>Generate Questions</strong>
            <p style="margin: 0.3rem 0 0 0; color: rgba(255,255,255,0.8); font-size: 0.9rem;">Navigate to Question Generation and configure parameters</p>
        </div>
    </div>
    <div style="display: flex; align-items: center; margin: 1rem 0;">
        <span style="background: rgba(255,255,255,0.2); padding: 0.5rem 0.8rem; border-radius: 8px; margin-right: 1rem; font-weight: bold;">3</span>
        <div>
            <strong>Ask & Get Answers</strong>
            <p style="margin: 0.3rem 0 0 0; color: rgba(255,255,255,0.8); font-size: 0.9rem;">Use RAG Pipeline to ask questions and receive accurate answers</p>
        </div>
    </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Quick action buttons
    st.markdown("""
    <div style="margin-top: 2rem;">
        <h4 style="color: white; margin-bottom: 1rem;">⚡ Quick Actions</h4>
    </div>
    """, unsafe_allow_html=True)
    
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button('📤 Upload Documents', use_container_width=True):
            st.info("Upload feature coming soon!")
    with col_btn2:
        if st.button('❓ Generate Questions', use_container_width=True):
            st.info("Select Question Generation to begin!")
    
    st.markdown('</div>', unsafe_allow_html=True)

st.divider()

# Platform Statistics
st.markdown('<div class="glass-card">', unsafe_allow_html=True)
st.markdown('<h2 style="color: white; text-align: center; margin-bottom: 2rem;">📈 Platform Overview</h2>', unsafe_allow_html=True)

col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)

with col_stat1:
    st.markdown("""
    <div class="metric-card">
        <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">📄</div>
        <div class="metric-value">1,254</div>
        <div class="metric-label">Documents Processed</div>
    </div>
    """, unsafe_allow_html=True)

with col_stat2:
    st.markdown("""
    <div class="metric-card">
        <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">❓</div>
        <div class="metric-value">8,742</div>
        <div class="metric-label">Questions Generated</div>
    </div>
    """, unsafe_allow_html=True)

with col_stat3:
    st.markdown("""
    <div class="metric-card">
        <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">🎯</div>
        <div class="metric-value">98.2%</div>
        <div class="metric-label">Accuracy Rate</div>
    </div>
    """, unsafe_allow_html=True)

with col_stat4:
    st.markdown("""
    <div class="metric-card">
        <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">⚡</div>
        <div class="metric-value">2.3s</div>
        <div class="metric-label">Avg Response Time</div>
    </div>
    """, unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

# Recent Activity Section
st.markdown('<div class="glass-card">', unsafe_allow_html=True)
st.markdown('<h2 style="color: white; margin-bottom: 1.5rem;">📋 Recent Activity</h2>', unsafe_allow_html=True)

activity_data = pd.DataFrame({
    'Time': ['10:30 AM', '11:15 AM', '1:45 PM', '3:20 PM', '4:50 PM'],
    'Activity': ['Uploaded "Annual_Report_2024.pdf"', 
                 'Generated 15 questions from "Research_Paper.docx"',
                 'Processed batch of 8 documents',
                 'User query: "What are the key findings?"',
                 'System maintenance completed'],
    'Status': ['✅ Completed', '✅ Completed', '🔄 Processing', '✅ Completed', '✅ Completed']
})

st.table(activity_data.style.set_properties(**{
    'background-color': 'rgba(255,255,255,0.1)',
    'color': 'white',
    'border': '1px solid rgba(255,255,255,0.2)'
}))
st.markdown('</div>', unsafe_allow_html=True)

# Initialize app configuration
APP_CONFIG = read_json(file_path='config.json')
IMGS_PATH = APP_CONFIG['imgs_path']
DB_PATH = f'{IMGS_PATH}/db'

for path in [IMGS_PATH, DB_PATH]:
    if not os.path.exists(path):
        os.makedirs(path)

# Footer with glass effect
st.markdown("""
<div class="footer-glass">
    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
        <div>
            <h4 style="color: white; margin-bottom: 1rem;">🔗 Connect With Us</h4>
            <ul style="list-style: none; padding: 0; margin: 0;">
                <li style="margin: 0.5rem 0;">📚 <a href="https://github.com/DanayaDiarra" target="_blank">Github Repository</a></li>
                <li style="margin: 0.5rem 0;">📱 <a href="https://t.me/MarkusD01" target="_blank">Telegram </a></li>
                <li style="margin: 0.5rem 0;">📧 <a href="mailto:support@vectortext.ai">support@vectortext.ai</a></li>
            </ul>
        </div>
        <div style="text-align: right;">
            <p style="margin: 0; opacity: 0.8;">Powered by LangChain & YandexGPT</p>
            <p style="margin: 0; opacity: 0.6; font-size: 0.9rem;">© 2024 VectorText.AI | Version 1.0.0</p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)