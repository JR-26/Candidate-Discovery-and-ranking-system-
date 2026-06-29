#!/usr/bin/env python3
"""Local hosted dashboard for the offline candidate discoverer & ranker."""

from __future__ import annotations

import html
import json
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable


PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Redrob Intelligence Candidate Discovery & Ranking Hub</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg-primary: #0b0f19;
      --bg-secondary: #151c2c;
      --bg-tertiary: #1f2a40;
      --text-primary: #f8fafc;
      --text-secondary: #94a3b8;
      --text-muted: #64748b;
      --border-color: #2e3d56;
      
      --brand: #4f46e5;
      --brand-gradient: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%);
      --accent: #06b6d4;
      
      --semantic-color: #06b6d4;
      --features-color: #10b981;
      --behavioral-color: #f59e0b;
      --rules-color: #ec4899;
      
      --card-shadow: 0 4px 20px -2px rgba(0, 0, 0, 0.5);
      --transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
    }
    
    [data-theme="light"] {
      --bg-primary: #f8fafc;
      --bg-secondary: #ffffff;
      --bg-tertiary: #f1f5f9;
      --text-primary: #0f172a;
      --text-secondary: #475569;
      --text-muted: #94a3b8;
      --border-color: #e2e8f0;
      --card-shadow: 0 4px 20px -2px rgba(15, 23, 42, 0.08);
    }

    * { box-sizing: border-box; outline: none; }
    body {
      margin: 0;
      font-family: 'Plus Jakarta Sans', sans-serif;
      color: var(--text-primary);
      background-color: var(--bg-primary);
      transition: background-color 0.3s ease, color 0.3s ease;
    }
    
    /* Header */
    header {
      background-color: var(--bg-secondary);
      border-bottom: 1px solid var(--border-color);
      padding: 16px 32px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      position: sticky;
      top: 0;
      z-index: 100;
      backdrop-filter: blur(12px);
      box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.1);
    }
    .header-logo {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .logo-badge {
      background: var(--brand-gradient);
      width: 40px;
      height: 40px;
      border-radius: 10px;
      display: flex;
      align-items: center;
      justify-content: center;
      font-weight: 800;
      font-size: 20px;
      color: #fff;
      font-family: 'Outfit', sans-serif;
      box-shadow: 0 4px 12px rgba(79, 70, 229, 0.3);
    }
    h1 {
      margin: 0;
      font-size: 20px;
      font-weight: 700;
      letter-spacing: -0.02em;
      font-family: 'Outfit', sans-serif;
    }
    .subtitle {
      font-size: 12px;
      color: var(--text-secondary);
      margin-top: 2px;
    }

    .header-actions {
      display: flex;
      align-items: center;
      gap: 16px;
    }

    /* General layout */
    main {
      max-width: 1440px;
      margin: 0 auto;
      padding: 32px;
      display: grid;
      grid-template-columns: 1fr;
      gap: 28px;
    }

    /* Stats Grid */
    .stats-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 20px;
    }
    .stat-card {
      background-color: var(--bg-secondary);
      border: 1px solid var(--border-color);
      border-radius: 14px;
      padding: 20px;
      display: flex;
      flex-direction: column;
      box-shadow: var(--card-shadow);
      transition: var(--transition);
    }
    .stat-card:hover {
      transform: translateY(-2px);
      border-color: var(--brand);
    }
    .stat-label {
      font-size: 12px;
      color: var(--text-secondary);
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }
    .stat-val {
      font-size: 28px;
      font-weight: 700;
      font-family: 'Outfit', sans-serif;
      margin-top: 10px;
      color: var(--text-primary);
    }
    .stat-desc {
      font-size: 11px;
      color: var(--text-muted);
      margin-top: 6px;
    }

    /* Controls Panel */
    .controls-panel {
      background-color: var(--bg-secondary);
      border: 1px solid var(--border-color);
      border-radius: 16px;
      padding: 24px;
      box-shadow: var(--card-shadow);
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 20px;
    }
    .control-group {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .control-label {
      font-size: 13px;
      font-weight: 600;
      color: var(--text-secondary);
    }
    input[type="number"], input[type="text"], select {
      height: 42px;
      background-color: var(--bg-primary);
      border: 1px solid var(--border-color);
      border-radius: 8px;
      color: var(--text-primary);
      padding: 0 16px;
      font-family: inherit;
      font-size: 14px;
      transition: var(--transition);
    }
    input[type="number"]:focus, input[type="text"]:focus, select:focus {
      border-color: var(--brand);
      box-shadow: 0 0 0 2px rgba(79, 70, 229, 0.15);
    }

    button {
      height: 42px;
      background: var(--brand-gradient);
      color: #fff;
      border: none;
      border-radius: 8px;
      padding: 0 20px;
      font-family: inherit;
      font-size: 14px;
      font-weight: 650;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 8px;
      box-shadow: 0 4px 12px rgba(79, 70, 229, 0.2);
      transition: var(--transition);
    }
    button:hover:not(:disabled) {
      transform: translateY(-1px);
      box-shadow: 0 6px 16px rgba(79, 70, 229, 0.35);
    }
    button:disabled {
      opacity: 0.6;
      cursor: wait;
    }
    button.secondary {
      background: var(--bg-tertiary);
      color: var(--text-primary);
      border: 1px solid var(--border-color);
      box-shadow: none;
    }
    button.secondary:hover:not(:disabled) {
      background-color: var(--border-color);
      box-shadow: none;
    }

    /* Main Grid Split */
    .dashboard-layout {
      display: grid;
      grid-template-columns: 2fr 1fr;
      gap: 28px;
      align-items: start;
    }
    @media (max-width: 1024px) {
      .dashboard-layout {
        grid-template-columns: 1fr;
      }
    }

    /* Log Panel */
    .panel {
      background-color: var(--bg-secondary);
      border: 1px solid var(--border-color);
      border-radius: 16px;
      overflow: hidden;
      box-shadow: var(--card-shadow);
    }
    .panel-head {
      padding: 18px 24px;
      border-bottom: 1px solid var(--border-color);
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .panel-title {
      font-size: 15px;
      font-weight: 700;
      font-family: 'Outfit', sans-serif;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }
    .status-indicator {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 13px;
      font-weight: 600;
    }
    .status-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background-color: var(--text-muted);
    }
    .status-dot.active {
      background-color: var(--features-color);
      box-shadow: 0 0 8px var(--features-color);
      animation: pulse 1.5s infinite;
    }
    @keyframes pulse {
      0% { opacity: 0.4; }
      50% { opacity: 1; }
      100% { opacity: 0.4; }
    }

    .log-pre {
      margin: 0;
      padding: 20px;
      height: 240px;
      overflow-y: auto;
      background-color: #05070c;
      color: #38bdf8;
      font-family: 'Courier New', Courier, monospace;
      font-size: 12px;
      line-height: 1.6;
    }

    /* Candidate Table styling */
    .table-container {
      overflow-x: auto;
    }
    table {
      width: 100%;
      border-collapse: collapse;
    }
    th {
      background-color: var(--bg-secondary);
      padding: 16px 20px;
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--text-secondary);
      border-bottom: 2px solid var(--border-color);
      text-align: left;
    }
    td {
      padding: 16px 20px;
      border-bottom: 1px solid var(--border-color);
      font-size: 14px;
      vertical-align: middle;
      transition: var(--transition);
    }
    tr.candidate-row {
      cursor: pointer;
    }
    tr.candidate-row:hover td {
      background-color: var(--bg-tertiary);
    }
    tr.candidate-row.selected td {
      background-color: rgba(79, 70, 229, 0.1);
      border-bottom-color: var(--brand);
    }

    .rank-cell {
      font-weight: 800;
      color: var(--text-secondary);
      font-size: 15px;
    }
    .candidate-info {
      display: flex;
      flex-direction: column;
      gap: 3px;
    }
    .candidate-name {
      font-weight: 700;
      color: var(--text-primary);
    }
    .candidate-meta {
      font-size: 12px;
      color: var(--text-secondary);
    }

    .score-badge {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      background: rgba(16, 185, 129, 0.1);
      color: var(--features-color);
      border: 1px solid rgba(16, 185, 129, 0.2);
      border-radius: 30px;
      padding: 4px 10px;
      font-variant-numeric: tabular-nums;
      font-weight: 700;
      font-size: 13px;
    }
    .score-badge.high {
      background: rgba(16, 185, 129, 0.15);
    }

    /* Inspector Panel */
    .inspector-panel {
      padding: 24px;
      display: flex;
      flex-direction: column;
      gap: 22px;
    }
    .inspector-placeholder {
      padding: 60px 20px;
      text-align: center;
      color: var(--text-muted);
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 12px;
    }
    .inspector-placeholder svg {
      width: 48px;
      height: 48px;
      stroke: var(--text-muted);
    }

    .inspector-head {
      display: flex;
      flex-direction: column;
      gap: 6px;
      border-bottom: 1px solid var(--border-color);
      padding-bottom: 18px;
    }
    .inspector-id {
      font-size: 13px;
      font-weight: 600;
      color: var(--brand);
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }
    .inspector-title {
      font-size: 20px;
      font-weight: 750;
      font-family: 'Outfit', sans-serif;
      margin: 0;
    }
    .inspector-company {
      font-size: 14px;
      color: var(--text-secondary);
    }

    /* Score Breakdown Charts */
    .score-chart-group {
      display: flex;
      flex-direction: column;
      gap: 14px;
      background-color: var(--bg-tertiary);
      border-radius: 12px;
      padding: 16px;
      border: 1px solid var(--border-color);
    }
    .chart-row {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .chart-labels {
      display: flex;
      justify-content: space-between;
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    .label-sem { color: var(--semantic-color); }
    .label-feat { color: var(--features-color); }
    .label-beh { color: var(--behavioral-color); }
    .label-rules { color: var(--rules-color); }
    
    .chart-bar-bg {
      height: 8px;
      background-color: var(--bg-primary);
      border-radius: 4px;
      overflow: hidden;
      position: relative;
    }
    .chart-bar-fill {
      height: 100%;
      border-radius: 4px;
      width: 0%;
      transition: width 0.6s cubic-bezier(0.1, 0.8, 0.25, 1);
    }
    .fill-sem { background: var(--semantic-color); }
    .fill-feat { background: var(--features-color); }
    .fill-beh { background: var(--behavioral-color); }
    .fill-rules { background: var(--rules-color); }

    /* Strengths and concerns list */
    .badge-section-title {
      font-size: 12px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-secondary);
      margin-bottom: 10px;
    }
    .badge-list {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 16px;
    }
    .badge {
      font-size: 12px;
      padding: 6px 12px;
      border-radius: 8px;
      font-weight: 550;
      border: 1px solid transparent;
    }
    .badge.strength {
      background-color: rgba(16, 185, 129, 0.1);
      color: #34d399;
      border-color: rgba(16, 185, 129, 0.2);
    }
    .badge.concern {
      background-color: rgba(239, 68, 68, 0.1);
      color: #f87171;
      border-color: rgba(239, 68, 68, 0.2);
    }
    .badge.skill {
      background-color: var(--bg-tertiary);
      color: var(--text-primary);
      border-color: var(--border-color);
    }

    .reasoning-box {
      font-size: 13px;
      line-height: 1.6;
      color: var(--text-secondary);
      background-color: var(--bg-tertiary);
      padding: 16px;
      border-radius: 12px;
      border: 1px solid var(--border-color);
      font-style: italic;
    }

    /* Dark/Light mode toggle switch */
    .theme-toggle {
      background: none;
      border: none;
      box-shadow: none;
      color: var(--text-secondary);
      cursor: pointer;
      width: 40px;
      height: 40px;
      border-radius: 50%;
      display: flex;
      align-items: center;
      justify-content: center;
      transition: var(--transition);
    }
    .theme-toggle:hover {
      background-color: var(--bg-tertiary);
      color: var(--text-primary);
    }
    .theme-toggle svg {
      width: 20px;
      height: 20px;
      fill: none;
      stroke: currentColor;
      stroke-width: 2;
    }
  </style>
</head>
<body>
  <header>
    <div class="header-logo">
      <div class="logo-badge">R</div>
      <div>
        <h1>Redrob intelligence</h1>
        <div class="subtitle">Offline Discovery & Ranking Dashboard &bull; Running from __ROOT__</div>
      </div>
    </div>
    
    <div class="header-actions">
      <button id="theme-toggle" class="theme-toggle" title="Toggle theme">
        <svg id="theme-icon" viewBox="0 0 24 24"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path></svg>
      </button>
      <div class="control-group">
        <span class="control-label">Limit:</span>
        <input id="limit" type="number" min="0" step="1000" value="0" title="0 runs the full candidate list" style="width: 100px;">
      </div>
      <button id="run">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polygon points="5 3 19 12 5 21 5 3"></polygon></svg>
        Execute Discovery
      </button>
      <button id="sample" class="secondary">Smoke test 1000</button>
    </div>
  </header>

  <main>
    <div class="stats-grid">
      <div class="stat-card">
        <span class="stat-label">Total Candidates</span>
        <span class="stat-val">100,000</span>
        <span class="stat-desc">Candidates parsed and indexed</span>
      </div>
      <div class="stat-card">
        <span class="stat-label">Discovery Model</span>
        <span class="stat-val" style="font-size: 16px; margin-top: 18px; color: var(--accent);">all-MiniLM-L6-v2</span>
        <span class="stat-desc">Sentence Transformers CPU-optimized</span>
      </div>
      <div class="stat-card">
        <span class="stat-label">LLM Re-ranker</span>
        <span class="stat-val" style="font-size: 16px; margin-top: 18px; color: var(--rules-color);">Qwen2.5-0.5B-Instruct</span>
        <span class="stat-desc">Logit Forward-Pass re-ranking</span>
      </div>
      <div class="stat-card">
        <span class="stat-label">Target Hires</span>
        <span class="stat-val" style="color: var(--brand);">Top 100</span>
        <span class="stat-desc">Tie-broken stable sorting output</span>
      </div>
    </div>

    <div class="controls-panel">
      <div class="control-group">
        <span class="control-label">Search Table:</span>
        <input id="search" type="text" placeholder="Search by ID or profile details..." style="width: 320px;">
      </div>
      <div class="control-group">
        <span class="control-label">Min Experience:</span>
        <select id="filter-experience">
          <option value="0">All experience levels</option>
          <option value="2">2+ Years</option>
          <option value="5">5+ Years</option>
          <option value="8">8+ Years</option>
          <option value="12">12+ Years</option>
        </select>
      </div>
      <div class="control-group">
        <span class="control-label">Score Threshold:</span>
        <select id="filter-score">
          <option value="0.0">Show all scores</option>
          <option value="0.5">Score &ge; 0.50</option>
          <option value="0.6">Score &ge; 0.60</option>
          <option value="0.7">Score &ge; 0.70</option>
        </select>
      </div>
    </div>

    <div class="dashboard-layout">
      <!-- Left side: Table and logs -->
      <div style="display: flex; flex-direction: column; gap: 28px;">
        <div class="panel">
          <div class="panel-head">
            <span class="panel-title">Console logs</span>
            <div class="status-indicator">
              <span id="status-dot" class="status-dot"></span>
              <span id="status-text">Ready</span>
            </div>
          </div>
          <pre id="log" class="log-pre">Select a run limit (e.g. 1000 for a quick 15s test, or 0 for the full 100k indexing run) and click Execute.</pre>
        </div>

        <div class="panel">
          <div class="panel-head">
            <span class="panel-title">Discovered top candidates list (Top 100)</span>
            <span id="count" style="font-size: 13px; font-weight: 700; color: var(--text-secondary);">No run yet</span>
          </div>
          <div class="table-container">
            <table>
              <thead>
                <tr>
                  <th style="width: 80px;">Rank</th>
                  <th style="width: 180px;">Candidate ID</th>
                  <th>Title & Company</th>
                  <th style="width: 100px;">Years</th>
                  <th style="width: 120px; text-align: center;">Score</th>
                </tr>
              </thead>
              <tbody id="rows">
                <tr>
                  <td colspan="5" style="text-align: center; padding: 40px; color: var(--text-muted);">
                    No candidates loaded. Execute discovery to build lists.
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <!-- Right side: Candidate details inspector -->
      <div class="panel" style="position: sticky; top: 110px;">
        <div class="panel-head" style="border-bottom: 1px solid var(--border-color);">
          <span class="panel-title">Candidate Profile Inspector</span>
        </div>
        <div id="inspector-body">
          <div class="inspector-placeholder">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
              <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"></path>
              <circle cx="12" cy="7" r="4"></circle>
            </svg>
            <span>Select a candidate from the table to inspect scores, matched skills, strengths, and reasoning.</span>
          </div>
        </div>
      </div>
    </div>
  </main>

  <script>
    // Theme switching
    const themeBtn = document.getElementById('theme-toggle');
    const themeIcon = document.getElementById('theme-icon');
    let currentTheme = localStorage.getItem('theme') || 'dark';
    
    document.documentElement.setAttribute('data-theme', currentTheme);
    updateThemeIcon();

    themeBtn.onclick = () => {
      currentTheme = currentTheme === 'dark' ? 'light' : 'dark';
      document.documentElement.setAttribute('data-theme', currentTheme);
      localStorage.setItem('theme', currentTheme);
      updateThemeIcon();
    };

    function updateThemeIcon() {
      if (currentTheme === 'dark') {
        themeIcon.innerHTML = '<path d="M12 3v1m0 16v1m9-9h-1M4 12H3m15.364-6.364l-.707.707M6.343 17.657l-.707.707m0-12.728l.707.707m11.314 11.314l.707.707M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8z"></path>';
      } else {
        themeIcon.innerHTML = '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path>';
      }
    }

    // Dashboard actions
    const runBtn = document.getElementById('run');
    const sampleBtn = document.getElementById('sample');
    const limit = document.getElementById('limit');
    const log = document.getElementById('log');
    const statusDot = document.getElementById('status-dot');
    const statusText = document.getElementById('status-text');
    const rows = document.getElementById('rows');
    const count = document.getElementById('count');
    const search = document.getElementById('search');
    const filterExp = document.getElementById('filter-experience');
    const filterScore = document.getElementById('filter-score');
    const inspectorBody = document.getElementById('inspector-body');

    let allCandidates = [];

    async function run(value) {
      runBtn.disabled = true;
      sampleBtn.disabled = true;
      statusDot.className = 'status-dot active';
      statusText.textContent = 'Executing...';
      log.textContent = 'Ranking pipeline initiated. Generating embeddings, index lookup, rule checking, behavior scoring, and logit LLM re-ranking...';
      rows.innerHTML = '<tr><td colspan="5" style="text-align: center; padding: 40px; color: var(--text-secondary);">Pipeline processing running. Please check log stream above...</td></tr>';
      
      try {
        const res = await fetch('/api/run?limit=' + encodeURIComponent(value));
        const data = await res.json();
        log.textContent = data.log || 'No logs generated.';
        
        if (data.ok) {
          statusDot.className = 'status-dot';
          statusDot.style.backgroundColor = 'var(--features-color)';
          statusText.textContent = 'Complete';
          loadData(data.rows);
        } else {
          statusDot.className = 'status-dot';
          statusDot.style.backgroundColor = '#ef4444';
          statusText.textContent = 'Failed';
          rows.innerHTML = '<tr><td colspan="5" style="text-align: center; padding: 40px; color: #f87171;">Pipeline execution failed. Review the log console above.</td></tr>';
        }
      } catch (err) {
        log.textContent += '\\n[JS Error] ' + err.message;
        statusDot.className = 'status-dot';
        statusDot.style.backgroundColor = '#ef4444';
        statusText.textContent = 'Failed';
      } finally {
        runBtn.disabled = false;
        sampleBtn.disabled = false;
      }
    }

    runBtn.onclick = () => run(limit.value || '0');
    sampleBtn.onclick = () => { limit.value = 1000; run(1000); };

    function loadData(candidates) {
      allCandidates = candidates;
      renderTable(candidates);
    }

    function renderTable(candidates) {
      const searchVal = search.value.toLowerCase();
      const minExp = parseFloat(filterExp.value);
      const minScore = parseFloat(filterScore.value);

      const filtered = candidates.filter(c => {
        const matchSearch = c.candidate_id.toLowerCase().includes(searchVal) ||
                            c.title.toLowerCase().includes(searchVal) ||
                            c.current_company.toLowerCase().includes(searchVal);
        const matchExp = c.years >= minExp;
        const matchScore = c.final_score >= minScore;
        return matchSearch && matchExp && matchScore;
      });

      count.textContent = filtered.length + ' / ' + candidates.length + ' candidates';

      if (!filtered.length) {
        rows.innerHTML = '<tr><td colspan="5" style="text-align: center; padding: 40px; color: var(--text-muted);">No candidates matching filters.</td></tr>';
        return;
      }

      rows.innerHTML = filtered.map((c, idx) => `
        <tr class="candidate-row" onclick="selectCandidate('${c.candidate_id}')" id="row-${c.candidate_id}">
          <td class="rank-cell">#${idx + 1}</td>
          <td class="candidate-name">${c.candidate_id}</td>
          <td>
            <div class="candidate-info">
              <span class="candidate-name">${c.title || 'Unknown Title'}</span>
              <span class="candidate-meta">${c.current_company ? c.current_company.toUpperCase() : 'NO COMPANY RECORDED'}</span>
            </div>
          </td>
          <td style="font-weight: 550; color: var(--text-secondary);">${c.years.toFixed(1)} yrs</td>
          <td style="text-align: center;">
            <span class="score-badge ${c.final_score >= 0.7 ? 'high' : ''}">${c.final_score.toFixed(4)}</span>
          </td>
        </tr>
      `).join('');
    }

    search.oninput = () => renderTable(allCandidates);
    filterExp.onchange = () => renderTable(allCandidates);
    filterScore.onchange = () => renderTable(allCandidates);

    function selectCandidate(candidateId) {
      // Remove selection styles from all rows
      document.querySelectorAll('.candidate-row').forEach(row => row.classList.remove('selected'));
      
      // Add selection style to clicked row
      const targetRow = document.getElementById('row-' + candidateId);
      if (targetRow) targetRow.classList.add('selected');

      const c = allCandidates.find(item => item.candidate_id === candidateId);
      if (!c) return;

      inspectorBody.innerHTML = `
        <div class="inspector-panel">
          <div class="inspector-head">
            <span class="inspector-id">Rank #${allCandidates.indexOf(c) + 1} &bull; ${c.candidate_id}</span>
            <h2 class="inspector-title">${c.title || 'Candidate'}</h2>
            <div class="inspector-company">Current Company: <strong style="color: var(--text-primary);">${c.current_company ? c.current_company.toUpperCase() : 'N/A'}</strong></div>
            <div class="inspector-company" style="margin-top: 4px;">Experience: <strong style="color: var(--text-primary);">${c.years.toFixed(1)} Years</strong></div>
          </div>

          <!-- Charts -->
          <div class="score-chart-group">
            <div class="chart-row">
              <div class="chart-labels">
                <span class="label-sem">Semantic Relevance (45%)</span>
                <span>${(c.semantic_score * 100).toFixed(1)}%</span>
              </div>
              <div class="chart-bar-bg">
                <div class="chart-bar-fill fill-sem" style="width: ${c.semantic_score * 100}%"></div>
              </div>
            </div>

            <div class="chart-row">
              <div class="chart-labels">
                <span class="label-feat">Engineered Features (30%)</span>
                <span>${(c.engineered_score * 100).toFixed(1)}%</span>
              </div>
              <div class="chart-bar-bg">
                <div class="chart-bar-fill fill-feat" style="width: ${c.engineered_score * 100}%"></div>
              </div>
            </div>

            <div class="chart-row">
              <div class="chart-labels">
                <span class="label-beh">Behavioral Score (15%)</span>
                <span>${(c.behavior_score * 100).toFixed(1)}%</span>
              </div>
              <div class="chart-bar-bg">
                <div class="chart-bar-fill fill-beh" style="width: ${c.behavior_score * 100}%"></div>
              </div>
            </div>

            <div class="chart-row">
              <div class="chart-labels">
                <span class="label-rules">Rule Compliance (10%)</span>
                <span>${(c.rule_score * 100).toFixed(1)}%</span>
              </div>
              <div class="chart-bar-bg">
                <div class="chart-bar-fill fill-rules" style="width: ${c.rule_score * 100}%"></div>
              </div>
            </div>
            
            <div class="chart-row" style="margin-top: 6px; padding-top: 10px; border-top: 1px solid var(--border-color);">
              <div class="chart-labels" style="font-size: 12px; font-weight: 800;">
                <span style="color: var(--brand);">LLM Re-ranking logit score:</span>
                <span>${c.llm_raw_score.toFixed(2)} / 5.0</span>
              </div>
            </div>
          </div>

          <!-- Strengths -->
          <div>
            <div class="badge-section-title">Key Strengths</div>
            <div class="badge-list">
              ${c.strengths && c.strengths.length ? c.strengths.map(s => `<span class="badge strength">${s}</span>`).join('') : '<span class="badge strength">Experience criteria met</span>'}
            </div>
          </div>

          <!-- Concerns -->
          <div>
            <div class="badge-section-title">recruiter concerns</div>
            <div class="badge-list">
              ${c.concerns && c.concerns.length ? c.concerns.map(w => `<span class="badge concern">${w}</span>`).join('') : '<span class="badge strength" style="background: rgba(16, 185, 129, 0.05); color: var(--features-color);">No warnings / rule violations</span>'}
            </div>
          </div>

          <!-- Skills -->
          <div>
            <div class="badge-section-title">Matched Core Skills</div>
            <div class="badge-list">
              ${c.matched_skills && c.matched_skills.length ? c.matched_skills.map(s => `<span class="badge skill">${s}</span>`).join('') : '<span class="badge skill">General skills matched</span>'}
            </div>
          </div>

          <!-- Reasoning -->
          <div>
            <div class="badge-section-title">AI Natural Language reasoning</div>
            <div class="reasoning-box">
              "${c.reasoning || 'No details available.'}"
            </div>
          </div>
        </div>
      `;
    }

    // Initial check for latest data
    fetch('/api/latest').then(r => r.json()).then(data => {
      if (data.rows && data.rows.length) {
        statusDot.style.backgroundColor = 'var(--features-color)';
        statusText.textContent = 'Complete';
        loadData(data.rows);
      }
    });
  </script>
</body>
</html>""".replace("__ROOT__", html.escape(str(ROOT)))


def read_submission_details(path: Path) -> list[dict[str, Any]]:
    """Read the detailed Top 100 JSON if exists."""
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def read_submission(path: Path) -> list[dict[str, str]]:
    """Read submission CSV as fallback."""
    if not path.exists():
        return []
    import csv
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    except Exception:
        return []


class Handler(BaseHTTPRequestHandler):
    """HTTP server handler exposing dashboard page and API endpoints."""

    def _json(self, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
            
        if parsed.path == "/api/latest":
            details_path = ROOT / "cache" / "top_100_details.json"
            rows = read_submission_details(details_path)
            if not rows:
                # Fallback to CSV
                csv_rows = read_submission(ROOT / "submission.csv")[:100]
                rows = []
                for idx, r in enumerate(csv_rows, start=1):
                    rows.append({
                        "candidate_id": r.get("candidate_id", ""),
                        "final_score": float(r.get("score") or 0.5),
                        "semantic_score": 0.5,
                        "engineered_score": 0.5,
                        "behavior_score": 0.5,
                        "rule_score": 0.5,
                        "llm_raw_score": 3.0,
                        "years": 5.0,
                        "title": "Candidate profile",
                        "current_company": "N/A",
                        "matched_skills": [],
                        "strengths": [],
                        "concerns": [],
                        "reasoning": r.get("reasoning", "")
                    })
            self._json({"rows": rows})
            return
            
        if parsed.path == "/api/run":
            limit = parse_qs(parsed.query).get("limit", ["0"])[0]
            out = ROOT / ("submission_sample.csv" if limit and limit != "0" else "submission.csv")
            
            # Delete old sample details if writing a sample run
            if limit and limit != "0":
                details_path = ROOT / "cache" / "top_100_details.json"
                if details_path.exists():
                    try:
                        details_path.unlink()
                    except Exception:
                        pass
                        
            cmd = [PYTHON, str(ROOT / "rank.py"), "--out", str(out)]
            if limit and limit != "0":
                cmd.extend(["--limit", limit])
                
            proc = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
            
            # Read detailed rows if generated, otherwise fallback to CSV
            details_path = ROOT / "cache" / "top_100_details.json"
            rows = read_submission_details(details_path)
            if not rows and out.exists():
                csv_rows = read_submission(out)[:100]
                rows = []
                for idx, r in enumerate(csv_rows, start=1):
                    rows.append({
                        "candidate_id": r.get("candidate_id", ""),
                        "final_score": float(r.get("score") or 0.5),
                        "semantic_score": 0.5,
                        "engineered_score": 0.5,
                        "behavior_score": 0.5,
                        "rule_score": 0.5,
                        "llm_raw_score": 3.0,
                        "years": 5.0,
                        "title": "Candidate profile",
                        "current_company": "N/A",
                        "matched_skills": [],
                        "strengths": [],
                        "concerns": [],
                        "reasoning": r.get("reasoning", "")
                    })
                    
            self._json({
                "ok": proc.returncode == 0,
                "log": proc.stdout + proc.stderr,
                "rows": rows
            })
            return
            
        self.send_error(404)


def main() -> None:
    """Start local web UI."""
    port = 8000
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Local Redrob ranker running at http://127.0.0.1:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
