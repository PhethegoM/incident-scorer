# Demo Script — Partner Day

## 60s Elevator Pitch
Hi — I'm Phethi. This is the Incident Credibility Scorer: a small ML microservice that reads short social posts or reports and returns a risk score (0–1), extracts hint entities (suspect descriptors, locations), and provides a simple explanation. The goal is triage: help moderators focus on likely dangerous incidents and avoid amplifying rumours.

## 2-minute Live Demo
1. Open `http://localhost:8080` (serve `web/` folder).
2. Example 1 (high risk):
    - Paste: `I got kidnapped near Rosebank mall. He was driving a blue polo.`
    - Click Score → show high score, suspects `['blue','polo']`, location `['Rosebank mall']`, badge `HIGH RISK`.
3. Example 2 (benign):
    - Paste: `Amazing deals at Rosebank mall today! Great shopping.`
    - Click Score → show low score, no suspect descriptors.
4. Show metrics (run `python eval/evaluate.py` beforehand and paste results).
5. Roadmap: expand labels; multilingual support; robust NER; integrate into moderated Safety Backend.

## Backup
If live demo fails: open `demo/demo_gif.gif` and walk through code in `app/scorer.py`.