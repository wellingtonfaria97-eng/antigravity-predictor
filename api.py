import os
import sys
import datetime
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from model import PoissonModel
from corners_model import CornersModel
from cards_model import CardsModel
from multi_league_loader import load_league_data, normalize_team_name_for_league
from leagues_config import LEAGUES
from value_detector import detect_value_bets, fetch_betano_next_round, fetch_event_full_markets, normalize_team

app = FastAPI(title="Antigravity Predictor API", version="5.0")

# Cache in-memory dos modelos para não retreinar a cada requisição
models_cache = {}

def get_trained_models(league_id: str):
    if league_id in models_cache:
        return models_cache[league_id]
        
    cfg = LEAGUES.get(league_id)
    if not cfg:
        raise HTTPException(status_code=404, detail="League not found")
        
    try:
        df = load_league_data(league_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load data: {str(e)}")
        
    model = PoissonModel(use_recency_weight=True, recency_limit=5, recent_weight=1.0, older_weight=0.3)
    model.train(df)
    
    corners_model = None
    if cfg.get('has_corners'):
        corners_model = CornersModel()
        corners_model.train(df)
        
    cards_model = None
    if cfg.get('has_cards'):
        cards_model = CardsModel()
        cards_model.train(df)
        
    available_teams = set(df['home_team'].unique()) | set(df['away_team'].unique())
    
    models_cache[league_id] = {
        'model': model,
        'corners': corners_model,
        'cards': cards_model,
        'teams': available_teams
    }
    return models_cache[league_id]

@app.get("/api/leagues")
def get_leagues():
    result = []
    for lid, lcfg in LEAGUES.items():
        result.append({
            "id": lid,
            "name": lcfg["name_pt"],
            "country": lcfg["country"],
            "has_corners": lcfg["has_corners"],
            "has_cards": lcfg["has_cards"]
        })
    return result

class ScanRequest(BaseModel):
    bankroll: float = 1000.0

@app.post("/api/scan/{league_id}")
def scan_league(league_id: str, req: ScanRequest):
    if league_id not in LEAGUES:
        raise HTTPException(status_code=404, detail="League not found")
        
    cfg = LEAGUES[league_id]
    
    # 1. Obter modelos
    m_data = get_trained_models(league_id)
    model = m_data['model']
    corners_model = m_data['corners']
    cards_model = m_data['cards']
    available_teams = m_data['teams']
    
    # 2. Obter jogos da rodada
    betano_db, round_start = fetch_betano_next_round(cfg['betano_league_url'])
    if not betano_db:
        return {"status": "error", "message": "Nenhum jogo encontrado na Betano."}
        
    norm_to_db = {normalize_team(team): team for team in available_teams}
    
    opportunities = []
    ignored = []
    
    # 3. Analisar cada jogo
    for (home_norm, away_norm), basic_odds in betano_db.items():
        if home_norm in norm_to_db and away_norm in norm_to_db:
            home_db = norm_to_db[home_norm]
            away_db = norm_to_db[away_norm]
            
            ts = basic_odds.get('start_time_ms')
            
            # Fetch mercados profundos (Isso leva tempo)
            event_url = basic_odds.get('event_url')
            deep_markets = fetch_event_full_markets(event_url) if event_url else {}
            
            pred = model.predict_match(home_db, away_db)
            
            corners_pred = None
            if corners_model and corners_model.is_trained():
                corners_pred = corners_model.predict_corners(home_db, away_db)
                
            cards_pred = None
            if cards_model and cards_model.is_trained():
                cards_pred = cards_model.predict_cards(home_db, away_db)
                
            report = detect_value_bets(
                predictions=pred,
                home_odd=basic_odds['home'],
                draw_odd=basic_odds['draw'],
                away_odd=basic_odds['away'],
                ou_over_odd=deep_markets.get('over_2_5'),
                ou_under_odd=deep_markets.get('under_2_5'),
                btts_yes_odd=deep_markets.get('btts_yes'),
                btts_no_odd=deep_markets.get('btts_no'),
                corners_over_odd=deep_markets.get('corners_over_9_5'),
                corners_under_odd=deep_markets.get('corners_under_9_5'),
                corners_model_pred=corners_pred,
                cards_over_odd=deep_markets.get('cards_over_3_5'),
                cards_under_odd=deep_markets.get('cards_under_3_5'),
                cards_model_pred=cards_pred
            )
            
            found_value = False
            for market_key, data in report.items():
                if data['has_value']:
                    found_value = True
                    opportunities.append({
                        "timestamp": ts,
                        "match": f"{home_db} vs {away_db}",
                        "market": data['label'],
                        "odd": data['odd'],
                        "ev": data['ev'],
                        "stake": req.bankroll * data['kelly_conservative']
                    })
            if not found_value:
                ignored.append(f"{home_db} vs {away_db}")
                
    # Ordenar por data
    opportunities.sort(key=lambda x: x["timestamp"] or 0)
    
    return {
        "status": "success",
        "round_start": round_start.isoformat() if round_start else None,
        "league_name": cfg["name_pt"],
        "opportunities": opportunities,
        "ignored_count": len(ignored)
    }

# Servir os arquivos frontend estaticos
frontend_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend")
if os.path.exists(frontend_path):
    app.mount("/", StaticFiles(directory=frontend_path, html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)
