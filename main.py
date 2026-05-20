import sys
import io
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import os
import pandas as pd
import datetime

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    import colorama
    colorama.init(autoreset=True)
    USE_COLORS = True
except ImportError:
    USE_COLORS = False

from model import PoissonModel
from corners_model import CornersModel
from cards_model import CardsModel
from multi_league_loader import load_league_data, normalize_team_name_for_league
from leagues_config import LEAGUES
from value_detector import detect_value_bets, print_value_report, fetch_betano_next_round, fetch_event_full_markets, normalize_team

# Estilos e Cores ANSI dinâmicas
C_PURPLE = "\033[95m" if USE_COLORS else ""
C_BLUE = "\033[94m" if USE_COLORS else ""
C_GREEN = "\033[92m" if USE_COLORS else ""
C_YELLOW = "\033[93m" if USE_COLORS else ""
C_RED = "\033[91m" if USE_COLORS else ""
C_CYAN = "\033[96m" if USE_COLORS else ""
C_BOLD = "\033[1m" if USE_COLORS else ""
C_RESET = "\033[0m" if USE_COLORS else ""

def show_banner():
    print("\n" + "═"*70)
    print(f"{C_PURPLE}{C_BOLD}     _   _  _ _____ ___ ___ ___  _ ___     _ _____   __ {C_RESET}")
    print(f"{C_PURPLE}{C_BOLD}    /_\\ | \\| |_   _|_ _/ __| _ \\/_\\_\\ /   /_\\_   _|_ \\ \\ {C_RESET}")
    print(f"{C_BLUE}{C_BOLD}   / _ \\| .` | | |  | | (_ |   / _ \\ \\ \\ / _ \\ | |  | _/  {C_RESET}")
    print(f"{C_BLUE}{C_BOLD}  /_/ \\_\\_|\\_| |_| |___\\___|_|_\\_/ \\_\\_\\_\\_/ \\_\\|_|  |_|   {C_RESET}")
    print(f"\n{C_BOLD}     📊 PREDICTOR v5.0 - PRO WORKSTATION | MULTI-LEAGUE & MARKETS{C_RESET}")
    print(f"     {C_GREEN}{C_BOLD}⚡ MODO FASE: Peso maior para rodadas recentes!{C_RESET}")
    print(f"     {C_CYAN}{C_BOLD}💰 RADAR 360: O/U, BTTS, Escanteios e Cartões!{C_RESET}")
    print("═"*70)

def select_league():
    print(f"\n{C_BOLD}SELECIONE A LIGA PARA ANALISAR:{C_RESET}")
    print(" ────────────────────────────────────────────────────────────")
    leagues_list = list(LEAGUES.keys())
    for i, l_id in enumerate(leagues_list, 1):
        cfg = LEAGUES[l_id]
        print(f"  {C_GREEN}{i}.{C_RESET} {cfg['name_pt']}")
    print(f"  {C_RED}0.{C_RESET} Sair")
    
    while True:
        try:
            choice = int(input(f"\n{C_BOLD}Digite o número da liga: {C_RESET}"))
            if choice == 0:
                return None
            if 1 <= choice <= len(leagues_list):
                return leagues_list[choice - 1]
        except ValueError:
            pass
        print(f" {C_RED}⚠ Opção inválida.{C_RESET}")

def handle_round_scanner(league_id, model, corners_model, cards_model, available_teams):
    cfg = LEAGUES[league_id]
    
    print(f"\n{C_BOLD} 💰 SCANNER AUTOMÁTICO DE VALOR (+EV) - {cfg['name_pt'].upper()}{C_RESET}")
    print(" ────────────────────────────────────────────────────────────")
    
    banca_input = input(" Digite o valor de sua Banca Total em R$ [Padrão: 1000.00]: ").strip()
    bankroll = 1000.0
    if banca_input:
        try:
            bankroll = float(banca_input.replace("R$", "").replace(".", "").replace(",", ".").strip())
        except ValueError:
            print(f" {C_YELLOW}⚠ Entrada inválida. Usando banca padrão de R$ 1.000,00.{C_RESET}")
            bankroll = 1000.0

    print(f"\n[*] Conectando à Betano e filtrando próxima rodada de {cfg['name']}...")
    betano_db, round_start = fetch_betano_next_round(cfg['betano_league_url'])

    if not betano_db:
        print(f" {C_RED}[-] Não foi possível obter as odds da Betano ou não há jogos disponíveis.{C_RESET}")
        return

    round_label = round_start.strftime("%d/%m/%Y") if round_start else "Próxima Rodada"
    print(f" {C_GREEN}✔ {len(betano_db)} partidas detectadas para o bloco iniciado em {round_label}.{C_RESET}")
    print(f"[*] Buscando odds avançadas e calculando probabilidade para cada mercado...")

    norm_to_db = {normalize_team(team): team for team in available_teams}

    rows = []
    mapped_count = 0
    opportunities_found = 0

    # Iterando nas partidas
    for (home_norm, away_norm), basic_odds in betano_db.items():
        if home_norm in norm_to_db and away_norm in norm_to_db:
            home_db = norm_to_db[home_norm]
            away_db = norm_to_db[away_norm]
            mapped_count += 1

            ts = basic_odds.get('start_time_ms')
            game_dt = datetime.datetime.fromtimestamp(ts / 1000.0) if ts else None
            time_label = game_dt.strftime("%d/%m %H:%M") if game_dt else "  --/--  "
            sort_key = game_dt or datetime.datetime.max

            # Buscar mercados aprofundados na pagina do evento
            event_url = basic_odds.get('event_url')
            deep_markets = {}
            if event_url:
                deep_markets = fetch_event_full_markets(event_url)

            # Predicoes do modelo principal
            pred = model.predict_match(home_db, away_db)
            
            # Predicoes de escanteios (se aplicavel e treinado)
            corners_pred = None
            if corners_model and corners_model.is_trained():
                corners_pred = corners_model.predict_corners(home_db, away_db)
                
            # Predicoes de cartoes (se aplicavel e treinado)
            cards_pred = None
            if cards_model and cards_model.is_trained():
                cards_pred = cards_model.predict_cards(home_db, away_db)

            # Combinar odd principal e profunda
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

            confronto = f"{home_db} vs {away_db}"
            found_any = False
            for market_key, data in report.items():
                if data['has_value']:
                    opportunities_found += 1
                    found_any = True
                    op_name = data['label']
                    odd = data['odd']
                    ev_pct = data['ev'] * 100
                    stake_pct = data['kelly_conservative'] * 100
                    stake_val = bankroll * data['kelly_conservative']
                    rows.append((sort_key, time_label, confronto, op_name, odd, ev_pct, stake_val, stake_pct, True))

            if not found_any:
                rows.append((sort_key, time_label, confronto, None, None, None, None, None, False))

    rows.sort(key=lambda x: x[0])
    value_rows = [r for r in rows if r[8]]
    no_value_rows = [r for r in rows if not r[8]]

    print("\n" + "═"*110)
    print(f"{C_BOLD} 🎯 OPORTUNIDADES COM VALOR (+EV) - LIGA: {cfg['name_pt'].upper()} | BLOCO: {round_label}{C_RESET}")
    print(f"   Banca: {C_BOLD}R$ {bankroll:,.2f}{C_RESET} | Kelly Conservador (10%)")
    print("═"*110)

    if value_rows:
        print(f"  {C_BOLD}{'DATA/HORA':<12} | {'CONFRONTO':<30} | {'OPÇÃO':<25} | {'ODD':<5} | {'EV':<8} | {'STAKE':<22}{C_RESET}")
        print("-" * 110)
        for (_, time_label, confronto, op_name, odd, ev_pct, stake_val, stake_pct, _) in value_rows:
            ev_color = C_GREEN if ev_pct >= 8.0 else C_CYAN
            # Truncate strings to fit
            c_str = confronto[:28] + ".." if len(confronto) > 30 else confronto
            o_str = op_name[:23] + ".." if len(op_name) > 25 else op_name
            print(f"  {C_YELLOW}{time_label:<12}{C_RESET} | {c_str:<30} | {o_str:<25} | {odd:<5.2f} | {ev_color}+{ev_pct:>5.1f}%{C_RESET} | {C_BOLD}R$ {stake_val:>7.2f} ({stake_pct:.2f}%){C_RESET}")
    else:
        print(f"\n  {C_YELLOW}Nenhuma aposta com valor esperado positivo detectada para esta rodada.{C_RESET}")

    if no_value_rows:
        print("\n" + "-"*110)
        print(f" {C_RED}JOGOS SEM ENTRADA DE VALOR:{C_RESET}")
        no_val_names = set([r[2] for r in no_value_rows])
        # Filtra os que tem valor noutro mercado
        val_names = set([r[2] for r in value_rows])
        pure_no_value = no_val_names - val_names
        for name in list(pure_no_value)[:10]:
            print(f"   {C_RED}x{C_RESET} {name}")
        if len(pure_no_value) > 10:
            print(f"   ... e outros {len(pure_no_value)-10} jogos ignorados.")

    print("\n" + "═"*110)
    print(f" 📊 {C_BOLD}RESUMO DO SCANNER:{C_RESET}")
    print(f"   • Partidas analisadas nesta rodada: {C_BOLD}{mapped_count}{C_RESET}")
    if opportunities_found > 0:
        print(f"   • Oportunidades +EV: {C_GREEN}{C_BOLD}{opportunities_found} entradas recomendadas{C_RESET}")
    else:
        print(f"   • {C_RED}Nenhuma aposta com vantagem matemática.{C_RESET}")
    print("═"*110)

def main():
    while True:
        show_banner()
        league_id = select_league()
        if not league_id:
            print(f"\n{C_PURPLE}{C_BOLD} Obrigado por utilizar o Antigravity Predictor! Bons palpites!{C_RESET}\n")
            break
            
        print(f"\n[*] Carregando dados históricos para {LEAGUES[league_id]['name_pt']}...")
        try:
            df = load_league_data(league_id)
            if df.empty:
                print(f" {C_RED}[-] Dataset retornou vazio para a liga {league_id}.{C_RESET}")
                continue
        except Exception as e:
            print(f" {C_RED}[-] Falha ao carregar dados: {e}{C_RESET}")
            continue

        model = PoissonModel(use_recency_weight=True, recency_limit=5, recent_weight=1.0, older_weight=0.3)
        model.train(df)

        corners_model = None
        if LEAGUES[league_id]['has_corners']:
            corners_model = CornersModel()
            corners_model.train(df)

        cards_model = None
        if LEAGUES[league_id]['has_cards']:
            cards_model = CardsModel()
            cards_model.train(df)

        available_teams = set(df['home_team'].unique()) | set(df['away_team'].unique())
        
        # In this simplified flow we just go straight to the round scanner for the selected league
        handle_round_scanner(league_id, model, corners_model, cards_model, available_teams)
        input(f"\nPressione {C_BOLD}Enter{C_RESET} para voltar ao menu...")

if __name__ == "__main__":
    main()
