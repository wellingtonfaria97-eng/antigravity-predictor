import requests
import json
import unicodedata
import datetime

# ─────────────────────────────────────────────────────────────────
# NORMALIZAÇÃO DE NOMES
# ─────────────────────────────────────────────────────────────────

def normalize_team(name):
    """
    Remove acentos e padroniza o nome do time para comparação cross-fonte.
    """
    n = ''.join(c for c in unicodedata.normalize('NFD', name) if unicodedata.category(c) != 'Mn')
    n = n.lower().strip()

    mapping = {
        'vasco da gama': 'vasco',
        'atletico-mg': 'atletico-mg',
        'atletico mg': 'atletico-mg',
        'atletico-go': 'atletico-go',
        'atletico go': 'atletico-go',
        'botafogo-rj': 'botafogo-rj',
        'botafogo rj': 'botafogo-rj',
        'red bull bragantino': 'bragantino',
        'rb bragantino': 'bragantino',
        'sao paulo': 'sao paulo',
        'gremio': 'gremio',
        'vitoria': 'vitoria',
        'cuiaba': 'cuiaba',
        'ceara': 'ceara',
        'fortaleza': 'fortaleza',
        'juventude': 'juventude',
        'criciuma': 'criciuma',
        # European team normalizations
        'manchester city': 'manchester city',
        'manchester utd': 'manchester utd',
        'manchester united': 'manchester utd',
        'man city': 'manchester city',
        'man utd': 'manchester utd',
        'tottenham hotspur': 'tottenham',
        'tottenham': 'tottenham',
        'spurs': 'tottenham',
        'newcastle utd': 'newcastle',
        'newcastle united': 'newcastle',
        'wolverhampton wanderers': 'wolverhampton',
        'wolves': 'wolverhampton',
        'west ham united': 'west ham',
        'sheffield utd': 'sheffield utd',
        'sheffield united': 'sheffield utd',
        'nottingham forest': 'nott\'m forest',
        'atletico madrid': 'atletico madrid',
        'atletico de madrid': 'atletico madrid',
        'real madrid': 'real madrid',
        'barcelona': 'barcelona',
        'inter milan': 'inter',
        'internazionale': 'inter',
        'ac milan': 'milan',
        'as roma': 'roma',
        'juventus': 'juventus',
        'bayer leverkusen': 'leverkusen',
        'rb leipzig': 'rb leipzig',
        'red bull leipzig': 'rb leipzig',
        'borussia dortmund': 'dortmund',
        'borussia monchengladbach': 'm\'gladbach',
    }

    for key, value in mapping.items():
        if key == n or n.endswith(key) or n.startswith(key):
            return value
    return n


# ─────────────────────────────────────────────────────────────────
# SCRAPER DA BETANO — TODOS OS MERCADOS
# ─────────────────────────────────────────────────────────────────

MARKET_TYPE_1X2 = 'MRES'
MARKET_TYPE_OU_GOALS = 'HCTG'
MARKET_TYPE_BTTS = 'BTSC'
MARKET_TYPE_OU_CORNERS = 'CNOU'
MARKET_TYPE_OU_CARDS = 'CNYC'   # Yellow cards O/U (will verify)

def _parse_html_state(html):
    """Extrai o JSON de estado inicial do HTML da Betano."""
    idx = html.find('window["initial_state"]=')
    if idx == -1:
        return None
    start = idx + len('window["initial_state"]=')
    end = html.find('</script>', start)
    if end == -1:
        return None
    json_str = html[start:end].strip().rstrip(';')
    try:
        return json.loads(json_str)
    except Exception:
        return None


def _find_events_recursive(obj):
    """Encontra a lista de eventos na árvore JSON da Betano."""
    if isinstance(obj, dict):
        if 'events' in obj and isinstance(obj['events'], list):
            return obj['events']
        for v in obj.values():
            res = _find_events_recursive(v)
            if res:
                return res
    elif isinstance(obj, list):
        for item in obj:
            res = _find_events_recursive(item)
            if res:
                return res
    return None


def _fetch_league_events(betano_league_url):
    """
    Busca os eventos (partidas) de uma liga na grade da Betano.
    Retorna lista de dicionários de evento com campos básicos.
    """
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }
    try:
        r = requests.get(betano_league_url, headers=headers, timeout=12)
        if r.status_code != 200:
            return []
        state = _parse_html_state(r.text)
        if not state:
            return []
        events = _find_events_recursive(state.get('data', {}))
        return events or []
    except Exception:
        return []


def _fetch_event_all_markets(event_url_path):
    """
    Acessa a página individual de uma partida na Betano para obter TODOS os mercados
    (O/U 2.5, BTTS, Escanteios, Cartões).
    event_url_path: ex. '/odds/sao-paulo-botafogo-rj/85597728/'
    """
    base_url = 'https://br.betano.com'
    url = base_url + event_url_path
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Referer': base_url
    }
    try:
        r = requests.get(url, headers=headers, timeout=12)
        if r.status_code != 200:
            return {}
        state = _parse_html_state(r.text)
        if not state:
            return {}

        # Encontrar todos os mercados com seleções no estado
        def find_markets_with_selections(obj):
            results = []
            if isinstance(obj, dict):
                if 'markets' in obj and isinstance(obj['markets'], list):
                    for m in obj['markets']:
                        if isinstance(m, dict) and m.get('selections'):
                            results.append(m)
                for v in obj.values():
                    results.extend(find_markets_with_selections(v))
            elif isinstance(obj, list):
                for item in obj:
                    results.extend(find_markets_with_selections(item))
            return results

        all_markets = find_markets_with_selections(state)

        parsed = {}
        seen_types = set()
        for m in all_markets:
            mtype = m.get('type', '')
            mname = m.get('name', '')
            if mtype in seen_types:
                continue
            seen_types.add(mtype)

            sels = {s.get('name', ''): s.get('price') for s in m.get('selections', []) if s.get('price')}

            # 1X2
            if mtype == MARKET_TYPE_1X2:
                if '1' in sels and 'X' in sels and '2' in sels:
                    parsed['1x2'] = {'home': float(sels['1']), 'draw': float(sels['X']), 'away': float(sels['2'])}

            # Over/Under 2.5 gols
            elif mtype == MARKET_TYPE_OU_GOALS and 'over_2_5' not in parsed:
                over_key = next((k for k in sels if 'Mais de 2.5' in k), None)
                under_key = next((k for k in sels if 'Menos de 2.5' in k), None)
                if over_key and under_key:
                    parsed['over_2_5'] = float(sels[over_key])
                    parsed['under_2_5'] = float(sels[under_key])

            # BTTS
            elif mtype == MARKET_TYPE_BTTS:
                sim = sels.get('Sim')
                nao = sels.get('Nao') or sels.get('N\u00e3o')
                if sim and nao:
                    parsed['btts_yes'] = float(sim)
                    parsed['btts_no'] = float(nao)

            # Escanteios O/U 9.5
            elif mtype == MARKET_TYPE_OU_CORNERS:
                over_key = next((k for k in sels if 'Mais de 9.5' in k), None)
                under_key = next((k for k in sels if 'Menos de 9.5' in k), None)
                if over_key and under_key:
                    parsed['corners_over_9_5'] = float(sels[over_key])
                    parsed['corners_under_9_5'] = float(sels[under_key])

            # Cartões O/U (vários tipos possíveis)
            elif mtype in ('CNYC', 'BKYC', 'YCAR') or 'cart' in mname.lower() or 'amarelo' in mname.lower():
                for threshold in ['3.5', '4.5']:
                    over_key = next((k for k in sels if f'Mais de {threshold}' in k), None)
                    under_key = next((k for k in sels if f'Menos de {threshold}' in k), None)
                    if over_key and under_key:
                        parsed[f'cards_over_{threshold.replace(".", "_")}'] = float(sels[over_key])
                        parsed[f'cards_under_{threshold.replace(".", "_")}'] = float(sels[under_key])

        return parsed
    except Exception:
        return {}


def fetch_betano_odds(betano_league_url=None):
    """
    Busca de forma automatizada e em tempo real as odds do Brasileirão Série A na Betano.
    Retorna um dicionário: (home_norm, away_norm) -> {'home': odd, 'draw': odd, 'away': odd, 'start_time_ms': ms}

    Para compatibilidade com o código legado, também aceita uma URL de liga customizada.
    """
    if betano_league_url is None:
        betano_league_url = 'https://br.betano.com/sport/futebol/brasil/brasileirao-serie-a/10016/'

    events = _fetch_league_events(betano_league_url)
    if not events:
        return {}

    odds_db = {}
    for ev in events:
        name = ev.get('name', '')
        if not name or ' - ' not in name:
            continue
        parts = name.split(' - ')
        if len(parts) != 2:
            continue

        home_raw, away_raw = parts[0].strip(), parts[1].strip()
        home_norm = normalize_team(home_raw)
        away_norm = normalize_team(away_raw)
        start_time_ms = ev.get('start_time') or ev.get('startTime')

        markets = ev.get('markets', [])
        for m in markets:
            if m.get('type') == MARKET_TYPE_1X2:
                sels = {s.get('name', ''): s.get('price') for s in m.get('selections', []) if s.get('price')}
                if '1' in sels and 'X' in sels and '2' in sels:
                    odds_db[(home_norm, away_norm)] = {
                        'home': float(sels['1']),
                        'draw': float(sels['X']),
                        'away': float(sels['2']),
                        'start_time_ms': start_time_ms,
                        'event_url': ev.get('url', ''),
                        'event_id': ev.get('id'),
                    }
                    break

    return odds_db


def fetch_betano_next_round(betano_league_url=None):
    """
    Busca as odds da Betano e filtra apenas os jogos da proxima rodada
    (bloco mais proximo de datas) mais jogos atrasados.

    Retorna: (dict_filtrado, datetime_inicio_rodada)
    """
    if betano_league_url is None:
        betano_league_url = 'https://br.betano.com/sport/futebol/brasil/brasileirao-serie-a/10016/'

    all_odds = fetch_betano_odds(betano_league_url)
    if not all_odds:
        return {}, None

    now = datetime.datetime.now()

    timed = []
    for key, data in all_odds.items():
        ts = data.get('start_time_ms')
        if ts:
            dt = datetime.datetime.fromtimestamp(ts / 1000.0)
            timed.append((dt, key, data))

    if not timed:
        return all_odds, None

    timed.sort(key=lambda x: x[0])

    overdue = [(dt, key, data) for (dt, key, data) in timed if dt < now]
    upcoming = [(dt, key, data) for (dt, key, data) in timed if dt >= now]

    if not upcoming:
        result = {key: data for (_, key, data) in overdue}
        return result, None

    round_start = upcoming[0][0]
    ROUND_WINDOW_DAYS = 5
    round_cutoff = round_start + datetime.timedelta(days=ROUND_WINDOW_DAYS)
    round_games = [(dt, key, data) for (dt, key, data) in upcoming if dt <= round_cutoff]

    all_selected = overdue + round_games
    result = {key: data for (_, key, data) in all_selected}
    return result, round_start


def fetch_event_full_markets(event_url_path):
    """
    Dado o caminho de URL do evento (ex: '/odds/sao-paulo-botafogo-rj/85597728/'),
    retorna todos os mercados disponíveis: 1x2, over_2_5, under_2_5, btts_yes, btts_no,
    corners_over_9_5, corners_under_9_5 e odds de cartoes.
    """
    return _fetch_event_all_markets(event_url_path)


# ─────────────────────────────────────────────────────────────────
# CALCULADORA DE VALOR ESPERADO (+EV)
# ─────────────────────────────────────────────────────────────────

def _calc_kelly(ev, odd):
    """Calcula Kelly fracionado: cheio, moderado (25%), conservador (10%)."""
    if ev <= 0 or odd <= 1.0:
        return 0.0, 0.0, 0.0
    kelly_full = ev / (odd - 1.0)
    return kelly_full, kelly_full * 0.25, kelly_full * 0.10


def detect_value_bets(predictions, home_odd, draw_odd, away_odd,
                      ou_over_odd=None, ou_under_odd=None,
                      btts_yes_odd=None, btts_no_odd=None,
                      corners_over_odd=None, corners_under_odd=None,
                      corners_model_pred=None,
                      cards_over_odd=None, cards_under_odd=None,
                      cards_model_pred=None):
    """
    Compara probabilidades do modelo com odds da Betano para todos os mercados configurados.
    Retorna dicionário de resultados indexado por chave de mercado.

    predictions: dict com home_win, draw, away_win, over_2_5, under_2_5, btts (do PoissonModel)
    corners_model_pred: dict com over_9_5, under_9_5 (do CornersModel) — opcional
    cards_model_pred: dict com over_3_5, under_3_5 (do CardsModel) — opcional
    """
    results = {}

    def _add_market(key, model_prob, odd, label):
        if odd is None or odd <= 1.0 or model_prob is None:
            return
        implied = 1.0 / odd
        ev = (model_prob * odd) - 1.0
        kelly_full, kelly_mod, kelly_cons = _calc_kelly(ev, odd)
        results[key] = {
            'label': label,
            'odd': odd,
            'implied_prob': implied,
            'model_prob': model_prob,
            'ev': ev,
            'has_value': ev > 0.0,
            'kelly_full': kelly_full,
            'kelly_moderate': kelly_mod,
            'kelly_conservative': kelly_cons,
        }

    # ── Mercado 1X2 ──────────────────────────────────────────────
    _add_market('home_win', predictions.get('home_win'), home_odd, 'Vit. Mandante')
    _add_market('draw',     predictions.get('draw'),     draw_odd, 'Empate')
    _add_market('away_win', predictions.get('away_win'), away_odd, 'Vit. Visitante')

    # ── Over/Under 2.5 gols ──────────────────────────────────────
    _add_market('over_2_5',  predictions.get('over_2_5'),  ou_over_odd,  'Over 2.5 Gols')
    _add_market('under_2_5', predictions.get('under_2_5'), ou_under_odd, 'Under 2.5 Gols')

    # ── BTTS ─────────────────────────────────────────────────────
    _add_market('btts_yes', predictions.get('btts'), btts_yes_odd, 'Ambos Marcam (Sim)')
    btts_no_prob = 1.0 - predictions.get('btts', 0) if predictions.get('btts') is not None else None
    _add_market('btts_no',  btts_no_prob,            btts_no_odd,  'Ambos Marcam (Nao)')

    # ── Escanteios ───────────────────────────────────────────────
    if corners_model_pred:
        _add_market('corners_over_9_5',  corners_model_pred.get('over_9_5'),  corners_over_odd,  'Escanteios Over 9.5')
        _add_market('corners_under_9_5', corners_model_pred.get('under_9_5'), corners_under_odd, 'Escanteios Under 9.5')

    # ── Cartões ──────────────────────────────────────────────────
    if cards_model_pred:
        _add_market('cards_over_3_5',  cards_model_pred.get('over_3_5'),  cards_over_odd,  'Cartoes Amarelos Over 3.5')
        _add_market('cards_under_3_5', cards_model_pred.get('under_3_5'), cards_under_odd, 'Cartoes Amarelos Under 3.5')

    return results


def print_value_report(home_team, away_team, value_report, bankroll=1000.0, use_colors=True, source_name='BETANO'):
    """
    Exibe um relatório estruturado sobre as apostas de valor com Kelly Criterion.
    """
    C_GREEN  = '\033[92m' if use_colors else ''
    C_RED    = '\033[91m' if use_colors else ''
    C_YELLOW = '\033[93m' if use_colors else ''
    C_CYAN   = '\033[96m' if use_colors else ''
    C_BOLD   = '\033[1m'  if use_colors else ''
    C_RESET  = '\033[0m'  if use_colors else ''

    print('\n' + '='*68)
    print(f'{C_BOLD} RELATORIO DE VALOR MATEMATICO (+EV) & DIMENSIONAMENTO{C_RESET}')
    print(f'   Partida: {home_team.upper()} vs. {away_team.upper()}')
    print(f'   Origem das Odds: {C_YELLOW}{C_BOLD}{source_name}{C_RESET}')
    print(f'   Banca de Referencia: {C_BOLD}R$ {bankroll:,.2f}{C_RESET}')
    print('='*68)

    value_found = False

    for outcome, data in value_report.items():
        label = data.get('label', outcome)
        odd = data['odd']
        model_p = data['model_prob'] * 100
        implied_p = data['implied_prob'] * 100
        ev = data['ev'] * 100

        print(f'\n  [{label}]')
        print(f'   Odd Oferecida: {odd:.2f}  (Chance Casa: {implied_p:.1f}%)')
        print(f'   Chance Real (Modelo): {model_p:.1f}%')

        if data['has_value']:
            value_found = True
            k_full  = data['kelly_full'] * 100
            k_mod   = data['kelly_moderate']
            k_cons  = data['kelly_conservative']
            stake_mod  = bankroll * k_mod
            stake_cons = bankroll * k_cons

            print(f'   {C_GREEN}{C_BOLD}VALOR ENCONTRADO (+EV): +{ev:.1f}%  [RECOMENDADO]{C_RESET}')
            print(f'   Kelly Cheio (100%): {k_full:.1f}%  (Alto Risco - nao usar)')
            print(f'   {C_GREEN}Kelly Moderado (25%): {k_mod*100:.2f}%  = R$ {stake_mod:.2f}{C_RESET}')
            print(f'   {C_CYAN}Kelly Conservador (10%): {k_cons*100:.2f}%  = R$ {stake_cons:.2f}  [Recomendado]{C_RESET}')
        else:
            print(f'   {C_RED}EV: {ev:.1f}%  (Sem vantagem real){C_RESET}')

    print('\n' + '='*68)
    if not value_found:
        print(f' {C_YELLOW}Nenhuma aposta vantajosa (+EV) encontrada para este jogo.{C_RESET}')
        print('   Conselho: A melhor decisao e NAO APOSTAR.')
    else:
        print(f' {C_GREEN}Apostas [RECOMENDADO] tem vantagem matematica a longo prazo!{C_RESET}')
        print('   Gerencie seu risco. Nunca aposte o Kelly Cheio.')
    print('='*68)
