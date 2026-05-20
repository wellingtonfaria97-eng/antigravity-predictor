import math
import numpy as np
import pandas as pd

class PoissonModel:
    def __init__(self, use_recency_weight=True, recency_limit=5, recent_weight=1.0, older_weight=0.3):
        """
        Inicializa o modelo de Poisson.
        :param use_recency_weight: Se True, dá mais peso aos jogos recentes.
        :param recency_limit: Número de jogos recentes que recebem peso máximo (ex: últimas 5 rodadas).
        :param recent_weight: Peso dado aos jogos dentro do limite recente.
        :param older_weight: Peso dado aos jogos mais antigos.
        """
        self.avg_home_goals = 0.0
        self.avg_away_goals = 0.0
        self.teams_stats = {}
        self.trained = False
        
        # Parâmetros de Recência (Fase do Time)
        self.use_recency_weight = use_recency_weight
        self.recency_limit = recency_limit
        self.recent_weight = recent_weight
        self.older_weight = older_weight

    def train(self, df):
        """
        Treina o modelo calculando a força de ataque e defesa ponderada de cada equipe.
        """
        if df.empty:
            print("[-] Erro: DataFrame de treino está vazio.")
            return False
            
        num_matches = len(df)
        total_home_goals = df['home_score'].sum()
        total_away_goals = df['away_score'].sum()
        
        # Médias simples da liga para base de comparação
        self.avg_home_goals = total_home_goals / num_matches
        self.avg_away_goals = total_away_goals / num_matches
        
        all_teams = pd.concat([df['home_team'], df['away_team']]).unique()
        
        for team in all_teams:
            # 1. Obter todos os jogos do time (ordenados por data decrescente)
            team_matches = df[(df['home_team'] == team) | (df['away_team'] == team)].copy()
            team_matches = team_matches.sort_values(by='date', ascending=False)
            
            if len(team_matches) == 0:
                continue
                
            # 2. Atribuir pesos de recência baseados na ordem cronológica
            # O primeiro jogo da lista é o mais recente.
            weights = []
            for idx in range(len(team_matches)):
                if self.use_recency_weight and idx < self.recency_limit:
                    weights.append(self.recent_weight) # Mais recente -> maior peso
                else:
                    weights.append(self.older_weight)  # Mais antigo -> menor peso
            
            team_matches['match_weight'] = weights
            
            # Separar em jogos em casa e fora
            home_matches = team_matches[team_matches['home_team'] == team]
            away_matches = team_matches[team_matches['away_team'] == team]
            
            home_games_played = len(home_matches)
            away_games_played = len(away_matches)
            
            # Caso o time não tenha jogos em um dos cenários no recorte, pulamos
            if home_games_played == 0 or away_games_played == 0:
                continue
                
            # 3. Calcular Médias Ponderadas de Gols Marcados e Concedidos
            # Gols em Casa
            weighted_home_scored = np.sum(home_matches['home_score'] * home_matches['match_weight']) / np.sum(home_matches['match_weight'])
            weighted_home_conceded = np.sum(home_matches['away_score'] * home_matches['match_weight']) / np.sum(home_matches['match_weight'])
            
            # Gols Fora
            weighted_away_scored = np.sum(away_matches['away_score'] * away_matches['match_weight']) / np.sum(away_matches['match_weight'])
            weighted_away_conceded = np.sum(away_matches['home_score'] * away_matches['match_weight']) / np.sum(away_matches['match_weight'])
            
            # 4. Calcular Força de Ataque e Defesa Relativas à Média da Liga
            home_attack = weighted_home_scored / self.avg_home_goals
            home_defense = weighted_home_conceded / self.avg_away_goals
            away_attack = weighted_away_scored / self.avg_away_goals
            away_defense = weighted_away_conceded / self.avg_home_goals
            
            self.teams_stats[team] = {
                'home_attack': home_attack,
                'home_defense': home_defense,
                'away_attack': away_attack,
                'away_defense': away_defense,
                'games_played': home_games_played + away_games_played
            }
            
        self.trained = True
        print(f"[+] Modelo de Poisson (Ponderação por Recência) treinado para {len(self.teams_stats)} equipes.")
        return True

    def _poisson_probability(self, lmbda, k):
        """Calcula a probabilidade de ocorrer k gols dada uma média lmbda."""
        return (math.exp(-lmbda) * (lmbda ** k)) / math.factorial(k)

    def predict_match(self, home_team, away_team, max_goals=10):
        """
        Preve as probabilidades de placar, vitória, empate e derrota para uma partida.
        """
        if not self.trained:
            raise ValueError("O modelo precisa ser treinado antes de fazer predições.")
            
        if home_team not in self.teams_stats or away_team not in self.teams_stats:
            missing = home_team if home_team not in self.teams_stats else away_team
            raise ValueError(f"Dados insuficientes para a equipe: {missing}")
            
        home_stats = self.teams_stats[home_team]
        away_stats = self.teams_stats[away_team]
        
        # Média de gols esperada (Lambda para Mandante, Mu para Visitante)
        lmbda = self.avg_home_goals * home_stats['home_attack'] * away_stats['away_defense']
        mu = self.avg_away_goals * away_stats['away_attack'] * home_stats['home_defense']
        
        score_matrix = np.zeros((max_goals + 1, max_goals + 1))
        
        for x in range(max_goals + 1):
            p_x = self._poisson_probability(lmbda, x)
            for y in range(max_goals + 1):
                p_y = self._poisson_probability(mu, y)
                score_matrix[x, y] = p_x * p_y
                
        score_matrix /= score_matrix.sum()
        
        home_win_prob = np.sum(np.tril(score_matrix, -1))
        draw_prob = np.sum(np.diag(score_matrix))
        away_win_prob = np.sum(np.triu(score_matrix, 1))
        
        over_2_5 = 0.0
        btts = 0.0
        
        for x in range(max_goals + 1):
            for y in range(max_goals + 1):
                prob = score_matrix[x, y]
                if x + y > 2:
                    over_2_5 += prob
                if x >= 1 and y >= 1:
                    btts += prob
                    
        return {
            'expected_home_goals': lmbda,
            'expected_away_goals': mu,
            'home_win': home_win_prob,
            'draw': draw_prob,
            'away_win': away_win_prob,
            'over_2_5': over_2_5,
            'under_2_5': 1.0 - over_2_5,
            'btts': btts,
            'score_matrix': score_matrix
        }

    def get_team_rankings(self):
        """Retorna uma lista ordenada dos times por força ofensiva e defensiva."""
        rankings = []
        for team, stats in self.teams_stats.items():
            overall_attack = (stats['home_attack'] + stats['away_attack']) / 2
            overall_defense = (stats['home_defense'] + stats['away_defense']) / 2
            
            rankings.append({
                'team': team,
                'overall_attack': overall_attack,
                'overall_defense': overall_defense,
                'games': stats['games_played']
            })
            
        return pd.DataFrame(rankings)
