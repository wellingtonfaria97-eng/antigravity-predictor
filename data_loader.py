import os
import requests
import pandas as pd

# Caminho para salvar o CSV localmente
CSV_URL = "https://raw.githubusercontent.com/adaoduque/Brasileirao_Dataset/master/campeonato-brasileiro-full.csv"
LOCAL_CSV_PATH = "campeonato-brasileiro-full.csv"

def download_dataset():
    """Baixa o dataset de partidas do Brasileirão se não existir localmente."""
    if not os.path.exists(LOCAL_CSV_PATH):
        print(f"[*] Baixando dataset histórico do Brasileirão de: {CSV_URL}...")
        try:
            response = requests.get(CSV_URL, timeout=15)
            response.raise_for_status()
            with open(LOCAL_CSV_PATH, "wb") as f:
                f.write(response.content)
            print("[+] Download concluído com sucesso!")
        except Exception as e:
            print(f"[-] Erro ao baixar o arquivo: {e}")
            raise e
    else:
        print("[+] Dataset encontrado localmente.")

def load_and_clean_data(start_year=2024, end_year=2026):
    """
    Carrega o dataset, limpa as colunas necessárias e filtra para a janela recente.
    """
    download_dataset()
    
    # Carrega os dados com separador adequado (geralmente vírgula ou ponto-e-vírgula)
    # Vamos ler o CSV usando pandas. Ele detecta automaticamente o delimitador em versões recentes do Pandas.
    try:
        df = pd.read_csv(LOCAL_CSV_PATH)
    except Exception as e:
        # Fallback caso haja erro de separador
        df = pd.read_csv(LOCAL_CSV_PATH, sep=';')

    # Garantir que as colunas essenciais existam e estejam em caixa baixa/limpas
    df.columns = [col.strip().lower() for col in df.columns]
    
    # Mapeamento para nomes de colunas padronizados
    rename_dict = {
        'mandante_placar': 'home_score',
        'visitante_placar': 'away_score',
        'mandante': 'home_team',
        'visitante': 'away_team',
        'data': 'date',
        'rodada': 'round',
        'vencedor': 'winner'
    }
    
    # Renomear colunas encontradas
    df = df.rename(columns={k: v for k, v in rename_dict.items() if k in df.columns})
    
    # Converter data para datetime
    df['date'] = pd.to_datetime(df['date'], errors='coerce', format='%d/%m/%Y')
    # Adicionar coluna do ano
    df['year'] = df['date'].dt.year
    
    # Tratar valores vazios ou inválidos nos placares
    df = df.dropna(subset=['home_score', 'away_score', 'home_team', 'away_team'])
    
    # Converter placares para inteiros
    df['home_score'] = df['home_score'].astype(int)
    df['away_score'] = df['away_score'].astype(int)
    
    # Padronizar nomes de times (remover espaços extras e colocar em maiúsculas)
    df['home_team'] = df['home_team'].str.strip().str.title()
    df['away_team'] = df['away_team'].str.strip().str.title()
    
    # Filtrar pela janela de anos selecionada pelo usuário
    filtered_df = df[(df['year'] >= start_year) & (df['year'] <= end_year)].copy()
    
    print(f"[+] Dados filtrados carregados com sucesso: {len(filtered_df)} partidas na janela {start_year}-{end_year}.")
    return filtered_df

if __name__ == "__main__":
    # Teste rápido de carregamento
    df = load_and_clean_data(2024, 2026)
    print(df.head())
