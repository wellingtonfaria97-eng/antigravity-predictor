document.addEventListener('DOMContentLoaded', async () => {
    const leaguesContainer = document.getElementById('leagues-container');
    const statusPanel = document.getElementById('status-panel');
    const resultsPanel = document.getElementById('results-panel');
    const tbody = document.querySelector('#opportunities-table tbody');
    const resultsTitle = document.getElementById('results-title');
    const resultsBadge = document.getElementById('results-badge');
    const ignoredCount = document.getElementById('ignored-count');
    const bankrollInput = document.getElementById('bankroll');

    let currentActiveCard = null;

    // 1. Carregar Ligas Iniciais
    try {
        const response = await fetch('/api/leagues');
        if (!response.ok) throw new Error("Erro ao carregar ligas");
        const leagues = await response.json();
        renderLeagues(leagues);
    } catch (error) {
        leaguesContainer.innerHTML = `<p style="color:var(--danger)">Erro de conexão com o servidor.</p>`;
    }

    function renderLeagues(leagues) {
        leaguesContainer.innerHTML = '';
        leagues.forEach(league => {
            const card = document.createElement('div');
            card.className = 'league-card';
            card.innerHTML = `
                <h3>${league.name}</h3>
                <p>${league.country}</p>
                <div class="league-tags">
                    <span class="tag active">Gols 1x2</span>
                    <span class="tag ${league.has_corners ? 'active' : ''}">Escanteios</span>
                    <span class="tag ${league.has_cards ? 'active' : ''}">Cartões</span>
                </div>
            `;
            
            card.addEventListener('click', () => handleLeagueSelect(league.id, card, league.name));
            leaguesContainer.appendChild(card);
        });
    }

    async function handleLeagueSelect(leagueId, cardElement, leagueName) {
        if (currentActiveCard) {
            currentActiveCard.classList.remove('active');
        }
        cardElement.classList.add('active');
        currentActiveCard = cardElement;

        // Mostrar Loader
        resultsPanel.classList.add('hidden');
        statusPanel.classList.remove('hidden');
        statusPanel.innerHTML = `
            <div class="idle-state">
                <span class="loader"></span>
                <h3>Analisando ${leagueName}...</h3>
                <p>Treinando modelos de Poisson e extraindo odds detalhadas da Betano.</p>
                <p style="font-size: 0.8rem; opacity: 0.6; margin-top: 0.5rem">Isso pode levar de 15 a 45 segundos dependendo da rodada.</p>
            </div>
        `;

        const bankroll = parseFloat(bankrollInput.value) || 1000;

        try {
            const response = await fetch(`/api/scan/${leagueId}`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ bankroll: bankroll })
            });
            
            if (!response.ok) throw new Error("Falha no Scanner");
            
            const data = await response.json();
            
            if (data.status === 'error') {
                showError(data.message);
                return;
            }

            renderResults(data);

        } catch (error) {
            showError("Falha de comunicação ou timeout do servidor.");
        }
    }

    function renderResults(data) {
        statusPanel.classList.add('hidden');
        resultsPanel.classList.remove('hidden');

        resultsTitle.textContent = `Oportunidades: ${data.league_name}`;
        resultsBadge.textContent = `${data.opportunities.length} Entradas +EV`;
        ignoredCount.textContent = `${data.ignored_count} jogos sem oportunidade (Ignorados pelo modelo).`;

        tbody.innerHTML = '';

        if (data.opportunities.length === 0) {
            tbody.innerHTML = `<tr><td colspan="6" style="text-align:center; color:var(--warning)">Nenhuma entrada de valor detectada para esta rodada.</td></tr>`;
            return;
        }

        data.opportunities.forEach(opp => {
            const dateObj = new Date(opp.timestamp);
            const timeStr = dateObj.toLocaleDateString('pt-BR', { day: '2-digit', month: '2-digit', hour: '2-digit', minute: '2-digit' });
            
            const ev = (opp.ev * 100).toFixed(1);
            const evClass = opp.ev >= 0.08 ? 'ev-high' : 'ev-mid';
            
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td>${timeStr}</td>
                <td>${opp.match}</td>
                <td style="color:var(--primary-color)">${opp.market}</td>
                <td class="col-odd">${opp.odd.toFixed(2)}</td>
                <td class="col-ev ${evClass}">+${ev}%</td>
                <td class="col-stake">R$ ${opp.stake.toFixed(2)}</td>
            `;
            tbody.appendChild(tr);
        });
    }

    function showError(msg) {
        statusPanel.innerHTML = `
            <div class="idle-state">
                <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="var(--danger)" stroke-width="2"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="8" x2="12" y2="12"></line><line x1="12" y1="16" x2="12.01" y2="16"></line></svg>
                <h3 style="color:var(--danger)">Erro</h3>
                <p>${msg}</p>
            </div>
        `;
    }
});
