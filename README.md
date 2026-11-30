# Wind Fence Care / SIMA — plataforma de teste

Inspeção autônoma com score de criticidade, motor de decisão por custo esperado, plano de manutenção, estoque/compras e registro de decisões (ciclo fechado). **Dados simulados e parâmetros ilustrativos.**

## Rodar local
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Abra http://localhost:8000 (API documentada em /docs). Usa SQLite em `data/sima.db`, sem configuração.

## Rodar com Docker + PostgreSQL
```bash
docker compose up --build
```

## Publicar online (Render, Railway ou Fly.io)
1. Suba esta pasta para um repositório no GitHub.
2. No Render: *New > Web Service*, runtime **Docker**. Defina as variáveis:
   - `DATABASE_URL`: PostgreSQL gratuito (Neon ou Supabase). Recomendado, pois o disco dos planos gratuitos é efêmero.
   - `ADMIN_PASSWORD` e `AVALIADOR_PASSWORD`: **troque as senhas padrão** (admin123 / avaliador123).
3. Planos gratuitos hibernam: abra a URL alguns minutos antes da apresentação. Confira os limites atuais de cada serviço.
4. As fotos enviadas ficam em `data/uploads` e são apagadas a cada novo deploy no plano gratuito. Para guardá-las, use um volume ou armazenamento de objetos.

## Camada de IA (aba "IA e previsão")
| Componente | Técnica | Onde |
|---|---|---|
| Visão computacional | Seu YOLO (.onnx ou .pt) classifica os grampos nas fotos | `app/vision.py` |
| Série temporal | XGBoost com defasagens e ciclo diário prevê o vento das próximas 72 h; avaliado contra persistência e sazonal | `app/ml.py` |
| Fadiga | Contagem de ciclos rainflow + dano de Miner sobre o vento dos últimos 120 dias (curva de Basquin, m = 3, constante calibrada) | `app/ml.py`, `app/seed.py` |
| Probabilidade de falha em 90 dias | XGBoost (probabilidade + fatores SHAP por trecho) e árvore de decisão (regras legíveis) | `app/ml.py` |
| Integração | A probabilidade do XGBoost é misturada ao score (peso ajustável na barra superior, padrão 50%) e os fatores aparecem na justificativa | `app/engine.py` |

**Atenção:** por padrão, o modelo de falha é treinado com histórico **sintético**, gerado por uma regra conhecida. O AUC (~0,75) mostra que o pipeline funciona, não o desempenho real. Para dados reais: aba IA e previsão (como admin) > "Baixar modelo de CSV" > preencha com o histórico de falhas > "Treinar com CSV" (mínimo de 60 linhas, com falhas e não falhas). A série de vento também é sintética; para usar medições reais, substitua `wind_series()` em `app/ml.py`.

O cenário "tempestade" é um teste de estresse (muitos trechos críticos). O m = 3 e a calibração do dano (0,35 aos 30 meses, exposição 1,0, cenário base) são ilustrativos e devem ser ajustados com os ensaios do grupo de materiais.

## Seu modelo YOLO
Coloque `models/grampo.onnx` (ou `grampo.pt`, com `pip install ultralytics`) e reinicie. Modelos exportados pelo ultralytics trazem os nomes das classes; se não vierem, defina `MODEL_CLASSES` e `BAD_CLASS`. O caminho `.pt` e o ONNX com o seu modelo real ainda não foram testados.

## Usuários
- `admin`: tudo, inclusive parâmetros de custo e risco e restauração de cenários.
- `avaliador`: inspeção, plano, estoque, upload de fotos e decisões.

## Estrutura
- `app/engine.py`: score, alternativas por custo esperado, cronograma, estoque e estratégias (funções puras).
- `app/ml.py`: previsão de vento, fadiga e modelos de falha. `app/vision.py`: YOLO (ONNX/.pt) ou simulado. `app/seed.py`: cenários (base, envelhecido, tempestade).
- `app/db.py` e `app/main.py`: modelo de dados e API. `app/static/index.html`: interface.

## Premissas do modelo (editáveis em Administração)
Probabilidade no horizonte = índice de probabilidade × 0,15; risco = probabilidade × consequência × custo de falha (R$ 120 mil). Redução de risco por ação: reinspecionar 15%, trocar defeituosos 90% menos 40% × fadiga, trocar todos 97%. São hipóteses a calibrar com dados da Vale. A fadiga é um índice simulado; o próximo passo é calculá-la por rainflow e Miner a partir de séries de vento.

## Dados sensíveis
Não envie imagens ou números reais da Vale para serviços públicos gratuitos sem autorização. Use dados sintéticos ou um ambiente aprovado.
