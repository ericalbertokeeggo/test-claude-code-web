# AutoML Engine

Motor de AutoML para treinar modelos de Machine Learning usando dados do Azure DevOps e Jira.

## Características

- 🤖 **AutoML**: Seleção automática de modelos e otimização de hiperparâmetros
- 📊 **Múltiplas Fontes de Dados**: Azure DevOps, Jira, e dados customizados
- 🔄 **Pipeline Completo**: Pré-processamento, feature engineering, treinamento e avaliação
- 📈 **Diversos Algoritmos**: Random Forest, XGBoost, LightGBM, CatBoost, SVM, e mais
- 🎯 **Validação Cruzada**: Cross-validation e otimização de hiperparâmetros com Optuna
- 💾 **Persistência**: Versionamento e armazenamento de modelos
- 🚀 **API REST**: FastAPI para treinamento e predições
- 📝 **Documentação Automática**: Swagger UI e ReDoc

## Arquitetura

```
automl-engine/
├── app/
│   ├── api/              # Endpoints da API
│   ├── core/             # Configurações
│   ├── data_connectors/  # Conectores Azure DevOps e Jira
│   ├── ml_engine/        # Motor de ML (preprocessing, automl)
│   ├── schemas/          # Modelos Pydantic
│   ├── services/         # Lógica de negócio
│   └── main.py           # Aplicação FastAPI
├── data/
│   ├── raw/              # Dados brutos
│   ├── processed/        # Dados processados
│   └── models/           # Modelos treinados
├── tests/                # Testes
├── notebooks/            # Jupyter notebooks
├── requirements.txt      # Dependências
└── README.md
```

## Pipeline de Machine Learning

### 1. Coleta de Dados
- Integração com Azure DevOps (work items, commits, PRs)
- Integração com Jira (issues, sprints)
- Suporte para dados customizados

### 2. Pré-processamento
- Limpeza de dados (duplicatas, valores ausentes)
- Feature engineering (extração de features temporais)
- Encoding de variáveis categóricas
- Normalização/padronização
- Balanceamento de classes (SMOTE)

### 3. Seleção de Features
- Feature importance
- Análise de correlação
- Seleção automática de features relevantes

### 4. Treinamento de Modelos
- **Classificação**: Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost, SVM, KNN
- **Regressão**: Linear Regression, Ridge, Lasso, Random Forest, XGBoost, LightGBM, CatBoost, SVR, KNN
- Otimização de hiperparâmetros com Optuna
- Cross-validation

### 5. Avaliação
- **Classificação**: Accuracy, Precision, Recall, F1-Score, ROC-AUC
- **Regressão**: MSE, RMSE, MAE, R²
- Validação em conjunto de teste

### 6. Deploy
- Serialização de modelos
- API REST para predições
- Cache de modelos em memória

## Instalação

### Requisitos
- Python 3.9+
- pip

### Instalação Local

```bash
# Clone o repositório
git clone <repository-url>
cd test-claude-code-web

# Crie um ambiente virtual
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows

# Instale as dependências
pip install -r requirements.txt

# Configure as variáveis de ambiente
cp .env.example .env
# Edite o arquivo .env com suas credenciais
```

### Instalação com Docker

```bash
# Build e execute com Docker Compose
docker-compose up -d

# Ou build manual
docker build -t automl-engine .
docker run -p 8000:8000 -v ./data:/app/data automl-engine
```

## Configuração

Edite o arquivo `.env` com suas credenciais:

```env
# Azure DevOps
AZURE_DEVOPS_ORG_URL=https://dev.azure.com/your-organization
AZURE_DEVOPS_PAT=your-personal-access-token
AZURE_DEVOPS_PROJECT=your-project-name

# Jira
JIRA_URL=https://your-domain.atlassian.net
JIRA_EMAIL=your-email@example.com
JIRA_API_TOKEN=your-jira-api-token
```

## Uso

### Iniciar o Servidor

```bash
# Desenvolvimento
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Produção
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4
```

Acesse a documentação interativa:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

### Exemplos de Uso

#### 1. Treinar um Modelo (Jira)

```bash
curl -X POST "http://localhost:8000/api/train" \
  -H "Content-Type: application/json" \
  -d '{
    "job_name": "jira_priority_prediction",
    "problem_type": "classification",
    "data_source": "jira",
    "target_column": "priority",
    "jira_jql": "project = MYPROJ AND status = Done",
    "categorical_columns": ["issue_type", "reporter", "assignee"],
    "datetime_columns": ["created", "updated"],
    "test_size": 0.2,
    "cv_folds": 5,
    "max_trials": 50,
    "handle_imbalance": true
  }'
```

#### 2. Treinar um Modelo (Azure DevOps)

```bash
curl -X POST "http://localhost:8000/api/train" \
  -H "Content-Type: application/json" \
  -d '{
    "job_name": "workitem_completion_time",
    "problem_type": "regression",
    "data_source": "azure_devops",
    "target_column": "completion_time_hours",
    "azure_devops_query": "SELECT [System.Id], [System.Title], [System.State] FROM WorkItems WHERE [System.TeamProject] = '\''MyProject'\''",
    "test_size": 0.2
  }'
```

#### 3. Verificar Status do Treinamento

```bash
curl "http://localhost:8000/api/jobs/{job_id}"
```

#### 4. Listar Todos os Jobs

```bash
curl "http://localhost:8000/api/jobs"
```

#### 5. Obter Informações do Modelo

```bash
curl "http://localhost:8000/api/models/{model_id}"
```

#### 6. Fazer Predições

```bash
curl -X POST "http://localhost:8000/api/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "model_id": "jira_priority_20231104_abc123",
    "data": [
      {
        "issue_type": "Bug",
        "reporter": "john.doe",
        "assignee": "jane.smith",
        "components": "Backend"
      },
      {
        "issue_type": "Story",
        "reporter": "jane.smith",
        "assignee": "john.doe",
        "components": "Frontend"
      }
    ]
  }'
```

#### 7. Obter Feature Importance

```bash
curl "http://localhost:8000/api/models/{model_id}/feature-importance"
```

### Uso com Python

```python
import requests

# Treinar modelo
response = requests.post(
    "http://localhost:8000/api/train",
    json={
        "job_name": "ticket_priority",
        "problem_type": "classification",
        "data_source": "jira",
        "target_column": "priority",
        "jira_jql": "project = MYPROJ",
        "test_size": 0.2
    }
)
job_id = response.json()["job_id"]

# Verificar status
status = requests.get(f"http://localhost:8000/api/jobs/{job_id}").json()
print(f"Status: {status['status']}, Progress: {status['progress']}%")

# Fazer predição quando o treinamento estiver completo
predictions = requests.post(
    "http://localhost:8000/api/predict",
    json={
        "model_id": job_id,
        "data": [{"issue_type": "Bug", "reporter": "john"}]
    }
).json()
print(predictions)
```

## API Endpoints

### Training
- `POST /api/train` - Iniciar treinamento de modelo
- `GET /api/jobs` - Listar todos os jobs de treinamento
- `GET /api/jobs/{job_id}` - Obter status de um job específico

### Models
- `GET /api/models/{model_id}` - Obter informações do modelo
- `GET /api/models/{model_id}/feature-importance` - Obter importância das features
- `DELETE /api/models/{model_id}/unload` - Descarregar modelo da memória
- `GET /api/models/loaded` - Listar modelos carregados

### Prediction
- `POST /api/predict` - Fazer predições

### Health
- `GET /api/health` - Health check
- `GET /` - Informações da API

## Modelos Suportados

### Classificação
- Logistic Regression
- Random Forest Classifier
- Gradient Boosting Classifier
- XGBoost Classifier
- LightGBM Classifier
- CatBoost Classifier
- Support Vector Classifier
- K-Nearest Neighbors Classifier

### Regressão
- Linear Regression
- Ridge Regression
- Lasso Regression
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor
- LightGBM Regressor
- CatBoost Regressor
- Support Vector Regressor
- K-Nearest Neighbors Regressor

## Desenvolvimento

### Estrutura do Código

- `app/api/routes.py` - Definição dos endpoints
- `app/core/config.py` - Configurações da aplicação
- `app/data_connectors/` - Conectores de dados
  - `azure_devops.py` - Conector Azure DevOps
  - `jira_connector.py` - Conector Jira
- `app/ml_engine/` - Motor de ML
  - `preprocessing.py` - Pipeline de pré-processamento
  - `automl.py` - Motor de AutoML
- `app/services/` - Serviços de negócio
  - `training_service.py` - Serviço de treinamento
  - `prediction_service.py` - Serviço de predição

### Executar Testes

```bash
pytest tests/
```

### Adicionar Novos Modelos

Para adicionar novos algoritmos, edite `app/ml_engine/automl.py`:

```python
CLASSIFICATION_MODELS = {
    "your_model": YourModelClass,
    # ...
}
```

## Logging

Logs são gerados usando Loguru:

```python
from loguru import logger

logger.info("Mensagem informativa")
logger.error("Mensagem de erro")
```

## Contribuindo

1. Fork o projeto
2. Crie uma branch para sua feature (`git checkout -b feature/AmazingFeature`)
3. Commit suas mudanças (`git commit -m 'Add some AmazingFeature'`)
4. Push para a branch (`git push origin feature/AmazingFeature`)
5. Abra um Pull Request

## Roadmap

- [ ] Suporte para deep learning (TensorFlow/PyTorch)
- [ ] Feature selection avançada
- [ ] Explicabilidade de modelos (SHAP, LIME)
- [ ] Monitoramento de model drift
- [ ] Interface web para visualização
- [ ] Suporte para time series forecasting
- [ ] A/B testing de modelos
- [ ] Model registry integrado

## Licença

Este projeto está sob a licença MIT.

## Contato

Para dúvidas e suporte, abra uma issue no repositório.
