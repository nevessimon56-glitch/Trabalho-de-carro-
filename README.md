# Previsor de Preço de Carros Usados

Aplicação web em **Python + Streamlit** para estudar Machine Learning de forma
visual e interativa. O projeto treina uma **Regressão Linear** para prever o
preço de um carro usado a partir do **ano de fabricação**.

## O que a aplicação entrega

- Interface web moderna com Streamlit.
- Base demonstrativa sintética, pronta para aula ou apresentação.
- Upload de CSV próprio com colunas `ano`/`preco` ou aliases comuns como
  `year`/`price`.
- Treinamento automático com `scikit-learn`.
- Previsão de preço para o ano selecionado.
- Faixa esperada de preço baseada nos resíduos do modelo.
- Gráfico interativo com os dados e a reta da Regressão Linear.
- Métricas de desempenho: R², MAE e RMSE.
- Aba didática explicando como a Regressão Linear funciona.
- Testes automatizados da lógica principal.

## Como rodar

1. Crie e ative um ambiente virtual:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

2. Instale as dependências:

   ```bash
   pip install -r requirements.txt
   ```

3. Inicie a aplicação:

   ```bash
   streamlit run app.py
   ```

4. Abra o endereço exibido no terminal, normalmente:

   ```text
   http://localhost:8501
   ```

### Rodando no Windows PowerShell

Antes de executar os comandos, entre na pasta do projeto. Se você rodar em
`C:\Users\Aluno`, o Python não encontrará `app.py`.

```powershell
cd C:\Users\Aluno\Trabalho-de-carro-
```

Confira se os arquivos estão na pasta:

```powershell
dir
```

Você deve ver arquivos como `app.py`, `car_price_model.py`,
`requirements.txt` e a pasta `tests`.

Se você clonou o repositório antes da aplicação ser adicionada, baixe a branch
com o projeto:

```powershell
git fetch origin cursor/streamlit-car-price-9312
git checkout cursor/streamlit-car-price-9312
```

Depois rode:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

## Como usar um CSV próprio

Na barra lateral, escolha **CSV próprio** e envie um arquivo com pelo menos 8
linhas válidas.

Colunas aceitas:

| Informação | Nomes aceitos |
| --- | --- |
| Ano de fabricação | `ano`, `year`, `ano_fabricacao`, `ano de fabricacao`, `ano de fabricação` |
| Preço | `preco`, `preço`, `price`, `valor`, `preco_brl` |

Exemplo:

```csv
ano,preco
2018,78000
2019,85000
2020,94000
2021,103000
2022,118000
2023,132000
2024,146000
2025,160000
```

## Como rodar os testes

```bash
python -m unittest
```

No Windows PowerShell, estando dentro da pasta do projeto:

```powershell
py -m unittest
py -m py_compile app.py car_price_model.py tests/test_car_price_model.py
```

Se aparecer `No such file or directory: 'app.py'`, você está fora da pasta do
projeto ou ainda não baixou a branch correta.

## Estrutura do projeto

```text
.
├── app.py                     # Interface Streamlit
├── car_price_model.py          # Dados, treino, previsão e métricas
├── requirements.txt            # Dependências Python
├── tests/
│   └── test_car_price_model.py # Testes da lógica de ML
└── README.md
```

## Observação importante

Este projeto é didático: ele usa apenas o ano de fabricação para manter a
Regressão Linear simples e interpretável. Em um modelo profissional, também
seria interessante considerar quilometragem, marca, versão, combustível,
histórico de manutenção, cidade, estado de conservação e demanda de mercado.
