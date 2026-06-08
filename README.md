# Previsor Completo de Preco de Carros Usados

Aplicacao web em **Python + Streamlit** para estudar Machine Learning de forma
visual e interativa. O projeto treina uma **Regressao Linear multivariada** para
prever o preco de um carro usado considerando varias caracteristicas reais do
veiculo.

## O que a aplicacao entrega

- Interface web moderna com Streamlit.
- Base demonstrativa sintetica, pronta para aula ou apresentacao.
- Upload de CSV proprio.
- Treinamento automatico com `scikit-learn`.
- Regressao Linear usando variaveis numericas e categoricas.
- Previsao de preco com base em:
  - ano de fabricacao;
  - marca;
  - modelo;
  - quilometragem;
  - estado de conservacao;
  - motor;
  - cidade;
  - historico de manutencao.
- Faixa esperada de preco baseada nos erros historicos do modelo.
- Graficos interativos com Plotly.
- Metricas de desempenho: R2, MAE e RMSE.
- Tabela com variaveis que mais impactam a previsao.
- Aba didatica explicando Regressao Linear e One-Hot Encoding.
- Testes automatizados da logica principal.

## Como ele funciona

### Explicacao em 1 minuto

Pense no app como uma **calculadora inteligente de preco de carro**.

Voce informa as caracteristicas do carro:

- ano;
- marca;
- modelo;
- quilometragem;
- estado;
- motor;
- cidade;
- historico de manutencao.

Depois, o app compara esse perfil com varios carros da base de dados e aprende
padroes simples:

- se o carro e mais novo, o preco tende a subir;
- se tem muita quilometragem, o preco tende a cair;
- se esta em excelente estado, o preco tende a subir;
- se tem manutencao comprovada, o preco tende a subir;
- marca e modelo tambem influenciam.

No final, ele mostra uma estimativa:

```text
Este carro provavelmente custa perto de R$ X.
```

Tambem mostra uma faixa, porque o modelo nao consegue acertar exatamente todos
os casos:

```text
Faixa esperada: de R$ Y ate R$ Z.
```

### Explicacao um pouco mais tecnica

Cada linha da base representa um carro usado. O modelo aprende relacoes como:

- carros mais novos tendem a custar mais;
- carros com menos quilometragem tendem a valorizar;
- algumas marcas e modelos possuem maior valor de mercado;
- estado de conservacao influencia bastante;
- historico de manutencao completo aumenta a confiabilidade;
- cidade e motor tambem podem alterar o preco.

A Regressao Linear cria uma formula aproximada:

```text
preco = efeito_do_ano
      + efeito_da_quilometragem
      + efeito_da_marca
      + efeito_do_modelo
      + efeito_do_estado
      + efeito_do_motor
      + efeito_da_cidade
      + efeito_da_manutencao
```

Como marca, modelo e cidade sao textos, o projeto usa **One-Hot Encoding** para
transformar categorias em numeros. Exemplo: se a marca for Toyota, a coluna
`marca_Toyota` recebe 1 e as outras marcas recebem 0.

## Como rodar

1. Crie e ative um ambiente virtual:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

2. Instale as dependencias:

   ```bash
   pip install -r requirements.txt
   ```

3. Inicie a aplicacao:

   ```bash
   streamlit run app.py
   ```

4. Abra o endereco exibido no terminal, normalmente:

   ```text
   http://localhost:8501
   ```

### Rodando no Windows PowerShell

Antes de executar os comandos, entre na pasta do projeto. Se voce rodar em
`C:\Users\Aluno`, o Python nao encontrara `app.py`.

Se ainda nao baixou o projeto:

```powershell
cd C:\Users\Aluno
git clone -b cursor/streamlit-car-price-9312 https://github.com/nevessimon56-glitch/Trabalho-de-carro-.git
cd Trabalho-de-carro-
```

Se ja clonou antes, entre na pasta e baixe a branch correta:

```powershell
cd C:\Users\Aluno\Trabalho-de-carro-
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

Se o seu computador usa `python3` em vez de `py`, use o mesmo comando com
`python3`:

```powershell
python3 -m pip install -r requirements.txt
python3 -m streamlit run app.py
```

### Erro: `No module named 'sklearn'` ou `No module named 'plotly'`

Esse erro significa que o projeto foi baixado, mas as bibliotecas ainda nao
foram instaladas nesse Python. Instale tudo com:

```powershell
python3 -m pip install -r requirements.txt
```

Ou, se estiver usando o comando `py`:

```powershell
py -m pip install -r requirements.txt
```

Depois teste novamente:

```powershell
python3 -m unittest
python3 -m streamlit run app.py
```

Importante: `py_compile` apenas verifica se os arquivos existem e se a sintaxe
esta correta. Ele pode passar mesmo quando ainda faltam bibliotecas instaladas.

## Como usar um CSV proprio

Na barra lateral, escolha **CSV proprio** e envie um arquivo com pelo menos 8
linhas validas.

Colunas principais:

| Informacao | Nome da coluna | Obrigatoria |
| --- | --- | --- |
| Ano de fabricacao | `ano` | Sim |
| Preco | `preco` | Sim |
| Marca | `marca` | Nao |
| Modelo | `modelo` | Nao |
| Quilometragem | `quilometragem` | Nao |
| Estado | `estado` | Nao |
| Motor | `motor` | Nao |
| Cidade | `cidade` | Nao |
| Historico de manutencao | `historico_manutencao` | Nao |

O app tambem aceita aliases comuns, como `year`, `price`, `km`, `brand`,
`model`, `condition`, `engine`, `city` e `manutencao`.

Exemplo completo:

```csv
ano,marca,modelo,quilometragem,estado,motor,cidade,historico_manutencao,preco
2020,Toyota,Corolla,62000,Muito bom,1.6,Sao Paulo,Completo,112000
2021,Honda,Civic,48000,Excelente,2.0,Curitiba,Completo,132000
2019,Fiat,Argo,88000,Bom,1.0,Salvador,Parcial,69000
2022,Jeep,Compass,35000,Muito bom,2.0,Belo Horizonte,Completo,168000
```

## Como rodar os testes

```bash
python -m unittest
python -m py_compile app.py car_price_model.py tests/test_car_price_model.py
```

No Windows PowerShell, estando dentro da pasta do projeto:

```powershell
py -m unittest
py -m py_compile app.py car_price_model.py tests/test_car_price_model.py
```

Se aparecer `No such file or directory: 'app.py'`, voce esta fora da pasta do
projeto ou ainda nao baixou a branch correta.

## Estrutura do projeto

```text
.
├── app.py                     # Interface Streamlit
├── car_price_model.py          # Dados, treino, previsao e metricas
├── requirements.txt            # Dependencias Python
├── tests/
│   └── test_car_price_model.py # Testes da logica de ML
└── README.md
```

## Observacao importante

Este projeto e educacional. Ele e mais completo que uma previsao usando apenas o
ano, mas ainda usa uma base sintetica demonstrativa. Em um sistema profissional,
o ideal seria treinar com dados reais de anuncios/vendas, validar em dados
separados e considerar tambem versao exata, cambio, combustivel, opcionais,
numero de donos, sinistros, documentacao e regiao com mais granularidade.
