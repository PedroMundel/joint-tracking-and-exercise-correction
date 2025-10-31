# PickMotion - Visão Computacional Aplicada à Análise do Movimento

[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/sVFtthmo)
[![Open in Visual Studio Code](https://classroom.github.com/assets/open-in-vscode-2e0aaae1b6195c2367325f4f02e2d04e9abb55f0b24a779b69b11b9e10269abc.svg)](https://classroom.github.com/online_ide?assignment_repo_id=19553230&assignment_repo_type=AssignmentRepo)

## 📖 Sobre o Projeto

**PickMotion** é um sistema de análise de movimento baseado em visão computacional desenvolvido para avaliar e corrigir a técnica de exercícios físicos em tempo real. O projeto utiliza detecção de pose humana através de keypoints para identificar padrões de movimento corretos e incorretos, fornecendo feedback automático sobre a postura durante a execução de exercícios.

### 💡 Motivação

Treinadores de esportes de alto rendimento já possuem conhecimento consolidado de que a visualização de vídeos para corrigir a técnica do movimento é essencial na performance desportiva. A visão computacional entra com todo o conhecimento para estimar pose de atletas e, por extensão, poses corporais naturais. 

Setores de ergonomia industrial, desportos e clínicas de medicina esportiva podem ter seus profissionais beneficiados com a tecnologia no sentido de automatizar a correção postural. A integração dos poderes de aprendizado de máquina (ML), visão computacional e estimativa de pose humana (HPE) são aplicados na estimativa correta da execução do movimento e postura durante a realização das atividades físicas.

### 📊 Contexto e Relevância

Segundo pesquisa Datafolha realizada em dezembro de 2024, **53% dos brasileiros com 16 anos ou mais não praticam atividades físicas no dia a dia**. Os principais motivos incluem falta de tempo, preguiça, problemas de saúde e falta de orientação adequada.

Aplicativos de exercícios como Freeletics, BTFit, Fitplay e Nike Training Club possuem milhões de usuários, mas especialistas apontam uma falha crítica: **nenhum avalia a postura do usuário antes de prescrever exercícios**. Sem orientação adequada, há risco de desenvolver vícios posturais que podem evoluir para lesões.

### 🎯 Objetivos

- **Análise Automática**: Detectar automaticamente a postura e técnica durante exercícios físicos
- **Correção Postural**: Identificar erros comuns e fornecer feedback em tempo real
- **Aplicação Clínica**: Auxiliar profissionais de fisioterapia, educação física e ergonomia
- **Democratização**: Tornar a análise de movimento acessível através de dispositivos comuns (câmeras de computador/smartphone)

## 🏗️ Arquitetura do Sistema

### Pipeline de Processamento

O sistema segue um fluxo de trabalho estruturado para análise de movimento:

1. **Captura de Vídeo** → Aquisição de dados através de câmera
2. **Extração de Frames** → Processamento frame a frame
3. **Detecção de Keypoints** → Identificação de 17 pontos articulares (padrão COCO)
4. **Extração de Features** → Cálculo de métricas biomecânicas
5. **Análise Heurística** → Aplicação de regras de negócio
6. **Classificação ML** → Detecção automática de erros
7. **Feedback ao Usuário** → Apresentação dos resultados

### Componentes Principais

1. **Detecção de Pose**: Utiliza modelos pré-treinados (MoveNet, KeypointRCNN) para detectar 17 keypoints do corpo humano
2. **Extração de Features**: Calcula métricas biomecânicas relevantes a partir dos keypoints
3. **Análise Temporal**: Processa sequências de movimento através de janelas temporais
4. **Classificação**: Identifica execução correta/incorreta e tipos específicos de erros
5. **Visualização**: Apresenta resultados de forma intuitiva

## 🚀 Tecnologias Utilizadas

### Deep Learning & Computer Vision
- **PyTorch**: Framework principal para modelos de deep learning
- **TorchVision**: Modelos pré-treinados de detecção de keypoints
- **OpenCV**: Processamento de imagens e vídeos
- **MediaPipe**: Pipeline de detecção de pose (alternativa)

### Machine Learning & Análise
- **XGBoost**: Classificador principal para detecção de erros
- **Scikit-learn**: Ferramentas de ML e pré-processamento
- **Optuna**: Otimização de hiperparâmetros
- **Pandas/NumPy**: Manipulação e análise de dados

### Visualização & Interface
- **Matplotlib**: Visualização de resultados
- **PIL/Pillow**: Processamento de imagens
- **Jupyter**: Notebooks para análise exploratória

### Deployment & Performance
- **ONNX**: Otimização de modelos para produção
- **ONNX Runtime**: Inferência eficiente

## 📁 Estrutura do Projeto

```
seminario-visumovimento/
├── 📄 README.md                           # Este arquivo
├── 📄 requirements.txt                    # Dependências Python
├── 🖼️ fluxo_trabalho_MoveNet.png          # Diagrama do workflow
│
├── 🔧 Scripts de Processamento:
│   ├── 📄 convert_labelstudio_to_coco.py  # Conversão de anotações
│   ├── 📄 feature_extraction.py           # Extração de features dos keypoints
│   ├── 📄 extract_heuristics.py           # Geração de regras heurísticas
│   └── 📄 heuristics.py                   # Implementação das regras
│
├── 🤖 Modelos e Treinamento:
│   ├── 📄 train_kpoints_4_model.py        # Treinamento do modelo de keypoints
│   ├── 📄 infer_keypoints.py              # Inferência de keypoints
│   └── 📄 pick_model_classifier_xgboost.py # Classificador XGBoost
│
├── 🎥 Captura e Visualização:
│   ├── 📄 pick_cam.py                     # Captura de vídeo da câmera
│   ├── 📄 visualizing_infered_keypoints.py # Visualização dos resultados
│   └── 📄 lbl_to_coco_visualization.py    # Visualização das anotações
│
└── 🔄 Utilitários:
    └── 📄 split_n_relocate_fine_tuning.py # Divisão de dados para fine-tuning
```

## 🛠️ Instalação e Configuração

### Pré-requisitos
- Python 3.8+
- CUDA (opcional, para aceleração GPU)
- Câmera (para captura em tempo real)

### Instalação

1. **Clone o repositório**:
```bash
git clone <url-do-repositorio>
cd seminario-visumovimento
```

2. **Instale as dependências**:
```bash
pip install -r requirements.txt
```

3. **Configure os diretórios**:
```bash
mkdir -p content/PICKFRAMES
mkdir -p data
mkdir -p outputs
```

## 📊 Como Usar

### 1. Preparação dos Dados

**Conversão de Anotações (Label Studio → COCO)**:
```bash
python convert_labelstudio_to_coco.py
```

### 2. Treinamento do Modelo

**Treinamento do Detector de Keypoints**:
```bash
python train_kpoints_4_model.py
```

### 3. Inferência e Análise

**Detecção de Keypoints em Vídeos**:
```bash
python infer_keypoints.py
```

**Extração de Features Biomecânicas**:
```bash
python feature_extraction.py
```

**Treinamento do Classificador**:
```bash
python pick_model_classifier_xgboost.py
```

### 4. Captura em Tempo Real

**Análise ao Vivo via Câmera**:
```bash
python pick_cam.py
```

### 5. Visualização dos Resultados

**Visualizar Keypoints Detectados**:
```bash
python visualizing_infered_keypoints.py
```

## 🧮 Features Extraídas

### Métricas Biomecânicas

| Categoria | Features | Descrição |
|-----------|----------|-----------|
| **Ângulos Articulares** | `ang_le`, `ang_re` | Ângulos dos cotovelos esquerdo/direito |
| | `ang_lsh`, `ang_rsh` | Ângulos dos ombros esquerdo/direito |
| **Velocidades** | `vel_le`, `vel_re` | Velocidades angulares dos cotovelos |
| **Distâncias** | `d_ls_le`, `d_le_lw` | Distâncias entre articulações |
| **Normalização** | `nd_*` | Distâncias normalizadas pelo tamanho corporal |
| **Coordenadas Relativas** | `rel_le_x`, `rel_lw_y` | Posições relativas ao eixo dos ombros |
| **Orientação Corporal** | `ang_sh_line`, `ang_hip_line` | Ângulos das linhas de ombros e quadris |

### Features Temporais Avançadas

- **Aceleração Angular**: Segunda derivada dos ângulos articulares
- **Coordenação Bilateral**: Análise de simetria entre membros
- **Padrões de Movimento**: Detecção de fases e reversões de movimento
- **Estatísticas de Janela**: Médias, desvios e ranges em janelas temporais

## 🎯 Resultados e Métricas

### Performance do Sistema

| Métrica | Valor |
|---------|-------|
| **Acurácia Geral** | 83% |
| **F1-Score** | 69.9% |
| **Precisão** | Varia por tipo de erro |
| **Recall** | Varia por tipo de erro |

### Limitações Identificadas

- **Sensibilidade à Oclusão**: Performance reduzida quando keypoints são ocluídos
- **Condições de Iluminação**: Variações de luz afetam a detecção
- **Fundos Complexos**: Muitos objetos no fundo podem interferir
- **Variações de Cor**: Certas combinações de cores são mais desafiadoras

## 🔬 Metodologia Científica

### Datasets Utilizados

1. **COCO (Common Objects in Context)**: Base para keypoints humanos (17 pontos)
2. **MPII Human Pose**: Validação cruzada e aumento de dados
3. **Dados Proprietários**: Vídeos específicos para exercícios físicos

### Modelos Comparados

| Modelo | Arquitetura | FPS | Precisão | Uso |
|--------|-------------|-----|----------|-----|
| **MoveNet** | Top-down | Alto | Boa | Tempo real |
| **OpenPose** | Bottom-up | Médio | Excelente | Análise detalhada |
| **KeypointRCNN** | ResNet50 + FPN | Baixo | Muito boa | Treinamento custom |

### Abordagem de Classificação

1. **Extração Heurística**: Regras baseadas em conhecimento biomecânico
2. **Aprendizado de Máquina**: XGBoost para padrões complexos
3. **Co-Teaching**: Redução de ruído nos dados de treinamento
4. **Janelas Temporais**: Análise de sequências de movimento

## 🏥 Aplicações Clínicas

### Setores Beneficiados

- **Fisioterapia**: Monitoramento de exercícios de reabilitação
- **Educação Física**: Correção técnica em tempo real
- **Ergonomia Industrial**: Análise postural no trabalho
- **Medicina Esportiva**: Prevenção de lesões
- **Terapias Corporais**: Avaliação de padrões de movimento

### Tipos de Exercícios Analisados

- **Elevação Lateral**: Movimento dos braços lateralmente
- **Flexão de Cotovelo**: Movimentos de flexão/extensão
- **Exercícios de Ombro**: Padrões de movimento escapular
- **Exercícios Funcionais**: Movimentos do dia a dia

## 🤝 Equipe de Desenvolvimento

**PickMotion Team - INF0417 Seminário**

| Nome | Matrícula | Função |
|------|-----------|--------|
| Fernando de Assis Mota | 202202442 | Desenvolvimento |
| Pedro Oliveira Coelho | 202108786 | Desenvolvimento |
| Pedro Mundel Biffi | 202105864 | Desenvolvimento |
| João Pedro de Souza | 202202446 | Desenvolvimento |
| Rosimeire Alves da Silva | 202105866 | Desenvolvimento |

## 🎤 Apresentações

- **Primeira Apresentação**: [Apresentação Inicial](https://www.canva.com/design/DAGo3talTu0/yvn07nXuAILZ6b_MgP2JjQ/edit)
- **Segunda Apresentação**: [Desenvolvimento Intermediário](https://www.canva.com/design/DAGqL5SLs0k/_NFG1hcjYCUvodmp-UUp4g/edit)
- **Apresentação Final**: Em desenvolvimento

## 📚 Referências Científicas

1. **Janapati, M.; Allamsetty, L.P.; Potluri, T.T.; Mogili, K.V.** *Gait-Driven Pose Tracking and Movement Captioning Using OpenCV and MediaPipe Machine Learning Framework*. Engineering Proceedings. 26 November 2024. [Link](https://www.mdpi.com/2673-4591/82/1/4)

2. **Dedhia, U.; Bhoir, P.; Ranka, P.; Kanani, P.** *Pose Estimation and Virtual Gym Assistant using MediaPipe and Machine Learning*. 2023 International Conference on Network, Multimedia and Information Technology (NMITCON). IEEE Xplore. 18 October 2023. [Link](https://www.researchgate.net/publication/374786376_Pose_Estimation_and_Virtual_Gym_Assistant_Using_MediaPipe_and_Machine_Learning)

3. **Massachusetts Institute of Technology.** *GHUM & GHUML: Generative 3D Human Shape and Articulated Pose Models*. Conference on Computer Vision and Pattern Recognition (CVPR), 2020. [Link](https://billf.mit.edu/publication/ghum-ghuml-generative-3d-human-shape-and-articulated-pose-models/)

4. **Cao, Z. et al.** *OpenPose: Realtime Multi-Person 2D Pose Estimation using Part Affinity Fields*. Cornell University, arXiv:1812.08008, December 2018. [Link](https://arxiv.org/abs/1812.08008)

5. **Vines, J.** *Aplicativos prescrevem exercícios usando algoritmos*. Folha de S.Paulo, UOL. March 2017. [Link](https://m.folha.uol.com.br/seminariosfolha/2017/03/1870869-aplicativos-prescrevem-exercicios-usando-algoritmos.shtml)

6. **DataFolha Instituto de Pesquisas.** *53% praticam atividades físicas no dia a dia*. Folha de S.Paulo, January 2025. [Link](https://media.folha.uol.com.br/datafolha/2025/01/22/x1erixxqvdbd8uevz4c-mmsikqwv3he4krjg6dcqvdoychmvpwm9jfpdfhiq-qks.pdf)

7. **Kanase, R.R.; Kumavat, A.N.; Sinalkar, R.D.; Somani, S.** *Pose Estimation and Correcting Exercise Posture*. ITM Web of Conferences 40, 03031. ICACC., Creative Commons License 4.0 online, August 2021. [DOI](https://doi.org/10.1051/itmconf/20214003031)

## 📈 Trabalhos Futuros

### Melhorias Técnicas

- [ ] Implementação de modelos 3D para análise mais precisa
- [ ] Integração com sensores inerciais (IMU)
- [ ] Desenvolvimento de aplicativo mobile
- [ ] Análise em tempo real com feedback haptico

### Expansão Clínica

- [ ] Validação com profissionais de fisioterapia
- [ ] Estudos clínicos controlados
- [ ] Integração com prontuários eletrônicos
- [ ] Personalização por tipo de paciente

### Pesquisa e Desenvolvimento

- [ ] Análise de padrões de fadiga muscular
- [ ] Detecção precoce de compensações motoras
- [ ] Gamificação para engajamento do paciente
- [ ] Análise comparativa com eletromiografia

## 📄 Licença

Este projeto foi desenvolvido para fins acadêmicos como parte do curso INF0417 - Seminário. 

## 🆘 Suporte

Para dúvidas, sugestões ou problemas:

1. **Issues**: Abra uma issue no repositório
2. **Documentação**: Consulte os comentários nos códigos
3. **Contato**: Entre em contato com a equipe através dos canais acadêmicos

---

**PickMotion** - Transformando a análise de movimento através da visão computacional 🎯🏃‍♂️💻

