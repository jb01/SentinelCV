**UNIVERSIDADE FEDERAL DO RIO GRANDE DO NORTE**<br>
**PROGRAMA DE PÓS-GRADUAÇÃO EM TECNOLOGIA DA INFORMAÇÃO**

**PPGTI3007 - VISÃO COMPUTACIONAL - T01 (2026.2)**


**Avaliação final: Projeto SentinelCV**<br>
**Josemberg Borges**


## Introdução

A Segurança da Informação é uma disciplina multidimensional que envolve ferramentas, processos e comportamento humano. No que se refere ao fator humano, um dos principais desafios consiste em estabelecer uma cultura organizacional de segurança e desenvolver hábitos individuais que contribuam para a proteção das informações.

Mesmo ambientes computacionais que dispõem de recursos avançados de segurança podem apresentar vulnerabilidades quando um usuário se ausenta do local e deixa sua estação de trabalho desbloqueada. Nessas circunstâncias, informações potencialmente sigilosas podem ser acessadas por pessoas não autorizadas, comprometendo, no mínimo, o princípio da confidencialidade.

Diante desse problema e das possibilidades proporcionadas pela Visão Computacional, buscou-se desenvolver e avaliar um software experimental com o objetivo de bloquear automaticamente a sessão do usuário ao identificar sua ausência da estação de trabalho. A solução utiliza a própria webcam do computador e técnicas de detecção de presença humana, empregando o modelo de inteligência artificial YOLO26n, especializado em detecção de objetos.

## Desenvolvimento

Para o desenvolvimento do software foi utilizada a linguagem de programação Python, tendo como principais recursos as bibliotecas OpenCV, Ultralytics e PyTorch. O OpenCV foi utilizado para captura das imagens da webcam, manipulação e apresentação dos elementos gráficos. Para a detecção de pessoas foi utilizado o modelo pré-treinado YOLO26n, por meio da biblioteca Ultralytics, tendo o PyTorch como responsável pelo processamento da rede neural.

Inicialmente, buscou-se avaliar a capacidade do modelo de detectar a presença humana através das imagens capturadas pela webcam, que tivecem confiança ajustada a igual ou superior a 50%. Durante os primeiros testes, observou-se que apenas a detecção de pessoas não seria suficiente para atender ao objetivo do trabalho, uma vez que pessoas posicionadas ao fundo do ambiente também eram detectadas, mesmo sem ocupar a estação de trabalho.

Diante desse problema, utilizou-se a técnica de Região de Interesse (ROI), associada à filtragem geométrica das caixas delimitadoras (bounding boxes). Foram estabelecidos como critérios de validação que o centro da caixa delimitadora estivesse dentro da região de interesse e que sua área correspondesse a pelo menos 20% da área total da imagem.

Também foi implementado um temporizador de ausência de 10 segundos, buscando evitar que falhas momentâneas na detecção ou movimentos naturais do usuário provocassem bloqueios indevidos da estação de trabalho.

Considerando que o software poderá ser executado continuamente, buscou-se reduzir o consumo de recursos computacionais. Para isso, foi estabelecida uma resolução de inferência de 320 pixels, com processamento exclusivamente em CPU. Posteriormente, reduziu-se a frequência de inferência de aproximadamente 30 para 2 quadros por segundo (FPS), eliminando também a necessidade de utilização da interface gráfica durante a operação, sem comprometer a acuracia dos experimentos.

Para avaliar o software foram estabelecidos três cenários experimentais: presença de uma pessoa na estação de trabalho (M1), ausência de pessoas no ambiente (M2) e presença de uma pessoa ao fundo do ambiente, sem ocupar a estação de trabalho (M3). Foram realizados três experimentos para cada cenário, com duração de 30 segundos cada.

## Resultados

Nos nove experimentos realizados foram processados 7.042 quadros. A aplicação dos filtros geométricos permitiu aumentar a acurácia de 61,20% para 88,82%, a precisão de 37,93% para 73,93% e a especificidade de 49,16% para 91,05%. Também foi observada uma redução de 82,39% na quantidade de falsos positivos. Esses resultados foram obtidos principalmente na maior exclusão da presença de pessoas afastadas da maquina.

Por outro lado, observou-se uma redução do recall de 99,94% para 81,68%, demonstrando que os critérios estabelecidos para reduzir as detecções indevidas também descartaram algumas detecções legítimas. Nesse sentido, a utilização do temporizador de ausência mostrou-se importante para tolerar falhas momentâneas na detecção.

Com relação ao consumo de recursos computacionais, a execução do software a 2 FPS permitiu reduzir o consumo médio de CPU de 28,01% para 3,22%, representando uma redução de 88,52%. O consumo médio de memória RAM passou de 462,03 MiB para 430,43 MiB. A latência média de detecção passou de 14,49 para 21,43 milissegundos, mantendo-se adequada à frequência de inferência estabelecida.

Durante os testes exploratórios também foram identificadas algumas limitações do modelo, como a detecção de bonecas e fotografias como pessoas. Observou-se ainda que pessoas posicionadas ao fundo do ambiente apresentavam variações nos níveis de confiança da detecção quando os braços eram abertos, provavelmente quando isso ocorria o bounding boxes superava os 20% da imagem.

## Conclusões e trabalhos futuros

Os resultados obtidos demonstram a viabilidade da utilização da Visão Computacional como recurso complementar à Segurança da Informação, principalmente nos processos que dependem de ações humanas e que, com o passar do tempo, podem ser negligenciadas ou deixar de ser realizadas pelos usuários, como é o caso apresentado neste trabalho.

Observa-se a oportunidade de expandir o trabalho com a utilização do reconhecimento facial como mecanismo complementar de autenticação, associado, por exemplo, ao reconhecimento de impressões digitais. Nesse contexto, seria possível buscar uma melhor relação entre usabilidade e segurança da informação.

Algumas limitações identificadas durante os experimentos, como a detecção de bonecas, fotografias e pessoas distantes da estação de trabalho, evidenciam a necessidade de aprimoramento da solução. Para isso, sugere-se o refinamento do modelo YOLO26n através de fine-tuning, a utilização de técnicas mais precisas de delimitação dos objetos detectados e o aprimoramento dos parâmetros de filtragem, como a região de interesse (ROI), a área relativa das caixas delimitadoras e o limiar de confiança do modelo. Também seria oportuno avaliar técnicas de detecção de vivacidade humana.

Por fim, sugere-se a realização de experimentos em ambientes reais, considerando diferentes condições de luminosidade, modelos de webcams e computadores com diversas configurações de hardware. A realização de pesquisas com os usuários do sistema também poderá contribuir para avaliar sua aceitação e usabilidade. Esses estudos poderão auxiliar na evolução do protótipo para um produto mínimo viável (MVP), considerando os requisitos necessários para sua futura utilização em ambientes de produção.

## Referência

MAIA, Helton. [Deep Learning — Teoria e Prática, capítulo 4: Visão Computacional](https://heltonmaia.com/deeplearning/chapters/ch4/ch4.html).




