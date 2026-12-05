# SentinelCV

### EM DESENVOLVIMENTO DO TEXTO /////////

## Introdução: Apresentação clara do problema abordado e da aplicação desenvolvida.
● Desenvolvimento / Técnicas Utilizadas: Descrição detalhada das técnicas, algoritmos e
métodos utilizados para resolver o problema.
● Resultados: Apresentação dos resultados obtidos, incluindo métricas de desempenho,
análise crítica e conclusões.





Protótipo da disciplina Visão Computacional (PPGTI3007) para detectar pessoas diante de uma estação de trabalho.

## Execução

Com o ambiente virtual existente e as dependências já disponíveis, execute na raiz do projeto:

```bash
.venv/bin/python main.py
```

Pressione **Q** para sair. A câmera é liberada também em caso de erro. O modelo `yolo26n.pt` deve estar disponível localmente; se não estiver, a Ultralytics pode tentar baixá-lo na primeira execução. Os pesos `*.pt` são ignorados pelo Git. Nenhum quadro é salvo ou enviado pela aplicação.

O detector usa o modelo pré-treinado no COCO, classe `person` (0), CPU, tamanho de inferência 320 e confiança mínima 0,50. A inferência recebe o quadro original; as caixas são exibidas em suas coordenadas originais. A latência mede a chamada ao modelo, incluindo seu pré e pós-processamento; o FPS é calculado pela média dos intervalos dos últimos 30 quadros processados. Os parâmetros do detector podem ser alterados no construtor de `Detector`.

## Testes

```bash
.venv/bin/python -m pytest -q
```

Os testes simulam o modelo e não precisam de câmera nem de download de pesos.

## Referência

MAIA, Helton. [Deep Learning — Teoria e Prática, capítulo 4: Visão Computacional](https://heltonmaia.com/deeplearning/chapters/ch4/ch4.html). Exemplos de YOLO26n pré-treinado no COCO, inferência em quadros OpenCV e formatos `xyxy`, `xywh` e `xywhn`.

## Experimentos de desempenho

Para coletar métricas, execute, por exemplo:

```bash
.venv/bin/python main.py --benchmark --duration 60 --scenario sala-vazia
.venv/bin/python main.py --benchmark --duration 60 --scenario pessoa-presente
```

A duração é em segundos e vale para a coleta após cinco segundos de aquecimento. O experimento encerra automaticamente após um quadro completo atingir a duração; Q encerra antes e exporta os dados parciais. Cada execução produz um CSV e um JSON com nomes exclusivos em `results/`. Use identificadores de cenário sem dados pessoais. O JSON registra o motivo do encerramento e os parâmetros e versões do ambiente.

O tempo de processamento de cada quadro inclui captura, inferência, desenho, exibição e espera da tecla. O FPS instantâneo é o inverso desse tempo; o FPS médio é o número de amostras dividido pelo tempo decorrido entre o início do primeiro e o fim do último quadro coletado. A duração efetiva pode ultrapassar a solicitada pelo tempo do último quadro. O percentil 95 usa interpolação linear e o desvio padrão é populacional. A confiança média considera a maior confiança de cada quadro com presença; quadros sem detecção têm confiança vazia no CSV. Caso não haja amostras, estatísticas indefinidas aparecem como `null` no JSON.

## Filtragem geométrica

Por padrão, uma pessoa é considerada válida quando sua caixa ocupa pelo menos 20% do quadro e seu centro está dentro da ROI normalizada `(0.15, 0.20, 0.85, 1.00)`, incluindo as bordas. A ROI é desenhada em azul, as caixas válidas em verde e as descartadas em cinza. A área é uma proporção da imagem, não uma estimativa de distância física.

```bash
.venv/bin/python main.py --min-area 0.20 --roi 0.15 0.20 0.85 1.00
.venv/bin/python main.py --no-roi
.venv/bin/python main.py --benchmark --duration 30 --scenario filtrado
.venv/bin/python main.py --benchmark --duration 30 --scenario baseline --no-roi
```

`--no-roi` desativa os dois critérios geométricos; o detector continua restrito à classe pessoa. O JSON registra os parâmetros e as taxas de presença bruta e válida. No CSV, `detalhes_deteccoes` é uma lista JSON, na ordem das detecções, com coordenadas normalizadas `xywhn` (centro, largura, altura), área relativa, confiança e lista de motivos de descarte. As estatísticas anteriores de presença e confiança continuam se referindo às detecções brutas. Uma lista vazia de motivos indica detecção válida. Experimentos anteriores não são alterados.

## Controle de presença simulado

O temporizador começa na primeira inferência sem presença válida, inclusive durante o aquecimento do benchmark. Após 10 segundos contínuos (configuráveis com `--absence-time`), a aplicação registra `BLOQUEIO SIMULADO` e permanece nesse estado até a tecla **R** reinicializar o controlador. A tecla **Q** encerra a aplicação. Uma detecção descartada não reinicia o temporizador, e falhas são tratadas como erros. Nenhum bloqueio real é executado.

```bash
.venv/bin/python main.py --absence-time 10
.venv/bin/python main.py --benchmark --duration 30 --scenario teste-presenca --absence-time 10
```

Nos novos CSVs, `solicitacao_bloqueio` indica o quadro do evento e `instante_solicitacao_s` registra o instante em segundos desde o início do benchmark, inclusive durante o aquecimento. O instante permanece disponível nos quadros posteriores até a reinicialização. O tempo de ausência para de crescer na solicitação. O benchmark continua após o bloqueio simulado.

## Bloqueio de sessão

Por padrão, o bloqueio permanece simulado:

```bash
.venv/bin/python main.py --absence-time 10
```

Para habilitar explicitamente uma solicitação real na sessão gráfica que executa a aplicação:

```bash
.venv/bin/python main.py --lock-enabled --absence-time 10
```

Após o limite, a aplicação executa `loginctl lock-session`, consulta `LockedHint` da mesma sessão e libera a câmera antes de encerrar. Um retorno bem-sucedido indica que a solicitação foi aceita; a consulta imediata pode não confirmar que a tela efetivamente bloqueou. Inicie a aplicação novamente depois de desbloquear a sessão. Em caso de falha de captura ou inferência, é feita uma única solicitação preventiva; em simulação, ela também é simulada. `--lock-enabled` não pode ser usado com `--benchmark`. Os eventos operacionais são gravados em `logs/sentinelcv.log`.

Valide primeiro em modo simulado, incluindo o retorno antes do prazo. Para validar o modo real, execute-o de um terminal da própria sessão gráfica e afaste-se até o limite; confira se a tela realmente bloqueou e se a câmera foi liberada. A aceitação do comando ou `LockedHint` isoladamente não substitui essa verificação funcional.

Referência técnica: [documentação oficial do loginctl](https://www.freedesktop.org/software/systemd/man/latest/loginctl.html).

### Configuração e interface

O arquivo `config.yaml` na raiz reúne os parâmetros da câmera, inferência, ROI,
temporizador, segurança, benchmark e logs. Para usar outro arquivo, execute
`.venv/bin/python main.py --config caminho/config.yaml`. As opções informadas na
linha de comando prevalecem sobre o YAML. O bloqueio real exige explicitamente
`--lock-enabled`, mesmo que o YAML contenha `security.lock_enabled: true`; ele
não pode ser combinado com `--benchmark`. A política `security.fail_safe`
controla a solicitação preventiva em falhas de captura ou inferência.

O benchmark usa por padrão 5 segundos de aquecimento e 30 segundos de coleta;
os novos resumos JSON incluem a configuração efetiva. Os arquivos existentes
não são alterados. A janela apresenta vídeo e indicadores separados. Use **Q**
para sair, **H** para alternar a ajuda e **R** para reiniciar o controlador no
modo simulado, inclusive durante benchmark. Não há desbloqueio automático.

### Execução contínua e medição de recursos

`--headless` remove a janela e a renderização; encerre com Ctrl+C. A câmera
continua ativa e seus indicadores físicos continuam sob controle do equipamento.
`--inference-fps` limita o início das inferências usando relógio monotônico;
uma thread de captura descarta quadros antigos. `--cpu-threads` ajusta as
threads do PyTorch. Os padrões, configuráveis em `runtime`, mantêm a execução
anterior (sem limite, janela ativa e threads padrão do PyTorch).

`--resource-benchmark` mede o processo com psutil e grava novos arquivos CSV e
JSON em `results/`. A coleta padrão é de uma amostra por segundo, incluindo a
inicialização; sem `--benchmark`, encerra após `--duration` segundos depois da
abertura da câmera. CPU do processo pode ultrapassar 100%; a CPU normalizada é
esse valor dividido pelo número de CPUs lógicas, não a utilização global da
máquina. FPS e latência no resumo são médias das amostras periódicas. A variação
de RSS é a diferença entre a última e a primeira amostra. O monitoramento também
consome recursos e suas medições não são resultados científicos por si só.

O relógio de ausência é monotônico e não conta quadros. Contudo, mudanças de
presença só são observadas nas inferências: a detecção do retorno ou a solicitação
de bloqueio podem atrasar até a próxima inferência, acrescida da latência de
captura e processamento. Uma frequência menor reduz a resolução temporal e
pode deixar eventos breves sem detecção. Tanto `--benchmark` quanto
`--resource-benchmark` são incompatíveis com `--lock-enabled`.
