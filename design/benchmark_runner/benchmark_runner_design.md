# Integração geo-eval-harness × pytorch-smt — desenho

Nov 17, 2026 · @Philipe Borba

> **Status:** estudo de desenho, ainda não implementado. Versão viva do documento: https://claude.ai/artifact/UNv6TwBD52nPi4WfTG3c92 (exportado em 18/11/2026).
>
> **Para a implementação:** seguir o `CLAUDE.md` do repositório — TDD, 100% de coverage no código novo, docstrings com exemplo YAML, página em `website/docs/`, exemplo em `conf/examples/`, dataclass em `config_definitions/` e entrada em `CHANGELOG.md` (`# Unreleased`). O desenho foi feito lendo o código (geo-eval-harness no commit `aa5c12c`, pytorch-smt em 16/11/2026); nada foi executado — começar pela seção "Pontos não verificados" e pelas etapas 1 e 2 do plano.

## Resumo

O benchmark vira um runner próprio do pytorch-smt, o `BenchmarkRunner` (`mode: run-benchmark`), que expande a matriz modelo × dataset × seed × fold em steps e os entrega ao `PipelineRunner` que já existe. Assim, agendamento nas GPUs, retomada e logs vêm prontos. Cada step roda uma avaliação com um de dois backends: `harness`, que usa os avaliadores do geo-eval-harness e torna o resultado comparável aos 150 modelos de referência, ou `native`, que usa o `train()` Lightning do pytorch-smt. O harness entra como dependência opcional fixada (`geo-eval-harness==0.5.0`). Do harness só se copia o que não vem no pip: três funções de ranking com um auxiliar, e uma versão simplificada da seleção de visões. A extração de um core comum aos três runners fica para uma segunda fase.

Baseado na leitura do código do harness no commit `aa5c12c` (17/11/2026) e do pytorch-smt no commit de 16/11/2026. Nada foi executado.

| Decisão | Escolha | Motivo |
| --- | --- | --- |
| Orquestração | `BenchmarkRunner` próprio que gera steps para o `PipelineRunner` | Reaproveita agendamento de GPU, DAG, retomada e logs sem refatorar nada |
| Unidade de trabalho | Um step por modelo × dataset × seed (× fold) | Granularidade de retomada e de agendamento |
| Avaliação | Backend `harness` ou `native`, escolhido por execução | O backend decide a comparabilidade, não o runner |
| Integração com o harness | Extra opcional `[benchmark]`, versão exata | Harness em Alpha (0.5.0); a API pode mudar |
| Seus modelos no harness | Wrapper `SmtBenchModel(BenchModel)` via `model.target` | Interface oficial de modelo externo; não exige fork |
| Datasets públicos (trilha A) | Step com a CLI `geo-eval-harness run` | Protocolo intacto: é isso que permite comparar com os 150 |
| Seus datasets (trilha B) | Step `pytorch-smt mode=benchmark-eval` + folds do `SpatialKFoldSplitter` | O registro de datasets do harness é fechado |
| Formato dos resultados | CSV de `EvaluationResult` nos dois backends e nas duas trilhas | Um único comparador |
| Ranking | `evaluma` + funções copiadas + Friedman/Nemenyi próprio | O gerador de ranking do harness não está no pacote |
| Core comum | Fase 2: extrair estado, subprocesso, agendamento e resumo | A duplicação já existe entre `ExperimentsRunner` e `PipelineRunner` |

## O harness treina no dataset de avaliação? E o checkpoint?

Sim: o harness treina, mas só no split de treino do dataset de benchmark, escolhe hiperparâmetros ou época no split de validação e reporta no split de teste. O que é treinado depende do modo:

| Modo | O que é treinado | Seleção (validação) | Teste |
| --- | --- | --- | --- |
| Classificação KNN-5 | Nada: índice KNN sobre embeddings do treino | — | Acurácia ou micro-mAP + IC por bootstrap + calibração |
| Classificação logística | Regressão logística sobre embeddings congelados | `C` escolhido no val; refit em treino+val (`refit_train_val`) | Idem |
| Segmentação, backbone congelado (padrão) | Só a cabeça (`linear`, `fpn`, `upernet`, `unet`…) | Época com maior mIoU macro no val | mIoU, fwIoU, P/R/F1, boundary IoU, IC |
| Segmentação com LoRA | Cabeça + adaptadores LoRA no backbone | Idem | Idem |
| Segmentação com `full_finetune` | Cabeça + todo o backbone | Idem | Idem |

A receita da segmentação é fixa: CrossEntropy com `ignore_index`, AdamW e cosine (`segmentation_task.py`). `evaluate_segmentation` recusa rodar sem split de validação. Os datasets GeoBench V1 aceitam partições de poucos rótulos (`partition`, por exemplo `0.01x_train`), úteis para o seu cenário de \~600 tiles rotulados.

### O que isso muda no checkpoint

O checkpoint não é "o modelo avaliado": é só a origem dos pesos do encoder. O decoder e as losses treinados no PIT IA são descartados, e o harness treina uma cabeça nova em cada dataset. Por isso, na configuração, a chave passa a se chamar `encoder_checkpoint`.

- **Congelado ou LoRA:** o checkpoint é a representação sob teste. Faz sentido.
- **Full fine-tune:** o checkpoint vira só uma inicialização. Mede quanto essa inicialização ajuda em relação a ImageNet, o que é outra pergunta.
- **Encoder supervisionado do PIT IA em EuroSAT ou LoveDA:** mede transferência para fora do domínio (outra resolução, outro sensor, outras classes). É provável que perca para GFMs. O número só é informativo se for comparado ao mesmo backbone com pesos ImageNet: isso mostra se o treino supervisionado no Brasil deixou a representação mais geral ou mais especializada.
- **Onde o checkpoint faz mais sentido:** (1) encoders auto-supervisionados, como o seu futuro modelo com Planet; (2) a trilha B, com os seus dados, comparando o seu encoder com encoders de terceiros.

Duas restrições práticas:

- **Bandas:** um encoder treinado em RGB ou RGB+IR só roda em datasets com essas bandas (`input.bands: [red, green, blue]`). O wrapper deve recusar combinações impossíveis já no construtor, usando o `BandSpec` de cada canal.
- **Normalização:** quem normaliza é o harness. Para manter a normalização do treino, o wrapper declara `expected_input_unit`, `pretrain_mean` e `pretrain_std`, e a execução usa `normalization: model`. Com `normalization: dataset`, o harness aplica z-score com as estatísticas de cada dataset. As duas formas são válidas, mas o ranking deles não mistura resultados de normalizações diferentes.

## Arquitetura

O `BenchmarkRunner` só planeja e consolida; quem executa é o `PipelineRunner`, e quem avalia é o backend escolhido para cada step.

![Arquitetura: duas trilhas, um formato de resultado](benchmark_runner_arquitetura.png)

Os steps da trilha A chamam a CLI do harness; os da trilha B chamam um modo novo do pytorch-smt, `benchmark-eval`, que avalia uma única combinação com o backend pedido. Como todos gravam linhas de `EvaluationResult`, o comparador trata os resultados das duas trilhas e os de referência do mesmo jeito. Os módulos novos ficam em `pytorch_segmentation_models_trainer/tools/benchmark/`: `benchmark_runner.py`, `matrix.py`, `eval_worker.py`, `bench_model.py`, `views.py`, `ranking.py`, `stats.py`, `inspect_layers.py`.

## BenchmarkRunner sobre o PipelineRunner

O `BenchmarkRunner` faz três coisas: expande a matriz de execuções, entrega ao `PipelineRunner` um step por combinação e, no fim, consolida os CSVs. Ele não executa avaliação nenhuma.

1. **Validar** o bloco `benchmark_runner` (dataclass em `config_definitions/benchmark_runner_config.py`) e conferir a versão do harness.
2. **Gerar folds** da trilha B com `SpatialKFoldSplitter.generate_and_save_folds`, uma vez e em processo, como o `ExperimentsRunner` já faz: mesma semente, mesmo split.
3. **Expandir a matriz** em `RunSpec(track, model, dataset, seed, fold, backend)`. Cada spec ganha um nome determinístico, como `A__smt_unet_r34_pitia__loveda__s0`, que é a chave de retomada do `PipelineRunner`.
4. **Escrever um YAML por step** em `<output_base_dir>/configs/`: um `RunConfig` do harness na trilha A, uma config Hydra do modo `benchmark-eval` na trilha B. Os YAMLs da trilha A passam por `validate_run_config` aqui, porque o preflight do `PipelineRunner` só valida steps Hydra.
5. **Executar:** montar a config do pipeline e chamar `PipelineRunner(cfg).run()` em processo.
6. **Consolidar:** ler os CSVs, rodar visões, ranking e testes, e gravar `summary.csv`, `ranking.csv` e o diagrama de diferença crítica.

Exemplo da config de pipeline gerada (os campos são os de `PipelineConfig` e `PipelineStep`; os valores de `vram_gb` são estimativas a medir):

```yaml
pipeline:
  output_base_dir: results/benchmark/pipeline
  on_error: continue            # uma avaliação que falha não para o benchmark
  resources:
    gpus:
      - {id: 0, vram_gb: 141}     # H200; um item por GPU, ids 0 a 7
      - {id: 1, vram_gb: 141}
  steps:
    - name: A__smt_unet_r34_pitia__loveda__s0
      command: [geo-eval-harness, run, --config, results/benchmark/configs/A__smt_unet_r34_pitia__loveda__s0.yaml]
      gpus: 1
      vram_gb: 24
    - name: B__smt_unet_r34_pitia__pitia_6cls__s0__f2
      config_dir: results/benchmark/configs
      config_name: B__smt_unet_r34_pitia__pitia_6cls__s0__f2   # mode: benchmark-eval
      gpus: 1
      vram_gb: 24
```

O `PipelineRunner` define `CUDA_VISIBLE_DEVICES` para cada step, então toda config gerada usa `runtime.device: "cuda:0"`. Com `vram_gb`, ele pode empacotar mais de uma avaliação pequena por H200.

### Backends

| Backend | Trilha | O que o step executa | Comparável com os 150? |
| --- | --- | --- | --- |
| `harness` | A | `geo-eval-harness run --config <yaml>`: protocolo, splits e CSV do harness | Sim, se a config coincidir com a das referências |
| `harness` | B | `benchmark-eval`: loaders do pytorch-smt + `evaluate_segmentation` ou `embed_split`/`evaluate_knn`/`evaluate_logistic` | Não há referência externa; compara entre os seus modelos |
| `native` | B | `benchmark-eval`: `train()` Lightning com o encoder do checkpoint e o decoder e as losses do pytorch-smt; o worker converte as métricas `test/*` em linhas `EvaluationResult` | Não |

O backend `native` nos datasets públicos exigiria que o pytorch-smt carregasse os datasets do harness; isso fica fora do escopo. Nos seus datasets, `harness` e `native` no mesmo fold respondem perguntas complementares: o quanto o encoder vale com uma cabeça padrão, e o quanto ele vale dentro do seu pipeline completo.

### O que é reaproveitado

| Peça existente | Papel no BenchmarkRunner |
| --- | --- |
| `PipelineRunner` | Executor: DAG, `_ResourcePool` de GPU, retomada por nome de step, log por step, `on_error` |
| `SpatialKFoldSplitter` | Folds espaciais da trilha B |
| `train()` | Backend `native`, chamado dentro do step `benchmark-eval`, que já é um subprocesso isolado |
| Padrão `config_definitions` + `ConfigStore` | `BenchmarkRunnerConfig` |
| Resumo com média ± desvio do `ExperimentsRunner` | Reescrito por ora no consolidador; vira peça do core na fase 2 |

O `ExperimentsRunner` em si não é chamado: seeds e folds viram eixos da matriz do `BenchmarkRunner`.

## Trilha A: benchmarks públicos (só chamadas de biblioteca)

Na trilha A, cada step é uma chamada à CLI do harness com um `RunConfig` gerado. Protocolo, splits e formato do CSV ficam todos com o harness; o pytorch-smt só gera configs, agenda e consolida.

| Etapa | Onde roda | Chamada do harness | Observação |
| --- | --- | --- | --- |
| Listar datasets e tarefa | `BenchmarkRunner`, em processo | `list_datasets()`, `get_dataset_task(name)` (`geo_eval_harness.datasets`) | Recusa nomes desconhecidos antes de gerar steps |
| Validar configs | `BenchmarkRunner`, em processo | `validate_run_config(dict)` (`geo_eval_harness.config.run`) | O dicionário vem de `OmegaConf.to_container(resolve=True)`; esquema estrito |
| Baixar dados | Um step de CPU por família de dataset (`gpus: 0`) | CLI `geo-eval-harness download <família> --datasets …` | Os steps de avaliação daquele dataset declaram `depends_on` nele; os dados ficam em `data/`, relativo a `benchmark_runner.data_root` |
| Avaliar | Um step por modelo × dataset × seed (`gpus: 1`) | CLI `geo-eval-harness run --config <yaml>` | Grava em `output.directory/models/<nome>.csv` |
| Retomar | Dois níveis | `output.resume: true` | O `PipelineRunner` pula steps concluídos; dentro de um step, o harness pula linhas com o mesmo `config_hash` |
| Custo computacional | Step opcional por modelo | CLI `profile` e `flops` | Usa a CLI porque não li a assinatura de `evaluate_profile` |

### Wrapper `SmtBenchModel`

O wrapper fica em `pytorch_segmentation_models_trainer/tools/benchmark/bench_model.py` e é apontado por `model.target`. O harness o constrói uma vez por dataset, passando `bands` (lista de `BandSpec`) e a estratégia de normalização.

```python
from geo_eval_harness.models.interface import BenchModel

class SmtBenchModel(BenchModel):
    def __init__(self, bands, *, encoder_checkpoint: str, model_config: str,
                 normalization: str = "bandspec_zscore", **kwargs):
        super().__init__(bands=bands, normalization=normalization, **kwargs)
        check_supported_bands(bands)              # recusa bandas que o encoder não conhece
        # atributo chamado "backbone": o probe remove o prefixo "backbone." dos nomes
        self.backbone = load_smt_encoder(model_config, encoder_checkpoint)
        for p in self.backbone.parameters():
            p.requires_grad = False

    def _forward_patch_features(self, images):    # (B, C, H, W) -> (B, K)
        stages = self.backbone(images)            # encoder do smp devolve lista de estágios
        return stages[-1].mean(dim=(2, 3))

    def enable_full_finetune(self):               # chamado pelo harness com full_finetune
        for p in self.backbone.parameters():
            p.requires_grad = True
```

- `load_smt_encoder` instancia `cfg.model` do pytorch-smt (o mesmo `instantiate` usado em `Model.get_model`), carrega o `state_dict` do checkpoint Lightning removendo o prefixo `model.` e devolve o `.encoder` do modelo.
- Na **classificação**, o harness usa a saída `(B, K)` de `_forward_patch_features`.
- Na **segmentação**, o `SegmentationProbe` registra hooks nos módulos listados em `segmentation.layers`. Ele percorre `named_modules()` do wrapper e remove o prefixo `backbone.`; por isso o encoder fica em `self.backbone`, e um encoder ResNet do smp expõe `layer4`, `layer3`, `layer2`, `layer1`, os mesmos nomes do preset `timm/resnet34` do harness. A cabeça FPN pede a camada mais profunda primeiro. Se um nome não existir, o erro do probe lista os nomes disponíveis.
- Para `normalization: model`, o wrapper declara os atributos de classe `expected_input_unit`, `pretrain_mean` e `pretrain_std`, com as estatísticas usadas no treino.
- Os modelos do próprio harness (por exemplo, `timm/resnet34`) entram na mesma lista só pelo `name`, sem `target`.

## Trilha B: seus datasets (funções de baixo nível)

Na trilha B, cada step roda o modo novo `benchmark-eval` (`eval_worker.py`), que avalia uma combinação modelo × dataset × seed × fold. Com o backend `harness`, o worker faz a orquestração fina que o harness faria em `run_dataset` e chama os avaliadores dele, então o protocolo é o mesmo da trilha A. Com o backend `native`, o worker chama o `train()` do pytorch-smt e converte as métricas para o mesmo formato. A tabela abaixo descreve o backend `harness`.

O motivo de não usar `main(cfg)`: `get_bench_dataset_class` só aceita nomes de `_REGISTRY_SPEC` e importa o módulo de forma relativa dentro de `geo_eval_harness.datasets`. Não há `target` para dataset. Já `evaluate_segmentation` recebe os loaders prontos, e `RunConfig.datasets` só valida nomes vazios ou repetidos, sem consultar o registro.

| Etapa | O que o pytorch-smt faz | Chamada do harness |
| --- | --- | --- |
| Splits | Instancia `train/val/test_dataset` pelo Hydra, **sem** `albumentations.Normalize`, devolvendo `{"image": float32 bruto, "mask": long}` | — |
| Metadados de banda | Calcula média, desvio, mínimo e máximo por banda **só no treino** (estendendo `tools/compute_dataset_stats.compute_stats`, que hoje dá só média e desvio) | `BandSpec(sensor, name, source_name, mean, std, min, max, wavelength_um)` |
| Loaders | Cria os `DataLoader` | `LoaderSplits(train, val, test)` |
| Modelo do pytorch-smt | Constrói `SmtBenchModel(bands, normalization=…)` direto | — |
| Modelo do catálogo do harness | — | `load_model_preset(ModelConfig(...), seed=)` + `build_model(preset, bands=…, normalization=NORMALIZATIONS[…])` |
| Configuração | Monta um `RunConfig` com `datasets: [<seu nome>]` | `validate_run_config` |
| Segmentação | — | `evaluate_segmentation(model, loaders, cfg, num_classes)` → `SegmentationOutcome` |
| Classificação | — | `embed_split` nos três splits → `FeatureSplit`/`FeatureSplits` → `evaluate_knn(...)` e `evaluate_logistic(splits, c_values, cfg)` |
| Registro | Preenche os metadados que `run_dataset` preencheria | `EvaluationResult(...).to_row()` + `segmentation_setup_columns(cfg.segmentation)` + `append_rows_atomic(path, rows)` |
| Retomada | Feita pelo PipelineRunner, por nome de step; o worker não precisa de hash próprio | (`resume_config_hash` existe, mas não validei o uso fora de `run_dataset`) |

Consequências do desenho:

- **Um formato só.** Como as linhas saem de `EvaluationResult`, os CSVs das duas trilhas e dos dois backends têm as mesmas colunas, e o comparador não precisa saber de onde veio cada linha. No backend `native`, o worker preenche os campos específicos do harness (faixa de `C`, `bootstrap` etc.) com valores neutros.
- **Tiles fixos no backend `harness`.** O harness avalia tile a tile, com `input.image_size`. A janela deslizante e a avaliação do mapa completo ficam no backend `native` ou no `tools/evaluation` do pytorch-smt.
- **Folds espaciais.** `evaluate_segmentation` exige um split de validação não vazio. O `SpatialKFoldSplitter` gera os folds uma vez, antes do pipeline, e cada fold vira um step com `fold` no nome; o dataset aparece no CSV como `<nome>__f<k>`.
- **Estatísticas só do treino.** Calculadas por fold, no treino daquele fold, que é a mesma regra do script do harness (`scripts/compute_band_statistics.py`).
- **Alternativa upstream.** Um dataset público brasileiro poderia virar uma subclasse de `BenchDataset` e ser contribuído ao harness, seguindo o guia `contribute_dataset.rst` deles. Para dados restritos, a trilha B é o caminho.

## Arquiteturas custom

Uma arquitetura custom completa é avaliada pelo backend `native`; o backend `harness` só avalia o encoder dela, porque descarta o decoder e treina uma cabeça própria.

| O que se quer testar | Backend | Trilha | O que precisa existir |
| --- | --- | --- | --- |
| Arquitetura completa (encoder + decoder + losses), por exemplo uma U-Net multi-ramo | `native` | B | Só a config Hydra do modelo, com `_target_` apontando para a classe; o `train()` a instancia como hoje (`Model.get_model`) |
| Encoder custom pré-treinado (SSL, por exemplo) contra os GFMs | `harness` | A e B | Um checkpoint e um wrapper `BenchModel` que exponha as features do encoder |
| Encoder custom sem pré-treino | `harness` com `full_finetune`, ou `native` | A e B / B | Com backbone congelado, um encoder aleatório não mede nada; é preciso ajustar o backbone inteiro |

No `native`, a arquitetura entra só pela config:

```yaml
models:
  - name: minha_arq_v1
    native_config: conf/models/minha_arq_v1.yaml   # nó model com _target_: meu_pacote.MinhaArq
    backends: [native]
```

No `harness`, se a classe segue o padrão do smp (`.encoder` devolvendo uma lista de estágios), o `SmtBenchModel` serve. Se não segue, um wrapper pequeno resolve, e o `target` aponta para ele:

```python
class MinhaArqBenchModel(BenchModel):
    def __init__(self, bands, *, encoder_checkpoint, model_config, **kw):
        super().__init__(bands=bands, **kw)
        modelo = load_smt_model(model_config, encoder_checkpoint)
        self.backbone = modelo.extrator          # o atributo que a classe tiver

    def _forward_patch_features(self, x):        # (B, C, H, W) -> (B, K)
        return self.backbone(x)[-1].mean(dim=(2, 3))
```

```yaml
  - name: minha_arq_v1_enc
    target: meu_pacote.bench.MinhaArqBenchModel
    kwargs: {encoder_checkpoint: /ckpt/minha_arq_v1.ckpt, model_config: conf/models/minha_arq_v1.yaml}
    segmentation_layers: [stage4, stage3, stage2, stage1]   # nomes vistos com o modo benchmark-layers
```

O modo `benchmark-layers` lista os módulos e as formas de saída para preencher `segmentation_layers`. Se um nome estiver errado, o erro do probe do harness também lista os nomes disponíveis.

Limitações:

- **Fusão com várias entradas.** O harness entrega um único tensor `(B, C, H, W)`, com as bandas descritas por `BandSpec`. O wrapper teria que separar os canais por sensor e alimentar cada ramo. Com resoluções diferentes entre ramos, não está claro se é possível encaixar sem reamostrar antes; precisa ser testado. No `native`, os datasets do pytorch-smt já resolvem isso.
- **Checkpoint antes do benchmark.** No `harness`, a arquitetura precisa ser treinada antes (com `train` ou o `ExperimentsRunner`), e o benchmark recebe o checkpoint. No `native`, o treino acontece dentro do próprio step.

Fluxo sugerido para uma arquitetura nova: primeiro o `native` nos folds dos seus datasets, para saber se ela funciona no problema; depois, se o encoder for o ponto forte, o `harness` para ver como ele se posiciona contra os 150 modelos de referência.

## Código copiado ou adaptado e atribuição

Nada de `src/geo_eval_harness` é copiado: tudo o que está no pacote entra por `import`. Só se copia o que fica fora do pacote do pip (`scripts/`, `results/`, `docs/`).

| Origem no harness (commit `aa5c12c`) | Destino no pytorch-smt | O que | Tipo |
| --- | --- | --- | --- |
| `scripts/regen_leaderboard.py`: `avg_rank`, `elo`, `improvability`, `_load_bench` e as constantes `METRIC_BOUNDS` e `DEFAULT_RANDOM_SEED` | `benchmark/ranking.py` | Agregações por rank médio, ELO com IC por bootstrap e improvability; o cálculo em si é feito pela biblioteca `evaluma`, que entra como dependência | Cópia quase literal |
| `scripts/regen_leaderboard.py`: `harmonize`, `select_view` | `benchmark/views.py` | Seleção de "visões" comparáveis (mesma tarefa, método, bandas e normalização; só modelos completos) | Adaptação: as originais têm regras específicas de modelos deles (TerraMind, pooling CLS, preferência por RGB); fica só a lógica geral |
| `tests/test_regen_leaderboard_smoke.py` | `tests/benchmark/test_ranking.py` | Teste de fumaça das funções copiadas | Adaptação |
| `results/models/*.csv` (150 arquivos) | Fora do repositório: checkout fixado no commit, apontado por `compare.reference_results` | Resultados de referência dos modelos publicados | Dados, não código |
| `docs/user/segmentation-layers.md`: script de descoberta de camadas | `benchmark/inspect_layers.py` (modo `benchmark-layers`) | Lista nomes e formas das camadas de um encoder do pytorch-smt para preencher `segmentation.layers` | Adaptação |
| `scripts/compute_band_statistics.py` | — | Referência da regra "estatísticas só do treino"; a implementação é a extensão do `compute_stats` do próprio pytorch-smt | Só referência |

### Atribuição

O pytorch-smt é GPL-2.0-or-later e o harness é MIT. Código MIT pode entrar num projeto GPL desde que o aviso de copyright e a licença MIT acompanhem o trecho. Não sou advogado; esta é a leitura usual da compatibilidade MIT → GPL.

1. Cabeçalho em cada arquivo copiado ou adaptado:

```python
# Adapted from geo-eval-harness (https://github.com/torchgeo/geo-eval-harness),
# scripts/regen_leaderboard.py at commit aa5c12ccc3195c9a2f2b174b509cbc044d298a5d.
# Copyright (c) 2025-2026 geo-eval-harness Contributors. Licensed under the MIT License;
# see LICENSES/geo-eval-harness-MIT.txt.
# Modifications Copyright (c) 2026 Philipe Borba, distributed under GPL-2.0-or-later.
```

2. O texto integral da licença MIT deles em `LICENSES/geo-eval-harness-MIT.txt`.
3. Uma entrada em `THIRD_PARTY_NOTICES.md` listando os arquivos derivados e o commit de origem.
4. Na documentação do modo `benchmark`, o pedido para citar o harness, usando a entrada de citação do README deles, sempre que os resultados forem publicados.

## Configuração Hydra

Um único arquivo descreve modelos, as duas trilhas, os backends, os recursos e a comparação. O bloco `run` é repassado quase sem mudança ao `RunConfig` do harness; `resources` e `on_error` são repassados ao `PipelineRunner`. O resto é esquema do pytorch-smt, definido em `config_definitions/benchmark_runner_config.py`.

```yaml
# conf/benchmark/pitia_vs_gfms.yaml
mode: run-benchmark
benchmark_runner:
  harness_version: "0.5.0"            # conferido contra geo_eval_harness.__version__
  data_root: /data/geo-eval-harness   # diretório que contém data/
  output_base_dir: results/benchmark
  seeds: [0, 1, 2]
  resume: true
  overwrite: null                     # ou lista de nomes de step

  pipeline:                           # repassado ao PipelineRunner
    on_error: continue
    resources:
      gpus: [{id: 0, vram_gb: 141}, {id: 1, vram_gb: 141}]   # ... até id 7
    default_vram_gb: 24               # estimativa por step; ajuste após medir

  models:
    - name: smt_unet_r34_pitia_enc
      target: pytorch_segmentation_models_trainer.tools.benchmark.SmtBenchModel
      kwargs:
        encoder_checkpoint: /ckpt/pitia_unet_r34.ckpt
        model_config: /ckpt/pitia_unet_r34.yaml
      segmentation_layers: [layer4, layer3, layer2, layer1]
      native_config: /ckpt/pitia_unet_r34.yaml   # só para o backend native
    - name: timm/resnet34              # preset do harness (ImageNet, mesmo backbone)

  run:                                 # comum aos steps harness -> RunConfig
    input: {bands: [red, green, blue], normalization: dataset, image_size: 224}
    segmentation: {head: upernet, epochs: 10, ignore_index: 255}
    runtime: {device: "cuda:0", batch_size: 32, workers: 8}

  public:                              # trilha A, sempre backend harness
    datasets: [loveda, m-eurosat]

  private:                             # trilha B
    - name: pitia_6cls
      task: segmentation
      num_classes: 6
      backends: [harness, native]
      bands:
        - {name: red,   sensor: planet, wavelength_um: 0.65}
        - {name: green, sensor: planet, wavelength_um: 0.56}
        - {name: blue,  sensor: planet, wavelength_um: 0.49}
      kfold:                           # mesmo esquema do experiments_runner.kfold
        input_csv_path: /data/pitia/windows.csv
        save_fold_csvs_dir: folds
      dataset: ${pitia.dataset_raw}    # nó Hydra do smt, sem Normalize

  compare:
    reference_results: /opt/geo-eval-harness@aa5c12c/results/models
    views:
      - {task: segmentation, method: seg-upernet, bands: rgb, normalization: bandspec_zscore}
    aggregations: [avg_rank, elo, improvability]
    tests: [friedman_nemenyi]
```

Como o runner usa este arquivo:

1. Valida o bloco `benchmark_runner` pela dataclass e confere `harness_version`.
2. Gera os folds de cada dataset privado com `kfold`, reaproveitando os CSVs se já existirem.
3. Expande `models` × (`public.datasets` + datasets privados × folds) × `seeds` × `backends` em steps, escreve um YAML por step e valida os da trilha A com `validate_run_config`.
4. Gera a config do pipeline (steps de download, steps de avaliação, `resources`) e chama `PipelineRunner(cfg).run()`.
5. Roda o consolidador sobre os CSVs gerados e, se configurado, os de referência.

O esquema do harness é estrito: tipos errados ou chaves desconhecidas falham na validação. Nos 150 CSVs de referência, `seg-upernet` é o método de segmentação mais frequente (7.616 linhas), seguido de `seg-unet` (3.076); e existe referência para `resnet34` com pesos ImageNet, o que permite comparar o encoder do PIT IA com o mesmo backbone sem rodar o baseline de novo.

## Comparação e estatística

O comparador lê os CSVs das duas trilhas e, opcionalmente, os de referência, e só compara linhas com a mesma identidade de protocolo. A agregação entre datasets usa `evaluma`, como no ranking deles, e o teste de significância é Friedman + Nemenyi, implementado no pytorch-smt.

1. **Carregar** os CSVs (`pandas.read_csv`; o formato é o de `EvaluationResult`).
2. **Montar visões** (`views.py`, adaptado de `select_view`): filtrar por tarefa, `method`, `bands`, `normalization`, `image_size` e `epochs`. Só entram modelos com resultado em todos os datasets da visão; os demais são listados como excluídos.
3. **Agregar seeds:** média por modelo × dataset antes de qualquer teste, para não tratar seeds como datasets independentes (pseudo-replicação).
4. **Rankear** com as funções copiadas: rank médio, ELO com IC de 95% por bootstrap e improvability.
5. **Testar:** Friedman sobre a matriz modelo × dataset (`scipy.stats.friedmanchisquare`) e, se rejeitado, Nemenyi com diferença crítica implementada à mão, para não adicionar dependência.
6. **Por dataset:** reportar os IC de bootstrap que o harness já grava (`ci_lower`, `ci_upper`, calculados sobre as matrizes de confusão por `bootstrap_miou`).
7. **Saída:** CSV consolidado + tabela de ranking + diagrama de diferença crítica.

Dois limites dos dados de referência:

- **Poucas seeds.** Em `resnet50.csv`, 235 das 378 linhas têm seed 0, 73 têm seed 1 e 70 têm seed 2. A comparação com referências será quase sempre com uma seed só.
- **Identidade de protocolo.** Uma linha sua só é comparável a uma de referência se dataset, método, bandas, normalização, tamanho de imagem e épocas coincidirem. O `config_hash` deles captura isso, mas o seu modelo terá hash próprio; o comparador casa pelas colunas.

Os resultados da trilha B não têm referência externa: lá a comparação é só entre os modelos que você rodar, com os mesmos passos 2 a 7.

## Dependências, versões e testes

O harness entra só por um extra opcional, com import tardio, para que quem não usa o benchmark não receba as dependências pesadas dele.

```toml
[project.optional-dependencies]
benchmark = [
  "geo-eval-harness==0.5.0",
  "evaluma>=0.3",        # no harness está só no extra dev, usado pelo ranking
]
benchmark-lora = ["pytorch_segmentation_models_trainer[benchmark]", "peft>=0.21"]
```

| Ponto de atrito | Situação | Ação |
| --- | --- | --- |
| `transformers` | Harness exige `>=5.14`; o extra `transformers` do smt pede `>=4.30` | Testar `custom_models/huggingface_models.py` na 5.x antes de fechar o extra |
| `peft` | Harness pede `>=0.21` para LoRA; smt pede `>=0.6` | Subir o mínimo do smt para `>=0.21` |
| `torchgeo` | Harness fixa `>=0.10.1,<0.11` | O smt não usa torchgeo; sem conflito direto |
| `faissknn` | `[cuda]` em Linux x86\_64, `[cpu]` nos demais | Nada a fazer; vem do harness |
| `torch` | Harness exige `>=2.6` | Conferir com a imagem Docker do smt |
| Python | Ambos `>=3.12` no `pyproject.toml` | Corrigir `REQUIRES_PYTHON = ">=3.6.0"` no `setup.py` do smt |

Regras de código:

- `import geo_eval_harness` só dentro de `pytorch_segmentation_models_trainer/benchmark/`. Sem o extra, o modo `benchmark` falha com uma mensagem que diz qual comando instalar.
- Na entrada do modo, comparar `geo_eval_harness.__version__` com `benchmark.harness_version` e recusar divergência.

Testes de contrato (os quatro primeiros rodam no CI, sem GPU e sem baixar dados):

1. Os YAMLs de exemplo em `conf/benchmark/` passam por `validate_run_config` depois da conversão.
2. `SmtBenchModel` com pesos aleatórios: `_forward_patch_features` devolve `(B, K)`, e `SegmentationProbe` encontra todas as camadas configuradas.
3. Trilha B ponta a ponta com um dataset sintético de poucos tiles, 1 época, cabeça `linear`, CPU, gravando um CSV com as colunas de `EvaluationResult`.
4. Ranking com um CSV pequeno fixo, adaptado do `test_regen_leaderboard_smoke.py` deles.
5. Um teste marcado como lento, que baixa o dataset, roda `rcf` em `m-eurosat` na CPU pela trilha A (o README deles mostra esse comando).

## Core comum (fase 2)

Com o `BenchmarkRunner` funcionando, haverá três runners com a mesma mecânica, e aí vale extrair um core pequeno, só de infraestrutura. A duplicação já existe hoje: `_resolve_overwrite`, `_state_path`, `_load_state` e `_save_state` estão escritos duas vezes, no `ExperimentsRunner` e no `PipelineRunner`, mudando só o tipo da chave (`run_idx` inteiro contra nome de step).

| Camada | ExperimentsRunner | PipelineRunner | BenchmarkRunner | Vai para o core? |
| --- | --- | --- | --- | --- |
| Estado, retomada, `overwrite` | `runner_state.json` | `pipeline_state.json` | Herda do pipeline | Sim, como `RunStateStore` genérico no tipo da chave |
| Isolamento por subprocesso | `spawn` + JSON de resultado | `subprocess.run` + log | Herda do pipeline | Sim, como `run_isolated(fn, cfg, output_dir)` |
| Agendamento de GPU | Serial | `_ResourcePool` | Herda do pipeline | Sim, movendo o `_ResourcePool` |
| Resumo incremental (média ± desvio, `group_by`) | `summary.csv` | — | Consolidador | Sim, como `SummaryWriter` |
| Unidade de trabalho | `train()` | Comando qualquer | Avaliação por backend | Não |
| Eixos da matriz | seed × fold × episódio | DAG | modelo × dataset × seed × fold × backend | Não |
| Pós-processamento | Execução representativa, melhor checkpoint | — | Ranking + Friedman/Nemenyi | Não |

Regras para extrair sem quebrar nada:

- **Composição, não herança.** Os três runners usam as peças do core; nenhum herda de outro.
- **Formato de estado intocado.** Os nomes `runner_state.json` e `pipeline_state.json` e o conteúdo deles continuam iguais, para não quebrar a retomada de experimentos em andamento.
- **Os testes atuais são o critério.** `test_experiments_runner.py`, `test_experiments_runner_episodes.py`, `test_pipeline_runner.py` e `test_optuna_runner.py` precisam passar sem alteração.
- **Uma peça por vez.** Primeiro o `RunStateStore`, que é a duplicação comprovada; depois `SummaryWriter`, `run_isolated` e `ResourcePool`.

O core fica para depois do `BenchmarkRunner` porque, com três usos reais, a abstração sai do que eles de fato compartilham. Feito antes, ela seria desenhada com dois exemplos e uma hipótese, e o risco de mexer no `ExperimentsRunner`, que está em uso, se misturaria com o trabalho novo.

## Plano de implementação

Cada etapa termina num critério verificável, e as etapas 1 e 2 decidem se o resto vale a pena.

| Etapa | Entrega | Critério de pronto |
| --- | --- | --- |
| 1. Ambiente | venv com smt + `geo-eval-harness==0.5.0` + `evaluma` | `pip` resolve sem conflito; testes atuais do smt passam, inclusive os de `huggingface_models` |
| 2. Wrapper | `SmtBenchModel`, `load_smt_encoder`, modo `benchmark-layers` | Testes de contrato 1 e 2 passam com um encoder ResNet-34 do smp |
| 3. BenchmarkRunner, trilha A | `mode: run-benchmark`, expansão da matriz, geração de steps, chamada ao `PipelineRunner` | `rcf` e o encoder do PIT IA rodam em `m-eurosat` em duas GPUs ao mesmo tempo; relançar a config não repete steps concluídos |
| 4. Trilha B, backend `harness` | `mode: benchmark-eval`, adaptador de dataset, estatísticas por fold, folds do `SpatialKFoldSplitter` | Teste 3 passa; uma amostra do PIT IA com 5 folds gera linhas no mesmo formato da trilha A |
| 5. Backend `native` | Worker chamando `train()` e convertendo `test/*` em `EvaluationResult` | O mesmo fold roda nos dois backends e os dois aparecem no consolidado |
| 6. Comparação | `views.py`, `ranking.py`, `stats.py`, checkout fixado das referências | Encoder do PIT IA aparece ranqueado contra `resnet34` ImageNet numa visão de segmentação |
| 7. Documentação e licença | `LICENSES/`, `THIRD_PARTY_NOTICES.md`, página do modo, exemplos YAML | Cabeçalhos de atribuição em todos os arquivos derivados |
| 8. Core comum (fase 2) | `tools/runner_core/` com `RunStateStore`, depois as outras peças | Testes dos três runners passam sem alteração; arquivos de estado idênticos |

## Pontos não verificados

Tudo acima vem da leitura do código; estes pontos precisam ser confirmados rodando o código antes de serem tratados como fatos.

- [ ] Se `huggingface_models.py` do smt funciona com `transformers>=5.14`.
- [ ] Se `load_model_preset` + `build_model` funcionam fora de `run_dataset` para os presets do harness na trilha B (vi as assinaturas, não executei).
- [ ] Se o encoder ResNet do smp, guardado em `self.backbone`, expõe de fato `layer1` a `layer4` em `named_modules()`.
- [ ] Se as funções de ranking copiadas dependem de colunas criadas por `harmonize` além de `model`, `dataset`, `metric` e `score`.
- [ ] As assinaturas de `evaluate_profile` e `load_results` (a trilha A usa a CLI para perfil por isso).
- [ ] Se os encoders `timm` e `terratorch` do smt (`TimmEncoderWithSMPDecoder`, `terratorch_models.py`) precisam de um `load_smt_encoder` específico; o desenho assume o atributo `.encoder` do smp.
- [ ] Se o `PipelineRunner` aceita a config gerada em memória ou se o `BenchmarkRunner` precisa gravá-la em disco e lançá-lo como `mode: run-pipeline`.
- [ ] O custo de inicialização de um processo por step (import do harness, carga do dataset). Se pesar, agrupar vários datasets por step.
- [ ] Quanto o `OptunaRunner` depende de detalhes internos do `ExperimentsRunner`, o que afeta a extração do core.
- [ ] Se o CSV do harness aceita as linhas do backend `native` com os campos específicos preenchidos com valores neutros sem quebrar o comparador.

## Fontes

- [geo-eval-harness no GitHub](https://github.com/torchgeo/geo-eval-harness), commit `aa5c12ccc3195c9a2f2b174b509cbc044d298a5d`: `src/geo_eval_harness/main.py`, `segmentation_task.py`, `segmentation_probe.py`, `config/run.py`, `config/schema.py`, `config/presets.py`, `datasets/base.py`, `datasets/loading.py`, `results.py`, `scripts/regen_leaderboard.py`, `docs/user/eval_own_model.rst`, `docs/user/segmentation-layers.md`, `pyproject.toml`, `results/models/`.
- [pytorch\_segmentation\_models\_trainer no GitHub](https://github.com/phborba/pytorch_segmentation_models_trainer), commit de 16/11/2026: `main.py`, `model_loader/model.py`, `dataset_loader/dataset.py`, `tools/compute_dataset_stats.py`, `custom_models/timm_models.py`, `requirements.txt`, `setup.py`, `pyproject.toml`, `LICENSE`, tools/experiments\_runner/experiments\_runner.py, tools/experiments\_runner/pipeline\_runner.py, config\_definitions/pipeline\_config.py, config\_definitions/experiments\_runner\_config.py, utils/spatial\_kfold.py.
