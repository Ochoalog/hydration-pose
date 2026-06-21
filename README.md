# Protocolo Experimental

## Execucao dos detectores

Baseline COCO:

```powershell
.\venv\Scripts\python.exe src\hydration_detector_baseline.py --source 0
```

Fine-tuned:

```powershell
.\venv\Scripts\python.exe src\hydration_detector_finetuned.py --source 0
```

Para videos gravados, substitua `--source 0` pelo caminho do video. Para execucao sem janela:

```powershell
.\venv\Scripts\python.exe src\hydration_detector_baseline.py --source video.mp4 --no-show
.\venv\Scripts\python.exe src\hydration_detector_finetuned.py --source video.mp4 --no-show
```

Os logs padrao sao:

- `logs/baseline.csv`
- `logs/finetuned.csv`

## Cenários

Execute os dois modelos sobre o mesmo video ou sessao para cada combinacao:

- recipiente: garrafa PET, garrafa termica, squeeze, copo
- orientacao: vertical, inclinada, horizontal
- oclusao: sem oclusao, parcialmente ocluida
- iluminacao: boa, media, baixa

Use nomes de log especificos por cenario quando necessario:

```powershell
.\venv\Scripts\python.exe src\hydration_detector_baseline.py --source pet_vertical_boa.mp4 --no-show --log logs/baseline_pet_vertical_boa.csv
.\venv\Scripts\python.exe src\hydration_detector_finetuned.py --source pet_vertical_boa.mp4 --no-show --log logs/finetuned_pet_vertical_boa.csv
```

## Relatorios

```powershell
.\venv\Scripts\python.exe src\generate_experiment_report.py
```

Saidas:

- `reports/experiment_summary.txt`
- `reports/fps_comparison.png`
- `reports/confidence_comparison.png`
- `reports/detection_comparison.png`
- `reports/temporal_detections.png`

## Pose e estado de hidratacao

A pose e extraida com MediaPipe Holistic. O YOLO e usado apenas para deteccao de objetos.

A maquina de estados usa a distancia `boca -> garrafa` como criterio principal e valida a mao segurando o recipiente com `punho -> garrafa`.

Estados:

- `Monitoring`
- `Bottle Approaching Face`
- `Drinking`
- `Drink Event Registered`

## Metricas supervisionadas

Precision, Recall, F1, mAP50 e mAP50-95 exigem ground truth anotado em formato YOLO.
Com um `dataset.yaml` contendo `val`, execute:

```powershell
.\venv\Scripts\python.exe src\evaluate_yolo_models.py --data dataset.yaml
```

Saida:

- `reports/detection_metrics.txt`

## Observacoes de reprodutibilidade

A logica de hidratacao fica centralizada em `src/hydration_core.py`.
`src/hydration_detector_baseline.py` e `src/hydration_detector_finetuned.py` diferem apenas no peso usado pelo detector de objetos.
