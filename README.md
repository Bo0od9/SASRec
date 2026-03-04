# Воспроизведение SASRec

## О проекте
Данный репозиторий представляет собой PyTorch-реализацию модели [**SASRec**](https://arxiv.org/abs/1808.09781). В качестве архитектурной основы и структуры проекта используется шаблон [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template).

Для логирования и отслеживания экспериментов используется **Weights & Biases**:
* [W&B Dashboard](https://wandb.ai/bod9-hse-university/recsys_yambda/workspace?nw=nwuserbod9)

---

## Локальный запуск

Для того чтобы запустить проект локально:

```bash
# 1. Клонируйте репозиторий
git clone <URL_репозитория>
cd sasrec

# 2. Установите зависимости
pip install -r requirements.txt

# 3. Подготовьте датасет
python scripts/prepare_yambda_dataset.py

# 4. Запустите обучение 
python train_sasrec.py
```

---

## Описание проекта

### Датасет и подготовка данных
В проекте используется датасет [**Yambda**](https://huggingface.co/datasets/yandex/yambda). Пайплайн фильтрации данных реализован в скрипте `scripts/prepare_yambda_dataset.py` и состоит из следующих шагов:

1. Оставляются только айтемы, у которых в датасете есть эмбеддинги 
2. Оставляются только пользователи, у которых `uid % 200 == 0` для уменьшения размера выборки.
3. Оставляются только треки с `is_organic == 0` и `played_ratio_pct >= 50`
4. Данные разбиваются на `train`, `val` с помощью функции `sequential_split_train_val_test`.

### Реализованные модели
В проекте представлено две реализации модели **SASRec**:

1. **`src/model/sasrec_model.py`**
   Использует стандартный модуль PyTorch `nn.TransformerEncoderLayer` и `nn.TransformerEncoder`.
2. **`src/model/sasrec_paper_model.py`**
   Это реализация ближе к оригинальной статье. В ней не используется `nn.TransformerEncoderLayer` и `nn.TransformerEncoder`, а вместо этого реализованы кастомные блоки `SasRecBlock` и `PointWiseFeedForward`.

### Функция потерь
В проекте используется `Binary Cross Entropy` (`src/loss/sasrec_loss.py`) с negative sampling.

### Метрики ранжирования
Для оценки качества рекомендаций применяются метрики ранжирования аналогичные статье(`src/metrics/ranking_metrics.py`):
* **`HitRate@K`** — доля пользователей, для которых positive трек оказался в топ-K выдачи.
* **`DCG@K`** — метрика, учитывающая позицию целевого трека в топ-K. В данном пайплайне оценки метрика аналогична NDCG@K
