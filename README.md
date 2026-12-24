# rag-project-hurov

Навчальний проєкт RAG-системи (Retrieval-Augmented Generation) з дисципліни
"Технології розробки гібридних систем штучного інтелекту" (ХНУРЕ, каф. ПІ, гр. ІПЗм-26-3, Гуров І. Г.).

## Сценарій використання

Асистент для пошуку та узагальнення наукових анотацій arXiv (категорія `cs.CL` - обчислювальна лінгвістика та обробка природної мови).
Користувач (студент або дослідник у галузі NLP) ставить запитання англійською або українською мовою через CLI, а система знаходить релевантні фрагменти анотацій, формує стислу відповідь із точними посиланнями на ідентифікатори чанків та відмовляється від відповіді за недостатності контексту.

## Обраний безкоштовний технологічний стек

- Мова програмування: Python 3.10+
- Векторне сховище: FAISS (`faiss-cpu`, індекс `IndexFlatIP` над L2-нормалізованими векторами)
- Розріджений пошук: BM25 (`rank-bm25`) + злиття Reciprocal Rank Fusion (`k = 60`)
- Модель ембедингів: `sentence-transformers/all-MiniLM-L6-v2` (384 виміри, локально на CPU)
- Модель генерації: Google AI Studio (Gemini Flash, безкоштовний рівень) або локально через Ollama (`qwen2.5:7b`)

## Структура репозиторію

- `src/ingestion/` - завантаження arXiv, очищення тексту та чанкування (ЛР 2)
- `src/embeddings/` - побудова векторного індексу FAISS та пошук top-k (ЛР 3)
- `src/retrieval/` - щільний, BM25 та гібридний RRF пошук (ЛР 4)
- `src/generation/` - шаблони промптів, клієнт LLM, валідатор контракту цитувань (ЛР 4)
- `src/evaluation/` - метрики Recall@k, поведінкові, метаморфні та prompt-injection тести (ЛР 3, ЛР 5)
- `src/cli.py` - єдиний інтерфейс командного рядка (ЛР 4)
- `config/settings.yaml` - конфігурація пайплайна
- `tests/` - шаблони наборів `eval-set` та `gold-set`, модульні тести контракту
- `notebooks/RAG_Labs_2_to_5_Colab.ipynb` - запуск ЛР 2-5 у браузері через Google Colab без локального встановлення
- `reports/lab-1/` ... `reports/lab-5/` - звітні матеріали та `data-card.md`

## Швидкий запуск через Google Colab (без встановлення на ПК)

1. Відкрийте `notebooks/RAG_Labs_2_to_5_Colab.ipynb` у Google Colab.
2. Завантажте архів репозиторію або клонуйте його URL.
3. Задайте змінну середовища `GEMINI_API_KEY` (безкоштовний ключ у Google AI Studio) для ЛР 4 і ЛР 5.
4. Запускайте комірки послідовно для отримання фактичних корпусів, індексу, метрик та скріншотів.

## Локальне встановлення

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Послідовність команд

```bash
python3 src/ingestion/download_arxiv.py --category cs.CL --max-docs 1000
python3 src/ingestion/clean_and_chunk.py
python3 src/embeddings/build_index.py
python3 src/embeddings/search_cli.py "retrieval augmented generation"
python3 src/cli.py "What methods reduce hallucinations in RAG?"
pytest tests/test_contract.py
```

## Теґи релізів

- `lab-1` - проєктування ПЗ та ініціалізація репозиторію
- `lab-2` - збір, очищення, чанкування та data card
- `lab-3` - векторні представлення та індекс FAISS
- `lab-4` - гібридний пошук, генерація та контракт цитувань
- `lab-5` - тестування якості, стійкості та безпеки RAG-системи
