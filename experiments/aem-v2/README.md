# AEM v2 — CPU C11 pilot
```sh
python3 -m pip install numpy==2.3.5 scikit-learn==1.8.0
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench.py --out reproduction.json
```
Компилятор C11 (cc/GCC). [aem.c](aem.c) — вычислительное ядро без сторонних библиотек; [bench.py](bench.py) — harness на Python/NumPy/sklearn, не часть runtime. Сборка shared library выполняется автоматически; results записываются без перезаписи. [results.json](results.json) — итоговый прогон; [results-first.json](results-first.json) — прогон перед добавлением API выбора по бюджету (начальная версия кода отличалась отсутствием этого API и теста). 

Две реализации с одинаковой семантикой: dense uint16 distance matrix и streaming 13*n bytes workspace. Выход — последовательность удалений; `aem_select_budget` выбирает dense/stream по лимиту внутренних heap allocations, код 3 если не помещается. Параметры фиксированы для Digits (64 uint8 с диапазоном 0..16). `aem_query` возвращает класс, расстояние и margin до следующего класса; предполагает, что сохранённые векторы проверены при записи. Тестируется на 3 seed с точным равенством результатов, toy brute-force, точная проверка query NumPy и workspace budget. 

Дополнительный эксперимент гейта показывает непрохождение предельного unknown false-accept на независимом тесте в некоторых seed. Автоматический запуск действий по similarity запрещён. Протоколы и метрики в JSON, все ошибки сохранены. Вычислительное ядро не является полным приложением Android; не измерялись peak RSS, энергия, реальная LLM, действия и база опыта. Метрики тайминга не сравнивать напрямую с batch-таймингами v1.

[Полная архитектура, результаты и roadmap](../../mobile-brain/11-aem-v2-architecture.md).
