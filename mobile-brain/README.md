# Mobile Brain — мобильный распределённый интеллект (MDI)

Автор: Денис Коновалов. Начало направления: 16.12.2026.
Цель: создать распределённую систему искусственного интеллекта из мобильных телефонов, где каждый узел — специализированный NeuroProcessor, а главный сервер планирует, делегирует и интегрирует результаты.

```mermaid
flowchart TD
 U[Пользователь] --> C[Стратегический сервер]
 C --> D[Диспетчер DAG]
 D --> A[Телефон: исследователь]
 D --> B[Телефон: оптимизатор]
 D --> E[Телефон: программист]
 A --> V[Проверка и интеграция]
 B --> V
 E --> V
 V --> C
```

**Актуальное уточнение (18.12.2026):** схема выше — кластерный режим. Основной MVP теперь автономный телефон (local-first), координатор опционален. [Обзор AGI/ASI](09-agi-asi-experience-optimization.md).

## Документы
| Файл | Содержание |
|---|---|
| [CONCEPT.md](CONCEPT.md) | Полная концепция MDI |
| [DCI-origin.md](DCI-origin.md) | Исходная концепция из AGI |
| [01-transformer-basics.md](01-transformer-basics.md) | Transformer, CPU/GPU, prefill/decode |
| [02-parallelism.md](02-parallelism.md) | Способы распараллеливания и сравнение |
| [03-mobile-neuroprocessor.md](03-mobile-neuroprocessor.md) | Архитектура телефона-сотрудника |
| [04-coordinator.md](04-coordinator.md) | Сервер, DAG, RPC и планирование |
| [05-hardware.md](05-hardware.md) | CPU, GPU, NPU, RAM, сеть и энергия |
| [06-prior-art.md](06-prior-art.md) | Научные аналоги и готовые реализации |
| [07-experiments.md](07-experiments.md) | Проверяемые гипотезы и экспериментальный план |
| [08-roadmap.md](08-roadmap.md) | Последовательность развития |
| [09-agi-asi-experience-optimization.md](09-agi-asi-experience-optimization.md) | AU, HDI, CCS, HSI, DIC, RIO, AID и эксперимент CDL |
| [Итерация 002](iterations/2026-12-18-002-agi-asi-experience-optimization.md) | Переход к оптимизации решения на основе опыта |
| [iterations/2026-12-16-001-parallelism-foundations.md](iterations/2026-12-16-001-parallelism-foundations.md) | История перехода к изучению Transformer и параллелизма |

Связь с [историей ВКР](../research-journey/README.md), [опытом](../research-journey/EXPERIENCE.md), [AGI](https://github.com/denis-linux/AGI) и [NeuroProcessor](https://github.com/denis-linux/neuroprocessor).

Статус: документация и исследовательская гипотеза, не работающий физический кластер. Новые решения хранить в iterations/ отдельными датированными файлами; обновлять профильные документы, не удаляя исторические снимки. Разделять опыт, гипотезу и эксперимент.

## AEM — адаптивная память опыта
[Исследование и результаты](10-adaptive-experience-memory.md) · [Итерация 003](iterations/2026-12-18-003-vorontsov-adaptive-experience-memory.md) · [Пилот](../experiments/voron-memory/README.md).

## AEM v2
[Полная поэтапная архитектура](11-aem-v2-architecture.md) · [Итерация 004](iterations/2026-12-18-004-aem-v2-bounded-memory.md) · [C11-пилот](../experiments/aem-v2/README.md).

## Системные аналоги
[Reuse-first: готовые решения](12-reuse-first-system-architecture.md) · [Итерация 005](iterations/2026-12-18-005-reuse-first-system-architecture.md).
