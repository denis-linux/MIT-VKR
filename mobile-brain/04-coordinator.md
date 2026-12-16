# Координатор — стратегический мозг

Сервер получает цель, проверяет существующий навык, разбивает оставшуюся задачу на DAG, выбирает исполнителей по компетенции и стоимости, собирает доказательства, проверяет и объединяет результаты. Независимые ветви запускаются одновременно, зависимые ждут входов. Простой запрос может идти напрямую к инструменту.

Аналогия с системным программированием: scheduler + worker pool + RPC + capability registry + workflow engine. Не обязательно один процесс на роль.

Регистрация: worker_id, role, model, tools, available_ram, backend, queue_depth, last_seen, temperature, permission_scope.
Task: task_id, parent_id, goal, input_refs, dependencies, expected_schema, deadline, max_tokens, allowed_tools, idempotency_key.
Result: task_id, status, output, evidence, uncertainty, elapsed_ms, tokens, bytes, skill_version.

Планирование: отсеять недоступные и некомпетентные узлы, оценить queue+transfer+execution+verification, выбрать допустимую конфигурацию. Использовать heartbeat, lease, retry с дедупликацией, checkpoint, cancellation, backpressure, HTTPS/mTLS или аутентифицированный RPC. Результат с побочными эффектами нельзя повторять без проверки идемпотентности.
