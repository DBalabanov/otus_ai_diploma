# RAG: поиск по базе знаний — отчёт о работе

## Харнесс проекта

Проект реализуется в агентской среде Pi с установленным расширением *pi-subagents*.
Разработка ведется в три роли:

- Лид (GPT-6.3 Astra) согласует требования и готовит спецификации по скиллу [https://www.skills.sh/lucasmeijer/lucas-skills/lplan](https://www.skills.sh/lucasmeijer/lucas-skills/lplan);
- Разработчик (DeepSeek V4.1 Flash) реализует их и пишет тесты;
- Ревьюер (MiMo V2.6 Flash) независимо проверяет спецификации и код;

Разработка проекта ведется по SDD (Spec Driven Development) по шаблону спецификации [https://github.com/github/spec-kit/blob/main/templates/spec-template.md](https://github.com/github/spec-kit/blob/main/templates/spec-template.md)

## Архитектура и технологический стек

- [Архитектура приложения](.aicontext/ARCHITECTURE.md) 
- [Дизайн системы](.aicontext/DESIGN.md) 

Для бэкенда выбран **Python 3.12, FastAPI и Uvicorn**,

Для веб-чата — **HTML, CSS и нативный JavaScript**. FastAPI будет обслуживать и API, и страницу чата.

 Приложение запускается в одном контейнере через **Docker Compose**.

Этапность разработки:

| Спецификация | Содержание |
| --- | --- |
| `001-foundation` | Каркас, конфигурация, Docker, CI |
| `002-chat-ui` | Пользовательский интерфейс |
| `003-llm` | Интеграция Ollama |
| `004-indexing` | Загрузка и индексация документов |
| `005-simple-rag` | Первый RAG-конвейер, API и журнал |
| `006-evaluation` | Автоматизация экспериментов |
| `007-bm25` | Первый улучшенный алгоритм поиска |
| `008+` | Последующие эксперименты по результатам измерений |
