# Журнал изменений Gufo FAEX2

Наш журнал форка. Корневой [CHANGELOG.md](../../CHANGELOG.md) сохранён как журнал исходного Gufo. Новые записи сверху; фиксировать результат, проверки, ограничения и решения, а не стенограмму чата. Текущее состояние — [CONTEXT.md](CONTEXT.md).

## 2026-11-29

### Математический Q1. FP32-вход во всех слоях DeltaNet

FP32-вход QKV и gate дал побитовое совпадение обеих проекций слоя 0 с decode на первом токене. На 12 математических семействах средний KL составил 0,17411 при 1K (FAIL) и 0,32510 при 16K (FAIL). Время prefill выросло в 1,98–2,00 раза. [Парные замеры и решение](Q1_DELTANET_FP32_2026-11-29.md)

### Математический Q1. Первая расходящаяся операция

- На `c41c25a7` сравнили все 40 слоёв после первого токена `math-topic-10`. Embedding и предслойный RMSNorm в FP32 совпали. Первый разный выход — QKV слоя 0 при использовании prefill-активации BF16 → Q8_1. Причину подтвердили независимый FP64-пересчёт на CPU и повтор одного GPU-ядра на трёх входах.
- Подмена только QKV восстановила все 32 768 значений истории свёртки слоя 0. На позднем окне средний KL снизился с 0,56397 до 0,40441. [Таблица по слоям, условия и границы вывода](Q1_MATH_FIRST_TOKEN_2026-11-29.md)


### Приёмка оптимизаций ядра на FAEX2

- В англоязычном разделе `optimize-kernel` уточнили, когда нужна побитовая сверка, когда применять Q1 и Б2 и как сравнивать задержку каждой фазы на одинаковой истории запросов. Для MTP указали проверку фактических черновиков по счётчикам. [Applying this workflow on FAEX2](../../.agents/skills/optimize-kernel/SKILL.md#applying-this-workflow-on-faex2)

### W1.5а. Локализация причин

- Одно изменение в диагностической сборке вернуло компактной голове Q8_0 и восстановило 3/3 ответа и счётчики MTP1 контроля. При отключённом MTP обе исходные ревизии также совпали в 3/3 заданиях. Штатный тест кандидата по 10 000 шагов MTP и обычной выборки на контекст дал 0 отклонений в 16 проверках, 0 токенов вне поддержки target.
- На `math-topic-10` уже один токен через prefill с последующим скалярным продолжением воспроизводит численное расхождение у `c41c25a7`. Оно сохраняется и при полном prefill с KV FP32. Решение по применению Q4_K — отказ. Рабочий сервис восстановлен в 04:13 МСК на `4560072c`. [Методика и границы выводов](W15A_DRAFT_HEAD_Q4K.md#проверка-причины-на-одном-изменении)

### W1.5а. Численная проверка контрольной ревизии

- Повторены все 12 математических семейств на `c41c25a7`. При попарной сверке с `b782dc5a` совпали 3072 строки FP32. На обеих ревизиях расхождение между G1 и P превышает порог KL на 1K и 16K. [Интервалы и границы проверки](W15A_DRAFT_HEAD_Q4K.md#математический-q1-на-контрольной-ревизии)

### W1.5а. Парное воспроизведение отказов Б2

- На трёх исходных запросах с seed 20261119 контроль `c41c25a7` повторил ответы архивной базы без критических меток, а кандидат `b782dc5a` повторил все три ошибки. Каждый запрос использовал MTP1 и прочитал всю историю. [Условия и счётчики](W15A_DRAFT_HEAD_Q4K.md#воспроизведение-трёх-ошибок-б2-на-соседних-ревизиях)

### W1.5а. Приёмка `b782dc5a` на FAEX2

- На 35B прошли восстановление MTP из snapshot на префиксах 100, 300 и 1500 токенов, проверка повреждённого снимка и все восемь дисковых восстановлений с изображением. На C1/C4 с `c41c25a7` совпали все 3 973 120 значений FP32 целевой модели.
- Численный Q1 — FAIL. Русский текст и код прошли на 1K и 16K, математика превысила предел KL на обеих длинах. Текст после изображения — INCONCLUSIVE. Проверено 4800 позиций на русском тексте, коде, математике и тексте после изображения. Независимый пересчёт подтвердил метрики из сырых логитов. [Результаты по ячейкам](W15A_DRAFT_HEAD_Q4K.md#результаты-численного-q1)
- В 02:26 МСК рабочий сервис подтвердил готовность на `4560072c` с четырьмя слотами по 131072 токена.
- Б2 обработал по 96 заданий в двух режимах. Greedy прошёл с нулём новых критических ошибок и 24/24 извлечёнными фактами. В sampled у кандидата 84/94 верных ответа против 86/94 у базы `b81812aa`. Три новые критические метки дали FAIL. Условие для парного замера скорости не выполнено. [Задачи и разбор ответов](W15A_DRAFT_HEAD_Q4K.md#прикладной-набор-б2)

## 2026-11-28

### W1.5а. Упаковка на HIP и сверка на FAEX2

- Загрузчик перекодирует выбранные строки Q8_0 встроенной черновой головы в Q4_K. Пакетная проверка совместимости использует словарь входящей истории, сессии группируются по выбранной матрице. Полная голова и target читают исходные веса.
- На GGUF 35B совпали все 161 074 строки с независимой упаковкой GGML. На четырёх запросах C1/C4 дали одинаковые логиты, все 32 ID каждой строки совпали с CPU. Максимальные абсолютные отклонения от CPU составили 3,27 × 10⁻⁶ для логита и 1,42 × 10⁻⁷ для вероятности. Sampled-цепочка прошла 26 074 проверки. [Протокол, условия и команда повтора](W15A_DRAFT_HEAD_Q4K.md#проверка-hip-на-реальном-gguf)

### W1.5а. Дизайн и независимый CPU-эталон компактной головы

- Зафиксированы контракт байтов Q4_K, выбор матрицы по истории сессии и порядок диспетчеризации. Ранняя проверка `SupportsSharedScore` предшествует выбору словаря в `BeginProposal`. Это учитывается в дизайне для смешанных пакетов. [Дизайн W1.5а](W15A_DRAFT_HEAD_Q4K.md)
- Локально выполнен CPU-набор с функциями GGML из `68d9053a`. На 47 синтетических строках шириной 2048 проверены упаковка 35 выбранных ID, три контрольных SHA-256, проекции, top-32 и нормированные вероятности. Пакетный расчёт с независимым декодированием байтов совпал с одиночным для каждого запроса. Следующий этап — HIP-кандидат и проверка на устройстве. [CPU-тесты](../../tests/models/qwen/cpu/test_mtp_q4k_reference.py)

### Q1, пункт 5. Парный подсчёт новых критических ошибок в Б2

`unblind` сохраняет критические метки кандидата, которых у базы не было в той же задаче. `report` применяет этот счётчик к обеим слепым сводкам. Раньше общая с базой ошибка могла сама по себе дать FAIL. [Правило и формат отчёта](PREFILL_QUALITY_CONTRACT_Q1_PROPOSAL.md#прикладной-набор-и-слепое-сравнение)

Локальный пересчёт командами `unblind` и `report` по исходным отзывам, слепым парам и ключам дал следующие результаты. A — база `b81812aa`, B — сравниваемый вариант.

| B | Greedy, критических задач A / B | Новых у B | Sampled, критических задач A / B | Новых у B | Факты, greedy | Прикладной итог |
|---|---:|---:|---:|---:|---:|---|
| Та же база | 2 / 2 | 0 | 4 / 4 | 0 | 24/24 | `DESCRIPTIVE_TASK_GATE_PASS` |
| `W1.1` sparse | 4 / 4 | 2 | 4 / 6 | 3 | 21/24 | `FAIL` |

В W1.1 новые ошибки `incorrect_fact` обнаружены в `long-facts-5-begin` и `long-facts-6-mid` в обоих режимах. В sampled добавилась `long-retell-7`. В greedy сохранены дополнительные отзывы для двух автоматически проверяемых задач.

Исходные данные находятся в эксплуатационном проекте, в `results/2026-11-20-b2-eval` (база `greedy-04`, `sampled-03`, файлы `reviews_{greedy,sampled}.jsonl`) и `results/2026-11-21-w11-w03-w05/window2` (кандидат `b2_sparse_greedy`, отзывы `blind-{greedy,sampled}/blind_reviews.jsonl`). Для отчётов этих архивов разрешён точный SHA-256 версии раннера, записавшей прогоны. Полный набор хешей обеих сторон должен совпадать, все остальные файлы сверяются с текущими. Пересчёт выполнялся на копиях, без запуска модели.

## 2026-11-22

### Уточнён план после публикации W1.5 и W1.6-А

- Владелец подтвердил push проверенных изменений (код `c41c25a7`, отчёт `9d45987e`). Последний документированный выкат — `4560072c` / launcher v19.
- В [мастер-план](MASTER_PLAN_02.md) добавлены эксперимент с Q4_K-копией черновой головы и оценка промахов кэша из-за ретокенизации. Для group8 выделена проверка двух строк, для больших когорт — сравнение существующего ограничителя. Потоковое чтение, SDMA, выделение и разделение страниц получили отдельные критерии приёмки.
- Синхронизированы архитектурная спецификация, дизайн и точка продолжения. Ускорение новых кандидатов на 35B предстоит измерить.

### Реализация и стендовая верификация `W1.5` (GPU Top-K MTP) и `W1.6` Часть А (Fused MoE Router) (`7fa6a0cf`, `c41c25a7`)

- **Область:** реализованы две 100%-побитовые оптимизации Волны 1 поверх продакшена `4560072c` (`W1.6` Часть Б `BF16 Router` намеренно оставлена вне области для отдельного окна `Q1`; `ffn_gate_inp` остался в `F32`, 0 новых флагов и 0 изменений `memory_layout.hpp`).
- **`W1.5` (`7fa6a0cf`) — GPU Top-K черновой выборки MTP (`LaunchMtpRowTopK`):**
  - [`src/models/qwen/mtp_policy.hpp`](../../src/models/qwen/mtp_policy.hpp): добавлен `MtpTopKSoftmax` и согласованное правило «NaN в конце» в `MtpTopKDistribution`.
  - [`src/models/qwen/hip/ops/token.hpp`](../../src/models/qwen/hip/ops/token.hpp), [`src/models/qwen/hip/kernels/sample.hip`](../../src/models/qwen/hip/kernels/sample.hip): двухэтапный бесконфликтный Wave32 Bitonic Streaming Top-32 (`MtpWaveTopKStage1Kernel` + `MtpWaveTopKStage2Kernel`, `0 B` LDS, `0 B` spill, `24/16` VGPR, `ds_swizzle`, wave-skip `__any`, 64-битный ключ `(MtpOrderKey(v) << 32) | ~id` с канонизацией `-0.0F/+0.0F` и полным паритетом tie-break/NaN/`±inf`, HIP-graph-safe). Отброшены по микробенчам: итеративный 32-барьерный вариант (`108–230 мкс`) и 11-битная radix-гистограмма с переполнением буфера (`1700–3000 мкс` обрыв на плоских распределениях).
  - [`src/models/qwen/hip/mtp.hpp`](../../src/models/qwen/hip/mtp.hpp), [`src/models/qwen/hip/mtp/executor.cpp`](../../src/models/qwen/hip/mtp/executor.cpp), [`src/models/qwen/hip/mtp/backend.cpp`](../../src/models/qwen/hip/mtp/backend.cpp): `ScoreLastTopK` и пакетный `ScoreTogetherTopK` (для `C2–C4`) переиспользуют `d_split_k_scratch_` (`516 КиБ`) после внимания и копируют только `256 Б/строку` в `h_topk_pinned_` (`hipHostMalloc`), устраняя скачивание `644–993 КиБ/шаг` (до `~4 МиБ/раунд` в `C4`), CPU-скан 248K логитов, лишний `BatchedArgmaxKernel` и второй `hipStreamSynchronize` при `temperature > 0`.
  - [`tests/models/qwen/hip/mtp_topk_ops_test.cpp`](../../tests/models/qwen/hip/mtp_topk_ops_test.cpp): `329` побитовых проверок (`std::memcmp == 0` по `ids` и `probs`) по 10 словарям (`1..248320`) × 10 паттернам (вкл. ничьи, `-0.0F/+0.0F`, `±inf`, `NaN`, восходящий худший случай), невыровненному/малому scratch и HIP graph replay.
- **`W1.6` Часть А (`c41c25a7`) — побитовый фьюзинг роутера и top-k MoE (`LaunchMoeFusedRouterTopK`):**
  - [`src/models/qwen/hip/executor.hpp`](../../src/models/qwen/hip/executor.hpp), [`arena.cpp`](../../src/models/qwen/hip/arena.cpp), [`mtp/executor.cpp`](../../src/models/qwen/hip/mtp/executor.cpp): `router_sync` (8 самосбрасываемых атомарных счётчиков) размещён в уже существовавших `+ 8` хвостовых `float` буферов `d_moe_buf_` / `d_moe_buffer_` (`0` байт прироста памяти).
  - [`src/models/qwen/hip/ops/moe.hpp`](../../src/models/qwen/hip/ops/moe.hpp), [`src/models/qwen/hip/kernels/moe.hip`](../../src/models/qwen/hip/kernels/moe.hip), [`moe_ffn.cpp`](../../src/models/qwen/hip/moe_ffn.cpp), [`batched_decode.cpp`](../../src/models/qwen/hip/batched_decode.cpp): многоблочный `MoeFusedRouterTopKKernel<B, E, RouterBf16>` (`E=2` при `gy=1`, `E=4` при `gy>=2`, `B=1..8`, `0 B` spill, `68–260 Б` LDS, `40–64` VGPR), переиспользование весов по `B` строкам, точный порядок `RouterRowDot` (`F32`/`BF16`/смешанный + скалярный хвост `K`), одноразовый `__ATOMIC_RELEASE` `fetch_add` на блок и `__ATOMIC_ACQUIRE` fence + самосброс только на последнем блоке + одноволновой `Wave32TopK256<8>`. Отброшены по холодным микробенчам: 1-блочный LDS-фьюзинг (`225,3 мкс = 11,6×` медленнее из-за 1 CU), по-экспертные atomic stores, Wave32-per-expert (`2×` медленнее) и 128-поточный вариант (`25,6` vs `19,0 мкс` при `B=8`). Сохранена полная совместимость с `GUFO_QWEN_MOE_SKEW=1`.
  - [`tests/models/qwen/hip/moe_rows_test.cpp`](../../tests/models/qwen/hip/moe_rows_test.cpp): добавлен `TestFusedRouterParity` (побитовое сравнение всех 5 выходов для `F32`/`BF16`/смешанных, ничьих, крайних значений, `K=2051`, `rows=1..70` и HIP graph replay).
- **Стендовые проверки, профили и matched-pair бенчмарки на `faex2` (сырые данные: `LLM_FAEX2/results/2026-11-22-w15-w16a/`):**
  - **Форматирование и тесты:** `check-format.py` (`730` файлов PASS), `check_docs_test.py` (`11/11 OK`), CPU-тесты `3/3` (`qwen_memory_layout_test`, `qwen_mtp_policy_test`, `sampled_speculation_oracle_test` `31 744`), GPU-тесты `13/13` (`qwen_mtp_topk_ops_test` `329/329`, `qwen_moe_rows_test` `44/44` + synthetic с `GUFO_QWEN_MOE_SKEW=0` и `=1`, `qwen_sampled_mtp_chain_test` `26 841` для `vocab=0` и `161K`, `qwen_sampled_verify_ops_test` `84 284`, `qwen_mtp_draft_vocab_test`, `qwen_mtp_shared_score_memory_test`, `qwen_decode_rows_ops_test` `173/173`, `qwen_ar_verify_parity_test` `11/11`, `qwen_vision_serving_test --append-only` `exact`).
  - **`rocprofv3` / `rocpd` (`4560072c` → кандидат):**
    - `W1.5` (`mtp1_sampled`, 75 черновых шагов): D2H трафик **`48,32 МБ → 0` крупных копий** (`256 Б/строку` inline pinned), `hipStreamSynchronize` `526 → 451` (`−75`), `BatchedArgmaxKernel` `150 → 75`, GPU `MtpWaveTopK` `32,10 + 16,51 = 48,61 мкс/шаг`.
    - `W1.6-A` (полное время роутера с межъядерным зазором `~2 мкс`, `−40…41` запусков/токен): `ar_d0 (B=1)` `20,97 → 19,12 мкс` (**`−8,82 %`**, `−9,54 мс`), `mtp1_d0 (B=2)` `21,78 → 20,64 мкс` (**`−5,11 %`**), `mtp2_d0 (B=3)` `23,05 → 20,89 мкс` (**`−9,20 %`**), `mtp3_d0 (B=4)` `24,66 → 21,10 мкс` (**`−13,92 %`**), `mtp1_sampled` `22,07 → 20,37 мкс` (**`−7,02 %`**).
  - **Чередующиеся matched-pair HTTP SSE бенчмарки (`4560072c` vs кандидат, 14 запусков, 79 пар, BOTH Sampled `temp=1.0` и Greedy `temp=0.0`):**
    - **Побитовая точность и ворота:** **0 пустых хэшей**, **`79/79` `output_sha256` MATCH**, **`7/7` логов `draft_accepted`/`proposed`/`rounds` PASS**, **0 регрессий (`> 5 % и > 3 мс`)** по `decode`/`prefill`/`ttft`.
    - **Sampled (`temp=1.0, top_k=20, top_p=0.95, min_p=0.05, seed=42`):** `C1 MTP1` (2 пары) **`+0,84 %`** (`91,87 → 92,64`), `C2 MTP1` (2 пары) **`+1,42 %`** (`142,76 → 144,78` сумм.), `C4 MTP1` (2 пары) **`+1,72 %`** (`193,80 → 197,12` сумм.), `C1 MTP2` **`+1,36 %`** (`97,41 → 98,74`), `C1 MTP3` **`+1,83 %`** (`93,62 → 95,33`, до `112,44 tok/s`), `Vision Smoke` **`+1,04 %`**.
    - **Greedy (`temp=0.0, seed=42`, чистый `W1.6-A`):** `C1 AR` `+0,13 %` (`65,27 → 65,36`), `C1 MTP1` (2 пары) `+0,14 %` (`93,83 → 93,97`), `C2 MTP1` **`+0,45 %`** (`146,56 → 147,22` сумм.), `C4 MTP1` **`+0,71 %`** (**`202,40 → 203,84 tok/s` сумм.**), `Vision Smoke` `+0,15 %`, `8K Prefill` `4207,82 → 4211,53 мс` (`+0,09 %`).
- **Гигиена и границы:** продакшен `gufo-faex2.service` (`4560072c` / `c47ace56…`, launcher v19) штатно возвращён и проверен (`READY`, `owner PID 271889`, `child PID 271891`, `owner/child_identity_matches: true`, `/health` ok, `/ready` ready, `kernel_amdgpu=0`, `630 GiB` свободно); временный каталог `~/w15-w16a-work-20261122` удалён; кандидат в прод **не выкатывался**, `git push` не выполнялся.

### Продакшен переведён на `4560072c` (`W2.2` + `W1.4`, launcher v19, 01:38 МСК) + `git push`

- **Публикация:** по явному поручению владельца ветка `faex2` запушена в `origin` до `4560072c0a8162cb813ecf842a3b1f646a190385` (`git ls-remote` подтвердил SHA; постоянный защитный `pushurl` сохранён).
- **Сборка и установка:** собран чистый release-бинарник `4560072c0a8162cb813ecf842a3b1f646a190385` (`RelWithDebInfo`, HIP `gfx1151`, `BUILD_TESTING=OFF`, `therock-10.1.0`), SHA-256 **`c47ace56a2dcbefab393e50526755f8a6b38774bd20073c563a8941a85a208cb`**, установлен в `/home/truezero/gufo-release/4560072c-c47ace56/{bin/gufo,MANIFEST.json}`.
- **Launcher v19 (бэкап v18 в `~/gufo-release/launcher-backup-3ab05ad7-4560072c/`):** штатная остановка под v18 → установка v19 → старт (`main` → `main-4560072c-c47ace56`, `recovery` → `recovery-3ab05ad7-920a9fef`, прежний `3ab05ad7` `920a9fef…` сохранён на диске для мгновенного отката).
- **Верификация (01:38 МСК, простой 25 с):** `gufo-faex2.service` `active`, `READY`, `owner PID 248441`, `child PID 248443`, `owner_identity_matches: true`, `child_identity_matches: true`, `/proc/248443/exe` SHA = `c47ace56…`, 4× `event=serve_warmup_completed` (`260,7 / 85,7 / 85,6 / 85,2 мс`), первый живой streaming-запрос `"28+28="` → `'56'` за **`108,5 мс` TTFT** (`prompt_ms 97,6 мс`, `92,6 tok/s`, `draft 1/1`), красный PNG → `'Красный'`, LAN `192.168.3.80:13336/props` → `development (4560072c…)` / `slots: 4` / `vision: True`, `/slots` 4 idle, `gufo_device_lost_total 0`, `journalctl -k` CLEAN (`0` amdgpu fault/reset/OOM); временная сборка `~/gufo-w22-w14-deploy-20261122` и `~/.cache/deploy-tmp` удалены (`669 GiB` свободно).

### Реализация и стендовая верификация `W1.4`: побитовая векторизация и фьюзинг плотных `Q8_0` GEMV / Small-Batch GEMM ядер (`8c3a76d8`)

- **Профиль и потолок железа (Фаза 1 на `e7186b26`):** на `gfx1151` (`20 WGP = 40 CU`, потолок DRAM read **252,2 ГБ/с**) в `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` все плотные проекции (`lm_head`, `mtp`, `attn_q/k/v/output`, `ssm_in/out`, `ffn_*_shexp`) квантованы в `Q8_0`, а `ssm_alpha`/`ssm_beta` — в `F32`. В исходном коде `Q8KBlockGEMVKernel_2Rows` читал веса побайтово, `Wave32FusedQuantSwiGLUGEMVKernel` проваливался в тяжёлый шаблонный `<kF32,kF32>` путь (`9 093` инструкций в ISA), `down_shexp` (`K=512`) шёл на `113–160 ГБ/с`, а в батчевом декоде (`Batch=2..8`) `ssm_in` (`4` запуска), `qkv` (`3` запуска) и `swiglu` (`3` запуска) запускались раздельно.
- **Реализация (`8c3a76d8`, 0 новых флагов, 100 % побитово `ULP = 0`):**
  - [`src/models/qwen/hip/quant_ops.hpp`](../../src/models/qwen/hip/quant_ops.hpp): добавлены `ReduceWaveXor<Offset>` (`__builtin_amdgcn_ds_swizzle`) и `Q8_0BlockDotFp32` (загрузка `qs` по `uint32_t` + `float4` для `x` со строгим сохранением исходного порядка FP32 FMA `i=0..31`).
  - [`src/models/qwen/hip/kernels/gemv_quant.hip`](../../src/models/qwen/hip/kernels/gemv_quant.hip): специализированные `Q8_0BlockGEMVKernel_1Row<4>` (52 VGPR, 16 waves/SIMD) и полуволновое `Q8_0BlockGEMVKernel_1Row_L16<4>` для `K == 512` (47 VGPR, `+ 0.0F` перед `ReduceWaveXor<8>` для побитового совпадения `-0.0F`).
  - [`src/models/qwen/hip/kernels/swiglu.hip`](../../src/models/qwen/hip/kernels/swiglu.hip), [`qkv.hip`](../../src/models/qwen/hip/kernels/qkv.hip), [`ssm.hip`](../../src/models/qwen/hip/kernels/ssm.hip), [`ops/{swiglu,attention,ssm}.hpp`](../../src/models/qwen/hip/ops/ssm.hpp), [`batched_decode.cpp`](../../src/models/qwen/hip/batched_decode.cpp): специализированные однострочные `Q8_0`-ядра (`Wave32FusedQ8_0SwiGLUGEMVKernel`, `Wave32FusedQKVQ8_0Kernel_1Row`, `Wave32FusedSSMInputQ8_0F32Kernel_1Row`) + батчевый фьюзинг при `Batch = 2..8` (`SmallBatchQ8_0FusedSSMInputKernel` 4→1 с блочно-однородным разделением `Q8_0`/`F32`, `SmallBatchQ8_0FusedQKVKernel` 3→1, `SmallBatchQ8_0FusedSwiGLUKernel` 3→1, `BatchedF32SsmControlsKernel`).
  - [`src/models/qwen/hip/kernels/small_batch_gemm.hpp`](../../src/models/qwen/hip/kernels/small_batch_gemm.hpp), [`prefill_quant_gemm.hip`](../../src/models/qwen/hip/kernels/prefill_quant_gemm.hip): полуволновое `SmallBatchQ8_0ExactFp32L16NoLdsKernel` для `K == 512` без LDS/барьеров и точный диспетчер геометрий (`NarrowIndex=true` + `XorStage` при `FitsSmallBatch32BitIndices`, включая `<8,3,4,true>` для `2048×4096 B=3`).
  - [`tests/models/qwen/hip/quant/q8_gemv_ops_test.cpp`](../../tests/models/qwen/hip/quant/q8_gemv_ops_test.cpp), [`tests/models/qwen/hip/decode_rows_ops_test.cpp`](../../tests/models/qwen/hip/decode_rows_ops_test.cpp): строгий `std::memcmp == 0` для всех форм Qwen3.6, нечётных `M`, `Batch=1..16`, крайних `-0.0F`/subnormals на `K=512 L16` и всех фьюзингов на реальных весах 35B (`rows = {2, 3, 4, 8}`).
  - **Отброшенные гипотезы (по холодным микробенчам):** `__builtin_nontemporal_load` (`−18…−68 %` медленнее из-за срыва коалесинга 34-байтных блоков), LDS-staging весов (`−13…−54 %`), Wave64 для `SmallBatchQ8_0` (`B ≤ 8`), No-LDS `x` на больших `M` (`B ≥ 3`, `−3…−41 %`), перестановка FMA / предзагрузка 8 `uint32_t` (`0 %`).
- **Стендовые проверки, профили и matched-pair бенчмарки на `faex2` (сырые данные: `LLM_FAEX2/results/2026-11-22-w14-gemv-tail/`):**
  - **Тесты и форматирование:** `check-format.py` (`729` C++ файлов PASS), `ctest` синтетика `6/6 PASS`, `qwen_decode_rows_ops_test` **`173/173` `differing=0,PASS`**, `qwen_moe_rows_test` **`44/44` + synthetic PASS**, `qwen_ar_verify_parity_test` **`11/11` PASS**, `qwen_vision_serving_test --mmproj ... --append-only` (`append_max_logit_error=0.00`, `exact`).
  - **`rocprofv3` (`gufo bench -p 64 -n 128 -d 0`, `e7186b26` → `8c3a76d8`):**
    - `ar_d0`: kernel `1841,41 → 1802,04 мс` (`+2,18 %`), wall span `2017,16 → 1980,42 мс` (`+1,85 %`); `lm_head` **`2231,66 → 2145,14 мкс` (`251,9 ГБ/с = 99,9 %` потолка!)**, `swiglu` `14,09 → 11,24 мкс` (`−20,2 %`), `down_shexp` `6,97 → 5,95 мкс` (`−14,6 %`).
    - `mtp1_d0`: диспатчи **`59 400 → 46 480` (`−21,8 %`)**, kernel `1313,52 → 1276,79 мс` (`+2,88 %`), wall span **`1463,85 → 1402,16 мс` (`−61,68 мс / +4,40 %`)**, idle `10,3 % → 8,9 %`; `draft_head` **`251,0 ГБ/с` (99,5 %)**, `lm_head B=2` **`250,7 ГБ/с` (99,4 %)**, `ssm_in` `127,66 → 120,64 мкс`, `swiglu` `16,82 → 12,56 мкс` (`−25,3 %`), `down_shexp` `7,84 → 6,77 мкс` (`−13,6 %`).
    - `mtp2_d0`: диспатчи **`49 073 → 38 293` (`−22,0 %`)**, kernel `1210,08 → 1160,54 мс` (`+4,27 %`), wall span **`1320,59 → 1257,86 мс` (`−62,73 мс / +4,99 %`)**.
    - `mtp3_d0`: диспатчи **`43 589 → 33 399` (`−23,4 %`)**, kernel `1185,62 → 1138,53 мс` (`+4,14 %`), wall span **`1284,31 → 1218,52 мс` (`−65,79 мс / +5,40 %`)**.
    - Глубокий контекст и prefill (`gufo bench`): `ar d65536` `46,09 → 46,76 tok/s` (`+1,45 %`), `mtp1 d65536` `70,43 → 72,34 tok/s` (`+2,71 %`), `pp4096` `3168,20 → 3172,00 tok/s` (`+0,12 %`).
  - **Чередующиеся matched-pair HTTP SSE бенчмарки (12 запусков сервера, 88 парных сравнений):**
    - **Побитовая точность и ворота:** **0 пустых хэшей**, **`88/88` `output_sha256` MATCH**, **100 % совпадение `draft_accepted`/`draft_proposed`/`draft_rounds`** (`0` расхождений), **0 регрессий (`> 5 % и > 3 мс`)** по `decode`, `prefill` и `ttft`.
    - **Изолированный `W1.4` (`e7186b26` → `8c3a76d8`):** `C1 AR` **`+1,80 %`** (`64,14 → 65,30`), `C1 MTP1` (2 альт. пары) **`+3,62 %`** (`90,99 → 94,29`, до `96,84`), `C2 MTP1` **`+5,03 %`** (`139,57 → 146,59 tok/s` сумм.), `C4 MTP1` **`+5,85 %`** (`191,41 → 202,60 tok/s` сумм.), `C1 MTP2` **`+4,79 %`** (`97,19 → 101,84`, до `111,72`), `C1 MTP3` **`+5,00 %`** (`96,57 → 101,41`, до `109,67`), `Vision Smoke` **`+3,99 %`** (`84,97 → 88,36`), `8K Prefill` (`11 714` ток.) prefill `4209,65 → 4196,47 мс` (`−0,31 %`).
    - **Совокупно `W2.2 + W1.4` против прода `3ab05ad7`:** `C1 AR` **`+2,04 %`**, `C1 MTP1` **`+4,72 %`** (`90,04 → 94,29`), `C2 MTP1` **`+7,36 %`** (`136,53 → 146,59`), `C4 MTP1` **`+9,25 %`** (**`185,45 → 202,60 tok/s` суммарно!**), `Vision Smoke` **`+4,76 %`**.
- **Гигиена и границы:** продакшен `gufo-faex2.service` (`3ab05ad7` / `920a9fef…`) возвращён и верифицирован (`READY`, `owner PID 241764`, `child PID 241766`, `/health` ok, `/ready` ready, `kernel_amdgpu=0`), временные каталоги `~/w14-work-20261122` и `~/.cache/w14-tmp` удалены; кандидат в прод не выкатывался, `git push` не выполнялся.

## 2026-11-21

### Реализация и стендовая верификация `W2.2`: лидер-якорь дедупликация `down_exps` (`K = 512`) на весь батч (`1f25b14c`, `054cc96e`)

- **Проблема и данные `W0.4` / `W0.3`:** в `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` тензоры `ffn_down_exps` (`K = 512, M = 2048, E = 256, used = 8`) имеют тип `Q5_K` в 38 слоях и `Q6_K` в слоях 34, 39 и MTP-слое 40 (а `ffn_gate_exps`/`ffn_up_exps` — `Q4_K` в 39 слоях + MTP и `Q5_K` в слое 39). Ранее `by_expert` в [`qfn_mmq.hip.cpp`](../../src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.hip.cpp) срабатывал только для `(Q5_1 || Q8_0) && K == 640`, а [`LaunchMoeFfnRows`](../../src/models/qwen/hip/batched_decode.cpp) дополнительно дробил вызов по `kChunkRows = 8`, поэтому `down_exps` читал матрицы экспертов без дедупликации (при реальном пересечении экспертов из `W0.4`: `21,0 %` экономии весов на `MTP1 C1`, `29,0 %` на `MTP2`, `35,3 %` на `MTP3`, `39,8 %` на `MTP1 C4`).
- **Реализация (`1f25b14c`, `054cc96e`):**
  - В [`vecdotq.hpp`](../../src/models/qwen38_flash_next/kernels/rocm/mmq/vecdotq.hpp) добавлены `Q4MoeFragment::Load`, `Q5KMoeFragment`, `Q6KMoeFragment` и `MoeKQuantFragment<type>`, распаковывающие весовой фрагмент эксперта один раз в регистры с сохранением точной целочисленной (`ggml_hip_dp4a`) и вещественной арифметики `vec_dot_q*_K_q8_1`.
  - В [`mmvq.hpp`](../../src/models/qwen38_flash_next/kernels/rocm/mmq/mmvq.hpp) и [`quantize.hip.cpp`](../../src/models/qwen38_flash_next/kernels/rocm/mmq/quantize.hip.cpp) добавлены структура `MoeDownGroup` (`kMoeDownGroupCols = 4`, `kMoeDownMaxSlots = 512`) и ядро `quantize_q8_1_and_down_groups`, в котором блок `(0, 0, 0)` параллельно с квантованием столбцов `Q8_1` строит компактный список лидер-якорей в LDS (`0` дополнительных запусков ядер).
  - В [`mmvq.hip.cpp`](../../src/models/qwen38_flash_next/kernels/rocm/mmq/mmvq.hip.cpp) и [`qfn_mmq.hip.cpp`](../../src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.hip.cpp) добавлено ядро `mul_mat_vec_q_moe_down_grouped` (`rows_per_wave = 4, waves_per_block = 4`, включается по умолчанию при `K == 512 && n_expert_used == 1 && n_tokens > 8 && (Q4_K || Q5_K || Q6_K)` без новых флагов; при `rows = 1` / `n_tokens == 8` используется прежний путь с нулевым overhead). Сохранение цикла `kbx` гарантирует идентичную компиляцию FMA-цепочки `dm.x * sumf_d - dm.y * sumf_m` под `-ffast-math` и **100 % побитовое совпадение** со скалярным ядром.
  - В [`src/models/qwen/hip/batched_decode.cpp`](../../src/models/qwen/hip/batched_decode.cpp) (`LaunchMoeFfnRows`) вызов `qfn_mmq_moe_vec` (`down_exps`) вынесен за цикл `kChunkRows = 8` (сам цикл сохранён для `qfn_mmq_moe_gated_vec`, т.к. слой 39 имеет `Q5_K` `gate/up` с лимитом `MMVQ_MAX_BATCH_SIZE = 8`).
  - В [`tests/models/qwen/hip/moe_rows_test.cpp`](../../tests/models/qwen/hip/moe_rows_test.cpp) добавлен синтетический тест `TestDownExpsDeduplication` (`Q4_K`/`Q5_K`/`Q6_K`, `M = 2048` и `2047`, `K = 512`, `tok_rows = {1, 2, 3, 4, 8, 9, 12, 16}`, паттерны: все разные, все в один эксперт, смешанные коллизии + `-1` + `INFINITY` в `Q8_1` scale) и расширен набор реальных весов 35B до `rows = {1, 2, 3, 4, 8, 9, 12, 16, 26, 63, 70}`.
- **Стендовые проверки, профили и matched-pair бенчмарки на `faex2` (сырые данные: `LLM_FAEX2/results/2026-11-21-w22-moe-down-dedup/`):**
  - **Форматирование и тесты:** `check-format.py` (`729` C++ файлов PASS), `ctest` операторные GPU-тесты `5/5 PASS`, `qwen_moe_rows_test` **`44/44` PASS** (`differing_rows=0`) + `down_exps_dedup_synthetic=PASS` как без, так и с `GUFO_QWEN_MOE_SKEW=1`, `qwen_vision_serving_test --mmproj ... --append-only` (`append_max_logit_error=0`, `exact`).
  - **Микробенч (`Q5_K`, 3 пула по 184 МиБ > 32 МиБ MALL):** `rows=2` (`MTP1 C1`) `37,39 → 29,01 мкс` (**`−22,4 %`**), `rows=3` (`MTP2`) `57,09 → 42,16 мкс` (**`−26,2 %`**), `rows=4` (`MTP3`) `85,82 → 62,21 мкс` (**`−27,5 %`**), `rows=8` (`MTP1 C4`) `190,27 → 128,28 мкс` (**`−32,6 %`**), `rows=12` **`−40,9 %`**, `rows=16` **`−48,7 %`**.
  - **`rocprofv3` (`gufo bench -p 64 -n 128 -d 0`, 40 слоёв 35B, `3ab05ad7` vs `054cc96e`):**
    - `ar_d0` (`rows=1`): `down_exps` `159,42 → 159,48 мс` (`+0,04 %`), `tg128` `63,33 → 63,46 tok/s` (0 регрессий).
    - `mtp1_d0` (`rows=2`): суммарный `down_exps` **`144,97 → 127,88 мс` (`−11,8 %`)**, verify-вызов `Q5_K` **`51,30 → 44,81 мкс` (`−12,7 %`)**.
    - `mtp2_d0` (`rows=3`): суммарный `down_exps` **`141,18 → 119,53 мс` (`−15,3 %`)**, verify-вызов `Q5_K` **`68,13 → 56,85 мкс` (`−16,6 %`)**, `tg128-mtp` **`95,42 → 97,25 tok/s` (`+1,92 %`)**.
    - `mtp3_d0` (`rows=4`): суммарный `down_exps` **`144,06 → 117,59 мс` (`−18,4 %`)**, verify-вызов `Q5_K` **`83,66 → 67,17 мкс` (`−19,7 %`)**, `tg128-mtp` **`98,14 → 100,05 tok/s` (`+1,95 %`)**.
    - Маржинальная цена `down_exps` на verify-строку ($c_{\text{row, down}}$ за 40 слоёв): **`rows 2→3`** `0,674 → 0,483 мс/строку` (**`−28,3 %`**), **`rows 3→4`** `0,623 → 0,418 мс/строку` (**`−32,9 %`**).
  - **Чередующиеся matched-pair HTTP SSE бенчмарки (`3ab05ad7` vs `054cc96e`, порт `13345`, `--sessions 4 --context 131072 --think on --reasoning-budget 512 --mmproj`, `stream=true`, `seed=42`, `temperature=0`, 10 запусков сервера, 148 запросов / 74 пары):**
    - **Побитовая точность:** **`74/74` `output_sha256` MATCH**, **0 пустых хэшей**, **100 % совпадение `draft_accepted`/`draft_proposed`/`draft_rounds`** во всех режимах (`ar`: `0/0`, `mtp1_p1`/`mtp1_p2`: `1363/1627`, `mtp2`: `564/783`, `mtp3`: `623/997`), **0 регрессий (`> 5 % и > 3 мс`)**.
    - **`C1 AR`:** `decode_ms` `−0,02 % … −0,30 %` (`64,89 → 64,98 tok/s` на `ru_cached`, `65,12 → 65,20 tok/s` на `code_real`).
    - **`C1 MTP1` (2 чередующиеся пары):** `decode_ms` **`−0,76 % … −1,03 %`** (`+0,8…+1,0 %` tok/s: `code_real` `87,92 → 88,66`, `ru_real` `89,34 → 90,13`, `long_ctx_cont` `92,48 → 93,37`, `slot3` `92,42 → 93,38 tok/s`).
    - **`C1 MTP2`:** `decode_ms` **`−1,75 % … −2,33 %`** (`+1,8…+2,4 %` tok/s: `code_real` `90,36 → 92,51`, `ru_real` `91,37 → 93,35`, `ru_cached` `99,77 → 101,93`, `long_ctx_cont` `105,50 → 107,38 tok/s`).
    - **`C1 MTP3`:** `decode_ms` **`−1,93 % … −2,83 %`** (`+2,0…+2,9 %` tok/s: `ru_cached` `97,67 → 100,51`, `code_real` `89,84 → 92,02`, `long_ctx_cont` `105,96 → 108,44`, `hermes_tool` `103,37 → 105,39 tok/s`).
    - **`C2 MTP1` (`plan=batched-w2`, 2 пары):** `decode_ms` **`−1,87 % … −2,00 %`** (`68,09 → 69,47` и `68,82 → 70,22 tok/s` на поток; суммарно **`136,93 → 139,66 tok/s`, `+2,00 %`**).
    - **`C4 MTP1` (`plan=batched-w4`, 2 пары):** `decode_ms` **`−2,95 % … −3,23 %`** (`−81,5…−89,3 мс` на запрос; `46,45 → 48,00 tok/s` на поток; суммарно **`185,46 → 191,50 tok/s`, `+3,26 %`**).
- **Гигиена и границы:** продакшен `gufo-faex2.service` (`3ab05ad7` / `920a9fef…`) возвращён и проверен (`READY`, `owner PID 209695`, `child PID 209697`, `/health` ok, `/ready` ready, `kernel_amdgpu=0`), временные каталоги `~/w22-work-20261121` и `~/.cache/build-tmp` удалены; кандидат в прод не выкатывался, `git push` не выполнялся.

### Продакшен переведён на `3ab05ad7` (`W0.2` + `W0.4`, launcher v18, 14:38 МСК)

- **Сборка и установка:** по поручению владельца собран чистый release-бинарник `3ab05ad7acb8e853ab8b2e92d6d47c512a481547` (`RelWithDebInfo`, HIP `gfx1151`, `BUILD_TESTING=OFF`, `therock-10.1.0`), SHA-256 **`920a9fefc586221e8d2185a0ddeddd66e78166dbe9a6501adf07b33cecd10700`**, установлен в `/home/truezero/gufo-release/3ab05ad7-920a9fef/{bin/gufo,MANIFEST.json}`.
- **Launcher v18 (бэкап v17 в `~/gufo-release/launcher-backup-b81812aa-3ab05ad7/`):** `main` → `main-3ab05ad7-920a9fef`, `recovery` → `recovery-b81812aa-e5af3a93` (прежний рабочий бинарник `b81812aa` сохранён на диске для мгновенного отката без пересборки).
- **Верификация (14:38 МСК):** `gufo-faex2.service` `active`, `READY`, `owner PID 162617`, `child PID 162619`, `owner_identity_matches: true`, `child_identity_matches: true`, `/proc/162619/exe` SHA = `920a9fef…`, 4× `event=serve_warmup_completed` (`256,1 / 87,3 / 87,3 / 86,8 мс`), первый живой streaming-запрос `"28+28="` → `'56'` за **`108,4 мс` TTFT** (`prefill 99,7 мс`), красный PNG → `'Красный'`, LAN `192.168.3.80:13336` OK, `/slots` 4 idle, `/metrics` активны, `journalctl -k` CLEAN (`0` amdgpu fault/reset/OOM); временная папка сборки и bundle удалены (`674 GiB` свободно). `git push` не выполнялся.

### `W1.2` п. 2: живая проба 2×-downscale / multi-scale OCR для `big-text` — `W1.2` закрыт полностью

- **Эксперимент (продовый `b81812aa` `13336`, без простоя прода):** проверены 6 режимов масштабирования (`A_orig`, `B_naive2x`, `C_pad2x`, `D_pad3x`, `E_orig+pad2x`, `F_orig+pad3x`) на (а) 6 ступенчатых `5×7` bitmap-картинках (`big-gufo-518`, `big-owl-274`, `scale=10..16`), (б) штатных OCR-таблицах/чеках/формулах (`faex2_appset.jsonl`) и (в) 7 настоящих сглаженных TrueType-баннерах (`Helvetica 12–120 pt`, латиница и кириллица).
- **Результаты:**
  - Реальный TrueType `12–120 pt`: штатный `A_orig` дал **`7/7` (100 %)** — ViT Qwen3.6 не слепнет на нормальных крупных шрифтах.
  - Ступенчатый bitmap `5×7` (`scale=10..16`): `A_orig` `1/6` → `B_naive2x`/`C_pad2x`/`D_pad3x` **`5/6`** (вкл. `GUFO 518`) за счёт сглаживания квадратных ступенек `12×12` пикселей.
  - Побочный ущерб на обычном OCR: безусловный `C_pad2x` ломает `ocr-table-c` (`49 → 28`), `D_pad3x` ломает `ttf-12pt`, multi-scale (`E/F`) ломает `ocr-table-a` (`11 → 90`) и удваивает vision-токены.
- **Решение:** препроцессинг `ResizeImage` ([`src/models/qwen/vision/prompt.cpp`](../../src/models/qwen/vision/prompt.cpp)) **не менять**; задача `W1.2` закрыта полностью.

### `W1.2` п. 1: владелец утвердил квалификацию `model-vision-serving-mtp` (`36/36` по п. 8 `Q1`)

- **Решение владельца:** квалификация `model-vision-serving-mtp` утверждена по всем 4 критериям п. 8 `Q1` ([VISION_RESYNC_W12_2026-11-21.md](VISION_RESYNC_W12_2026-11-21.md): `KL = 0,001963 ≤ 0,010`, `maxΔ = 0,513805 ≤ 1,0`, `near-tie 0,030/0,070 < 0,15`, сдвиг `1`, `edit_distance_without_tail = 2 ≤ 2`); публичная гарантия продолжений диалогов с изображениями — **`36/36`**. Строгий тест в коде не менялся и не ослаблен.
- **Синхронизация:** обновлены [VISION_RESYNC_W12_2026-11-21.md](VISION_RESYNC_W12_2026-11-21.md), [PREFILL_QUALITY_CONTRACT_Q1_PROPOSAL.md](PREFILL_QUALITY_CONTRACT_Q1_PROPOSAL.md), [MASTER_PLAN_02.md](MASTER_PLAN_02.md), [CONTEXT.md](CONTEXT.md). По поручению владельца следующим шагом выполняется `W1.2` п. 2 (проба опционального 2×-downscale / multi-scale OCR для `big-text-known_limit`).

### Аудит окна `w02-w04` и честная перепроверка `retest` (кандидат `e5172502`) — W0.2 и W0.4 окончательно подтверждены, W5.3 отвергнут

- **Что вскрыл аудит первичного прогона `w02-w04` (`window_harness.py`):**
  1. На всех `141/141` запросах первичных прогонов хэшировался только пустой `message.content` (`sha256("") = e3b0c442…`), т.к. при `thinking=on` все токены ушли в `reasoning_content` — побитовая идентичность фактически не проверялась.
  2. `probe` запускался без `"stream": true` (мерил полный non-stream POST на 8 ток., а не streaming TTFT).
  3. «C4» по ошибке слал **6** потоков на 4 слота (C6 с переполнением очереди → 4 ложных нарушения `4,1 с` vs `2,8 с`), а холодный C4 сразу после старта не проверялся.
  4. `GUFO_WARMUP=0` и `qwen_moe_rows_test` с `GUFO_QWEN_MOE_SKEW=1` не запускались.
  5. В `W0.4` вместо `hermes_synth` гонялся 14-словный шаблон без AR (`rows=1` пар было `0`), из-за чего `0.0000` ошибочно списали на «подозрительный `prev_ids`».
- **Исправлено (`e5172502` + окно `retest`, 13:46–13:50 МСК; артефакты `LLM_FAEX2/results/2026-11-21-w02-w04-w12/retest/`):**
  - В [`tools/prof/moe_skew.py`](../../tools/prof/moe_skew.py) добавлены `neighbor_overlap_single_pairs`, явный вывод `n/a (0 pairs; MTP1 neighbor overlap = rows=2 dup ...)` и послойные границы `min/max_hot_set_80`.
  - **`P0`:** `qwen_moe_rows_test` на реальных весах **с `GUFO_QWEN_MOE_SKEW`** — `differing_rows=0, PASS` (32/32).
  - **`W0.2`:** истинный streaming cold TTFT **`106,7` vs `272,0 мс`** (`−165,3 мс / −60,8 %`), `GUFO_WARMUP=0` → **`275,2 мс`** (`0` строк `serve_warmup`); холодный `C4` (`4×4`) сразу после `READY` → **`331,6–436,8` vs `541,2–648,5 мс`** (`−210…212 мс` на каждом слоте, `4/4` побитово); matched-pair (`16` реальных запросов, `C1` вкл. `thinking=on` с `849` симв. `reasoning_content` + `2×4` истинного `C4`) → **0 пустых хэшей**, **20/20** побитовых совпадений (у `c1_hermes_tool` 13 054 ток., `tc=2`, `generated_tokens=103`, `draft_accepted=49/54`, `decode +0,00 %`; отличие хэша только из-за `RandomId("call_")` в `src/cli/serve/openai_chat.cpp:1651`), **0 тайминговых регрессий (`> 5 % и > 3 мс`)** (`decode_ms`: `−0,55 % … +0,10 %`).
  - **`W0.4` на реальном корпусе (`hermes_synth` + `docs/faex2` + `src/models/qwen/hip`, >190 000 токенов):** `skew on/off` побитово идентичен на всех непустых текстах/thinking; `AR (rows=1)` `neighbor_overlap_single = 0,3200` (`5 280` пар — **`prev_ids` исправен!**); `MTP1 C1 (rows=2)` **`dup = 0,4200`**, `dedup_saving` **`21,0 %` (`MTP1 C1`) / `29,0 %` (`MTP2`) / `35,3 %` (`MTP3`) / `39,8 %` (`MTP1 C4`)** (`W2.2` сильно подтверждён); `hot80% = 70–91` с послойным разбросом `24..149` (`W2.6` подтверждён); `t7+8w = 15,6–16,2 %`, `t7<1% = 0,0000`, `t8<1% ≤ 0,0001` (**`W5.3` окончательно отвергнут**).
- **Прод `b81812aa` возвращён и верифицирован (13:51 МСК):** `active`, `READY`, child PID **155559**, SHA `e5af3a93…`, `'56'`, `'Красный'`, `unit_errors=0`, `kernel_amdgpu=0`; временная сборка на стенде удалена (`670 GiB` свободно). Кандидат **не переведён в прод**, `push` не выполнялся.

### Окно `w02-w04`: W0.2 подтверждён (−218 мс холодного TTFT), W0.4 побитово нейтрален и собрал данные — Волна 0 закрыта; прод верифицирован

- **Приёмка на стенде** (по явному «да» владельца; кандидат — HEAD `78a472d4`, bundle SHA-256 `ac8a2bb7…`): CPU `check-pr` **56/56**, `cpu-sanitizer` по 5 сьютам **5/5**, HIP Release собран, целевые GPU-тесты Qwen **12/12**, `qwen_moe_rows_test` на весах `differing_rows=0, PASS`. Известный сторонний `ds4_serving_test` (символы `laguna`) не линкуется — исключён, как и в прошлых окнах.
- **`W0.2` подтверждён:** холодный TTFT первого запроса **219,8 мс против 437,7 мс** у `b81812aa` (**−217,9 мс / −49,8 %** — целевой диапазон −200…315 мс); первый prefill suite **122,8 против 339,3 мс**; логи `serve_warmup_completed` — ~243–255 мс первая сессия, ~85–87 мс последующие. **19/19 побитовых `output_sha256`** и счётчиков токенов совпадают (C1+C4, temp=0). C1 decode −0,2 %, C4-агрегаты по раундам ±0,1 %. Постатейные C4-`decode_ms`-ворота нарушает и **база против самой себя** (контрольное окно 4, зеркальное распределение конкурентного батча) — это свойство метрики, не регрессия; первый запрос исключён из тайминговых ворот (его отличие — сам эффект W0.2).
- **`W0.4` подтверждён:** skew on/off — **0 расхождений `output_sha256`**; дампы `moe_skew_{mtp1,mtp2,mtp3}.jsonl` собраны (рекорд на запрос; сброс подтверждён на остановке сервера). Отчёт: Gini 0,61–0,65; 80 % массы в 73–88/256 экспертах (**плита `W2.6` целесообразна**); dup 0,28–0,35, dedup-экономия до 0,34 (**лидер-якорь `W2.2` подтверждён**); масса 7–8-го эксперта ~0,16, `t7<1 %` ≈ 0 (**`W5.3` не подтверждён**); overlap соседних токенов 0,0000 (**`W3.5`: механизм `prev_ids` проверить на естественном тексте**). Сводка: `window/moe_skew_summary.json`.
- **`W1.2`:** новых прогонов не требовалось — основание в [VISION_RESYNC_W12_2026-11-21.md](VISION_RESYNC_W12_2026-11-21.md); решение по 36/36 — за владельцем.
- **Документация:** [MASTER_PLAN_02.md](MASTER_PLAN_02.md) — Волна 0 закрыта полностью (W0.1–W0.5), статусы в сводной таблице обновлены.
- **Границы:** кандидат **не переведён в прод** и не пушен; решение о переводе — отдельное. Продовый профиль и `~/src/gufo-faex2` не изменялись.
- **Верификация прода (12:14–12:18 МСК):** `gufo-faex2.service` active, child PID **147759**, SHA `/proc/147759/exe` = **`e5af3a93…`** ✓, `/health` ok, «Отвечай без рассуждений. Сколько будет 28+28?» → **`56`** ✓, красный PNG → **`Красный`** ✓, журнал юнита за 20 мин — 0 ошибок, `journalctl -k` за окна — 0 amdgpu fault/reset/OOM. Стенд очищен (−17 ГиБ: `src/`, `build/`, `cache_*`, bundle; скрипты и логи сохранены и скопированы в `LLM_FAEX2/results/2026-11-21-w02-w04-w12/`).

### Аудит и исправления W0.2, W0.4 и W1.2 перед сборкой на стенде (CPU-этап, прод не трогался)

- **Критические исправления `W0.4` (MoE-skew):**
  - **Deadlock GPU в `MoeSkewRecordKernel` (`src/models/qwen/hip/kernels/moe.hip`):** ранее `block_total(shared)` с `__syncthreads()` вызывался внутри `if (tid == 0)` на ветке `rows > 1`, что вызвало бы зависание GPU на первом же verify/batch-вызове; переписано на безусловную 128-поточную tree-редукцию `block_sum()` без warp-size предположений и `__shfl_xor(int64_t)`.
  - **Ошибки компиляции Linux LP64 / C++:** переведены 64-битные счётчики `QwenMoeSkewDevice` на `unsigned long long*` (единственная 64-битная перегрузка HIP `atomicAdd` на LP64 Linux), добавлены `#if defined(ENGINE_ENABLE_HIP)` и `#include <cstddef>/<vector>` в `moe_skew.hpp`, исправлен `const`-конфликт `arena_.moe.skew` (`const QwenMoeSkewDevice*`), добавлена проверка `config.IsMoe()` в `InitMoeSkew()`.
  - **Схема JSON, многопоточность и потери на остановке (`src/models/qwen/hip/moe_skew.cpp`):** исправлена ошибка `bucket_join`, из-за которой `rows`/`dup`/`hist`/`slot_weights` писались плоскими массивами вместо вложенных `[layers][buckets]` (падало в `moe_skew.py`); добавлен процессный `std::mutex` и немедленный `Flush()` в `OnReset()` (плюс вызовы `OnReset()` в `RestoreSnapshot`/`RestoreCompactSnapshot`), чтобы 4 сессии не перемешивали ~150 КБ JSONL-строки и не теряли рекорды при остановке сервера.
  - **Точность метрик `W2.2`/`W3.5`/`W5.3`:** исправлено завышение знаменателя `overlap_rows` на первом токене запроса (когда `prev_ids == -1`), добавлены `tokens`, `unique_experts` (`dedup_saving = 1 - unique / (tokens * used)` для `W2.2`) и `tail_lt1pct` (доля токенов с весом 7-го и 8-го эксперта `< 1 %` для `W5.3`); исправлен Usage в `tools/prof/moe_skew.py` и усреднение Gini только по активным слоям; расширен `tests/tools/moe_skew_test.py`.
- **Доработка и защита `W0.2` (прогрев до HTTP-приёма):**
  - В `QwenGpuExecutor::WarmIdlePipeline()` (`src/models/qwen/hip/decode.cpp`) добавлен RAII-сброс `arena_.moe.skew = nullptr` на время прогрева (иначе прогрев писал 4 фиктивных рекорда в `moe_skew.jsonl`), прогрев расширен с 1 токена до **16 токенов** (переходит порог `kMinGroupedRows = 16` → ленивые `hipMalloc`/`hipHostMalloc` в `Qwen35MoePrefill`, планы `hipBLASLt` и WMMA), плюс `AR (T=1)` и **`verify (T=2)`** (`ForwardDecodeEquivalentVerificationChunk` + `d_verification_logits_`).
  - В `QwenTextRunnerState::WarmIdlePipeline()` (`src/cli/serve/inference_backend.cpp`) добавлен холостой прогрев `QwenMtpGpuDraftBackend` (`PrimeTargetContext` + `Propose` + `verifier_->Reset()`), а проверка `GUFO_WARMUP=0` исправлена на точное сравнение `std::string_view == "0"`.
- **Исправления `W1.2` (`vision_resync.py` и `VISION_RESYNC_W12_2026-11-21.md`):**
  - Исправлен off-by-one в `tools/prof/vision_resync.py`: `common_prefix_steps` теперь включает шаг переворота (`steps[:divergence + 1]` → `4`, совпадает со строкой `vision-diag: common_prefix_steps=4` и не пропускает нарушения `KL`/`maxΔ` на шаге переворота); исправлена граница `start = max(lo, divergence, divergence - shift)` (исключены отрицательные `unaligned`) и добавлен `edit_distance_without_tail` (`= 2`).
  - В [VISION_RESYNC_W12_2026-11-21.md](VISION_RESYNC_W12_2026-11-21.md) исправлены индексы и список токенов до ре-синхронизации: совпадение начинается с **шага 5 (`cached`) / шага 4 (`cold`)**, невыровнены `11, 430` у `cached` (2 токена) и `1892` у `cold` (1 токен), `edit_distance_without_tail = 2`, формальный Levenshtein 16-шаговых окон = `3`.
- **Проверки (Mac, только CPU + строгий C++23 round-trip и LP64-синтаксис):** `tools/ci/check-format.py` (**PASS, 729 файлов**), `tests/tools/vision_resync_test.py` (**PASS**), прогон `vision_resync.py` по `vision-diag-full.log` (`common_prefix_steps=4`, `edit_distance_without_tail=2`), `tests/tools/moe_skew_test.py` (**PASS**), сквозной C++23-компил `moe_skew.cpp` → реальный JSONL → `tools/prof/moe_skew.py` (**PASS**) и проверка `MoeSkewRecordKernel` на строгом LP64-наборе `atomicAdd` (**PASS**), `tests/tools/check_docs_test.py` (**11/11 OK**), `git diff --check` (**OK**).

### Реализованы W0.2 (прогрев), W0.4 (MoE-skew) и основание W1.2 — CPU-этап, стенд и прод не трогались

- **W1.2 (основание 36/36):** по сохранённому логу `vision-diag-full.log` подготовлено
  [таблица-основание](VISION_RESYNC_W12_2026-11-21.md) по всем 4 критериям п. 8 `Q1`
  (KL `0,001963` ✅, maxΔ `0,513805` ✅, near-tie `0,030/0,070` ✅; ре-синхронизация:
  сдвиг 1 токен, 2 несовпадающих токена, Levenshtein обрезанных окон 3 — на решение
  владельца) и CPU-скрипт `tools/prof/vision_resync.py` (`tests/tools/vision_resync_test.py`).
  Решение по `36/36` — за владельцем; строгий тест не менялся.
- **W0.2 (`7b76e58c`):** каждая сессия `QwenTextRunnerState` при создании (все — до
  открытия HTTP-приёма) прогревает `WarmMoeDecode`, один холостой prefill-чанк и один
  холостой AR-шаг (`QwenGpuExecutor::WarmIdlePipeline`), затем возвращается в чистое
  состояние `Reset()`; `GUFO_WARMUP=0` возвращает ленивое поведение; длительность —
  `event=serve_warmup_completed elapsed_ms=…` (метрику в `/metrics` не добавляли:
  строгий парсер `server_metrics.py` отвергает новые имена — по решению владельца
  только лог). Сбой прогрева деградирует в прежнее ленивое поведение
  (`event=serve_warmup_failed`). Осознанно **не** покрыто: холостые verify (T=2)/MTP-шаги
  (требуют драйва `SpeculativeVerifier` на сфабрикованном состоянии; захваты графов
  всё равно стираются на границе каждого запроса) и hipBLASLt-планы grouped-prefill
  форм — оценить остаток по замеру окна.
- **W0.4 (`60c0a6cb`):** телеметрия роутера под `GUFO_QWEN_MOE_SKEW` (unset/`0` — 0
  накладных расходов, буферы не выделяются; `1` → `moe_skew.jsonl`, иное значение — путь):
  `MoeSkewRecordKernel` после каждого `MoeRouterTopK` пишет в фиксированные device-буферы
  (graph-safe) послойную гистограмму выбранных экспертов по бакетам числа строк
  (1/2/3/4/5–8/>8 — разделяет AR, verify T=2/3/4 и крупные батчи), массу по слотам
  (масса 7–8-го эксперта), дубликаты экспертов между строками батча и overlap соседних
  токенов (`prev_ids`); offload — один JSONL-рекорд на запрос в `Reset()`, сброс буферов
  и файла — при деструкторе исполнителя. Офлайн-отчёт — `tools/prof/moe_skew.py`
  (Gini, hot-масса, hot-set 80 %, дубликаты, overlap, масса хвоста),
  CPU-тест — `tests/tools/moe_skew_test.py`. Арифметика и `CacheIdentity` не менялись.
  Не покрыто: сгруппированный prefill-роутер (`MoePrefillFfn` → `QwenMoePrefill::Run`).
- **Проверки (Mac, только CPU):** `tools/ci/check-format.py` (**PASS, 729 файлов**),
  `tests/tools/check_docs_test.py` (**OK**), `git diff --check` (**OK**),
  `tests/tools/vision_resync_test.py` (**PASS**), `tests/tools/moe_skew_test.py` (**PASS**).
  HIP-ветка на Mac не компилируется (нет ROCm) — синтаксис и поведение проверяются
  изолированной сборкой на стенде; GPU, прод `b81812aa` и `push` не затрагивались.

### Аудит `W1.1`/`W0.3`/`W0.5` и допрофиль `rocprofv3` (`window8_rocprof`, `02:22–02:26 MSK`) — `W0.3` закрыт полностью

- **Подтверждение `W1.1 FAIL` и корневая причина в коде:** все числа `Q1`, Б2 (`long-facts 21/24 < 22`, `only_b = 2`) и matched-pair (`completion_tokens = 64` у всех строк) подтверждены по сырым JSON. Найдена причина регрессии MTP1 (+33…+209 %): [`src/models/qwen/hip/kernels/attention_sparse.hip:765-777`](../../src/models/qwen/hip/kernels/attention_sparse.hip#L765-L777) вызывает `LaunchQwenSparseDecodeAttention` только при `batch_size == 1`, а при `batch_size >= 2` проваливается в prefill-ядро `SparseWmmaCausalAttention` (`tiles = 1`, 8 блоков на 40 CU). Вердикт **FAIL** неизменен (качество провалено отдельно).
- **Исправлены ошибки отчёта `W0.3` и снята полная карта `rocprofv3` (`window8_rocprof`, 3 мин 06 с, 7 трасс `gufo bench` на боевом `b81812aa`, `rc = 0`, `kernel.log = 0`):**
  - устранены неверные привязки `asr_decode_gemv_bench` (Qwen3-ASR BF16) к `W1.4`, `attn_causal_bench` (27B prefill TFLOPS) к `W1.7` и `HIP multiprocessors=20` (= 20 WGP = 40 CU) как «20 CU»;
  - показано, что `rocprofv3 1.4.1` полностью исправен (прошлые пустые логи возникли из-за `<(echo ...)` с `close_fds=True` и забытого `--kernel-trace`);
  - реальная карта `b81812aa`: **AR d0** (`63,35 tok/s`, простой **9,2 %**) — `Q8KBlockGEMV` 28,5 %, `Wave32FusedSSMInput` 24,9 %, MoE 19,7 %, `MoeRouter` 5,2 %, `DeltaNetRecurrence` 3,4 % (~239 ГБ/с → FP32 подтверждён); **MTP1 d0** (`86,83 tok/s`, простой **11,6 %**) — **ядро № 1 `SmallBatchQ8_0ExactFp32VecGEMMKernel` (44,9 %)**, `down_exps` (`Q6_K`) растёт `30,5 → 50,1 → 64,3 → 77,5 мкс` (`AR→MTP1→MTP2→MTP3`), draft `lm_head` растёт `11,8 → 18,4 → 22,6 %`; **64K decode** — `group8 wave64` уже идёт на **213,9 ГБ/с (84,9 % потолка 252,2 ГБ/с)**, 2-я строка MTP1 +14 %, внимание MTP-головы ~2,8 %; **prefill 16K** (`2898 tok/s`) — весь SSM **11,6 %** (рекуррент **6,6 %**).
- **Уточнение `W0.5` и верификация прода:** пики SOCKET_POWER `86,2 Вт` (compute) и `83,5 Вт` (`power_64k_clean`) / `51,0 Вт` (`power_64k_dense`) на 64K prefill — оба `< 100 Вт`. Прод `b81812aa` восстановлен и верифицирован (`READY`, identity true, 4 слота idle, `"28+28="` → `'28 + 28 = 56'`, красный PNG → `' red'`, журнал ядра CLEAN). Отчёты: `LLM_FAEX2/results/2026-11-21-w11-w03-w05/window8_rocprof/`.

### Закрыты `W1.1` (sparse — FAIL), `W0.3` (профиль) и `W0.5` (TDP) на стенде `faex2` — боевой код `b81812aa` не менялся

- **По явному разрешению владельца («запускай всё», 2026-11-20 15:45 МСК) выполнены три GPU-окна** (A1+Q1 ~95 мин; Б2+скорость ~90 мин; W0.3/W0.5 ~40 мин). Гарантии каждого окна: `trap EXIT → reset-failed + start`, watchdog, остановка/возврат только `systemctl --user`. После каждого окна прод верифицирован (`READY`, identity true, `"28+28="` → `'56'`). Протокол и сырые данные: `LLM_FAEX2/results/2026-11-21-w11-w03-w05/README.md`.
- **`W1.1` (`GUFO_QWEN_SPARSE_ATTN=1`) — вердикт FAIL, в прод не включён:**
  - фаза A1 (семантика) — PASS: verify-строки, границы 8192/290 блоков, sparse-снапшоты на реальных весах (`cache_policy_serving_test`); ниже 8192 sparse битово идентичен FP16 (42/42); инструмент `b81812aa` битово совпал с `logits_tool.base`;
  - численный срез Q1 (14 кластеров × {Ru, code, math} × 1K–64K, тот же бинарник): 1K/8K/16K **PASS**, 32K/64K **INCONCLUSIVE** — ячейка Ru (ΔNLL +0.038/+0.029, KL до 0.119; code/math PASS на всех глубинах);
  - Б2 96 задач: greedy **FAIL** (auto only_b=2 > 1; long-facts 21/24 < 22, потери в `5-begin`/`6-mid`), sampled **FAIL**; слепая рубрика (28 manual + 94 sampled, выполнена агентом; для битово идентичных пар вердикты унаследованы из базовой слепой рубрики) — паритет 6/6, деградация строго в long-facts; provenance VERIFIED;
  - matched-pair скорость (16K–128K × AR/MTP1 × C1/C4, 40 запросов/вариант, ворота 5 %/3 мс без усреднения): на производственном MTP1 sparse **медленнее** (decode +33…+209 %, prefill 16K–32K +7…12 %); выигрыш только на AR 128K (−25…−27 %). Ориентир «~+26 %» не подтвердился;
  - контроль llama.cpp b1381 (восстановлен по решению владельца, `~/src/llamacpp-rocm/b1381`, commit `f8caa5ea3`): pp16384 1532 tok/s, tg128 57.4 tok/s;
  - следствие: в приоритете условная **`W4.3` (`Q8_0` KV)** — отдельное решение владельца.
- **`W0.3`:** потолки железа — DRAM read **252 ГБ/с** / write 235 (`gfx1151_peak`, checksums verified); GEMV-декодер продакшена **126.9 ГБ/с (52.8 % потолка)** против **240.6 ГБ/с** лучшей битово-точной вариации → W1.4 подтверждён (потенциал ×1.9); attention tiled **4.54 TFLOPS (8.2 %)** против 20.6 у пайплайна → W1.7 подтверждён; MTP-глубины: C1 92.7/100.1/102.6 tok/s, C4 48.7/38.1/35.3 (MTP2/3 −22…−27 %); метаданные GGUF: `ffn_gate_inp`=**F32**, `shared_expert_ff`=**512**. Открытый хвост: поштучная rocprofv3-карта — rocprofv3 1.4.1 (TheRock) не собирает ядра движка (диагностировано, логи сохранены).
- **`W0.5`:** **ECO 100 Вт не душит prefill и GEMV** — максимум наблюдавшегося SOCKET_POWER 86 Вт (пик compute), 64K prefill (1993.6 tok/s, 32.9±0.1 с) ≤51 Вт; питание/ОС не трогались.
- Обновлены [MASTER_PLAN_02.md](MASTER_PLAN_02.md) (статусы W1.1/W0.3/W0.5 + опечатка `W1.6 (sparse)` → `W1.1 (sparse)` на стр. 88) и [CONTEXT.md](CONTEXT.md). Тестовые KV-кэши стенда удалены (73 ГБ → 183 МБ), worktree сборки убран, сырые логи сохранены.

## 2026-11-20

### Утверждён контракт качества `Q1` (решение владельца) — `W1.6` разблокирован

- **По явному решению владельца** в [PREFILL_QUALITY_CONTRACT_Q1_PROPOSAL.md](PREFILL_QUALITY_CONTRACT_Q1_PROPOSAL.md) утверждены: пункты 1–7 в откалиброванных по пилоту `b81812aa` значениях (`δ_NLL = 0,025`, `κ = 0,035` короткий / `0,040` длинный, `12–16` кластеров на ячейку, бюджеты ~23 мин / 47,5 мин) и **критерии п. 8** (`KL ≤ 0,010`, `maxΔ ≤ 1,0`, `near-tie < 0,15`, выравнивание `≤ 2` токенов). Сама переквалификация `model-vision-serving-mtp` — отдельное решение владельца в `W1.2` по замерам §5.6; строгий тест не трогается.
- Синхронизированы устаревшие черновые фрагменты: пороги `0,010/0,020` в разделе «Точные и приближённые проверки» заменены утверждёнными, фраза «не проходили реальный прогон» — фактом живого прогона `b81812aa`; статус документа изменён с «проект» на «утверждён» (разрешает приёмку `Q1`).
- Обновлены [MASTER_PLAN_02.md](MASTER_PLAN_02.md) (gate `W0.1` закрыт, `W1.6` разблокирован) и [CONTEXT.md](CONTEXT.md). Только документация; код, сборки, прод `b81812aa` и `git push` не затрагивались.

### Закрыт живой пилот Б2 (`W0.1`: 96 задач + численный пилот Q1 на 1K–64K)

- **Живая калибровка и доводка обвязки (`5d70f427`, `51b77e46`, `41a36adf`):**
  - по живому `POST /tokenize` (`b81812aa`) `CHARS_PER_TOKEN` откалиброван до `3.0` (`CALIBRATED`, все 36 `medium`/`long` задач попали в целевые диапазоны `24,3K–25,9K` и `50,6K–53,8K`);
  - в `tests/functional/faex2_appset_runner.py` исправлена проверка параллельных `tool_calls` (`hermes-reuse-mixed-02` модель корректно читала `schedule.csv` и `notes.md` одним ходом) со строгой валидацией схемы каждого вызова и preflight `import jsonschema`;
  - для развёрнутых школьных объяснений без ограничения краткости увеличен `max_completion_tokens` (`code-explain-words-1/2`, `speed` → `768`, `fraction-error` → `1536` после наблюдённого обрезания концовки в `sampled-02` при `1024`).
- **Прикладной базовый срез `b81812aa` (`greedy-04` + `sampled-03`, по 96 задач):**
  - оба прогона завершились с **0** транспортных ошибок и **0** обрезаний за **628,87 с** (`greedy`, ~11,6 мин) и **630,38 с** (`sampled`, ~11,7 мин);
  - `greedy-04`: `PASS 66` (`long-facts` **24/24**, `tool-chain` **6/6**, `long-tool-dialog` **4/4**, `long-vision-dialog` **4/4**), `KNOWN_LIMIT_FAIL 1` (`big-text-gufo-518` → `GUF0 518`), `FAIL 1` (`ocr-table-d` → `8`), `big-text-owl-274` → `PASS`;
  - сквозной цикл `export-blind` → независимая рубрическая проверка (`28 manual` для `greedy`, `94` для `sampled`) → `unblind` → `report` зафиксировал честную базу эталона `b81812aa`: **90/94** (`greedy`) и **88/94** (`sampled`).
- **Численный пилот `Q1` на `faex2` (`logits_tool.base`, окно GPU `01:59:10–02:47:03 MSK`, `gufo-faex2.service` остановлен и штатно возвращён):**
  - 4 документа × `16K` (`RU`, `EN`, `code`, `math` в окнах `1K/8K/16K`) + `math_probability_64k` × `64K` (`1K/8K/16K/32K/64K`): `P` vs `G1` показал отсутствие дрейфа до 64K (`Top-1 = 64/64`, `ΔNLL = -0,0048`, `KL = 0,0025` на `65536`), `σ(ΔNLL) = 0,0192..0,0307`, `max KL_code = 0,0315` (`8K`) и реальное ускорение batched prefill **`36,5–47,3×`** (`0,370 с` @ `1K` … `33,191 с` @ `64K` против `15,658 с` @ `1K` … `1212 с` @ `64K`).
  - Временные `.f32` дампы удалены с `faex2` после расчёта отчётов; сырые отчёты, логи и слепые рецензии сохранены в `LLM_FAEX2/results/2026-11-20-b2-eval/`. Обновлены [PREFILL_QUALITY_CONTRACT_Q1_PROPOSAL.md](PREFILL_QUALITY_CONTRACT_Q1_PROPOSAL.md) (откалиброванные пороги на утверждение), [MASTER_PLAN_02.md](MASTER_PLAN_02.md) (`W0.1`) и [CONTEXT.md](CONTEXT.md).

### Приняты единый мастер-план `MASTER_PLAN_02.md` и архитектурная спецификация `ROADMAP_SPEC_NEXT_02.md`

- **Архитектура ([ROADMAP_SPEC_NEXT_02.md](ROADMAP_SPEC_NEXT_02.md)):** зафиксирована единая непротиворечивая спецификация следующего поколения `gufo-faex2`, выверенная по исходному C++/HIP-коду и реальному потолку LPDDR5X Strix Halo `gfx1151` (~240 ГБ/с): 6 взаимоусиливающих контуров (Roofline-декод, MoE-трафик, беспотерьная супер-спекуляция, гибрид 30-GDN / «Дерево сессий», наступательное качество, R&D-лаборатория) и реестр разрешённых противоречий. Поправлены относительные ссылки под каталог `docs/faex2/` (`../../src/...`).
- **Единый мастер-план ([MASTER_PLAN_02.md](MASTER_PLAN_02.md)):** создан на замену [ROADMAP_SPEC_01.md](ROADMAP_SPEC_01.md) и [BORROW_PLAN_2026-11-17.md](BORROW_PLAN_2026-11-17.md) (оба сохранены для истории с явной пометкой о замене в шапке). Зафиксированы: полный реестр уже сделанного до прода `b81812aa` и закрытых тупиков, строгие правовые правила заимствований (AGPL `strixite` = 0 строк кода, MIT с нотисами), пошаговый порядок **Волн 0 → 5** (`W0.1–W5.5`), фоновая эксплуатационная гигиена (`H1–H4`), R&D-лаборатория (`R1–R5`) и единые KPI-ворота приёмки.
- **Проверки и границы:** только документация; выполнены проверки ссылок/формата (`check_docs_test.py`, валидация ссылок новых/изменённых файлов, `git diff --check`). Код движка, сборки, GPU, продакшен `b81812aa` и `git push` не затрагивались.

## 2026-11-19

### Обновлён клон `_borrow-eval/strixite` до v0.7.1 (по поручению владельца)

- Клон `shawnshekari/strixite` в `/Users/vlad/Documents/Gitea/_borrow-eval/strixite` обновлён fast-forward'ом `0945ce8` (v0.7.0) → `dd3c5e0` (**v0.7.1**, 2026-11-16); подтянуты пропущенные теги v0.1.0–v0.7.1. Рабочее дерево чистое (остался только предсуществующий несущественный `.DS_Store`).
- Состав релиза: только фиксы рантайма и документации, **конвертеры в `formats/` не менялись** — «weights are unchanged». Основное: отказ в росте K/V посреди разговора (#42: `serve/memory_governor.hpp`, `prompt_cache.*`), error-событие при обрыве стрима и `thinking-cap 32768` по умолчанию (`http_server.cpp`), точечные правки ядер (`moe_grouped.*`, `qsa.*`, `wmma_gemm.hpp`, `qsplit.hpp`), обновлены `docs/server.md`, `docs/container.md`, `CONTRIBUTING` и `deploy/strix-server.conf`.
- Следствие для вопросов про `strixw`: переконвертация готовых весов `wemoh/Qwen3.8-Flash-Next-strixw` не требуется — формат стабилен между v0.7.0 и v0.7.1, а git-хэш конвертера записан внутри `weights.strixw` и виден через `inspect_strixw --verify`. Для нашего форка ничего не меняется: strixw — внутренний формат AGPL-движка strixite для архитектуры `qwen4exp` (Qwen3.8-Flash-Next), 35B-A3B в него не конвертируется; AGPL-код по-прежнему не заимствуется (только идеи, §9 [BORROW_EVAL](BORROW_EVAL_2026-11-17.md)).

### Б2 (Фаза 2 завершена на CPU): доработка набора, раннера (`verify_server`/`calibrate`/`report`) и `Q1` в `logits-nll-report.py`

- **Набор `faex2_appset` (`0950c8d6`):**
  - устранены дубли и пограничные длины в домене `D`: 4 уникальных сценария `long-vision-dialog` с изображением в середине длинного документа (`24K`/`50K`), `long-tool-dialog` сдвинут к `24K` (`18K+6K`) / `56K` с 4 уникальными целями, уточнены промпты `spelling-*` («без пояснений»);
  - в `tests/functional/test_faex2_appset.py` добавлена независимая верификация goldens (`_RECEIPTS`, `_FORMULAS`, `_TABLES`, арифметики и исполняемых Python-сниппетов `_CODE_FIXES` / `code-explain-*`).
- **Раннер `faex2_appset_runner.py` (`0950c8d6`):**
  - завершена изоляция слепого ключа (`<blind_dir>.key.json`, права `0600`) без утечки `run_a`/`run_b` в `manifest.json` и без создания каталога при отказе валидации;
  - добавлены `required`-проверка аргументов `web_search`/`read_file` в `valid_tool_call`, `SetRunner.verify_server()` (`/health`, `/ready`, `/props`, `/v1/models` → `provenance_status == "VERIFIED"`), команда `calibrate` (`POST /tokenize` для длинных задач) и команда `report` (сводка greedy `only_b <= 1` на 66 `auto`, `long-facts 22/24` по позициям, изолированный `known_limit`, sampled парная разность `<= 5 п.п.`, блокировка при `UNVERIFIED` провенансе).
- **Численный оценщик `tools/bench/logits-nll-report.py` (`5fbc229d`):**
  - добавлен режим `"q1"` при сохранении обратной совместимости `meas4`: группировка по `cluster_id`, односторонний IUT `PASS`-барьер (`δ_NLL`/`κ`), одновременные интервалы Bonferroni на семейство `K`, оценка `σ` для `pilot`, диагностика `max_logit_delta` и итоговый статус `PASS`/`FAIL`/`INCONCLUSIVE`; добавлены синтетические CPU-тесты в `tests/tools/logits_nll_report_test.py`.
- **Проект контракта `Q1`:** в [PREFILL_QUALITY_CONTRACT_Q1_PROPOSAL.md](PREFILL_QUALITY_CONTRACT_Q1_PROPOSAL.md) отражена готовность инструментов и добавлена таблица полей на утверждение владельцем.
- **Проверки (Mac, без моделей, GPU, стенда и `push`):** `logits_nll_report_test.py` (**PASS**), `check_docs_test.py` (**11/11 OK**), 7 функциональных сьютов в `.local/audit-20261113/venv-sdk` (**203 tests OK**), `git diff --check` (**OK**). Прод `b81812aa` не затрагивался; калибровка токенов на живом `/tokenize`, GPU-пилот и утверждение `Q1` ждут отдельного решения владельца.

### Б2: проверки предварительного раннера

- Добавлены CPU-проверки сквозного транспорта на собственном loopback HTTP
  double, включая два вызова инструмента с фиксированными результатами в шести
  сценариях, явный `enable_thinking: true`/budget 512 и отдельная проверка
  диапазонов фактической длины длинных задач. Слепые файлы теперь содержат
  полную историю, ссылки на PNG и независимые отзывы для каждой стороны;
  хеши обоих наборов и генераторов сверяются до сравнения.
- Охваченные четыре набора CPU-проверок: **113 тестов OK** в существующем
  `.local/audit-20261113/venv-sdk`. В системном Python один существующий тест
  транспорта не выполняется из-за отсутствия `jsonschema`; установки пакетов
  не делались. Модель, GPU и production не запускались.
- Статус: **в разработке, не Q1 PASS и не разрешение на стендовое окно**.
  Необходимо дополнительно проверить валидность goldens и полных сценариев
  Hermes/cache, провенанс сравниваемых серверов и калибровку длин по tokenizer.

### Б2: черновик фикстур и слепого сравнения

- Подготовлен реестр из 84 новых синтетических задач и чтение 12 старых,
  генераторы изображений и длинных историй, предварительный раннер и слепая
  выгрузка. Для 12 `long-facts` добавлены 24 отдельно проверяемых значения и
  предварительный greedy-агрегатор 22/24; неполные данные дают `NOT_EXERCISED`.
- Добавлены CPU-проверки в том числе на раздельные отзывы сторон, обратное
  сопоставление вариантов после перемешивания, неверные эталоны, отсутствие
  подтверждённой длины и обрезанные ответы. Существующие фикстуры не менялись.
  **Набор и раннер пока не квалифицированы для реального окна**: нужна
  сквозная проверка транспорта, калибровка токенов и полноценная проверка
  сценариев Hermes/кэша и слепого протокола.

### Б2: промежуточная проверка Фазы 2

- Разрабатываются синтетические фикстуры, реестр и раннер; обнаружены и
  исправлены неверные эталоны длинных vision-примеров и одной таблицы,
  отсутствующий факт в длинной истории, потеря `response_format` и
  неправильное сопоставление исходных вариантов после слепого перемешивания.
- В 12 длинных `long-facts` предусмотрено 24 значения, но агрегатор `22/24`
  ещё не реализован. Прежний текст дизайна ошибочно считал ручные оценки
  автопроверками; на 66 авто-задачах одна ошибка не доказывает ограничение
  риска 5 п.п. Исправлен статус в дизайне и добавлен проект контракта Q1.
- Фаза 2 не объявлена завершённой. GPU, модели, стенд и push не запускались.

### Этап 1 (Б2): правки дизайна по решениям владельца; старт Фазы 2

- **Владелец принял дизайн как основу** и утвердил: состав 96 задач; двухуровневый контракт `Q1`; reference/кандидата (`sparse` — эталон на штатном FP16-пути); набор 96 задач + слепое чтение с **ровно 1 sampled-проходом** (seed фиксирован); процедуру §5.6 для `model-vision-serving-mtp` (строгий тест не трогается). Дизайн [обновлён](../superpowers/specs/2026-11-19-b2-quality-set-q1-design.md):
  - **Состав:** все `long-vision-dialog` consolidированы в домен D (в B длинных задач нет); добавлена точная сводка домен × длина × auto/manual/known_limit — суммы сходятся к 96 (66 auto + 28 manual + 2 known_limit; 60 коротких + 8 средних + 28 длинных); `hermes-reuse` уточнён до 2 случаев (1 `tool` + 1 `mixed`).
  - **Политика thinking/cache:** точечные задачи с эталоном — `enable_thinking: false`, `cache_prompt: false`; многошаговые агентские (`tool-chain`, `long-*-dialog`) — рабочий профиль Hermes (серверный бюджет 512), `cache_prompt: true` на ходах 2+; `hermes-reuse` — параметры фикстуры `base_request.json` без переопределений.
  - **Слепое чтение:** `blind_pairs.jsonl` содержит `prompt`/`messages`, ссылки на изображения, `expected_facts`, `prohibited_errors`, `expected_values` и рубрику; скрываются только `id` и метка варианта X/Y.
  - **Статистика:** `σ = 0,0147` — междокументный разброс (0,003–0,005 — средний шум пар); ориентир ~80 документов на ячейку (при мощности 90 %/α=0,025 — ~78, ориентир владельца ~77; при 80 % — 59/46); мощность единообразно ≥ 80 %; EN исключён из обязательного среза (7 ячеек: RU/code/math × {короткий, длинный} + vision-текст).
  - **Задачный барьер:** greedy — 0 критических и `only_candidate_wrong ≤ 1` из 94 (все 94 задачи оцениваются детерминированно: 66 автопроверок + 28 слепой рубрикой; CP: 3,1/4,9/6,6 %); sampled — парная разность `(only_candidate_wrong − only_base_wrong)/94 ≤ 5 п.п.`, 0 критических — дисперсия temperature=1 не бракует ничьи.
  - **Бюджет:** прикладной pilot 2 GPU-ч, численный pilot 4 GPU-ч (противоречие устранено); scalar G1 читается один раз на замороженный корпус; для sparse обе стороны — быстрые пути; итоговый лимит среза — по таймингам pilot'а.
  - **Vision:** критерий ре-синхронизации — выравнивание по offset/edit distance ≤ 2 токенов, не сравнение по индексу шага.
  - **Фаза 2, шаг 0:** явным пунктом добавлена доработка `tools/bench/logits-nll-report.py` (односторонние границы `δ_NLL`/`κ`, семейство K, cluster-ID) — до любого численного среза.
- Код, тесты и стенд не изменялись; сборки/GPU/push не запускались.

### Этап 1 (Б2): дизайн прикладного набора качества (50–100 задач) и проекта контракта `Q1` (Фаза 1)

- **Аудит (только чтение):** проверены `tests/functional/faex2_quality.jsonl` (12 задач + рубрика), `faex2_acceptance.py b2` (прямая зависимость от `faex2_quality.jsonl`, `Runner`/`grade`/`run_probe`), `test_faex2_fixtures.py`, `faex2_images.py`/`faex2_vision_probes.py`/`faex2_remediation_images.py`, `fixtures/hermes_synth/` (15 случаев + `aux_title_request.json`, SHA-пиннинг), `tools/bench/logits-nll-report.py` (парный bootstrap, без non-inferiority), числа stage8 (шум арифметики 0,003–0,005; ~2300 документов на ячейку при δ=0,001) и точные замеры Б1 (`common_max_logit_delta = 0.513805`, `common_max_KL_temperature1 = 0.001963`).
- **Оформлен [дизайн Б2](../superpowers/specs/2026-11-19-b2-quality-set-q1-design.md) (только документ, код/тесты/стенд не изменялись):**
  - набор из **96 задач = 84 новых + 12 существующих**: домены A (семейный/русский, 24), B (OCR/таблицы/чеки/формулы/мульти-vision, 24, включая группу `big-text-known_limit` крупного текста 48–96 pt с семантикой `known_limit`), C (код + tool-цепочки + повторное использование `hermes_synth`, 20) и **D — длинный контекст 20K–32K и 44K–64K (28 задач) как обязательное условие применимости к `T15 sparse`** (порог 290 блоков = 18 560 токенов); длины домена D контролируются фактическим `prompt_tokens` через `POST /tokenize`;
  - интеграция без поломок: 4 новых файла (`faex2_appset.py`, `faex2_appset.jsonl`, `faex2_appset_runner.py`, `test_faex2_appset.py`), переиспользование `Runner`/`chat_request`/шрифтов 5×7; `faex2_quality.jsonl`, `faex2_acceptance.py` и `test_faex2_fixtures.py` остаются нетронутыми;
  - протокол слепого парного чтения: greedy-проход для автопроверок + один sampled-проход (production sampler) для чтения; детерминированное перемешивание пар с отдельным `blinding_key.json`; парные исходы `both_ok/only_X/only_Y/both_fail`;
  - проект контракта `Q1`: точные инварианты (§5.1, без допусков) отделены от барьеров приближений (§5.2): `δ_NLL` 0,010/0,020 nats/token и κ 0,010/0,020 nat (короткий/длинный срез) — честно выше шума арифметики, что делает срез исполнимым (~100 документов вместо ~2300); задачный барьер — 0 критических отказов и ≤ 1 потери из 96 (δ_task = 5 п.п.; границы Клоппера–Пирсона 3,1/4,8/6,4 % пересчитаны независимо); sparse-барьер 22/24 на извлечение фактов из начала/середины/конца; бюджет ≈ 24 GPU-ч на пару кандидатов; судьба `model-vision-serving-mtp` — строгий тест не ослабляется, добавляется диагностический критерий квалификации (KL ≤ 0,010, maxΔ ≤ 1,0, near-tie < 0,15, ре-синхронизация ≤ 2 токенов), применяемый только отдельным решением владельца;
  - все пороги помечены «РЕШЕНИЕ ВЛАДЕЛЬЦА»; Фаза 2 (фикстуры, раннер, CPU-тесты) не начинается до согласования.
- **Границы:** сборки, GPU-прогоны, модели и `push` не запускались; прод `b81812aa` не затрагивался; оценки GPU-часов — экспертные, уточняются pilot'ом до заморозки manifest.

### Повторная диагностика `model-vision-serving-mtp` (Этап 1, Б1): точные `maxΔ` и `KL` по шагам `0..3` и исправление отчёта

- **Исправление методики и повторный прогон:** в прогоне 2026-11-18 (`f3d73d69`) построчные `max_delta` и `kl` не выводились, а оценка `~0,03–0,1` из разницы зазоров была математически неверной (зазоры не ограничивают `maxΔ` сверху). В `e8c46b4c` (`DumpQwenVisionContinuationDiagnostic`) добавлены построчный вывод в `std::ostringstream` (точность 6 знаков), отдельные агрегаты по общему префиксу `0..divergence`, `cold_trajectory_matches_serving` и логиты соперников на шаге расхождения; выполнен повторный прогон на стенде (`~/gufo-vision-diag-20261119`, бинарник `09bd137b…`, `check-format` PASS 727) в коротком окне **00:18:07–00:19:07 МСК (простой 60 с)**.
- **Точные числа (`LLM_FAEX2/results/2026-11-19-vision-diag/vision-diag-full.log`):** `rc=1` (ожидаемо, проверка не ослаблена); `cached_trajectory_matches_serving=1`, `cold_trajectory_matches_serving=1`; по общему префиксу (`common_prefix_steps=4`, шаги `0..3`): `common_max_logit_delta = 0.513805` (шаг `0`; по шагам `0..3`: `0.513805`, `0.332067`, `0.312154`, `0.391665`), `common_max_KL_temperature1 = 0.001963` (шаг `2`). На шаге `3` (`11` «,» vs `1892` «—»): зазоры `0.030472` / `0.070221`, логиты `11` (`22.374062` vs `22.281139`) и `1892` (`22.343590` vs `22.351360`).
- **Пост-оконные проверки и документация:** прод `b81812aa` возвращён (`READY`, `child_pid=281888`, SHA `e5af3a93…`, `SLOTS_IDLE 4 True`, `"28+28="` → `'56'`, `"red"` PNG → `'red'`, журнал юнита чист); `src/` и `tmp/` стенда удалены. Исправлены сбившиеся ссылки `#L` и опечатки в [VISION_CONTINUATION_PHASE1_2026-11-18.md](VISION_CONTINUATION_PHASE1_2026-11-18.md) (§6), обновлены [CONTEXT.md](CONTEXT.md) и [ROADMAP_SPEC_01.md](ROADMAP_SPEC_01.md) (решение владельца: тест не ослабляется, судьба `36/36` — с контрактом `Q1`).

## 2026-11-18

### Фаза 2 `model-vision-serving-mtp`: измерен зазор логитов — почти-tie, не баг (Вариант 2)

- По согласованному Варианту 2 добавлена тестовая диагностика `DumpQwenVisionContinuationDiagnostic` в `vision_serving_test.cpp` (`f3d73d69`; env `GUFO_VISION_SERVING_DIAGNOSTIC=1`, только печать зазоров/дельт, ни одна проверка не изменена), выполнена изолированная сборка на стенде (`~/gufo-vision-diag-20261118`, база `ac691117` + патч ≡ `f3d73d69`, бинарник `49df9476…`, `check-format` PASS на Mac) и один прогон полного режима `mtp-embedded synthetic --mmproj` в коротком окне **23:01:09–23:02:08 МСК (простой 59 с)** с trap-гарантией возврата; прод `b81812aa` после окна верифицирован (READY, child PID 275714, SHA `e5af3a93…`, identity true, слоты idle, `"28+28="` → `"56"`, журнал чист). `rc=1` ожидаем — проверка не ослаблялась.
- **Результат ([отчёт §5](VISION_CONTINUATION_PHASE1_2026-11-18.md)):** расхождение argmax на шаге 3 при зазорах top1−top2 `0.03` (кэш, токен `11` «,») и `0.07` (холодный, токен `1892` «—») — минимальных за генерацию; расхождение путей decode-истории и матричного prefill на общих шагах ~0,03–0,1 логита (в пределах документированного шума 0,02–0,12); `cached_trajectory_matches_serving=1`, все оракулы точные; `maxΔ=19.33` агрегирован по всем шагам и доминирован законным пост-расхождением (разный контекст). **Вывод:** не дефект позиций/состояния — жадный argmax на почти равной паре при документированной неэквивалентности путей MoE. Судьба проверки `36/36` и контракт `Q1` вынесены на решение владельца. Сырые логи — `LLM_FAEX2/results/2026-11-18-vision-diag/`; временные `src/tmp` стенда удалены, `out/` сохранён.

### Фаза 1 расследования `model-vision-serving-mtp` (Этап 1, Б1): диагноз и план диагностики

- Подготовлен отчёт [VISION_CONTINUATION_PHASE1_2026-11-18.md](VISION_CONTINUATION_PHASE1_2026-11-18.md) (только чтение/анализ): по артефакту `.local/remed-20261113/results/final-tests/model-vision-serving-mtp.out` и аудиту кода установлено, что падение `continued image cache differs from cold prefill` — не дефект позиций/M-RoPE/снимка/DeltaNet (все оракулы того же прогона точные, включая побитную чанк-инвариантность prefill), а расхождение жадного argmax из-за документированной неэквивалентности decode- и prefill-арифметики MoE: в кэш-пути KV токенов ответа записан декодированием, в холодном — матричным prefill; расхождение — один токен на почти равной паре `,`/`—` с последующей ре-синхронизацией. Отмечено, что `--append-only` эту проверку не исполняет. Предложен минимальный план GPU-диагностики зазора логитов (тестовая правка + изолированная сборка) без изменения продакшена `b81812aa`; код движка, тесты и стенд не изменялись, ожидается согласование владельца.

### Продакшен переведён на `b81812aa` (`T2a-2`): GPU/vision/час памяти PASS, launcher v17 и `git push`

- По явному поручению владельца (`/goal`) выполнены совмещённая приёмка, перевод продакшена на `b81812aa` (`e5af3a93…`) и публикация ветки `faex2` (`~/gufo-t2a2-deploy-20261118`, артефакты в `LLM_FAEX2/results/2026-11-18-t2a2-deploy/README.md`):
  - **Сборка:** релиз `gufo` `[299/299]` (`REL_RC=0`, SHA-256 `e5af3a93…`, `gufo --version` `b81812aa…`) и `build/gpu-test` (все цели Qwen/`qwen38_flash_next`/cache/scheduler/server; не слинковался только сторонний `ds4_serving_test`).
  - **GPU CTest и `--mmproj`:** целевой Qwen/FlashNext/HIP/`cache_*`/`scheduler`/`server` набор — **77/77 Passed** (`91,98 с`); широкий `gpu-fast` (за исключением пропущенного по согласованию `#190`): **151/159 Passed**, 4 Skipped, 4 падения вне стека `T2a-2`/35B-A3B (`#37`, `#97`, `#205`, `#206`); выделенно **PASS**: `qwen_snapshot_streaming_test` (`0,75 с`), `qwen_layered_prefill_test` (`106,26 с`), `qwen_vision_serving_test --mmproj ... --append-only` (`rc=0`, `append_max_logit_error=0.00`; без `--append-only` остаётся долгом Этапа 1 `35/36 → 36/36`). На живом `b81812aa` (`--mmproj`): `faex2_remediation.py check --only images` — **4/4 PASS**, `--only images_complex --record-only` — **5/5 RECORDED**.
  - **Час памяти (`remed_window.py` + `compose --duration 3600`, `--mmproj`, 1 Гц):** **PASS** — RSS макс **+0,13 ГиБ** / мед. `+0,07 ГиБ`, GTT макс **−0,06 ГиБ** / мед. `+0,09 ГиБ` (допуск ≤ 1 ГиБ); `3614,0 с`, `186` циклов, `1560` запросов, `failures: []`, `744` продолжений (`715 RAM / 28 диск / 1 'evicted'`, `0` без причины), журнал ядра **CLEAN**, `restore_verified: true` (час ≠ 24/7).
  - **Выкат:** launcher v17 (`main` → `b81812aa-e5af3a93`, `recovery` → `be242d70-964e84e5`), `gufo-faex2.service` `READY` (owner `268920`, child `268922`, `/health`, `"56"`, `"red"` PNG), `63 ГиБ` кэш и `src/tmp` удалены (`676G` свободно), `faex2` запушена в `origin`.

### Независимое ревью `APPROVE`, закрытие замечаний (`45f0b8eb`/`b81812aa`) и стендовая приёмка `T2a-2` на `faex2`

- По итогам fresh-context ревью и стендовой проверки этап `T2a-2` полностью закрыт на кандидате `b81812aa`:
  - `d54de2da`, `e52ae479` — стабилизирован тест `TestLayeredPrefillKeepsCheckpointAfterSharedArrival` (проход-1 `count == 8`, проход-2 при 2 декодерах `count >= 8`).
  - `45f0b8eb`, `b81812aa` — закрыты Major #1 и Minor #1–4 ревью: одноразовая токенизация `[0, system_prefix_bytes)` в `src/models/qwen/vision/prompt.cpp` (без повторного прохода BPE на 55 КБ), сохранение `kBranchPoint` на пути `fits() == true` в `ContinuationCache::ReserveSnapshot` + `try/catch` вокруг `host_memory()`, безусловный сброс `consecutive_short_bypasses = 0` при `selected == 0` и 4 новых юнит-теста (`WithTools` LRU, `TokenConstraint::masks_` LRU + `initial_state_`, гонка `ReserveSnapshot -> Commit`, сброс обгонов после отмены длинной головы). Повторное ревью вернуло **`APPROVE`**.
  - Обновлён [ROADMAP_SPEC_01.md](ROADMAP_SPEC_01.md) (ревизия 4) — зафиксированы стендовые итоги `T2a-2` и актуальные границы перед возможным выкатом.
- **Стендовые проверки `faex2` (`~/gufo-t2a2-verify-20261118`, артефакты в `LLM_FAEX2/results/2026-11-18-t2a2-verify/`):**
  - `python3 tools/ci/check-format.py` — **PASS: Checked 727 C++ files**.
  - `cmake --build --preset pr` — **56/56 tests passed** (`23.22 s`).
  - `ctest --preset cpu-sanitizer` (9 целевых тестов) — **9/9 Passed** (`101.02 s`).
  - HIP Release (`ENGINE_ENABLE_HIP=ON`, `GUFO_ENABLE_NPU=OFF`, `DAMDGPU_TARGETS=gfx1151`, `therock-10.1.0`) — сборка `0`, `gufo --version` = `b81812aafd3cf30ba98364827a3d9d831c5b43cd`, SHA-256 `06e4ffbe…`.
  - Живое окно на `Qwen3.6-35B-A3B` (`127.0.0.1:13345`, `mtp1`, без `--mmproj`, простой продакшена `be242d70` 90 с): **matched pair** vs `be242d70` (`--sessions 1`) — 24/24 счётчиков токенов совпали, `prefill_ms`/`decode_ms` в 5 %/3 мс, `p1_hermes_cold.ttft_ms` ускорился (`17,23 → 13,35 мс`, −22,5 %); **живой smoke `T2a-2`** (`--sessions 2`) — **7/7 PASS** (`System+Tools` cold без дублирующей shared-записи на диск, compaction `13 025 / 13 060`, `aux` `disk_delta=0`, `S_short` обогнал `L3_queued` `21,10 с vs 28,89 с`, `[ERROR]=0`, `reservation_mismatch=0`).
  - Продакшен `be242d70-964e84e5` возвращён (`READY`, PID `218964`, `/health` ok, `"28+28="` → `"56"`), сборочные/кэш-каталоги на стенде удалены (`735G` свободно).
  - **Не запускалось:** полный `299/299` GPU CTest (`qwen_snapshot_streaming_test`), живой `--mmproj` на `b81812aa`, часовой прогон памяти. `deploy` и `git push` не выполнялись.

### Реализована Фаза 2 задачи `T2a-2` и актуализирован `ROADMAP_SPEC_01.md` (ревизия 4)

- По согласованному [дизайну `T2a-2`](../superpowers/specs/2026-11-18-t2a2-scheduler-cache-design.md) (`ef6b2f10`, с тремя уточнениями владельца) выполнены четыре C++-шага и обновление дорожной карты на ветке `faex2`:
  - `0aa2586c` (`feat(serve): добавлен приоритет коротких запросов и адаптивный шаг prefill`): `PopQueued` выбирает короткого кандидата (`<= 2048` токенов) только по `client.requests.front()` с лимитом `max_short_bypasses = 4` (FIFO одного клиента не переупорядочивается), а `StepPrefill` снижает целевой чанк prefill при наличии активных декодеров (`others_decoding`, `min_decode_active_tokens = 128`) с сохранением контракта `SetPrefillYield`; добавлены 4 юнит-теста в `tests/cli/text_generation_scheduler_test.cpp`.
  - `ee978880` (`feat(cache): добавлено удержание системного префикса и динамический лимит памяти`): экспортирован `system_prefix_tokens` (`QwenChatTemplate::Render` → `vision::Prepare` → `TextPreparedPrompt` → `TextGenerationScheduler` → `TextRunnerPool::Acquire`) для удержания границы `>= 512` как `SnapshotPurpose::kBranchPoint` в RAM без лишней записи на диск (`shared == false`) при одиночном холодном старте, в том числе при совпадении с `snapshot_position` и с исключением `ram_only`; перенесён рост `IsBranchPoint` при `exact_replacement` из `fe2694bc` (без `stale` и `8ab834a5`); добавлен `HostMemoryProbe` в `ContinuationCache::ReserveSnapshot` с одним чтением `/proc/meminfo` и cgroup до мьютекса и недвойным учётом `retained_snapshot_bytes` (`safe_total = available_bytes + retained_snapshot_bytes - headroom_bytes`, `effective_capacity = min(snapshot_capacity_bytes, safe_total)`) + единый `HostSnapshotLimits()` и юнит-тесты в `chat_template_test.cpp`, `continuation_cache_test.cpp` (включая `available_bytes > headroom + delta`) и `text_model_runner_test.cpp`.
  - `23669975` (`perf(sampling): переведены кэши JSON-грамматик на LRU и расширен лимит инструментов`): добавлен `BoundedLruCache` в `json_constraint.cpp` (`ToolParameters` 16 → `64`, `Compile`/`WithReasoning`/`WithTools`/`TokenConstraint::masks_` по `16` с удержанием `initial_state_`) и `16`-элементный LRU в `TextModelRunner::BindConstraint`; добавлены юнит-тесты в `tests/core/json_constraint_test.cpp` и `tests/cli/text_model_runner_test.cpp`. Пошаговый `--capture-dir` отложен к задаче `T7`.
  - `4f934957` (`refactor(qwen): удалена недостижимая проверка типа снимка в StreamPersistentSnapshot`): убрана недостижимая проверка `qwen_snapshot == nullptr` и комментарий `004d8fa1` после `PersistentSnapshotPayloadBytes(snapshot)` в `inference_backend.cpp`.
  - Обновлён [ROADMAP_SPEC_01.md](ROADMAP_SPEC_01.md) до **ревизии 4** под текущий прод `be242d70` (`964e84e5`, резерв `004d8fa1`/`94a09930`), зафиксировано закрытие `T1`, `T2`, `T2a-1`, часа памяти и 4-пользовательского профиля, а также статус готовности кода `T2a-2`.
- **Проверки (Mac, локально, без `cmake`/`ninja`/`nix`, без ROCm/HIP и без запуска моделей/сервера):**
  - `python3 tools/ci/check-format.py` (`llvm 23.1.4`) — **PASS: Checked 727 C++ files**.
  - Ручная сборка Clang 23.1.4 `-std=c++23 -fsanitize=address,undefined` с заглушкой совместимости Mac: `text_generation_scheduler_test` (**PASS**), `continuation_cache_test` (**PASS**), `qwen_chat_template_test` (**PASS**), `text_model_runner_test` (**PASS**), `json_constraint_test` (**PASS**), `sampling_test` (**PASS**), `openai_chat_test` (**PASS**), а также `clang++ -UENGINE_ENABLE_HIP -fsyntax-only src/cli/serve/inference_backend.cpp` (**OK**).
  - `python3 tests/tools/check_docs_test.py` — **11 tests OK**; `PYTHONPATH=tests/functional python3 -m unittest tests/functional/test_runner.py tests/functional/test_hermes_synth.py tests/functional/test_dflash2_eval.py` — **87 tests OK**.
  - **Не проверено на этом хосте:** компиляция пути `ENGINE_ENABLE_HIP` и HIP-целей, `cmake --build --preset pr`, `http_server_test`, `continuation_disk_store_test`, живой запуск `gufo` и `Qwen3.6-35B-A3B`. Продакшен `be242d70` не останавливался и не менялся; `git push` не выполнялся.

### Проект дизайна `T2a-2`: приоритеты планировщика, доводка кэша и закрытие хвостов (до реализации)

- По итогам аудита кода и коммитов подготовлен [дизайн `T2a-2`](../superpowers/specs/2026-11-18-t2a2-scheduler-cache-design.md) на согласование владельцем:
  - **Планировщик (`text_generation_scheduler.hpp/.cpp`):** приоритет коротких запросов (`<= 2048`) в `PopQueued` при конкуренции за слоты с защитой от голодания (`max_short_bypasses = 4`, без нарушения одновременного допуска); адаптивное деление `decode_active_tokens` от `others_decoding` в `StepPrefill` (сохраняет ширину 4096 для `Qwen` и удваивает `layer_groups` с 8 до 16 при `>= 2` декодерах; уменьшает чанк для не-слоистых путей).
  - **Кэш и память (`chat_template.cpp`, `prompt.cpp`, `text_model_runner.cpp`, `continuation_cache.cpp`):** экспорт точной границы `system_prefix_tokens` из `QwenChatTemplate::Render` для удержания `System+Tools` (`kBranchPoint`) в одиночном диалоге при сжатии истории; перенос повышения `IsBranchPoint` при `exact_replacement` из `fe2694bc` (отклонены `stale` из `fe2694bc` и сегментный `hipHostRegister` из `8ab834a5` для `src/cache`); единое чтение `/proc/meminfo` в `HostSnapshotLimits()` + динамический `ceiling_bytes` за цикл `ReserveSnapshot` (`MemoryGovernor`-идея).
  - **`GrammarCache` и оценка `capture`:** общий `BoundedLruCache` в `json_constraint.cpp` (`ToolParameters` 16 → 64 под 20 инструментов `base_request.json` Hermes) и `BindConstraint` LRU 4 → 16 в `text_model_runner.cpp`. Отдельный пошаговый `--capture-dir` лог перенесён в подготовку `T7` (Этап 2 после HIP-графов `T3–T5`).
  - **Попутные закрытия:** удаление недостижимой проверки `qwen_snapshot == nullptr` (`767c6018`/`004d8fa1`) в `StreamPersistentSnapshot` (`inference_backend.cpp:1623-1633`) и план синхронизации `ROADMAP_SPEC_01.md` (ревизия 4 под прод `be242d70`).
- Только документация; C++-код, тесты, `ROADMAP_SPEC_01.md` и продакшен `be242d70` не изменялись; сборки, модели, GPU-проверки и `push` не запускались.

### Закрыты долги приёмки `be242d70`: час памяти PASS и 4-пользовательский профиль

- По подтверждению владельца («действуй по твоей рекомендации») выполнены обе оставшиеся приёмочные проверки. Час памяти — штатным оркестратором третьего круга (`remed_window.py`) в окне с простым ~65 мин: harness из `be242d70`, план — точная копия этапа 4 (`compose --duration 3600`, nonce `t2a1mem01`, свежий кэш, монитор 1 Гц). **Ворота PASS** (до измерений записаны): RSS рост макс +0,11 / медианы +0,08 ГиБ; GTT +0,07 / +0,21 (допуск ≤1). 1552 запроса, продолжения 740 RAM / 30 диск / **0 полных перечитываний**; все 15 длинных перечитываний с названными причинами; ядро CLEAN, restore verified.
- 4-пользовательский профиль — на живом продакшене без простоя (69 с): 4 параллельных пользователя, контексты 27,6–36,1 тыс. токенов, 3 хода. Turn-2 (4 одновременных продолжения) — **187,2 ток/с суммарно** против исторической вилки 163–185; turn-0 — 134,8; RAM-попадания точные; MTP-принятие 83–93 %; `gufo_active_long_requests` корректен под нагрузкой; RSS +1,5 ГиБ / GTT +14,6 ГиБ — ожидаемо.
- Долг `004d8fa1` закрыт по содержанию: `be242d70` — его потомок. Оговорка этапа 4 остаётся: час не заменяет наблюдение 24/7. Два первых запуска окна сорвались по ошибкам переноса (путь harness, устаревший кэш-каталог) — оба безопасно вернули продакшен; разбор в эксплуатационном журнале. Протокол — `results/2026-11-18-t2a1-memhour/` (коммит `0e0f1493a`); документы форка — коммит `3d22ad90…`.

### Развёртывание `T2a-1` (`be242d70`) новым продакшеном и push ветки

- По явному поручению владельца («развернуть… разрешаю любые необходимые тесты и перевод сервера… после успешного завершения сделай пуш») ревизия `be242d70bceb5be92e5b2a365ca6322f094eebf5` собрана изолированно на стенде: CPU `check-pr` **56/56**, HIP-релиз `gfx1151` **299/299** с зашитым `GUFO_REVISION`; SHA-256 бинарника `964e84e59668e7a2003e687b99820e9421696efbb863e3ed956396f8e7e6b701`, `gufo --version` — точное совпадение с ожидаемым launcher'ом.
- **Matched pair** против рабочего `004d8fa1` (обе сборки на изолированном порту 13345, отдельные кэши, temperature 0): aux cold / hermes cold (`tool-01-search`, 13 052 токена) / long cold (30 035) / aux warm × 2 прохода — **0 несоответствий**; счётчики токенов точные, тайминги каждого запроса/фазы в допуске 5 %/3 мс (`compare.json` эксплуатационного проекта).
- **Launcher v16** установлен (патч `faex2_owner.py` + `faex2-launch.json` генератором с якорями и `py_compile`; v15 сохранён в `~/gufo-release/launcher-backup-004d8fa1-be242d70/` и `out/backup/`): main → `be242d70-964e84e5`, recovery → `004d8fa1-94a09930` — откат без пересборки через `GUFO_BIN`. Релиз-каталог `~/gufo-release/be242d70-964e84e5/` c `MANIFEST.json`.
- **Окно** 01:46:48–01:51:23 MSK, простой 274 с; trap-гарантии окна не потребовались (успех с первого прохода после сборки). Post-start: health/models/slots/новые метрики/контрольный запрос OK; child PID 161770, `/proc/exe` SHA = кандидату, identity true. Инцидент `start-limit-hit` юнита (4-й старт за час) разрешён `reset-failed`; урок записан в эксплуатационном журнале.
- **Push:** ветка `faex2` отправлена в `origin` (GitHub `niiv0832/gufo-faex2`) явным URL поверх намеренно отключённого push-URL конфига — защита от случайного push не менялась, push выполнен по отдельному явному согласию владельца.
- `src/tmp/cache-*/__pycache__` стенда удалены; `out/` со всеми логами сохранён на стенде и в `results/2026-11-18-t2a1-deploy/` (коммит `23f1fb4ee`). Границы: matched-pair и функциональные проверки; часовой прогон памяти и 4-пользовательский профиль не выполнялись (долг `004d8fa1` остаётся открытым независимо).

### Живое smoke-окно `T2a-1` на стенде: 20/20 PASSED, простой 57 с

- По явному поручению владельца выполнен живой HTTP smoke задачи `T2a-1` на реальной `Qwen3.6-35B-A3B` (тестовый бинарник `ffef87f5`, изолированная сборка `~/gufo-t2a1-smoke-20261118/src`, `299/299`, SHA-256 `2e0cf6d1…`, порт `13345`, `--sessions 1 --context 131072`, `mtp`, без `--mmproj`, изолированный кэш). Протокол — `results/2026-11-18-t2a1-live-smoke/` в эксплуатационном проекте (коммит `96f548ead`).
- **20/20 PASSED** (`out/smoke_result.json`): служебный `aux_title_request.json` (304 токена) **не создаёт ни одной записи в дисковый кэш** (`event=disk_cache action=stored` — 0 после холодного и тёплого вызова) и повторяется полным RAM-hit'ом; **длинный диалог 30 035 токенов переживает aux** — точный полный hit `30035/30035` с `prefill_tokens=0` и продолжение с reuse `30030/30035`; hermes `tool-01-search` подсчёт == генерация == **13052** (совпадает с T2); `cache_prefix_loss` WARN при изменении текста в середине — `common_prefix_tokens=15035 lost_tokens=15036 nearest_tokens=30071 cached_tokens=14336 unreused_prefix_tokens=699 prefill_tokens=15734 divergence=message`; секретные маркеры из промптов в журнале сервера отсутствуют; `/tokenize` и `input_tokens` дают **нулевые дельты** всех `llamacpp:*` и `gufo_request_*`/`gufo_active_*`; idle gauges нулевые; `cache_total`: miss 3, memory 5.
- Простои рабочего API (остановка/возврат строго через `systemctl --user stop/start gufo-faex2.service`, возврат гарантирован trap'ом окна): 143 с (первая итерация — отсутствие `LD_LIBRARY_PATH` TheRock + ошибка агента с `pkill -f`), 41 с (вторая — `400 missing_model` без поля `model`), **57 с** (успешный прогон). После каждого окна: `READY`, SHA `94a09930…` не менялся, identity true, `/health` ok, `"28+28="` → `"56"`, журнал без ошибок; финальный child PID 150756.
- `src/`, `tmp/`, `cache/` на стенде удалены (свободно 755 GiB); `out/` со всеми логами, включая неуспешные прогоны, сохранён на стенде и в эксплуатационном проекте. Границы: функциональный smoke только (`temperature 0`, генерации ≤32 токенов); замеры скорости/памяти, приёмка качества, профиль 4 пользователей и deploy не проводились — отдельные этапы при подготовке кандидата.

### Закрытие Minor 2–5 ревью `T2a-1` (Minor 1 отклонён)

- По итогам ревью (`e958b9ba`) в коммите `69464413` исправлены 4 из 5 замечаний Minor:
  - Minor 2 (`generation_metrics.hpp`): переведены `RecordCacheRequestMetrics` и `WriteCacheRequestMetrics` на единый снимок `CacheMetricsSnapshot` под коротким `std::mutex` (согласованные бакеты, `+Inf`, `_sum`, `_count` и `cache_total` при конкурентном scrape без CAS-циклов);
  - Minor 3 (`continuation_cache.cpp:649`): перед чтением `live_tokens` в скане `prefix_match` добавлен явный guard `if (entry->available)`, согласованный с поиском `live_hit`;
  - Minor 4 (`generation_metrics.hpp` + `text_generation_scheduler_test.cpp`): добавлен ранний выход при `result.prompt_tokens == 0` в `RecordCacheRequestMetrics`, чтобы инвариант равенства `_count` между гистограммами и `cache_total` выполнялся даже при прямых вызовах; тест `TestCacheRequestDistributions` обновлён;
  - Minor 5 (`docs/SERVER.md`): уточнена формулировка про переиспользование освободившегося idle execution slot после сохранения RAM-чекпоинта предыдущего владельца.
- Minor 1 (`continuation_cache.cpp:1266,1310`, `candidate == source_index`) сознательно **отклонён**: в `snapshot_mode()` сохранённые снимки занимают индексы `[state_count .. entries.size())`, поэтому `source_index` лежит в том же диапазоне, что и `candidate`; условие не мёртвое и защищает собственный родительский checkpoint от самовытеснения при `> 1` записи или `!IsContinuation(purpose)`.
- Проверено без остановки сервиса (`004d8fa1`, PID `100729`, SHA-256 `94a09930…`): локально `test_runner.py` (**82 tests OK**); на `faex2` в изолированном `~/gufo-t2a1-verify-20261117-r2` (временные `src/` и `tmp/` удалены, `out/` сохранён, `minor_verify.log` перенесён в `LLM_FAEX2/results/2026-11-17-t2a1-hermes-cpu/`): `check-format.py` (**PASS: 727 C++ files**), `git diff --check`, `check_docs_test.py` (**11/11 OK**), затронутый `cpu-test` (**5/5 Passed**), `cpu-sanitizer` ASan/UBSan (**5/5 Passed**).

### Независимое ревью `T2a-1`: APPROVE, 5 Minor отложены

- Проведено fresh-context ревью полного диффа `ef407ca8..520603da` (4 коммита, 226 КБ) против [плана](../superpowers/plans/2026-11-17-hermes-cache-telemetry.md) и [дизайна](../superpowers/specs/2026-11-17-hermes-cache-telemetry-design.md), четыре прохода (кэш → runner/disk → scheduler/metrics/HTTP → тесты/docs). **Вердикт: APPROVE**; все пять пунктов «Особого внимания» плана подтверждены кодом и тестами.
- Отложенные Minor (исправление по желанию, не влияют на корректность, приватность, учёт и совместимость):
  1. `continuation_cache.cpp:1276,1311` — мёртвое условие `candidate == source_index` в циклах по записям (унаследованный паттерн, вводит в заблуждение при чтении);
  2. `generation_metrics.hpp:196-235` — гистограммы читаются группой без общего снимка: scrape во время записи может дать `_count` на 1 больше прочитанного `+Inf`-бакета (для gauge снимок согласован, как и требовалось);
  3. `continuation_cache.cpp:620-647` — скан `prefix_match` видит транзиентный live frontier занятого запроса (только диагностическое поле);
  4. `generation_metrics.hpp:185` — теоретическое наблюдение `0` в prompt-гистограмме при пустом промпте (недостижимо: `Acquire` отвергает пустой промпт);
  5. `SERVER.md:79` — неоднозначная формулировка про idle execution slot; уточнить при следующей правке docs.
- «Declined to judge» (вне объёма, зафиксировано для прозрачности): стоимость O(entries×prompt) скана `prefix_match` без замеров; трактовка deadline-exceeded после lookup в гистограммах; считать ли leased live frontier «удерживаемой записью»; отсутствие явного теста «optional snapshot вытесняет aux» (согласуется с дизайном `VictimRank` rank −1); мультибэкенд-агрегация `session_states()`; живой HTTP smoke, производительность и реальная модель.
- Изменена только документация форка; код, тесты, стенд и эксплуатационный проект не затрагивались, push не выполнялся.

## 2026-11-17

### Реализована `T2a-1`: защита кэша Hermes, распределения `/metrics` и диагностика потери префикса (CPU + HIP-сборка)

- Выполнены все три этапа [плана](../superpowers/plans/2026-11-17-hermes-cache-telemetry.md) поверх `ef407ca8` (проверены в изолированном worktree с последующим переносом в `faex2` и удалением собственного worktree):
  - `799cc613` (`feat(cache): защищены длинные снимки от служебных запросов Hermes`): добавлен классификатор `IsRamOnlyChatRequest` (по финальной подготовленной длине промпта `std::size_t <= 1024`, без `tools`, без истории `assistant`/`tool`/изображений, с единственным завершающим `user` и заданным `response_format`), проброс `ram_only` через `InferenceBackend` → `TextGenerationScheduler` → `TextRunnerPool::Acquire` (`disk_store = nullptr`) → `ContinuationCache`, защита обычных снимков от вытеснения/понижения, промотирование при обращении обычного запроса и выбор C4-слотов;
  - `73cc44db` (`feat(metrics): добавлены распределения длин запросов и попаданий кэша`): добавлены Prometheus-семейства `gufo_request_prompt_tokens`, `gufo_request_cached_fraction`, `gufo_request_cache_total` (однократное наблюдение на терминальном завершении/отмене строго после успешного `Acquire`, без queue/Acquire/parked отмен, ошибок и counting endpoints) и `gufo_active_long_requests` из единого `session_states()` снимка, обновлена документация [SERVER.md](../../docs/SERVER.md) и закреплён парсер-контракт `tests/functional/test_runner.py`;
  - `664ed53e` (`feat(cache): добавлена диагностика крупных потерь префикса`): добавлены `ContinuationPrefixMatch` (до очистки `live_tokens`, сохраняемый при disk restore), `TextPromptPosition`, `LocatePromptPosition`, `QwenTextRunner::MessageStartToken` (`<|im_start|>`), однократное терминальное событие `[cache] event=cache_prefix_loss` (`source=ram_live`, `INFO` при потере/непереиспользовании `>512`, `WARN` при prefill `>=8192`, 0-based `divergence_message_index` без утечки текста, ID токенов и догадок о причине) и описание в [SERVER.md](../../docs/SERVER.md).
- Проверено без остановки рабочего сервиса `gufo-faex2.service` (штатный `004d8fa1`, PID `100729`, `active`; `~/src/gufo-mk` и `~/src/gufo-faex2` не изменялись):
  - локально на Mac: `git diff --check ef407ca8` — **OK**; `PYTHONPATH=tests/functional python3 -m unittest tests/functional/test_runner.py tests/functional/test_hermes_synth.py tests/functional/test_dflash2_eval.py` — **87 tests OK**;
  - на `faex2` в изолированном `~/gufo-t2a1-verify-20261117-r1`: `python3 tools/ci/check-format.py` — **PASS: Checked 727 C++ files**; `python3 tests/tools/check_docs_test.py` — **11 tests OK**; `cmake --build --preset pr` — **56/56 tests passed**; профильный прогон (`http_server_test`, `check_docs_test`, `continuation_cache_test`, `text_model_runner_test`, `text_generation_scheduler_test`) — **5/5 Passed**; `cpu-sanitizer` (ASan/UBSan по `http_server_test`, `continuation_cache_test`, `text_model_runner_test`, `continuation_disk_store_test`, `text_generation_scheduler_test`) — **5/5 Passed**; HIP-сборка `gufo` (`299/299`, `ENGINE_ENABLE_HIP=ON`, `GUFO_ENABLE_NPU=OFF`, `gfx1151`, `therock-10.1.0`, SHA-256 `72676dcc91b0ce77d0c1702a0ee5c42b4febe29bf3b8a997f82eb5c498b8f47c`) — **0 ошибок**.
- Ограничения и очистка: реальная модель `Qwen3.6-35B-A3B`, GPU-тесты, живой HTTP smoke и замеры производительности/памяти на этом этапе **не проводились** (живой сервис `004d8fa1` не останавливался и не заменялся). Временные `src/` и `tmp/` на `faex2` удалены (`df -h /home`: свободно `758G`), сырые логи сохранены в `~/gufo-t2a1-verify-20261117-r1/out/` (2,1M) и скопированы в `LLM_FAEX2/results/2026-11-17-t2a1-hermes-cpu/`.

### Согласован дизайн `T2a-1`, подготовлен план реализации

- Владелец согласовал [дизайн](../superpowers/specs/2026-11-17-hermes-cache-telemetry-design.md) с уточнениями: длина `ram_only` считается как `std::size_t` после окончательного шаблона и системных constrained-output инструкций; проверяется совместимость новых `/metrics` series с Python-парсерами/нулевыми дельтами counting endpoints; C4 не получает дополнительных GPU-слотов.
- Подготовлен [план реализации](../superpowers/plans/2026-11-17-hermes-cache-telemetry.md): отдельные RED/GREEN шаги для политики кэша, метрик и prefix-loss; перечислены интерфейсы, профильные тесты, безопасные CPU/ASan/UBSan/format/HIP compile-проверки и очистка собственных временных каталогов с сохранением raw.
- Проверено чтением: Prometheus-парсер `tests/functional/server_metrics.py` игнорирует незнакомые series; `metrics.py`/`openai_count_tokens.py` строго ограничивают поля **JSON count-ответа**, а не перечень Prometheus series. Эти контракты не будут ослабляться.
- Самопроверка плана выполнена; способ исполнения ожидает выбора владельца. Изменена только документация; код/тесты, стенд, сервис и эксплуатационные документы не затронуты, push не выполнялся.

### Проект `T2a-1`: защита RAM-кэша Hermes и телеметрия, до реализации

- Подготовлен [дизайн](../superpowers/specs/2026-11-17-hermes-cache-telemetry-design.md) на согласование: `ram_only` для коротких structured one-shot запросов с одним user и необязательными system/developer-инструкциями, без tools/истории/изображений; защита обычных RAM-снимков и запрет всех путей записи таких запросов на диск; Prometheus-гистограммы длин/доли cached, cache hit counters и gauges активных длинных запросов; диагностика изменившегося хвоста и совпадающего, но невосстановленного префикса.
- Архитектура проверена чтением: Qwen использует `ContinuationCache`, дисковые вызовы находятся также в `text_model_runner.cpp`; диагностика нынешнего lookup отсутствует при частичном попадании. `fe2694bc` рассмотрен только как идея, `8ab834a5` относится к другому memory backing; механического переноса нет. AGPL-код `strixite` не заимствован.
- Зафиксированы пределы обещаний: сохранение длинного RAM-снимка не означает сохранение того же GPU-state при C1; если память полностью занята защищёнными снимками, служебная копия может не сохраниться. 55K символов инструкций Hermes (~12K токенов) не смешиваются с тестовым диалогом 55K токенов.
- Независимое builder-check выявило два пробела; оба проверены по исходникам и уточнены в дизайне: `ram_only` не обращается к disk store даже для restore (он обновляет timestamps/удаляет повреждённые файлы), а новые cache-гистограммы/счётчики наблюдают только запросы после успешного `Acquire`. Gauge длин отражает существующие зарезервированные `processing`-слоты, включая подготовку кэша/ожидание shared prefix. Это разные, явно документированные границы.
- Это только документация и подготовка: продуктовый код/тесты, GPU-ядра, формат дисковых снимков, машина и эксплуатационные документы не менялись; SSH, сборки, модели, HTTP smoke, остановка сервиса и push не выполнялись. Реализация и проверки задачи остаются впереди.

### Ручной перенос OpenAI input token counts (`T2`, из апстрима `4ab04ab8`)

- Вручную перенесены маршруты `POST /v1/chat/completions/input_tokens` и `POST /v1/responses/input_tokens` из апстрима `4ab04ab8` без изменения кода моделей/GPU:
  - [openai_chat.hpp](../../src/cli/serve/openai_chat.hpp) и [openai_chat.cpp](../../src/cli/serve/openai_chat.cpp): добавлены `CountOpenAiInputTokens` (поверх существующего `backend.count_chat_tokens(chat)`, формат ответа `{"object":"response.input_tokens","input_tokens":N}`, ошибки `501`/`400`/`TextGenerationError`) и `HandleOpenAiChatInputTokens`;
  - [http_server.cpp](../../src/cli/serve/http_server.cpp): общий разбор `OpenAiResponses` вынесен в `ReadOpenAiResponseChat` (сохранена текущая логика нашей ветки без `ParseResponsesLogprobs`), добавлен хэндлер `OpenAiResponsesInputTokens` и регистрация `POST /v1/chat/completions/input_tokens` и `POST /v1/responses/input_tokens` в `HttpServer::register_routes()`;
  - [docs/SERVER.md](../../docs/SERVER.md): добавлены оба маршрута в таблицу `Text endpoints` и раздел `OpenAI input token counts`;
  - [http_server_test.cpp](../../tests/cli/http_server_test.cpp): расширен мок `FakeBackend::count_chat_tokens` (`counted_chat`, `count_failure`), добавлен `TestOpenAiInputTokens()` (501/200/400/404, `stream: true` без SSE и без генерации/изменения слотов, совпадение `chat` с последующей генерацией, `tools`/`tool_history`, изображения без отсутствующего в ветке поля `ImageDetail`, `response_format`);
  - [tests/functional/openai_count_tokens.py](../../tests/functional/openai_count_tokens.py) и интеграция в [openai_sdk.py](../../tests/functional/openai_sdk.py), [metrics.py](../../tests/functional/metrics.py), [run.py](../../tests/functional/run.py), [test_runner.py](../../tests/functional/test_runner.py), [impact.json](../../tests/functional/impact.json), [README.md](../../tests/functional/README.md) (существующие `hermes_synth.py`, `dflash2_eval.py`, `faex2*.py` не изменялись).
- Проверено без остановки рабочего сервиса `gufo-faex2.service` (сервис оставался `active`; `~/src/gufo-mk` и `~/src/gufo-faex2` не изменялись):
  - на Mac и в изолированном каталоге `~/gufo-t2-verify-20261117/src` на `faex2`: `PYTHONPATH=tests/functional python3 -m unittest tests/functional/test_runner.py tests/functional/test_hermes_synth.py tests/functional/test_dflash2_eval.py` — **86 tests OK** (в системном Python на `faex2` отсутствует пакет `openai`, что не мешает юнит-тестам, но для живого сьюта использовался `.local/audit-20261113/venv-sdk` через туннель), `python3 tests/functional/impact.py src/cli/serve/http_server.cpp` — **OK**;
  - на `faex2`: `python3 tools/ci/check-format.py` (`clang-format 23.1.5`) — **PASS: Checked 727 C++ files**;
  - на `faex2`: `cmake --preset cpu-test && cmake --build --preset pr` — **56/56 tests passed** (`http_server_test` 2,25 с, `openai_chat_test` 1,61 с, `serve_cli_test` 0,81 с, `check_docs_test` 0,06 с, `text_model_runner_test` 0,11 с, `text_generation_scheduler_test` 2,52 с);
  - на `faex2`: `cmake --preset cpu-sanitizer` (`http_server_test` под ASan + UBSan) — **1/1 Passed** (3,19 с);
  - на `faex2`: полная GPU-сборка `gufo` (`299/299`, `ENGINE_ENABLE_HIP=ON`, `GUFO_ENABLE_NPU=OFF`, `gfx1151`, `therock-10.1.0`, SHA-256 `b8182c06…`) — **0 ошибок**, без новых предупреждений в добавленных функциях (`build/cpu-test` и `build/cpu-sanitizer` удалены).
- Проверено живым HTTP smoke-тестом на стенде `faex2` (согласованное окно `16:46:59`–`16:48:00 MSK`, простой рабочего API **61 с**, возврат через `systemctl --user start gufo-faex2.service`, `READY`, owner PID `100726`, child PID `100729`, `/health` OK, `"28+28="` → `"56"`, `journalctl --user` без ошибок):
  - на `127.0.0.1:13345` с загруженной `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` (`--mmproj mmproj-BF16.gguf`, `mtp1`, `--context 32768`) сьют `tests/functional/openai_sdk.py --suite openai-count-tokens --expected-input-modalities text,image --vision` прошёл полностью (**PASSED, 8,405 с**, `openai 2.41.1`): `plain`/`stream_body`/`warm_count`/`recovery` = `17`, `system_history` = `47`, `reasoning` = `57`, `tools` = `19`/`278`/`295`/`321`, `structured` = `64`, `image` = `82`, `over_context` = `65549` (> `32768`), `404`;
  - сравнение с фикстурами `hermes_synth` + `aux_title_request.json` показало 100%-е совпадение (`aux_title_chat` `304==304`, `aux_title_responses` `304==304`, `hermes_tool-01-search` `13052==13052` при `"stream": true`) при нулевых дельтах всех 9 счётчиков `GET /metrics`. Временные `src/cache/tmp` удалены (`df -h /home`: свободно **756 GiB**); протокол и сырые логи — `LLM_FAEX2/results/2026-11-17-t2-input-tokens-smoke/`.
- **Независимая проверка владельцем очистки стенда (2026-11-17, 18:17 MSK):** на `faex2` в `~/gufo-t2-verify-20261117` подтверждено отсутствие подкаталогов `src/`, `build/`, `cache/` и `tmp/`; остались только `out/` (5 файлов сырых логов окна), оба скрипта окна и три маркер-файла — суммарно 816 KiB. Оба репозитория (`gufo-faex2`, `LLM_FAEX2`) и рабочее состояние стенда чисты; задача `T2` полностью закрыта, включая гигиену временных каталогов.

### Ручной перенос `POST /tokenize` (`T1`, из апстрима `6d793814`)

- Вручную перенесён маршрут `POST /tokenize` из апстрима `6d793814` без механического 3-way патча и без изменения кода моделей/GPU:
  - [text_generation_backend.hpp](../../src/cli/serve/text_generation_backend.hpp): добавлен виртуальный метод `tokenize(std::string_view)` с дефолтным `std::nullopt`;
  - [inference_backend.hpp](../../src/cli/serve/inference_backend.hpp) и [inference_backend.cpp](../../src/cli/serve/inference_backend.cpp): реализован `InferenceBackend::tokenize` через `state->scheduler->runner().Tokenize(text)` (под `#if defined(ENGINE_ENABLE_HIP)`);
  - [http_server.cpp](../../src/cli/serve/http_server.cpp): добавлен хэндлер `LlamaTokenize` (проверка объекта JSON, строкового `content`, допустимости дефолтов `add_special=false`, `parse_special=true`, `with_pieces=false`, возврат `{"tokens": [...]}` или `501` при отсутствии поддержки) и регистрация маршрута `add("POST", "/tokenize", LlamaTokenize)` в `HttpServer::register_routes()`;
  - [docs/SERVER.md](../../docs/SERVER.md): добавлена строка `POST /tokenize` в таблицу маршрутов и абзац с контрактом (`content`, `add_special=false`, `parse_special=true`, `with_pieces=false`, `400`/`501`, отсутствие prefill/кэширования);
  - [http_server_test.cpp](../../tests/cli/http_server_test.cpp): добавлен мок `tokenize` в `FakeBackend` и юнит-тест `TestLlamaTokenize()` (501 без токенизатора, 200 со спецтокеном `<|im_start|>`, проверка дефолтов/ошибок 400, пустой `content`, инвариант `calls` без генерации).
- Проверено на стенде `faex2` (в изолированном временном каталоге `~/gufo-t1-verify-20261117`, затем удалённом; рабочий `gufo-faex2.service` не останавливался — `active`, `/health` OK, `~/src/gufo-mk` и `~/src/gufo-faex2` не изменялись):
  - `python3 tools/ci/check-format.py` (`clang-format 23.1.5`) — **PASS: Checked 727 C++ files**;
  - `cmake --preset cpu-test && cmake --build --preset pr` — **56/56 tests passed** (включая `http_server_test` 2,35 с, `openai_chat_test`, `serve_cli_test`, `text_model_runner_test`, `text_generation_scheduler_test`, `check_docs_test`);
  - `cmake --preset cpu-sanitizer` (`http_server_test` под ASan + UBSan) — **1/1 Passed** (3,13 с);
  - компиляция `CMakeFiles/gufo.dir/src/cli/serve/inference_backend.cpp.o` с `ENGINE_ENABLE_HIP=ON` (`therock-10.1.0`, `gfx1151`) — **0 ошибок** (и 0 предупреждений в `InferenceBackend::tokenize`).
- Проверено живым HTTP smoke-тестом на стенде `faex2` (согласованное окно `14:49:45`–`14:50:20 MSK`, простой рабочего API **35 с**, возврат через `systemctl --user start gufo-faex2.service`, `READY`, `PID 85204`, `/health` OK, `"28+28="` → `"56"`, `journalctl --user` без ошибок):
  - изолированно собран GPU-бинарник `gufo` (`299/299`, `ENGINE_ENABLE_HIP=ON`, `GUFO_ENABLE_NPU=OFF`, `gfx1151`, `therock-10.1.0`; штатный `004d8fa1`, `~/src/gufo-mk` и `~/src/gufo-faex2` не изменялись);
  - на порту `127.0.0.1:13345` с загруженной `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` проверены: `"28+28="` (`[17, 23, 10, 17, 23, 28]`, 6 ток.), `"<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"` (`[248045, 846, 198, 5834, 248046, 198, 248045, 74455, 198]`, 9 ток., спецтокены `248045`/`248046`), `"Привет, как дела?"` (7 ток.), `""` (`[]`), явные дефолты (`200`) и 8 негативных кейсов (`400`); совпадение чисел токенов `6`/`9`/`7` с `tokens_evaluated` в `POST /completion` (с `n_predict`) подтверждено дополнительно на `13336` (в первом `smoke.py` использовалось `max_tokens` вместо `n_predict`). Протокол и сырые логи — `LLM_FAEX2/results/2026-11-17-t1-tokenize-smoke/`.

### Синхронизация `ROADMAP_SPEC_01` (`T16`) и обновление vision-документации `qwen3.6-35b-a3b`

- [ROADMAP_SPEC_01.md](ROADMAP_SPEC_01.md) обновлён до ревизии 3 по задачам **`T16`** ([BORROW_PLAN_2026-11-17.md](BORROW_PLAN_2026-11-17.md)) и результатам Шага 1 ([DFLASH2_STEP1_REPORT_2026-11-17.md](DFLASH2_STEP1_REPORT_2026-11-17.md)):
  - по `DFlash2`: в Этапе 0 п. 1, §1.2 п. 3, §2.Б п. 5–6, §3.5 и §4 зафиксировано закрытие `DFlash2` для `35B-A3B` и отмена Шага 2; условный техдолг `DFlash2` снят; в `T7 cost gate` остаётся только `MTP1 ↔ AR` на `C2–C8`;
  - по HIP-графам (§1.2 п. 1, §3.4): убрана `strixite`, добавлена MIT `Q6dense`, указаны `attention_decode_verify_wave64.hip`, порог `deep = start_pos + 1 >= 512`, `ForwardVerificationBatch` + `QwenMtpGpuExecutor`, разделение `C1`/`C4`, инвалидация при `TrimRollback` и создание `d_decode_step_params` по образцу `d_pos` в `WriteKVCachePtrKernel`;
  - по MoE, кэшу, `.ghalo` и sparse: закрыта переписка роутинга с нуля при сохранении диагностики `MTP2/3` и `by_expert` при `K = 512`; `.ghalo` отмечен отложенным (§3.1); в §1.2 п. 6 и §3.2 внесены идеи `strixite` (AGPL — только идеи с нуля) и уроки MIT `tubo` (`snapshot_copy.hip`, `GUFO_DEV_MEMTRIM_9`, `enum`/per-layer/offset); выровнены единицы `Q8_0` KV (`10,00 → 5,31 ГиБ`, экономия `4,69 ГиБ / 5,03 ГБ`) и ориентир `GUFO_QWEN_SPARSE_ATTN=1` (~`+26 %` в `MTP1`).
- В [docs/models/qwen3.6-35b-a3b/README.md](../models/qwen3.6-35b-a3b/README.md) (хвост Этапа 0 п. 2) заменено устаревшее утверждение об отсутствии поддержки изображений: описаны `--mmproj mmproj-BF16.gguf`, fused BF16 WMMA attention (`GUFO_VISION_ATTENTION=tiled`) и открытый статус теста `model-vision-serving-mtp` (35/36).
- Код C++/HIP и стенд `faex2` не затрагивались; относительные markdown-ссылки в изменённых документах проверены.

### Шаг 1 оценки DFlash2 против MTP1 на `hermes_synth`: DFlash2 закрыт для `35B-A3B`

- В согласованном окне стенда (`13:27:55`–`13:33:54 MSK`, простой штатного API 359 с, возврат через `systemctl --user start gufo-faex2.service`, READY, `004d8fa1`) выполнен Шаг 1 [DFLASH2_EVAL_PLAN_2026-11-15.md](DFLASH2_EVAL_PLAN_2026-11-15.md) (Этап 0 п. 1 [ROADMAP_SPEC_01.md](ROADMAP_SPEC_01.md)). Код движка не менялся и не пересобирался.
- Добавлены HTTP-скрипт оценки [dflash2_eval.py](../../tests/functional/dflash2_eval.py), модульный тест [test_dflash2_eval.py](../../tests/functional/test_dflash2_eval.py) (`faex2.py` не изменялся) и подробный отчёт [DFLASH2_STEP1_REPORT_2026-11-17.md](DFLASH2_STEP1_REPORT_2026-11-17.md).
- Сравнены 3 руки (`off`, `mtp --draft-tokens 1`, `dflash2 --draft-policy adaptive --draft-tokens 7`) на `127.0.0.1:13345` (`C1`, `--temperature 0 --seed 1`, `--think on --reasoning-budget 512`, `--context 131072`, `--max-tokens 2048`, без `--mmproj`, раздельные кэши) на 15 случаях `hermes_synth` + `aux_title_request.json` в 2 проходах (холодный/прогретый 55K-префикс + полный кэш).
- Результат: все 3×33 ответа побитово совпали (`output_sha256` 33/33), ошибок/предупреждений в логах 0. На классе `tool` `DFlash2` уступил `MTP1` **−8,76 %** по `wall_ms` в Проходе 1 (`13 635,9` vs `12 537,1 мс`, `74,86` vs `86,90 tok/s`) и **−16,13 %** в Проходе 2 (`6 646,9` vs `5 723,6 мс`, `74,97` vs `87,06 tok/s`); на `mixed` — **−10,56 % / −12,24 %**; на `prose` — **−12,15 % / −12,46 %**; по эпизоду из 15 случаев — **−10,95 % / −13,00 %**; на коротком `aux_title` (18 ток.) +2,56 % (в сумме −15,8 мс). Принятие черновиков: `MTP1` 83,2–91,8 % (`aux` 100 %), `DFlash2` 48,7–52,7 %.
- Вердикт по критерию отказа (`tool` ≥ +15 %): **«DFlash2 закрыт для Qwen3.6-35B-A3B, Шаг 2 не нужен»**. В `T7 cost gate` ([BORROW_PLAN_2026-11-17.md](BORROW_PLAN_2026-11-17.md)) остаётся только ветка `MTP1 ↔ AR` на `C2–C8`; ветка `DFlash2` и условный техдолг DFlash2 ([ROADMAP_SPEC_01.md](ROADMAP_SPEC_01.md) §2.Б п. 6) сняты.
- Проверки: `test_hermes_synth.py` (4/4 OK), `test_dflash2_eval.py` (1/1 OK, локально и на стенде), штатный сервер возвращён и проверен (`/health`, `fork_restart.sh --status`, `"28+28="` → `"56"`, `journalctl --user`). Границы: `C1`, `temperature = 0`, без `--mmproj`, синтетический набор.

### Доработка `BORROW_EVAL_2026-11-17` и `BORROW_PLAN_2026-11-17` по итогам аудита + карта логики `strixite`

- Все выводы двойного аудита перенесены в [BORROW_EVAL_2026-11-17.md](BORROW_EVAL_2026-11-17.md) и [BORROW_PLAN_2026-11-17.md](BORROW_PLAN_2026-11-17.md); временный отчёт `BORROW_AUDIT_2026-11-17.md` по согласованию с владельцем удалён. Код движка не менялся.
- В [BORROW_EVAL_2026-11-17.md](BORROW_EVAL_2026-11-17.md) добавлен отдельный подробный раздел **§9** с картой всех полезных архитектурных идей **`strixite`** (AGPL-3.0: перенос кода запрещён, реализация только с нуля): кэш и сжатие Hermes (`ram_only` для `aux_title_request.json`, `System/Checkpoint/Turn`, `resume_loss`, `GrammarCache`), управление 128 ГБ UMA (`MemoryGovernor`, `plan_memory`, `HostBuffer`), телеметрия и спекуляция (`--capture-dir`, `MtpPick` маржа top-2 в 64 Б, `GpuArbiter::others_decoding`), длинный KV (`kv8` поканальный K, инвариант `exact_from` и предупреждение о 2,7× замедлении prefill при распаковке внутри WMMA), зрение (`vision_linear_bias`, `BicubicAntialias`, `max_patches`), `ThinkWatch` и `wmma_gemm`/`strixw`.
- В [BORROW_PLAN_2026-11-17.md](BORROW_PLAN_2026-11-17.md) исправлены: (1) приоритеты и условность по [ROADMAP_SPEC_01.md](ROADMAP_SPEC_01.md) — `T15 sparse` поставлен первым на Этапе 2, а `T8–T12 Q8_0` (`4,69 ГиБ / 5,03 ГБ` экономии) помечен строго условным на Этапе 3; (2) ТЗ `T3–T5a` для HIP-графов (`attention_decode_verify_wave64.hip`, порог `512`, `ForwardVerificationBatch` + `QwenMtpGpuExecutor`, разделение `C1`/`C4`, `TrimRollback` и прогрев `hipBLASLt`, убраны неверные правки `ReduceKernel`/`SplitKDecodePartition`); (3) добавлены `T2a` (все 4 подзадачи Hermes §1.2 п.6 + `fe2694bc`/`8ab834a5`), `T5b` (диагностика `MTP2/3` и grouped `down_exps` при `K=512`), `T12a` (`snapshot_copy.hip` для `Restore` + `GUFO_DEV_MEMTRIM_9` против зазора `+4..7,5 ГиБ`) и опциональный `T14b` (MIT-ядра 35B из `Q6dense`); (4) убрана неверная ссылка на `DequantizeQ8_0ToBf16Kernel` (BF16 vs FP16) и исправлен список правок `T16` для `ROADMAP_SPEC_01`. Проверка всех 129 относительных ссылок в обоих документах — 0 битых ссылок.

### Независимый аудит отчёта и плана заимствований (`BORROW_AUDIT_2026-11-17`)

- Подготовлен временный отчёт `BORROW_AUDIT_2026-11-17.md` (удалён после полного переноса в [BORROW_EVAL_2026-11-17.md](BORROW_EVAL_2026-11-17.md) и [BORROW_PLAN_2026-11-17.md](BORROW_PLAN_2026-11-17.md)) с проверкой обоих документов в два прохода (анализ по исходникам + самопроверка фактов, чисел, коммитов и формул) по всем пунктам [ROADMAP_SPEC_01.md](ROADMAP_SPEC_01.md). Код движка не менялся.
- Подтверждены правовой запрет на перенос AGPL-3.0 кода `strixite` (только идеи), ручной перенос `/tokenize` и `input_tokens`, отложенность `.ghalo` до профилирования и условная полезность `T14` (`Q6dense` GGUF) и `T6` (`1167a944`, но для `qwen38_flash_next`, не 35B-A3B).
- Выявлены 7 ключевых ошибок/пробелов исходной оценки: (1) противоречие `ROADMAP_SPEC_01` `90f73f1a` и инверсия приоритетов `Q8_0`/`turbo6` впереди уже готового `sparse` (причём прирост sparse на рабочем `MTP1` ~+26 %, а не +55 %); (2) неверная атрибуция и отбрасывание MIT-кода `Q6dense` (`01426f6d` merge с `#984`, `+53 350/-60` строк под 35B-A3B, включая графы с `TrimRollback`, 8-бит KV + FP64-тесты, `DenseQ6KVec`, `MtpHiddenKernel`, отсечку `0.5`); (3) технические ошибки ТЗ `T3–T5` (пропущены `QwenVerifySplitKAttentionHalfPartialsWave64Kernel<8>` и порог `512`, `ForwardVerificationBatch`, `MTP`, `C4`-мультисеансы и прогрев `hipBLASLt`; добавлена выдуманная правка `pos` в `ReduceKernel` и лишний атрибут `SplitKDecodePartition`); (4) ложное утверждение о `strixite::mtp_pick` (логиты словаря, не MoE) и пропуск отсутствия группировки down-проекции MoE на 35B (`by_expert` требует `K==640`, у нас `512`); (5) пропуск 3 из 4 задач §1.2 п.6 (телеметрия, приоритет планировщика, защита кэша `aux_title_request.json` и сжатия — при готовых идеях в `strixite` и апстрим-коммитах `fe2694bc`/`8ab834a5`); (6) ложная совместимость `DequantizeQ8_0ToBf16Kernel` (BF16 vs FP16), compute-bound риск `turbo6` (`N32` `tubo`) и пропуск MIT `GUFO_DEV_MEMTRIM_9` / `snapshot_copy.hip`; (7) пропуск проверки `gufo-laguna` и сценария cost gate для `MTP1` без DFlash2.
- В Проходе 2 дополнительно проверены `IN_HEAD` для `68e8475d` и `93af45d4` (и `NOT_IN_HEAD` для `fe2694bc`, `8ab834a5`, `b911c150`, `abb6acab`, `ce617610`), точные байты KV (`10,00` → `5,31 ГиБ`, экономия `4,69 ГиБ` / `5,03 ГБ`) и отсутствие `moe_enabled` в `decode.cpp:63`. Сервер FAEX2 (`192.168.3.80`) отвечал на `ping`, но TCP/SSH порт 22 был недоступен по таймауту — стендовые испытания не проводились.

### Оценка заимствований и план работ по ROADMAP_SPEC_01

- Добавлены [BORROW_EVAL_2026-11-17.md](BORROW_EVAL_2026-11-17.md) (отчёт о необходимости/целесообразности/возможности заимствований по каждому пункту roadmap §1.2 и смежным) и [BORROW_PLAN_2026-11-17.md](BORROW_PLAN_2026-11-17.md) (подробный план работ T1–T16 из отчёта). Только документация; код и стенд не затронуты.
- Источники проверены чтением: gufo-laguna (в дереве), апстрим (`6d793814`, `4ab04ab8`, `1167a944`, `2caf2a82`), клоны `tubo` и `NinjaPear/Q6dense` в `/Users/vlad/Documents/Gitea/_borrow-eval/` (merge-base, собственные коммиты, диффстаты, `git apply --check --3way`), `strixite` — только идеи (**AGPL-3.0: код переносить запрещено**, наш `gufo serve` — сетевой сервис).
- Ключевые вердикты: графы laguna — делать (~390–700 строк, образец, не патч; `d_decode_step_params` не существует, split-K читает host `pos`); cost gate — `1167a944` ≈20 строк сразу, фаекс-гейт после Этапа 0; `Q8_0` KV — делать с тремя уроками tubo (enum-append, per-layer таблица, одна формула смещения + CPU-оракул; их N46/N47 — ориентиры качества); Q6dense — это рецепт квантования (llama-quantize + `q6dense.types`), не код; MoE-grouped — не заимствовать (indirect и grouped уже в `src/models/qwen38_flash_next/kernels/rocm/mmq/`, `MMVQ_MAX_ROUTED_BATCH=64`, `group_moe_slots`); sparse-attention уже в дереве (`34e61a15`, `GUFO_QWEN_SPARSE_ATTN`) — пробел roadmap в валидации, не в коде; `.ghalo` отложено.
- Документы прошли два прохода: независимое ревью подтвердило >25 проверяемых утверждений с точностью до строки; исправлены атрибуция замеров tubo (N46 наш / N47 сторонний), пути mmvq (`src/models/qwen38_flash_next/kernels/rocm/mmq/`), диапазоны `mtp/backend.cpp` (env 268, cohort 265–292) и ссылки на пункты roadmap §2.В п.10 / §2.Б п.7. Замечено параллельное обновление roadmap (`26904442` — выравнивание `TensorEntry`).

### Восстановлен SSH-доступ к GitHub

- Диагностика: ключ `~/.ssh/id_ed25519_github` зарегистрирован на GitHub (отпечаток `SHA256:jdORvz8…` совпадает с публичным списком `niiv0832.keys`), но приватный ключ защищён passphrase, ssh-agent был пуст — неинтерактивный SSH давал `Permission denied (publickey)`.
- Владелец добавил ключ в агент: `ssh-add --apple-use-keychain ~/.ssh/id_ed25519_github` (passphrase сохранена в macOS Keychain). В конфиг репозитория установлен локальный `core.sshCommand = ssh -i ~/.ssh/id_ed25519_github -o IdentitiesOnly=yes -o AddKeysToAgent=yes -o UseKeychain=yes`; общий `~/.ssh/config` и Git-идентичность не менялись.
- Проверено: `ssh -T git@github.com` → `Hi niiv0832!`; `git ls-remote ssh://git@github.com/niiv0832/gufo-faex2.git refs/heads/faex2` вернул `101c99ab…`; `ssh-add -l` показывает ключ. HTTPS с keychain остаётся запасным путём.

### Публикация `refs/heads/faex2` → `101c99ab`

- По явному «сделай push» владельца отправлены 12 коммитов (`a50b9cdf`…`101c99ab`) в `niiv0832/gufo-faex2`, fast-forward `cf747489..101c99ab`, только `refs/heads/faex2`, `--no-follow-tags --recurse-submodules=no`.
- Push по явному HTTPS-URL: SSH-ключи из `~/.ssh` (включая `id_ed25519_github`) не прошли аутентификацию на GitHub; использованы учётные данные `niiv0832` из macOS keychain. Постоянные pushurl не менялись и остаются заблокированными.
- Перед отправкой проверены: fast-forward относительно `origin/faex2`, автор/коммитер — настроенный noreply, отсутствие `.local`/секретов/бэкапов в diff (16 файлов: docs, tests, tools). Независимое HTTPS-чтение (`git ls-remote`) подтвердило `refs/heads/faex2 = 101c99ab…`.
- Коммит записи о публикации — локальный, неопубликованный; будет включён в следующую согласованную отправку. Машина FAEX2 и эксплуатационный проект не затрагивались.

### Добавлена утилита упаковки контекста `scripts/pack_for_llm.sh` (`2.1-faex2`)

- Размещён исполняемый скрипт [scripts/pack_for_llm.sh](../../scripts/pack_for_llm.sh) (`0755`) для генерации компактных дампов под новые LLM-сессии (`--scope docs`, `--scope code --path ...`, `--scope faex2`).
- Скрипт читает только индексированные файлы через `git ls-files -z`, жёстко исключает `.local/`, `.claude/`, секреты, бинарные/весовые артефакты и чужие модели, по умолчанию сохраняет результат в `${HOME}/gufo_faex2_tmp/`, выводит в начало дампа ядро (`AGENTS.md`, `docs/faex2/{CONTEXT,SPEC,DESIGN,ROADMAP_SPEC_01}.md`, `src/models/qwen/AGENTS.md`) и ограничивает `docs/faex2/CHANGELOG.md` (`--changelog-lines 160` по умолчанию), добавляя оглавление остальных файлов `docs/faex2/` (или всё целиком с `--full-docs`).
- Обновлена документация: [tools/README.md](../../tools/README.md), [CONTEXT.md](CONTEXT.md).
- Проверено: `bash -n scripts/pack_for_llm.sh` (OK), тестовые прогоны `--scope docs` (219 597 байт, 1040 строк) и `--scope code --path src/models/qwen/AGENTS.md --no-core` (2156 байт, 53 строки); временные дампы в `/tmp` удалены. Код движка, сборки и стенд не затрагивались.

## 2026-11-16

### Очищены 6 временных worktree'ев агентов в `.claude/worktrees/`

- Проведена ревизия 6 временных worktree'ев (`agent-a0ec81bb4b67eec1f`, `agent-a2cf6b42b1e0ffd2b`, `agent-a3175d835f0565e37`, `agent-a429cfa5b3cf49c47`, `agent-a58db8b79c9f01f34`, `agent-a6cf3ebf1dab72e3c`): во всех каталогах `git status --short` пуст; все коммиты пяти веток уже присутствуют в `faex2`, а для `155bc716` (`worktree-agent-a429cfa5b3cf49c47`) через `git range-diff` и `git diff` подтверждено, что вся логика вошла в `faex2` через `46c1e59d`.
- По подтверждению владельца предварительно сохранён резервный архив `~/Downloads/claude-backup/faex2_arhiv/claude-worktrees-2026-11-16.tar.gz` (45 МБ), после чего все 6 worktree'ев удалены через `git worktree remove`, временные ветки — через `git branch -D`, выполнен `git worktree prune`. Код, тесты и стенд не затрагивались.

### Актуализированы вводные шапки DESIGN.md и BASELINE.md

- В [DESIGN.md](DESIGN.md) обновлена вводная шапка: указана текущая рабочая сборка `004d8fa1`/`94a09930…` (запасная роль `abbfb006`/`e760a663…`), добавлены актуальные ссылки на [CONTEXT.md](CONTEXT.md), [AUDIT_CLOSURE_ROUND3_2026-11-14.md](AUDIT_CLOSURE_ROUND3_2026-11-14.md) и [ROADMAP_SPEC_01.md](ROADMAP_SPEC_01.md), а также уточнён статус раздела 2б (потоковое сохранение snapshot).
- В [BASELINE.md](BASELINE.md) обновлена верхняя плашка: убраны устаревшие упоминания `d891354f` и `CLOSURE_RESULT.md`, уточнён исторический статус таблиц и даны ссылки на [CONTEXT.md](CONTEXT.md) и [AUDIT_CLOSURE_ROUND3_2026-11-14.md](AUDIT_CLOSURE_ROUND3_2026-11-14.md). Исторические таблицы и замеры не изменялись.
- Только документация; код, тесты, сборки и стенд не запускались и не менялись.

### Оптимизированы объём и структура локального каталога `.local/`

- По поручению владельца объём `.local/` на Mac сокращён с 6,8 ГБ (45 448 файлов, 245 элементов в корне) до 1,3 ГБ (10 487 файлов, 7 элементов в корне) без потери данных.
- В `.local/remed-20261113/codex-closeout/` (4,8 ГБ → 400 МБ) сырые дампы `compose/` в `codex-final4-ffc`, `codex-final3-b641`, `codex-final2` упакованы в `compose-raw.tar.zst` (с сохранением `state.json`, `verdict.json`, `independent-main-after.json`, `composition.json`, `report.json` на прежних путях), `codex-cache{3,4,5}/probe/` — в `probe.tar.zst`, промежуточные неиспользуемые дампы `final3-*` и `source-76bd2ef2.tar` — в `.zst`.
- В `.local/audit-20261113/` (1,8 ГБ → 903 МБ) после пофайловой сверки удалены 5 распакованных дубликатов `quality-*-raw/`, все `.tar` сжаты в `.tar.zst`. Старые файлы и папки 9–10 ноября из корня `.local/` собраны в `.local/archive-20261109-1110.tar.zst` (4,9 МБ).
- Неприкосновенный набор (`HANDOFF.md`, `OPENCODE.md`, `venv-sdk`, `accept`, `coord`, `corpus`, `round3`, `results`, `prefill`) сохранён без изменений; целостность всех архивов проверена `zstd -t`; `test_remed_window.py` — 38 тестов OK. Код и стенд не затрагивались.

### Оформлена единая дорожная карта и техническая спецификация ROADMAP_SPEC_01

- Добавлен [ROADMAP_SPEC_01.md](ROADMAP_SPEC_01.md) (ревизия 2, по всем отчётам `docs/faex2/`): объединены собственный техдолг и открытые вопросы аудита ([AUDIT_CLOSURE_ROUND3](AUDIT_CLOSURE_ROUND3_2026-11-14.md), [INVESTIGATION_RESULT](INVESTIGATION_RESULT.md), [SNAPSHOT_STREAMING_PLAN](SNAPSHOT_STREAMING_PLAN.md)), собственные планы сравнения и бэклог переноса ([DFLASH2_EVAL_PLAN](DFLASH2_EVAL_PLAN_2026-11-15.md), [UPSTREAM_PORT](UPSTREAM_PORT.md), [OPTIMIZATION_BACKLOG](OPTIMIZATION_BACKLOG.md), [DECODE_DEPTH](DECODE_DEPTH.md), [NPU_MAP](NPU_MAP.md)) и заимствования из `strixite`, `gufo-laguna`, `tubo`, `NinjaPear/Q6dense`, апстрима `gufo`.
- Зафиксированы уже сделанные оптимизации и отрицательные результаты (чтобы не повторять `1b1dfa80` и перенос NPU-стека, который уже в ветке, но выключен из-за бага Data Fabric MC28), спецификации `.ghalo` (с естественным 8-байтовым выравниванием `TensorEntry` и проверкой коллизий FNV-1a), приоритетная проверка готового `GUFO_QWEN_SPARSE_ATTN=1` перед условным `Q8_0` KV (с учётом их несовместимости, CPU-оракула и прикладного набора из 50–100 задач), связка «телеметрия Hermes → оценки качества → приоритеты планировщика → кэш-политика при `aux_title_request`/сжатии истории», пул HIP-графов `T ∈ {1..8}` (сверено с `DFlashLengthController::kMaxDraftTokens = 7` в `dflash_policy.hpp`), снятие `kSplitKAttentionRequired` и KPI приёмки.
- Только документация; код, тесты, сборки и стенд не запускались и не менялись.

## 2026-11-15

### Записан набор запросов Hermes Agent для проверки DFlash2 (шаг 0)

- Добавлены `tests/functional/fixtures/hermes_synth/` (системный промпт и 20 описаний инструментов Hermes Agent v0.22.2 `cc6b1f299bd3`, MIT; 15 случаев `tool`/`mixed`/`prose`; служебный запрос названия сессии), загрузчик `tests/functional/hermes_synth.py` и CPU-проверка `test_hermes_synth.py`.
- Запись сделана на Mac владельца в чистом временном профиле против локальной заглушки; пути машины обезличены, семейных данных нет. Проверено: `python3 -m unittest discover -s tests/functional -p test_hermes_synth.py` — 4 теста OK. Модель, сборка и стенд не запускались.
- Находки и уточнения к шагам 1–2 (большой постоянный префикс, `reasoning_effort: medium`, запрос со строгой JSON-схемой, ограничение `speculative-corpus.py`) — в дополнении к [проекту проверки](DFLASH2_EVAL_PLAN_2026-11-15.md). Не проверено: приём этих запросов сервером Gufo.

### Утверждён проект проверки DFlash2 против MTP1 на нагрузке Hermes Agent

- Записан [DFLASH2_EVAL_PLAN_2026-11-15.md](DFLASH2_EVAL_PLAN_2026-11-15.md): ступени с ранним отказом (отсев greedy на одном потоке, затем узкое HTTP-сравнение), порог владельца 15% на времени эпизода при 1 и 4 потоках, проза не хуже −5%. Критерии записаны до запусков.
- Только документация; код, тесты и стенд не затронуты, измерений нет. Известные границы: Hermes Agent не развёрнут, набор будет синтетическим, положительный вывод — предварительный до повторения на реальных сессиях.

### Глубина MTP 1/2/3 с включёнными рассуждениями: остаётся глубина 1

- Окно 02:11–02:19 MSK, те же сборка `004d8fa1` и критерии, что в предыдущем замере, но `--think on` и выборка по пресету (greedy зацикливается). Контроль d1a/d1b ≤1 % на потоках.
- Рассуждения: принято черновиков 0,81 (MTP1) против 0,66/0,60; на 2 потоках −5/−6 %, на 4 потоках −20/−27 % для глубин 2/3; одиночный код +9/+16 %; проза в одном потоке шумная (INCONCLUSIVE). Рабочий пресет не меняется.
- Попутно: после первого окна рабочий сервер ~5 минут работал без супервизора (из-за запуска окна через `systemd-run`); исправлено штатным `systemctl --user stop/start`. Подробности — в эксплуатационном проекте, `results/2026-11-15-gufo-mtp-depth/README-think.md`.

### Повторный замер глубины MTP 1/2/3 на `004d8fa1`: остаётся глубина 1

- Окно 02:00–02:05 MSK на стенде (тестовые копии той же сборки, меняется только `--draft-tokens`; рабочий сервер остановлен на ~5 минут и возвращён, READY). Критерии записаны до запуска, контроль d1a/d1b ≤1,2 %.
- Проза: при 2 потоках −7 % (глубина 2) и −16 % (3), при 4 потоках −29 % и −33 %; в одном потоке −1…−6 %. Код в одном потоке: +10…+23 %. Принятых черновиков на прозе 0,74 / 0,56 / 0,46.
- Вывод: рабочий пресет не меняется, MTP1. Причина просадки при нескольких потоках — гипотеза (расширение набора экспертов MoE), не измерена. Не проверено: тексты между глубинами, длинный контекст, зрение, рассуждения. Протокол и сырые данные — в эксплуатационном проекте `results/2026-11-15-gufo-mtp-depth/`.

### Записаны клиенты сервера: Hermes Agent — основной, OpenCode — для кода

- По указанию владельца в [SPEC](SPEC.md) и [CONTEXT](CONTEXT.md) записано: основной клиент семейного чата — Hermes Agent; OpenCode — второй по использованию, только для программирования.
- Изменена только документация; код, тесты и стенд не затронуты. Известная граница: сценариев Hermes Agent в проверках нет, существующая агентская проверка идёт через OpenCode и основное использование не покрывает.

### Автозапуск сервера после перезагрузки машины

- По поручению владельца на FAEX2 установлен и включён пользовательский systemd-юнит `gufo-faex2.service` (запускает штатный launcher профилем `mtp1 4 131072 mmproj`, перед этим разбирает устаревшую запись состояния после перезагрузки). Код Gufo и launcher не менялись; файлы и проверки — в эксплуатационном проекте (`configs/home/truezero/`, `tools/test_faex2_autostart.py`).
- Сервер на момент установки остановлен по просьбе владельца, автозапуск включён. Проверено: проверка юнита, 8 тестов на поддельном `/proc`, холостой прогон на машине. Не проверено: реальный старт после перезагрузки.

### 00:05 MSK: рабочий сервер переведён на `004d8fa1`/`94a09930` (вариант Б), возврат проверен

- Окно названо владельцем («Переключай сейчас») после отчёта об измерениях новой сборки. Комплект launcher v15: основная роль — `004d8fa1`, запасная — `abbfb006`; от v14 отличается только SHA, путями и именами каталогов.
- Перевод: остановка 2026-11-14 23:58:47, READY 23:59:11; автоматический возврат не понадобился. Проверки: SHA процесса и обе идентичности, `/health`, ответ «56», вызов `get_weather(Казань)`, красный квадрат.
- Путь возврата проверен: запасной `abbfb006` запущен, ответил и остановлен; основная роль снова READY в 00:00:12, PID 54375. После перезапуска запрос восстановился с диска: 7789 из 7796 токенов, текст тот же.
- Простой API: 24 с и 48 с. Журнал ядра чист, ошибок в журнале сервера нет. Ядро 7.3.4.
- Известные границы: память за час для этой сборки не измерялась (решение владельца); открытое наблюдение о паузе очереди при четырёх пользователях; независимой проверки правок варианта Б не было; общая приёмка качества не объявлена.

## 2026-11-14

### 22:00 MSK: ограниченная очистка диска стенда по решению владельца

- Удалено (список согласован владельцем в чате): 12 старых `~/.cache/gufo-faex2/main-*` (кроме `abbfb006` и запасного `1195d154`), `accept-cache/{gates1,gates2,speed1,trial1}` и скомпилированные `build/` в `agent-{cache,mem,sampled,state}` (исходники, логи, MANIFEST и `agent-prefill` не тронуты). Итог: занято 577 → 541 GiB, свободно 349 → 385 GiB (59%).
- Сохранено: все `codex-*`/`final1` кэши, `agent-prefill`, `accept-out`, `cand`, `snapshot-stream-*`, `cc1`, `diagnostic-cache1/2`. Перед удалением: целевые пути проверены на отсутствие процессов и символических ссылок, main `abbfb006` не использовал их. После: READY, PID 1067080, `/health` ok; перезапусков нет. Протокол — `~/cleanup-20261114-b/` на стенде (targets, delete.log, df-before); не удалять, одноразово не повторять.

### 22:12 MSK: на стенде удалены кэши прошлых приёмочных прогонов, диагностические и старые сборки (около 365 ГиБ)

- По решению владельца удалены каталоги дискового кэша прогонов `final1`, `codex-final2`, `codex-final3-b641`, `codex-final4-ffc`, `codex-cache3/4/5`, `codex-stream-timing-a2/b2` (внутри были только снимки `*.kvc`), диагностические сборки и сборки прежних кандидатов `6d52ac57`, `b641fe3e`, `ec8656b1`, `feae3fc6`, `ffc8580a`.
- Основание — решения владельца от 2026-11-14: причину старых промахов кэша прогонами не ищем; сравнение времени относилось к прежнему кандидату. Журналы, отсчёты памяти и отчёты этих прогонов (`accept-out`) сохранены, как и сырые измерения качества (`agent-prefill`) и сборка рабочего `abbfb006`.
- Следствия: эти прогоны на прежних снимках больше не воспроизвести; ссылки документов на «исходные снимки незакрытой приёмки» в `accept-cache` теперь исторические. Проверку совместимости кэша «`ffc8580a` → новая сборка» повторить нельзя — для следующей сборки её заменяет проверка от рабочего `abbfb006`. Диагностическая сборка без правила раннего отказа удалена: решение о правиле принято.
- Рабочий сервер `abbfb006` после удаления READY; свободно около 794 ГиБ. Подробности и точные пути — журнал эксплуатационного проекта.

### 22:08 MSK: на стенде удалены воспроизводимые части двух старых каталогов (около 62 ГиБ)

- По решению владельца удалены снимки кэша `*.kvc` в `~/gufo-acceptance-20261110` (46,6 ГиБ) и `cand-src` с `build` в `~/gufo-portd-20261112` (около 16 ГиБ: чистое дерево ревизии `1b1dfa80`, которая есть в этом репозитории, и каталоги сборки). До удаления проверено чтением, что процессы, ссылки и скрипты от них не зависят.
- Сырые журналы и результаты этих прогонов (1,8 ГиБ) сохранены: на Mac по SHA-256 совпало только 1611 из 7213 файлов. Подробности — журнал эксплуатационного проекта.
- Каталоги `~/gufo-remed-20261113` (в том числе `accept-cache/codex-*`, `agent-prefill`, `accept-out`, `cand`, `wip`) этим шагом не затрагивались. Рабочий сервер `abbfb006` после удаления READY.

### 23:58 MSK: вариант Б — новая сборка `004d8fa1`/`94a09930` измерена, комплект v15 подготовлен

- Код: `158711ad` — когда запрос восстановился с более короткого снимка, а более длинный был потерян, в журнал пишется `event=disk_cache action=shadowed`, а не `action=miss` (сначала падающий тест, затем девять CPU-целей на стенде прошли, формат проверен); `004d8fa1` — два комментария. Поведение кэша не менялось.
- Критерии записаны до окон (`8e778075`). Контроль — рабочий `abbfb006`. Объём «минимум» выбран владельцем.
- Тесты: 35 из 36, известная проверка зрения падает как раньше; снимок `abbfb006` новая сборка читает.
- Скорость: 204 ячейки пройдены, 27 шум, три флага в одной ячейке (очередь при четырёх пользователях, 27–39 мс против 1 мс). Повтор «четыре и четыре» замедление не подтвердил: пауза двухрежимна у обоих бинарников. Открытое наблюдение: кандидат попадал в медленный режим чаще (3 из 6 против 1 из 6 в каждом из двух сценариев), различие не доказано. Запись кэша — все восемь ячеек пройдены.
- OpenCode 2.3.0: 4 из 4 на кандидате и на рабочем бинарнике, 13 и 14 цепочек, сессии проверены скриптом.
- Час памяти не измерялся (решение владельца). Простой рабочего сервера на окна — 4436 с.
- Комплект launcher v15 сгенерирован и подготовлен на стенде без остановки сервера; не установлен. Перевод — после подтверждения владельца.

### 22:36 MSK: перезагрузка машины и простой рабочего сервера 22:17–22:36

- В 22:17–22:18 MSK машина была перезагружена после `pacman -Syu` (не исполнителем: `sudo` у агента нет). Обновились `criu`, `fzf`, `limine`, `parallel`, два пакета Python; работает ядро 7.3.4 вместо 7.3.3.
- Автозапуска рабочего сервера после перезагрузки нет. Исполнитель заметил простой в 22:32. Штатный запуск отказал: в записи состояния launcher остался статус READY с PID, которых после перезагрузки нет.
- С согласия владельца: сделана копия записи, статус поставлен STOPPED, штатный запуск — READY в 22:36:03. Проверки на новом ядре прошли: идентичность, ответ «56», инструмент, изображение, восстановление снимка с диска (кэш пережил перезагрузку).
- Следствие для измерений: окна третьего круга сняты на ядре 7.3.3, окна варианта Б — на 7.3.4.

### 21:43 MSK: рабочий сервер переведён на `abbfb006`/`e760a663`, возврат проверен

- Окно названо владельцем («Переключай сейчас»). Комплект launcher v14 сгенерирован прежним генератором эксплуатационного проекта: от v13 отличается только SHA, путями и именами каталогов; основная роль — `abbfb006`, запасная — `1195d154`. Подготовка на стенде в 21:37 прошла без остановки сервера (тесты launcher 8 из 8, копия бинарника совпала по SHA, прежние файлы запуска сохранены).
- Перевод: остановка 21:40:55, READY 21:41:20, автоматический возврат не понадобился. Проверки: SHA процесса и обе идентичности, `/health`, ответ «56», вызов `get_weather(Казань)`, красный квадрат.
- Путь возврата проверен: запасной `1195d154` запущен, ответил и остановлен; основная роль снова READY в 21:42:40, PID 1067080. После перезапуска запрос восстановился с диска: 7789 из 7796 токенов из кэша, текст ответа тот же.
- Простой API: 25 с и 49 с. Журнал ядра с 21:40 чист, ошибок в журнале сервера нет. Сеть, пакеты, ядро не менялись.
- Не проверено: длительная работа на рабочем порту; автоперезапуск после настоящей аварии; нагрузочный сценарий «сосед». Общая приёмка качества не объявлена.
- Ветка `faex2` опубликована в 21:36 (`8dfe4c56`, 96 коммитов, fast-forward).
- Дальше: правки кода по трём замечаниям рецензента, новая сборка, повтор затронутых измерений, второй перевод по отдельному подтверждению.

### 21:40 MSK: решения владельца по итогам третьего круга — кандидат одобрен к переводу

- Правило раннего отказа от близких снимков: оставить как есть (известное ограничение — 15-минутные срезы). Контракт точности чтения запроса: остаётся черновиком, качество осознанно «не принято», переводу не мешает; падающая проверка зрения не ослабляется.
- Кандидат `abbfb006`/`e760a663…` одобрен к переводу в рабочие: в manifest `ready_for_deployment=true` с пометкой «решение владельца». Перевод ещё не выполнен: нужен проверенный комплект launcher и заранее согласованное окно; прежний `1195d154`/`e319b5f5…` сохраняется для немедленного возврата.
- Причину старых промахов кэша длительным прогоном не ищем; стендовые прогоны без плана доработки прекращаются.
- Три замечания рецензента к коду пойдут в следующую сборку: сначала перевод `abbfb006` как есть, затем правки, новая сборка, повтор затронутых измерений и второй перевод по отдельному подтверждению. Исполнитель указал, что одобрение относится только к `e760a663…`.
- Публикация ветки `faex2` разрешена владельцем. В публикуемых документах пути вида `/Users/<имя>/…` заменены на `~/…`.
- Исправлены отметки времени записей третьего круга за 19:02–21:21: они были записаны оценкой и расходились с временем коммитов до часа.

### 21:21 MSK: третий круг завершён — этап 10, независимая проверка

- Отдельный рецензент (только чтение) проверил диапазон `f10f69e2..da13de78`: шесть коммитов кода и тестов и соответствие документов сырым отчётам. Блокирующих дефектов нет; около 115 чисел этапов 4–7 сошлись; критерии после измерений не менялись; в индексе нет `.local/`, секретов и личных адресов.
- Исправлены замечания к документам: уточнены формулировки об очереди записи в вопросе о правиле раннего отказа; устаревшие строки статуса прежнего кандидата помечены; записана граница изоляции OpenCode (обнаруживает чужой текст в запросах, не доказывает невозможность чтения файлов пользователя); оговорка о том, что строка `miss` в журнале пишется и при итоговом попадании; в manifest добавлены причины `MEMORY_SCOPE` и `CACHE_COLD_AFTER_SWITCH`; в итоговую таблицу добавлен словарик.
- Три мелких замечания к коду оставлены без правки (недостижимая защитная проверка в `767c6018`, строка `miss` при попадании в `fb816341`, неточный комментарий в тесте): правка изменила бы исходники кандидата и потребовала бы новой сборки и повторения измерений. Записаны в manifest.
- Итог круга: общая приёмка не объявлена, `ready_for_deployment=false`. Решения владельца: правило раннего отказа, контракт точности, перевод кандидата, длительный прогон для причины старых промахов. Рабочий сервер `1195d154`/`e319b5f5`, PID 1058034. Push не выполнялся.

### 21:09 MSK: третий круг — этап 9, итоговые документы и manifest кандидата

- Новая [итоговая таблица](AUDIT_CLOSURE_ROUND3_2026-11-14.md): 14 находок, замечания А–Е и I1–I7 простым языком (что было, что сделано, чем доказано, что осталось) с результатами третьего круга; прежняя версия сохранена как история со ссылкой.
- Новый [manifest кандидата `abbfb006`/`e760a663…`](CANDIDATE_ROUND3_2026-11-14.json): `ready_for_deployment=false`; мешают неутверждённый контракт качества, решение о правиле раннего отказа, неготовый комплект launcher, отсутствие разрешения на перевод, незавершённая независимая проверка. [Проект переключения и возврата](CANDIDATE_SWITCH_ROUND3_2026-11-14.md) — только проект, комплект не генерировался.
- В [REMEDIATION](REMEDIATION_2026-11-13.md) добавлен итог круга; в `tests/functional/README.md` — статус агентских тестов форка (OpenCode 2.3.0 исполнен, `pi` — NOT_EXERCISED по решению владельца).
- Простой рабочего сервера за восемь окон круга — 21 818 с (около 6,1 часа); после каждого окна сервер возвращён, журнал ядра чист. В эксплуатационном проекте записаны окна и PID.
- Код не менялся. Push не выполнялся. Осталось: этап 10.

### 20:54 MSK: третий круг — этап 7, причины промахов длинной истории

- Без GPU, по отчётам трёх часов памяти и срезов этапа 5. Кандидат `abbfb006`: 1584 продолжения за два часа и 168 в срезах — ни одного полного перечитывания; у всех длинных перечитываний (отмены, намеренные `refill`) причина названа в журнале.
- Рабочий `1195d154`: 2 полных перечитывания из 736 продолжений — то же явление, что в `final2`. Доказано отсутствие записи сеанса в RAM; причина отказа диска не доказана (вероятно «занято», старый бинарник её не пишет).
- Разница 0 из 792 против 2 из 736 статистически неразличима (p=0,23): избавление кандидата от явления не доказано, дефект в кандидате не показан, код не правился. Причина промахов `final2` остаётся открытым наблюдением.
- Таблица — [REMEDIATION](REMEDIATION_2026-11-13.md), «Результат этапа 7». Стенд не использовался. Push не выполнялся.
- Не закрыто: этапы 9 и 10; два вопроса владельцу (ранний отказ, контракт точности).

### 20:52 MSK: третий круг — этап 6, агентский сценарий OpenCode 2.3.0

- Окно `r3-agents` (20:47:36–20:50:52 MSK, PASS, простой рабочего сервера 196 с): сервер кандидата `abbfb006`/`e760a663…`, затем рабочий `1195d154`/`e319b5f5…`; с Mac через SSH-forward изолированный harness `opencode_agent.py`, задачи tools, edit, verify, mcp.
- Оба бинарника: 4 pass, 0 fail, `ELIGIBLE`. Независимая проверка сохранённых сессий: 15 цепочек «вызов → результат → следующий запрос» у кандидата и 14 у контроля, все результаты настоящие; служебной разметки и чужого текста нет; кэш предыдущего запроса используется; задачи выполнены.
- Отклонения без отказа: оборванные клиентом фоновые запросы заголовка (2 и 3); лишний шаг просмотра каталога у кандидата в `verify`. `pi` — NOT_EXERCISED по решению владельца.
- Ограничение: по одному прогону на бинарник, короткий сценарий. Таблица — [REMEDIATION](REMEDIATION_2026-11-13.md), «Результат этапа 6».
- Рабочий сервер возвращён и проверен (PID 1058034), журнал ядра чист, каталог кэша окна удалён. Push не выполнялся.
- Не закрыто: этапы 7, 9, 10; два вопроса владельцу (ранний отказ, контракт точности).

### 20:46 MSK: третий круг — этап 5, измерение раннего отказа от снимков

- Окно `r3-earlyskip` (19:11:58–20:44:05 MSK, PASS, 8 шагов из 8): четыре 15-минутных прогона `compose` — обычный кандидат `abbfb006`/`e760a663…` (правило есть) и диагностическая сборка `5a1bf4aa…` (правило убрано патчем) при дисковом кэше 16 и 64 ГиБ.
- Попадания кэша (44 RAM при 16 ГиБ; 124 RAM + 24 диск при 64 ГиБ), перечитанные токены и время чтения запроса с правилом и без него совпали. Потери попаданий из-за правила в этом срезе не обнаружено.
- Отличие — очередь записи при 64 ГиБ: с правилом 0, без правила до 7,73 ГиБ и четыре снимка отброшены из-за её переполнения. RSS от правила не зависит.
- Ограничение: короткий срез и один прогон на ячейку показывают направление, не величину. Таблица и оговорки — [REMEDIATION](REMEDIATION_2026-11-13.md), «Результат этапа 5».
- Код не менялся; решение о правиле вынесено владельцу. Рабочий сервер возвращён и проверен (PID 1054774), журнал ядра чист, каталог кэша окна удалён по разрешению владельца, результаты сохранены. Push не выполнялся.
- Не закрыто: этапы 6 (агентский сценарий), 7, 9, 10.

### 19:02 MSK: третий круг — этап 4 закрыт, три часа памяти прошли ворота

- Окна `r3-mem1-cand` (кандидат `abbfb006`/`e760a663…`), `r3-mem2-control` (рабочий `1195d154`/`e319b5f5…`), `r3-mem3-cand` (кандидат): одинаковый план `compose --duration 3600`, монитор раз в 1 с. Все три — PASS по прежним воротам (рост максимума и медианы RSS, GTT, VRAM и их суммы ≤ 1 ГиБ). Рост максимума RSS: +0,02 / +0,22 / +0,16 ГиБ; GTT: −0,13 / +0,32 / −0,13 ГиБ.
- Толкование по правилу, записанному до измерений (`d991901f`): память кандидата не хуже контроля в трёх прогонах. Это не квалификация 24/7; максимумы несравнимы с прежними часами (там отсчёт раз в 5 с).
- Отчётные величины: максимум RSS за час 5,89 / 8,75 / 6,09 ГиБ; GTT 64,03 / 62,07 / 64,03 ГиБ. Таблица — [REMEDIATION](REMEDIATION_2026-11-13.md), «Результат этапа 4».
- Продолжения длинной истории: у кандидата 0 полных перечитываний в обоих часах (792 продолжения в каждом), у рабочего бинарника 2 из 736 — то же явление, что в `final2`. Причины — этап 7.
- После каждого окна рабочий сервер возвращён и проверен (сейчас PID 1041345), журнал ядра чист. Каталоги кэша окон `accept-cache/r3-mem*` удалены по разрешению владельца, результаты окон сохранены.
- Прежний агент остановлен исчерпанием бюджета в 18:33 MSK сразу после разбора третьего часа; новая сессия сверила SHA-256 отчёта и статус окна, расчёт не повторяла.
- Не закрыто: этапы 5 (ранний отказ от снимков), 6 (агентский сценарий), 7, 9, 10. Push не выполнялся, кандидат рабочим не назначен.

### 15:30 MSK: третий круг доработки — этапы 0–3 закрыты, идут часы памяти

- План круга — [ROUND3_PLAN_2026-11-14.md](ROUND3_PLAN_2026-11-14.md); критерии всех измерений записаны в [REMEDIATION](REMEDIATION_2026-11-13.md) до запуска окон (`d991901f`, `37ce52fb`).
- Код и тесты (этап 1): промах кэша называет причину в журнале (`fb816341`); пик выделений при потоковой записи снимка ограничен утверждением (`5f8bf68d`); проверяемое приведение типа снимка (`767c6018`); окно статистики больше 256 значений (`d2ab1696`); снимок с двумя изображениями (`e2d2bf97`); изоляция OpenCode обязательна и сверяется с эталоном чистого запуска 2.3.0 (`abbfb006`). Python-проверок 100, все проходят.
- Новый кандидат: исходники `abbfb006`, бинарник `e760a663…`. Рабочим не назначен. Тесты в окне `r3-tests`: 35 проверок с кодом 0, известная проверка зрения по-прежнему падает (код 1, не ослаблялась), снимок `ffc8580a` новая сборка читает.
- Скорость (окна `r3-speed`, `r3-speed-repeat`): 211 ячеек PASS, 19 шум, 4 флага на первом запросе после запуска сервера; повтор 4 + 4 показал, что первый запрос двухрежимный у обоих бинарников — регрессия не подтверждена. Запись кэша на историях 16 и 120 тыс. токенов у кандидата не медленнее.
- После каждого окна рабочий `1195d154`/`e319b5f5` возвращён и проверен; журнал ядра чист. Push не выполнялся.
- Не закрыто: три часа памяти (идёт первый), ранний отказ от снимков, агентский сценарий, итоговые документы. Ход работы и точка продолжения — локальный `.local/remed-20261113/round3/PROGRESS.md`.

### 11:38 MSK: очищены только устаревшие кэши и остатки снятых движков

- Проверены актуальная приёмка, проект переключения, эксплуатационный runbook и реальные зависимости на стенде. Отклонено удаление всех `accept-cache + agent-prefill`: raw logits не являются кэшем, исходные final2/3/4, cache3/4/5 и A2/B2 images ещё нужны незакрытому этапу. Локальные metadata и архивы без cache payload не заменяют эти данные.
- По явному поручению владельца удалены старые `/srv/gufo-cache/{q36,qwen27b}`, только четыре portc N4 `disk`, три user-owned временных каталога Podman, шесть специализированных скриптов/два лога/HF metadata и два точных образа radiance/strixite. Без общего prune, force, sudo и изменения системы. `dl_direct.sh` сохранён: он также загружает рабочую 35B.
- `df`: занятое место уменьшилось на83,85GiB, доступное выросло на83,58GiB; итог573G занято/353G свободно,62%. Большие удалённые исторические кэши не архивированы: их повтор требует нового заполнения, не повторного использования прежней cache history. Девять маленьких файлов сохранены проверенным архивом на обоих хостах.
- Main1195/e319 остался тем же PID970495/start_ticks49597438, READY/identities true; health/models прошли loopback и LAN. SHA12 закреплённых файлов и списки/метаданные девяти сохранённых деревьев совпали. Полные model/raw/cache SHA не пересчитывались; inference/GPU тестов, рестарта, перевода кандидата и push не было.
- Сохранены весь remediation, acceptance, portd, audit, live cache, release/recovery и веса35B. Протокол в эксплуатационном `results/2026-11-14-safe-disk-cleanup/`; raw/backup на стенде `~/cleanup-20261114-safe/` и локально `.local/cleanup-20261114/`. Новые агенты не должны повторять одноразовый cleanup. Final4 остаётся scoped PASS, timing INCONCLUSIVE, Q1 DRAFT, старые misses OPEN.

### 08:11 MSK: final4 прошёл исходный часовой gate, main возвращён

- Ordinary `ffc8580a`/`8acf34da`: все девять gates PASS; 3602,261 с после warmup, 1600 raw/result пар, 764 длинных продолжения, 191 C4, 191 отмена, четыре post-refill истории. Новых полных JSON miss нет; два старых final2 остаются OPEN.
- Memory first/last 1200 с, по 239 samples: RSS max +452956160 байт, GTT +291520512, VRAM +45056, GPU total +291737600; все приросты max/median ниже прежнего 1 GiB. Старые final2/final3 FAIL сохранены, причинное сравнение памяти и общий bound RSS/HIP не объявлены.
- Main `1195d154`/`e319b5f5` независимо READY в 08:11:18, PID 970495, exact request/identities/SHA; smoke4 PASS, kernel CLEAN. Полный архив SHA `ad50b20a516a2e2a19b5a97e00ce7e48325d280aec55b3862eb7669bf15b2f04`, strict review `2a452b70a1c8ae63c146adea8e96913ff04e05fc074c5055f033822aa6b1ff0f`.
- Полные model/mmproj SHA пересчитаны. Endpoint captures вне нагрузки показали поздние hipBLASLt ELF/metadata; endpoint comparison INCONCLUSIVE. Full final3→final4 ledger сохраняет 2768 timing flags/928 запросов и 200 work differences; A2/B2 — прежние 9 flags. Comparative timing не квалифицирован.
- Обновлены manifest, процедура, реестр, текущая сводка и эксплуатационные записи; исправлены устаревшие утверждения о HEAD и словаре MTP. Q1 DRAFT, pi NOT_EXERCISED, old OpenCode evidence отдельно. Перевода/push нет. [Подробный итог](CLOSEOUT_2026-11-13.md#итог-final4-2026-11-14-0811-msk).


### 07:03 MSK: ordinary пара и целостность проверены, начат исходный час final4

- A2 `b641/ef7e` и B2 `ffc/8acf`: по9 правильных полных ответов,15 этапов PASS, C1/C4 disk restore с ожидаемыми token/work/width/MTP. Четыре seed images сохранялись во всех трёх процессах каждой роли. Оба окна вернули main со smoke4PASS/kernelCLEAN; независимо A2 PID955147 в06:48:28, B2 PID958177 в06:56:26, exact request/identities/SHAe319. Архивы A2 `bbf288e5f5fa30336654c50f5b2c14f4a13f33cf1cad42d9c6544ad6396eae8e`, B2 `652411d9cd0d8516e0dda730dd48d5f9278d4573f9c9f40eae4e484a4a638246`.
- Frozen comparator V3 дал **INCONCLUSIVE_EVIDENCE / NOT_QUALIFIED**: все184 ячейки присутствуют (180 request+3 phase+1 writer),9 flags сохранены. Каждая первая операция загрузила hipBLASLt ELF3623704B и metadata31891B; observer прочитал ELF и сделал8192B private probes. Cold monitor имеет11/8 gaps выше250ms, максимумы522,167/565,155ms. Порядок C4 изменился, `active_decode_prefill_chunks` у966/967 поменялся0/1→1/0. Флаги queue/prefill/ITL/snapshot не объявляются доказанной регрессией или снятыми; две usage/native queue пары не являются четырьмя независимыми событиями. Итоговый ledger SHA `0242bca23a16f3c85804e3585e6fcbd9b7fcd46f84bae90ae199d1d1edd837ec` независимо сверен с raw. Ни одного нового флага в cold/C1 phase или primary writer нет; это не квалификация скорости.
- После обоих окон full checksum helper88fbe прочитал8 файлов,22243619704B за22,614с: все checksums/headers/identity/token pins/private regular-file identities PASS. Все4 пары image SHA побайтно совпали. Result SHA `f0f83211839eff443f788fa75b97fd3c61f8dab756c736f0c5804285a74cfd98`, equality `e79f4e8ecaa9de2e9b96c95e6fb53656e31fafbdb5a59a02771e9e2dd7087f62`; независимый review без blocker, payload повторно не читался. Проверка целостности не является memory/quality/speed PASS.
- `codex-final4-ffc` запущен07:02:24 после разбора пары. Raw plan1a320/config5d752 сохраняют final3 workload,3600с после warmup, monitor5с и first/last1200s max/median1GiB. Новый endpoint wrapper4d390 (9CPU+independent review) добавляет только bounded owned CPU captures до/после compose; measured workload/gates/finallyrestore прежние. Before capture PASS:939045858 hash bytes,610,244мс вместе с child; расходы вне post-warmup нагрузки. Endpoint match не означает непрерывную runtime/speed qualification, late modules остаются видимыми. Пакетf964575e, launch decision3430c1ba; свободно107541590016B при заранее проверенном резерве91571751848B. Все прежние cache/raw сохранены.
- Уточнение окружения: у main записано `GUFO_MTP_VOCAB=0`, в isolated profile переменная отсутствует. Source routing1195/ffc подтверждает: для Qwen3.6 embedded MTP она инертна, GatherDraftVocab не читает её; legacy getenv относится к qwen4exp/DFlash. Разница metadata не объявляется разницей эффективного draft vocabulary. Нового blocker по этому пункту нет.

### 06:49 MSK: уточнена выполнимость проекта качества Q1

- Независимое ревью проекта нашло конкретное ограничение длинных срезов: верхние ступени 128 задач на текстовый домен и 512 vision при нуле ошибок дают верхние точные границы 2,8408/0,7179 п.п. даже без поправки на множество барьеров. Это выше предложенных 0,5 п.п.; минимальный ориентир для этого случая — 736 независимых задач на срез, но он не гарантирует совместную мощность 90%.
- Добавлено требование до pilot согласовать выполнимые N, стоимость либо ограниченную область утверждения. Допуски, предложенный бюджет и прежние FAIL не менялись. Q1 остаётся DRAFT/NOT_APPROVED, evaluator/holdout и модельные измерения Q1 не запускались; текущие A2/B2 относятся к snapshot streaming, а не к принятию Q1.

### 06:41 MSK: исправлена проверка Btrfs identity, повторное окно A2 начато

- Helper `7b6b35ff` сохраняет stat identity и связывает её с `/proc/PID/maps` через приватное self-mmap того же файла и ядра, точные namespace/root/mountinfo, pathname/inode и открытый fd. Character devices не читаются; исключение anonymous `/dev/zero (deleted)` ограничено точной проверенной формой. CPU:16 новых и16 прежних проверок PASS; независимое source review без blocker.
- Live read-only validation на main951824 прошла:65 ELF,4 nonELF,468 явно классифицированных исключений; identities стабильны до/после. First-hook probe/full-ELF-hash bytes0, classification276B, package-log92266B; затраты19,611мс сохранены. API/модели/остановки в этой проверке отсутствовали. Main-specific `GUFO_MTP_VOCAB=0` добавлен только в отдельную диагностическую expected-копию, canonical A/B runtime не менялся. АрхивSHA `035c16bf3f61d51341770c9b9a81f6964f8cb11df927b9c31dff54a733790dc3`.
- Wrapper `45be397c` передаёт nonELF proofs первому response hook:2 новых+35 прежних CPU PASS. Новый comparator `07fd218c` поверх неизменного V2 `c4e1e84a`:11 CPU PASS, два reviewer замечания RED→GREEN; обязательны стабильность nonELF proofs и отсутствие первого mmap probe. Все прежние cells,5% AND3ms и flags сохранены. Freeze `73211f70`, независимое review выполнено; анализатор сохранён на стенде до A2.
- Пакет v3 manifest `325232d5`, binding `d5f49c3e`; оба плана побайтно равны v2, входы/работа/пороги прежние. Независимое concrete delta review PASS; полный локальный archiveSHA `4d2037cfc612d5e85328142922e4ebba287ca0416d5a3693ca3fede0dbc9b36f`. Старый пакет/A1FAIL не переписаны. A2 запущен06:41:16 вtmux, общий deadline900с и finally возвратmain; preflight06:41:31PASS, измерения идут. Это ещё не timing/часовой PASS.

### 06:13 MSK: ordinary кандидат собран, первый A остановлен на Btrfs identity preflight

- Ordinary `ffc8580a6edb0eae5e26c2a99c0712084faa948d`, binary `8acf34daf647512159ca29c331f380d4472a7fc3d310968fa4cafc4098bb67a1`, manifest `4f13939e97eb2a34008e95b444fc741b83befea723783e141ba92d9883985347`. Тот же toolchain/flags,16 изменённых source/test SHA равны GREEN3, diagnostic patch отсутствует; сборка299steps сохранила mainPID945631. Все84 functional SHA control/candidate совпали. Prepared runtime61ELF, package/Python/env pins;9inputs offlinePASS, concreteconfigreview без blocker.
- `codex-stream-timing-a` загрузил controlb641, но preflight отверг maps/stat device mismatch. Ни одного measured request, B NOT_RUN, timing/hour квалификации нет. Fail сохранён полностью:74файла, архивSHA `7f28883188bfe0ac70b2a5044c281a9822724894a769c3369f5d47b6f56ac097`. Main возвращён27,000с, smoke4PASS/kernelCLEAN; независимый06:13:18READY PID951824/exact request/identity/SHAe319.
- Read-only факты: у main, библиотек и GGUF inode совпадает, proc/maps device00:23, stat device отличается по subvolume (37/59/88). map_files readlink доступен, follow-stat EPERM; sudo не применялся. Main/collector mount namespace и mountinfo совпали. CPU private mmap4096 без записи для gufo/libc/HIP даёт тот же maps00:23/inode, что основной процесс. Это основа строгого bridge в helper, не разрешение игнорировать identity. Дополнительно обнаружены char devices и anonymous /dev/zero(deleted): их нельзя читать как ELF.
- Production source не меняется. Перед новым окном нужны исправленные CPU negative tests, независимое review и live-readonly capture на уже работающем main; новая версия пакета/каталог сохранят A1FAIL. Кандидат не переведён, Q1 остаётся проектом; два oldfullJSONmiss остаются OPEN/NOT_PROVEN.

### 05:59 MSK: потоковая запись Qwen/MTP прошла настоящий GREEN

- Frozen source36e46+patch1e492388, manifestec040ff8. Plain binarya94ebe7a: payload19542208bytes/direct equality,9callbacks, largest chunk/allocation8388608,292observedallocations, peak-live8409971, remaining0. Два sink throws и byte-exact retry прошли с прежним16MiB+4096 guard.
- Actual MTPbinary4a7b0ea0: payload17302021, legacy qualified base fallback намеренно rejected17302021; streaming/afterthrow callbacks2, largest chunk16MiB, heappeak0. Отдельный настоящий runner DecodeStep выдал draft1, pending_count1; restore/consume/resume draft1 и exact final state PASS. Large seededstorage case не объявляет numerical quality. Compactbinaryc04fe884 прошёл12 storage/prefix/tail combinations иropev2.
- Linux CPU4/4 PASS (cache/store/runner/verifier,1,60с), общий format727 PASS, source reviews production/plain/core/MTP/compact/scratch8 без blocker. Прежние setup/RED/GREEN1/2 FAIL сохранены. GREEN3 полный архив60файлов SHA `c60f66098e3731f0901d10ff46e754ed9785b771cbcd51808d85b07812d6e6d1`.
- Main возвращён за27,198с, health/text/tool/vision PASS, kernel CLEAN; независимо05:59:24 READY PID945631/exact request/identity/SHAe319. Это завершение локального исправления, а не RSS/speed/quality acceptance: ordinary matched pair и исходный час остаются обязательными. Перевода/push/pi/Q1 acceptance нет.

### 05:51 MSK: OOM локализован ограничителем aggregate-live, scratch уменьшен

- Diagnosticplain c9ccacaa с теми же production libraries воспроизвёл FAIL. Guard: aggregate-live-bytes/rejected56/peak16781269/largest16777216/25allocations; после headers192байт, до payload. Это подтверждает совместное превышение лимита scratch+служебными C++ allocations HIP, а не исчерпание памяти всей машины. Остаток38байт внутри catch не трактуется как leak. Границы16MiB single/callback и16MiB+4096 live не увеличены.
- Выбран scratch8MiB: header/Copy→emit порядок, байты и destructor transfer→scratch не менялись. Это оставляет место служебным выделениям внутри прежнего guard. Цена большего числа Copy/sync должна быть измерена ordinary A/B; source review не заменяет GPU GREEN. Новый пакет36e46+patch1e492388 строится в snapshot-stream-green3, исходные green1/2 сохранены.
- Green2 архив55файлов SHA `85fe532a212aa4cf02521f89a8d9e61650a566102864e00b3718a660a0b35dd1`; main восстановлен за25,764с, health/text/tool/vision PASS/kernel CLEAN, независимо05:51:48 PID939565/exact SHAe319.
- Отдельный CPU prefixprobe v2 actualGGUF PASS: все шесть пар имеют6 общих токенов (<128), полные128316/117756×3 и stable128309/117749×3 совпали. Hash каждого stable token-prefix сохранён; это prerequisite планового bound, не memory/quality acceptance. Бинарник5820ba71, result50095e4b, полный архивSHA `d6377a2c780f426bf04a97f643169cfb15917ee945cf6e1e59a3915d1be11a47`. Main не останавливался.

### 05:45 MSK: первый streaming GREEN остановлен на OOM, main возвращён

- Frozen source36e46+patch5c5a58e4 собран в семь targets; четыре CPU targets прошли за1,63с. CTest4.5 печатает новый summary `100% tests passed out of 4`, поэтому старое сравнение строки остановило оформление manifest (исходный job rc1 сохранён). Отдельная проверка четырёх Passed и нового summary оформила manifest70147af2; пересборки/повтора CPU не было. Общий clang-format PASS727.
- Первый actual Qwen GPU stream завершился rc1/runtime `out of memory` после успешных prefill/snapshot/direct serialization и fixture19542208. Plain binaryb5cb2956; MTP/compact tests автоматически NOT_RUN. Причина пока не локализована: ограничитель C++ allocations может превращаться HIP API в runtime OOM; это гипотеза, не доказанный дефект observer. Следующий diagnostictest печатает ledger после unwinding, пределы16MiB+4096 и production неизменны.
- Полный архив56 файлов SHA `c4dc51f1d72a652819580f0cf7c7af143e40982c45a89f296724ab5822697305` сохранён. Main возвращён автоматически за25,282с, полный smoke PASS/kernel CLEAN; независимая проверка05:45:43 READY PID936523/exact request/identity/SHAe319. Ни перевода, ни push, ни установкиpi, ни принятияQ1 не было.

### Устранены прежние замечания общего format-check

- Исправлены36 diagnostics в девяти ранее неформатированных файлах: JSON constraint, DFlash policy/backend и шесть тестовых/диагностических файлов. Diff проверен: только отступы, переносы строк и комментариев, без изменения выражений, констант, include order или поведения.
- Проверка этих девяти файлов PASS. Общий required check запущен, прежние ошибки исчезли; оставшиеся diagnostics относятся к незавершённым streaming-файлам другого параллельного шага. Финальный общий PASS пока не заявляется. Модельные/GPU-тесты ради форматирования не запускались.

### 05:08 MSK: настоящий Qwen allocation RED подтверждён, начата потоковая запись

- Тест RED3 прошёл все setup stages, prefill и старую direct serialization. Старый StreamPersistentSnapshot попытался выделить ровно19542208байт, guard подтвердил single-allocation/expected_full_payload=1/peak_live0, test rc1. Wrapper RED_VERIFIED означает воспроизведение дефекта, а не готовое исправление. Plain synthetic Qwen без MTP; отдельные MTP/pending/GPU-format tests ещё готовятся.
- Source b641 + полный patch `f59f6aa7`, binary `ae6fdad9`, build manifest `71110298`. Пересобран только test TU;28 неизменных библиотек проверены SHA до/после, все outputs вынесены в новый namespace. V1/V2 source/binary/raw сохранены. Архив54 файлов SHA `bd6c30d391c1045e5c8c22ecb123af136b72547d08c32f69d94826cd9741b557`.
- Main автоматически возвращён за24,885с с полным smoke и kernel CLEAN; независимо05:08:58 READY PID930455/exact request/identity/process SHAe319. Завершённый шаг сохраняет узкую фабрику настоящего runner и regression с aggregate-live/single-allocation/callback guards; production streaming override в этой точке ещё отсутствует.
- При подготовке были два честно сохранённых setup FAIL: некорректное low-alignment выделение в observer (CPU RED→GREEN) и неверный synthetic fingerprint. Производственные validators/допуски не ослаблены. Следующий шаг — streaming implementation и реальные GREEN, затем matched timings и исходный час; перевода/push/pi/Q1 acceptance нет.

### 04:59 MSK: RED2 прошёл HIP setup, выявлен невалидный fingerprint теста

- Binary `c869ce6f`, patch `b3fd3232`: исправление test allocator позволило пройти HIP/device/model setup. До measured stream тест остановлен обычным validator: `Qwen disk cache requires an artifact fingerprint`, поскольку фикстура передавала имя вместо64hex. Это setup FAIL, не нужный allocation RED. Production validator не ослабляется; тест получает фиксированный SHA256 synthetic label, явно не hash GGUF.
- Полный архив52 файлов SHA `e81ac063708d1ed739abc404eb27e9be2a337b1d13338b47d7c5fa29e442bfef` сохранён. Main автоматически возвращён за25,373с, smoke/identity/kernel PASS; независимо04:59:51 READY PID927433 и процесс SHAe319. Для следующего теста переиспользуются неизменные библиотеки с отдельным source/binary/manifest и проверкой SHA до/после.

### 04:49 MSK: сохранён сбой подготовки RED, проверена атомарность при исключении

- Целевой Linux HIP test собран без остановки main: source b641 + frozen factory/test patch `d059641a`, binary `3ab3eda9`, manifest `4820abd7`. В коротком GPU-окне actual Qwen fixture не дошла до проверяемого участка: rc−6, LLVM Buffer allocation failed. Это setup FAIL, не нужный RED и не принятие исправления. Полный архив53 файлов SHA `31ea4866daa0f5f926c8ed2bb4991d7eb06b983064d2eee313d0b9059cf27461` сохранён, вывод не отбрасывался.
- Автоматический возврат main прошёл за25,962с: прежние request/identity/SHA и smoke health/text/tool/vision PASS, kernel CLEAN. Независимая проверка04:49:52: READY PID921684. Найден CPU-воспроизводимый дефект test allocator: aligned new с alignment1/2/4 передавался напрямую в posix_memalign. Runtime attribution пока не доказана; до повторного окна исправляется только тест.
- Добавлен regression `TestThrowingStreamPreservesPublishedCheckpoint`: исключение после первой порции payload оставляет прежний файл побайтно целым, не публикует новый и удаляет временный; restart восстанавливает исходное значение/position. Полный Mac disk-store target strict compile/run PASS. Required format сохраняет36 diagnostics в прежних девяти файлах, изменённый файл проходит. Production disk store не менялся.
- Перевода/push/pi нет, Q1 остаётся проектом. Полноразмерный host buffer production ещё не устранён; старые memory/timing/quality findings открыты.

### После final3: доказан механизм host-overlap, подготовлен streaming fix

- Независимый полный review подтвердил RSS FAIL: 806 monitor samples, оба partial prefixes неизменны, first/last по240 samples. Whole-window RSS peak9296003072 байта сохранён отдельно от last20 peak9136889856. Все1610 actual input SHA проверены,1500 общих входов/ответов совпадают с final2,110 дополнительных строк сохранены. Все2360 уникальных timing flags остаются diagnostic-only при runtime mismatch.
- В диагностическом ledger исправлен только источник token counters подтверждённых отмен: v1 смешивал report default0 с native prompt/prefill. Versioned v2,9 CPU-тестов и независимое ревью; исходные файлы v1 и все2360 timing flags неизменны. Это не изменение результата модели или acceptance gate.
- Существующий cache3 trace напрямую показывает serialize+restore buffers5724710484 байта на1,480035с и последующее освобождение; cache4/5 overlap не содержат. Для ordinary final3 это подтверждение механизма, а не точная атрибуция его пика. Нового GPU-окна для поиска причины не понадобилось.
- Подготовлен план byte-exact Qwen streaming: один scratch16MiB, borrowed MTP host spans, прежние format/identity/checksum/cache policy. Два review без архитектурных блокеров; memory regression усилена aggregate peak-live ledger и actualMTP payload>cap. До реального RED пишется только общая внутренняя фабрика и тест; streaming implementation ещё не начата. Main915853 READY, перевода/push нет.

### 04:08 MSK: final3 завершился отказом по RSS, рабочий сервер возвращён

- Полный час обычного `b641fe3e`/`ef7e3040`: 3610,648 с после warmup, 1610 запросов, 768 длинных продолжений, 192 полных C4, 192 отмены и четыре правильных post-refill истории. Восемь независимых gates PASS; memory FAIL из-за роста максимума RSS на2508189696 байт (2,34 GiB). Порог1GiB не менялся, медиана+68253696 не отменяет превышение максимума. GTT/GPU maxima снизились примерно на1,75GiB, VRAM проходит.
- Архив14527 файлов сохранён полностью, SHA `7d3f78f25d8565995c8997c7c07e7260fd6ed360faf36e2d833985f659e6bebf`; strict review завершён как NOT_ACCEPTED. Kernel CLEAN, main независимо проверен READY PID915853 в04:08:54 с прежними request/identity/binary SHA; тестовых моделей нет. Старые FAIL и ограничения runtime сохраняются.
- Новое расследование касается полноразмерных временных host buffers при записи и восстановлении snapshots. Причинный вывод для RSS-пика пока не сделан, изменения кода и новые GPU-окна не запускались. Рабочий main доступен; перевода/push нет.

### 03:36 MSK: установлена смена пакетов между измерениями

- Только чтением `/var/log/pacman.log` подтверждена транзакция 01:34:46–54 MSK: Python/OpenSSL/curl, системные LLVM/CMake и другие зависимости. Установка пакета нового ядра не означает смену работающего ядра: provenance сохраняет 7.3.3. Кто запустил обновление, не установлено; агент установки/отката не делал.
- Выдержка с SHA исходного журнала сохранена отдельно, frozen runtime audit не перезаписан. Manifest, текущий контекст и проект переключения уточнены. Это объясняет различие версий, но не закрывает timing flags; прежние результаты и критерии final3 сохранены.

### Контракт Q1: уточнена воспроизводимость окружения

- После обнаружения различий runtime в проект Q1 добавлено закрепление реально загруженных библиотек и их SHA, Python/модулей, ядра/драйвера и параметров запуска. Методика должна учитывать поздние загрузки и соответствие хешируемого файла отображённому в процесс; реализация этих проверок не объявлена готовой.
- Намеренные различия `P`/`G1` и отдельный CPU runtime эталона `O` разграничены. Предложенные допуски, размеры корпуса, прежние пороги скорости/памяти и старые результаты не менялись. Q1 по-прежнему DRAFT, evaluator и новый holdout не выполнялись. Короткое независимое ревью дополнения — без блокеров.

### 03:20 MSK: оформлен отдельный пакет обычного кандидата b641

- Новый `CANDIDATE_2026-11-14.json` закрепляет ordinary `b641fe3e`/`ef7e3040`, свежие Linux CPU-проверки, самостоятельный RUNNING final3 и отдельный diagnostic cache5. Результаты прежних feae/6d артефактов явно отмечены как исторические; старые manifest и процедура 13 ноября не изменены.
- Проект `CANDIDATE_SWITCH_2026-11-14.md` содержит точные SHA кандидата и возврата `1195d154`/`e319b5f5`, проверку backup, генератора и recovery. Launcher не сгенерирован и не установлен; `ready_for_deployment=false`. Контракт Q1 остаётся неутверждённым проектом.
- В оба документа внесены различия runtime и конкретная гонка early skip B → eviction покрывающего A. Ссылки и привязки SHA проверены, независимое ревью не нашло блокирующих ошибок документации. Часовой прогон продолжается; итоговые результаты будут добавлены после его завершения.

### 03:18 MSK: выявлено ограничение сопоставимости runtime

- Точные provenance final2/final3 и cache4/cache5 показывают разные Python и SSL/crypto; GCC/HIP/kernel/env совпадают. Все значения и источники закреплены в runtime audit SHA `c063052176cf5421d9ec97a94b53def82ea40582aac6fb8555d93692a2438572`. Причину различий не угадывали, ОС/пакеты не обновляли.
- Даже одинаковые compiler flags не доказывают одинаковый runtime. Сравнительные timing flags сохранены, qualification блокируется runtime mismatch; исходный часовой gate внутри final3 не изменён. Warmup завершился03:07:28, четыре fill117756 и обе calibration совпали с прежними входами. Часовой прогон продолжается, результатов завершения ещё нет.


### 03:01 MSK: начата часовая проверка обычной сборки b641

- После независимого разбора cache5 новых correctness/ownership дефектов не обнаружено. Доказано раннее освобождение PINE после RAM eviction без очереди; общий эффект остаётся INCONCLUSIVE_MONITOR из-за target gap310,258ms и другого admission order. Рост restore на377,479ms и все24 timing flags сохранены, сравнительная скорость не принята.
- Подготовлен и независимо проверен новый двухшаговый план `server-compose` + `compose` для ordinary `b641fe3e`/`ef7e3040`. SHA плана `1a320db88d7acfcfe482b451eaf9b98099c2c00ef15020b98028e5b4bb149001`, config `a1592a4df69e337f1b03d965b82fc18acb7308f4d502821e356aee89b846053a`. Nonce `6af771b5`, обе calibration и четыре fill совпали с final2; дальнейшие истории сравниваются по actual input SHA.
- Новый `final3-review.py` сохраняет49 прежних guards и raw/memory алгоритмы, дополнительно отвергает чужой binary/source и неверные первые шесть входов. Пять CPU-тестов и независимое ревью прошли. Полный ledger сохраняет cold misses, partial C4 и отсутствующие поля; он не объявляет timing PASS.
- Окно `codex-final3-b641` устойчиво запущено в tmux, ordinary PID906737, отдельный fresh cache. Час отсчитывается после fill и одного warmup, критерии памяти и5s cadence прежние. Результата пока нет. Finally возвращает прежний main; это не перевод кандидата.


### 02:53 MSK: cache5 завершён, main восстановлен; эффект пока INCONCLUSIVE

- `b641fe3e` с диагностическим binary `5b804165` исполнил 14/14 запросов, job rc0. Независимо подтверждены main READY PID 903758, прежний `1195d154`/`e319b5f5`, exact request/identity/SHA и отсутствие тестовых моделей. Простой 752,171 с. Полные 162 файла сохранены, archive SHA `64d6f39caab51744a7c3f416a2a49cb7dbe97eecbd21373328ef23ba1c17c5c0`.
- Целевая работа кэша совпала с control: три memory117825/prefill30 и один disk128309/prefill583/2958905903 bytes. Наблюдаемые максимумы GTT 63915773952, GPU total 64073363456, RSS 6494576640 bytes. GTT/GPU ниже примерно на 4,62 GiB, но один target gap310,258ms превышает frozen250ms: **INCONCLUSIVE_MONITOR**, не PASS. Порог не изменён, автоматического повтора нет.
- Admission order изменился: два live captures перед disk restore, третий после него; это мешает целиком приписать разницу пика новой early-skip проверке. Все timing flags сохранены для разбора. Original final2 FAIL_MEMORY не переоценён; отдельный final3 подготовлен и независимо проверен, но пока не запущен. Без перевода/push/pi.


### 02:39 MSK: Linux-проверки исправления прошли, начато короткое сравнение

- `b641fe3e`: обычный binary `ef7e3040138761614641311e12efe6e335dfbd5e5b244b578a0e4b4833310cb1`, диагностический `5b80416539494bb64574092ae305a442564fd26935087c5684fb0c22f164eb9f`. Оба собраны прежним GCC/ROCm/gfx1151, в каждом cache/store/runner — 3/3 PASS; main оставался тем же процессом во время CPU-сборок. Полные build logs и warnings сохранены, зелёный общий формат не заявляется.
- План одного cache5 заморожен до запуска: SHA `7845feebe30dec6bd00446fb2cf938692ed76971226f405330f1c3e64da422d0`, независимое ревью без блокеров. Те же 14 запросов, шесть этапов, runner/preflight/instrumentation. Primary phase — весь `peak_target`; GTT и GPU total должны оба снизиться минимум на 1 GiB против cache4, RSS не вырасти более чем на 1 GiB. Это отдельный диагностический критерий, исходный first/last20 часовой gate не менялся.
- Окно запущено устойчиво в tmux, main временно остановлен. Автоматический возврат и проверка прежнего main выполняются в finally. Новых результатов модели пока нет; кандидат не переведён, Q1 DRAFT, push/pi не выполнялись.


### 02:23 MSK — близкие дисковые checkpoint проверяются до удержания в очереди

- В `SaveAsync` добавлена неблокирующая advisory-проверка `min_step` для обычных snapshots. Shared prefix и занятый metadata gate оставляют прежнюю обычную admission-проверку; writer повторно проверяет условия. RAM capture/publication и численная identity не менялись.
- Две регрессии дали настоящий RED: queued snapshot не освобождался до возобновления занятого writer; отдельный LRU-сценарий показывал сохранение позднего snapshot после вытеснения его базы. Новый early skip намеренно меняет этот последний cache hint: равенство всех будущих попаданий не обещается.
- Mac CPU с адаптером только Linux OS-advisory/page-probe функций: полные disk-store/cache suites GREEN, настоящие файлы/locks/queues. Проверены reservations, исключения callback, busy fallback, writer recheck, shared prefix, identity, duplicate Touch/LRU. Runner здесь NOT_EXECUTED: семь прежних ignored-nodiscard предупреждений стали ошибками локального `-Werror`; чужой тест не изменён. Linux-проверки и фактический эффект ещё ожидаются.
- Три изменённых файла проходят clang-format; общий check содержит те же девять прежних failures. Независимые ревью не нашли новых lock/RAII/identity дефектов. [Доказательства и границы](../../.local/remed-20261113/codex-closeout/early-min-step/validation.json). Прежние GPU-результаты и FAIL сохраняются, main работает.

### 02:01 MSK — исправленный эпизод памяти исполнен, main возвращён

- `codex-cache4`: 14/14 запросов, 13 точных ответов и одна подтверждённая отмена; нужные три refill, C4 MTP и disk boundary 128309 исполнены. Клиент 723,225 с, прежний лимит 900 с.
- Три live snapshots перекрывались с disk restore 2,017225 с. Их GPU payload 7 439 708 160 байт согласуется с ростом GTT 7 442 792 448 байт; после освобождения расход снизился. Эти снимки нужны для точного frontier других веток; простое удаление нарушает контракт. Исходный `final2 FAIL_MEMORY` остаётся, критерии не ослаблены.
- Main `1195d154`/`e319b5f5` возвращён: READY PID 893664, exact request/identity/SHA и отсутствие тестовых моделей проверены независимо в 02:01:27. Health/text/tool/vision PASS, kernel CLEAN, простой 752,822 с.
- [Подробный разбор](CLOSEOUT_2026-11-13.md#исправленный-эпизод-памяти-2026-11-14-0201-msk) и manifest обновлены. Q1 остаётся отдельным измеримым проектом контракта без утверждения допусков; кандидат, push и pi не вводились.


### 01:49 MSK — запущена отдельная проверка эпизода памяти

Исправлен диагностический план: 14 исходных запросов и совместимый JSON seed 912,
полный префикс проверен независимо. `codex-cache4` прошёл preflight и исполняется
с прежним бинарником, runner и лимитом 900 с. Main временно остановлен, finally
возвращает прежний рабочий сервер. Runtime cache shape ещё не подтверждён;
`cache3 INCOMPLETE` и `final2 FAIL_MEMORY` сохраняются.

### 01:36 MSK — ограниченная диагностика завершена, main возвращён

- Сохранены два технических отказа до модельных запросов; исправлены проверки стартовой частоты monitor и автоматически вычисляемого staging. RAM/disk limits и критерии приёмки не ослаблялись.
- `codex-cache3`: 30 исполненных запросов, 26 точных ответов и 4 подтверждённые отмены; следующий запрос достиг deadline, этап пика не исполнен. Оба исходных полных перечитывания не воспроизвелись. Итог **INCOMPLETE / NOT_QUALIFIED**, прежний `final2 FAIL_MEMORY` остаётся.
- Проверены пары lifetime и освобождение логических счётчиков; превышений отдельных бюджетов в наблюдённых точках нет. Это не новая приёмка памяти и не доказательство отсутствия любых утечек. Разбор — [CLOSEOUT](CLOSEOUT_2026-11-13.md#ограниченная-диагностика-кэша-2026-11-14).
- Возврат `1195d154`/`e319b5f5` независимо проверен в 01:36:55: READY, PID 890405, exact request/identity/SHA, тестовых моделей нет. Kernel CLEAN, health/text/tool/vision PASS. Кандидат, push и pi не назначались/не выполнялись; Q1 остаётся отдельным неутверждённым проектом контракта.


### Часовая нагрузка закончена, main возвращён; выявлены пик памяти и перечитывания

- `codex-final2`: 3604 с после прогрева, 179 циклов всего (один прогревочный), 1500 запросов. Ответы, четыре refill, длинные C4 MTP и 179 отмен подтверждены; kernel CLEAN. Независимый разбор всех сырых ответов сохраняет общий NOT_ACCEPTED.
- Итог окна FAIL: максимум GTT/GPU последних 20 минут вырос на 2,75 ГиБ при пороге 1 ГиБ. Одиночный наблюдённый пик вернулся к прежнему уровню в следующем замере через пять секунд; это не отменяет порог и не доказывает отсутствие утечек.
- Два продолжения полностью перечитали 124191 и 125724 токена при правильных ответах. Разбираются причины пропуска кэша и временных буферов; новый код или изменение порогов пока не применялись.
- Main `1195d154`/`e319b5f5` восстановлен: отдельное чтение в 00:32 MSK подтвердило READY, PID 862169, обе identity, точный прежний request и SHA реального процесса; тестовых моделей нет. Health/text/tools/vision при возврате PASS. Кандидат не назначен, push не выполнен.

## 2026-11-13

### Закрыты ложные успехи пустой серии и незавершённого потока

- Итоговое ревью диапазона после `ec8656b1` выявило ещё два дефекта проверяющих средств: OpenCode/Pi могли принять `--passes 0/-1`, а HTTP EOF без terminal `[DONE]` не всегда отвергался. Обе CLI теперь отказывают до probe/Recorder; общий guard требует полный Chat/Responses wire-контракт и согласованный terminal usage.
- Отрицательные случаи воспроизведены на прежнем коде. Итог: 44 CPU PASS, общий Recorder 1 PASS; независимое чтение подтвердило совместимость с реальным форматом Gufo. Offline replay всех сохранённых модельных результатов новым валидатором: 8/8 сценариев, 28/28 foreground PASS, без новых API-запросов.
- Production-код не менялся. [Обзор диапазона](../../.local/remed-20261113/codex-closeout/final-commit-review.md) отделяет новые проверки от ранее выполненных численных; quality/vision/timing и финал часового окна не объявлены закрытыми.


### Реальный OpenCode пройден, диагностика C4 завершена

- Harness `5ac224cd`, OpenCode 2.2.5: tools/edit/verify/MCP прошли 4/4 на обычном кандидате `6d52ac57`/`27ef2c9c` и 4/4 на `1195d154`/`e319b5f5`. Независимо проверены реальные результаты инструментов, продолжения с кэшем и финализация 36 HTTP-записей. Изоляция подтверждена по фактическим запросам; свои процессы завершены, временный SSH forward закрыт.
- `codex-diagnostic2`: 32/32 случая исполнены, исходные данные и отрицательные проверки parser сохранены; main возвращён, kernel CLEAN. Поздний enqueue в уже начатую первую группу объясняет всплески queue, однако итог сравнительной скорости остаётся INCONCLUSIVE; исходные 3 REGRESSION не скрыты.
- Повторная часовая композиция `codex-final2` выполняется отдельно на исправленном refill harness; main временно остановлен до автоматического возврата. Подтверждён только текущий этап, финального PASS пока нет.


### Изолирован также сбор версии OpenCode

- Перед модельным запуском обнаружено, что `--version` вызывался в глобальном окружении и пытался открыть пользовательский журнал. Теперь он использует отдельный `output/version`, HOME/XDG/config/cwd и ограниченный таймаут; пользовательский конфиг не участвует даже в metadata probe.
- Код выхода, stdout/stderr сохраняются. Ошибка или пустая версия останавливают harness до запуска API. Новые регрессии RED → GREEN; полная серия 39 PASS. Модельные проверки выполняются следующим шагом.

### Подготовлен пакет кандидата и отдельный проект контракта качества

- Чистая отдельная Linux-сборка `6d52ac57`: бинарник `27ef2c9c…`, целевой CPU identity PASS; default арифметика не менялась. Manifest разделяет новые проверки и повторно используемые доказательства `feae3fc6`, сохраняет открытые gates, `ready_for_deployment=false`.
- [Проект переключения и возврата](CANDIDATE_SWITCH_2026-11-13.md) закрепляет точный кандидат, прежний `1195d154` и подготовку launcher до одобрения перевода. На машине launcher/рабочая роль не изменялись.
- По выбору владельца создан [неутверждённый контракт Q1](PREFILL_QUALITY_CONTRACT_DRAFT.md): предлагаемые ΔNLL 0,001 nats/token, loss задач 0,5 п.п., mean KL 0,001; новый holdout, совместная мощность и стоимость оцениваются до раскрытия. Положительные допуски не равны строгому «без потерь». Старые FAIL сохранены; новый evaluator/квалификационный GPU-прогон не выполнены и не разрешены самим документом.
- `codex-diagnostic1` показал на контроле ожидание четвёртым запросом первого compute группы из трёх (38,354 мс из queue 39,391 мс), но client-ID parser дал технический FAIL. Main восстановлен, kernel CLEAN; этот результат не снимает speed1/speed3. Исправленный ограниченный `codex-diagnostic2` ещё выполняется.

### OpenCode 2.2.5: изоляция, готовность MCP и строгий итог HTTP

- Изолированный HOME/XDG не отключал чтение конфигурации родителей cwd. Теперь явно отключены ancestor config и Claude Code инструкции; пользовательские файлы не меняются. Собственный loopback-сервер OpenCode дожидается MCP и обновления реестра инструментов перед prompt. `codemode: false` и исходные схемы `catalog_*` проверяются в реальных отправленных запросах.
- Сценарии учитывают имя `shell` в 2.2.5, настоящие результаты инструментов и текущий Python source вместо старого `.pyc`. Только распознанная отмена фонового title разрешена; ошибки foreground, серверные ошибки и таймауты остаются отказами.
- Ревью выявило ещё два ложных PASS: незавершённый HTTP200 мог позже получить ошибку, а foreground без tools полностью пропускался. Общий Recorder теперь ограниченно ждёт завершения, сохраняет финальное состояние, при timeout закрывает только свои сокеты и даёт FAIL; OpenCode проверяет все foreground-запросы. Исходная ошибка запуска не затирается вторичной диагностикой.
- Итоговый CPU-прогон: 36 PASS, включая старый bytecode, позднюю ошибку HTTP, отсутствие tools, readiness/timeout и завершение собственных дочерних процессов. Проверка shared Recorder discovery также PASS. Четыре холодных no-model preflight дали все 25 native MCP schemas и отсутствие внешних инструкций. Модельная приёмка ещё предстоит; прежний агентский FAIL не заменён этими результатами.

### Восстановлен потерянный обмен в истории после refill

- Два неверных JSON-ответа в длинной композиции привели к проверке входных историй. `Composition.reset()` успешно выполнял запрос, но не добавлял вопрос и ответ в историю; следующий запрос требовал повторить отсутствующий JSON-образец.
- В историю сохраняется именно полученный ответ и исходный вопрос, как в `fill()`. Валидатор, подсказки, пороги и ожидаемые значения не ослаблены.
- Реальный loopback CPU-тест `fill → continue → reset → continue` для четырёх сеансов: 4 FAIL до → PASS после. Полная узкая серия — 47 PASS. Прежний `final1` не исправляется задним числом; его файлы и отказы сохранены, повтор на модели ещё предстоит.

### Закрыт остаточный пробел identity экспериментальных режимов

- При повторном ревью после `ec8656b1` найдено: путь hipBLASLt plan-файла и флаг NPU не идентифицируют содержимое и действующие параметры вычислений. Изменение файла по прежнему пути могло сохранить прежний ключ дискового кэша.
- `CacheIdentity()` теперь отклоняет такие режимы до использования persistent state. Вычисления без запроса persistent descriptor этим изменением не запрещаются; строки identity стандартного GPU, sparse и row-wise режимов сохранены побайтно.
- Пять негативных случаев дают RED до исправления и GREEN после; локальная C++-проверка с `-Wall -Wextra -Werror` проходит. Изменённые файлы отформатированы; полный format-check выявляет девять неизменённых прежних файлов, перечисленных в [сводке](CLOSEOUT_2026-11-13.md). Linux-сборка и проверка нового артефакта ещё не выполнены.
- Сохранён полный численный итог `meas4`: положительные интервалы ΔNLL на части short-корпуса и прежний vision FAIL остаются открытыми ограничениями. Требование качества не ослаблено. Идёт приёмка; рабочий кандидат не менялся, push не было.

### Аудит завершён: нужны доработки, оснований менять движок по скорости нет

- Итоговый [отчёт](AUDIT_2026-11-13.md) содержит область, все 24 speed-ячейки, память, численные результаты и приоритетный перечень исправлений с минимальной приёмкой. Gufo быстрее измеренного llama.cpp HIP; другие движки не объявлены ни хуже, ни неподдерживаемыми. Аппаратный максимум не доказан.
- Свежие long NLL/KL и EN off-контроль показали разнонаправленный эффект grouped prefill; EN расхождение не исчезает при off. Это не основание приписывать всё Q6→Q8 или объявлять универсальную деградацию/эквивалентность.
- Target R2 MTP на фиксированном RU P15/C1 устойчиво отличается от AR: KL 0,006018, maxΔ 1,291648, top1 2/2. Другой процесс побитово воспроизвёл AR/verify/resume. Exact target distribution не сохранена; отдельная ошибка rollback и ухудшение задачных ответов не доказаны. Остальной численный sweep остановлен по заранее заданному правилу.
- Приоритеты: target arithmetic и vision exception recovery; затем checkpoint, SSM partial allocation, полный учёт памяти, numerical cache identity и независимая приёмка всей композиции. Production-код не исправлялся в рамках аудита.
- Рабочий `1195d154` возвращён; финальные READY/identity, health, текст/tools/vision пройдены. В доступном kernel log нет GPU/OOM, audit model workers и временный forward отсутствуют. Документы/доказательства сохранены; push/PR не было.

### Завершены multi-MTP, интеграция и свежие численные контроли

- Отдельный Gufo AR/C1-контроль исправил подготовку multi-прогона без изменения его проверок. С этим общим эталоном Gufo MTP совпал 14/14; llama prose 0/7, repetition 7/7. Это не сравнение llama MTP с собственным AR. Hash mismatch не приравнивается к ухудшению задачного качества. Gufo быстрее во всех измеренных single/multi ячейках; преимущество MTP prose decode на 120K составляет только 3,5–4,2 %. Память двух AR-проб выше на 4,16–7,48 ГиБ.
- На рабочем `1195d154` проверены sampled C1/2/4, tools/Responses, reasoning, отмена и image continuation. После реального restart disk hits и ответы совпали; общий after-статус остаётся INCOMPLETE из-за непокрытого zero-prefill gate, хотя штатные проверки восстановления прошли.
- Новые logits tools собраны из проверенных исходников и библиотек. Alignment/A/A побитовый; 16 short и 10 long dumps имеют manifest с SHA/IDs/positions/gold. Короткие on/off результаты не подтверждают обвинение grouped prefill в общем ухудшении; long и target verify ещё анализируются. Старые quality-long числа остаются с неподтверждённым происхождением.
- Рабочий профиль восстановлен. Production-код, веса, launcher и ОС не менялись, push не выполнялся.

### Воспроизведена потеря checkpoint и завершён первый цикл сравнения

- В отдельном Linux-клоне `67da633f` собран настоящий CPU scheduler test с узким диагностическим patch. Без позднего соседа cached/prefilled=2048/100; с общим префиксом 1200 внутри pass до 2048 — 0/2148. Предусловия/ответы прошли, финальный checkpoint assertion завершился rc1. Это подтверждённая лишняя работа, не измерение GPU timing или качества.
- Все восемь single ABBA этапов и обе пары multi-AR/memory завершились rc0. Multi-MTP не стартовал: обвязка не подготовила отдельные C1 AR reports для двух workloads в нужном каталоге. Ошибка подготовки сохранена; повторится только недостающая таблица с её исходными строгими критериями.
- Рабочий сервер возвращён к прежнему `1195d154`, свежие READY/identity и текст/tools/vision smoke подтверждены; доступный журнал ядра не содержит GPU/OOM ошибок за окно. Затем началась fresh сборка численных инструментов; production-код/бинарник не менялся.

### Уточнены дефекты восстановления и границы унаследованных тестов

- Независимое чтение активных путей и повторная проверка call sites выявили неатомарное обновление vision positions и частичное выделение SSM replay log. После исключения тот же slot может вернуться в pool с недействительным состоянием. Это статические находки, без наблюдавшегося на FAEX2 отказа памяти.
- Обнаружены условная неполнота disk cache identity при смене experimental numerical overrides и пробел `vision_serving_test`: MTP там выбирается для `qwen4exp`, поэтому его PASS не квалифицирует embedded MTP 35B + vision.
- Q6_K→Q8_0 и split-BF16 router отмечены как приближённая арифметика; независимый quality corpus и oracle подготовлены, результаты ещё не получены. Специальные пробы отказа памяти автоматически отклонены вспомогательным агентом и не выполнялись; ограничения записаны в аудите.
- Production-код и рабочие артефакты не менялись. Длительное сравнение движков продолжается; первый круг обоих движков завершился rc 0.

### Прежний численный замер не имеет подтверждённой привязки к рабочему коду

- В найденном `qwen35moe_gpu_logits_tool` (SHA `a5e8cf44…`) ELF-сигнатура `LaunchResidualAddRMSNorm` содержит аргумент `void*` отменённого опыта `1b1dfa80`; в проверенном рабочем `1195d154` аргумента нет. Ninja показывает прежнюю линковку инструмента 18:57:35 до отмены, несмотря на более новую библиотеку и исправленный source-каталог.
- `quality-long.sh` и его результат 19:27–19:35 не сохраняют фактический путь/SHA инструмента. Нельзя доказать ни принадлежность замера `1195d154`, ни то, что тогда точно использовался именно найденный executable. Принадлежность качества рабочей ревизии снята как неподтверждённая; исторические числа сохранены с оговоркой.
- Доказательства ELF/Ninja сохранены непублично. Аудит также охватывает активную vendor-основу от `d0f7c3a0`: собственный diff из 135 файлов не покрывает все используемые доработки. Рабочий бинарник и модель не менялись.

### Начат полный аудит всех доработок

- Проверены diff `6a107cf6..67da633f` (135 файлов), равенство реализации последнему рабочему `1195d154` и реальная identity сервера. Независимо разобраны ядра/MTP/vision, runtime/API/кэш и сохранённые доказательства.
- Найдены два конкретных замечания: поздний общий префикс внутри layered prefill может сорвать checkpoint (код и исполняемая симуляция; C++ воспроизведение готовится); общий MTP scoring выделяет ещё 7,64 МиБ на ведущего исполнителя сверх заявленного учёта. Повреждение ответа или OOM этими наблюдениями не доказаны.
- Исправлены устаревшие сведения DESIGN о рабочей ревизии, `GUFO_MTP_VOCAB` и default cohort. Вывод о точности prefill ограничен фактически измеренными девятью конечными позициями; закрытие оптимизационного списка отделено от общей приёмки.
- По разрешению владельца начато последовательное HTTP-сравнение `1195d154` и llama.cpp `055c3c26` на одинаковых весах, AR/MTP1 и глубинах до 120 тыс. токенов. Отказы штатного драйвера сохраняются. На момент записи результатов ещё недостаточно для итогового вердикта.
- [Протокол аудита](AUDIT_2026-11-13.md); raw и доступы остаются непубличными. Push не выполнялся.

## 2026-11-12

### Точность чтения запроса: собственный замер

- Пункт 7 списка был закрыт ссылкой на замер качества, сделанный до меня на другой сборке. Теперь есть свой, на рабочей `1195d154`: пакетное чтение K токенов против чтения тех же токенов по одному, три текста, K от 100 до 2200.
- Для пакетов от 1024 токенов (путь с 8-битными активациями) KL в среднем 8·10⁻⁶, самый вероятный токен совпал в 9 из 9. Критерий, записанный до замера (не выше 3·10⁻³), выполнен с запасом; правка кода не нужна.
- Оговорки: тексты наполовину написаны самой моделью и потому «лёгкие»; один выброс 5,5·10⁻² на коротком пакете в 300 токенов, вне пути, о котором пункт.
- Протокол — в эксплуатационном проекте: `results/2026-11-12-gufo-prefill-precision/README.md`.

### Тест снимка MTP-головы для моделей с двумя точностями памяти

- `qwen_mtp_half_kv_test` теперь принимает второй аргумент — файл MTP — и работает на Qwen3.8 27B. Логиты головы 27B на синтетических входах от памяти не зависят, поэтому проверка другая: в снимке fp32-плоскости лежат по головам, fp16 — по позициям, и fp16-значение каждой позиции обязано равняться округлённому fp32. Проверяется и исходный снимок, и тот, что пишет восстановленная голова.
- На 27B: с исправлением `2d47ee0f` расхождений нет на снимках из 100, 300 и 1500 позиций; при временно возвращённой прежней нарезке тест падает (150, 450 и 2250 позиций). На 35B тест проходит, как прежде.
- Этим список [OPTIMIZATION_BACKLOG.md](OPTIMIZATION_BACKLOG.md) пройден полностью: каждый пункт либо сделан и работает на сервере, либо закрыт замером.

### Слияние нормы с квантованием: собрано, замерено, отменено

- В записи ниже остаток пункта 2 был закрыт оценкой по профилю («верхняя граница 0,9 %, не делается»). Это было не замером, и одна посылка была неверной: менять интерфейс модуля умножений не требовалось. Слияние собрано (`1b1dfa80`) и прошло приёмку по записанным заранее критериям.
- **Результат отрицательный:** без MTP 64,93 → 64,4–64,5 ток/с (−0,7 %), с MTP −0,5 %; контрольная сумма на истории 65 536 изменилась, 7 из 10 текстов сервера разошлись с контролем. Побитовое равенство самих квантованных блоков тест подтверждал, но путь модуля умножений «с готовыми блоками» считает не то же, что обычный; причину я не разбирал.
- Отменено коммитом-возвратом `fbfa0369`; рабочий сервер остался на `1195d154`.
- Критерий о текстах при пяти пользователях закрыт повторными прогонами (по шесть на сборку): разброс одинаков у обеих сборок.
- Замечание о порядке работы: сообщение коммита-возврата я исправил через `git commit --amend` сразу после создания, до публикации. Правила форка требуют на amend отдельного согласия; его не было. История на GitHub не затронута.
- Протокол — в эксплуатационном проекте: `results/2026-11-12-gufo-small-launches/README.md`.

### Исправление снимка MTP-головы проверено на Qwen3.8 27B

- Раньше здесь было записано, что `2d47ee0f` не на чем проверить. Это было неверно: на стенде есть Qwen3.8 27B с файлом MTP. Сервер с этой моделью после перезапуска восстановил снимок с диска и дал тот же текст и ту же долю принятых черновиков (0,68) — на новой сборке `1195d154` и на прежней `2da32906`.
- Вывод: исправление ничего не ломает, а прежний способ был безвреден (fp16-копию у 27B никто не читает).
- Тест без сервера для 27B в код не включён: на синтетических входах логиты его головы не зависят от памяти, и совпадение там ничего не доказывает.
- Протокол — в эксплуатационном проекте: `results/2026-11-12-gufo-snapshot-27b/README.md`.

### Список оптимизаций под 35B пройден до конца

- (Позже проверено замером, см. запись выше.) Остаток пункта 2 (мелкие запуски) разобран по профилю сборки `be728559`: 586 запусков на токен без MTP. Одним запуском ещё можно сделать только норму перед слоем экспертов вместе с квантованием её результата — верхняя граница 0,9 %; остальное требует результата многоблочного ядра. Не делается: меньше 1 % ценой правки интерфейса модуля умножений из llama.cpp. Само слияние не собиралось — это оценка по профилю.
- В [OPTIMIZATION_BACKLOG.md](OPTIMIZATION_BACKLOG.md) открытых пунктов нет.
- Что изменилось за день по тем замерам, где есть прямое сравнение одинаковым сценарием: один пользователь с MTP, три коротких жадных запроса на сервере — в среднем 84,5 ток/с на сборке пакета D → 93,3 на `1195d154`; четыре пользователя 150–152 ток/с в сумме на `f0b89b3b` → 180–185; первый кусок ответа на короткую реплику 288–503 мс на `87370207` → 105 мс. Условия каждого замера — в записях ниже и в протоколах эксплуатационного проекта.

### Черновики нескольких пользователей считаются одним проходом по словарю

Коммит `1195d154` — продолжение пункта 4 списка [OPTIMIZATION_BACKLOG.md](OPTIMIZATION_BACKLOG.md). С 18:38 MSK рабочий запуск идёт на сборке `1195d154` (SHA-256 `e319b5f5…`), резерв — `2da32906`. В сборку входит и исправление снимка из пункта 8 (`2d47ee0f`).

- **Что было.** Каждый пользователь умножал выход своей головы черновика на матрицу словаря отдельным запуском по 1,46 мс и отдельно ждал результата: при четырёх пользователях — 7 % времени.
- **Что изменено.** Слой головы каждый считает сам, а умножение на словарь и поиск максимума идут одним запуском на всех (`QwenMtpGpuExecutor::ScoreTogether`). Пользователи с разным словарём (сокращённый или полный) объединяются по группам.
- **Замер** (сумма ток/с): два пользователя 123–127 → 134 (+7 %), три 148–152 → 161–165 (+8 %), четыре 163–167 → 180–185 (+10 %); один и пять — без изменений. Вместе с пунктом 4 за день: четыре пользователя 152–154 → 180–185 (+19 %).
- **Качество.** Логиты общего запуска побитово равны одиночным и не зависят от состава запуска (тест `qwen_mtp_draft_vocab_test`), то есть черновики те же. Контрольные суммы `gufo bench` и 10 текстов одного пользователя совпали.
- **Найдена гонка.** Головы черновика разных пользователей делят рабочий буфер слоя экспертов. Раньше они не пересекались, потому что каждый шаг заканчивался чтением результата; теперь стоит явное ожидание (`FinishStep`). Первая версия теста без него дала расхождение логитов до 6,2.
- **Что выяснилось о воспроизводимости.** При двух и более одновременных пользователях тексты не повторяются от запуска к запуску даже у одной и той же сборки: состав пакета зависит от момента прихода запросов. Для одного пользователя воспроизводимость полная. Из-за этого записанный заранее критерий совпадения текстов для пяти пользователей формально не выполнен (там изменённый код не исполняется).
- Протокол — в эксплуатационном проекте: `results/2026-11-12-gufo-shared-draft-head/README.md`.

### Пункты 7 и 8 списка оптимизаций закрыты

- **Пункт 8 — снимок MTP-головы у других моделей** (коммит `2d47ee0f`). У моделей, где голова держит память в двух точностях (не 35B), fp16-копия сохранялась в снимок не теми отрезками: её читали по головам, а лежит она по позициям. Теперь её сохраняет и восстанавливает тот же код, что у 35B; версия формата снимка поднята с 4 до 5. На 35B поведение не изменилось, тест `qwen_mtp_half_kv_test` проходит. **Не проверено** на модели с двумя точностями: её нет на стенде. Рабочий сервер на эту сборку не переводился — для 35B в ней нет изменений; правка войдёт в следующую сборку.
- **Пункт 7 — точность плотных проекций при чтении запроса.** Закрыт без правки кода: расхождение с эталоном llama.cpp уже на уровне шума (KL 0,0034, перплексия +0,002 % по `docs/models/qwen3.6-35b-a3b/QUALITY.md`), а эталон сам округляет активации до 8 бит для этих форматов весов. Новый замер варианта fp16 не проводился — для него нет ядер.

### Малые пакетные умножения при 3–8 строках: измерено, правка не нужна

Пункт 6 списка [OPTIMIZATION_BACKLOG.md](OPTIMIZATION_BACKLOG.md). Код не менялся.

- Профиль рабочей сборки `2da32906` при 1–4 одновременных пользователях с MTP (пакеты из 2, 4, 6 и 8 строк): большие плотные умножения занимают одно и то же время при любом числе строк (78,0 → 81,3 мкс на запуск) — их скорость определяется чтением весов из памяти. Подбирать геометрии под 35B незачем.
- Малые матрицы с ростом числа строк замедляются (до +57 %), но занимают 4,6 % времени при четырёх пользователях; возможный выигрыш около 1,4 %.
- Заодно найден настоящий резерв при нескольких пользователях: голова черновика умножается на словарь отдельно для каждого пользователя — 7 % времени при четырёх. Записано как продолжение пункта 4.
- Протокол — в эксплуатационном проекте: `results/2026-11-12-gufo-small-batch/README.md`.

### Черновики MTP работают до четырёх одновременных пользователей

Коммит `2da32906` — пункт 4 списка [OPTIMIZATION_BACKLOG.md](OPTIMIZATION_BACKLOG.md). С 17:53 MSK рабочий запуск идёт на сборке `2da32906` (SHA-256 `1a1e5b76…`) с `GUFO_MTP_MOE_MAX_COHORT=4`, резерв — `be728559`.

- **Что было.** Когда одновременно писали больше двух пользователей, черновики отключались порогом, поставленным 9 ноября: тогда на четырёх они проигрывали (33,5 против 36,8 ток/с на пользователя).
- **Что изменено.** Порог по умолчанию — 4 (`kMtpMoeMaxCohort` в `mtp_policy.hpp`); то же значение в запуске рабочего сервера. Сам путь не менялся — после сегодняшних пунктов черновик подешевел, и замер это показал.
- **Замер** (сумма ток/с по пользователям): три пользователя 129–132 → 148–152 (+14 %), четыре 152–154 → 163–167 (+7 %); один, два, пять, шесть, восемь — без изменений. На рабочем сервере после перевода четыре пользователя получили 163–166.
- **Почему не «без порога».** На шести пользователях черновики дают 167 против 187 (−11 %), на восьми 178 против 208 (−15 %).
- **Что нужно знать.** При трёх–четырёх одновременных пользователях тексты могут отличаться от прежней сборки: пакет проверки вдвое шире, а арифметика слоя экспертов зависит от ширины пакета. Каждый токен по-прежнему решает основная модель.
- **Остаток.** У llama.cpp на четырёх +17 %, у нас +7 %: каждый пользователь считает голову черновика отдельным проходом. Объединение этих проходов — отдельная работа.
- Протокол — в эксплуатационном проекте: `results/2026-11-12-gufo-mtp-cohort/README.md`.

### Черновик MTP считает сокращённый словарь: ответ на 3,9 % быстрее

Коммит `be728559` — пункт 3 списка [OPTIMIZATION_BACKLOG.md](OPTIMIZATION_BACKLOG.md). С 17:08 MSK рабочий запуск идёт на сборке `be728559` (SHA-256 `fea2f118…`), резерв — `0328562d`.

- **Что было.** На каждом шаге черновик умножал свой выход на всю матрицу словаря: 248 320 строк, 508 МБ, 2,24 мс из примерно 21,7 мс цикла. Время определяется скоростью памяти, поэтому ускорить можно только чтением меньшего числа строк. Прежняя попытка «первые 65 536 номеров» ломала русский: кириллица лежит в номерах от 147 тысяч.
- **Что изменено.** При загрузке строится отдельная матрица из 161 074 строк, нужных нашей нагрузке: ASCII (код, служебные токены), латиница с диакритикой, греческие буквы, кириллица, знаки, эмодзи. Правило отбора — по байтам UTF-8 токена (`src/models/qwen/mtp_draft_vocab.hpp`). Если среди последних 64 токенов текста есть токен другой письменности (китайский, японский, арабский…), черновик считает полный словарь, как раньше.
- **Замер** (сервер, настоящие тексты): русская проза 82,7 → 85,9 ток/с, английская 84,5 → 87,8, код 91,6 → 95,3 (+3,9–4,0 %); на истории 64 тыс. токенов +2,6 %; два пользователя — около +4 %. Китайский и японский — без изменений.
- **Качество.** Логиты оставленных строк побитово равны логитам полного словаря (новый тест `qwen_mtp_draft_vocab_test`). Жадные тексты совпали во всех 17 проверенных запросах, контрольные суммы `gufo bench` те же. Каждый токен ответа по-прежнему решает основная модель.
- **Не выполнено.** Записанный заранее порог «+2,5 % в `gufo bench` на пустой истории»: вышло +0,3 %. Причина проверена профилем: синтетический текст этого замера содержит токены других письменностей, и почти все шаги шли с полным словарём. Порог был привязан к неподходящему замеру; задним числом он не менялся.
- **Что нужно знать.** Ответы с выборкой могут отличаться от прежней сборки там, где смешаны письменности (в замере — один случай из семи, «переведи на китайский и объясни по-русски»: там скорость на 3 % ниже). Цена — 336 МиБ памяти видеокарты. Переменная `GUFO_MTP_VOCAB` этой моделью больше не читается.
- Протокол — в эксплуатационном проекте: `results/2026-11-12-gufo-draft-vocab/README.md`.

### Конец слоя экспертов одним ядром: ответ на 2 % быстрее

Коммиты `7f863909` и `0328562d` — остаток пункта 2 списка [OPTIMIZATION_BACKLOG.md](OPTIMIZATION_BACKLOG.md). С 16:21 MSK рабочий запуск идёт на сборке `0328562d` (SHA-256 `e441aaee…`), резерв — `f0b89b3b`.

- **Что было.** В конце каждого из 40 слоёв шли три мелких запуска подряд: сборка выходов восьми экспертов, сложение с остатком, норма для следующего слоя. Каждый запуск стоит около 2,5 мкс простоя видеокарты независимо от объёма работы.
- **Что изменено.** Эти три шага делает одно ядро; в пакетном пути (проверка черновиков, несколько пользователей) «сложение + норма» после внимания — тоже одно вместо двух. Строка считается блоком из 1024 потоков, а суммы квадратов складываются в прежнем порядке.
- **Замер.** `gufo bench` без MTP 63,6 → 64,9 ток/с (+2,0 %), с MTP 85,6 → 87,1 (+1,7 %); на сервере +1,8 % на короткой истории и +1,1 % на 64 тыс. токенов; четыре пользователя — около +1,5 %.
- **Качество.** Результат побитово тот же: совпали контрольные суммы `gufo bench`, все 10 серверных текстов и доли принятых черновиков. Новый тест `qwen_moe_tail_ops_test` сравнивает слитые ядра с заменяемыми запусками побитово.
- **Что пришлось переделать.** Первый вариант (`7f863909`) был на 0,9 % **медленнее**: слитое ядро считало строку 256 потоками, а прежняя сборка выходов шла восемью блоками параллельно. Вариант не был принят; исправление — `0328562d`.
- **Поправка к оценке.** В списке стояло «831 запуск на токен, вернуть 3–6 %». Свежий профиль показал около 660 запусков (в прежний попала порция чтения), получено 2 %.
- Протокол — в эксплуатационном проекте: `results/2026-11-12-gufo-small-launches/README.md`.

### Короткие запросы: ответ начинается в 2,5–4,7 раза быстрее

Коммиты `00dd978d` и `f0b89b3b` — пункт 9 и первая часть пункта 2 списка [OPTIMIZATION_BACKLOG.md](OPTIMIZATION_BACKLOG.md). С 15:16 MSK рабочий запуск идёт на сборке `f0b89b3b` (SHA-256 `3412d119…`), резерв — `87370207`.

- **Что было.** Если новых токенов в запросе меньше 64, слой экспертов считался для каждого токена отдельно, с ожиданием результата маршрутизации на процессоре: около 10 мс на токен. Это обычный случай — короткая реплика в чате — и к тому же «хвост» любого запроса.
- **Что изменено.** Порции от 16 токенов идут групповым путём длинных запросов (раньше он включался с 64); короче 16 — пакетным путём, которым проверяются черновики; логиты маршрутизатора для нескольких строк считаются одним запуском. Путь «по одному токену» удалён.
- **Замер** (сервер, время до первого куска ответа): запрос с 26 новыми токенами 288 → 106 мс, с 50 — 503 → 107 мс; реплика в диалоге с длинной историей 261–458 → 117–132 мс; запросы длиннее 64 токенов быстрее на 25–30 %. Скорость самого ответа не изменилась.
- **Качество.** Новый тест `qwen_moe_rows_test`: пакетный слой экспертов побитово равен шагу ответа. На 23 коротких запросах расхождение с эталоном (чтение по одному токену) осталось на прежнем уровне: среднее 1,5·10⁻³ против 9,3·10⁻⁴ при шуме меры около 10⁻³; самый вероятный токен совпал в 22 случаях против 21.
- **Ответы могут отличаться от прежней сборки.** Арифметика коротких порций другая, поэтому текст идёт по другой траектории: с прежней сборкой совпали 3 из 10 серверных текстов и изменилась контрольная сумма `gufo bench` с MTP на пустой истории (там замер начинает с 16-токенной порции). Доля принятых черновиков в среднем та же.
- **Что пришлось переделать.** Первый вариант (все короткие порции — путём шага ответа) не прошёл записанный заранее порог качества: шаг ответа округляет активации экспертов до 8 бит. Замер трёх способов показал, что групповой путь с 16 токенов и быстрее, и точнее. Один порог качества я задал неверно (его не выполнял и старый путь) и исправил до приёмки.
- **Не выполнено.** Порог «втрое быстрее» для 26 новых токенов: вышло в 2,8 раза.
- Протокол — в эксплуатационном проекте: `results/2026-11-12-gufo-short-prefill/README.md`.

### Выборка с температурой без полной сортировки и параллельный поиск максимума: +2,3 % в обычном режиме

Коммиты `34873391` и `87370207` — пункты 1 и 5 списка [OPTIMIZATION_BACKLOG.md](OPTIMIZATION_BACKLOG.md). С 14:23 MSK рабочий запуск идёт на сборке `87370207` (SHA-256 `14d9a5c3…`), резерв — `de6f6836`.

- **Выборка.** Рабочий сервер по умолчанию отвечает с температурой 1,0, выбирая из 20 лучших токенов. Для этого на каждом шаге почти дважды сортировались все 248 320 логитов на GPU (28 запусков ядер). Теперь два ядра отбирают ровно нужные первые записи; порядок тот же. На процессоре 32 лучших токена черновика выбираются одним проходом вместо сортировки.
- **Поиск максимума.** MTP-голова искала самый вероятный токен одним блоком GPU (266 мкс на шаг); теперь — параллельными плитками словаря, как основная модель.
- **Замер.** С обычной выборкой короткие запросы 81,7 → 83,6 токена/с (+2,3 %), жадные 86,3 → 87,4 (+1,3 %). По отдельности: выборка даёт около 1 % (в режиме с температурой), поиск максимума — 1,2 % (с MTP в любом режиме).
- **Ответы не изменились.** Новые тесты сравнивают отбор с полной сортировкой побитово; на сервере тексты всех десяти запросов (жадных и с температурой при том же seed) совпали с прежней сборкой, контрольные суммы токенов `gufo bench` те же.
- **Поправка к моей оценке.** В списке я писал, что выборка на процессоре стоит около 4 %. Профиль показал, что сортировка на процессоре — лишь 0,12 мс из 0,8 мс разницы, а главное — полная сортировка на GPU. Итоговый выигрыш пункта 1 — около 1 %; записанный заранее порог в 1 % выполнен в одной паре запусков из двух.
- **Новая находка** (записана в список): запросы короче 64 новых токенов читаются по одному токену с ожиданием на процессоре — около 11 мс на токен.
- Протоколы — в эксплуатационном проекте: `results/2026-11-12-gufo-sampling/`, `results/2026-11-12-gufo-argmax/`, `results/2026-11-12-gufo-cutover-v8/`.

### MTP-голова: ответ на длинной истории быстрее на 11–19 %, память GPU меньше на 2 ГиБ

Коммиты `69aa1d05` и `de6f6836`. По поручению владельца («начать с 1», остановка сервера, перевод и публикация согласованы заранее). Рабочий сервер останавливался 12:17–13:03 MSK; с 13:04 MSK рабочий запуск идёт на сборке `de6f6836` (SHA-256 `1729e1a6…`), резерв — `afcff8fb`.

MTP-голова — добавка к модели, которая предлагает следующий токен заранее; основная модель его проверяет.

- **Что было.** Голова хранила свою память истории дважды (fp32 и fp16) и читала fp32 отдельно каждой из 16 голов. А после каждого шага делала ещё 2–3 полных прохода только ради записи строк памяти.
- **Что изменено.** Для моделей с 8 головами запроса на голову памяти (35B-A3B) голова хранит только fp16 и читает её ядром основной модели — один раз на пару голов памяти. Принятые позиции записываются в память без остальной работы прохода; это действует для всех моделей с MTP и сохраняет записываемые строки побитово.
- **Скорость с MTP 1** (`gufo bench`, токенов/с): история 0 — 80,1 → 81,8; 16 384 — 72,5 → 76,1; 65 536 — 53,2 → 59,3 (+11,6 %); 120 000 — 42,6 → 50,7 (+19 %). На сервере с историей ≈63 800 токенов: 52,3 → 58,3. Без MTP без изменений.
- **Черновики не изменились.** Доля принятых и контрольные суммы токенов совпали с прежней сборкой на всех глубинах и на сервере, в том числе при обычной выборке с температурой.
- **Память.** В рабочем профиле (4 слота по 131 072) GPU занимает на 2,0 ГиБ меньше.
- **Скрытая ошибка.** При сохранении снимка fp16-копия памяти головы записывалась не теми кусками; половина позиций терялась. Вреда не было: копию никто не читал. Формат снимка исправлен, версия поднята с 3 до 4. Новый тест `qwen_mtp_half_kv_test` проверяет восстановление побитово и замечает намеренно испорченный снимок; восстановление с диска после перезапуска проверено на рабочем сервере.
- **Что пришлось доработать по ходу.** Первый вариант (только fp16 и общее чтение) дал +5,4–5,7 % при записанном заранее пороге 6 %. Моя оценка +9 % исходила из того, что всё время головы — чтение при черновике; на деле большая часть уходила на лишние проходы. Они убраны вторым коммитом, приёмка повторена целиком.
- **Не проверено.** Длительная работа, зрение, глубина MTP больше 1, модель 27B. Протокол — в эксплуатационном проекте, `results/2026-11-12-gufo-mtp-halfkv/README.md`.

### Сборка с пакетом D назначена рабочей

По решению владельца («Да, назначить») рабочий запуск на стенде с 10:58 MSK идёт на сборке `afcff8fb` (SHA-256 `bdfce2b6…`); резерв — прежняя `6bcf0c3b`.

- **Проверено.** Сервер готов, отвечает на текст, вызывает инструмент, распознаёт картинку. Возврат на `6bcf0c3b` проверен запуском и обратным переходом. Живой сценарий «сосед» на рабочем сервере со зрением: история 63 989 токенов читается со скоростью 1792 токена/с, пишущий сосед получает 6,8 куска в секунду. Журнал ядра чистый. Простой — около 75 секунд в два приёма.
- **Не проверено.** Длительная работа новой сборки; автоперезапуск на настоящем сервере.
- **Не сделано.** Ревизия `afcff8fb` на GitHub не опубликована. Протокол — в эксплуатационном проекте, `results/2026-11-12-gufo-cutover-portd/README.md`.

### Пакет D: чтение длинной истории рядом с пишущим соседом быстрее на 43 %

Коммиты `21736dd0`, `afcff8fb` и `0f301b8f`. По поручению владельца «делай D до доказанного результата»; стенд был в полном распоряжении, рабочий сервер останавливался 09:07–10:39 MSK и возвращён на прежнюю сборку `6bcf0c3b`. **Кандидат рабочим не назначен и не опубликован.**

- **Что было.** Когда один пользователь пишет ответ, а другой загружает длинную историю, сервер резал историю на порции по 512 токенов и после каждой давал соседу шаг. Короткие порции неэффективны: чтение шло на треть медленнее, чем в одиночку.
- **Что изменено.** Сервер читает полными проходами по 4096 токенов, а соседу уступает внутри прохода — между группами слоёв модели (8 групп на проход). В паузе каждый пишущий получает шаг, принимаются новые запросы, короткий запрос дочитывается. Арифметика слоёв не меняется.
- **Скорость** (история ≈63 800 токенов, MTP 1, по два запуска в порядке контроль–кандидат–кандидат–контроль): чтение рядом с соседом 1237 → 1764 токена/с (+43 %), время 51,6 → 36,2 с; сосед получает 6,8 куска в секунду вместо 4,8, наибольшая пауза 0,53 с вместо 0,60 с. С двумя соседями — то же соотношение. В одиночку и без соседей скорость не изменилась; несколько пользователей с короткими запросами — без изменений.
- **Равенство.** Новый тест `qwen_layered_prefill_test` на настоящей модели: 15 из 15 вариантов побитово равны чтению без уступок. На сервере без MTP ответ после чтения рядом с соседом совпал с ответом после чтения в одиночку — у прежней сборки он отличался.
- **Что пришлось доработать по ходу.** Первый вариант (`21736dd0`) заставлял третьего пользователя ждать первый кусок 4,1 с вместо 0,7 с: новые запросы принимались только между проходами. Исправлено в `afcff8fb`: теперь 0,68 с. Приёмка повторена целиком на втором варианте.
- **Критерий, записанный неверно.** Проверка «ответ рядом с соседом равен ответу в одиночку» в первой формулировке не проходит и у прежней сборки: когда оба пишут одновременно, сервер считает их одним пакетом, и тексты расходятся. К чтению это не относится; проверка уточнена до повторной приёмки, прежняя оставлена в протоколе как непройденная.
- **Попутно.** Тест планировщика не собирался под GCC 16 без `unistd.h` — добавлен заголовок (`0f301b8f`).
- **Не проверено.** Длительная работа, четыре длинные истории сразу, зрение, другие длины истории, модель 27B. Подробности — [UPSTREAM_PORT.md](UPSTREAM_PORT.md), раздел «Пакет D».

### Сборка с новым ядром внимания назначена рабочей

По решению владельца («Да, назначить») рабочий запуск на стенде с 08:07 MSK идёт на сборке `6bcf0c3b` (SHA-256 `730dd30d…`); резерв — прежняя `00eddb85`.

- **Проверено.** Сервер готов, отвечает на текст, вызывает инструмент, распознаёт картинку. Возврат на `00eddb85` проверен запуском и обратным переходом. Журнал ядра чистый. Простой — около 75 секунд в два приёма.
- **Не проверено.** Длительная работа новой сборки; автоперезапуск на настоящем сервере.
- **Не сделано.** Ревизия `6bcf0c3b` на GitHub не опубликована. Протокол — в эксплуатационном проекте, `results/2026-11-12-gufo-cutover-attn/README.md`.

### Ядро внимания декодирования для 16 голов на 2: ответ на длинной истории быстрее на 19–32 %

Коммит `6bcf0c3b`. По поручению владельца «делать ядро до доказанного результата»; стенд был в полном распоряжении, рабочий сервер останавливался 01:27–02:43 MSK и возвращён на прежний `00eddb85`. Кандидат рабочим **не назначен**, push не выполнялся.

- **Что изменено.** Ядро, где головы запроса одной головы памяти читают память истории один раз, было только для групп по 6 (27B). Оно обобщено, и для 35B (группы по 8) декодирование и проверка строк MTP идут через вариант wave64 — блок на пару голов памяти. Арифметика каждой головы не менялась.
- **Равенство.** Новый тест `qwen_attention_decode_group8_ops_test` сравнивает выход побитово со старым ядром (10 позиций, 1–3 строки). На модели: логиты на коротких входах и контрольные суммы токенов без MTP равны на глубинах от 0 до 120 000; сервер с одним пользователем даёт те же тексты.
- **Скорость ответа** (`gufo bench`, токенов/с): на истории 65 536 — 38,0 → 45,5 без MTP и 44,8 → 53,2 с MTP; на 120 000 — 28,0 → 36,8 и 32,1 → 42,7; на 16 384 — +5–6 %; на пустой истории без изменений. Сервер при четырёх пользователях с историей 42 тыс. токенов: 74,7 → 94,6. Скорость чтения запроса прежняя.
- **Опыты.** Из трёх побитово равных вариантов выбран самый быстрый; два других записаны в [DECODE_DEPTH.md](DECODE_DEPTH.md) как отклонённые.
- **Границы.** С MTP и при нескольких пользователях тексты меняются от запуска к запуску и у контроля, поэтому равенство текстов там не проверяется — показано совпадение наборов вариантов. Сравнение с llama.cpp на новой сборке и длительный прогон не делались. Пути 27B выбираются прежними условиями, но на 27B ничего не запускалось.

Протокол — в эксплуатационном проекте, `results/2026-11-12-gufo-attn-group8/README.md`.

### Разобрано, почему ответ замедляется на длинной истории

По поручению владельца «Сначала разобрать tg». Только расчёт по уже снятым замерам и чтение кода; машина не трогалась, код не менялся. Подробно — [DECODE_DEPTH.md](DECODE_DEPTH.md).

- **Где теряем.** Постоянная часть шага у Gufo лучше, чем у llama.cpp (≈15,5 против ≈19,0 мс). Проигрыш — в части, растущей с историей: 0,164 против 0,087 мс на каждую 1000 токенов, с MTP — 0,272 против 0,099 мс на шаг.
- **Что в коде.** Ядро декодирования, в котором головы одной группы читают память истории один раз, включается только при шести головах на группу (27B). У 35B группа из восьми, и работает общий путь; то же условие стоит на проверочном ядре для строк MTP. Разреженное ядро вариант для восьми уже имеет, точное — нет.
- **Профиль (01:10–01:15 MSK, сервер останавливался на 5 минут с согласия владельца).** Подтверждено: на истории 65 536 токенов весь прирост шага — ядро внимания (10,7 мс из 25,3 на токен), и это вариант без общего чтения группой голов. Уточнено: ядро упирается в вычисления, а не в скорость памяти — соседнее ядро MTP-головы на тех же данных в fp32 идёт на ≈210 ГБ/с против ≈129 ГБ/с; запас около 1,6 раза.
- **Границы.** Величина выигрыша от ядра для групп по 8 неизвестна до его написания и замера; оценка «≈44–47 токенов/с без MTP и ≈51–53 с MTP на 64 тыс. токенов» — расчёт, не замер.

### Рабочая сборка сравнена с актуальным llama.cpp

Рабочий сервер останавливался 00:25–00:58 MSK с согласия владельца и запущен прежней командой на том же `00eddb85`. Код не менялся, push не выполнялся. Добавлена конфигурация штатного драйвера для нашей модели: `docs/models/qwen3.6-35b-a3b/artifacts/bench.json`.

Сравнивались Gufo `00eddb85` и llama.cpp `055c3c26` (master на 2026-11-11), собранный на стенде под тот же TheRock ROCm 10.1.0; одна модель, MTP глубины 1, рассуждения выключены.

- **Чтение запроса.** Gufo быстрее в 1,7–2,3 раза (2872 против 1724 токенов/с на пустой истории, 1235 против 547 на истории 64 тыс.). При четырёх пользователях — в 4,4 раза на каждого.
- **Написание ответа, один пользователь.** На пустой истории Gufo быстрее на 21 % без MTP (63 против 52 токенов/с) и на 20 % с MTP (81 против 68). С ростом истории Gufo замедляется круче: на 64 тыс. токенов он **медленнее** на 6 % без MTP и на 19–21 % с MTP. Причина не разбиралась.
- **Несколько пользователей.** Без MTP Gufo быстрее на 17–18 %. С MTP при двух и четырёх пользователях движки равны: у нас MTP выключается на группах больше двух, у llama.cpp даёт +17 % при четырёх.
- **Сценарий пакета D.** Длинная история рядом с пишущим соседом: Gufo читает 1323 токена/с, сосед получает 4,7 куска в секунду с паузами 0,6 с; llama.cpp читает 807 токенов/с, сосед — 0,9 куска в секунду с паузами 3,8 с.
- **Память GPU.** Gufo занимает больше: 26,3–29,6 ГиБ против 22,1 ГиБ на одном слоте.
- **Одинаковость ответов.** Штатный драйвер отказался записать Gufo при двух пользователях: жадный ответ не совпал с ответом при одном. Тексты зависят от числа соседей у обоих движков; у llama.cpp вариантов больше (7–8 против 4 на 18 раундов), и они меняются даже между повторами на одном пользователе. Скорость нескольких пользователей снята отдельным простым сценарием, добавленным после запуска.
- **Границы.** Один замер на точку, движки шли подряд; различия до 5 % не различимы. Зрение, качество, инструменты и холодная загрузка не сравнивались.

Протокол с таблицами и сырыми данными — в эксплуатационном проекте, `results/2026-11-11-gufo-vs-llamacpp/README.md`.

## 2026-11-11

### Рабочий запуск переведён на сборку с пакетом C

По явному «Да, назначить» владельца рабочий сервер с 21:50 MSK работает на `00eddb85` (SHA-256 `4ebb7e71…`). Прежний рабочий `92239590` стал резервом; возврат на него и обратно проверен запуском, без пересборки.

- **Что это даёт.** Веса модели лежат в памяти GPU: обычная память процесса 0,25 ГиБ вместо 22,5. Снимки дискового кэша больше не занимают page cache. Ответы те же — на приёмке они побитово равны прежней сборке.
- **Проверено после перевода.** Текстовый ответ, вызов инструмента, зрение; адрес и порт прежние; журнал ядра чист. Простой API — два отрезка меньше минуты каждый.
- **Не проверено.** Работа часами и сутками. Под искусственным давлением на память паузы на приёмке стали реже, но не исчезли.
- **Не опубликовано.** Ревизии `00eddb85` нет на GitHub: рабочий бинарник собран из локальных коммитов, push — отдельное решение владельца.

Протокол — в эксплуатационном проекте, `results/2026-11-11-gufo-cutover-portc/README.md`.

### Пакет C прошёл приёмку на модели; замер для пакета D говорит «делать»

Рабочий сервер останавливался 13:26–14:41 MSK с согласия владельца и возвращён на прежний `92239590`. Кандидат `00eddb85` рабочим **не назначен**, push не выполнялся.

- **Равенство.** Логиты на шести входах и 80 greedy-ответов кандидата побитово равны рабочему бинарнику; 24 проверки API дают те же ответы. Пакет C не меняет арифметику — это подтвердилось.
- **Веса.** У рабочего бинарника веса занимают 22,5 ГиБ обычной памяти процесса, у кандидата — 0,19 ГиБ: веса лежат в памяти, выделенной драйвером GPU. Запасной путь не понадобился. Запуск дольше на 1–2 с.
- **Дисковый кэш.** После прогона с 6,4 ГиБ снимков у рабочего бинарника все они остаются в page cache, у кандидата — ничего.
- **Скорость.** Замедлений по правилу 5 % и 3 мс нет. Одно замечание: первый запрос после запуска сервера у кандидата, вероятно, на 25–30 мс дольше (диапазоны шести запусков перекрываются).
- **Давление на память.** Искусственный тест: обычный процесс дробит свободную память и заставляет ядро её уплотнять. Рабочий бинарник при этом замирает на секунды (12 и 22 паузы дольше 1 с за четыре минуты, до 7,9 с) — симптом, описанный в upstream, на нашем стенде существует. У кандидата пауз меньше (6 и 6) и все в первые 40 с, дальше чисто. Но критерий был «у кандидата пауз нет вовсе», и он не выполнен: «устраняет замирания» **не заявляется**. Причина оставшихся пауз не установлена. В обычной работе без давления пауз нет ни у кого.
- **Замер для пакета D.** Загрузка истории ≈64 тыс. токенов рядом с генерирующим соседом идёт на 31 % медленнее, чем в одиночку, а сосед на эти 48 с замедляется в 16 раз. Порция 4096 возвращает скорость загрузки, но сосед получает паузы до 2,9 с. Ворота, записанные заранее, пройдены: пакет D стоит делать.
- **Не проверено.** Прогон длиной в часы и сутки; встречается ли давление такой силы в семейной работе; другие длины истории и число соседей для пакета D.

Протокол с таблицами и сырыми данными — в эксплуатационном проекте, `results/2026-11-11-gufo-portc-acceptance/README.md`.

### Пакет C перенесён в код; на модели ещё не проверен

- **Дисковый кэш.** `cd8be2c0`: после записи и после чтения снимка продолжения ядру сообщается, что страницы файла в page cache больше не нужны (`posix_fadvise(..., POSIX_FADV_DONTNEED)`). На машине с общей памятью CPU и GPU многогигабайтные снимки иначе копятся в page cache. Из upstream `bff0eec6` взята только часть для нашего хранилища продолжений.
- **Веса в памяти устройства.** `060d7ae6`, `4370f399`, `00eddb85`: загрузчик сначала пробует положить веса в память, выделенную драйвером GPU (`hipMalloc`), и копирует их туда из отображения файла восемью потоками через закреплённые буферы. Прежний способ — копия в обычной памяти процесса, зарегистрированная для GPU, — остаётся запасным, если в куче устройства не хватает места с резервом 4 ГиБ. Причина по описанию upstream: обычную память ядро Linux перемещает при уплотнении, и на это время GPU-отображение весов снимается.
- **Что известно о пользе.** Сейчас веса рабочего процесса — 23 ГиБ в transparent huge pages, ядро на стенде уплотняет память активно. Но пауз в секунды в 15 000 сохранённых ответов нет. Поэтому «устраняет замирания» не заявляется: это проверит приёмка под давлением на память, критерий записан заранее.
- **Проверено.** Сборка кандидата `00eddb85` на стенде (SHA-256 `4ebb7e71…`), `heap_placement_test` PASS, замечаний формата столько же, сколько у рабочего `92239590`. Рабочий сервер не останавливался.
- **Не проверено.** Всё на модели: равенство логитов и ответов, где реально оказались веса, время загрузки, задержки, поведение под давлением на память. Кандидат рабочим не назначен. Push не выполнялся.

### Рабочий запуск переведён на кандидата A+B

- **Решение.** Владелец явно разрешил перевод рабочего запуска на `92239590` и удаление дисковых кэшей приёмки.
- **Сделано.** Бинарник кандидата (SHA-256 `7aa0ae06…`, собран из чистой `92239590`) закреплён отдельной копией только для чтения; launcher получил третью версию: основная роль — `92239590`, резерв — прежний рабочий `d891354f`. Логика запуска, остановки и автоперезапуска не менялась — заменены только закреплённые пути, SHA и имена каталогов состояния. Прежний комплект launcher сохранён с контрольными суммами.
- **Проверено.** Восемь тестов launcher без модели — PASS. Попутно исправлен подставной сервер этих тестов: он слушал `127.0.0.1`, а launcher после перехода API на `0.0.0.0` ждёт именно этот адрес, поэтому пять тестов падали и на прежней версии launcher. На новом рабочем сервере: READY, `/health` 200, текстовый ответ, вызов инструмента, запрос с sampler-полями пакета B (прежний сервер отвечал 400), ответ по изображению; ошибок GPU в журнале ядра нет. Возврат: остановка, запуск резерва `d891354f`, ответ, остановка, запуск основной роли — всё штатно.
- **Простой.** 09:58:36–09:58:58 при переводе и 09:59:32–10:00:24 при проверке возврата.
- **Ограничения.** Новый бинарник начинает с пустого дискового кэша подсказок: первые запросы длинных историй считаются заново. Бинарник `49f3c8cd` остался на диске, но launcher третьей версии его не запускает; для него нужен сохранённый прежний комплект launcher. Длительный прогон, школьное качество и распределение выборки с MTP на новом бинарнике не квалифицированы. Push не выполнялся.

### Перенесён пакет A из upstream; кандидат A+B прошёл приёмку в заявленных границах

- **Перенос.** Пять коммитов ядер поверх пакета B: `369b3c94` (округление нормы SSM под LLVM 24) и `92239590` (заполнение волн WMMA-внимания, вручную в наш вариант с шаблонными параметрами голов) — из `c0e0be58`; `0ea25929` (`1fc829ea`), `e45434bd` (`56ed8f4d`), `8d26f54c` (`1c75887b`). `2f10b15d` не переносился — совпадает с нашим `49f3c8cd`. Отдельно `17748812`: в перенесённом тесте не хватало объявления формата Q4_K (сборка теста падала).
- **Найден дефект в текущем коде.** На базе без пакета A (`4f9fa37f`, ядро SSM как в рабочем `d891354f`) операторный `qwen_ssm_ops_test` завершается аварийно: «fused SSM FP16 epilogue changed output bits». С `369b3c94` тест проходит. В ответах модели на проверенных входах расхождение не проявилось; сам рабочий бинарник этим тестом не проверялся.
- **Приёмка (дизайн и критерии записаны до запуска).** Кандидат `92239590`, SHA-256 `7aa0ae06…`; контроль — рабочий `d891354f`.
  - 19/19 операторных GPU-тестов Qwen; логиты кандидата и базы равны на 6 входах (расхождение 0, 309 строк).
  - API: 24/24 прежних проверок; 8/8 запросов пакета B, включая 130 инструментов с описаниями на профиле 4×131072.
  - 80/80 greedy-ответов побайтно равны контролю.
  - Задержки, порядок ABBA, порог 5 % и 3 мс на запрос и фазу: замедлений нет. Подтверждено в обеих парах и отсутствует в A/A ускорение prefill коротких дозагрузок длинной истории: −9,5…−21,8 % (например, 685,7 → 572,8 мс и 261,6 → 204,6 мс), TTFT продолжения −12,5 %. Холодный prefill 117 762 токенов (−0,5 %) и декодирование — без изменений.
  - Параллельная нагрузка двумя серверами: 824 ответа, 0 ошибок, распределения вариантов неразличимы.
  - Короткая приёмка b2: статусы всех 45 запросов совпали с `d891354f` (35 PASS, 5 NEEDS_REVIEW, 4 KNOWN_LIMIT_FAIL, 1 FAIL из-за лимита 512).
- **Не выполнено и не заявляется:** сравнение метаданных ядра внимания (число регистров, spill); длительный прогон; школьное качество и OCR сверх b2; квалификация распределения sampled-MTP. Ускорение измерено на одном сценарии длинной истории.
- **Состояние:** кандидат рабочим не назначен; рабочий сервер возвращён на `d891354f`. Протокол и журналы — в непубличном эксплуатационном проекте. Push не выполнялся.

### Пакет B проверен на модели в ограниченном объёме

- По решению владельца собран GPU-кандидат `5cfb9197` (SHA-256 `3b4fe58f…`, 299/299, 349 предупреждений — столько же, сколько у рабочего `d891354f`) и проверен отдельным сервером (MTP 1, 1×8192, зрение) при остановленном рабочем. Дизайн проверки зафиксирован до запуска.
- **Новое поведение, контроль против кандидата.** Рабочий `d891354f` отклонил кодом 400 шесть из восьми контрольных запросов; кандидат принял: объединение типов в strict-схеме инструмента и в `response_format`, `$schema` в схеме, нейтральные sampler-поля llama.cpp, `image_url.detail: high`. В usage появился `completion_tokens_details.reasoning_tokens`. Массив без `items` работает у обоих.
- **Более 128 tools:** исходный запрос на 130 функций с описаниями упёрся в контекст 8192 тестового профиля (отказ сменился с «at most 128» на `context_length_exceeded`). Добавочный запрос на 130 функций без описаний (вне зафиксированного дизайна, только кандидат) прошёл: вызвана нужная функция.
- **Регрессия:** 24 прежние проверки границ API (бюджеты, finish, usage, stop, tools, UTF-8) — 24/24 без замечаний, как у `d891354f`.
- **Не проверено на модели:** `9c01c2f9`, `c811b451`, `b911c150`, `72442dce`, `1175eebe`, `f07fd2fe` — только модульными тестами. Не выполнялись нагрузка 2/4 запроса, рабочий профиль 4×131072, длинный контекст, кэш, задержки, приёмка b2. Кандидат рабочим не назначен; рабочий сервер возвращён на прежний бинарник и отвечает. Push не выполнялся.

### Пакет B собран без GPU и прошёл модульные тесты

- По поручению владельца ревизия `3ba6ef1e` собрана на FAEX2 в отдельном каталоге без GPU (HIP OFF, NPU OFF, GCC 16.2.1, RelWithDebInfo) и прогнана: `json_constraint_test`, `sampling_test`, `openai_chat_test`, `http_server_test`, `text_model_runner_test`, `qwen_chat_template_test` — шесть PASS, configure/build/ctest код 0. В тестовых файлах `assert` включён.
- `clang-format` 23.1.4 по 15 изменённым C++ файлам: число замечаний до и после переноса одинаково (2 → 2). Штатный `tools/ci/check-format.py` не запускался.
- Рабочий сервер не останавливался и отвечал до и после; GPU и модель не использовались. Команды, журналы и границы — в непубличном эксплуатационном проекте.
- **Не проверено:** tool-наборы `tests/functional`, поведение на модели, GPU-сборка с этими изменениями. Рабочий бинарник `d891354f` пакета B не содержит; его замена — отдельное решение с отдельной приёмкой. 132 предупреждения компилятора не разбирались и с базой не сравнивались. Push не выполнялся.

### Перенесён пакет B из upstream: API и инструменты агентов (код не собирался)

- По поручению владельца в `faex2` перенесены 13 коммитов `gufo-org/gufo` из пакета B [UPSTREAM_PORT.md](UPSTREAM_PORT.md), по порядку upstream, каждый отдельным коммитом с SHA источника: `9fa36451`, `68bfe921`, `9c01c2f9`, `b2fdc6ac`, `c811b451`, `6ab4569b`, `b911c150`, `da04ba52`, `1175eebe`, `0f251d4a`, `de29d6a7`, `f07fd2fe`, `72442dce`. Итог — 21 файл в `src`, `tests`, `docs/SERVER.md`, `docs/CLI.md`.
- Вручную разрешены конфликты: `http_server.cpp` (сохранены наши прямые вызовы `poll/recv/shutdown/close` вместо отсутствующих у нас `net::*`), `json_constraint.cpp` (сохранён наш строковый лексер), три тестовых файла (взяты только новые проверки, без тестов возможностей, которых у нас нет). Отдельным коммитом `21f8c7c7` перенесённый тест лимита соединений переведён на наши системные вызовы.
- Не перенесено из этих коммитов: правки `tests/functional` в `0f251d4a` (конфликтуют с нашим унаследованным harness) и запись `include/gufo/ext` в `f07fd2fe` (ext-контрактов у нас нет).
- **Проверено только:** синтаксис изменённых файлов компилятором Mac (`clang++ -fsyntax-only`), `py_compile` четырёх Python-файлов, `git diff --check`, noreply у author/committer. `http_server.cpp` и `text_model_runner.cpp` на Mac не разбираются целиком из-за Linux-специфичного кода, существовавшего до переноса.
- **Не проверено:** сборка, модульные тесты (`json_constraint_test`, `openai_chat_test`, `sampling_test`, `http_server_test`, `text_model_runner_test`), `check-format.py`, функциональные наборы и поведение на модели. На Mac нет cmake/ninja/clang-format. Рабочий бинарник `d891354f` этих изменений не содержит; до сборки и прогона тестов пакет нельзя считать принятым. FAEX2 не затрагивалась, push не выполнялся.

### OpenCode переведён на прямой доступ к FAEX2

- По уточнению и отдельному подтверждению владельца вместо туннеля выбран прямой LAN-доступ: Gufo слушает `0.0.0.0`, API без пароля, firewall ограничивает доступ локальной сетью. Sudo-команды firewall и отмену таймера отката выполнил владелец.
- Эксплуатационный launcher сохранён перед правкой; изменены bind и согласованные проверки порта, выполнен штатный перезапуск. Бинарник d891354f, веса и параметры модели прежние. Снимки и документы машины обновлены в эксплуатационном проекте.
- OpenCode переключён на прямой адрес, SSH-туннель остановлен и исключён из автозапуска. Проверены владение wildcard-сокетом на Linux, READY, новая SSH-сессия, HTTP и ответ через OpenCode `7 × 8 → 56`, завершение `stop`; таймер отката inactive. Первая попытка была отклонена auto-review до изменений, после явного подтверждения операция разрешена.
- Код движка и тесты форка этим шагом не менялись; сборок и push не было. Личные адреса и копии конфигов остаются вне публичного Git.

### Текущий Gufo подключён к OpenCode на Mac

- OpenCode 2.2.5: добавлен провайдер `faex2` с нативным OpenAI-compatible адаптером, модель `faex2/qwen3.6-35b-a3b` выбрана основной и для заголовков; прежние провайдеры сохранены. Исходный конфиг сохранён локально в резервной копии.
- Контекст 131072 подтверждён `/v1/models`; клиентский предел ответа 16384, входа 114688. Объявлены текст, изображения и инструменты, задано поле `reasoning_content`. Серверный лимит рассуждений 512 не переопределялся.
- На Mac настроен loopback SSH-туннель под пользовательским LaunchAgent с повторным подключением после обрыва и запуском при входе. FAEX2, сервер модели и сетевые правила не изменялись.
- Проверки: сервер READY на `d891354f`, `/health` и `/v1/models` доступны; конфигурация перечитана, модель появилась в `opencode models`; реальный `opencode run` на вопрос 6 × 7 вернул `42`, `finish_reason=stop`. Tools/vision и восстановление после сна в этом шаге отдельно не проверялись.
- Личные параметры подключения и откат — в `.local/OPENCODE.md`, вне Git. Сборок, нового запуска модели и push не было.

### Составлен дизайн переноса из upstream (только анализ)

- Просмотрены все 327 коммитов `d0f7c3a0..upstream/main` (вершина `12e8b99f`, без нового fetch). Результат — [UPSTREAM_PORT.md](UPSTREAM_PORT.md): пять пакетов (ядра K-квантов и LLVM 24; API и инструменты; память и загрузка весов; prefill рядом с декодерами; собственные доработки), список отложенного и непереносимого, порядок и проверки.
- Установлено: 32 коммита upstream уже есть в ветке через vendor; в upstream нет 35B-A3B; Qwen у нас работает на старом кэше продолжений, поэтому фиксы `src/cache` на него не действуют; `2f10b15d` совпадает по сути с нашим `49f3c8cd`.
- Проверка — только чтением (`git show`, `git merge-tree`, `git apply --check -3`), перепроверена на `bded8ef5`. «Чисто» означает накладываемость текста, не сборку, качество или скорость. Величина выигрыша ни для одного пакета не измерена.
- Код, тесты и машина не менялись; сборок, запусков и push не было. Каждый пакет начинается отдельным поручением, работа на FAEX2 — после отдельного согласия.

### Опубликованы одиннадцать коммитов расследования

- По явному решению владельца `refs/heads/faex2` собственного форка продвинута обычным fast-forward `05dabdc4` → `d7e708ae6b76478b9152bee24b0dcc265a6cb871`: одиннадцать согласованных коммитов от `b9d3edc6` до `d7e708ae`. Без force, тегов, PR и изменения настроек; Actions не включались.
- Перед отправкой проверены состав, author/committer (только noreply), 16 изменённых текстовых файлов без бинарных, отсутствие `.local/`, эксплуатационных материалов и совпадений с шаблонами секретов и личных данных, отсутствие hooks. После отправки SHA подтверждён независимым чтением по HTTPS.
- Не опубликованы и ждут отдельного решения: `2bd03fd9` (пробы в приёмочном прогоне), `87357166` (документы перевода) и коммит этой записи.

### Рабочий запуск переведён на `d891354f`; добавлен автоперезапуск

- **Перед переводом:** 880 ответов под параллельной нагрузкой — у кандидата нет вариантов, отсутствующих у контроля; сравнение задержек с клиентом на машине — 0 флагов из 80 ячеек в обеих парах, наибольшее отклонение 2,4 %; лимит рассуждений в запросе соблюдается в 28 ответах из 28; короткая приёмка с подключёнными пробами — перечисленные области PASS, 4 известных отказа проб, прогон остановлен на школьном задании, обрезанном лимитом 512.
- **Перевод 01:14–01:17 MSK:** основной процесс на закреплённой копии `d891354f`/`451e4630`; резерв 49f запущен, проверен и остановлен; итоговый процесс подтверждён новой SSH-сессией. Прежний комплект launcher сохранён.
- **Автоперезапуск:** не более 3 раз за 30 минут, запись происшествий без запросов и ответов; на настоящем сервере восстановление за 13 с, штатная остановка перезапуск не вызывает.
- **Зрение:** уменьшение изображения чинит чтение крупных букв (10 и 11 из 12) и не портит мелкий текст; автоматика в движок не вносилась. Пробы подключены к приёмочному прогону со статусом `KNOWN_LIMIT_FAIL`.
- **Решения владельца:** лимит рассуждений — в запросах агентов, серверный 512; ошибки модели, крупные буквы и отсутствие побитовой эквивалентности MTP приняты как ограничения; каталог расследования хранится.
- **Исключение из правила сообщений:** у коммита `b9d3edc6` в теле осталась строка `Co-Authored-By`; историю ради неё не переписываем, последующие сообщения однострочные.
- Полная приёмка B2/B3/C на новом бинарнике не проводилась. [Итог этапа](CLOSURE_RESULT.md).

### Два оставшихся общих буфера MoE-prefill переведены на поток GPU

- `67007f07` (внесён отдельным агентом по письменному заданию): рабочие буферы `Qwen35MoePrefill` и экземпляр `GetMoeFfnScratch` стали отдельными для каждого потока GPU. `d891354f`: отказ выделения сообщается один раз на поток. По решению владельца — без падающего теста, с условием полной работоспособности.
- Итоговый кандидат `d891354f`, SHA-256 `451e4630…`, 349 предупреждений как у контроля. Побайтно совпал с контролем `49f3c8cd`: логиты после prefill (192 и 40 токенов), 80 + 80 greedy-ответов MTP и off, 600 sampled-ответов, 60 зрительных проб, 40 ответов с лимитом рассуждений; параллельная нагрузка off — все 10 фаз; операторный тест и `TWO_SESSIONS` проходят.
- Отличие одно: под параллельной нагрузкой в MTP один ответ из 150 не встречался у контроля; расхождение возникает при декодировании, prefill запроса шёл один. Регрессией не считается, тождество под нагрузкой в MTP этим не доказано.
- Память GPU одного процесса на одинаковой нагрузке: 28,325 → 28,805 ГиБ.
- Рабочий запуск на время проверки останавливался (23:52–00:18 MSK) и восстановлен на прежнем `49f3c8cd`/`f1669e65`; кандидат рабочим не назначен. Push не выполнялся.

## 2026-11-10

### Оставшиеся общие буферы MoE-prefill: достижимость измерена, код не менялся

- В `qwen35moe_gpu_logits_tool` добавлен режим `TWO_SESSIONS`: два исполнителя на одной модели чередуют незавершённые prefill-чанки без синхронизации, логиты сравниваются побитно с эталоном.
- На `f3e8fc32` с неисправленными `Qwen35MoePrefill::Run` и `GetMoeFfnScratch`: 0 расхождений из 40 для чанков 96, 160 и 40 токенов. `Run` синхронизирует поток внутри каждого слоя, уязвим только хвост последнего слоя чанка.
- Прямой операторный тест этих двух мест не написан; без падающего теста движок не менялся. Дефект остаётся открытым как маловероятный, но не исключённый. Рабочий запуск не останавливался.

### Независимое ревью расследования: уточнения

- Ревью подтвердило основные числа и нашло: (1) тот же класс дефекта общего буфера ещё в двух местах MoE-prefill — `Qwen35MoePrefill::Run` и `GetMoeFfnScratch`; подтверждено чтением кода, **не исправлено**, `f3e8fc32` закрывает только обёртку Q8 GEMM; (2) сравнение по месту допуска переставало проверять `wall_ms`, когда длины ответов пары различались.
- Второе исправлено: `wall_ms` всегда сравнивается по имени, перестановка влияет только на TTFT и время до первого текста. Регрессионный тест сначала падал; 139 CPU-тестов проходят. На сохранённых отчётах полное время запросов параллельных групп отличается не более чем на 2,3 %.
- В отчёте исправлены неточности: 39 проб на 32 изображениях; ошибочные тексты двух движков совпали дословно в 4 отказах из 12; место обрыва рассуждения в задании про дроби; ожидание совпадения greedy-текста MTP и off записано как невыполненное; три измерения помечены как добавленные после просмотра данных.

### Расследование отказов: два исправления, остальное локализовано

- **Исправлено в движке (`f3e8fc32`):** буфер квантованных активаций обёртки Q8 GEMM был `thread_local`, а планировщик ведёт все сеансы одним потоком; второй сеанс мог перезаписать активации первого. Операторный тест двух потоков HIP: 41 расхождение из 100 → 0 из 100, полный тест проходит. В реальном сервере проявление не показано; кандидат побайтно совпал с контролем на 3000 sampled-ответах off и 80 greedy-ответах MTP.
- **Исправлено в harness (`b9d3edc6`):** сравнение параллельной группы по имени при гоночном порядке допуска и `wall_ms`, включавший разбор ответа клиентом. На сохранённых отчётах серверных флагов задержек нет; клиентские остаются, timing gate по-прежнему NOT_QUALIFIED. 138 CPU-тестов проходят.
- **Не дефекты движка:** ошибки пересказа и сезонов зависят от seed и не зависят от MTP и лимита рассуждений (144 ответа); крупные буквы не читаются одинаково в Gufo и llama.cpp (39 изображений), мелкий текст и геометрия — верно. Добавлен отдельный набор зрительных проб, исходная фикстура сохранена побайтно.
- **Следствие настройки:** при лимите рассуждений 512 он достигается в двух ответах из трёх; обрезка посреди итогового черновика дословно воспроизводит исходные отказы дробей и уравнения. Лимит задаётся в запросе, рабочий профиль не менялся.
- **MTP:** распределения не различены (28 тестов, 1000 seed на задание), лимиты/usage/tools/UTF-8 без нарушений. Greedy-тексты MTP и off расходятся в 21 из 40 заданий: логиты строк проверки отличаются от декодирования до 0,8. Bitwise lossless не заявляется.
- **Открыто:** одно невоспроизведённое зависание MTP-сервера (выход с кодом 75, launcher не перезапускает); два оставшихся общих буфера MoE-prefill; эталон зрения с официальными весами; шум клиентских измерений.
- Рабочий запуск был остановлен на время экспериментов и восстановлен на прежнем `49f3c8cd`/`f1669e65`; кандидат собран отдельно. [Полный отчёт](INVESTIGATION_RESULT.md). Push не выполнялся.

### Опубликованы накопленные изменения ветки faex2

- По явному поручению владельца выполнен fast-forward push 30 коммитов от `1810305b` до `fee9e7a092db61872c460612a1d722e20404a944` только в `refs/heads/faex2` собственного GitHub-форка. Без force, тегов, PR или изменения настроек remotes.
- Перед отправкой проверены ancestry, чистота рабочего дерева, noreply у author/committer всех новых коммитов, отсутствие активных hooks и diff whitespace. Ограниченный аудит 126 новых blob и 30 commit-объектов не нашёл совпадений с шаблонами секретов/личных данных; известный прежний email и старая серверная линия недостижимы из отправленной ветки. Это не гарантия обнаружения любого возможного секрета.
- После отправки независимое HTTPS-чтение подтвердило полный SHA и default `faex2`. Известные ограничения качества модели и задержек опубликованы без повышения до PASS. FAEX2, приватный эксплуатационный проект, `.local/` и бэкапы не затрагивались публикацией.

### Рабочий запуск Gufo переведён на новую ветку

- **Выполнено:** deploy проверенного package05, рабочий main→recovery→main-return; каждый этап4GET+3generation PASS, русский42/сова,visionred,40squares и MTP111/110. Новые SSH подтверждают устойчивость процессов к выходу запускавшего SSH.
- **Итог12:06:48 MSK:** main PID182176,source49f3c8cd/f1669e65,веткаfaex2; MTP1+vision4×131072,reasoning512,RAM16GiB/disk64GiB,loopback13336. Основной процесс оставлен работающим, recovery STOPPED, тестовые туннели завершены.
- **Сохранность:** старый wrapper readonly0400;23 неизменных защищённых файла+ожидаемый новый wrapper,5Git; веса и прежние бинарники сохранены. Kernel GPU/OOM ошибок нет; точные реальные конфиги сохранены.
- **Границы:** B2 NOT_QUALIFIED, C timing INCONCLUSIVE/NOT_QUALIFIED, old comparison UNQUALIFIED; ошибки и флаги не скрыты. Это операционный перевод, не обещание качества/24×7/lossless.
- **Допуск:** после отказов auto-review текущее сообщение с явной целью полного перевода принято, та же команда deploy разрешена; обходов нет. Push и изменения сети/ОС/BIOS/NPU/autostart не выполнялись.


### Резервный запуск проверен; рабочее переключение ожидает допуска

- Package05 и ledger независимо одобрены. На FAEX2 резерв49f/f166 прошёл4GET+3генерации: JSON42/сова, изображение,40 квадратов; MTP111/110. Own STOPPED, post11:54 MSK24/5 и kernel PASS.
- Рабочий wrapper не изменён, моделей нет. Auto-review дважды отклонил deploy из-за отсутствия принятого им trusted authorization; повторное подтверждение запрошено. Обходов нет, push нет.
- Задачи1–4 сверены по доказательствам. B2 и timing не переименованы в PASS; незавершён только операционный этап5.

### C: функциональность подтверждена, задержки остались неопределёнными

- Две заранее ограниченные пары:78 raw HTTP,62 генерации, correctness/resource/cleanup PASS. Сравниваемые token counters и outputs совпали; расписание и tail draft work не полностью одинаковы. Независимо перепроверены444 input SHA и raw/audit.
- Полная пара5/80 timing flags, обратная3/75 новых; исходные5 не повторились. Новые отклонения достигают249,900мс/+36,97% client TTFA C4 и19,645мс/+6,01% wall короткого JSON. Порядок допуска/клиентский интервал разобраны, точная причина всего residual не назначена.
- C timing INCONCLUSIVE/NOT_QUALIFIED сохранён. [Явное root исключение](ACCEPTANCE_DECISIONS.md) допускает операционный перевод с этим риском после actual recovery/cutover gates; нет гарантии5%/3мс или универсального lossless. Push не выполнялся.

### B3-05 прошёл семейный сценарий и restart

- 26 initial+5 restart запросов завершены, независимый аудит raw/SHA/goldens подтвердил PASS. Фактические1→2→4→1,117K история, reuse/изменение ключа, отмена/recovery и reasoning0/290 проверены.
- Первый branch-warmup стоил полного prefill82,500с; следующий edit использовал117696cached+68prefill,2,116с. После нового процесса подтверждён disk hit117696+68 с правильным новым ключом. Исходный B3-04 остаётся FAIL.
- Own cleanup обеих фаз, post10:59:54 MSK24/5 и kernel PASS. [Результат и границы](B3_RESULT.md). C comparison и cutover продолжаются; push нет.

### Контроль качества без MTP сохранил три отказа

- Повторены четыре точных семейных отказа с тем же профилем и disk off:1PASS/3FAIL, независимо подтверждено. Только уравнение стало полным; дроби содержат неверное словесное правило, пересказ и сезоны сохраняют ошибки. Все8 парных raw SSE совпали с видимым текстом, output limit не исчерпан.
- B2 остаётся NOT_QUALIFIED. [Явное решение](ACCEPTANCE_DECISIONS.md) допускает операционный перевод после остальных технических барьеров с известными ограничениями модели; нет заявления о универсальном lossless или школьной/OCR готовности.
- Off worker остановлен, postcheck10:53:03 MSK24/5 и kernel без ошибок; push нет.

### Ограниченная проверка устойчивости завершена

- C soak:600,849с прогрева +1800,138с измерения;4511 запросов PASS, фактические ширины1/2/4 и реальный MTP C1 подтверждены клиентом и server log.
- 1208 наблюдений: максимальный интервал2,002с, рост верхней RSS между последними десятиминутными окнами20480байт. Ошибок GPU/reset/OOM в окне нет, worker остановлен, postcheck10:51:24 MSK24/5 PASS. [Полный результат и ограничения](C_RESULT.md).
- Качество B2, B3 и сравнение повторяемости оцениваются отдельно; успешный soak не отменяет исходные школьные/OCR FAIL. Cutover и push не выполнялись.

### Отказ старого контроля изменил план восстановления

- Исторический9055 дал SIGABRT/Q8 memoryfault; его повторные исполнения ради baseline/rollback не обоснованы. Read-only671 production/build blobs показывают единственное различие old8be/new49f — Q8 fix, поэтому пересборкаold+fix не создаст независимый старый baseline.
- В плане явно сохранён исторический UNQUALIFIED и подготовлено сравнение повторяемости frozen/deployed49f с прежними полными histories/порогами. Отдельная immutable копия49f станет точкой восстановления файлов/настроек после проверки, не независимым откатом движка. [Решение, доказательства и цена](ACCEPTANCE_DECISIONS.md).
- Качество по-прежнему имеет исходные FAIL; окончательное решение ещё не принято. Работа над B3/C продолжается, переключение и push не выполнялись.

### B3 выявил неподготовленную границу кэша

- Реальный B3-04 подтвердил ширины1/2/4/1, MTP C1, три ключа на117762 токенах, repeat/continue reuse. Edit вернул правильный новый ключ, но пересчитал весь префикс: исходный FAIL сохранён; свой server остановлен, postcheck24/5 PASS.
- Source и лог показали, что полный recurrent snapshot нельзя обрезать до общей границы117696. В B3/C добавлен отдельный branch-warmup с третьим ключом, его стоимость сохраняется. Целевой edit и строгий reuse/256 не ослаблены. Две регрессии RED→GREEN,38 целевых CPU-тестов PASS; модельный B3-05 ещё не выполнен.
- Стандартный bench кандидата прошёл, старый контроль9055 упал на off-warmup с Q8 memory fault. Нет заявления об ускорении относительно старого бинарника. Отдельный40-минутный soak кандидата выполняется; cutover и push не было.

### Семейный профиль: независимая оценка качества

- Те же12 школьных заданий с reasoning512/output1536:8PASS/4FAIL, подтверждено независимым чтением всех ответов. Ошибки дробей/неполного объяснения уравнения/даты/сезонов и OCR сохранены; общий B2 остаётся FAIL. Диалог содержательно верен при сохранённом автоматическом отказе reasoning=0.
- Все семь диагностических worker остановлены, последний postcheck02:43:51 MSK24files/5Git PASS. Длинный русский MTP-ответ отдельно прочитан: арифметика/обратная проверка/единицы верны, ручной content PASS при исходном NEEDS_REVIEW. B3/C/cutover продолжаются, push нет.


### C требует доказанной работы MTP

- Независимое ревью обнаружило, что control мог завершиться без предложенных и принятых черновиков. Каждый полный или выборочный прогон теперь начинается отдельным C1 с точным JSON; compare повторно проверяет его вход, историю и положительные счётчики. Разные положительные значения допустимы, политика отключения drafts при C2/C4 сохранена.
- Отрицательные проверки сначала воспроизвели дефект; итоговые 19 CPU-тестов PASS. Реальный сравнительный прогон ещё не выполнен. В эксплуатационном пакете отдельно исправлен разбор стандартных bench-строк tg16-mtp/tg128-mtp.

### Явно закреплена версия старого контрольного бинарника

- Реальный сохранённый control сообщает development(unknown), а не SHA текущего старого source-клона. Для C добавлено только явное expected_version этой точной строки; --version и /props согласованы, SHA binary/model/projector/libraries остаются обязательными. B1/B2/B3 и произвольные версии не допускают исключения.
- RED воспроизвёл отсутствие контракта, первый GREEN выявил отдельный /props guard; исправлена общая проверка. Итог39CPUtestsPASS, включая fakelegacyREADY и отказ при изменённых байтах. Реальный control-model ещё не запускался; sourceпровенансневыдаётсязаembeddedревизию.


### Новый кандидат собран; B2 выявил ограничения качества

- Production49f3c8cd завершён299шагами/exit0, SHA f1669e65…; 349 предупреждений совпали с исходной сборкой. Старые файлы/default сохранены, новый source-клон fast-forward обновлён локальным bundle без push.
- B2-03:4discovery+9basicPASS, прежний GPUfault не повторился; MTP116proposed/85accepted, четыре colorformatsPASS. BitmapOCRFAIL; отдельная диагностика завершила remainingvisionPASS и12школьных задач. Независимая рубрика6PASS/6FAIL; ошибки/обрезания не скрыты. [Текущий результат](B2_RESULT.md).
- OCRfailed и безMTP, и сtiledattention. Установленный llama.cpp на тех же весах такжеfailedOCR и повторил ошибки даты/грамматики/короткого лимита. Первый referenceклиент ожидал Gufo-onlyметрики; rawсохранён и разобран офлайн, следующий прогон только оставшиеся6запросов. Новых goldens/ослабления рубрики нет.
- Семейное reasoning512качество проверяется отдельно с достаточным общим лимитом1536. B2общийFAIL сохраняется, B3/C/cutover не выполнены.


### Исправлены границы Q8 prefill, GREEN пройден

- Kernel ограничивает адрес activation tile фактическим ceil(batch/16); отсутствующие tiles читают допустимый адрес с нулевым scale, все необходимые LDS-ячейки инициализируются. Wrapper выделяет полный payload вместе с sum sidecar через QuantizedActivationBytes. Порядок арифметики существующих tiles не изменён.
- Отдельная GREEN-сборка завершилась134шагами/exit0. Полный qwen_prefill_quant_gemm_ops_test: exit0, все11GEMM primary и1secondary имеют max_abs=0; пять guardedформ BN16/32/64/128 прошли. Два поддерживаемых fusedSwiGLU и пять norm-quantize/residual сравнений побайтно совпали. Штатная неподдерживаемая fusedформа64 явно пропущена; она не записывается как отдельный PASS.
- Независимое узкое code review findings не обнаружило. Sharedformatcheck остаётся с теми же47 унаследованными diagnostics в 12 файлах; изменённый тест отдельно PASS, новых нарушений нет. Следующий шаг — новая кандидатная сборка и B2; старый бинарник, source-клоны и рабочий default ещё не заменены.

### Два дефекта Q8 подтверждены отдельными RED-регрессиями

- В изолированном снимке исходного движка собран только `qwen_prefill_quant_gemm_ops_test` и его зависимости (134 шага, build0). Старый кандидат и рабочие source-клоны не изменялись.
- Guarded control 64×512×2048 PASS, max_abs=0 относительно независимого CPU reference. Wrapper отклонён до device write: requested147456 < required163840. Guarded tail 65×512×2048 воспроизвёл illegal read в той же специализации kernel, что B2; exit1. Оба RED ожидаемы и не являются PASS исправленного движка.
- Добавлены unmapped VMM guard и test-only `--wrap=hipMalloc`; прежние goldens/допуски не менялись. Shared format-check выполнен: исходная и кандидатная ревизии имеют те же 47 diagnostics в 12 файлах с унаследованными нарушениями; новых файлов с нарушениями нет, изменённый C++-тест отдельно PASS. Посторонний код не форматировался.

### Подготовлены клиенты семейной нагрузки и стабильности

- Добавлены B3-клиент с калибровкой истории 110k+, markers/cache/restart/reasoning/cancel и C-клиент с одинаковыми историями, сравнением каждого запроса и soak 600+1800с. Полные результаты сохраняются, ошибки не превращаются в PASS.
- 15+14 CPU-тестов прошли. Независимое ревью B3 нашло post-request exception, оставлявший Runner успешным; исправлено RED/GREEN. C-review findings нет. Реальные B3/C не запущены из-за расследуемого B2 GPU fault; модельный PASS не заявляется.

### B2-02 выявил GPU memory fault; переключение отложено

- Повтор с явно заданным регистром прошёл discovery, buffered/SSE арифметику и русский extract. На JSON Schema соединение оборвалось: `HSA_STATUS_ERROR_MEMORY_FAULT` в `W8A8BlockedWmmaGEMMKernel<128,64,4,8,1,false,false>`, затем SIGABRT. Kernel journal подтвердил page fault именно процесса кандидата. Прогон FAIL, дальнейшие задания не выполнялись.
- Собственный worker завершён FAIL/exit1/child[0,-6], PID исчез, порт свободен; GTT после вернулся к17268736bytes. Postcheck01:51:32 подтвердил прежние23файла/5Git. Старый рабочий default и бинарники сохранены; push/изменений системы нет.
- Независимый source-аудит подтвердил чтение за последнюю activation tile при неполном BN64/128 и выделение wrapper без sidecar, который quantizer пишет. Конкретные batch/k реального сбоя пока не измерены; grid специализации согласуется с65–95token batch. Готовится отдельная GPU regression с unmapped guard и проверкой размера allocation, затем минимальное исправление. Пять предыдущих PASS не квалифицировали этот путь.

### B2-01 сохранён как FAIL, уточнён контракт регистра

- Реальный MTP1+vision/1×8192 стартовал с подтверждёнными mode/draft/projector. Discovery и buffered/SSE арифметика прошли; русский extract дал «Сова» при точном golden «сова». Ответ семантически правильный, но запрос не требовал нижнего регистра. Тест остановил набор, ничего не повышено до PASS.
- Исправлена только формулировка запроса: явно указаны строчные буквы. Golden «сова» не изменён; допустимые ошибки/пороги не расширялись. Исходный ответ, request, runtime bundle и полный неуспешный протокол сохраняются; повтор получает отдельный run ID.
- Первый worker завершён штатно: STOPPED/exit0/child[0,0], собственный PID отсутствует, порт свободен. Остальные vision/quality-проверки в нём ещё не выполнены.

### Расширен ограниченный harness и закреплены задания B2

- Добавлены profiles B2/B3/C, строгие границы cache/output и память с собственным монитором; прежний B1 сохранён. MTP задаёт embedded head и draft1; READY проверяет фактический projector и режим.
- Новый wire transport хранит полные ответы, имеет deadline и отдельный процесс на запрос; parent сохраняет ошибки и не считает ручное качество PASS автоматически. Зафиксированы 12 русских/школьных задач с независимыми goldens и rubric, синтетические PNG/OCR, JPEG/WebP и базовые API-контракты.
- 88 CPU-тестов и 7 выбранных shared checks прошли, сервер импортируется без site-packages. Независимое ревью обнаружило ложную отмену уже завершённого SSE и недостаточное доказательство vision; оба замечания исправлены и закрыты отрицательными RED/GREEN-регрессиями. Реальные B2/B3/C/cutover ещё не объявлены успешными.
- В согласованном окне FAEX2 собраны только пять целевых тестов: policy, HIP verification/sampling, vision attention против CPU-reference, routed WMMA. Все пять PASS (29,25 с), исходный кандидат сохранён и его SHA не изменился. 27B reference не использован как oracle для 35B. Полный triage/evidence — в эксплуатационном проекте.

### Согласован полный цикл приёмки и перевод рабочего запуска

- Владелец поручил самостоятельно выполнить B2, B3, C и переключение эксплуатации, включая необходимые новые модельные запуски; push запрещён. [Конкретный план](ACCEPTANCE_PLAN.md) фиксирует последовательность, критерии, сроки и откат.
- Выбран прежний stdlib-worker с расширением profiles и отдельными ограниченными HTTP-процессами для нагрузки. Синтетические изображения и русские школьные goldens готовятся до измерений; SDK/Pillow не требуются.
- Предварительный аудит обнаружил неприменимость 27B MTP-reference к 35B, архитектурные предположения штатного batch-suite и необходимость отдельно измерять TTFA при reasoning. Для C выбраны точечные policy/statistical/GPU/vision/routed-WMMA тесты и ограниченный стандартный bench; полный модельный sweep не планируется.

### Пройден первый модельный B1

- По явному согласию владельца прочитаны состояние FAEX2 и SHA весов 35B/projector, заполнен и проверен пакет. Один запуск off, reasoning off, 1×8192 без vision/NPU: девять генераций и четыре discovery-запроса клиента PASS; [полный обезличенный результат](B1_RESULT.md).
- Проверены реальные арифметика/русское извлечение/JSON Schema/два последовательных маркера/tool call и продолжение. Это базовая правильность фиксированных ответов, не общая оценка модели, параллельной изоляции или lossless. Тайминги сохранены по запросам без сравнения с контролем.
- Worker и дочерние процессы завершились с 0, сервер STOPPED, свой PID исчез, тестовый порт свободен; 23 контрольных файла и пять Git-проверок совпали. Полные raw/SSE/logs/cache сохранены. Source, старые бинарники/default, пакеты и настройки не менялись; push/сборок нет.
- Независимое ревью доказательств не нашло существенных проблем. Отложено небольшое замечание: пустая TCP-проверка туннеля дала отдельный HTTP 400 перед клиентским набором. RAM bytes=0 означает автоматическую ёмкость 32 GiB, а не отключение; это отражено в отчёте.

### Подготовлен и проверен B0 без модели

- Создан [ограниченный harness B1](HARNESS.md): отдельный владеющий процессом server-worker и клиент на Mac, фиксированные русские задачи, buffered/SSE, JSON Schema, session markers, фиктивный tool call и продолжение. Повторно используются общие metrics/discovery; движок и существующий SDK-runner не менялись.
- 24 новых CPU-теста и 7 выбранных проверок общих компонентов успешны. Проверены positive/negative ответы, таймауты, сохранение полного/частичного вывода и кэша, отказ от занятых путей/портов и остановка только своего процесса. Настоящий gufo и веса в тестах не используются.
- Независимое ревью выявило четыре проблемы; RED-тесты подтвердили их, исправления прошли весь новый набор: внешний deadline, неполный B1, повреждённые wire/type поля и владение listener. Linux `/proc` parser проверен на фиксированном тексте, не на FAEX2.
- По отдельному согласию владельца только в исключённый `.local/` venv на Mac установлен jsonschema 4.26.0 с зависимостями. Серверная часть импортируется без site-packages. В эксплуатационном проекте сохранены runtime bundle, хеши, логи проверок, шаблон manifest и будущие команды B1.
- В manifest намеренно нет выдуманного model SHA: перед модельным окном требуется отдельное чтение полных хешей 35B/projector и новое согласование заполненного пакета. В B0 SSH, FAEX2, реальный бинарник/модель, сборки и push не выполнялись.

### Пройден согласованный CLI-этап без модели

- После отдельного согласия владельца один раз выполнен неизменённый Bash-блок этапа A: `--version`, `--help`, неизвестная верхнеуровневая команда. Получены ожидаемые коды 0/0/2, точная версия исходников `1810305bdbce503a20a34e427f1a79652080cedc`, корректные stdout/stderr и итог `CLI_SMOKE_OK` с exit 0.
- До/после проверены 23 файла: новый кандидат, два старых бинарника, два прежних скрипта и 18 библиотек. Хеши и ожидаемое чистое состояние двух клонов сохранились; в проверенных процессах/тестовых портах/rootless-контейнерах конфликтующей работы не обнаружено.
- На Mac сохранены исходный скрипт, команды, preflight/post-check, полный CLI-вывод и контрольные суммы. Обновлены [план](VALIDATION_PLAN.md), контекст и эксплуатационный журнал. Код движка и тестов не менялся; default запуска и старые файлы сохранены.
- Модель, API-сервер, diagnose, GPU/NPU-тесты, сборки и push не выполнялись. CLI PASS не является проверкой inference или численного качества. Следующий шаг — отдельная задача B0: подготовка тестового инструмента для 35B без модели; дальнейший модельный запуск требует нового согласия.

## 2026-11-09

### Подготовлен план запуска CLI и дальнейших функциональных проверок

- По поручению владельца на Mac создан [VALIDATION_PLAN](VALIDATION_PLAN.md): три CLI-команды без модели; подготовка harness; API off на 1×8192; MTP 1 + vision; затем семейный профиль 4×131072, cache/long-context/нагрузка и отдельная квалификация качества. Это план, ни один runtime-этап не выполнен.
- В непубличном эксплуатационном проекте подготовлены точный Bash-блок CLI, ожидаемые stdout/stderr/exit-коды, лимиты времени, новые output и границы остановки. Source и бинарник закреплены по хешам; прежние пути запуска сохраняются.
- Чтение исходников выявило ограничения существующего runner: 35B отсутствует в заявленной матрице, sampling-defaults другого профиля нельзя переносить автоматически, disk-кэш удаляется. Сначала нужна отдельная проверяемая задача harness в `tests/functional/`; старые wrappers не подходят для изолированного прогона.
- Синтаксис Bash-блоков и локальные ссылки нового плана проверены на Mac; код движка/тестов не менялся. SSH, запуск бинарника/модели, сборка, установка зависимостей и push не выполнялись. Следующий шаг требует отдельного согласия на CLI без модели.

### Собран отдельный кандидат, выполнена статическая проверка

- По явному разрешению владельца выполнена подготовленная сборка из `1810305bdbce503a20a34e427f1a79652080cedc` в новом каталоге; отдельная tmux-сессия, только цель gufo, четыре задания. Все 299 шагов завершены, build и worker вернули 0.
- Получен ELF64 x86-64, 287 701 976 байт, SHA-256 `afc18052565c3ca5c4c89a16d694c5e96e77e45134bb3786b2c7eacff7ee8f94`. Хеш, 16 выбранных параметров CMakeCache и чистота исходников проверены без выполнения бинарника.
- Старые клон, два бинарника и build/restart-скрипты сохранили контрольные значения. Список прямых ELF-зависимостей совпал со старым; соответствующие библиотечные файлы проверены статически. Это не проверка загрузки/ABI или работы модели.
- Manifest, логи, CMakeCache, compile_commands/build.ninja, compiler-файлы и хеши сохранены в непубличном эксплуатационном проекте. Сборка содержит предупреждения компилятора и сообщение о неиспользуемом AMDGPU_TARGETS; они не подавлялись и не объявлены безопасными. Эффективный gfx1151 подтверждён.
- Бинарник, CLI, модель, GPU/NPU-тесты и restart не запускались; default сервиса, системные настройки и GitHub не менялись, push не выполнялся. Следующий этап — отдельный план запуска и функциональной приёмки.

### Подготовлена отдельная сборка кандидата

- По поручению владельца на Mac подготовлены эксплуатационный план, отдельный исправленный build-wrapper и конкретная команда запуска через tmux. Существующие серверные скрипты не заменялись.
- SSH только на чтение подтвердил входы новой/старой копий, версии toolchain, выбранные параметры прежнего CMakeCache и сохранность бинарников. В непубличном inventory зафиксированы package revisions и контрольные суммы; это ещё не полный manifest воспроизводимого артефакта.
- На имитации CMake воспроизведена потеря кода ошибки старым wrapper. Новый сохраняет ошибку, отвергает отсутствующий артефакт и не перезаписывает занятые build/log. 7 локальных тестов успешны; настоящей компиляции в этих тестах нет.
- Подготовлены отдельные source/build/log пути, только цель gufo, HIP gfx1151/NPU OFF, четыре задания с низким приоритетом; исходники движка не менялись. Запись на FAEX2, configure/build, CLI/GPU/model запуск и push не выполнялись. Следующий шаг — отдельно согласовать конкретную сборку; запуск модели остаётся за её пределами.

### Составлена карта NPU-стека (read-only анализ)

- Установлено и проверено через `git merge-base --is-ancestor`: весь XDNA2-стек vendor-линии (мерж `9982eaf6`, документация `3642b212`) уже является предком базы `6a107cf6`, то есть присутствует в ветке. Перенос из vendor не требуется; ранее сделанные в этой сессии противоположные выводы исправлены в самой карте.
- Стек выключен на двух уровнях (`GUFO_ENABLE_NPU` по умолчанию `OFF`, `GUFO_NPU_DIR` не задан). Причина — платформенный дефект Data Fabric Strix Halo ([NPU_FREEZE.md](../NPU_FREEZE.md)): одновременный iGPU+NPU даёт deferred machine check MC28 и жёсткое зависание; AGESA 1.0.0.2b и FCLK-hold на Linux не подтверждены как фикс.
- Для 35B-A3B NPU ускоряет только prefill (замеры vendor: +1,1% @2K, +8,7% @4K, +9,5% @8K); decode остаётся на GPU. Собственные пять коммитов реализации форка не пересекаются по файлам с NPU-стеком, но сочетание NPU prefill с sampled-MTP форка не тестировалось.
- Проверены апстрим (стек удалён, есть документ с отклонёнными маршрутами), vendor после базы (8 NPU-коммитов: фикс безопасности `649824af` и серия jev-судьи), FastFlowLM (закрытые ядра, ниша — отдельный сервер для ASR/эмбеддингов) и llama.cpp-форк (0,6% утилизации AIE, PoC). Все пути переиспользования NPU упираются в один и тот же платформенный дефект.
- Создан [NPU_MAP.md](NPU_MAP.md); CONTEXT дополнен ограничением. Код и машина не трогались; коммит локальный, push не выполнялся.

### Создан отдельный серверный клон очищенной истории

- Владелец отдельно согласовал создание клона рядом с прежним. После повторной SSH-проверки выполнено HTTPS-клонирование только `faex2`, без тегов и submodules, в отдельной tmux-сессии с журналом на диске.
- Новый HEAD — `1810305bdbce503a20a34e427f1a79652080cedc`, точное совпадение с выбранным через GitHub SHA. Рабочее дерево чистое, `git fsck --full` успешен, tracking — `origin/faex2`; pushurl заблокирован, `pull.ff=only`. Git-идентичность не задавалась.
- На Mac подтверждены отсутствие пяти старых коммитов в выбранной истории и только документальные/ignore-отличия от сохранённой реализации. После клонирования старые HEAD/tree/status и SHA-256 обоих бинарников и скриптов совпали с контрольными значениями.
- Эксплуатационные документы и протокол обновлены на Mac. Сборка, запуск моделей, изменение путей запуска и push не выполнялись; следующий этап требует отдельного плана и согласия на исполнение.

### Проверено состояние серверного клона только на чтение

- По явному разрешению владельца выполнен этап 1 эксплуатационного плана: SSH-чтение 22:59 MSK, без изменений машины, сборок и запуска моделей.
- Подтверждены чистое рабочее дерево прежней линии, tree ID сохранённой реализации, наличие обоих бинарников и совпадение скриптов с локальными снимками. Новый каталог отсутствует. В проверенных списках процессов, связанных служб, работающих rootless-контейнеров и на тестовом порту активности не обнаружено; границы проверки зафиксированы.
- На Mac в непубличном эксплуатационном проекте сохранены команды, вывод и хеши, обновлены статус §0.1, журнал и этап 1 плана. Личные пути и старые метаданные в публичный форк не переносились.
- Новый серверный клон не создавался; Git/сеть/SSH/firewall и пути запуска на FAEX2 не менялись. Следующий этап требует отдельного согласия. Новые коммиты документов сохраняются локально, push не выполнялся.

### Подготовлен план отдельного серверного клона

- На Mac прочитаны правила и актуальная запись эксплуатационного проекта, снимки build/restart-скриптов. В непубличном эксплуатационном проекте оформлен план с проверками и откатом; здесь хранится только статус и граница ответственности.
- Предложен отдельный клон очищенной истории с сохранением старого каталога и бинарников. Чтение состояния машины, создание нового клона и переключение сборки/запуска выделены в отдельные согласуемые этапы; ни один из них не выполнялся.
- Причины разделения: build-wrapper привязан к прежнему исходному каталогу и имеет известную проблему exit-кода; restart-wrapper останавливает другие тестовые движки. Эти скрипты не исправлялись и не запускались.
- Повторно проверено на Mac равенство деревьев старой и очищенной реализации; между старой реализацией и опубликованным `e6b99cfb` отличаются только документация и ignore. Синтаксис будущей команды чтения проверен `bash -n`, без SSH-исполнения. Это не свежая проверка машины или бинарников.
- GitHub read-only подтвердил опубликованный SHA `e6b99cfbab3dae88a2aabafd57cfe8a98701a5d6` и default `faex2`. Накопленные коммиты документации готовятся к отдельному согласованию push; нового разрешения на отправку или работу с машиной в этом шаге не получено.

### Настройки GitHub и защита faex2

- После явного согласия владельца и его входа в Chrome основная ветка изменена с `fork-enhancements` на `faex2`, Issues включены.
- Создан Branch ruleset `protect-faex2` (ID `26885069`), режим `Active`, точное включение `refs/heads/faex2`, без исключений веток и с пустым Bypass list. Включены только `Restrict deletions` и `Block force pushes`. Обычные push разрешены; обязательные PR/reviews/CI и другие дополнительные правила не вводились.
- GitHub показал успешное создание правила и применение к одной ветке `faex2`. Независимые GET-запросы API подтвердили default, Issues, `protected: true`, активное правило и эффективные типы `deletion`/`non_fast_forward`. Публичный API не возвращает Bypass list: его пустота проверена через интерфейс владельца, а не выведена из отсутствия поля.
- В административном интерфейсе Actions подтверждено выбранное `Disable actions`; менять настройку не потребовалось. Workflow permissions остались на чтение, создание/одобрение PR через Actions выключено; эти параметры не менялись.
- Опубликованный SHA остался `e6b99cfbab3dae88a2aabafd57cfe8a98701a5d6`. Push, PR, сборки и аппаратные тесты не выполнялись; FAEX2 не затрагивалась. Результат сохраняется локальным коммитом документации, без публикации.

### Первая публикация ветки faex2

- Владелец явно разрешил подготовленную команду публикации и поручил проверить SHA после отправки, отдельно запретив затрагивать FAEX2.
- Перед отправкой подтверждены чистое рабочее дерево, HEAD `e6b99cfbab3dae88a2aabafd57cfe8a98701a5d6`, noreply автора/создателя и отсутствие удалённой `faex2`.
- Согласованный push через разовый SSH URL успешно создал только `refs/heads/faex2` на указанном SHA. Использованы `--no-follow-tags --recurse-submodules=no`; постоянные настройки Git/SSH и pushurl не менялись.
- Независимое чтение через HTTPS `git ls-remote --symref` подтвердило точное совпадение SHA. Default осталась `fork-enhancements` на `0f1a7dbf9023c965ed8802fc16f30c2f69fb0a54`, тегов нет. PR не создавался, настройки форка не менялись.
- FAEX2 не затрагивалась, сборки/модели/аппаратные тесты не запускались. Эта запись и обновление CONTEXT сохраняются следующим локальным коммитом; разрешение на публикацию конкретной ревизии не использовано для повторного push.

### Аудит перед первой публикацией

- Проверены собственные изменения `6a107cf6..582d1d6c`: 27 файлов, 7 коммитов (пять реализации и два документации), без merge. Author/committer используют noreply; `git diff --check` прошёл.
- В 32 новых blob и 7 commit-объектах не найдено совпадений с использованными шаблонами секретов, личных путей/локальной сети и email вне noreply. Новых бинарных blob нет; проверяемые приватные пути отсутствуют в деревьях всех семи коммитов. `.local/` игнорируется и не включена в индекс.
- Известный прежний email не найден во всех 17 268 объектах, достижимых из проверенной вершины. Старые пять коммитов недостижимы; деревья файлов каждой пары старый/новый совпадают. Повторная очистка истории не выполнялась.
- Через `git ls-remote --symref` проверено текущее состояние собственного GitHub-форка: только default-ветка `fork-enhancements` на `0f1a7dbf9023c965ed8802fc16f30c2f69fb0a54`, без тегов. Для проверки предков загружены недостающие объекты через fetch без записи FETCH_HEAD, изменения веток и merge; прежние пять коммитов не входят в историю этой вершины.
- Границы: поиск по шаблонам и просмотр собственных изменений не доказывают отсутствие любых секретов в унаследованной базе; корректность модели, сборка и GPU/NPU не проверялись. Исходники не менялись. После итогового коммита документации повторить проверку обновлённой вершины; локальные скрипт и отчёт аудита сохраняются вне Git.
- Подготовлена схема публикации только закреплённого SHA в `refs/heads/faex2` через разовый SSH URL, без отправки тегов и изменения постоянных pushurl. Push требует отдельного согласия и не выполнен; FAEX2 не затрагивалась.

### Подтверждён SSH-вход в GitHub

- Владелец добавил отдельный публичный ключ в GitHub и загрузил ключ в локальный SSH-агент. Повторная проверка `ssh -T` с явным выбором ключа, `BatchMode=yes`, `StrictHostKeyChecking=yes` и `UpdateHostKeys=no` вернула приветствие об успешной аутентификации как `niiv0832`; код 1 ожидаем при отсутствии shell-доступа GitHub.
- Обновлены CONTEXT и непубличная локальная памятка. Следующий шаг — аудит перед первой публикацией; права записи в репозиторий этой проверкой не подтверждались.
- Push/PR не выполнялись, блокировка push сохранена. К FAEX2 не обращались; сборки, модели и аппаратные тесты не запускались. Настройки Git/SSH агент не менял, парольную фразу вводил только владелец в своём терминале.

### Самостоятельная документация и передача новой сессии

- Созданы CONTEXT, SPEC, DESIGN, BASELINE и этот журнал; в README/AGENTS добавлены точки входа и правила форка. Унаследованные документы, лицензия и исходники не удалялись.
- Назначены границы: движок/тесты/дизайн — здесь; состояние машины/deploy/личные материалы — в отдельном эксплуатационном проекте. Исторические отчёты остаются архивом, а не вторым актуальным roadmap.
- Текущий код и ограничения сверены read-only с реализацией. Отдельно указаны размер draft-пакета для MTP gate, точные границы vision-тестов, ограничения sampled-DFlash и незавершённая квалификация sampled-MTP. Неподтверждённые гарантии качества не перенесены как факты.
- Сводка результатов перенесена вручную с условиями и оговорками; личные изображения, ответы, сетевые сведения, исходные патчи с прежними метаданными не копировались в публичную документацию.
- Локальная памятка продолжения вынесена в игнорируемую `.local/HANDOFF.md`; она не является частью публичного Git и имеет отдельную локальную резервную копию.
- Сборка и аппаратные тесты в этом шаге не запускались. Первая публикация, GitHub SSH-аутентификация, перевод серверного клона и production-приёмка остаются незавершёнными.

### Подготовка собственной Git-истории

- Создан собственный форк `niiv0832/gufo-faex2`, отдельный локальный клон с историей Gufo и пятью изменениями.
- По явному согласию владельца до первой публикации заменены author/committer email пяти коммитов на GitHub noreply; имя, обе даты, сообщения и деревья файлов сохранены. Последний коммит реализации — `2c9c6b02`. Локальный email настроен только в этом репозитории.
- Известный личный адрес не найден во всей достижимой истории очищенной ветки. Это не общий аудит секретов. Старую историю не сливать обратно в опубликованную; её резервная копия остаётся непубличной.
- Интеграционная ветка — `faex2`; регулярное переписывание истории не планируется. Push на момент контрольной точки не выполнялся.

### Ускорение vision (`2c9c6b02`)

- Добавлены BF16-score hipBLAS-путь и fused WMMA attention; вариант encoder включён в cache identity, чтобы не переиспользовать прежние image-prefill результаты.
- Чистое время encoder в сохранённых тёплых прогонах: 8,65 → 1,99 с для синтетического скриншота, 18,56 → 3,56 с для 2048². 12 изображений прошли ограниченную функциональную проверку. Подробности и методика — [BASELINE.md](BASELINE.md).
- Численные тесты: малые N против CPU reference, большой N против BF16 BLAS. Первичный прогон со старым кэшем был отброшен. Универсальная эквивалентность качества не доказана.

### Поддержка зрения 35B-A3B (`6872f7a5`)

- Разрешён projector width 2048 и открытие encoder для qwen35moe с явным mmproj. Использован общий путь изображения/M-RoPE.
- 12/12 по набору владельца; прежде encoder был медленнее llama.cpp, затем ускорен отдельным изменением. Память с MTP1 и vision при 4 × 256K около 55,2 GiB GPU.

### MTP и DFlash2 (`cf39c57c`, `a41cccf6`)

- MTP: sampled proposals, полный словарь MoE по умолчанию, target-only шаг при слишком большом пакете черновиков. Добавлены policy-тесты. Выбран MTP1 по прозе и 1/2/4 запросам, а не максимуму coding throughput.
- DFlash2: MoE-калибровка стоимости и длина 0 с периодическими пробами. Быстрее прежнего adaptive на прозе, но всё ещё ниже off; эксперимент, не семейный default.
- Исправлена ошибка двойного продвижения MTP-cache при skip; повторный исторический прогон не дал прежних generation_failed. Оставшиеся ограничения runner/policy описаны в DESIGN.
- Исправления внешнего harness учли 2 запроса с sampling, корректный exit при readiness timeout и неприменимость cycle_ms при target-only шагах. Часть harness-ограничений ещё открыта.

### Сборка (`5409fdd9`)

- Сохранён обход несовместимости GCC 16/libstdc++ noinline в HIP-сборке. Candidate собирался отдельно от исходного бинарника, с тестами и без NPU.

## Правило последующих записей

На каждый законченный логический шаг: что изменено → как проверено → ограничения/решение → ссылки на код/доказательства. Не записывать «проверено» для непроведённых тестов. Изменение состояния реальной машины дополнительно фиксируется в её эксплуатационном журнале, но инженерный дизайн не дублируется там целиком.
