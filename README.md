# Chat Completion API + تحليل التوكنز والتكلفة تلقائياً

سكربت Python يرسل الطلبات إلى **OpenAI Chat Completions API**، ثم يحلل كل طلب تلقائياً:
كم توكن استُهلك، كم كلّف بالدولار، وكم ستكون التكلفة عند تشغيله بحجم أكبر.

## ماذا يفعل السكربت في كل طلب؟

| المرحلة | التفاصيل |
|---|---|
| 1. تقدير مسبق (Pre-flight) | يعدّ توكنز الـ prompt محلياً بمكتبة `tiktoken`، ويحسب **أقصى تكلفة ممكنة** قبل إرسال الطلب |
| 2. استدعاء الـ API | `client.chat.completions.create(...)` |
| 3. قراءة `usage` | يقرأ الأرقام الفعلية من رد الـ API: توكنز الإدخال، المخزّنة مؤقتاً (cached)، الإخراج، والتفكير الداخلي (reasoning) |
| 4. حساب التكلفة | يسعّر كل نوع على حدة: إدخال عادي، إدخال مخزّن، وإخراج |
| 5. التحليل | دقة التقدير مقارنة بالرقم الفعلي، سرعة الإخراج (توكن/ثانية)، تكلفة 1000 طلب، توقع التكلفة الشهرية، ومقارنة نفس الاستهلاك على موديلات أخرى |
| 6. السجل | يضيف كل طلب إلى `usage_log.csv`، والأمر `--summary` يعرض الإجمالي لكل موديل |

### معادلة التكلفة

```
cost = (prompt_tokens - cached_tokens) × input_price   / 1,000,000
     +  cached_tokens                  × cached_price  / 1,000,000
     +  completion_tokens              × output_price  / 1,000,000
```

- `completion_tokens` يشمل **reasoning tokens**: هذه توكنز يستخدمها الموديل للتفكير داخلياً ولا تظهر في الرد، لكنها تُحسب في الفاتورة بسعر الإخراج.
- سعر `cached_tokens` أرخص بكثير: OpenAI تخزّن تلقائياً بداية الـ prompt المتكررة عندما يكون طوله 1024 توكن أو أكثر.

## التثبيت

### 1. تثبيت المكتبات

```bash
python -m pip install -r requirements.txt
```

استخدم `python -m pip` وليس `pip` وحده. هكذا تُثبَّت المكتبات في نفس نسخة Python التي ستشغّل السكربت، ويتجنب ذلك خطأ `Fatal error in launcher` على Windows.

### 2. وضع مفتاح الـ API

**الطريقة الأسهل (تعمل على كل الأنظمة):** ملف `.env` بجانب السكربت.

Windows (PowerShell):

```powershell
Copy-Item .env.example .env
notepad .env
```

macOS / Linux:

```bash
cp .env.example .env
```

افتح الملف، استبدل `sk-your-key-here` بمفتاحك الحقيقي، ثم احفظه. السكربت يقرأ الملف تلقائياً.

**أو** ضع المفتاح للـ terminal الحالي فقط:

| النظام | الأمر |
|---|---|
| Windows PowerShell | `$env:OPENAI_API_KEY="sk-..."` |
| Windows cmd | `set OPENAI_API_KEY=sk-...` |
| macOS / Linux | `export OPENAI_API_KEY="sk-..."` |

المفتاح من [platform.openai.com/api-keys](https://platform.openai.com/api-keys). لا ترفع ملف `.env` مع التسليم ولا تشارك المفتاح مع أحد (ملف `.gitignore` يستثنيه من git).

## الاستخدام

طلب واحد مع تقرير كامل:

```bash
python chat_cost_analyzer.py "Explain what a token is in two sentences."
```

اختيار موديل وإضافة system message:

```bash
python chat_cost_analyzer.py -m gpt-4o-mini -s "You are a concise teacher." "What is an API?"
```

تشغيل عدة prompts من ملف (prompt في كل سطر) مع ملخص إجمالي:

```bash
python chat_cost_analyzer.py -f sample_prompts.txt
```

عرض إجمالي الاستهلاك والتكلفة من السجل:

```bash
python chat_cost_analyzer.py --summary
```

إخراج JSON (لاستخدامه في برامج أخرى):

```bash
python chat_cost_analyzer.py --json "Hello"
```

تجربة بدون مفتاح API (وضع المحاكاة، بدون أي اتصال بالـ API):

```bash
python chat_cost_analyzer.py --mock "Hello"
```

### خيارات مفيدة

| الخيار | الوظيفة |
|---|---|
| `-m, --model` | الموديل (الافتراضي `gpt-5-mini`، أو قيمة متغير البيئة `OPENAI_MODEL`) |
| `--max-tokens` | الحد الأقصى `max_completion_tokens` (الافتراضي 2048، ويشمل توكنز التفكير) |
| `--reasoning-effort` | لموديلات التفكير: `minimal` / `low` / `medium` / `high`. القيمة الأقل تعني توكنز أقل وتكلفة أقل |
| `--temperature` | درجة العشوائية (بعض موديلات التفكير لا تقبلها) |
| `--daily-requests` | عدد الطلبات اليومية المستخدم في توقع التكلفة الشهرية (الافتراضي 1000) |
| `--pricing file.json` | تعديل الأسعار أو إضافة موديلات جديدة (انظر `pricing.example.json`) |
| `--input-price` / `--cached-price` / `--output-price` | تحديد سعر موديل مباشرة (دولار لكل مليون توكن) |
| `--log` / `--no-log` | مسار ملف السجل، أو إيقاف التسجيل |
| `--no-reply` / `--no-compare` | إخفاء نص الرد أو جدول المقارنة |

## مثال على التقرير

طلب لموديل `gpt-5-mini` فيه 1024 توكن مخزّنة مؤقتاً و320 توكن تفكير:

```
==================== TOKEN & COST ANALYSIS =====================
Model            gpt-5-mini-2025-08-07  (priced as gpt-5-mini)
Latency          3.12 s      finish_reason: stop

---------------------------- TOKENS ----------------------------
Prompt (input)               1,200
  - uncached                   176
  - cached                   1,024    85.3% of prompt
Completion (output)            350
  - visible answer              30
  - reasoning (hidden)         320    91.4% of output
Total                        1,550
Input / output ratio          3.43
Output speed                 112.2 tokens/s

---------------- PRE-FLIGHT ESTIMATE vs ACTUAL -----------------
Prompt tokens, local (tiktoken)       1,196
Prompt tokens, API reported           1,200   (estimate off by -0.3%)
Worst-case cost before sending    $0.004395   (prompt + all 2,048 max tokens)

-------------------------- COST (USD) --------------------------
Price per 1M tokens: input $0.25 | cached $0.025 | output $2
Uncached input             $0.000044     5.7%
Cached input               $0.000026     3.3%
Output                     $0.000700    91.0%
TOTAL this request         $0.000770
Saved by prompt cache      $0.000230

Per 1,000 requests           $0.7696
Per month                     $23.09   (at 1,000 requests/day)
Requests per $1                1,299

--------------- SAME TOKEN USAGE ON OTHER MODELS ---------------
gpt-5-nano          $0.000154    0.20x
gpt-4.1-nano        $0.000183    0.24x
gpt-4o-mini         $0.000313    0.41x
gpt-4.1-mini        $0.000733    0.95x
gpt-5-mini          $0.000770    1.00x  <- this run
o4-mini             $0.002015    2.62x
gpt-4.1             $0.003664    4.76x
o3                  $0.003664    4.76x
gpt-5               $0.003848    5.00x
gpt-4o              $0.005220    6.78x
Note: assumes identical token counts; reasoning models usually emit more output tokens.

Prices: OpenAI list prices (Standard tier). Verify at https://openai.com/api/pricing
================================================================
```

## الأسعار

الأسعار المضمّنة في `DEFAULT_PRICING` داخل السكربت هي أسعار OpenAI الرسمية (Standard tier) لكل مليون توكن.
**الأسعار تتغير**، لذلك تأكد منها في [openai.com/api/pricing](https://openai.com/api/pricing) وعدّلها عند الحاجة باستخدام `--pricing`.

إذا كان الموديل غير موجود في الجدول، يعمل السكربت عادياً ويعرض التوكنز، لكنه ينبّهك أن التكلفة غير متاحة حتى تضيف السعر.
السكربت يتعرف على النسخ المؤرخة (مثل `gpt-4o-mini-2024-07-18` ← `gpt-4o-mini`)، ولا يخمّن أسعار موديلات مختلفة (`gpt-5-pro` لا يُسعَّر بسعر `gpt-5`).

## الاختبارات

```bash
python -m pytest -q
```

29 اختباراً تغطي: معادلة التكلفة، الـ cached والـ reasoning tokens، عدّ التوكنز، مطابقة أسماء الموديلات، ملف السجل، قراءة ملف `.env` بترميزات Windows، واجهة سطر الأوامر، واختبار شامل يشغّل مكتبة `openai` الحقيقية ضد سيرفر محلي يحاكي الـ API.

## ملاحظات

- يستخدم السكربت `max_completion_tokens` بدلاً من `max_tokens` القديم، لأن موديلات التفكير (gpt-5، o3، ...) ترفض `max_tokens`.
- إذا انتهى الرد بـ `finish_reason: length` فهذا يعني أن الرد قُطع. السكربت ينبّهك، ويقترح `--reasoning-effort low` إذا كانت توكنز التفكير هي التي استهلكت أغلب الحد.
- `tiktoken` يحمّل ملف القاموس من الإنترنت أول مرة فقط. بدون إنترنت يستخدم السكربت تقديراً تقريبياً ويكتب بجانبه `heuristic`.
- يعمل مع أي سيرفر متوافق مع OpenAI عبر متغير البيئة `OPENAI_BASE_URL`.

## الملفات

```
chat_cost_analyzer.py      السكربت الرئيسي
requirements.txt           المكتبات المطلوبة
sample_prompts.txt         أمثلة prompts لوضع الدفعات (-f)
pricing.example.json       مثال لتعديل الأسعار
.env.example               مثال لملف المفتاح
tests/                     الاختبارات
```
