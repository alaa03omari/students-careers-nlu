"""Arabic report for one completed isolated experiment."""
import json
import re
import sys

from .candidates import HERE, MARK, sha


def pct(value):
    return "—" if value is None else f"{value:.2%}"


def generate(name):
    if not re.fullmatch(r"experimental_weakly_supervised_not_approved_\d{8}T\d{6}Z", name):
        raise ValueError("Expected a run name")
    run = HERE/"runs"/name
    m = json.loads((run/"manifest.json").read_text("utf8"))
    v = json.loads((run/"validation.json").read_text("utf8"))
    logs = [json.loads(line) for line in (run/"training.jsonl").read_text("utf8").splitlines()]
    if (any(row["designation"] != MARK for row in [m,v,*logs]) or m["production_eligible"]
            or m["emotion_calibration"] != "blocked" or len(logs) != m["epochs"]
            or sha(next(run.glob("*.safetensors")).read_bytes()) != v["checkpoint_sha256"]):
        raise ValueError("Inconsistent run")
    metrics, runtime = v["metrics"], v["runtime"]
    t, d = m["stats"]["train"], m["stats"]["validation"]
    intent, slot = metrics["intent"], metrics["slots"]["micro"]
    nt = intent["per_class"]["no_task"]
    jordan = metrics["dialect"]["per_class"]["jordanian"]
    arabizi = v["by_orthography"]["arabizi"]
    last = logs[-1]
    body = [f"""# Students & Careers NLU | تجربة MARBERT المعزولة

**{MARK}**

تشغيل محلي `{name}`. كل رقم أدناه يقيس الاتفاق مع وسوم مقترحة آليًا أو مشتقة من قوالب. لا يصلح للتقييم النهائي أو لإثبات جودة النموذج أو للمقارنة مع نموذج إنتاجي. لم تُنفّذ أي عملية ترحيل أو اعتماد.

## البيانات ومصدر الإشراف

المصدر الوحيد ملفا `train.jsonl` و`validation.jsonl` في `data/careers_candidates`. ثُبّتت بصمات الملفين. استُبعدت {t["excluded_imports"]+d["excluded_imports"]} سجلات مستوردة قبل تحويل السجلات إلى أمثلة. اقتصر القبول على `generated_candidate` و`internal` و`authored composition` مع تطابق عائلة القالب والتقسيم ومعرّف النص. لم يُفتح قسم Test ولم تُستخدم سجلات المراجعة. بقيت معايرة المشاعر محجوبة. لا يوجد رأس للمشاعر أو هدف تدريبي لها.

| الوحدة | التدريب | التحقق |
|---|---:|---:|
| الرسائل | {t["messages"]} | {d["messages"]} |
| المقاطع | {t["segments"]} | {d["segments"]} |
| مقاطع no_task | {t["intents"]["no_task"]} | {d["intents"]["no_task"]} |
| الكيانات | {t["slots"]} | {d["slots"]} |
| عائلات التوليد | {t["families"]} | {d["families"]} |
| قوالب المقاطع بعد إخفاء قيم الكيانات | {t["templates"]} | {d["templates"]} |
| لهجة محددة أو فصحى | {t["dialect_eligible"]} | {d["dialect_eligible"]} |
| أقصى طول بوحدات MARBERT | {t["max_tokens"]} | {d["max_tokens"]} |
| كيانات لا تتطابق حدودها مع وحدات MARBERT | {t["subword_misaligned_slots"]} | {d["subword_misaligned_slots"]} |

تحدد قوالب المشروع المؤلفة محليًا النية والفعل الحواري، وتحدد مواضع القيم المُدرجة نوع الكيان وحدوده. يُشتق اقتراح اللهجة من أسلوب القالب وقرائن لغوية. يجمع التدريب بين 12 نية ووسم `no_task` للمقطع غير الطلبي. يظل الشكر فعلًا حواريًا. استُبعدت `unknown` و`not_applicable` من خسارة اللهجة وقياسها فقط. لم تتداخل الرسائل بعد التطبيع أو العائلات أو قوالب المقاطع بين التقسيمين. قد تتكرر المفردات وقيم الكيانات وخصائص التوليد.

## التدريب

استُخدمت النسخة المحلية من [UBC-NLP/MARBERT](https://huggingface.co/UBC-NLP/MARBERT) بمشفّر مشترك من 12 طبقة وعرض 768. ضُبطت جميع المعاملات البالغ عددها {m["parameters"]:,}. يجمع المصنّف درجات وحدات كل مقطع بالمتوسط للنية والفعل الحواري، ومتجهات الرسالة بالمتوسط للهجة. يتنبأ رأس مستقل ببدايات المقاطع. يستخدم رأس BIO التلافيفي تمثيل MARBERT وحرف النص وموضعه داخل الوحدة. يحافظ على 17 وسمًا لثمانية أنواع و`O`. اجتازت كل الكيانات التحويل ذهابًا وإيابًا إلى مواضع النص الأصلي `[start,end)` دون اقتطاع. يبدأ `I` المنفصل كيانًا جديدًا عند فك الوسوم.

ثُبّتت البذرة {m["seed"]} والدُفعة {m["batch"]} وعدد الدورات {len(logs)} مسبقًا. استُخدم AdamW بمعدل {m["encoder_lr"]} للمشفّر و{m["head_lr"]} للرؤوس، واضمحلال {m["weight_decay"]}، وقصّ تدرّج عند 1. جُمعت خمس خسائر إنتروبيا متقاطعة بأوزان فئات من التدريب فقط، تساوي الجذر التربيعي لنسبة تكرار الفئة الأكبر إلى الفئة المعنية بحد أقصى 10. استُخدمت أوزان الدورة الأخيرة دون اختيار حسب التحقق.

| الدورة | الخطوات | خسارة النية | الفعل | اللهجة | BIO | البدايات |
|---|---:|---:|---:|---:|---:|---:|"""]
    for log in logs:
        body.append(f'| {log["epoch"]} | {log["steps"]} | ' +
                    " | ".join(f'{log["mean_batch_loss"][k]:.5f}' for k in ("intent","act","dialect","bio","boundary")) + " |")
    body.append("""
## الاتفاق مع التحقق الضعيف

يعرض الجدول الدقة الإيجابية والاسترجاع وF1 بالتجميع الكلي، ثم متوسط F1 غير الموزون للفئات ذات الأمثلة المرجعية فقط. يساوي Micro-F1 نسبة التصنيفات المطابقة في مهام التصنيف أحادي الفئة. يستخدم القياس المشترك حدود المقاطع المتوقعة. تتطلب مطابقة الكيان تطابق النوع والبداية والنهاية في الرسالة نفسها.

| المهمة | مطابق | مقترح من النموذج | مرجعي ضعيف | Precision | Recall | Micro-F1 | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|""")
    names = {"intent":"نية بحدود معطاة","act":"فعل حواري بحدود معطاة","dialect":"لهجة الرسالة",
             "slots":"كيان مطابق تمامًا","bio":"وسم الحرف بما فيه O","segments":"حدود المقطع",
             "intent_joint":"حدود مع النية","act_joint":"حدود مع الفعل الحواري"}
    for key,title in names.items():
        a = metrics[key]["micro"]
        body.append(f'| {title} | {a["tp"]} | {a["predicted"]} | {a["support"]} | {pct(a["precision"])} | {pct(a["recall"])} | {pct(a["f1"])} | {pct(metrics[key]["macro_supported"]["f1"])} |')
    body.append(f"""
### أين تركز الخلاف؟

- عند حصر المرجع في النوايا الـ12 واستبعاد المقاطع الموسومة `no_task`، تطابق {intent["micro"]["tp"]-nt["tp"]} من {intent["micro"]["support"]-nt["support"]} مقطعًا ({pct((intent["micro"]["tp"]-nt["tp"])/(intent["micro"]["support"]-nt["support"]))}). يشمل هذا الحساب كل توقع خاطئ بـ`no_task` ضمن الأخطاء.
- هناك {slot["predicted"]-slot["tp"]} كيانًا مقترحًا دون تطابق و{slot["support"]-slot["tp"]} كيانًا مرجعيًا دون تطابق. تطابقت المجموعة الكاملة للكيانات في {metrics["slots"]["exact_messages"]} رسالة، بما فيها الرسائل الخالية من الكيانات لدى الطرفين.
- في العربيزي بلغ اتفاق النية {pct(arabizi["intent_accuracy"])}، وبلغ F1 للكيانات {pct(arabizi["slots"]["f1"])}. لا تدل نسبة مطابقة الحروف وحدها على صحة حدود الكيانات.
- تطابقت {jordan["tp"]} من {jordan["support"]} رسالة أردنية. تضم عينة اللهجة الأردنية والفصحى فقط من أصل ثماني فئات مدرّبة. يتضمن تحقق الأفعال سبع فئات فقط من أصل 13. قد تعكس سهولة اكتشاف البدايات علامات الترقيم وبنية القوالب.

### التفصيل بحسب الوسوم المقترحة

| البعد | الفئة | الرسائل | المقاطع | اتفاق النية | اتفاق الفعل | اتفاق اللهجة | F1 الكيانات |
|---|---|---:|---:|---:|---:|---:|---:|""")
    for axis,description in (("by_dialect","اللهجة"),("by_orthography","الكتابة")):
        for key,x in v[axis].items():
            body.append(f'| {description} | {key} | {x["messages"]} | {x["segments"]} | {pct(x["intent_accuracy"])} | {pct(x["act_accuracy"])} | {pct(x["dialect_accuracy"])} | {pct(x["slots"]["f1"])} |')
    body.append("\nالفئتان المنظورتان للرسائل هما اللهجة والكتابة. لا تُجمع صفوف البعدين. الشرطة تدل على غياب مرجع صالح للقياس.")
    for key in ("intent","act","dialect","slots"):
        body.append(f"""
### {names[key]}

| الفئة | المرجع | توقعات النموذج | مطابق | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|""")
        for label,x in metrics[key]["per_class"].items():
            values = " | ".join(pct(x[k]) if x["support"] else "—" for k in ("precision","recall","f1"))
            body.append(f'| {label} | {x["support"]} | {x["predicted"]} | {x["tp"]} | {values} |')
    body.append(f"""
## الموارد وإعادة الإنتاج

- {m["gpu"]} مع PyTorch {m["torch"]} وBF16. استغرقت حلقة التدريب {last["elapsed_s"]:.2f} ثانية، وبلغت ذروة ذاكرة PyTorch المخصّصة {last["peak_allocated_mib"]:.1f} MiB والمحجوزة {last["peak_reserved_mib"]:.1f} MiB.
- أُعيد تحميل ملف الأوزان في عملية مستقلة. استغرق التحقق على دفعات بحجم {runtime["batch"]} مع فك الوسوم بعد الترميز {runtime["validation_with_decoding_s"]:.3f} ثانية. بلغت الذروة المخصّصة {runtime["peak_allocated_mib"]:.1f} MiB والمحجوزة {runtime["peak_reserved_mib"]:.1f} MiB.
- بعد الإحماء، استغرق المرور الأمامي لرسالة واحدة عبر {runtime["single_forward_measurements"]} قياسًا بوسيط {runtime["single_forward_median_ms"]:.2f} مللي ثانية ومتوسط {runtime["single_forward_mean_ms"]:.2f} والمئين 95 بلغ {runtime["single_forward_p95_ms"]:.2f}. القياس متزامن على CUDA ويستثني الترميز وفك الوسوم وواجهة API.
- يحوي [ملف الإعدادات](manifest.json) بصمات المصادر وإصدارات الحزم والتوزيعات، و[سجل التدريب](training.jsonl) متوسطات خسائر الدفعات، و[نتائج التحقق](validation.json) مصفوفات الالتباس بصفوف مرجعية وأعمدة متوقعة. راجع [طريقة إعادة الإنتاج والحذف](../../README.md).
- لا تتضمن التجربة مقارنة مع AraBERT أو Qwen أو تشغيلًا على بيانات بشرية معتمدة. لا توجد تغييرات في النشر أو API أو الواجهة أو قواعد الاعتماد. يجب إبقاء النتائج منفصلة عن قرارات الإصدار.

**{MARK}**
""")
    with (run/"REPORT.ar.md").open("x", encoding="utf8") as f:
        f.write("\n".join(body))


if __name__ == "__main__":
    generate(sys.argv[1])
