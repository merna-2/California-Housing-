# الموديلات المتقدمة: دليل الاستخدام في التطبيق

## 1. الملفات
| الملف | المحتوى |
|---|---|
| `models/reg_xgboost.joblib`, `models/reg_rf.joblib` | موديلات الـ Regression (سعر البيت بالدولار) |
| `models/clf_xgboost.joblib`, `models/clf_rf.joblib` | موديلات الـ Classification (فئة السعر) |
| `models/best.json` | أحسن موديل لكل Task (يتحدد بالـ CV) |
| `models/model_info.json` | الأعمدة المطلوبة، فئات السعر وحدودها، النسخ، ونتايج الـ test لكل موديل |
| `results/advanced.csv` | كل المقاييس (CV وtest، default وtuned) مع أوقات التدريب والـ inference وحجم الموديل |
| `results/shap_importance.csv` | أهمية كل feature (متوسط SHAP المطلق) لكل موديل |
| `results/shap/*.png` | رسومات SHAP: beeswarm وbar لكل موديل، وwaterfall لمثال واحد |
| `src/serving.py` | دوال جاهزة للتطبيق: تحميل، validation، توقع |
| `src/select_best.py`, `src/make_shap.py` | سكربتات (تُشغَّل من فولدر المشروع الرئيسي) |

## 2. إزاي تحمل وتستخدم الموديل (من غير تدريب)
كل ملف `.joblib` **Pipeline كامل** (feature engineering + preprocessing + الموديل)، فبياخد الأعمدة الخام مباشرة.

```python
import sys; sys.path.append(ROOT)      # فولدر المشروع الرئيسي: لازم عشان `src` تتلاقي
from src.serving import available_models, load_model, validate_input, predict

clean, errors, warnings = validate_input(df)   # df فيه الأعمدة الخام
if errors:  ...                                 # اعرض errors للمستخدم ولا تتوقع
reg = predict('reg', clean)                    # عمود predicted_price (بيستخدم best.json)
clf = predict('clf', clean, name='rf')         # price_class + prob_low / prob_medium / prob_high
```
- `available_models('reg')` تدّيك أسماء الموديلات المحفوظة، لاختيار المستخدم من القائمة.
- من غير `sys.path` هيظهر خطأ `No module named 'src'`، لأن الموديلات المحفوظة بتشاور على كود جوه `src/`.
- الأعمدة الخام التسعة: `longitude, latitude, housing_median_age, total_rooms, total_bedrooms, population, households, median_income, ocean_proximity`.
- الفئات: 0 = low (لحد 141,600$)، 1 = medium (لحد 230,000$)، 2 = high.

## 3. الـ validation اللي في `validate_input`
- **أخطاء (تمنع التوقع):** عمود مطلوب ناقص (`latitude, longitude, median_income, households, population`)، قيمة مش رقم، قيمة سالبة (ما عدا longitude)، ملف من غير صفوف.
- **تحذيرات (يكمل التوقع):** قيم فاضية (الموديل بيملاها بالـ median)، `ocean_proximity` غير معروفة، قيم خارج المدى المعتاد، عمود اختياري ناقص.
- الأعمدة الزيادة بتتشال، وترتيب الأعمدة مش مهم.
- السبب في إن `households` و`population` مطلوبين: في اختبار الـ robustness، لو ناقصين الأخطاء بتزيد جدا.

## 4. هل `best.json` بيختار تلقائيًا؟
- `best.json` ملف جاهز بيقول أحسن موديل لكل Task. **التطبيق بيقراه بس** (`best_model_name('reg')`)، ومش بيشغّل `select_best.py` وقت التشغيل.
- `select_best.py` بيتشغل **مرة واحدة** من فولدر المشروع: `python -m src.select_best`، بعد ما كل النتايج (`results/*.csv`) تتجمع. وهو بيختار بأقل RMSE (Regression) وأعلى macro-F1 (Classification) في الـ **CV على الـ train** من التجارب E06 (tuned)، وبيستبعد أي موديل ملفه مش موجود. الـ test مش بيدخل في الاختيار.
- الحالة الحالية: Regression = XGBoost، Classification = Random Forest.
- لازم يتشغل تاني لو دخلت نتايج وموديلات الفريق التانية (Amina وAya).

## 5. البيئة
- Python 3.12 (جربنا 3.13 كمان على Colab).
- `scikit-learn==1.6.1`, `xgboost==3.4.1`, `shap==0.54.1`, `numpy==2.4.6`, `pandas==2.2.3`, `joblib==1.6.0` (الأرقام الكاملة في `requirements.txt`).
- **لازم scikit-learn تكون 1.6.1.** جربنا نحمل الموديلات على 1.7.2 فبتفشل (`AttributeError: _RemainderColsList`). اعملي virtual environment جديد: `pip install -r requirements.txt`.
- الموديلات محفوظة بـ `joblib` وبتتحمل من غير أي تدريب. اتجرب التحميل والتوقع من نسخة نضيفة (من الـ ZIP) على 1.6.1.

## 6. نتايج الـ test النهائية
| Task | Model | الأرقام |
|---|---|---|
| Regression | XGBoost | RMSE = 41,629 · MAE = 27,510 · R² = 0.867 |
| Regression | Random Forest | RMSE = 42,315 · MAE = 27,567 · R² = 0.863 |
| Classification | Random Forest | F1 (macro) = 0.842 |
| Classification | XGBoost | F1 (macro) = 0.842 |

## 7. تنبيهات للعرض
- أسعار الداتا مقصوصة عند 500,001$، فالتوقعات للبيوت الأغلى هتقل عن الحقيقي.
- احتمالات الـ Classification بتتعرض كنسب. تقدروا تعرضوا `results/shap/*.png` في صفحة "Explainability".
