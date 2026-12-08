# Annotation Guidelines

## القواعد العامة

- اللغة: إنجليزي. الـ Tagging: IOB2 (B-X / I-X / O).
- علّم كل ظهور للكيان، حتى لو اتكرر في النص.
- مفيش كيانات متداخلة: الأطول هو اللي يتعلّم (مثلًا "Dell XPS 15" كله PRODUCT، و"Dell" جواه مش ORG).
- كلمات زي "the" و"Ms." و"Dr." و"ref:" و"Invoice No." مش جزء من الكيان (O).
- الصيغة المملوكة: "Vodafone's" تتعلّم "Vodafone" بس.

## الـ 6 كيانات الأساسية (اللي بتتدرّب عليها الموديلات)

PER: اسم شخص كامل. أمثلة: Ahmed Mahmoud، Sara Ali.

- مش PER: المسمى الوظيفي (Software Engineer) واللقب (Ms.).

ORG: شركة أو مؤسسة أو جامعة. أمثلة: Vodafone، Orange Egypt، Cairo University.

- لو اسم الشركة جزء من اسم منتج ("Dell XPS 15")، فكله PRODUCT.

LOC: مدينة أو دولة أو عنوان أو مكان مسمّى. أمثلة: Cairo، Alexandria، Nile Hotel.

- بنحذف "the" من الأول.
- "Dell Technologies, Cairo Office": ORG = Dell Technologies، LOC = Cairo، وكلمة Office تفضل O.

DATE: أي تاريخ أو سنة. أمثلة: 15 March 2026، 30/04/2026، March 3rd، 2019.

- فترة زي "2019 to 2023": كل سنة DATE لوحدها، وكلمة "to" تفضل O.
- مش DATE: تواريخ نسبية (tomorrow، next week) و"Present".

PRODUCT: اسم المنتج كامل بالماركة والموديل. أمثلة: Dell XPS 15، HP ProBook 450 G9.

- مش PRODUCT: الأسماء العامة (laptops، chairs) والكميات.

REF: أي كود مرجعي. أمثلة: ORD-48291، INV-2026-0045، PO#7731.

- الكود كله بعلاماته (-، #).
- مش REF: أرقام التليفون والتواريخ والمبالغ والرمز البريدي.

## مش من الكيانات الأساسية (بتتعلّم في الكيانات الخاصة بس)

المبالغ، الكميات، الإيميلات، التليفونات، المسميات الوظيفية، المهارات، الشهادات.

## الكيانات الخاصة بنوع المستند (المسار 2)

- Invoice: DUE_DATE, QUANTITY, UNIT_PRICE, TAX, TOTAL, CURRENCY
- Purchase Order: BUYER, SUPPLIER, QUANTITY, DELIVERY_DATE, DELIVERY_ADDRESS, TOTAL
- Email / Letter: SENDER, RECIPIENT, SUBJECT, EMAIL_ADDRESS, PHONE
- CV: EMAIL_ADDRESS, PHONE, JOB_TITLE, DEGREE, UNIVERSITY, SKILL
- نفس الجزء من النص ممكن ياخد label أساسي وlabel خاص (مثلًا اسم المرسل: PER و SENDER).
