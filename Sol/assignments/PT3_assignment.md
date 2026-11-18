# PT3 — مدل گاوسی، برآورد MLE و تصمیم بیزی

## هدف
فرض کنید ویژگی‌های هر فعالیت از یک توزیع گاوسی چندمتغیره تولید شده‌اند. پارامترها را با Maximum Likelihood برآورد کنید، طبقه‌بند بیزی بسازید و بررسی کنید این فرض کجا می‌شکند.

## فرمول‌ها
چگالی گاوسی و قاعده تصمیم:
$$p(\mathbf{x}\mid c)=\mathcal{N}(\mathbf{x};\boldsymbol{\mu}_c,\boldsymbol{\Sigma}_c), \qquad
\hat c=\arg\max_c \left[\log \pi_c-\tfrac{1}{2}\log|\boldsymbol{\Sigma}_c|-\tfrac{1}{2}(\mathbf{x}-\boldsymbol{\mu}_c)^\top\boldsymbol{\Sigma}_c^{-1}(\mathbf{x}-\boldsymbol{\mu}_c)\right]$$
برآوردگرها: $\hat{\boldsymbol{\mu}}_c=\frac1{n_c}\sum_i \mathbf{x}_i$ و $\hat{\boldsymbol{\Sigma}}_c=\frac1{n_c}\sum_i(\mathbf{x}_i-\hat{\boldsymbol{\mu}}_c)(\mathbf{x}_i-\hat{\boldsymbol{\mu}}_c)^\top$. فاصله ماهالانوبیس: $d_M(\mathbf{x},\boldsymbol{\mu})=\sqrt{(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})}$.

## گام‌ها
1. میانگین و کوواریانس هر فعالیت را با MLE برآورد کنید (تقسیم بر $n$، نه $n-1$).
2. چگالی را با تجزیه Cholesky محاسبه کنید؛ از `log|Σ|` و `cho_solve` استفاده کنید، نه `inv`.
3. دو ساختار کوواریانس را مقایسه کنید: **کامل** (QDA) و **قطری** (Gaussian Naive Bayes). برای هر ساختار سه مقدار shrinkage را بسنجید: ۰، ۰٫۰۱ و ۰٫۰۵. انتخاب را روی validation انجام دهید.
4. پیاده‌سازی قطری خود را با `sklearn.naive_bayes.GaussianNB` مقایسه کنید (باید تقریباً یکسان باشند) و مدل انتخاب‌شده را روی train+validation بازبرازش و یک بار روی test گزارش کنید.
5. سه جفت فعالیت با کمترین فاصله ماهالانوبیس بین مراکز را گزارش کنید.

## پرسش‌های تحلیلی
1. چرا Naive Bayes با ۳۳ ویژگی هم‌بسته، واریانس‌ها را دست‌کم می‌گیرد و اثر آن بر posterior چیست؟
2. چرا بدون shrinkage، کوواریانس کامل Sitting ناپایدار می‌شود؟ به عدد وضعیت و اثر آن بر `log|Σ|` اشاره کنید.
3. سه جفت نزدیک گام ۵ با خطاهای تکلیف ۱ هم‌خوان است؟ یک جمله توضیح دهید که این هم‌خوانی چه چیزی را نشان می‌دهد.

## تحویل
نوت‌بوک + جدول ۲×۳ ساختار کوواریانس × shrinkage + جدول سه جفت نزدیک + مقایسه با `GaussianNB` + پاسخ پرسش‌ها.

## ملاک ارزیابی
درستی برآورد و پیاده‌سازی چولسکی (۴۰٪)، جدول انتخاب روی validation (۳۰٪)، تفسیر و پاسخ پرسش‌ها (۳۰٪).
