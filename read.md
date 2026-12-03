ID almashishi tuzatildi. Demo videoda 7 ta odam bor va endi har biri bitta ID oladi. Oldin 10 ta ID chiqardi. Har bir ID'ning yuzini rasmda ko'rib tekshirdim: 7 xil odam, har biri o'z ID'si bilan. Bir vaqtda kadrda bo'lgan odamlar ham aralashib ketmagan. Yiqilish videosida ham bitta odam bitta ID olgan. 23 ta test o'tadi.

**Sabab:** yuz bir lahzaga yo'qolsa yoki tez siljisa, IoU bo'yicha bog'lanmay qolardi. Shunda ReID uni faqat 3 sekunddan ortiq yo'qolgan track'lar bilan solishtirardi. Hali faol turgan track bilan solishtirilmagani uchun o'sha odamga yangi ID berilardi. Masalan, bitta odam o'zining eski track'iga **0.85** o'xshash bo'lsa ham yangi ID olgan.

**Nima o'zgardi** ([tracker.py](src/tracking/tracker.py)):
- IoU bo'yicha bog'lanmagan yuz endi faol track'lar bilan ham embedding orqali solishtiriladi.
- Yaqin joyda turgan faol track uchun o'xshashlik chegarasi pastroq: 0.55 o'rniga 0.45. Bu kichik va xira yuzlarda yordam beradi.
- Track uchun eng sifatli yuzning embedding'i saqlanadi. Oldin oxirgi kadrdagi, ehtimol xira yuzniki saqlanardi.
- ReID bo'yicha bog'lash ham global greedy usulida ishlaydi: avval eng o'xshash juftliklar bog'lanadi. Shuning uchun ikki odam joy almashsa ham ID'lari almashib ketmaydi.

Yangi chegaralar [config.py](src/config.py) da: `REID_NEAR_THRESHOLD` va `REID_NEAR_DISTANCE`.

**Bilishingiz kerak bo'lgan cheklov:** bu faqat bitta demo videoda tekshirildi. Chegara pasaytirilgani uchun bir-biriga juda o'xshash ikki odam yonma-yon yursa, ular bitta ID'ga birlashib qolishi mumkin. Agar shunday holat chiqsa, `REID_NEAR_THRESHOLD` ni 0.5 ga ko'tarish kifoya.