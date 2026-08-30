# Predviđanje cene automobila pomoću neuronske mreže

Ovaj projekat pokušava da odgovori na jedno vrlo praktično pitanje: **koliko vredi ovaj automobil?**
Na osnovu podataka o vozilu — marke, modela, starosti, kilometraže, snage motora, stanja i još desetak
detalja — model procenjuje njegovu cenu u dolarima.

---

## 1. Opis problema

Kada čovek prodaje ili kupuje polovan automobil, prvo pitanje je uvek isto: koja je prava cena?
Odgovor na to pitanje danas se najčešće daje „iz iskustva”. Prodavac pogleda nekoliko sličnih oglasa,
proceni odokativno i postavi cenu. Kupac uradi isto i pokuša da pogodi da li je oglašena cena
realna ili preterana. Obe strane u suštini nagađaju.

Ovakav sistem bio bi koristan većem broju ljudi:

- **Ljudima koji prodaju svoj automobil** — da znaju koliko realno mogu da traže, pa ne postave cenu
  previsoko (auto stoji mesecima) ili prenisko (prodaju ga ispod vrednosti).
- **Kupcima** — da odmah vide da li je neki oglas dobra ponuda ili je cena naduvana.
- **Dilerima i otkupnim kućama** — da dobiju brzu i, što je važnije, **konzistentnu** procenu.
  Model daje isti odgovor za isti automobil, bez obzira na to koji procenitelj je tog dana na smeni
  i kakvo mu je raspoloženje.
- **Sajtovima za oglase** — da prodavcu predlože cenu u trenutku kada postavlja oglas, ili da automatski
  označe oglase koji su neobično daleko od procenjene vrednosti (možda odlična ponuda, možda greška u
  unosu, možda nešto sumnjivo).

### Zašto je ovo teško rešiti „ručno” ili preko prostih pravila

Na prvi pogled izgleda kao da bi se sve moglo svesti na nekoliko pravila: skini toliko i toliko po
godini starosti, još toliko po svakih sto hiljada kilometara, dodaj nešto za jači motor. Problem je
što ta pravila **nisu ista za svaki automobil**.

Sto hiljada kilometara ne znači isto na desetogodišnjem gradskom automobilu i na trogodišnjem
luksuznom terencu. Jači motor kod jedne marke znatno diže cenu, kod druge skoro ništa ne menja.
Isti nivo opreme vredi različito u zavisnosti od modela. Ukratko, ovi faktori se **međusobno prepliću**,
a svaka kombinacija se ponaša malo drugačije. Pravila koja bi to pokrila morala bi da imaju stotine
izuzetaka — i neko bi sve te izuzetke morao ručno da napiše i da ih stalno ažurira kako se tržište menja.

Dodatna komplikacija je što u podacima postoji **25 različitih marki i 105 različitih modela**.
Za računar je „Honda Civic” u startu samo tekst — on ne zna da je Civic sličniji Toyoti Corolli nego
Porscheu. Ako bismo mu svaki model prosto dodelili kao broj (Civic = 12, Corolla = 13), izmislili
bismo poredak koji ne postoji, pa bi model pomislio da je Civic „manji od” Corolle na nekoj skali.

### Zašto neuronska mreža

Neuronska mreža ne traži od nas da pravila napišemo unapred — ona ih **sama pronalazi** gledajući
veliki broj primera. Kroz stotine hiljada automobila kojima je cena poznata, mreža postepeno uočava
kako se faktori kombinuju: kako kilometraža utiče na cenu *kod te konkretne marke*, koliko vredi
oprema *na tom tipu karoserije*, i tako dalje.

Još važnije za ovaj konkretan zadatak: mreža može **sama da nauči „profil” svake marke i svakog
modela**. Umesto da joj mi kažemo koji su modeli slični, ona to zaključuje iz cena — modeli koji se
na tržištu ponašaju slično vremenom dobijaju slične profile. Tako marka i model prestaju da budu
puki naziv i postaju informacija koju model zaista koristi.

---

## 2. Podaci

Dataset korišćen u ovom projektu preuzet je sa platforme Kaggle (dataset preuzet sa: https://www.kaggle.com/datasets/metawave/vehicle-price-prediction?resource=download).
Podaci se nalaze u tabeli sa **milion automobila**. Za potrebe ovog projekta korišćeno je
**200.000 automobila** iz te tabele — dovoljno da model ima šta da uči, a da trening ne traje
nerazumno dugo.


O svakom automobilu poznato je oko **dvadeset informacija**, koje se grubo dele na četiri grupe:

**Šta je to za automobil**
- marka (25 različitih, od Honde i Toyote do Porschea i Tesle)
- model (105 različitih)

**Tehničke karakteristike**
- snaga motora
- vrsta menjača (ručni ili automatik — u podacima ih ima podjednako)
- vrsta pogonskog goriva (benzin, dizel ili električni)
- pogon (na prednje, zadnje ili sve četiri točka)
- tip karoserije (terenac, limuzina, pickup, kupe, kombi, hečbek, monovolumen — najviše je terenaca i limuzina)

**Stanje i istorija vozila**
- godina proizvodnje i starost automobila u godinama
- kilometraža
- broj prethodnih vlasnika (od jednog do pet)
- da li je automobil imao udes i koliko težak (manji ili veći)
- opšta ocena stanja (zadovoljavajuće, dobro ili odlično)
- da li vozilo prodaje diler ili privatno lice

**Izgled i oprema**
- boja karoserije (šest boja, podjednako zastupljene)
- boja unutrašnjosti (četiri boje)
- nivo opreme (šest nivoa, od osnovnog do najbogatijeg)

**I na kraju, ono što model treba da pogodi** — prodajna cena automobila u dolarima.
Raspon cena automobila u datasetu kreće se od minimalnih $1,500 do maksimalnih $89,961.19, 
dok prosečna cena svih vozila iznosi $20,334.51.

### Šta je moralo da se očisti pre učenja

Podaci nikada nisu spremni za upotrebu takvi kakvi dođu, pa je pre treninga urađeno nekoliko stvari:

**Izbačene su informacije koje se ponavljaju.** U tabeli su, na primer, postojale i godina
proizvodnje i starost automobila — a to je u suštini isti podatak rečen na dva načina. Slično,
postojala je i kolona „prosečna kilometraža po godini”, koja se dobija prostim deljenjem kilometraže
brojem godina, pa ne nosi nikakvu novu informaciju. Bila je tu i jedna kolona o „popularnosti marke”,
ali se pokazalo da ona ima praktično istu vrednost za svaki automobil, pa je bila beskorisna.
Sve takve kolone su uklonjene — model koji dobija istu informaciju dva puta uči teže, ne lakše.

**Rešeno je pitanje nedostajućih podataka o udesima.** Za **75% automobila** podatak o udesu je bio
prazan. Po uobičajenom pravilu, kolona kojoj toliko podataka fali izbacuje se iz razmatranja.
Ovde je, međutim, zaključeno nešto drugo: kada u istoriji udesa nema zapisa, to najverovatnije ne
znači „ne znamo”, nego **„nije bilo udesa”**. Zato je kolona sačuvana, a prazne vrednosti su
protumačene kao „bez udesa”. Time je sačuvan podatak koji zdravorazumski utiče na cenu.

**Opisne vrednosti pretvorene su u brojeve.** Računar ne ume da računa sa rečima, pa je sve moralo da
se prevede u brojeve — ali pažljivo. Tamo gde postoji prirodan poredak, poredak je i sačuvan:
stanje „zadovoljavajuće → dobro → odlično” postalo je 0 → 1 → 2, jer je tu veći broj zaista i bolje
stanje. Tamo gde poretka nema — kod boje, goriva ili tipa karoserije — svaka vrednost je dobila
svoju zasebnu oznaku „da/ne”, da model ne bi slučajno pomislio da je, recimo, crvena boja „veća od”
plave.

**Brojevi su dovedeni na uporedivu veličinu.** Kilometraža se meri u stotinama hiljada, a snaga motora
u stotinama. Da mreži kilometraža ne bi izgledala važnija samo zato što su joj brojevi veći, sve
vrednosti su preračunate na sličan opseg. Za to je korišćen postupak koji se ne da pomeriti
pojedinačnim ekstremnim slučajevima — dakle jedan automobil sa neverovatno visokom kilometražom
ne kvari sliku za sve ostale.

**Podaci su podeljeni na tri dela.** Ovo je verovatno najvažniji korak i vredi ga objasniti:

| Deo | Broj automobila | Čemu služi |
|---|---|---|
| Za učenje | 140.080 | na ovim primerima model uči |
| Za proveru tokom učenja | 29.920 | prati se da li model napreduje ili počinje da pamti napamet |
| Za konačni test | 30.000 | ove automobile model **nikada nije video** dok je učio |

Poenta je jednostavna: ako bismo model ocenili na istim automobilima na kojima je učio, to bi bilo
kao da učeniku damo test sa pitanjima koja je unapred dobio sa odgovorima. Dobio bi peticu, ali ne
bismo znali ništa o tome da li je zaista razumeo materiju. Zato je trećina podataka ostavljena
zaključana do samog kraja.

Pri tome se pazilo i na to da u svakom od tri dela bude **ista mešavina jeftinih, srednjih i
skupih automobila**. Bez toga bi se moglo slučajno dogoditi da u testu završi neobično malo skupih
vozila, pa bi ocena modela izgledala bolje nego što zaista jeste.

---

## 3. Arhitektura modela

Neuronsku mrežu je najlakše zamisliti kao niz slojeva kroz koje informacija o automobilu propada,
i pri svakom prolasku postaje sažetija i bliža konačnom odgovoru — ceni.

Ovaj model radi u tri koraka.

**Prvi korak: marka i model dobijaju svoj „profil”.**
Ovo je najzanimljiviji deo. Mreža za svaku od 25 marki i za svaki od 105 modela drži mali skup
brojeva — nešto kao kratak opis, „profil” tog vozila. Ti profili **nisu unapred zadati**; mreža ih
sama popunjava dok uči, isključivo na osnovu toga kakve cene ti automobili postižu. Nakon učenja,
modeli koji se na tržištu ponašaju slično imaju i slične profile — mreža je, u suštini, sama otkrila
koji su automobili „iz istog društva”. To je nešto što se prostim prevođenjem naziva u brojeve nikada
ne bi dobilo.

**Drugi korak: sve se spaja u jedan opis automobila.**
Profil marke i profil modela spajaju se sa svim ostalim podacima — starošću, kilometražom, snagom,
stanjem, opremom, bojom i ostalim. Rezultat je jedan jedinstven opis konkretnog automobila,
izražen kroz šezdesetak brojeva.

**Treći korak: dva prolaza kroz sloj i konačna cena.**
Taj opis prolazi kroz dva unutrašnja nivoa mreže. Prvi nivo traži osnovne zavisnosti (kako starost
i kilometraža zajedno utiču na vrednost), drugi ih kombinuje u složenije („skup terenac sa velikom
kilometražom i lošijim stanjem”). Na samom kraju sve se sliva u **jedan jedini broj — predviđenu cenu
u dolarima**.

Ta cena nije ničim ograničena odozgo ni odozdo, što je za ovaj zadatak upravo ono što nam treba —
model sme da predvidi i 8.000 i 60.000 dolara, u zavisnosti od automobila.

Cela mreža je iznenađujuće mala: ima oko **osam hiljada unutrašnjih podešavanja** koje uči. To je
skromno po današnjim merilima, ali se pokazalo da je za ovaj zadatak dovoljno.

---

## 4. Trening

Učenje modela izgleda ovako. Mreža dobije podatke o grupi automobila, za svaki od njih ponudi svoju
procenu cene, a zatim uporedi te procene sa stvarnim cenama. Kad vidi koliko je promašila, malo
podesi svoja unutrašnja podešavanja da bi sledeći put promašila manje. Pa onda opet, sa sledećom
grupom automobila. I tako iznova.

Na početku model ne zna ništa i promašuje ogromno — njegove prve procene nemaju veze sa realnošću.
Kroz ponavljanja greška postepeno pada. Kompletan trening prošao je kroz **svih 140.080 automobila
pedeset puta**; automobili su prolazili u grupama po hiljadu, i pre svakog novog prolaska su se
promešali, da model ne bi zavisio od redosleda kojim ih vidi.

### Kako se pazilo da model ne uči napamet

Ovo je zamka koja se lako previdi. Model koji dovoljno dugo uči može prestati da traži opšte obrasce
i početi da **pamti pojedinačne primere** — postaje kao učenik koji je naučio odgovore na pitanja iz
prošlogodišnjeg testa, a novo pitanje ga potpuno zbuni. Na papiru izgleda savršeno, u praksi je
bezvredan.

Zaštita je u onih 29.920 automobila odvojenih „za proveru”. Na njima model **ne uči** — oni služe
samo kao provera. Posle svakog prolaska kroz podatke meri se koliko model greši na toj grupi:

- **Ako greška na proverom skupu i dalje pada** — model još uvek uči prave obrasce, treba nastaviti.
- **Ako greška prestane da pada, ili počne da raste** — to je znak da je model počeo da pamti napamet
  i trening bi trebalo prekinuti.

U kodu postoji mehanizam koji to prati automatski: čeka desetak prolaza, i ako se u tom periodu ništa
nije popravilo, sam zaustavlja trening. Uz to, **svaki put kada model postigne svoj najbolji rezultat
do tada, njegovo stanje se snima na disk**. Tako na kraju ostaje sačuvana najbolja verzija modela,
a ne slučajno ona poslednja.

**Šta se u ovom slučaju dogodilo:** taj mehanizam se nikada nije aktivirao. Greška na proverom skupu
padala je **kroz svih pedeset prolazaka, uključujući i poslednji**. Najbolja verzija modela je,
dakle, upravo ona iz zadnjeg prolaska. To je za slučaj kada je broj iteracija bio pedeset, ali kada je 
broj iteracija postavljen na sto, onda se vidi mehanizam aktivacije klase koja prati greške
(EarlyStopping klasa).

To je dobra vest u jednom smislu — nema nikakvog znaka da je model počeo da uči napamet. Ali je i
jasan pokazatelj da je **trening prekinut prerano, a ne prepozno**: model je u trenutku prekida
još uvek napredovao. Da je trening trajao duže, rezultati bi gotovo sigurno bili bolji.
Postupak učenja je zabeležen i nacrtan kao grafik u notebook-u, na kome se lepo vidi to postepeno
opadanje greške. Što različito važi kada se broj iteracija podigne na 100 jer je model sačuvan u 79.
iteraciji i vidi se rad klase za rano zaustavljanje greške.

---

## 5. Rezultati evaluacije

Konačna ocena napravljena je na **30.000 automobila koje model nikada nije video** — ni tokom učenja,
ni tokom provera. To je najpoštenija provera koju možemo da uradimo.

Tri broja opisuju rezultat:

### Model u proseku promaši cenu za oko 1.130 dolara odnosno 1001 dolar

Ako modelu date proizvoljan automobil iz tog skupa, njegova procena će u proseku biti oko
**1.130 dolara (ili 1001 dolar)** dalja od stvarne cene. Za automobil koji vredi 20.000 dolara to je promašaj od
nekih 5–6% — dovoljno precizno da procena bude praktično upotrebljiva kao orijentacija, i sasvim
uporedivo sa onim što bi rekao iskusan procenitelj.

### Model objašnjava oko 98,5% razlika u cenama

Ovo je odgovor na pitanje: koliko toga u ceni model uopšte razume? Zamislite najprostiji mogući model,
onaj koji za svaki automobil kaže istu, prosečnu cenu. Takav model ne razume ništa. Naš model je od
njega bolji toliko da pokriva **oko 98,5% svih razlika u cenama** između automobila. Ostaje nekih
1,5% koje ne ume da objasni — to su faktori koji u podacima ne postoje ili pojedinačni neobični slučajevi.

### Povremeno se javi znatno veći promašaj

Postoji i treća mera, koja ekstremne promašaje računa strože od uobičajenih. Ona ispada
**oko 46% veća** od prosečnog promašaja, i to nam govori nešto korisno: model **za veliku većinu
automobila pogađa dobro, ali se povremeno javi izražen promašaj**. Da model greši ravnomerno,
ove dve mere bile bi skoro iste. Ovako znamo da postoji manja grupa vozila na kojima se model
ozbiljnije lomi — najverovatnije retke ili neobične kombinacije.

### Kako to izgleda na konkretnim primerima

U notebook-u je prikazano prvih deset automobila iz test skupa, jedan pored drugog — stvarna cena i
ono što je model predvideo:

| Stvarna cena | Procena modela | Promašaj |
|---|---|---|
| 22.050 $ | 23.177 $ | 1.127 $ previše |
| 20.591 $ | 23.069 $ | 2.479 $ previše |
| 20.750 $ | 19.422 $ | 1.327 $ premalo |
| 18.026 $ | 18.439 $ | 413 $ previše |
| 13.914 $ | 12.797 $ | 1.117 $ premalo |
| 25.278 $ | 24.077 $ | 1.200 $ premalo |
| 24.061 $ | 21.586 $ | 2.475 $ premalo |
| 20.700 $ | 18.379 $ | 2.321 $ premalo |
| 39.970 $ | 42.614 $ | 2.645 $ previše |
| 18.705 $ | 18.454 $ | 250 $ premalo |

Vidi se da model greši u oba smera — nekad malo naviše, nekad malo naniže. To je dobar znak: ne
postoji sistematska pristrasnost, model ne precenjuje niti potcenjuje sve automobile.

### Provera na jednom izmišljenom automobilu

Na kraju je napravljen jedan test iz radoznalosti. Modelu je opisan automobil kakav ne postoji u
podacima: **Honda Civic, star šest godina, sa 90.000 kilometara, automatik, na benzin, jedan vlasnik,
bez udesa, u odličnom stanju, bogatija oprema, prodaje ga diler.**

Model je rekao: **15.938 dolara.**

Realna tržišna cena takvog automobila bila bi negde između 14.000 i 18.000 dolara, u zavisnosti od
stanja i regiona. Procena je, dakle, pala tačno u sredinu očekivanog opsega. Jedan primer ne dokazuje
ništa sam po sebi, ali je prijatna potvrda da model daje razumne odgovore i na potpuno nove upite.

---

## 6. Diskusija

### Šta je model dobro naučio

**Naučio je da razlikuje automobile po marki i modelu na smislen način.** Ovo je najveći uspeh
projekta. Umesto da mu mi objašnjavamo koji su modeli slični, model je to sam zaključio iz cena.
Da smo marke i modele naprosto pretvorili u brojeve, mreža bi imala mnogo teži posao.

**Naučio je i one zavisnosti koje se ne mogu opisati jednostavnim pravilima** — kako starost,
kilometraža, snaga i stanje **zajedno** određuju cenu, a ne svaki pojedinačno. Rezultat od 98,5%
objašnjenih razlika u cenama pokazuje da tu ima pravog razumevanja, ne pukog pogađanja.

**Odluka o podacima o udesima se isplatila.** Kolona kojoj je 75% vrednosti bilo prazno umalo je
izbačena po automatskom pravilu, a čuvanje te informacije — uz tumačenje da prazno znači „bez udesa” —
bilo je zdravorazumski ispravan potez.

### Gde model ima ograničenja

**Trening je prekinut prerano.** Ovo je najjasnije ograničenje: model je u trenutku prekida još uvek
napredovao. Pedeset prolazaka kroz podatke prosto nije bilo dovoljno da dođe do svog najboljeg.

**Ne znamo gde model najgore greši.** Znamo *da* postoje veći promašaji, ali nije analizirano *na
kojim automobilima* — da li na najskupljim, na retkim modelima, na vozilima sa ekstremnom
kilometražom. Bez toga se ne zna koliko se procenama sme verovati u kojim situacijama.

**Nemamo sa čim da uporedimo rezultat.** Sve to zvuči dobro, ali nedostaje jedna važna provera: kako
bi se na istim podacima ponašao neki znatno prostiji metod? Moguće je da su ovi podaci dovoljno
pravilni da i mnogo jednostavniji pristup stigne blizu, uz kraće učenje. Bez tog poređenja ne znamo
koliko je 98,5% zaista dobro *za ove podatke*.

**Korišćen je samo deo dostupnih podataka**, i to ne slučajno izabran. Uzeto je prvih 200.000
automobila iz tabele, a ne 200.000 slučajno odabranih. Ako je tabela poređana po nečemu — po marki,
godini ili ceni — taj deo je mogao ispasti sistematski pristrasan, a to se ne bi ni primetilo.

**Model još nije spreman za pravu upotrebu.** Sačuvane su njegove naučene vrednosti, ali ne i sva
pomoćna podešavanja iz pripreme podataka. Bez njih model na novom automobilu ne bi znao da protumači
ulazne podatke onako kako ih je tumačio dok je učio. Osim toga, ako bi se pojavila marka ili model
koji nikada nije video, program bi se prekinuo greškom umesto da to elegantno reši.

**Podaci su veštački generisani.** Nekoliko znakova upućuje na to: boje su raspoređene
gotovo idealno ravnomerno, marke imaju skoro identičan broj automobila, a jedna kolona je bila
matematički izvedena iz druge. Kod pravih tržišnih podataka takva pravilnost se ne javlja. To je važno
zato što na urednim, veštačkim podacima svaki model radi bolje nego što bi radio u stvarnosti —
pa rezultat od 98,5% treba čitati kao dobru vest o metodi, a ne kao obećanje kako će se model
ponašati na stvarnim oglasima.

### Šta bi moglo da se poboljša

Poređano po tome koliko donosi u odnosu na trud:

1. **Pustiti trening da traje duže.** Najlakše i najisplativije poboljšanje — model je zaustavljen
   pre nego što je završio, a mehanizam za automatsko zaustavljanje već postoji i sam će prekinuti
   kad bude vreme.
2. **Uporediti model sa nekoliko prostijih metoda**, da bismo znali koliko je ovaj rezultat zaista dobar.
3. **Pogledati gde model greši najviše** — na kojim automobilima nastaju veliki promašaji.
4. **Uzeti slučajan uzorak podataka** umesto prvih 200.000 redova, a još bolje — iskoristiti sav
   dostupan milion automobila.
5. **Isprobati nekoliko različitih veličina mreže** i podešavanja učenja. Trenutna mreža je vrlo mala
   i sasvim je moguće da je nešto veća znatno bolja; u kodu je isprobana samo jedna varijanta.
6. **Sačuvati sva pomoćna podešavanja iz pripreme podataka zajedno sa modelom** i rešiti slučaj
   nepoznate marke ili modela — to su koraci potrebni da bi model mogao da se koristi izvan notebook-a.

---

## 7. Zaključak

Projekat pokazuje da se procena cene polovnog automobila — posao koji se danas najčešće radi
odokativno i „iz iskustva” — može automatizovati, i to sa pristojnom preciznošću. Na 30.000
automobila koje nikada nije video, model u proseku promašuje oko **1.130 dolara** i objašnjava
**oko 98,5%** razlika u cenama između vozila.

Ključni deo rešenja nije bila sama mreža, nego odluka da marka i model **ne budu samo naziv**.
Model za svaku marku i svaki model uči kratak „profil” — sažet opis koji sam popunjava na osnovu
toga kakve cene ta vozila postižu. Time dobija ono što se prostim prevođenjem naziva u brojeve nikad
ne bi dobilo: pojam o tome koji su automobili slični.

Ono što je dobijeno je dobra **osnova**, a ne gotov proizvod. Trening je prekinut pre nego što je
model završio učenje, rezultat nije upoređen sa prostijim metodama, a podaci su veštački 
generisani — pa treba računati da bi na stvarnim oglasima procene bile nešto slabije.
Uz to, model još nije upakovan tako da može da se koristi izvan notebook-a.

Uz produžen trening, poređenje sa prostijim pristupima i proveru na stvarnim tržišnim podacima,
ovakav model mogao bi da posluži kao alat za orijentacionu procenu cene — dilerima, oglasnim
sajtovima i, najviše od svega, ljudima koji prvi put prodaju ili kupuju automobil i nemaju odakle
da znaju koliko on zaista vredi.

---

