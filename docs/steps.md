# Sieć jako lista działań

Sieć zapisuje się jako listę działań `Step`. `evaluate` liczy jej wynik, a `slopes` to, o ile rośnie ten wynik, gdy
rośnie każda z wag. Tak uczy się sieć: wagi zmienia się w stronę przeciwną do poprawek. Pochodnych nie trzeba
wyprowadzać ręcznie, bo każde działanie zna swoją.

## Działania

Liczby w polach to numery wcześniejszych działań z tej samej listy, od 0. Działanie może wskazać tylko wcześniejsze,
więc lista nie ma pętli. Jedno działanie może być użyte kilka razy, np. wejście w połączeniu rezydualnym.

| działanie | wynik | warunki |
| --- | --- | --- |
| `Data(table)` | `table`, np. wejścia albo oczekiwane wyniki | |
| `Learned(rows, cols)` | kolejne `rows × cols` liczb z `weights`, wiersz po wierszu | wag musi starczyć |
| `Dense(inputs, weights, bias)` | każdy wiersz `inputs` razy każdy wiersz `weights`, plus `bias`, tak jak `dense` | `inputs` i `weights` mają tyle samo kolumn, a `bias` to 1 × liczba wierszy `weights` |
| `Add(a, b)` | suma | ten sam rozmiar |
| `Relu(input)` | każda liczba, a ujemna jako 0 | |
| `Sigmoid(input)` | `sigmoid` każdej liczby | |
| `MeanSquareError(guess, target)` | 1 × 1: średni kwadrat różnicy | ten sam rozmiar |
| `CrossEntropy(scores, labels)` | 1 × 1: średni ln(1 / szansa) właściwej klasy, gdy szanse w wierszu liczy `softmax` | jedna klasa na wiersz, od 0 do liczby kolumn - 1 |
| `Embedding(table, numbers)` | wiersz `table` o każdym numerze z `numbers`, po kolei, np. opis każdego tokenu tekstu | numery od 0 do liczby wierszy `table` - 1 |
| `LayerNorm(input, scales, shifts)` | każdy wiersz przesunięty i podzielony tak, że ma średnią 0 i odchylenie 1, a potem każda kolumna razy swoją liczbę ze `scales` i plus swoją z `shifts`, tak jak `torch.nn.LayerNorm` | `scales` i `shifts` to 1 × liczba kolumn `input` |
| `Columns(input, first, count)` | `count` kolumn od kolumny `first` | `input` ma tyle kolumn |
| `AttentionShares(query, key, heads, length)` | atencja: jak bardzo każdy wiersz patrzy na każdy wiersz swojego kawałka, opis niżej | `query` i `key` mają ten sam rozmiar, a kolumny dzielą się na `heads` części |
| `AttentionMix(shares, value, heads, length)` | wiersze `value` zsumowane według udziałów z `AttentionShares`, osobno w każdej części kolumn | `value` dzieli się tak jak wyżej, a `shares` ma rozmiar wyniku `AttentionShares` |
| `Dropout(input, rate, seed)` | każda liczba zamieniona na 0 z szansą `rate`, a reszta podzielona przez 1 - `rate`, więc średnia się nie zmienia; ten sam `seed` daje te same zera | |

`Learned` biorą wagi po kolei: pierwsze bierze początek listy, a następne kolejne liczby. Gdy wag zostanie więcej,
niż biorą wszystkie `Learned`, wynikiem jest `ExtraWeights`. Inny błąd w liście to `WrongStep` z numerem działania i
opisem.

### Atencja

Wiersze `query`, `key` i `value` to tokeny kilku kawałków tekstu po `length` tokenów, jeden kawałek za drugim.
Tylko ostatni kawałek może być krótszy.
Kolumny dzielą się na `heads` równych części i każda część liczy się osobno, jak w `torch.nn.MultiheadAttention`.
W części o `c` kolumnach token bierze iloczyn swojego wiersza `query` z wierszem `key` każdego tokenu, dzieli go
przez √c i zamienia na udziały przez `softmax`. Patrzy tylko na siebie i na wcześniejsze tokeny swojego kawałka,
bo model ma zgadywać następny token, a nie go podejrzeć. Późniejsze dostają udział 0.

Wynik `AttentionShares` ma po `heads` wierszy na każdy token, jeden na każdą część, i `length` kolumn: udział
każdego tokenu kawałka. `AttentionMix` sumuje według nich wiersze `value`, więc ma rozmiar `value`.

## Przykład

Dwa wiersze wejścia, warstwa ukryta z `Relu`, do której wynik dodane jest jeszcze raz wejście, i trzy klasy na
wyjściu. Wagi to kolejno: 2 × 2 dla warstwy ukrytej, 1 × 2 jej `bias`, 3 × 2 dla wyjścia i 1 × 3 jego `bias`.

```sowa
steps = [
  Data(table: Table(rows: 2, cols: 2, values: [0, 1, 1, 1])),
  Learned(rows: 2, cols: 2),
  Learned(rows: 1, cols: 2),
  Dense(inputs: 0, weights: 1, bias: 2),
  Relu(input: 3),
  Add(a: 4, b: 0),
  Learned(rows: 3, cols: 2),
  Learned(rows: 1, cols: 3),
  Dense(inputs: 5, weights: 6, bias: 7),
  CrossEntropy(scores: 8, labels: [2, 0]),
]
weights = [1.5, -1, 1, 0.5, 0.2, -0.3, 1, 2, -1, 0, 0.5, 1, 0, 0.2, -0.2]
error = try evaluate(steps, weights)
round(at(error.values, 0), 9) == 0.872047111
found = try slopes(steps, weights)
found.map(slope => round(slope, 6)) == [-0.009809, -0.009809, -0.019136, 0.308401, -0.009809, 0.308401, -0.032122, 0.400452, 0.000409, 0.049507, 0.031713, -0.449959, 0.349456, 0.041055, -0.390511]
```

Liczby są z PyTorcha, z `torch.nn.functional.cross_entropy` na tej samej sieci. Pierwszy wiersz wejścia daje w
pierwszym neuronie ukrytym liczbę ujemną, więc `Relu` zamienia ją na 0 i ten wiersz nie zmienia pierwszych wag.

Sieć z jedną warstwą ukrytą, której uczy `train`, to:

```
Data(inputs), Learned(neurons × inputs), Learned(1 × neurons), Dense(0, 1, 2), Sigmoid(3),
Learned(outputs × neurons), Learned(1 × outputs), Dense(4, 5, 6), Data(targets), MeanSquareError(7, 8)
```

## Model języka

`train_text`, `text_error`, `next_chances` i `write_text` liczą model języka tą samą listą działań, którą daje
`text_steps`. Uczenie i pisanie tekstu idą więc przez ten sam kod: nie ma osobnej wersji modelu do nauki i do
użycia. Lista wygląda tak, a wagi biorą kolejne `Learned` w tej kolejności:

```
Learned(tokens × width), Learned(window × width)     opis każdego tokenu i każdego miejsca w kawałku tekstu
Embedding(0, tokeny), Embedding(1, miejsca), Add     wejście: opis tokenu plus opis jego miejsca
layers razy:
  LayerNorm, Dense(3 × width wyjść)                  query, key i value naraz
  Columns × 3, AttentionShares, Dropout, AttentionMix
  Dense(width wyjść), Dropout, Add(wejście warstwy)
  LayerNorm, Dense(4 × width wyjść), Relu, Dense(width wyjść), Dropout, Add
LayerNorm, Dense(tokens wyjść)                       liczba dla każdego możliwego następnego tokenu
```

`Dense` dla query, key i value nie ma własnego `bias`, więc dostaje `Data` z zerami. Przy nauce `train_text` dopisuje
na koniec `CrossEntropy` z prawdziwymi następnymi tokenami, bierze `slopes` i poprawia wagi przez `adam_update`,
a `Dropout` dostaje `rate` z planu. Przy pisaniu `rate` jest 0, a następny token losuje się z wyniku ostatniego
działania dla ostatniego tokenu.

Przy pisaniu kawałek ma zawsze `length` równe `window`, nawet gdy tekst jest krótszy. Nowy token dopisuje wtedy do
wyniku każdego działania tylko nowe wiersze, a wcześniejsze się nie zmieniają. `grown_values` bierze je więc
z poprzedniego tokenu i liczy tylko wiersze nowego, tak jak KV cache w innych bibliotekach. Wynik jest co do bitu
taki sam jak przy liczeniu od nowa. Gdy tekst wyjdzie poza okno, pierwszy token kawałka się zmienia i każdy następny
liczy się od nowa.

## Własna nauka

`train` i `train_text` to gotowe pętle nauki. Własną składa się z listy działań z błędem na końcu, `slopes`
i `adam_update`. Tak można uczyć model innym błędem albo zmieniać `rate` w trakcie nauki. Tu model języka z
`text_steps` uczy się na całym tekście naraz, a wagi od razu nadają się do pisania:

```sowa
size = TextSize(tokens: 3, window: 2, width: 4, heads: 2, layers: 1)
steps = text_steps(size, [0, 1, 2, 0, 1, 2, 0, 1], 2, 0, 0)
error = steps + [CrossEntropy(scores: len(steps) - 1, labels: [1, 2, 0, 1, 2, 0, 1, 2])]
var adam = start_adam(new_text_model(size, 1).weights)
while adam.steps < 200
  found = try slopes(error, adam.weights)
  adam = adam_update(adam, found, 0.01)
write_text(TextWeights(size: size, weights: adam.weights), [0, 1], 4, 0, 1) == [2, 0, 1, 2]
```

`adam_update` liczy tak jak `torch.optim.Adam` z domyślnymi ustawieniami: `speed` to średnia z poprzednich `slopes`,
w której każda starsza waży 0,9 razy mniej, a `spread` to taka sama średnia z kwadratów, z 0,999. Waga zmienia się
o `rate × speed / √spread`, więc na początku o ok. `rate`, niezależnie od wielkości swoich `slopes`.

## Jak liczy `slopes`

1. Liczy wynik każdego działania, od pierwszego do ostatniego, tak jak `evaluate`.
2. Poprawka ostatniego wyniku to 1. Potem idzie od końca: każde działanie bierze poprawkę swojego wyniku i liczy z
   niej poprawki działań, z których powstało. Na przykład `Add` oddaje tę samą poprawkę obu, a `Relu` oddaje 0 tam,
   gdzie wejście nie było dodatnie. Działanie użyte kilka razy dostaje sumę poprawek.
3. Poprawki liczy tylko dla działań, które zależą od jakiegoś `Learned`. `Data` nie dostaje żadnych, bo wejść się nie
   uczy.
4. Wynikiem są poprawki wszystkich `Learned`, w kolejności wag. `Learned`, od którego wynik nie zależy, ma same zera.

Przejście od końca kosztuje mniej więcej tyle, co dwa przejścia w przód, niezależnie od liczby wag. Dlatego
`slopes` jest szybsze niż zmiana każdej wagi po kolei i patrzenie, o ile zmienia się wynik.

`slopes` wymaga, żeby ostatnie działanie dawało jedną liczbę, np. `MeanSquareError` albo `CrossEntropy`. Poprawki
dla większej tablicy to już cała tablica poprawek na każdą wagę, a do nauki wystarczy jedna liczba błędu.

## Czego nie wybraliśmy

- **Drzewo zamiast numerów**, np. `Relu(input: Dense(inputs: …))`. Czyta się jak wzór, ale jedno działanie użyte
  dwa razy, np. wejście w połączeniu rezydualnym, trzeba by w drzewie powtórzyć. Każda warstwa z takim połączeniem
  podwaja wtedy drzewo, a `slopes` nie wiedziałoby, że to ta sama wartość, i liczyłoby ją od nowa.
- **Nazwy zamiast numerów**, np. `Dense(inputs: "hidden", …)`. Pomyłka w nazwie wyszłaby tak samo dopiero przy
  sprawdzeniu listy, a nazwy trzeba by jeszcze nadawać. Numer wystarczy sprawdzić: musi być mniejszy od własnego.
- **Poprawki zapisane w tablicach**, jak `.grad` w PyTorchu. Sowa nie ma wartości, które zmieniają się w miejscu,
  więc `slopes` zwraca zwykłą listę, tak jak każda inna funkcja.
- **Adam, który sam zmienia wagi**, jak `optimizer.step()` w PyTorchu. Z tego samego powodu `adam_update` zwraca
  nowe wagi razem z `speed` i `spread`, a następna poprawka dostaje je z powrotem.
- **`TextProgress` z polem `Adam`** zamiast osobnych `speed` i `spread`. Czytałoby się krócej, ale zepsułoby programy,
  które czytają `training.speed`, np. naukę na karcie graficznej w soai-examples.
- **Sieć budowana funkcjami**, np. `hidden = relu(dense(x, w, b))`, tak jak w PyTorchu. Każda funkcja musiałaby
  zwracać i wynik, i zapis, jak go policzyła. Lista działań jest jedną wartością, którą widać w całości.
