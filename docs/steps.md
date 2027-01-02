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

`Learned` biorą wagi po kolei: pierwsze bierze początek listy, a następne kolejne liczby. Gdy wag zostanie więcej,
niż biorą wszystkie `Learned`, wynikiem jest `ExtraWeights`. Inny błąd w liście to `WrongStep` z numerem działania i
opisem.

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
- **Sieć budowana funkcjami**, np. `hidden = relu(dense(x, w, b))`, tak jak w PyTorchu. Każda funkcja musiałaby
  zwracać i wynik, i zapis, jak go policzyła. Lista działań jest jedną wartością, którą widać w całości.
