# soai

Biblioteka do AI w języku [Sowa](https://github.com/sowalang/sowa), w całości w Sowie, bez kodu w Ruście i bez Pythona.

**Wersje 0.x są próbne.** Funkcje i typy mogą się zmienić w każdej wersji.

```sh
sowa add https://github.com/sowalang/soai
```

```
a = soai.Table(rows: 2, cols: 2, values: [1, 1, 1, -1])
soai.solve(a, [10, 4])           // [7, 3]
soai.add(a, a).values            // [2, 2, 2, -2]
soai.pad_edges(a, 1).rows        // 4
```

Las losowy uczy się na czterech przykładach i odpowiada na dwa nowe:

```
points = soai.Table(rows: 4, cols: 1, values: [1, 2, 8, 9])
plan = soai.ForestPlan(trees: 9, depth: 2, min_rows: 1, seed: 1)
forest = soai.grow_forest(points, [5, 5, 7, 7], plan)
soai.vote(forest, soai.Table(rows: 2, cols: 1, values: [0, 10]))   // [5, 7]
```

Mały model języka, zbudowany jak GPT, uczy się, co stoi po czym. Tu tekst to w kółko 0, 1, 2, więc po 0 i 1 pisze 2:

```
size = soai.TextSize(tokens: 3, window: 2, width: 4, heads: 2, layers: 1)
plan = soai.TextPlan(steps: 300, batch: 4, rate: 0.01, dropout: 0, seed: 1)
start = soai.start_training(soai.new_text_model(size, 1))
trained = soai.train_text(start, [0, 1, 2, 0, 1, 2, 0, 1, 2], plan)
soai.write_text(trained.model, [0, 1], 4, 0, 1)   // [2, 0, 1, 2]
```

Gradient bez wyprowadzania pochodnych: sieć to lista działań, a `slopes` mówi, o ile rośnie błąd, gdy rośnie każda waga. Tu jedna warstwa `Dense` i średni kwadrat błędu. Liczby w polach to numery wcześniejszych działań:

```
inputs = soai.Data(table: soai.Table(rows: 1, cols: 2, values: [3, 4]))
target = soai.Data(table: soai.Table(rows: 1, cols: 1, values: [30]))
steps = [inputs, soai.Learned(rows: 1, cols: 2), soai.Learned(rows: 1, cols: 1), soai.Dense(inputs: 0, weights: 1, bias: 2), target, soai.MeanSquareError(guess: 3, target: 4)]
soai.slopes(steps, [10, 1, 0.5])   // [27, 36, 9]
```

Sieć wytrenowana w PyTorchu działa bez Pythona. Wagi czyta `read_pth`, a każda warstwa to jedna funkcja. Tak wygląda początek małej sieci splotowej, gdzie `file` to zawartość pliku `.pth`, a `images` to szare obrazy:

```
weights = try soai.read_pth(file, "0.weight")
bias = try soai.read_pth(file, "0.bias")
kernels = soai.Pictures(channels: 1, height: 3, width: 3, pixels: weights)
maps = soai.convolve(images, kernels, bias.values)
smaller = soai.max_pool(maps with pixels: soai.relu(maps.pixels), 2)
```

## Co umie

| Do czego | Funkcje |
|---|---|
| Uczenie sieci | `new_network`, `train`, `predict`, `prune` |
| Gradient sieci z listy działań | `Step`, `evaluate`, `slopes` |
| Własna nauka metodą Adam | `start_adam`, `adam_update` |
| Model języka, budowa jak w GPT | `new_text_model`, `start_training`, `train_text`, `text_error`, `next_chances`, `write_text`, `text_steps` |
| Gotowa sieć z PyTorcha, warstwa po warstwie | `read_pth`, `convolve`, `max_pool`, `relu`, `dense` |
| Klasy i prawdopodobieństwa | `softmax`, `largest_columns`, `one_hot` |
| Liczby losowe, za każdym razem te same | `random_numbers` |
| Las losowy | `grow_forest`, `vote` |
| Podobne wiersze | `nearest_rows` |
| Ocena odpowiedzi | `accuracy`, `balanced_accuracy`, `mean_square_error` |
| Pliki z Pythona | `read_npy`, `read_npz`, `write_npy` |
| Filtry obrazu | `pad_edges`, `correlate`, `window_products` |
| Tablice i liczby | `row`, `add`, `solve`, `exp`, `sigmoid` |

Dokładne opisy i przykłady stoją w [src/soai.sowa](src/soai.sowa). To jedyny plik, z którego korzysta program. Środek biblioteki jest w katalogach, a na górze każdego pliku stoi, co w nim jest:

| Katalog w `src/` | Co jest w środku |
|---|---|
| [formats/](src/formats/) | pliki NumPy i PyTorcha, archiwum ZIP i liczby zapisane bajtami |
| [tables/](src/tables/) | okna w tablicy i układy równań |
| [classic/](src/classic/) | las losowy i podobne wiersze |
| [networks/](src/networks/) | sieć z jedną warstwą ukrytą i warstwy sieci splotowej |
| [language/](src/language/) | model języka: budowa, nauka i pisanie |

Wprost w `src/` są jeszcze [steps.sowa](src/steps.sowa), czyli liczenie i gradient listy działań `Step`, z którego korzystają sieci i model języka, oraz [numbers.sowa](src/numbers.sowa) z drobnymi funkcjami dla wszystkich katalogów. Kod jest w [impl/](impl/) w tych samych katalogach, a dalsze testy w [tests/](tests/).

- Tablica ma wiersze i kolumny, a liczby to `Float`. Tablic o trzech i więcej wymiarach nie ma. Obrazy z wieloma kanałami to `Pictures`: jeden obraz w wierszu, a obok wysokość, szerokość i liczba kanałów.
- Rozmiary są w typach: `add` nie przyjmie tablic o różnych rozmiarach, a typ wyniku mówi, jaki on ma rozmiar.
- `solve` oddaje `NoSingleSolution`, gdy układ nie ma dokładnie jednego rozwiązania.
- `window_products` liczy sumy przez dodawanie i odejmowanie brzegów. Dla liczb całkowitych, np. jasności od 0 do 255, wynik jest dokładny, a dla ułamków ma mały błąd zaokrągleń.
- `train` uczy tylko sieć z jedną warstwą ukrytą i sigmoidą. Sieć zgaduje liczby, więc klasy trzeba jej podać przez `one_hot`. Uczy się metodą Adam, na kilku rdzeniach procesora i bez karty graficznej. Wynik nie zależy od liczby rdzeni.
- `slopes` liczy gradient sieci zapisanej jako lista działań `Step`: od ostatniego działania do pierwszego, tak jak `backward` w PyTorchu. Działania to na razie `Dense`, `Add`, `Relu`, `Sigmoid`, `MeanSquareError`, `CrossEntropy`, `Embedding`, `LayerNorm`, `Columns`, `AttentionShares`, `AttentionMix` i `Dropout`. Tak liczą poprawki `train` i `train_text`. Opis i przykład sieci z połączeniem rezydualnym są w [docs/steps.md](docs/steps.md).
- `adam_update` robi jedną poprawkę wag metodą Adam, tak jak `torch.optim.Adam`. Własna pętla z `slopes` i `adam_update` uczy każdą listę działań, także model języka z `text_steps`, i może mieć inny błąd niż `train_text`. Wagi po takiej nauce od razu nadają się do `write_text`. Przykład jest w [docs/steps.md](docs/steps.md#własna-nauka).
- Model języka to lista działań `Step`, ta sama przy nauce i przy pisaniu tekstu. Przy pisaniu każdy nowy token liczy tylko swoje wiersze, tak jak KV cache w innych bibliotekach, a wynik jest co do bitu taki sam jak przy liczeniu od nowa.
- Model języka uczy się i pisze na procesorze, więc nadaje się do małych modeli. 3000 poprawek modelu z 824 tysiącami wag to około 3 godzin pracy jednego rdzenia Apple M3 Ultra, a praca dzieli się między rdzenie. Nowy model może mieć najwyżej około 12 mln wag. Tekst to numery znaków albo słów, a zamienia go na nie program. Gotowego GPT biblioteka jeszcze nie wczyta.
- Sieci splotowej biblioteka nie nauczy, ale policzy odpowiedzi gotowej. `convolve` przesuwa kernel co jeden piksel i dopełnia brzegi zerami tak, że rozmiar się nie zmienia (w PyTorchu `padding="same"`). Obrazy liczy równolegle.
- `read_pth` czyta `state_dict` zapisany przez `torch.save`, po jednej tablicy. Niczego z pliku nie uruchamia. Nie czyta całych modeli, plików sprzed PyTorcha 1.6, tablic transponowanych ani `bfloat16`.
- Losowanie zależy od podanego `seed`, więc ten sam program daje zawsze ten sam las i tę samą sieć.
- `nearest_rows` porównuje każde zapytanie ze wszystkimi wierszami, bez przybliżeń. Zapytania liczy równolegle.
- `read_npy` i `read_npz` nie czytają plików z `numpy.savez_compressed`, tablic zapisanych kolumnami, napisów, NaN ani nieskończoności. Mówią wtedy, co jest nie tak, przez `NotSupported`. `write_npy` zapisuje `float64`.
- Funkcje powstają przy rozwiązywaniu kolejnych zadań z olimpiad AI. Programy, które ich używają, są w [soai-examples](https://github.com/sowalang/soai-examples).
- Biblioteka ma same czyste funkcje. Nie czyta plików i nie łączy się z siecią.

## Zmiany w bibliotece

```sh
sowa check
sowa test
sowa review --base main
```

Wynik tych poleceń wklej do opisu PR. Resztę opisu, czyli co ma przejrzeć człowiek, tłumaczy [Opis PR w Sowie](https://github.com/sowalang/sowa/blob/main/docs/pull-requests.md).

Wersja to tag `vX.Y.Z`. Wydanego tagu się nie przesuwa: programy mają w `sowa.toml` hash plików i odrzucą inną treść. Poprawka to zawsze nowa wersja.

## Licencja

[MIT](LICENSE)
