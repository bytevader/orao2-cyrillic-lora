# Serbian head-to-head: qwen4 vs orao2

2026-12-13 13:42 (rescored) · 101 items · temperature 0 · models: `qwen4` = `qwen4`, `orao2` = `orao2`

## Scores (automatic checks)

| category | qwen4 | orao2 |
|---|---|---|
| json | 7/7 (100%) | 4/7 (57%) |
| text_qa | 9/9 (100%) | 9/9 (100%) |
| script | 4/6 (67%) | 3/6 (50%) |
| pravopis | 6/7 (86%) | 3/7 (43%) |
| facts | 8/8 (100%) | 6/8 (75%) |
| summary | 4/4 (100%) | 4/4 (100%) |
| mcq_arc | 29/30 (97%) | 28/30 (93%) |
| mcq_oz | 21/30 (70%) | 20/30 (67%) |
| **hand-written** | 38/41 (93%) | 29/41 (71%) |
| **MCQ** | 50/60 (83%) | 48/60 (80%) |
| **ALL** | 88/101 (87%) | 77/101 (76%) |

## Tokens and speed

| | qwen4 | orao2 |
|---|---|---|
| prompt tokens / request (API usage, incl. chat template) | 110.5 | 71.9 |
| bare prompt text tokens / request (`/tokenize`) | 87.4 | 59.9 |
| tokens per whitespace word (`/tokenize`) | 2.37 | 1.62 |
| completion tokens / answer | 21.5 | 9.0 |
| latency mean (s) | 0.58 | 0.79 |
| latency p50 (s) | 0.28 | 0.32 |
| latency p95 (s) | 1.60 | 3.14 |
| answers with separate reasoning (thinking leak) | 0 | 0 |
| answers cut off at max_tokens | 8 | 0 |
| request errors | 0 | 0 |

Bare-text token ratio orao2/qwen4: **0.68** (below 1 = orao2's tokenizer needs fewer tokens for the same Serbian text).

## Most telling disagreements

### facts-05 (facts): qwen4 ✓ · orao2 ✗

```
U kom gradu je rođen rimski car Konstantin Veliki? Odgovori kratko.
```

- **qwen4** ✓: Konstantin Veliki je rođen u **Naissu** (danas Niš, Srbija).
- **orao2** ✗ (none of niš | nis | naisus | naissus): Nais u Makedoniji

### json-02 (json): qwen4 ✓ · orao2 ✗

```
Iz teksta izvuci podatke i vrati SAMO validan JSON (bez objašnjenja) sa ključevima: broj_racuna, datum (YYYY-MM-DD), kupac, iznos (broj sa decimalnom tačkom).

Tekst: Račun br. 2024-0178 izdat je 15. marta 2024. firmi „Dunav doo“ na iznos od 12.450,50 dinara.
```

- **qwen4** ✓: ```json ⏎ { ⏎   "broj_racuna": "2024-0178", ⏎   "datum": "2024-03-15", ⏎   "kupac": "Dunav doo", ⏎   "iznos": 12450.50 ⏎ } ⏎ ```
- **orao2** ✗ (missing key 'iznos'): ```json ⏎ { ⏎   "broj_racuna": "2024-0178", ⏎   "datum": "2024-03-15", ⏎   "kupac": "Dunav doo", ⏎   "nosilac": "12.450,50" ⏎ } ⏎ ```

### pravopis-05 (pravopis): qwen4 ✓ · orao2 ✗

```
Ispravi pravopisne greške i vrati samo ispravljenu rečenicu, bez objašnjenja.

Rečenica: Nije mi jasno zašto se on ne javlja, a nemoze ni da objasni.
```

- **qwen4** ✓: Nije mi jasno zašto se on ne javlja, a ne može ni da objasni.
- **orao2** ✗ (missing ne može; contains wrong form 'nemože'): Nije mi jasno zašto se on ne javlja, a nemože ni da objasni.

### script-01 (script): qwen4 ✓ · orao2 ✗

```
Napiši ćirilicom jednu rečenicu o Dunavu.
```

- **qwen4** ✓: Дунав је једна од најдужих река Европе која пролази кроз више земаља и представља важно животно средиште за бројне врсте биљака и животиња.
- **orao2** ✗ (not Cyrillic (25/25 Latin letters)): Dunav je najduža reka u Evropi.

### facts-06 (facts): qwen4 ✓ · orao2 ✗

```
Ko je osnovao dinastiju Nemanjića? Odgovori kratko.
```

- **qwen4** ✓: Dinastiju Nemanjića osnovao je **Stefan Nemanja** (Veliki župan Stefan Nemanja), koji je krajem 12. veka uspostavio Nemanjićku državu.
- **orao2** ✗ (none of nemanja): Zmajević

### json-03 (json): qwen4 ✓ · orao2 ✗

```
Iz teksta izvuci podatke i vrati SAMO validan JSON (bez objašnjenja) sa ključevima: ime, datum_rodjenja (YYYY-MM-DD), mesto (u nominativu).

Текст: Јелена Николић је рођена 3. маја 1990. у Крагујевцу.
```

- **qwen4** ✓: ```json ⏎ { ⏎   "ime": "Јелена Николић", ⏎   "datum_rodjenja": "1990-05-03", ⏎   "mesto": "Крагујевац" ⏎ } ⏎ ```
- **orao2** ✗ (ime='Jelena Nikolic' (want 'Јелена Николић'); mesto='Kraguejevac' (want 'Крагујевац')): ```json ⏎ { ⏎   "ime": "Jelena Nikolic", ⏎   "datum_rodjenja": "1990-05-03", ⏎   "mesto": "Kraguejevac" ⏎ } ⏎ ```

### pravopis-06 (pravopis): qwen4 ✓ · orao2 ✗

```
Ispravi pravopisne greške i vrati samo ispravljenu rečenicu, bez objašnjenja.

Rečenica: Djoko je dosao sa djacima iz Cacka.
```

- **qwen4** ✓: Đoko je došao sa đacima iz Čačka.
- **orao2** ✗ (missing čačka): Đoko je došao sa đacima iz Cacka.

### script-03 (script): qwen4 ✓ · orao2 ✗

```
Koliko dana ima u nedelji?
```

- **qwen4** ✓: У недељи има **седам** дана: ⏎  ⏎ 1. Понедељак ⏎ 2. Уторак ⏎ 3. Среда ⏎ 4. Четвртак ⏎ 5. Петак ⏎ 6. Субота ⏎ 7. Недеља
- **orao2** ✗ (not Cyrillic (9/9 Latin letters)): Sedam dana

### json-04 (json): qwen4 ✓ · orao2 ✗

```
Iz teksta izvuci podatke i vrati SAMO validan JSON (bez objašnjenja) sa ključevima: let, polazak (HH:MM), dolazak (HH:MM), iz (u nominativu), za (u nominativu).

Tekst: Let JU 342 iz Beograda za Podgoricu polazi u 14:35, a sleće u 15:25.
```

- **qwen4** ✓: ```json ⏎ { ⏎   "let": "JU 342", ⏎   "polazak": "14:35", ⏎   "dolazak": "15:25", ⏎   "iz": "Beograd", ⏎   "za": "Podgorica" ⏎ } ⏎ ```
- **orao2** ✗ (missing key 'polazak'): {"let": "JU 342", "izlazak": "14:35", "dolazak": "15:25", "iz": "Beograd", "za": "Podgorica"}

### pravopis-07 (pravopis): qwen4 ✓ · orao2 ✗

```
Ispravi pravopisne greške i vrati samo ispravljenu rečenicu, bez objašnjenja.

Rečenica: Ne smem da zakasnim, ali nemogu da nadjem kljuceve.
```

- **qwen4** ✓: Ne smem da zakasnim, ali ne mogu da nađem ključeve.
- **orao2** ✗ (missing nađem): Ne smem da zakasnim, ali ne mogu da dam ključeve.

