# Результаты эксперимента лабораторной №4

Вариант 12; seed = 42. Python 3.12.7; macOS-27.0.1-arm64-arm-64bit; CPU: arm.

Время для n = 100 000 (секунды, медиана пяти повторов):

| Распределение | Алгоритм | Время, с |
| --- | --- | ---: |
| random_wide | merge_sort | 0.204308 |
| random_wide | counting_sort | пропуск: диапазон |
| random_wide | radix_sort_lsd | 0.187093 |
| random_wide | heap_sort | 0.295764 |
| random_wide | quick_sort | 0.146930 |
| random_wide | sorted | 0.011126 |
| random_small | merge_sort | 0.194172 |
| random_small | counting_sort | 0.015443 |
| random_small | radix_sort_lsd | 0.063220 |
| random_small | heap_sort | 0.283033 |
| random_small | quick_sort | 0.118301 |
| random_small | sorted | 0.007352 |
| sorted | merge_sort | 0.124172 |
| sorted | counting_sort | 0.021266 |
| sorted | radix_sort_lsd | 0.105860 |
| sorted | heap_sort | 0.302450 |
| sorted | quick_sort | 0.115223 |
| sorted | sorted | 0.000443 |
| reversed | merge_sort | 0.128841 |
| reversed | counting_sort | 0.021231 |
| reversed | radix_sort_lsd | 0.122368 |
| reversed | heap_sort | 0.275366 |
| reversed | quick_sort | 0.114927 |
| reversed | sorted | 0.000484 |
| almost_sorted | merge_sort | 0.173914 |
| almost_sorted | counting_sort | 0.020996 |
| almost_sorted | radix_sort_lsd | 0.105591 |
| almost_sorted | heap_sort | 0.302335 |
| almost_sorted | quick_sort | 0.115486 |
| almost_sorted | sorted | 0.001699 |

Наклоны между крайними точками: log(t₂/t₁) / log(n₂/n₁).

| Распределение | Алгоритм | Наклон |
| --- | --- | ---: |
| random_wide | merge_sort | 1.11 |
| random_wide | radix_sort_lsd | 1.01 |
| random_wide | heap_sort | 1.14 |
| random_wide | quick_sort | 1.08 |
| random_wide | sorted | 1.16 |
| random_small | merge_sort | 1.10 |
| random_small | counting_sort | 1.02 |
| random_small | radix_sort_lsd | 1.01 |
| random_small | heap_sort | 1.14 |
| random_small | quick_sort | 1.07 |
| random_small | sorted | 1.06 |
| sorted | merge_sort | 1.08 |
| sorted | counting_sort | 1.02 |
| sorted | radix_sort_lsd | 1.12 |
| sorted | heap_sort | 1.14 |
| sorted | quick_sort | 1.10 |
| sorted | sorted | 1.07 |
| reversed | merge_sort | 1.09 |
| reversed | counting_sort | 1.02 |
| reversed | radix_sort_lsd | 1.09 |
| reversed | heap_sort | 1.15 |
| reversed | quick_sort | 1.10 |
| reversed | sorted | 1.07 |
| almost_sorted | merge_sort | 1.13 |
| almost_sorted | counting_sort | 1.02 |
| almost_sorted | radix_sort_lsd | 1.12 |
| almost_sorted | heap_sort | 1.14 |
| almost_sorted | quick_sort | 1.10 |
| almost_sorted | sorted | 1.08 |

![Случайный, ключи 0…10⁹](lab04_random_wide.png)

![Случайный, ключи 0…100](lab04_random_small.png)

![Упорядоченный](lab04_sorted.png)

![Обратный](lab04_reversed.png)

![Почти упорядоченный](lab04_almost_sorted.png)
