# Cyrillic/Latin SFT data

built 2026-12-13 14:25 · seed 1234 · teacher `qwen4` at http://127.0.0.1:8000/v1

- train 1680 examples from 240 sources; dev 318 from 42 (split by source, so no question/passage is in both)
- dev prompts as test items: `dev_compare.jsonl` (215 items)

| type | train | dev |
|---|---|---|
| kw_default_lat | 47 | 8 |
| kw_mirror_cyr | 41 | 6 |
| kw_req_cyr | 83 | 18 |
| kw_req_cyr_same | 39 | 9 |
| kw_req_lat | 83 | 18 |
| kw_req_lat_same | 39 | 13 |
| sum_default_lat | 29 | 6 |
| sum_mirror_cyr | 23 | 1 |
| sum_req_cyr | 60 | 11 |
| sum_req_cyr_same | 38 | 8 |
| sum_req_lat | 59 | 11 |
| sum_req_lat_same | 29 | 7 |
| title_default_lat | 41 | 9 |
| title_mirror_cyr | 44 | 9 |
| title_req_cyr | 82 | 18 |
| title_req_cyr_same | 35 | 7 |
| title_req_lat | 82 | 18 |
| title_req_lat_same | 44 | 11 |
| tr_to_cyr | 83 | 18 |
| tr_to_lat | 77 | 17 |
| write_default_lat | 65 | 13 |
| write_mirror_cyr | 91 | 16 |
| write_req_cyr | 157 | 24 |
| write_req_cyr_same | 78 | 6 |
| write_req_lat | 153 | 23 |
| write_req_lat_same | 78 | 13 |

## Dropped by the filters

- 59 × write: failed script/plain/length/ekavian check
- 30 × sum: failed script/plain/length/ekavian check
- 27 × passage: failed script/plain/length/ekavian check
- 16 × final gate: wrong script in target
- 1 × title: failed script/plain/length/ekavian check
