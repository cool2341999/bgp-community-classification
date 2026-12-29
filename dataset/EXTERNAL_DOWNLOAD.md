# External data archives

The ten archives below are kept outside this repository because of their size.
The sample files under `dataset/Dataset/` stay in the repository and are enough
to inspect the schema.

Data was collected from two independent sources, **RouteViews** and **RIPE RIS**,
and every stage keeps the two apart:

| Stage | RouteViews | RIPE RIS |
|---|---|---|
| D1 (communities with paths) | `dataset/Dataset/D1/routeviews/` | `dataset/Dataset/D1/riperis/` |
| D2 (communities with labels) | `dataset/Dataset/D2/routeviews/` | `dataset/Dataset/D2/riperis/` |
| D3 (train/test splits) | `dataset/Dataset/D3/routeviews/` | `dataset/Dataset/D3/riperis/` |
| D4 (predictions) | `dataset/Dataset/D4/routeviews/` | `dataset/Dataset/D4/riperis/` |

## Download

Shared link: <https://zenodo.org/records/25702885>

Open the link, download the full archive, and extract them into the
locations listed below. 

## Archives

| Archive | Extract into |
|---|---|
| `comms_with_paths.part01.rar`, `part02.rar` | `dataset/Dataset/D1/routeviews/` |
| `comms_with_paths.part01.rar` … `part04.rar` | `dataset/Dataset/D1/riperis/` |
| `comms_with_labels.rar` | `dataset/Dataset/D2/routeviews/` |
| `comms_with_labels.rar` | `dataset/Dataset/D2/riperis/` |
| `train_test_split_sample.rar` | `dataset/Dataset/D3/routeviews/` |
| `train_test_split_sample.rar` | `dataset/Dataset/D3/riperis/` |

Files kept in the repository are the ones needed to reproduce the
model inputs: `Ext-D1_caida_as_rank_202603.jsonl`,
`Ext-D2_caida_as_rel_2022603.txt` and the two `D4` prediction files.


## Sources and terms

The archives contain derived measurements from RouteViews and RIPE RIS, and the
files under `dataset/Ext-Dataset/` derive from CAIDA AS Rank and CAIDA AS
Relationships. Redistribution is subject to the terms of those projects; cite
them alongside this repository.
