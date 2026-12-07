# Parser v1.3 vs v1.2 on development data

Written by `scripts/nlp/transformers/extraction/parser_v1_3_dev.py`. Challenge-B and Test not read. Validation is a no-regression guard; no rule was written from it.

## train_aug (15242 items)

| Field | v1.2 | v1.3 | fixed | broken | changed, both wrong |
|---|---|---|---|---|---|
| lesion_count | 0.735 | 0.766 | 471 | 0 | 0 |
| location_segments | 0.959 | 0.998 | 587 | 1 | 0 |
| derived_max_diameter_cm | 0.969 | 0.999 | 455 | 0 | 0 |
| attenuation | 0.958 | 0.996 | 583 | 1 | 2 |

Changed by family:

- `attenuation|attenuation/appearing`: fixed 4
- `attenuation|attenuation/of_density`: fixed 7
- `attenuation|attenuation/separate`: fixed 12
- `attenuation|count/another`: fixed 6
- `attenuation|count/listed`: fixed 3
- `attenuation|count/only_one`: fixed 6
- `attenuation|non_lesion/duct`: fixed 8
- `attenuation|non_lesion/length`: fixed 4
- `attenuation|non_lesion/node`: fixed 3
- `attenuation|ocr/attenuation/appearing`: fixed 15
- `attenuation|ocr/attenuation/of_density`: fixed 14
- `attenuation|ocr/attenuation/relative`: fixed 3
- `attenuation|ocr/attenuation/separate`: fixed 9
- `attenuation|ocr/count/another`: fixed 11
- `attenuation|ocr/count/in_total`: fixed 6
- `attenuation|ocr/count/listed`: both_wrong 1, fixed 13
- `attenuation|ocr/count/only_one`: fixed 13
- `attenuation|ocr/count/present`: fixed 6
- `attenuation|ocr/count/vague`: fixed 15
- `attenuation|ocr/non_lesion/duct`: fixed 4
- `attenuation|ocr/non_lesion/length`: fixed 7
- `attenuation|ocr/non_lesion/node`: fixed 7
- `attenuation|ocr/order/larger_of_two`: fixed 14
- `attenuation|ocr/order/size_list`: fixed 11
- `attenuation|ocr/order/there_is`: fixed 8
- `attenuation|ocr/paraphrase/multiple`: fixed 7
- `attenuation|ocr/paraphrase/single`: fixed 18
- `attenuation|ocr/real`: both_wrong 1, broken 1, fixed 71
- `attenuation|ocr/repeat/multiple`: fixed 8
- `attenuation|ocr/repeat/single`: fixed 1
- `attenuation|ocr/segment/couinaud`: fixed 12
- `attenuation|ocr/segment/lobe`: fixed 12
- `attenuation|ocr/segment/ordinal`: fixed 10
- `attenuation|ocr/segment/range`: fixed 18
- `attenuation|ocr/segment/roman`: fixed 11
- `attenuation|ocr/segment/subsegment`: fixed 14
- `attenuation|ocr/size/cm_by_cm`: fixed 18
- `attenuation|ocr/size/greatest_diameter`: fixed 9
- `attenuation|ocr/size/reaching`: fixed 13
- `attenuation|ocr/size/single_mm`: fixed 16
- `attenuation|ocr/size/three_in_size`: fixed 12
- `attenuation|order/larger_of_two`: fixed 10
- `attenuation|order/size_list`: fixed 13
- `attenuation|order/there_is`: fixed 16
- `attenuation|paraphrase/single`: fixed 18
- `attenuation|real/real`: fixed 9
- `attenuation|repeat/multiple`: fixed 8
- `attenuation|repeat/single`: fixed 7
- `attenuation|segment/couinaud`: fixed 4
- `attenuation|segment/lobe`: fixed 4
- `attenuation|segment/ordinal`: fixed 4
- `attenuation|segment/range`: fixed 7
- `attenuation|segment/roman`: fixed 2
- `attenuation|size/cm_by_cm`: fixed 2
- `attenuation|size/greatest_diameter`: fixed 4
- `attenuation|size/reaching`: fixed 7
- `attenuation|size/single_mm`: fixed 2
- `attenuation|size/three_in_size`: fixed 7
- `derived_max_diameter_cm|attenuation/appearing`: fixed 4
- `derived_max_diameter_cm|attenuation/of_density`: fixed 7
- `derived_max_diameter_cm|attenuation/separate`: fixed 12
- `derived_max_diameter_cm|count/another`: fixed 6
- `derived_max_diameter_cm|count/listed`: fixed 3
- `derived_max_diameter_cm|count/only_one`: fixed 6
- `derived_max_diameter_cm|non_lesion/duct`: fixed 8
- `derived_max_diameter_cm|non_lesion/length`: fixed 4
- `derived_max_diameter_cm|non_lesion/node`: fixed 3
- `derived_max_diameter_cm|ocr/attenuation/appearing`: fixed 9
- `derived_max_diameter_cm|ocr/attenuation/of_density`: fixed 11
- `derived_max_diameter_cm|ocr/attenuation/relative`: fixed 7
- `derived_max_diameter_cm|ocr/attenuation/separate`: fixed 9
- `derived_max_diameter_cm|ocr/count/another`: fixed 8
- `derived_max_diameter_cm|ocr/count/in_total`: fixed 5
- `derived_max_diameter_cm|ocr/count/listed`: fixed 8
- `derived_max_diameter_cm|ocr/count/only_one`: fixed 10
- `derived_max_diameter_cm|ocr/count/present`: fixed 5
- `derived_max_diameter_cm|ocr/count/vague`: fixed 11
- `derived_max_diameter_cm|ocr/non_lesion/duct`: fixed 3
- `derived_max_diameter_cm|ocr/non_lesion/length`: fixed 3
- `derived_max_diameter_cm|ocr/non_lesion/node`: fixed 6
- `derived_max_diameter_cm|ocr/order/larger_of_two`: fixed 12
- `derived_max_diameter_cm|ocr/order/size_list`: fixed 8
- `derived_max_diameter_cm|ocr/order/there_is`: fixed 5
- `derived_max_diameter_cm|ocr/paraphrase/multiple`: fixed 10
- `derived_max_diameter_cm|ocr/paraphrase/single`: fixed 11
- `derived_max_diameter_cm|ocr/real`: fixed 37
- `derived_max_diameter_cm|ocr/repeat/multiple`: fixed 3
- `derived_max_diameter_cm|ocr/repeat/single`: fixed 1
- `derived_max_diameter_cm|ocr/segment/couinaud`: fixed 7
- `derived_max_diameter_cm|ocr/segment/lobe`: fixed 10
- `derived_max_diameter_cm|ocr/segment/ordinal`: fixed 7
- `derived_max_diameter_cm|ocr/segment/range`: fixed 14
- `derived_max_diameter_cm|ocr/segment/roman`: fixed 8
- `derived_max_diameter_cm|ocr/segment/subsegment`: fixed 8
- `derived_max_diameter_cm|ocr/size/cm_by_cm`: fixed 13
- `derived_max_diameter_cm|ocr/size/greatest_diameter`: fixed 6
- `derived_max_diameter_cm|ocr/size/reaching`: fixed 8
- `derived_max_diameter_cm|ocr/size/single_mm`: fixed 12
- `derived_max_diameter_cm|ocr/size/three_in_size`: fixed 6
- `derived_max_diameter_cm|order/larger_of_two`: fixed 10
- `derived_max_diameter_cm|order/size_list`: fixed 13
- `derived_max_diameter_cm|order/there_is`: fixed 16
- `derived_max_diameter_cm|paraphrase/single`: fixed 18
- `derived_max_diameter_cm|real/real`: fixed 10
- `derived_max_diameter_cm|repeat/multiple`: fixed 4
- `derived_max_diameter_cm|repeat/single`: fixed 7
- `derived_max_diameter_cm|segment/couinaud`: fixed 4
- `derived_max_diameter_cm|segment/lobe`: fixed 4
- `derived_max_diameter_cm|segment/ordinal`: fixed 4
- `derived_max_diameter_cm|segment/range`: fixed 7
- `derived_max_diameter_cm|segment/roman`: fixed 2
- `derived_max_diameter_cm|size/cm_by_cm`: fixed 2
- `derived_max_diameter_cm|size/greatest_diameter`: fixed 4
- `derived_max_diameter_cm|size/reaching`: fixed 7
- `derived_max_diameter_cm|size/single_mm`: fixed 2
- `derived_max_diameter_cm|size/three_in_size`: fixed 7
- `lesion_count|attenuation/appearing`: fixed 4
- `lesion_count|attenuation/of_density`: fixed 7
- `lesion_count|attenuation/separate`: fixed 11
- `lesion_count|count/another`: fixed 6
- `lesion_count|count/listed`: fixed 3
- `lesion_count|count/only_one`: fixed 6
- `lesion_count|non_lesion/duct`: fixed 8
- `lesion_count|non_lesion/length`: fixed 4
- `lesion_count|non_lesion/node`: fixed 3
- `lesion_count|ocr/attenuation/appearing`: fixed 9
- `lesion_count|ocr/attenuation/of_density`: fixed 11
- `lesion_count|ocr/attenuation/relative`: fixed 7
- `lesion_count|ocr/attenuation/separate`: fixed 9
- `lesion_count|ocr/count/another`: fixed 17
- `lesion_count|ocr/count/in_total`: fixed 3
- `lesion_count|ocr/count/listed`: fixed 6
- `lesion_count|ocr/count/only_one`: fixed 10
- `lesion_count|ocr/count/present`: fixed 2
- `lesion_count|ocr/non_lesion/duct`: fixed 3
- `lesion_count|ocr/non_lesion/length`: fixed 3
- `lesion_count|ocr/non_lesion/node`: fixed 6
- `lesion_count|ocr/order/larger_of_two`: fixed 12
- `lesion_count|ocr/order/size_list`: fixed 8
- `lesion_count|ocr/order/there_is`: fixed 15
- `lesion_count|ocr/paraphrase/multiple`: fixed 5
- `lesion_count|ocr/paraphrase/single`: fixed 13
- `lesion_count|ocr/real`: fixed 56
- `lesion_count|ocr/repeat/multiple`: fixed 3
- `lesion_count|ocr/repeat/single`: fixed 2
- `lesion_count|ocr/segment/couinaud`: fixed 7
- `lesion_count|ocr/segment/lobe`: fixed 10
- `lesion_count|ocr/segment/ordinal`: fixed 7
- `lesion_count|ocr/segment/range`: fixed 14
- `lesion_count|ocr/segment/roman`: fixed 8
- `lesion_count|ocr/segment/subsegment`: fixed 8
- `lesion_count|ocr/size/cm_by_cm`: fixed 13
- `lesion_count|ocr/size/greatest_diameter`: fixed 6
- `lesion_count|ocr/size/reaching`: fixed 8
- `lesion_count|ocr/size/single_mm`: fixed 12
- `lesion_count|ocr/size/three_in_size`: fixed 6
- `lesion_count|order/larger_of_two`: fixed 10
- `lesion_count|order/size_list`: fixed 13
- `lesion_count|order/there_is`: fixed 16
- `lesion_count|paraphrase/single`: fixed 18
- `lesion_count|real/real`: fixed 9
- `lesion_count|repeat/multiple`: fixed 4
- `lesion_count|repeat/single`: fixed 7
- `lesion_count|segment/couinaud`: fixed 4
- `lesion_count|segment/lobe`: fixed 4
- `lesion_count|segment/ordinal`: fixed 4
- `lesion_count|segment/range`: fixed 7
- `lesion_count|segment/roman`: fixed 2
- `lesion_count|size/cm_by_cm`: fixed 2
- `lesion_count|size/greatest_diameter`: fixed 4
- `lesion_count|size/reaching`: fixed 7
- `lesion_count|size/single_mm`: fixed 2
- `lesion_count|size/three_in_size`: fixed 7
- `location_segments|attenuation/appearing`: fixed 4
- `location_segments|attenuation/of_density`: fixed 7
- `location_segments|attenuation/separate`: fixed 12
- `location_segments|count/another`: fixed 6
- `location_segments|count/listed`: fixed 3
- `location_segments|count/only_one`: fixed 6
- `location_segments|non_lesion/duct`: fixed 8
- `location_segments|non_lesion/length`: fixed 4
- `location_segments|non_lesion/node`: fixed 3
- `location_segments|ocr/attenuation/appearing`: fixed 14
- `location_segments|ocr/attenuation/of_density`: fixed 13
- `location_segments|ocr/attenuation/relative`: fixed 12
- `location_segments|ocr/attenuation/separate`: fixed 12
- `location_segments|ocr/count/another`: fixed 10
- `location_segments|ocr/count/in_total`: fixed 11
- `location_segments|ocr/count/listed`: fixed 11
- `location_segments|ocr/count/only_one`: fixed 13
- `location_segments|ocr/count/present`: fixed 13
- `location_segments|ocr/count/vague`: fixed 14
- `location_segments|ocr/non_lesion/duct`: fixed 3
- `location_segments|ocr/non_lesion/length`: fixed 5
- `location_segments|ocr/non_lesion/node`: fixed 9
- `location_segments|ocr/order/larger_of_two`: fixed 16
- `location_segments|ocr/order/size_list`: fixed 11
- `location_segments|ocr/order/there_is`: fixed 8
- `location_segments|ocr/paraphrase/multiple`: fixed 13
- `location_segments|ocr/paraphrase/single`: fixed 20
- `location_segments|ocr/real`: broken 1, fixed 72
- `location_segments|ocr/repeat/multiple`: fixed 4
- `location_segments|ocr/repeat/single`: fixed 2
- `location_segments|ocr/segment/couinaud`: fixed 11
- `location_segments|ocr/segment/ordinal`: fixed 11
- `location_segments|ocr/segment/range`: fixed 21
- `location_segments|ocr/segment/roman`: fixed 13
- `location_segments|ocr/segment/subsegment`: fixed 10
- `location_segments|ocr/size/cm_by_cm`: fixed 19
- `location_segments|ocr/size/greatest_diameter`: fixed 13
- `location_segments|ocr/size/reaching`: fixed 11
- `location_segments|ocr/size/single_mm`: fixed 15
- `location_segments|ocr/size/three_in_size`: fixed 9
- `location_segments|order/larger_of_two`: fixed 10
- `location_segments|order/size_list`: fixed 13
- `location_segments|order/there_is`: fixed 16
- `location_segments|paraphrase/single`: fixed 18
- `location_segments|real/real`: fixed 8
- `location_segments|repeat/multiple`: fixed 4
- `location_segments|repeat/single`: fixed 7
- `location_segments|segment/couinaud`: fixed 4
- `location_segments|segment/ordinal`: fixed 4
- `location_segments|segment/range`: fixed 7
- `location_segments|segment/roman`: fixed 2
- `location_segments|size/cm_by_cm`: fixed 2
- `location_segments|size/greatest_diameter`: fixed 4
- `location_segments|size/reaching`: fixed 7
- `location_segments|size/single_mm`: fixed 2
- `location_segments|size/three_in_size`: fixed 7

## validation (1389 items)

| Field | v1.2 | v1.3 | fixed | broken | changed, both wrong |
|---|---|---|---|---|---|
| lesion_count | 0.449 | 0.449 | 0 | 0 | 0 |
| location_segments | 0.999 | 0.999 | 0 | 0 | 0 |
| derived_max_diameter_cm | 1.000 | 1.000 | 0 | 0 | 0 |
| attenuation | 0.996 | 0.996 | 0 | 0 | 0 |

## challenge_a (2667 items)

| Field | v1.2 | v1.3 | fixed | broken | changed, both wrong |
|---|---|---|---|---|---|
| lesion_count | 0.898 | 1.000 | 272 | 0 | 0 |
| location_segments | 0.932 | 0.996 | 170 | 0 | 0 |
| derived_max_diameter_cm | 0.921 | 0.996 | 200 | 0 | 0 |
| attenuation | 0.933 | 1.000 | 179 | 0 | 0 |

Changed by family:

- `attenuation|attenuation_format/comparative`: fixed 50
- `attenuation|attenuation_format/low_high`: fixed 42
- `attenuation|count/altogether`: fixed 2
- `attenuation|count/isolated`: fixed 2
- `attenuation|count/listed_sentences`: fixed 1
- `attenuation|count_format/solitary`: fixed 1
- `attenuation|non_lesion/node`: fixed 3
- `attenuation|non_lesion/vessel`: fixed 3
- `attenuation|ocr_noise/canonical`: fixed 66
- `attenuation|order/middle`: fixed 1
- `attenuation|order/smallest_first`: fixed 3
- `attenuation|repeat/single`: fixed 5
- `derived_max_diameter_cm|control/canonical`: fixed 1
- `derived_max_diameter_cm|count/altogether`: fixed 2
- `derived_max_diameter_cm|count/isolated`: fixed 2
- `derived_max_diameter_cm|count/listed_sentences`: fixed 1
- `derived_max_diameter_cm|count_format/solitary`: fixed 1
- `derived_max_diameter_cm|distractor/same_sentence`: fixed 67
- `derived_max_diameter_cm|non_lesion/node`: fixed 3
- `derived_max_diameter_cm|non_lesion/vessel`: fixed 3
- `derived_max_diameter_cm|ocr_noise/canonical`: fixed 10
- `derived_max_diameter_cm|order/ascending`: fixed 67
- `derived_max_diameter_cm|order/middle`: fixed 1
- `derived_max_diameter_cm|order/smallest_first`: fixed 3
- `derived_max_diameter_cm|paraphrase/multiple`: fixed 34
- `derived_max_diameter_cm|repeat/single`: fixed 5
- `lesion_count|count/altogether`: fixed 27
- `lesion_count|count/isolated`: fixed 2
- `lesion_count|count/listed_sentences`: fixed 50
- `lesion_count|count_format/enumerated`: fixed 28
- `lesion_count|non_lesion/node`: fixed 3
- `lesion_count|non_lesion/vessel`: fixed 3
- `lesion_count|ocr_noise/canonical`: fixed 21
- `lesion_count|order/middle`: fixed 66
- `lesion_count|order/smallest_first`: fixed 67
- `lesion_count|repeat/single`: fixed 5
- `location_segments|count/altogether`: fixed 2
- `location_segments|count/isolated`: fixed 2
- `location_segments|count/listed_sentences`: fixed 1
- `location_segments|distractor/same_sentence`: fixed 21
- `location_segments|non_lesion/node`: fixed 3
- `location_segments|non_lesion/vessel`: fixed 3
- `location_segments|ocr_noise/canonical`: fixed 39
- `location_segments|order/ascending`: fixed 61
- `location_segments|order/middle`: fixed 1
- `location_segments|order/smallest_first`: fixed 3
- `location_segments|paraphrase/multiple`: fixed 29
- `location_segments|repeat/single`: fixed 5
