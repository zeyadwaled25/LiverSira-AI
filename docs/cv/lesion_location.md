# Where is the lesion? How the app gets its box

The person who uploads an image often does not know where the lesion is. So nobody has to mark it: the app looks for it, says so when it is not sure, and a doctor can always draw or correct the box.

The box says **where to look**. It is not a diagnosis, and the HCC / Hemangioma model does not use it.

## The order

| | Source | When | Shown to the user? |
|---|---|---|---|
| 1 | **The doctor** | a doctor drew or corrected a box; no model runs | yes |
| 2 | **Measuring marks** | the image has the radiologist's marks; the box comes from them, without a model | yes |
| 3 | **Three models that agree** | no marks, and the three runs of the detector point at the same place | **not yet** (see below) |
| 4 | **"Not sure"** | anything else: the models disagree, the marks are unclear, the image is colored | the app asks the doctor to mark the place |

```python
from liversira_ai.cv.lesion_location import Locator

locator = Locator.load()                                      # once, when the app starts
locator.locate("image.png")                                   # automatic
locator.locate("image.png", doctor_box=(120, 80, 260, 210))   # drawn or corrected by the doctor
```

On the command line: `python scripts/cv/locate_lesion.py image.png --save boxed.png`.

## The answer

| Field | Meaning |
|---|---|
| `status` | `found`, `not_sure`, or `rejected` (a colored image: Doppler or contrast) |
| `source` | `doctor`, `caliper_marks`, `three_models`, or nothing |
| `box` | `[x0, y0, x1, y1]` in pixels of the uploaded image after its EXIF rotation, or nothing |
| `show_to_user` | **draw the box only when this is true** |
| `reason`, `message` | why there is no box |
| `image_size` | width and height that belong to the box |

## How good is each source?

**The marks.** On 457 image pairs, the reader found exactly the right marks in 98% (88% in a stricter check). It gives a box for 80% of the HCC and 91% of the Hemangioma images that carry marks. For the rest the answer is "not sure".

**The models.** 151 Validation images without marks, a box is right when it overlaps the true one with an IoU of at least 0.5:

| | HCC | Hemangioma |
|---|---|---|
| One model, always shown (version 4) | 81% right | 68% right: **below the limit of 70%, so it was rejected** |
| All three agree: images that get a box | 35 of 43 (81%) | 80 of 108 (74%) |
| All three agree: shown boxes that are right | **31 of 35 (89%)**, 95% interval 77% to 97% | **66 of 80 (82%)**, 95% interval 73% to 93% |

How the numbers were made: [notebook 3](../../notebooks/cv/03_lesion_boxes.ipynb) and [notebook 5](../../notebooks/cv/05_lesion_detector.ipynb).

## Why the models' box is still hidden

"Show it only when all three agree" was thought of after looking at these same 151 images. Numbers found that way are usually a little too good. One check on images that were never used decides:

> In each class, at least 70% of the shown boxes are right, and at least half of the images get a box. (Fixed on 28 December 2026, before the check.)

There are two ways to get such images:

- **Test**, once, after the supervisor agrees. It has 27 clean HCC and 49 clean Hemangioma images with a known place:

  ```
  python scripts/cv/evaluate_lesion_location.py --split test --approved-by "NAME"
  ```

- **Images that doctors mark in the app.** They are new, and they can also train a better detector later.

If the check passes, set `show_model_box` to `true` in `models/cv/lesion_frcnn_v4/detector.json`. If it does not, the box stays hidden, and the first two sources still work.

## What to store when a doctor marks a lesion

The image, the box in pixels, the image's width and height, who marked it, when, and the box that the app had suggested, if any. With the confirmed diagnosis, such images are what this project lacks most: a known lesion place, from other scanners.

A model must never be tested on images it was trained on, so decide first, by patient, which ones are kept for testing.

## What the app needs

- **OpenCV:** install the package with the `cv` extra. `liversira_ai.cv.inference` does not need it.
- **The weights** for source 3: `seed0`, `seed1` and `seed2` (173 MB each, too large for git) in `models/cv/lesion_frcnn_v4`. On Drive they are in `lesion_bbox_dataset_v6/models/lesion_frcnn_v4`. The code checks their fingerprints. Without them, sources 1 and 2 still work.
- **Time:** the marks take a moment; the three models took about 6 seconds on two CPU cores.
- **Privacy rules of the app stay as they are:** this adds no rule about who may see a result.

It is not connected to the app yet. That is work in the [LiverSira-Platform](https://github.com/zeyadwaled25/LiverSira-Platform) repository, which uses this one as its `ml` folder: one call in the backend, and a screen where the doctor draws or corrects the box.
