from PIL import Image

import florence

IMAGE = Image.new("RGB", (200, 100), "white")


def test_boxes_become_polygons():
    result = {"bboxes": [[10, 20, 50, 60]], "labels": ["cat"]}
    assert florence.regions(result) == [([10, 20, 50, 20, 50, 60, 10, 60], "cat")]


def test_quad_boxes_are_kept():
    quad = [1, 2, 3, 2, 3, 4, 1, 4]
    assert florence.regions({"quad_boxes": [quad], "labels": ["hi"]}) == [(quad, "hi")]


def test_text_results_have_no_regions():
    assert florence.regions("a caption") == []


def test_draw_leaves_the_original_alone():
    drawn = florence.draw(IMAGE, {"bboxes": [[10, 20, 50, 60]], "labels": ["cat"]})
    assert drawn.getpixel((10, 40)) != (255, 255, 255) and IMAGE.getpixel((10, 40)) == (255, 255, 255)
