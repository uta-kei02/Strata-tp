"""Commit 40: an answer that illustrates itself - the marker reader, and what the model is told about it.

One auto_image verdict can say whether a turn wants a picture; it cannot say WHERE in a long story the pictures
belong.  So a turn that raises its ceiling ("image_options": {"max_images": 4}) tells the model to mark the places
itself - one lone line of the form [[IMAGE: short english scene]] - and serve/images.py InlineMarkers reads those
markers out of the answer's own chunks.  Tested here: a marker cut in half by a chunk boundary at every possible
offset, a marker the model never closed, a story that ends in "[[IMA", a marker past the ceiling (removed from the
text, earning no draw), an empty marker, a marker opened inside a marker, whitespace and length in the prompt, and
the clamp of "max_images" itself.  A request that did not raise its ceiling must hear the system hint byte for byte
as it always did, which is what the last two tests here pin down.

    python -m unittest serve.test_images_inline -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import images as images_api                                             # noqa: E402
from serve.server import (AUTO_IMAGE_HINT, INLINE_IMAGE_HINT, auto_image_hint, auto_image_line,
                          inline_results)                                         # noqa: E402

ONE = "a lighthouse at dawn, gulls over grey water"
TWO = "a brass lamp, old glass, a bowl of oil"
MARK = f"[[IMAGE: {ONE}]]"


def read_all(answer, limit: int = 8, at=None):
    """Feed one answer to the marker reader, in `limit` pictures' worth of chunks (or one byte at a time when `at`
    says where to cut).  Returns (the words the client was shown, the prompts that were earned)."""
    reader = images_api.InlineMarkers(limit)
    shown, prompts = "", []
    pieces = [answer] if at is None else [answer[:at], answer[at:]]
    for piece in pieces:
        clean, found = reader.feed(piece)
        shown += clean
        prompts += found
    rest, _ = reader.flush()
    return shown + rest, prompts


class TheCeiling(unittest.TestCase):
    """"max_images": n, 1..8.  A picture field never refuses a chat request, so junk is clamped, not a 400."""

    def test_the_number_a_request_meant(self):
        for value, want in ((1, 1), (2, 2), (4, 4), (8, 8), (3, 3), ("6", 6), (4.0, 4), (7.0, 7)):
            with self.subTest(value=value):
                self.assertEqual(images_api.inline_limit({"max_images": value}), want)

    def test_the_ceiling_is_clamped_to_what_the_card_can_serve(self):
        for value in (9, 400, 10**9):
            with self.subTest(value=value):
                self.assertEqual(images_api.inline_limit({"max_images": value}), images_api.MARKER_MAX_IMAGES)
        self.assertEqual(images_api.MARKER_MAX_IMAGES, 8)

    def test_a_field_the_request_did_not_mean_is_one_picture(self):
        for value in (None, True, False, "eight", "0", 0, -3, 4.5, [], {}, "8x", object()):
            with self.subTest(value=repr(value)):
                self.assertEqual(images_api.inline_limit({"max_images": value}), 1)

    def test_no_field_at_all_is_the_single_picture_of_before(self):
        for options in ({}, {"steps": 30}, None, "auto", []):
            with self.subTest(options=repr(options)):
                self.assertEqual(images_api.inline_limit(options), 1)


class TheMarkerReader(unittest.TestCase):
    """serve/images.py InlineMarkers: words in, words out, and the prompts of the markers that just closed."""

    def test_a_marker_whole_in_one_chunk_earns_its_picture(self):
        shown, prompts = read_all(f"chapter one {MARK} chapter two")
        self.assertEqual(shown, "chapter one  chapter two")           # the marker is gone; the words are not
        self.assertEqual(prompts, [ONE])

    def test_a_marker_cut_in_half_at_every_offset_still_earns_it(self):
        """The answer arrives one token at a time, so every split there is must be handled.  Nothing above this class
        knows how the engine tokenized, and no reader is ever shown half a marker."""
        answer = f"chapter one\n{MARK}\nchapter two"
        for at in range(1, len(answer)):
            with self.subTest(cut=at):
                shown, prompts = read_all(answer, 4, at=at)
                self.assertEqual(shown, answer.replace(MARK, ""))
                self.assertEqual(prompts, [ONE])

    def test_a_marker_streams_one_character_at_a_time(self):
        reader = images_api.InlineMarkers(4)
        shown, prompts = "", []
        for ch in f"the end {MARK}":
            clean, found = reader.feed(ch)
            shown += clean
            prompts += found
        rest, _ = reader.flush()
        self.assertEqual(shown + rest, "the end ")
        self.assertEqual(prompts, [ONE])

    def test_nothing_of_a_half_open_marker_ever_reaches_the_reader(self):
        """A chunk that ends in "[[IMA" is held back, not shown: a reader who was handed half a marker would be
        looking at "[[IMA" for the rest of the story whenever the next chunk closes it."""
        reader = images_api.InlineMarkers(4)
        shown = ""
        earned = []
        for piece in ("a story about ", "[[IMA", "GE: a fox]] done"):
            clean, found = reader.feed(piece)
            shown += clean
            earned += found
            self.assertNotIn("[[", shown)                             # the opener was never shown, not even half
        rest, _ = reader.flush()
        self.assertEqual(shown + rest, "a story about  done")
        self.assertEqual(earned, ["a fox"])                           # and the picture it described was earned

    def test_a_marker_the_model_never_closed_comes_back_as_prose(self):
        for answer in (f"the tale ends at {images_api.MARKER_HEAD}", "trailing [[IMAGE",
                       "[[IMAGE: a fox who never finished", "[["):
            with self.subTest(answer=answer):
                shown, prompts = read_all(answer)
                self.assertEqual(prompts, [])
                self.assertEqual(shown, answer)                       # flush(): it was never a marker

    def test_a_marker_that_goes_on_forever_stops_being_watched(self):
        """A model that writes "[[IMAGE:" and then 5,000 characters of novel must not lose the rest of its text, and
        must not make the server hold the answer open forever."""
        answer = "start [[IMAGE:" + ("x" * (images_api.MARKER_SPAN_CAP + 500))
        shown, prompts = read_all(answer)
        self.assertEqual(prompts, [])
        self.assertTrue(shown.startswith("start [[IMAGE:"))
        self.assertEqual(len(shown), len(answer))                     # every character came back as words
        clean, prompts = images_api.split_inline_markers(answer, 4)
        self.assertEqual((prompts, clean), ([], answer))

    def test_only_the_first_ceiling_markers_are_drawn_and_the_rest_are_still_removed(self):
        answer = "\n".join([f"one {MARK}", f"two {images_api.MARKER_HEAD} {TWO}]]",
                           "three [[IMAGE: a third scene]]", "[[IMAGE: a fourth]]", "[[IMAGE: a fifth]]"])
        shown, prompts = read_all(answer, 2)
        self.assertEqual(prompts, [ONE, TWO])                          # the ceiling the request asked for
        self.assertEqual(shown, "one \ntwo \nthree \n\n")              # past it: no slot, no draw, no brackets left
        over, extra = read_all(answer, 8)
        self.assertEqual(len(extra), 5)                                # a higher ceiling draws them all
        self.assertNotIn("[[IMAGE", over)

    def test_an_empty_marker_reserves_nothing_and_still_leaves_no_brackets(self):
        shown, prompts = read_all("one [[IMAGE:]] two [[IMAGE:   ]] three [[IMAGE:]]")
        self.assertEqual(prompts, [])
        self.assertEqual(shown, "one  two  three ")

    def test_a_blank_marker_spends_none_of_the_ceiling(self):
        """A marker that named no scene asked for no picture, so it may not eat one of the slots the request paid
        for.  The line that closes the ceiling must be the fifth SCENE, never one of the blanks in between - and the
        chunked reader and the whole-answer reader must still agree about which markers those were."""
        blank, wide = "[[IMAGE:]]", "[[IMAGE:   ]]"
        third, fourth, fifth = "[[IMAGE: a third scene]]", "[[IMAGE: a fourth]]", "[[IMAGE: a fifth scene]]"
        answer = "\n".join([f"one {MARK}", blank, f"two {images_api.MARKER_HEAD} {TWO}]]", wide,
                            f"three {third}", fourth, blank, f"four {fifth}"])
        shown, prompts = read_all(answer, 4)
        self.assertEqual(prompts, [ONE, TWO, "a third scene", "a fourth"])
        self.assertNotIn("a fifth scene", shown)                        # the ceiling drew the line, not the blanks
        self.assertNotIn("[[IMAGE", shown)
        self.assertNotIn("]]", shown)
        for word in ("one", "two", "three", "four"):
            self.assertIn(word, shown)                                  # and every chapter of the story is intact
        self.assertEqual(shown, answer.replace(MARK, "").replace(f"{images_api.MARKER_HEAD} {TWO}]]", "")
                           .replace(third, "").replace(fourth, "").replace(fifth, "")
                           .replace(blank, "").replace(wide, ""))
        reader = images_api.InlineMarkers(4)
        reader.feed(answer)
        self.assertEqual(reader.found, 5)                               # five scenes named: three blanks cost nothing
        whole, whole_prompts = images_api.split_inline_markers(answer, 4)
        self.assertEqual((whole, whole_prompts), (shown, prompts))

    def test_a_ceiling_of_one_still_lets_the_first_scene_past_its_blanks(self):
        """The old single-picture turn, now with blanks in front of it: one scene, the first one that spoke."""
        shown, prompts = read_all("[[IMAGE:]] [[IMAGE:   ]] " + MARK + " and the rest", 1)
        self.assertEqual(prompts, [ONE])
        self.assertEqual(shown, "  " + " and the rest")

    def test_a_marker_inside_a_marker_takes_the_first_closing_brackets(self):
        shown, prompts = read_all("[[IMAGE: [[IMAGE: a fox]]")
        self.assertEqual(prompts, ["[[IMAGE: a fox"])                  # no nesting contract; nothing is lost
        self.assertEqual(shown, "")

    def test_the_prompt_is_one_line_and_capped_like_every_other_prompt_of_an_answer(self):
        self.assertEqual(images_api.marker_prompt("  a   fox,\n\tunder\tthe rain  \n"), "a fox, under the rain")
        self.assertEqual(len(images_api.marker_prompt("x" * 9000)), images_api.ANSWER_CAP)
        self.assertEqual(images_api.marker_prompt(None), "")
        self.assertEqual(images_api.marker_prompt(""), "")

    def test_the_whole_answer_at_once_is_the_same_reader(self):
        """A reply that was not streamed (stream: false) goes through the same code, so the words and the prompts it
        produces cannot drift apart from the streamed ones."""
        answer = f"part one {MARK} part two {images_api.MARKER_HEAD} {TWO}]] part three"
        clean, prompts = images_api.split_inline_markers(answer, 4)
        self.assertEqual(prompts, [ONE, TWO])
        self.assertEqual(clean, answer.replace(MARK, "").replace(f"{images_api.MARKER_HEAD} {TWO}]]", ""))
        streamed, found = read_all(answer, 4)
        self.assertEqual((streamed, found), (clean, prompts))
        for limit in (1, 2, 8):
            with self.subTest(limit=limit):
                whole, whole_prompts = images_api.split_inline_markers(answer, limit)
                chunks, chunk_prompts = "", []
                reader = images_api.InlineMarkers(limit)
                for at in range(0, len(answer), 3):
                    piece, got = reader.feed(answer[at:at + 3])
                    chunks += piece
                    chunk_prompts += got
                tail, _ = reader.flush()
                self.assertEqual((chunks + tail, chunk_prompts), (whole, whole_prompts))


class WhatTheModelIsTold(unittest.TestCase):
    """The system line: unchanged for every turn that did not raise its ceiling, and free of any model's answers."""

    def test_a_turn_that_asked_for_one_picture_hears_exactly_what_it_always_heard(self):
        for req in ({"auto_image": True}, {"auto_image": True, "image_options": {}},
                    {"auto_image": True, "image_options": {"max_images": 1}},
                    {"auto_image": True, "image_options": {"max_images": 4.5}},
                    {"auto_image": True, "image_options": {"max_images": "eight"}}):
            with self.subTest(req=req):
                self.assertEqual(auto_image_line(req), AUTO_IMAGE_HINT)
                out = auto_image_hint([{"role": "user", "content": "write me a story"}], req, True)
                self.assertEqual(out[0], {"role": "system", "content": AUTO_IMAGE_HINT})
                self.assertEqual(out[1]["role"], "user")

    def test_a_request_that_never_knew_the_switch_hears_nothing_new(self):
        """A request from before auto_image existed must be prepared byte for byte as it always was: no line about
        pictures at all, and the very list it was handed - not a copy of it."""
        for req in ({}, {"auto_image": False}, {"auto_image": False, "image_options": {"max_images": 4}}):
            with self.subTest(req=req):
                messages = [{"role": "user", "content": "write me a story"}]
                self.assertIs(auto_image_hint(messages, req, True), messages)

    def test_a_turn_that_raised_its_ceiling_hears_the_marker_contract_too(self):
        line = auto_image_line({"auto_image": True, "image_options": {"max_images": 4}})
        self.assertTrue(line.startswith(AUTO_IMAGE_HINT))              # the old words are never taken away
        extra = line[len(AUTO_IMAGE_HINT):]
        for phrase in ("[[IMAGE:", "at most 4 marker lines", "alone on its own line", "long piece of writing"):
            self.assertIn(phrase, extra)
        self.assertIn("{max_images}", INLINE_IMAGE_HINT)               # the ceiling travels as the number, not as a brace
        self.assertNotIn("{", extra.replace("{max_images}", ""))

    def test_the_marker_contract_names_no_model_and_no_fixed_answer(self):
        """The hint is a contract, not a hint sheet: no architecture, no checkpoint, no numbers an adapter could copy."""
        for word in ("SDXL", "sdxl", "Stable Diffusion", "Qwen", "scaled_linear", "beta", "0.00085", "1024",
                     "cosplay"):
            self.assertNotIn(word, INLINE_IMAGE_HINT)

    def test_a_turn_that_cannot_draw_is_left_out_of_the_conversation_entirely(self):
        messages = [{"role": "user", "content": "hi"}]
        req = {"auto_image": True, "image_options": {"max_images": 6}}
        self.assertEqual(auto_image_hint(messages, req, False), messages)   # drawing: False changes nothing

    def test_the_marker_is_the_only_one_the_server_would_read(self):
        """The reader looks for MARKER_HEAD, and the hint teaches that same string - a contract that drifts between
        the two would mean a model that marks its scenes and a server that never sees them."""
        self.assertIn(images_api.MARKER_HEAD, INLINE_IMAGE_HINT)
        self.assertIn(images_api.MARKER_TAIL, INLINE_IMAGE_HINT.replace("]]", "]]"))


class TurnWithNoPicturesAtAll(unittest.TestCase):
    def test_inline_results_of_no_turn_is_empty(self):
        self.assertEqual(inline_results(None), [])
