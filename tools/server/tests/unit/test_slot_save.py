import pytest
from utils import *
import base64
import requests
import struct

# sequence state file: magic(4) version(4) payload_size(4), then payload_size llama_token words
STATE_FILE_HEADER_SIZE = 12

# session dumps are written as llama-session-<modeltag>-<sid>.bin, where the 8-char model
# tag namespaces the file per model (router mode). The tag is unknown here, so a dump is
# identified by its stable prefix and its -<sid>.bin suffix.
SESSION_PREFIX = "llama-session-"
SESSION_SUFFIX = ".bin"
SESSION_TAG_LEN = 8


def session_dumps(server):
    return [n for n in os.listdir(server.slot_save_path)
            if n.startswith(SESSION_PREFIX) and n.endswith(SESSION_SUFFIX)]


def session_dump_sid(name):
    rest = name[len(SESSION_PREFIX):-len(SESSION_SUFFIX)]  # <modeltag>-<sid>
    return rest[SESSION_TAG_LEN + 1:]                      # strip <modeltag>-


def session_dump(server, sid):
    for name in session_dumps(server):
        if session_dump_sid(name) == sid:
            return os.path.join(server.slot_save_path, name)
    return None

server = ServerPreset.tinyllama2()
server_noflag = ServerPreset.tinyllama2()

@pytest.fixture(autouse=True)
def create_server(tmp_path):
    global server, server_noflag
    server = ServerPreset.tinyllama2()
    server.slot_save_path = str(tmp_path)
    server.temperature = 0.0
    server.session_id_headers = "x-session-id,session_id"

    # same server without the --slot-save-sessions flag
    server_noflag = ServerPreset.tinyllama2()
    server_noflag.slot_save_path = str(tmp_path)
    server_noflag.temperature = 0.0


def test_slot_save_restore():
    global server
    server.start()

    # First prompt in slot 1 should be fully processed
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France?",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert match_regex("(Whiskers|Flana)+", res.body["content"])
    assert res.body["timings"]["prompt_n"] == 21  # all tokens are processed

    # Save state of slot 1
    res = server.make_request("POST", "/slots/1?action=save", data={
        "filename": "slot1.bin",
    })
    assert res.status_code == 200
    assert res.body["n_saved"] == 84
    slot_file = os.path.join(server.slot_save_path, "slot1.bin")
    assert res.body["n_written"] == os.path.getsize(slot_file)

    # Since we have cache, this should only process the last tokens
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of Germany?",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert match_regex("(Jack|said)+", res.body["content"])
    assert res.body["timings"]["prompt_n"] == 6  # only different part is processed

    # Loading the saved cache into slot 0
    res = server.make_request("POST", "/slots/0?action=restore", data={
        "filename": "slot1.bin",
    })
    assert res.status_code == 200
    assert res.body["n_restored"] == 84
    assert res.body["n_read"] == os.path.getsize(slot_file)

    # Since we have cache, slot 0 should only process the last tokens
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of Germany?",
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert match_regex("(Jack|said)+", res.body["content"])
    assert res.body["timings"]["prompt_n"] == 6  # only different part is processed

    # For verification that slot 1 was not corrupted during slot 0 load, same thing should work
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of Germany?",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert match_regex("(Jack|said)+", res.body["content"])
    assert res.body["timings"]["prompt_n"] == 1


def test_slot_restore_legacy_token_list():
    global server
    server.start()

    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France?",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/1?action=save", data={
        "filename": "slot_legacy.bin",
    })
    assert res.status_code == 200
    assert res.body["n_saved"] == 84

    # rewrite the token payload into a plain token list, as written by servers that predate the packed server_tokens format
    path = os.path.join(server.slot_save_path, "slot_legacy.bin")
    with open(path, "rb") as f:
        data = bytearray(f.read())

    # the payload written by this server starts with a packed header: LLAMA_TOKEN_NULL(4) version(4) n_tokens(4)
    packed_header_size = 12

    payload_size = struct.unpack_from("=I", data, STATE_FILE_HEADER_SIZE - 4)[0]
    payload_end = STATE_FILE_HEADER_SIZE + payload_size * 4
    n_tokens = struct.unpack_from("=I", data, STATE_FILE_HEADER_SIZE + 8)[0]
    assert n_tokens == 84

    tokens_start = STATE_FILE_HEADER_SIZE + packed_header_size
    data = data[:STATE_FILE_HEADER_SIZE] + data[tokens_start:tokens_start + n_tokens * 4] + data[payload_end:]
    struct.pack_into("=I", data, STATE_FILE_HEADER_SIZE - 4, n_tokens)

    with open(path, "wb") as f:
        f.write(data)

    # the plain token list must restore, and the restored KV must be reusable
    res = server.make_request("POST", "/slots/0?action=restore", data={
        "filename": "slot_legacy.bin",
    })
    assert res.status_code == 200
    assert res.body["n_restored"] == 84

    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of Germany?",
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert res.body["timings"]["prompt_n"] == 6  # only the different part is processed


# the slot file carries the live draft state: a restored slot drafts like a slot that was never saved
def test_slot_restore_draft_state():
    global server
    server.model_draft_hf_repo = server.model_hf_repo
    server.spec_type = "draft-simple"
    server.start()

    prompt = "What is the capital of France?"
    turn = {}
    for id_slot in [0, 1]:
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt,
            "n_predict": 16,
            "id_slot": id_slot,
            "cache_prompt": True,
        })
        assert res.status_code == 200
        turn[id_slot] = res.body["content"]
    assert turn[0] == turn[1]

    res = server.make_request("POST", "/slots/0?action=save", data={
        "filename": "draft_slot0.bin",
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/0?action=erase")
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/0?action=restore", data={
        "filename": "draft_slot0.bin",
    })
    assert res.status_code == 200

    timings = {}
    for id_slot in [0, 1]:
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt + turn[id_slot] + " And",
            "n_predict": 32,
            "id_slot": id_slot,
            "cache_prompt": True,
        })
        assert res.status_code == 200
        timings[id_slot] = res.body["timings"]

    assert timings[0]["prompt_n"] == timings[1]["prompt_n"]
    assert timings[0]["draft_n_accepted"] > 0
    assert timings[0]["draft_n"]          == timings[1]["draft_n"]
    assert timings[0]["draft_n_accepted"] == timings[1]["draft_n_accepted"]


def test_slot_erase():
    global server
    server.start()

    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France?",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert match_regex("(Whiskers|Flana)+", res.body["content"])
    assert res.body["timings"]["prompt_n"] == 21  # all tokens are processed

    # erase slot 1
    res = server.make_request("POST", "/slots/1?action=erase")
    assert res.status_code == 200

    # re-run the same prompt, it should process all tokens again
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France?",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert match_regex("(Whiskers|Flana)+", res.body["content"])
    assert res.body["timings"]["prompt_n"] == 21  # all tokens are processed


#
# Multimodal server (mmproj loaded) slot save/restore.
#
# A pure-text slot on a multimodal server and a slot containing images must both support save/restore.
# Erase remains gated on the slot's content.
#

IMG_URL_CAT = "https://huggingface.co/ggml-org-dev/tinygemma3-GGUF/resolve/main/test/91_cat.png"
IMG_URL_TRUCK = "https://huggingface.co/ggml-org-dev/tinygemma3-GGUF/resolve/main/test/11_truck.png"


def _get_img_base64(url: str) -> str:
    response = requests.get(url)
    response.raise_for_status()  # Raise an exception for bad status codes
    return base64.b64encode(response.content).decode("utf-8")


@pytest.fixture
def mmproj_server():
    # tinygemma3 is a small multimodal model: the mmproj is provided by the HF registry API and auto-downloaded on first run.
    os.environ['LLAMA_MEDIA_MARKER'] = '<__media__>'
    mm_server = ServerPreset.tinygemma3()
    mm_server.slot_save_path = "./tmp"
    mm_server.temperature = 0.0
    return mm_server


def test_slot_save_restore_text_only_on_multimodal(mmproj_server):
    server = mmproj_server
    server.start()

    # A pure-text prompt processed on slot 1 of a multimodal server.
    res = server.make_request("POST", "/completion", data={
        "prompt": "The quick brown fox jumps over the lazy dog.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    prompt_n = res.body["timings"]["prompt_n"]
    assert prompt_n > 0  # all tokens are processed

    # Saving a pure-text slot must succeed even though an mmproj is loaded.
    res = server.make_request("POST", "/slots/1?action=save", data={
        "filename": "mm_slot1.bin",
    })
    assert res.status_code == 200
    n_saved = res.body["n_saved"]
    assert n_saved > 0  # the slot KV (prompt + generated tokens) was written

    # Restore the saved state into slot 0; it must round-trip exactly.
    res = server.make_request("POST", "/slots/0?action=restore", data={
        "filename": "mm_slot1.bin",
    })
    assert res.status_code == 200
    assert res.body["n_restored"] == n_saved

    # Prefix reuse is not checked with the default SWA cache.
    res = server.make_request("POST", "/completion", data={
        "prompt": "The quick brown fox jumps over the lazy dog.",
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200


def test_slot_save_restore_with_image(mmproj_server):
    server = mmproj_server
    # Use the full SWA cache so the restored image prefix can be reused.
    server.swa_full = True
    server.start()

    prompt_cat = {
        "prompt_string": "What is this: <__media__>\n",
        "multimodal_data": [_get_img_base64(IMG_URL_CAT)],
    }
    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 1,
        "cache_prompt": True,
        "prompt": prompt_cat,
    })
    assert res.status_code == 200
    content_cat = res.body["content"]
    prompt_n_full = res.body["timings"]["prompt_n"]
    assert res.body["timings"]["cache_n"] == 0
    assert prompt_n_full > 32  # text plus image tokens are all processed

    res = server.make_request("POST", "/slots/1?action=save", data={
        "filename": "mm_slot_image.bin",
    })
    assert res.status_code == 200
    n_saved = res.body["n_saved"]
    n_written = res.body["n_written"]
    assert n_saved > 0
    assert n_written > 0

    res = server.make_request("POST", "/slots/1?action=erase")
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/0?action=restore", data={
        "filename": "mm_slot_image.bin",
    })
    assert res.status_code == 200
    assert res.body["n_restored"] == n_saved
    assert res.body["n_read"] == n_written

    # a different image must not reuse the restored image tokens; only the text prefix before the image is common
    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 0,
        "cache_prompt": True,
        "prompt": {
            "prompt_string": "What is this: <__media__>\n",
            "multimodal_data": [_get_img_base64(IMG_URL_TRUCK)],
        },
    })
    assert res.status_code == 200
    cache_n = res.body["timings"]["cache_n"]
    assert cache_n < 16
    assert res.body["timings"]["prompt_n"] == prompt_n_full - cache_n

    # restore again and resend the same image: the image tokens must be reused and greedy sampling must reproduce the original content
    res = server.make_request("POST", "/slots/0?action=restore", data={
        "filename": "mm_slot_image.bin",
    })
    assert res.status_code == 200
    assert res.body["n_restored"] == n_saved

    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 0,
        "cache_prompt": True,
        "prompt": prompt_cat,
    })
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] == prompt_n_full - 1
    assert res.body["timings"]["prompt_n"] == 1
    assert res.body["content"] == content_cat


def test_slot_save_restore_with_two_images(mmproj_server):
    server = mmproj_server
    server.swa_full = True
    server.n_ctx = 2048  # two images need more than the default 512 per slot
    server.start()

    prompt = {
        "prompt_string": "A: <__media__> B: <__media__>\n",
        "multimodal_data": [_get_img_base64(IMG_URL_CAT), _get_img_base64(IMG_URL_TRUCK)],
    }
    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 1,
        "cache_prompt": True,
        "prompt": prompt,
    })
    assert res.status_code == 200
    prompt_n_full = res.body["timings"]["prompt_n"]
    assert prompt_n_full > 64

    res = server.make_request("POST", "/slots/1?action=save", data={
        "filename": "mm_slot_two_images.bin",
    })
    assert res.status_code == 200
    n_saved = res.body["n_saved"]

    res = server.make_request("POST", "/slots/0?action=restore", data={
        "filename": "mm_slot_two_images.bin",
    })
    assert res.status_code == 200
    assert res.body["n_restored"] == n_saved

    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 0,
        "cache_prompt": True,
        "prompt": prompt,
    })
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] == prompt_n_full - 1
    assert res.body["timings"]["prompt_n"] == 1
    content = res.body["content"]

    res = server.make_request("POST", "/slots/1?action=restore", data={
        "filename": "mm_slot_two_images.bin",
    })
    assert res.status_code == 200
    assert res.body["n_restored"] == n_saved

    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 0,
        "cache_prompt": True,
        "prompt": prompt,
    })
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] == prompt_n_full - 1
    assert res.body["timings"]["prompt_n"] == 1
    content = res.body["content"]

    assert res.body["content"] == content


def test_slot_save_restore_with_image_across_restart(mmproj_server):
    server = mmproj_server
    server.swa_full = True
    server.start()

    prompt_cat = {
        "prompt_string": "What is this: <__media__>\n",
        "multimodal_data": [_get_img_base64(IMG_URL_CAT)],
    }
    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 0,
        "cache_prompt": True,
        "prompt": prompt_cat,
    })
    assert res.status_code == 200
    content = res.body["content"]
    prompt_n_full = res.body["timings"]["prompt_n"]

    res = server.make_request("POST", "/slots/0?action=save", data={
        "filename": "mm_slot_restart.bin",
    })
    assert res.status_code == 200
    n_saved = res.body["n_saved"]

    # restart the server with the same model and mmproj: the saved file must restore in the new process and the image KV must be reused
    server.stop()
    server.start()

    res = server.make_request("POST", "/slots/0?action=restore", data={
        "filename": "mm_slot_restart.bin",
    })
    assert res.status_code == 200
    assert res.body["n_restored"] == n_saved

    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 0,
        "cache_prompt": True,
        "prompt": prompt_cat,
    })
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] == prompt_n_full - 1
    assert res.body["timings"]["prompt_n"] == 1
    assert res.body["content"] == content


def test_slot_save_restore_image_payload_larger_than_context(mmproj_server):
    server = mmproj_server
    server.swa_full = True
    server.start()

    # the slot context, as the server computed it (n_ctx split across the slots)
    res = server.make_request("GET", "/props")
    assert res.status_code == 200
    n_ctx_slot = res.body["default_generation_settings"]["n_ctx"]

    # a filler token, used to grow the prompt up to the slot context
    res = server.make_request("POST", "/tokenize", data={"content": " hello" * 8})
    assert res.status_code == 200
    assert len(res.body["tokens"]) == 8

    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 0,
        "cache_prompt": True,
        "prompt": {
            "prompt_string": "What is this: <__media__>\n",
            "multimodal_data": [_get_img_base64(IMG_URL_CAT)],
        },
    })
    assert res.status_code == 200

    prompt_cat = {
        "prompt_string": "What is this: <__media__>\n" + " hello" * (n_ctx_slot - res.body["timings"]["prompt_n"] - 8),
        "multimodal_data": [_get_img_base64(IMG_URL_CAT)],
    }
    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 0,
        "cache_prompt": True,
        "prompt": prompt_cat,
    })
    assert res.status_code == 200
    prompt_n_full = res.body["timings"]["cache_n"] + res.body["timings"]["prompt_n"]

    res = server.make_request("POST", "/slots/0?action=save", data={
        "filename": "mm_slot_large_payload.bin",
    })
    assert res.status_code == 200

    path = os.path.join(server.slot_save_path, "mm_slot_large_payload.bin")
    with open(path, "rb") as f:
        data = bytearray(f.read())
    payload_size = struct.unpack_from("=I", data, STATE_FILE_HEADER_SIZE - 4)[0]
    assert payload_size > n_ctx_slot  # the scenario under test: the payload does not fit in n_ctx

    # drop the image from the slot, then restore it from the file
    res = server.make_request("POST", "/completion", data={
        "prompt": "The quick brown fox",
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/0?action=restore", data={
        "filename": "mm_slot_large_payload.bin",
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 0,
        "cache_prompt": True,
        "prompt": prompt_cat,
    })
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] == prompt_n_full - 1
    assert res.body["timings"]["prompt_n"] == 1


def test_slot_restore_media_file_without_mmproj(mmproj_server):
    server = mmproj_server
    server.start()

    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 0,
        "cache_prompt": True,
        "prompt": {
            "prompt_string": "What is this: <__media__>\n",
            "multimodal_data": [_get_img_base64(IMG_URL_CAT)],
        },
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/0?action=save", data={
        "filename": "mm_slot_no_mmproj.bin",
    })
    assert res.status_code == 200

    # restart the same model without the mmproj: restoring the media file must fail gracefully and leave the slot usable
    server.stop()
    server.no_mmproj = True
    server.start()

    res = server.make_request("POST", "/slots/0?action=restore", data={
        "filename": "mm_slot_no_mmproj.bin",
    })
    assert res.status_code == 400
    assert "Cannot restore media tokens without an mmproj" in res.body["error"]["message"]

    # A failed restore must leave the slot empty and usable.
    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 1,
        "cache_prompt": True,
        "prompt": "The quick brown fox",
    })
    assert res.status_code == 200
    content = res.body["content"]

    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 0,
        "cache_prompt": True,
        "prompt": "The quick brown fox",
    })
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] == 0
    assert res.body["content"] == content


@pytest.fixture
def swa_server():
    swa = ServerPreset.tinygemma3()
    swa.slot_save_path = "./tmp"
    swa.temperature = 0.0
    swa.cache_ram = 0
    # Keep the first prompt checkpoint before the divergence point.
    swa.n_ubatch = 32
    return swa


# the non-ASCII name checks that the appendix lands in the same file as the llama state on Windows
@pytest.mark.parametrize("filename", ["ckpt_slot1.bin", "ckpt_slot1_é.bin"])
def test_slot_restore_preserves_context_checkpoints(swa_server, filename):
    server = swa_server
    server.start()

    base = "The quick brown fox jumps over the lazy dog. " * 20

    res = server.make_request("POST", "/completion", data={
        "prompt": base + "The first ending of this story is a happy one.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    n_full = res.body["timings"]["prompt_n"]

    res = server.make_request("POST", "/completion", data={
        "prompt": base + "But the second ending was different and sad.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    n_live = res.body["timings"]["prompt_n"]
    assert n_live < n_full

    res = server.make_request("POST", "/slots/1?action=erase")
    assert res.status_code == 200

    res = server.make_request("POST", "/completion", data={
        "prompt": base + "The first ending of this story is a happy one.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/1?action=save", data={
        "filename": filename,
    })
    assert res.status_code == 200
    assert res.body["n_saved"] > 0
    ckpt_file = os.path.join(server.slot_save_path, filename)
    assert res.body["n_written"] == os.path.getsize(ckpt_file)

    res = server.make_request("POST", "/completion", data={
        "prompt": "Unrelated text with no common prefix occupies the slot now.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/1?action=restore", data={
        "filename": filename,
    })
    assert res.status_code == 200
    assert res.body["n_read"] == os.path.getsize(ckpt_file)

    res = server.make_request("POST", "/completion", data={
        "prompt": base + "But the second ending was different and sad.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert res.body["timings"]["prompt_n"] == n_live


# checkpoint appendix: magic(4) version(4) count(4), then per checkpoint
# n_tokens(8) pos_min(4) pos_max(4) and three blobs (target, draft, speculative), each size(8) + data
def parse_ckpt_appendix(data):
    off = data.find(struct.pack("<II", 0x504b4353, 1))
    assert off > 0
    count = struct.unpack_from("<I", data, off + 8)[0]
    ckpts = []
    pos = off + 12
    for _ in range(count):
        start = pos
        pos += 16
        blobs = []
        for _ in range(3):
            n = struct.unpack_from("<Q", data, pos)[0]
            blobs.append(pos + 8)
            pos += 8 + n
        ckpts.append((start, pos, blobs[0]))
    assert pos == len(data)
    return off, ckpts


# a damaged appendix must be ignored, or its checkpoints dropped when they fail to load, without aborting the server
@pytest.mark.parametrize("damage", ["oversized_blob", "empty_target", "corrupt_state", "many_checkpoints"])
def test_slot_restore_damaged_checkpoint_appendix(swa_server, damage):
    server = swa_server
    server.start()

    base = "The quick brown fox jumps over the lazy dog. " * 20

    res = server.make_request("POST", "/completion", data={
        "prompt": base + "The first ending of this story is a happy one.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/completion", data={
        "prompt": base + "But the second ending was different and sad.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    n_live = res.body["timings"]["prompt_n"]

    res = server.make_request("POST", "/slots/1?action=erase")
    assert res.status_code == 200

    res = server.make_request("POST", "/completion", data={
        "prompt": base + "The first ending of this story is a happy one.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/1?action=save", data={
        "filename": "ckpt_damaged.bin",
    })
    assert res.status_code == 200

    path = os.path.join(server.slot_save_path, "ckpt_damaged.bin")
    with open(path, "rb") as f:
        data = bytearray(f.read())
    off, ckpts = parse_ckpt_appendix(data)

    if damage == "oversized_blob":
        # the first target blob declares a size that cannot be allocated, it must be rejected before allocating
        data = data[:ckpts[0][0] + 16] + struct.pack("<Q", 1 << 62)
    elif damage == "empty_target":
        # the target blobs are removed and their size set to 0, a valid save never writes an empty target state
        for start, end, tgt in reversed(ckpts):
            size = struct.unpack_from("<Q", data, tgt - 8)[0]
            data = data[:tgt - 8] + struct.pack("<Q", 0) + data[tgt + size:]
    elif damage == "corrupt_state":
        # the sizes are intact, but the target states do not load
        for _, _, tgt in ckpts:
            struct.pack_into("<I", data, tgt, 0xdeadbeef)
    else:
        # more than 1024 entries: one-byte fillers that never match go first, the real checkpoints stay last
        filler = struct.pack("<qiiQBQQ", 0, 0, 1 << 30, 1, 0, 0, 0)
        data = data[:off + 12] + filler * (1025 - len(ckpts)) + data[off + 12:]
        struct.pack_into("<I", data, off + 8, 1025)

    with open(path, "wb") as f:
        f.write(data)

    res = server.make_request("POST", "/slots/1?action=restore", data={
        "filename": "ckpt_damaged.bin",
    })
    assert res.status_code == 200
    if damage in ("oversized_blob", "empty_target"):
        assert res.body["n_read"] == off

    res = server.make_request("POST", "/completion", data={
        "prompt": base + "But the second ending was different and sad.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    if damage == "many_checkpoints":
        assert res.body["timings"]["prompt_n"] == n_live
    else:
        assert res.body["timings"]["prompt_n"] > n_live


# the draft blobs of the checkpoint appendix are not covered by the main payload checks,
# so restoring into a server with another draft KV cache type must not abort
@pytest.mark.parametrize("ctkd_restore", ["f16", "q8_0"])
def test_slot_restore_checkpoints_draft_kv_type_change(swa_server, ctkd_restore):
    server = swa_server
    server.model_draft_hf_repo = "ggml-org-dev/tinygemma3-GGUF:Q8_0"  # same file as the target, already in the HF cache
    server.spec_type = "draft-simple"
    server.ctkd = "f16"
    server.start()

    base = "The quick brown fox jumps over the lazy dog. " * 20

    res = server.make_request("POST", "/completion", data={
        "prompt": base + "The first ending of this story is a happy one.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/completion", data={
        "prompt": base + "But the second ending was different and sad.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    n_live = res.body["timings"]["prompt_n"]

    res = server.make_request("POST", "/slots/1?action=erase")
    assert res.status_code == 200

    res = server.make_request("POST", "/completion", data={
        "prompt": base + "The first ending of this story is a happy one.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/1?action=save", data={
        "filename": "ckpt_draft_slot1.bin",
    })
    assert res.status_code == 200

    server.stop()
    server.ctkd = ctkd_restore
    server.start()

    res = server.make_request("POST", "/slots/1?action=restore", data={
        "filename": "ckpt_draft_slot1.bin",
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/completion", data={
        "prompt": base + "But the second ending was different and sad.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert res.body["timings"]["prompt_n"] == n_live


# a SWA window smaller than the prompt, so a saved state holds only the cells inside the window
@pytest.fixture
def swa_window_server(tmp_path):
    swa = ServerPreset.tinygemma3()
    swa.override_kv = "gemma3.attention.sliding_window=int:64"
    swa.slot_save_path = str(tmp_path)
    swa.temperature = 0.0
    swa.n_predict = 8
    return swa


SWA_PROMPT = "The quick brown fox jumps over the lazy dog. " * 30


def tokenize(server, text):
    res = server.make_request("POST", "/tokenize", data={"content": text})
    assert res.status_code == 200
    return res.body["tokens"]


# the first turn and the exact token continuation of it, so the next turn extends the saved state
def swa_turns(server, id_slot):
    res = server.make_request("POST", "/completion", data={
        "prompt": tokenize(server, SWA_PROMPT),
        "id_slot": id_slot,
        "cache_prompt": True,
        "return_tokens": True,
    })
    assert res.status_code == 200
    return tokenize(server, SWA_PROMPT) + res.body["tokens"] + tokenize(server, " The end.")


def swa_next(server, id_slot, prompt):
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": id_slot,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    return res.body["timings"]


# a restored SWA state holds the window the next token needs, so it is reused as is
def test_slot_restore_swa_window(swa_window_server):
    server = swa_window_server
    server.cache_ram = 0
    server.start()

    prompt = {id_slot: swa_turns(server, id_slot) for id_slot in [0, 1]}
    assert prompt[0] == prompt[1]

    res = server.make_request("POST", "/slots/0?action=save", data={"filename": "swa_slot0.bin"})
    assert res.status_code == 200
    res = server.make_request("POST", "/slots/0?action=erase")
    assert res.status_code == 200
    res = server.make_request("POST", "/slots/0?action=restore", data={"filename": "swa_slot0.bin"})
    assert res.status_code == 200

    timings = {id_slot: swa_next(server, id_slot, prompt[id_slot]) for id_slot in [0, 1]}

    assert timings[0]["cache_n"]  == timings[1]["cache_n"]
    assert timings[0]["prompt_n"] == timings[1]["prompt_n"]


# a SWA state loaded back from the RAM prompt cache is reused as is
def test_prompt_cache_swa_window(swa_window_server):
    server = swa_window_server
    server.n_slots = 1

    def run(other_prompt_first):
        server.start()
        prompt = swa_turns(server, 0)
        if other_prompt_first:
            res = server.make_request("POST", "/completion", data={"prompt": "Once upon a time " * 60, "cache_prompt": True})
            assert res.status_code == 200
        timings = swa_next(server, 0, prompt)
        server.stop()
        return timings

    direct = run(False)
    cached = run(True)

    assert cached["cache_n"]  == direct["cache_n"]
    assert cached["prompt_n"] == direct["prompt_n"]


#
# Session-keyed automatic save/restore.
#
# A session id in the request (body field or affinity headers) makes the server
# persist the evicted session's KV state to slot_save_path and restore it on the
# next request for the same session, without explicit save/restore calls.
#


def test_session_autosave_restore():
    global server
    server.server_slots = True
    server.start()

    prompt_a = "What is the capital of France?"

    # session a, fresh slot
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_a,
        "session_id": "a",
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert res.body["session_id"] == "a"
    prompt_n_a = res.body["timings"]["prompt_n"]
    assert prompt_n_a > 0
    slot_id_a = res.body["id_slot"]

    # session c pinned to the same slot evicts session a to disk
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of Germany?",
        "session_id": "c",
        "id_slot": slot_id_a,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    # session a again: its state must be restored from disk, full reuse
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_a,
        "session_id": "a",
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert res.body["session_id"] == "a"
    assert res.body["timings"]["prompt_n"] == 1
    assert res.body["timings"]["cache_n"] == prompt_n_a - 1

    # the evicted session file is on disk, named from the session id (model-tagged)
    assert [session_dump_sid(f) for f in session_dumps(server)] == ["a"]

    # the sessions are visible per slot
    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    sessions = {s["session_id"] for s in res.body}
    assert "a" in sessions and "c" in sessions


def test_session_autosave_restore_headers():
    global server
    server.start()

    prompt_a = "What is the capital of France?"

    # session id delivered via the affinity headers instead of the body
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_a,
        "cache_prompt": True,
    }, headers={"x-session-id": "a"})
    assert res.status_code == 200
    assert res.body["session_id"] == "a"
    prompt_n_a = res.body["timings"]["prompt_n"]
    slot_id_a = res.body["id_slot"]

    # another session evicts it to disk
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of Germany?",
        "id_slot": slot_id_a,
        "cache_prompt": True,
    }, headers={"x-session-id": "c"})
    assert res.status_code == 200

    # the session is restored from disk on the next request
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_a,
        "cache_prompt": True,
    }, headers={"session_id": "a"})
    assert res.status_code == 200
    assert res.body["session_id"] == "a"
    assert res.body["timings"]["prompt_n"] == 1
    assert res.body["timings"]["cache_n"] == prompt_n_a - 1


def test_session_id_conflict():
    global server
    server.start()

    # body and header disagree: the request must be rejected
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France?",
        "session_id": "a",
    }, headers={"x-session-id": "b"})
    assert res.status_code == 400
    assert "do not match" in res.body["error"]["message"]


def test_session_id_invalid_chars():
    global server
    server.start()

    # a session id that is invalid as a file name must be rejected
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France?",
        "session_id": "a/b",
    })
    assert res.status_code == 400
    assert "session_id" in res.body["error"]["message"]


def test_session_autosave_across_restart():
    global server
    server.start()

    prompt_a = "What is the capital of France?"

    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_a,
        "session_id": "a",
        "cache_prompt": True,
    })
    assert res.status_code == 200
    prompt_n_a = res.body["timings"]["prompt_n"]
    slot_id_a = res.body["id_slot"]

    # evict session a to disk
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of Germany?",
        "session_id": "c",
        "id_slot": slot_id_a,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    # the file must survive the restart and restore in the new process
    server.stop()
    server.start()

    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_a,
        "session_id": "a",
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert res.body["timings"]["prompt_n"] == 1
    assert res.body["timings"]["cache_n"] == prompt_n_a - 1


@pytest.mark.skipif(sys.platform == "win32", reason="TerminateProcess does not run the shutdown path on Windows")
def test_session_autosave_on_shutdown():
    global server
    server.start()

    prompt_a = "What is the capital of France?"

    # session a is never evicted, so it has no file on disk yet
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_a,
        "session_id": "a",
        "cache_prompt": True,
    })
    assert res.status_code == 200
    prompt_n_a = res.body["timings"]["prompt_n"]
    assert not any(f.endswith(".bin") for f in os.listdir(server.slot_save_path))

    # on shutdown the in-memory session state must be flushed to disk
    server.stop()
    assert [session_dump_sid(f) for f in session_dumps(server)] == ["a"]

    # in the new process the session must restore from that file
    server.start()

    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_a,
        "session_id": "a",
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert res.body["timings"]["prompt_n"] == 1
    assert res.body["timings"]["cache_n"] == prompt_n_a - 1


def test_session_autosave_on_sleep():
    global server
    server.sleep_idle_seconds = 1
    server.start()

    prompt_a = "What is the capital of France?"

    # session a is never evicted, so it has no file on disk yet
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_a,
        "session_id": "a",
        "cache_prompt": True,
    })
    assert res.status_code == 200
    prompt_n_a = res.body["timings"]["prompt_n"]
    assert not any(f.endswith(".bin") for f in os.listdir(server.slot_save_path))

    # after the idle timeout the server sleeps, which must flush the session to disk
    # do not send requests while waiting, they reset the idle timer
    deadline = time.time() + 15.0
    while time.time() < deadline:
        time.sleep(2.0)
        res = server.make_request("GET", "/props")
        if res.body.get("is_sleeping"):
            break
    else:
        pytest.fail("server did not go to sleep")

    assert [session_dump_sid(f) for f in session_dumps(server)] == ["a"]

    # in the new process the session must restore from that file
    server.stop()
    server.start()

    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_a,
        "session_id": "a",
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert res.body["timings"]["prompt_n"] == 1
    assert res.body["timings"]["cache_n"] == prompt_n_a - 1


def test_session_without_save_path():
    global server

    # a server with sessions enabled but no slot_save_path: session ids still
    # pin slots in memory, but evicted sessions cannot be restored
    srv = ServerPreset.tinyllama2()
    srv.temperature = 0.0
    srv.session_id_headers = "x-session-id,session_id"
    srv.start()
    server = srv

    prompt_a = "What is the capital of France?"

    res = srv.make_request("POST", "/completion", data={
        "prompt": prompt_a,
        "session_id": "a",
        "cache_prompt": True,
    })
    assert res.status_code == 200
    prompt_n_a = res.body["timings"]["prompt_n"]
    slot_id_a = res.body["id_slot"]

    res = srv.make_request("POST", "/completion", data={
        "prompt": "What is the capital of Germany?",
        "session_id": "c",
        "id_slot": slot_id_a,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    # no save path means no restore: full re-prefill
    res = srv.make_request("POST", "/completion", data={
        "prompt": prompt_a,
        "session_id": "a",
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] == 0
    assert res.body["timings"]["prompt_n"] == prompt_n_a


def test_session_id_ignored_without_flag():
    global server_noflag
    server_noflag.start()

    prompt_a = "What is the capital of France?"

    # without --slot-save-sessions the session id is ignored, in the body and in the headers
    res = server_noflag.make_request("POST", "/completion", data={
        "prompt": prompt_a,
        "session_id": "a",
        "cache_prompt": True,
    }, headers={"x-session-id": "a"})
    assert res.status_code == 200
    assert res.body["session_id"] == ""
    prompt_n_a = res.body["timings"]["prompt_n"]
    slot_id_a = res.body["id_slot"]

    # force the slot to be taken by another session
    res = server_noflag.make_request("POST", "/completion", data={
        "prompt": "What is the capital of Germany?",
        "id_slot": slot_id_a,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    # no file was written
    server_noflag.stop()
    files = [f for f in os.listdir(server_noflag.slot_save_path) if f.endswith(".bin")]
    assert files == []

MODEL_DRAFT_FILE_URL = "https://huggingface.co/ggml-org/tiny-llamas/resolve/main/stories15M-q4_0.gguf"


def test_session_max_sessions():
    global server
    server.n_slots = 1
    server.session_max_sessions = 2
    server.start()

    prompts = [
        "What is the capital of France?",
        "What is the capital of Germany?",
        "What is the capital of Italy?",
    ]
    for sid, prompt in zip(["a", "b", "c"], prompts):
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt,
            "session_id": sid,
            "cache_prompt": True,
        })
        assert res.status_code == 200

    # c holds the slot, b is on disk, the oldest (a) was pruned by the cap
    assert {session_dump_sid(f) for f in session_dumps(server)} == {"b"}

    # request a new session: c is evicted to disk, b is pruned
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of Spain?",
        "session_id": "d",
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert {session_dump_sid(f) for f in session_dumps(server)} == {"c"}


def test_session_sweep_counts_disk_files():
    global server

    # previous run (default cap): evict a session so its dump is left on disk
    # (a plain stop does not flush, so the dump is created by eviction)
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France?",
        "session_id": "z",
        "cache_prompt": True,
    })
    assert res.status_code == 200
    slot_id_z = res.body["id_slot"]
    # pin another session to the same slot to evict z to disk
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of Germany?",
        "session_id": "w",
        "id_slot": slot_id_z,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    zdump = session_dump(server, "z")
    assert zdump is not None
    server.stop()

    # age the leftover dump so it is older than anything created on the next run
    past = time.time() - 86400
    os.utime(zdump, (past, past))

    # this run (cap of 1): the leftover must be registered at startup and count
    # against the cap, so it is pruned when the new session arrives
    server.session_max_sessions = 1
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of Italy?",
        "session_id": "a",
        "cache_prompt": True,
    })
    assert res.status_code == 200

    # the pre-existing file was the oldest, so it was pruned
    assert not os.path.exists(zdump)


def test_session_eviction_orders_stale_disk_sessions():
    global server
    server.n_slots = 1
    server.start()

    # previous run: two sessions, the first evicted to disk by the second
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France?",
        "session_id": "a",
        "cache_prompt": True,
    })
    assert res.status_code == 200
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of Germany?",
        "session_id": "w",
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    server.stop()

    # age the leftover dumps, with distinct mtimes, so they all predate this run
    past = time.time() - 86400
    for i, name in enumerate(sorted(session_dumps(server))):
        t = past - i * 60
        os.utime(os.path.join(server.slot_save_path, name), (t, t))

    # this run: one slot, cap of 2. the stale dumps are registered at startup, so
    # with two in-memory sessions the cap is full and the new session must evict
    # the oldest entry, which is a stale disk session, not an in-memory one
    server.session_max_sessions = 2
    server.start()

    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of Italy?",
        "session_id": "b",
        "cache_prompt": True,
    })
    assert res.status_code == 200
    prompt_n_b = res.body["timings"]["prompt_n"]

    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of Spain?",
        "session_id": "c",
        "cache_prompt": True,
    })
    assert res.status_code == 200

    # the stale dump(s) were pruned before b, whose dump survived
    assert {session_dump_sid(f) for f in session_dumps(server)} == {"b"}

    # b restores from its dump
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of Italy?",
        "session_id": "b",
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert res.body["timings"]["prompt_n"] == 1
    assert res.body["timings"]["cache_n"] == prompt_n_b - 1


def test_session_sweep_gated_by_flag():
    global server_noflag

    # without the flag, leftover session files are not indexed or pruned
    fake = os.path.join(server_noflag.slot_save_path, "llama-session-z.bin")
    with open(fake, "wb") as f:
        f.write(b"")

    server_noflag.start()
    assert os.path.exists(fake)
    server_noflag.stop()
    assert os.path.exists(fake)


def test_session_autosave_draft_state(tmp_path):
    # speculative server: the draft context state is saved and restored alongside the main one
    server = ServerPreset.stories15m_moe()
    server.slot_save_path = str(tmp_path)
    server.temperature = 0.0
    server.session_id_headers = "x-session-id,session_id"
    server.model_draft = download_file(MODEL_DRAFT_FILE_URL)
    server.spec_type = "draft-simple"
    server.spec_draft_n_min = 1
    server.spec_draft_n_max = 2
    server.start()

    prompt_a = "What is the capital of France?"

    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_a,
        "session_id": "a",
        "cache_prompt": True,
    })
    assert res.status_code == 200
    prompt_n_a = res.body["timings"]["prompt_n"]
    slot_id_a = res.body["id_slot"]

    # evict session a to disk
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of Germany?",
        "session_id": "c",
        "id_slot": slot_id_a,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    # the target and draft state are written to the same file
    assert {session_dump_sid(f) for f in session_dumps(server)} == {"a"}

    # restart: the session restores with the draft state included
    server.stop()
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_a,
        "session_id": "a",
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert res.body["session_id"] == "a"
    assert res.body["timings"]["prompt_n"] == 1
    assert res.body["timings"]["cache_n"] == prompt_n_a - 1

    # with a cap of one session, exactly one file survives the startup sweep
    server.session_max_sessions = 1
    server.stop()
    server.start()
    files = session_dumps(server)
    assert len(files) == 1
    sid = session_dump_sid(next(iter(files)))

    # the surviving session restores from its file
    prompt_map = {"a": prompt_a, "c": "What is the capital of Germany?"}
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt_map[sid],
        "session_id": sid,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert res.body["timings"]["prompt_n"] == 1

    # a new session evicts the survivor and prunes its file
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of Spain?",
        "session_id": "d",
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert session_dumps(server) == []


# a session dump reuses the shared slot save/restore file format, so it carries the context checkpoints
def test_session_autosave_carries_context_checkpoints(tmp_path):
    server = ServerPreset.tinygemma3()
    server.slot_save_path = str(tmp_path)
    server.temperature = 0.0
    server.cache_ram = 0
    # Keep the first prompt checkpoint before the divergence point.
    server.n_ubatch = 32
    server.session_id_headers = "x-session-id,session_id"
    server.start()

    base = "The quick brown fox jumps over the lazy dog. " * 20

    res = server.make_request("POST", "/completion", data={
        "prompt": base + "The first ending of this story is a happy one.",
        "session_id": "a",
        "cache_prompt": True,
    })
    assert res.status_code == 200
    n_full = res.body["timings"]["prompt_n"]
    slot_id_a = res.body["id_slot"]

    # a divergent prompt leaves a checkpoint before the divergence point
    res = server.make_request("POST", "/completion", data={
        "prompt": base + "But the second ending was different and sad.",
        "session_id": "a",
        "cache_prompt": True,
    })
    assert res.status_code == 200
    n_live = res.body["timings"]["prompt_n"]
    assert n_live < n_full

    # make the live state the first ending again, so it is what gets evicted
    res = server.make_request("POST", "/completion", data={
        "prompt": base + "The first ending of this story is a happy one.",
        "session_id": "a",
        "cache_prompt": True,
    })
    assert res.status_code == 200

    # evict session a to disk by pinning another session to its slot
    res = server.make_request("POST", "/completion", data={
        "prompt": base + "The third ending never happened at all.",
        "session_id": "b",
        "id_slot": slot_id_a,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    # the dump holds the checkpoint appendix, like a manual slot save
    a_dump = session_dump(server, "a")
    assert a_dump is not None
    with open(a_dump, "rb") as f:
        off, ckpts = parse_ckpt_appendix(f.read())
    assert len(ckpts) > 0

    # the restored session resumes the divergent prompt from the saved checkpoint
    res = server.make_request("POST", "/completion", data={
        "prompt": base + "But the second ending was different and sad.",
        "session_id": "a",
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert res.body["session_id"] == "a"
    assert res.body["timings"]["prompt_n"] == n_live
