import pandas as pd
from src.rag_assistant import check_grounding

RETR = pd.DataFrame({"article_id": [751471001, 706016001, 399223001],
    "prod_name": ["Tilda knit", "Jade HW Skinny Denim", "Curvy Jeggings"],
    "text": ["Tilda knit. Sweater. colour: Dark Red. Soft knit jumper.",
             "Jade HW Skinny Denim. Trousers. colour: Black. 5-pocket jeans.",
             "Curvy Jeggings. Trousers. colour: Black."]})

def test_flags_unsupported_garments_from_real_qwen_output():
    ans = ("Start with a dark red sweater from [0751471001]. Pair it with a black skirt or dress. "
           "Add black curvy joggers from [0399223001].")
    g = check_grounding(ans, RETR, RETR)
    assert set(g["unsupported_terms"]) >= {"skirt", "dress", "joggers"}
    assert not g["grounded"]

def test_flags_invented_id():
    g = check_grounding("Try [0123456789] Velvet Gown.", RETR, RETR)
    assert g["ungrounded_ids"] == ["0123456789"] and not g["grounded"]

def test_grounded_answer_passes():
    g = check_grounding("- [0751471001] Tilda knit, a dark red sweater, with [0706016001] Jade HW Skinny Denim jeans.", RETR, RETR)
    assert g["grounded"], g

def test_flags_misattributed_attributes_from_real_qwen_output():
    retr = pd.DataFrame({"article_id": [878013001, 821398002, 817472002],
        "prod_name": ["Florida", "Liza 3p thong micro", "Kelso"],
        "text": ["Florida. Dress (Garment Full body). colour: Black. Calf-length dress with V-neck.",
                 "Liza 3p thong micro. Underwear bottom. colour: Black. Thong briefs.",
                 "Kelso. Shorts. colour: Light Beige. Chino shorts."]})
    ans = ("Consider combining the [0878013001] Florida Dress with the [0821398002] Liza Shorts. "
           "The Florida Dress is perfect, in a light beige color.")
    g = check_grounding(ans, retr, retr)
    assert "shorts -> 0821398002" in g["misattributed_terms"]
    assert "beige -> 0878013001" in g["misattributed_terms"]
    assert not g["grounded"]
