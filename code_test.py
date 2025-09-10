import logging
from models.bert_proofreader import BertProofreader

logging.basicConfig(level=logging.INFO)

# PRETRAINED_MODEL = 'bert-base-japanese-whole-word-masking'
PRETRAINED_MODEL = "tohoku-nlp/bert-base-japanese-whole-word-masking"
proofreader = BertProofreader(PRETRAINED_MODEL)

# correct_str = "絵がとても上手い"
# wrong_str = "絵がとても美味い"
correct_str = "児相は要対協からの情報をもと"
wrong_str = "自走は要対協からの情報をもと"
print(f"Check TOP 5 K for {correct_str}")
logging.basicConfig(level=logging.DEBUG)
proofreader.check_topk(correct_str, topk=5)
print(f"\nCheck TOP 5 K for {wrong_str}")
logging.basicConfig(level=logging.DEBUG)
proofreader.check_topk(wrong_str, topk=5)

print(f"\n\nCheck TOP 100 K for {correct_str}")
proofreader.check_topk(correct_str, topk=100)
print(f"\nCheck TOP 100 K for {wrong_str}" )
proofreader.check_topk(wrong_str, topk=100)

print(f'\n\nCheck threshold with 0.01 for {correct_str}' )
proofreader.check_threshold(correct_str, threshold=0.01)
print(f'\nCheck threshold with 0.01 for {wrong_str}')
proofreader.check_threshold(wrong_str, threshold=0.01)

print(f'\n\nCheck threshold with 0.0000001 for {correct_str} ')
proofreader.check_threshold(correct_str, threshold=0.0000001)
print(f'\n\nCheck threshold with 0.0000001 for {wrong_str}')
proofreader.check_threshold(wrong_str, threshold=0.0000001)


