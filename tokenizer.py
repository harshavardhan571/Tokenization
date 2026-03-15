# Warning control
import warnings
from transformers import AutoTokenizer
warnings.filterwarnings('ignore')
sentence="nephropathy"
tokenizer=AutoTokenizer.from_pretrained('bert-base-uncased')
token_ids=tokenizer(sentence).input_ids
print(token_ids)
for id in token_ids:
    print(tokenizer.decode(id))

