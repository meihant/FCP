import random
import string
TYPES=sorted(['EVENT','FAC','GPE','LANGUAGE','LAW','LOC','NORP','ORG','PERSON','PRODUCT','WORK_OF_ART'])
rng=random.Random(42);identifiers=[]
while len(identifiers)<100:
    token=''.join(rng.choice(string.ascii_uppercase+string.digits) for _ in range(10))
    if token not in identifiers:identifiers.append(token)
KLLM_SPECIAL_TOKENS=tuple('<'+x+'>' for x in TYPES)+tuple('<KID_'+x+'>' for x in identifiers)
