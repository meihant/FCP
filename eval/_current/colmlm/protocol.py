import hashlib
def text_sha(text):return hashlib.sha256(text.encode()).hexdigest()
