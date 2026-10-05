"""Frozen natural, answer-type-explicit templates for CounterFact relations."""

# (context completion stem, query completion stem)
TEMPLATES = {
    "P101": ("{s} specializes in", "The professional domain of {s} is"),
    "P103": ("The native language of {s} is", "{s}'s mother tongue is"),
    "P106": ("{s} works as", "The occupation of {s} is"),
    "P108": ("{s} works for", "The employer of {s} is"),
    "P127": ("{s} is the property of", "The owner of {s} is"),
    "P1303": ("{s} performs on the", "The musical instrument played by {s} is"),
    "P131": ("{s} falls within the jurisdiction of", "The administrative territory containing {s} is"),
    "P136": ("{s} is classified as", "The genre of {s} is"),
    "P138": ("{s} was named in honor of", "The namesake of {s} is"),
    "P140": ("{s} adheres to", "The religious affiliation of {s} is"),
    "P1412": ("{s} communicates in", "A language spoken or written by {s} is"),
    "P159": ("{s} is based in", "The headquarters location of {s} is"),
    "P17": ("{s} is situated in", "The country containing {s} is"),
    "P176": ("{s} was manufactured by", "The company that made {s} is"),
    "P178": ("{s} was developed by", "The developer of {s} is"),
    "P19": ("{s} was born in", "The birthplace of {s} is"),
    "P190": ("{s} is twinned with", "A sister city of {s} is"),
    "P20": ("{s} died in", "The place where {s} passed away is"),
    "P264": ("{s} is represented by", "The record label associated with {s} is"),
    "P27": ("{s} holds citizenship in", "{s} is a citizen of"),
    "P276": ("{s} can be found at", "The specific location of {s} is"),
    "P30": ("{s} is situated in", "The continent containing {s} is"),
    "P36": ("The capital city of {s} is", "{s}'s seat of government is"),
    "P364": ("{s} was originally produced in", "The first language used for {s} was"),
    "P37": ("An official language used in {s} is", "Among the languages legally recognized in {s} is"),
    "P39": ("{s} serves as", "The official position held by {s} is"),
    "P407": ("{s} is written or performed in", "The linguistic medium of {s} is"),
    "P413": ("{s} plays as", "The field position occupied by {s} is"),
    "P449": ("{s} was first aired on", "The original broadcaster of {s} is"),
    "P463": ("{s} has membership in", "An organization to which {s} belongs is"),
    "P495": ("{s} comes from", "The country of origin of {s} is"),
    "P641": ("{s} competes professionally in", "The sport associated with {s} is"),
    "P740": ("{s} was established in", "The founding location of {s} is"),
    "P937": ("{s} carried out professional work in", "A city where {s} was employed is"),
}


def stems(relation_id, subject):
    """Look up the fixed CounterFact relation templates and substitute the subject."""
    context, query = TEMPLATES[relation_id]
    return context.format(s=subject), query.format(s=subject)
