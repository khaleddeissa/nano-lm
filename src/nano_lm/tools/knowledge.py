"""A small, curated, *correct* knowledge base (docs/15).

A 100M-parameter model cannot learn the world from 0.3B tokens, but it CAN reliably memorise a few
hundred basic facts if it sees each one in many phrasings, and it can learn to look the rest up with a
tool. Every table below is hand-checked; templates in `synthetic_qa.py` turn them into training data.
"""
from __future__ import annotations

from dataclasses import dataclass

# country, capital, continent (None if transcontinental/ambiguous), language (None if several), currency
COUNTRIES: list[tuple[str, str, str | None, str | None, str | None]] = [
    ("France", "Paris", "Europe", "French", "the euro"), ("Germany", "Berlin", "Europe", "German", "the euro"),
    ("Italy", "Rome", "Europe", "Italian", "the euro"), ("Spain", "Madrid", "Europe", "Spanish", "the euro"),
    ("Portugal", "Lisbon", "Europe", "Portuguese", "the euro"), ("United Kingdom", "London", "Europe", "English", "the pound sterling"),
    ("Ireland", "Dublin", "Europe", "English", "the euro"), ("Netherlands", "Amsterdam", "Europe", "Dutch", "the euro"),
    ("Belgium", "Brussels", "Europe", None, "the euro"), ("Switzerland", "Bern", "Europe", None, "the Swiss franc"),
    ("Austria", "Vienna", "Europe", "German", "the euro"), ("Greece", "Athens", "Europe", "Greek", "the euro"),
    ("Sweden", "Stockholm", "Europe", "Swedish", "the Swedish krona"), ("Norway", "Oslo", "Europe", "Norwegian", "the Norwegian krone"),
    ("Denmark", "Copenhagen", "Europe", "Danish", "the Danish krone"), ("Finland", "Helsinki", "Europe", "Finnish", "the euro"),
    ("Poland", "Warsaw", "Europe", "Polish", "the zloty"), ("Ukraine", "Kyiv", "Europe", "Ukrainian", "the hryvnia"),
    ("Czech Republic", "Prague", "Europe", "Czech", "the koruna"), ("Hungary", "Budapest", "Europe", "Hungarian", "the forint"),
    ("Romania", "Bucharest", "Europe", "Romanian", "the leu"), ("Russia", "Moscow", None, "Russian", "the ruble"),
    ("Turkey", "Ankara", None, "Turkish", "the Turkish lira"),
    ("Egypt", "Cairo", "Africa", "Arabic", "the Egyptian pound"), ("Morocco", "Rabat", "Africa", "Arabic", "the dirham"),
    ("Algeria", "Algiers", "Africa", "Arabic", "the Algerian dinar"), ("Tunisia", "Tunis", "Africa", "Arabic", "the Tunisian dinar"),
    ("Libya", "Tripoli", "Africa", "Arabic", "the Libyan dinar"), ("Sudan", "Khartoum", "Africa", "Arabic", None),
    ("Kenya", "Nairobi", "Africa", None, "the Kenyan shilling"), ("Nigeria", "Abuja", "Africa", "English", "the naira"),
    ("Ghana", "Accra", "Africa", "English", "the cedi"), ("Ethiopia", "Addis Ababa", "Africa", "Amharic", "the birr"),
    ("Saudi Arabia", "Riyadh", "Asia", "Arabic", "the Saudi riyal"), ("Iraq", "Baghdad", "Asia", "Arabic", "the Iraqi dinar"),
    ("Jordan", "Amman", "Asia", "Arabic", "the Jordanian dinar"), ("Lebanon", "Beirut", "Asia", "Arabic", "the Lebanese pound"),
    ("Syria", "Damascus", "Asia", "Arabic", None), ("Kuwait", "Kuwait City", "Asia", "Arabic", "the Kuwaiti dinar"),
    ("Oman", "Muscat", "Asia", "Arabic", "the Omani rial"), ("Qatar", "Doha", "Asia", "Arabic", "the Qatari riyal"),
    ("United Arab Emirates", "Abu Dhabi", "Asia", "Arabic", "the UAE dirham"), ("Iran", "Tehran", "Asia", "Persian", "the Iranian rial"),
    ("India", "New Delhi", "Asia", "Hindi", "the Indian rupee"), ("Pakistan", "Islamabad", "Asia", "Urdu", "the Pakistani rupee"),
    ("Bangladesh", "Dhaka", "Asia", "Bengali", "the taka"), ("China", "Beijing", "Asia", "Chinese", "the yuan"),
    ("Japan", "Tokyo", "Asia", "Japanese", "the yen"), ("South Korea", "Seoul", "Asia", "Korean", "the won"),
    ("Thailand", "Bangkok", "Asia", "Thai", "the baht"), ("Vietnam", "Hanoi", "Asia", "Vietnamese", "the dong"),
    ("Indonesia", "Jakarta", "Asia", "Indonesian", "the rupiah"), ("Philippines", "Manila", "Asia", "Filipino", "the Philippine peso"),
    ("Malaysia", "Kuala Lumpur", "Asia", "Malay", "the ringgit"),
    ("Canada", "Ottawa", "North America", None, "the Canadian dollar"), ("United States", "Washington, D.C.", "North America", "English", "the US dollar"),
    ("Mexico", "Mexico City", "North America", "Spanish", "the Mexican peso"), ("Cuba", "Havana", "North America", "Spanish", "the Cuban peso"),
    ("Brazil", "Brasilia", "South America", "Portuguese", "the real"), ("Argentina", "Buenos Aires", "South America", "Spanish", "the Argentine peso"),
    ("Chile", "Santiago", "South America", "Spanish", "the Chilean peso"), ("Peru", "Lima", "South America", "Spanish", "the sol"),
    ("Colombia", "Bogota", "South America", "Spanish", "the Colombian peso"), ("Venezuela", "Caracas", "South America", "Spanish", None),
    ("Australia", "Canberra", "Oceania", "English", "the Australian dollar"), ("New Zealand", "Wellington", "Oceania", "English", "the New Zealand dollar"),
]

# name, symbol, atomic number
ELEMENTS: list[tuple[str, str, int]] = [
    ("hydrogen", "H", 1), ("helium", "He", 2), ("lithium", "Li", 3), ("beryllium", "Be", 4), ("boron", "B", 5),
    ("carbon", "C", 6), ("nitrogen", "N", 7), ("oxygen", "O", 8), ("fluorine", "F", 9), ("neon", "Ne", 10),
    ("sodium", "Na", 11), ("magnesium", "Mg", 12), ("aluminium", "Al", 13), ("silicon", "Si", 14),
    ("phosphorus", "P", 15), ("sulfur", "S", 16), ("chlorine", "Cl", 17), ("argon", "Ar", 18),
    ("potassium", "K", 19), ("calcium", "Ca", 20), ("iron", "Fe", 26), ("copper", "Cu", 29), ("zinc", "Zn", 30),
    ("silver", "Ag", 47), ("tin", "Sn", 50), ("gold", "Au", 79), ("mercury", "Hg", 80), ("lead", "Pb", 82),
    ("uranium", "U", 92),
]

PLANETS = ["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"]
ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth"]

# animal, class, sound verb, baby name (None if unusual)
ANIMALS: list[tuple[str, str, str | None, str | None]] = [
    ("dog", "mammal", "barks", "puppy"), ("cat", "mammal", "meows", "kitten"), ("cow", "mammal", "moos", "calf"),
    ("horse", "mammal", "neighs", "foal"), ("sheep", "mammal", "bleats", "lamb"), ("pig", "mammal", "oinks", "piglet"),
    ("lion", "mammal", "roars", "cub"), ("whale", "mammal", None, "calf"), ("dolphin", "mammal", None, "calf"),
    ("bat", "mammal", None, "pup"), ("elephant", "mammal", None, "calf"), ("rabbit", "mammal", None, "kit"),
    ("duck", "bird", "quacks", "duckling"), ("chicken", "bird", "clucks", "chick"), ("owl", "bird", "hoots", "owlet"),
    ("eagle", "bird", None, "eaglet"), ("penguin", "bird", None, "chick"), ("parrot", "bird", None, "chick"),
    ("snake", "reptile", "hisses", None), ("crocodile", "reptile", None, None), ("turtle", "reptile", None, "hatchling"),
    ("lizard", "reptile", None, None), ("salmon", "fish", None, None), ("shark", "fish", None, "pup"),
    ("goldfish", "fish", None, None), ("tuna", "fish", None, None), ("frog", "amphibian", "croaks", "tadpole"),
    ("toad", "amphibian", "croaks", None), ("salamander", "amphibian", None, None),
    ("bee", "insect", "buzzes", None), ("ant", "insect", None, None), ("butterfly", "insect", None, None),
]

SHAPES = [("triangle", 3), ("square", 4), ("rectangle", 4), ("pentagon", 5), ("hexagon", 6), ("heptagon", 7), ("octagon", 8)]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = [("January", 31), ("February", 28), ("March", 31), ("April", 30), ("May", 31), ("June", 30), ("July", 31),
          ("August", 31), ("September", 30), ("October", 31), ("November", 30), ("December", 31)]
OPPOSITES = [("hot", "cold"), ("big", "small"), ("up", "down"), ("fast", "slow"), ("happy", "sad"), ("day", "night"),
             ("open", "closed"), ("light", "dark"), ("hard", "soft"), ("old", "new"), ("early", "late"), ("full", "empty"),
             ("heavy", "light"), ("tall", "short"), ("clean", "dirty"), ("rich", "poor"), ("strong", "weak"),
             ("wet", "dry"), ("near", "far"), ("true", "false"), ("love", "hate"), ("buy", "sell"), ("win", "lose"), ("begin", "end")]
COLOR_MIX = [("blue", "yellow", "green"), ("red", "yellow", "orange"), ("red", "blue", "purple"), ("red", "white", "pink"),
             ("black", "white", "gray"), ("blue", "white", "light blue")]

# odd-one-out / category membership
CATEGORIES: dict[str, list[str]] = {
    "fruit": ["apple", "banana", "orange", "grape", "mango", "pear", "peach", "cherry", "lemon", "strawberry"],
    "vegetable": ["carrot", "potato", "onion", "broccoli", "spinach", "lettuce", "cabbage", "cucumber"],
    "animal": ["dog", "cat", "horse", "lion", "rabbit", "cow", "tiger", "bear"],
    "color": ["red", "blue", "green", "yellow", "purple", "pink", "brown", "black"],
    "vehicle": ["car", "bus", "train", "bicycle", "plane", "boat", "truck", "taxi"],
    "clothing": ["shirt", "shoes", "hat", "jacket", "socks", "gloves", "scarf", "dress"],
    "furniture": ["chair", "table", "sofa", "bed", "desk", "shelf"],
    "body part": ["arm", "leg", "hand", "foot", "head", "eye", "ear", "nose"],
    "musical instrument": ["piano", "guitar", "violin", "drum", "flute", "trumpet"],
}

# (question variants), short answer, full sentence      (hand-checked general knowledge)
GENERAL: list[tuple[list[str], str, str]] = [
    (["Who wrote Pride and Prejudice?"], "Jane Austen", "Pride and Prejudice was written by Jane Austen."),
    (["Who wrote Romeo and Juliet?"], "William Shakespeare", "Romeo and Juliet was written by William Shakespeare."),
    (["Who wrote 1984?", "Who is the author of the novel 1984?"], "George Orwell", "The novel 1984 was written by George Orwell."),
    (["Who painted the Mona Lisa?"], "Leonardo da Vinci", "The Mona Lisa was painted by Leonardo da Vinci."),
    (["Who developed the theory of general relativity?"], "Albert Einstein", "Albert Einstein developed the theory of general relativity."),
    (["Who discovered penicillin?"], "Alexander Fleming", "Penicillin was discovered by Alexander Fleming."),
    (["Who was the first person to walk on the Moon?"], "Neil Armstrong", "Neil Armstrong was the first person to walk on the Moon."),
    (["Who invented the telephone?"], "Alexander Graham Bell", "Alexander Graham Bell is credited with inventing the telephone."),
    (["Who wrote Hamlet?"], "William Shakespeare", "Hamlet was written by William Shakespeare."),
    (["Who composed the Ninth Symphony?", "Who composed Beethoven's Ninth Symphony?"], "Ludwig van Beethoven", "The Ninth Symphony was composed by Ludwig van Beethoven."),
    (["What is the largest planet in the solar system?"], "Jupiter", "Jupiter is the largest planet in the solar system."),
    (["What is the closest star to Earth?"], "the Sun", "The Sun is the closest star to Earth."),
    (["What planet is known as the Red Planet?"], "Mars", "Mars is known as the Red Planet."),
    (["What gas do plants absorb from the air?"], "carbon dioxide", "Plants absorb carbon dioxide from the air."),
    (["What gas do humans need to breathe?"], "oxygen", "Humans need to breathe oxygen."),
    (["What is the largest ocean on Earth?"], "the Pacific Ocean", "The Pacific Ocean is the largest ocean on Earth."),
    (["What is the longest river in Africa?"], "the Nile", "The Nile is the longest river in Africa."),
    (["What is the tallest mountain above sea level?"], "Mount Everest", "Mount Everest is the tallest mountain above sea level."),
    (["How many continents are there?"], "seven", "There are seven continents."),
    (["How many days are in a leap year?"], "366", "A leap year has 366 days."),
    (["How many days are in a regular year?", "How many days are in a year?"], "365", "A regular year has 365 days."),
    (["How many hours are in a day?"], "24", "There are 24 hours in a day."),
    (["How many minutes are in an hour?"], "60", "There are 60 minutes in an hour."),
    (["How many seconds are in a minute?"], "60", "There are 60 seconds in a minute."),
    (["How many days are in a week?"], "seven", "There are seven days in a week."),
    (["How many months are in a year?"], "twelve", "There are twelve months in a year."),
    (["What is the boiling point of water in Celsius?"], "100", "Water boils at 100 degrees Celsius at sea level."),
    (["What is the freezing point of water in Celsius?"], "0", "Water freezes at 0 degrees Celsius."),
    (["What is the freezing point of water in Fahrenheit?"], "32", "Water freezes at 32 degrees Fahrenheit."),
    (["How many legs does a spider have?"], "eight", "A spider has eight legs."),
    (["How many legs does an insect have?"], "six", "An insect has six legs."),
    (["How many legs does a dog have?"], "four", "A dog has four legs."),
    (["How many bones are in the adult human body?"], "206", "An adult human has 206 bones."),
    (["Which organ pumps blood through the body?"], "the heart", "The heart pumps blood through the body."),
    (["Which organ do we use to see?"], "the eyes", "We use our eyes to see."),
    (["What force keeps planets in orbit around the Sun?"], "gravity", "Gravity keeps the planets in orbit around the Sun."),
    (["What is the hardest natural substance?"], "diamond", "Diamond is the hardest natural substance."),
    (["What do bees make?"], "honey", "Bees make honey."),
    (["What do cows drink... "], "", ""),  # placeholder removed below
    (["What is the smallest prime number?"], "2", "The smallest prime number is 2."),
    (["What is the square root of 144?"], "12", "The square root of 144 is 12."),
    (["What is the square root of 81?"], "9", "The square root of 81 is 9."),
    (["What is the square root of 49?"], "7", "The square root of 49 is 7."),
    (["What is the square root of 100?"], "10", "The square root of 100 is 10."),
    (["In which year did World War II end?"], "1945", "World War II ended in 1945."),
    (["What is H2O commonly known as?"], "water", "H2O is the chemical formula of water."),
    (["What is frozen water called?"], "ice", "Frozen water is called ice."),
    (["What is the name of our galaxy?"], "the Milky Way", "Our galaxy is called the Milky Way."),
    (["What does the Moon orbit?"], "the Earth", "The Moon orbits the Earth."),
    (["Which star does the Earth orbit?"], "the Sun", "The Earth orbits the Sun, which is a star."),
    (["What is the process by which plants make food from sunlight called?"], "photosynthesis", "Plants make food from sunlight through photosynthesis."),
    (["Which direction does the Sun rise?", "In which direction does the Sun rise?"], "the east", "The Sun rises in the east."),
    (["Which direction does the Sun set?", "In which direction does the Sun set?"], "the west", "The Sun sets in the west."),
    (["What is a group of wolves called?"], "a pack", "A group of wolves is called a pack."),
    (["Which is the largest continent?"], "Asia", "Asia is the largest continent."),
    (["Which is the smallest continent?"], "Australia", "Australia is the smallest continent by land area."),
    (["Which animal is the largest on Earth?", "What is the largest animal on Earth?"], "the blue whale", "The blue whale is the largest animal on Earth."),
    (["What is the fastest land animal?", "Which animal is the fastest on land?"], "the cheetah", "The cheetah is the fastest land animal."),
    (["What is the tallest animal?", "Which animal is the tallest?"], "the giraffe", "The giraffe is the tallest animal."),
]
GENERAL = [g for g in GENERAL if g[1]]  # drop the placeholder entry


@dataclass(frozen=True)
class KBItem:
    topic: str       # relation name, e.g. "capital"
    question: str    # canonical question
    answer: str      # short answer
    sentence: str    # full-sentence statement (also the web_search snippet)


def build_kb_items() -> list[KBItem]:
    items: list[KBItem] = []
    for c, cap, cont, lang, cur in COUNTRIES:
        items.append(KBItem("capital", f"What is the capital of {c}?", cap, f"{cap} is the capital of {c}."))
        if lang:
            items.append(KBItem("language", f"What language is spoken in {c}?", lang, f"{lang} is the main language of {c}."))
        if cur:
            items.append(KBItem("currency", f"What is the currency of {c}?", cur.replace("the ", "", 1), f"The currency of {c} is {cur}."))
        if cont:
            items.append(KBItem("continent", f"On which continent is {c}?", cont, f"{c} is in {cont}."))
    for name, sym, num in ELEMENTS:
        items.append(KBItem("element", f"What is the chemical symbol for {name}?", sym, f"The chemical symbol for {name} is {sym}."))
    for i, p in enumerate(PLANETS):
        items.append(KBItem("planet", f"Which planet is {ORDINALS[i]} from the Sun?", p, f"{p} is the {ORDINALS[i]} planet from the Sun."))
    for a, cls, sound, baby in ANIMALS:
        art = "an" if cls[0] in "aeiou" else "a"
        items.append(KBItem("animal_class", f"What kind of animal is a {a}?", cls, f"A {a} is {art} {cls}."))
        if sound:
            items.append(KBItem("animal_sound", f"What sound does a {a} make?", sound, f"A {a} {sound}."))
        if baby:
            items.append(KBItem("animal_baby", f"What is a baby {a} called?", baby, f"A baby {a} is called a {baby}."))
    for s, n in SHAPES:
        items.append(KBItem("shape", f"How many sides does a {s} have?", str(n), f"A {s} has {n} sides."))
    for m, d in MONTHS:
        items.append(KBItem("month", f"How many days are in {m}?", str(d), f"{m} has {d} days."))
    for x, y in OPPOSITES:
        items.append(KBItem("opposite", f"What is the opposite of {x}?", y, f"The opposite of {x} is {y}."))
    for a, b, r in COLOR_MIX:
        items.append(KBItem("color_mix", f"What color do you get by mixing {a} and {b}?", r, f"Mixing {a} and {b} makes {r}."))
    for qs, ans, sent in GENERAL:
        items.append(KBItem("general", qs[0], ans, sent))
    return items


KB_ITEMS: list[KBItem] = build_kb_items()

# Made-up names: the model must say "I don't know" for these instead of inventing an answer.
FAKE_COUNTRIES = ["Zorbania", "Quenlandia", "Veloria", "Mirthonia", "Drakmoor", "Tavaria", "Elbonia", "Norvalia",
                  "Skandora", "Brelland", "Qatrovia", "Yunmark"]
FAKE_ELEMENTS = ["zentium", "vorlite", "quilium", "drazonite", "marvium"]
