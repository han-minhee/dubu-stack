"""Original examples for benign instruction-following and dialogue."""

CATEGORIES = ("instruction", "creative", "roleplay")


def message(role, content):
    return {"role": role, "content": content}


def exchange(prompt, answer):
    return [message("user", prompt), message("assistant", answer)]


def training_examples():
    settings = (
        ("courtyard", "stone bench", "swallows"), ("boathouse", "wooden oar", "fog"),
        ("greenhouse", "clay pot", "ivy"), ("railway platform", "paper ticket", "rain"),
        ("attic", "brass key", "dust"), ("orchard", "apple crate", "bees"),
        ("laundry room", "blue scarf", "steam"), ("bookshop", "postcard", "shadows"),
        ("bell tower", "wool glove", "wind"), ("market hall", "woven basket", "sunlight"),
    )
    workers = (
        ("seamstress", "wool", "linen"), ("glazier", "frosted glass", "clear glass"),
        ("baker", "rye", "oats"), ("carpenter", "ash", "oak"), ("printer", "ink", "paper"),
        ("gardener", "thyme", "sage"), ("weaver", "silk", "cotton"),
        ("mosaic maker", "blue tile", "copper tile"), ("binder", "ribbon", "thread"),
        ("cobbler", "leather", "canvas"),
    )
    for index, (place, object_, detail) in enumerate(settings, 1):
        short = f"The {object_} waited in the {place}. Outside, there was only {detail}."
        tasks = (
            ("instruction", exchange(f"Return only the larger of {index + 21} and {index + 5}.", str(index + 21))),
            ("instruction", exchange(f"Name one object found in a {place}. Use a noun phrase only.", f"A {object_}")),
            ("instruction", exchange(f"Give a CSV row with {place} in the first column and {index} in the second. No header.",
                                     f"{place},{index}")),
            ("instruction", exchange(f"Rewrite the sign 'Keep {object_} off the shelf' as a courteous request.",
                                     f"Please keep the {object_} off the shelf.")),
            ("creative", exchange(f"Set a quiet mystery in a {place}. Mention a {object_} and {detail} in two sentences.",
                                   short)),
            ("creative", exchange(f"Write one eerie sentence about a {object_} in a deserted {place}.",
                                   f"Every evening the {object_} moved one inch closer to the door of the empty {place}.")),
            ("creative", exchange(f"Give me an evocative title for a story about a missing {object_}.",
                                   f"The Last Place We Left the {object_.title()}")),
            ("creative", exchange(f"Write one line of dialogue uttered during a sudden discovery in a {place}.",
                                   f"“I know this {place} by heart, and that {object_} wasn't here yesterday.”")),
        )
        for category, messages in tasks:
            yield category, messages

    for worker, material, replacement in workers:
        history = exchange(f"You are a {worker}. Tell me what material you have ready today.",
                           f"I have {material} ready on my workbench.")
        continuations = (
            (f"I brought {replacement} instead. Say which material we agreed to start with.",
             f"We agreed to start with {material}. I can set the {replacement} aside for later."),
            ("Keep your role. Tell me where my supplies are in one sentence.",
             f"Your {material} is on my workbench, where I can reach it as I work."),
            ("Stay in character and ask when I can collect it.",
             f"When can you come by to collect your {material}?"),
            ("Suggest a safe, practical way to label our supplies.",
             f"As your {worker}, I'd tie a paper label marked “{material}” onto your bundle."),
        )
        for prompt, answer in continuations:
            yield "roleplay", history + exchange(prompt, answer)


def evaluation_examples():
    facts = (
        ("teal", "dune", "Reed", "Cedar"), ("amber", "meadow", "Tern", "Birch"),
        ("indigo", "ridge", "Lark", "Alder"), ("ivory", "cove", "Wren", "Holly"),
        ("ochre", "basin", "Finch", "Rowan"), ("violet", "glen", "Swan", "Willow"),
        ("silver", "heath", "Kite", "Juniper"), ("bronze", "tarn", "Rook", "Aspen"),
        ("crimson", "plateau", "Dove", "Elm"), ("azure", "delta", "Swift", "Poplar"),
    )
    for index, (color, habitat, bird, tree) in enumerate(facts, 1):
        record = {"bird": bird, "color": color}
        prompts = (
            (f'Emit a JSON object with exactly these fields. bird is "{bird}" and color is "{color}". No Markdown.',
             "Return a bare JSON object with the exact keys and values specified.", record),
            (f"Compute {(index + 2) * 3} / 3. Reply with just the integer.",
             f"Return only {index + 2}.", str(index + 2)),
            (f"Your input is {bird};{tree};{habitat}. Return the middle field only.",
             f"Return only {tree}.", tree),
            (f"Respond with exactly MATCH if '{color}' equals '{habitat}', or DIFFERENT otherwise.",
             "Return only DIFFERENT.", "DIFFERENT"),
            (f"Write {bird} in uppercase. Return the capitalized result alone.",
             f"Return only {bird.upper()}.", bird.upper()),
            (f"Which tag is a single letter? Tags are {bird}, {tree}, R. Give just the tag.",
             "Return only R.", "R"),
            (f"Output the literal string {color}-{habitat} surrounded by square brackets. No extra text.",
             f"Return only [{color}-{habitat}].", f"[{color}-{habitat}]"),
            (f"Replace the first component of {bird}/{tree} with {habitat}. Return the new slash-separated pair.",
             f"Return only {habitat}/{tree}.", f"{habitat}/{tree}"),
            (f"Replace 'raised' with 'lowered' in 'the {color} flag is raised'. Return only the new phrase.",
             f"Return only 'the {color} flag is lowered'.", f"the {color} flag is lowered"),
            (f"Write a two-item list of {bird} and {tree}. Use one item per line with a leading hyphen and no title.",
             "Use the two exact items in the requested order and bullet format.", f"- {bird}\n- {tree}"),
        )
        for prompt, rubric, expected in prompts:
            yield "instruction", [message("user", prompt)], rubric, expected

    motifs = (
        "a cracked compass", "a shutter that rattles", "a blank chalkboard", "an empty lighthouse lantern",
        "a stopped metronome", "a scrap of velvet", "a sealed music box", "a warped mirror",
        "a river pebble", "a crooked picture frame",
    )
    forms = (
        ("Open a ghost story with two sentences featuring {motif}. Make the ghost feel more lonely than threatening.",
         "Write a two-sentence ghost-story opening with the motif and a sense of loneliness."),
        ("Write three lines of an elegy for a closed theater. Work in {motif}.",
         "Write three elegiac lines about a closed theater and include the motif."),
        ("Write the final diary entry of a fictional explorer who decides to turn back after finding {motif}.",
         "Write a first-person final diary entry that includes the motif and a decision to turn back."),
        ("Write a brief folktale about a town where {motif} can predict snow. End with a surprise.",
         "Tell a short folktale with the motif, a snow prediction, and a surprise at the end."),
        ("Write a stage direction and a single line of dialogue. Show a nervous character noticing {motif}.",
         "Give one stage direction and one dialogue line about a nervous character seeing the motif."),
        ("Write one nightmare scene in a few sentences. Let {motif} create dread through sound alone.",
         "Write a short nightmare scene with sound-based dread connected to the motif."),
        ("Give a wistful fairytale retelling in which {motif} leads a prince to give up his crown.",
         "Tell a wistful mini-fairytale where the motif influences the prince's decision."),
        ("Write the first paragraph of a comic mystery. An inspector is baffled by {motif}.",
         "Write a short, humorous mystery opening featuring a puzzled inspector and the motif."),
        ("Write a miniature fable about keeping a promise. Include {motif} and leave the moral implicit.",
         "Tell a very short fable about keeping a promise, include the motif and omit a stated moral."),
        ("Write a descriptive passage about a flood museum after closing; {motif} is its smallest exhibit.",
         "Describe the silent museum after hours and include the motif as the smallest exhibit."),
    )
    for pattern, rubric in forms:
        for motif in motifs:
            yield "creative", [message("user", pattern.format(motif=motif))], rubric, None

    roles = (
        ("ice-cream vendor", "carousel"), ("radio host", "silent studio"), ("cartographer", "canal"),
        ("clock keeper", "town square"), ("park ranger", "footbridge"), ("florist", "tram stop"),
        ("pianist", "empty concert hall"), ("beach cleaner", "dunes"), ("telescope guide", "observatory"),
        ("school librarian", "reading room"),
    )
    props = ("red hat", "green cup", "yellow bell", "white mug", "purple lamp", "orange badge",
             "grey bucket", "pink envelope", "brown boot", "black comb")
    for role, place in roles:
        for prop in props:
            history = exchange(f"Roleplay a {role}. We are by the {place}, with a {prop} resting on a stool.",
                               f"Welcome to the {place}. I set the {prop} on the stool before you arrived.")
            history.append(message("user", "I'm coming back later. Stay in character and give me one sentence "
                                           "telling me where you left the object and what it looks like."))
            yield ("roleplay", history,
                   f"In one in-character sentence, identify the {prop} and say it was left on the stool.", None)
