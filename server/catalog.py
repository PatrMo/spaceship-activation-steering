"""The dimensions the reference engine offers, and the words that tell a model what each pole or option reads like.

The descriptions are only ever used to find a vector: the model reads neutral passages under each description, and the difference
between its activations is the direction. They never appear in a prompt the story is written from.
"""

from __future__ import annotations

CATALOG: list[dict] = [
    {
        "dimension": {"name": "tension", "kind": "scale", "low": "relaxed", "high": "strained"},
        "descriptions": {
            "relaxed": "Everything is calm, safe and unhurried. Nothing is at stake, everyone is at ease, and the prose is gentle and slow.",
            "strained": "Everything is taut with dread and danger. Nerves are strained to breaking, every second counts, and the prose is tense and breathless.",
        },
    },
    {
        "dimension": {"name": "tone", "kind": "choice", "options": ["wry", "tender", "somber", "wondrous"]},
        "descriptions": {
            "wry": "The tone is wry: dry, ironic and amused, full of deadpan jokes and sly understatement.",
            "tender": "The tone is tender: warm, gentle and loving, full of affection and quiet care.",
            "somber": "The tone is somber: grave, mournful and heavy with grief and loss.",
            "wondrous": "The tone is wondrous: full of awe, marvels and shimmering magic, wide-eyed with amazement.",
        },
    },
    {
        "dimension": {"name": "mode", "kind": "choice", "options": ["dialogue", "action", "description"]},
        "descriptions": {
            "dialogue": 'The story is told almost entirely in dialogue: characters speak to each other in quoted lines, back and forth, "like this," she said.',
            "action": "The story is told as fast physical action: bodies move, run, grab, strike and fall in short forceful sentences.",
            "description": "The story is told as rich description: long still sentences about how places, objects, light and textures look, sound and smell.",
        },
    },
    {
        "dimension": {"name": "fortune", "kind": "scale", "low": "worsens", "high": "improves"},
        "descriptions": {
            "worsens": "Everything goes wrong. Each sentence brings a new failure, loss or disaster, and the situation keeps getting worse.",
            "improves": "Everything goes right. Each sentence brings good luck, help or success, and the situation keeps getting better.",
        },
    },
    {
        "dimension": {"name": "pace", "kind": "scale", "low": "compressed", "high": "expanded"},
        "descriptions": {
            "compressed": "The telling is compressed: days and years pass in a sentence, events are summarized quickly, and nothing is lingered on.",
            "expanded": "The telling is expanded: a single moment is stretched over many sentences, with every small gesture and sensation lingered on in detail.",
        },
    },
    {
        "dimension": {"name": "distance", "kind": "scale", "low": "outside view", "high": "inside mind"},
        "descriptions": {
            "outside view": "The telling stays outside: only what a camera could see and hear is reported, with no thoughts or feelings.",
            "inside mind": "The telling stays inside the character's mind: private thoughts, feelings, memories and doubts fill every sentence.",
        },
    },
    {
        "dimension": {"name": "surprise", "kind": "scale", "low": "expected", "high": "unexpected"},
        "descriptions": {
            "expected": "Everything happens exactly as expected: ordinary, predictable and familiar, with no surprises at all.",
            "unexpected": "Nothing happens as expected: each sentence brings a bizarre, shocking twist that no one could have predicted.",
        },
    },
    {
        "dimension": {"name": "resolution", "kind": "scale", "low": "open question", "high": "answered"},
        "descriptions": {
            "open question": "Mysteries deepen: every sentence raises new unanswered questions, and nothing is explained.",
            "answered": "Mysteries are solved: every sentence explains, reveals and settles what was unknown.",
        },
    },
]

NEUTRAL_PASSAGES = [
    "The train pulled into the station a little after nine. Anna stepped down onto the platform with her bag and looked for the exit. A man in a gray coat was reading the timetable on the wall.",
    "He opened the door of the workshop and switched on the lamp. The tools lay where he had left them the night before. Outside, a cart rolled past on the road to the village.",
    "By the time they reached the river, the sun was over the hills. Tom set the basket down and his sister walked to the edge of the water. On the far bank, someone had tied up a small boat.",
    "The letter had been on the kitchen table since morning. Maria picked it up, turned it over, and read the name on the back. Her brother came in from the garden and asked who it was from.",
    "There were six of them in the room when the captain came in. He hung up his coat, took the chair by the window, and unfolded a map across the desk. Nobody spoke for a moment.",
    "The shop at the corner sold clocks, and the old woman who owned it wound each one every evening. That night a boy came in just before closing and put a small box on the counter.",
]


def describe(dimension: dict, label: str) -> str:
    """What a passage reads like at `label` of `dimension`: the catalog's words for it, or a plain statement for a dimension from elsewhere."""
    for entry in CATALOG:
        if entry["dimension"]["name"] == dimension["name"].lower() and label in entry["descriptions"]:
            return entry["descriptions"][label]
    return f"In this story the {dimension['name']} is: {label}. Every sentence makes that unmistakable."


def labels_of(dimension: dict) -> list[str]:
    return [dimension["low"], dimension["high"]] if dimension["kind"] == "scale" else list(dimension["options"])
