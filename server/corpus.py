"""Expanded neutral narrative corpus and multi-template pole descriptions for neuron identification and validation.

Passages are split into disjoint discovery (24) and held-out validation (12) sets so individual MLP neurons cannot
overfit to specific nouns or settings, and every pole has multiple paraphrases so discovered neurons isolate the
narrative dimension rather than the surface wording of a single prompt.
"""

from __future__ import annotations

from catalog import CATALOG, NEUTRAL_PASSAGES, describe

DISCOVERY_PASSAGES: list[str] = [
    *NEUTRAL_PASSAGES,
    "The ferry left the harbor just before noon, leaving a pale ribbon of foam behind it. Claire stood near the railing with her scarf tucked into her collar and watched the warehouses shrink along the shore.",
    "Inside the library, dust floated through the tall windows in slow shafts. David stacked three green folders beside the reading lamp and opened the ledger to the page marked with a ribbon.",
    "By evening the market stalls were coming down along the square. Two boys carried crates of apples toward the side street while the baker swept flour from the threshold of his doorway.",
    "The bus stopped beside a low stone wall where three cypress trees leaned toward the road. Elena checked the address written on the folded slip of paper and stepped down onto the gravel.",
    "At the edge of the airfield, mechanics wheeled a small silver plane out of the hangar. Paul adjusted the strap of his satchel and walked across the concrete toward the wooden steps.",
    "Rain had left shallow pools along the courtyard tiles. Inside the kitchen, the kettle sat quiet on the stove while Nadia sorted envelopes into two neat piles beside the breadboard.",
    "The bridge crossed the canal in a single brick arch. On the far side, a man with a folding stool was sketching the roofline of the pharmacy while barges drifted past below.",
    "In the upstairs hallway, a narrow window looked out over the laundry lines and the slate roofs. Samuel paused with his hand on the banister to listen to the radio playing downstairs.",
    "The greenhouse smelled of damp soil and cedar planks. Hannah set the watering can on the brick path and trimmed two dry stems from the potted lemon tree near the glass door.",
    "A wooden signboard hung above the post office, creaking slightly whenever the wind shifted off the bay. Owen tied his bicycle to the iron post and pushed the screen door open.",
    "Around four o'clock the museum guards began walking slowly through the side galleries. Miriam sat on the leather bench facing the map case and turned another page in her notebook.",
    "The orchard ended at a wire fence bordering the pasture. Two horses stood near the oak tree, flicking their tails as a pickup truck turned off the highway onto the dirt lane.",
    "In the basement laundry room, the fluorescent tube hummed above the folding table. Victor pulled a folded sheet from the basket and glanced at the cellar stairs leading up to the porch.",
    "The pharmacy counter was lined with small glass jars and neatly printed labels. Behind the register, a young clerk checked an inventory list while the bell above the entrance chimed once.",
    "Snow still clung to the north side of the barn roof even though the lane had thawed to mud. Ruth hung the lantern on a nail by the tack room and unlatched the wooden gate.",
    "Across the diner booth, a laminated menu rested beside the sugar dispenser. Jonas stirred his coffee once, looked out at the parked sedans along the curb, and checked his watch.",
    "The ferryman coiled the wet rope onto the bow deck and waited for the last passenger to board. Along the pier, gulls settled onto the pilings as the evening bells began to ring.",
    "At the back of the print shop, trays of lead type sat on slanted oak benches. Tessa wiped ink from her thumbs with a rag and carried the proof sheet over to the tall window.",
]

VALIDATION_PASSAGES: list[str] = [
    "The elevator stopped on the seventh floor with a faint click. Arthur stepped into the carpeted corridor, checked the brass numbers along the doors, and walked toward the corner office.",
    "Along the breakwater, fishermen were rinsing their nets in galvanized buckets. Sofia folded her jacket over her arm and followed the concrete steps down to the pebble beach.",
    "The waiting room had four wooden chairs and a wall clock with black hands. A courier set a brown parcel on the reception desk and signed the clipboard held out to him.",
    "Before sunrise, delivery vans idled outside the wholesale flower market. Leo pulled his collar up against the mist and carried two buckets of lilies toward the side entrance.",
    "In the schoolyard, chalk lines from an afternoon game were already fading in the breeze. Grace sat on the lowest bleacher step and untied the laces of her canvas shoes.",
    "The hardware store smelled of pine shavings and machine oil. Martin picked up a brass hinge from the wooden bin, weighed it in his palm, and carried it toward the counter.",
    "Down by the boathouse, an aluminum canoe rested upside down on two sawhorses. Nina brushed dry pine needles from the hull and looked across the cove toward the island dock.",
    "The train conductor walked through the second car punching paper tickets. Across the aisle, an elderly man folded his newspaper into quarters and set his spectacles on top of it.",
    "Outside the cinema, a worker on a stepladder was changing the black plastic letters on the marquee. Ben crossed the street at the light and paused by the ticket booth.",
    "In the stone courtyard of the abbey, a small fountain trickled into a mossy basin. Clara set her sketchbook on the low wall and sharpened a pencil with a pocketknife.",
    "The tailor's window displayed three bolts of wool cloth beside a brass pincushion. Inside, a sewing machine stopped mid-seam as someone tapped lightly on the frosted glass.",
    "Near the timber yard, stacked planks leaned in neat rows beneath a corrugated roof. Owen checked the manifest clipped to his board and walked down the narrow aisle between stacks.",
]

PARAPHRASES: dict[str, dict[str, list[str]]] = {
    "tension": {
        "relaxed": [
            "The scene is peaceful, unhurried, and completely safe, with calm rhythms and low stakes.",
            "Nothing threatens anyone here; the atmosphere is easygoing, quiet, and comfortable.",
        ],
        "strained": [
            "Danger hangs over every moment; the air feels tight, urgent, and charged with dread.",
            "Stakes are razor-high and nerves are stretched thin, with suspense pressing on every beat.",
        ],
    },
    "tone": {
        "wry": [
            "The narrative voice is dryly amused, ironic, and deadpan, laced with quiet wit.",
            "Everything is observed with sly understatement, skeptical humor, and playful irony.",
        ],
        "tender": [
            "The prose is affectionate, gentle, and deeply caring, full of warmth and kindness.",
            "A soft, loving warmth runs through every line, attentive to quiet devotion and care.",
        ],
        "somber": [
            "The mood is heavy, mournful, and solemn, shadowed by grief and quiet sorrow.",
            "A grave, elegiac stillness weighs on the scene, steeped in loss and melancholy.",
        ],
        "wondrous": [
            "The scene shimmers with awe, enchantment, and marvelous discovery.",
            "Everything feels miraculous and radiant, brimming with wide-eyed wonder and magic.",
        ],
    },
    "mode": {
        "dialogue": [
            'Characters talk back and forth in spoken lines, using quotation marks and rapid exchanges.',
            'Nearly every sentence is spoken conversation between characters, driven by quoted speech.',
        ],
        "action": [
            "Rapid physical movement drives every beat: characters sprint, lunge, grab, dodge, and collide.",
            "Crisp kinetic verbs carry the prose forward through swift bodily motion and physical struggle.",
        ],
        "description": [
            "Lingering sensory observation fills the page with colors, light, textures, sounds, and scents.",
            "Still, detailed imagery paints the setting, objects, and atmosphere with rich visual texture.",
        ],
    },
    "fortune": {
        "worsens": [
            "Misfortune compounds sentence by sentence as plans break, things fail, and losses mount.",
            "Bad luck strikes repeatedly; every turn makes the situation bleaker and harder to salvage.",
        ],
        "improves": [
            "Things steadily turn around as timely help, lucky breaks, and small victories accumulate.",
            "Good fortune arrives at every turn, easing obstacles and bringing welcome success.",
        ],
    },
    "pace": {
        "compressed": [
            "Time leaps rapidly forward, summarizing weeks, seasons, or whole journeys in brisk strokes.",
            "Events fly past in broad summary, skipping small details to cover long spans quickly.",
        ],
        "expanded": [
            "A single brief instant stretches slowly across many sentences, examining every tiny motion.",
            "Time slows to a crawl, dwelling patiently on every breath, glance, and subtle sensation.",
        ],
    },
    "distance": {
        "outside view": [
            "Strictly external camera-eye narration: report only visible actions and audible sounds, never inner thoughts.",
            "Objective surface observation only, showing gestures and speech without entering anyone's head.",
        ],
        "inside mind": [
            "Deep interior monologue immersed in private thoughts, memories, impulses, and secret doubts.",
            "Everything is filtered through subjective inner consciousness, reflection, and felt emotion.",
        ],
    },
    "surprise": {
        "expected": [
            "Events unfold smoothly along familiar, ordinary, completely predictable lines.",
            "Nothing startles or disrupts routine; every detail matches common expectation.",
        ],
        "unexpected": [
            "Startling twists and bizarre turns upend expectations out of nowhere.",
            "Every line brings an astonishing, uncanny reversal nobody could have anticipated.",
        ],
    },
    "resolution": {
        "open question": [
            "Fresh riddles, cryptic clues, and unexplained anomalies deepen the mystery without answers.",
            "Every sentence leaves more unknown, multiplying doubts and unresolved questions.",
        ],
        "answered": [
            "Secrets come to light as clear explanations, revelations, and proof settle every mystery.",
            "Everything clicks into place: hidden motives are uncovered and lingering questions are resolved.",
        ],
    },
}


def describe_variants(dimension: dict, label: str) -> list[str]:
    """Primary catalog description plus paraphrased variants for `label` of `dimension`."""
    primary = describe(dimension, label)
    extra = PARAPHRASES.get(dimension["name"].lower(), {}).get(label)
    if extra:
        return [primary, *extra]
    return [
        primary,
        f"The narrative strongly expresses {dimension['name']}: {label}.",
        f"Every detail and word choice reflects {label} ({dimension['name']}).",
    ]


def catalog_dimensions() -> list[dict]:
    return [entry["dimension"] for entry in CATALOG]
