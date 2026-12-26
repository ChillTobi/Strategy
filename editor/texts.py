"""Names, units and groups of the fields as the editor shows them."""

NAMES = {
    "hp": "Health", "cost": "Price", "build_time": "Build time", "speed": "Speed",
    "turn_rate": "Turn rate", "sight": "Sight", "armor": "Armour", "category": "Type",
    "produced_at": "Built at", "prereqs": "Needs buildings", "available": "Available",
    "radius": "Size (radius)", "damage_mult": "Damage factor", "cooldown": "Reload time",
    "warhead": "Damage type", "splash": "Blast radius", "splash_falloff": "Blast falloff",
    "projectile_speed": "Shot speed", "min_range": "Shortest range", "burst": "Shots per salvo",
    "power": "Energy", "produces": "Builds units", "researches": "Upgrades sold here",
    "researched_at": "Bought at", "requires": "Needs buildings", "roles": "Affects",
    "time": "Research time", "vs_armor": "Damage against armour", "warhead_mult": "Damage by type",
    "range_mult": "Range factor", "armor_mult": "Damage taken", "ammo": "Ammunition",
    "ammo_reload": "Rearm time", "footprint": "Footprint", "naval_cost": "Price in water",
    "oil_store": "Oil store", "immune_warheads": "Immune to", "crushes": "Crushes infantry",
}
UNITS = {
    "cost": "oil", "naval_cost": "oil", "repair_value": "oil", "build_time": "s", "time": "s",
    "cooldown": "s", "sight": "tiles", "range": "tiles", "min_range": "tiles", "speed": "px/s",
    "projectile_speed": "px/s", "splash": "px", "radius": "px", "turn_rate": "rad/s",
    "ammo_reload": "s", "heal_range": "tiles", "heal_rate": "hp/s", "damage": "hp", "hp": "hp",
    "damage_mult": "x", "range_mult": "x", "speed_mult": "x", "armor_mult": "x", "deploy_time": "s",
    "resist_mult": "x", "stream": "s", "stream_rest": "s", "pump_rate": "oil/s", "storage": "oil",
    "oil_store": "oil",
}
#: (title, fields); a field in no group comes under OTHER, a part gets its own group.
#: The fields with a * are shown even when they have their default value.
GROUPS = {
    "units": (
        ("GENERAL", ("name*", "description*", "available", "category*")),
        ("PRICE AND PRODUCTION", ("cost*", "build_time*", "produced_at*", "prereqs*")),
        ("TOUGHNESS", ("hp*", "armor*", "immune_warheads", "storm_immune", "lifetime")),
        ("MOVEMENT AND SIGHT", ("speed*", "turn_rate*", "sight*", "radius*", "flying", "naval", "submarine",
                                "crushes", "ram_light")),
        ("WEAPONS", ("weapons*", "damage_mult*", "ammo", "ammo_reload", "missiles", "flares",
                     "designated_fire", "shells")),
        ("ABILITIES", ("abilities*",)),
    ),
    "buildings": (
        ("GENERAL", ("name*", "description*", "available", "buildable", "footprint*", "pad_tiles")),
        ("PRICE AND ENERGY", ("cost*", "naval_cost", "build_time*", "power*", "prereqs*", "repair_value",
                              "sellable")),
        ("TOUGHNESS AND SIGHT", ("hp*", "armor*", "sight*")),
        ("PRODUCTION", ("produces", "researches", "free_unit", "water_free_unit")),
        ("OIL", ("pump_rate", "storage", "oil_store", "explodes_with_oil", "requires_oil_field")),
        ("WEAPONS AND ABILITIES", ("weapons", "needs_power_to_fire", "abilities")),
    ),
    "weapons": (
        ("GENERAL", ("name*",)),
        ("DAMAGE", ("damage*", "cooldown*", "burst*", "warhead*", "splash*", "splash_falloff", "hit_chance",
                    "stream", "stream_rest", "ignites")),
        ("RANGE", ("range*", "min_range*")),
        ("TARGETS", ("targets_ground*", "targets_air*", "naval_only", "spares_infantry",
                     "designated_only")),
        ("SHOT", ("projectile*", "projectile_speed*", "homing", "indirect", "arc", "scatter", "boost")),
    ),
    "upgrades": (
        ("GENERAL", ("name*", "description*", "available")),
        ("PRICE", ("cost*", "time*", "researched_at*", "requires*")),
        ("EFFECT", ("roles*", "unlocks", "damage_mult", "range_mult", "speed_mult", "armor_mult",
                    "warhead_mult", "vs_armor")),
    ),
}
#: columns of the list: field, or a value worked out from the weapon (@)
COLUMNS = {
    "units": ("cost", "hp", "speed", "sight", "armor", "@damage", "@range"),
    "buildings": ("cost", "hp", "power", "sight", "build_time"),
    "weapons": ("damage", "range", "cooldown", "splash", "warhead", "@dps"),
    "upgrades": ("cost", "time", "researched_at"),
}
WORKED_OUT = {"@damage": ("Damage", "Damage of one shot of its first weapon (change it at the weapon)"),
              "@range": ("Range", "Range of its first weapon in tiles (change it at the weapon)"),
              "@dps": ("Per second", "Damage per second: damage x shots / reload time")}


def label(field: str) -> str:
    return NAMES.get(field) or field.replace("_", " ").capitalize().replace("mult", "factor")


def help_for(field, kind: str = "") -> str:
    """The game's comment on a field beside its value; "" where it says no more than the
    unit or speaks of code (it is still in the tooltip of the name)."""
    if field.name == "sight" and kind in ("units", "buildings"):
        return "At least 5 % more than its range"
    text = field.help
    if field.kind == "str" or text.replace(" ", "") in ("oil", "tiles", "s", "px", "px/s", "seconds", "rad/s"):
        return ""
    words = [w.strip("(),.:;'") for w in text.split()]
    if len(text) > 70 or any("_" in w or (w.isupper() and len(w) > 5) for w in words):
        return ""
    return text[0].upper() + text[1:] if text else ""
