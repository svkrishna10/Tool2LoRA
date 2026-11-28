"""Builds the hand-written sample app manifests + test queries (never seen in training).

Run from this folder:  python _build.py
"""
import json


def P(t, d, **kw):
    return {"type": t, "description": d, **kw}


def tool(name, desc, props, req, risk="read_only", conf=False, scope="app.read"):
    return {"tool_id": name, "name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req, "additionalProperties": False},
            "execution": {"risk_level": risk, "requires_confirmation": conf, "permission_scopes": [scope],
                          "timeout_seconds": 15}}


def app(app_id, name, domain, desc, tools):
    return {"schema_version": "1.0", "app_id": app_id, "app_family_id": app_id, "app_version": "1.0.0",
            "name": name, "description": desc, "domain": domain,
            "instructions": f"Use the available tools to {desc[0].lower() + desc[1:]}", "tools": tools}


CUIS = ["mexican", "italian", "indian", "thai", "japanese", "american", "chinese", "mediterranean"]
SPK = ["kitchen", "living room", "bedroom", "everywhere"]
HHMM = "^[0-2][0-9]:[0-5][0-9]$"
apps = [
    app("snackrun", "Snackrun", "ecommerce", "Order food delivery from nearby restaurants.", [
        tool("search_restaurants", "Search nearby restaurants by dish or cuisine, optionally filtered by price and delivery time.",
             {"dish": P("string", "Dish or food the user wants, e.g. 'veggie burrito'."),
              "cuisine": P("string", "Cuisine type.", enum=CUIS),
              "max_price": P("number", "Maximum price per item in dollars.", minimum=1, maximum=200),
              "max_delivery_minutes": P("integer", "Maximum delivery time in minutes.", minimum=10, maximum=120)},
             ["dish"]),
        tool("view_menu", "Open a restaurant's menu, optionally only one menu section.",
             {"restaurant_name": P("string", "Restaurant name."),
              "section": P("string", "Menu section.", enum=["mains", "sides", "drinks", "desserts"])},
             ["restaurant_name"]),
        tool("add_to_cart", "Add a menu item from a restaurant to the cart.",
             {"restaurant_name": P("string", "Restaurant name."), "item_name": P("string", "Menu item name."),
              "quantity": P("integer", "How many.", minimum=1, maximum=20, default=1),
              "special_instructions": P("string", "Notes for the kitchen.")},
             ["restaurant_name", "item_name"], "low", False, "cart.write"),
        tool("checkout_order", "Place the order for everything in the cart and pay with the saved method.",
             {"tip_percent": P("integer", "Tip for the courier in percent.", minimum=0, maximum=50),
              "delivery_option": P("string", "Delivery speed.", enum=["standard", "priority", "scheduled"]),
              "scheduled_time": P("string", "Delivery time HH:MM when scheduled.", pattern=HHMM)},
             [], "high", True, "orders.write"),
        tool("track_order", "Show live courier status and ETA for an existing order.",
             {"order_id": P("string", "Order ID like SR-12345.", pattern="^SR-[0-9]{5}$")}, ["order_id"]),
        tool("rate_order", "Rate a delivered order and leave an optional comment.",
             {"order_id": P("string", "Order ID like SR-12345.", pattern="^SR-[0-9]{5}$"),
              "stars": P("integer", "Rating 1-5.", minimum=1, maximum=5),
              "comment": P("string", "Optional review text.")},
             ["order_id", "stars"], "low", False, "reviews.write")]),
    app("plantpal", "PlantPal", "smart_home", "Care for house plants with smart pots: watering, light and health checks.", [
        tool("water_plant", "Water a plant now through its smart pot.",
             {"plant_name": P("string", "Plant nickname."),
              "amount_ml": P("integer", "Water in millilitres.", minimum=20, maximum=2000)},
             ["plant_name"], "low", False, "pots.water"),
        tool("set_watering_schedule", "Set a recurring watering schedule for a plant.",
             {"plant_name": P("string", "Plant nickname."),
              "every_days": P("integer", "Water every N days.", minimum=1, maximum=30),
              "time_of_day": P("string", "Time HH:MM.", pattern=HHMM),
              "amount_ml": P("integer", "Water per session in millilitres.", minimum=20, maximum=2000)},
             ["plant_name", "every_days"], "low", False, "pots.schedule"),
        tool("check_soil_moisture", "Read the current soil moisture of a plant's pot.",
             {"plant_name": P("string", "Plant nickname.")}, ["plant_name"]),
        tool("diagnose_plant_health", "Diagnose a plant problem from a described symptom.",
             {"plant_name": P("string", "Plant nickname."),
              "symptom": P("string", "Observed symptom.",
                           enum=["yellow_leaves", "brown_tips", "drooping", "spots", "pests", "slow_growth"])},
             ["plant_name", "symptom"]),
        tool("adjust_grow_light", "Change a plant's grow-light brightness and daily hours.",
             {"plant_name": P("string", "Plant nickname."),
              "brightness_percent": P("integer", "Brightness 0-100.", minimum=0, maximum=100),
              "hours_per_day": P("integer", "Light hours per day.", minimum=0, maximum=18)},
             ["plant_name"], "low", False, "lights.write"),
        tool("add_plant", "Register a new plant with its species and room.",
             {"plant_name": P("string", "Nickname for the plant."), "species": P("string", "Species, e.g. 'monstera'."),
              "room_name": P("string", "Room.",
                             enum=["living room", "bedroom", "kitchen", "office", "balcony", "bathroom"])},
             ["plant_name", "species"], "low", False, "plants.write")]),
    app("tunebox", "TuneBox", "media", "Play music, build playlists and control playback on home speakers.", [
        tool("play_music", "Play a song, artist, album or genre on a speaker.",
             {"search_text": P("string", "What to play, e.g. a song or artist."),
              "speaker": P("string", "Speaker room.", enum=SPK), "shuffle": P("boolean", "Shuffle playback.")},
             ["search_text"], "low", False, "playback.write"),
        tool("create_playlist", "Create a new playlist, optionally seeded with a mood.",
             {"playlist_name": P("string", "Playlist name."),
              "mood": P("string", "Mood.", enum=["chill", "focus", "workout", "party", "sleep"])},
             ["playlist_name"], "low", False, "library.write"),
        tool("add_song_to_playlist", "Add a specific song to an existing playlist.",
             {"song_title": P("string", "Song title."), "artist": P("string", "Artist."),
              "playlist_name": P("string", "Playlist name.")},
             ["song_title", "playlist_name"], "low", False, "library.write"),
        tool("set_volume", "Set the volume of a speaker.",
             {"level_percent": P("integer", "Volume 0-100.", minimum=0, maximum=100),
              "speaker": P("string", "Speaker room.", enum=SPK)},
             ["level_percent"], "low", False, "playback.write"),
        tool("set_sleep_timer", "Stop playback automatically after some minutes.",
             {"minutes": P("integer", "Minutes until stop.", minimum=5, maximum=180)},
             ["minutes"], "low", False, "playback.write"),
        tool("find_lyrics", "Show the lyrics of a song.",
             {"song_title": P("string", "Song title."), "artist": P("string", "Artist.")}, ["song_title"])]),
]


def C(app_id, req, name, **args):
    return {"app_id": app_id, "request": req, "expected": {"name": name, "arguments": args}}


Q = [
    C("snackrun", "I'm craving a veggie burrito, anything under $15?", "search_restaurants", dish="veggie burrito", max_price=15),
    C("snackrun", "Find thai food that can get here within 30 minutes.", "search_restaurants", dish="thai food", cuisine="thai", max_delivery_minutes=30),
    C("snackrun", "Show me the desserts at Casa Verde.", "view_menu", restaurant_name="Casa Verde", section="desserts"),
    C("snackrun", "Put 2 Bean Bowls from Casa Verde in my cart.", "add_to_cart", restaurant_name="Casa Verde", item_name="Bean Bowl", quantity=2),
    C("snackrun", "Okay place the order with a 15% tip.", "checkout_order", tip_percent=15),
    C("snackrun", "Where is my order SR-48213?", "track_order", order_id="SR-48213"),
    C("snackrun", "Give order SR-48213 five stars, the food was hot.", "rate_order", order_id="SR-48213", stars=5, comment="the food was hot"),
    C("plantpal", "Give Fernando 250 ml of water.", "water_plant", plant_name="Fernando", amount_ml=250),
    C("plantpal", "Water Basil every 3 days at 08:00.", "set_watering_schedule", plant_name="Basil", every_days=3, time_of_day="08:00"),
    C("plantpal", "Is Monty's soil still wet?", "check_soil_moisture", plant_name="Monty"),
    C("plantpal", "Fernando has yellow leaves, what's wrong?", "diagnose_plant_health", plant_name="Fernando", symptom="yellow_leaves"),
    C("plantpal", "Turn Basil's grow light to 70% for 12 hours a day.", "adjust_grow_light", plant_name="Basil", brightness_percent=70, hours_per_day=12),
    C("plantpal", "I got a new monstera called Monty for the living room.", "add_plant", plant_name="Monty", species="monstera", room_name="living room"),
    C("tunebox", "Play some jazz in the kitchen.", "play_music", search_text="jazz", speaker="kitchen"),
    C("tunebox", "Make a playlist called Morning Run for workouts.", "create_playlist", playlist_name="Morning Run", mood="workout"),
    C("tunebox", "Add Blue Skies by Ella Fitzgerald to Sunday Mix.", "add_song_to_playlist", song_title="Blue Skies", artist="Ella Fitzgerald", playlist_name="Sunday Mix"),
    C("tunebox", "Turn the bedroom speaker down to 20%.", "set_volume", level_percent=20, speaker="bedroom"),
    C("tunebox", "Stop the music in 30 minutes.", "set_sleep_timer", minutes=30),
    C("tunebox", "What are the lyrics to Blue Skies?", "find_lyrics", song_title="Blue Skies"),
]

if __name__ == "__main__":
    for a in apps:
        with open(f"{a['app_id']}.json", "w", encoding="utf-8") as f:
            json.dump(a, f, indent=2, ensure_ascii=False)
    with open("queries.jsonl", "w", encoding="utf-8") as f:
        for q in Q:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(len(apps), "apps,", len(Q), "queries")
