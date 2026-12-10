"""Phase 0 of "Text your home": manifests for five real services, and natural test requests.

The manifests follow each service's real interface as closely as a single-call agent allows:
  homeassistant  Home Assistant's Assist API for language models (intent tools such as HassTurnOn)
  weather        Open-Meteo, behind a small connector that geocodes a place name (the raw API wants lat/lon)
  gcalendar      Google Calendar API v3 (events.list / insert / quickAdd, freeBusy, calendarList)
  todoist        Todoist REST API v2 (tasks, projects)
  spotify        Spotify Web API (player endpoints, search)

Tools that need an id from an earlier call (update/delete an event, close a task, play a URI) are kept in the
manifests as realistic distractors, but no request targets them: they need multi-step use (Phase 1).

  python agent/phase0/build.py      -> agent/phase0/manifests/*.json, agent/phase0/requests.jsonl
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def S(desc, **kw):
    return {"type": "string", "description": desc, **kw}


def I(desc, lo=None, hi=None):
    d = {"type": "integer", "description": desc}
    if lo is not None:
        d["minimum"] = lo
    if hi is not None:
        d["maximum"] = hi
    return d


def N(desc, lo=None, hi=None):
    d = I(desc, lo, hi)
    d["type"] = "number"
    return d


def B(desc):
    return {"type": "boolean", "description": desc}


def A(desc, items):
    return {"type": "array", "description": desc, "items": items}


def tool(name, desc, props=None, required=(), scope="read"):
    return {"tool_id": name, "name": name, "description": desc,
            "parameters": {"type": "object", "properties": props or {}, "required": list(required),
                           "additionalProperties": False},
            "execution": {"risk_level": "low", "requires_confirmation": False,
                          "permission_scopes": [scope], "timeout_seconds": 20}}


def app(app_id, name, domain, desc, tools):
    return {"schema_version": "1.0", "app_id": app_id, "app_family_id": app_id, "app_version": "1.0.0",
            "name": name, "description": desc, "domain": domain,
            "instructions": f"Use the available tools to {desc[0].lower()}{desc[1:]}", "tools": tools}


# ----------------------------------------------------------------------------- Home Assistant
HA_DOMAINS = ["light", "switch", "fan", "cover", "climate", "lock", "media_player", "vacuum", "scene", "script"]
TARGET = {
    "name": S("Name of a device or entity."),
    "area": S("Name of an area."),
    "floor": S("Name of a floor."),
    "domain": A("Device domains to target.", {"type": "string", "enum": HA_DOMAINS}),
    "device_class": A("Device classes to target.", {"type": "string"}),
}


def tgt(*keys):
    return {k: TARGET[k] for k in keys}


homeassistant = app("homeassistant", "Home Assistant", "smart_home",
                    "Control the devices in the home: lights, climate, covers, locks, media, fans and lists.", [
    tool("HassTurnOn", "Turns on/opens/presses a device or entity. For locks, this performs a 'lock' action. "
         "Use for requests like 'turn on', 'activate', 'enable', or 'lock'.",
         tgt("name", "area", "floor", "domain", "device_class"), scope="control"),
    tool("HassTurnOff", "Turns off/closes a device or entity. For locks, this performs an 'unlock' action. "
         "Use for requests like 'turn off', 'deactivate', 'disable', or 'unlock'.",
         tgt("name", "area", "floor", "domain", "device_class"), scope="control"),
    tool("HassLightSet", "Sets the brightness percentage or color of a light.",
         {**tgt("name", "area", "floor"), "brightness": I("Brightness percentage.", 0, 100),
          "color": S("Color name."), "temperature": I("Color temperature in Kelvin.", 1500, 7000)},
         scope="control"),
    tool("HassClimateSetTemperature", "Sets the target temperature of a climate device or entity.",
         {**tgt("name", "area", "floor"), "temperature": N("Target temperature.")}, ["temperature"], "control"),
    tool("HassSetPosition", "Sets the position of a device or entity, such as a cover, blind or garage door.",
         {**tgt("name", "area", "floor"), "position": I("Position percentage, 0 is closed and 100 is open.", 0, 100)},
         ["position"], "control"),
    tool("HassFanSetSpeed", "Sets a fan's speed by percentage.",
         {**tgt("name", "area", "floor"), "percentage": I("Fan speed percentage.", 0, 100)}, ["percentage"], "control"),
    tool("HassMediaPause", "Pauses a media player.", tgt("name", "area", "floor"), scope="control"),
    tool("HassMediaUnpause", "Resumes a media player.", tgt("name", "area", "floor"), scope="control"),
    tool("HassMediaNext", "Skips a media player to the next item.", tgt("name", "area", "floor"), scope="control"),
    tool("HassSetVolume", "Sets the volume percentage of a media player.",
         {**tgt("name", "area", "floor"), "volume_level": I("Volume percentage.", 0, 100)}, ["volume_level"], "control"),
    tool("HassListAddItem", "Add item to a todo list.",
         {"item": S("The item to add."), "name": S("Name of the list.")}, ["item", "name"], "control"),
    tool("HassVacuumStart", "Starts a vacuum.", tgt("name", "area", "floor"), scope="control"),
    tool("GetLiveContext", "Provides real-time information about the CURRENT state, value, or mode of devices, "
         "sensors, entities, or areas. Use this tool for questions about the current state of the home."),
])

# ----------------------------------------------------------------------------- Weather (Open-Meteo)
UNIT = S("Temperature unit.", enum=["celsius", "fahrenheit"])
LOC = S("Place name, e.g. a city.")
weather = app("weather", "Weather", "weather",
              "Look up current weather, forecasts and air quality for any place (Open-Meteo).", [
    tool("get_current_weather", "Current temperature, precipitation and wind for a place.",
         {"location": LOC, "temperature_unit": UNIT}, ["location"]),
    tool("get_daily_forecast", "Daily forecast for a place: temperature range, precipitation and wind.",
         {"location": LOC, "forecast_days": I("Number of days to forecast.", 1, 16), "temperature_unit": UNIT},
         ["location"]),
    tool("get_hourly_forecast", "Hour-by-hour forecast for a place.",
         {"location": LOC, "forecast_hours": I("Number of hours to forecast.", 1, 48), "temperature_unit": UNIT},
         ["location"]),
    tool("get_air_quality", "Current air quality index and pollen for a place.", {"location": LOC}, ["location"]),
])

# ----------------------------------------------------------------------------- Google Calendar
CAL = S("Calendar identifier. Use 'primary' for the user's main calendar.")
DT = lambda d: S(d, format="date-time")  # noqa: E731
gcalendar = app("gcalendar", "Google Calendar", "productivity",
                "Manage the user's Google Calendar events and availability.", [
    tool("list_events", "Returns events on the specified calendar.",
         {"calendar_id": CAL, "time_min": DT("Lower bound (inclusive) for an event's end time."),
          "time_max": DT("Upper bound (exclusive) for an event's start time."),
          "q": S("Free text search terms to find events."), "max_results": I("Maximum number of events.", 1, 250)},
         ["calendar_id"]),
    tool("create_event", "Creates an event.",
         {"calendar_id": CAL, "summary": S("Title of the event."), "start": DT("Start time."), "end": DT("End time."),
          "location": S("Location of the event."), "description": S("Description of the event."),
          "attendees": A("The attendees of the event.",
                         {"type": "object", "properties": {"email": S("The attendee's email address.")},
                          "required": ["email"], "additionalProperties": False})},
         ["calendar_id", "summary", "start", "end"], "write"),
    tool("quick_add", "Creates an event based on a simple text string, which may contain relative dates "
         "such as 'tomorrow at 5pm'.", {"calendar_id": CAL, "text": S("The text describing the event.")},
         ["calendar_id", "text"], "write"),
    tool("update_event", "Updates an event.",
         {"calendar_id": CAL, "event_id": S("Event identifier."), "summary": S("Title of the event."),
          "start": DT("Start time."), "end": DT("End time."), "location": S("Location of the event.")},
         ["calendar_id", "event_id"], "write"),
    tool("delete_event", "Deletes an event.", {"calendar_id": CAL, "event_id": S("Event identifier.")},
         ["calendar_id", "event_id"], "write"),
    tool("query_freebusy", "Returns free/busy information for a set of calendars.",
         {"time_min": DT("Start of the interval."), "time_max": DT("End of the interval."),
          "calendar_ids": A("Calendars to query.", {"type": "string"})}, ["time_min", "time_max"]),
    tool("list_calendars", "Returns the calendars on the user's calendar list."),
])

# ----------------------------------------------------------------------------- Todoist
TID = S("ID of the task.")
COLORS = ["berry_red", "red", "orange", "yellow", "olive_green", "lime_green", "green", "mint_green", "teal",
          "sky_blue", "light_blue", "blue", "grape", "violet", "lavender", "magenta", "salmon", "charcoal",
          "grey", "taupe"]
todoist = app("todoist", "Todoist", "productivity", "Manage the user's Todoist tasks and projects.", [
    tool("create_task", "Creates a new task.",
         {"content": S("Task content."), "description": S("A description for the task."),
          "due_string": S("Human defined task due date, e.g. 'next Monday' or 'every month on the 1st'."),
          "due_date": S("Specific date in YYYY-MM-DD format.", format="date"),
          "priority": I("Task priority from 1 (normal) to 4 (urgent).", 1, 4),
          "labels": A("The task's labels.", {"type": "string"}), "project_id": S("Task project ID.")},
         ["content"], "write"),
    tool("get_active_tasks", "Returns active tasks, optionally filtered.",
         {"project_id": S("Filter tasks by project ID."), "label": S("Filter tasks by label name."),
          "filter": S("Filter by any supported filter, e.g. 'today' or 'overdue'.")}),
    tool("update_task", "Updates a task.",
         {"task_id": TID, "content": S("Task content."), "due_string": S("Human defined task due date."),
          "priority": I("Task priority from 1 (normal) to 4 (urgent).", 1, 4)}, ["task_id"], "write"),
    tool("close_task", "Closes (completes) a task.", {"task_id": TID}, ["task_id"], "write"),
    tool("reopen_task", "Reopens a completed task.", {"task_id": TID}, ["task_id"], "write"),
    tool("delete_task", "Deletes a task.", {"task_id": TID}, ["task_id"], "write"),
    tool("get_projects", "Returns all of the user's projects."),
    tool("create_project", "Creates a new project.",
         {"name": S("Name of the project."), "color": S("The color of the project icon.", enum=COLORS),
          "is_favorite": B("Whether the project is a favorite.")}, ["name"], "write"),
])

# ----------------------------------------------------------------------------- Spotify
DEV = S("The id of the device this command is targeting.")
spotify = app("spotify", "Spotify", "media", "Control Spotify playback and search the Spotify catalog.", [
    tool("search", "Get Spotify catalog information about albums, artists, playlists or tracks that match a "
         "keyword string.",
         {"q": S("Search query."), "type": A("Item types to search across.", {
             "type": "string", "enum": ["album", "artist", "playlist", "track", "show", "episode", "audiobook"]}),
          "limit": I("Maximum number of results.", 1, 50)}, ["q", "type"]),
    tool("start_playback", "Start a new context or resume current playback on the user's active device.",
         {"context_uri": S("Spotify URI of the context to play."),
          "uris": A("Spotify track URIs to play.", {"type": "string"}), "device_id": DEV}, scope="control"),
    tool("pause_playback", "Pause playback on the user's account.", {"device_id": DEV}, scope="control"),
    tool("skip_to_next", "Skips to next track in the user's queue.", {"device_id": DEV}, scope="control"),
    tool("skip_to_previous", "Skips to previous track in the user's queue.", {"device_id": DEV}, scope="control"),
    tool("set_playback_volume", "Set the volume for the user's current playback device.",
         {"volume_percent": I("The volume to set.", 0, 100), "device_id": DEV}, ["volume_percent"], "control"),
    tool("toggle_playback_shuffle", "Toggle shuffle on or off for user's playback.",
         {"state": B("true: shuffle user's playback; false: do not shuffle."), "device_id": DEV},
         ["state"], "control"),
    tool("set_repeat_mode", "Set the repeat mode for the user's playback.",
         {"state": S("track will repeat the current track, context the current context, off turns repeat off.",
                     enum=["track", "context", "off"]), "device_id": DEV}, ["state"], "control"),
    tool("add_item_to_playback_queue", "Add an item to the end of the user's current playback queue.",
         {"uri": S("The URI of the item to add to the queue."), "device_id": DEV}, ["uri"], "control"),
    tool("get_currently_playing_track", "Get the object currently being played on the user's Spotify account.",
         {"market": S("An ISO 3166-1 alpha-2 country code.")}),
])

APPS = [homeassistant, weather, gcalendar, todoist, spotify]


# ----------------------------------------------------------------------------- requests
def R(app_id, text, name, args=None, *alts):
    """alts: other calls that are equally correct, as (name, args) pairs."""
    exp = [{"name": name, "arguments": args or {}}] + [{"name": n, "arguments": a} for n, a in alts]
    return {"app_id": app_id, "request": text, "expected": exp[0], "also_ok": exp[1:]}


D = "2026-12-"
REQUESTS = [
    # Home Assistant
    R("homeassistant", "Turn on the kitchen lights", "HassTurnOn", {"area": "kitchen", "domain": ["light"]}),
    R("homeassistant", "Switch off everything in the bedroom", "HassTurnOff", {"area": "bedroom"}),
    R("homeassistant", "Dim the living room lights to 30 percent", "HassLightSet",
      {"area": "living room", "brightness": 30}),
    R("homeassistant", "Make the desk lamp blue", "HassLightSet", {"name": "desk lamp", "color": "blue"}),
    R("homeassistant", "Set the hallway thermostat to 21 degrees", "HassClimateSetTemperature",
      {"area": "hallway", "temperature": 21}, ("HassClimateSetTemperature", {"name": "hallway thermostat", "temperature": 21})),
    R("homeassistant", "Lock the front door", "HassTurnOn", {"name": "front door"}),
    R("homeassistant", "Open the garage door halfway", "HassSetPosition", {"name": "garage door", "position": 50}),
    R("homeassistant", "Pause the music in the office", "HassMediaPause", {"area": "office"}),
    R("homeassistant", "Turn the TV volume down to 15", "HassSetVolume", {"name": "TV", "volume_level": 15}),
    R("homeassistant", "Add oat milk to my shopping list", "HassListAddItem", {"item": "oat milk", "name": "shopping list"},
      ("HassListAddItem", {"item": "oat milk", "name": "shopping"})),
    R("homeassistant", "Start vacuuming the kitchen", "HassVacuumStart", {"area": "kitchen"}),
    R("homeassistant", "Set the bedroom fan to 40 percent", "HassFanSetSpeed", {"area": "bedroom", "percentage": 40}),
    R("homeassistant", "Is the garage door open right now?", "GetLiveContext", {}),
    # Weather
    R("weather", "What's the weather like in Amherst right now?", "get_current_weather", {"location": "Amherst"}),
    R("weather", "How hot is it in Boston in Fahrenheit?", "get_current_weather",
      {"location": "Boston", "temperature_unit": "fahrenheit"}),
    R("weather", "Will it rain in Northampton this week?", "get_daily_forecast",
      {"location": "Northampton", "forecast_days": 7}),
    R("weather", "Give me the 3-day forecast for New York", "get_daily_forecast",
      {"location": "New York", "forecast_days": 3}),
    R("weather", "What will the weather be in Amherst over the next 6 hours?", "get_hourly_forecast",
      {"location": "Amherst", "forecast_hours": 6}),
    R("weather", "Is the air quality bad in Springfield today?", "get_air_quality", {"location": "Springfield"}),
    R("weather", "What's the 10-day forecast for Seattle in Celsius?", "get_daily_forecast",
      {"location": "Seattle", "forecast_days": 10, "temperature_unit": "celsius"}),
    R("weather", "Is it windy in Worcester at the moment?", "get_current_weather", {"location": "Worcester"}),
    # Google Calendar
    R("gcalendar", "Add Team standup to my calendar on December 14 from 9 to 9:30 am", "create_event",
      {"summary": "Team standup", "start": D + "14T09:00:00", "end": D + "14T09:30:00"}),
    R("gcalendar", "What's on my calendar on December 15?", "list_events", {"time_min": D + "15T00:00:00"}),
    R("gcalendar", "Schedule lunch with Priya at Antonio's on December 16 from 12 to 1 pm", "create_event",
      {"summary": "Lunch with Priya", "start": D + "16T12:00:00", "end": D + "16T13:00:00", "location": "Antonio's"}),
    R("gcalendar", "Invite alex@umass.edu to a project review on December 17 from 2 to 3 pm", "create_event",
      {"summary": "Project review", "start": D + "17T14:00:00", "end": D + "17T15:00:00",
       "attendees": [{"email": "alex@umass.edu"}]}),
    R("gcalendar", "Am I free on December 18 between 10 am and noon?", "query_freebusy",
      {"time_min": D + "18T10:00:00", "time_max": D + "18T12:00:00"}),
    R("gcalendar", "Find my meetings about the budget", "list_events", {"q": "budget"}),
    R("gcalendar", "Add dinner with mom next Friday at 7pm", "quick_add", {"text": "dinner with mom next Friday at 7pm"}),
    R("gcalendar", "Show me all my calendars", "list_calendars", {}),
    R("gcalendar", "Put Dentist on my calendar for December 21 at 3 pm for an hour, at Amherst Dental", "create_event",
      {"summary": "Dentist", "start": D + "21T15:00:00", "end": D + "21T16:00:00", "location": "Amherst Dental"}),
    R("gcalendar", "List my next 5 events after December 20", "list_events",
      {"time_min": D + "20T00:00:00", "max_results": 5}),
    # Todoist
    R("todoist", "Remind me to call the landlord tomorrow", "create_task",
      {"content": "Call the landlord", "due_string": "tomorrow"}),
    R("todoist", "Add 'submit 690D report' due December 15 with urgent priority", "create_task",
      {"content": "submit 690D report", "due_date": "2026-12-15", "priority": 4},
      ("create_task", {"content": "submit 690D report", "due_string": "December 15", "priority": 4})),
    R("todoist", "What's on my to-do list for today?", "get_active_tasks", {"filter": "today"}),
    R("todoist", "Show me tasks labeled errands", "get_active_tasks", {"label": "errands"}),
    R("todoist", "Create a new project called Thesis", "create_project", {"name": "Thesis"}),
    R("todoist", "Make a project named Groceries in green and mark it as a favorite", "create_project",
      {"name": "Groceries", "color": "green", "is_favorite": True}),
    R("todoist", "Add buy oat milk to my to-do list with the label shopping", "create_task",
      {"content": "buy oat milk", "labels": ["shopping"]}),
    R("todoist", "Which projects do I have?", "get_projects", {}),
    R("todoist", "Add pay rent every month on the 1st", "create_task",
      {"content": "pay rent", "due_string": "every month on the 1st"}),
    R("todoist", "List my overdue tasks", "get_active_tasks", {"filter": "overdue"}),
    # Spotify
    R("spotify", "Pause the music", "pause_playback", {}),
    R("spotify", "Skip this song", "skip_to_next", {}),
    R("spotify", "Go back to the previous track", "skip_to_previous", {}),
    R("spotify", "Turn the volume up to 70", "set_playback_volume", {"volume_percent": 70}),
    R("spotify", "Shuffle my music", "toggle_playback_shuffle", {"state": True}),
    R("spotify", "Put this song on repeat", "set_repeat_mode", {"state": "track"}),
    R("spotify", "Turn off repeat", "set_repeat_mode", {"state": "off"}),
    R("spotify", "What song is playing right now?", "get_currently_playing_track", {}),
    R("spotify", "Find songs by Taylor Swift", "search", {"q": "Taylor Swift", "type": ["track"]},
      ("search", {"q": "artist:Taylor Swift", "type": ["track"]})),
    R("spotify", "Search for the album Abbey Road", "search", {"q": "Abbey Road", "type": ["album"]}),
]


def main():
    out = HERE / "manifests"
    out.mkdir(exist_ok=True)
    names = {}
    for m in APPS:
        (out / f"{m['app_id']}.json").write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        names[m["app_id"]] = {t["name"]: t for t in m["tools"]}
    for r in REQUESTS:  # every expected call must name a real tool and real parameters
        for e in [r["expected"]] + r["also_ok"]:
            t = names[r["app_id"]][e["name"]]
            bad = set(e["arguments"]) - set(t["parameters"]["properties"])
            assert not bad, (r["request"], bad)
    with open(HERE / "requests.jsonl", "w", encoding="utf-8") as f:
        for r in REQUESTS:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print({m["app_id"]: len(m["tools"]) for m in APPS}, len(REQUESTS), "requests")


if __name__ == "__main__":
    main()
