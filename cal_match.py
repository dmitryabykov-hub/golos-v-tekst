#!/usr/bin/env python3
"""Find the calendar event overlapping a recording. Read-only.
usage: cal_match.py <start_epoch> <end_epoch>  -> JSON {} or {title, start, end, location, attendees, note, calendar}"""
import sys, json, datetime as dt
sys.path.insert(0, "/opt/jarvis")
import cal  # noqa: E402

MSK = dt.timezone(dt.timedelta(hours=3))


def main():
    s, e = (dt.datetime.fromtimestamp(float(x), MSK) for x in sys.argv[1:3])
    _, cals = cal.calendar()
    best, best_ov = None, 0
    for c in cals:
        try:
            evs = c.search(start=s - dt.timedelta(hours=3), end=e + dt.timedelta(hours=1), event=True, expand=True)
        except Exception:
            continue
        for ev in evs:
            v = ev.vobject_instance.vevent
            a = v.dtstart.value
            if not isinstance(a, dt.datetime):
                continue  # all-day events are not meetings
            b = v.dtend.value if hasattr(v, "dtend") else a + dt.timedelta(hours=1)
            a, b = a.astimezone(MSK), b.astimezone(MSK)
            # overlap with 15 min slack on both sides
            ov = (min(b + dt.timedelta(minutes=15), e) - max(a - dt.timedelta(minutes=15), s)).total_seconds()
            if ov > best_ov:
                att = [str(x.value).replace("mailto:", "") for x in v.contents.get("attendee", [])]
                cn = [x.params.get("CN", [""])[0] for x in v.contents.get("attendee", [])]
                best_ov = ov
                best = {"title": str(v.summary.value) if hasattr(v, "summary") else "",
                        "start": a.strftime("%Y-%m-%d %H:%M"), "end": b.strftime("%H:%M"),
                        "location": str(v.location.value) if hasattr(v, "location") else "",
                        "attendees": [f"{n} <{m}>" if n else m for n, m in zip(cn, att)][:20],
                        "note": (str(v.description.value) if hasattr(v, "description") else "")[:800],
                        "calendar": c.name}
    print(json.dumps(best or {}, ensure_ascii=False))


if __name__ == "__main__":
    main()
