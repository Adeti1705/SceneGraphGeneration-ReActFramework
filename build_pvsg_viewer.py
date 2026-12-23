"""Run with python3 build_pvsg_viewer.py, then open datasets/pvsg.html."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
folder = root / "datasets"
videos = {p.stem: p for p in folder.glob("*/videos/*") if p.suffix.lower() == ".mp4"}
records = json.loads((folder / "PVSG dataset.json").read_text())["data"]
clips = []
for record in records:
    path = videos.get(record["video_id"])
    if path:
        clips.append(dict(id=path.stem, src=path.relative_to(folder).as_posix(),
                          fps=record["meta"]["fps"], relations=record["relations"],
                          names={obj["object_id"]: obj["category"] for obj in record["objects"]}))
template = (root / "pvsg_viewer.html").read_text()
payload = json.dumps(clips, separators=(",", ":")).replace("<", r"\u003c")
target = folder / "pvsg.html"
target.write_text(template.replace("/*CLIPS*/[]", payload))
print(f"{len(clips)}/{len(records)} videos matched. Open {target}")
