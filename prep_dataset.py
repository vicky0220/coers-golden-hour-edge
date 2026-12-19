import json, subprocess
from pathlib import Path

RAW, OUT = Path("data/raw"), Path("data/clips")
OUT.mkdir(parents=True, exist_ok=True)

MANIFEST = [
    ("A01_rural_occluded",  "A1.mp4",  0, 35, "P1_CRITICAL", "rural", 14, "SUV hits 2W behind signboard"),
    ("A03_zebra_2w_down",   "A3.mp4",  0, 22, "P1_CRITICAL", "day",    4, "Car hits 2W at zebra; rider down"),
    ("A11_polo_pillar",     "A11.mp4", 0, 33, "P1_CRITICAL", "day",   12, "Polo hits pedestrian + shop pillar"),
    ("A13_rain_aramghar",   "A13.mp4", 36, 49, "P1_CRITICAL", "rain",  4, "Wet road; truck spins tempo"),
    ("A15_dawn_crush",      "A15.mp4", 0, 35, "P1_CRITICAL", "day",    9, "Pickup vs hatchback crush + smoke"),
    ("A18_night_wrongway",  "A18.mp4", 0, 22, "P1_CRITICAL", "night",  9, "Night highway head-on + fire"),
    ("A19_rural_2w_hero",   "A19.mp4", 0, 22, "P1_CRITICAL", "rural", 12, "Rural 2W high-speed ejection"),
    ("A20_night_ir_pillar", "A20.mp4", 0, 20, "P1_CRITICAL", "night",  9, "2:40 AM IR glare car hits pillar"),
    ("A02_bus_clutter",     "A2.mp4",  0, 34, "P2_SEVERE",   "day",    8, "Dense street bus strikes road user"),
    ("A05_truck_spin",      "A5.mp4",  0, 19, "P2_SEVERE",   "day",    8, "Truck clips sedan into 2 bikes"),
    ("A06_rural_distant",   "A6.mp4",  0, 30, "P2_SEVERE",   "rural", 13, "Distant rural Alto skids off road"),
    ("A07_night_glare",     "A7.mp4",  0, 23, "P2_SEVERE",   "night",  6, "Night junction glare 3-veh crash"),
    ("A08_night_2w",        "A8.mp4", 10, 42, "P2_SEVERE",   "night",  9, "Night urban 2W crash"),
    ("A10_swift_headon",    "A10.mp4", 0, 25, "P2_SEVERE",   "day",    2, "Highway shoulder 2-Swift head-on"),
    ("A04_flyover_skid",    "A4.mp4",  0, 23, "P3_MINOR",    "day",   13, "Flyover 2W skid; both walk away"),
    ("A09_urban_ped_walk",  "A9.mp4",  0, 20, "P3_MINOR",    "day",    4, "Bike clips ped; both stand up"),
    ("A12_scorpio_walk",    "A12.mp4", 0, 28, "P3_MINOR",    "rural", 14, "Scorpio vs bike; rider walks"),
    ("N01_janpath_peds",    "cam02_Traffic.mp4",  5,  30, "P0_FALSE_ALARM", "day", None, "Busy junction peds + weaving"),
    ("N02_janpath_heavy",   "cam02_Traffic.mp4", 38,  63, "P0_FALSE_ALARM", "day", None, "Busy junction bus + mixer turns"),
    ("N03_madhuram_mix",    "cam_06.mp4",         8,  33, "P0_FALSE_ALARM", "day", None, "Mixed cars + 2W weaving"),
    ("N04_madhuram_2w",     "cam_06.mp4",        48,  72, "P0_FALSE_ALARM", "day", None, "2W swarm + ped crossing"),
    ("N05_dethali_trucks",  "cam_21.MP4",        75, 105, "P0_FALSE_ALARM", "day", None, "Close truck/tanker overtaking"),
    ("N06_dethali_autos",   "cam_21.MP4",       150, 180, "P0_FALSE_ALARM", "day", None, "Autos + bus weaving"),
]

gt = []
for cid, src, s, e, tier, cond, crash_s, notes in MANIFEST:
    src_p, dst_p = RAW / src, OUT / f"{cid}.mp4"
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", str(s), "-i", str(src_p), "-t", str(e - s),
        "-c:v", "copy", "-an", "-avoid_negative_ts", "make_zero", str(dst_p)
    ]
    subprocess.run(cmd, check=True)
    gt.append({
        "clip_id": cid, "file": str(dst_p), "source_raw": src,
        "ground_truth_tier": tier, "is_crash": tier != "P0_FALSE_ALARM",
        "dispatch_ambulance_expected": tier in ("P1_CRITICAL", "P2_SEVERE"),
        "condition": cond, "crash_timestamp_s": crash_s, "notes": notes
    })
    print(f"[OK] {dst_p.name}")

Path("data/ground_truth.json").write_text(json.dumps(gt, indent=2))
print(f"Done: {len(gt)}/23 clips built")
