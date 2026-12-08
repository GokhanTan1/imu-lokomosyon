from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


@dataclass
class RawFilePair:
    subject: str
    session: str
    activity: str
    stem: str
    imu_path: Path
    cond_path: Path

    def to_row(self, base: Path) -> dict:
        d = asdict(self)
        d["imu_path"] = str(self.imu_path.relative_to(base))
        d["cond_path"] = str(self.cond_path.relative_to(base))
        return d


def _iter_subject_dirs(raw_root: Path) -> Iterable[Path]:
    for p in sorted(raw_root.iterdir()):
        if p.is_dir() and p.name.upper().startswith("AB"):
            yield p


def discover_raw_pairs(raw_root: Path) -> tuple[list[RawFilePair], list[dict]]:
    pairs: list[RawFilePair] = []
    warnings: list[dict] = []

    for subj_dir in _iter_subject_dirs(raw_root):
        subject = subj_dir.name
        for sess_dir in sorted(x for x in subj_dir.iterdir() if x.is_dir()):
            session = sess_dir.name
            for activity in ("levelground", "ramp", "stair"):
                act_dir = sess_dir / activity
                imu_dir = act_dir / "imu"
                cond_dir = act_dir / "conditions"
                if not (imu_dir.exists() and cond_dir.exists()):
                    continue

                imu_map = {p.stem: p for p in sorted(imu_dir.glob("*.csv"))}
                cond_map = {p.stem: p for p in sorted(cond_dir.glob("*.csv"))}

                for stem, imu_path in imu_map.items():
                    cond_path = cond_map.get(stem)
                    if cond_path is None:
                        warnings.append(
                            {
                                "type": "missing_condition",
                                "subject": subject,
                                "session": session,
                                "activity": activity,
                                "stem": stem,
                                "imu_path": str(imu_path.relative_to(raw_root)),
                            }
                        )
                        continue

                    pairs.append(
                        RawFilePair(
                            subject=subject,
                            session=session,
                            activity=activity,
                            stem=stem,
                            imu_path=imu_path,
                            cond_path=cond_path,
                        )
                    )

                for stem, cond_path in cond_map.items():
                    if stem in imu_map:
                        continue
                    warnings.append(
                        {
                            "type": "missing_imu",
                            "subject": subject,
                            "session": session,
                            "activity": activity,
                            "stem": stem,
                            "cond_path": str(cond_path.relative_to(raw_root)),
                        }
                    )

    return pairs, warnings
