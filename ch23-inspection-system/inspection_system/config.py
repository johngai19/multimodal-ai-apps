"""YAML configuration -> validated dataclasses."""
from dataclasses import dataclass, field
from pathlib import Path
import yaml

class ConfigError(RuntimeError):
    pass

@dataclass
class Point:
    id: str
    device_image: str
    voice_note: str

@dataclass
class Config:
    service_name: str
    host: str
    port: int
    log_level: str
    points: list
    asr_model: str
    asr_initial_prompt: str
    sqlite_path: str
    report_dir: str

    def validate(self):
        if not self.points:
            raise ConfigError("at least one inspection point is required")
        ids = [p.id for p in self.points]
        if len(ids) != len(set(ids)):
            raise ConfigError("point ids must be unique")
        return self

def load_config(path):
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg = Config(
        service_name=raw["service"]["name"], host=raw["service"]["host"],
        port=int(raw["service"]["port"]), log_level=raw["service"]["log_level"],
        points=[Point(**p) for p in raw["points"]],
        asr_model=raw["asr"]["model"],
        asr_initial_prompt=raw["asr"]["initial_prompt"],
        sqlite_path=raw["storage"]["sqlite_path"],
        report_dir=raw["report"]["output_dir"])
    return cfg.validate()
