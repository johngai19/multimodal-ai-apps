"""Configuration loading: YAML file -> typed dataclasses, with validation."""
import re
from dataclasses import dataclass, field
from pathlib import Path
import yaml

class ConfigError(RuntimeError):
    pass

@dataclass
class ExtractionCfg:
    vlm_enabled: bool = True
    vlm_model_env: str = "VLM_MODEL"
    agreement_threshold: int = 3
    fields: list = field(default_factory=lambda: ["model", "serial", "voltage", "power"])

@dataclass
class Config:
    service_name: str = "nameplate-recognition"
    host: str = "0.0.0.0"
    port: int = 8070
    log_level: str = "INFO"
    extraction: ExtractionCfg = field(default_factory=ExtractionCfg)
    sqlite_path: str = "./data/nameplates.db"
    serial_pattern: str = r"^SN\d{4}-\d{4}$"
    voltage_pattern: str = r"^\d{3}V$"
    power_pattern: str = r"^\d+(\.\d+)?kW$"

    def validate(self):
        if not (1 <= self.extraction.agreement_threshold <= len(self.extraction.fields)):
            raise ConfigError("agreement_threshold out of range")
        for pat in (self.serial_pattern, self.voltage_pattern, self.power_pattern):
            re.compile(pat)  # raises on a broken pattern
        return self

def load_config(path):
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg = Config(
        service_name=raw["service"]["name"], host=raw["service"]["host"],
        port=int(raw["service"]["port"]), log_level=raw["service"]["log_level"],
        extraction=ExtractionCfg(**raw["extraction"]),
        sqlite_path=raw["storage"]["sqlite_path"],
        serial_pattern=raw["validation"]["serial_pattern"],
        voltage_pattern=raw["validation"]["voltage_pattern"],
        power_pattern=raw["validation"]["power_pattern"])
    return cfg.validate()
