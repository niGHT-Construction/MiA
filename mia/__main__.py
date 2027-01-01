from pathlib import Path
import json
from . import __version__
from .config import MODALITIES, ModelConfig

def main():
    cases = json.loads((Path(__file__).resolve().parents[1] / "benchmarks" / "seed_cases.json").read_text(encoding="utf-8"))
    print(json.dumps({"project": "MiA", "version": __version__,
                      "state": "untrained_research_scaffold",
                      "planned_modalities": MODALITIES,
                      "experimental_config": vars(ModelConfig()),
                      "benchmark_cases": len(cases),
                      "generation_available": False}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
