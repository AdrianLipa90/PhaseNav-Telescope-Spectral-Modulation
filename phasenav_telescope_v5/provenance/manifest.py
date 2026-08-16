"""Repository/evidence SHA-256 manifest writer."""
from pathlib import Path
import hashlib, json

def build_manifest(root):
    root=Path(root); out={}
    for p in sorted(x for x in root.rglob("*") if x.is_file()):
        if p.name.endswith("manifest.json") or p.name.endswith("MANIFEST.sha256.json"): continue
        out[str(p.relative_to(root))]=hashlib.sha256(p.read_bytes()).hexdigest()
    return out

def write_manifest(root,path):
    data={"schema":"PHASENAV_TELESCOPE_CANONICAL_MANIFEST_V1","files":build_manifest(root)}
    Path(path).write_text(json.dumps(data,indent=2,sort_keys=True)+"\n")
    return data
__all__=["build_manifest","write_manifest"]
