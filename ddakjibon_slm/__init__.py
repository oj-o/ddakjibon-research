"""딱지본 SLM: 1910~30년대 딱지본 소설에 적응한 한국어 언어모델과 옛 한글 도구."""
from .hangul import to_jamo, to_pua
__all__ = ["load", "to_jamo", "to_pua"]


def load(folder="release", device=None, base=None, **kw):
    from .model import load as _load
    return _load(folder, device, base, **kw)
