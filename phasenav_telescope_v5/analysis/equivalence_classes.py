"""Observational equivalence-class helpers."""
from dataclasses import dataclass

@dataclass(frozen=True)
class EquivalenceSignature:
    shift:int
    macro_R:float
    macro_Psi:float
    micro_phase:float
    micro_velocity:float
    winding:float
    preinstrument:float
    postinstrument:float
    receiver_correlation:float|None=None

    def as_tuple(self):
        return (self.macro_R,self.macro_Psi,self.micro_phase,self.micro_velocity,self.winding,self.preinstrument,self.postinstrument,self.receiver_correlation)

__all__=["EquivalenceSignature"]
