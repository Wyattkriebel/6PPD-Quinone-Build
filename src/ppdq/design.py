"""Structure-guided redesign of a binding pocket around a docked ligand pose.

Given a scaffold, a docked pose of 6PPD-quinone and an empirical rotamer
library, every pocket-lining position is scanned over the design alphabet and
all observed rotamers. Each option is scored with the same Vina-style
function used for docking:

* interaction of the candidate side chain with the ligand, and
* interaction of that side chain with the fixed protein environment,
  which supplies the steric-clash and packing penalty.

Mutations are then accepted greedily, relative to the wild-type side chain in
its crystallographic conformation, with repacking passes so that accepted
mutations are re-optimised in each other's presence.

Deliberate limitations, which bound how far the output can be trusted:
the backbone is rigid, there is no explicit solvation or desolvation term,
no configurational entropy, and no angular hydrogen-bond geometry beyond a
distance window. The output is a ranked hypothesis for experimental or
higher-level computational follow-up, not a predicted affinity.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy.spatial import cKDTree

from . import hbond as hbond_mod
from . import scoring
from .pdbtools import THREE_TO_ONE, AtomArray
from .rotamers import BACKBONE, DESIGN_ALPHABET, RotamerLibrary, to_global
from .scoring import TypedAtoms

# Positions whose wild-type identity is left alone: glycine and proline shape
# the backbone, cysteine may be in a disulfide.
PROTECTED_WT = {"GLY", "PRO", "CYS"}

HBOND_MIN = 2.5   # A, heavy-atom donor...acceptor
HBOND_MAX = 3.5

# Charged side-chain tips. The Vina function has no desolvation term, so
# burying one of these in a hydrophobic pocket costs it nothing - and the
# first design run duly proposed I41D and L97E inside a lipid calyx. Real
# desolvation of an unpaired buried charge costs several kcal/mol, so the
# penalty below is applied explicitly, scaled by how buried the tip is.
CHARGED_TIPS = {
    "ASP": ("OD1", "OD2"),
    "GLU": ("OE1", "OE2"),
    "LYS": ("NZ",),
    "ARG": ("NE", "NH1", "NH2"),
}
# Cap on the credit a single side chain may earn for discriminating against
# 6PPD. Both ligand poses are frozen during the scan, so an uncapped term is
# gameable: a side chain can be grown straight into wherever the 6PPD pose
# happens to sit, scoring tens of kcal/mol of fake "selectivity" for a steric
# clash that a flexible ligand would simply avoid by re-posing. Observed in
# practice as A43W earning +30 kcal/mol while wrecking the real pocket.
DISCRIMINATION_CAP = 1.0

# Cost per natural-log unit of rotamer rarity. Short MD showed the designed
# A40R and V167W side chains - both rare rotamers - drifting out of their
# modelled positions within 0.5 ns, so commonly observed rotamers are
# preferred on the grounds that they are more likely to stay put.
ROTAMER_PRIOR_WEIGHT = 0.25

CHARGE_BURIAL_PENALTY = 2.5     # kcal/mol for a fully buried unpaired charge
BURIAL_SATURATION = 45          # neighbour atoms within 6 A counted as buried
SALT_BRIDGE_CUTOFF = 4.0        # A, tip-to-opposite-charge distance

OPPOSITE_CHARGE_ATOMS = {
    "ASP": ("OD1", "OD2"), "GLU": ("OE1", "OE2"),
    "LYS": ("NZ",), "ARG": ("NE", "NH1", "NH2"),
}
ACIDIC = {"ASP", "GLU"}
BASIC = {"LYS", "ARG"}


@dataclasses.dataclass
class Position:
    chain: str
    resseq: int
    wt: str
    n: np.ndarray
    ca: np.ndarray
    c: np.ndarray
    side_idx: np.ndarray      # indices into the scaffold AtomArray
    bb_idx: np.ndarray

    @property
    def label(self) -> str:
        return f"{THREE_TO_ONE.get(self.wt, 'X')}{self.resseq}"


@dataclasses.dataclass
class Option:
    resname: str
    rot_index: int
    coords: np.ndarray
    e_lig: float               # interaction with 6PPD-quinone
    e_env: float               # interaction with the fixed protein
    hbonds_to_quinone: int     # donors only, to a quinone carbonyl O
    e_counter: float = 0.0     # interaction with 6PPD (the parent)
    charge_penalty: float = 0.0
    hb_score: float = 0.0      # directional H-bond score to the carbonyls
    hb_strong: int = 0         # contacts scoring >= 0.5
    rotamer_penalty: float = 0.0  # log-odds prior from the rotamer library

    @property
    def total(self) -> float:
        """Physical score: ligand + environment + desolvation correction."""
        return self.e_lig + self.e_env + self.charge_penalty

    @property
    def discrimination(self) -> float:
        """How much better this side chain treats 6PPD-Q than 6PPD.

        Positive is good: the parent compound is bound less well. Clamped to
        ``DISCRIMINATION_CAP`` because the counter-ligand pose is frozen
        during the scan - see the note on that constant.
        """
        raw = self.e_counter - self.e_lig
        return float(min(max(raw, 0.0), DISCRIMINATION_CAP))

    @property
    def raw_discrimination(self) -> float:
        """Unclamped value, kept for reporting only."""
        return self.e_counter - self.e_lig


@dataclasses.dataclass
class Mutation:
    position: Position
    to: str
    option: Option
    wt_total: float
    wt_hbonds: int

    @property
    def delta(self) -> float:
        return self.option.total - self.wt_total

    @property
    def name(self) -> str:
        return (f"{THREE_TO_ONE.get(self.position.wt, 'X')}"
                f"{self.position.resseq}"
                f"{THREE_TO_ONE.get(self.to, 'X')}")

    def to_dict(self) -> dict:
        return {
            "mutation": self.name,
            "chain": self.position.chain,
            "resseq": self.position.resseq,
            "from": self.position.wt,
            "to": self.to,
            "rotamer_index": self.option.rot_index,
            "delta_total": round(self.delta, 2),
            "e_ligand": round(self.option.e_lig, 2),
            "e_environment": round(self.option.e_env, 2),
            "wt_total": round(self.wt_total, 2),
            "hbonds_to_quinone_O": self.option.hbonds_to_quinone,
            "wt_hbonds_to_quinone_O": self.wt_hbonds,
            "directional_hbond_score": round(self.option.hb_score, 2),
            "directional_hbonds_strong": self.option.hb_strong,
            "rotamer_penalty": round(self.option.rotamer_penalty, 2),
            "e_6PPD_counter": round(self.option.e_counter, 2),
            "discrimination_vs_6PPD": round(self.option.discrimination, 2),
            "charge_desolvation_penalty": round(self.option.charge_penalty, 2),
        }


# --------------------------------------------------------------------------
# Position selection
# --------------------------------------------------------------------------

def find_positions(
    atoms: AtomArray,
    lig_coords: np.ndarray,
    cutoff: float = 6.5,
    require_pointing: bool = True,
) -> list[Position]:
    """Pocket-lining residues whose side chain faces the ligand."""
    tree = cKDTree(lig_coords)
    groups: dict[tuple, list[int]] = {}
    for i in range(len(atoms)):
        groups.setdefault(
            (atoms.chain_ids[i], int(atoms.res_seqs[i]), atoms.res_names[i]), []
        ).append(i)

    out: list[Position] = []
    for (chain, resseq, resname), idxs in sorted(groups.items(),
                                                 key=lambda kv: kv[0][1]):
        idxs = np.asarray(idxs)
        names = {atoms.atom_names[i]: i for i in idxs}
        if not {"N", "CA", "C"} <= set(names):
            continue
        ca = atoms.coords[names["CA"]]
        side_idx = np.array([i for i in idxs
                             if atoms.atom_names[i] not in BACKBONE])
        bb_idx = np.array([i for i in idxs if atoms.atom_names[i] in BACKBONE])

        probe = atoms.coords[side_idx] if len(side_idx) else ca[None, :]
        if tree.query(probe)[0].min() > cutoff:
            continue

        if require_pointing and len(side_idx):
            cb = atoms.coords[names["CB"]] if "CB" in names else probe[0]
            direction = cb - ca
            nrm = np.linalg.norm(direction)
            if nrm > 1e-6:
                to_lig = lig_coords.mean(axis=0) - ca
                cosang = float(direction @ to_lig /
                               (nrm * (np.linalg.norm(to_lig) + 1e-9)))
                if cosang < -0.1:        # side chain points away from the site
                    continue

        out.append(Position(
            chain=str(chain), resseq=int(resseq), wt=str(resname),
            n=atoms.coords[names["N"]], ca=ca, c=atoms.coords[names["C"]],
            side_idx=side_idx, bb_idx=bb_idx,
        ))
    return out


# --------------------------------------------------------------------------
# Scoring one side-chain option
# --------------------------------------------------------------------------

def _as_atom_array(resname: str, names: list[str], coords: np.ndarray,
                   chain: str, resseq: int) -> AtomArray:
    n = len(names)
    return AtomArray(
        coords=coords,
        elements=np.array([nm[0] for nm in names], dtype="<U2"),
        atom_names=np.array(names, dtype="<U4"),
        res_names=np.array([resname] * n, dtype="<U3"),
        res_seqs=np.array([resseq] * n, dtype=int),
        chain_ids=np.array([chain] * n, dtype="<U1"),
    )


def _count_hbonds(side: TypedAtoms, acceptor_coords: np.ndarray) -> int:
    """Hydrogen bonds donated by a side chain to the quinone carbonyls.

    Only genuine donors count. An earlier version also counted the side
    chain's own acceptors, which made a glutamate carboxylate sitting 3 A
    from a carbonyl oxygen look like a favourable contact when two acceptors
    in contact actually repel each other.
    """
    if not len(acceptor_coords):
        return 0
    donors = side.coords[side.donor]
    if not len(donors):
        return 0
    d = np.linalg.norm(donors[:, None, :] - acceptor_coords[None, :, :], axis=-1)
    return int(((d >= HBOND_MIN) & (d <= HBOND_MAX)).sum())


def charge_burial_penalty(
    side: AtomArray,
    env_coords: np.ndarray,
    env_res: np.ndarray,
    env_names: np.ndarray,
) -> float:
    """Desolvation cost of burying an unpaired charged side chain.

    The Vina function has no desolvation term, so without this a buried
    aspartate or glutamate in a hydrophobic pocket scores as a free win.
    The penalty scales with how enclosed the charged tip is and is waived
    where the tip forms a salt bridge with an opposite charge.
    """
    resname = str(side.res_names[0])
    tips = CHARGED_TIPS.get(resname)
    if not tips:
        return 0.0
    tip_mask = np.isin(side.atom_names, list(tips))
    if not tip_mask.any():
        return 0.0
    tip_coords = side.coords[tip_mask]

    d = np.linalg.norm(env_coords[None, :, :] - tip_coords[:, None, :], axis=-1)
    n_near = int((d < 6.0).sum())
    burial = min(1.0, n_near / (BURIAL_SATURATION * len(tip_coords)))

    # Salt bridge with an opposite charge relieves the desolvation cost.
    want = ACIDIC if resname in BASIC else BASIC if resname in ACIDIC else set()
    paired = False
    if want:
        cand = np.zeros(len(env_coords), dtype=bool)
        for res in want:
            for nm in OPPOSITE_CHARGE_ATOMS[res]:
                cand |= (env_res == res) & (env_names == nm)
        if cand.any():
            dd = np.linalg.norm(
                env_coords[cand][None, :, :] - tip_coords[:, None, :], axis=-1
            )
            paired = bool((dd < SALT_BRIDGE_CUTOFF).any())

    return CHARGE_BURIAL_PENALTY * burial * (0.25 if paired else 1.0)


def directional_hbonds(side: AtomArray, quinone_o: np.ndarray,
                       backbone: dict[str, np.ndarray] | None = None):
    """Directional H-bond score from a side chain to the quinone carbonyls.

    Replaces the distance-only count. Hydrogens are placed explicitly and
    rotatable donors are oriented towards the acceptors, so the score
    responds to angle - which the Vina H-bond term cannot.

    ``backbone`` supplies N/CA/C. Serine and threonine hydroxyl hydrogens are
    positioned relative to CA, which is not a side-chain atom, so without it
    those donors silently score zero.
    """
    resname = str(side.res_names[0])
    coords = {str(side.atom_names[i]): side.coords[i]
              for i in range(len(side))}
    if backbone:
        for name, xyz in backbone.items():
            coords.setdefault(name, xyz)
    return hbond_mod.side_chain_hbonds(resname, coords, quinone_o)


def score_option(
    side: AtomArray,
    lig: TypedAtoms,
    env: TypedAtoms,
    quinone_o: np.ndarray,
    counter: TypedAtoms | None = None,
    env_meta: tuple[np.ndarray, np.ndarray] | None = None,
    backbone: dict[str, np.ndarray] | None = None,
) -> tuple[float, float, int, float, float, float, int]:
    typed = scoring.type_protein(side)
    e_lig = float(scoring.score_pair_lists(typed, lig))
    e_env = float(scoring.score_pair_lists(typed, env))
    nhb = _count_hbonds(typed, quinone_o)          # kept for comparison only
    hb_score, hb_strong, _ = directional_hbonds(side, quinone_o,
                                                backbone=backbone)
    e_counter = (
        float(scoring.score_pair_lists(typed, counter)) if counter is not None
        else 0.0
    )
    penalty = 0.0
    if env_meta is not None:
        penalty = charge_burial_penalty(side, env.coords, env_meta[0], env_meta[1])
    return e_lig, e_env, nhb, e_counter, penalty, hb_score, hb_strong


def enumerate_options(
    pos: Position,
    lib: RotamerLibrary,
    lig: TypedAtoms,
    env: TypedAtoms,
    quinone_o: np.ndarray,
    alphabet: tuple[str, ...] = DESIGN_ALPHABET,
    max_rotamers: int | None = None,
    counter: TypedAtoms | None = None,
    env_meta: tuple[np.ndarray, np.ndarray] | None = None,
    rank: "callable | None" = None,
) -> dict[str, Option]:
    """Best rotamer of each amino-acid type at one position."""
    key = rank or (lambda o: o.total)
    best: dict[str, Option] = {}
    for resname in alphabet:
        if resname not in lib.rotamers:
            continue
        names = lib.atom_names[resname]
        rots = lib.rotamers[resname]
        pops = lib.populations[resname]
        if max_rotamers:
            rots = rots[:max_rotamers]
        p_max = float(pops.max()) if len(pops) else 1.0
        for ri, local in enumerate(rots):
            coords = to_global(local, pos.n, pos.ca, pos.c)
            arr = _as_atom_array(resname, names, coords, pos.chain, pos.resseq)
            e_lig, e_env, nhb, e_cnt, pen, hb, hbs = score_option(
                arr, lig, env, quinone_o, counter=counter, env_meta=env_meta,
                backbone={"N": pos.n, "CA": pos.ca, "C": pos.c},
            )
            # Rare rotamers are the ones MD showed drifting, so charge them a
            # log-odds penalty against the most common rotamer of that type.
            p = float(pops[ri]) if ri < len(pops) else 1.0
            rot_pen = ROTAMER_PRIOR_WEIGHT * float(
                np.log(max(p_max, 1.0) / max(p, 1.0)))
            opt = Option(resname, ri, coords, e_lig, e_env, nhb,
                         e_counter=e_cnt, charge_penalty=pen,
                         hb_score=hb, hb_strong=hbs,
                         rotamer_penalty=rot_pen)
            cur = best.get(resname)
            if cur is None or key(opt) < key(cur):
                best[resname] = opt
    return best


# --------------------------------------------------------------------------
# The design loop
# --------------------------------------------------------------------------

def _env_for(
    atoms: AtomArray,
    exclude_side_idx: set[int],
    extra: list[tuple[str, list[str], np.ndarray]] | None = None,
):
    """Fixed environment: everything except the side chains being designed.

    Returns the typed atoms plus the residue/atom-name arrays aligned with
    them, which the charge-burial penalty needs to spot salt-bridge partners.
    """
    mask = np.ones(len(atoms), dtype=bool)
    if exclude_side_idx:
        mask[np.fromiter(exclude_side_idx, dtype=int)] = False
    base = atoms.subset(mask)
    parts = [scoring.type_protein(base)]
    res_names = [base.res_names]
    atom_names = [base.atom_names]
    for resname, names, coords in (extra or []):
        arr = _as_atom_array(resname, names, coords, "X", 0)
        parts.append(scoring.type_protein(arr))
        res_names.append(arr.res_names)
        atom_names.append(arr.atom_names)
    return (
        scoring.concat(*parts),
        np.concatenate(res_names),
        np.concatenate(atom_names),
    )


def design_pocket(
    atoms: AtomArray,
    lig: TypedAtoms,
    quinone_o: np.ndarray,
    lib: RotamerLibrary,
    positions: list[Position] | None = None,
    hbond_bonus: float = 0.5,
    accept_threshold: float = -0.35,
    max_mutations: int = 12,
    passes: int = 3,
    max_rotamers: int | None = None,
    counter: TypedAtoms | None = None,
    selectivity_weight: float = 1.0,
    verbose: bool = False,
) -> tuple[list[Mutation], list[dict]]:
    """Greedy pocket redesign with repacking passes.

    ``hbond_bonus`` adds a reward per hydrogen bond made to a quinone
    carbonyl oxygen. These carbonyls are absent from the parent compound
    6PPD, so rewarding them is what drives selectivity rather than raw
    affinity. It is applied only to the *selection* objective and is reported
    separately from the Vina score so the two never get conflated.
    """
    if positions is None:
        positions = find_positions(atoms, lig.coords)
    candidates = [p for p in positions if p.wt not in PROTECTED_WT]

    designed_side = {i for p in candidates for i in p.side_idx}
    accepted: dict[int, Mutation] = {}
    trace: list[dict] = []

    for it in range(passes):
        changed = False
        for pos in candidates:
            # Environment excludes all designable side chains, then adds back
            # the accepted mutant side chains and untouched wild-type ones.
            extra: list[tuple[str, list[str], np.ndarray]] = []
            for other in candidates:
                if other.resseq == pos.resseq and other.chain == pos.chain:
                    continue
                mut = accepted.get(other.resseq)
                if mut is not None:
                    extra.append((mut.to, lib.atom_names[mut.to],
                                  mut.option.coords))
                elif len(other.side_idx):
                    extra.append((other.wt,
                                  [str(atoms.atom_names[i]) for i in other.side_idx],
                                  atoms.coords[other.side_idx]))
            env, env_res, env_names = _env_for(atoms, designed_side, extra)
            env_meta = (env_res, env_names)

            def objective(o: Option) -> float:
                """Selection objective.

                Physical score, minus a reward for **directional** hydrogen
                bonds to the quinone carbonyls, minus a reward for
                discriminating against the parent compound, plus a prior
                against rare rotamers.

                The hydrogen-bond term is the geometric score from
                :mod:`ppdq.hbond`, not the old distance-only count. Vina's
                own H-bond term has no angular dependence, so without this
                the objective is blind to whether a donor actually points at
                the carbonyl - which is how the first design round produced
                contacts at 48 and 94 degrees.

                The rewards are kept out of ``Option.total`` so the reported
                Vina score is never contaminated by them.
                """
                return (
                    o.total
                    + o.rotamer_penalty
                    - hbond_bonus * o.hb_score
                    - selectivity_weight * o.discrimination
                )

            # Wild-type reference, using the crystallographic side chain.
            if len(pos.side_idx):
                wt_arr = atoms.subset(np.isin(np.arange(len(atoms)), pos.side_idx))
                (wt_lig, wt_env, wt_hb, wt_cnt, wt_pen,
                 wt_hbs, wt_strong) = score_option(
                    wt_arr, lig, env, quinone_o, counter=counter,
                    env_meta=env_meta,
                    backbone={"N": pos.n, "CA": pos.ca, "C": pos.c},
                )
                wt_opt = Option(pos.wt, -1, atoms.coords[pos.side_idx],
                                wt_lig, wt_env, wt_hb,
                                e_counter=wt_cnt, charge_penalty=wt_pen,
                                hb_score=wt_hbs, hb_strong=wt_strong)
            else:
                wt_opt = Option(pos.wt, -1, np.zeros((0, 3)), 0.0, 0.0, 0)
            wt_total, wt_hb = wt_opt.total, wt_opt.hbonds_to_quinone

            options = enumerate_options(
                pos, lib, lig, env, quinone_o, max_rotamers=max_rotamers,
                counter=counter, env_meta=env_meta, rank=objective,
            )
            if not options:
                continue

            wt_obj = objective(wt_opt)
            best_res = min(options, key=lambda r: objective(options[r]))
            best = options[best_res]
            gain = objective(best) - wt_obj

            if best_res == pos.wt:
                continue
            cur = accepted.get(pos.resseq)
            if gain < accept_threshold and (
                cur is None or objective(best) < objective(cur.option)
            ):
                accepted[pos.resseq] = Mutation(pos, best_res, best,
                                                wt_total, wt_hb)
                changed = True
                trace.append({
                    "pass": it + 1, "position": pos.label, "to": best_res,
                    "gain": round(gain, 2),
                    "hbonds": best.hbonds_to_quinone,
                    "discrimination": round(best.discrimination, 2),
                    "charge_penalty": round(best.charge_penalty, 2),
                    "hbond_score": round(best.hb_score, 2),
                    "hbond_strong": best.hb_strong,
                    "rotamer_penalty": round(best.rotamer_penalty, 2),
                })
                if verbose:
                    print(f"      pass {it + 1}: {pos.label}->"
                          f"{THREE_TO_ONE[best_res]}  obj {gain:+.2f}  "
                          f"HB {best.hb_score:.2f}({best.hb_strong})  "
                          f"discrim {best.discrimination:+.2f}"
                          + (f"  desolv +{best.charge_penalty:.2f}"
                             if best.charge_penalty else ""))
        if not changed:
            break

    muts = sorted(
        accepted.values(),
        key=lambda m: (m.delta
                       + m.option.rotamer_penalty
                       - hbond_bonus * m.option.hb_score
                       - selectivity_weight * m.option.discrimination),
    )
    return muts[:max_mutations], trace


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def apply_mutations(
    atoms: AtomArray,
    mutations: list[Mutation],
    lib: RotamerLibrary,
) -> tuple[AtomArray, dict]:
    """Build the mutant structure: backbone kept, side chains swapped."""
    drop = set()
    for m in mutations:
        drop.update(int(i) for i in m.position.side_idx)
    mask = np.ones(len(atoms), dtype=bool)
    if drop:
        mask[np.fromiter(drop, dtype=int)] = False
    base = atoms.subset(mask)

    # The retained backbone of a mutated residue must be relabelled to the new
    # residue type. Leaving it as the wild-type name produces a residue whose
    # backbone says ALA and whose side chain says TRP; every PDB parser then
    # collapses it back to alanine with stray extra atoms, silently discarding
    # the mutation.
    base_res_names = base.res_names.copy()
    for m in mutations:
        hit = (base.chain_ids == m.position.chain) & (
            base.res_seqs == m.position.resseq
        )
        base_res_names[hit] = m.to
    base = AtomArray(
        coords=base.coords, elements=base.elements,
        atom_names=base.atom_names, res_names=base_res_names,
        res_seqs=base.res_seqs, chain_ids=base.chain_ids,
    )

    arrays = [base]
    for m in mutations:
        arrays.append(_as_atom_array(
            m.to, lib.atom_names[m.to], m.option.coords,
            m.position.chain, m.position.resseq,
        ))

    merged = AtomArray(
        coords=np.concatenate([a.coords for a in arrays]),
        elements=np.concatenate([a.elements for a in arrays]),
        atom_names=np.concatenate([a.atom_names for a in arrays]),
        res_names=np.concatenate([a.res_names for a in arrays]),
        res_seqs=np.concatenate([a.res_seqs for a in arrays]),
        chain_ids=np.concatenate([a.chain_ids for a in arrays]),
    )
    order = np.lexsort((merged.atom_names, merged.res_seqs, merged.chain_ids))
    return merged.subset(order), {"n_mutations": len(mutations)}


def mutate_sequence(seq: str, nums: list[int],
                    mutations: list[Mutation]) -> str:
    chars = list(seq)
    index = {num: i for i, num in enumerate(nums)}
    for m in mutations:
        i = index.get(m.position.resseq)
        if i is None:
            continue
        expected = THREE_TO_ONE.get(m.position.wt)
        if expected and chars[i] != expected:
            raise ValueError(
                f"sequence mismatch at {m.position.resseq}: "
                f"have {chars[i]}, expected {expected}"
            )
        chars[i] = THREE_TO_ONE[m.to]
    return "".join(chars)


def write_pdb(atoms: AtomArray, path, title: str = "") -> None:
    lines = []
    if title:
        lines.append(f"TITLE     {title[:70]}")
    for i in range(len(atoms)):
        name = str(atoms.atom_names[i])
        pdb_name = f" {name:<3}" if len(name) < 4 else name
        x, y, z = atoms.coords[i]
        lines.append(
            f"ATOM  {i + 1:>5} {pdb_name}{'':1}{str(atoms.res_names[i]):>3} "
            f"{str(atoms.chain_ids[i]):>1}{int(atoms.res_seqs[i]):>4}{'':4}"
            f"{x:>8.3f}{y:>8.3f}{z:>8.3f}{1.0:>6.2f}{0.0:>6.2f}"
            f"{'':10}{str(atoms.elements[i]):>2}"
        )
    lines.append("END")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------
# Can a carbonyl even be reached?
# --------------------------------------------------------------------------

DONOR_TYPES = ("ASN", "GLN", "SER", "THR", "TYR", "TRP", "HIS", "ARG", "LYS")
CLASH_CUTOFF = 2.6      # A, heavy-atom; below this a rotamer is unplaceable


def addressable_hbonds(
    atoms: AtomArray,
    quinone_o: np.ndarray,
    lib: RotamerLibrary,
    positions: list[Position] | None = None,
    lig_coords: np.ndarray | None = None,
    donor_types: tuple[str, ...] = DONOR_TYPES,
    max_rotamers: int = 15,
    clash_cutoff: float = CLASH_CUTOFF,
) -> list[dict]:
    """Best directional hydrogen bond reachable for each quinone carbonyl.

    Scans every pocket position over every hydrogen-bond-donating residue
    type and rotamer, keeping only placements that do not clash with the
    fixed protein or with the ligand itself. This answers a question the
    design loop cannot: whether the ligand's binding mode presents its
    carbonyls to anywhere a designed donor could actually reach.

    A carbonyl with no reachable donor is not a sampling failure - it is a
    property of that binding mode, and no amount of redesign at these
    positions will recognise it.
    """
    if positions is None:
        positions = find_positions(atoms, lig_coords
                                   if lig_coords is not None else quinone_o)
    out: list[dict] = []

    for ai, acc in enumerate(quinone_o):
        best = {"carbonyl": ai + 1, "best_score": 0.0, "position": None,
                "residue": None, "rotamer": None, "h_distance_A": None,
                "n_placements_tried": 0, "n_clash_free": 0}
        for pos in positions:
            if pos.wt in PROTECTED_WT:
                continue
            # The clash environment must exclude this position's ENTIRE
            # residue. Excluding only the side chain leaves its own backbone
            # in, and a grafted CB sits 1.53 A from its own CA - which reads
            # as a clash for every placement, rejecting all of them.
            own = ((atoms.res_seqs == pos.resseq)
                   & (atoms.chain_ids == pos.chain))
            env_coords = atoms.coords[~own]
            env_tree = cKDTree(env_coords)
            lig_tree = (cKDTree(lig_coords) if lig_coords is not None
                        and len(lig_coords) else None)

            for resname in donor_types:
                if resname not in lib.rotamers:
                    continue
                names = lib.atom_names[resname]
                for ri, local in enumerate(lib.rotamers[resname][:max_rotamers]):
                    coords = to_global(local, pos.n, pos.ca, pos.c)
                    best["n_placements_tried"] += 1
                    if env_tree.query(coords)[0].min() < clash_cutoff:
                        continue
                    if lig_tree is not None and \
                            lig_tree.query(coords)[0].min() < clash_cutoff:
                        continue
                    best["n_clash_free"] += 1
                    cmap = {n: coords[k] for k, n in enumerate(names)}
                    cmap.setdefault("N", pos.n)
                    cmap.setdefault("CA", pos.ca)
                    cmap.setdefault("C", pos.c)
                    score, _, contacts = hbond_mod.side_chain_hbonds(
                        resname, cmap, acc[None, :])
                    if score > best["best_score"]:
                        best.update({
                            "best_score": round(float(score), 3),
                            "position": pos.label,
                            "residue": resname,
                            "rotamer": ri,
                            "h_distance_A": (contacts[0]["h_distance_A"]
                                             if contacts else None),
                        })
        out.append(best)
    return out
