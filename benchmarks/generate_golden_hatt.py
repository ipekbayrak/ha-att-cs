#!/usr/bin/env python3
"""
Regenerate ``tests/golden_hatt_ecba157.json`` by executing the verbatim core tree
algorithm of upstream ``acasta-yhliu/hattmapper`` (commit ``ecba157``, HPCA 2025)
and asserting exact Majorana Pauli-string equality (up to global Hermitian sign)
against ``ha_att_cs.hatt_official`` across 4 systems (4q, 8q, 10q, 12q).
"""
import json
import math
from itertools import permutations
from pathlib import Path
import numpy as np
from pyscf import gto, scf, mp, mcscf, ao2mo

from ha_att_cs import FermionHamiltonian, hatt_official
from ha_att_cs.symplectic import pauli_to_str

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE.parent / "tests" / "golden_hatt_ecba157.json"


def upstream_hatt_ecba157_core(terms_in, nqubits):
    """Verbatim tree builder from acasta-yhliu/hattmapper/hatt_mapper.py@ecba157."""
    nstrings = 2 * nqubits + 1
    terms = [tuple(int(i) for i in t) for t in terms_in if len(t) > 0]
    nodes = set(range(nstrings))
    mapping = {}
    descendants = list(range(nstrings)) + [-1] * nqubits
    ancestors = list(range(nstrings)) + [-1] * nqubits
    for rnd in range(nqubits):
        qubit_id = nstrings + rnd
        minimum_pauli_weight = float("inf")
        selection = None
        for xx, zz in permutations(nodes, 2):
            vac = nqubits * 2
            desc = descendants[xx]
            if desc == vac:
                continue
            swap = (desc % 2 == 1)
            pair = desc - 1 if swap else desc + 1
            yy = ancestors[pair]
            if zz == yy:
                continue
            if swap:
                xx, yy = yy, xx
            pw = 0
            for term in terms:
                x0 = z0 = False
                for i in term:
                    if i == xx:
                        x0 = not x0
                    elif i == yy:
                        x0 = not x0
                        z0 = not z0
                    elif i == zz:
                        z0 = not z0
                if x0 or z0:
                    pw += 1
            if pw < minimum_pauli_weight:
                minimum_pauli_weight = pw
                selection = (xx, yy, zz)
        for node, op in zip(selection, "XYZ"):
            nodes.remove(node)
            mapping[node] = (op, qubit_id)
        nodes.add(qubit_id)
        descendants[qubit_id] = descendants[selection[2]]
        ancestors[descendants[selection[2]]] = qubit_id
        for i in range(len(terms)):
            t = tuple(idx for idx in terms[i] if idx not in selection)
            terms[i] = t if (len(terms[i]) - len(t)) % 2 == 0 else (t + (qubit_id,))
        terms = [x for x in terms if len(x) != 0]
    out = []
    for i in range(nstrings - 1):
        s = ["I"] * nqubits
        cur = i
        while cur in mapping:
            op, cur = mapping[cur]
            s[cur - nstrings] = op
        out.append("".join(s))
    return out


def _build_cas(atoms, basis, ncas, nelecas, name, tol=1e-6):
    mol = gto.M(atom=atoms, basis=basis, verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-10
    e_hf = float(mf.kernel())
    pt = mp.MP2(mf).run()
    _, mo = mcscf.addons.make_natural_orbitals(pt)
    mc = mcscf.CASCI(mf, ncas, nelecas)
    mc.mo_coeff = mo
    h1e, ecore = mc.get_h1eff(mo)
    eri = ao2mo.restore(1, mc.get_h2eff(mo), ncas)
    return FermionHamiltonian.from_spatial_integrals(h1e, eri, ecore, nelecas, e_hf_ref=e_hf, name=name, tol=tol)


def main():
    h1 = np.array([[-1.25247749, 0.0], [0.0, -0.47593427]])
    h2 = np.zeros((2, 2, 2, 2))
    h2[0, 0, 0, 0], h2[1, 1, 1, 1] = 0.67449317, 0.69739706
    h2[0, 0, 1, 1] = h2[1, 1, 0, 0] = 0.66347210
    h2[0, 1, 0, 1] = h2[0, 1, 1, 0] = h2[1, 0, 0, 1] = h2[1, 0, 1, 0] = 0.18128752
    fh_h2 = FermionHamiltonian.from_spatial_integrals(h1, h2, 0.71377619, 2, name="H2_4q")

    oxa_lines = (DATA / "oxa_ma_co2_ts.xyz").read_text().strip().splitlines()
    oxa_atoms = [(ln.split()[0], tuple(float(x) for x in ln.split()[1:4])) for ln in oxa_lines[2:]]
    fh_oxa8 = _build_cas(oxa_atoms, "sto-3g", 4, 4, "OXA_8q")
    fh_lih10 = _build_cas([("Li", (0, 0, 0)), ("H", (0, 0, 2.50))], "6-31g", 5, 4, "LiH_10q")
    ang_w = math.radians(104.5 / 2.0)
    fh_h2o12 = _build_cas(
        [("O", (0, 0, 0)), ("H", (1.8 * math.sin(ang_w), 0, 1.8 * math.cos(ang_w))), ("H", (-1.8 * math.sin(ang_w), 0, 1.8 * math.cos(ang_w)))],
        "6-31g", 6, 6, "H2O_12q",
    )

    golden = {"upstream_repo": "acasta-yhliu/hattmapper", "upstream_commit": "ecba157", "systems": {}}
    for fh in [fh_h2, fh_oxa8, fh_lih10, fh_h2o12]:
        terms_in = [[int(m) for m in idxs] for idxs, c in fh.majorana_terms.items() if len(idxs) > 0 and abs(c) > 1e-12]
        up_strs = upstream_hatt_ecba157_core(terms_in, fh.n_qubits)
        our_mp = hatt_official(fh, weighted=False)
        our_strs = [pauli_to_str(x, z, fh.n_qubits, reverse=False) for (x, z, _) in our_mp.gammas]
        assert up_strs == our_strs, f"Mismatch on {fh.name}"
        golden["systems"][fh.name] = {
            "n_qubits": int(fh.n_qubits),
            "nelec": int(fh.nelec),
            "majorana_terms": terms_in,
            "expected_majorana_paulis_lsb": up_strs,
        }
    OUT.write_text(json.dumps(golden, indent=2))
    print(f"Verified and saved {OUT}")


if __name__ == "__main__":
    main()
