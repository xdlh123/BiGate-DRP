"""
MolGNN: Learnable Molecular Graph Neural Network for Drug Encoding.

Replaces frozen MolFormer with an end-to-end trainable GNN that operates
directly on molecular graphs derived from SMILES via RDKit.

Architecture:
  SMILES → RDKit Mol → PyG Data (atom graph)
    → 3× GINConv (residual + LayerNorm) → global mean+max pooling → 256-dim

Reference:
  - "How Powerful are Graph Neural Networks?" (GIN, Xu et al., ICLR 2019)
  - MolCLR: "Molecular Contrastive Learning of Representations via GIN"
"""
from typing import Optional, Union, List
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_mean_pool, global_max_pool
from torch_geometric.data import Data, Batch


# ---------------------------------------------------------------------------
# Atom featurization helpers
# ---------------------------------------------------------------------------
# Common drug element atomic numbers (used in ~99.9% of drug-like molecules)
COMMON_ELEMENTS = [5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53, 33]
#                  B  C  N  O  F  Si  P   S  Cl  Br   I  As
NUM_ELEMENT_TYPES = len(COMMON_ELEMENTS) + 1  # +1 for "other"

NUM_DEGREE = 11       # 0 .. 10
NUM_CHARGE = 11       # -5 .. +5
NUM_HS = 5            # 0 .. 4
NUM_HYBRID = 6        # SP, SP2, SP3, SP3D, SP3D2, OTHER
NUM_VALENCE = 7       # 0 .. 6
NUM_IMPLICIT_HS = 5   # 0 .. 4

ATOM_FEATURE_DIM = (
    NUM_ELEMENT_TYPES
    + NUM_DEGREE
    + NUM_CHARGE
    + NUM_HS
    + NUM_HYBRID
    + NUM_VALENCE
    + NUM_IMPLICIT_HS
    + 1   # aromatic
    + 1   # in_ring
    + 3   # chirality (R, S, OTHER)
    + 1   # radical electrons
    + 1   # mass (normalised)
    + 1   # vdw radius (normalised)
    + 6   # ring sizes 3-8
)

# Computed from the constants above — must match atom_features() output
assert ATOM_FEATURE_DIM == 72, f"Expected 72 atom features, got {ATOM_FEATURE_DIM}"


def _one_hot(val, num_classes):
    """Create a zero vector of length num_classes and set index=val to 1."""
    v = [0.0] * num_classes
    idx = int(val)
    if 0 <= idx < num_classes:
        v[idx] = 1.0
    return v


def atom_features(atom) -> list:
    """Return a fixed-size feature vector for an RDKit atom."""
    feats = []

    # 1. Atom type (one-hot over COMMON_ELEMENTS + other)
    atomic_num = atom.GetAtomicNum()
    if atomic_num in COMMON_ELEMENTS:
        feats.extend(_one_hot(COMMON_ELEMENTS.index(atomic_num), NUM_ELEMENT_TYPES))
    else:
        feats.extend(_one_hot(NUM_ELEMENT_TYPES - 1, NUM_ELEMENT_TYPES))

    # 2. Degree (0-10)
    feats.extend(_one_hot(atom.GetDegree(), NUM_DEGREE))

    # 3. Formal charge (-5 .. +5)
    charge_idx = atom.GetFormalCharge() + 5
    charge_idx = max(0, min(charge_idx, NUM_CHARGE - 1))
    feats.extend(_one_hot(charge_idx, NUM_CHARGE))

    # 4. Total number of H (0-4)
    feats.extend(_one_hot(atom.GetTotalNumHs(), NUM_HS))

    # 5. Hybridisation
    from rdkit.Chem.rdchem import HybridizationType
    hyb_map = {
        HybridizationType.SP: 0,
        HybridizationType.SP2: 1,
        HybridizationType.SP3: 2,
        HybridizationType.SP3D: 3,
        HybridizationType.SP3D2: 4,
    }
    hyb_idx = hyb_map.get(atom.GetHybridization(), NUM_HYBRID - 1)
    feats.extend(_one_hot(hyb_idx, NUM_HYBRID))

    # 6. Valence (0-6)
    feats.extend(_one_hot(atom.GetTotalValence(), NUM_VALENCE))

    # 7. Implicit Hs (0-4)
    feats.extend(_one_hot(atom.GetNumImplicitHs(), NUM_IMPLICIT_HS))

    # 8. Aromatic
    feats.append(1.0 if atom.GetIsAromatic() else 0.0)

    # 9. In ring
    feats.append(1.0 if atom.IsInRing() else 0.0)

    # 10. Chirality
    from rdkit.Chem.rdchem import ChiralType
    if atom.GetChiralTag() == ChiralType.CHI_TETRAHEDRAL_CW:
        feats.extend([1.0, 0.0, 0.0])
    elif atom.GetChiralTag() == ChiralType.CHI_TETRAHEDRAL_CCW:
        feats.extend([0.0, 1.0, 0.0])
    else:
        feats.extend([0.0, 0.0, 1.0])

    # 11. Radical electrons
    feats.append(float(atom.GetNumRadicalElectrons()))

    # 12. Mass (normalised to [0, 1] by dividing by max ~200)
    from rdkit.Chem.rdchem import GetPeriodicTable
    pt = GetPeriodicTable()
    mass = pt.GetAtomicWeight(atomic_num) if atomic_num > 0 else 0.0
    feats.append(min(mass / 200.0, 1.0))

    # 13. VdW radius (normalised to [0, 1])
    try:
        vdw = pt.GetRvdw(atomic_num) if atomic_num > 0 else 0.0
    except Exception:
        vdw = 0.0
    feats.append(min(vdw / 2.5, 1.0))

    # 14. Ring sizes 3-8 (member of ring of given size)
    ri = atom.GetOwningMol().GetRingInfo()
    in_rings = [0.0] * 6
    for ring in ri.AtomRings():
        if atom.GetIdx() in ring:
            size = len(ring)
            if 3 <= size <= 8:
                in_rings[size - 3] = 1.0
    feats.extend(in_rings)

    assert len(feats) == ATOM_FEATURE_DIM, \
        f"Atom feature dim mismatch: got {len(feats)}, expected {ATOM_FEATURE_DIM}"
    return feats


# ---------------------------------------------------------------------------
# SMILES → PyG conversion
# ---------------------------------------------------------------------------

def smiles_to_pyg_data(smiles: str) -> Data:
    """Convert a SMILES string to a PyTorch Geometric Data object.

    Returns a Data object with:
        x:      [num_atoms, ATOM_FEATURE_DIM] atom features
        edge_index: [2, num_edges * 2] undirected edges
        edge_attr:  [num_edges * 2, 4] bond features (type one-hot + conjugated + in_ring)
    """
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    # Atom features
    x_list = []
    for atom in mol.GetAtoms():
        x_list.append(atom_features(atom))
    x = torch.tensor(x_list, dtype=torch.float)

    # Edge features + indices (undirected)
    edge_indices = []
    edge_attr_list = []

    # Pre-compute ring info for the molecule
    Chem.rdmolops.FastFindRings(mol)
    ri = mol.GetRingInfo()

    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()

        # Bond type one-hot (SINGLE, DOUBLE, TRIPLE, AROMATIC)
        bt = bond.GetBondType()
        b_feats = [0.0, 0.0, 0.0, 0.0]
        from rdkit.Chem.rdchem import BondType
        if bt == BondType.SINGLE:
            b_feats[0] = 1.0
        elif bt == BondType.DOUBLE:
            b_feats[1] = 1.0
        elif bt == BondType.TRIPLE:
            b_feats[2] = 1.0
        elif bt == BondType.AROMATIC:
            b_feats[3] = 1.0

        # Conjugated
        b_feats.append(1.0 if bond.GetIsConjugated() else 0.0)

        # In ring (at the bond level)
        b_feats.append(1.0 if ri.NumBondRings(bond.GetIdx()) > 0 else 0.0)

        edge_indices.append([i, j])
        edge_indices.append([j, i])
        edge_attr_list.append(b_feats)
        edge_attr_list.append(b_feats)

    edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_attr_list, dtype=torch.float)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def smiles_list_to_pyg_batch(smiles_list: list[str]) -> Batch:
    """Convert a list of SMILES to a PyG Batch object."""
    data_list = []
    for smi in smiles_list:
        data_list.append(smiles_to_pyg_data(smi))
    return Batch.from_data_list(data_list)


# ---------------------------------------------------------------------------
# MolGNNEncoder
# ---------------------------------------------------------------------------

class MolGNNEncoder(nn.Module):
    """3-layer GIN encoder with residual connections and LayerNorm.

    Input:  SMILES list  (list[str], length = N_drugs)
    Output: [N_drugs, hidden_dim] drug embeddings — trainable end-to-end.
    """
    def __init__(self, hidden_dim: int = 256, num_layers: int = 3,
                 dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Initial atom feature projection
        self.atom_embed = nn.Sequential(
            nn.Linear(ATOM_FEATURE_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        # GIN layers: (1 + eps) * x + sum(neighbor) -> MLP
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.ReLU(),
                nn.Linear(hidden_dim * 2, hidden_dim),
            )
            self.convs.append(GINConv(mlp, eps=0.0, train_eps=True))
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.dropout = nn.Dropout(dropout)

        # Project concatenated mean+max pool back to hidden_dim
        self.pool_proj = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, smiles_list: Optional[List[str]] = None) -> torch.Tensor:
        """Encode a list of SMILES strings into drug embeddings.

        Args:
            smiles_list: list of SMILES strings, length N, or None.

        Returns:
            Tensor [N, hidden_dim] — drug embeddings.
        """
        if smiles_list is None or len(smiles_list) == 0:
            device = next(self.parameters()).device
            return torch.zeros(0, self.hidden_dim, device=device)

        batch = smiles_list_to_pyg_batch(smiles_list)
        batch = batch.to(next(self.parameters()).device)

        x = self.atom_embed(batch.x)                  # [total_atoms, hidden]
        edge_index = batch.edge_index

        for i in range(self.num_layers):
            h = self.convs[i](x, edge_index)
            h = self.norms[i](h)
            h = F.relu(h)
            h = self.dropout(h)
            # Residual: original GIN output + the input
            x = x + h

        # Global pooling: mean + max -> concat -> [N_drugs, hidden_dim]
        mean_pool = global_mean_pool(x, batch.batch)   # [N, hidden]
        max_pool = global_max_pool(x, batch.batch)     # [N, hidden]
        out = torch.cat([mean_pool, max_pool], dim=-1)  # [N, 2*hidden]
        out = self.pool_proj(out)                       # [N, hidden]

        return out
