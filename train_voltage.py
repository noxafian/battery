"""
train_voltage.py — average_voltage only
CGConv 10-layer residual | 256 hidden | 2x aug | 40 epochs | auto-resume
Real voltages get 5x loss weight
"""
import argparse, os, json, time
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.data import Data, DataLoader
from torch_geometric.nn import CGConv, global_mean_pool, global_max_pool, global_add_pool
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from multiprocessing import Pool
from tqdm import tqdm
import warnings; warnings.filterwarnings("ignore")

CSV_PATH = "Li_Battery_GNN_Dataset/labels.csv"
CIF_DIR  = "Li_Battery_GNN_Dataset/cif"
TARGET   = "average_voltage"
WORKERS  = 12


class VoltageGNN(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.node_emb = nn.Linear(10, hidden)
        self.edge_emb = nn.Linear(3, hidden)
        self.convs = nn.ModuleList([CGConv(hidden, dim=hidden) for _ in range(6)])
        self.bns   = nn.ModuleList([nn.BatchNorm1d(hidden) for _ in range(6)])
        self.fc1 = nn.Linear(hidden*3, hidden*2); self.bn1 = nn.BatchNorm1d(hidden*2)
        self.fc2 = nn.Linear(hidden*2, hidden);   self.bn2 = nn.BatchNorm1d(hidden)
        self.fc3 = nn.Linear(hidden, hidden//2)
        self.out = nn.Linear(hidden//2, 1)

    def forward(self, data):
        x  = F.relu(self.node_emb(data.x))
        ea = F.relu(self.edge_emb(data.edge_attr))
        for i,(conv,bn) in enumerate(zip(self.convs,self.bns)):
            x_in = x
            x = F.relu(bn(conv(x, data.edge_index, ea)))
            x = F.dropout(x, 0.1, self.training)
            if i % 2 == 1: x = x + x_in
        g = torch.cat([global_mean_pool(x,data.batch),
                       global_max_pool(x,data.batch),
                       global_add_pool(x,data.batch)], dim=1)
        x = F.relu(self.bn1(self.fc1(g))); x = F.dropout(x, 0.15, self.training)
        x = F.relu(self.bn2(self.fc2(x))); x = F.dropout(x, 0.1, self.training)
        return self.out(F.relu(self.fc3(x))).squeeze(-1)


def build_graph(args):
    record, cif_dir = args
    cif_path = os.path.join(cif_dir, f"{record['material_id']}.cif")
    if not os.path.exists(cif_path): return None
    try:
        from pymatgen.core import Structure
        struct = Structure.from_file(cif_path)
        if len(struct) < 2 or len(struct) > 80: return None
        node_feats = []
        for site in struct:
            el = site.specie
            try: eneg = float(el.X)/4.0
            except: eneg = 0.0
            try: row = float(el.row)/9.0
            except: row = 0.0
            try: grp = float(el.group)/18.0
            except: grp = 0.0
            nb = struct.get_neighbors(site, 4.0)
            node_feats.append([el.Z/94.0, float(el.atomic_mass)/238.0, eneg, row, grp,
                                site.coords[0]/10.0, site.coords[1]/10.0, site.coords[2]/10.0,
                                len(nb)/12.0, 1.0 if el.symbol=="Li" else 0.0])
        ei, ea = [], []
        for i,site in enumerate(struct):
            for nb in struct.get_neighbors(site, 4.5):
                try:
                    j=nb.index; d=site.distance(nb)
                    ei.append([i,j]); ea.append([d/4.5, 1.0/(d+1e-6)/2.0, abs(site.specie.Z-nb.specie.Z)/94.0])
                except: continue
        if not ei: return None
        w = 5.0 if record.get("voltage_source","estimated") == "real" else 1.0
        return Data(x=torch.tensor(node_feats,dtype=torch.float),
                    edge_index=torch.tensor(ei,dtype=torch.long).t().contiguous(),
                    edge_attr=torch.tensor(ea,dtype=torch.float),
                    y=torch.tensor([float(record[TARGET])],dtype=torch.float),
                    w=torch.tensor([w],dtype=torch.float))
    except: return None


def load_dataset(csv_path, cif_dir, max_samples):
    df = pd.read_csv(csv_path)
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET])
    df = df[(df[TARGET] >= 0.5) & (df[TARGET] <= 6.0)]
    df = df[df["formula"].str.contains("Li", na=False)]
    if "voltage_source" in df.columns:
        real = (df["voltage_source"]=="real").sum()
        print(f"Real: {real}  Estimated: {len(df)-real}  Total: {len(df)}")
    df = df.sample(n=min(max_samples, len(df)), random_state=42)
    print(f"Sampled {len(df)}")
    graphs = []
    with Pool(WORKERS) as pool:
        for g in tqdm(pool.imap(build_graph, [(r,cif_dir) for r in df.to_dict("records")]),
                      total=len(df), desc="Graphs"):
            if g is not None: graphs.append(g)
    aug = list(graphs)
    for noise in [0.01]:
        for g in graphs:
            ga=g.clone(); ga.x=ga.x+torch.randn_like(ga.x)*noise
            ga.w=g.w.clone(); aug.append(ga)
    print(f"Augmented: {len(aug)} (2x)")
    return aug


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",   type=int,   default=55)
    parser.add_argument("--hidden",   type=int,   default=256)
    parser.add_argument("--batch",    type=int,   default=64)
    parser.add_argument("--samples",  type=int,   default=10000)
    parser.add_argument("--lr",       type=float, default=3e-4)
    parser.add_argument("--patience", type=int,   default=10)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    graphs = load_dataset(CSV_PATH, CIF_DIR, args.samples)
    ys = np.array([g.y.item() for g in graphs])
    scaler = StandardScaler()
    ys_s = scaler.fit_transform(ys.reshape(-1,1)).ravel()
    for i,g in enumerate(graphs): g.y = torch.tensor([ys_s[i]], dtype=torch.float)

    train_g,temp_g = train_test_split(graphs, test_size=0.2, random_state=42)
    val_g,test_g   = train_test_split(temp_g, test_size=0.5, random_state=42)
    train_loader = DataLoader(train_g, batch_size=args.batch, shuffle=True, drop_last=True, num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_g,   batch_size=args.batch, num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_g,  batch_size=args.batch, num_workers=0)

    model = VoltageGNN(hidden=args.hidden).to(device)
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)

    best_val, no_improve, start_epoch = float("inf"), 0, 1
    CKPT = "checkpoint_voltage.pth"
    if os.path.exists(CKPT):
        try:
            ck = torch.load(CKPT, map_location=device)
            model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"])
            best_val=ck["best_val"]; no_improve=ck["no_improve"]; start_epoch=ck["epoch"]+1
            print(f"Resumed from epoch {ck['epoch']}")
        except Exception:
            print("Checkpoint incompatible — starting fresh"); os.remove(CKPT)
    else: print("Starting fresh")

    print(f"\nTrain:{len(train_g)} Val:{len(val_g)} Test:{len(test_g)}\n")
    for epoch in range(start_epoch, args.epochs+1):
        model.train(); total=0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch:2d}/{args.epochs} [train]", leave=False)
        for batch in pbar:
            batch=batch.to(device); optimizer.zero_grad()
            pred = model(batch)
            loss = F.huber_loss(pred, batch.y.squeeze(-1), reduction="mean")
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 0.3)
            optimizer.step(); total+=loss.item()*batch.num_graphs
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        tr = total/len(train_loader.dataset)

        model.eval(); ap,at=[],[]
        with torch.no_grad():
            for batch in val_loader:
                batch=batch.to(device)
                ap.extend(model(batch).cpu().numpy())
                at.extend(batch.y.squeeze(-1).cpu().numpy())
        vl = F.huber_loss(torch.tensor(ap), torch.tensor(at)).item()
        ap_r = scaler.inverse_transform(np.array(ap).reshape(-1,1)).ravel()
        at_r = scaler.inverse_transform(np.array(at).reshape(-1,1)).ravel()
        r2 = r2_score(at_r, ap_r)
        scheduler.step(vl)

        tag=""
        if vl<best_val: best_val=vl; torch.save(model.state_dict(),"best_voltage_model.pth"); no_improve=0; tag=" ✓"
        else: no_improve+=1
        torch.save({"epoch":epoch,"model":model.state_dict(),"optimizer":optimizer.state_dict(),
                    "best_val":best_val,"no_improve":no_improve}, CKPT)
        print(f"Epoch {epoch:2d}/{args.epochs} | train={tr:.4f} | val={vl:.4f} | R²={r2*100:.1f}%{tag}", flush=True)
        if no_improve>=args.patience: print("Early stop"); break
        if epoch%20==0 and epoch<args.epochs: print("  🌡️ cooling 60s..."); time.sleep(60)

    model.load_state_dict(torch.load("best_voltage_model.pth", map_location=device)); model.eval()
    ap,at=[],[]
    with torch.no_grad():
        for batch in test_loader:
            batch=batch.to(device); ap.extend(model(batch).cpu().numpy()); at.extend(batch.y.squeeze(-1).cpu().numpy())
    p = scaler.inverse_transform(np.array(ap).reshape(-1,1)).ravel()
    t = scaler.inverse_transform(np.array(at).reshape(-1,1)).ravel()
    print(f"\n── Test ──\n  voltage  MAE={mean_absolute_error(t,p):.4f}V  R²={r2_score(t,p)*100:.1f}%")
    with open("scalers_voltage.json","w") as f:
        json.dump({"mean":float(scaler.mean_[0]),"scale":float(scaler.scale_[0])},f,indent=2)
    print("Saved: best_voltage_model.pth  scalers_voltage.json")


if __name__=="__main__": main()
