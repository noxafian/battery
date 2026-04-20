# battery gnn predictor backend
import os, json, warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from flask import Flask, request, jsonify
from flask_cors import CORS

warnings.filterwarnings("ignore", category=UserWarning, module="pymatgen")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def _path(name):
    return os.path.join(BASE_DIR, name)


class CGConvGNN(nn.Module):
    def __init__(self, hidden=128, num_layers=6):
        super().__init__()
        from torch_geometric.nn import CGConv, global_mean_pool, global_max_pool, global_add_pool
        self.node_emb = nn.Linear(10, hidden)
        self.edge_emb = nn.Linear(3, hidden)
        self.convs = nn.ModuleList([CGConv(hidden, dim=hidden) for _ in range(num_layers)])
        self.bns   = nn.ModuleList([nn.BatchNorm1d(hidden) for _ in range(num_layers)])
        self.fc1 = nn.Linear(hidden*3, hidden*2); self.bn1 = nn.BatchNorm1d(hidden*2)
        self.fc2 = nn.Linear(hidden*2, hidden);   self.bn2 = nn.BatchNorm1d(hidden)
        self.fc3 = nn.Linear(hidden, hidden//2)
        self.out = nn.Linear(hidden//2, 1)
        self._pool_mean = global_mean_pool
        self._pool_max  = global_max_pool
        self._pool_add  = global_add_pool

    def forward(self, data):
        x  = F.relu(self.node_emb(data.x))
        ea = F.relu(self.edge_emb(data.edge_attr))
        for i,(conv,bn) in enumerate(zip(self.convs,self.bns)):
            x_in = x
            x = F.relu(bn(conv(x, data.edge_index, ea)))
            x = F.dropout(x, 0.1, self.training)
            if i % 2 == 1: x = x + x_in
        g = torch.cat([self._pool_mean(x,data.batch),
                       self._pool_max(x,data.batch),
                       self._pool_add(x,data.batch)], dim=1)
        x = F.relu(self.bn1(self.fc1(g))); x = F.dropout(x, 0.15, self.training)
        x = F.relu(self.bn2(self.fc2(x))); x = F.dropout(x, 0.1, self.training)
        return self.out(F.relu(self.fc3(x))).squeeze(-1)


class VoltageGNN(nn.Module):
    def __init__(self, hidden=256, num_layers=6):
        super().__init__()
        from torch_geometric.nn import CGConv, global_mean_pool, global_max_pool, global_add_pool
        self.node_emb = nn.Linear(10, hidden)
        self.edge_emb = nn.Linear(3, hidden)
        self.convs = nn.ModuleList([CGConv(hidden, dim=hidden) for _ in range(num_layers)])
        self.bns   = nn.ModuleList([nn.BatchNorm1d(hidden) for _ in range(num_layers)])
        self.fc1 = nn.Linear(hidden*3, hidden*2); self.bn1 = nn.BatchNorm1d(hidden*2)
        self.fc2 = nn.Linear(hidden*2, hidden);   self.bn2 = nn.BatchNorm1d(hidden)
        self.fc3 = nn.Linear(hidden, hidden//2)
        self.out = nn.Linear(hidden//2, 1)
        self._pool_mean = global_mean_pool
        self._pool_max  = global_max_pool
        self._pool_add  = global_add_pool

    def forward(self, data):
        x  = F.relu(self.node_emb(data.x))
        ea = F.relu(self.edge_emb(data.edge_attr))
        for i,(conv,bn) in enumerate(zip(self.convs,self.bns)):
            x_in = x
            x = F.relu(bn(conv(x, data.edge_index, ea)))
            x = F.dropout(x, 0.1, self.training)
            if i % 2 == 1: x = x + x_in
        g = torch.cat([self._pool_mean(x,data.batch),
                       self._pool_max(x,data.batch),
                       self._pool_add(x,data.batch)], dim=1)
        x = F.relu(self.bn1(self.fc1(g))); x = F.dropout(x, 0.15, self.training)
        x = F.relu(self.bn2(self.fc2(x))); x = F.dropout(x, 0.1, self.training)
        return self.out(F.relu(self.fc3(x))).squeeze(-1)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model(model_factory, filename, hidden, label):
    path = _path(filename)
    m = model_factory(hidden).to(device)
    if os.path.exists(path):
        try:
            m.load_state_dict(torch.load(path, map_location=device))
            print(f"loaded: {label}")
        except Exception as e:
            print(f"warning: {label} weights incompatible - {e}")
    else:
        print(f"warning: {label} not found at {path}")
    m.eval()
    return m

prop_model    = load_model(lambda h: CGConvGNN(hidden=h, num_layers=6),  "best_property_model.pth", 128, "formation_energy")
density_model = load_model(lambda h: CGConvGNN(hidden=h, num_layers=10), "best_density_model.pth",  128, "density")
volume_model  = load_model(lambda h: CGConvGNN(hidden=h, num_layers=10), "best_volume_model.pth",   128, "volume")
volt_model    = load_model(lambda h: VoltageGNN(hidden=h, num_layers=6), "best_voltage_model.pth",  256, "voltage")

def load_scaler(filename, label):
    path = _path(filename)
    if os.path.exists(path):
        with open(path) as f: return json.load(f)
    print(f"warning: {label} scaler not found")
    return {"mean": 0.0, "scale": 1.0}

prop_scaler    = load_scaler("scalers_properties.json", "formation_energy")
density_scaler = load_scaler("scalers_density.json",    "density")
volume_scaler  = load_scaler("scalers_volume.json",     "volume")
volt_scaler    = load_scaler("scalers_voltage.json",    "voltage")

print(f"models ready on {device}")


def formula_to_graph(formula: str):
    from pymatgen.core import Composition, Element
    from torch_geometric.data import Data

    # try to find a matching CIF in the dataset first
    try:
        import pandas as pd
        _csv     = _path("Li_Battery_GNN_Dataset/labels.csv")
        _cif_dir = _path("Li_Battery_GNN_Dataset/cif")
        df = pd.read_csv(_csv)
        from pymatgen.core import Composition as C
        reduced = C(formula).reduced_formula
        for _, row in df.iterrows():
            try:
                if C(row["formula"]).reduced_formula == reduced:
                    cif_path = os.path.join(_cif_dir, f"{row['material_id']}.cif")
                    if os.path.exists(cif_path):
                        from pymatgen.core import Structure
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            struct = Structure.from_file(cif_path)
                        g = struct_to_graph(struct)
                        if g is not None:
                            return g
                        break
            except: continue
    except Exception:
        pass

    # fallback: build a virtual graph from the formula
    comp = Composition(formula)
    total = max(8, len(comp.elements) * 2)
    counts = {str(el): max(2, round(comp.get_atomic_fraction(el) * total)) for el in comp.elements}
    sites = []
    for sym, cnt in counts.items():
        el = Element(sym)
        for _ in range(cnt):
            sites.append(el)
    while len(sites) < 4:
        sites.append(sites[0])

    node_feats = []
    for idx, el in enumerate(sites):
        try:    eneg = float(el.X) / 4.0
        except: eneg = 0.0
        try:    row_n = float(el.row) / 9.0
        except: row_n = 0.0
        try:    grp = float(el.group) / 18.0
        except: grp = 0.0
        coord = [idx * 2.5 / 10.0, 0.0, 0.0]
        node_feats.append([
            el.Z/94.0, float(el.atomic_mass)/238.0, eneg, row_n, grp,
            coord[0], coord[1], coord[2],
            4.0/12.0, 1.0 if el.symbol=="Li" else 0.0,
        ])

    n = len(sites)
    edge_index, edge_attr = [], []
    for i in range(n):
        for j in range(n):
            if i != j:
                d = max(0.1, abs(i - j) * 2.5)
                edge_index.append([i, j])
                edge_attr.append([min(d/4.5,1.0), 1.0/(d+1e-6)/2.0, abs(sites[i].Z-sites[j].Z)/94.0])

    if not edge_index:
        edge_index = [[0,1],[1,0]]
        edge_attr  = [[0.5, 0.5, 0.0],[0.5, 0.5, 0.0]]

    return Data(
        x=torch.tensor(node_feats, dtype=torch.float),
        edge_index=torch.tensor(edge_index, dtype=torch.long).t().contiguous(),
        edge_attr=torch.tensor(edge_attr, dtype=torch.float),
    )


def struct_to_graph(struct):
    from torch_geometric.data import Data
    node_feats = []
    for site in struct:
        el = site.specie
        try:    eneg = float(el.X)/4.0
        except: eneg = 0.0
        try:    row_n = float(el.row)/9.0
        except: row_n = 0.0
        try:    grp = float(el.group)/18.0
        except: grp = 0.0
        nb = struct.get_neighbors(site, 4.0)
        node_feats.append([el.Z/94.0, float(el.atomic_mass)/238.0, eneg, row_n, grp,
                            site.coords[0]/10.0, site.coords[1]/10.0, site.coords[2]/10.0,
                            len(nb)/12.0, 1.0 if el.symbol=="Li" else 0.0])
    ei, ea = [], []
    for i, site in enumerate(struct):
        for nb in struct.get_neighbors(site, 4.5):
            try:
                j = nb.index; d = site.distance(nb)
                ei.append([i,j]); ea.append([d/4.5, 1.0/(d+1e-6)/2.0, abs(site.specie.Z-nb.specie.Z)/94.0])
            except: continue
    if not ei: return None
    return Data(x=torch.tensor(node_feats,dtype=torch.float),
                edge_index=torch.tensor(ei,dtype=torch.long).t().contiguous(),
                edge_attr=torch.tensor(ea,dtype=torch.float))


def unscale(val, scaler):
    if isinstance(scaler, dict):
        return float(val) * scaler["scale"] + scaler["mean"]
    return float(val)


def run_inference(graph, model, scaler):
    from torch_geometric.data import Batch
    b = Batch.from_data_list([graph.to(device), graph.to(device)])
    model.eval()
    with torch.no_grad():
        out = model(b).cpu()
    return unscale(out[0].item(), scaler)


def run_inference_mc(graph, model, scaler, n_samples=8):
    # MC dropout - keep BN in eval mode but let dropout run
    from torch_geometric.data import Batch
    b = Batch.from_data_list([graph.to(device), graph.to(device)])
    model.train()
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            module.eval()
    preds = []
    with torch.no_grad():
        for _ in range(n_samples):
            out = model(b).cpu()
            preds.append(unscale(out[0].item(), scaler))
    model.eval()
    return float(np.mean(preds)), float(np.std(preds))


def _prop_scaler():
    return prop_scaler.get("formation_energy_per_atom", prop_scaler)


def _predict_formula(formula):
    graph = formula_to_graph(formula)
    fe_m,  fe_s  = run_inference_mc(graph, prop_model,    _prop_scaler())
    den_m, den_s = run_inference_mc(graph, density_model, density_scaler)
    vol_m, vol_s = run_inference_mc(graph, volume_model,  volume_scaler)
    vlt_m, vlt_s = run_inference_mc(graph, volt_model,    volt_scaler)
    fe  = fe_m
    den = max(0.1, den_m)
    vol = max(1.0, vol_m)
    vlt = float(np.clip(vlt_m, 0.5, 6.0))
    stability = "Stable" if fe < -0.5 else "Metastable" if fe < 0 else "Unstable"
    return {
        "formula":   formula,
        "stability": stability,
        "predictions": {
            "voltage":          {"value": round(vlt, 4), "std": round(vlt_s, 4), "unit": "V"},
            "formation_energy": {"value": round(fe,  4), "std": round(fe_s,  4), "unit": "eV/atom"},
            "density":          {"value": round(den, 4), "std": round(den_s, 4), "unit": "g/cm³"},
            "volume":           {"value": round(vol, 4), "std": round(vol_s, 4), "unit": "Å³"},
        }
    }


app = Flask(__name__, static_folder=_path("frontend"), static_url_path="")
CORS(app, resources={r"/api/*": {"origins": "*", "methods": ["GET","POST","OPTIONS"], "allow_headers": ["Content-Type"]}})

@app.route("/")
def root():
    return app.send_static_file("home.html")

@app.route("/home")
def home():
    return app.send_static_file("home.html")

@app.route("/app")
def predictor():
    return app.send_static_file("index.html")


@app.route("/api/predict", methods=["POST", "OPTIONS"])
def predict():
    if request.method == "OPTIONS": return jsonify({}), 200

    if request.content_type and "multipart" in request.content_type:
        f = request.files.get("cif")
        if not f: return jsonify({"error": "No CIF file"}), 400
        try:
            import tempfile
            from pymatgen.core import Structure
            with tempfile.NamedTemporaryFile(suffix=".cif", delete=False) as tmp:
                f.save(tmp.name); tmp_name = tmp.name
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                struct = Structure.from_file(tmp_name)
            os.unlink(tmp_name)
            formula = struct.composition.reduced_formula
            graph = struct_to_graph(struct)
            if graph is None: return jsonify({"error": "Could not build graph from CIF"}), 400
            fe_m,  fe_s  = run_inference_mc(graph, prop_model,    _prop_scaler())
            den_m, den_s = run_inference_mc(graph, density_model, density_scaler)
            vol_m, vol_s = run_inference_mc(graph, volume_model,  volume_scaler)
            vlt_m, vlt_s = run_inference_mc(graph, volt_model,    volt_scaler)
            fe  = fe_m; den = max(0.1, den_m); vol = max(1.0, vol_m)
            vlt = float(np.clip(vlt_m, 0.5, 6.0))
            stability = "Stable" if fe < -0.5 else "Metastable" if fe < 0 else "Unstable"
            result = {
                "formula": formula, "stability": stability, "confidence": "High",
                "predictions": {
                    "voltage":          {"value": round(vlt,4), "std": round(vlt_s,4), "unit":"V"},
                    "formation_energy": {"value": round(fe,4),  "std": round(fe_s,4),  "unit":"eV/atom"},
                    "density":          {"value": round(den,4), "std": round(den_s,4), "unit":"g/cm³"},
                    "volume":           {"value": round(vol,4), "std": round(vol_s,4), "unit":"Å³"},
                }
            }
            return jsonify(result)
        except Exception as e:
            return jsonify({"error": f"CIF error: {e}"}), 400

    data = request.get_json(force=True)
    formula = data.get("formula", "").strip()
    if not formula: return jsonify({"error": "Formula required"}), 400
    if "Li" not in formula: return jsonify({"error": "Must contain Li"}), 400

    try:
        result = _predict_formula(formula)
        known = {"LiCoO2","LiFePO4","LiMn2O4","LiNiO2","LiMnO2","LiV2O5","LiTiO2"}
        try:
            from pymatgen.core import Composition
            result["confidence"] = "High" if Composition(formula).reduced_formula in known else "Medium"
        except:
            result["confidence"] = "Medium"
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/compare", methods=["POST", "OPTIONS"])
def compare():
    if request.method == "OPTIONS": return jsonify({}), 200
    data = request.get_json(force=True)
    formulas = data.get("formulas", [])
    if not formulas or len(formulas) < 2:
        return jsonify({"error": "Provide at least 2 formulas"}), 400
    results = []
    for formula in formulas[:5]:
        formula = formula.strip()
        if not formula or "Li" not in formula: continue
        try:
            results.append(_predict_formula(formula))
        except Exception as e:
            results.append({"formula": formula, "error": str(e)})
    return jsonify(results)


@app.route("/api/batch", methods=["POST", "OPTIONS"])
def batch_predict():
    if request.method == "OPTIONS": return jsonify({}), 200
    data = request.get_json(force=True)
    formulas = data.get("formulas", [])
    if not formulas: return jsonify({"error": "No formulas"}), 400
    results = []
    for formula in formulas[:20]:
        formula = formula.strip()
        if not formula: continue
        if "Li" not in formula:
            results.append({"formula": formula, "error": "Must contain Li"}); continue
        try:
            results.append(_predict_formula(formula))
        except Exception as e:
            results.append({"formula": formula, "error": str(e)})
    return jsonify(results)


@app.route("/api/whatif", methods=["POST", "OPTIONS"])
def whatif():
    if request.method == "OPTIONS": return jsonify({}), 200
    data = request.get_json(force=True)
    base_formula = data.get("formula", "").strip()
    substitutions = data.get("substitutions", [])
    if not base_formula or not substitutions:
        return jsonify({"error": "formula and substitutions required"}), 400
    results = []
    for sub in substitutions[:8]:
        new_formula = base_formula.replace(sub["from"], sub["to"])
        if "Li" not in new_formula: continue
        try:
            r = _predict_formula(new_formula)
            r["substitution"] = f"{sub['from']} -> {sub['to']}"
            results.append(r)
        except Exception as e:
            results.append({"formula": new_formula, "substitution": f"{sub['from']} -> {sub['to']}", "error": str(e)})
    return jsonify(results)


@app.route("/api/periodic_screen", methods=["POST", "OPTIONS"])
def periodic_screen():
    if request.method == "OPTIONS": return jsonify({}), 200
    data = request.get_json(force=True)
    template = data.get("template", "Li{el}O2")
    elements = data.get("elements", [
        "Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn",
        "Nb","Mo","Ru","Rh","Pd","Ag","Sn","Sb",
        "W","Re","Os","Ir","Pt","Au"
    ])
    results = []
    for el in elements:
        formula = template.replace("{el}", el)
        try:
            r = _predict_formula(formula)
            r["element"] = el
            results.append(r)
        except:
            results.append({"element": el, "formula": formula, "error": "failed"})
    return jsonify(results)


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "device": str(device)})


@app.route("/api/examples", methods=["GET"])
def examples():
    return jsonify(["LiCoO2","LiFePO4","LiMn2O4","LiNiO2","LiMnO2",
                    "LiV2O5","LiTiO2","Li2MnO3","LiFeSiO4","LiNi0.5Mn1.5O4"])


if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=False, port=5000)
