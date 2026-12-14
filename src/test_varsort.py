from data.synthetic.scm import SCM
import numpy as np

scm = SCM(n_nodes=100, edge_prob=0.04, graph_type="ER",
          mechanism_type="linear", noise_type="gaussian",
          noise_std_range=(0.1, 0.7), seed=42)
X = scm.sample(5000)
root_vars = [X[:, r].var() for r in scm.root_nodes]
print(f"Root variances: min={min(root_vars):.3f}, max={max(root_vars):.3f}, mean={np.mean(root_vars):.3f}")