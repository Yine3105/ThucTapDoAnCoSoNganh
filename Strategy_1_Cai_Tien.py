import numpy as np
import matplotlib.pyplot as plt
import re
from sklearn.neighbors import KDTree

# =========================================
# 1. đọc dữ liệu từ file
# =========================================
def load_points(filepath):
    points = {}
    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()[1:]
        for line in lines:
            line = re.sub(r"\s+", " ", line).strip()
            if not line:
                continue
            pid, x, y = line.split()
            points[pid] = (float(x), float(y))
    return points


FILE_PATH = r"D:\School\Thực tập đồ án cơ sở ngành\Thực tập đồ án cơ sở ngành\input\minhhoa.txt"

points = load_points(FILE_PATH)
labels = list(points.keys())
coords = np.array([points[k] for k in labels])
n = len(coords)

print(f"\nSố điểm dữ liệu: {n}")

# =========================================
# 2. khoảng cách giữa các điểm
# =========================================
dist_matrix = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        dist_matrix[i, j] = np.linalg.norm(coords[i] - coords[j])

print("\nMA TRẬN KHOẢNG CÁCH EUCLID")
header = "     " + "".join([f"{labels[j]:>10}" for j in range(n)])
print(header)
for i in range(n):
    row = f"{labels[i]:<5}"
    for j in range(n):
        row += f"{dist_matrix[i, j]:10.3f}"
    print(row)

# =========================================
# 3. KD-TREE + NEAREST NEIGHBOR
# =========================================
tree = KDTree(coords)
dists, inds = tree.query(coords, k=2)
nn_dist = dists[:, 1]
nn_index = inds[:, 1]

print("\nLÁNG GIỀNG GẦN NHẤT (Nearest Neighbor)")
print(f"{'Point':<6}{'NN':<6}{'NN_dist':>12}{'r':>12}")
for i in range(n):
    print(f"{labels[i]:<6}{labels[nn_index[i]]:<6}{nn_dist[i]:12.4f}{(nn_dist[i]/2):12.4f}")

# =========================================
# 4. tìm điểm đại diện cho cụm khi gom cụm
# =========================================
parent = list(range(n))

def find(u):
    if parent[u] != u:
        parent[u] = find(parent[u])
    return parent[u]

def union(u, v):
    pu, pv = find(u), find(v)
    if pu != pv:
        parent[pv] = pu

# =========================================
# 5. hàm vẽ
# =========================================
def draw_step(step, r, expanded):
    plt.figure(figsize=(7, 7))

    for i, (x, y) in enumerate(coords):
        if expanded[i]:
            plt.scatter(x, y, color="red", s=80, zorder=3)
            circle = plt.Circle((x, y), r, color="blue", fill=False, linewidth=1)
            plt.gca().add_patch(circle)
        else:
            plt.scatter(x, y, color="black", s=60, zorder=3)

        plt.text(x + 3, y + 3, labels[i], fontsize=9)

    plt.title(f"Strategy_1 – Step {step}, r = {r:.4f}")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.axis("equal")
    plt.grid(True)
    plt.show()
# =========================================
# 6. Thuật toán đề xuất
# =========================================
has_topo = np.zeros(n, dtype=bool)
expanded = np.zeros(n, dtype=bool)

# Step 0
r = 0.0
step = 0
print(f"\nStep {step}: r = {r}")
draw_step(step, r, expanded, has_topo)

candidate_radii = sorted(set(nn_dist / 2))

EPS = 1e-9
step = 1

for r in candidate_radii:
    print(f"\nStep {step}: r = {r:.4f}")

    eligible = np.where(nn_dist <= 2*r + EPS)[0]
    newly_expanded = [i for i in eligible if not expanded[i]]
    if newly_expanded:
        print("Các điểm được mở rộng:",
            [labels[i] for i in newly_expanded])

    if len(eligible) == 0:
        print("Không có điểm mới thỏa điều kiện → bỏ qua mức r này")
        step += 1
        continue
        
    neighbors = tree.query_radius(coords, r=2*r + EPS)

    merged_pairs = []

    for i in eligible:
        if not expanded[i]:
            expanded[i] = True
        for j in neighbors[i]:
            if i != j:
                has_topo[i] = True
                has_topo[j] = True

                if find(i) != find(j):
                    union(i, j)
                    merged_pairs.append((labels[i], labels[j]))

    if merged_pairs:
        print("Các cặp được gộp:")
        for p, q in merged_pairs:
            print(f"  ({p}, {q})")
    else:
        print("Không có cặp nào được gộp")

    clusters = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(labels[i])

    print("Cụm hiện tại:")
    for idx, pts in enumerate(clusters.values(), 1):
        print(f"  Cụm {idx}: {pts}")

    draw_step(step, r, expanded, has_topo)
    step += 1

print("\nKẾT QUẢ PHÂN CỤM CUỐI CÙNG")
clusters = {}
for i in range(n):
    clusters.setdefault(find(i), []).append(labels[i])

for idx, pts in enumerate(clusters.values(), 1):
    print(f"Cụm {idx}: {pts}")