import numpy as np
import matplotlib.pyplot as plt
import re
from sklearn.neighbors import KDTree

# -----------------------------------------
# 1. Load points
# -----------------------------------------
def load_points(filepath):
    points = {}
    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()[1:]  # bỏ header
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

# -----------------------------------------
# 2. MA TRẬN KHOẢNG CÁCH 
# -----------------------------------------
dist_matrix = np.zeros((n, n))

for i in range(n):
    for j in range(n):
        dist_matrix[i, j] = np.linalg.norm(coords[i] - coords[j])

print("\nMA TRẬN KHOẢNG CÁCH EUCLID")
header = "     " + "".join([f"{labels[j]:>8}" for j in range(n)])
print(header)

for i in range(n):
    row = f"{labels[i]:<5}"
    for j in range(n):
        row += f"{dist_matrix[i, j]:8.3f}"
    print(row)

# -----------------------------------------
# 3. KDTree + Nearest Neighbor
# -----------------------------------------
tree = KDTree(coords)

dists, inds = tree.query(coords, k=2)
nn_dist = dists[:, 1]
nn_index = inds[:, 1]

print("\nLÁNG GIỀNG GẦN NHẤT (Nearest Neighbor)")
print(f"{'Point':<6}{'NN':<6}{'NN_dist':>12}{'r':>12}")

for i in range(n):
    r_i = nn_dist[i] / 2
    print(f"{labels[i]:<6}{labels[nn_index[i]]:<6}{nn_dist[i]:12.4f}{r_i:12.4f}")

# -----------------------------------------
# 4. Union-Find (quản lý cụm)
# -----------------------------------------
parent = list(range(n))

def find(u):
    if parent[u] != u:
        parent[u] = find(parent[u])
    return parent[u]

def union(u, v):
    pu, pv = find(u), find(v)
    if pu != pv:
        parent[pv] = pu


# -----------------------------------------
# 4.5. Hàm vẽ minh họa từng bước
# -----------------------------------------
def draw_step(step, r, expanded, has_topo):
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

# -----------------------------------------
# 5. Trạng thái Strategy_1
# -----------------------------------------
expanded = np.zeros(n, dtype=bool)   # điểm đã mở rộng bán kính
has_topo = np.zeros(n, dtype=bool)   # điểm đã tạo quan hệ topo

# -----------------------------------------
# 6. STRATEGY_1
# -----------------------------------------

# r0 = 1/2 * min NN
r = np.min(nn_dist) / 2
print(f"\nBán kính ban đầu r0 = 0")
draw_step(step=0, r=0, expanded=expanded, has_topo=has_topo)

delta_r = float(input("Nhập bước nhảy Δr: "))
step = 1

while True:
    print(f"\nStep {step}: r = {r:.4f}")

    # Các điểm thỏa điều kiện Strategy_1
    EPS = 1e-9
    eligible = np.where((nn_dist <= 2 * r + EPS) & (~has_topo))[0]

    if len(eligible) == 0:
        print("Không còn điểm nào thỏa điều kiện mở rộng → DỪNG")
        break

    neighbors = tree.query_radius(coords, r=2 * r + EPS)

    expanded_points = []
    merged_pairs = []

    for i in eligible:
        if expanded[i]:
            continue

        expanded[i] = True
        expanded_points.append(labels[i])

        for j in neighbors[i]:
            if i != j:
                has_topo[i] = True
                has_topo[j] = True

                if find(i) != find(j):
                    union(i, j)
                    merged_pairs.append((labels[i], labels[j]))

    if expanded_points:
        print("Các điểm được mở rộng:", expanded_points)

    if merged_pairs:
        print("Các cặp được gộp:")
        for p, q in merged_pairs:
            print(f"  ({p}, {q})")
    else:
        print("Không có cặp nào được gộp")

    # In cụm hiện tại
    clusters = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(labels[i])

    print("Cụm hiện tại:")
    for idx, pts in enumerate(clusters.values(), 1):
        print(f"  Cụm {idx}: {pts}")
    draw_step(step, r, expanded, has_topo)

    r += delta_r
    step += 1

print("\nKẾT QUẢ PHÂN CỤM CUỐI CÙNG")
clusters = {}
for i in range(n):
    clusters.setdefault(find(i), []).append(labels[i])

for idx, pts in enumerate(clusters.values(), 1):
    print(f"Cụm {idx}: {pts}")