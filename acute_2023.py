import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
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


# ====== ĐƯỜNG DẪN FILE ======
FILE_PATH = r"D:\School\Thực tập đồ án cơ sở ngành\Thực tập đồ án cơ sở ngành\input\minhhoa.txt"

points = load_points(FILE_PATH)
labels = list(points.keys())
coords = np.array([points[k] for k in labels])
n = len(coords)

print(f"Số điểm: {n}")

# -----------------------------------------
# 2. KDTree + Nearest Neighbor (Topo core)
# -----------------------------------------
tree = KDTree(coords)

# NN: chính nó + NN gần nhất
dists, inds = tree.query(coords, k=2)
nn_dist = dists[:, 1]
nn_index = inds[:, 1]

print("\nNearest Neighbor")
print(f"{'Point':<6}{'NN':<6}{'Dist'}")
for i in range(n):
    print(f"{labels[i]:<6}{labels[nn_index[i]]:<6}{nn_dist[i]:.4f}")

# -----------------------------------------
# 3. Union-Find (quản lý cụm)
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
# 4. Vẽ (tự tắt khi dữ liệu lớn)
# -----------------------------------------
ENABLE_DRAW = n <= 300   # >300 điểm thì tắt vẽ

def draw_step(step, r, expanded):
    if not ENABLE_DRAW:
        return

    plt.figure(figsize=(8, 6))
    for i, (x, y) in enumerate(coords):
        color = "red" if expanded[i] else "black"
        plt.scatter(x, y, s=60, color=color)
        plt.text(x + 0.05, y + 0.05, labels[i], fontsize=9)

    for i, flag in enumerate(expanded):
        if flag:
            circle = plt.Circle(coords[i], r, fill=False, color="blue", linewidth=1)
            plt.gca().add_patch(circle)

    plt.title(f"A-CLUTE (2016) — Step {step}, r = {r:.4f}")
    plt.axis("equal")
    plt.grid(True)
    plt.show()

# -----------------------------------------
# 5. A-CLUTE Algorithm
# -----------------------------------------
# Step 0
expanded = np.zeros(n, dtype=bool)
step = 0
r = 0

print(f"\nStep {step}: r = {r}")

# Step 1: r0 = 1/2 * min NN
r = np.min(nn_dist) / 2
step = 1

print(f"\nStep {step}: r0 = {r:.4f}")

neighbors = tree.query_radius(coords, r=2 * r)

for i in range(n):
    if len(neighbors[i]) > 1:
        expanded[i] = True
        for j in neighbors[i]:
            if i != j:
                union(i, j)
                expanded[j] = True
draw_step(step, r, expanded=np.ones(n, dtype=bool))
# Step >= 2
delta_r = float(input("\nNhập bước nhảy Δr: "))
step = 2

while True:
    r += delta_r
    print(f"\nStep {step}: r = {r:.4f}")

    neighbors = tree.query_radius(coords, r=2 * r)

    changed = False
    expanded_now = []

    for i in range(n):
        for j in neighbors[i]:
            if i == j:
                continue

            if find(i) != find(j):
                union(i, j)
                changed = True
                expanded_now.append((i, j))
        expandable_points = sorted(set(expandable_points))
        merged_pairs = list(set(tuple(sorted(p)) for p in merged_pairs))

        if expandable_points:
            print("Các điểm có thể mở rộng:")
            print(" ", [labels[i] for i in expandable_points])
        else:
            print("Không có điểm nào có thể mở rộng")

        if merged_pairs:
            print("Các cặp được gộp:")
            for i, j in merged_pairs:
                print(f"  ({labels[i]}, {labels[j]})")
        else:
            print("Không có cặp nào được gộp")
    # In cụm hiện tại
    clusters = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(i)

    print("Cụm hiện tại:")
    for idx, pts in enumerate(clusters.values(), 1):
        print(f"  Cụm {idx}: {[labels[i] for i in pts]}")

    # vẽ
    draw_step(step, r, expanded=np.ones(n, dtype=bool))

    # điều kiện dừng chuẩn A-CLUTE6
    if not changed:
        print(" Không còn quan hệ topo mới → dừng thuật toán")
        break

    step += 1
# -----------------------------------------
# 6. Kết quả cuối
# -----------------------------------------
clusters = {}
for i in range(n):
    clusters.setdefault(find(i), []).append(i)

print("\nKẾT QUẢ CUỐI CÙNG — A-CLUTE (2023)")
for idx, pts in enumerate(clusters.values(), 1):
    print(f"Cụm {idx}:", [labels[i] for i in pts])
