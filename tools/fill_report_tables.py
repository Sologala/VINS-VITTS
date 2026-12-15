"""Fill the frontend MC table into docs/report.md (replaces [todo-mc-table])."""
import json
import os

V = [
    ("S", "results/mc_S.json"),
    ("F-seg", "results/mc_Fseg.json"),
    ("F-rembg", "results/mc_Frembg.json"),
]


def main():
    rows = []
    for name, path in V:
        if not os.path.exists(path):
            print(f"missing {path}")
            return
        mc = json.load(open(path))
        m = mc["metrics"]
        rows.append((name, m))

    lines = [
        "| 变体 | 相对位置 RMSE | 目标位置 RMSE | 机器人位置 RMSE | 目标朝向 RMSE | 机器人朝向 RMSE |",
        "|---|---|---|---|---|---|",
    ]
    for name, m in rows:
        lines.append(
            f"| **{name}** | {m['rel_rmse']['mean']:.3f} ± {m['rel_rmse']['std']:.3f} m | "
            f"{m['tgt_pos_rmse']['mean']:.3f} ± {m['tgt_pos_rmse']['std']:.3f} m | "
            f"{m['imu_pos_rmse']['mean']:.3f} ± {m['imu_pos_rmse']['std']:.3f} m | "
            f"{m['tgt_orient_rmse']['mean']:.1f} ± {m['tgt_orient_rmse']['std']:.1f}° | "
            f"{m['imu_orient_rmse']['mean']:.1f} ± {m['imu_orient_rmse']['std']:.1f}° |"
        )
    table = "\n".join(lines)

    p = "docs/report.md"
    s = open(p).read()
    assert "[todo-mc-table]" in s
    s = s.replace("[todo-mc-table]", table)
    open(p, "w").write(s)
    print("table filled:")
    print(table)


if __name__ == "__main__":
    main()
