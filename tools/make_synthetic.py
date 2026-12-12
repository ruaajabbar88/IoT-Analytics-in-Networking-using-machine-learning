"""Create a SYNTHETIC file with the same columns as IoTID20.

FOR SOFTWARE TESTING ONLY - numbers produced from this file are NOT results
and must never be reported in the thesis.  It mimics the schema, the class
imbalance, duplicated flows, identifier columns correlated with the class and
attack sessions captured at different times, so every code path can be run.
"""
import argparse

import numpy as np
import pandas as pd

FEATURES = """Flow_Duration Tot_Fwd_Pkts Tot_Bwd_Pkts TotLen_Fwd_Pkts TotLen_Bwd_Pkts Fwd_Pkt_Len_Max
Fwd_Pkt_Len_Min Fwd_Pkt_Len_Mean Fwd_Pkt_Len_Std Bwd_Pkt_Len_Max Bwd_Pkt_Len_Min Bwd_Pkt_Len_Mean
Bwd_Pkt_Len_Std Flow_Byts/s Flow_Pkts/s Flow_IAT_Mean Flow_IAT_Std Flow_IAT_Max Flow_IAT_Min
Fwd_IAT_Tot Fwd_IAT_Mean Fwd_IAT_Std Fwd_IAT_Max Fwd_IAT_Min Bwd_IAT_Tot Bwd_IAT_Mean Bwd_IAT_Std
Bwd_IAT_Max Bwd_IAT_Min Fwd_PSH_Flags Fwd_Header_Len Bwd_Header_Len Fwd_Pkts/s Bwd_Pkts/s
Pkt_Len_Min Pkt_Len_Max Pkt_Len_Mean Pkt_Len_Std Pkt_Len_Var FIN_Flag_Cnt SYN_Flag_Cnt RST_Flag_Cnt
PSH_Flag_Cnt ACK_Flag_Cnt URG_Flag_Cnt Down/Up_Ratio Pkt_Size_Avg Fwd_Seg_Size_Avg Bwd_Seg_Size_Avg
Subflow_Fwd_Pkts Subflow_Fwd_Byts Subflow_Bwd_Pkts Subflow_Bwd_Byts Init_Fwd_Win_Byts Init_Bwd_Win_Byts
Fwd_Act_Data_Pkts Fwd_Seg_Size_Min Active_Mean Active_Std Active_Max Active_Min Idle_Mean Idle_Std
Idle_Max Idle_Min Fwd_URG_Flags Bwd_URG_Flags""".split()

# (category, subcategory, share) - shares follow the published IoTID20 distribution
CLASSES = [("Normal", "Normal", 0.064), ("DoS", "DoS-Synflooding", 0.095),
           ("MITM ARP Spoofing", "MITM ARP Spoofing", 0.057),
           ("Mirai", "Mirai-Ackflooding", 0.088), ("Mirai", "Mirai-HTTP Flooding", 0.089),
           ("Mirai", "Mirai-Hostbruteforceg", 0.194), ("Mirai", "Mirai-UDP Flooding", 0.293),
           ("Scan", "Scan Hostport", 0.035), ("Scan", "Scan Port OS", 0.085)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=60000)
    ap.add_argument("--out", default="synthetic_iotid20_TEST_ONLY.csv")
    a = ap.parse_args()
    rng = np.random.default_rng(7)
    nf = len(FEATURES)
    cat_centres = {c: rng.normal(0, 1.2, nf) for c in {c for c, _, _ in CLASSES}}
    frames = []
    for k, (cat, sub, share) in enumerate(CLASSES):
        n = int(a.rows * share)
        centre = cat_centres[cat] + rng.normal(0, 0.35, nf)        # sub-types overlap
        Z = centre + rng.normal(0, 1.0, (n, nf))
        Z[rng.random(n) < 0.08] += rng.normal(0, 1.5, nf)          # noisy flows
        V = np.round(np.exp(Z + 3), 1).astype(np.float64)
        d = pd.DataFrame(V, columns=FEATURES)
        d["Fwd_URG_Flags"] = 0.0                                     # constant column
        d.loc[d.sample(frac=0.002, random_state=k).index, "Flow_Byts/s"] = np.inf
        host = 2 + (k % 4) + rng.integers(0, 3, n) * (cat == "Normal")
        d.insert(0, "Flow_ID", [f"192.168.0.{h}-192.168.0.1-{p}" for h, p in zip(host, rng.integers(1, 9, n))])
        d.insert(1, "Src_IP", [f"192.168.0.{h}" for h in host])
        d.insert(2, "Src_Port", rng.integers(1024, 65535, n))
        d.insert(3, "Dst_IP", "192.168.0.1")
        d.insert(4, "Dst_Port", rng.choice([80, 443, 8080, 554, 23], n))
        d.insert(5, "Protocol", rng.choice([6, 17], n))
        day = 20 + k if cat != "Normal" else rng.integers(20, 30, n)
        sec = rng.integers(0, 3600 * 5, n)
        d.insert(6, "Timestamp", [f"{dd:02d}/07/2019 {s//3600+1:02d}:{s%3600//60:02d}:{s%60:02d} AM"
                                  for dd, s in zip(np.broadcast_to(day, n), sec)])
        d["Label"] = "Normal" if cat == "Normal" else "Anomaly"
        d["Cat"], d["Sub_Cat"] = cat, sub
        dup = d.sample(frac=0.25, random_state=k)                    # duplicated flows
        frames += [d, dup]
    df = pd.concat(frames).sample(frac=1, random_state=1)
    df.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {df.shape}  (SYNTHETIC - testing only)")


if __name__ == "__main__":
    main()
