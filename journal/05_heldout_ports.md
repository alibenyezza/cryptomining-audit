# 05_heldout_ports

## Question / hypothesis

Does the port-free random forest still detect miners on a mining port it never saw during training (H3, objective O3)?

## Method

- For each of the 5 main mining ports (4444, 5555, 14444, 3333, 443), the Miner flows of that port are removed from the tuning set. Other flows on the port are kept (443 is also normal HTTPS).
- Model: the tuned random forest of 03, behaviour view (no port).
- Metric: recall at 0.1% FPR on the February miners of the port, against all February Other flows (oracle threshold, as in 01-04), 95% session-bootstrap interval.

## Status

- **State:** done
- **Headline result:**

  | Port | Feb miner flows (sessions) | Standard training | Port held out |
  |---|---|---|---|
  | 4444 | 9,393 (785) | 0.999 [0.999, 1.000] | 0.943 [0.891, 0.988] |
  | 5555 | 2,316 (517) | 0.995 [0.991, 0.998] | 0.870 [0.783, 0.908] |
  | 14444 | 1,243 (588) | 1.000 [0.998, 1.000] | 0.998 [0.995, 1.000] |
  | 3333 | 256 (65) | 0.984 [0.963, 1.000] | 0.031 [0.007, 0.067] |
  | 443 | 132 (19) | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

- **Reading:**
  - On 4 of the 5 ports the forest still catches most miners it never saw on that port (0.87 to 1.00), but it loses 6 and 13 points on 4444 and 5555.
  - On 3333 it collapses: the miners of this port probably look like nothing else in training, so the forest seems to have learned what each pool looks like, not mining in general (H3 holds for this port; to be checked by the error analysis).
  - 443 has only 19 sessions: its interval is too optimistic to conclude.
- **Why 3333 collapses (medians on the tuning set):**
  - 3333 miners send about 17 packets per flow, against about 200 for the other miners and 24 for benign flows; they also send far fewer bytes and have only 17 of the 30 first packets recorded.
  - Only their duration (300 s, the exporter timeout) looks like the other miners.
  - So they are low-traffic mining connections that look closer to benign traffic than to the miners of the other ports. Without 3333 in training, the forest has never seen this kind of miner.
- **Next:** the same test on the 1D CNN.
