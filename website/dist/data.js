// Curated from Action Decision Models for Computer Use (arXiv:2612.11711v1).
// Gains written in % are absolute percentage-point differences, matching the paper.
window.ADM_DATA = {
  "charts": {
    "web": {
      "title": "Web-task performance (1,045 live tasks)",
      "source": "Table 1 (arXiv:2612.11711v1)",
      "views": {
        "local": {
          "labels": ["WebVoyager", "Online-Mind2Web", "DeepShop", "Mean"],
          "series": [
            {"name": "SFT-4B (N=1)", "values": [47.1, 28.9, 43.8, 39.9], "color": "#a8a3b2"},
            {"name": "+ ADM-4B (N=5)", "values": [51.0, 37.3, 48.9, 45.7], "color": "#654fa1"}
          ],
          "note": "Local browsers · three-run means · 30 steps.",
          "metric": "Overall success (%)",
          "max": 100,
          "min": 0
        },
        "stealth": {
          "labels": ["WebVoyager", "Online-Mind2Web", "DeepShop", "Mean"],
          "series": [
            {"name": "SFT-4B (N=1)", "values": [62.9, 51.0, 42.7, 52.2], "color": "#a8a3b2"},
            {"name": "+ ADM-4B (N=5)", "values": [72.8, 56.7, 48.7, 59.4], "color": "#654fa1"}
          ],
          "note": "Stealth browsers · one run · 30 steps.",
          "metric": "Overall success (%)",
          "max": 100,
          "min": 0
        },
        "rl8b": {
          "labels": ["WebVoyager", "Online-Mind2Web", "DeepShop*", "Mean"],
          "series": [
            {"name": "RL-8B alone (N=1)", "values": [75.9, 59.8, 57.8, 64.5], "color": "#a8a3b2"},
            {"name": "+ ADM-4B (N=5)", "values": [80.0, 62.6, 63.3, 68.6], "color": "#654fa1"}
          ],
          "note": "WebVoyager / Online-Mind2Web: one stealth-browser run. *DeepShop: three local-browser runs. The mean combines these settings.",
          "metric": "Overall success (%)",
          "max": 100,
          "min": 0
        }
      }
    },
    "selectors": {
      "title": "ADMs vs. existing selectors & PRMs",
      "source": "Table 1 & Table A5 (arXiv:2612.11711v1)",
      "views": {
        "local-all": {
          "labels": [
            "SFT-4B alone (N=1)",
            "+ Majority vote",
            "+ WebDreamer-7B",
            "+ Kev-4B",
            "+ Best-of-Q-3B",
            "+ PRO-CUA-4B",
            "+ WebArbiter-7B",
            "+ ADM-4B (ours)",
            "+ Jev 1.13.0 (API)",
            "+ GPT-6.1 Sol (API)"
          ],
          "series": [
            {
              "name": "3-benchmark mean success",
              "values": [39.9, 40.5, 39.9, 39.1, 38.0, 36.4, 34.1, 45.7, 45.9, 49.9],
              "colors": [
                "#a8a3b2", "#8e889b", "#8e889b", "#8e889b", "#8e889b",
                "#8e889b", "#8e889b", "#654fa1", "#489379", "#489379"
              ],
              "color": "#654fa1"
            }
          ],
          "note": "Selectors use N=5 SFT-4B proposals in local browsers (30 steps); actor alone uses N=1. ADM-4B exceeds majority vote by 5.2 points and the tested open baselines.",
          "metric": "3-benchmark mean overall success (%)",
          "max": 60,
          "min": 0
        },
        "matched-webarbiter": {
          "labels": ["Online-Mind2Web", "WebArena-Lite", "Mean"],
          "series": [
            {"name": "GPT-4o alone", "values": [23.7, 22.5, 23.1], "color": "#a8a3b2"},
            {"name": "+ WebArbiter-7B", "values": [24.2, 38.8, 31.5], "color": "#7d7889"},
            {"name": "+ ADM-4B (ours)", "values": [35.5, 46.1, 40.8], "color": "#654fa1"}
          ],
          "note": "Matched to WebArbiter's GPT-4o actor at 1280 × 720 (Table A5): ADM-4B leads by +11.3% on OM2W and +7.3% on WebArena-Lite.",
          "metric": "Task success (%)",
          "max": 60,
          "min": 0
        }
      }
    },
    "transfer": {
      "title": "Beyond web browsing",
      "source": "Figure 8 & Table A8 (arXiv:2612.11711v1)",
      "views": {
        "all": {
          "labels": [
            "OSWorld-Verified · Qwen3.5-9B SFT",
            "ALFWorld · Qwen3.5-4B",
            "ALFWorld · GiGPO RL",
            "WebShop · Qwen3.5-4B",
            "WebShop · GiGPO RL"
          ],
          "series": [
            {"name": "Actor alone (N=1)", "values": [55.7, 39.6, 88.1, 16.2, 40.2], "color": "#a8a3b2"},
            {"name": "+ ADM-4B (N=5)", "values": [60.1, 64.2, 93.3, 24.4, 41.8], "color": "#654fa1"},
            {"name": "+ GPT-6.1 Sol selector", "values": [67.3, 68.7, 93.3, 26.8, 44.2], "color": "#489379"}
          ],
          "note": "OSWorld-Verified (361 tasks), ALFWorld (134), WebShop (500). Each ADM is trained on its own environment.",
          "metric": "Task success (%)",
          "max": 100,
          "min": 0
        },
        "qwen": {
          "labels": ["OSWorld-Verified (9B SFT)", "ALFWorld (4B)", "WebShop (4B)"],
          "series": [
            {"name": "Qwen actor (N=1)", "values": [55.7, 39.6, 16.2], "color": "#a8a3b2"},
            {"name": "+ ADM-4B (N=5)", "values": [60.1, 64.2, 24.4], "color": "#654fa1"},
            {"name": "+ GPT-6.1 Sol selector", "values": [67.3, 68.7, 26.8], "color": "#489379"}
          ],
          "note": "Qwen3.5-9B SFT on OSWorld-Verified; Qwen3.5-4B on ALFWorld and WebShop.",
          "metric": "Task success (%)",
          "max": 100,
          "min": 0
        },
        "gigpo": {
          "labels": ["ALFWorld (GiGPO)", "WebShop (GiGPO)"],
          "series": [
            {"name": "GiGPO RL actor (N=1)", "values": [88.1, 40.2], "color": "#a8a3b2"},
            {"name": "+ ADM-4B (N=5)", "values": [93.3, 41.8], "color": "#654fa1"},
            {"name": "+ GPT-6.1 Sol selector", "values": [93.3, 44.2], "color": "#489379"}
          ],
          "note": "RL-trained GiGPO actors: +5.2% on ALFWorld (matching GPT-6.1 Sol at 93.3%), +1.6% on WebShop.",
          "metric": "Task success (%)",
          "max": 100,
          "min": 0
        }
      }
    },
    "offline": {
      "title": "Offline policy distillation (single sample N=1)",
      "source": "Table 2 & Table A14 (arXiv:2612.11711v1)",
      "views": {
        "mean": {
          "labels": [
            "SFT-4B actor",
            "Filtered SFT",
            "Teacher SFT (235B)",
            "DPO (ADM pairs)",
            "RPO (ADM pairs, ours)"
          ],
          "series": [
            {
              "name": "3-benchmark mean success (N=1)",
              "values": [39.4, 37.9, 39.4, 42.1, 45.1],
              "colors": ["#a8a3b2", "#8e889b", "#8e889b", "#9575ee", "#654fa1"],
              "deltas": ["", "−1.5%", "+0.0%", "+2.7%", "+5.7%"],
              "color": "#654fa1"
            }
          ],
          "note": "Single-action inference (N=1, zero test-time search) averaged equally across WebVoyager, Online-Mind2Web, and DeepShop.",
          "metric": "Mean overall success at N=1 (%)",
          "max": 60,
          "min": 0
        },
        "benchmarks": {
          "labels": ["WebVoyager", "Online-Mind2Web", "DeepShop", "Mean"],
          "series": [
            {"name": "SFT-4B actor", "values": [41.5, 30.7, 46.0, 39.4], "color": "#a8a3b2"},
            {"name": "DPO (ADM pairs)", "values": [44.2, 36.0, 46.0, 42.1], "color": "#9575ee"},
            {"name": "RPO (ADM pairs)", "values": [46.1, 39.3, 50.0, 45.1], "color": "#654fa1"}
          ],
          "note": "RPO improves every benchmark at N=1 (+4.6% WebVoyager, +8.6% Online-Mind2Web, +4.0% DeepShop).",
          "metric": "Overall success at N=1 (%)",
          "max": 60,
          "min": 0
        }
      }
    }
  },
  "figure2Modes": {
    "all": {
      "label": "Complete view",
      "active": ["shared-present", "lookahead-prefix", "oracle-rollouts", "row-pre-exec", "row-oracle", "row-lookahead", "student-distill"],
      "note": "Compare present-only choices, short lookahead, and outcome labels. The student learns to choose without rollouts."
    },
    "pre-exec": {
      "label": "Pre-execution",
      "active": ["shared-present", "row-pre-exec"],
      "note": "Uses current context and candidates; picks a₁ with 60% held-out success in this illustration."
    },
    "oracle": {
      "label": "Outcome Oracle",
      "active": ["shared-present", "oracle-rollouts", "row-oracle"],
      "note": "Uses outcomes from rollouts 1–3 to pick a₃. Separate rollouts 4–8 score it at 80%."
    },
    "lookahead": {
      "label": "Lookahead (H=4)",
      "active": ["shared-present", "lookahead-prefix", "row-lookahead"],
      "note": "Sees four future states, without terminal outcomes, and picks a₃: 80% held-out success."
    },
    "student": {
      "label": "Student ADM",
      "active": ["shared-present", "row-lookahead", "student-distill"],
      "note": "Learns the teacher’s choices from current context and candidates, without future trajectories."
    }
  },
  "palette": {
    "base": "#a8a3b2",
    "dark": "#7d7889",
    "adm": "#9575ee",
    "decoder": "#654fa1",
    "teacher": "#ed8b74",
    "api": "#489379"
  }
};
