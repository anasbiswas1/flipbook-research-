```json
{
 "stage_11": {
  "C1_certificate": {
   "holds": true,
   "violations": []
  },
  "C2_leakage": {
   "B0_O1_V2_natural_n10": 0.9249999999999998,
   "B0_O1_V2_planted_n10": 0.9349999999999999,
   "B0_text_add_n1_natural": 0.19999999999999996,
   "holds": true
  },
  "C3_utility": {
   "C_eps2": {
    "completion": 1.0,
    "completion_B0": 1.0,
    "half_gap_stat_mean": -0.02583333333333333,
    "hi": 0.0397232142857143,
    "holds": false,
    "lo": -0.09279166666666669
   },
   "Cm_p0.6_E20": {
    "completion": 1.0,
    "completion_B0": 1.0,
    "half_gap_stat_mean": 0.7780555555555556,
    "hi": 0.8447797619047619,
    "holds": true,
    "lo": 0.7146765873015873
   },
   "D_a0.74_E20": {
    "completion": 1.0,
    "completion_B0": 1.0,
    "half_gap_stat_mean": 0.8929761904761906,
    "hi": 0.9468720238095238,
    "holds": true,
    "lo": 0.8383700396825398
   }
  },
  "C4_reuse": {
   "Cf_n20": 0.79,
   "Cm_n20": 0.6725000000000001,
   "ceiling_Cm": 0.74,
   "holds": true
  },
  "C5_side_information": {
   "B0_O1_V2_n5": 0.825,
   "B0_O3_V2_n5": 0.7,
   "holds": true
  },
  "C6_offer_noise": {
   "B0_O2_V1_n10": 0.77,
   "B4n_O2_V1_n10": 0.7375,
   "B4n_regret_common": 0.3355555555555555,
   "note": "B3 and B4 are view checks (V3 and V2 of B0); B4n is the real offer-noise defence"
  },
  "C7_floor": {
   "closed_natural": 0.9679964311972837,
   "holds": true,
   "max_accuracy_any_view_prefix": 0.7
  }
 },
 "stage_12": {
  "C1_attacker": {
   "exceedances": 0,
   "holds": true
  },
  "C1_sensitivity": {
   "exceedances": 0,
   "holds": true
  },
  "C1_sweep": {
   "exceedances_V2": 0,
   "exceedances_V4": 0,
   "holds": true
  },
  "C5_attacker": {
   "B0_attack_n1": 0.795,
   "B0_attack_n20": 0.855,
   "Cf_attack_n20": 0.915,
   "Cm_E20_attack_n20": 0.59,
   "D_E1_attack_n20": 0.88,
   "D_E20_attack_n20": 0.655,
   "note": "the exact observer with every other card given is the side-information adversary; under the attacker it stays within the ceiling on every mechanism condition"
  },
  "pareto_front": [
   "B6",
   "D_a0.55_E20",
   "D_a0.6_E20",
   "D_a0.6_E10",
   "D_a0.6_E5",
   "D_a0.74_E20",
   "D_a0.74_E10",
   "D_a0.74_E5",
   "D_a0.9_E20",
   "B0"
  ],
  "sensitivity_B0_acc10_range": [
   0.75,
   1.0
  ],
  "sensitivity_Cm_acc10_max": 0.71,
  "sensitivity_D_acc10_max": 0.7916666666666666
 },
 "operating_points": {
  "C": "C_eps2",
  "Cm": "Cm_p0.6_E20",
  "D": "D_a0.74_E20"
 }
}
```