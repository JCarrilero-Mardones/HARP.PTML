# -*- coding: utf-8 -*-
"""
@author: jcm
"""

thresholds = {
    "T_LDA_Y": 0.10078763307536204,
    "T_RF_Y": 0.2272705194188455,
    "T_LDA_B": 0.317059923958743,
    "T_RF_B": 0.350020242558734,
    }

models = {
    "LDA": "modelos/LDA.pkl",
    "RF": "modelos/Forest.pkl",
    }

m_map = {
    "RF Youden": ("RF", "T_RF_Y"),
    "RF Balanced": ("RF", "T_RF_B"),
    "LDA Youden": ("LDA", "T_LDA_Y"),
    "LDA Balanced": ("LDA", "T_LDA_B")
}
