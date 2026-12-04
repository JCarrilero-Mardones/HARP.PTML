# -*- coding: utf-8 -*-
"""
Created on Fri Feb  6 12:33:04 2026

@author: josea
"""

import sys
import os
try:
    import pyi_splash
except ImportError:
    pyi_splash = None
from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout,
    QComboBox, QMessageBox, QFileDialog, QLineEdit,
    QProgressBar, QFrame, QDialog
)
from PySide6.QtGui import QIcon, QPixmap, QGuiApplication
from PySide6.QtCore import Qt, QTimer, QObject, Signal, QThread
from PIL.ImageQt import ImageQt
import joblib
import config
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Draw, Crippen, rdMolDescriptors
import matplotlib
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from datetime import datetime

DESCRIPTORS_DF  = pd.read_excel("data/descriptors.xlsx")
VALID_PAIRS = pd.read_excel("data/valid_pairs.xlsx").astype(str)

#Build cache for the optimization of the preddiction process
MODEL_CACHE = {}
def get_model(m_name):
    if m_name not in MODEL_CACHE:
        MODEL_CACHE[m_name] = joblib.load(
            config.models[m_name]
        )
    return MODEL_CACHE[m_name]
PROTEIN_CACHE = {}
for prot in DESCRIPTORS_DF["PROTEIN"].dropna().unique():
    data = DESCRIPTORS_DF[
        DESCRIPTORS_DF["PROTEIN"] == prot
    ].iloc[0]
    PROTEIN_CACHE[prot] = np.array([
        data["Hfob-3"],
        data["Hfob-4"]
    ])
ACTIVITY_CACHE = {}
for act in DESCRIPTORS_DF["Activity"].dropna().unique():
    data = DESCRIPTORS_DF[
        DESCRIPTORS_DF["Activity"] == act
    ].iloc[0]
    ACTIVITY_CACHE[act] = np.array([
        data["f(vij)expt02"]
    ])
VALID_PAIRS = VALID_PAIRS[
    VALID_PAIRS["Activity"].isin(ACTIVITY_CACHE.keys()) &
    VALID_PAIRS["PROTEIN"].isin(PROTEIN_CACHE.keys())
]

#recover and calculate descriptors
def desc_proteina(prot):
    if prot not in PROTEIN_CACHE:
        raise RuntimeError(
            "Sorry but your protein is not in the database"
        )
    return PROTEIN_CACHE[prot]

def desc_fref(act):
    if act not in ACTIVITY_CACHE:
        raise RuntimeError(
            "Sorry but the chosen activity is not in the database"
        )
    return ACTIVITY_CACHE[act]

medias = np.array([3.53137785, 95.7863225])
AD_LOGP = (-1.37, 8.83)
AD_PSA = (17.82, 260.58)

def desc_mol(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Failed to read SMILES")
    desc_mol = np.array([
        Crippen.MolLogP(mol), 
        rdMolDescriptors.CalcTPSA(mol)
    ])
    return desc_mol - medias

def in_domain(desc):
    logp, psa = desc + medias
    return AD_LOGP[0] <= logp <= AD_LOGP[1] and AD_PSA[0] <= psa <= AD_PSA[1]

def results_dir():
    if getattr(sys, "frozen", False):
        base = os.path.dirname(sys.executable)
    else:
        base = os.path.dirname(os.path.abspath(__file__))
    folder = os.path.join(base, "Results")
    os.makedirs(folder, exist_ok=True)
    return folder

def rescale_probability(p, threshold):
    if p <= threshold:
        return (
            0.5 * p / threshold
        )
    return (
        0.5 +
        0.5 * (p - threshold)
        / (1 - threshold)
    )


#Prediction process
def predict(smiles, prot_desc, act_desc, model, threshold):
    X = np.concatenate([
        act_desc,
        desc_mol(smiles),
        prot_desc
    ])
    X = X.reshape(1, -1)
    proba = model.predict_proba(X)[0,1]
    active = proba >= threshold
    return proba, active


#Create Heatmap Window
class HeatmapWindow(QWidget):
    def __init__(self, heatmap_df):
        super().__init__()
        self.setWindowTitle("Prediction Heatmap")
        layout = QVBoxLayout(self)
        self.fig = Figure()
        self.canvas = FigureCanvasQTAgg(self.fig)
        layout.addWidget(self.canvas)
        self.plot_heatmap(heatmap_df)

    def plot_heatmap(self, data):
        # Remove proteins/activities without any prediction
        data = data.dropna(how="all").dropna(axis=1, how="all")
        n_rows, n_cols = data.shape

        # Size per cell, then reduced to fit the screen
        fig_w = max(6, 0.36 * n_cols + 2.5)
        fig_h = max(4, 0.34 * n_rows + 2.0)
        screen = QGuiApplication.primaryScreen().availableGeometry()
        scale = min(1.0,
                    0.92 * screen.width() / 100 / fig_w,
                    0.85 * screen.height() / 100 / fig_h)
        fig_w *= scale
        fig_h *= scale
        fs_tick = max(5, 9 * scale)        # axis labels
        fs_cell = max(4, 8 * scale)        # numbers inside the cells
        fs_title = max(7, 11 * scale)

        self.fig.set_size_inches(fig_w, fig_h)
        self.canvas.setFixedSize(int(fig_w * 100), int(fig_h * 100))

        cmap = matplotlib.colormaps["RdYlGn"].copy()
        cmap.set_bad("white")              # empty combinations

        ax = self.fig.add_subplot(111)
        im = ax.imshow(np.ma.masked_invalid(data.values), cmap=cmap,
                       aspect="auto", vmin=0, vmax=1)

        # One tick and one label for every column and row
        ax.set_xticks(np.arange(n_cols))
        ax.set_xticklabels(list(data.columns), rotation=45, ha="right",
                           fontsize=fs_tick)
        ax.set_yticks(np.arange(n_rows))
        ax.set_yticklabels(list(data.index), fontsize=fs_tick)

        # Grid between cells
        ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
        ax.grid(which="minor", color="#999999", linewidth=0.8)
        ax.tick_params(which="minor", length=0)

        ax.set_title("Predicted activity (probability rescaled so that the model cut-off is 0.5)",
                     fontsize=fs_title)

        for i in range(n_rows):
            for j in range(n_cols):
                v = data.iloc[i, j]
                if pd.notna(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                            fontsize=fs_cell)

        cbar = self.fig.colorbar(im, ax=ax)
        cbar.set_ticks([0, 0.5, 1])
        cbar.set_ticklabels(["0\nInactive", "0.5\nThreshold", "1\nActive"])
        cbar.set_label("Rescaled probability (0.5 = decision threshold)",
                       fontsize=fs_tick)
        cbar.ax.tick_params(labelsize=fs_tick)

        self.fig.tight_layout()
        self.canvas.draw()
        self.adjustSize()

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.fig.savefig(
            os.path.join(results_dir(), f"heatmap_{timestamp}.png"),
            dpi=300,
            bbox_inches="tight"
            )

# Runs function in separate thread and report progress
class Worker(QObject):
    progress = Signal(int)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.finished.emit(self.fn(self.progress.emit))
        except Exception as e:
            self.failed.emit(str(e))


# Predicts in chunks so that the progress can be reported
def predict_chunked(model, X, progress, chunk=2000):
    n = len(X)
    out = np.empty(n)
    for i in range(0, n, chunk):
        out[i:i + chunk] = model.predict_proba(X[i:i + chunk])[:, 1]
        progress(int(100 * min(i + chunk, n) / n))
    return out

# Runs a function in a separate thread and reports its progress
class ProgressDialog(QDialog):
    def __init__(self, parent=None, text="Please wait untill the prediction is done"):
        super().__init__(parent)
        self.setWindowTitle("HARP")
        self.setModal(True)
        self.setWindowFlags(Qt.Dialog | Qt.CustomizeWindowHint | Qt.WindowTitleHint)
        self.setFixedSize(340, 120)
        self.base_text = text
        self.dots = 0
        self.label = QLabel(text)
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setStyleSheet("font-size: 16px; font-weight: bold;")
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        layout = QVBoxLayout(self)
        layout.addWidget(self.label)
        layout.addWidget(self.bar)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
    def _tick(self):
        self.dots = (self.dots + 1) % 4
        self.label.setText(self.base_text + "." * self.dots)
    def start(self):
        self.bar.setValue(0)
        self.dots = 0
        self.label.setText(self.base_text)
        self.timer.start(400)
        self.show()
    def stop(self):
        self.timer.stop()
        self.hide()
    def set_value(self, v):
        self.bar.setValue(v)
    def reject(self):
        pass
    def closeEvent(self, event):
        event.ignore()
        



#Main progam frame
class PredictorApp(QWidget):
    def update_activities(self, prot):
        acts = sorted(VALID_PAIRS.loc[VALID_PAIRS["PROTEIN"] == prot, "Activity"].unique())
        self.activity_box.clear()
        self.activity_box.addItems(acts)
    def on_protein_changed(self, _):
        self.update_activities(self.protein_box.currentData())
    def __init__(self):
        super().__init__()
        self.progress_dialog = ProgressDialog(self)
        self.setWindowIcon(QIcon("logo.ico"))
        self.setWindowTitle("HARP, Heuristic Anti-Retroviral Predictor")
        self.setMinimumWidth(900)
        # Widgets
        # Single molecule
        self.smiles_edit = QLineEdit()
        self.smiles_edit.setPlaceholderText("Write or Paste Here Your SMILES")
        self.smiles_edit.textChanged.connect(self.draw_molecule)
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignHCenter | Qt.AlignTop)
        self.image_label.setMinimumSize(300, 200)
        self.button_single = QPushButton("Predict")
        self.button_single.clicked.connect(self.Predict_single)

        # Both
        self.model_box = QComboBox()
        self.model_box.addItems(config.m_map)
        label = QLabel()
        pixmap = QPixmap("logo.ico")
        label.setPixmap(pixmap)

        # Multiple molecule
        self.file_path = None
        self.df = None
        self.file_button = QPushButton("Load SMILES file")
        self.file_label = QLabel("No file selected")
        self.file_button.clicked.connect(self.load_smiles_file)
        self.smiles_list = []
        self.protein_box = QComboBox()
        prot_df = (DESCRIPTORS_DF[["PROTEIN", "LABEL"]].dropna()
                  .drop_duplicates("PROTEIN").sort_values("LABEL"))
        for acc, prot_label in zip(prot_df["PROTEIN"], prot_df["LABEL"]):
            self.protein_box.addItem(prot_label, acc)
        self.activity_box = QComboBox()
        self.button = QPushButton("Predict")
        self.button.clicked.connect(self.run_prediction)
        self.protein_box.currentIndexChanged.connect(self.on_protein_changed)
        self.update_activities(self.protein_box.currentData())
    
        def create_v_line() -> QFrame:
            line = QFrame()
            line.setFrameShape(QFrame.Shape.VLine)
            line.setFrameShadow(QFrame.Shadow.Sunken)
            return line
        
        
        def create_title(text) -> QWidget:
            box = QWidget()
            v = QVBoxLayout(box)
            v.setContentsMargins(0, 0, 0, 6)
            lab = QLabel(text)
            lab.setStyleSheet("font-size: 15px; font-weight: bold; color: #1565C0;")
            line = QFrame()
            line.setFrameShape(QFrame.Shape.HLine)
            line.setFrameShadow(QFrame.Shadow.Sunken)
            v.addWidget(lab)
            v.addWidget(line)
            return box
        

        # Layout
        Programlayout = QHBoxLayout()
        Single = QVBoxLayout()
        layout = QVBoxLayout()
        Mid = QVBoxLayout()

        # Single
        Programlayout.addLayout(Single)
        Single.addWidget(create_title("Single molecule"))
        Single.addWidget(self.smiles_edit)
        Single.addWidget(self.image_label)
        Single.addWidget(self.button_single)
                
        # Model
        model_layout  = QHBoxLayout()
        model_label  = QLabel("Model")
        model_help  = QLabel("ⓘ")
        model_help.setStyleSheet("""
                                   color: #1565C0;
                                   font-size: 14px;
                                   font-weight: bold;
                                   """)
        model_help .setToolTip(
            "Machine learning model used for activity prediction."
            )
        model_layout.addWidget(model_label)
        model_layout.addWidget(model_help)
        model_layout.addStretch()
        
        Programlayout.addWidget(create_v_line())
        Programlayout.addLayout(Mid)
        Mid.addLayout(model_layout)
        Mid.addWidget(self.model_box)
        Mid.addWidget(label)
        
        # Multiple
        Programlayout.addWidget(create_v_line())
        Programlayout.addLayout(layout)
        layout.addWidget(create_title("Multiple molecules"))
        SMILES_layout  = QHBoxLayout()
        SMILES_label  = QLabel("SMILES")
        SMILES_help  = QLabel("ⓘ")
        SMILES_help.setStyleSheet("""
                                   color: #1565C0;
                                   font-size: 14px;
                                   font-weight: bold;
                                   """)
        SMILES_help .setToolTip(
            "Load your SMILES here."
            )
        SMILES_layout.addWidget(SMILES_label)
        SMILES_layout.addWidget(SMILES_help)
        SMILES_layout.addStretch()
        layout.addLayout(SMILES_layout)
        layout.addWidget(self.file_button)
        layout.addWidget(self.file_label)
        
        
        protein_layout = QHBoxLayout()
        protein_label = QLabel("Protein")
        protein_help = QLabel("ⓘ")
        protein_help.setStyleSheet("""
                                   color: #1565C0;
                                   font-size: 14px;
                                   font-weight: bold;
                                   """)
        protein_help.setToolTip(
            "Target protein and cell line used as descriptor by the predictive model."
            )
        protein_layout.addWidget(protein_label)
        protein_layout.addWidget(protein_help)
        protein_layout.addStretch()
        layout.addLayout(protein_layout)
        layout.addWidget(self.protein_box)
        
        activity_layout = QHBoxLayout()
        activity_label = QLabel("Activity")
        activity_help = QLabel("ⓘ")
        activity_help.setStyleSheet("""
                                   color: #1565C0;
                                   font-size: 14px;
                                   font-weight: bold;
                                   """)
        activity_help.setToolTip(
            "Reference biological activity used during prediction."
            )
        activity_layout.addWidget(activity_label)
        activity_layout.addWidget(activity_help)
        activity_layout.addStretch()
        layout.addLayout(activity_layout)
        layout.addWidget(self.activity_box)

        layout.addWidget(self.button)
        self.setLayout(Programlayout)
     
    
    def set_busy(self, busy):
        self.button.setEnabled(not busy)
        self.button_single.setEnabled(not busy)
        if busy:
            self.progress_dialog.start()
        else:
            self.progress_dialog.stop()

    def run_in_background(self, fn, on_done):
        self.set_busy(True)
        self.thread = QThread(self)
        self.worker = Worker(fn)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.progress_dialog.set_value)
        self.worker.finished.connect(on_done)
        self.worker.failed.connect(self.on_failed)
        self.worker.finished.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.thread.finished.connect(self.worker.deleteLater)
        self.thread.start()

    def on_failed(self, msg):
        self.set_busy(False)
        QMessageBox.critical(self, "Error", msg)

    # Smiles to drawing       
    def draw_molecule(self, *_):
        sing_smiles = self.smiles_edit.text().strip()
        mol = Chem.MolFromSmiles(sing_smiles)
        if not sing_smiles:
            self.image_label.clear()
            return
        if mol is None:
            self.image_label.setText("Not a valid SMILES")
            return
        # Imagen RDKit -> PIL
        img = Draw.MolToImage(mol, size=(300, 200))
        # PIL -> QPixmap
        qt_image = ImageQt(img)
        pixmap = QPixmap.fromImage(qt_image)
        self.image_label.setPixmap(pixmap)
            
    #Open Heatmap
    def open_heatmap_window(self, results_df):
        heatmap_df = results_df.pivot(
            index="Activity",
            columns="Protein",
            values="Rescaled_Probability"
            )
        self.heatmap_window = HeatmapWindow(
            heatmap_df
            )
        self.heatmap_window.show()
        
               
    # Single molecule predict
    def Predict_single(self):
        smiles = self.smiles_edit.text().strip()
        if not smiles:
            QMessageBox.warning(self, "Error", "Please enter a SMILES string.")
            return
        Z = self.model_box.currentText()
        m_name, m_threshold = config.m_map[Z]
        model = get_model(m_name)
        threshold = config.thresholds[m_threshold]
        try:
            mol_desc = desc_mol(smiles)
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
            return
        pairs = list(VALID_PAIRS[["PROTEIN", "Activity"]].itertuples(index=False, name=None))
        self._ctx = dict(Z=Z, threshold=threshold, in_domain=in_domain(mol_desc))

        def task(progress):
            X_list, meta = [], []
            for prot, act in pairs:
                X_list.append(np.concatenate([
                    ACTIVITY_CACHE[act], mol_desc, PROTEIN_CACHE[prot]]))
                meta.append((prot, act))
            probas = predict_chunked(model, np.vstack(X_list), progress)
            return meta, probas

        self.run_in_background(task, self.on_single_done)

    def on_single_done(self, result):
        meta, probas = result
        Z, threshold = self._ctx["Z"], self._ctx["threshold"]
        results_df = pd.DataFrame([{
            "Protein": prot,
            "Activity": act,
            "Probability": p,
            "Rescaled_Probability": rescale_probability(p, threshold),
            "Prediction": "ACTIVE" if p >= threshold else "INACTIVE",
            "Distance_to_threshold": p - threshold
        } for (prot, act), p in zip(meta, probas)])
        dom = self._ctx["in_domain"]
        results_df["In_domain"] = "Yes" if dom else "No"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = os.path.join(
            results_dir(), f"single_smiles_{Z}_{timestamp}.xlsx")
        results_df.to_excel(output_file, index=False)
        self.set_busy(False)
        self.open_heatmap_window(results_df)
        if dom:
            QMessageBox.information(self, "Completed",
                                    f"Results saved to:\n{output_file}")
        else:
            QMessageBox.warning(self, "Completed",
                f"Results saved to:\n{output_file}\n\n"
                "The molecule is outside the applicability domain "
                "(ALogP or PSA out of the range of the training compounds). "
                "Interpret the predictions with caution.")



    
    # Load smiles
    def load_smiles_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self,
            "Select SMILES file", "",
            "Data files (*.csv *.xlsx *.xls *.txt)"
        )
        if not file_path:
            return
        try:
            if file_path.endswith((".xlsx", ".xls")):
                df = pd.read_excel(file_path)
            elif file_path.endswith(".csv"):
                df = pd.read_csv(file_path)
            elif file_path.endswith(".txt"):
                df = pd.read_csv(file_path, header=None, names=["SMILES"])
            else:
                raise ValueError("Unsupported file format.")
                
            if "SMILES" not in df.columns:
                raise ValueError(
                    "The file must contain a column named 'SMILES'."
                )
            # Save dataframe and path
            self.df = df
            self.file_path = file_path

            n_molecules = self.df["SMILES"].notna().sum()

            self.file_label.setText(
                f"{os.path.basename(file_path)} "
                f"({n_molecules} molecules)"
            )
            
        except Exception as e:
            self.smiles_list = []
            QMessageBox.critical( self,"Error loading file", str(e))
    
    
    
    # Run predictions
    def run_prediction(self):
        if self.df is None:
            QMessageBox.warning(self, "No file", "Please load a SMILES file first.")
            return
        Z = self.model_box.currentText()
        m_name, m_threshold = config.m_map[Z]
        model = get_model(m_name)
        threshold = config.thresholds[m_threshold]
        try:
            prot_desc = desc_proteina(self.protein_box.currentData())
            act_desc = desc_fref(self.activity_box.currentText())
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
            return
        smiles_all = self.df["SMILES"].tolist()
        self._ctx = dict(Z=Z, threshold=threshold)

        def task(progress):
            X_list, valid, dom = [], [], []
            n = max(len(smiles_all), 1)
            for idx, s in enumerate(smiles_all):
                if pd.isna(s):
                    continue
                try:
                    d = desc_mol(str(s))
                    X_list.append(np.concatenate([act_desc, d, prot_desc]))
                    valid.append(idx)
                    dom.append(in_domain(d))
                except Exception:
                    pass
                if idx % 200 == 0:
                    progress(int(30 * idx / n))
            if not X_list:
                raise RuntimeError("No valid molecules found in the file.")
            probas = predict_chunked(model, np.vstack(X_list),
                                     lambda p: progress(30 + int(0.7 * p)))
            return valid, probas, dom

        self.run_in_background(task, self.on_batch_done)

    def on_batch_done(self, result):
        valid_indices, probas, dom = result
        Z, threshold = self._ctx["Z"], self._ctx["threshold"]
        prediction_col = ["INVALID"] * len(self.df)
        probability_col = [None] * len(self.df)
        domain_col = [None] * len(self.df)
        for idx, p, ok in zip(valid_indices, probas, dom):
            probability_col[idx] = p
            prediction_col[idx] = "ACTIVE" if p >= threshold else "INACTIVE"
            domain_col[idx] = "Yes" if ok else "No"
        self.df["Probability"] = probability_col
        self.df["Distance_to_threshold"] = [
            p - threshold if p is not None else None for p in probability_col]
        self.df["Rescaled_Probability"] = [
            rescale_probability(p, threshold) if p is not None else None
            for p in probability_col]
        self.df["Prediction"] = prediction_col
        self.df["In_domain"] = domain_col
        name = os.path.splitext(os.path.basename(self.file_path))[0]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(
            results_dir(), f"{name}_{Z}_{timestamp}.xlsx")
        self.df.to_excel(output_path, index=False)
        self.set_busy(False)

        n_out = sum(1 for ok in dom if not ok)
        msg = ("Predictions completed successfully.\n\n"
               f"Results saved to:\n{output_path}")
        if n_out:
            msg += (f"\n\n{n_out} molecule(s) are outside the applicability domain "
                    "(In_domain = No). Interpret their predictions with caution.")
            QMessageBox.warning(self, "Prediction completed", msg)
        else:
            QMessageBox.information(self, "Prediction completed", msg)

app = QApplication(sys.argv)
# main program
window = PredictorApp()
window.show()
if pyi_splash:
    pyi_splash.close()
sys.exit(app.exec())