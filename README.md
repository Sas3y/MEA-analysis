# MEA-analysis

Study of the influence of neuronal sialylation on network activity using human brain tissue and a multielectrode array.

---

### **Workflow**

1.  **Data Conversion:**
    `.mcd` files (from MCS) are converted to `(ASCII) .txt` using `MC_DataTool`.
    
2.  **Preprocessing:**
    `file_converter.py` processes the large text files into optimized, compressed **Parquet** files (`.parquet`). This significantly reduces file size and loading times by using integer-based indexing and voltage scaling.

3.  **Analysis:**
    `MEA_Analysis.ipynb` is the main analysis notebook. It loads the Parquet files to perform:
    *   Spike Detection (CWT & MAD)
    *   Burst Analysis (Micro & Macro)
    *   Functional Connectivity (STTC & Probabilistic Thresholding)
    *   Network Topology Metrics (Small-Worldness, Modularity, Hub Classification)

    *Note: Configuration variables are now embedded directly in the notebook.*

---

### **Environment**

This project requires **Python 3.13.7**.
Install the necessary scientific dependencies using:

```bash
pip install -r requirements.txt
```

---

**Note:** Supplied sample data is truncated because the raw recordings are extremely dense (20kHz sampling rate).
