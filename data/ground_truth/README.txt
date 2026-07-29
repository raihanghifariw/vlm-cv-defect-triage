data/ground_truth/ — Label & Metadata
======================================
File-file JSON yang berisi label dan metadata dataset.

raw_metadata.json
  Label dan metadata gambar sumber (dari dataset_downloader.py).
  186 records dari 3 sumber (DeepPCB, NVIDIA, Soldering).

augmented_labels.json
  Label untuk semua gambar augmentasi (~2800 records).
  Telah diperbaiki: brightness/gaussian_noise dilabeli PASS (bukan DEFECT).
  Format per record:
    filename       : nama file di data/augmented/
    source         : path gambar sumber yang diaugmentasi
    technique      : teknik augmentasi yang digunakan
    defect_type    : jenis cacat yang disimulasikan
    severity       : CRITICAL / MAJOR / MINOR / NONE
    status_cacat   : DEFECT / PASS

eval_labels.json
  20% subset stratified dari augmented_labels.json.
  Digunakan sebagai input untuk evaluate.py.
