import os
import sys
import tkinter as tk
import zipfile
from datetime import datetime
from tkinter import messagebox, ttk
from xml.etree import ElementTree
from xml.sax.saxutils import escape

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def get_resource_path(filename):
    if getattr(sys, "frozen", False):
        base_path = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    else:
        base_path = os.path.dirname(os.path.abspath(__file__))

    return os.path.join(base_path, filename)


def get_output_path(filename):
    if getattr(sys, "frozen", False):
        base_path = os.path.dirname(sys.executable)
    else:
        base_path = os.path.dirname(os.path.abspath(__file__))

    return os.path.join(base_path, filename)


DATASET_PATH = get_resource_path("dataset_kelulusan_final.csv")
RESULT_PATH = get_output_path("hasil_prediksi.xlsx")
FEATURE_COLUMNS = ["UTS", "UAS", "Tugas", "Kehadiran"]
TARGET_COLUMN = "Kelulusan"
RESULT_COLUMNS = [
    "Tanggal",
    "Nama Siswa",
    "UTS",
    "UAS",
    "Tugas",
    "Kehadiran",
    "Algoritma",
    "Hasil Prediksi",
]

decision_tree_model = None
random_forest_model = None
accuracy_results = {}
evaluation_results = {}
algoritma_terakhir = None
hasil_prediksi_terakhir = None
data_prediksi_terakhir = None

entry_nama = None
entry_uts = None
entry_uas = None
entry_tugas = None
entry_kehadiran = None
label_hasil_nama = None
label_hasil_algoritma = None
label_hasil_status = None
button_dt = None
button_rf = None
button_accuracy = None
button_evaluation = None
button_save = None
status_var = None


def load_dataset():
    dataset = pd.read_csv(DATASET_PATH)
    required_columns = ["Nama Siswa", "UTS", "UAS", "Tugas", "Kehadiran", "Kelulusan"]

    missing_columns = [column for column in required_columns if column not in dataset.columns]
    if missing_columns:
        raise ValueError(
            "Kolom dataset tidak lengkap: " + ", ".join(missing_columns)
        )

    dataset = dataset.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])
    return dataset


def train_models():
    global decision_tree_model, random_forest_model, accuracy_results, evaluation_results

    data = load_dataset()
    X = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN]

    print("Distribusi Dataset:")
    print(data["Kelulusan"].value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print("\nDistribusi Data Training:")
    print(y_train.value_counts())

    print("\nDistribusi Data Testing:")
    print(y_test.value_counts())

    decision_tree_model = DecisionTreeClassifier(random_state=42)
    random_forest_model = RandomForestClassifier(n_estimators=100, random_state=42)

    decision_tree_model.fit(X_train, y_train)
    random_forest_model.fit(X_train, y_train)

    dt_prediction = decision_tree_model.predict(X_test)
    rf_prediction = random_forest_model.predict(X_test)
    labels = sorted(pd.Series(y).unique(), key=str)

    accuracy_results = {
        "Decision Tree": calculate_metrics(y_test, dt_prediction),
        "Random Forest": calculate_metrics(y_test, rf_prediction),
    }

    evaluation_results = {
        "Decision Tree": calculate_evaluation(y_test, dt_prediction, labels),
        "Random Forest": calculate_evaluation(y_test, rf_prediction, labels),
    }


def calculate_metrics(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1 Score": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def calculate_evaluation(y_true, y_pred, labels):
    metrics = calculate_metrics(y_true, y_pred)
    display_labels = [format_status(label) for label in labels]
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    matrix_table = pd.DataFrame(
        matrix,
        index=[f"Aktual {label}" for label in display_labels],
        columns=[f"Prediksi {label}" for label in display_labels],
    )
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=display_labels,
        zero_division=0,
    )

    return {
        "metrics": metrics,
        "confusion_matrix": matrix_table,
        "classification_report": report,
    }


def validate_input():
    nama = entry_nama.get().strip()
    uts = entry_uts.get().strip()
    uas = entry_uas.get().strip()
    tugas = entry_tugas.get().strip()
    kehadiran = entry_kehadiran.get().strip()

    if not all([nama, uts, uas, tugas, kehadiran]):
        messagebox.showwarning("Validasi Input", "Semua field wajib diisi.")
        return None

    try:
        uts_value = float(uts)
        uas_value = float(uas)
        tugas_value = float(tugas)
        kehadiran_value = float(kehadiran)
    except ValueError:
        messagebox.showwarning("Validasi Input", "Nilai harus berupa angka.")
        return None

    if kehadiran_value < 0 or kehadiran_value > 100:
        messagebox.showwarning("Validasi Input", "Kehadiran harus antara 0-100.")
        return None

    input_data = pd.DataFrame(
        [[uts_value, uas_value, tugas_value, kehadiran_value]],
        columns=FEATURE_COLUMNS,
    )

    return nama, input_data


def format_status(status):
    status_text = str(status).strip()
    status_lower = status_text.lower()

    if status_lower in ["1", "true", "lulus", "yes", "ya"]:
        return "Lulus"

    if status_lower in ["0", "false", "tidak lulus", "tidak", "no"]:
        return "Tidak Lulus"

    return status_text


def show_prediction(nama, algoritma, status):
    global algoritma_terakhir, hasil_prediksi_terakhir, data_prediksi_terakhir

    hasil_prediksi = format_status(status)
    algoritma_terakhir = algoritma
    hasil_prediksi_terakhir = hasil_prediksi
    data_prediksi_terakhir = {
        "Nama Siswa": nama,
        "UTS": float(entry_uts.get().strip()),
        "UAS": float(entry_uas.get().strip()),
        "Tugas": float(entry_tugas.get().strip()),
        "Kehadiran": float(entry_kehadiran.get().strip()),
    }

    label_hasil_nama.config(text=nama)
    label_hasil_algoritma.config(text=algoritma)
    label_hasil_status.config(text=hasil_prediksi)
    status_var.set(f"Prediksi berhasil menggunakan {algoritma}.")


def predict_dt():
    validated_input = validate_input()
    if validated_input is None:
        return

    nama, input_data = validated_input
    prediction = decision_tree_model.predict(input_data)[0]
    show_prediction(nama, "Decision Tree", prediction)


def predict_rf():
    validated_input = validate_input()
    if validated_input is None:
        return

    nama, input_data = validated_input
    prediction = random_forest_model.predict(input_data)[0]
    show_prediction(nama, "Random Forest", prediction)


def show_accuracy():
    if not accuracy_results:
        messagebox.showinfo("Akurasi Model", "Akurasi model belum tersedia.")
        return

    message = ""
    for algorithm, metrics in accuracy_results.items():
        message += f"{algorithm}\n"
        message += f"Accuracy  : {metrics['Accuracy']:.2%}\n"
        message += f"Precision : {metrics['Precision']:.2%}\n"
        message += f"Recall    : {metrics['Recall']:.2%}\n"
        message += f"F1 Score  : {metrics['F1 Score']:.2%}\n\n"

    messagebox.showinfo("Akurasi Model", message.strip())


def show_evaluation():
    if not evaluation_results:
        messagebox.showinfo("Evaluasi Model", "Evaluasi model belum tersedia.")
        return

    evaluation_window = tk.Toplevel()
    evaluation_window.title("Evaluasi Model")
    evaluation_window.geometry("720x560")
    evaluation_window.configure(bg="#eef4fb")

    ttk.Label(
        evaluation_window,
        text="Evaluasi Model Decision Tree dan Random Forest",
        font=("Arial", 14, "bold"),
    ).pack(pady=(12, 8))

    text_frame = ttk.Frame(evaluation_window, padding=(12, 0, 12, 12))
    text_frame.pack(fill="both", expand=True)

    scrollbar = ttk.Scrollbar(text_frame)
    scrollbar.pack(side="right", fill="y")

    text_area = tk.Text(
        text_frame,
        wrap="none",
        font=("Courier New", 10),
        yscrollcommand=scrollbar.set,
        padx=10,
        pady=10,
    )
    text_area.pack(side="left", fill="both", expand=True)
    scrollbar.config(command=text_area.yview)

    evaluation_text = ""
    for algorithm, evaluation in evaluation_results.items():
        metrics = evaluation["metrics"]
        evaluation_text += f"{algorithm}\n"
        evaluation_text += "=" * len(algorithm) + "\n"
        evaluation_text += f"Accuracy  : {metrics['Accuracy']:.2%}\n"
        evaluation_text += f"Precision : {metrics['Precision']:.2%}\n"
        evaluation_text += f"Recall    : {metrics['Recall']:.2%}\n"
        evaluation_text += f"F1-Score  : {metrics['F1 Score']:.2%}\n\n"
        evaluation_text += "Confusion Matrix:\n"
        evaluation_text += evaluation["confusion_matrix"].to_string()
        evaluation_text += "\n\nClassification Report:\n"
        evaluation_text += evaluation["classification_report"]
        evaluation_text += "\n" + "-" * 70 + "\n\n"

    text_area.insert(tk.END, evaluation_text.strip())
    text_area.config(state=tk.DISABLED)
    status_var.set("Evaluasi model ditampilkan.")


def get_excel_column_name(column_number):
    column_name = ""
    while column_number:
        column_number, remainder = divmod(column_number - 1, 26)
        column_name = chr(65 + remainder) + column_name

    return column_name


def get_excel_column_number(cell_reference):
    column_letters = "".join(character for character in cell_reference if character.isalpha())
    column_number = 0
    for character in column_letters:
        column_number = column_number * 26 + ord(character.upper()) - 64

    return column_number


def format_excel_cell_value(value):
    if pd.isna(value):
        return ""

    if isinstance(value, float) and value.is_integer():
        return str(int(value))

    return str(value)


def read_inline_text(cell, namespace):
    text_values = []
    inline_string = cell.find(f"{{{namespace}}}is")
    if inline_string is not None:
        for text_node in inline_string.iter(f"{{{namespace}}}t"):
            text_values.append(text_node.text or "")

    return "".join(text_values)


def read_shared_strings(xlsx_file, namespace):
    if "xl/sharedStrings.xml" not in xlsx_file.namelist():
        return []

    shared_strings_root = ElementTree.fromstring(xlsx_file.read("xl/sharedStrings.xml"))
    shared_strings = []
    for string_item in shared_strings_root.findall(f"{{{namespace}}}si"):
        text_values = [
            text_node.text or ""
            for text_node in string_item.iter(f"{{{namespace}}}t")
        ]
        shared_strings.append("".join(text_values))

    return shared_strings


def read_existing_excel():
    if not os.path.exists(RESULT_PATH):
        return pd.DataFrame(columns=RESULT_COLUMNS)

    namespace = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"

    try:
        with zipfile.ZipFile(RESULT_PATH, "r") as xlsx_file:
            shared_strings = read_shared_strings(xlsx_file, namespace)
            worksheet_root = ElementTree.fromstring(xlsx_file.read("xl/worksheets/sheet1.xml"))
            rows = []

            for row in worksheet_root.findall(f".//{{{namespace}}}row"):
                row_values = {}
                for cell in row.findall(f"{{{namespace}}}c"):
                    cell_reference = cell.attrib.get("r", "")
                    column_index = get_excel_column_number(cell_reference)
                    cell_type = cell.attrib.get("t")
                    value_node = cell.find(f"{{{namespace}}}v")
                    value = ""

                    if cell_type == "inlineStr":
                        value = read_inline_text(cell, namespace)
                    elif cell_type == "s" and value_node is not None:
                        shared_index = int(value_node.text)
                        value = shared_strings[shared_index]
                    elif value_node is not None:
                        value = value_node.text or ""

                    row_values[column_index] = value

                if row_values:
                    maximum_column = max(row_values)
                    rows.append([
                        row_values.get(column_index, "")
                        for column_index in range(1, maximum_column + 1)
                    ])

            if not rows:
                return pd.DataFrame(columns=RESULT_COLUMNS)

            headers = rows[0]
            data_rows = rows[1:]
            existing_data = pd.DataFrame(data_rows, columns=headers)
            return existing_data.reindex(columns=RESULT_COLUMNS)
    except Exception:
        return pd.read_excel(RESULT_PATH).reindex(columns=RESULT_COLUMNS)


def build_worksheet_xml(result_data):
    rows = [RESULT_COLUMNS] + result_data[RESULT_COLUMNS].fillna("").values.tolist()
    maximum_row = len(rows)
    maximum_column = len(RESULT_COLUMNS)
    dimension = f"A1:{get_excel_column_name(maximum_column)}{maximum_row}"
    sheet_xml = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">',
        f'<dimension ref="{dimension}"/>',
        "<sheetViews><sheetView workbookViewId=\"0\"/></sheetViews>",
        "<sheetFormatPr defaultRowHeight=\"15\"/>",
        "<sheetData>",
    ]

    for row_index, row_values in enumerate(rows, start=1):
        sheet_xml.append(f'<row r="{row_index}">')
        for column_index, value in enumerate(row_values, start=1):
            cell_reference = f"{get_excel_column_name(column_index)}{row_index}"
            value_text = format_excel_cell_value(value)
            if column_index in [3, 4, 5, 6] and row_index > 1 and value_text != "":
                sheet_xml.append(f'<c r="{cell_reference}"><v>{escape(value_text)}</v></c>')
            else:
                sheet_xml.append(
                    f'<c r="{cell_reference}" t="inlineStr"><is><t>'
                    f'{escape(value_text)}</t></is></c>'
                )
        sheet_xml.append("</row>")

    sheet_xml.extend([
        "</sheetData>",
        "</worksheet>",
    ])

    return "".join(sheet_xml)


def write_excel_file(result_data):
    result_data = result_data.reindex(columns=RESULT_COLUMNS)
    content_types_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>"""
    root_rels_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>"""
    workbook_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets><sheet name="Hasil Prediksi" sheetId="1" r:id="rId1"/></sheets>
</workbook>"""
    workbook_rels_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
</Relationships>"""
    app_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">
<Application>Python Tkinter</Application>
</Properties>"""
    created_at = datetime.now().strftime("%Y-%m-%dT%H:%M:%SZ")
    core_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
<dc:creator>Aplikasi Prediksi Kelulusan Siswa SD</dc:creator>
<cp:lastModifiedBy>Aplikasi Prediksi Kelulusan Siswa SD</cp:lastModifiedBy>
<dcterms:created xsi:type="dcterms:W3CDTF">{created_at}</dcterms:created>
<dcterms:modified xsi:type="dcterms:W3CDTF">{created_at}</dcterms:modified>
</cp:coreProperties>"""

    with zipfile.ZipFile(RESULT_PATH, "w", zipfile.ZIP_DEFLATED) as xlsx_file:
        xlsx_file.writestr("[Content_Types].xml", content_types_xml)
        xlsx_file.writestr("_rels/.rels", root_rels_xml)
        xlsx_file.writestr("xl/workbook.xml", workbook_xml)
        xlsx_file.writestr("xl/_rels/workbook.xml.rels", workbook_rels_xml)
        xlsx_file.writestr("xl/worksheets/sheet1.xml", build_worksheet_xml(result_data))
        xlsx_file.writestr("docProps/app.xml", app_xml)
        xlsx_file.writestr("docProps/core.xml", core_xml)


def simpan_hasil():
    if not algoritma_terakhir or not hasil_prediksi_terakhir or not data_prediksi_terakhir:
        messagebox.showwarning(
            "Simpan Hasil",
            "Silakan lakukan prediksi terlebih dahulu.",
        )
        return

    new_data = pd.DataFrame(
        [
            {
                "Tanggal": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "Nama Siswa": data_prediksi_terakhir["Nama Siswa"],
                "UTS": data_prediksi_terakhir["UTS"],
                "UAS": data_prediksi_terakhir["UAS"],
                "Tugas": data_prediksi_terakhir["Tugas"],
                "Kehadiran": data_prediksi_terakhir["Kehadiran"],
                "Algoritma": algoritma_terakhir,
                "Hasil Prediksi": hasil_prediksi_terakhir,
            }
        ]
    )

    try:
        existing_data = read_existing_excel()
        result_data = pd.concat([existing_data, new_data], ignore_index=True)
        write_excel_file(result_data)
        messagebox.showinfo("Simpan Hasil", "Hasil prediksi berhasil disimpan.")
        status_var.set(f"Hasil prediksi disimpan ke {RESULT_PATH}.")
    except Exception as error:
        messagebox.showerror(
            "Simpan Hasil",
            f"Gagal menyimpan hasil prediksi.\n\nDetail: {error}",
        )


def reset_form():
    global algoritma_terakhir, hasil_prediksi_terakhir, data_prediksi_terakhir

    entry_nama.delete(0, tk.END)
    entry_uts.delete(0, tk.END)
    entry_uas.delete(0, tk.END)
    entry_tugas.delete(0, tk.END)
    entry_kehadiran.delete(0, tk.END)
    label_hasil_nama.config(text="-")
    label_hasil_algoritma.config(text="-")
    label_hasil_status.config(text="-")
    algoritma_terakhir = None
    hasil_prediksi_terakhir = None
    data_prediksi_terakhir = None
    status_var.set("Form telah direset.")
    entry_nama.focus()


def create_labeled_entry(parent, label_text, row):
    label = ttk.Label(parent, text=label_text)
    label.grid(row=row, column=0, padx=10, pady=8, sticky="w")

    entry = ttk.Entry(parent, width=28, font=("Arial", 10))
    entry.grid(row=row, column=1, padx=10, pady=8, sticky="ew")

    return entry


def create_result_row(parent, label_text, row):
    ttk.Label(parent, text=label_text).grid(row=row, column=0, padx=10, pady=10, sticky="w")
    value_label = ttk.Label(parent, text="-", font=("Arial", 11, "bold"))
    value_label.grid(row=row, column=1, padx=10, pady=10, sticky="w")

    return value_label


def set_buttons_state(state):
    button_dt.config(state=state)
    button_rf.config(state=state)
    button_accuracy.config(state=state)
    button_evaluation.config(state=state)
    button_save.config(state=state)


def build_gui():
    global entry_nama, entry_uts, entry_uas, entry_tugas, entry_kehadiran
    global label_hasil_nama, label_hasil_algoritma, label_hasil_status
    global button_dt, button_rf, button_accuracy, button_evaluation, button_save, status_var

    root = tk.Tk()
    root.title("Aplikasi Prediksi Kelulusan Siswa SD")
    root.geometry("750x620")
    root.resizable(False, False)
    root.configure(bg="#eef4fb")

    style = ttk.Style()
    style.theme_use("clam")
    style.configure("TFrame", background="#eef4fb")
    style.configure("TLabelframe", background="#eef4fb", padding=12)
    style.configure(
        "TLabelframe.Label",
        background="#eef4fb",
        foreground="#0d47a1",
        font=("Arial", 11, "bold"),
    )
    style.configure("TLabel", background="#eef4fb", font=("Arial", 10))
    style.configure("TButton", font=("Arial", 10), padding=7)

    header_frame = tk.Frame(root, bg="#1565c0", height=72)
    header_frame.pack(fill="x")
    header_frame.pack_propagate(False)

    tk.Label(
        header_frame,
        text="Aplikasi Prediksi Kelulusan Siswa SD",
        bg="#1565c0",
        fg="white",
        font=("Arial", 18, "bold"),
    ).pack(expand=True)

    main_frame = ttk.Frame(root, padding=(18, 18, 18, 12))
    main_frame.pack(fill="both", expand=True)
    main_frame.columnconfigure(0, weight=1)
    main_frame.columnconfigure(1, weight=1)
    main_frame.rowconfigure(0, weight=1)

    left_frame = ttk.Frame(main_frame)
    left_frame.grid(row=0, column=0, padx=(0, 9), sticky="nsew")
    left_frame.columnconfigure(0, weight=1)

    right_frame = ttk.Frame(main_frame)
    right_frame.grid(row=0, column=1, padx=(9, 0), sticky="nsew")
    right_frame.columnconfigure(0, weight=1)

    input_frame = ttk.LabelFrame(left_frame, text="Form Input")
    input_frame.grid(row=0, column=0, sticky="ew")
    input_frame.columnconfigure(1, weight=1)

    entry_nama = create_labeled_entry(input_frame, "Nama Siswa", 0)
    entry_uts = create_labeled_entry(input_frame, "Nilai UTS", 1)
    entry_uas = create_labeled_entry(input_frame, "Nilai UAS", 2)
    entry_tugas = create_labeled_entry(input_frame, "Nilai Tugas", 3)
    entry_kehadiran = create_labeled_entry(input_frame, "Kehadiran", 4)

    button_frame = ttk.LabelFrame(left_frame, text="Menu")
    button_frame.grid(row=1, column=0, pady=(14, 0), sticky="ew")

    button_dt = ttk.Button(
        button_frame,
        text="Prediksi Decision Tree",
        command=predict_dt,
    )
    button_dt.grid(row=0, column=0, padx=5, pady=5, sticky="ew")

    button_rf = ttk.Button(
        button_frame,
        text="Prediksi Random Forest",
        command=predict_rf,
    )
    button_rf.grid(row=0, column=1, padx=5, pady=5, sticky="ew")

    button_save = ttk.Button(
        button_frame,
        text="Simpan Hasil",
        command=simpan_hasil,
    )
    button_save.grid(row=1, column=0, columnspan=2, padx=5, pady=5, sticky="ew")

    button_accuracy = ttk.Button(
        button_frame,
        text="Akurasi Model",
        command=show_accuracy,
    )
    button_accuracy.grid(row=2, column=0, padx=5, pady=5, sticky="ew")

    button_evaluation = ttk.Button(
        button_frame,
        text="Tampilkan Evaluasi",
        command=show_evaluation,
    )
    button_evaluation.grid(row=2, column=1, padx=5, pady=5, sticky="ew")

    ttk.Button(
        button_frame,
        text="Reset",
        command=reset_form,
    ).grid(row=3, column=0, padx=5, pady=5, sticky="ew")

    ttk.Button(
        button_frame,
        text="Keluar",
        command=root.destroy,
    ).grid(row=3, column=1, padx=5, pady=5, sticky="ew")

    button_frame.columnconfigure(0, weight=1)
    button_frame.columnconfigure(1, weight=1)

    result_frame = ttk.LabelFrame(right_frame, text="Hasil Prediksi")
    result_frame.grid(row=0, column=0, sticky="nsew")
    result_frame.columnconfigure(1, weight=1)

    label_hasil_nama = create_result_row(result_frame, "Nama Siswa", 0)
    label_hasil_algoritma = create_result_row(result_frame, "Algoritma", 1)
    label_hasil_status = create_result_row(result_frame, "Status Kelulusan", 2)

    info_frame = ttk.LabelFrame(right_frame, text="Informasi Model")
    info_frame.grid(row=1, column=0, pady=(14, 0), sticky="ew")
    ttk.Label(
        info_frame,
        text="Fitur: UTS, UAS, Tugas, Kehadiran\nTarget: Kelulusan\nDataset: dataset_kelulusan_final.csv",
        justify="left",
    ).grid(row=0, column=0, padx=10, pady=10, sticky="w")

    status_var = tk.StringVar(value="Memuat dataset dan melatih model...")
    status_bar = tk.Label(
        root,
        textvariable=status_var,
        bd=1,
        relief=tk.SUNKEN,
        anchor="w",
        bg="#dbeafe",
        fg="#0f172a",
        font=("Arial", 9),
        padx=10,
    )
    status_bar.pack(side="bottom", fill="x")

    try:
        train_models()
        status_var.set("Model siap digunakan.")
    except Exception as error:
        set_buttons_state(tk.DISABLED)
        status_var.set("Gagal memuat dataset atau melatih model.")
        messagebox.showerror(
            "Gagal Memuat Dataset",
            f"Model tidak dapat dilatih.\n\nDetail: {error}",
        )

    entry_nama.focus()
    root.mainloop()


if __name__ == "__main__":
    build_gui()
