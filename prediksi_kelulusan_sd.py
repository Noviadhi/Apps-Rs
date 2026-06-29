import tkinter as tk
from tkinter import messagebox, ttk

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


DATASET_PATH = "dataset_kelulusan_final.csv"
FEATURE_COLUMNS = ["UTS", "UAS", "Tugas", "Kehadiran"]
TARGET_COLUMN = "Kelulusan"

decision_tree_model = None
random_forest_model = None
accuracy_results = {}
evaluation_results = {}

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

    dataset = load_dataset()
    X = dataset[FEATURE_COLUMNS]
    y = dataset[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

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
    label_hasil_nama.config(text=nama)
    label_hasil_algoritma.config(text=algoritma)
    label_hasil_status.config(text=format_status(status))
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


def reset_form():
    entry_nama.delete(0, tk.END)
    entry_uts.delete(0, tk.END)
    entry_uas.delete(0, tk.END)
    entry_tugas.delete(0, tk.END)
    entry_kehadiran.delete(0, tk.END)
    label_hasil_nama.config(text="-")
    label_hasil_algoritma.config(text="-")
    label_hasil_status.config(text="-")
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


def build_gui():
    global entry_nama, entry_uts, entry_uas, entry_tugas, entry_kehadiran
    global label_hasil_nama, label_hasil_algoritma, label_hasil_status
    global button_dt, button_rf, button_accuracy, button_evaluation, status_var

    root = tk.Tk()
    root.title("Aplikasi Prediksi Kelulusan Siswa SD")
    root.geometry("750x580")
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

    button_accuracy = ttk.Button(
        button_frame,
        text="Akurasi Model",
        command=show_accuracy,
    )
    button_accuracy.grid(row=1, column=0, padx=5, pady=5, sticky="ew")

    button_evaluation = ttk.Button(
        button_frame,
        text="Tampilkan Evaluasi",
        command=show_evaluation,
    )
    button_evaluation.grid(row=1, column=1, padx=5, pady=5, sticky="ew")

    ttk.Button(
        button_frame,
        text="Reset",
        command=reset_form,
    ).grid(row=2, column=0, padx=5, pady=5, sticky="ew")

    ttk.Button(
        button_frame,
        text="Keluar",
        command=root.destroy,
    ).grid(row=2, column=1, padx=5, pady=5, sticky="ew")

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
