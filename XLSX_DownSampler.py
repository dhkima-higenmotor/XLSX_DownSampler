import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

def read_excel_clean(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    df = df.replace(r"^\s*$", np.nan, regex=True).dropna(how="all")
    return df

def downsample_by_blocks(df: pd.DataFrame, target_rows: int, method: str) -> pd.DataFrame:
    if target_rows <= 0: raise ValueError("줄일 행의 수는 1 이상이어야 합니다.")
    n = len(df)
    if n == 0 or target_rows >= n: return df.copy()
    k = n // target_rows
    if k < 1: k = 1
    use_n = target_rows * k
    work = df.iloc[:use_n].copy().reset_index(drop=True)
    grp = np.repeat(np.arange(target_rows), k)
    work["__grp__"] = grp
    agg_map = {}
    for col in work.columns:
        if col == "__grp__": continue
        if pd.api.types.is_numeric_dtype(work[col]):
            agg_map[col] = (
                "max" if method == "최대값"
                else "mean" if method == "평균값"
                else "min" if method == "최소값"
                else "first"
            )
        else:
            agg_map[col] = "first"
    reduced = work.groupby("__grp__", sort=True, as_index=False).agg(agg_map)
    return reduced.drop(columns=["__grp__"], errors="ignore")

def save_reduced_excel(original_path: str, reduced_df: pd.DataFrame, target_rows: int) -> str:
    base, _ = os.path.splitext(original_path)
    out_path = f"{base}_{target_rows}.xlsx"
    reduced_df.to_excel(out_path, index=False)
    return out_path

def plot_overlap_and_save_svg(original_df, reduced_df, svg_path, x_col, y_cols, fig_size):
    if not y_cols:
        raise ValueError("Y축으로 사용할 컬럼을 하나 이상 선택하세요.")
    for c in y_cols:
        if c not in original_df.columns:
            raise ValueError(f"Y축 컬럼 '{c}' 이(가) 존재하지 않습니다.")
    y_num = [c for c in y_cols if pd.api.types.is_numeric_dtype(original_df[c])]
    if not y_num:
        raise ValueError("선택된 Y 컬럼에 숫자형 데이터가 없습니다.")
    use_x = None
    if x_col and x_col in original_df.columns:
        use_x = x_col
    for c in y_num:
        if c not in reduced_df.columns:
            raise ValueError(f"축약 데이터에 Y축 컬럼 '{c}' 이(가) 없습니다.")
    if use_x and use_x not in reduced_df.columns:
        raise ValueError(f"축약 데이터에 X축 컬럼 '{use_x}' 이(가) 없습니다.")
    fig, ax = plt.subplots(figsize=fig_size)
    if use_x:
        original_df.plot(x=use_x, y=y_num, ax=ax, alpha=0.4, linewidth=1.0, title="Original vs Reduced")
        reduced_df.plot(x=use_x, y=y_num, ax=ax, linewidth=2.0)
        ax.set_xlabel(use_x)
    else:
        original_df[y_num].reset_index(drop=True).plot(ax=ax, alpha=0.4, linewidth=1.0, title="Original vs Reduced")
        reduced_df[y_num].reset_index(drop=True).plot(ax=ax, linewidth=2.0)
        ax.set_xlabel("Index")
    ax.set_ylabel("Value")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(svg_path, format="svg")
    return fig

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("XLSX 다운샘플러")
        self.geometry("1200x800")
        self.minsize(1000, 700) # 최소 크기 지정

        self.file_path = tk.StringVar()
        self.target_rows = tk.StringVar(value="100")
        self.method = tk.StringVar(value="평균값")
        self.x_column = tk.StringVar(value="")
        # ----- Top Controls -----
        top_frame = ttk.Frame(self)
        top_frame.grid(row=0, column=0, columnspan=4, sticky="ew", padx=10, pady=8)
        top_frame.grid_columnconfigure((1,2,3,4), weight=1)
        ttk.Label(top_frame, text="파일:").grid(row=0, column=0, padx=3, pady=3)
        ttk.Entry(top_frame, textvariable=self.file_path, width=40).grid(row=0, column=1, padx=3, pady=3, sticky="ew")
        ttk.Button(top_frame, text="열기", command=self.select_file, width=8).grid(row=0, column=2, padx=3, pady=3)
        ttk.Label(top_frame, text="최종 행 수:").grid(row=0, column=3, padx=(10,2), pady=3)
        ttk.Entry(top_frame, textvariable=self.target_rows, width=7).grid(row=0, column=4, padx=3, pady=3)
        ttk.Label(top_frame, text="방법:").grid(row=0, column=5, padx=(10,2), pady=3)
        ttk.Combobox(top_frame, textvariable=self.method,
            values=["최대값","평균값","최소값","첫번째값"], width=8, state="readonly"
        ).grid(row=0, column=6, padx=3, pady=3)
        ttk.Label(top_frame, text="X축:").grid(row=0, column=7, padx=(12,2), pady=3)
        self.x_combo = ttk.Combobox(top_frame, textvariable=self.x_column, values=[], width=20, state="readonly")
        self.x_combo.grid(row=0, column=8, padx=3, pady=3)
        ttk.Button(top_frame, text="실행", command=self.run, width=10).grid(row=0, column=9, padx=(16,2), pady=3)
        ttk.Button(top_frame, text="EXIT", command=self.force_exit, width=10).grid(row=0, column=10, padx=(30,2), pady=3)

        # ----- Main Area Layout -----
        main_frame = ttk.Frame(self)
        main_frame.grid(row=1, column=0, columnspan=11, sticky="nsew")
        main_frame.grid_rowconfigure(0, weight=1)
        main_frame.grid_columnconfigure(1, weight=1)
        main_frame.grid_columnconfigure(2, weight=4)

        yframe = ttk.LabelFrame(main_frame, text="Y축 컬럼 선택(다중)")
        yframe.grid(row=0, column=0, sticky="nsw", padx=8, pady=5)
        self.y_listbox = tk.Listbox(yframe, selectmode=tk.MULTIPLE, width=28, height=30, exportselection=False)
        self.y_listbox.pack(side=tk.LEFT, fill=tk.Y, padx=(6,0), pady=8, expand=True)
        yscroll = ttk.Scrollbar(yframe, orient="vertical", command=self.y_listbox.yview)
        yscroll.pack(side=tk.LEFT, fill=tk.Y, pady=8)
        self.y_listbox.config(yscrollcommand=yscroll.set)

        plot_frame = ttk.Frame(main_frame)
        plot_frame.grid(row=0, column=1, sticky="nsew", padx=8, pady=8)
        plot_frame.grid_rowconfigure(0, weight=1)
        plot_frame.grid_columnconfigure(0, weight=1)
        # 캔버스: fill, expand, grid로 자동 확장
        self.fig = plt.Figure(figsize=(10,8), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        # resize 이벤트 바인딩
        plot_frame.bind("<Configure>", self.on_plot_frame_resize)

        self.status = tk.StringVar(value="파일을 선택하세요.")
        ttk.Label(self, textvariable=self.status).grid(row=2, column=0, columnspan=11, sticky="ew", padx=10, pady=10)

        self.df_original = None
        self.df_reduced = None
        self.protocol("WM_DELETE_WINDOW", self.force_exit)

        for i in range(11): self.grid_columnconfigure(i, weight=1)
        self.grid_rowconfigure(1, weight=1)

    def force_exit(self):
        try: self.destroy()
        finally:
            import sys
            sys.exit(0)

    def select_file(self):
        path = filedialog.askopenfilename(
            title="XLSX 파일 선택",
            filetypes=[("Excel files", "*.xlsx;*.xlsm;*.xlsb;*.xls")]
        )
        if not path: return
        self.file_path.set(path)
        try:
            df = read_excel_clean(path)
            if df.empty:
                messagebox.showwarning("경고", "유효한 데이터가 없습니다. 파일을 확인하세요.")
                return
            self.df_original = df
            cols = list(df.columns)
            self.x_combo["values"] = ["(인덱스 사용)"] + cols
            self.x_combo.set("(인덱스 사용)")
            self.y_listbox.delete(0, tk.END)
            for c in cols: self.y_listbox.insert(tk.END, c)
            self.status.set(f"로드 완료: {os.path.basename(path)} | 컬럼 {len(cols)}개")
            self.ax.clear()
            self.ax.set_title("미리보기: 실행을 눌러 처리")
            self.canvas.draw()
        except Exception as e:
            messagebox.showerror("오류", f"파일 로드 실패: {e}")

    def get_selected_y_columns(self) -> list[str]:
        return [self.y_listbox.get(i) for i in self.y_listbox.curselection()]

    def run(self):
        try:
            path = self.file_path.get().strip()
            if not path:
                messagebox.showwarning("경고", "먼저 XLSX 파일을 선택하세요.")
                return
            df = self.df_original if self.df_original is not None else read_excel_clean(path)
            if df is None or df.empty:
                messagebox.showwarning("경고", "유효한 데이터가 없습니다. 파일을 확인하세요.")
                return
            try:
                target = int(self.target_rows.get())
            except Exception:
                messagebox.showerror("오류", "최종 행 수는 정수여야 합니다.")
                return
            method = self.method.get()
            reduced = downsample_by_blocks(df, target, method)
            out_xlsx = save_reduced_excel(path, reduced, len(reduced))
            base, _ = os.path.splitext(path)
            out_svg = f"{base}.svg"
            chosen_x = self.x_column.get().strip()
            x_col = None if chosen_x in ("", "(인덱스 사용)") else chosen_x
            if x_col and x_col not in df.columns:
                messagebox.showerror("오류", f"선택한 X축 컬럼 '{x_col}'이 존재하지 않습니다.")
                return
            y_cols = self.get_selected_y_columns()
            if not y_cols:
                messagebox.showwarning("경고", "Y축으로 사용할 컬럼을 하나 이상 선택하세요.")
                return
            # 현재 plot_frame 크기 사용
            w = self.canvas.get_tk_widget().winfo_width() or 800
            h = self.canvas.get_tk_widget().winfo_height() or 600
            fig_size = (w/100, h/100)
            self.ax.clear()
            fig = plot_overlap_and_save_svg(df, reduced, out_svg, x_col=x_col, y_cols=y_cols, fig_size=fig_size)
            self.ax = fig.axes[0]
            self.canvas.figure = fig
            self.canvas.draw()
            self.df_reduced = reduced
            self.status.set(f"완료: {os.path.basename(out_xlsx)}, {os.path.basename(out_svg)} 저장")
            messagebox.showinfo("완료", f"축약 데이터 저장: {os.path.basename(out_xlsx)}\n플롯 저장: {os.path.basename(out_svg)}")
        except Exception as e:
            messagebox.showerror("오류", str(e))

    def on_plot_frame_resize(self, event):
        # 이 함수로 플롯 영역 크기가 바뀔 때마다 plot을 redraw
        w = self.canvas.get_tk_widget().winfo_width() or 800
        h = self.canvas.get_tk_widget().winfo_height() or 600
        fig_size = (w/100, h/100)
        # 데이터가 있으면 리플롯
        if self.df_original is not None and self.df_reduced is not None:
            x_col = None if self.x_column.get().strip() in ("", "(인덱스 사용)") else self.x_column.get().strip()
            y_cols = self.get_selected_y_columns()
            try:
                self.ax.clear()
                fig = plot_overlap_and_save_svg(
                    self.df_original,
                    self.df_reduced,
                    "refresh.svg",  # 리프레쉬시 별도 저장파일명
                    x_col=x_col,
                    y_cols=y_cols,
                    fig_size=fig_size
                )
                self.ax = fig.axes[0]
                self.canvas.figure = fig
                self.canvas.draw()
            except Exception:
                pass

if __name__ == "__main__":
    app = App()
    app.mainloop()
