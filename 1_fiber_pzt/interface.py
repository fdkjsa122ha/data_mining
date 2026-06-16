import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
from matplotlib.animation import FuncAnimation
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import joblib
from collections import deque, Counter
import tkinter as tk
from tkinter import filedialog, ttk, messagebox

# --- 全局配置 ---
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

FS = 2000
SAMPLE_SIZE = 2000
VOTE_WINDOW = 10
THRESHOLD = 0.7


class FiberMonitor:
    def __init__(self, data_stream, model=None, scaler=None):
        self.data_stream = data_stream
        self.model = model
        self.scaler = scaler
        self.cursor = 0
        self.raw_buffer = []

        self.history = deque(maxlen=VOTE_WINDOW)
        self.stable_res = "初始化..."
        self.labels = {0: "正常情况", 1: "液体泄漏", 2: "机械挖掘", 3: "机械挖掘", 4: "机械挖掘", 5: "人为干扰"}

        self.fig, (self.ax_t, self.ax_f) = plt.subplots(1, 2, figsize=(15, 6))
        self.fig.subplots_adjust(bottom=0.25, wspace=0.25, top=0.9)

        self.line_t, = self.ax_t.plot([], [], lw=0.8, color='#1f77b4')
        self.line_f, = self.ax_f.plot([], [], lw=1, color='#d62728')

        self.ax_t.set_title("实时时域波形 (最近8000点)", fontsize=10, pad=15)
        self.ax_t.set_xlim(0, 8000)

        self.ax_f.set_title("FFT 频谱分析 (2000点快照)", fontsize=10, pad=15)
        self.ax_f.set_xlim(0, FS // 2)

        self.info_text = self.fig.text(0.5, 0.06, "", ha="center", fontsize=13, fontweight='bold')
        self.running = True

    def set_fixed_scale(self):
        if self.data_stream is not None and len(self.data_stream) > 0:
            sample = self.data_stream[:min(15000, len(self.data_stream))]
            peak = np.max(np.abs(sample))
            limit = peak * 1.5 if peak > 0.05 else 1.0
            self.ax_t.set_ylim(-limit, limit)
            self.ax_t.set_ylabel(f"振动幅度 (量程: ±{limit:.2f})")

    def update(self, frame):
        if not self.running:
            return self.line_t, self.line_f, self.info_text

        chunk_len = 500
        new_data = self.data_stream[self.cursor: self.cursor + chunk_len]
        self.raw_buffer.extend(new_data)
        self.cursor += chunk_len

        if self.cursor + chunk_len >= len(self.data_stream):
            self.cursor = 0

        display_data = self.raw_buffer[-8000:]
        self.line_t.set_data(np.arange(len(display_data)), display_data)

        if len(self.raw_buffer) >= SAMPLE_SIZE:
            segment = np.array(self.raw_buffer[-SAMPLE_SIZE:])
            try:
                from preprocess import preprocess_signal, signal_fft
                t_vec = np.arange(0, SAMPLE_SIZE) * (1 / FS)
                processed = preprocess_signal(segment, SAMPLE_SIZE, t_vec, fs=FS)
                f, v = signal_fft(processed, SAMPLE_SIZE, 1 / FS)

                self.line_f.set_data(f, v)
                self.ax_f.set_ylim(0, np.max(v) * 1.2 + 0.01)

                if self.model and self.scaler:
                    from feature_extractor import feature_finding
                    feats = feature_finding(segment, fs=FS, T=1 / FS)
                    feats_sc = self.scaler.transform([feats])
                    raw_idx = self.model.predict(feats_sc)[0]

                    self.history.append(raw_idx)
                    counts = Counter(self.history)
                    top_idx, freq = counts.most_common(1)[0]
                    conf = freq / len(self.history)

                    if conf >= THRESHOLD:
                        self.stable_res = self.labels.get(top_idx, "未知")

                    color = '#2ca02c' if "正常" in self.stable_res else '#d62728'
                    self.info_text.set_text(
                        f"状态: {self.labels.get(raw_idx)} | 综合预测: {self.stable_res} (置信度: {conf * 100:.0f}%)")
                    self.info_text.set_color(color)
            except:
                pass

            self.raw_buffer = self.raw_buffer[-10000:]
        return self.line_t, self.line_f, self.info_text


class SignalMonitorGUI(tk.Frame):
    def __init__(self, master=None):
        super().__init__(master)
        self.master = master
        self.master.title("油气管道安全系统")
        self.master.geometry("1300x800")
        self.configure(bg="#f0f2f5")
        self.pack(fill=tk.BOTH, expand=True)

        self.file_path = tk.StringVar(value="等待导入...")
        self.model_path = tk.StringVar(value="未加载模型")
        self.dummy_freq = tk.StringVar(value="500")

        self.full_signal = None
        self.monitor = None
        self.ani = None
        self.model = None
        self.scaler = None
        self.canvas = None

        self.style = ttk.Style()
        self.style.configure("TButton", font=("微软雅黑", 9))
        self.style.configure("Header.TLabel", font=("微软雅黑", 14, "bold"), foreground="#1a73e8")

        self.create_widgets()

    def create_widgets(self):
        # --- 顶部标题栏 ---
        header = tk.Frame(self, bg="#ffffff", height=60, relief=tk.RIDGE, bd=1)
        header.pack(fill=tk.X, side=tk.TOP)
        tk.Label(header, text="📡 油气管道安全系统", font=("微软雅黑", 18, "bold"),
                 bg="#ffffff", fg="#1a73e8", pady=10).pack()

        main_ctrl = tk.Frame(self, bg="#f0f2f5", pady=10)
        main_ctrl.pack(fill=tk.X, padx=20)

        group_data = ttk.LabelFrame(main_ctrl, text="数据管理")
        group_data.pack(side=tk.LEFT, padx=10, fill=tk.Y)

        tk.Button(group_data, text="📂 导入信号 (.npy)", command=self.load_npy, bg="#e8f0fe", relief=tk.FLAT).grid(row=0,
                                                                                                                  column=0,
                                                                                                                  padx=5,
                                                                                                                  pady=5)
        tk.Label(group_data, textvariable=self.file_path, width=20, anchor="w", fg="#5f6368").grid(row=0, column=1)

        tk.Label(group_data, text="模拟频率:").grid(row=1, column=0)
        self.f_box = ttk.Combobox(group_data, textvariable=self.dummy_freq, values=["50", "100", "200", "500"], width=5)
        self.f_box.grid(row=1, column=1, sticky="w")
        tk.Button(group_data, text="🎲 生成模拟数据", command=self.use_dummy_data, bg="#e1f5fe", relief=tk.FLAT).grid(
            row=2, column=0, columnspan=2, sticky="ew", pady=2)

        group_model = ttk.LabelFrame(main_ctrl, text="AI 模型")
        group_model.pack(side=tk.LEFT, padx=10, fill=tk.Y)
        tk.Button(group_model, text="🧠 加载算法模型", command=self.load_model, bg="#e6fffa", relief=tk.FLAT).pack(
            pady=5, padx=10)
        tk.Label(group_model, textvariable=self.model_path, fg="#38a169").pack()

        group_analysis = ttk.LabelFrame(main_ctrl, text="深度分析")
        group_analysis.pack(side=tk.LEFT, padx=10, fill=tk.Y)
        tk.Button(group_analysis, text="📈 显示完整波形", command=lambda: self.show_popup("raw"), bg="#fffaf0").pack(
            fill=tk.X, pady=2)
        tk.Button(group_analysis, text="✨ 显示去噪波形", command=lambda: self.show_popup("denoised"),
                  bg="#f0fff4").pack(fill=tk.X, pady=2)

        group_run = ttk.LabelFrame(main_ctrl, text="运行控制")
        group_run.pack(side=tk.RIGHT, padx=10, fill=tk.Y)
        tk.Button(group_run, text="▶ 开始监测", command=self.start_plot, bg="#4285f4", fg="white", font=("bold"),
                  width=12).grid(row=0, column=0, padx=5, pady=5)
        tk.Button(group_run, text="⏸ 暂停", command=self.pause_plot, bg="#fbbc05", width=12).grid(row=0, column=1,
                                                                                                  padx=5, pady=5)
        tk.Button(group_run, text="⏹ 重置/停止", command=self.reset_system, bg="#ea4335", fg="white", width=26).grid(
            row=1, column=0, columnspan=2, padx=5)

        # --- 图形展示区 ---
        self.plot_frame = tk.Frame(self, bg="white", relief=tk.SUNKEN, bd=1)
        self.plot_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)

        # 状态栏
        self.status = tk.Label(self, text="系统已准备就绪", bd=1, relief=tk.SUNKEN, anchor=tk.W, bg="#e9ecef")
        self.status.pack(side=tk.BOTTOM, fill=tk.X)

    def load_model(self):
        try:
            self.model = joblib.load("rmodel.pkl")
            self.scaler = joblib.load("scaler.pkl")
            self.model_path.set("✅ 算法模型已就绪")
        except:
            messagebox.showwarning("提示", "未找到模型文件 rmodel.pkl")

    def load_npy(self):
        self.reset_system()
        path = filedialog.askopenfilename(filetypes=[("NPY文件", "*.npy")])
        if path:
            self.full_signal = np.load(path)
            self.file_path.set(os.path.basename(path))
            self.status.config(text=f"成功加载文件：{path}")

    def use_dummy_data(self):
        self.reset_system()
        f = int(self.dummy_freq.get())
        t = np.linspace(0, 10, 20000)
        self.full_signal = np.sin(2 * np.pi * f * t) + 0.4 * np.random.randn(20000)
        self.file_path.set(f"模拟数据 ({f}Hz)")

    def show_popup(self, mode):
        if self.full_signal is None:
            messagebox.showwarning("警告", "请先加载信号数据")
            return

        popup = tk.Toplevel(self)
        popup.title("信号深度分析对比" if mode == "denoised" else "原始完整信号浏览")
        popup.geometry("1000x600")

        fig, ax = plt.subplots(figsize=(10, 5))

        if mode == "raw":
            ax.plot(self.full_signal, color='#1f77b4', lw=0.5)
            ax.set_title("原始全时域波形 (NPY数据流)")
        else:
            from preprocess import preprocess_signal
            t_vec = np.arange(0, len(self.full_signal)) * (1 / FS)
            denoised = preprocess_signal(self.full_signal, len(self.full_signal), t_vec, fs=FS)
            ax.plot(self.full_signal, color='gray', alpha=0.3, label="原始信号")
            ax.plot(denoised, color='#d62728', lw=0.7, label="去噪后信号")
            ax.legend()
            ax.set_title("信号去噪前后对比分析")

        canvas = FigureCanvasTkAgg(fig, master=popup)
        toolbar = NavigationToolbar2Tk(canvas, popup)  # 增加工具栏，方便缩放查看
        toolbar.update()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        canvas.draw()

    def start_plot(self):
        if self.full_signal is None:
            messagebox.showwarning("提示", "请先加载数据")
            return

        if self.ani is None:
            self.monitor = FiberMonitor(self.full_signal, self.model, self.scaler)
            self.monitor.set_fixed_scale()
            self.canvas = FigureCanvasTkAgg(self.monitor.fig, master=self.plot_frame)
            self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            self.ani = FuncAnimation(self.monitor.fig, self.monitor.update, interval=50, cache_frame_data=False)

        self.monitor.running = True
        self.ani.event_source.start()
        self.status.config(text="正在实时监测中...")

    def pause_plot(self):
        if self.ani:
            self.ani.event_source.stop()
            if self.monitor: self.monitor.running = False
            self.status.config(text="监测已暂停")

    def reset_system(self):
        if self.ani:
            self.ani.event_source.stop()
            self.ani = None
        if self.monitor:
            plt.close(self.monitor.fig)
            self.monitor = None
        if self.canvas:
            self.canvas.get_tk_widget().destroy()
            self.canvas = None
        self.full_signal = None
        self.file_path.set("等待导入...")
        self.status.config(text="系统已重置")


if __name__ == "__main__":
    root = tk.Tk()
    # 设置全窗口风格
    app = SignalMonitorGUI(root)
    root.mainloop()
