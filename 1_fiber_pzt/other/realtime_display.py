import tkinter as tk
from tkinter import ttk, filedialog
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy.signal import butter, lfilter
import os
import glob

# ==================== 信号处理函数 ====================
def butter_lowpass(cutoff, fs, order=5):
    """设计低通滤波器"""
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return b, a

def butter_lowpass_filter(data, cutoff, fs, order=5):
    """应用低通滤波器"""
    b, a = butter_lowpass(cutoff, fs, order)
    y = lfilter(b, a, data)
    return y

# ==================== 从文件夹加载信号 ====================
def load_signals_from_folder(folder_path, fs=1000):
    """
    从指定文件夹读取所有 .npy 文件，每个文件应包含一维信号数组
    返回信号列表，以及对应的原始文件名
    """
    npy_files = sorted(glob.glob(os.path.join(folder_path, "*.npy")))
    if not npy_files:
        raise FileNotFoundError(f"文件夹 {folder_path} 中没有找到 .npy 文件")
    
    signals = []
    file_names = []
    for file_path in npy_files:
        signal = np.load(file_path)
        # 如果信号是二维且形状为 (1, N) 或 (N,1)，压平为一维
        if signal.ndim == 2:
            if signal.shape[0] == 1:
                signal = signal.flatten()
            elif signal.shape[1] == 1:
                signal = signal.flatten()
        # 确保是一维数组
        signal = np.asarray(signal).ravel()
        signals.append(signal)
        file_names.append(os.path.basename(file_path))
    return signals, file_names

# ==================== 分类器（基于阈值） ====================
def classify_signal(filtered_signal):
    """
    简单的分类器：根据滤波后信号的均值判断类别
    均值 > 0  -> Class 1
    均值 <= 0 -> Class 0
    """
    mean_val = np.mean(filtered_signal)
    return 1 if mean_val > 0 else 0

# ==================== GUI 应用程序 ====================
class SignalClassifierApp:
    def __init__(self, root, signals, file_names, fs=1000, cutoff=30.0, order=6):
        self.root = root
        self.signals = signals          # 信号列表
        self.file_names = file_names    # 对应文件名
        self.fs = fs
        self.cutoff = cutoff
        self.order = order
        self.current_idx = 0            # 当前显示的信号索引
        self.total = len(signals)
        self.running = True              # 是否继续播放
        
        self.setup_ui()
        self.update()  # 开始显示第一个信号
    
    def setup_ui(self):
        self.root.title("从NPY文件夹读取信号 - 实时处理与分类")
        self.root.geometry("700x650")
        
        # 图表区域
        self.fig, self.ax = plt.subplots(figsize=(6, 4))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(pady=10)
        
        # 分类结果显示
        self.classification_label = ttk.Label(self.root, text="分类结果: 等待信号", font=("Arial", 14))
        self.classification_label.pack(pady=5)
        
        # 文件名显示
        self.file_label = ttk.Label(self.root, text="", font=("Arial", 10))
        self.file_label.pack(pady=5)
        
        # 进度显示
        self.progress_label = ttk.Label(self.root, text=f"信号 {self.current_idx+1} / {self.total}", font=("Arial", 10))
        self.progress_label.pack(pady=5)
        
        # 控制按钮框架
        btn_frame = ttk.Frame(self.root)
        btn_frame.pack(pady=10)
        
        self.next_btn = ttk.Button(btn_frame, text="下一个信号", command=self.next_signal)
        self.next_btn.grid(row=0, column=0, padx=5)
        
        self.stop_btn = ttk.Button(btn_frame, text="停止播放", command=self.stop_playback)
        self.stop_btn.grid(row=0, column=1, padx=5)
        
        self.auto_play_var = tk.BooleanVar(value=True)
        self.auto_play_cb = ttk.Checkbutton(btn_frame, text="自动播放 (间隔1秒)", variable=self.auto_play_var)
        self.auto_play_cb.grid(row=0, column=2, padx=5)
    
    def process_and_display(self, signal):
        """对单个信号进行滤波、分类并更新图表"""
        # 滤波
        filtered_signal = butter_lowpass_filter(signal, self.cutoff, self.fs, self.order)
        # 分类
        cls = classify_signal(filtered_signal)
        # 更新图表
        self.ax.clear()
        # 时间轴：假设采样率固定，时长 = 采样点数 / fs
        duration = len(filtered_signal) / self.fs
        t = np.linspace(0, duration, len(filtered_signal), endpoint=False)
        self.ax.plot(t, filtered_signal, color='blue')
        self.ax.set_title(f"信号: {self.file_names[self.current_idx]}")
        self.ax.set_xlabel("时间 (秒)")
        self.ax.set_ylabel("幅值")
        self.ax.grid(True, linestyle='--', alpha=0.5)
        self.canvas.draw()
        # 更新标签
        self.classification_label.config(text=f"分类结果: {'Class 1' if cls == 1 else 'Class 0'}")
        self.file_label.config(text=f"文件名: {self.file_names[self.current_idx]}")
        self.progress_label.config(text=f"信号 {self.current_idx+1} / {self.total}")
    
    def update(self):
        """主更新循环，根据自动播放标志决定是否继续"""
        if not self.running:
            return
        # 处理当前索引的信号
        if self.current_idx < self.total:
            self.process_and_display(self.signals[self.current_idx])
            if self.auto_play_var.get():
                # 自动播放：1秒后切换到下一个
                self.root.after(1000, self.next_signal)
        else:
            # 所有信号已播放完毕
            self.classification_label.config(text="分类结果: 所有信号已处理完毕")
            self.stop_playback()
    
    def next_signal(self):
        """手动或自动切换到下一个信号"""
        if not self.running:
            return
        if self.current_idx + 1 < self.total:
            self.current_idx += 1
            self.update()
        else:
            # 已经是最后一个，停止或循环（这里选择停止）
            self.classification_label.config(text="分类结果: 已是最后一个信号")
            self.stop_playback()
    
    def stop_playback(self):
        """停止自动播放"""
        self.running = False
        self.stop_btn.config(state=tk.DISABLED)
        self.next_btn.config(state=tk.NORMAL)  # 手动仍然可以点
        self.auto_play_cb.config(state=tk.DISABLED)
        self.classification_label.config(text="分类结果: 播放已停止")
    
    def restart(self):
        """重新从头开始播放（可扩展）"""
        self.current_idx = 0
        self.running = True
        self.stop_btn.config(state=tk.NORMAL)
        self.auto_play_cb.config(state=tk.NORMAL)
        self.update()

# ==================== 主程序 ====================
if __name__ == "__main__":
    plt.rcParams['font.sans-serif'] = ['FangSong']  # 指定默认字体为仿宋
    plt.rcParams['axes.unicode_minus'] = False     # 解决负号显示为方块的问题
    plt.rcParams['figure.dpi']=100
    # 请修改为你的 npy 文件夹路径
    NPY_FOLDER = r"F:\1_project_store\2_dev_info\3_data_set\7_sensor_signal\origin\200"   # 例如：当前目录下的 npy_signals 文件夹
    FS = 2000                      # 采样率（Hz），请根据你的信号实际采样率修改
    CUTOFF = 500.0                  # 低通截止频率
    ORDER = 6                      # 滤波器阶数
    
    # 检查文件夹是否存在
    if not os.path.isdir(NPY_FOLDER):
        print(f"错误: 文件夹 '{NPY_FOLDER}' 不存在，请创建或修改路径。")
        # 可选：弹窗选择文件夹
        root_temp = tk.Tk()
        root_temp.withdraw()
        NPY_FOLDER = filedialog.askdirectory(title="请选择包含.npy信号的文件夹")
        root_temp.destroy()
        if not NPY_FOLDER:
            raise SystemExit("未选择文件夹，程序退出。")
    
    try:
        signals, file_names = load_signals_from_folder(NPY_FOLDER, fs=FS)
        print(f"成功加载 {len(signals)} 个信号文件")
    except Exception as e:
        print(e)
        raise
    
    # 创建主窗口
    root = tk.Tk()
    app = SignalClassifierApp(root, signals, file_names, fs=FS, cutoff=CUTOFF, order=ORDER)
    root.mainloop()