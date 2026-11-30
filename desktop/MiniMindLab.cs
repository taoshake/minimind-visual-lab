// MiniMind 可视化学习实验室 — Windows 本地桌面启动器
// 作用：无需安装重型运行时，直接调用系统自带的 Edge / Chrome 以独立桌面窗口模式 (--app) 打开本地实验室，
//       隐藏浏览器地址栏、标签页与书签栏，呈现原生桌面软件体验；若未检测到 Chromium 浏览器则自动用默认浏览器打开。
// 编译命令（使用 Windows 自带 .NET Framework 编译器）：
//   C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe /nologo /target:winexe /optimize+ /win32icon:desktop\app.ico /out:MiniMind可视化实验室.exe desktop\MiniMindLab.cs

using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: AssemblyTitle("MiniMind 可视化学习实验室")]
[assembly: AssemblyDescription("MiniMind 大模型底层原理交互式可视化学习桌面端")]
[assembly: AssemblyProduct("MiniMind Visual Lab")]
[assembly: AssemblyVersion("1.0.0.0")]
[assembly: AssemblyFileVersion("1.0.0.0")]

internal static class Program
{
    [DllImport("user32.dll")]
    private static extern bool SetProcessDPIAware();

    [STAThread]
    private static int Main(string[] args)
    {
        try { SetProcessDPIAware(); } catch { }

        string baseDir = AppDomain.CurrentDomain.BaseDirectory;
        string htmlPath = Path.Combine(baseDir, "index.html");
        if (!File.Exists(htmlPath))
        {
            string subPath = Path.Combine(baseDir, "visual_lab", "index.html");
            if (File.Exists(subPath)) htmlPath = subPath;
        }

        if (!File.Exists(htmlPath))
        {
            MessageBox.Show(
                "未找到同目录下的 index.html 文件。\n\n" +
                "请保持整个文件夹完整（不要单独把 exe 拖出文件夹）。\n" +
                "如需在桌面放置入口，请右键本程序 →「发送到」→「桌面快捷方式」。",
                "MiniMind 可视化学习实验室",
                MessageBoxButtons.OK,
                MessageBoxIcon.Information
            );
            return 1;
        }

        string fileUri = new Uri(htmlPath).AbsoluteUri;
        string browser = FindAppBrowser();

        try
        {
            if (!string.IsNullOrEmpty(browser))
            {
                var psi = new ProcessStartInfo
                {
                    FileName = browser,
                    Arguments = "--app=\"" + fileUri + "\" --window-size=1440,900",
                    UseShellExecute = false
                };
                Process.Start(psi);
                return 0;
            }

            Process.Start(new ProcessStartInfo
            {
                FileName = fileUri,
                UseShellExecute = true
            });
            return 0;
        }
        catch (Exception ex)
        {
            MessageBox.Show(
                "启动窗口失败：" + ex.Message + "\n\n你也可以直接双击目录下的 index.html 打开。",
                "MiniMind 可视化学习实验室",
                MessageBoxButtons.OK,
                MessageBoxIcon.Warning
            );
            return 2;
        }
    }

    private static string FindAppBrowser()
    {
        string[] regNames = { "msedge.exe", "chrome.exe" };
        foreach (string name in regNames)
        {
            string fromReg = ReadAppPath(Registry.LocalMachine, name) ?? ReadAppPath(Registry.CurrentUser, name);
            if (!string.IsNullOrEmpty(fromReg) && File.Exists(fromReg))
                return fromReg;
        }

        string[] candidates =
        {
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFilesX86), @"Microsoft\Edge\Application\msedge.exe"),
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), @"Microsoft\Edge\Application\msedge.exe"),
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), @"Microsoft\Edge\Application\msedge.exe"),
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), @"Google\Chrome\Application\chrome.exe"),
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFilesX86), @"Google\Chrome\Application\chrome.exe"),
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), @"Google\Chrome\Application\chrome.exe")
        };

        foreach (string path in candidates)
        {
            if (!string.IsNullOrEmpty(path) && File.Exists(path))
                return path;
        }
        return null;
    }

    private static string ReadAppPath(RegistryKey root, string exeName)
    {
        try
        {
            using (RegistryKey key = root.OpenSubKey(@"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\" + exeName))
            {
                return key == null ? null : key.GetValue(null) as string;
            }
        }
        catch
        {
            return null;
        }
    }
}
