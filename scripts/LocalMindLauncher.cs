using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Text;
using System.Windows.Forms;

[assembly: AssemblyTitle("LocalMind")]
[assembly: AssemblyProduct("LocalMind")]

internal static class LocalMindLauncher
{
    [STAThread]
    private static int Main(string[] args)
    {
        var root = AppDomain.CurrentDomain.BaseDirectory;
        var smokeTest = args.Length == 1 && args[0] == "--smoke-test";
        var start = new ProcessStartInfo
        {
            FileName = Path.Combine(root, "runtime", "python.exe"),
            WorkingDirectory = root,
            Arguments = smokeTest ? @"-B -X utf8 runtime\smoke_windows.py" : "-B -X utf8 -m localmind",
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardError = true,
        };

        string error;
        try
        {
            using (var python = Process.Start(start))
            {
                // OCR and model libraries write to stderr throughout the session.
                // Drain the pipe continuously, retaining only the tail for crash reports.
                var tail = new StringBuilder();
                var buffer = new char[2048];
                int count;
                while ((count = python.StandardError.Read(buffer, 0, buffer.Length)) > 0)
                {
                    tail.Append(buffer, 0, count);
                    if (tail.Length > 8192) tail.Remove(0, tail.Length - 8192);
                }
                error = tail.ToString();
                python.WaitForExit();
                if (python.ExitCode == 0)
                    return 0;
                if (string.IsNullOrWhiteSpace(error))
                    error = "退出代码 " + python.ExitCode;
            }
        }
        catch (Exception exception)
        {
            error = exception.Message;
        }

        if (smokeTest)
            Console.Error.WriteLine(error);
        else
            MessageBox.Show(error, "LocalMind 启动失败", MessageBoxButtons.OK, MessageBoxIcon.Error);
        return 1;
    }
}
