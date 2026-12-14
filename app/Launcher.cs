using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Reflection;
using System.Text;
using System.Threading;
using System.Windows.Forms;

[assembly: AssemblyTitle("LipScope")]
[assembly: AssemblyProduct("LipScope")]
[assembly: AssemblyDescription("English visual speech review and first-run setup")]
[assembly: AssemblyVersion("1.2.0.0")]

internal static class LipScope
{
    internal static readonly string Root = AppDomain.CurrentDomain.BaseDirectory;
    static bool Has(string relative) { return File.Exists(Path.Combine(Root, relative)); }

    internal static bool Ready()
    {
        return Has(".ready") && Has(@"runtime\onnxruntime\__init__.py")
            && Has(@"models\lipread_ctc.int8.onnx") && Has(@"models\face_landmarker.task")
            && Has(@"models\tokens.json") && Has(@"tools\ffmpeg.exe");
    }

    internal static ProcessStartInfo Python(string args)
    {
        var start = new ProcessStartInfo(Path.Combine(Root, @"python\python.exe"), args);
        start.WorkingDirectory = Root;
        start.UseShellExecute = false;
        start.CreateNoWindow = true;
        start.WindowStyle = ProcessWindowStyle.Hidden;
        start.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
        return start;
    }

    [STAThread]
    static void Main()
    {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        try
        {
            if (!Has(@"python\python.exe") || !Has(@"app\server.py") || !Has(@"web\index.html"))
                throw new FileNotFoundException("Extract the entire LipScope folder before starting LipScope.exe. Keep all files together.");
            if (!Ready())
            {
                if (!Has(@"app\setup.py"))
                    throw new FileNotFoundException("The setup file is missing. Extract the entire LipScope folder again.");
                using (var setup = new SetupWindow())
                    if (setup.ShowDialog() != DialogResult.OK) return;
            }
            using (var server = Process.Start(Python(@"-B app\server.py")))
            {
                if (server.WaitForExit(1400) && server.ExitCode != 0)
                    throw new Exception("LipScope could not start. Check that the full folder is present and Edge or Chrome is installed.");
            }
        }
        catch (Exception e)
        {
            MessageBox.Show(e.Message, "LipScope", MessageBoxButtons.OK, MessageBoxIcon.Warning);
        }
    }
}

internal sealed class SetupWindow : Form
{
    private const string Terms = "https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx#licence-and-attribution";
    private static Color C(string hex) { return ColorTranslator.FromHtml(hex); }
    private readonly Color fg = C("#f5f4ff"), muted = C("#acb1cd"), accent = C("#c4abff");
    private Label heading, body, status, percent;
    private LinkLabel link;
    private Button install, cancel;
    private Panel track, fill;
    private bool working;
    private volatile bool closing;
    private Process installer;
    private readonly object sync = new object();

    private Label TextBlock(string text, int x, int y, int w, int h, float size, Color color, bool bold)
    {
        var label = new Label();
        label.SetBounds(x, y, w, h);
        label.Font = new Font("Segoe UI", size, bold ? FontStyle.Bold : FontStyle.Regular, GraphicsUnit.Pixel);
        label.ForeColor = color;
        label.UseMnemonic = false;
        label.Text = text;
        Controls.Add(label);
        return label;
    }

    private Button ActionButton(string text, int x, int width, bool primary)
    {
        var button = new Button();
        button.SetBounds(x, 289, width, 42);
        button.Text = text;
        button.Font = new Font("Segoe UI", 14, FontStyle.Bold, GraphicsUnit.Pixel);
        button.FlatStyle = FlatStyle.Flat;
        button.FlatAppearance.BorderSize = 0;
        button.BackColor = primary ? accent : C("#30354e");
        button.ForeColor = primary ? C("#14152b") : fg;
        button.Cursor = Cursors.Hand;
        Controls.Add(button);
        return button;
    }

    internal SetupWindow()
    {
        SuspendLayout();
        Text = "LipScope";
        Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        AutoScaleDimensions = new SizeF(96, 96);
        AutoScaleMode = AutoScaleMode.Dpi;
        ClientSize = new Size(548, 358);
        BackColor = C("#171a2c");
        FormBorderStyle = FormBorderStyle.FixedDialog;
        StartPosition = FormStartPosition.CenterScreen;
        MaximizeBox = false;
        var logo = new PictureBox();
        logo.Image = Icon.ToBitmap();
        logo.SizeMode = PictureBoxSizeMode.Zoom;
        logo.SetBounds(30, 25, 35, 35);
        Controls.Add(logo);
        TextBlock("LipScope", 73, 26, 300, 35, 23, fg, true);
        heading = TextBlock("Non-commercial research only", 28, 81, 490, 36, 21, accent, true);
        body = TextBlock("Setup downloads about 385 MB from PyPI, Google and Hugging Face into this folder. No administrator access is needed. Videos are processed locally on this computer.", 29, 124, 490, 90, 15, fg, false);
        link = new LinkLabel();
        link.SetBounds(29, 211, 484, 28);
        link.Font = new Font("Segoe UI", 15, FontStyle.Regular, GraphicsUnit.Pixel);
        link.LinkColor = C("#94bcff");
        link.ActiveLinkColor = fg;
        link.Text = "Read the model license and usage terms";
        link.LinkClicked += delegate {
            try { Process.Start(new ProcessStartInfo(Terms) { UseShellExecute = true }); }
            catch { MessageBox.Show(this, "Open this link in a browser:\n\n" + Terms, "Model terms"); }
        };
        Controls.Add(link);
        status = TextBlock("Choose Agree and install to accept the model terms.", 29, 244, 490, 42, 14, muted, false);
        track = new Panel { BackColor = C("#30354e"), Visible = false };
        track.SetBounds(32, 220, 484, 9);
        fill = new Panel { BackColor = accent, Width = 0, Dock = DockStyle.Left };
        track.Controls.Add(fill);
        Controls.Add(track);
        percent = TextBlock("", 30, 242, 480, 30, 15, muted, true);
        percent.Visible = false;
        install = ActionButton("Agree and install", 344, 174, true);
        cancel = ActionButton("Cancel", 218, 112, false);
        install.Click += delegate { BeginSetup(); };
        cancel.Click += delegate { Close(); };
        CancelButton = cancel;
        FormClosing += BeforeClose;
        ResumeLayout(true);
    }

    private void BeginSetup()
    {
        if (working) return;
        working = true;
        heading.Text = "Setting up LipScope";
        heading.ForeColor = accent;
        body.Text = "Preparing local components...";
        link.Visible = install.Visible = status.Visible = false;
        track.Visible = percent.Visible = true;
        fill.Width = 0;
        percent.Text = "0%";
        cancel.Text = "Cancel";
        cancel.Left = track.Right - cancel.Width;
        ThreadPool.QueueUserWorkItem(delegate { Download(); });
    }

    private void Post(MethodInvoker action)
    {
        if (closing) return;
        try { BeginInvoke(action); } catch (InvalidOperationException) { }
    }

    private void Download()
    {
        string last = "Setup did not return a status message.";
        bool success = false;
        try
        {
            var start = LipScope.Python(@"-B -u app\setup.py");
            start.RedirectStandardOutput = true;
            start.RedirectStandardError = true;
            start.StandardOutputEncoding = Encoding.UTF8;
            using (var proc = new Process { StartInfo = start })
            {
                proc.ErrorDataReceived += delegate { };
                lock (sync)
                {
                    if (closing) return;
                    proc.Start();
                    installer = proc;
                }
                proc.BeginErrorReadLine();
                string line;
                while ((line = proc.StandardOutput.ReadLine()) != null)
                {
                    int divider = line.IndexOf('|');
                    int value;
                    if (divider < 1 || !int.TryParse(line.Substring(0, divider), out value)) continue;
                    int amount = Math.Max(0, Math.Min(100, value));
                    string message = line.Substring(divider + 1).Trim();
                    if (message.Length == 0) continue;
                    last = message;
                    Post(delegate {
                        body.Text = message;
                        fill.Width = track.ClientSize.Width * amount / 100;
                        percent.Text = amount + "%";
                    });
                }
                proc.WaitForExit();
                success = proc.ExitCode == 0 && LipScope.Ready();
            }
        }
        catch (Exception ex) { last = ex.Message; }
        finally { lock (sync) { installer = null; } }
        Post(delegate {
            working = false;
            if (success) { DialogResult = DialogResult.OK; Close(); return; }
            heading.Text = "Setup could not finish";
            heading.ForeColor = C("#ffb374");
            body.Text = last;
            track.Visible = percent.Visible = false;
            status.Top = track.Top;
            status.Height = install.Top - status.Top - 4;
            status.Text = "Check your internet connection and make sure this folder is writable. Select Retry or reopen LipScope.exe to try again.";
            status.Visible = true;
            cancel.Left = install.Left - cancel.Width - 14;
            cancel.Text = "Close";
            install.Text = "Retry";
            install.Visible = true;
        });
    }

    private void BeforeClose(object sender, FormClosingEventArgs args)
    {
        if (working && MessageBox.Show(this, "Stop setup? Reopen LipScope.exe to try again.",
            "LipScope", MessageBoxButtons.YesNo, MessageBoxIcon.Question, MessageBoxDefaultButton.Button2) != DialogResult.Yes)
        {
            args.Cancel = true;
            return;
        }
        lock (sync)
        {
            closing = true;
            if (working && installer != null)
                try { if (!installer.HasExited) installer.Kill(); } catch (Exception) { }
        }
    }
}
