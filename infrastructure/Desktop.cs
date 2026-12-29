using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;
[assembly: System.Runtime.Versioning.TargetFramework(".NETFramework,Version=v4.8")]
[assembly: System.Reflection.AssemblyVersion("11.0.1.0")]
[assembly: System.Reflection.AssemblyFileVersion("11.0.1.0")]
[assembly: System.Reflection.AssemblyTitle("Threadmark")]
[assembly: System.Reflection.AssemblyCompany("Oddworks")]
public static class Desktop {
#if SETUP
    static readonly bool Setup=true;
#else
    static readonly bool Setup=false;
#endif
    static readonly string Ver=System.Reflection.Assembly.GetExecutingAssembly().GetName().Version.ToString(3);
    static readonly string Local=Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
    static readonly string Data=Path.GetFullPath(Environment.GetEnvironmentVariable("THREADMARK_HOME")??Environment.GetEnvironmentVariable("TURNNOTE_HOME")??Path.Combine(Local,"Threadmark-7.3-Preview"));
    static readonly string LogPath=Path.Combine(Data,"Logs");
    static readonly string Cache=Path.Combine(Local,@"Oddworks\Threadmark\Repair");
    static readonly string SetupPath=Path.Combine(Cache,"Setup.exe");
    static readonly string Self=Application.ExecutablePath;
    static string root,installed="",target=Ver;
    static Shell shell;
    static bool busy=false,started=false,repair=false;
    static System.Windows.Forms.Timer timer;
    static void Log(string line){
        try{
            Directory.CreateDirectory(LogPath);
            string p=Path.Combine(LogPath,"launcher.log");
            if(File.Exists(p)&&new FileInfo(p).Length>500000){
                File.Copy(p,p+".1",true);File.WriteAllText(p,"");
            }
            File.AppendAllText(p,DateTime.UtcNow.ToString("o")+" "+Ver+" "+line+Environment.NewLine);
        }catch{}
    }
    static void Alert(string msg){MessageBox.Show(msg,"Threadmark",MessageBoxButtons.OK,MessageBoxIcon.Information);}
    static string Hash(string path){
        using(var sha=SHA256.Create())using(var f=File.OpenRead(path))return BitConverter.ToString(sha.ComputeHash(f));
    }
    static void SaveRepair(){
        if(String.Equals(SetupPath,Self,StringComparison.OrdinalIgnoreCase))return;
        try{
            Directory.CreateDirectory(Cache);
            string tmp=SetupPath+"."+Guid.NewGuid().ToString("N")+".tmp";
            try{
                File.Copy(Self,tmp);
                string hash=Hash(tmp);
                if(hash!=Hash(Self))throw new IOException();
                if(File.Exists(SetupPath)) File.Replace(tmp,SetupPath,null);else File.Move(tmp,SetupPath);
                File.WriteAllText(SetupPath+".sha",hash);
            }finally{if(File.Exists(tmp))File.Delete(tmp);}
        }catch{Log("Offline repair cache unavailable");}
    }
    static bool Cached(){
        try{return File.Exists(SetupPath)&&File.Exists(SetupPath+".sha")&&Hash(SetupPath)==File.ReadAllText(SetupPath+".sha");}catch{return false;}
    }
    static void CleanRepair(){
        try{if(Cached()){File.Delete(SetupPath);File.Delete(SetupPath+".sha");}}catch{}
    }
    static void Update(string status,string detail,int pct){
        shell.ShowStage(installed,target,status,detail,root,pct);
    }
    static void Enabled(bool enabled){
        busy=!enabled;
        foreach(Button b in new Button[]{shell.Primary,shell.Browse,shell.Restore,shell.Check,shell.Repair})b.Enabled=enabled;
    }
    static void StopCountdown(){if(timer!=null)timer.Stop();}
    static ProcessStartInfo Python(string file,string mode){
        string app=Path.Combine(root,"App");
        var p=new ProcessStartInfo(Path.Combine(app,@"runtime\python.exe"),"-B -X utf8 -u "+file){
            UseShellExecute=false,WorkingDirectory=app,CreateNoWindow=true,
            RedirectStandardOutput=true,RedirectStandardError=true,StandardOutputEncoding=Encoding.UTF8};
        var e=p.EnvironmentVariables;
        e["HF_HUB_DISABLE_TELEMETRY"]="1";e["HF_HUB_DISABLE_IMPLICIT_TOKEN"]="1";
        e["TOKENIZERS_PARALLELISM"]="false";e["OPENBLAS_NUM_THREADS"]="1";e["OMP_NUM_THREADS"]="2";
        e["FFMPEG"]=Path.Combine(app,@"runtime\site\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v9.0.2.exe");
        e["ODDWORKS_UI"]="1";e["ODDWORKS_ACTION"]=mode;
        foreach(string name in new string[]{"THREADMARK_MANAGED_ROOT","THREADMARK_MANAGED_DATA","THREADMARK_LAUNCH_ROOT","THREADMARK_MANAGED_OPEN"})e.Remove(name);
        return p;
    }
    static bool NewShell(){
        try{
            using(var p=Process.Start(Python("gate.py","select"))){
                if(!p.WaitForExit(18000)){p.Kill();return false;}
                string v=p.StandardOutput.ReadToEnd().Trim();
                if(p.ExitCode!=0||!Regex.IsMatch(v,@"^\d{1,4}\.\d{1,4}(\.\d{1,4})?$"))return false;
                string file=Path.Combine(Data,@"Updates\Versions",v,"Threadmark.exe");
                var next=Process.Start(new ProcessStartInfo(file,"--origin \""+root+"\""){WorkingDirectory=root,UseShellExecute=false});
                return !next.WaitForExit(500)||next.ExitCode==0;
            }
        }catch{Log("New launcher unavailable, using installed copy");return false;}
    }
    static void Signal(string line){
        if(line==null||!line.StartsWith("OW|"))return;
        string[] f=line.Split('|');int n;
        if(f.Length!=6||!int.TryParse(f[5],out n))return;
        try{shell.BeginInvoke((MethodInvoker)delegate{
            if(f[1].Length>0)installed=f[1];if(f[2].Length>0)target=f[2];
            Log(f[3]+" "+installed+" "+target);
            Update(f[3],f[4],n);
            if(f[3]=="Ready"){shell.Hide();}
        });}catch(InvalidOperationException){}
    }
    static void StartJob(string action){
        if(busy)return;
        StopCountdown();
        if(Setup&&started){try{Process.Start(Path.Combine(root,"Threadmark.exe"));shell.Close();}catch(Exception){Update("Launch failed","Use the Threadmark shortcut or run Repair.",0);}return;}
        if(Setup)root=shell.Destination;
        if(Setup && !repair && !File.Exists(Path.Combine(root,"Threadmark.exe")) && Directory.Exists(root)){
            try{if(Directory.GetFileSystemEntries(root).Length>0){root=Path.Combine(root,"Threadmark");shell.Destination=root;}}
            catch(IOException){}
        }
        Enabled(false);
        Update(Setup?"Preparing installation":"Verifying installation","Your projects and preferences stay in their existing library.",-1);
        var worker=new Thread((ThreadStart)delegate{
            try{
                if(Setup){
                    string saved="";
                    SetupCore.Install(Self,root,delegate(string status,int pct){if(pct==100&&status.StartsWith("Previous files kept"))saved=status;Update(pct==100?"Checking offline recovery":status,"Installing the local speech engine and application.",pct);});
                    SaveRepair();
                    shell.BeginInvoke((MethodInvoker)delegate{
                        started=true;installed=Ver;Enabled(true);shell.Browse.Enabled=false;
                        Update("Installed",saved!=""?saved:"Your desktop and Start menu shortcuts are ready.",100);
                        shell.Primary.Text=shell.Primary.AccessibleName="Launch Threadmark";
                    });
                }else{
                    if(action=="repair"&&!SetupCore.Intact(root)){
                        if(!Cached())throw new IOException("Run the original Setup.exe to repair the installation.");
                        Process.Start(new ProcessStartInfo(SetupPath,"--repair"){WorkingDirectory=Cache,UseShellExecute=false});
                        shell.BeginInvoke((MethodInvoker)delegate{busy=false;shell.Close();});return;
                    }
                    if(action=="auto"&&String.Equals(Path.GetDirectoryName(Self),root,StringComparison.OrdinalIgnoreCase)&&NewShell()){
                        shell.BeginInvoke((MethodInvoker)delegate{busy=false;shell.Close();});return;
                    }
                    using(var p=new Process()){
                        p.StartInfo=Python("server.py",action);
                        p.OutputDataReceived+=delegate(object sender,DataReceivedEventArgs e){Signal(e.Data);};
                        p.ErrorDataReceived+=delegate(object sender,DataReceivedEventArgs e){};
                        p.Start();p.BeginOutputReadLine();p.BeginErrorReadLine();p.WaitForExit();
                        Log("Process exit "+p.ExitCode);
                        if(p.ExitCode!=0)throw new InvalidOperationException();
                    }
                    shell.BeginInvoke((MethodInvoker)delegate{busy=false;shell.Close();});
                }
            }catch(Exception ex){
                Log("Operation stopped "+ex.GetType().Name+" "+ex.HResult);
                string msg=ex is InvalidDataException?ex.Message:action=="repair"&&ex is IOException?"Open the original Threadmark Setup.exe to repair this installation.":Setup?"Check free space and folder access, then close Threadmark and retry.":"Close any other copy, then use Repair or Restore. Open Logs for details.";
                shell.BeginInvoke((MethodInvoker)delegate{shell.Show();shell.Activate();Enabled(true);Update("Could not finish",msg,0);});
            }
        });
        worker.SetApartmentState(ApartmentState.STA);
        worker.Start();
    }
    [STAThread] public static int Main(string[] args){
        Application.EnableVisualStyles();Application.SetCompatibleTextRenderingDefault(false);
        root=Setup?SetupCore.DefaultPath:Path.GetDirectoryName(Self);
        try{
            if(!Setup&&args.Length==3&&args[0]=="--remove-files"){
                int pid=int.Parse(args[2]);
                try{using(var proc=Process.GetProcessById(pid)){if(!proc.WaitForExit(20000))throw new IOException();}}catch(ArgumentException){}
                SetupCore.Remove(args[1]);CleanRepair();Alert("Threadmark was removed. Your recording library and preferences were kept.");return 0;
            }
            if(!Setup&&args.Length==1&&args[0]=="--uninstall"){
                if(MessageBox.Show("Remove Threadmark and its shortcuts? Recordings, projects and preferences will be kept.","Threadmark",MessageBoxButtons.YesNo,MessageBoxIcon.Question)==DialogResult.Yes)
                    SetupCore.StartRemoval(root);
                return 0;
            }
            if(!Setup&&args.Length==2&&args[0]=="--origin"){
                if(!String.Equals(SetupCore.DefaultPath,args[1],StringComparison.OrdinalIgnoreCase))return 2;
                root=args[1];
            }
            installed=Setup?(File.Exists(Path.Combine(root,"Threadmark.exe"))?Ver:""):Ver;
            repair=Setup&&args.Length==1&&args[0]=="--repair";
            shell=new Shell(Setup);shell.Icon=Icon.ExtractAssociatedIcon(Self);
            shell.FormClosing+=delegate(object sender,FormClosingEventArgs e){if(busy&&e.CloseReason==CloseReason.UserClosing)e.Cancel=true;};
            shell.Primary.Click+=delegate{StartJob(Setup?"setup":"open");};
            shell.Check.Click+=delegate{StartJob("check");};
            shell.Repair.Click+=delegate{StartJob("repair");};
            shell.Restore.Click+=delegate{StartJob("restore");};
            shell.Logs.Click+=delegate{StopCountdown();Directory.CreateDirectory(LogPath);Process.Start("explorer.exe","\""+LogPath+"\"");};
            shell.Browse.Click+=delegate{using(var d=new FolderBrowserDialog{SelectedPath=root,Description="Choose a dedicated Threadmark folder"}){
                if(d.ShowDialog()==DialogResult.OK){root=d.SelectedPath;shell.Destination=root;}
            }};
            Update(Setup?"Ready to install":"Ready to start",Setup?"Includes the local speech engine, speaker models and media tools.":"Checking automatically in a moment. Use Repair to verify local files.",0);
            if(repair){
                shell.Primary.Text=shell.Primary.AccessibleName="Repair installation";
                shell.Browse.Enabled=false;
                Update("Ready to repair","Restore the installed files from the verified local copy. Your library stays in place.",0);
            }
            if(!Setup){
                timer=new System.Windows.Forms.Timer{Interval=2400};
                timer.Tick+=delegate{StartJob("auto");};timer.Start();
            }
            Log(Setup?"Setup opened":"Launcher opened");
            Application.Run(shell);return 0;
        }catch(Exception ex){Log("Startup stopped "+ex.GetType().Name);Alert("Threadmark could not finish. Close any open copies and retry. Your library has been kept.");return 1;}
    }
}