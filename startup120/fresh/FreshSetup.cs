using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: System.Runtime.Versioning.TargetFramework(".NETFramework,Version=v4.8")]
[assembly: System.Reflection.AssemblyTitle("Threadmark Fresh Setup")]
[assembly: System.Reflection.AssemblyCompany("Oddworks")]
[assembly: System.Reflection.AssemblyVersion("1.0.0.0")]

namespace ThreadmarkFresh {
    // Non-destructive recovery. The former workspace is never renamed, deleted,
    // edited or used by the new session. No elevation or termination of processes.
    internal sealed class Plan {
        internal const string WorkspaceVariable="THREADMARK_HOME";
        const string StateKey=@"Software\Oddworks\Threadmark\FreshInstall";
        const string RunKey=@"Software\Microsoft\Windows\CurrentVersion\RunOnce";
        const string RunValue="OddworksThreadmarkFreshInstall";
        internal static readonly string Local=Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        internal static readonly string HelperDir=Path.Combine(Local,@"Oddworks\Threadmark\FreshInstall");
        internal static readonly string RepairDir=Path.Combine(Local,@"Oddworks\Threadmark\Repair");
        internal const string SetupHash="9f692aa87bf923419f155828c2adc5d75d2c3eab4c793dba6abd1ae26f02afb6";
        const string SetupUrl="https://github.com/jlc12three-ship-it/Threadmark-Updates/releases/download/v12.0/Threadmark-12.0-Setup.exe";
        internal string Previous,Home;
        internal static string UserHome { get {return Environment.GetEnvironmentVariable(WorkspaceVariable,EnvironmentVariableTarget.User);} }
        static bool Eq(string a,string b){return String.Equals(a,b,StringComparison.OrdinalIgnoreCase);}
        static bool Plain(string path) {
            if(String.IsNullOrEmpty(path)||!Path.IsPathRooted(path)||path.Length<4||
               path[1]!=':'||path[2]!='\\'||path.IndexOf(':',2)>=0||!Eq(path,Path.GetFullPath(path))||
               new DriveInfo(path.Substring(0,3)).DriveType!=DriveType.Fixed)return false;
            for(string p=path;p!=null;p=Path.GetDirectoryName(p)){
                try{if((File.GetAttributes(p)&FileAttributes.ReparsePoint)!=0)return false;}
                catch(FileNotFoundException){}catch(DirectoryNotFoundException){}
            }
            return true;
        }
        static bool ValidHome(string path) {
            return Plain(path)&&Eq(Path.GetDirectoryName(path),Local)&&
                Regex.IsMatch(Path.GetFileName(path),@"\AThreadmark-Fresh-[0-9a-f]{32}\z");
        }
        static void DirectoryReady(string path) {
            if(!Plain(path))throw new InvalidOperationException("The local installation path is redirected or unavailable.");
            Directory.CreateDirectory(path);
            if(!Plain(path))throw new InvalidOperationException("The local installation path changed.");
        }
        internal static Plan Pending() {
            using(var key=Registry.CurrentUser.OpenSubKey(StateKey)){
                if(key==null||!Equals(key.GetValue("Pending"),1))return null;
                var plan=new Plan{Home=key.GetValue("Home") as string,Previous=key.GetValue("Previous") as string};
                if(!ValidHome(plan.Home)||!Eq(UserHome,plan.Home)||!Directory.Exists(plan.Home))
                    throw new InvalidOperationException("The pending fresh workspace no longer matches Windows settings. No files were changed.");
                return plan;
            }
        }
        internal static Plan Prepare() {
            var existing=Pending();
            if(existing!=null){Environment.SetEnvironmentVariable(WorkspaceVariable,existing.Home);return existing;}
            string previous=UserHome;
            if(String.IsNullOrWhiteSpace(previous))previous=Environment.GetEnvironmentVariable(WorkspaceVariable)??Environment.GetEnvironmentVariable("TURNNOTE_HOME");
            if(String.IsNullOrWhiteSpace(previous))previous=Path.Combine(Local,"Threadmark-7.3-Preview");
            string home=Path.Combine(Local,"Threadmark-Fresh-"+Guid.NewGuid().ToString("N"));
            if(!ValidHome(home)||Directory.Exists(home)||File.Exists(home))throw new IOException("Could not reserve an empty Threadmark workspace.");
            DirectoryReady(home);
            string priorUser=UserHome,priorProcess=Environment.GetEnvironmentVariable(WorkspaceVariable);
            try {
                Environment.SetEnvironmentVariable(WorkspaceVariable,home,EnvironmentVariableTarget.User);
                Environment.SetEnvironmentVariable(WorkspaceVariable,home);
                if(!Eq(UserHome,home))throw new IOException("Windows could not save the fresh workspace selection.");
                using(var key=Registry.CurrentUser.CreateSubKey(StateKey)){
                    key.SetValue("Home",home);key.SetValue("Previous",previous);key.SetValue("Pending",1);
                }
                return new Plan{Home=home,Previous=previous};
            } catch {
                Environment.SetEnvironmentVariable(WorkspaceVariable,priorUser,EnvironmentVariableTarget.User);
                Environment.SetEnvironmentVariable(WorkspaceVariable,priorProcess);
                throw;
            }
        }
        internal bool PreviousBusy() {
            // Unrecognized or redirected old paths are never opened or edited.
            if(String.IsNullOrEmpty(Previous)||!Plain(Previous))
                throw new InvalidOperationException("The previous workspace path was redirected. The new workspace is selected; restart Windows before launching Threadmark.");
            string session=Path.Combine(Previous,"session");
            if(!File.Exists(session))return false;
            if(!Plain(session))throw new InvalidOperationException("The old session path is redirected. No changes were made to it.");
            try{using(var f=new FileStream(session,FileMode.Open,FileAccess.Read,FileShare.None)){}return false;}
            catch(IOException){return true;}catch(UnauthorizedAccessException){return true;}
        }
        internal static string Sha(string path) {
            using(var h=SHA256.Create())using(var f=File.OpenRead(path))
                return BitConverter.ToString(h.ComputeHash(f)).Replace("-","").ToLowerInvariant();
        }
        internal static void VerifySetup(string path) {
            if(!Plain(path)||!File.Exists(path)||Sha(path)!=SetupHash)
                throw new InvalidDataException("The official 12.0 installer did not match its verified checksum.");
        }
        internal static string Download(Action<string,int> progress) {
            DirectoryReady(RepairDir);
            string file=Path.Combine(RepairDir,"Setup.exe");
            if(File.Exists(file)&&!Plain(file))throw new IOException("The repair cache is redirected.");
            if(!File.Exists(file)||Sha(file)!=SetupHash) {
                string tmp=file+"."+Guid.NewGuid().ToString("N")+".part";
                try {
                    ServicePointManager.SecurityProtocol=SecurityProtocolType.Tls12;
                    var request=(HttpWebRequest)WebRequest.Create(SetupUrl);
                    request.Timeout=45000;request.ReadWriteTimeout=60000;request.AllowAutoRedirect=true;
                    request.MaximumAutomaticRedirections=8;request.UserAgent="Threadmark-Fresh-Setup/1.0";
                    using(var response=(HttpWebResponse)request.GetResponse())
                    using(var input=response.GetResponseStream())
                    using(var output=new FileStream(tmp,FileMode.CreateNew,FileAccess.Write,FileShare.None,262144)){
                        if(response.ResponseUri.Scheme!="https"||response.StatusCode!=HttpStatusCode.OK)throw new IOException("The official installer could not be downloaded securely.");
                        long size=response.ContentLength,done=0;int last=-2;
                        const long limit=4L*1024*1024*1024;
                        if(size>limit)throw new IOException("The installer download is too large.");
                        var buffer=new byte[262144];int n;
                        while((n=input.Read(buffer,0,buffer.Length))!=0){
                            done+=n;if(done>limit)throw new IOException("The installer download exceeded its size limit.");
                            output.Write(buffer,0,n);
                            int pct=size>0?(int)(done*100/size):-1;
                            if(pct!=last){progress("Downloading official Threadmark 12.0",pct);last=pct;}
                        }
                        if(size>=0&&done!=size)throw new IOException("The installation download was interrupted.");
                    }
                    progress("Verifying official installer",-1);VerifySetup(tmp);
                    if(File.Exists(file))File.Replace(tmp,file,null);else File.Move(tmp,file);
                }finally{if(File.Exists(tmp))File.Delete(tmp);}
            }
            VerifySetup(file);
            // Match the native launcher's existing offline-repair convention.
            string receipt=file+".sha";
            if(File.Exists(receipt)&&!Plain(receipt))throw new IOException("The repair checksum path is redirected.");
            string formatted=Regex.Replace(SetupHash.ToUpperInvariant(),@"(..)(?!$)","$1-");
            File.WriteAllText(receipt,formatted);
            return file;
        }
        internal void Install(string setup,Action<string,int> progress) {
            if(!Eq(UserHome,Home)||!Eq(Environment.GetEnvironmentVariable(WorkspaceVariable),Home))
                throw new InvalidOperationException("The selected fresh workspace changed.");
            if(PreviousBusy())throw new IOException("The old Threadmark session still owns its workspace. Restart Windows before replacing the program files.");
            VerifySetup(setup);
            // Keep the registered binary path (Astropatch's existing receipt).
            string root=SetupCore.DefaultPath;
            SetupCore.Install(setup,root,progress);
            if(!SetupCore.Intact(root))throw new InvalidDataException("The installation did not pass its final integrity verification.");
            using(var key=Registry.CurrentUser.CreateSubKey(StateKey)){key.SetValue("Pending",0);}
            ClearResume();
        }
        static string ResumeFile {get{return Path.Combine(HelperDir,"Threadmark-Fresh-Setup.exe");}}
        static string ResumeCommand {get{return "\""+ResumeFile+"\" --resume";}}
        internal void QueueResume(string executable) {
            if(Pending()==null)throw new InvalidOperationException("There is no pending fresh install.");
            DirectoryReady(HelperDir);
            string source=Path.GetFullPath(executable),target=ResumeFile;
            if(!Plain(source)||!Plain(target))throw new IOException("The installer resume path is redirected.");
            if(!Eq(source,target)){
                string tmp=target+"."+Guid.NewGuid().ToString("N")+".tmp";
                try {
                    File.Copy(source,tmp,false);
                    if(Sha(source)!=Sha(tmp))throw new IOException("The installer copy did not verify.");
                    if(File.Exists(target))File.Replace(tmp,target,null);else File.Move(tmp,target);
                }finally{if(File.Exists(tmp))File.Delete(tmp);}
            }
            using(var key=Registry.CurrentUser.CreateSubKey(RunKey))
                key.SetValue(RunValue,ResumeCommand,RegistryValueKind.String);
        }
        internal static void ClearResume() {
            using(var key=Registry.CurrentUser.OpenSubKey(RunKey,true)){
                if(key!=null&&Equals(key.GetValue(RunValue),ResumeCommand))key.DeleteValue(RunValue,false);
            }
        }
    }

    internal sealed class SetupForm:Form {
        Label status=new Label(),detail=new Label();
        ProgressBar bar=new ProgressBar();
        Button action=new Button(),close=new Button();
        bool busy,automatic;
        internal SetupForm(bool resume) {
            Text="Threadmark · Fresh installation";StartPosition=FormStartPosition.CenterScreen;
            ClientSize=new Size(610,360);FormBorderStyle=FormBorderStyle.FixedDialog;MaximizeBox=false;
            BackColor=Color.FromArgb(28,30,36);ForeColor=Color.White;Font=new Font("Segoe UI",10);
            var title=new Label{Text="Start fresh with Threadmark 12.0",Font=new Font("Segoe UI",18,FontStyle.Bold),Location=new Point(25,24),Size=new Size(560,36)};
            var info=new Label{Text="Create an empty workspace and install the verified release at its existing location. Your locked folder will be left untouched; no other apps or Astropatch settings will be changed.",Location=new Point(25,75),Size=new Size(560,66)};
            status.Location=new Point(25,151);status.Size=new Size(560,40);status.Font=new Font("Segoe UI",12,FontStyle.Bold);
            detail.Location=new Point(25,193);detail.Size=new Size(560,68);detail.ForeColor=Color.FromArgb(195,200,212);
            bar.Location=new Point(25,265);bar.Size=new Size(560,10);
            action.Text="Start fresh";action.Location=new Point(25,298);action.Size=new Size(210,38);action.FlatStyle=FlatStyle.Flat;action.BackColor=Color.FromArgb(111,84,226);action.ForeColor=Color.White;
            close.Text="Close";close.Location=new Point(475,298);close.Size=new Size(110,38);
            Controls.AddRange(new Control[]{title,info,status,detail,bar,action,close});
            FormClosing+=delegate(object sender,FormClosingEventArgs e){if(busy&&e.CloseReason==CloseReason.UserClosing)e.Cancel=true;};
            action.Click+=delegate{if(!busy&&MessageBox.Show("Start with an empty library? The old workspace will remain on disk, but will no longer be opened. If it is locked, setup will resume once after your next Windows restart. Close Threadmark and save other work first.","Confirm fresh installation",MessageBoxButtons.OKCancel,MessageBoxIcon.Question)==DialogResult.OK)Start(false);};
            close.Click+=delegate{Close();};
            status.Text="Ready to start";detail.Text="No manual renaming, deletion, or Task Manager steps are required.";
            Shown+=delegate{if(resume) {try{if(Plan.Pending()!=null)Start(true);else{status.Text="No pending installation";action.Enabled=false;}}catch(Exception ex){status.Text="Could not resume";detail.Text=ex.Message;}}};
        }
        void Display(string text,string message,int pct) {
            BeginInvoke((MethodInvoker)delegate{
                status.Text=text;detail.Text=message;
                bar.Style=pct<0?ProgressBarStyle.Marquee:ProgressBarStyle.Continuous;
                if(pct>=0)bar.Value=Math.Max(0,Math.Min(100,pct));
            });
        }
        void Finish(string text,string message,bool allowRetry) {
            BeginInvoke((MethodInvoker)delegate{busy=false;status.Text=text;detail.Text=message;bar.Style=ProgressBarStyle.Continuous;bar.Value=allowRetry?0:100;action.Text="Retry installation";action.Enabled=allowRetry;close.Enabled=true;});
        }
        void Start(bool resume) {
            busy=true;automatic=resume;action.Enabled=false;close.Enabled=false;
            var worker=new Thread((ThreadStart)delegate {
                Plan plan=null;
                try {
                    Display("Preparing a new workspace","The old folder stays where it is.",-1);
                    plan=resume?Plan.Pending():Plan.Prepare();
                    if(plan==null)throw new InvalidOperationException("There is no pending installation.");
                    Environment.SetEnvironmentVariable(Plan.WorkspaceVariable,plan.Home);
                    // Do not replace program binaries while the old workspace still
                    // holds its session. Selecting the empty workspace is enough to
                    // break the old launch cycle at the next sign-in.
                    if(plan.PreviousBusy()){
                        if(!automatic)plan.QueueResume(Application.ExecutablePath);
                        Finish("Fresh workspace ready · restart required",automatic?
                            "The old session is still open. Close Astropatch and click Retry; the new workspace is already selected.":
                            "Save your other work and restart Windows. This installer will resume once automatically after sign-in.",automatic);
                        return;
                    }
                    var setup=Plan.Download((s,p)=>Display(s,"Downloading from the existing official release channel.",p));
                    plan.Install(setup,(s,p)=>Display(s,"Installing Threadmark at its existing launcher path.",p));
                    Finish("Threadmark 12.0 installed","Restart Windows once so Astropatch sees the new workspace, then launch Threadmark there. No old projects or queued jobs will load.",false);
                } catch(IOException ex) {
                    // A file may still be held in the installation directory even
                    // if the old session file has gone. Retry once after restart.
                    if(plan!=null&&!automatic)try{
                        plan.QueueResume(Application.ExecutablePath);
                        Finish("Installation paused","The fresh workspace is selected. Restart Windows to retry automatically. "+ex.Message,true);
                        return;
                    }catch{}
                    Finish("Installation could not finish",ex.Message,true);
                } catch(Exception ex){Finish("Installation could not finish",ex.Message,true);}
            });
            worker.SetApartmentState(ApartmentState.STA);worker.IsBackground=true;worker.Start();
        }
    }
    internal static class Program {
        [STAThread] static void Main(string[] args) {
            bool resume=args.Length==1&&args[0]=="--resume";
            Application.EnableVisualStyles();Application.SetCompatibleTextRenderingDefault(false);
            using(var mutex=new Mutex(false,@"Local\Oddworks.Threadmark.FreshSetup")){
                bool owns=false;
                try{try{owns=mutex.WaitOne(0);}catch(AbandonedMutexException){owns=true;}
                    if(!owns){MessageBox.Show("Fresh installation is already open.");return;}
                    Application.Run(new SetupForm(resume));
                }finally{if(owns)mutex.ReleaseMutex();}
            }
        }
    }
}
