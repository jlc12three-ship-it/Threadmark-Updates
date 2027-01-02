using System;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using Microsoft.Win32;
using ThreadmarkFresh;

internal static class Checks {
    static void Require(bool ok,string message){if(!ok)throw new Exception(message);}
    [STAThread] static void Main(string[] args) {
        string setup=Path.GetFullPath(args[0]),helper=Path.GetFullPath(args[1]);
        string old=Path.Combine(Plan.Local,"Threadmark-OLD-FIXTURE-"+Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(old);
        string sentinel=Path.Combine(old,"recording.mp4"),session=Path.Combine(old,"session");
        File.WriteAllText(sentinel,"original recording fixture");
        File.WriteAllText(session,"old lock fixture");
        string priorUser=Plan.UserHome,priorProcess=Environment.GetEnvironmentVariable(Plan.WorkspaceVariable);
        Plan plan=null;
        try {
            Environment.SetEnvironmentVariable(Plan.WorkspaceVariable,old,EnvironmentVariableTarget.User);
            Environment.SetEnvironmentVariable(Plan.WorkspaceVariable,old);
            using(var locked=new FileStream(session,FileMode.Open,FileAccess.ReadWrite,FileShare.ReadWrite)) {
                locked.Lock(0,1);
                plan=Plan.Prepare();
                Require(plan.Home!=old&&Directory.Exists(plan.Home)&&Directory.GetFileSystemEntries(plan.Home).Length==0,"New workspace not empty");
                Require(Plan.UserHome==plan.Home,"Fresh path not persisted to Windows");
                Require(Plan.Pending().Home==plan.Home&&Plan.Prepare().Home==plan.Home,"Resume selected a different workspace");
                Require(plan.PreviousBusy(),"Old lock not detected");
                plan.QueueResume(helper);
                using(var key=Registry.CurrentUser.OpenSubKey(@"Software\Microsoft\Windows\CurrentVersion\RunOnce")){
                    string cmd=key.GetValue("OddworksThreadmarkFreshInstall") as string;
                    Require(cmd!=null&&cmd.EndsWith("\" --resume"),"Resume command not scheduled");
                    string path=cmd.Substring(1,cmd.LastIndexOf('\"')-1);
                    Require(Plan.Sha(path)==Plan.Sha(helper),"Resume exe hash mismatch");
                }
                Require(File.ReadAllText(sentinel)=="original recording fixture","Old recording changed while locked");
                locked.Unlock(0,1);
            }
            Require(!plan.PreviousBusy(),"Released session still marked busy");
            Require(File.ReadAllText(session)=="old lock fixture","Session changed");
            try{Plan.VerifySetup(sentinel);throw new Exception("Corrupt setup accepted");}catch(InvalidDataException){}
            Plan.VerifySetup(setup);
            string entry=SetupCore.DefaultPath;
            plan.Install(setup,(s,p)=>{if(p==100)Console.WriteLine(s);});
            Require(SetupCore.DefaultPath==entry&&SetupCore.Intact(entry),"Installed files or path wrong");
            Require(Plan.Pending()==null,"Successful install remained pending");
            using(var key=Registry.CurrentUser.OpenSubKey(@"Software\Microsoft\Windows\CurrentVersion\RunOnce"))
                Require(key==null||key.GetValue("OddworksThreadmarkFreshInstall")==null,"RunOnce entry remained after completion");
            string app=Path.Combine(entry,"App");
            Require(Plan.Sha(Path.Combine(app,"server.py"))=="5d3985b5a50b96d2ed9c27b6ac6a38e007728418fd8c57d7f2fbc4e0d5d44c62","Astropatch server pin changed");
            Require(Plan.Sha(Path.Combine(app,"gate.py"))=="93534baeee797b0e9a4758ce4123877fa60122a104f728959d53a8f661b4b6f9","Astropatch gate pin changed");
            Require(Plan.Sha(Path.Combine(app,"desktop_updates.py"))=="e93b375f42d825f3cd4010b375af150bd24c97ce3c0980181eb413b47cd9ca52","Astropatch update pin changed");
            string python=Path.Combine(app,@"runtime\python.exe");
            Require(Plan.Sha(python)=="4d6f5f81a4bca11191c4c7c6b43632694d0a4ce74e068619d8fdc161d469859a","Astropatch Python pin changed");
            // Exact entry point used by Astropatch, inherited fresh-workspace setting.
            var start=new ProcessStartInfo(python,"-B -X utf8 -u \""+Path.Combine(app,"server.py")+"\" --no-open"){
                WorkingDirectory=app,UseShellExecute=false,CreateNoWindow=true,RedirectStandardOutput=true,RedirectStandardError=true
            };
            start.EnvironmentVariables["ODDWORKS_UI"]="1";
            start.EnvironmentVariables["ODDWORKS_ACTION"]="check";
            start.EnvironmentVariables["FFMPEG"]=Path.Combine(app,@"runtime\site\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v9.0.2.exe");
            start.EnvironmentVariables["THREADMARK_HOME"]=Plan.UserHome;
            string url=null;
            using(var ready=new ManualResetEvent(false))
            using(var child=new Process()){
                child.StartInfo=start;
                child.OutputDataReceived+=delegate(object sender,DataReceivedEventArgs e){
                    if(e.Data!=null&&Regex.IsMatch(e.Data,@"\Ahttp://127\.0\.0\.1:[0-9]{1,5}/[A-Za-z0-9_-]{32}/\z")){url=e.Data;ready.Set();}
                    else if(e.Data!=null)Console.WriteLine(e.Data);
                };
                child.ErrorDataReceived+=delegate(object sender,DataReceivedEventArgs e){if(e.Data!=null)Console.WriteLine(e.Data);};
                child.Start();child.BeginOutputReadLine();child.BeginErrorReadLine();
                try{
                    Require(ready.WaitOne(180000)&&url!=null,"Fresh local service did not announce URL");
                    using(var client=new WebClient()){
                        client.Proxy=null;
                        Require(client.DownloadString(url+"api/ping")=="{}","Fresh local service did not respond");
                        Require(client.DownloadString(url).Contains("<title>Threadmark</title>"),"Fresh web interface did not load");
                    }
                    Require(File.Exists(Path.Combine(plan.Home,"threadmark.sqlite3")),"New workspace DB absent");
                    Require(File.ReadAllText(sentinel)=="original recording fixture"&&File.ReadAllText(session)=="old lock fixture","Old workspace mutated");
                    Console.WriteLine("PASS Astropatch-compatible local service, fresh database, original workspace unchanged.");
                }finally{if(!child.HasExited){child.Kill();child.WaitForExit();}}
            }
        }finally{
            Plan.ClearResume();
            Environment.SetEnvironmentVariable(Plan.WorkspaceVariable,priorUser,EnvironmentVariableTarget.User);
            Environment.SetEnvironmentVariable(Plan.WorkspaceVariable,priorProcess);
        }
    }
}
