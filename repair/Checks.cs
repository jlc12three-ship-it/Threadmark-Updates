using System;
using System.IO;
using System.Diagnostics;
using System.Threading.Tasks;
using System.Net;
using System.Text;
using System.Text.RegularExpressions;
using System.Linq;

internal static class Checks {
    static void Check(bool value,string msg){if(!value)throw new Exception(msg);Console.WriteLine("PASS "+msg);}
    static void Main(string[] args){
        string root=Path.GetFullPath(args[0]), home=Path.GetFullPath(args[1]);
        Directory.CreateDirectory(home);
        string session=Path.Combine(home,"session"),updates=Directory.CreateDirectory(Path.Combine(home,"Updates")).FullName,state=Path.Combine(updates,"state.json");
        string v=Directory.CreateDirectory(Path.Combine(updates,@"Versions\11.3")).FullName;
        File.WriteAllText(Path.Combine(v,"broken.txt"),"previous candidate");
        string project=Path.Combine(home,"keep-project.txt");
        File.WriteAllText(project,"original project");File.WriteAllText(state,"{\"current\":\"11.2\",\"blocked\":\"11.3\",\"trial\":\"\",\"previous\":\"\",\"auto\":false}");
        string prior=File.ReadAllText(state);string app=Path.Combine(root,"App"),release=Path.Combine(app,"release.py"),baseRelease=File.ReadAllText(release);
        using(var lockFile=new FileStream(session,FileMode.OpenOrCreate,FileAccess.ReadWrite,FileShare.None)){
            bool rejected=false;try{Repair.Run(root,home,Console.WriteLine);}catch(InvalidDataException){rejected=true;}
            Check(rejected&&File.ReadAllText(state)==prior,"An open workspace blocks repair without changing release state");
        }
        Repair.Run(root,home,Console.WriteLine);
        Check(File.ReadAllText(project)=="original project"&&File.ReadAllText(release)==baseRelease,"Original workspace and installer files preserved");
        Check(File.ReadAllText(state).Contains("\"current\":\"11.3\"")&&File.ReadAllText(state).Contains("\"blocked\":\"\""),"Verified active version replaces blocked update");
        Check(Directory.GetFiles(updates,"state.before-repair-*.json").Any(x=>File.ReadAllText(x)==prior),"Original update state backed up");
        Check(Directory.GetDirectories(Path.GetDirectoryName(v),".repair-held-*").Any(x=>File.Exists(Path.Combine(x,"broken.txt"))),"Failed previous version retained for recovery");
        var pi=new ProcessStartInfo(Path.Combine(app,@"runtime\python.exe"),"-B -X utf8 -u \""+Path.Combine(app,"server.py")+"\" --no-open"){
            WorkingDirectory=app,CreateNoWindow=true,UseShellExecute=false,RedirectStandardOutput=true,RedirectStandardError=true};
        pi.EnvironmentVariables["THREADMARK_HOME"]=home;pi.EnvironmentVariables["ODDWORKS_ACTION"]="repair";pi.EnvironmentVariables["HF_HUB_OFFLINE"]="1";
        using(var proc=Process.Start(pi)){
            proc.BeginErrorReadLine();try{
                string url=null;
                var until=DateTime.UtcNow.AddSeconds(110);
                while(DateTime.UtcNow<until){
                    var task=proc.StandardOutput.ReadLineAsync();if(!task.Wait(Math.Max(1,(int)(until-DateTime.UtcNow).TotalMilliseconds)))break;
                    if(task.Result==null)break;
                    if(Regex.IsMatch(task.Result,@"\Ahttp://127\.0\.0\.1:\d+/[\w-]{32}/\z")){url=task.Result;break;}
                }
                Check(url!=null,"Original Threadmark bootstrap announced a local service");
                var request=(HttpWebRequest)WebRequest.Create(url+"api/updates");request.Proxy=null;request.Timeout=8000;request.Headers["X-Threadmark"]="1";
                using(var response=request.GetResponse())using(var reader=new StreamReader(response.GetResponseStream())){
                    string json=reader.ReadToEnd();Check(Regex.IsMatch(json,"\"version\"\\s*:\\s*\"11\\.3\""),"Live service reports 11.3 through the original 11.2 bootstrap");
                }
                request=(HttpWebRequest)WebRequest.Create(url+"api/quit");request.Method="POST";request.Proxy=null;request.Timeout=8000;request.Headers["X-Threadmark"]="1";request.ContentType="application/json";byte[] body=Encoding.UTF8.GetBytes("{}");request.ContentLength=body.Length;
                using(var writer=request.GetRequestStream())writer.Write(body,0,body.Length);
                using(var response=request.GetResponse()){}
                Check(proc.WaitForExit(30000),"Threadmark supervisor exits and releases its workspace");
                Check(File.ReadAllText(project)=="original project","Workspace remains intact after the recovered launch");
                }finally{if(!proc.HasExited){proc.Kill();proc.WaitForExit();}}
        }
        // Preserve a newer version even if the repair is launched accidentally.
        File.WriteAllText(state,"{\"current\":\"11.4\"}");
        bool refused=false;try{Repair.Run(root,home,Console.WriteLine);}catch(InvalidDataException){refused=true;}
        Check(refused&&File.ReadAllText(state)=="{\"current\":\"11.4\"}","A later installation cannot be downgraded");
    }
}
