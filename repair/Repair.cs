using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;
using Microsoft.Win32;

internal static class Repair {
    const string Target="11.3", PatchHash="3abbb7ff50f8a93847b35f859a0b2ef1b620cc081b2223d9228754b21db932d5",
        NoticeHash="3a21ae82b39af4b3ac97eda22d3b3d2f3a7e580e1d620bcf5220e429590c5c39",
        Product="Threadmark/windows-x64/preview-v1";
    static readonly JavaScriptSerializer Json=new JavaScriptSerializer{MaxJsonLength=8*1024*1024,RecursionLimit=24};
    static readonly StringComparison CI=StringComparison.OrdinalIgnoreCase;
    static string Hash(Stream s){using(var sha=SHA256.Create())return BitConverter.ToString(sha.ComputeHash(s)).Replace("-","").ToLowerInvariant();}
    static string Hash(byte[] b){using(var s=new MemoryStream(b))return Hash(s);}
    static string Hash(string path){using(var s=File.OpenRead(path))return Hash(s);}
    static byte[] Resource(string name){using(var input=Assembly.GetExecutingAssembly().GetManifestResourceStream(name))using(var s=new MemoryStream()){if(input==null)throw new InvalidDataException("Repair package is incomplete.");input.CopyTo(s);return s.ToArray();}}
    static void Need(bool valid,string message){if(!valid)throw new InvalidDataException(message);}
    static bool Exists(string path){return File.Exists(path)||Directory.Exists(path);}
    // Require local, ordinary directories and files. Never follow a junction,
    // symbolic link, or another redirected path during copying and publication.
    static void Plain(string path){
        var full=Path.GetFullPath(path);
        Need(Path.IsPathRooted(full)&&full.Length>=3&&full[1]==':'&&full[2]=='\\'&&new DriveInfo(full.Substring(0,3)).DriveType==DriveType.Fixed,
             "Threadmark repair requires a local Windows drive.");
        for(string p=full;p!=null;p=Path.GetDirectoryName(p)){
            if(Exists(p))Need((File.GetAttributes(p)&FileAttributes.ReparsePoint)==0,"A Threadmark path is redirected. No files were changed.");
        }
    }
    static string Safe(string root,string relative){
        Need(!String.IsNullOrWhiteSpace(relative)&&!relative.Contains("\\")&&!relative.Contains(":")&&!relative.Split('/').Any(x=>x==""||x=="."||x==".."||x.EndsWith(".")||x.EndsWith(" ")),
             "Invalid file path in the verified repair package.");
        string p=Path.GetFullPath(Path.Combine(root,relative.Replace('/','\\')));
        Need(p.StartsWith(root.TrimEnd('\\')+"\\",CI),"Invalid file path in the verified repair package.");
        Plain(p);return p;
    }
    static byte[] ReadSmall(string path,int max){Plain(path);using(var f=File.OpenRead(path)){Need(f.Length<=max,"An update settings file is too large.");using(var s=new MemoryStream()){f.CopyTo(s);return s.ToArray();}}}
    static Dictionary<string,object> Dict(byte[] bytes){return Json.DeserializeObject(Encoding.UTF8.GetString(bytes)) as Dictionary<string,object>;}
    static object Get(Dictionary<string,object> d,string key){object x;return d!=null&&d.TryGetValue(key,out x)?x:null;}
    static void WriteAtomic(string path,byte[] bytes){
        Plain(path);string temp=path+".repair-"+Guid.NewGuid().ToString("N");
        try{
            using(var f=new FileStream(temp,FileMode.CreateNew,FileAccess.Write,FileShare.None)){f.Write(bytes,0,bytes.Length);f.Flush(true);}
            if(File.Exists(path))File.Replace(temp,path,null);else File.Move(temp,path);
        }finally{if(File.Exists(temp))File.Delete(temp);}
    }
    static bool Valid(string path,long size,string digest){
        Plain(path);return File.Exists(path)&&new FileInfo(path).Length==size&&Hash(path)==digest;
    }
    static string BaseVersion(string app){
        foreach(var row in new[]{
            new[]{"runtime/python.exe","4d6f5f81a4bca11191c4c7c6b43632694d0a4ce74e068619d8fdc161d469859a"},
            new[]{"server.py","5d3985b5a50b96d2ed9c27b6ac6a38e007728418fd8c57d7f2fbc4e0d5d44c62"},
            new[]{"gate.py","93534baeee797b0e9a4758ce4123877fa60122a104f728959d53a8f661b4b6f9"},
            new[]{"desktop_updates.py","e93b375f42d825f3cd4010b375af150bd24c97ce3c0980181eb413b47cd9ca52"}
        }){
            string path=Safe(app,row[0]);Need(File.Exists(path)&&Hash(path)==row[1],"The original Threadmark runtime needs repair with its official installer.");
        }
        string release=Encoding.UTF8.GetString(ReadSmall(Safe(app,"release.py"),8192));
        foreach(string version in new[]{"11.2","11.3"})if(release.Replace("\r","").Split('\n').Contains("VERSION = \""+version+"\""))return version;
        throw new InvalidDataException("The installed Threadmark version is not 11.2 or 11.3. Install the official 11.3 package to repair it.");
    }
    static string InstallRoot(){
        using(var k=Registry.CurrentUser.OpenSubKey(@"Software\Microsoft\Windows\CurrentVersion\Uninstall\Oddworks.Threadmark")){
            Need(k!=null,"Threadmark is not registered on this Windows account.");string path=k.GetValue("InstallLocation") as string;
            Need(!String.IsNullOrWhiteSpace(path),"Threadmark's install location is missing.");return Path.GetFullPath(path);
        }
    }
    static string Home(){
        string home=Environment.GetEnvironmentVariable("THREADMARK_HOME");
        if(String.IsNullOrEmpty(home))home=Environment.GetEnvironmentVariable("TURNNOTE_HOME");
        if(String.IsNullOrEmpty(home))home=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"Threadmark-7.3-Preview");
        return Path.GetFullPath(home);
    }
    static FileStream Hold(string home){
        string session=Safe(home,"session");
        try{return new FileStream(session,FileMode.OpenOrCreate,FileAccess.ReadWrite,FileShare.None);}
        catch(IOException){throw new InvalidDataException("Threadmark still has an open session. Save your work, restart Windows, then run this repair before opening Threadmark. Nothing has been deleted.");}
        catch(UnauthorizedAccessException){throw new InvalidDataException("Cannot safely lock the Threadmark workspace. Close Threadmark or restart Windows and try again.");}
    }
    static void Probe(string folder){
        string scratch=Path.Combine(Path.GetTempPath(),"Threadmark-repair-check-"+Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(scratch);
        try{
            var p=new ProcessStartInfo(Safe(folder,"runtime/python.exe"),"-B -X utf8 -u \""+Safe(folder,"server.py")+"\" --update-probe "+Target){
                WorkingDirectory=folder,UseShellExecute=false,CreateNoWindow=true,RedirectStandardOutput=true,RedirectStandardError=true
            };
            foreach(string key in new[]{"THREADMARK_MANAGED_ROOT","THREADMARK_MANAGED_DATA","THREADMARK_MANAGED_OPEN","THREADMARK_LAUNCH_ROOT","ODDWORKS_UI","ODDWORKS_ACTION","PYTHONHOME","PYTHONPATH","GH_TOKEN","GITHUB_TOKEN","ASTROPATCH_READ_TOKEN"})p.EnvironmentVariables.Remove(key);
            p.EnvironmentVariables["THREADMARK_HOME"]=scratch;p.EnvironmentVariables["HF_HUB_OFFLINE"]="1";p.EnvironmentVariables["HF_HUB_DISABLE_TELEMETRY"]="1";
            p.EnvironmentVariables["FFMPEG"]=Safe(folder,"runtime/site/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v9.0.2.exe");
            using(var child=Process.Start(p)){
                Task<string> stdout=child.StandardOutput.ReadToEndAsync(), stderr=child.StandardError.ReadToEndAsync();
                if(!child.WaitForExit(95000)){child.Kill();child.WaitForExit();throw new InvalidDataException("The verified Threadmark runtime did not finish its isolated startup check.");}
                Need(child.ExitCode==0&&stdout.GetAwaiter().GetResult().Trim()=="ready "+Target,"Threadmark 11.3 did not pass its isolated startup check. The previous release remains selected.");
                stderr.GetAwaiter().GetResult();
            }
        }finally{try{Directory.Delete(scratch,true);}catch(IOException){}catch(UnauthorizedAccessException){}}
    }
    internal static void Run(string install,string home,Action<string> status){
        string app=Safe(install,"App");Plain(home);Need(Directory.Exists(app),"The registered Threadmark installation is missing.");
        string baseline=BaseVersion(app);
        Directory.CreateDirectory(home);
        using(var held=Hold(home)){
            // Verify the embedded package against the exact published signed notice.
            // The publisher signature was independently verified before building this tool.
            byte[] patch=Resource("Threadmark.Patch"),notice=Resource("Threadmark.Notice");
            Need(Hash(patch)==PatchHash&&Hash(notice)==NoticeHash&&notice.Length>64,"The repair package failed integrity verification.");
            var signed=Dict(notice.Skip(64).ToArray());
            Need(Equals(Get(signed,"product"),Product)&&Equals(Get(signed,"base"),"11.2")&&Equals(Get(signed,"version"),Target)&&Equals(Get(signed,"sha256"),PatchHash)&&Convert.ToInt64(Get(signed,"size"))==patch.Length,
                "The signed notice does not match this repair.");
            string updates=Safe(home,"Updates"),versions=Safe(updates,"Versions"),inbox=Safe(updates,"Inbox"),statePath=Safe(updates,"state.json"),dest=Safe(versions,Target);
            Directory.CreateDirectory(versions);Directory.CreateDirectory(inbox);
            byte[] previousState=null;Dictionary<string,object> old=null;
            if(File.Exists(statePath)){
                previousState=ReadSmall(statePath,65536);
                try{old=Dict(previousState);}catch(ArgumentException){}catch(InvalidOperationException){}
                foreach(string key in new[]{"current","previous","trial","install"}){
                    Version v;if(Version.TryParse(Get(old,key) as string,out v)&&v>new Version(Target))throw new InvalidDataException("A later Threadmark version already exists. This repair will not downgrade it.");
                }
            }
            string stage=Safe(versions,".repair-stage-"+Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(stage);string preserved=null;bool published=false;
            try{
                using(var z=new ZipArchive(new MemoryStream(patch),ZipArchiveMode.Read)){
                    var entry=z.GetEntry("manifest.json");Need(entry!=null&&entry.Length<8*1024*1024,"The verified file list is missing.");
                    Dictionary<string,object> manifest;
                    using(var input=entry.Open())using(var buf=new MemoryStream()){input.CopyTo(buf);manifest=Dict(buf.ToArray());}
                    Need(Equals(Get(manifest,"product"),Product)&&Equals(Get(manifest,"base"),"11.2")&&Equals(Get(manifest,"version"),Target),"Unexpected release inventory.");
                    var rows=Get(manifest,"files") as object[];Need(rows!=null&&rows.Length==7349,"Incomplete Threadmark release inventory.");
                    var seen=new HashSet<string>(StringComparer.OrdinalIgnoreCase);int done=0;
                    foreach(object item in rows){
                        var row=item as object[];Need(row!=null&&row.Length==4,"Invalid release inventory.");
                        string rel=(string)row[0],digest=(string)row[2];long size=Convert.ToInt64(row[1]);bool changed=(bool)row[3];
                        Need(seen.Add(rel)&&size>=0&&digest.Length==64,"Invalid release inventory.");
                        string file=Safe(stage,rel);Directory.CreateDirectory(Path.GetDirectoryName(file));
                        if(changed){
                            var content=z.GetEntry("changes/"+rel);Need(content!=null&&content.Length==size,"An updated file is missing.");
                            using(var inp=content.Open())using(var output=new FileStream(file,FileMode.CreateNew,FileAccess.Write,FileShare.None))inp.CopyTo(output);
                        }else{
                            string source=Safe(app,rel);
                            if(!Valid(source,size,digest))throw new InvalidDataException("The original Threadmark installation contains a missing or damaged file. Run the official Threadmark 11.3 installer, then run this repair again.");
                            File.Copy(source,file,false);
                        }
                        Need(Valid(file,size,digest),"A Threadmark file failed verification.");
                        if(++done%100==0)status("Verifying Threadmark files  "+done+" / "+rows.Length);
                    }
                }
                status("Testing Threadmark 11.3 in a temporary workspace...");
                Probe(stage);
                status("Activating the verified Threadmark release...");
                if(Directory.Exists(dest)){Plain(dest);preserved=Safe(versions,".repair-held-"+Guid.NewGuid().ToString("N"));Directory.Move(dest,preserved);}
                Directory.Move(stage,dest);published=true;
                string archive=Safe(inbox,"Threadmark-11.3-Update-from-11.2.zip"),receipt=Path.ChangeExtension(archive,".receipt");
                if(File.Exists(archive)&&Hash(archive)!=PatchHash)File.Move(archive,archive+".held-"+Guid.NewGuid().ToString("N"));
                if(File.Exists(receipt)&&Hash(receipt)!=NoticeHash)File.Move(receipt,receipt+".held-"+Guid.NewGuid().ToString("N"));
                if(!File.Exists(archive))WriteAtomic(archive,patch);
                if(!File.Exists(receipt))WriteAtomic(receipt,notice);
                if(previousState!=null)WriteAtomic(Safe(updates,"state.before-repair-"+Guid.NewGuid().ToString("N")+".json"),previousState);
                var state=new Dictionary<string,object>{
                    {"current",Target},{"previous",baseline==Target?"":baseline},{"trial",""},{"blocked",""},{"rollback",false},{"auto",true},{"install",""},
                    {"notice","Threadmark 11.3 verified and repaired. Your project library was preserved."},{"lastCheck",0},{"onlineCheck",0}
                };
                WriteAtomic(statePath,Encoding.UTF8.GetBytes(Json.Serialize(state)));
                published=false;preserved=null;
            }catch{
                if(published&&Directory.Exists(dest))Directory.Move(dest,Safe(versions,".repair-uncommitted-"+Guid.NewGuid().ToString("N")));
                if(preserved!=null&&!Directory.Exists(dest))Directory.Move(preserved,dest);
                throw;
            }finally{
                if(Directory.Exists(stage))try{Directory.Delete(stage,true);}catch(IOException){}catch(UnauthorizedAccessException){}
            }
        }
    }
    [STAThread] static void Main(){
        Application.EnableVisualStyles();Application.SetCompatibleTextRenderingDefault(false);
        using(var form=new Form{Text="Threadmark Repair",ClientSize=new Size(550,236),FormBorderStyle=FormBorderStyle.FixedDialog,MaximizeBox=false,StartPosition=FormStartPosition.CenterScreen,Font=new Font("Segoe UI",11),BackColor=Color.FromArgb(24,25,29),ForeColor=Color.White}){
            var heading=new Label{Text="Repair Threadmark 11.3",Font=new Font("Segoe UI",18,FontStyle.Bold),Location=new Point(22,20),AutoSize=true};
            var info=new Label{Text="Restore the verified Threadmark runtime and keep your recordings, projects, models and original installation. Astropatch is unchanged.",Location=new Point(23,64),Size=new Size(502,77)};
            var progress=new ProgressBar{Location=new Point(24,145),Size=new Size(502,7),Style=ProgressBarStyle.Marquee,Visible=false};
            var start=new Button{Text="Repair Threadmark",Location=new Point(311,174),Size=new Size(215,42),FlatStyle=FlatStyle.Flat,BackColor=Color.FromArgb(112,84,214),ForeColor=Color.White};
            bool busy=false;form.FormClosing+=(s,e)=>{if(busy)e.Cancel=true;};
            start.Click+=async(s,e)=>{
                if(start.Text=="Close"){form.Close();return;}
                start.Enabled=false;busy=true;progress.Visible=true;
                try{
                    string root=InstallRoot(),home=Home();await Task.Run(()=>Run(root,home,m=>form.BeginInvoke(new Action(()=>info.Text=m))));
                    info.Text="Threadmark 11.3 is repaired. Open Astropatch and launch Threadmark. No recordings or settings were removed.";start.Text="Close";
                }catch(Exception ex){info.Text="Repair stopped safely. Open the details for the next step.";start.Text="Try again";MessageBox.Show(form,ex.Message,"Threadmark repair",MessageBoxButtons.OK,MessageBoxIcon.Warning);}
                finally{busy=false;progress.Visible=false;start.Enabled=true;}
            };
            form.Controls.AddRange(new Control[]{heading,info,progress,start});Application.Run(form);
        }
    }
}
