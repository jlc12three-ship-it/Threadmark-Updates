using System;
using System.IO;
using System.IO.Compression;
using System.Collections.Generic;
using System.Text;
using System.Diagnostics;
using System.Security.Cryptography;
using System.Web.Script.Serialization;
using System.Text.RegularExpressions;
using System.Threading;
using System.Runtime.InteropServices;
using Microsoft.Win32;

public static class SetupCore
{
    const string Key = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\Oddworks.Threadmark";
    const string Exe = "Threadmark.exe", Receipt = "inventory.json";
    const string DisplayVersion = "11.0.1";
    static readonly StringComparer Eq = StringComparer.OrdinalIgnoreCase;
    static readonly string Local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
    static SetupCore()
    {
        AppContext.SetSwitch("Switch.System.IO.UseLegacyPathHandling", false);
        AppContext.SetSwitch("Switch.System.IO.BlockLongPaths", false);
    }
    public static string DefaultPath
    {
        get { return Read("InstallLocation") ?? Path.Combine(Local,@"Programs\Oddworks\Threadmark"); }
    }
    static string Read(string name)
    {
        using (var k = Registry.CurrentUser.OpenSubKey(Key))
            return k == null ? null : k.GetValue(name,null,RegistryValueOptions.DoNotExpandEnvironmentNames) as string;
    }
    public class Entry { public string path; public long size; public string sha256; }
    public class Inventory { public Entry[] files; }
    static void Require(bool ok,string reason)
    {
        if (!ok) throw new InvalidDataException(reason);
    }
    static string Hex(byte[] b) { return BitConverter.ToString(b).Replace("-","").ToLowerInvariant(); }
    static string Fingerprint(string path)
    {
        using (var h=SHA256.Create())
        using (var s=File.OpenRead(path)) return Hex(h.ComputeHash(s));
    }
    static bool ParentOf(string parent,string child)
    {
        return Eq.Equals(parent,child) || child.StartsWith(parent+@"\",StringComparison.OrdinalIgnoreCase);
    }
    // Walk the complete parent chain, including any directory junctions.
    static void NoLinks(string file)
    {
        for (string p=file; p!=null; p=Path.GetDirectoryName(p))
        {
            try
            {
                Require((File.GetAttributes(p)&FileAttributes.ReparsePoint)==0,"Choose a local folder without linked directories.");
            }
            catch (FileNotFoundException) {}
            catch (DirectoryNotFoundException) {}
        }
    }
    static string Location(string path)
    {
        Require(!String.IsNullOrWhiteSpace(path) && Regex.IsMatch(path,@"^[A-Za-z]:[\\/]") &&
                path.IndexOf(':',2)<0, "Select a dedicated local application folder.");
        string root=Path.GetFullPath(path).TrimEnd('\\');
        Require(root.Length>3 && !File.Exists(root) && root.Length<200, "Choose a shorter dedicated folder on this computer.");
        foreach (string d in new string[]{Path.Combine(Local,"Threadmark-7.3-Preview"),
            Environment.GetEnvironmentVariable("THREADMARK_HOME"),Environment.GetEnvironmentVariable("TURNNOTE_HOME")})
        {
            if (String.IsNullOrEmpty(d)) continue;
            string home=Path.GetFullPath(d).TrimEnd('\\');
            Require(!ParentOf(home,root) && !ParentOf(root,home),"Keep the application and recording library in separate folders.");
        }
        NoLinks(root);
        return root;
    }
    static void SafeName(string name)
    {
        Require(!String.IsNullOrEmpty(name) && name.Length<300 &&
                (name==Exe || name=="Threadmark.exe.config" || name.StartsWith("App/",StringComparison.Ordinal)),
                "Unexpected application file.");
        foreach(string segment in name.Split('/'))
            Require(segment.Length>0 && segment.Length<=240 && !segment.EndsWith(".") && !segment.EndsWith(" ") &&
                    segment.IndexOfAny(Path.GetInvalidFileNameChars())<0 &&
                    !Regex.IsMatch(segment,@"^(?:con|prn|aux|nul|com[0-9]|lpt[0-9]) *(?:\.|$)", RegexOptions.IgnoreCase),
                    "Invalid name in the installer.");
    }
    static Dictionary<string,Entry> Parse(byte[] data)
    {
        Require(data.Length>0 && data.Length<=16*1024*1024,"Invalid installation inventory.");
        var js=new JavaScriptSerializer{MaxJsonLength=16*1024*1024, RecursionLimit=10};
        var inv=js.Deserialize<Inventory>(new UTF8Encoding(false,true).GetString(data).TrimStart('\uFEFF'));
        Require(inv!=null && inv.files!=null && inv.files.Length>0 && inv.files.Length<40000,"The inventory is incomplete.");
        var items=new Dictionary<string,Entry>(Eq);
        long bytes=0;
        foreach(var e in inv.files)
        {
            SafeName(e.path);
            Require(e.size>=0 && e.size<=4294967296L && Regex.IsMatch(e.sha256??"","^[a-f0-9]{64}$"),"Invalid file information.");
            bytes=checked(bytes+e.size);
            items.Add(e.path,e);
        }
        Require(bytes<12L*1024*1024*1024 && items.ContainsKey(Exe) && items.ContainsKey("App/server.py") &&
                items.ContainsKey("App/runtime/python.exe"),"The installation payload is incomplete.");
        return items;
    }
    static string CopyHash(Stream input,Stream output,long count)
    {
        using(var h=SHA256.Create())
        {
            var b=new byte[65536];
            while(count>0)
            {
                int n=input.Read(b,0,(int)Math.Min(count,b.Length));
                if(n==0)throw new EndOfStreamException("The installation file is incomplete.");
                h.TransformBlock(b,0,n,b,0);
                output.Write(b,0,n);
                count-=n;
            }
            h.TransformFinalBlock(b,0,0);
            return Hex(h.Hash);
        }
    }
    static void Unpack(string setup,string stage,Action<string,int> progress)
    {
        progress("Checking installation package",2);
        string tmp=stage+".zip";
        using(var package=new FileStream(tmp,FileMode.CreateNew,FileAccess.ReadWrite,FileShare.None,262144,FileOptions.DeleteOnClose))
        {
            using(var input=File.OpenRead(setup))
            using(var reader=new BinaryReader(input))
            {
                input.Seek(-48,SeekOrigin.End);
                long length=reader.ReadInt64();
                string hash=Hex(reader.ReadBytes(32));
                Require(length>0 && length<input.Length-48 && Encoding.ASCII.GetString(reader.ReadBytes(8))=="OWPACK01",
                        "The installer is incomplete. Please obtain a fresh copy.");
                input.Position=input.Length-48-length;
                Require(CopyHash(input,package,length)==hash,"The installer integrity check failed.");
            }
            package.Position=0;
            using(var archive=new ZipArchive(package,ZipArchiveMode.Read))
            {
                var meta=archive.GetEntry(Receipt);
                Require(meta!=null && meta.Length<=16777216,"The installation inventory is missing.");
                var list=new MemoryStream();
                using(var inp=meta.Open()) CopyHash(inp,list,meta.Length);
                byte[] bytes=list.ToArray();
                var items=Parse(bytes);
                Require(archive.Entries.Count==items.Count+1,"The installer contains unexpected files.");
                long required=128L*1024*1024;
                foreach(var e in items.Values)required+=e.size;
                Require(new DriveInfo(Path.GetPathRoot(stage)).AvailableFreeSpace>=required,"Free more disk space and retry.");
                int count=0,prev=-1;
                foreach(var entry in archive.Entries)
                {
                    if(entry==meta)continue;
                    Entry e;
                    Require(items.TryGetValue(entry.FullName,out e) && e.path==entry.FullName && e.size==entry.Length,"Unexpected archive entry.");
                    // Always construct a new regular file. Archive permissions and link metadata are never applied.
                    string path=Path.Combine(stage,e.path.Replace('/','\\'));
                    Directory.CreateDirectory(Path.GetDirectoryName(path));
                    using(var src=entry.Open())
                    using(var dst=new FileStream(path,FileMode.CreateNew,FileAccess.Write,FileShare.None))
                        Require(CopyHash(src,dst,e.size)==e.sha256 && src.ReadByte()==-1,"Application file failed verification.");
                    int pc=8+85*(++count)/items.Count;
                    if(prev!=pc)progress("Installing and verifying files",prev=pc);
                }
                File.WriteAllBytes(Path.Combine(stage,Receipt),bytes);
            }
        }
    }
    static Dictionary<string,Entry> Existing(string root)
    {
        Require(Eq.Equals(root,Read("InstallLocation")),"The selected folder is not the registered installation.");
        string receipt=Path.Combine(root,Receipt);
        NoLinks(receipt);
        Require(File.Exists(receipt) && Fingerprint(receipt)==Read("InventoryHash"),"Installation records are missing or damaged. Files have been preserved.");
        return Parse(File.ReadAllBytes(receipt));
    }
    public static bool Intact(string root){
        try{
            root=Location(root);
            var items=Existing(root);
            foreach(var e in items.Values){
                string p=Path.Combine(root,e.path.Replace('/','\\'));
                if(!File.Exists(p)||new FileInfo(p).Length!=e.size||Fingerprint(p)!=e.sha256){Trace.WriteLine("Integrity mismatch "+e.path);Console.Error.WriteLine("Integrity mismatch "+e.path);return false;}
            }
            return true;
        }catch(Exception ex){Console.Error.WriteLine(ex.Message);return false;}
    }
    static bool Empty(string folder) { using(var it=Directory.EnumerateFileSystemEntries(folder).GetEnumerator()) return !it.MoveNext(); }
    static void PurgeOwned(string root,Dictionary<string,Entry> entries)
    {
        var directories=new HashSet<string>(Eq);
        foreach(var e in entries.Values)
        {
            string p=Path.Combine(root,e.path.Replace('/','\\'));
            if(!File.Exists(p))continue;
            NoLinks(p);
            if(new FileInfo(p).Length!=e.size || Fingerprint(p)!=e.sha256)continue;
            File.Delete(p);
            for (string d=Path.GetDirectoryName(p); d!=null && !Eq.Equals(d,root); d=Path.GetDirectoryName(d))directories.Add(d);
        }
        var list=new List<string>(directories);
        list.Sort((a,b)=>b.Length.CompareTo(a.Length));
        foreach(string d in list)if(Directory.Exists(d) && Empty(d))Directory.Delete(d);
        File.Delete(Path.Combine(root,Receipt));
        if(Empty(root))Directory.Delete(root);
    }

    static bool Shortcut(string file,string target,int mode)
    {
        if(!File.Exists(file) && mode!=1)return true;
        dynamic shell=Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
        try
        {
            dynamic link=shell.CreateShortcut(file);
            try
            {
                if(File.Exists(file) && (!Eq.Equals((string)link.TargetPath,target) || !String.IsNullOrEmpty((string)link.Arguments)))return false;
                if(mode==1)
                {
                    link.TargetPath=target;
                    link.WorkingDirectory=Path.GetDirectoryName(target);
                    link.IconLocation=target+",0";
                    link.Description="Threadmark";
                    link.Save();
                    Require(File.Exists(file),"Windows could not save a shortcut.");
                }
                if(mode==2 && File.Exists(file))File.Delete(file);
                return true;
            }
            finally { Marshal.FinalReleaseComObject(link); }
        }
        finally { Marshal.FinalReleaseComObject(shell); }
    }
    static IEnumerable<string> Links()
    {
        foreach(var id in new[]{Environment.SpecialFolder.DesktopDirectory,Environment.SpecialFolder.Programs})
        {
            string dir=Environment.GetFolderPath(id,Environment.SpecialFolderOption.Create);
            Require(!String.IsNullOrEmpty(dir),"The Windows shortcut folder is unavailable.");
            yield return Path.Combine(dir,"Threadmark.lnk");
        }
    }
    static string Alternate(string path) { return Path.Combine(Path.GetDirectoryName(path),"Threadmark (Oddworks).lnk"); }
    static void Register(string root)
    {
        string target=Path.Combine(root,Exe);
        var created=new List<string>();
        try
        {
            foreach(string path in Links())
            {
                string link=Shortcut(path,target,0)?path:Alternate(path);
                if(!File.Exists(link))created.Add(link);
                Require(Shortcut(link,target,1),"An unrelated shortcut is using this name.");
            }
            using(var k=Registry.CurrentUser.CreateSubKey(Key))
            {
                k.SetValue("InstallLocation",root);
                k.SetValue("DisplayName","Threadmark");
                k.SetValue("DisplayVersion",DisplayVersion);
                k.SetValue("Publisher","Oddworks");
                k.SetValue("DisplayIcon",target+",0");
                k.SetValue("UninstallString","\""+target+"\" --uninstall");
                k.SetValue("NoModify",1);
                k.SetValue("NoRepair",1);
                k.SetValue("InventoryHash",Fingerprint(Path.Combine(root,Receipt)));
            }
        }
        catch
        {
            foreach(string link in created)try{ Shortcut(link,target,2); }catch{}
            throw;
        }
    }
    static IDisposable Lock()
    {
        string dir=Path.Combine(Local,@"Oddworks\Threadmark");
        Directory.CreateDirectory(dir);
        return new FileStream(Path.Combine(dir,"install.lock"),FileMode.OpenOrCreate,FileAccess.ReadWrite,FileShare.None);
    }
    // The Python supervisor holds session open throughout startup, recording,
    // updates and shutdown. Keep a competing launch out until replacement ends.
    static IDisposable HoldSession()
    {
        string home=Environment.GetEnvironmentVariable("THREADMARK_HOME");
        if(String.IsNullOrEmpty(home))home=Environment.GetEnvironmentVariable("TURNNOTE_HOME");
        if(String.IsNullOrEmpty(home))home=Path.Combine(Local,"Threadmark-7.3-Preview");
        string file=Path.Combine(Path.GetFullPath(home),"session");
        try
        {
            // A first installation may not yet have a workspace. Never create,
            // truncate or write a session file on behalf of the installer.
            return new FileStream(file,FileMode.Open,FileAccess.Read,FileShare.None);
        }
        catch(FileNotFoundException){return null;}
        catch(DirectoryNotFoundException){return null;}
        catch(IOException){throw new InvalidDataException("Close Threadmark and wait for it to finish before continuing.");}
    }
    static void ConfirmRegistered(string root)
    {
        string target=Path.Combine(root,Exe);
        Require(Eq.Equals(root,Read("InstallLocation")) &&
                Eq.Equals(Read("UninstallString"),"\""+target+"\" --uninstall") &&
                Read("Publisher")=="Oddworks" && Read("DisplayName")=="Threadmark",
                "This folder is not the registered Threadmark installation. No files were changed.");
    }
    public static void Install(string setupExe,string destination,Action<string,int> progress)
    {
        if(progress==null)progress=delegate{};
        using(Lock())
        {
            string root=Location(destination), registered=Read("InstallLocation");
            Require(registered==null || Eq.Equals(root,registered) || !Directory.Exists(registered),
                    "Repair the installed copy first, or uninstall it before changing folders.");
            bool exists=Directory.Exists(root);
            Dictionary<string,Entry> old=null;
            if(exists && !Empty(root))
            {
                ConfirmRegistered(root);
                // An untrusted inventory cannot authorise even a single deletion.
                // Keep the whole tree beside its replacement if the receipt is lost.
                try { old=Existing(root); }
                catch(InvalidDataException) { old=null; }
                catch(IOException) { old=null; }
                catch(UnauthorizedAccessException) { old=null; }
                catch(ArgumentException) { old=null; }
                catch(InvalidOperationException) { old=null; }
            }
            string parent=Path.GetDirectoryName(root);
            Directory.CreateDirectory(parent);
            string stage=Path.Combine(parent,".tm-"+Guid.NewGuid().ToString("N").Substring(0,12)), backup=stage+"-previous";
            Require(!Directory.Exists(stage) && !Directory.Exists(backup),"Try installing again.");
            Directory.CreateDirectory(stage);
            bool moved=false,activated=false;
            try
            {
                Unpack(setupExe,stage,progress);
                progress("Creating shortcuts",95);
                using(exists?HoldSession():null)
                {
                    if(exists)
                    {
                        Directory.Move(root,backup);
                        moved=true;
                    }
                    Directory.Move(stage,root);
                    activated=true;
                    Register(root);
                }
            }
            catch
            {
                if(activated)Directory.Move(root,stage);
                if(moved)Directory.Move(backup,root);
                if(activated)
                {
                    if(old!=null)Register(root);
                    else if(registered==null)Registry.CurrentUser.DeleteSubKey(Key,false);
                }
                throw;
            }
            finally
            {
                try{if(Directory.Exists(stage))Directory.Delete(stage,true);}catch{}
            }
            if(moved)
            {
                // Only an initially empty directory can be removed without a receipt.
                try{if(old!=null)PurgeOwned(backup,old);else if(Empty(backup))Directory.Delete(backup);}catch{}
            }
            progress(Directory.Exists(backup)?"Previous files kept in "+backup:"Installation verified",100);
        }
    }
    public static void StartRemoval(string destination)
    {
        string root=Location(destination);
        ConfirmRegistered(root);
        Existing(root);
        string temp=Path.Combine(Path.GetTempPath(),"Oddworks-Threadmark-"+Guid.NewGuid().ToString("N")+".exe");
        string self=System.Reflection.Assembly.GetExecutingAssembly().Location;
        File.Copy(self,temp,false);
        using(Process.Start(new ProcessStartInfo(temp,"--remove-files \""+root+"\" "+Process.GetCurrentProcess().Id){
            UseShellExecute=false,WorkingDirectory=Path.GetTempPath(),CreateNoWindow=true})){}
    }
    public static void Remove(string destination)
    {
        using(Lock())
        {
            string root=Location(destination);
            ConfirmRegistered(root);
            var owned=Existing(root);
            string target=Path.Combine(root,Exe);
            using(HoldSession())
            {
                // Rename before deleting so an active launcher or locked installation
                // cannot leave the original path missing some of its executable files.
                string staged=Path.Combine(Path.GetDirectoryName(root),".tm-remove-"+Guid.NewGuid().ToString("N"));
                Directory.Move(root,staged);
                try
                {
                    // Reject linked paths and in-use files before removing anything.
                    foreach(var item in owned.Values)
                    {
                        string file=Path.Combine(staged,item.path.Replace('/','\\'));
                        if(!File.Exists(file))continue;
                        NoLinks(file);
                        using(var handle=File.Open(file,FileMode.Open,FileAccess.Read,FileShare.None)){}
                    }
                    PurgeOwned(staged,owned);
                }
                finally
                {
                    // Unrelated files remain exactly where the user left them.
                    if(Directory.Exists(staged))Directory.Move(staged,root);
                }
            }
            foreach(string p in Links())
            {
                Shortcut(p,target,2);
                Shortcut(Alternate(p),target,2);
            }
            Registry.CurrentUser.DeleteSubKey(Key,false);
        }
    }
}
