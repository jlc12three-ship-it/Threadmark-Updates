using System;
using System.IO;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using ThreadmarkRecovery;

internal static class Tests {
    [DllImport("winsqlite3.dll",CallingConvention=CallingConvention.Cdecl)]
    static extern int sqlite3_open_v2(byte[] file,out IntPtr db,int flags,IntPtr vfs);
    [DllImport("winsqlite3.dll",CallingConvention=CallingConvention.Cdecl)]
    static extern int sqlite3_exec(IntPtr db,byte[] sql,IntPtr cb,IntPtr arg,IntPtr error);
    [DllImport("winsqlite3.dll",CallingConvention=CallingConvention.Cdecl)]
    static extern int sqlite3_close(IntPtr db);
    static byte[] Bytes(string text){return Encoding.UTF8.GetBytes(text+"\0");}
    static void Check(bool pass,string description){if(!pass)throw new Exception(description);Console.WriteLine("PASS "+description);}
    static void Execute(string home,string sql){
        IntPtr db;
        Check(sqlite3_open_v2(Bytes(Path.Combine(home,"threadmark.sqlite3")),out db,6,IntPtr.Zero)==0,"open isolated database");
        try{Check(sqlite3_exec(db,Bytes(sql),IntPtr.Zero,IntPtr.Zero,IntPtr.Zero)==0,"fixture SQL");}
        finally{sqlite3_close(db);}
    }
    static int Main(string[] args){
        if(Environment.GetEnvironmentVariable("GITHUB_ACTIONS")!="true"||Environment.GetEnvironmentVariable("RUNNER_ENVIRONMENT")!="github-hosted")return 2;
        if(args.Length==2&&args[0]=="--hold"){
            using(var f=new FileStream(Path.Combine(args[1],"session"),FileMode.Open,FileAccess.ReadWrite,FileShare.ReadWrite)){
                f.Lock(0,1);Console.WriteLine("held");Console.ReadLine();f.Unlock(0,1);
            }
            return 0;
        }
        string home=Path.Combine(Path.GetTempPath(),"Threadmark-rescue-fixture-"+Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(home);
        try{
            string source=Path.Combine(home,"original.mp4");File.WriteAllBytes(source,new byte[]{10,20,30,40});
            File.WriteAllText(Path.Combine(home,"session")," old-session-test");
            Execute(home,"CREATE TABLE preferences(key TEXT PRIMARY KEY,value TEXT); CREATE TABLE work_queue(project TEXT,state TEXT); CREATE TABLE recording_imports(project TEXT); CREATE TABLE projects(id TEXT,body TEXT); INSERT INTO projects VALUES('fixture','original transcript'); INSERT INTO preferences VALUES('other','unchanged');");
            var initial=Store.Pause(home);Check(!initial.Paused&&initial.Working==0&&initial.Queued==0,"no work means no pause mutation");
            Execute(home,"INSERT INTO work_queue VALUES('fixture','working'); INSERT INTO work_queue VALUES('next','queued'); CREATE TRIGGER preserve_project BEFORE UPDATE ON projects BEGIN SELECT RAISE(ABORT,'protected'); END; CREATE TRIGGER preserve_queue BEFORE UPDATE ON work_queue BEGIN SELECT RAISE(ABORT,'protected'); END;");
            using(var owner=Process.Start(new ProcessStartInfo(typeof(Tests).Assembly.Location,"--hold \""+home+"\""){
                UseShellExecute=false,RedirectStandardInput=true,RedirectStandardOutput=true,CreateNoWindow=true
            })){
                try{
                    Check(owner.StandardOutput.ReadLine()=="held","independent process holds actual byte lock");
                    var before=Store.Inspect(home);Check(before.Lock=="Held by a process"&&!before.Paused&&before.Working==1&&before.Queued==1,"locked workspace and saved queue detected without content access");
                    var after=Store.Pause(home);Check(after.Paused&&after.Working==1&&after.Queued==1&&!owner.HasExited,"only future queue claims paused while owner remains intact");
                    Check(Store.Pause(home).Paused,"repeated recovery is idempotent");
                    Check(File.ReadAllBytes(source)[2]==30&&File.ReadAllBytes(source).Length==4 ,"original recording untouched while session is held");
                    owner.StandardInput.WriteLine("release");
                    Check(owner.WaitForExit(5000)&&owner.ExitCode==0,"lock owner closed normally");
                }finally{if(!owner.HasExited){owner.StandardInput.Close();owner.WaitForExit(5000);}}
            }
            Check(Store.Inspect(home).Lock=="Released"&&Store.Inspect(home).Paused&&File.ReadAllText(Path.Combine(home,"session"))==" old-session-test","pause persists and session contents remain untouched after lock release");
            // Real SQLite verifies all non-pause rows; trigger rejects anything else.
            Execute(home,"CREATE TEMP TABLE assertion(value INTEGER CHECK(value=1)); INSERT INTO assertion SELECT COUNT(*) FROM projects WHERE body='original transcript'; INSERT INTO assertion SELECT COUNT(*) FROM preferences WHERE key='other' AND value='unchanged'; INSERT INTO assertion SELECT COUNT(*) FROM work_queue WHERE project='fixture' AND state='working';");
            Check(Store.Pause(home).Paused,"repeat pause does not update project or queue rows");
            return 0;
        }catch(Exception e){Console.Error.WriteLine(e);return 1;}
        finally{Directory.Delete(home,true);}
    }
}
