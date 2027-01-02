using System;
using System.IO;
using System.Text;
using System.Drawing;
using System.Windows.Forms;
using System.Runtime.InteropServices;

namespace ThreadmarkRecovery {
    // A one-time queue-pause tool. Never kill processes, touch the session
    // file's contents, modify project records, or inspect audio/transcripts.
    internal static class Store {
        const string Sqlite = "winsqlite3.dll";
        [DllImport(Sqlite, CallingConvention=CallingConvention.Cdecl)]
        static extern int sqlite3_open_v2(byte[] filename,out IntPtr db,int flags,IntPtr vfs);
        [DllImport(Sqlite, CallingConvention=CallingConvention.Cdecl)]
        static extern int sqlite3_prepare_v2(IntPtr db,byte[] query,int size,out IntPtr stmt,IntPtr tail);
        [DllImport(Sqlite, CallingConvention=CallingConvention.Cdecl)]
        static extern int sqlite3_step(IntPtr stmt);
        [DllImport(Sqlite, CallingConvention=CallingConvention.Cdecl)]
        static extern int sqlite3_column_int(IntPtr stmt,int i);
        [DllImport(Sqlite, CallingConvention=CallingConvention.Cdecl)]
        static extern int sqlite3_finalize(IntPtr stmt);
        [DllImport(Sqlite, CallingConvention=CallingConvention.Cdecl)]
        static extern int sqlite3_close(IntPtr db);
        [DllImport(Sqlite, CallingConvention=CallingConvention.Cdecl)]
        static extern int sqlite3_busy_timeout(IntPtr db,int ms);
        static byte[] Utf8(string value){return Encoding.UTF8.GetBytes(value+"\0");}

        internal sealed class Snapshot {
            internal int Working,Queued,Imports;
            internal bool Paused;
            internal string Lock;
            public override string ToString(){
                return "Workspace lock: "+Lock+"\r\nWorking jobs: "+Working+"\r\nWaiting jobs: "+Queued+
                    "\r\nUnfinished imports: "+Imports+"\r\nQueue paused: "+(Paused?"Yes":"No");
            }
        }
        // Refuse redirected/reparse-point or network paths. No user-supplied path
        // in the distributed GUI. Windows LocalAppData is the only workspace.
        internal static bool Plain(string path){
            try{
                if(String.IsNullOrEmpty(path)||!String.Equals(Path.GetFullPath(path),path,StringComparison.OrdinalIgnoreCase)
                    ||path.Length<4||path[1]!=':'||path[2]!='\\'||path.IndexOf(':',2)>=0||
                    new DriveInfo(path.Substring(0,3)).DriveType!=DriveType.Fixed)return false;
                var attributes=File.GetAttributes(path);
                if((attributes&(FileAttributes.ReparsePoint|FileAttributes.Directory))!=0)return false;
                for(var current=new DirectoryInfo(Path.GetDirectoryName(path));current!=null;current=current.Parent)
                    if((current.Attributes&FileAttributes.ReparsePoint)!=0)return false;
                return true;
            }catch{return false;}
        }
        static string Database(string home){
            string path=Path.Combine(home,"threadmark.sqlite3");
            if(!File.Exists(path))path=Path.Combine(home,"turnnote.sqlite3");
            if(!Plain(path))throw new InvalidOperationException("The local Threadmark database was not found or is redirected.");
            return path;
        }
        static int Count(IntPtr db,string sql){
            IntPtr stmt=IntPtr.Zero;
            try{
                if(sqlite3_prepare_v2(db,Utf8(sql),-1,out stmt,IntPtr.Zero)!=0||
                   sqlite3_step(stmt)!=100)throw new InvalidOperationException("The workspace could not be read. No changes were made.");
                return sqlite3_column_int(stmt,0);
            }finally{if(stmt!=IntPtr.Zero)sqlite3_finalize(stmt);}
        }
        static void Execute(IntPtr db,string sql){
            IntPtr stmt=IntPtr.Zero;
            try{
                if(sqlite3_prepare_v2(db,Utf8(sql),-1,out stmt,IntPtr.Zero)!=0||sqlite3_step(stmt)!=101)
                    throw new InvalidOperationException("The queue preference could not be updated. No changes were made.");
            }finally{if(stmt!=IntPtr.Zero)sqlite3_finalize(stmt);}
        }
        static string LockState(string home){
            string path=Path.Combine(home,"session");
            if(!File.Exists(path))return "No session file";
            if(!Plain(path))return "Unknown";
            try{
                using(var file=new FileStream(path,FileMode.Open,FileAccess.ReadWrite,FileShare.ReadWrite,1)){
                    try{file.Lock(0,1);}
                    catch(IOException){return "Held by a process";}
                    file.Unlock(0,1);
                    return "Released";
                }
            }catch{return "Unknown";}
        }
        static Snapshot Inspect(IntPtr db,string home){
            return new Snapshot {
                Working=Count(db,"SELECT COUNT(*) FROM work_queue WHERE state='working'"),
                Queued=Count(db,"SELECT COUNT(*) FROM work_queue WHERE state='queued'"),
                Imports=Count(db,"SELECT COUNT(*) FROM recording_imports"),
                Paused=Count(db,"SELECT COUNT(*) FROM preferences WHERE key='queue-paused' AND value='1'")!=0,
                Lock=LockState(home)
            };
        }
        static IntPtr Open(string home,int flags){
            IntPtr db=IntPtr.Zero;
            if(sqlite3_open_v2(Utf8(Database(home)),out db,flags,IntPtr.Zero)!=0){
                if(db!=IntPtr.Zero)sqlite3_close(db);
                throw new InvalidOperationException("Could not open the local Threadmark database.");
            }
            sqlite3_busy_timeout(db,1200);
            return db;
        }
        internal static Snapshot Inspect(string home){
            IntPtr db=Open(home,1);
            try{return Inspect(db,home);}finally{sqlite3_close(db);}
        }
        // This is exactly the existing queue-state preference action. It
        // pauses future queue claims, it does not cancel/modify current work.
        // SQLite arbitrates concurrent writers, including the old service.
        internal static Snapshot Pause(string home){
            IntPtr db=Open(home,2);
            bool transaction=false;
            try{
                Execute(db,"BEGIN IMMEDIATE");
                transaction=true;
                var current=Inspect(db,home);
                if(!current.Paused && (current.Working!=0||current.Queued!=0))
                    Execute(db,"INSERT OR REPLACE INTO preferences(key,value) VALUES('queue-paused','1')");
                var after=Inspect(db,home);
                if((current.Working!=0||current.Queued!=0)&&!after.Paused)
                    throw new InvalidOperationException("The pause could not be verified.");
                Execute(db,"COMMIT");
                transaction=false;
                return after;
            }finally{
                if(transaction)try{Execute(db,"ROLLBACK");}catch{}
                sqlite3_close(db);
            }
        }
    }
    internal static class Program {
        [STAThread]
        static void Main(){
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new RepairForm());
        }
    }
    internal sealed class RepairForm : Form {
        readonly string home=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"Threadmark-7.3-Preview");
        readonly Label details=new Label(), status=new Label();
        readonly Button pause=new Button(), refresh=new Button(), copy=new Button();
        Store.Snapshot snapshot;
        internal RepairForm(){
            Text="Threadmark · Safe recovery";
            StartPosition=FormStartPosition.CenterScreen;
            ClientSize=new Size(570,365);MinimumSize=new Size(585,400);
            Font=new Font("Segoe UI",10);BackColor=Color.FromArgb(27,30,36);ForeColor=Color.White;
            var title=new Label{Text="Recover an interrupted transcription",Font=new Font("Segoe UI",16,FontStyle.Bold),AutoSize=true,Location=new Point(24,23)};
            var description=new Label{Text="Pause the saved queue before reopening Threadmark. This will not cancel a live recording, delete files or change transcript data.",Location=new Point(24,65),Size=new Size(520,50)};
            details.Location=new Point(24,125);details.Size=new Size(520,114);details.Font=new Font("Consolas",10);details.ForeColor=Color.FromArgb(212,218,230);
            status.Location=new Point(24,243);status.Size=new Size(520,56);status.ForeColor=Color.FromArgb(199,190,255);
            pause.Text="Pause saved queue";pause.Location=new Point(24,315);pause.Size=new Size(200,33);pause.BackColor=Color.FromArgb(121,89,230);pause.ForeColor=Color.White;pause.FlatStyle=FlatStyle.Flat;
            refresh.Text="Refresh";refresh.Location=new Point(235,315);refresh.Size=new Size(100,33);
            copy.Text="Copy diagnostics";copy.Location=new Point(345,315);copy.Size=new Size(170,33);
            foreach(var b in new[]{refresh,copy}){b.FlatStyle=FlatStyle.Flat;b.BackColor=Color.FromArgb(49,52,61);b.ForeColor=Color.White;}
            Controls.AddRange(new Control[]{title,description,details,status,pause,refresh,copy});
            pause.Click+=delegate {
                if(MessageBox.Show("This only pauses future transcription jobs. Your saved audio and transcript stay intact. If a recording is active, finish it before restarting Windows. Pause the queue?","Confirm recovery",MessageBoxButtons.OKCancel,MessageBoxIcon.Question)!=DialogResult.OK)return;
                try{
                    snapshot=Store.Pause(home);ShowSnapshot();
                    status.Text=snapshot.Paused?"Queue paused. Save other work, restart Windows once, then launch Threadmark from Astropatch.":"There are no pending jobs to pause. Copy the diagnostics.";
                }catch(InvalidOperationException e){status.Text=e.Message;}
                catch(Exception){status.Text="The operation could not be completed. Close other windows and try Refresh.";}
            };
            refresh.Click+=delegate{LoadSnapshot();};
            copy.Click+=delegate{try{Clipboard.SetText("Threadmark recovery 1.0\r\n"+details.Text+"\r\n"+status.Text);status.Text="Diagnostic summary copied.";}catch(Exception){status.Text="Copy failed. You can screenshot these diagnostics.";}};
            Shown+=delegate{LoadSnapshot();};
        }
        void ShowSnapshot(){details.Text=snapshot.ToString();pause.Enabled=!snapshot.Paused&&(snapshot.Working!=0||snapshot.Queued!=0);}
        void LoadSnapshot(){
            try{snapshot=Store.Inspect(home);ShowSnapshot();
                status.Text=snapshot.Paused?"Queue is already paused. If the service remains unreachable, copy the diagnostics.":"Choose Pause saved queue if Threadmark is stuck on an imported file.";
            }catch(InvalidOperationException e){details.Text="Workspace not available.";status.Text=e.Message;pause.Enabled=false;}
            catch(Exception){details.Text="Workspace inspection failed.";status.Text="No changes were made. Copy these diagnostics.";pause.Enabled=false;}
        }
    }
}
