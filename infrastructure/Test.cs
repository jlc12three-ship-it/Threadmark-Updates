using System;
using System.IO;
using System.Threading;
using System.Drawing;
using System.Windows.Forms;
using System.Diagnostics;
using Microsoft.Win32;
[assembly: System.Runtime.Versioning.TargetFramework(".NETFramework,Version=v4.8")]
class Test {
    [STAThread] static void Main(string[] args) {
        string root=args[1];
        if(args[0]=="view"){
            Application.EnableVisualStyles();
            foreach(bool setup in new[]{true,false})using(Shell form=new Shell(setup)){
                form.Show();form.ShowStage("11.0.0","11.0.1","Checking for updates","Checking the signed release channel.",root,58);
                Application.DoEvents();
                using(Bitmap b=new Bitmap(form.Width,form.Height)){
                    form.DrawToBitmap(b,form.ClientRectangle);
                    b.Save(setup?"installer.png":"launcher.png");
                }
                if(!form.Primary.Visible||form.Check.Visible==setup||form.Browse.Visible!=setup)throw new Exception("buttons");
                foreach(Control c in form.Controls){
                    if(c.Visible&&!form.ClientRectangle.Contains(c.Bounds))throw new Exception("outside "+c.Text);
                    foreach(Control d in form.Controls)
                        if(c.Visible&&d.Visible&&d!=c&&c.Bounds.IntersectsWith(d.Bounds))throw new Exception("overlap "+c.Text+" "+d.Text);
                }
                form.Close();
            }
        }else if(args[0]=="install"){
            SetupCore.Install(args[2],root,delegate(string s,int p){ if(p%25==0)Console.WriteLine(p+" "+s);});
            if(!SetupCore.Intact(root))throw new Exception("integrity");
            foreach(var f in new[]{Environment.SpecialFolder.DesktopDirectory,Environment.SpecialFolder.Programs}){
                string link=Path.Combine(Environment.GetFolderPath(f),"Threadmark.lnk");
                dynamic shell=Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
                if(!File.Exists(link)||!String.Equals((string)shell.CreateShortcut(link).TargetPath,Path.Combine(root,"Threadmark.exe"),StringComparison.OrdinalIgnoreCase))
                    throw new Exception("shortcut mismatch");
            }
        }else if(args[0]=="remove"){
            SetupCore.Remove(root);
            if(File.Exists(Path.Combine(root,"Threadmark.exe")))throw new Exception("launcher not removed");
        }
    }
}