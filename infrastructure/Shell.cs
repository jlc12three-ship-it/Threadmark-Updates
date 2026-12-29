using System;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Windows.Forms;

public class Shell : Form
{
    public Button Primary, Browse, Check, Logs, Restore, Repair;
    readonly Color ink = Color.FromArgb(248,247,239), muted = Color.FromArgb(188,189,179),
        gold = Color.FromArgb(246,194,108), line = Color.FromArgb(61,62,56);
    readonly float ratio;
    readonly Label versions, statusText, explanation, folder;
    readonly ToolTip tips = new ToolTip();
    readonly Timer pulse = new Timer();
    readonly Bitmap poster;
    int percent, tick;
    bool dragging;
    Point dragOrigin;

    int P(int x) { return (int)Math.Round(x*ratio); }
    Rectangle AreaAt(int x,int y,int w,int h)
    {
        return new Rectangle(P(x),P(y),P(x+w)-P(x),P(y+h)-P(y));
    }
    Font Face(int n, bool bold)
    {
        return new Font("Segoe UI",n*ratio,bold?FontStyle.Bold:FontStyle.Regular,GraphicsUnit.Pixel);
    }
    Label Caption(string s,int x,int y,int w,int h,int size,Color color,bool bold)
    {
        Label l = new Label();
        l.Bounds=AreaAt(x,y,w,h); l.UseMnemonic=false; l.TextAlign=ContentAlignment.MiddleLeft;
        l.Font=Face(size,bold); l.Text=s; l.ForeColor=color; l.AutoEllipsis=true;
        Controls.Add(l);
        return l;
    }
    Button ActionButton(string s,int x,int y,int w,int h,bool primary)
    {
        Button b = new Button();
        b.Bounds=AreaAt(x,y,w,h); b.Text=s; b.AccessibleName=s; b.Cursor=Cursors.Hand;
        b.Font=Face(15,true); b.FlatStyle=FlatStyle.Flat;
        b.FlatAppearance.BorderSize=primary?0:1; b.FlatAppearance.BorderColor=line;
        b.BackColor=primary?gold:Color.FromArgb(32,33,29);
        b.ForeColor=primary?Color.FromArgb(23,23,16):ink;
        b.FlatAppearance.MouseOverBackColor=primary?Color.FromArgb(255,220,138):Color.FromArgb(55,56,50);
        b.FlatAppearance.MouseDownBackColor=primary?Color.FromArgb(224,162,82):Color.FromArgb(63,64,58);
        b.Enter+=delegate { b.FlatAppearance.BorderColor=gold; };
        b.Leave+=delegate { b.FlatAppearance.BorderColor=line; };
        Controls.Add(b); return b;
    }

    public Shell(bool setup)
    {
        Text=setup?"Threadmark Setup":"Threadmark";
        AutoScaleMode=AutoScaleMode.None;
        FormBorderStyle=FormBorderStyle.None; StartPosition=FormStartPosition.CenterScreen;
        BackColor=Color.FromArgb(21,22,19); ForeColor=ink; DoubleBuffered=true;
        Rectangle wa=Screen.FromPoint(System.Windows.Forms.Cursor.Position).WorkingArea;
        using(Graphics g=CreateGraphics())
            ratio=Math.Max(.5f,Math.Min(g.DpiX/96f,Math.Min((wa.Width-16)/880f,(wa.Height-16)/560f)));
        ClientSize=new Size(P(880),P(560));
        poster=Art();
        Caption(setup?"WINDOWS SETUP     /     ODDWORKS":"DESKTOP LAUNCHER     /     ODDWORKS",
                390,15,380,24,12,muted,true);
        Caption(setup?"Install Threadmark":"Launch Threadmark",390,57,452,48,31,ink,true);
        versions=Caption("",390,106,452,27,15,muted,false);
        Caption("C U R R E N T    O P E R A T I O N",390,153,452,22,12,gold,true);
        statusText=Caption("Ready",390,177,452,36,20,ink,true);
        explanation=Caption("",390,234,452,60,14,muted,false);
        Caption(setup?"I N S T A L L    F O L D E R":"A P P L I C A T I O N    F O L D E R",
                390,302,452,21,12,gold,true);
        folder=Caption("",390,330,setup?326:452,38,15,ink,false);
        Primary=ActionButton(setup?"Install":"Launch",390,483,452,48,true);
        Browse=ActionButton("Change",730,330,112,38,false);
        Check=ActionButton("Check for updates",390,390,164,40,false);
        Logs=ActionButton(setup?"Open logs":"Logs",setup?714:564,390,setup?128:70,40,false);
        Repair=ActionButton("Repair",644,390,89,40,false);
        Restore=ActionButton("Restore",743,390,99,40,false);
        Browse.Visible=setup; Check.Visible=Repair.Visible=Restore.Visible=!setup;
        if(setup) Caption("Desktop and Start menu shortcuts",390,390,312,40,14,muted,false);
        Caption(setup?"Installs for your Windows account.":"Updates are checked automatically on launch.",
                390,437,452,27,14,muted,false);
        Button minimize=ActionButton("\u2013",788,9,36,32,false);
        Button close=ActionButton("\u00d7",832,9,36,32,false);
        minimize.AccessibleName="Minimise"; close.AccessibleName="Close";
        close.BackColor=minimize.BackColor=BackColor;
        close.FlatAppearance.BorderSize=minimize.FlatAppearance.BorderSize=0;
        minimize.Click+=delegate { WindowState=FormWindowState.Minimized; };
        close.Click+=delegate { Close(); };
        AcceptButton=Primary;
        tips.SetToolTip(Restore,"Restore the previous working release");
        tips.SetToolTip(Repair,"Check and repair application files");
        pulse.Interval=35;
        pulse.Tick+=delegate { tick=(tick+6)%565; Invalidate(AreaAt(390,222,452,4)); };
    }

    public string Destination
    {
        get { return folder.Text; }
        set { folder.Text=value??""; tips.SetToolTip(folder,folder.Text); }
    }
    public void ShowStage(string installed,string target,string status,string detail,string destination,int percent)
    {
        if(IsDisposed||Disposing) return;
        if(InvokeRequired)
        {
            try { BeginInvoke((MethodInvoker)delegate { ShowStage(installed,target,status,detail,destination,percent); }); }
            catch(InvalidOperationException) { }
            return;
        }
        versions.Text="Installed  "+(String.IsNullOrWhiteSpace(installed)?"\u2014":installed)+
                      "      /      Target  "+(String.IsNullOrWhiteSpace(target)?"\u2014":target);
        statusText.Text=status??""; explanation.Text=detail??"";
        if(destination!=null) Destination=destination;
        this.percent=Math.Max(-1,Math.Min(100,percent));
        pulse.Enabled=this.percent<0;
        Invalidate(AreaAt(390,222,452,4));
    }

    Bitmap Art()
    {
        Bitmap image=new Bitmap(P(352),P(560));
        using(Graphics g=Graphics.FromImage(image))
        {
            g.ScaleTransform(ratio,ratio); g.SmoothingMode=SmoothingMode.AntiAlias;
            g.TextRenderingHint=System.Drawing.Text.TextRenderingHint.AntiAliasGridFit;
            using(var fill=new LinearGradientBrush(new Rectangle(0,0,352,560),
                Color.FromArgb(16,21,24),Color.FromArgb(34,28,23),75f)) g.FillRectangle(fill,0,0,352,560);
            for(int i=0;i<80;i++)
            {
                int r=256-i*3;
                using(var glow=new SolidBrush(Color.FromArgb(3,244,147,46)))
                    g.FillEllipse(glow,193-r,277-r*.68f,2*r,r*1.36f);
            }
            Random noise=new Random(76);
            using(var dust=new SolidBrush(Color.FromArgb(35,252,212,155)))
                for(int i=0;i<2100;i++) g.FillRectangle(dust,noise.Next(352),noise.Next(560),.8f,.8f);
            PointF[] path=new PointF[353];
            for(int j=0;j<76;j++)
            {
                double t=j/75.0;
                for(int x=0;x<=352;x++)
                {
                    double d=(x-183)/131.0,env=Math.Exp(-d*d);
                    double y=276+27*Math.Sin(.016*x+3*t)+env*(104*Math.Sin(x*.048+2.65*t)+
                        41*Math.Cos(.094*x-1.7*t)+45*(t-.5));
                    path[x]=new PointF(x,(float)y);
                }
                using(var wire=new Pen(Color.FromArgb(j%15==0?185:69,255,152+(int)(t*80),85+(int)(t*78)),j%15==0?1.1f:.57f))
                    g.DrawLines(wire,path);
            }
            using(var amber=new SolidBrush(gold))
            using(var white=new SolidBrush(ink))
            using(var title=FaceAt(19,true))
            using(var small=FaceAt(14,true))
            using(var subtitle=FaceAt(19,false))
            {
                int[] lengths={10,22,32,18,8};
                for(int i=0;i<5;i++) g.FillRectangle(amber,30+5*i,47-lengths[i]/2,3,lengths[i]);
                g.DrawString("T H R E A D M A R K",title,white,64,34);
                g.DrawString("O D D W O R K S    /    A U D I O",small,amber,28,477);
                g.DrawString("Local transcription",subtitle,white,28,503);
            }
        }
        return image;
    }
    static Font FaceAt(int n,bool bold)
    {
        return new Font("Segoe UI",n,bold?FontStyle.Bold:FontStyle.Regular,GraphicsUnit.Pixel);
    }
    protected override void OnPaint(PaintEventArgs e)
    {
        base.OnPaint(e);
        if(poster!=null) e.Graphics.DrawImageUnscaled(poster,0,0);
        Rectangle bar=AreaAt(390,222,452,4);
        using(var track=new SolidBrush(line)) e.Graphics.FillRectangle(track,bar);
        int start=percent<0?Math.Max(0,tick-113):0;
        int end=percent<0?Math.Min(452,tick):452*percent/100;
        using(var accent=new SolidBrush(gold)) if(end>start) e.Graphics.FillRectangle(accent,AreaAt(390+start,222,end-start,4));
    }
    protected override void OnMouseDown(MouseEventArgs e)
    {
        base.OnMouseDown(e);
        if(e.Button!=MouseButtons.Left || (e.X>P(352)&&e.Y>P(48))) return;
        dragging=true; Capture=true; dragOrigin=e.Location;
    }
    protected override void OnMouseMove(MouseEventArgs e)
    {
        base.OnMouseMove(e);
        if(dragging && e.Button==MouseButtons.Left)
            Location=new Point(Left+e.X-dragOrigin.X,Top+e.Y-dragOrigin.Y);
    }
    protected override void OnMouseUp(MouseEventArgs e)
    {
        dragging=false; Capture=false; base.OnMouseUp(e);
    }
    protected override void Dispose(bool disposing)
    {
        if(disposing) { pulse.Dispose(); tips.Dispose(); if(poster!=null) poster.Dispose(); }
        base.Dispose(disposing);
    }
}
