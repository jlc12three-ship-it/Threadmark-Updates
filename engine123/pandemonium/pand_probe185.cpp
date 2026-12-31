// Threadmark research adapter, MIT upstream runtime is pinned by CI.
// Windows x64 little-endian float32 input. No network, no stdout transcript.
#include "transcribe.h"
#include "transcribe/parakeet.h"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iostream>
#include <iomanip>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>
extern "C" TRANSCRIBE_API transcribe_status threadmark_select_targets(transcribe_session*,const float*,int,int,const int*,int);
extern "C" TRANSCRIBE_API transcribe_status threadmark_ctc_recall_reset(transcribe_session*,int);
extern "C" TRANSCRIBE_API int threadmark_ctc_alt_count(transcribe_session*,int,int);
extern "C" TRANSCRIBE_API transcribe_status threadmark_ctc_alt_word(transcribe_session*,int,int,int,const char**,int64_t*,int64_t*,int*,float*,double*);
static constexpr uint32_t SR=16000,HOP=1280;
template<class T> T get(std::istream& f){T x{};if(!f.read(reinterpret_cast<char*>(&x),sizeof(x)))throw std::runtime_error("truncated plan");return x;}
static void ok(transcribe_status s,const char* what){if(s!=TRANSCRIBE_OK)throw std::runtime_error(std::string(what)+": "+transcribe_status_string(s));}
static std::vector<float> pcm(const char* path){
 std::ifstream f(path,std::ios::binary|std::ios::ate);const auto n=static_cast<std::streamoff>(f.tellg());
 if(n<=0||n>std::streamoff(180*SR*4)||n%4)throw std::runtime_error("invalid PCM length");
 std::vector<float> a(static_cast<size_t>(n)/4);f.seekg(0);if(!f.read(reinterpret_cast<char*>(a.data()),n))throw std::runtime_error("PCM read failed");
 if(std::any_of(a.begin(),a.end(),[](float x){return !std::isfinite(x)||std::abs(x)>1.01f;}))throw std::runtime_error("invalid PCM");return a;
}
using Clock=std::chrono::steady_clock;
struct Deadline { Clock::time_point start; double limit_ms; };
static double elapsed(const Deadline& d){return std::chrono::duration<double,std::milli>(Clock::now()-d.start).count();}
static bool abort_at_deadline(void* ptr){const auto& d=*static_cast<Deadline*>(ptr);return d.limit_ms>0&&elapsed(d)>=d.limit_ms;}
using Session=std::unique_ptr<transcribe_session,decltype(&transcribe_session_free)>;
static Session open_model(const char* path){
 transcribe_model_load_params mp;transcribe_model_load_params_init(&mp);mp.backend=TRANSCRIBE_BACKEND_CPU;
 transcribe_session_params sp;transcribe_session_params_init(&sp);sp.n_threads=4;
 transcribe_session* raw=nullptr;ok(transcribe_open(path,&mp,&sp,&raw),"load checkpoint");
 return Session(raw,&transcribe_session_free);
}
static double limit(const std::string& value){
 size_t n=0;double x=std::stod(value,&n);
 if(n!=value.size()||!std::isfinite(x)||x<0.||x>600000.)throw std::runtime_error("invalid deadline");
 return x;
}
static bool decode_one(transcribe_session* session,const char* pcm_path,const char* plan_path,const char* out_path,Deadline& deadline){
  auto audio=pcm(pcm_path);std::ifstream f(plan_path,std::ios::binary);
  if(get<uint32_t>(f)!=0x1730a51u)throw std::runtime_error("invalid plan magic");
  uint32_t n=get<uint32_t>(f);if(n==0||n>32)throw std::runtime_error("invalid windows count");
  transcribe_set_abort_callback(session,abort_at_deadline,&deadline);
  struct ResetCallback{transcribe_session* s;~ResetCallback(){transcribe_set_abort_callback(s,nullptr,nullptr);}} callback{session};
  std::ofstream out(out_path,std::ios::binary|std::ios::trunc);if(!out)throw std::runtime_error("output open");
  transcribe_run_params par;transcribe_run_params_init(&par);par.timestamps=TRANSCRIBE_TIMESTAMPS_TOKEN;
  uint64_t budget=0;std::vector<std::pair<uint32_t,uint32_t>> seen;double rtf=.30;bool stopped=false;
  for(uint32_t i=0;i<n;++i){
   uint32_t l=get<uint32_t>(f),r=get<uint32_t>(f),rows=get<uint32_t>(f),frames=get<uint32_t>(f);
   if(r<=l||r>audio.size()||r-l>18*SR||rows<2||rows>8||frames!=(r-l+HOP-1)/HOP)throw std::runtime_error("invalid window");
   if(std::any_of(seen.begin(),seen.end(),[&](const auto& q){return std::min(r,q.second)>std::max(l,q.first);}))throw std::runtime_error("overlapping windows");
   seen.emplace_back(l,r);
   std::vector<uint32_t> ids(rows);for(auto& a:ids){a=get<uint32_t>(f);if(a>=64)throw std::runtime_error("invalid speaker id");}
   if(std::adjacent_find(ids.begin(),ids.end(),std::greater_equal<uint32_t>())!=ids.end())throw std::runtime_error("unordered speakers");
   std::vector<float> mask(size_t(rows)*frames);
   for(auto& x:mask){x=get<float>(f);if(!std::isfinite(x)||x<0.f||x>1.f)throw std::runtime_error("invalid speaker posterior");}
   const uint32_t target_mask=get<uint32_t>(f);
   if(!target_mask||target_mask>=(1u<<rows))throw std::runtime_error("invalid target selection");
   std::vector<int> targets;
   for(uint32_t s=0;s<rows;++s)if(target_mask&(1u<<s))targets.push_back(int(s));
   const uint32_t n_targets=static_cast<uint32_t>(targets.size());
   budget+=uint64_t(r-l)*n_targets;if(budget>audio.size()*0.501)throw std::runtime_error("speaker budget exceeded");
   const double weighted=double(r-l)*n_targets/SR;
   if(stopped||(deadline.limit_ms>0&&elapsed(deadline)+std::max(.12,rtf)*weighted*1150.>deadline.limit_ms))continue;
   const auto decode_start=Clock::now();
   if(n_targets==rows)ok(transcribe_parakeet_set_speaker_activity(session,mask.data(),int(rows),int(frames)),"full speaker conditioning");
   else ok(threadmark_select_targets(session,mask.data(),int(rows),int(frames),targets.data(),int(n_targets)),"selected speaker conditioning");
   std::vector<const float*> ptr(n_targets,audio.data()+l);std::vector<int> sizes(n_targets,int(r-l));
   ok(threadmark_ctc_recall_reset(session,int(n_targets)),"alternate word table");
   auto status=transcribe_run_batch(session,ptr.data(),sizes.data(),int(n_targets),&par);
   if(status==TRANSCRIBE_ERR_ABORTED&&abort_at_deadline(&deadline)){stopped=true;continue;}
   ok(status,"joint decoder");
   const double decode_ms=std::chrono::duration<double,std::milli>(Clock::now()-decode_start).count();
   rtf=.5*rtf+.5*decode_ms/(1000.*weighted);
   out<<"D\t"<<i<<'\t'<<std::setprecision(9)<<decode_ms<<'\n';
   if(transcribe_batch_n_results(session)!=int(n_targets))throw std::runtime_error("incomplete speakers");
   for(uint32_t s=0;s<n_targets;++s){
    ok(transcribe_batch_status(session,int(s)),"speaker result");
    const int nw=transcribe_batch_n_words(session,int(s));const char* full=transcribe_batch_full_text(session,int(s));
    if(nw<0||nw>4000)throw std::runtime_error("word count bound");
    if(nw==0&&full&&std::string(full).find_first_not_of(" \t\r\n")!=std::string::npos)throw std::runtime_error("missing native word timestamps");
    for(int j=0;j<nw;++j){
     transcribe_word w;transcribe_word_init(&w);ok(transcribe_batch_get_word(session,int(s),j,&w),"word timestamp");
     if(!w.text||w.t0_ms<0||w.t1_ms<w.t0_ms||w.t1_ms>int64_t(r-l)*1000/SR+80)throw std::runtime_error("invalid word clock");
     std::string t(w.text);if(t.size()>4096||t.find_first_of("\r\n\t")!=std::string::npos)throw std::runtime_error("invalid word record");
     // Tail alignment can cross the input's last fractional encoder frame.
     // Do not fabricate or rescale timestamps; discard beyond actual audio.
     if(w.t1_ms>int64_t(r-l)*1000/SR)continue;
     // Native CTC token probability, only where the upstream result
     // exposes an exact word-token association. No synthesized confidence.
     int nc=0;double minp=1.,sum=0.;const int nt=transcribe_batch_n_tokens(session,int(s));
     if(w.first_token>=0&&w.n_tokens>0&&w.n_tokens<=64&&w.first_token<=nt-w.n_tokens){
      for(int k=w.first_token;k<w.first_token+w.n_tokens;++k){
       transcribe_token token;transcribe_token_init(&token);
       ok(transcribe_batch_get_token(session,int(s),k,&token),"token confidence");
       if(!token.text||token.word_index!=j||!std::isfinite(token.p)||token.p<0.f||token.p>1.f){nc=0;break;}
       minp=std::min(minp,double(token.p));sum+=token.p;++nc;
      }
     }
     if(nc!=w.n_tokens)nc=0;
     out<<i<<'\t'<<ids[targets[s]]<<'\t'<<w.t0_ms<<'\t'<<w.t1_ms<<'\t'<<nc<<'\t'<<std::setprecision(9)<<(nc?minp:0.)<<'\t'<<(nc?sum/nc:0.)<<'\t'<<t<<'\n';
    }
    for(int k=0;k<2;++k){
     const int count=threadmark_ctc_alt_count(session,int(s),k);
     if(count<0||count>4000)throw std::runtime_error("alternate count");
     for(int j=0;j<count;++j){
      const char* str=nullptr;int64_t a=0,b=0;int n=0;float minp=0.f;double mean=0.;
      ok(threadmark_ctc_alt_word(session,int(s),k,j,&str,&a,&b,&n,&minp,&mean),"alternate word");
      if(!str||a<0||b<a||b>int64_t(r-l)*1000/SR+80||n<1||n>64||!std::isfinite(minp)||!std::isfinite(mean)||minp<0.f||mean>1.000001||minp>mean+.000001)throw std::runtime_error("alternate timing or confidence");
      std::string t(str);if(t.size()>4096||t.find_first_of("\r\n\t")!=std::string::npos)throw std::runtime_error("invalid alternate record");
      if(b>int64_t(r-l)*1000/SR)continue;
      out<<"A\t"<<k<<'\t'<<i<<'\t'<<ids[targets[s]]<<'\t'<<a<<'\t'<<b<<'\t'<<n<<'\t'<<std::setprecision(9)<<minp<<'\t'<<std::min(1.,std::max(double(minp),mean))<<'\t'<<t<<'\n';
     }
    }
   }
  }
  if(f.peek()!=EOF||!out)throw std::runtime_error("plan or output failure");
  out.close();if(!out)throw std::runtime_error("output close failed");
  return stopped;
}
static std::vector<std::string> request(const std::string& line){
 if(line.size()>16000)throw std::runtime_error("worker request too large");
 std::vector<std::string> vals;size_t a=0;
 for(size_t i=0;i<=line.size();++i)if(i==line.size()||line[i]=='\t'){
     if(i==a)throw std::runtime_error("empty worker field");vals.push_back(line.substr(a,i-a));a=i+1;
 }
 if(vals.size()!=4)throw std::runtime_error("worker request field count");
 return vals;
}
int main(int argc,char**argv){
 try{
  if(argc==3&&std::string(argv[1])=="--worker"){
   auto session=open_model(argv[2]);std::cout<<"READY\n"<<std::flush;
   std::string line;
   while(std::getline(std::cin,line)){
    if(!line.empty()&&line.back()=='\r')line.pop_back();
    if(line=="QUIT")return 0;
    auto v=request(line);Deadline d{Clock::now(),limit(v[3])};
    bool aborted=decode_one(session.get(),v[0].c_str(),v[1].c_str(),v[2].c_str(),d);
    // Never retain potentially interrupted model state. The parent can
    // start a clean worker on the next actual recording if needed.
    std::cout<<(aborted?"RESET\n":"DONE\n")<<std::flush;
    if(aborted)return 0;
   }
   return 0;
  }
  if(argc!=6)throw std::runtime_error("usage: pand_probe MODEL PCM PLAN OUTPUT DEADLINE_MS");
  Deadline d{Clock::now(),limit(argv[5])};auto session=open_model(argv[1]);
  decode_one(session.get(),argv[2],argv[3],argv[4],d);return 0;
 }catch(const std::exception& e){std::cerr<<"WARM185_ERROR "<<e.what()<<'\n';return 1;}
}
