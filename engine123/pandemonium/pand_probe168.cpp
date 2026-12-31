// Threadmark research adapter, MIT upstream runtime is pinned by CI.
// Windows x64 little-endian float32 input. No network, no stdout transcript.
#include "transcribe.h"
#include "transcribe/parakeet.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iostream>
#include <iomanip>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
static constexpr uint32_t SR=16000,HOP=1280;
template<class T> T get(std::istream& f){T x{};if(!f.read(reinterpret_cast<char*>(&x),sizeof(x)))throw std::runtime_error("truncated plan");return x;}
static void ok(transcribe_status s,const char* what){if(s!=TRANSCRIBE_OK)throw std::runtime_error(std::string(what)+": "+transcribe_status_string(s));}
static std::vector<float> pcm(const char* path){
 std::ifstream f(path,std::ios::binary|std::ios::ate);const auto n=static_cast<std::streamoff>(f.tellg());
 if(n<=0||n>std::streamoff(180*SR*4)||n%4)throw std::runtime_error("invalid PCM length");
 std::vector<float> a(static_cast<size_t>(n)/4);f.seekg(0);if(!f.read(reinterpret_cast<char*>(a.data()),n))throw std::runtime_error("PCM read failed");
 if(std::any_of(a.begin(),a.end(),[](float x){return !std::isfinite(x)||std::abs(x)>1.01f;}))throw std::runtime_error("invalid PCM");return a;
}
int main(int argc,char**argv){
 try{
  if(argc!=5)throw std::runtime_error("usage: pand_probe MODEL PCM PLAN OUTPUT");
  auto audio=pcm(argv[2]);std::ifstream f(argv[3],std::ios::binary);
  if(get<uint32_t>(f)!=0x1590a51u)throw std::runtime_error("invalid plan magic");
  uint32_t n=get<uint32_t>(f);if(n==0||n>32)throw std::runtime_error("invalid windows count");
  transcribe_model_load_params mp;transcribe_model_load_params_init(&mp);mp.backend=TRANSCRIBE_BACKEND_CPU;
  transcribe_session_params sp;transcribe_session_params_init(&sp);sp.n_threads=4;
  transcribe_session* raw=nullptr;ok(transcribe_open(argv[1],&mp,&sp,&raw),"load checkpoint");
  std::unique_ptr<transcribe_session,decltype(&transcribe_session_free)> session(raw,&transcribe_session_free);
  std::ofstream out(argv[4],std::ios::binary|std::ios::trunc);if(!out)throw std::runtime_error("output open");
  transcribe_run_params par;transcribe_run_params_init(&par);par.timestamps=TRANSCRIBE_TIMESTAMPS_WORD;
  uint64_t budget=0;uint32_t previous=0;
  for(uint32_t i=0;i<n;++i){
   uint32_t l=get<uint32_t>(f),r=get<uint32_t>(f),rows=get<uint32_t>(f),frames=get<uint32_t>(f);
   if(l<previous||r<=l||r>audio.size()||r-l>18*SR||rows<2||rows>8||frames!=(r-l+HOP-1)/HOP)throw std::runtime_error("invalid window");
   previous=r;budget+=uint64_t(r-l)*rows;if(budget>audio.size()*0.26)throw std::runtime_error("speaker budget exceeded");
   std::vector<uint32_t> ids(rows);for(auto& a:ids){a=get<uint32_t>(f);if(a>=64)throw std::runtime_error("invalid speaker id");}
   if(std::adjacent_find(ids.begin(),ids.end(),std::greater_equal<uint32_t>())!=ids.end())throw std::runtime_error("unordered speakers");
   std::vector<float> mask(size_t(rows)*frames);
   for(auto& x:mask){x=get<float>(f);if(!std::isfinite(x)||x<0.f||x>1.f)throw std::runtime_error("invalid speaker posterior");}
   ok(transcribe_parakeet_set_speaker_activity(session.get(),mask.data(),int(rows),int(frames)),"speaker conditioning");
   std::vector<const float*> ptr(rows,audio.data()+l);std::vector<int> sizes(rows,int(r-l));
   ok(transcribe_run_batch(session.get(),ptr.data(),sizes.data(),int(rows),&par),"joint decoder");
   if(transcribe_batch_n_results(session.get())!=int(rows))throw std::runtime_error("incomplete speakers");
   for(uint32_t s=0;s<rows;++s){
    ok(transcribe_batch_status(session.get(),int(s)),"speaker result");
    const int nw=transcribe_batch_n_words(session.get(),int(s));const char* full=transcribe_batch_full_text(session.get(),int(s));
    if(nw<0||nw>4000)throw std::runtime_error("word count bound");
    if(nw==0&&full&&std::string(full).find_first_not_of(" \t\r\n")!=std::string::npos)throw std::runtime_error("missing native word timestamps");
    for(int j=0;j<nw;++j){
     transcribe_word w;transcribe_word_init(&w);ok(transcribe_batch_get_word(session.get(),int(s),j,&w),"word timestamp");
     if(!w.text||w.t0_ms<0||w.t1_ms<w.t0_ms||w.t1_ms>int64_t(r-l)*1000/SR+80)throw std::runtime_error("invalid word clock");
     std::string t(w.text);if(t.size()>4096||t.find_first_of("\r\n\t")!=std::string::npos)throw std::runtime_error("invalid word record");
     // Tail alignment can cross the input's last fractional encoder frame.
     // Do not fabricate or rescale timestamps; discard beyond actual audio.
     if(w.t1_ms>int64_t(r-l)*1000/SR)continue;
     // Native CTC token probability, only where the upstream result
     // exposes an exact word-token association. No synthesized confidence.
     int nc=0;double minp=1.,sum=0.;const int nt=transcribe_batch_n_tokens(session.get(),int(s));
     if(w.first_token>=0&&w.n_tokens>0&&w.n_tokens<=64&&w.first_token<=nt-w.n_tokens){
      for(int k=w.first_token;k<w.first_token+w.n_tokens;++k){
       transcribe_token token;transcribe_token_init(&token);
       ok(transcribe_batch_get_token(session.get(),int(s),k,&token),"token confidence");
       if(!token.text||token.word_index!=j||!std::isfinite(token.p)||token.p<0.f||token.p>1.f){nc=0;break;}
       minp=std::min(minp,double(token.p));sum+=token.p;++nc;
      }
     }
     if(nc!=w.n_tokens)nc=0;
     out<<i<<'\t'<<ids[s]<<'\t'<<w.t0_ms<<'\t'<<w.t1_ms<<'\t'<<nc<<'\t'<<std::setprecision(9)<<(nc?minp:0.)<<'\t'<<(nc?sum/nc:0.)<<'\t'<<t<<'\n';
    }
   }
  }
  if(f.peek()!=EOF||!out)throw std::runtime_error("plan or output failure");
  return 0;
 }catch(const std::exception& e){std::cerr<<"PAND159_ERROR "<<e.what()<<'\n';return 1;}
}
