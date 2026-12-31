"""Inject bounded prefix alternatives into pinned MIT CTC runtime.
Original greedy result remains unchanged; alternate words are stored in a
separate per-batch table. No rerun of the acoustic encoder or projection.
"""
from pathlib import Path
import sys,shutil
def once(s,old,new):
    if s.count(old)!=1:raise RuntimeError("unexpected pinned source layout")
    return s.replace(old,new,1)
def patch(root):
    d=root/'src/arch/parakeet';h=d/'decoder.h';c=d/'decoder.cpp';p=d/'model.cpp';sh=d/'parakeet.h'
    hs=h.read_text(encoding='utf8');cs=c.read_text(encoding='utf8');s=p.read_text(encoding='utf8');ss=sh.read_text(encoding='utf8')
    hs=once(hs,'std::vector<TdtToken> &    out_tokens);\n\nstruct VocabularyBias;', 'std::vector<TdtToken> &    out_tokens,\n                                    std::vector<TdtToken>* tm_paths = nullptr);\n\nstruct VocabularyBias;')
    cs=once(cs,'#include "decoder.h"','#include "decoder.h"\n#include "ctc_prefix174.hpp"')
    cs=once(cs,'std::vector<TdtToken> &    out_tokens) {\n    if (enc_out == nullptr || T_enc <= 0 || d_enc <= 0) {\n        return TRANSCRIBE_ERR_INVALID_ARG;\n    }\n    if (d_enc != w.ctc_head.d_enc)', 'std::vector<TdtToken> &    out_tokens,\n                                    std::vector<TdtToken>* tm_paths) {\n    if (enc_out == nullptr || T_enc <= 0 || d_enc <= 0) {\n        return TRANSCRIBE_ERR_INVALID_ARG;\n    }\n    if (d_enc != w.ctc_head.d_enc)')
    cs=once(cs,'    log_msg(TRANSCRIBE_LOG_LEVEL_DEBUG, "decoder (ctc): T_enc=', '''    if (tm_paths != nullptr) {
        if (T_enc > 256) return TRANSCRIBE_ERR_INVALID_ARG;
        tm_paths[0] = tm_ctc174::search<TdtToken>(logits_all.data(), T_enc, n_classes, blank_id, 8, 6, 0.);
        tm_paths[1] = tm_ctc174::search<TdtToken>(logits_all.data(), T_enc, n_classes, blank_id, 8, 6, .55);
    }
    log_msg(TRANSCRIBE_LOG_LEVEL_DEBUG, "decoder (ctc): T_enc=''')
    ss=once(ss,'    std::vector<TdtToken> raw_tokens;', '''    std::vector<TdtToken> raw_tokens;
    struct TmCtcWord { std::string text; int64_t t0=0,t1=0; int count=0; float minp=1.f; double meanp=0.; };
    std::vector<std::vector<std::vector<TmCtcWord>>> tm_recall_words;''')
    s=once(s,'static transcribe_status decode_and_populate(ParakeetSession *', '''static std::vector<ParakeetSession::TmCtcWord> tm_ctc_words(ParakeetModel* pm,const transcribe_run_params* params,const std::vector<TdtToken>& tokens) {
    std::vector<ParakeetSession::TmCtcWord> out;
    std::vector<int> ids;ParakeetSession::TmCtcWord word;
    const auto& tok=pm->tok;const double frame=parakeet_ms_per_enc_frame(pm->hparams);
    const bool strip_tags=(params==nullptr)?true:!params->keep_special_tags;
    const char marker[]="\\xE2\\x96\\x81";
    auto close=[&](){
        if(ids.empty())return;
        word.text=tok.decode(ids.data(),static_cast<int>(ids.size()));
        if(!word.text.empty()&&word.text.front()==' ')word.text.erase(word.text.begin());
        word.meanp/=word.count;out.push_back(std::move(word));word=ParakeetSession::TmCtcWord{};ids.clear();
    };
    for(const auto& r:tokens){
        if(strip_tags&&is_strippable_special(tok,r.id))continue;
        auto piece=tok.token(r.id);
        if(!ids.empty()&&piece.size()>=3&&std::memcmp(piece.data(),marker,3)==0)close();
        if(ids.empty())word.t0=static_cast<int64_t>(std::llround(frame*r.step_at_emit));
        word.t1=static_cast<int64_t>(std::llround(frame*(r.step_at_emit+r.duration_frames)));
        word.minp=std::min(word.minp,r.p);word.meanp+=r.p;++word.count;ids.push_back(r.id);
    }
    close();return out;
}
static transcribe_status decode_and_populate(ParakeetSession *''')
    s=once(s,'    pc->raw_tokens.clear();\n    const int64_t t_dec_start = ggml_time_us();','''    pc->raw_tokens.clear();
    const bool tm_recall=utt_index>=0&&static_cast<size_t>(utt_index)<pc->tm_recall_words.size();
    std::vector<TdtToken> tm_paths[2];
    const int64_t t_dec_start = ggml_time_us();''')
    s=once(s,'st = decode_ctc_greedy(pm->host_decoder, enc, T_enc, d_enc, pc->n_threads, pc->raw_tokens);','''st = decode_ctc_greedy(pm->host_decoder, enc, T_enc, d_enc, pc->n_threads, pc->raw_tokens,tm_recall?tm_paths:nullptr);
                if(st==TRANSCRIBE_OK&&tm_recall){
                    for(int k=0;k<2;++k)pc->tm_recall_words[utt_index][k]=tm_ctc_words(pm,params,tm_paths[k]);
                }''')
    s+='''\nextern "C" TRANSCRIBE_API transcribe_status threadmark_ctc_recall_reset(transcribe_session* session,int n){
    if(!session||n<0||n>8)return TRANSCRIBE_ERR_INVALID_ARG;
    auto* pc=static_cast<transcribe::parakeet::ParakeetSession*>(session);
    pc->tm_recall_words.clear();pc->tm_recall_words.resize(n);
    for(auto& row:pc->tm_recall_words)row.resize(2);
    return TRANSCRIBE_OK;
}
extern "C" TRANSCRIBE_API int threadmark_ctc_alt_count(transcribe_session* session,int utt,int path){
    if(!session||utt<0||path<0||path>=2)return -1;
    auto* pc=static_cast<transcribe::parakeet::ParakeetSession*>(session);
    if(static_cast<size_t>(utt)>=pc->tm_recall_words.size())return -1;
    return static_cast<int>(pc->tm_recall_words[utt][path].size());
}
extern "C" TRANSCRIBE_API transcribe_status threadmark_ctc_alt_word(transcribe_session* session,int utt,int path,int word,const char** text,int64_t* a,int64_t* b,int* n,float* minp,double* meanp){
    int count=threadmark_ctc_alt_count(session,utt,path);
    if(word<0||word>=count||!text||!a||!b||!n||!minp||!meanp)return TRANSCRIBE_ERR_INVALID_ARG;
    auto* pc=static_cast<transcribe::parakeet::ParakeetSession*>(session);
    const auto& w=pc->tm_recall_words[utt][path][word];
    *text=w.text.c_str();*a=w.t0;*b=w.t1;*n=w.count;*minp=w.minp;*meanp=w.meanp;return TRANSCRIBE_OK;
}
'''
    h.write_text(hs,encoding='utf8');c.write_text(cs,encoding='utf8');p.write_text(s,encoding='utf8');sh.write_text(ss,encoding='utf8')
    shutil.copyfile(Path(__file__).parent/'pandemonium/ctc_prefix174.hpp',d/'ctc_prefix174.hpp')
if __name__=='__main__':patch(Path(sys.argv[1]));print('CTC174_PATCH_PASS')

