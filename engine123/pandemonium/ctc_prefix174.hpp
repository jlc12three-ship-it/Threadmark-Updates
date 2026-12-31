#pragma once
// Original Threadmark bounded CTC prefix search. Reuses log-softmax
// acoustic scores from the pinned upstream decoder, never a language model.
// The accumulated prefix probability chooses a sequence; a separate
// Viterbi path preserves actual emission frames and unmodified token p.
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>
namespace tm_ctc174 {
constexpr double neg=-std::numeric_limits<double>::infinity();
inline double logadd(double a,double b){
    if(a==neg)return b;if(b==neg)return a;
    double m=std::max(a,b);return m+std::log1p(std::exp(std::min(a,b)-m));
}
template<class Token> struct State{
    double mass=neg,viterbi=neg;std::vector<Token> path;
};
template<class Token> struct Prefix{
    State<Token> blank,nonblank;
    double score()const{return logadd(blank.mass,nonblank.mass);}
};
template<class Token> void push(State<Token>& dst,const State<Token>& src,double delta,int id,int frame,float p,bool emit,bool repeat){
    if(src.mass==neg)return;
    dst.mass=logadd(dst.mass,src.mass+delta);
    if(src.viterbi+delta>dst.viterbi){
        dst.viterbi=src.viterbi+delta;dst.path=src.path;
        if(emit){Token t{};t.id=id;t.p=p;t.step_at_emit=frame;t.duration_frames=1;dst.path.push_back(t);}
        else if(repeat&&!dst.path.empty())dst.path.back().p=std::max(dst.path.back().p,p);
    }
}
template<class Token> std::vector<Token> search(const float* logp,int frames,int classes,int blank_id,int width=8,int top=6,double blank_penalty=0.){
    if(!logp||frames<1||frames>256||classes<2||classes>65536||blank_id<0||blank_id>=classes||width<1||width>128||top<1||top>32||blank_penalty<0.||blank_penalty>2.)throw std::invalid_argument("CTC search bounds");
    using Key=std::vector<int>;using Entry=std::pair<Key,Prefix<Token>>;
    std::map<Key,Prefix<Token>> active;
    active[{}].blank.mass=active[{}].blank.viterbi=0.;
    for(int f=0;f<frames;++f){
        const float* row=logp+static_cast<size_t>(f)*classes;
        std::vector<std::pair<float,int>> candidates;
        for(int c=0;c<classes;++c){
            if(!std::isfinite(row[c]))continue;
            if(c==blank_id)continue;
            auto item=std::make_pair(row[c],-c);
            if(static_cast<int>(candidates.size())==top&&item<=candidates.back())continue;
            auto at=std::lower_bound(candidates.begin(),candidates.end(),item,std::greater<std::pair<float,int>>{});
            candidates.insert(at,item);if(static_cast<int>(candidates.size())>top)candidates.pop_back();
        }
        if(!std::isfinite(row[blank_id]))throw std::invalid_argument("nonfinite blank score");
        std::map<Key,Prefix<Token>> next;
        for(const auto& entry:active){
            const Key& key=entry.first;const auto& s=entry.second;const int last=key.empty()?-1:key.back();
            auto& b=next[key].blank;const double bd=row[blank_id]-blank_penalty;
            push(b,s.blank,bd,blank_id,f,0.f,false,false);
            push(b,s.nonblank,bd,blank_id,f,0.f,false,false);
            auto extend=[&](int c){
                if(!std::isfinite(row[c]))return;
                // Scores used for confidence stay unmodified. Repeated
                // CTC labels retain the first clock and peak actual p.
                const float p=std::exp(row[c]);const double d=row[c];
                if(c==last)push(next[key].nonblank,s.nonblank,d,c,f,p,false,true);
                Key k=key;k.push_back(c);auto& dst=next[k].nonblank;
                push(dst,s.blank,d,c,f,p,true,false);
                if(c!=last)push(dst,s.nonblank,d,c,f,p,true,false);
            };
            bool sawlast=false;
            for(const auto& x:candidates){int c=-x.second;extend(c);sawlast|=c==last;}
            if(last>=0&&!sawlast)extend(last);
        }
        std::vector<Entry> ranked;
        ranked.reserve(next.size());
        for(auto& entry:next)if(entry.second.score()!=neg)ranked.emplace_back(entry.first,std::move(entry.second));
        std::sort(ranked.begin(),ranked.end(),[](const Entry& a,const Entry& b){double x=a.second.score(),y=b.second.score();return x==y?a.first<b.first:x>y;});
        active.clear();
        for(int i=0;i<std::min(width,static_cast<int>(ranked.size()));++i)active.emplace(std::move(ranked[i].first),std::move(ranked[i].second));
        if(active.empty())throw std::runtime_error("empty CTC beam");
    }
    auto best=std::max_element(active.begin(),active.end(),[](const auto& a,const auto& b){return a.second.score()<b.second.score();});
    const auto& s=best->second;
    return s.blank.viterbi>=s.nonblank.viterbi?s.blank.path:s.nonblank.path;
}
}
