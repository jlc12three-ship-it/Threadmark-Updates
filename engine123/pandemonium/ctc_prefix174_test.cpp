#include "ctc_prefix174.hpp"
#include <cassert>
#include <iostream>
#include <random>
#include <map>
#include <iomanip>
struct Token{int id=0;float p=0;int step_at_emit=0;int duration_frames=0;};
std::vector<int> ids(const std::vector<Token>& t){std::vector<int> x;for(auto q:t)x.push_back(q.id);return x;}
int main(){
    std::mt19937 rng(174);std::uniform_real_distribution<float> d(.02f,1.f);
    for(int trial=0;trial<200;++trial){
        constexpr int T=5,C=3,B=2;float logs[T*C],p[T*C];
        for(int t=0;t<T;++t){float s=0;for(int c=0;c<C;++c)s+=(p[t*C+c]=d(rng));for(int c=0;c<C;++c)logs[t*C+c]=log(p[t*C+c]/=s);}
        std::map<std::vector<int>,double> brute;
        for(int path=0;path<243;++path){int k=path,last=-1;double m=1.;std::vector<int> a;for(int t=0;t<T;++t){int c=k%3;k/=3;m*=p[t*C+c];if(c!=B&&c!=last)a.push_back(c);last=c;}brute[a]+=m;}
        auto maximum=std::max_element(brute.begin(),brute.end(),[](const auto& a,const auto& b){return a.second<b.second;});
        auto result=tm_ctc174::search<Token>(logs,T,C,B,128,2);
        assert(ids(result)==maximum->first);
        int last=-1;for(auto t:result){assert(t.step_at_emit>last&&t.step_at_emit<T&&t.p>0&&t.p<=1&&t.duration_frames==1);last=t.step_at_emit;}
    }
    float logp[]={std::log(.95f),std::log(.03f),std::log(.02f), std::log(.05f),std::log(.05f),std::log(.90f), std::log(.94f),std::log(.03f),std::log(.03f)};
    auto result=tm_ctc174::search<Token>(logp,3,3,2,8,2);
    assert(ids(result)==std::vector<int>({0,0}));assert(result[0].step_at_emit==0&&result[1].step_at_emit==2);
    std::cout<<"CTC174_EXHAUSTIVE_200_PASS\n";
}
