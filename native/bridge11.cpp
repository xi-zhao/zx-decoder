// C interface to the upstream FEED CPU code for the two fixed BB288 sectors.
// Inputs have Mid-SWAP conventions. No logical labels are supplied.
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include "ensemble.hpp"
namespace feed { thread_local std::shared_ptr<const MoveTables> bb_tables; }
using namespace feed;
namespace {
struct Circuit {
    Problem problem;
    std::shared_ptr<const MoveTables> tables;
    std::vector<int> obs;
    std::vector<float> memory, scales;
    int n=0, runs=0, votes=0;
    void set(const double* priors){
        std::copy_n(priors,n,problem.priors.data());
    }
    int logical(std::span<const int> support) const {
        int w=0;
        for(int a:support) w^=obs[a];
        return w;
    }
};
thread_local Circuit sectors[2];
thread_local std::string error;
SparseLines lines(int rows,const int* offsets,const int *indices){
    return SparseLines({offsets,offsets+rows+1},{indices,indices+offsets[rows]});
}
template<class F> const char* checked(F f) {
    try{ f();return nullptr; }
    catch(const std::exception &e){ error=e.what(); return error.c_str(); }
}
}
extern "C" const char* install_bb(int axis,int nm,const int *a,const int *b,const int *c,const int *d,
                               const int *e,const int *f,const float *memory,float scale){
    return checked([&]{
        Circuit &ctx=sectors[axis];
        ctx.n=axis?31248:34500;ctx.runs=axis?32:64;ctx.votes=4;
        ctx.problem={axis?2448:2736,lines(ctx.n,a,b),lines(axis?0:12,c,d),lines(nm,e,f),
                        std::vector<double>(ctx.n)};
        ctx.tables=std::make_shared<const MoveTables>(ctx.problem.moves,ctx.n);
        ctx.obs.assign(ctx.n,0);
        for(int j=0;j<ctx.problem.observable_rows.size();j++)
            for(int k:ctx.problem.observable_rows[j]) ctx.obs[k]^=1<<j;
        ctx.memory.assign(memory,memory+size_t(ctx.runs)*ctx.n);
        ctx.scales.assign(ctx.runs,scale);
    });
}
extern "C" const char* generate_bb(int axis,const double *prior,const float *weights,const uint8_t *syn,
                              int *stats,int *offsets,int *indices,int *labels,int capacity,int limit,const float* memory){
    return checked([&]{
        auto &ctx=sectors[axis];
        if(!ctx.tables) throw std::logic_error("uninitialized FEED circuit");
        ctx.set(prior);
        if(limit<1||limit>ctx.runs)throw std::logic_error("budget");
        EnsembleSettings es;
        es.chains=4; es.votes_after_convergence=ctx.votes;
        auto &p=ctx.problem;
        const SearchSettings search{axis?857:958,12,false,p.num_rows*3};
        bb_tables=ctx.tables;
        Ensemble ensemble(p,search,FreeEnergySettings{},es,limit,
                          {weights,size_t(limit)*ctx.n},{memory,size_t(limit)*ctx.n},{ctx.scales.data(),size_t(limit)},1);
        auto result=ensemble.decode({syn,size_t(p.num_rows)});
        auto &words=ensemble.words();
        int k=0,tot=0;
        offsets[0]=0;
        for(auto &word:words){
            auto &s=word.support;
            if(k==ctx.runs*12||tot+int(s.size())>capacity) throw std::length_error("FEED output capacity");
            std::copy(s.begin(),s.end(),indices+tot);
            tot+=s.size();
            labels[k]=ctx.logical(s);
            offsets[++k]=tot;
        }
        if(!k) throw std::logic_error("empty FEED pool");
        stats[0]=result.runs_used; stats[1]=k;
    });
}
extern "C" const char* rank_bb(const double *prior,int num,const int *offsets,const int *indices,
                               int *winner,double *gap){
    return checked([&]{
        auto &ctx=sectors[0];
        if(!ctx.tables) throw std::logic_error("uninitialized FEED circuit");
        ctx.set(prior);
        FreeEnergySettings cfg;
        cfg.recombination_passes=0; cfg.margin_gate=0.; cfg.valley_cutoff=INFINITY;
        cfg.adaptive_valleys=false; cfg.valley_max_expansions=96; cfg.valley_max_states=4096;cfg.beta=1.;
        std::vector<std::vector<int>> paths;
        paths.reserve(num);
        for(int i=0;i<num;i++) paths.emplace_back(indices+offsets[i],indices+offsets[i+1]);
        FreeEnergyEstimator estimator(ctx.problem,cfg,ctx.tables);
        FreeEnergyReport report;
        auto decision=estimator.estimate_supports(paths,&report);
        if(!report.valleys_ran || report.classes.size()<2) throw std::logic_error("unexpected class count");
        *winner=ctx.logical(decision.support);
        double best=INFINITY,second=INFINITY;
        for(auto &cl:report.classes){
            double cost=-cl.score;
            if(cost<best){ second=best; best=cost; }
            else if(cost<second) second=cost;
        }
        *gap=second-best;
    });
}

// Extension appended in the build directory to the archived BB144 FEED binding.
extern "C" const char* valleys7(int axis,const double *prior,int num,const int *offsets,
 const int *indices,int budget,int limit,int passes,double beta,int *count,int *labels,
 int *start,int *best,int cap,double *stats) {
    return checked([&]{
        auto &ctx=sectors[axis];
        if(!ctx.tables) throw std::logic_error("uninitialized sector");
        ctx.set(prior);
        FreeEnergySettings cfg;
        cfg.recombination_passes=passes; cfg.margin_gate=0.; cfg.valley_cutoff=INFINITY;
        cfg.adaptive_valleys=false; cfg.valley_max_expansions=budget; cfg.valley_max_states=limit; cfg.beta=beta;
        std::vector<std::vector<int>> paths; paths.reserve(num);
        for(int i=0;i<num;i++) paths.emplace_back(indices+offsets[i],indices+offsets[i+1]);
        FreeEnergyEstimator estimator(ctx.problem,cfg,ctx.tables);
        FreeEnergyReport report;
        estimator.estimate_supports(paths,&report);
        if(report.classes.empty() || report.classes.size()>4096)throw std::runtime_error("empty report");
        int i=0,j=0;
        start[0]=0;
        for(auto &q:report.classes){
            if(j+int(q.best_support.size())>cap)throw std::length_error("support pool");
            labels[i]=q.label;
            stats[4*i]=q.score;stats[4*i+1]=q.saddle_energy;stats[4*i+2]=q.log_z;stats[4*i+3]=q.states;
            for(int t:q.best_support)best[j++]=t;
            start[++i]=j;
        }
        *count=i;
    });
}
