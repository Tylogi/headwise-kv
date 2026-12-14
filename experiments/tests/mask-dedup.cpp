#include "llama-kv-cache.h"
#include "llama-hparams.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include "mask-impl.h"

struct TestContext {
    std::vector<bool> memory, baseline;
    bool is_head_memory_cache(size_t i) const { return memory.at(i); }
    bool is_baseline_physical_cache(size_t i) const { return baseline.at(i); }
};
int main() {
    std::mt19937 rng(20261031);
    setenv("QWEN35_PER_KV_WINDOWS_BY_LAYER", "3:8192,16384,32768,0", 1);
    setenv("QWEN35_PER_KV_HEADWISE", "1", 1);
    llama_ubatch guard{}; guard.n_tokens=32; guard.n_pos=1; guard.b_equal_seqs=1; guard.n_seqs_unq=1;
    llama_cparams cp{}; cp.flash_attn=true; cp.causal_attn=true;
    if (!headwise_can_use_window_position_mask(guard,cp,8192)) return 11;
    guard.n_pos=4;
    if (headwise_can_use_window_position_mask(guard,cp,8192)) return 12;
    guard.n_pos=1;guard.n_tokens=1;
    if (headwise_can_use_window_position_mask(guard,cp,8192)) return 13;
    guard.n_tokens=32;
    if (headwise_can_use_window_position_mask(guard,cp,0)) return 14;
    size_t checked=0, total_reference_fills=0, total_candidate_fills=0;
    for (int trial=0; trial<400; ++trial) {
        const int nt=trial%4==0?1:2+rng()%31;
        const int heads=32, groups=4;
        std::vector<ggml_tensor> tensors(groups), indexes(heads);
        std::vector<std::vector<uint32_t>> storage(groups), reference(groups);
        std::vector<ggml_tensor*> masks(heads), k(heads), v(heads);
        std::vector<std::vector<llama_kv_cells>> cells(heads);
        TestContext context; context.memory.resize(heads,false);context.baseline.resize(heads,false);
        std::vector<llama_pos> pos(nt*4);
        std::vector<llama_seq_id> seq(nt,0);
        std::vector<llama_seq_id*> seq_ptr(nt);
        for(int i=0;i<nt;++i){ pos[i]=100+i;pos[i+nt]=i%3;pos[i+2*nt]=i%5;seq_ptr[i]=&seq[i]; }
        llama_ubatch ub{};ub.n_tokens=nt;ub.n_pos=trial%2?4:1;ub.pos=pos.data();ub.seq_id=seq_ptr.data();ub.n_seqs_unq=1;ub.b_equal_seqs=1;
        for(int g=0;g<groups;++g){
            const int nk=32+17*g;
            const bool compact=(g%2==0);
            auto &t=tensors[g];t.type=compact?GGML_TYPE_I32:GGML_TYPE_F32;
            t.ne[0]=compact?GGML_PAD(nk+nt,4):nk;t.ne[1]=compact?1:nt;t.ne[2]=t.ne[3]=1;
            t.nb[0]=4;t.nb[1]=t.ne[0]*4;t.nb[2]=t.nb[3]=t.nb[1]*t.ne[1];
            storage[g].resize(t.ne[0]*t.ne[1],0xdeadbeef);
            t.buffer=ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(),storage[g].size()*4);
            t.data=ggml_backend_buffer_get_base(t.buffer);
            std::fill((uint32_t*)t.data,(uint32_t*)t.data+storage[g].size(),0xdeadbeef);
        }
        for(int h=0;h<heads;++h){
            const int g=h%groups,nk=32+17*g;
            masks[h]=&tensors[g];indexes[h].buffer=tensors[0].buffer;k[h]=v[h]=&indexes[h];
            if(h%11==trial%11)indexes[h].buffer=nullptr;
            context.memory[h]=(trial%7==0&&h==3);context.baseline[h]=(trial%13==0&&h==6);
            cells[h].resize(1);cells[h][0].resize(nk);
            for(int i=0;i<nk;++i){
                if(rng()%7==0)continue;
                cells[h][0].pos_set(i,rng()%170);cells[h][0].seq_add(i,rng()%5==0?1:0);
                cells[h][0].ext_set(i,{int32_t(rng()%5),int32_t(rng()%5)});
            }
        }
        auto active=[&](int h){return context.memory[h]||(tensor_has_buffer(k[h])&&tensor_has_buffer(v[h]));};
        auto fill=[&](int h,bool fast){
            const int g=h%groups,nk=32+17*g;
            if(tensors[g].type==GGML_TYPE_I32){
                set_current_descriptor(cells[h],{0,0},&tensors[g],&ub,nk);
                const auto *data=(const int32_t*)tensors[g].data;
                for(int j=0;j<nk;++j){const auto &c=cells[h][0];int expected=!c.is_empty(j)&&c.seq_has(j,0)?c.pos_get(j):-1;if(data[j]!=expected)std::abort();}
                for(int j=0;j<nt;++j)if(data[nk+j]!=pos[j])std::abort();
                for(int j=nk+nt;j<tensors[g].ne[0];++j)if(data[j]!=-1)std::abort();
            } else {
                llama_hparams hp{};std::vector<uint32_t> mapping{0,0};
                args_set_input_kq_mask args{hp,&ub,cells[h],mapping,uint32_t(16+g),LLAMA_SWA_TYPE_STANDARD,nk,1,nt};
                if(ub.is_pos_2d())set_input_kq_mask_core<true,true,true,false>(args,(float*)tensors[g].data,fast);
                else set_input_kq_mask_core<true,true,false,false>(args,(float*)tensors[g].data,fast);
            }
        };
        for(int h=0;h<heads;++h)if(active(h)){fill(h,false);++total_reference_fills;}
        reference=storage;
        for(int g=0;g<groups;++g){
            std::memcpy(reference[g].data(),tensors[g].data,storage[g].size()*4);
            std::fill((uint32_t*)tensors[g].data,(uint32_t*)tensors[g].data+storage[g].size(),0xdeadbeef);
        }
        const auto last=qwen35_last_head_mask_writers(&context,masks,k,v,&ub);
        for(int h=0;h<heads;++h)if(active(h)){
            auto it=last.find(masks[h]);if(it!=last.end()&&it->second!=size_t(h))continue;
            fill(h,true);++total_candidate_fills;
        }
        for(int g=0;g<groups;++g){
            if(std::memcmp(tensors[g].data,reference[g].data(),storage[g].size()*4)){std::cerr<<"mask mismatch trial="<<trial<<" group="<<g<<std::endl;return 20;}
            ggml_backend_buffer_free(tensors[g].buffer);++checked;
        }
    }
    const char *enabled=std::getenv("QWEN35_DEDUP_KQ_MASK");
    if(enabled&&std::strcmp(enabled,"1")==0&&!(total_candidate_fills<total_reference_fills))return 21;
    std::cout<<"Passed "<<checked<<" current-source I32/dense final-byte comparisons; last-writer, inactive, memory and baseline cases; fills="<<total_reference_fills<<" -> "<<total_candidate_fills<<std::endl;
}
