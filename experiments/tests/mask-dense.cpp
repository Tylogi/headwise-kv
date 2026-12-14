#include "llama-kv-cache.h"
#include "llama-hparams.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include "mask-impl.h"

template<bool causal, bool swa, bool is_2d, bool alibi>
static void set_input_kq_mask_reference(const args_set_input_kq_mask & args, float * data) {
  //const auto & hparams = args.hparams;
    const auto & ubatch  = args.ubatch;

    const auto & v_cells       = args.v_cells;
    const auto & seq_to_stream = args.seq_to_stream;

    const uint32_t       n_swa    = args.n_swa;
    const llama_swa_type swa_type = args.swa_type;

    const int64_t n_kv     = args.n_kv;
    const int64_t n_stream = args.n_stream;
    const int64_t n_tps    = args.n_tps;

    // the min position in the batch for each sequence
    llama_pos seq_pos_min[LLAMA_MAX_SEQ];
    std::fill(seq_pos_min, seq_pos_min + LLAMA_MAX_SEQ, INT32_MAX);

    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];

        seq_pos_min[seq_id] = std::min(seq_pos_min[seq_id], ubatch->pos[i]);
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        // bookkeeping of the KQ mask cells that could change for other tokens of the same sequence
        std::unordered_map<llama_seq_id, uint32_t>              seq_srct;
        std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idxs;

        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = s*n_tps + ii;

            const llama_seq_id seq_id = ubatch->seq_id[i][0];

            const auto & cells = v_cells.at(seq_to_stream[seq_id]);

                  llama_pos p0 = -1;
            const llama_pos p1 = ubatch->pos[i];

            // for M-RoPE
            const llama_pos p1_x = is_2d ? ubatch->pos[i + ubatch->n_tokens*2] : 0;
            const llama_pos p1_y = is_2d ? ubatch->pos[i + ubatch->n_tokens]   : 0;

            const uint64_t idst = n_kv*i;

            // for tokens of the same sequence, the mask is mostly the same, so we can reuse it
            // the only cells that could change are the ones that are with similar positions as the
            //   ones in the batch (i.e. due to causal masking, SWA, etc.)
            // keep track of those cells and shortcut the loop to save time
            // note: this optimization is not compatible with Alibi position encoding
            // ref:  https://github.com/ggml-org/llama.cpp/pull/18842
            bool prev = false;

            auto & idxs = seq_idxs[seq_id];

            if (!alibi) {
                if (seq_srct.find(seq_id) != seq_srct.end()) {
                    const uint32_t srct = seq_srct[seq_id];

                    const uint64_t idst_prev = n_kv*srct;

                    std::copy(data + idst_prev, data + idst_prev + n_kv, data + idst);

                    prev = true;
                } else {
                    idxs.clear();
                    idxs.reserve(ubatch->n_tokens + n_swa + 32);

                    seq_srct[seq_id] = i;
                }
            }

            for (uint32_t jj = 0; jj < n_kv; ++jj) {
                uint32_t j = jj;

                // we have an exiting mask for this sequence -> update just seq_idxs
                if (!alibi) {
                    if (prev) {
                        if (jj >= idxs.size()) {
                            break;
                        }

                        j = idxs[jj];
                    }
                }

                if (cells.is_empty(j)) {
                    goto skip;
                }

                // mask the token if not the same sequence
                if (!cells.seq_has(j, seq_id)) {
                    goto skip;
                }

                p0 = cells.pos_get(j);

                if (!alibi) {
                    if (!prev) {
                        // record all cells for which: p0 >= seq_pos_min[seq_id] - n_swa - 32
                        if (p0 + (int32_t) (n_swa + 32) >= seq_pos_min[seq_id]) {
                            idxs.push_back(j);
                        }
                    }
                }

                if (causal) {
                    // mask future tokens
                    if (p0 > p1) {
                        goto skip;
                    }

                    // M-RoPE causal mask
                    if (is_2d) {
                        if (p0 == p1) {
                            const auto & p0_ext = cells.ext_get(j);

                            if (p0_ext.is_2d_gt(p1_x, p1_y)) {
                                goto skip;
                            }
                        }
                    }
                }

                // apply SWA if any
                if (swa) {
                    if (llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                        goto skip;
                    }
                }

                if (alibi) {
                    data[idst + j] = -std::abs(p0 - p1);
                } else {
                    data[idst + j] = 0.0f;
                }

                continue;
skip:
                data[idst + j] = -INFINITY;
            }
        }
    }
}

template<bool C,bool S,bool D,bool A>
void check(const args_set_input_kq_mask & args) {
    std::vector<float> reference(args.n_kv*args.n_stream*args.n_tps,123.0f), disabled=reference, fast=reference;
    const bool enabled=!A && (!S || args.swa_type==LLAMA_SWA_TYPE_NONE || args.swa_type==LLAMA_SWA_TYPE_STANDARD);
    set_input_kq_mask_reference<C,S,D,A>(args,reference.data());
    set_input_kq_mask_core<C,S,D,A>(args,disabled.data(),false);
    if (std::memcmp(reference.data(),disabled.data(),disabled.size()*sizeof(float))) {
        std::cerr << "disabled differs from original" << std::endl; std::exit(2);
    }
    set_input_kq_mask_core<C,S,D,A>(args,fast.data(),enabled);
    if (std::memcmp(reference.data(),fast.data(),fast.size()*sizeof(float))) {
        std::cerr << "mask mismatch C/S/D/A=" << C << S << D << A << std::endl;
        std::exit(1);
    }
}
int main() {
    std::mt19937 random(20261026);
    uint64_t cases=0;
    for(int trial=0;trial<400;++trial) {
        const int streams=trial%2+1, nk=1+random()%300, ntps=(trial%4==0?1:2+random()%130), nt=ntps*streams;
        std::vector<llama_kv_cells> cells(streams);
        std::vector<uint32_t> mapping{0,0,uint32_t(streams-1),uint32_t(streams-1)};
        for(int s=0;s<streams;++s) {
            cells[s].resize(nk);
            for(int j=0;j<nk;++j) {
                if(random()%9==0)continue;
                cells[s].pos_set(j,random()%400);
                const int seq=(streams==1?0:2*s)+random()%2;
                cells[s].seq_add(j,seq);
                if(random()%5==0)cells[s].seq_add(j,seq^1);
                cells[s].ext_set(j,{int32_t(random()%8),int32_t(random()%8)});
            }
        }
        std::vector<llama_pos> positions(3*nt);
        std::vector<llama_seq_id> ids(nt);
        std::vector<llama_seq_id*> idptr(nt);
        for(int i=0;i<nt;++i) {
            positions[i]=150+int(random()%150);
            positions[i+nt]=random()%8;positions[i+2*nt]=random()%8;
            ids[i]=(streams==1?0:2*(i/ntps))+random()%2;idptr[i]=&ids[i];
        }
        llama_ubatch ub{};ub.n_tokens=nt;ub.n_pos=3;ub.pos=positions.data();ub.seq_id=idptr.data();
        llama_hparams hp{};
        for(auto kind:{LLAMA_SWA_TYPE_NONE,LLAMA_SWA_TYPE_STANDARD,LLAMA_SWA_TYPE_CHUNKED,LLAMA_SWA_TYPE_SYMMETRIC}) {
            args_set_input_kq_mask args{hp,&ub,cells,mapping,uint32_t(1+random()%70),kind,nk,streams,ntps};
            check<true,true,true,false>(args);check<true,true,false,false>(args);
            check<false,true,true,false>(args);check<false,true,false,false>(args);
            check<true,false,true,false>(args);check<true,false,false,false>(args);
            check<false,false,true,false>(args);check<false,false,false,false>(args);
            check<true,true,true,true>(args);check<false,true,false,true>(args);
            cases+=10;
        }
    }

    const uint64_t randomized_cases=cases;
    // Deterministic large windows, exact causal/SWA edges and same-position M-RoPE.
    for (int nk : {65536,131328}) for (int nt : {1,8,64})
    for (uint32_t window : {0u,8192u,16384u,32768u,65536u}) for (int mode=0;mode<2;++mode) {
        std::vector<llama_kv_cells> cells(1); cells[0].resize(nk);
        for(int j=0;j<nk;++j){
            if(j%17==0)continue; // empty physical slots
            cells[0].pos_set(j,j);
            cells[0].seq_add(j,j%19==0?2:j%2); // out-of-batch sequence plus shared sequences
            if(j%23==0)cells[0].seq_add(j,1-(j%2));
            cells[0].ext_set(j,{int32_t(j%3),int32_t(j%5)});
        }
        std::vector<llama_pos> positions(4*nt);
        std::vector<llama_seq_id> ids(nt);std::vector<llama_seq_id*> idptr(nt);
        const int qbase=std::min(nk-nt-4,int(window)+31);
        for(int i=0;i<nt;++i){
            positions[i]=qbase+(mode?nt-1-i:i)/2; // repeated p0 with distinct x/y queries
            positions[i+nt]=i%5;positions[i+2*nt]=i%3;
            ids[i]=i%2;idptr[i]=&ids[i];
        }
        llama_ubatch ub{};ub.n_tokens=nt;ub.n_pos=4;ub.pos=positions.data();ub.seq_id=idptr.data();
        llama_hparams hp{};std::vector<uint32_t> mapping{0,0,0};
        const auto kind=window?LLAMA_SWA_TYPE_STANDARD:LLAMA_SWA_TYPE_NONE;
        args_set_input_kq_mask args{hp,&ub,cells,mapping,window,kind,nk,1,nt};
        check<true,true,true,false>(args);check<true,true,false,false>(args);
        check<false,true,true,false>(args);check<true,false,true,false>(args);
        check<true,true,true,true>(args);cases+=5;
    }
    // Every key has p0==every query p1; only x/y decides causality.
    // Also exercise all-empty and all-outside-sequence cache states explicitly.
    for(int mode=0;mode<3;++mode){
        constexpr int nk=32,nt=8;
        std::vector<llama_kv_cells> cells(1);cells[0].resize(nk);
        for(int j=0;j<nk;++j){
            if(mode==1)continue;
            cells[0].pos_set(j,77);cells[0].seq_add(j,mode==2?1:0);
            cells[0].ext_set(j,{int32_t(j%4),int32_t((j/4)%4)});
        }
        std::vector<llama_pos> positions(4*nt,77);std::vector<llama_seq_id> ids(nt,0);
        std::vector<llama_seq_id*> idptr(nt);
        for(int i=0;i<nt;++i){positions[i+nt]=i%4;positions[i+2*nt]=(i/2)%4;idptr[i]=&ids[i];}
        llama_ubatch ub{};ub.n_tokens=nt;ub.n_pos=4;ub.pos=positions.data();ub.seq_id=idptr.data();
        llama_hparams hp{};std::vector<uint32_t> mapping{0,0};
        args_set_input_kq_mask args{hp,&ub,cells,mapping,65536,LLAMA_SWA_TYPE_STANDARD,nk,1,nt};
        check<true,true,true,false>(args);check<true,false,true,false>(args);
        check<false,true,true,false>(args);cases+=3;
    }
    std::cout << "Passed " << cases << " literal-original vs disabled vs enabled byte comparisons ("
              << randomized_cases << " randomized + " << cases-randomized_cases
              << " deterministic/large-window); n_kv up to 131328, window up to 65536" << std::endl;

}
