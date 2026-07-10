/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0063
 * Dataset record id: seed_074_codenet_snippet_789847dcc0ecb16c
 * sample_id: seed_074_codenet_snippet_789847dcc0ecb16c
 * split: train
 * source: project_codenet_fp16_reverse_last300_seed_dir
 * source_origin: project_codenet_cpp1000_fp16acc32_seed_files_reverse_last300
 * profile_bucket: 
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int seed_fn_074_codenet_snip(
    int v,
    const int *restrict edge_off,
    const int *restrict edge_to,
    const _Float16 *restrict edge_w,
    float *restrict dist,
    int *restrict push_buf,
    int push_cap)
{
    int pushed = 0;
    float dv = dist[v];
    for (int e = edge_off[v]; e < edge_off[v + 1]; ++e) {
        int to = edge_to[e];
        float w = (float)edge_w[e];
        float nd = dv + w;
        if (nd < dist[to]) {
            dist[to] = nd;
            if (pushed < push_cap) {
                push_buf[pushed] = w <= 0.5f ? -(to + 1) : (to + 1);
            }
            ++pushed;
        }
    }
    return pushed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_074_codenet_snip(
    int v,
    const int *restrict edge_off,
    const int *restrict edge_to,
    const _Float16 *restrict edge_w,
    float *restrict dist,
    int *restrict push_buf,
    int push_cap)
{
    int pushed = 0;
    float dv = dist[v];
    int e = edge_off[v];
    int e_end = edge_off[v + 1];
    while (e < e_end) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(e_end - e));

        vint32m1_t to = __riscv_vle32_v_i32m1(edge_to + e, vl);
        vfloat16mf2_t w16 = __riscv_vle16_v_f16mf2(edge_w + e, vl);
        vfloat32m1_t w = __riscv_vfwcvt_f_f_v_f32m1(w16, vl);
        vfloat32m1_t nd = __riscv_vfadd_vf_f32m1(w, dv, vl);

        vuint32m1_t uto = __riscv_vreinterpret_v_i32m1_u32m1(to);
        vuint32m1_t offs = __riscv_vsll_vx_u32m1(uto, 2, vl);
        vfloat32m1_t distv = __riscv_vluxei32_v_f32m1(dist, offs, vl);

        vbool32_t upd = __riscv_vmfgt_vv_f32m1_b32(distv, nd, vl);
        size_t nupd = __riscv_vcpop_m_b32(upd, vl);
        if (nupd) {
            __riscv_vsuxei32_v_f32m1_m(upd, dist, offs, nd, vl);

            vint32m1_t val = __riscv_vadd_vx_i32m1(to, 1, vl);
            vint32m1_t negval = __riscv_vneg_v_i32m1(val, vl);
            vbool32_t negm = __riscv_vmfle_vf_f32m1_b32(w, 0.5f, vl);
            vint32m1_t enc = __riscv_vmerge_vvm_i32m1(val, negval, negm, vl);

            vint32m1_t packed = __riscv_vcompress_vm_i32m1(enc, upd, vl);
            int cap_rem = push_cap - pushed;
            if (cap_rem > 0) {
                size_t store_n = nupd;
                if (store_n > (size_t)cap_rem) {
                    store_n = (size_t)cap_rem;
                }
                size_t vl_store = __riscv_vsetvl_e32m1(store_n);
                __riscv_vse32_v_i32m1(push_buf + pushed, packed, vl_store);
            }

            pushed += (int)nupd;
        }

        e += (int)vl;
    }
    return pushed;
}
