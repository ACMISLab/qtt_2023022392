/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0061
 * Dataset record id: seed_071_codenet_snippet_09244f43fe8eb186
 * sample_id: seed_071_codenet_snippet_09244f43fe8eb186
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
int seed_fn_071_codenet_snip(
    int u,
    const int *restrict edge_off,
    const int *restrict edge_to,
    const _Float16 *restrict edge_w,
    float *restrict dist,
    int *restrict qbuf,
    int qtail)
{
    float du = dist[u];
    for (int e = edge_off[u]; e < edge_off[u + 1]; ++e) {
        int v = edge_to[e];
        float w = (float)edge_w[e];
        float nd = du + w;
        if (dist[v] > nd) {
            dist[v] = nd;
            qbuf[qtail] = v;
            ++qtail;
        }
    }
    return qtail;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_071_codenet_snip(
    int u,
    const int *restrict edge_off,
    const int *restrict edge_to,
    const _Float16 *restrict edge_w,
    float *restrict dist,
    int *restrict qbuf,
    int qtail)
{
    float du = dist[u];
    int e = edge_off[u];
    int e_end = edge_off[u + 1];
    while (e < e_end) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(e_end - e));

        vint32m1_t vidx = __riscv_vle32_v_i32m1(edge_to + e, vl);
        vfloat16mf2_t w16 = __riscv_vle16_v_f16mf2(edge_w + e, vl);
        vfloat32m1_t w32 = __riscv_vfwcvt_f_f_v_f32m1(w16, vl);
        vfloat32m1_t nd = __riscv_vfadd_vf_f32m1(w32, du, vl);

        vuint32m1_t uidx = __riscv_vreinterpret_v_i32m1_u32m1(vidx);
        vuint32m1_t offs = __riscv_vsll_vx_u32m1(uidx, 2, vl);
        vfloat32m1_t distv = __riscv_vluxei32_v_f32m1(dist, offs, vl);

        vbool32_t upd = __riscv_vmfgt_vv_f32m1_b32(distv, nd, vl);
        size_t nupd = __riscv_vcpop_m_b32(upd, vl);
        if (nupd) {
            __riscv_vsuxei32_v_f32m1_m(upd, dist, offs, nd, vl);

            vint32m1_t packed = __riscv_vcompress_vm_i32m1(vidx, upd, vl);
            size_t vl_store = __riscv_vsetvl_e32m1(nupd);
            __riscv_vse32_v_i32m1(qbuf + qtail, packed, vl_store);
            qtail += (int)nupd;
        }

        e += (int)vl;
    }
    return qtail;
}
