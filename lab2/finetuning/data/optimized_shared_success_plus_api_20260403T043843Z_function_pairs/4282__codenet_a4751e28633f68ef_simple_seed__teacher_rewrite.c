/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4282
 * Dataset record id: teacher::codenet_a4751e28633f68ef_simple_seed::grounded_direct_v1
 * sample_id: codenet_a4751e28633f68ef_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
int find_next_pair_distance(int h, int w, int maxn, const int *sq, int *pair_out) {
    int M = maxn;
    int d = h * h + w * w;
    int nh = pair_out[0];
    int nw = pair_out[1];
    for (int i = 1, j = 2; i <= 150; ) {
        int d1 = sq[i] + sq[j];
        if ((d1 > d || (d1 == d && i > h)) && d1 < M) {
            M = d1;
            nh = i;
            nw = j;
        }
        ++j;
        if (j > 151) {
            ++i;
            j = i + 1;
        }
    }
    pair_out[0] = nh;
    pair_out[1] = nw;
    return M;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_next_pair_distance(int h, int w, int maxn, const int *sq, int *pair_out)
{
    int M = maxn;
    int d = h * h + w * w;
    int nh = pair_out[0];
    int nw = pair_out[1];

    const int32_t *sq32 = (const int32_t *)sq;

    for (int i = 1; i <= 150; ++i) {
        const int32_t sqi = sq32[i];
        int j = i + 1;
        int count = 152 - j;

        size_t vl = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vbest = __riscv_vmv_v_x_i32m1(0x7fffffff, vl);
        vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
        vint32m1_t vid = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);

        int j_end = 152 - (count % (int)vl);
        for (; j < j_end; j += (int)vl) {
            vint32m1_t vj = __riscv_vadd_vx_i32m1(vid, j, vl);
            vint32m1_t vsqj = __riscv_vle32_v_i32m1(sq32 + j, vl);
            vint32m1_t vd1 = __riscv_vadd_vx_i32m1(vsqj, sqi, vl);

            vbool32_t m_lt_M = __riscv_vmslt_vx_i32m1_b32(vd1, M, vl);
            vbool32_t m_gt_d = __riscv_vmsgt_vx_i32m1_b32(vd1, d, vl);
            vbool32_t m_valid = m_gt_d;
            if (i > h) {
                vbool32_t m_eq_d = __riscv_vmseq_vx_i32m1_b32(vd1, d, vl);
                m_valid = __riscv_vmor_mm_b32(m_gt_d, m_eq_d, vl);
            }
            vbool32_t m_keep = __riscv_vmand_mm_b32(m_valid, m_lt_M, vl);

            vint32m1_t vkey = __riscv_vsll_vx_i32m1(vd1, 8, vl);
            vkey = __riscv_vadd_vv_i32m1(vkey, vj, vl);

            vbest = __riscv_vmin_vv_i32m1_m(m_keep, vbest, vkey, vl);
        }

        vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vbest, __riscv_vmv_v_x_i32m1(0x7fffffff, vl), vl);
        int32_t min_key;
        __riscv_vse32_v_i32m1(&min_key, vred, 1);
        if (min_key != (int32_t)0x7fffffff) {
            int d1_best = (int)((uint32_t)min_key >> 8);
            int j_best = (int)((uint32_t)min_key & 0xFFu);
            if (d1_best < M) {
                M = d1_best;
                nh = i;
                nw = j_best;
            }
        }

        for (; j <= 151; ++j) {
            int d1 = (int)(sqi + sq32[j]);
            if ((d1 > d || (d1 == d && i > h)) && d1 < M) {
                M = d1;
                nh = i;
                nw = j;
            }
        }
    }

    pair_out[0] = nh;
    pair_out[1] = nw;
    return M;
}
