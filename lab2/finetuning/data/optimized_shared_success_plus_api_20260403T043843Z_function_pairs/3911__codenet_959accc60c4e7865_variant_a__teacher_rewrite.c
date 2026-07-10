/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3911
 * Dataset record id: teacher::codenet_959accc60c4e7865_variant_a::grounded_direct_v1
 * sample_id: codenet_959accc60c4e7865_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
long long accumulate_with_prefix_hits(const int *a, int n, int key, int stride, int *hit_prefix)
{
    if (a == 0 || hit_prefix == 0 || n <= 0) {
        return 0;
    }

    int step = stride > 0 ? stride : 1;
    int hits = 0;
    long long acc = 0;

    for (int i = 0; i < n; ++i) {
        int v = *(a + i);

        if (v == key) {
            hits += 1;
        }
        hit_prefix[i] = hits;

        if ((i % step) == 0) {
            acc += (long long)v * (hits + 1);
        } else if (v > key) {
            acc -= (long long)(v - key);
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long accumulate_with_prefix_hits(const int *a, int n, int key, int stride, int *hit_prefix)
{
    if (a == 0 || hit_prefix == 0 || n <= 0) {
        return 0;
    }

    int step = stride > 0 ? stride : 1;
    int hits = 0;
    int i = 0;

    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

    for (; i + (int)vl <= n; i += (int)vl) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);

        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(v, key, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vhit01 = __riscv_vmerge_vxm_i32m1(vzero, 1, meq, vl);

        vint32m1_t vscan = vhit01;
        for (size_t off = 1; off < vl; off <<= 1) {
            vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vzero, vscan, off, vl);
            vscan = __riscv_vadd_vv_i32m1(vscan, shifted, vl);
        }

        vint32m1_t vhits = __riscv_vadd_vx_i32m1(vscan, hits, vl);
        __riscv_vse32_v_i32m1((int32_t *)(hit_prefix + i), vhits, vl);
        hits = hit_prefix[i + (int)vl - 1];

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t vmod = __riscv_vremu_vx_u32m1(vidx, (uint32_t)step, vl);
        vbool32_t m_mod0 = __riscv_vmseq_vx_u32m1_b32(vmod, 0, vl);

        vint32m1_t vh1 = __riscv_vadd_vx_i32m1(vhits, 1, vl);
        vint64m2_t t1 = __riscv_vwmul_vv_i64m2(v, vh1, vl);
        vacc = __riscv_vadd_vv_i64m2_m(m_mod0, vacc, t1, vl);

        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(v, key, vl);
        vbool32_t m_not_mod0 = __riscv_vmnot_m_b32(m_mod0, vl);
        vbool32_t m_else = __riscv_vmand_mm_b32(m_gt, m_not_mod0, vl);

        vint32m1_t vdiff = __riscv_vsub_vx_i32m1(v, key, vl);
        vint64m2_t vdiff64 = __riscv_vwcvt_x_x_v_i64m2(vdiff, vl);
        vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl);
        vint64m2_t t2 = __riscv_vsub_vv_i64m2(vzero64, vdiff64, vl);
        vacc = __riscv_vadd_vv_i64m2_m(m_else, vacc, t2, vl);
    }

    vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero1, vl);
    long long acc = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);

    for (; i < n; ++i) {
        int v = a[i];

        if (v == key) {
            hits += 1;
        }
        hit_prefix[i] = hits;

        if ((i % step) == 0) {
            acc += (long long)v * (long long)(hits + 1);
        } else if (v > key) {
            acc -= (long long)(v - key);
        }
    }

    return acc;
}
