/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6072
 * Dataset record id: teacher::codenet_56d091b813442e5d_variant_a::whitelist_strict_v1
 * sample_id: codenet_56d091b813442e5d_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int compute_batch_limit(const int *stock, const int *recipe, int ingredient_count, int stock_stride)
{
    int i;
    int best = -1;

    if (!stock || !recipe || ingredient_count <= 0 || stock_stride <= 0)
        return 0;

    for (i = 0; i < ingredient_count; ++i)
    {
        int need = recipe[i];
        int available = *(stock + i * stock_stride);
        int batches;

        if (need <= 0)
            continue;
        if (available <= 0)
            return 0;

        batches = available / need;
        if (best < 0 || batches < best)
            best = batches;
    }

    if (best < 0)
        return 0;
    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_batch_limit(const int *stock, const int *recipe, int ingredient_count, int stock_stride)
{
    if (!stock || !recipe || ingredient_count <= 0 || stock_stride <= 0) {
        return 0;
    }

    const size_t n = (size_t)ingredient_count;
    const ptrdiff_t byte_stride = (ptrdiff_t)stock_stride * (ptrdiff_t)sizeof(int);

    size_t vl = __riscv_vsetvl_e32m1(n);
    const int32_t int_max = 0x7fffffff;

    vint32m1_t vbest = __riscv_vmv_v_x_i32m1(int_max, vl);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
    vint32m1_t vmax = __riscv_vmv_v_x_i32m1(int_max, vl);

    int best = -1;
    int found = 0;

    size_t i = 0;
    for (; i + vl <= n; i += vl) {
        vint32m1_t vavail =
            __riscv_vlse32_v_i32m1((const int32_t *)(stock + (ptrdiff_t)i * stock_stride), byte_stride, vl);
        vint32m1_t vneed = __riscv_vle32_v_i32m1((const int32_t *)(recipe + i), vl);

        vbool32_t m_need = __riscv_vmsgt_vx_i32m1_b32(vneed, 0, vl);
        if (__riscv_vcpop_m_b32(m_need, vl) != 0) {
            found = 1;
        }

        vbool32_t m_bad_avail = __riscv_vmsle_vx_i32m1_b32(vavail, 0, vl);
        vbool32_t m_bad = __riscv_vmand_mm_b32(m_need, m_bad_avail, vl);
        if (__riscv_vcpop_m_b32(m_bad, vl) != 0) {
            return 0;
        }

        vint32m1_t vdenom = __riscv_vmerge_vvm_i32m1(vone, vneed, m_need, vl);
        vint32m1_t vq = __riscv_vdiv_vv_i32m1(vavail, vdenom, vl);
        vint32m1_t vq_masked = __riscv_vmerge_vvm_i32m1(vmax, vq, m_need, vl);
        vbest = __riscv_vmin_vv_i32m1(vbest, vq_masked, vl);
    }

    if (found) {
        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(int_max, vl);
        vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vbest, vinit, vl);
        __riscv_vse32_v_i32m1((int32_t *)&best, vred, 1);
    }

    for (; i < n; ++i) {
        int need = recipe[i];
        int available = *(stock + (ptrdiff_t)i * stock_stride);
        if (need <= 0) {
            continue;
        }
        if (available <= 0) {
            return 0;
        }
        int batches = available / need;
        if (!found || batches < best) {
            best = batches;
        }
        found = 1;
    }

    return found ? best : 0;
}
