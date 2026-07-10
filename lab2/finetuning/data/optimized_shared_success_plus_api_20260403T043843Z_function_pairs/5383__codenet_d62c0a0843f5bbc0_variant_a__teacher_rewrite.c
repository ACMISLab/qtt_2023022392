/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5383
 * Dataset record id: teacher::codenet_d62c0a0843f5bbc0_variant_a::grounded_direct_v1
 * sample_id: codenet_d62c0a0843f5bbc0_variant_a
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
int stride_capped_accumulate(const int *arr, int n, int start, int stride, int count, int cap, int bonus)
{
    if (arr == 0 || n <= 0 || count <= 0 || stride == 0) {
        return 0;
    }

    int idx = start;
    int acc = 0;

    for (int i = 0; i < count; ++i) {
        if (idx < 0 || idx >= n) {
            break;
        }

        int v = arr[idx];
        if (v > cap) {
            acc += cap;
        } else if (v < -cap) {
            acc -= cap;
        } else {
            acc += v;
        }

        if ((v & 1) == 0) {
            acc += bonus;
        } else {
            acc -= bonus;
        }

        idx += stride;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_capped_accumulate(const int *arr, int n, int start, int stride, int count, int cap, int bonus)
{
    if (arr == 0 || n <= 0 || count <= 0 || stride == 0) {
        return 0;
    }

    if (start < 0 || start >= n) {
        return 0;
    }

    long long max_steps;
    if (stride > 0) {
        max_steps = ((long long)(n - 1 - start) / (long long)stride) + 1;
    } else {
        max_steps = ((long long)start / (-(long long)stride)) + 1;
    }

    int total = count;
    if (max_steps < (long long)total) {
        total = (int)max_steps;
    }
    if (total <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    long long idx = start;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)total);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t v = __riscv_vlse32_v_i32m1(arr + (ptrdiff_t)idx, byte_stride, vl);

        vint32m1_t contrib = v;
        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(v, cap, vl);
        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(v, -cap, vl);
        vbool32_t m_lt_only = __riscv_vmand_mm_b32(m_lt, __riscv_vmnot_m_b32(m_gt, vl), vl);

        contrib = __riscv_vmerge_vxm_i32m1(contrib, cap, m_gt, vl);
        contrib = __riscv_vmerge_vxm_i32m1(contrib, -cap, m_lt_only, vl);

        vint32m1_t lsb = __riscv_vand_vx_i32m1(v, 1, vl);
        vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(lsb, 0, vl);
        vint32m1_t vbonus = __riscv_vmv_v_x_i32m1(-bonus, vl);
        vbonus = __riscv_vmerge_vxm_i32m1(vbonus, bonus, m_even, vl);
        contrib = __riscv_vadd_vv_i32m1(contrib, vbonus, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, contrib, vl);

        i += (int)vl;
        idx += (long long)stride * (long long)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int acc = 0;
    __riscv_vse32_v_i32m1(&acc, vsum, 1);
    return acc;
}
