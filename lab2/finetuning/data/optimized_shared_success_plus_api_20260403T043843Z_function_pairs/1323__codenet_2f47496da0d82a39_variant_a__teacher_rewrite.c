/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1323
 * Dataset record id: teacher::codenet_2f47496da0d82a39_variant_a::grounded_direct_v1
 * sample_id: codenet_2f47496da0d82a39_variant_a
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
int circular_threshold_accumulate(const int *a, int n, int start, int step, int threshold, long long *accum)
{
    if (a == 0 || n <= 0 || step <= 0 || accum == 0) {
        if (accum != 0) {
            *accum = 0;
        }
        return 0;
    }

    int idx = start % n;
    if (idx < 0) {
        idx += n;
    }

    int visited = 0;
    int selected = 0;
    long long sum = 0;

    while (visited < n) {
        int v = *(a + idx);
        if (v >= threshold) {
            sum += (long long)v;
            selected++;
        } else {
            sum -= (long long)(threshold - v);
        }

        idx += step;
        idx %= n;
        visited++;
    }

    *accum = sum;
    return selected;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int circular_threshold_accumulate(const int *a, int n, int start, int step,
                                  int threshold, long long *accum)
{
    if (a == 0 || n <= 0 || step <= 0 || accum == 0) {
        if (accum != 0) {
            *accum = 0;
        }
        return 0;
    }

    int idx = start % n;
    if (idx < 0) {
        idx += n;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t sum_acc = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint32m1_t sel_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int visited = 0;
    while (visited < n) {
        int remaining = n - visited;
        int max_no_wrap = (n - 1 - idx) / step + 1;
        int seg = (remaining < max_no_wrap) ? remaining : max_no_wrap;

        int done = 0;
        while (done < seg) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(seg - done));
            const int32_t *base = (const int32_t *)(a + idx + done * step);

            vint32m1_t vv = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
            vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vv, threshold, vl);

            vint32m1_t diff = __riscv_vsub_vx_i32m1(vv, threshold, vl);
            vint32m1_t zero32 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t addend = __riscv_vmerge_vxm_i32m1(zero32, threshold, m_ge, vl);
            vint32m1_t contrib32 = __riscv_vadd_vv_i32m1(diff, addend, vl);

            sum_acc = __riscv_vadd_vv_i64m2(sum_acc, __riscv_vwadd_vx_i64m2(contrib32, 0, vl), vl);

            vint32m1_t sel01 = __riscv_vmerge_vxm_i32m1(zero32, 1, m_ge, vl);
            sel_acc = __riscv_vadd_vv_i32m1(sel_acc, sel01, vl);

            done += (int)vl;
        }

        visited += seg;
        int64_t next = (int64_t)idx + (int64_t)step * (int64_t)seg;
        next %= (int64_t)n;
        idx = (int)next;
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(sum_acc, vzero64, vlmax);

    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vsel = __riscv_vredsum_vs_i32m1_i32m1(sel_acc, vzero32, vlmax);

    *accum = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
    return __riscv_vmv_x_s_i32m1_i32(vsel);
}
