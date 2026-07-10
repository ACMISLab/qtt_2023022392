/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1684
 * Dataset record id: teacher::codenet_3bfd3f362dba5634_simple_seed::grounded_direct_v1
 * sample_id: codenet_3bfd3f362dba5634_simple_seed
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
int compute_column_majority_score(const int *senbei, int r, int c, int d) {
    int ret = 0;
    if (d != r) {
        return 0;
    }
    for (int i = 0; i < c; ++i) {
        int t = 0;
        for (int j = 0; j < r; ++j) {
            t += senbei[j * c + i];
        }
        int other = r - t;
        ret += (t > other) ? t : other;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_column_majority_score(const int *senbei, int r, int c, int d)
{
    if (d != r) {
        return 0;
    }

    if (c <= 0) {
        return 0;
    }

    const size_t cols = (size_t)c;
    const size_t vlmax = __riscv_vsetvlmax_e32m1();

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    size_t i = 0;
    const size_t vec_end = (vlmax > 0) ? (cols / vlmax) * vlmax : 0;

    for (; i < vec_end; i += vlmax) {
        vint32m1_t sum = __riscv_vmv_v_x_i32m1(0, vlmax);
        const int *basep = senbei + i;

        for (int j = 0; j < r; ++j) {
            const int *rowp = basep + (size_t)j * cols;
            vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vlmax);
            sum = __riscv_vadd_vv_i32m1(sum, v, vlmax);
        }

        vint32m1_t other = __riscv_vrsub_vx_i32m1(sum, r, vlmax);
        vint32m1_t mx = __riscv_vmax_vv_i32m1(sum, other, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, mx, vlmax);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int ret = __riscv_vmv_x_s_i32m1_i32(vred);

    for (int col = (int)i; col < c; ++col) {
        int t = 0;
        for (int j = 0; j < r; ++j) {
            t += senbei[j * c + col];
        }
        int other = r - t;
        ret += (t > other) ? t : other;
    }

    return ret;
}
