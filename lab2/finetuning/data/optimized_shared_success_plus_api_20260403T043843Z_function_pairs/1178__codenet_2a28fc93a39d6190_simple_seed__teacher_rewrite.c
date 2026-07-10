/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1178
 * Dataset record id: teacher::codenet_2a28fc93a39d6190_simple_seed::grounded_direct_v1
 * sample_id: codenet_2a28fc93a39d6190_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int paint_row_segment(int *pazzle_row, int cols, int cur, int segment_len) {
    int start = cur;
    int end = cur + segment_len;
    if (start < 0) start = 0;
    if (end > cols) end = cols;
    int res = 0;
    for (int i = start; i < end; ++i) {
        res += pazzle_row[i];
        pazzle_row[i] = -1;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int paint_row_segment(int *pazzle_row, int cols, int cur, int segment_len)
{
    int start = cur;
    int end = cur + segment_len;
    if (start < 0) start = 0;
    if (end > cols) end = cols;
    if (end <= start) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(end - start));
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = start; i < end; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(end - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(pazzle_row + i), vl);

        vint32m1_t neg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(pazzle_row + i), neg1, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);

        i += (int)vl;
    }
    vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, acc0, vlmax);

    int32_t tmp[1];
    __riscv_vse32_v_i32m1(tmp, red, (size_t)1);
    return (int)tmp[0];
}
