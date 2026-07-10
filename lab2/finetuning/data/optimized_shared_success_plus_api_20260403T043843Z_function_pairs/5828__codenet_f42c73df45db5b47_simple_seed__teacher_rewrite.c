/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5828
 * Dataset record id: teacher::codenet_f42c73df45db5b47_simple_seed::grounded_direct_v1
 * sample_id: codenet_f42c73df45db5b47_simple_seed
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
int mark_segment_and_accumulate(int *row, int j, int nj, int num) {
    int len = nj - j + 1;
    int point = 0;
    if (len >= 3) {
        for (int k = j; k <= nj; ++k) {
            int v = row[k];
            row[k] = v - v - 1;
        }
        point = num * len;
    }
    return point;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_segment_and_accumulate(int *row, int j, int nj, int num)
{
    int len = nj - j + 1;
    if (len < 3) {
        return 0;
    }

    int32_t *base = (int32_t *)(row + j);
    int n = len;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1(base + i, vneg1, vl);
        i += (int)vl;
    }

    return num * len;
}
