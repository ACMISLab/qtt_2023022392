/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7139
 * Dataset record id: teacher::codenet_e5c4edd1cae40b0e_simple_seed::grounded_direct_v1
 * sample_id: codenet_e5c4edd1cae40b0e_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int clear_run_if_len_ge3(int *restrict stage_row, int j, int len) {
    int delta = 0;
    int hit = (len >= 3);
    delta += hit ? stage_row[j] * len : 0;
    for (int k = 0; k < (hit ? len : 0); ++k) {
        stage_row[j + k] = 0;
    }
    return delta;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_run_if_len_ge3(int *restrict stage_row, int j, int len)
{
    if (len < 3) return 0;

    int delta = stage_row[j] * len;

    int32_t *base = (int32_t *)stage_row + j;
    size_t n = (size_t)len;
    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8(n - i);
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8(base + i, vz, vl);
        i += vl;
    }

    return delta;
}
