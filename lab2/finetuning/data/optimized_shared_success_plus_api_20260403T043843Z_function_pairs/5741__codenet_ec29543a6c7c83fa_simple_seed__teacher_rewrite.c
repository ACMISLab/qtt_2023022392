/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5741
 * Dataset record id: teacher::codenet_ec29543a6c7c83fa_simple_seed::grounded_direct_v1
 * sample_id: codenet_ec29543a6c7c83fa_simple_seed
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
int zero_segment_and_score(int *row, int pos, int x, int a, int yes) {
    int solutions = 0;
    for (int j = pos; j > pos - x; --j) {
        int v = row[j];
        row[j] = (yes == 1) ? 0 : v;
    }
    solutions += (yes == 1) ? (a * x) : 0;
    return solutions;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int zero_segment_and_score(int *row, int pos, int x, int a, int yes)
{
    if (yes != 1) {
        return 0;
    }

    if (x > 0) {
        int start = pos - x + 1;
        int i = 0;
        while (i < x) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(x - i));
            vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8((int32_t *)(row + start + i), vz, vl);
            i += (int)vl;
        }
    }

    return a * x;
}
