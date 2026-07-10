/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7315
 * Dataset record id: teacher::codenet_d2e5b45781334610_simple_seed::grounded_direct_v1
 * sample_id: codenet_d2e5b45781334610_simple_seed
 * split: test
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
void place_yellow_prefix(const int *a, int *tmp, int p, int yellow) {
    int i;
    if (p <= 0) {
        return;
    }
    for (i = 0; i < p - 1; ++i) {
        tmp[i] = a[i];
    }
    tmp[p - 1] = yellow;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void place_yellow_prefix(const int *a, int *tmp, int p, int yellow) {
    if (p <= 0) {
        return;
    }

    const int n = p - 1;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t va = __riscv_vle32_v_i32m8(a + i, vl);
        __riscv_vse32_v_i32m8(tmp + i, va, vl);
        i += (int)vl;
    }

    tmp[p - 1] = yellow;
}
