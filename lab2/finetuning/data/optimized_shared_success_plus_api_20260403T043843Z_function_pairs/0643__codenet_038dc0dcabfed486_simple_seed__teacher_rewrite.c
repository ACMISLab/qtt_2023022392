/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0643
 * Dataset record id: teacher::codenet_038dc0dcabfed486_simple_seed::grounded_direct_v1
 * sample_id: codenet_038dc0dcabfed486_simple_seed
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
void GetPrime(int n, int *isprime) {
    for (int i = 0; i <= n; ++i) {
        isprime[i] = (i >= 2);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void GetPrime(int n, int *isprime) {
    if (n < 0) {
        return;
    }

    isprime[0] = 0;
    if (n < 1) {
        return;
    }
    isprime[1] = 0;

    for (int i = 2; i <= n;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i + 1));
        vint32m8_t v1 = __riscv_vmv_v_x_i32m8(1, vl);
        __riscv_vse32_v_i32m8((int32_t *)(isprime + i), v1, vl);
        i += (int)vl;
    }
}
