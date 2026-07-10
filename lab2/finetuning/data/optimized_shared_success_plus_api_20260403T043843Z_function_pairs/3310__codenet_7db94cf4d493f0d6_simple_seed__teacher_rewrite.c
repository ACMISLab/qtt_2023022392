/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3310
 * Dataset record id: teacher::codenet_7db94cf4d493f0d6_simple_seed::grounded_direct_v1
 * sample_id: codenet_7db94cf4d493f0d6_simple_seed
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
void mark_composites_simple(int *isPrime, int max_n, int base) {
    if (base <= 1) {
        return;
    }
    for (int j = base + base; j < max_n; j += base) {
        isPrime[j] = isPrime[j] - isPrime[j];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composites_simple(int *isPrime, int max_n, int base)
{
    if (base <= 1) {
        return;
    }

    int j = base + base;
    if (j >= max_n) {
        return;
    }

    const ptrdiff_t stride_bytes = (ptrdiff_t)base * (ptrdiff_t)sizeof(int);

    while (j < max_n) {
        int elems = (max_n - j + base - 1) / base;

        size_t vl = __riscv_vsetvl_e32m1((size_t)elems);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsse32_v_i32m1((int32_t *)(isPrime + j), stride_bytes, vz, vl);

        j += (int)vl * base;
    }
}
