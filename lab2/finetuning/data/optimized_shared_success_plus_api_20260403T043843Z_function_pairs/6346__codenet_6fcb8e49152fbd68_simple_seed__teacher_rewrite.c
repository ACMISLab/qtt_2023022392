/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6346
 * Dataset record id: teacher::codenet_6fcb8e49152fbd68_simple_seed::skeleton_first_v1
 * sample_id: codenet_6fcb8e49152fbd68_simple_seed
 * split: train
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
int solve(int a, int d, int n, const int *restrict is_prime) {
    int count = 0;
    int idx = a;
    while (count != n) {
        count += (is_prime[idx] != 0);
        idx += d;
    }
    return idx - d;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(int a, int d, int n, const int *restrict is_prime) {
    int count = 0;
    int idx = a;

    if (n == 0) {
        return idx - d;
    }

    const int32_t *base = (const int32_t *)is_prime;
    const ptrdiff_t stride = (ptrdiff_t)d * (ptrdiff_t)sizeof(int32_t);

    for (;;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)4096);

        vint32m1_t v = (d == 1) ? __riscv_vle32_v_i32m1(base + idx, vl)
                                 : __riscv_vlse32_v_i32m1(base + idx, stride, vl);

        vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        vint32m1_t inc =
            __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, nz, vl);

        vint32m1_t red =
            __riscv_vredsum_vs_i32m1_i32m1(inc, __riscv_vmv_v_x_i32m1(0, vl), vl);
        int32_t block_sum = 0;
        __riscv_vse32_v_i32m1(&block_sum, red, __riscv_vsetvl_e32m1(1));

        const int remaining = n - count;
        if ((int)block_sum < remaining) {
            count += (int)block_sum;
            idx += (int)vl * d;
            continue;
        }

        for (size_t j = 0; j < vl; ++j) {
            const int pos = idx + (int)j * d;
            count += (is_prime[pos] != 0);
            if (count == n) {
                return pos;
            }
        }

        idx += (int)vl * d;
    }
}
