/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5712
 * Dataset record id: teacher::codenet_e97071bc071afbd8_simple_seed::grounded_direct_v1
 * sample_id: codenet_e97071bc071afbd8_simple_seed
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
void set(int nmax, int *restrict sosu) {
    const int limit = nmax * 2;
    for (int i = 2; i <= nmax; ++i) {
        const int active = (sosu[i] == 0);
        for (int k = i * 2; k <= limit; k += i) {
            sosu[k] = active ? 1 : sosu[k];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void set(int nmax, int *restrict sosu) {
    const int limit = nmax * 2;
    if (nmax < 2) {
        return;
    }

    for (int i = 2; i <= nmax; ++i) {
        if (sosu[i] != 0) {
            continue;
        }

        int k = i * 2;
        int count = limit / i - 1;
        ptrdiff_t stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
        while (count > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)count);
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(sosu + k), stride, vone, vl);
            k += (int)vl * i;
            count -= (int)vl;
        }
    }
}
