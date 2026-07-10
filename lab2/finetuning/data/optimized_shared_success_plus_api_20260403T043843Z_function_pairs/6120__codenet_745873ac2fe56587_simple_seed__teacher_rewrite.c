/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6120
 * Dataset record id: teacher::codenet_745873ac2fe56587_simple_seed::whitelist_strict_v1
 * sample_id: codenet_745873ac2fe56587_simple_seed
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
void seive(int m, unsigned char *restrict isPrime) {
    for (int i = 2; i < m; ++i) {
        isPrime[i] = 1;
    }
    for (int i = 2; i * i < m; ++i) {
        if (isPrime[i]) {
            for (int j = i * 2; j < m; j += i) {
                isPrime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seive(int m, unsigned char *restrict isPrime) {
    if (m <= 2) {
        return;
    }

    const size_t n = (size_t)m;
    const size_t vlmax = __riscv_vsetvlmax_e8m1();
    const vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vlmax);
    const vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vlmax);

    for (size_t idx = 2; idx < n;) {
        const size_t vl = __riscv_vsetvl_e8m1(n - idx);
        __riscv_vse8_v_u8m1(isPrime + idx, vone, vl);
        idx += vl;
    }

    for (int i = 2; i * i < m; ++i) {
        if (isPrime[i]) {
            const size_t step = (size_t)i;
            for (size_t j = step * 2; j < n;) {
                const size_t remaining = (n - j + step - 1) / step;
                const size_t vl = __riscv_vsetvl_e8m1(remaining);
                __riscv_vsse8_v_u8m1(isPrime + j, (ptrdiff_t)step, vzero, vl);
                j += vl * step;
            }
        }
    }
}
