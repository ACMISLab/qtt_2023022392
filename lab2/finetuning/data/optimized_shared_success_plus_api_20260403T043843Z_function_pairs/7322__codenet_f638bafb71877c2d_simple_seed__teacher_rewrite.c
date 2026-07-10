/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7322
 * Dataset record id: teacher::codenet_f638bafb71877c2d_simple_seed::grounded_direct_v1
 * sample_id: codenet_f638bafb71877c2d_simple_seed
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
void sieve_mark_composites(unsigned char *restrict is_p, int max_n) {
    for (int i = 0; i <= max_n; ++i) {
        is_p[i] = 1;
    }
    for (int i = 2; i <= max_n / i; ++i) {
        if (is_p[i]) {
            for (int j = i + i; j <= max_n; j += i) {
                is_p[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_composites(unsigned char *restrict is_p, int max_n)
{
    if (max_n < 0) return;

    const size_t nbytes = (size_t)max_n + 1u;

    // Initialize the entire sieve array to 1.
    size_t i = 0;
    while (i < nbytes) {
        const size_t vl = __riscv_vsetvl_e8m8(nbytes - i);
        const vuint8m8_t vone = __riscv_vmv_v_x_u8m8((uint8_t)1, vl);
        __riscv_vse8_v_u8m8((uint8_t *)(is_p + i), vone, vl);
        i += vl;
    }

    // Mark composites with strided vector stores.
    for (int p = 2; p <= max_n / p; ++p) {
        if (!is_p[p]) continue;

        const int start = p + p;
        if (start > max_n) continue;

        const size_t cnt = (size_t)((max_n - start) / p + 1);
        const ptrdiff_t stride = (ptrdiff_t)p;
        uint8_t *base = (uint8_t *)(is_p + start);

        size_t done = 0;
        while (done < cnt) {
            const size_t vl = __riscv_vsetvl_e8m8(cnt - done);
            const vuint8m8_t vzero = __riscv_vmv_v_x_u8m8((uint8_t)0, vl);
            __riscv_vsse8_v_u8m8(base + (ptrdiff_t)done * stride, stride, vzero, vl);
            done += vl;
        }
    }
}
