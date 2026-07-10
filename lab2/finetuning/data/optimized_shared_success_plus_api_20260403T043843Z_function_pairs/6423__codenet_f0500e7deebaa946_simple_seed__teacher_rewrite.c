/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6423
 * Dataset record id: teacher::codenet_f0500e7deebaa946_simple_seed::skeleton_first_v1
 * sample_id: codenet_f0500e7deebaa946_simple_seed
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
    for (int i = 2; i <= nmax; ++i) {
        if (sosu[i] == 0) {
            for (int idx = i * 2; idx <= nmax * 2; idx += i) {
                sosu[idx] = 1;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void set(int nmax, int *restrict sosu)
{
    int limit = nmax * 2;

    for (int i = 2; i <= nmax; ++i) {
        if (sosu[i] == 0) {
            int idx = i * 2;
            if (idx > limit) continue;

            const ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);
            while (idx <= limit) {
                const int remaining = limit - idx;
                const int nstores = remaining / i + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)nstores);
                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(sosu + idx), stride_bytes, vone, vl);
                idx += (int)vl * i;
            }
        }
    }
}
