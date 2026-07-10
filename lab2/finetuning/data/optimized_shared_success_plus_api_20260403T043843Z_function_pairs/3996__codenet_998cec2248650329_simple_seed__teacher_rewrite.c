/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3996
 * Dataset record id: teacher::codenet_998cec2248650329_simple_seed::grounded_direct_v1
 * sample_id: codenet_998cec2248650329_simple_seed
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
void init(int N, int *restrict p) {
    for (int i = 0; i < N; ++i) {
        p[i] = 1;
    }
    if (N > 0) p[0] = 0;
    if (N > 1) p[1] = 0;
    for (int i = 2; (long long)i * i < N; ++i) {
        int is_prime = p[i] != 0;
        for (int j = i * i; j < N; j += i) {
            p[j] = is_prime ? 0 : p[j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int N, int *restrict p)
{
    if (N <= 0) return;

    for (int i = 0; i < N; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(N - i));
        vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)p + i, v1, vl);
        i += (int)vl;
    }

    p[0] = 0;
    if (N > 1) p[1] = 0;

    for (int i = 2; (long long)i * (long long)i < (long long)N; ++i) {
        if (p[i] == 0) {
            continue;
        }

        int step = i;
        ptrdiff_t bstride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);
        long long j = (long long)step * (long long)step;
        while (j < (long long)N) {
            size_t remaining = (size_t)(((long long)N - j + (long long)step - 1) / (long long)step);
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1((int32_t *)p + (ptrdiff_t)j, bstride, vz, vl);
            j += (long long)vl * (long long)step;
        }
    }
}
