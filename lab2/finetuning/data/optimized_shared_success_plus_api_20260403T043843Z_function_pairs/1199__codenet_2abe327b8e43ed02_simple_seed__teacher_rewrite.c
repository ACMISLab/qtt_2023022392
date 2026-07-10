/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1199
 * Dataset record id: teacher::codenet_2abe327b8e43ed02_simple_seed::grounded_direct_v1
 * sample_id: codenet_2abe327b8e43ed02_simple_seed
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
void init_prime_flags(int *p, int N) {
    for (int i = 0; i <= N; ++i) {
        p[i] = (i > 1);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_prime_flags(int *p, int N)
{
    if (N < 0) {
        return;
    }

    p[0] = 0;
    if (N >= 1) {
        p[1] = 0;
    }
    if (N < 2) {
        return;
    }

    size_t len = (size_t)N + 1u;
    int32_t *base = (int32_t *)p + 2;
    len -= 2;

    for (size_t i = 0; i < len;) {
        size_t vl = __riscv_vsetvl_e32m1(len - i);
        vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(base + i, v1, vl);
        i += vl;
    }
}
