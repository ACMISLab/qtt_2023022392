/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5765
 * Dataset record id: teacher::codenet_ee5d7d947ae8b990_simple_seed::grounded_direct_v1
 * sample_id: codenet_ee5d7d947ae8b990_simple_seed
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
int simple_seed(int n, _Bool *restrict is_prime)
{
    int p = 0;
    int limit = 2 * n;

    for (int i = 0; i <= limit; ++i) {
        is_prime[i] = 1;
    }
    if (limit >= 0) {
        is_prime[0] = 0;
    }
    if (limit >= 1) {
        is_prime[1] = 0;
    }

    for (int i = 2; i <= limit; ++i) {
        _Bool prime = is_prime[i];
        p += prime ? 1 : 0;
        for (int j = i + i; j <= limit; j += i) {
            is_prime[j] = prime ? 0 : is_prime[j];
        }
    }

    return p;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int n, _Bool *restrict is_prime)
{
    int limit = 2 * n;
    if (limit < 0) return 0;

    size_t count = (size_t)limit + 1u;

    void *malloc(size_t);
    void free(void *);
    int32_t *flags = (int32_t *)malloc(count * sizeof(int32_t));
    if (!flags) {
        int p = 0;
        for (int i = 0; i <= limit; ++i) is_prime[i] = 1;
        is_prime[0] = 0;
        if (limit >= 1) is_prime[1] = 0;
        for (int i = 2; i <= limit; ++i) {
            _Bool prime = is_prime[i];
            p += prime ? 1 : 0;
            if (prime) {
                for (int j = i + i; j <= limit; j += i) is_prime[j] = 0;
            }
        }
        return p;
    }

    for (size_t i = 0; i < count;) {
        size_t vl = __riscv_vsetvl_e32m8(count - i);
        vint32m8_t v1 = __riscv_vmv_v_x_i32m8(1, vl);
        __riscv_vse32_v_i32m8(flags + i, v1, vl);
        i += vl;
    }
    flags[0] = 0;
    if (limit >= 1) flags[1] = 0;

    for (int i = 2; i <= limit; ++i) {
        if (flags[i]) {
            for (int j = i + i; j <= limit; j += i) flags[j] = 0;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (size_t i = 2; i < count;) {
        size_t vl = __riscv_vsetvl_e32m1(count - i);
        vint32m1_t v = __riscv_vle32_v_i32m1(flags + i, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        i += vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t p = 0;
    __riscv_vse32_v_i32m1(&p, red, 1);

    for (int i = 0; i <= limit; ++i) is_prime[i] = (_Bool)(flags[i] != 0);
    free(flags);
    return (int)p;
}
