/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1420
 * Dataset record id: teacher::codenet_32e7deb44b2eed34_variant_a::grounded_direct_v1
 * sample_id: codenet_32e7deb44b2eed34_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int collect_base_contributors(const int *x, int n, int threshold, int *selected, unsigned char *masked, long long *reduced_sum) {
    int count = 0;
    long long sum = 0;

    if (n <= 1) {
        if (reduced_sum) {
            *reduced_sum = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        masked[i] = 0;
    }

    masked[0] = 1;
    for (int i = 1; i < n; ++i) {
        int base = *(x + i);
        if (!masked[i] && base > threshold) {
            selected[count++] = i;
            sum += base;
            for (int j = i + i; j < n; j += i) {
                if (*(x + j) <= base) {
                    masked[j] = 1;
                }
            }
        }
    }

    if (reduced_sum) {
        *reduced_sum = sum;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_base_contributors(const int *x, int n, int threshold, int *selected, unsigned char *masked, long long *reduced_sum)
{
    int count = 0;

    if (n <= 1) {
        if (reduced_sum) {
            *reduced_sum = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        masked[i] = 0;
    }
    masked[0] = 1;

    int64_t *contrib = (int64_t *)__builtin_alloca((size_t)n * sizeof(int64_t));
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vint64m1_t vz = __riscv_vmv_v_x_i64m1((int64_t)0, vl);
        __riscv_vse64_v_i64m1(contrib + i, vz, vl);
        i += (int)vl;
    }

    for (int i = 1; i < n; ++i) {
        int base = *(x + i);
        if (!masked[i] && base > threshold) {
            selected[count++] = i;
            contrib[i] = (int64_t)base;
            for (int j = i + i; j < n; j += i) {
                if (*(x + j) <= base) {
                    masked[j] = 1;
                }
            }
        }
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vint64m1_t acc = __riscv_vmv_v_x_i64m1((int64_t)0, vlmax);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vint64m1_t v = __riscv_vle64_v_i64m1(contrib + i, vl);
        acc = __riscv_vadd_vv_i64m1(acc, v, vl);
        i += (int)vl;
    }
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1((int64_t)0, vlmax);
    acc = __riscv_vredsum_vs_i64m1_i64m1(acc, vzero, vlmax);
    int64_t sum64 = 0;
    __riscv_vse64_v_i64m1(&sum64, acc, (size_t)1);

    if (reduced_sum) {
        *reduced_sum = (long long)sum64;
    }
    return count;
}
