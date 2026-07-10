/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3698
 * Dataset record id: teacher::codenet_8dd9fd9818004b67_variant_a::grounded_direct_v1
 * sample_id: codenet_8dd9fd9818004b67_variant_a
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
int build_strided_prime_profile(int n, int stride, int *smallest_factor, int *primes, long long *score_out) {
    int i;
    int prime_count = 0;
    long long running = 0;

    if (n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    for (i = 0; i < n; ++i) {
        smallest_factor[i] = 0;
        score_out[i] = 0;
    }
    if (n > 1) {
        smallest_factor[1] = 1;
    }

    for (i = 2; i < n; ++i) {
        if (smallest_factor[i] == 0) {
            smallest_factor[i] = i;
            primes[prime_count++] = i;
        }

        for (int j = 0; j < prime_count; ++j) {
            int p = primes[j];
            long long composite = (long long)i * (long long)p;
            if (composite >= n) {
                break;
            }
            smallest_factor[(int)composite] = p;
            if (p == smallest_factor[i]) {
                break;
            }
        }
    }

    for (i = 2; i < n; i += stride) {
        int f = smallest_factor[i];
        if (f == i) {
            running += i;
        } else if (((i / stride) & 1) == 0) {
            running += f;
        } else {
            running -= f;
        }
        score_out[i] = running;
    }

    for (i = 1; i < n; ++i) {
        if (score_out[i] == 0) {
            score_out[i] = score_out[i - 1];
        }
    }

    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_prime_profile(int n, int stride, int *smallest_factor, int *primes, long long *score_out)
{
    int i;
    int prime_count = 0;
    long long running = 0;

    if (n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(smallest_factor + i), vz, vl);
        i += (int)vl;
    }

    i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
        __riscv_vse64_v_i64m1((int64_t *)(score_out + i), vz, vl);
        i += (int)vl;
    }

    if (n > 1) {
        smallest_factor[1] = 1;
    }

    for (i = 2; i < n; ++i) {
        if (smallest_factor[i] == 0) {
            smallest_factor[i] = i;
            primes[prime_count++] = i;
        }

        for (int j = 0; j < prime_count; ++j) {
            int p = primes[j];
            long long composite = (long long)i * (long long)p;
            if (composite >= n) {
                break;
            }
            smallest_factor[(int)composite] = p;
            if (p == smallest_factor[i]) {
                break;
            }
        }
    }

    for (i = 2; i < n; i += stride) {
        int f = smallest_factor[i];
        if (f == i) {
            running += i;
        } else if (((i / stride) & 1) == 0) {
            running += f;
        } else {
            running -= f;
        }
        score_out[i] = running;
    }

    for (i = 1; i < n; ++i) {
        if (score_out[i] == 0) {
            score_out[i] = score_out[i - 1];
        }
    }

    return prime_count;
}
