/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5691
 * Dataset record id: teacher::codenet_e7e08a976284992c_simple_seed::grounded_direct_v1
 * sample_id: codenet_e7e08a976284992c_simple_seed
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
void build_sorted_padded_digits(const int *A, int n, int L, int *out) {
    int x = n > 0 ? A[n - 1] : 0;
    if (x < 0) {
        x = -x;
    }
    for (int i = 0; i < L; ++i) {
        out[i] = x % 10;
        x /= 10;
    }
    for (int i = 0; i < L - 1; ++i) {
        for (int j = i + 1; j < L; ++j) {
            if (out[j] > out[i]) {
                int t = out[i];
                out[i] = out[j];
                out[j] = t;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_sorted_padded_digits(const int *A, int n, int L, int *out)
{
    int x = (n > 0) ? A[n - 1] : 0;
    if (x < 0) {
        x = -x;
    }

    int counts[10];
    for (int k = 0; k < 10; ++k) {
        counts[k] = 0;
    }

    for (int i = 0; i < L; ++i) {
        int d = x % 10;
        x /= 10;
        counts[d] += 1;
    }

    int pos = 0;
    for (int digit = 9; digit >= 0; --digit) {
        int c = counts[digit];
        while (c > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)c);
            vint32m1_t vdig = __riscv_vmv_v_x_i32m1((int32_t)digit, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out + pos), vdig, vl);
            pos += (int)vl;
            c -= (int)vl;
        }
    }
}
