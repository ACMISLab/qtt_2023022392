/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0994
 * Dataset record id: teacher::codenet_22bb0378f62ccfe5_simple_seed::grounded_direct_v1
 * sample_id: codenet_22bb0378f62ccfe5_simple_seed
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
int conv(const char *a, int n, const int *A) {
    int res = 0;
    for (int i = 0; i < n; ++i) {
        int d = 1;
        unsigned char c = (unsigned char)a[i];
        if (c >= '0' && c <= '9' && i + 1 < n) {
            d = (int)(c - '0');
            ++i;
            c = (unsigned char)a[i];
        }
        res += d * A[c];
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int conv(const char *a, int n, const int *A)
{
    if (n <= 0) return 0;

    int32_t terms[(size_t)n];
    int m = 0;

    for (int i = 0; i < n; ++i) {
        int d = 1;
        unsigned char c = (unsigned char)a[i];
        if (c >= (unsigned char)'0' && c <= (unsigned char)'9' && i + 1 < n) {
            d = (int)(c - (unsigned char)'0');
            ++i;
            c = (unsigned char)a[i];
        }
        terms[m++] = (int32_t)(d * A[c]);
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(terms + i, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        i += (int)vl;
    }

    vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t r = __riscv_vredsum_vs_i32m1_i32m1(vacc, z, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(r);
}
