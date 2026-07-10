/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3829
 * Dataset record id: teacher::codenet_92d17991140cbe4d_simple_seed::grounded_direct_v1
 * sample_id: codenet_92d17991140cbe4d_simple_seed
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
int make(const int *f_vals, int n, int M, int *x, int *y, int *y_count) {
    int i = 1;
    int x_count = 0;
    int odd_count = 0;
    while (i < n && f_vals[i] < M) {
        int v = f_vals[i];
        x[x_count] = v;
        y[odd_count] = v;
        x_count += 1;
        odd_count += (v % 2 != 0);
        i += 1;
    }
    *y_count = odd_count;
    return x_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int make(const int *f_vals, int n, int M, int *x, int *y, int *y_count)
{
    int i = 1;
    int x_count = 0;
    int odd_count = 0;

    while (i < n) {
        int remaining = n - i;
        size_t vl = __riscv_vsetvl_e32m8((size_t)remaining);
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(f_vals + i), vl);

        vbool4_t m_ge = __riscv_vmsge_vx_i32m8_b4(v, M, vl);
        long first_ge = __riscv_vfirst_m_b4(m_ge, vl);
        size_t k = (first_ge >= 0) ? (size_t)first_ge : vl;

        if (k == 0) {
            break;
        }

        size_t vl2 = __riscv_vsetvl_e32m8(k);
        __riscv_vse32_v_i32m8((int32_t *)(x + x_count), v, vl2);

        for (size_t j = 0; j < k; ++j) {
            int vv = f_vals[i + (int)j];
            y[odd_count] = vv;
            odd_count += ((vv & 1) != 0);
        }

        x_count += (int)k;
        i += (int)k;

        if (k < vl) {
            break;
        }
    }

    *y_count = odd_count;
    return x_count;
}
