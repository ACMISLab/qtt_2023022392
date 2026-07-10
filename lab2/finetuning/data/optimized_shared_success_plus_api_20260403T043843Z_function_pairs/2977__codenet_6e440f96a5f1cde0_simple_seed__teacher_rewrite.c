/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2977
 * Dataset record id: teacher::codenet_6e440f96a5f1cde0_simple_seed::grounded_direct_v1
 * sample_id: codenet_6e440f96a5f1cde0_simple_seed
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
void sort(int *restrict a, int n) {
    for (int i = 0; i < n - 1; ++i) {
        for (int j = n - 1; j > i; --j) {
            if (a[j - 1] > a[j]) {
                int t = a[j - 1];
                a[j - 1] = a[j];
                a[j] = t;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sort(int *restrict a, int n)
{
    if (n <= 1) return;

    int32_t *base = (int32_t *)a;

    for (int i = 1; i < n; ++i) {
        int32_t key = base[i];

        if (base[i - 1] <= key) {
            continue;
        }

        int pos = 0;
        int k = i - 1;
        while (k >= 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(k + 1));
            int s = k + 1 - (int)vl;

            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(base + s), vl);
            vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, key, vl);
            size_t cnt_le = __riscv_vcpop_m_b32(m_le, vl);

            if (cnt_le != 0) {
                pos = s + (int)cnt_le;
                break;
            }
            k = s - 1;
        }

        int kk = i - 1;
        while (kk >= pos) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(kk - pos + 1));
            int s = kk + 1 - (int)vl;

            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(base + s), vl);
            __riscv_vse32_v_i32m1(base + s + 1, v, vl);

            kk -= (int)vl;
        }

        base[pos] = key;
    }
}
