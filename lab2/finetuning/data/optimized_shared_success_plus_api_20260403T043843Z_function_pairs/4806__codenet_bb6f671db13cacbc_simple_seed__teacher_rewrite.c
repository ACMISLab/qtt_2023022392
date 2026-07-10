/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4806
 * Dataset record id: teacher::codenet_bb6f671db13cacbc_simple_seed::grounded_direct_v1
 * sample_id: codenet_bb6f671db13cacbc_simple_seed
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
long long simple_seed_min_max(int t, int *restrict v, int n, long long ret) {
    enum { MIN = 0, MAX = 1 };

    if (t == MIN || t == MAX) {
        for (int i = 0; i < n - 1; ++i) {
            for (int j = i + 1; j < n; ++j) {
                if (v[j] < v[i]) {
                    int tmp = v[i];
                    v[i] = v[j];
                    v[j] = tmp;
                }
            }
        }

        if (t == MIN) {
            for (int i = 0; i < n; ++i) {
                ret = ret * 10 + (long long)v[i];
            }
        }
    }

    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long simple_seed_min_max(int t, int *restrict v, int n, long long ret)
{
    enum { MIN = 0, MAX = 1 };

    if (t == MIN || t == MAX) {
        size_t vlmax = __riscv_vsetvlmax_e32m1();

        for (int i = 0; i < n - 1; ++i) {
            int min_idx = i;
            int min_val = v[i];

            int j = i + 1;
            vint32m1_t vmin = __riscv_vmv_v_x_i32m1(min_val, vlmax);
            while (j < n) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
                vint32m1_t x = __riscv_vle32_v_i32m1((const int32_t *)(v + j), vl);
                vmin = __riscv_vmin_vv_i32m1(vmin, x, vl);
                j += (int)vl;
            }

            vint32m1_t vinit = __riscv_vmv_v_x_i32m1(min_val, vlmax);
            vint32m1_t red = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinit, vlmax);
            min_val = (int)__riscv_vmv_x_s_i32m1_i32(red);

            if (min_val != v[i]) {
                j = i + 1;
                while (j < n) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
                    vint32m1_t x = __riscv_vle32_v_i32m1((const int32_t *)(v + j), vl);
                    vbool32_t m = __riscv_vmseq_vx_i32m1_b32(x, min_val, vl);
                    long pos = __riscv_vfirst_m_b32(m, vl);
                    if (pos >= 0) {
                        min_idx = j + (int)pos;
                        break;
                    }
                    j += (int)vl;
                }
            }

            if (min_idx != i) {
                int tmp = v[i];
                v[i] = v[min_idx];
                v[min_idx] = tmp;
            }
        }

        if (t == MIN) {
            for (int i = 0; i < n; ++i) {
                ret = ret * 10 + (long long)v[i];
            }
        }
    }

    return ret;
}
