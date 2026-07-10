/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3236
 * Dataset record id: teacher::codenet_7aa97d5eaa12913b_variant_a::grounded_direct_v1
 * sample_id: codenet_7aa97d5eaa12913b_variant_a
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
int reduce_strided_windows(const unsigned char *active, const int *data, int n, int *scores, int max_scores)
{
    int written = 0;
    int global_sum = 0;

    for (int i = 0; i < n; ++i) {
        if (!active[i]) {
            continue;
        }

        int step = i + 1;
        int local = 0;
        for (int j = i; j < n; j += step) {
            int v = data[j];
            if ((j - i) >= (step << 2)) {
                local += v / 2;
            } else if (v >= 0) {
                local += v;
            } else {
                local -= v;
            }
        }

        if (written < max_scores) {
            scores[written] = local;
        }
        global_sum += local;
        written++;
    }

    for (int k = 1; k < written && k < max_scores; ++k) {
        scores[k] -= scores[k - 1];
    }

    return global_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_windows(const unsigned char *active, const int *data, int n, int *scores,
                           int max_scores)
{
    int written = 0;
    int global_sum = 0;

    for (int i = 0; i < n; ++i) {
        if (!active[i]) {
            continue;
        }

        const int step = i + 1;
        int local = 0;

        int j = i;
        for (int t = 0; t < 4 && j < n; ++t, j += step) {
            int v = data[j];
            local += (v >= 0) ? v : -v;
        }

        if (j < n) {
            int remaining = (n - j + step - 1) / step;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            const ptrdiff_t stride_bytes = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
            const int *ptr = data + j;
            int cnt = remaining;

            while (cnt > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)cnt);
                vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)ptr, stride_bytes, vl);

                vint32m1_t shifted = __riscv_vsra_vx_i32m1(v, 1, vl);
                vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
                vint32m1_t odd = __riscv_vand_vx_i32m1(v, 1, vl);
                vint32m1_t bias = __riscv_vand_vv_i32m1(odd, sign, vl);
                vint32m1_t half = __riscv_vadd_vv_i32m1(shifted, bias, vl);

                vacc = __riscv_vadd_vv_i32m1(vacc, half, vl);
                ptr += (ptrdiff_t)vl * (ptrdiff_t)step;
                cnt -= (int)vl;
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            int32_t sum_scalar = 0;
            __riscv_vse32_v_i32m1(&sum_scalar, vsum, 1);
            local += (int)sum_scalar;
        }

        if (written < max_scores) {
            scores[written] = local;
        }
        global_sum += local;
        written++;
    }

    for (int k = 1; k < written && k < max_scores; ++k) {
        scores[k] -= scores[k - 1];
    }

    return global_sum;
}
