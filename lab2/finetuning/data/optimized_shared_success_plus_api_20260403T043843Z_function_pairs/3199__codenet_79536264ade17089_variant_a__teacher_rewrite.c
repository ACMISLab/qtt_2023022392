/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3199
 * Dataset record id: teacher::codenet_79536264ade17089_variant_a::grounded_direct_v1
 * sample_id: codenet_79536264ade17089_variant_a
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
int build_factor_complexity_scores(const int *input, int n, int max_value, int *spf, int *scores) {
    if (n <= 0) {
        return 0;
    }
    if (max_value < 2) {
        for (int i = 0; i < n; ++i) {
            scores[i] = 0;
        }
        return 0;
    }

    for (int i = 0; i <= max_value; ++i) {
        spf[i] = 0;
    }

    for (int i = 2; i <= max_value; ++i) {
        if (spf[i] == 0) {
            spf[i] = i;
            for (int j = i + i; j <= max_value; j += i) {
                if (spf[j] == 0) {
                    spf[j] = i;
                }
            }
        }
    }

    int total = 0;
    for (int idx = 0; idx < n; ++idx) {
        int x = input[idx];
        if (x < 2 || x > max_value) {
            scores[idx] = 0;
            continue;
        }

        int distinct = 0;
        int last = 0;
        while (x > 1) {
            int f = spf[x];
            if (f == 0) {
                f = x;
            }
            if (f != last) {
                ++distinct;
                last = f;
            }
            x /= f;
            while (x > 1 && x % f == 0) {
                x /= f;
            }
        }

        if ((input[idx] & 1) == 0) {
            scores[idx] = distinct * 2;
        } else {
            scores[idx] = distinct;
        }
        total += scores[idx];
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_factor_complexity_scores(const int *input, int n, int max_value, int *spf, int *scores)
{
    if (n <= 0) {
        return 0;
    }
    if (max_value < 2) {
        for (int i = 0; i < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(scores + i, vz, vl);
            i += (int)vl;
        }
        return 0;
    }

    for (int i = 0; i <= max_value;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(max_value + 1 - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(spf + i, vz, vl);
        i += (int)vl;
    }

    for (int i = 2; i <= max_value; ++i) {
        if (spf[i] == 0) {
            spf[i] = i;
            for (int j = i + i; j <= max_value; j += i) {
                if (spf[j] == 0) {
                    spf[j] = i;
                }
            }
        }
    }

    for (int idx = 0; idx < n; ++idx) {
        int x0 = input[idx];
        int x = x0;
        int score;

        if (x < 2 || x > max_value) {
            score = 0;
        } else {
            int distinct = 0;
            int last = 0;
            while (x > 1) {
                int f = spf[x];
                if (f == 0) {
                    f = x;
                }
                if (f != last) {
                    ++distinct;
                    last = f;
                }
                x /= f;
                while (x > 1 && x % f == 0) {
                    x /= f;
                }
            }
            score = ((x0 & 1) == 0) ? (distinct * 2) : distinct;
        }

        scores[idx] = score;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    int step = (int)vlmax;
    int vec_n = (step > 0) ? (n / step) * step : 0;

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    int i = 0;
    for (; i < vec_n; i += step) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(scores + i), vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
    }

    vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vz, vlmax);
    int32_t total = __riscv_vmv_x_s_i32m1_i32(vsum);

    for (; i < n; ++i) {
        total += scores[i];
    }

    return (int)total;
}
