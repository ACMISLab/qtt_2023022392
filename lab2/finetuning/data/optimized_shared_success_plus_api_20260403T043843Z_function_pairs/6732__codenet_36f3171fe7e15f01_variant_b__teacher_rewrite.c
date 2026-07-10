/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6732
 * Dataset record id: teacher::codenet_36f3171fe7e15f01_variant_b::grounded_direct_v1
 * sample_id: codenet_36f3171fe7e15f01_variant_b
 * split: val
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
int count_strict_increasing_digit_sum(int n, int target_sum) {
    if (n < 1 || n > 10 || target_sum < 0 || target_sum > 45) {
        return 0;
    }

    int prev[10][46];
    int curr[10][46];

    for (int d = 0; d < 10; ++d) {
        for (int s = 0; s <= 45; ++s) {
            prev[d][s] = 0;
            curr[d][s] = 0;
        }
    }

    for (int d = 0; d < 10; ++d) {
        if (d <= target_sum) {
            prev[d][d] = 1;
        }
    }

    for (int len = 2; len <= n; ++len) {
        for (int d = 0; d < 10; ++d) {
            for (int s = 0; s <= target_sum; ++s) {
                curr[d][s] = 0;
            }
        }

        for (int last = 0; last < 10; ++last) {
            for (int pd = 0; pd < last; ++pd) {
                for (int s = last; s <= target_sum; ++s) {
                    curr[last][s] += prev[pd][s - last];
                }
            }
        }

        for (int d = 0; d < 10; ++d) {
            for (int s = 0; s <= target_sum; ++s) {
                prev[d][s] = curr[d][s];
            }
        }
    }

    int res = 0;
    for (int last = 0; last < 10; ++last) {
        res += prev[last][target_sum];
    }

    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strict_increasing_digit_sum(int n, int target_sum)
{
    if (n < 1 || n > 10 || target_sum < 0 || target_sum > 45) {
        return 0;
    }

    int32_t prev[10][46];
    int32_t curr[10][46];

    for (int d = 0; d < 10; ++d) {
        int i = 0;
        while (i < 46) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(46 - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&prev[d][i], vz, vl);
            __riscv_vse32_v_i32m1(&curr[d][i], vz, vl);
            i += (int)vl;
        }
    }

    for (int d = 0; d < 10; ++d) {
        if (d <= target_sum) {
            prev[d][d] = 1;
        }
    }

    for (int len = 2; len <= n; ++len) {
        int count0 = target_sum + 1;

        for (int d = 0; d < 10; ++d) {
            int i = 0;
            while (i < count0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count0 - i));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1(&curr[d][i], vz, vl);
                i += (int)vl;
            }
        }

        for (int last = 0; last < 10; ++last) {
            if (last > target_sum) {
                continue;
            }
            int32_t *dst_base = &curr[last][last];
            int count = target_sum - last + 1;

            int i = 0;
            while (i < count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

                for (int pd = 0; pd < last; ++pd) {
                    const int32_t *src_base = &prev[pd][0];
                    vint32m1_t vsrc = __riscv_vle32_v_i32m1(src_base + i, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vsrc, vl);
                }

                __riscv_vse32_v_i32m1(dst_base + i, vacc, vl);
                i += (int)vl;
            }
        }

        for (int d = 0; d < 10; ++d) {
            int i = 0;
            while (i < count0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count0 - i));
                vint32m1_t v = __riscv_vle32_v_i32m1(&curr[d][i], vl);
                __riscv_vse32_v_i32m1(&prev[d][i], v, vl);
                i += (int)vl;
            }
        }
    }

    int res = 0;
    for (int last = 0; last < 10; ++last) {
        res += (int)prev[last][target_sum];
    }
    return res;
}
