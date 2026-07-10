/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3633
 * Dataset record id: teacher::codenet_8b76bb5a8f22a0de_variant_a::grounded_direct_v1
 * sample_id: codenet_8b76bb5a8f22a0de_variant_a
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
int update_active_prefix_strided(const int *data, unsigned char *active, int n, int stride, int *count_prefix, int *sum_prefix) {
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    int running_count = active[0] ? 1 : 0;
    int running_sum = active[0] ? data[0] : 0;
    count_prefix[0] = running_count;
    sum_prefix[0] = running_sum;

    for (int i = 1; i < n; ++i) {
        int idx = i * stride;
        int curr = data[idx];
        int prev = data[idx - stride];

        if (active[i] && curr >= prev) {
            int step = curr - prev;
            if (step < 2) {
                step = 2;
            }
            for (int j = i + step; j < n; j += step) {
                int probe = data[j * stride];
                if (probe <= curr) {
                    active[j] = 0;
                }
            }
        }

        if (active[i]) {
            running_count += 1;
            running_sum += curr;
        } else {
            running_sum -= (curr & 1);
        }

        count_prefix[i] = running_count;
        sum_prefix[i] = running_sum;
    }

    return running_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_active_prefix_strided(const int *data, unsigned char *active, int n, int stride, int *count_prefix, int *sum_prefix)
{
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    int running_count = active[0] ? 1 : 0;
    int running_sum = active[0] ? data[0] : 0;
    count_prefix[0] = running_count;
    sum_prefix[0] = running_sum;

    for (int i = 1; i < n; ++i) {
        int idx = i * stride;
        int curr = data[idx];
        int prev = data[idx - stride];

        if (active[i] && curr >= prev) {
            int step = curr - prev;
            if (step < 2) {
                step = 2;
            }

            int j = i + step;
            if (j < n) {
                ptrdiff_t data_byte_stride = (ptrdiff_t)step * (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
                while (j < n) {
                    int remaining = (n - j + step - 1) / step;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                    vint32m1_t vprobe = __riscv_vlse32_v_i32m1(data + j * stride, data_byte_stride, vl);
                    vbool32_t le_curr = __riscv_vmsle_vx_i32m1_b32(vprobe, curr, vl);
                    vuint8mf4_t vzero = __riscv_vmv_v_x_u8mf4(0, vl);
                    __riscv_vsse8_v_u8mf4_m(le_curr, active + j, (ptrdiff_t)step, vzero, vl);

                    j += (int)vl * step;
                }
            }
        }

        if (active[i]) {
            running_count += 1;
            running_sum += curr;
        } else {
            running_sum -= (curr & 1);
        }

        count_prefix[i] = running_count;
        sum_prefix[i] = running_sum;
    }

    return running_sum;
}
