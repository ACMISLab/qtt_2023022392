/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1934
 * Dataset record id: teacher::codenet_4561453c85d308dc_variant_a::grounded_direct_v1
 * sample_id: codenet_4561453c85d308dc_variant_a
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
int detect_spike_positions(const int *samples, int n, int radius, int margin, int *mark, int *positions)
{
    if (!samples || !mark || !positions || n <= 0 || radius <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        mark[i] = 0;
    }

    for (int i = radius; i + radius < n; ++i) {
        int left_sum = 0;
        int right_sum = 0;

        for (int k = 1; k <= radius; ++k) {
            left_sum += *(samples + i - k);
            right_sum += *(samples + i + k);
        }

        int local_avg = (left_sum + right_sum) / (2 * radius);
        if (samples[i] >= local_avg + margin) {
            mark[i] = 1;
        } else if (samples[i] <= local_avg - margin) {
            mark[i] = -1;
        }
    }

    int count = 0;
    for (int i = 0; i < n; i += 2) {
        if (mark[i] > 0 && (i == 0 || mark[i - 1] <= 0)) {
            positions[count++] = i;
        }
    }
    for (int i = 1; i < n; i += 2) {
        if (mark[i] > 0 && mark[i - 1] <= 0) {
            positions[count++] = i;
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int detect_spike_positions(const int *samples, int n, int radius, int margin, int *mark, int *positions)
{
    if (!samples || !mark || !positions || n <= 0 || radius <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(mark + i, vzero, vl);
        i += (int)vl;
    }

    const int end = n - radius;
    if (radius < end) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)radius);
        const int step = (int)vl;
        const int vec_len = (radius / step) * step;

        const size_t vl1 = __riscv_vsetvl_e32m1(1);
        const vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, vl1);

        for (int i = radius; i < end; ++i) {
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
            const int *lptr = samples + (i - radius);
            const int *rptr = samples + (i + 1);

            for (int k = 0; k < vec_len; k += step) {
                const vint32m1_t vleft = __riscv_vle32_v_i32m1(lptr + k, vl);
                const vint32m1_t vright = __riscv_vle32_v_i32m1(rptr + k, vl);
                const vint32m1_t vsum = __riscv_vadd_vv_i32m1(vleft, vright, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vsum, vl);
            }

            int lr_sum = 0;
            const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero1, vl);
            __riscv_vse32_v_i32m1(&lr_sum, red, vl1);

            for (int k = vec_len; k < radius; ++k) {
                lr_sum += lptr[k] + rptr[k];
            }

            int local_avg = lr_sum / (2 * radius);
        if (samples[i] >= local_avg + margin) {
            mark[i] = 1;
        } else if (samples[i] <= local_avg - margin) {
            mark[i] = -1;
        }
        }
    }

    int count = 0;
    for (int i = 0; i < n; i += 2) {
        if (mark[i] > 0 && (i == 0 || mark[i - 1] <= 0)) {
            positions[count++] = i;
        }
    }
    for (int i = 1; i < n; i += 2) {
        if (mark[i] > 0 && mark[i - 1] <= 0) {
            positions[count++] = i;
        }
    }

    return count;
}
